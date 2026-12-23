//===- RepositionPreloadWork.cpp ------------------------------*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// Post-CVPipelining placement on the unsplit MIX function. Cube/Vector
// interaction is visible here; SplitMixKernel then clones the placement
// onto backup / AIC / AIV so DelayedCrossCoreGSS still sees matching cube
// anchors.
//
// Runs immediately after CVPipelining and before the second MarkMultiBuffer.
// Shared-A matmuls are clustered first, followed by copy-chain sinking and
// extraction of independent work on loops with multiple preload stages.
// Finally, sink pure work outside L1-copy dependencies to same-stage consumers.
// Extracted prefixes keep their preload stage and are prevented from merging
// back into its consumer.
//
// Unified rule: if load / VF / copy in a VECTOR is not read by the next
// CUBE (the nearest later CUBE, other scopes may sit in between), move
// the exclusive chain to the first scope after that CUBE that consumes
// the produced data. Scopes are considered from last to first so a sunk
// consumer can pull an earlier producer on the next pass.
//
// A VECTOR consumer receives the cluster. Several VECTOR consumers: the
// first one, and the value is returned again for later users. A CUBE
// consumer does not receive VECTOR ops; the cluster moves into the
// VECTOR immediately before the first consuming CUBE. No later CUBE, a
// user that still sits before that destination, or a CUBE that consumes
// the return while the producer is already the VECTOR in front of it,
// keeps the cluster. Cross-core preload distance is still preserved.
//
// A load → VF → hir.copy chain that writes a loop-level buffer for a later
// mmad is the same rule: unused intervening mmad → move the whole chain
// (including MTE2) into the VECTOR immediately before the consuming mmad.
//
// Closed tensor recurrences can follow shared inputs into a later
// VECTOR. This pass is a no-op after SplitMixKernel.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/ShapeRegistry.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include <optional>
#include <utility>

#define DEBUG_TYPE "hivm-reposition-preload-work"

namespace mlir {
#define GEN_PASS_DEF_SINKEXCLUSIVEPRELOADWORK
#define GEN_PASS_DEF_REPOSITIONPRELOADWORK
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

namespace {

static bool isSinkablePreloadMemref(Value v) {
  auto space = hivm::GetBufferSpaceAttr(v);
  if (!space)
    return false;
  auto as = space->getAddressSpace();
  return as == hivm::AddressSpace::UB || as == hivm::AddressSpace::L1;
}

static bool isViewLikeMemrefOp(Operation *op) {
  return isa<memref::SubViewOp, memref::ExpandShapeOp, memref::CollapseShapeOp,
             memref::ReinterpretCastOp, memref::CastOp,
             memref::MemorySpaceCastOp>(op);
}

static bool hasAnnot(Value v, StringRef name) {
  return utils::getAnnotateOpWithAttr(v, name).has_value();
}

static std::optional<int64_t> getMultiBufferCount(Value v) {
  auto maybe = utils::getAnnotateOpWithAttr(v, hivm::MultiBufferAttr::name);
  if (!maybe)
    return std::nullopt;
  auto intAttr = dyn_cast_or_null<IntegerAttr>(
      (*maybe)->getAttr(hivm::MultiBufferAttr::name));
  if (!intAttr)
    return std::nullopt;
  return intAttr.getInt();
}

/// Single-slot preload-local: `hivm.multi_buffer = 1` and
/// `hivm.preload_local_buffer`. These do not rotate across iterations,
/// so the loop-level lifetime / mark is unnecessary once the alloc lives
/// inside its consumer scope.
static bool isSingleSlotPreloadLocal(Value v) {
  if (!hasAnnot(v, hivm::PreloadLocalBufferAttr::name))
    return false;
  auto mb = getMultiBufferCount(v);
  return mb && *mb == 1;
}

/// Drop the `multi_buffer=1` + `preload_local_buffer` marks. Other marks
/// on the same value (TCB, tiling, …) are left alone.
static void eraseSingleSlotPreloadMarks(Value v) {
  SmallVector<annotation::MarkOp> marks;
  DenseSet<Operation *> seen;
  auto collect = [&](StringRef name) {
    for (Operation *op : utils::getAllAnnotateOpsWithAttr(v, name)) {
      if (seen.insert(op).second)
        marks.push_back(cast<annotation::MarkOp>(op));
    }
  };
  collect(hivm::PreloadLocalBufferAttr::name);
  collect(hivm::MultiBufferAttr::name);
  for (annotation::MarkOp mark : marks) {
    mark->removeAttr(hivm::PreloadLocalBufferAttr::name);
    auto intAttr = dyn_cast_or_null<IntegerAttr>(
        mark->getAttr(hivm::MultiBufferAttr::name));
    if (intAttr && intAttr.getInt() == 1)
      mark->removeAttr(hivm::MultiBufferAttr::name);
    if (mark.isAttrEmpty())
      mark.erase();
  }
}

/// Drop `preload_local_buffer` after the load leaves the preload producer.
/// Keep `multi_buffer` so later MarkMultiBuffer can still rotate slots.
static void erasePreloadLocalMark(Value v) {
  SmallVector<annotation::MarkOp> marks;
  for (Operation *op :
       utils::getAllAnnotateOpsWithAttr(v, hivm::PreloadLocalBufferAttr::name))
    marks.push_back(cast<annotation::MarkOp>(op));
  for (annotation::MarkOp mark : marks) {
    mark->removeAttr(hivm::PreloadLocalBufferAttr::name);
    if (mark.isAttrEmpty())
      mark.erase();
  }
}

static scope::ScopeOp enclosingForBodyScope(Operation *op, scf::ForOp forOp) {
  auto scope = op->getParentOfType<scope::ScopeOp>();
  if (!scope || !forOp->isAncestor(scope.getOperation()))
    return nullptr;
  while (scope->getParentOp() != forOp.getOperation()) {
    auto parent = scope->getParentOfType<scope::ScopeOp>();
    if (!parent || !forOp->isAncestor(parent.getOperation()))
      break;
    scope = parent;
  }
  return scope;
}

static Operation *firstUseInScope(Value v, scope::ScopeOp scope) {
  Operation *first = nullptr;
  for (Operation *user : v.getUsers()) {
    if (!scope->isAncestor(user))
      continue;
    Operation *inBody = user;
    while (inBody && inBody->getParentOp() != scope.getOperation())
      inBody = inBody->getParentOp();
    if (!inBody)
      continue;
    if (!first || inBody->isBeforeInBlock(first))
      first = inBody;
  }
  return first;
}

/// Insert at the first real body op so a forwarded src is consumed before
/// the consumer allocates other UB. Putting the writer next to a late
/// dest use lets PlanMemory overlay the src after we drop preload_local.
static Operation *consumerInsertPoint(scope::ScopeOp consumer) {
  Block &body = consumer.getRegion().front();
  for (Operation &op : body) {
    if (isa<hivm::AnchorOp>(&op))
      continue;
    return &op;
  }
  return body.getTerminator();
}

/// True when moving `cluster` to `landing` would read a value that `consumer`
/// defines at or after that point.
static bool clusterOperandAfterLanding(ArrayRef<Operation *> cluster,
                                       Operation *landing,
                                       scope::ScopeOp consumer) {
  DenseSet<Operation *> inCluster(cluster.begin(), cluster.end());
  for (Operation *op : cluster) {
    for (Value operand : op->getOperands()) {
      Operation *def = operand.getDefiningOp();
      if (!def || inCluster.contains(def) || !consumer->isAncestor(def))
        continue;
      Operation *top = def;
      while (top && top->getParentOp() != consumer.getOperation())
        top = top->getParentOp();
      if (!top || !top->isBeforeInBlock(landing))
        return true;
    }
  }
  return false;
}

static void collectMarks(Value v, SmallVectorImpl<Operation *> &ops) {
  for (Operation *user : v.getUsers()) {
    if (isa<annotation::MarkOp>(user))
      ops.push_back(user);
  }
}

static void moveOpsBefore(ArrayRef<Operation *> ops, Operation *insertBefore) {
  SmallVector<Operation *> ordered(ops.begin(), ops.end());
  llvm::sort(ordered, [](Operation *a, Operation *b) {
    if (a->getBlock() != b->getBlock())
      return false;
    return a->isBeforeInBlock(b);
  });
  for (Operation *op : ordered)
    op->moveBefore(insertBefore);
}

/// Rebuild `oldScope` so it returns `newReturns`. Cluster ops listed in
/// `leaveBehind` stay in the old body so the caller can move them elsewhere.
static scope::ScopeOp
rebuildScopeLeavingOps(scope::ScopeOp oldScope, ArrayRef<Value> newReturns,
                       const DenseSet<Operation *> &leaveBehind) {
  OpBuilder builder(oldScope);
  SmallVector<Type> types;
  types.reserve(newReturns.size());
  for (Value v : newReturns)
    types.push_back(v.getType());

  auto newScope = builder.create<scope::ScopeOp>(oldScope.getLoc(), types);
  newScope->setAttrs(oldScope->getAttrDictionary());

  Block &oldBody = oldScope.getRegion().front();
  Block *newBody = builder.createBlock(&newScope.getRegion());
  auto *oldTerm = oldBody.getTerminator();
  SmallVector<Operation *> toMove;
  for (Operation &op : oldBody) {
    if (&op == oldTerm || leaveBehind.contains(&op))
      continue;
    toMove.push_back(&op);
  }
  for (Operation *op : toMove)
    op->moveBefore(newBody, newBody->end());

  builder.setInsertionPointToEnd(newBody);
  builder.create<scope::ReturnOp>(oldTerm->getLoc(), newReturns);

  for (auto [oldVal, oldRes] :
       llvm::zip(oldTerm->getOperands(), oldScope.getResults())) {
    for (auto [idx, newVal] : llvm::enumerate(newReturns)) {
      if (newVal != oldVal)
        continue;
      oldRes.replaceAllUsesWith(newScope.getResult(idx));
      break;
    }
  }
  return newScope;
}

static bool isProducerLocalEmpty(Value v, scope::ScopeOp producer) {
  auto empty = v.getDefiningOp<tensor::EmptyOp>();
  return empty && producer->isProperAncestor(empty);
}

static Value remapThroughReturns(Value v, ArrayRef<Value> newReturns,
                                 scope::ScopeOp newProducer) {
  for (auto [idx, retVal] : llvm::enumerate(newReturns)) {
    if (retVal == v)
      return newProducer.getResult(idx);
  }
  return v;
}

/// Ordinary clusters may leave marks and returns; a recurrence may escape
/// only through its root's single scope.return.
static bool usersCoveredByCluster(Value v, scope::ScopeOp producer,
                                  const DenseSet<Operation *> &cluster,
                                  Value recurrenceRoot = {}) {
  return llvm::all_of(v.getUsers(), [&](Operation *user) {
    if (cluster.contains(user))
      return true;
    if (recurrenceRoot)
      return v == recurrenceRoot && v.hasOneUse() &&
             user == producer.getRegion().front().getTerminator();
    return isa<annotation::MarkOp, scope::ReturnOp>(user) ||
           !producer->isProperAncestor(user);
  });
}

static bool isAllowedReturnedSliceOp(Operation *op,
                                     bool closedRecurrence = false) {
  if (closedRecurrence) {
    auto structured = dyn_cast<hivm::HIVMStructuredOp>(op);
    return !op->getNumRegions() && isMemoryEffectFree(op) &&
           (isa<tensor::EmptyOp>(op) ||
            (structured && structured.isElemwiseNaryOp() &&
             structured.hasPureTensorSemantics())) &&
           llvm::all_of(op->getResultTypes(), [](Type type) {
             auto tensor = dyn_cast<RankedTensorType>(type);
             return tensor && tensor.hasStaticShape();
           });
  }
  if (isa<bufferization::ToTensorOp, hivm::LoadOp, memref::AllocOp,
          memref::SubViewOp, memref::ReinterpretCastOp, memref::CastOp,
          tensor::EmptyOp, tensor::ExpandShapeOp, affine::AffineApplyOp>(op))
    return true;
  if (op->getDialect() && op->getDialect()->getNamespace() == "arith")
    return true;
  return isa<DestinationStyleOpInterface>(op) &&
         op->getName().getStringRef().starts_with("hivm.hir.v");
}

static bool opExclusiveInCluster(Operation *op, scope::ScopeOp producer,
                                 const DenseSet<Operation *> &cluster,
                                 Value recurrenceRoot = {}) {
  for (Value res : op->getResults()) {
    if (!usersCoveredByCluster(res, producer, cluster, recurrenceRoot))
      return false;
  }
  if (auto dps = dyn_cast<DestinationStyleOpInterface>(op)) {
    for (Value init : dps.getDpsInits()) {
      if (!isa<MemRefType>(init.getType()))
        continue;
      if (!usersCoveredByCluster(init, producer, cluster))
        return false;
    }
  }
  return true;
}

static bool tryAddToReturnedCluster(Operation *op, scope::ScopeOp producer,
                                    DenseSet<Operation *> &cluster,
                                    SmallVector<Operation *> &order,
                                    Value recurrenceRoot = {}) {
  if (!op || cluster.contains(op) || !producer->isProperAncestor(op))
    return false;
  if (!isAllowedReturnedSliceOp(op, bool(recurrenceRoot)) ||
      (recurrenceRoot && op->getParentOp() != producer))
    return false;
  DenseSet<Operation *> tentative(cluster);
  tentative.insert(op);
  if (!opExclusiveInCluster(op, producer, tentative, recurrenceRoot))
    return false;
  cluster.insert(op);
  order.push_back(op);
  return true;
}

/// Walk a memref and its view chain (subview / cast / reinterpret) so a
/// `hir.load` that writes a subview of the to_tensor alloc is still pulled
/// into the cluster. Direct users of the root alloc do not include that
/// load, which otherwise leaves MTE2 in the producer.
static bool addMemrefViewTree(Value memref, scope::ScopeOp producer,
                              DenseSet<Operation *> &cluster,
                              SmallVector<Operation *> &order,
                              llvm::function_ref<bool(Operation *)> tryAdd) {
  if (!isa<MemRefType>(memref.getType()))
    return false;
  bool grew = false;
  DenseSet<Value> seen;
  SmallVector<Value> work = {memref};
  while (!work.empty()) {
    Value m = work.pop_back_val();
    if (!seen.insert(m).second)
      continue;
    if (Operation *def = m.getDefiningOp()) {
      if (tryAdd(def))
        grew = true;
      if (isViewLikeMemrefOp(def)) {
        for (Value operand : def->getOperands()) {
          if (isa<MemRefType>(operand.getType()))
            work.push_back(operand);
        }
      }
    }
    for (Operation *user : m.getUsers()) {
      if (tryAdd(user))
        grew = true;
      if (isViewLikeMemrefOp(user)) {
        for (Value res : user->getResults()) {
          if (isa<MemRefType>(res.getType()))
            work.push_back(res);
        }
      }
    }
  }
  return grew;
}

static bool
addMemrefViewTreeToReturnedCluster(Value memref, scope::ScopeOp producer,
                                   DenseSet<Operation *> &cluster,
                                   SmallVector<Operation *> &order) {
  return addMemrefViewTree(
      memref, producer, cluster, order, [&](Operation *op) {
        return tryAddToReturnedCluster(op, producer, cluster, order);
      });
}

/// Grow the exclusive producer-local slice of a returned tensor or leftover
/// memref: the DPS writer, its to_tensor / hir.load (including load-via-
/// subview), address arith / expand_shape, and exclusive tensor.empty.
/// Shared empties stay behind and are listed in `destEmpties` so the
/// consumer can allocate a fresh one. Producer-local shaped extras are
/// forwarded; scalar extras are cloned into the consumer together with
/// any producer-local memref view chain they load (CreatePreload cannot
/// rematerialize index / i1 as scope results).
static bool collectExclusiveReturnedCluster(
    Value root, scope::ScopeOp producer, SmallVector<Operation *> &clusterOps,
    SmallVector<Value> &destEmpties, SmallVector<Value> &extras,
    bool closedRecurrence = false) {
  Operation *rootOp = root.getDefiningOp();
  if (!rootOp || !producer->isProperAncestor(rootOp) ||
      !isAllowedReturnedSliceOp(rootOp, closedRecurrence) ||
      (closedRecurrence && (rootOp->getParentOp() != producer ||
                            !opExclusiveInCluster(rootOp, producer, {}, root))))
    return false;
  Value recurrenceRoot = closedRecurrence ? root : Value();

  DenseSet<Operation *> cluster;
  SmallVector<Operation *> order;
  cluster.insert(rootOp);
  order.push_back(rootOp);

  bool grew = true;
  while (grew) {
    grew = false;
    SmallVector<Operation *> current(order.begin(), order.end());
    for (Operation *op : current) {
      for (Value operand : op->getOperands()) {
        if (tryAddToReturnedCluster(operand.getDefiningOp(), producer, cluster,
                                    order, recurrenceRoot))
          grew = true;
      }
      auto addMemrefUsers = [&](Value memref) {
        if (addMemrefViewTreeToReturnedCluster(memref, producer, cluster,
                                               order))
          grew = true;
      };
      if (isa<MemRefType>(root.getType()) && op == rootOp)
        addMemrefUsers(root);
      if (auto toTensor = dyn_cast<bufferization::ToTensorOp>(op))
        addMemrefUsers(toTensor->getOperand(0));
      if (auto load = dyn_cast<hivm::LoadOp>(op))
        addMemrefUsers(load.getDst());
      if (auto dps = dyn_cast<DestinationStyleOpInterface>(op)) {
        for (Value init : dps.getDpsInits())
          addMemrefUsers(init);
      }
    }
  }

  if (!closedRecurrence && !usersCoveredByCluster(root, producer, cluster))
    return false;

  for (Operation *op : order) {
    auto dps = dyn_cast<DestinationStyleOpInterface>(op);
    if (!dps || closedRecurrence)
      continue;
    for (Value init : dps.getDpsInits()) {
      if (!isa<RankedTensorType>(init.getType()))
        continue;
      if (!isProducerLocalEmpty(init, producer))
        continue;
      if (cluster.contains(init.getDefiningOp()))
        continue;
      if (!llvm::is_contained(destEmpties, init))
        destEmpties.push_back(init);
    }
  }

  for (Operation *op : order) {
    for (Value operand : op->getOperands()) {
      if (llvm::is_contained(destEmpties, operand))
        continue;
      Operation *def = operand.getDefiningOp();
      if (!def || !producer->isProperAncestor(def) || cluster.contains(def))
        continue;
      if (closedRecurrence && !isa<RankedTensorType>(operand.getType()))
        return false;
      if (!llvm::is_contained(extras, operand))
        extras.push_back(operand);
    }
  }

  clusterOps = order;
  for (Operation *op : order) {
    for (Value res : op->getResults())
      collectMarks(res, clusterOps);
  }
  return true;
}

static Value cloneProducerScalar(Value v, scope::ScopeOp producer,
                                 Operation *insertBefore,
                                 DenseMap<Value, Value> &cloned);
static scope::ScopeOp exportSunkValueToLaterUsers(scope::ScopeOp consumer,
                                                  Value inner,
                                                  scope::ScopeOp producer);
static void collectForwardedDepsForScalarExtras(scope::ScopeOp producer,
                                                SmallVector<Value> &extras);
static void remapClonedScalarOperands(const DenseMap<Value, Value> &cloned,
                                      ArrayRef<Value> newReturns,
                                      scope::ScopeOp newProducer);

static bool isMmadLikeOp(Operation *op) {
  return op->getName().getStringRef().contains("mmad");
}

static bool scopeHasMmad(scope::ScopeOp scope) {
  bool found = false;
  scope.walk([&](Operation *op) {
    if (isMmadLikeOp(op)) {
      found = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

static bool scopeBlocksCopySink(scope::ScopeOp scope) {
  if (scopeHasMmad(scope))
    return true;
  if (auto core = scope->getAttrOfType<hivm::TCoreTypeAttr>(
          hivm::kPipelinedLoopCoreTypeAttrName))
    return core.getTcoretype() == hivm::TCoreType::CUBE;
  return false;
}

static std::optional<int64_t> getScopePreloadNum(scope::ScopeOp scope) {
  if (auto attr = scope->getAttrOfType<IntegerAttr>("hivm.preload_num"))
    return attr.getInt();
  return std::nullopt;
}

static bool dependsOnValue(Value value, Value target, Operation *limit) {
  DenseSet<Value> seen;
  SmallVector<Value> work = {value};
  while (!work.empty()) {
    Value current = work.pop_back_val();
    if (!seen.insert(current).second)
      continue;
    if (current == target)
      return true;
    Operation *def = current.getDefiningOp();
    if (!def || !limit->isAncestor(def))
      continue;
    for (Value operand : def->getOperands())
      work.push_back(operand);
  }
  return false;
}

/// Scalar index arithmetic: an op that still carries the iter-arg itself, not
/// a value loaded through it. The private-copy path clones these onto the
/// duplicated iter-arg.
static bool isScalarAdvanceOp(Operation *op) {
  if (!op || isa<annotation::MarkOp>(op))
    return false;
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::TruncIOp,
          arith::ExtSIOp, arith::ExtUIOp>(op))
    return true;
  Dialect *dialect = op->getDialect();
  return dialect && (dialect->getNamespace() == "arith" ||
                     dialect->getNamespace() == "affine");
}

/// The value a `scope.scope` returns for `result`, or `result` unchanged when
/// it is not a scope result. One level only: that is where the update of a
/// loop-carried scalar lives.
static Value peelScopeResult(Value result) {
  auto scope = result.getDefiningOp<scope::ScopeOp>();
  if (!scope)
    return result;
  auto ret =
      dyn_cast<scope::ReturnOp>(scope.getRegion().front().getTerminator());
  if (!ret)
    return result;
  return ret.getOperand(cast<OpResult>(result).getResultNumber());
}

/// Whether a duplicate of the scalar iter-arg `argIdx` would track the shared
/// one. True when the arg is loop-invariant -- the duplicate is then identical
/// by construction -- or when every op advancing it is index arithmetic that
/// `installPrivateIterArgAdvance` can clone onto the duplicate. Otherwise the
/// duplicate would stay pinned to its init value, which verifies but computes
/// the wrong addresses, so the caller has to refuse the sink instead.
static bool privateCopyCanTrackIterArg(scf::ForOp loop, unsigned argIdx) {
  BlockArgument arg = loop.getRegionIterArg(argIdx);
  Value advance = peelScopeResult(loop.getYieldedValues()[argIdx]);
  if (advance == arg)
    return true;
  DenseSet<Value> seen;
  SmallVector<Value> work = {advance};
  while (!work.empty()) {
    Value value = work.pop_back_val();
    if (value == arg || !seen.insert(value).second)
      continue;
    // Values that do not carry the iter-arg are read unchanged by the clone.
    if (!dependsOnValue(value, arg, loop))
      continue;
    Operation *def = value.getDefiningOp();
    if (!def || !loop->isAncestor(def) || !isScalarAdvanceOp(def))
      return false;
    for (Value operand : def->getOperands())
      work.push_back(operand);
  }
  return true;
}

struct PrivateIterRequest {
  unsigned sharedIdx;
  scope::ScopeOp consumer;
};

struct PrivateIterBinding {
  unsigned sharedIdx;
  unsigned privateIdx;
  scope::ScopeOp consumer;
};

/// One private iter_arg per (shared iter-arg, consumer), same init as the
/// shared one. The new yield passes the private arg through until the consumer
/// installs its own advance. This is the privatization CV-Pipeline performs
/// for the scalars a lazy load reads; both go through
/// `hivm::appendPassThroughIterArgs`.
static LogicalResult
bindPrivateIterArgs(scf::ForOp &loop, ArrayRef<PrivateIterRequest> requests,
                    SmallVectorImpl<PrivateIterBinding> &bindings) {
  if (requests.empty())
    return success();
  SmallVector<Value> inits;
  inits.reserve(requests.size());
  for (const PrivateIterRequest &request : requests)
    inits.push_back(loop.getInitArgs()[request.sharedIdx]);
  FailureOr<unsigned> base = hivm::appendPassThroughIterArgs(loop, inits);
  if (failed(base))
    return loop.emitError(
        "failed to duplicate an iter_arg for a cross-stage sink");
  bindings.clear();
  for (auto [i, request] : llvm::enumerate(requests))
    bindings.push_back({request.sharedIdx, *base + static_cast<unsigned>(i),
                        request.consumer});
  return success();
}

/// Clone the shared iter-arg's advance into `consumer`, remapped onto the
/// private iter_arg, and yield that clone as the private arg's next value.
/// Callers gate on `privateCopyCanTrackIterArg`, so the clone cannot come up
/// empty; failing loudly here keeps a private arg from silently staying at its
/// init value if it ever did.
static FailureOr<scope::ScopeOp>
installPrivateIterArgAdvance(scf::ForOp loop, scope::ScopeOp consumer,
                             scope::ScopeOp owner, unsigned sharedIdx,
                             unsigned privateIdx) {
  Value advance = peelScopeResult(loop.getYieldedValues()[sharedIdx]);
  BlockArgument shared = loop.getRegionIterArg(sharedIdx);
  // Loop-invariant: passing the init value through is what the shared arg
  // does too, so there is no advance to clone.
  if (advance == shared)
    return consumer;
  Operation *insertBefore = consumer.getRegion().front().getTerminator();
  DenseMap<Value, Value> cloned;
  cloned[shared] = loop.getRegionIterArg(privateIdx);
  auto cloneAdvance = [&](auto &self, Value value) -> Value {
    if (auto it = cloned.find(value); it != cloned.end())
      return it->second;
    Operation *def = value.getDefiningOp();
    if (!def || !loop->isAncestor(def) || !isScalarAdvanceOp(def))
      return value;
    IRMapping mapping;
    for (Value operand : def->getOperands()) {
      Value mapped = self(self, operand);
      if (mapped != operand)
        mapping.map(operand, mapped);
    }
    OpBuilder builder(insertBefore);
    Operation *copy = builder.clone(*def, mapping);
    cloned[value] = copy->getResult(0);
    return copy->getResult(0);
  };
  Value clonedAdvance = cloneAdvance(cloneAdvance, advance);
  if (clonedAdvance == advance) {
    loop.emitError("cannot clone the advance of iter_arg #")
        << sharedIdx << " onto its private copy";
    return failure();
  }
  cast<scf::YieldOp>(loop.getBody()->getTerminator())
      .setOperand(privateIdx, clonedAdvance);
  return exportSunkValueToLaterUsers(consumer, clonedAdvance, owner);
}

/// A cross-stage sink reads each scalar iter-arg through a private copy.
/// A tensor iter-arg blocks the sink: the two stages would observe different
/// iterations of the same value. Returns false when the sink is abandoned.
static bool adoptIterationOpsForCrossStageSink(
    ArrayRef<Operation *> cluster, ArrayRef<Value> extras,
    scope::ScopeOp producer, scope::ScopeOp consumer, scf::ForOp loop,
    SmallVectorImpl<unsigned> &privatize) {
  auto from = getScopePreloadNum(producer);
  auto to = getScopePreloadNum(consumer);
  if (!from || !to || *from == *to)
    return true;

  auto touches = [&](Value value, BlockArgument arg) {
    return dependsOnValue(value, arg, loop);
  };
  for (auto enumerated : llvm::enumerate(loop.getRegionIterArgs())) {
    unsigned idx = enumerated.index();
    BlockArgument iterArg = enumerated.value();
    bool touched =
        llvm::any_of(cluster,
                     [&](Operation *op) {
                       return llvm::any_of(op->getOperands(), [&](Value value) {
                         return touches(value, iterArg);
                       });
                     }) ||
        llvm::any_of(extras,
                     [&](Value extra) { return touches(extra, iterArg); });
    if (!touched)
      continue;
    if (isa<ShapedType>(iterArg.getType()))
      return false;
    if (!privateCopyCanTrackIterArg(loop, idx))
      return false;
    privatize.push_back(idx);
  }
  return true;
}

static void dropReturnsDefinedByMovedOps(scope::ScopeOp producer,
                                         ArrayRef<Operation *> moved,
                                         SmallVector<Value> &newReturns) {
  DenseSet<Operation *> movedSet(moved.begin(), moved.end());
  auto ret =
      cast<scope::ReturnOp>(producer.getRegion().front().getTerminator());
  for (auto [idx, retVal] : llvm::enumerate(ret.getOperands())) {
    Operation *def = retVal.getDefiningOp();
    if (def && movedSet.contains(def))
      producer.getResult(idx).replaceAllUsesWith(retVal);
  }
  llvm::erase_if(newReturns, [&](Value value) {
    Operation *def = value.getDefiningOp();
    return def && movedSet.contains(def);
  });
}

static std::optional<hivm::TCoreType> getScopeCoreType(scope::ScopeOp scope) {
  if (auto core = scope->getAttrOfType<hivm::TCoreTypeAttr>(
          hivm::kPipelinedLoopCoreTypeAttrName))
    return core.getTcoretype();
  return std::nullopt;
}

static void collectAccessorScopes(Value v, scf::ForOp forOp,
                                  SmallVectorImpl<scope::ScopeOp> &out) {
  if (auto scope = v.getDefiningOp<scope::ScopeOp>()) {
    out.push_back(scope);
    return;
  }
  Value mem = v;
  if (auto toTensor = v.getDefiningOp<bufferization::ToTensorOp>())
    mem = toTensor->getOperand(0);
  if (!isa<MemRefType>(mem.getType()))
    return;
  // Climb to the root buffer so aliases created through other views count.
  while (Operation *def = mem.getDefiningOp()) {
    if (!isViewLikeMemrefOp(def))
      break;
    mem = def->getOperand(0);
  }

  if (!isSinkablePreloadMemref(mem))
    return;

  DenseSet<Value> seen;
  SmallVector<Value> work = {mem};
  while (!work.empty()) {
    Value m = work.pop_back_val();
    if (!seen.insert(m).second)
      continue;
    for (Operation *user : m.getUsers()) {
      if (isa<annotation::MarkOp>(user))
        continue;
      if (isViewLikeMemrefOp(user)) {
        for (Value res : user->getResults())
          if (isa<MemRefType>(res.getType()))
            work.push_back(res);
        continue;
      }
      if (auto scope = enclosingForBodyScope(user, forOp))
        out.push_back(scope);
    }
  }
}

/// Sinking moves `cluster` from `producer`'s preload stage to `consumer`'s.
/// If the cluster shares memory with a scope on the other core, that stage
/// distance is what the buffer's slot count was sized for, and required
/// to stay odd, so refuse the sink.
static bool changesCrossCoreDistance(ArrayRef<Operation *> cluster,
                                     scope::ScopeOp producer,
                                     scope::ScopeOp consumer,
                                     scf::ForOp forOp) {
  if (getScopePreloadNum(producer) == getScopePreloadNum(consumer))
    return false;
  auto consumerCore = getScopeCoreType(consumer);
  DenseSet<Operation *> inCluster(cluster.begin(), cluster.end());
  for (Operation *op : cluster) {
    for (Value operand : op->getOperands()) {
      if (Operation *def = operand.getDefiningOp();
          def && inCluster.contains(def))
        continue;
      SmallVector<scope::ScopeOp> accessors;
      collectAccessorScopes(operand, forOp, accessors);
      for (scope::ScopeOp scope : accessors) {
        if (scope == producer || scope == consumer)
          continue;
        auto core = getScopeCoreType(scope);
        if (!core || !consumerCore || *core != *consumerCore)
          return true;
      }
    }
  }
  return false;
}

/// True when `scope` reads or writes `v`, including through a view /
/// to_tensor / extract_slice that still carries the returned value.
static bool valueUsedInsideScope(Value v, scope::ScopeOp scope) {
  SmallVector<Value> work = {v};
  DenseSet<Value> seen;
  while (!work.empty()) {
    Value cur = work.pop_back_val();
    if (!seen.insert(cur).second)
      continue;
    for (Operation *user : cur.getUsers()) {
      if (isa<annotation::MarkOp>(user))
        continue;
      if (scope->isAncestor(user))
        return true;
      if (isViewLikeMemrefOp(user) ||
          isa<bufferization::ToTensorOp, tensor::ExtractSliceOp,
              tensor::ExpandShapeOp, tensor::CollapseShapeOp>(user)) {
        for (Value res : user->getResults())
          work.push_back(res);
      }
    }
  }
  return false;
}

static scope::ScopeOp firstLaterCubeScope(scope::ScopeOp producer) {
  for (Operation *op = producer->getNextNode(); op; op = op->getNextNode()) {
    auto scope = dyn_cast<scope::ScopeOp>(op);
    if (scope && scopeBlocksCopySink(scope))
      return scope;
  }
  return nullptr;
}

static scope::ScopeOp vectorScopeImmediatelyBefore(scope::ScopeOp cube) {
  for (Operation *op = cube->getPrevNode(); op; op = op->getPrevNode()) {
    auto scope = dyn_cast<scope::ScopeOp>(op);
    if (!scope)
      continue;
    if (scopeBlocksCopySink(scope))
      return nullptr;
    return scope;
  }
  return nullptr;
}

/// Earliest for-body scope after `after` that uses `scopeRes`.
static scope::ScopeOp firstConsumingScopeAfter(scope::ScopeOp after,
                                               Value scopeRes,
                                               scf::ForOp forOp) {
  scope::ScopeOp first;
  for (Operation *user : scopeRes.getUsers()) {
    auto scope = enclosingForBodyScope(user, forOp);
    if (!scope || !after->isBeforeInBlock(scope))
      continue;
    if (!first || scope->isBeforeInBlock(first))
      first = scope;
  }
  return first;
}

/// A use in `producer`, outside the for-body scopes, or strictly before
/// `dest` cannot see a value defined in `dest`.
static bool hasUserBefore(Value scopeRes, scope::ScopeOp dest,
                          scope::ScopeOp producer, scf::ForOp forOp) {
  for (Operation *user : scopeRes.getUsers()) {
    auto scope = enclosingForBodyScope(user, forOp);
    if (!scope || scope == producer || scope->isBeforeInBlock(dest))
      return true;
  }
  return false;
}

/// Trace tensor backing buffers conservatively through views and phi edges.
static bool mayAliasCopyDestination(Value value, Value destination,
                                    AliasAnalysis &aliases) {
  if (!isa<RankedTensorType>(value.getType()))
    return false;
  bufferization::BufferizationOptions options;
  bufferization::AnalysisState buffers(options);
  llvm::SetVector<Value> work;
  work.insert(value);
  for (unsigned i = 0; i < work.size(); ++i)
    for (Value root :
         buffers.findValueInReverseUseDefChain(work[i], [](Value value) {
           return value.getDefiningOp<bufferization::ToTensorOp>() ||
                  isa<scf::ForOp>(bufferization::getOwnerOfValue(value));
         })) {
      if (root.getDefiningOp<tensor::EmptyOp>())
        continue;
      if (auto loop =
              dyn_cast<scf::ForOp>(bufferization::getOwnerOfValue(root))) {
        auto arg = dyn_cast<BlockArgument>(root);
        if (!arg)
          arg = loop.getTiedLoopRegionIterArg(cast<OpResult>(root));
        work.insert(loop.getTiedLoopInit(arg)->get());
        work.insert(loop.getTiedLoopYieldedValue(arg)->get());
        continue;
      }
      if (auto toTensor = root.getDefiningOp<bufferization::ToTensorOp>())
        root = toTensor.getMemref();
      if (!aliases.alias(root, destination).isNo())
        return true;
    }
  return false;
}

/// Reject unsafe effects, aliases, and control or synchronization boundaries.
static bool recurrenceCanCross(Operation *op, ArrayRef<Value> inputs,
                               AliasAnalysis &aliases) {
  if (auto scope = dyn_cast<scope::ScopeOp>(op))
    return llvm::all_of(scope.getRegion().front(), [&](Operation &nested) {
      return recurrenceCanCross(&nested, inputs, aliases);
    });
  if (op->getNumRegions() || op->hasTrait<OpTrait::HIVMSyncOpTrait>())
    return false;
  auto effects = getEffectsRecursively(op);
  return effects && llvm::all_of(*effects, [&](const auto &effect) {
           if (isa<MemoryEffects::Read, MemoryEffects::Allocate>(
                   effect.getEffect()))
             return true;
           return isa<MemoryEffects::Write>(effect.getEffect()) &&
                  effect.getValue() && llvm::none_of(inputs, [&](Value input) {
                    return mayAliasCopyDestination(input, effect.getValue(),
                                                   aliases);
                  });
         });
}

/// Sink to a consumer, or coalesce a closed recurrence with shared-input work.
static scope::ScopeOp returnedTensorSinkTarget(scope::ScopeOp producer,
                                               Value result, scf::ForOp loop,
                                               ArrayRef<Operation *> cluster,
                                               SmallVectorImpl<Value> &extras,
                                               bool closedRecurrence) {
  if (scopeBlocksCopySink(producer))
    return nullptr;
  auto cube = firstLaterCubeScope(producer);
  if (!cube)
    return nullptr;
  if (!closedRecurrence) {
    auto consumer = valueUsedInsideScope(result, cube)
                        ? cube
                        : firstConsumingScopeAfter(cube, result, loop);
    if (!consumer)
      return nullptr;
    auto dest = scopeBlocksCopySink(consumer)
                    ? vectorScopeImmediatelyBefore(consumer)
                    : consumer;
    return dest && producer->isBeforeInBlock(dest) &&
                   !hasUserBefore(result, dest, producer, loop)
               ? dest
               : nullptr;
  }
  int64_t stage = getScopePreloadNum(producer).value_or(0);
  auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
  if (getScopeCoreType(producer) != hivm::TCoreType::VECTOR || !stage ||
      !result.hasOneUse() || result.use_begin()->getOwner() != yield)
    return nullptr;
  Value state = loop.getRegionIterArg(result.use_begin()->getOperandNumber());
  DenseSet<Operation *> inCluster(cluster.begin(), cluster.end());
  if (state.use_empty() ||
      !usersCoveredByCluster(state, producer, inCluster, result))
    return nullptr;
  SmallVector<Value> inputs;
  for (Operation *op : cluster)
    for (Value operand : op->getOperands())
      if (!inCluster.contains(operand.getDefiningOp()))
        inputs.push_back(operand);
  llvm::SetVector<Value> captures(inputs.begin(), inputs.end());
  for (unsigned i = 0; i < captures.size(); ++i) {
    Value value = captures[i];
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      if (arg.getOwner() == loop.getBody() && arg.getArgNumber() &&
          arg != state)
        return nullptr;
    } else if (Operation *def = value.getDefiningOp()) {
      if (def->getParentOp() != producer && !isa<scope::ScopeOp>(def) &&
          loop->isAncestor(def))
        captures.insert_range(def->getOperands());
    }
  }
  llvm::sort(extras, [](Value lhs, Value rhs) {
    if (lhs.getDefiningOp() != rhs.getDefiningOp())
      return lhs.getDefiningOp()->isBeforeInBlock(rhs.getDefiningOp());
    return cast<OpResult>(lhs).getResultNumber() <
           cast<OpResult>(rhs).getResultNumber();
  });
  auto ret =
      cast<scope::ReturnOp>(producer.getRegion().front().getTerminator());
  SmallVector<Value> shared;
  for (auto [i, returned] : llvm::enumerate(ret.getOperands()))
    if (llvm::is_contained(extras, returned))
      shared.push_back(producer.getResult(i));
  AliasAnalysis aliases(loop->getParentOfType<func::FuncOp>());
  bool afterFirst = false;
  for (Operation &op : producer.getRegion().front()) {
    if (inCluster.contains(&op))
      afterFirst = true;
    else if (afterFirst && !recurrenceCanCross(&op, inputs, aliases))
      return nullptr;
  }
  for (Operation *op = producer->getNextNode(); op; op = op->getNextNode()) {
    auto scope = dyn_cast<scope::ScopeOp>(op);
    if (scope && cube->isBeforeInBlock(scope) &&
        getScopeCoreType(scope) == hivm::TCoreType::VECTOR) {
      if (getScopePreloadNum(scope).value_or(stage) < stage &&
          llvm::any_of(shared, [&](Value value) {
            return valueUsedInsideScope(value, scope);
          }))
        return scope;
    }
    if (!recurrenceCanCross(op, inputs, aliases))
      return nullptr;
  }
  return nullptr;
}

/// Later users of a value that now lives in `consumer` must read a scope
/// result. Append `inner` to the return when it is not already yielded.
static scope::ScopeOp exportSunkValueToLaterUsers(scope::ScopeOp consumer,
                                                  Value inner,
                                                  scope::ScopeOp producer) {
  SmallVector<Operation *> outside;
  for (Operation *user : inner.getUsers()) {
    if (consumer->isAncestor(user) || producer->isAncestor(user))
      continue;
    outside.push_back(user);
  }
  if (outside.empty())
    return consumer;

  auto ret =
      dyn_cast<scope::ReturnOp>(consumer.getRegion().front().getTerminator());
  if (!ret)
    return consumer;
  auto rewire = [&](Value exported) {
    for (Operation *user : outside) {
      for (OpOperand &use : user->getOpOperands()) {
        if (use.get() == inner)
          use.set(exported);
      }
    }
  };
  for (auto [idx, operand] : llvm::enumerate(ret.getOperands())) {
    if (operand != inner)
      continue;
    rewire(consumer.getResult(idx));
    return consumer;
  }

  SmallVector<Value> rets(ret.getOperands().begin(), ret.getOperands().end());
  rets.push_back(inner);
  DenseSet<Operation *> none;
  scope::ScopeOp rebuilt = rebuildScopeLeavingOps(consumer, rets, none);
  rewire(rebuilt.getResult(rets.size() - 1));
  consumer.erase();
  return rebuilt;
}

/// Move exclusive returned tensor / leftover-memref clusters to the first
/// consumer after the nearest later CUBE that does not consume the return,
/// including MTE2 load through a subview. A CUBE consumer receives the
/// cluster in the VECTOR immediately before it. Shared tensor.empty stays
/// in the producer; the consumer gets a fresh empty. Scalar extras are
/// cloned (not returned). Producers are visited last-to-first, and the
/// walk repeats so an earlier producer can follow a sunk consumer.
static LogicalResult
sinkReturnedTensorsToConsumerImpl(scf::ForOp &forOp,
                                  bool closedRecurrences = false) {
  for (int iter = 0; iter < 32; ++iter) {
    SmallVector<scope::ScopeOp> scopes;
    for (Operation &op : *forOp.getBody()) {
      if (auto scope = dyn_cast<scope::ScopeOp>(&op))
        scopes.push_back(scope);
    }

    bool changed = false;
    // Last scope first: sinking a later consumer moves the use, so an
    // earlier producer can follow into that same scope on the next pass.
    for (scope::ScopeOp producer : llvm::reverse(scopes)) {
      if (!producer->getBlock())
        continue;
      auto ret = dyn_cast<scope::ReturnOp>(
          producer.getRegion().front().getTerminator());
      if (!ret)
        continue;

      struct Move {
        unsigned resIdx;
        Value dest;
        scope::ScopeOp consumer;
        Operation *landing = nullptr;
        SmallVector<Value> extras;
        SmallVector<Value> destEmpties;
        SmallVector<Operation *> cluster;
        SmallVector<unsigned> privatizeIdx;
        SmallVector<PrivateIterBinding> bindings;
      };
      SmallVector<Move, 1> moves;
      DenseSet<unsigned> moveIdx;
      DenseSet<Operation *> claimed;

      for (auto [idx, retVal] : llvm::enumerate(ret.getOperands())) {
        if (!isa<RankedTensorType, MemRefType>(retVal.getType()))
          continue;
        Value scopeRes = producer.getResult(idx);
        SmallVector<Operation *> cluster;
        SmallVector<Value> destEmpties;
        SmallVector<Value> extras;
        if (!collectExclusiveReturnedCluster(retVal, producer, cluster,
                                             destEmpties, extras,
                                             closedRecurrences))
          continue;
        auto consumer = returnedTensorSinkTarget(
            producer, scopeRes, forOp, cluster, extras, closedRecurrences);
        if (!consumer)
          continue;
        collectForwardedDepsForScalarExtras(producer, extras);
        // VECTOR ops stay out of CUBE scopes. A CUBE consumer is rewritten
        // to the VECTOR in front of it before we get here.
        if (scopeBlocksCopySink(consumer))
          continue;
        if (cluster.empty())
          continue;
        if (changesCrossCoreDistance(cluster, producer, consumer, forOp))
          continue;
        // Closed-recurrence coalescing keeps a tensor iter-arg with the
        // moved update. Other cross-stage sinks still refuse or privatize
        // an iter-arg.
        SmallVector<unsigned> privatizeIdx;
        if (!closedRecurrences &&
            !adoptIterationOpsForCrossStageSink(cluster, extras, producer,
                                                consumer, forOp, privatizeIdx))
          continue;
        if (llvm::any_of(cluster,
                         [&](Operation *op) { return claimed.contains(op); }))
          continue;
        // Land at the front of the consumer so a sibling result, such as a
        // mask, dominates every use in that scope. Refuse the move when the
        // cluster reads a value this scope defines at or after that point.
        Operation *landing = consumerInsertPoint(consumer);
        if (!landing || clusterOperandAfterLanding(cluster, landing, consumer))
          continue;

        Move m;
        m.resIdx = idx;
        m.dest = retVal;
        m.landing = landing;
        m.consumer = consumer;
        m.extras = std::move(extras);
        m.destEmpties = std::move(destEmpties);
        m.cluster = std::move(cluster);
        m.privatizeIdx = std::move(privatizeIdx);
        claimed.insert(m.cluster.begin(), m.cluster.end());
        moveIdx.insert(idx);
        moves.push_back(std::move(m));
      }
      if (moves.empty())
        continue;

      SmallVector<PrivateIterRequest> requests;
      for (const Move &m : moves) {
        for (unsigned idx : m.privatizeIdx) {
          bool seen =
              llvm::any_of(requests, [&](const PrivateIterRequest &request) {
                return request.sharedIdx == idx &&
                       request.consumer == m.consumer;
              });
          if (!seen)
            requests.push_back({idx, m.consumer});
        }
      }
      SmallVector<PrivateIterBinding> bound;
      if (failed(bindPrivateIterArgs(forOp, requests, bound)))
        return failure();
      for (Move &m : moves) {
        for (const PrivateIterBinding &binding : bound)
          if (binding.consumer == m.consumer &&
              llvm::is_contained(m.privatizeIdx, binding.sharedIdx))
            m.bindings.push_back(binding);
      }

      SmallVector<Value> newReturns;
      for (auto [idx, retVal] : llvm::enumerate(ret.getOperands())) {
        if (!moveIdx.contains(idx))
          newReturns.push_back(retVal);
      }
      DenseSet<Value> alreadyReturned(newReturns.begin(), newReturns.end());
      SmallVector<Value> extrasToAdd;
      for (const Move &m : moves) {
        for (Value extra : m.extras) {
          if (!isa<ShapedType, MemRefType>(extra.getType()))
            continue;
          if (alreadyReturned.insert(extra).second)
            extrasToAdd.push_back(extra);
        }
      }
      newReturns.append(extrasToAdd.begin(), extrasToAdd.end());

      DenseSet<Operation *> leaveBehind;
      for (const Move &m : moves)
        leaveBehind.insert(m.cluster.begin(), m.cluster.end());
      SmallVector<Operation *> moved(leaveBehind.begin(), leaveBehind.end());
      dropReturnsDefinedByMovedOps(producer, moved, newReturns);

      for (const Move &m : moves) {
        Value scopeRes = producer.getResult(m.resIdx);
        scopeRes.replaceAllUsesWith(m.dest);
      }

      scope::ScopeOp newProducer =
          rebuildScopeLeavingOps(producer, newReturns, leaveBehind);

      for (const Move &m : moves) {
        Operation *insertBefore = m.landing;
        if (!insertBefore)
          insertBefore = consumerInsertPoint(m.consumer);

        DenseMap<Value, Value> clonedScalars;
        for (const PrivateIterBinding &binding : m.bindings)
          clonedScalars[forOp.getRegionIterArg(binding.sharedIdx)] =
              forOp.getRegionIterArg(binding.privateIdx);
        for (Value extra : m.extras) {
          if (isa<ShapedType, MemRefType>(extra.getType()))
            continue;
          cloneProducerScalar(extra, newProducer, insertBefore, clonedScalars);
        }
        remapClonedScalarOperands(clonedScalars, newReturns, newProducer);

        for (Operation *op : m.cluster) {
          for (OpOperand &operand : op->getOpOperands()) {
            if (llvm::is_contained(m.destEmpties, operand.get()))
              continue;
            if (auto it = clonedScalars.find(operand.get());
                it != clonedScalars.end())
              operand.set(it->second);
            else
              operand.set(
                  remapThroughReturns(operand.get(), newReturns, newProducer));
          }
        }

        OpBuilder builder(insertBefore);
        for (Operation *op : m.cluster) {
          for (OpOperand &operand : op->getOpOperands()) {
            if (!llvm::is_contained(m.destEmpties, operand.get()))
              continue;
            auto oldEmpty = operand.get().getDefiningOp<tensor::EmptyOp>();
            if (!oldEmpty)
              continue;
            SmallVector<Value> dyn;
            for (Value sz : oldEmpty.getDynamicSizes()) {
              if (auto it = clonedScalars.find(sz); it != clonedScalars.end())
                dyn.push_back(it->second);
              else
                dyn.push_back(remapThroughReturns(sz, newReturns, newProducer));
            }
            operand.set(builder.create<tensor::EmptyOp>(
                oldEmpty.getLoc(), oldEmpty.getType(), dyn));
          }
        }
        moveOpsBefore(m.cluster, insertBefore);
        for (Operation *op : m.cluster) {
          auto alloc = dyn_cast<memref::AllocOp>(op);
          if (!alloc)
            continue;
          erasePreloadLocalMark(alloc.getResult());
        }
      }

      // A CUBE consumer, or a later VECTOR, still needs the sunk value as
      // a scope result of the first consumer.
      DenseMap<Operation *, scope::ScopeOp> liveConsumer;
      for (Move &m : moves) {
        Operation *key = m.consumer.getOperation();
        scope::ScopeOp current = liveConsumer.lookup(key);
        if (!current)
          current = m.consumer;
        current = exportSunkValueToLaterUsers(current, m.dest, producer);
        // Iter-arg ops pulled along may still feed the loop yield.
        for (Operation *op : m.cluster) {
          for (Value result : op->getResults()) {
            if (result == m.dest)
              continue;
            current = exportSunkValueToLaterUsers(current, result, producer);
          }
        }
        liveConsumer[key] = current;
      }

      DenseSet<unsigned> installedPrivate;
      for (Move &m : moves) {
        Operation *key = m.consumer.getOperation();
        scope::ScopeOp current = liveConsumer.lookup(key);
        if (!current)
          current = m.consumer;
        for (const PrivateIterBinding &binding : m.bindings) {
          if (!installedPrivate.insert(binding.privateIdx).second)
            continue;
          FailureOr<scope::ScopeOp> advanced = installPrivateIterArgAdvance(
              forOp, current, newProducer, binding.sharedIdx,
              binding.privateIdx);
          if (failed(advanced))
            return failure();
          current = *advanced;
        }
        liveConsumer[key] = current;
      }

      producer.erase();

      if (failed(mlir::verify(forOp))) {
        forOp.emitError("verification failed after sinking dest tensor");
        return failure();
      }
      changed = true;
      break;
    }
    if (!changed)
      return success();
  }
  forOp.emitError("dest tensor sink did not reach a fixpoint");
  return failure();
}

static bool hasInterveningMmadScope(scope::ScopeOp producer,
                                    scope::ScopeOp consumer) {
  for (Operation *op = producer->getNextNode();
       op && op != consumer.getOperation(); op = op->getNextNode()) {
    auto scope = dyn_cast<scope::ScopeOp>(op);
    if (scope && scopeBlocksCopySink(scope))
      return true;
  }
  return false;
}

static scope::ScopeOp createVectorScopeBefore(scope::ScopeOp cube) {
  OpBuilder builder(cube);
  auto newScope = builder.create<scope::ScopeOp>(cube.getLoc(), TypeRange{});
  newScope.setNoInline(true);
  newScope->setAttr(
      hivm::kPipelinedLoopCoreTypeAttrName,
      hivm::TCoreTypeAttr::get(builder.getContext(), hivm::TCoreType::VECTOR));
  Block *body = builder.createBlock(&newScope.getRegion());
  builder.setInsertionPointToEnd(body);
  builder.create<scope::ReturnOp>(cube.getLoc());
  return newScope;
}

/// VECTOR immediately before `consumer`. Do not walk past an unused CUBE:
/// that would land in an earlier VECTOR and keep blocking that CUBE. If
/// the nearest sibling is the producer or a CUBE, insert a fresh VECTOR.
static scope::ScopeOp pickCopyChainDestScope(scope::ScopeOp producer,
                                             scope::ScopeOp consumer) {
  for (Operation *op = consumer->getPrevNode(); op; op = op->getPrevNode()) {
    auto scope = dyn_cast<scope::ScopeOp>(op);
    if (!scope)
      continue;
    if (!scopeBlocksCopySink(scope) && scope != producer)
      return scope;
    break;
  }
  return createVectorScopeBefore(consumer);
}

static bool isAllowedCopySliceOp(Operation *op) {
  if (isa<hivm::CopyOp, tensor::ExtractSliceOp, tensor::InsertSliceOp,
          func::CallOp>(op))
    return true;
  return isAllowedReturnedSliceOp(op);
}

static bool isLoopLevelCopyDest(hivm::CopyOp copy, scope::ScopeOp producer,
                                scf::ForOp forOp) {
  Value dest = copy.getDst();
  Operation *destDef = dest.getDefiningOp();
  if (destDef && producer->isAncestor(destDef))
    return false;
  if (auto toTensor = dest.getDefiningOp<bufferization::ToTensorOp>())
    return toTensor->getParentOp() == forOp.getOperation();
  if (!isa<MemRefType>(dest.getType()))
    return false;
  if (destDef)
    return destDef->getParentOp() == forOp.getOperation();
  auto ba = dyn_cast<BlockArgument>(dest);
  return ba && ba.getOwner() == forOp.getBody();
}

static bool tryAddToCopyCluster(Operation *op, scope::ScopeOp producer,
                                DenseSet<Operation *> &cluster,
                                SmallVector<Operation *> &order) {
  if (!op || cluster.contains(op) || !producer->isProperAncestor(op))
    return false;
  if (!isAllowedCopySliceOp(op))
    return false;
  DenseSet<Operation *> tentative(cluster);
  tentative.insert(op);
  if (!opExclusiveInCluster(op, producer, tentative))
    return false;
  cluster.insert(op);
  order.push_back(op);
  return true;
}

static bool addMemrefViewTreeToCopyCluster(Value memref,
                                           scope::ScopeOp producer,
                                           DenseSet<Operation *> &cluster,
                                           SmallVector<Operation *> &order) {
  return addMemrefViewTree(
      memref, producer, cluster, order, [&](Operation *op) {
        return tryAddToCopyCluster(op, producer, cluster, order);
      });
}

static bool collectExclusiveCopyCluster(hivm::CopyOp copy,
                                        scope::ScopeOp producer,
                                        SmallVector<Operation *> &clusterOps,
                                        SmallVector<Value> &destEmpties,
                                        SmallVector<Value> &extras) {
  DenseSet<Operation *> cluster;
  SmallVector<Operation *> order;
  cluster.insert(copy.getOperation());
  order.push_back(copy.getOperation());

  bool grew = true;
  while (grew) {
    grew = false;
    SmallVector<Operation *> current(order.begin(), order.end());
    for (Operation *op : current) {
      for (Value operand : op->getOperands()) {
        if (tryAddToCopyCluster(operand.getDefiningOp(), producer, cluster,
                                order))
          grew = true;
      }
      auto addMemrefUsers = [&](Value memref) {
        if (addMemrefViewTreeToCopyCluster(memref, producer, cluster, order))
          grew = true;
      };
      if (auto toTensor = dyn_cast<bufferization::ToTensorOp>(op))
        addMemrefUsers(toTensor->getOperand(0));
      if (auto load = dyn_cast<hivm::LoadOp>(op))
        addMemrefUsers(load.getDst());
      if (auto cpy = dyn_cast<hivm::CopyOp>(op))
        addMemrefUsers(cpy.getDst());
      if (auto dps = dyn_cast<DestinationStyleOpInterface>(op)) {
        for (Value init : dps.getDpsInits())
          addMemrefUsers(init);
      }
    }
  }

  for (Operation *op : order) {
    auto dps = dyn_cast<DestinationStyleOpInterface>(op);
    if (!dps)
      continue;
    for (Value init : dps.getDpsInits()) {
      if (!isa<RankedTensorType>(init.getType()))
        continue;
      if (!isProducerLocalEmpty(init, producer))
        continue;
      if (cluster.contains(init.getDefiningOp()))
        continue;
      if (!llvm::is_contained(destEmpties, init))
        destEmpties.push_back(init);
    }
  }

  for (Operation *op : order) {
    for (Value operand : op->getOperands()) {
      if (llvm::is_contained(destEmpties, operand))
        continue;
      Operation *def = operand.getDefiningOp();
      if (!def || !producer->isProperAncestor(def) || cluster.contains(def))
        continue;
      if (!llvm::is_contained(extras, operand))
        extras.push_back(operand);
    }
  }

  clusterOps = order;
  for (Operation *op : order) {
    for (Value res : op->getResults())
      collectMarks(res, clusterOps);
    auto cpy = dyn_cast<hivm::CopyOp>(op);
    if (!cpy)
      continue;
    for (Operation *user : cpy.getDst().getUsers()) {
      if (isa<annotation::MarkOp>(user) && producer->isProperAncestor(user))
        clusterOps.push_back(user);
    }
  }
  return !clusterOps.empty();
}

static bool isCopyDestViewUser(Operation *user) {
  return isViewLikeMemrefOp(user) ||
         isa<bufferization::ToTensorOp, bufferization::ToMemrefOp,
             tensor::ExtractSliceOp, tensor::InsertSliceOp,
             tensor::ExpandShapeOp, tensor::CollapseShapeOp>(user);
}

/// Unique later for-body scope that has an mmad reading `dest` (through
/// views / to_tensor / extract_slice). Marks and the producer copy itself
/// are ignored. Any later non-mmad consumer rejects the move.
static scope::ScopeOp uniqueLaterMmadUserScope(Value dest,
                                               scope::ScopeOp producer,
                                               scf::ForOp forOp) {
  DenseSet<scope::ScopeOp> found;
  DenseSet<Value> seen;
  SmallVector<Value> work = {dest};
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    for (Operation *user : v.getUsers()) {
      if (isa<annotation::MarkOp>(user))
        continue;
      if (auto copy = dyn_cast<hivm::CopyOp>(user)) {
        if (copy.getDst() == dest)
          continue;
      }
      if (isCopyDestViewUser(user)) {
        for (Value res : user->getResults())
          work.push_back(res);
        continue;
      }
      auto scope = enclosingForBodyScope(user, forOp);
      if (!scope || scope == producer)
        continue;
      if (!producer->isBeforeInBlock(scope))
        return nullptr;
      if (!isMmadLikeOp(user))
        return nullptr;
      found.insert(scope);
    }
  }
  if (found.size() != 1)
    return nullptr;
  return *found.begin();
}

static void moveEarlyToTensorsAfter(Value dest, scope::ScopeOp destScope) {
  SmallVector<Operation *> early;
  if (auto toTensor = dest.getDefiningOp<bufferization::ToTensorOp>()) {
    if (toTensor->getBlock() == destScope->getBlock() &&
        toTensor->isBeforeInBlock(destScope))
      early.push_back(toTensor);
  }
  for (Operation *user : dest.getUsers()) {
    auto toTensor = dyn_cast<bufferization::ToTensorOp>(user);
    if (!toTensor)
      continue;
    if (destScope->isAncestor(toTensor))
      continue;
    if (!toTensor->getBlock() || toTensor->getBlock() != destScope->getBlock())
      continue;
    if (!toTensor->isBeforeInBlock(destScope))
      continue;
    early.push_back(toTensor);
  }
  llvm::sort(early,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  for (Operation *op : llvm::reverse(early))
    op->moveAfter(destScope);
}

/// Clone a producer-local scalar (index / i1 / arith) and its scalar deps
/// into `destScope`. CreatePreload cannot rematerialize those types as
/// scope results (`Unhandled scope result case`), so they must not be
/// forwarded through `scope.return`.
///
/// A scalar `memref.load` may read a producer-local view
/// (`reinterpret_cast` / `subview` / `cast`). Those views often stay in
/// the producer because another load still uses them, so they cannot
/// join the dest-sink cluster. Clone the view chain too: its memref root
/// is a function arg or loop alloc that already dominates the consumer,
/// and its index operands are cloned as scalars. Do not clone allocs.
static bool shouldCloneProducerValue(Value v, Operation *def,
                                     scope::ScopeOp producer) {
  if (!def || !producer->isProperAncestor(def))
    return false;
  // MemRefType is a ShapedType; check views before the tensor early-out.
  if (isa<MemRefType>(v.getType()))
    return isViewLikeMemrefOp(def);
  if (isa<ShapedType>(v.getType()))
    return false;
  return true;
}

static Value cloneProducerScalar(Value v, scope::ScopeOp producer,
                                 Operation *insertBefore,
                                 DenseMap<Value, Value> &cloned) {
  if (auto it = cloned.find(v); it != cloned.end())
    return it->second;
  Operation *def = v.getDefiningOp();
  if (!shouldCloneProducerValue(v, def, producer))
    return v;
  IRMapping mapping;
  for (Value operand : def->getOperands()) {
    Value mapped = cloneProducerScalar(operand, producer, insertBefore, cloned);
    if (mapped != operand)
      mapping.map(operand, mapped);
  }
  OpBuilder builder(insertBefore);
  Operation *copy = builder.clone(*def, mapping);
  if (copy->getNumResults() == 0)
    return v;
  cloned[v] = copy->getResult(0);
  return copy->getResult(0);
}

/// A cloned scalar (`memref.load` / `tensor.extract`) may still read a
/// producer-local tensor or leftover memref. Those cannot be rematerialized
/// as views, so they must ride `scope.return` and be remapped afterwards.
static void collectForwardedCloneDeps(Value v, scope::ScopeOp producer,
                                      SmallVector<Value> &extras) {
  DenseSet<Value> seen;
  SmallVector<Value> work = {v};
  while (!work.empty()) {
    Value cur = work.pop_back_val();
    if (!seen.insert(cur).second)
      continue;
    Operation *def = cur.getDefiningOp();
    if (!def || !producer->isProperAncestor(def))
      continue;
    if (isa<MemRefType>(cur.getType())) {
      if (isViewLikeMemrefOp(def)) {
        work.append(def->operand_begin(), def->operand_end());
        continue;
      }
      if (!llvm::is_contained(extras, cur))
        extras.push_back(cur);
      continue;
    }
    if (isa<ShapedType>(cur.getType())) {
      if (!llvm::is_contained(extras, cur))
        extras.push_back(cur);
      continue;
    }
    work.append(def->operand_begin(), def->operand_end());
  }
}

static void collectForwardedDepsForScalarExtras(scope::ScopeOp producer,
                                                SmallVector<Value> &extras) {
  SmallVector<Value> scalars;
  for (Value extra : extras) {
    if (!isa<ShapedType, MemRefType>(extra.getType()))
      scalars.push_back(extra);
  }
  for (Value scalar : scalars)
    collectForwardedCloneDeps(scalar, producer, extras);
}

static void remapClonedScalarOperands(const DenseMap<Value, Value> &cloned,
                                      ArrayRef<Value> newReturns,
                                      scope::ScopeOp newProducer) {
  for (auto &entry : cloned) {
    Operation *copy = entry.second.getDefiningOp();
    if (!copy)
      continue;
    for (OpOperand &operand : copy->getOpOperands()) {
      operand.set(remapThroughReturns(operand.get(), newReturns, newProducer));
    }
  }
}

/// True when the sink chain carries no work besides the copy itself: no
/// MTE2 load, no vector computation and no call. Sinking such a lone copy
/// past unused mmad scopes only relocates the DMA, so the move is abandoned.
static bool clusterHasOnlyCopy(ArrayRef<Operation *> cluster) {
  return llvm::all_of(cluster, [](Operation *op) {
    if (isa<hivm::CopyOp, annotation::MarkOp>(op))
      return true;
    if (isa<func::CallOp>(op))
      return false;
    return !op->getDialect() || op->getDialect()->getNamespace() != "hivm";
  });
}

/// Move a load→VF→hir.copy chain past unused mmad scopes so the copy sits
/// in the VECTOR immediately before the mmad that actually reads it.
/// A chain that holds nothing but the copy is left in place.
static LogicalResult sinkCopyChainPastUnusedMmad(scf::ForOp &forOp) {
  for (int iter = 0; iter < 32; ++iter) {
    SmallVector<scope::ScopeOp> scopes;
    for (Operation &op : *forOp.getBody()) {
      if (auto scope = dyn_cast<scope::ScopeOp>(&op))
        scopes.push_back(scope);
    }

    bool changed = false;
    for (scope::ScopeOp producer : scopes) {
      if (!producer->getBlock() || scopeBlocksCopySink(producer))
        continue;
      auto ret = dyn_cast<scope::ReturnOp>(
          producer.getRegion().front().getTerminator());
      if (!ret)
        continue;

      SmallVector<hivm::CopyOp> copies;
      producer.walk([&](hivm::CopyOp op) { copies.push_back(op); });

      hivm::CopyOp copy;
      scope::ScopeOp consumer;
      SmallVector<Operation *> cluster;
      SmallVector<Value> destEmpties;
      SmallVector<Value> extras;
      for (hivm::CopyOp candidate : copies) {
        if (!isLoopLevelCopyDest(candidate, producer, forOp))
          continue;
        auto later =
            uniqueLaterMmadUserScope(candidate.getDst(), producer, forOp);
        if (!later || !scopeHasMmad(later))
          continue;
        if (!hasInterveningMmadScope(producer, later))
          continue;
        SmallVector<Operation *> candidateCluster;
        SmallVector<Value> candidateEmpties;
        SmallVector<Value> candidateExtras;
        if (!collectExclusiveCopyCluster(candidate, producer, candidateCluster,
                                         candidateEmpties, candidateExtras))
          continue;
        if (clusterHasOnlyCopy(candidateCluster))
          continue;
        copy = candidate;
        consumer = later;
        cluster = std::move(candidateCluster);
        destEmpties = std::move(candidateEmpties);
        extras = std::move(candidateExtras);
        break;
      }
      if (!copy)
        continue;

      Value dest = copy.getDst();
      scope::ScopeOp destScope = pickCopyChainDestScope(producer, consumer);
      if (!destScope || destScope == producer)
        continue;

      collectForwardedDepsForScalarExtras(producer, extras);
      SmallVector<unsigned> privatizeIdx;
      if (!adoptIterationOpsForCrossStageSink(cluster, extras, producer,
                                              destScope, forOp, privatizeIdx))
        continue;
      SmallVector<PrivateIterRequest> requests;
      for (unsigned idx : privatizeIdx)
        requests.push_back({idx, destScope});
      SmallVector<PrivateIterBinding> bindings;
      if (failed(bindPrivateIterArgs(forOp, requests, bindings)))
        return failure();

      SmallVector<Value> newReturns(ret.getOperands().begin(),
                                    ret.getOperands().end());
      DenseSet<Value> alreadyReturned(newReturns.begin(), newReturns.end());
      SmallVector<Value> scalarExtras;
      for (Value extra : extras) {
        if (isa<ShapedType, MemRefType>(extra.getType())) {
          if (alreadyReturned.insert(extra).second)
            newReturns.push_back(extra);
        } else {
          scalarExtras.push_back(extra);
        }
      }

      DenseSet<Operation *> leaveBehind(cluster.begin(), cluster.end());
      dropReturnsDefinedByMovedOps(producer, cluster, newReturns);
      scope::ScopeOp newProducer =
          rebuildScopeLeavingOps(producer, newReturns, leaveBehind);

      Operation *insertBefore = destScope.getRegion().front().getTerminator();
      DenseMap<Value, Value> clonedScalars;
      for (const PrivateIterBinding &binding : bindings)
        clonedScalars[forOp.getRegionIterArg(binding.sharedIdx)] =
            forOp.getRegionIterArg(binding.privateIdx);
      for (Value extra : scalarExtras)
        cloneProducerScalar(extra, newProducer, insertBefore, clonedScalars);
      remapClonedScalarOperands(clonedScalars, newReturns, newProducer);

      for (Operation *op : cluster) {
        for (OpOperand &operand : op->getOpOperands()) {
          if (llvm::is_contained(destEmpties, operand.get()))
            continue;
          if (auto it = clonedScalars.find(operand.get());
              it != clonedScalars.end())
            operand.set(it->second);
          else
            operand.set(
                remapThroughReturns(operand.get(), newReturns, newProducer));
        }
      }

      OpBuilder builder(insertBefore);
      for (Operation *op : cluster) {
        for (OpOperand &operand : op->getOpOperands()) {
          if (!llvm::is_contained(destEmpties, operand.get()))
            continue;
          auto oldEmpty = operand.get().getDefiningOp<tensor::EmptyOp>();
          if (!oldEmpty)
            continue;
          SmallVector<Value> dyn;
          for (Value sz : oldEmpty.getDynamicSizes()) {
            if (auto it = clonedScalars.find(sz); it != clonedScalars.end())
              dyn.push_back(it->second);
            else
              dyn.push_back(remapThroughReturns(sz, newReturns, newProducer));
          }
          operand.set(builder.create<tensor::EmptyOp>(oldEmpty.getLoc(),
                                                      oldEmpty.getType(), dyn));
        }
      }
      moveOpsBefore(cluster, insertBefore);
      scope::ScopeOp exportedScope = destScope;
      for (Operation *op : cluster)
        for (Value result : op->getResults())
          exportedScope =
              exportSunkValueToLaterUsers(exportedScope, result, producer);
      for (const PrivateIterBinding &binding : bindings) {
        FailureOr<scope::ScopeOp> advanced =
            installPrivateIterArgAdvance(forOp, exportedScope, newProducer,
                                         binding.sharedIdx, binding.privateIdx);
        if (failed(advanced))
          return failure();
        exportedScope = *advanced;
      }
      producer.erase();
      moveEarlyToTensorsAfter(dest, exportedScope);

      if (failed(mlir::verify(forOp))) {
        forOp.emitError("verification failed after sinking copy chain");
        return failure();
      }
      changed = true;
      break;
    }
    if (!changed)
      return success();
  }
  forOp.emitError("copy-chain sink did not reach a fixpoint");
  return failure();
}

/// Walk marks and memref views to the unique for-body scope that actually
/// consumes `alloc`. View ops (subview / reshape / cast) in the loop body
/// are treated as part of the alloc, not as an outside use.
static std::optional<std::pair<scope::ScopeOp, SmallVector<Operation *>>>
uniqueAllocUserScope(Value alloc, scf::ForOp forOp) {
  DenseSet<scope::ScopeOp> scopes;
  SmallVector<Operation *> views;
  DenseSet<Operation *> seen;
  SmallVector<Operation *> work(alloc.getUsers().begin(),
                                alloc.getUsers().end());
  while (!work.empty()) {
    Operation *user = work.pop_back_val();
    if (!seen.insert(user).second)
      continue;
    if (isa<annotation::MarkOp>(user))
      continue;
    if (isa<scope::ReturnOp, scf::YieldOp>(user))
      return std::nullopt;
    if (isViewLikeMemrefOp(user)) {
      views.push_back(user);
      for (Operation *next : user->getUsers())
        work.push_back(next);
      continue;
    }
    auto scope = enclosingForBodyScope(user, forOp);
    if (!scope)
      return std::nullopt;
    scopes.insert(scope);
  }
  if (scopes.size() != 1)
    return std::nullopt;
  return std::make_pair(*scopes.begin(), std::move(views));
}

/// `multi_buffer=1` + `preload_local_buffer` allocs whose only non-mark
/// (and non-view) users sit in one scope become ordinary scope-private
/// buffers: delete those two marks and, if the alloc still lives in the
/// parent loop body, move it (and its view chain) next to the first use.
/// TCB / tiling marks stay. `multi_buffer > 1` stays at loop scope so
/// PlanMemory can still rotate slots across iterations.
/// This stays on SinkExclusivePreloadWork. MarkMultiBuffer does not sink
/// these allocs or strip the marks.
static void sinkSingleSlotPreloadAllocs(scf::ForOp forOp) {
  SmallVector<memref::AllocOp> allocs;
  forOp.walk([&](memref::AllocOp alloc) {
    Value v = alloc.getResult();
    if (!isSinkablePreloadMemref(v) || !isSingleSlotPreloadLocal(v))
      return;
    if (llvm::any_of(v.getUsers(), [](Operation *user) {
          return isa<scope::ReturnOp, scf::YieldOp>(user);
        }))
      return;
    allocs.push_back(alloc);
  });

  for (memref::AllocOp alloc : allocs) {
    auto target = uniqueAllocUserScope(alloc, forOp);
    if (!target)
      continue;

    scope::ScopeOp scope = target->first;
    ArrayRef<Operation *> views = target->second;
    if (!scope->isAncestor(alloc.getOperation())) {
      Operation *insertBefore = firstUseInScope(alloc, scope);
      for (Operation *view : views) {
        if (insertBefore)
          break;
        insertBefore = firstUseInScope(view->getResult(0), scope);
      }
      if (!insertBefore)
        insertBefore = consumerInsertPoint(scope);
      SmallVector<Operation *> cluster;
      cluster.push_back(alloc.getOperation());
      collectMarks(alloc, cluster);
      for (Operation *view : views) {
        if (!scope->isAncestor(view))
          cluster.push_back(view);
      }
      moveOpsBefore(cluster, insertBefore);
    }
    eraseSingleSlotPreloadMarks(alloc);
  }
}

static LogicalResult sinkPreloadLocalAllocs(scf::ForOp forOp) {
  sinkSingleSlotPreloadAllocs(forOp);
  return success();
}

static constexpr llvm::StringLiteral kIndependentPreloadPrefixAttr =
    "hivm.independent_preload_prefix";

static bool isVectorPreloadScope(scope::ScopeOp scope) {
  return getScopePreloadNum(scope).has_value() &&
         getScopeCoreType(scope) == hivm::TCoreType::VECTOR;
}

/// Sibling scope in `scope`'s block that contains `user`, if any.
static scope::ScopeOp siblingScopeOf(Operation *user, scope::ScopeOp scope) {
  for (Operation *parent = user->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (parent->getBlock() != scope->getBlock())
      continue;
    return dyn_cast<scope::ScopeOp>(parent);
  }
  return nullptr;
}

/// True when every user of `op` is consumed by `scope` itself, by `cube`, or
/// by a sibling that still sits before `cube`. A use after that first cube
/// belongs to a later consumer and must stay in `scope`.
static bool consumedBeforeOrByCube(Operation *op, scope::ScopeOp scope,
                                   scope::ScopeOp cube) {
  for (Value result : op->getResults()) {
    for (Operation *user : result.getUsers()) {
      if (scope->isAncestor(user))
        continue;
      scope::ScopeOp userScope = siblingScopeOf(user, scope);
      if (!userScope)
        return false;
      if (userScope == cube)
        continue;
      if (!userScope->isBeforeInBlock(cube))
        return false;
    }
  }
  return true;
}

static Value traceMemrefRoot(Value v) {
  while (Operation *def = v.getDefiningOp()) {
    if (auto sub = dyn_cast<memref::SubViewOp>(def)) {
      v = sub.getSource();
      continue;
    }
    if (auto exp = dyn_cast<memref::ExpandShapeOp>(def)) {
      v = exp.getSrc();
      continue;
    }
    if (auto col = dyn_cast<memref::CollapseShapeOp>(def)) {
      v = col.getSrc();
      continue;
    }
    if (auto cast = dyn_cast<memref::CastOp>(def)) {
      v = cast.getSource();
      continue;
    }
    if (auto rcast = dyn_cast<memref::ReinterpretCastOp>(def)) {
      v = rcast.getSource();
      continue;
    }
    if (auto mcast = dyn_cast<memref::MemorySpaceCastOp>(def)) {
      v = mcast.getSource();
      continue;
    }
    break;
  }
  return v;
}

/// True when an earlier sibling scope reads or writes this memref (through
/// views). Cube fixpipe into a UB alloc, then `to_tensor` between scopes, is
/// the usual way a vector scope observes the previous scope.
static bool
memrefTouchedByEarlierScope(Value memref,
                            const DenseSet<scope::ScopeOp> &earlier) {
  Value root = traceMemrefRoot(memref);
  SmallVector<Operation *> work(root.getUsers().begin(), root.getUsers().end());
  DenseSet<Operation *> seen;
  while (!work.empty()) {
    Operation *user = work.pop_back_val();
    if (!seen.insert(user).second)
      continue;
    if (isViewLikeMemrefOp(user) || isa<annotation::MarkOp>(user) ||
        isa<memref::MemorySpaceCastOp>(user)) {
      for (Value res : user->getResults())
        for (Operation *next : res.getUsers())
          work.push_back(next);
      continue;
    }
    for (scope::ScopeOp scope : earlier)
      if (scope->isProperAncestor(user))
        return true;
  }
  return false;
}

static bool definedByEarlierScope(Value v, scope::ScopeOp current,
                                  const DenseSet<scope::ScopeOp> &earlier,
                                  DenseSet<Value> &seen) {
  if (!seen.insert(v).second)
    return false;
  if (auto result = dyn_cast<OpResult>(v)) {
    if (auto scope = dyn_cast<scope::ScopeOp>(result.getOwner()))
      if (earlier.contains(scope))
        return true;
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  for (scope::ScopeOp scope : earlier)
    if (scope->isProperAncestor(def))
      return true;
  if (current->isProperAncestor(def))
    return false;
  if (isa<MemRefType>(v.getType()) && memrefTouchedByEarlierScope(v, earlier))
    return true;
  if (auto toTensor = dyn_cast<bufferization::ToTensorOp>(def)) {
    if (memrefTouchedByEarlierScope(toTensor->getOperand(0), earlier))
      return true;
  }
  for (Value operand : def->getOperands())
    if (definedByEarlierScope(operand, current, earlier, seen))
      return true;
  return false;
}

static Operation *topLevelInScope(Operation *op, scope::ScopeOp scope) {
  while (op && op->getParentOp() != scope.getOperation())
    op = op->getParentOp();
  return op;
}

static bool opDependsOnEarlier(Operation *op, scope::ScopeOp scope,
                               const DenseSet<scope::ScopeOp> &earlier,
                               const DenseSet<Operation *> &dependentTops) {
  bool bad = false;
  op->walk([&](Operation *inner) {
    if (bad)
      return WalkResult::interrupt();
    for (Value operand : inner->getOperands()) {
      DenseSet<Value> seen;
      if (definedByEarlierScope(operand, scope, earlier, seen)) {
        bad = true;
        return WalkResult::interrupt();
      }
      Operation *def = operand.getDefiningOp();
      if (!def || !scope->isProperAncestor(def))
        continue;
      Operation *top = topLevelInScope(def, scope);
      if (top && dependentTops.contains(top)) {
        bad = true;
        return WalkResult::interrupt();
      }
    }
    return WalkResult::advance();
  });
  return bad;
}

static bool isHoistableWork(Operation *op) {
  if (isa<func::CallOp, bufferization::ToTensorOp>(op))
    return true;
  return op->getDialect() && op->getDialect()->getNamespace() == "hivm";
}

/// A bare destination buffer: no operands, so the dependence scan always calls
/// it independent even when the only reader is a DPS op that stays behind.
static bool isBareDestination(Operation *op) {
  return isa<tensor::EmptyOp, bufferization::AllocTensorOp, memref::AllocOp,
             memref::AllocaOp>(op);
}

/// A result escapes when any user stays outside the extracted operations.
static bool usedOutsidePrefix(Value value, scope::ScopeOp scope,
                              const DenseSet<Operation *> &prefix) {
  return llvm::any_of(value.getUsers(), [&](Operation *user) {
    return !prefix.contains(topLevelInScope(user, scope));
  });
}

static SmallVector<Value> collectPrefixResults(scope::ScopeOp scope,
                                               ArrayRef<Operation *> ops) {
  DenseSet<Operation *> prefix(ops.begin(), ops.end());
  SmallVector<Value> results;
  for (Operation *op : ops)
    for (Value value : op->getResults())
      if (usedOutsidePrefix(value, scope, prefix))
        results.push_back(value);
  return results;
}

/// CreatePreload's skip branch can rebuild a scope result only when it is a
/// shaped value (bufferized before that pass), a pointer cast, or an `arith`
/// op whose operands are likewise rebuildable. `affine.apply` index results
/// are none of those and hit `Unhandled scope result case`.
static bool scalarChainRematerializable(Value v, scope::ScopeOp scope,
                                        DenseSet<Value> &seen) {
  if (isa<ShapedType>(v.getType()))
    return true;
  Operation *def = v.getDefiningOp();
  if (!def || !scope->isProperAncestor(def))
    return true;
  if (!seen.insert(v).second)
    return true;
  bool remat =
      isa<hivm::PointerCastOp>(def) ||
      (def->getDialect() && isa<arith::ArithDialect>(def->getDialect()));
  if (!remat)
    return false;
  return llvm::all_of(def->getOperands(), [&](Value operand) {
    return scalarChainRematerializable(operand, scope, seen);
  });
}

/// Keep memref exports, unsupported scalars, and their consumers in the
/// original scope. Prune to a fixed point: dropping an operation can leave a
/// retained user without its definition, or make another scalar escape the
/// prefix. Unused destination allocations also stay with the consumer so stride
/// alignment still sees the allocation rather than a scope result.
static void prunePreloadPrefix(SmallVectorImpl<Operation *> &ops,
                               scope::ScopeOp scope) {
  DenseSet<Operation *> prefix(ops.begin(), ops.end());
  bool changed;
  do {
    changed = false;
    for (Operation *op : ops) {
      if (!prefix.contains(op))
        continue;
      WalkResult dependencies = op->walk([&](Operation *inner) {
        for (Value operand : inner->getOperands()) {
          Operation *def = topLevelInScope(operand.getDefiningOp(), scope);
          if (def && !prefix.contains(def))
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
      bool unusedDestination =
          isBareDestination(op) &&
          llvm::none_of(op->getUsers(), [&](Operation *user) {
            Operation *top = topLevelInScope(user, scope);
            return top != op && prefix.contains(top);
          });
      bool unsafeExport = llvm::any_of(op->getResults(), [&](Value value) {
        if (!usedOutsidePrefix(value, scope, prefix))
          return false;
        DenseSet<Value> seen;
        return isa<BaseMemRefType>(value.getType()) ||
               !scalarChainRematerializable(value, scope, seen);
      });
      if (dependencies.wasInterrupted() || unusedDestination || unsafeExport) {
        prefix.erase(op);
        changed = true;
      }
    }
  } while (changed);
  llvm::erase_if(ops, [&](Operation *op) { return !prefix.contains(op); });
}

/// Preserve an extracted prefix as a separate scope through outlining.
static void extractPreloadPrefix(scope::ScopeOp scope,
                                 ArrayRef<Operation *> independent,
                                 ValueRange exported) {
  OpBuilder builder(scope);
  SmallVector<Type> types;
  for (Value v : exported)
    types.push_back(v.getType());
  auto newScope = builder.create<scope::ScopeOp>(scope.getLoc(), types);
  newScope->setAttrs(scope->getAttrDictionary());
  newScope->setAttr(kIndependentPreloadPrefixAttr, builder.getUnitAttr());
  newScope.setNoInline(true);
  Block *newBody = builder.createBlock(&newScope.getRegion());
  for (Operation *op : independent)
    op->moveBefore(newBody, newBody->end());
  builder.setInsertionPointToEnd(newBody);
  builder.create<scope::ReturnOp>(scope.getLoc(), exported);
  for (auto [val, res] : llvm::zip(exported, newScope.getResults())) {
    val.replaceUsesWithIf(res, [&](OpOperand &use) {
      return !newScope->isProperAncestor(use.getOwner());
    });
  }
}

/// Move ops that do not use an earlier sibling scope into a new scope placed
/// immediately before `scope`, with the same preload_num. Ops that use the
/// earlier scope stay. Only ops consumed by this scope, or by a sibling at
/// or before the first subsequent CUBE scope, are split out. A VECTOR scope
/// with no later cube is left whole. MergeSamePreloadScopes must not fold
/// the new scope back; it is marked `hivm.independent_preload_prefix`.
static void
hoistIndependentOpsInScope(scope::ScopeOp scope,
                           const DenseSet<scope::ScopeOp> &earlier) {
  if (!isVectorPreloadScope(scope) ||
      scope->hasAttr(kIndependentPreloadPrefixAttr))
    return;
  scope::ScopeOp cube = firstLaterCubeScope(scope);
  if (!cube)
    return;
  Block &body = scope.getRegion().front();
  Operation *terminator = body.getTerminator();

  DenseSet<Operation *> dependent;
  bool grew = true;
  while (grew) {
    grew = false;
    for (Operation &op : body) {
      if (&op == terminator || dependent.contains(&op))
        continue;
      if (!opDependsOnEarlier(&op, scope, earlier, dependent))
        continue;
      dependent.insert(&op);
      grew = true;
    }
  }

  SmallVector<Operation *> independent;
  for (Operation &op : body) {
    if (&op == terminator || dependent.contains(&op))
      continue;
    independent.push_back(&op);
  }
  llvm::erase_if(independent, [&](Operation *op) {
    return !consumedBeforeOrByCube(op, scope, cube);
  });
  prunePreloadPrefix(independent, scope);
  if (independent.empty() || dependent.empty())
    return;
  DenseSet<Operation *> dropped;
  DenseSet<Operation *> visited;
  for (Operation *root : independent) {
    if (visited.contains(root))
      continue;
    SmallVector<Operation *> comp;
    SmallVector<Operation *> stack;
    stack.push_back(root);
    while (!stack.empty()) {
      Operation *op = stack.pop_back_val();
      if (!visited.insert(op).second)
        continue;
      comp.push_back(op);
      auto enqueue = [&](Operation *other) {
        if (other && llvm::is_contained(independent, other) &&
            !visited.contains(other))
          stack.push_back(other);
      };
      op->walk([&](Operation *inner) {
        for (Value operand : inner->getOperands())
          enqueue(topLevelInScope(operand.getDefiningOp(), scope));
      });
      for (Value result : op->getResults())
        for (Operation *user : result.getUsers())
          enqueue(topLevelInScope(user, scope));
    }
    unsigned chainCount = 0;
    for (Operation *op : comp)
      op->walk([&](Operation *inner) {
        if (isHoistableWork(inner))
          ++chainCount;
      });
    if (chainCount < 3)
      for (Operation *op : comp)
        dropped.insert(op);
  }
  if (!dropped.empty())
    llvm::erase_if(independent,
                   [&](Operation *op) { return dropped.contains(op); });
  if (independent.empty())
    return;

  extractPreloadPrefix(scope, independent,
                       collectPrefixResults(scope, independent));
}

static void hoistIndependentPreloadWork(scf::ForOp forOp) {
  SmallVector<scope::ScopeOp> scopes;
  for (Operation &op : *forOp.getBody()) {
    if (auto scope = dyn_cast<scope::ScopeOp>(&op))
      scopes.push_back(scope);
  }
  for (scope::ScopeOp scope : scopes) {
    DenseSet<scope::ScopeOp> earlier;
    for (Operation *prev = scope->getPrevNode(); prev;
         prev = prev->getPrevNode()) {
      if (auto earlierScope = dyn_cast<scope::ScopeOp>(prev))
        earlier.insert(earlierScope);
    }
    hoistIndependentOpsInScope(scope, earlier);
  }
}

struct SinkExclusivePreloadWorkPass
    : public impl::SinkExclusivePreloadWorkBase<SinkExclusivePreloadWorkPass> {
  using Base = impl::SinkExclusivePreloadWorkBase<SinkExclusivePreloadWorkPass>;
  using Base::Base;
  void runOnOperation() override;
};

/// True after SplitMixKernel cloned the MIX function into `_mix_aic` /
/// `_mix_aiv`. Dest-sink on those copies (or the mix backup) is not
/// isomorphic, so GSS cannot map mix-side sync onto cube anchors.
static bool isSplitMixModule(ModuleOp moduleOp) {
  for (auto funcOp : moduleOp.getOps<func::FuncOp>()) {
    if (hivm::hasMixFuncSuffix(funcOp.getName()))
      return true;
  }
  return false;
}

static bool dominatesOp(Operation *def, Operation *user) {
  if (def->getBlock() == user->getBlock())
    return def->isBeforeInBlock(user);
  Operation *parent = user->getParentOp();
  if (!parent)
    return false;
  if (def->getBlock() == parent->getBlock())
    return def->isBeforeInBlock(parent);
  return dominatesOp(def, parent);
}

/// Follow scope results back to the value the scope actually returns, so a
/// matmul that reads a left matrix through an earlier scope matches the
/// matmul that produced that matrix inside the scope.
static Value traceThroughScopeResults(Value v) {
  DenseSet<Value> seen;
  while (Operation *def = v.getDefiningOp()) {
    if (!seen.insert(v).second)
      break;
    auto scope = dyn_cast<scope::ScopeOp>(def);
    if (!scope)
      break;
    auto ret =
        dyn_cast<scope::ReturnOp>(scope.getRegion().front().getTerminator());
    if (!ret)
      break;
    auto result = dyn_cast<OpResult>(v);
    if (!result || result.getResultNumber() >= ret->getNumOperands())
      break;
    v = ret->getOperand(result.getResultNumber());
  }
  return v;
}

/// Identity of a matmul's left matrix: the memref behind a `to_tensor`, or
/// the SSA value itself when the matrix is not buffer-backed.
static Value leftMatrixIdentity(Value v) {
  v = traceThroughScopeResults(v);
  auto toTensor = v.getDefiningOp<bufferization::ToTensorOp>();
  if (!toTensor)
    return v;
  return traceMemrefRoot(toTensor->getOperand(0));
}

/// Outermost op that still sits directly in `loop`'s body and contains `op`.
static Operation *outermostInLoop(Operation *op, scf::ForOp loop) {
  if (!op || !loop->isAncestor(op))
    return nullptr;
  while (op->getParentOp() != loop)
    op = op->getParentOp();
  return op;
}

/// The loop-body op that should be treated as the end of this matmul: its
/// fixpipe when that fixpipe is a later sibling container, otherwise the
/// matmul's own container.
static Operation *matmulEndInLoop(hivm::MmadL1Op mmad, scf::ForOp loop) {
  Operation *end = outermostInLoop(mmad, loop);
  for (Operation *user : mmad->getUsers()) {
    if (!isa<hivm::FixpipeOp>(user))
      continue;
    Operation *userTop = outermostInLoop(user, loop);
    if (userTop && end && userTop->getBlock() == end->getBlock() &&
        end->isBeforeInBlock(userTop))
      end = userTop;
  }
  return end;
}

/// Move a later `mmadL1` that reads the same left matrix as an earlier one
/// up to that earlier matmul. Containers are the ops directly in the loop
/// body, so a matmul wrapped in a scope moves together with that scope.
/// The later matmul stays put when an operand it needs is produced by
/// something that has to remain between them.
static void clusterSharedLeftMatrixMads(scf::ForOp loop) {
  bool moved = true;
  while (moved) {
    moved = false;
    SmallVector<hivm::MmadL1Op> mmads;
    loop.walk([&](hivm::MmadL1Op mmad) { mmads.push_back(mmad); });

    for (size_t i = 0; i < mmads.size() && !moved; ++i) {
      hivm::MmadL1Op first = mmads[i];
      Operation *anchor = matmulEndInLoop(first, loop);
      if (!anchor)
        continue;
      for (size_t j = i + 1; j < mmads.size() && !moved; ++j) {
        hivm::MmadL1Op second = mmads[j];
        if (leftMatrixIdentity(second.getA()) !=
            leftMatrixIdentity(first.getA()))
          continue;
        Operation *secondMmadTop = outermostInLoop(second, loop);
        Operation *secondEnd = matmulEndInLoop(second, loop);
        if (!secondMmadTop || !secondEnd ||
            secondEnd->getBlock() != anchor->getBlock() ||
            !anchor->isBeforeInBlock(secondMmadTop))
          continue;

        DenseSet<Operation *> cluster;
        cluster.insert(secondMmadTop);
        cluster.insert(secondEnd);
        bool grew = true;
        while (grew) {
          grew = false;
          SmallVector<Operation *> snapshot(cluster.begin(), cluster.end());
          for (Operation *root : snapshot) {
            root->walk([&](Operation *op) {
              for (Value operand : op->getOperands()) {
                Operation *def = operand.getDefiningOp();
                if (!def)
                  continue;
                Operation *defTop = outermostInLoop(def, loop);
                if (!defTop || cluster.contains(defTop) ||
                    defTop->getBlock() != anchor->getBlock())
                  continue;
                if (anchor->isBeforeInBlock(defTop) &&
                    (defTop == secondEnd ||
                     defTop->isBeforeInBlock(secondEnd))) {
                  cluster.insert(defTop);
                  grew = true;
                }
              }
            });
          }
        }

        bool stuck = false;
        for (Operation *root : cluster) {
          root->walk([&](Operation *op) {
            if (stuck)
              return;
            for (Value operand : op->getOperands()) {
              Operation *def = operand.getDefiningOp();
              if (!def || root->isAncestor(def))
                continue;
              Operation *defTop = outermostInLoop(def, loop);
              if (defTop && cluster.contains(defTop))
                continue;
              if (def == anchor || anchor->isAncestor(def))
                continue;
              if (!dominatesOp(def, anchor))
                stuck = true;
            }
          });
          if (stuck)
            break;
        }
        if (stuck)
          continue;

        bool alreadyTogether = true;
        for (Operation *op = anchor->getNextNode(); op && op != secondMmadTop;
             op = op->getNextNode()) {
          if (!cluster.contains(op)) {
            alreadyTogether = false;
            break;
          }
        }
        if (alreadyTogether)
          continue;

        SmallVector<Operation *> ordered(cluster.begin(), cluster.end());
        llvm::sort(ordered, [](Operation *a, Operation *b) {
          return a->isBeforeInBlock(b);
        });
        Operation *ip = anchor;
        for (Operation *op : ordered) {
          op->moveAfter(ip);
          ip = op;
        }
        moved = true;
      }
    }
  }
}

/// Tensor views of mutable buffers cannot be delayed across another scope.
static bool isCopyTailValue(Value value,
                            const DenseSet<Value> &overwrittenArgs = {}) {
  while (true) {
    value = traceThroughScopeResults(value);
    if (overwrittenArgs.contains(value))
      return false;
    Operation *def = value.getDefiningOp();
    if (!def)
      return !isa<BaseMemRefType>(value.getType());
    if (isa<bufferization::ToTensorOp>(def) ||
        isa<BaseMemRefType>(value.getType()))
      return false;
    if (auto op = dyn_cast<tensor::ExpandShapeOp>(def))
      value = op.getSrc();
    else if (auto op = dyn_cast<tensor::CollapseShapeOp>(def))
      value = op.getSrc();
    else if (auto op = dyn_cast<tensor::ExtractSliceOp>(def))
      value = op.getSource();
    else if (auto op = dyn_cast<tensor::CastOp>(def))
      value = op.getSource();
    else if (auto op = dyn_cast<hivm::BitcastOp>(def))
      value = op.getSrc();
    else
      return true;
  }
}

static SmallVector<Operation *> getPreloadCopies(scope::ScopeOp scope) {
  SmallVector<Operation *> copies;
  for (Operation &op : scope.getRegion().front()) {
    auto copy = dyn_cast<hivm::CopyOp>(&op);
    if (!copy || !copy->hasAttr(hivm::kInsertedCopyAttr::name))
      continue;
    auto space = hivm::GetBufferSpaceAttr(copy.getDst());
    if (space && space->getAddressSpace() == hivm::AddressSpace::L1)
      copies.push_back(&op);
  }
  return copies;
}

/// Follow scope results as well as ordinary SSA edges. All copies contribute
/// to the slice, including copies whose source is computed in another scope.
static DenseSet<Operation *>
collectCopyDependencies(ArrayRef<Operation *> copies, scf::ForOp loop) {
  SmallVector<Operation *> pending(copies.begin(), copies.end());
  DenseSet<Operation *> dependencies;
  while (!pending.empty()) {
    Operation *op = pending.pop_back_val();
    if (!dependencies.insert(op).second)
      continue;
    op->walk([&](Operation *nested) {
      for (Value operand : nested->getOperands()) {
        auto def = traceThroughScopeResults(operand).getDefiningOp();
        if (def && loop->isProperAncestor(def))
          pending.push_back(def);
      }
    });
  }
  return dependencies;
}

/// Visit users through scope.return forwarding, preserving the ordering of
/// intermediate scopes that pass the value on to later consumers.
static bool allCopyTailUsers(Value value,
                             llvm::function_ref<bool(Operation *)> predicate) {
  SmallVector<Value> pending{value};
  DenseSet<Value> seen;
  while (!pending.empty()) {
    Value current = pending.pop_back_val();
    if (!seen.insert(current).second)
      continue;
    for (OpOperand &use : current.getUses()) {
      if (auto ret = dyn_cast<scope::ReturnOp>(use.getOwner())) {
        if (!predicate(ret))
          return false;
        auto scope = cast<scope::ScopeOp>(ret->getParentOp());
        pending.push_back(scope.getResult(use.getOperandNumber()));
      } else if (!predicate(use.getOwner())) {
        return false;
      }
    }
  }
  return true;
}

/// Keep copy dependencies in the producer and move pure tensor/scalar work to
/// a same-stage consumer after the copy boundary. Effectful operations and
/// buffer-backed reads stay put; their operand dependencies stay with them.
static void sinkCopyIndependentWork(scope::ScopeOp producer,
                                    scope::ScopeOp boundary,
                                    ArrayRef<Operation *> copies,
                                    scf::ForOp loop) {
  auto dependencies = collectCopyDependencies(copies, loop);
  DenseSet<Operation *> selected;
  for (Operation &op : producer.getRegion().front().without_terminator()) {
    if (dependencies.contains(&op) || !isMemoryEffectFree(&op) ||
        isa<annotation::MarkOp>(&op) || op.getNumResults() == 0)
      continue;
    if (op.walk([&](Operation *nested) {
            return llvm::all_of(
                       nested->getOperands(),
                       [](Value value) { return isCopyTailValue(value); }) &&
                           llvm::all_of(nested->getResults(),
                                        [](Value value) {
                                          return isCopyTailValue(value);
                                        })
                       ? WalkResult::advance()
                       : WalkResult::interrupt();
          }).wasInterrupted())
      continue;
    selected.insert(&op);
  }

  // A kept user also keeps its definitions. In particular, do not move a
  // value beyond a copy merely because that copy uses it indirectly.
  bool changed;
  do {
    changed = false;
    // Preload bufferization writes yielded tensors back inside the producing
    // scope. Keep reads of the old iteration value before that writeback,
    // including reads through tensor views or forwarding scope results.
    DenseSet<Value> overwrittenArgs;
    for (auto [arg, yielded] :
         llvm::zip(loop.getRegionIterArgs(), loop.getYieldedValues())) {
      Operation *def = traceThroughScopeResults(yielded).getDefiningOp();
      Operation *local = def ? topLevelInScope(def, producer) : nullptr;
      if (isa<TensorType>(arg.getType()) && local && !selected.contains(local))
        overwrittenArgs.insert(arg);
    }
    for (Operation &op : producer.getRegion().front().without_terminator()) {
      if (!selected.contains(&op))
        continue;
      if (op.walk([&](Operation *nested) {
              return llvm::all_of(nested->getOperands(),
                                  [&](Value operand) {
                                    return isCopyTailValue(operand,
                                                           overwrittenArgs);
                                  })
                         ? WalkResult::advance()
                         : WalkResult::interrupt();
            }).wasInterrupted()) {
        selected.erase(&op);
        changed = true;
        continue;
      }
      bool canSink = llvm::all_of(op.getResults(), [&](Value value) {
        return allCopyTailUsers(value, [&](Operation *user) {
          if (isa<scope::ReturnOp>(user) && user->getParentOp() == producer)
            return true;
          if (Operation *local = topLevelInScope(user, producer))
            return selected.contains(local);
          Operation *top = outermostInLoop(user, loop);
          return top && boundary->isBeforeInBlock(top);
        });
      });
      if (!canSink) {
        selected.erase(&op);
        changed = true;
      }
    }
  } while (changed);
  if (!llvm::any_of(selected, [](Operation *op) {
        return isHoistableWork(op) && !op->use_empty();
      }))
    return;

  SmallVector<Operation *> moved, kept;
  for (Operation &op : producer.getRegion().front().without_terminator())
    (selected.contains(&op) ? moved : kept).push_back(&op);
  auto newReturns = collectPrefixResults(producer, kept);
  auto movedReturns = collectPrefixResults(producer, moved);
  auto ret = producer.getRegion().front().getTerminator();
  SmallVector<Value> empties;
  llvm::erase_if(newReturns, [&](Value value) {
    auto empty = value.getDefiningOp<tensor::EmptyOp>();
    if (!empty || !empty.getDynamicSizes().empty() ||
        llvm::is_contained(ret->getOperands(), value))
      return false;
    empties.push_back(value);
    return true;
  });
  // New scope results must be representable on both split cores and in the
  // inactive CreatePreload branch. Do not create arbitrary memref exports.
  for (Value value : llvm::concat<Value>(newReturns, movedReturns)) {
    DenseSet<Value> seen;
    if (isa<BaseMemRefType>(value.getType()) ||
        !scalarChainRematerializable(value, producer, seen))
      return;
  }

  Operation *firstUser = nullptr;
  for (Value value : movedReturns)
    allCopyTailUsers(value, [&](Operation *user) {
      if (topLevelInScope(user, producer))
        return true;
      Operation *top = outermostInLoop(user, loop);
      if (!firstUser || top->isBeforeInBlock(firstUser))
        firstUser = top;
      return true;
    });
  auto consumer = dyn_cast_or_null<scope::ScopeOp>(firstUser);
  auto nextCube = firstLaterCubeScope(boundary);
  // Prefer the actual consumer when it prepares another copy. Otherwise do
  // not introduce a wait for a later CUBE merely to reuse its vector consumer.
  bool crossesCube = consumer && nextCube &&
                     nextCube->isBeforeInBlock(consumer) &&
                     getPreloadCopies(consumer).empty();
  if (!consumer || !isVectorPreloadScope(consumer) || crossesCube ||
      getScopePreloadNum(consumer) != getScopePreloadNum(producer)) {
    OpBuilder builder(boundary);
    builder.setInsertionPointAfter(boundary);
    consumer = builder.create<scope::ScopeOp>(producer.getLoc(), TypeRange{});
    consumer->setAttrs(producer->getAttrDictionary());
    consumer->setAttr(kIndependentPreloadPrefixAttr, builder.getUnitAttr());
    builder.createBlock(&consumer.getRegion());
    builder.create<scope::ReturnOp>(producer.getLoc());
  }

  for (auto [inner, result] :
       llvm::zip(ret->getOperands(), producer.getResults()))
    if (!llvm::is_contained(newReturns, inner))
      result.replaceAllUsesWith(inner);
  auto rebuilt = rebuildScopeLeavingOps(producer, newReturns, selected);
  if (producer == boundary)
    rebuilt->setAttr(kIndependentPreloadPrefixAttr,
                     UnitAttr::get(producer.getContext()));
  Operation *insertBefore = &consumer.getRegion().front().front();
  OpBuilder builder(insertBefore);
  IRMapping mapping;
  for (Value empty : empties)
    builder.clone(*empty.getDefiningOp(), mapping);
  for (Operation *op : moved) {
    op->walk([&](Operation *nested) {
      for (OpOperand &operand : nested->getOpOperands())
        operand.set(mapping.lookupOrDefault(
            remapThroughReturns(operand.get(), newReturns, rebuilt)));
    });
    op->moveBefore(insertBefore);
  }
  for (Value value : movedReturns)
    consumer = exportSunkValueToLaterUsers(consumer, value, producer);
  producer.erase();
}

static void sinkCopyIndependentWork(scf::ForOp loop) {
  SmallVector<scope::ScopeOp> scopes;
  for (auto scope : loop.getBody()->getOps<scope::ScopeOp>())
    scopes.push_back(scope);
  // Split later copy scopes first so an earlier producer can follow its
  // consumer into the newly created copy-independent tail.
  for (auto producer : llvm::reverse(scopes)) {
    if (!isVectorPreloadScope(producer) || getScopePreloadNum(producer) != 0)
      continue;
    auto boundary = producer;
    auto copies = getPreloadCopies(boundary);
    if (copies.empty() && producer->hasAttr(kIndependentPreloadPrefixAttr)) {
      for (Operation *next = producer->getNextNode(); next;
           next = next->getNextNode()) {
        auto scope = dyn_cast<scope::ScopeOp>(next);
        if (!scope)
          continue;
        if (!isVectorPreloadScope(scope) || getScopePreloadNum(scope) != 0)
          break;
        copies = getPreloadCopies(scope);
        if (!copies.empty()) {
          boundary = scope;
          break;
        }
      }
    }
    if (!copies.empty())
      sinkCopyIndependentWork(producer, boundary, copies, loop);
  }
}

/// Preserve a copy boundary when its tail reads a private cube-result buffer.
/// VF merging would otherwise make the copy wait for that unrelated result.
/// Keep operation order and old-state reads; this is not general buffer-read
/// sinking across scopes.
static void splitCopyBufferReadTails(scf::ForOp loop) {
  auto isPrivateBufferView = [&](Value value) {
    auto view = traceThroughScopeResults(value)
                    .getDefiningOp<bufferization::ToTensorOp>();
    if (!view)
      return false;
    auto alloc =
        traceMemrefRoot(view->getOperand(0)).getDefiningOp<memref::AllocOp>();
    return alloc && loop->isProperAncestor(alloc);
  };
  for (auto scope :
       llvm::make_early_inc_range(loop.getBody()->getOps<scope::ScopeOp>())) {
    if (!isVectorPreloadScope(scope) || getScopePreloadNum(scope) != 0)
      continue;
    auto copies = getPreloadCopies(scope);
    if (copies.empty())
      continue;
    Operation *lastCopy = copies.back();
    auto tail = llvm::make_range(std::next(Block::iterator(lastCopy)),
                                 std::prev(scope.getRegion().front().end()));
    if (!llvm::any_of(tail, [&](Operation &op) {
          return llvm::any_of(op.getOperands(), isPrivateBufferView);
        }))
      continue;
    SmallVector<Operation *> prefix, empties;
    for (Operation &op : scope.getRegion().front()) {
      auto empty = dyn_cast<tensor::EmptyOp>(op);
      if (empty && empty.getDynamicSizes().empty() &&
          llvm::all_of(op.getUsers(), [&](Operation *user) {
            return user->getBlock() == lastCopy->getBlock() &&
                   lastCopy->isBeforeInBlock(user) &&
                   !isa<scope::ReturnOp>(user);
          }))
        empties.push_back(&op);
      else
        prefix.push_back(&op);
      if (&op == lastCopy)
        break;
    }
    DenseSet<Value> overwrittenArgs;
    for (auto [arg, yielded] :
         llvm::zip(loop.getRegionIterArgs(), loop.getYieldedValues()))
      if (llvm::is_contained(
              prefix,
              topLevelInScope(traceThroughScopeResults(yielded).getDefiningOp(),
                              scope)))
        overwrittenArgs.insert(arg);
    if (llvm::any_of(tail, [&](Operation &op) {
          return op.getNumRegions() || !isMemoryEffectFree(&op) ||
                 llvm::any_of(op.getOperands(), [&](Value value) {
                   return !isCopyTailValue(value, overwrittenArgs) &&
                          !isPrivateBufferView(value);
                 });
        }))
      continue;
    auto exported = collectPrefixResults(scope, prefix);
    if (llvm::any_of(exported, [&](Value value) {
          DenseSet<Value> seen;
          return isa<BaseMemRefType>(value.getType()) ||
                 !scalarChainRematerializable(value, scope, seen);
        }))
      continue;
    Operation *firstTail = lastCopy->getNextNode();
    for (Operation *empty : empties)
      empty->moveBefore(firstTail);
    extractPreloadPrefix(scope, prefix, exported);
    // Forward prefix results directly. Returning them again from the tail
    // would add redundant preload-buffer writebacks.
    SmallVector<Value> tailReturns;
    auto *ret = scope.getRegion().front().getTerminator();
    for (auto [value, result] :
         llvm::zip(ret->getOperands(), scope.getResults())) {
      if (value.getDefiningOp() &&
          scope->isProperAncestor(value.getDefiningOp()))
        tailReturns.push_back(value);
      else
        result.replaceAllUsesWith(value);
    }
    rebuildScopeLeavingOps(scope, tailReturns, {});
    scope.erase();
  }
}

// All-zero scopes execute in the same iteration. Moving a returned tensor's
// writer into its consumer can place it after an intervening read.
static bool allScopesPinnedToZero(scf::ForOp loop) {
  auto scopes = loop.getBody()->getOps<scope::ScopeOp>();
  return !scopes.empty() && llvm::all_of(scopes, [](scope::ScopeOp scope) {
    return getScopePreloadNum(scope) == 0;
  });
}

void SinkExclusivePreloadWorkPass::runOnOperation() {
  ModuleOp moduleOp = getOperation();
  if (isSplitMixModule(moduleOp))
    return;
  for (auto funcOp : moduleOp.getOps<func::FuncOp>()) {
    bool sinkAcrossScopes = hivm::allowLoopShapeHeuristics(
        this->bypassShapeRegistry, funcOp.getName(), this->enablePreload,
        this->workspaceMultiBufferNum);
    bool sinkClosedRecurrences =
        this->enablePreload && this->workspaceMultiBufferNum;
    if (!sinkAcrossScopes && !sinkClosedRecurrences)
      continue;
    SmallVector<scf::ForOp> forOps;
    funcOp.walk([&](scf::ForOp forOp) { forOps.push_back(forOp); });
    for (scf::ForOp forOp : forOps) {
      if (sinkAcrossScopes) {
        // All-zero loops sink too. The cluster lands at the front of the
        // consumer, so a mask used before the primary result still dominates
        // that use.
        if (failed(sinkReturnedTensorsToConsumerImpl(forOp)))
          return signalPassFailure();
        if (failed(sinkCopyChainPastUnusedMmad(forOp)))
          return signalPassFailure();
        if (failed(sinkPreloadLocalAllocs(forOp)))
          return signalPassFailure();
      }
      if (sinkClosedRecurrences &&
          failed(sinkReturnedTensorsToConsumerImpl(forOp, true)))
        return signalPassFailure();
    }
  }
}

// ==== Prefetch (hoist forward) for loop-outside mmadL1 ====
//
// Hoist a top-level mmadL1's cbuf prep chain (expand_shape -> [vtranspose]
// -> expand_shape -> alloc -> mark -> copy -> to_tensor) to right after its
// producer, so Cube can issue the mmadL1 without stalling on MTE1/MTE2
// preparation. Loop-internal cases are handled by
// sinkCopyChainPastUnusedMmad / hoistIndependentPreloadWork above.
//
// If another mmad sits between the producer and the chain head, the chain
// lands after that mmad's fixpipe instead, so the preload does not block it.
struct MmadPrepChain {
  hivm::MmadL1Op mmad;
  SmallVector<Operation *, 8> aChain;
  SmallVector<Operation *, 8> bChain;
};

// Collect the mark (via collectMarks, for view-tree marks) and copy pair
// attached to alloc.
static bool findPrepMarkAndCopy(memref::AllocOp allocOp,
                                annotation::MarkOp &markOp,
                                hivm::CopyOp &copyOp) {
  SmallVector<Operation *, 4> markUsers;
  collectMarks(allocOp.getResult(), markUsers);
  if (markUsers.empty())
    return false;
  markOp = cast<annotation::MarkOp>(markUsers.front());
  for (Operation *user : allocOp->getUsers()) {
    auto c = dyn_cast<hivm::CopyOp>(user);
    if (c && c->hasAttr("hivm.inserted-copy")) {
      copyOp = c;
      break;
    }
  }
  return copyOp != nullptr;
}

static FailureOr<SmallVector<Operation *, 8>>
matchPrepChainWithVtranspose(Value operand) {
  SmallVector<Operation *, 8> chain;
  auto toTensorOp = operand.getDefiningOp<bufferization::ToTensorOp>();
  if (!toTensorOp)
    return failure();
  auto allocOp = toTensorOp.getMemref().getDefiningOp<memref::AllocOp>();
  if (!allocOp)
    return failure();
  annotation::MarkOp markOp;
  hivm::CopyOp copyOp;
  if (!findPrepMarkAndCopy(allocOp, markOp, copyOp))
    return failure();
  auto expand2 = copyOp.getSrc().getDefiningOp<tensor::ExpandShapeOp>();
  if (!expand2)
    return failure();
  auto vtranspose = expand2->getOperand(0).getDefiningOp<hivm::VTransposeOp>();
  if (!vtranspose)
    return failure();
  auto expand1 = vtranspose.getSrc().getDefiningOp<tensor::ExpandShapeOp>();
  if (!expand1)
    return failure();
  chain.push_back(expand1);
  chain.push_back(vtranspose);
  chain.push_back(expand2);
  chain.push_back(allocOp);
  chain.push_back(markOp);
  chain.push_back(copyOp);
  chain.push_back(toTensorOp);
  return chain;
}

static FailureOr<SmallVector<Operation *, 8>>
matchPrepChainWithoutVtranspose(Value operand) {
  SmallVector<Operation *, 8> chain;
  auto toTensorOp = operand.getDefiningOp<bufferization::ToTensorOp>();
  if (!toTensorOp)
    return failure();
  auto allocOp = toTensorOp.getMemref().getDefiningOp<memref::AllocOp>();
  if (!allocOp)
    return failure();
  annotation::MarkOp markOp;
  hivm::CopyOp copyOp;
  if (!findPrepMarkAndCopy(allocOp, markOp, copyOp))
    return failure();
  auto expand1 = copyOp.getSrc().getDefiningOp<tensor::ExpandShapeOp>();
  if (!expand1)
    return failure();
  chain.push_back(expand1);
  chain.push_back(allocOp);
  chain.push_back(markOp);
  chain.push_back(copyOp);
  chain.push_back(toTensorOp);
  return chain;
}

static FailureOr<SmallVector<Operation *, 8>> matchPrepChain(Value operand) {
  if (auto chain = matchPrepChainWithVtranspose(operand); succeeded(chain))
    return std::move(*chain);
  return matchPrepChainWithoutVtranspose(operand);
}

static FailureOr<MmadPrepChain> matchStdPrepChain(hivm::MmadL1Op mmad) {
  MmadPrepChain info;
  info.mmad = mmad;
  auto aChain = matchPrepChain(mmad.getA());
  if (failed(aChain))
    return failure();
  info.aChain = std::move(*aChain);
  auto bChain = matchPrepChain(mmad.getB());
  if (failed(bChain))
    return failure();
  info.bChain = std::move(*bChain);
  return info;
}

static LogicalResult hoistChainAfterProducer(ArrayRef<Operation *> chain) {
  if (chain.empty())
    return failure();

  Operation *chainHead = chain.front();
  Value src = chainHead->getOperand(0);
  Operation *producer = src.getDefiningOp();
  if (!producer)
    return failure();
  if (producer->getBlock() != chainHead->getBlock())
    return failure();
  if (!producer->isBeforeInBlock(chainHead))
    return failure();

  for (Operation *op : chain)
    if (op->getBlock() != producer->getBlock())
      return failure();

  // Track the latest def the chain depends on (e.g. a shared tensor.empty
  // used as vtranspose's outs) so the hoisted chain lands after it.
  DenseSet<Operation *> chainOps(chain.begin(), chain.end());
  Operation *latestBlockingDef = producer;
  for (Operation *op : chain) {
    for (Value operand : op->getOperands()) {
      Operation *defOp = operand.getDefiningOp();
      if (!defOp || defOp == producer || chainOps.count(defOp))
        continue;
      if (defOp->getBlock() != producer->getBlock())
        return failure();
      if (defOp->isBeforeInBlock(producer))
        continue;
      if (!defOp->isBeforeInBlock(chainHead))
        continue; // scratch def defined after chainHead; pure, safe to skip
      if (latestBlockingDef->isBeforeInBlock(defOp))
        latestBlockingDef = defOp;
    }
  }

  // Insert after the latest blocking def, or after the fixpipe of the last
  // mmad sitting between the producer and chainHead, whichever comes later.
  auto findLastFixpipeBefore = [](Operation *start,
                                  Operation *limit) -> Operation * {
    Operation *last = nullptr;
    for (Operation *it = start; it && it != limit && it->isBeforeInBlock(limit);
         it = it->getNextNode())
      if (isa<hivm::FixpipeOp>(it))
        last = it;
    return last;
  };

  Operation *insertPt = latestBlockingDef->getNextNode();
  if (Operation *fp =
          findLastFixpipeBefore(producer->getNextNode(), chainHead)) {
    Operation *afterFp = fp->getNextNode();
    if (afterFp && insertPt && insertPt->isBeforeInBlock(afterFp))
      insertPt = afterFp;
  }

  // Move each chain op in original order, landing after any intervening
  // mmad's fixpipe.
  SmallVector<Operation *> ordered;
  for (Operation *op : chain)
    if (op->getBlock() == chainHead->getBlock())
      ordered.push_back(op);
  llvm::sort(ordered,
             [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });

  bool changed = false;
  Operation *prev = nullptr; // last landed chain op
  for (Operation *op : ordered) {
    Operation *landBefore;
    if (!prev) {
      // First chain op (chainHead) goes right before the insertion point.
      landBefore = insertPt;
    } else {
      // Land after the previously landed op, hopping over the fixpipe of any
      // intervening mmad so the preload does not block it.
      landBefore = prev->getNextNode();
      if (Operation *fp = findLastFixpipeBefore(prev->getNextNode(), op))
        landBefore = fp->getNextNode();
    }
    if (!landBefore)
      break;
    // Never land before a non-chain operand's def, or SSA dominance breaks.
    for (Value operand : op->getOperands()) {
      Operation *defOp = operand.getDefiningOp();
      if (!defOp || defOp == producer || chainOps.count(defOp))
        continue;
      if (defOp->getBlock() != op->getBlock())
        continue;
      Operation *afterDef = defOp->getNextNode();
      if (afterDef && landBefore->isBeforeInBlock(afterDef))
        landBefore = afterDef;
    }
    if (op != landBefore && op->getNextNode() != landBefore) {
      op->moveBefore(landBefore);
      changed = true;
    }
    prev = op;
  }

  return changed ? success() : failure();
}

static LogicalResult prefetchTopLevelMmadInput(func::FuncOp funcOp) {
  SmallVector<hivm::MmadL1Op, 4> mmads;
  funcOp.walk([&](hivm::MmadL1Op mmad) {
    if (mmad->getParentOfType<scope::ScopeOp>())
      return;
    mmads.push_back(mmad);
  });

  auto hasMmadBetweenProducerAndMmad = [](hivm::MmadL1Op mmad,
                                          ArrayRef<Operation *> chain) {
    if (chain.empty())
      return false;
    Operation *chainHead = chain.front();
    Operation *producer = chainHead->getOperand(0).getDefiningOp();
    if (!producer || producer->getBlock() != mmad->getBlock())
      return false;
    if (!producer->isBeforeInBlock(mmad.getOperation()))
      return false;
    for (Operation *cur = producer->getNextNode();
         cur && cur != mmad.getOperation(); cur = cur->getNextNode()) {
      if (isa<hivm::MmadL1Op>(cur))
        return true;
    }
    return false;
  };

  for (auto mmad : llvm::reverse(mmads)) {
    auto prepInfo = matchStdPrepChain(mmad);
    if (failed(prepInfo))
      continue;

    if (hasMmadBetweenProducerAndMmad(mmad, prepInfo->aChain))
      (void)hoistChainAfterProducer(prepInfo->aChain);
    if (hasMmadBetweenProducerAndMmad(mmad, prepInfo->bChain))
      (void)hoistChainAfterProducer(prepInfo->bChain);
  }
  return success();
}

struct RepositionPreloadWorkPass
    : public impl::RepositionPreloadWorkBase<RepositionPreloadWorkPass> {
  using Base = impl::RepositionPreloadWorkBase<RepositionPreloadWorkPass>;
  using Base::Base;
  void runOnOperation() override;
};

/// Preload stages do not share one iteration of an iter_arg. After
/// repositioning, one iter_arg must not be read from scopes whose
/// `hivm.preload_num` differ.
///
/// The walk follows index arithmetic, which still carries the iter_arg itself.
/// It stops at every other user: that one consumes the arg as data, and data
/// flowing from one stage into the next is what pipelining is for.
static LogicalResult verifyPreloadIterArgUses(func::FuncOp func) {
  LogicalResult result = success();
  func.walk([&](scf::ForOp loop) {
    bool preloaded = false;
    for (auto scope : loop.getBody()->getOps<scope::ScopeOp>())
      if (getScopePreloadNum(scope))
        preloaded = true;
    if (!preloaded)
      return;
    for (auto [idx, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
      DenseSet<int64_t> nums;
      DenseSet<Value> seen;
      SmallVector<Value> work = {Value(arg)};
      while (!work.empty()) {
        Value value = work.pop_back_val();
        if (!seen.insert(value).second)
          continue;
        for (Operation *user : value.getUsers()) {
          if (!loop->isAncestor(user))
            continue;
          if (auto scope = enclosingForBodyScope(user, loop))
            if (auto num = getScopePreloadNum(scope))
              nums.insert(*num);
          if (!isScalarAdvanceOp(user))
            continue;
          for (Value result : user->getResults())
            work.push_back(result);
        }
      }
      if (nums.size() <= 1)
        continue;
      loop.emitError() << "iter_arg #" << idx
                       << " is used by scopes with different hivm.preload_num";
      result = failure();
    }
  });
  return result;
}

// PipelineV2 outlines a loop and marks it `hivm.cv_pipelined_loop` without
// `hivm.legacy-cv-pipeline`. Legacy CVPipelining sets both. Reposition is the
// legacy placement pass, so a function that already took the v2 route skips it.
static bool hasPreloadV2Loop(func::FuncOp funcOp) {
  bool found = false;
  funcOp.walk([&](scf::ForOp forOp) {
    if (forOp->hasAttr(hivm::CVPipelinedLoopAttr::name) &&
        !forOp->hasAttr(hivm::LegacyCVPipelineAttr::name)) {
      found = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

void RepositionPreloadWorkPass::runOnOperation() {
  ModuleOp moduleOp = getOperation();
  if (isSplitMixModule(moduleOp))
    return;
  for (auto funcOp : moduleOp.getOps<func::FuncOp>()) {
    if (!this->enablePreload || hasPreloadV2Loop(funcOp))
      continue;
    if (failed(prefetchTopLevelMmadInput(funcOp)))
      return signalPassFailure();
  }
  for (auto funcOp : moduleOp.getOps<func::FuncOp>()) {
    // Closed-recurrence sinking is not limited to the shape registry.
    // Cross-scope heuristics still go through allowLoopShapeHeuristics.
    // A preload-v2 loop keeps the placement PipelineV2 already chose.
    if (hasPreloadV2Loop(funcOp))
      continue;
    bool sinkAcrossScopes = hivm::allowLoopShapeHeuristics(
        this->bypassShapeRegistry, funcOp.getName(), this->enablePreload,
        this->workspaceMultiBufferNum);
    bool sinkClosedRecurrences =
        this->enablePreload && this->workspaceMultiBufferNum;
    if (!sinkAcrossScopes && !sinkClosedRecurrences)
      continue;
    SmallVector<scf::ForOp> forOps;
    funcOp.walk([&](scf::ForOp forOp) { forOps.push_back(forOp); });
    for (scf::ForOp forOp : forOps) {
      if (sinkAcrossScopes) {
        clusterSharedLeftMatrixMads(forOp);
        // All-zero loops sink too. The cluster lands at the front of the
        // consumer, so a mask used before the primary result still dominates
        // that use.
        if (failed(sinkReturnedTensorsToConsumerImpl(forOp)))
          return signalPassFailure();
        if (failed(sinkCopyChainPastUnusedMmad(forOp)))
          return signalPassFailure();
        // Same-iteration copy scheduling already has its own sink. Avoid
        // introducing additional independent prefixes on all-zero loops.
        if (!allScopesPinnedToZero(forOp))
          hoistIndependentPreloadWork(forOp);
        sinkCopyIndependentWork(forOp);
        if (allScopesPinnedToZero(forOp))
          splitCopyBufferReadTails(forOp);
      }
      if (sinkClosedRecurrences &&
          failed(sinkReturnedTensorsToConsumerImpl(forOp, true)))
        return signalPassFailure();
    }
    if (this->enablePreload || sinkAcrossScopes) {
      if (failed(verifyPreloadIterArgUses(funcOp)))
        return signalPassFailure();
    }
  }
}

} // namespace

LogicalResult mlir::hivm::sinkReturnedTensorsToConsumer(scf::ForOp forOp) {
  return sinkReturnedTensorsToConsumerImpl(forOp);
}

std::unique_ptr<Pass> mlir::hivm::createSinkExclusivePreloadWorkPass(
    const SinkExclusivePreloadWorkOptions &options) {
  return std::make_unique<SinkExclusivePreloadWorkPass>(options);
}

std::unique_ptr<Pass> mlir::hivm::createRepositionPreloadWorkPass(
    const RepositionPreloadWorkOptions &options) {
  return std::make_unique<RepositionPreloadWorkPass>(options);
}
