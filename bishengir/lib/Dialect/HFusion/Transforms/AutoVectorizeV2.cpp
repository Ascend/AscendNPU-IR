//===--------- AutoVectorizeV2.cpp - Auto vectorization pass
//----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Analysis/VFFusion/Utils.h"
#include "bishengir/Dialect/Analysis/VFFusion/VFFusionBlock.h"
#include "bishengir/Dialect/Analysis/VFFusion/VFStackInfo.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/TransformOps/HFusionTransformOps.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoSchedule/TilingUtils.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/Attrs.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/LiftScalarProducer.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/PlanContext.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/TreeReduce.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/Verify.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/SCF/TransformOps/SCFTransformOps.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Scope/Utils/Utils.h"
#include "bishengir/Dialect/Transform/IR/TransformOps.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/TransformOps/SCFTransformOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/TransformOps/TensorTransformOps.h"
#include "mlir/Dialect/Transform/IR/TransformOps.h"
#include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.h"
#include "mlir/Dialect/Transform/Transforms/TransformInterpreterUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <cassert>
#include <cstdint>
#include <memory>
#include <string>

#define DEBUG_TYPE "hfusion-auto-vectorize-v2"

namespace mlir {
#define GEN_PASS_DEF_AUTOVECTORIZEV2
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::analysis;
using namespace mlir::hfusion;
using mlir::hfusion::RetriedOptions;

namespace {

// Marks the scope.scope wrapped around each fused node, as opposed to scopes
// already present in the input.
static constexpr StringLiteral kNodeScopeAttr = "hfusion.fused_node_scope";

static bool isCubeScopeOp(Operation *op) {
  auto scopeOp = dyn_cast<scope::ScopeOp>(op);
  if (!scopeOp)
    return false;

  auto attr =
      scopeOp->getAttrOfType<hivm::TCoreTypeAttr>(hivm::TCoreTypeAttr::name);
  if (!attr)
    return false;

  return attr.getTcoretype() == mlir::hivm::TCoreType::CUBE;
}

// A candidate is an internal node while any same-block user is also planned by
// AV2. Users outside the plan, such as hfusion.flip, and non-vectorizable ops
// consume the result outside the outlined region and must not hide the
// candidate from leaf planning.
static bool isFusableOutputNode(Operation *op, const PlanContext &ctx) {
  if (!ctx.hasOpInfo(op))
    return false;
  return llvm::none_of(op->getUsers(), [&](Operation *user) {
    return isOpInBlock(user, op->getBlock()) && ctx.hasOpInfo(user) &&
           !isNonVectorizableOp(user);
  });
}

static void interchangeForLeafNodes(SmallVector<int64_t> commonAxis,
                                    FusableOpInfo &leafNodeInfo) {
  leafNodeInfo.tileInterchange = commonAxis;
  for (unsigned i = 0; i < leafNodeInfo.numLoops; i++) {
    if (!llvm::is_contained(commonAxis, i)) {
      leafNodeInfo.tileInterchange.push_back(i);
    }
  }
}

static SmallVector<unsigned> getTreeReductionParallelDims(Operation *op,
                                                          bool treeReduce) {
  if (!treeReduce || !hfusion::shouldUseTreeReduction(op))
    return {};

  SmallVector<unsigned> parallelDims;
  cast<linalg::LinalgOp>(op).getParallelDims(parallelDims);
  return parallelDims;
}

//===----------------------------------------------------------------------===//
// Candidate predicate: what the RA tree-reduce can rewrite.
//===----------------------------------------------------------------------===//

// An RA reduction the AV2 tree-reduce can rewrite into a vector tree: the
// reduction axis is not the innermost one, something non-degenerate follows
// it, the payload is a plain `addf` of the input element, and every extent
// is static.
// The in-place RA tree writes its fold results back into the rows of the
// reduce's input tensor.  That is only legal when nothing else observes
// those rows.  Two checks combine, because neither alone has the whole
// picture after VFFusion outlined the kernel:
//  * the user walk covers this function's view of the input root (complete
//    only while the root is produced inside the same function);
//  * VFFusion attested, before outlining the kernel while every consumer was
//    still visible, that no other consumer of the root's memory exists
//    anywhere in it (kTreeInputReusableAttr).  That attestation is required
//    whenever the root is a function argument: the caller's uses are
//    invisible from inside the outlined function.  An argument root of the
//    kernel entry itself is a host-visible input and never reusable.
// Candidates that fail either check keep the buffered route.
static bool inputExclusiveForTreeReduce(linalg::LinalgOp reduceOp) {
  if (!hfusion::isTreeReduceInputChainExclusive(reduceOp))
    return false;
  Value root = hfusion::getTreeReduceInputRoot(reduceOp);
  if (!isa<BlockArgument>(root))
    return true;
  auto kernelFunc = reduceOp->getParentOfType<func::FuncOp>();
  if (!kernelFunc || hacc::utils::isDeviceEntry(kernelFunc))
    return false;
  return reduceOp->hasAttr(hfusion::kTreeInputReusableAttr);
}

static bool isTreeReduceRACandidate(Operation *op) {
  auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
  if (!linalgOp) {
    return false;
  }
  if (!hfusion::isSupportedTreeReductionCandidate(op)) {
    return false;
  }
  if (linalgOp.getNumDpsInputs() != 1 || linalgOp.getNumDpsInits() != 1) {
    return false;
  }

  auto inputTy = dyn_cast<RankedTensorType>(
      linalgOp.getDpsInputOperand(0)->get().getType());
  auto initTy = dyn_cast<RankedTensorType>(
      linalgOp.getDpsInitOperand(0)->get().getType());
  if (!inputTy || !initTy || !inputTy.hasStaticShape() ||
      !initTy.hasStaticShape()) {
    return false;
  }
  if (inputTy.getRank() < 2 || initTy.getRank() + 1 != inputTy.getRank()) {
    return false;
  }

  // f16/bf16 join f32 as RA candidate element types.  Input and
  // accumulator may differ (the high-precision flow runs narrow inputs into
  // an f32 accumulator); the tree upcasts narrow rows to f32
  // compute and writes the accumulator's own element type back.  fp8 stays
  // rejected pending a semantics decision.
  auto isUpcastableFloat = [](Type t) {
    return t.isF32() || isa<Float16Type>(t) || isa<BFloat16Type>(t);
  };
  if (!isUpcastableFloat(inputTy.getElementType()) ||
      !isUpcastableFloat(initTy.getElementType())) {
    return false;
  }

  SmallVector<unsigned> reductionDims;
  linalgOp.getReductionDims(reductionDims);
  if (reductionDims.size() != 1) {
    return false;
  }
  unsigned reductionDim = reductionDims.front();

  // Only a true RA shape: the reduction axis is not innermost and at least
  // one axis after it is non-degenerate.  A trailing run of unit dims makes
  // the reduction effectively innermost and belongs to the AR path.
  // getStaticLoopRanges returns by value, so this has to own the storage.
  SmallVector<int64_t> ranges = linalgOp.getStaticLoopRanges();
  if (reductionDim + 1 >= ranges.size()) {
    return false;
  }
  int64_t inner = 1;
  for (size_t d = reductionDim + 1; d < ranges.size(); ++d)
    inner *= ranges[d];
  if (inner <= 1) {
    return false;
  }

  // A computed payload (an extf chain, a fused multiply) would have to be
  // replayed per leaf; only the plain reduction is handled here.
  SmallVector<Operation *, 1> combinerOps;
  Value reducedValue =
      matchReduction(linalgOp.getRegionOutputArgs(), /*redPos=*/0, combinerOps);
  if (!reducedValue || combinerOps.size() != 1 ||
      linalgOp.getRegionInputArgs().size() != 1) {
    return false;
  }

  // The payload must be the plain region input, or a single extf of
  // it: the high-precision accumulation upcasts inside the reduce body
  // (extf(narrow in) + f32 acc), which the tree reproduces by reading the
  // input rows and upcasting with identical semantics.  Anything else is a
  // computed payload the tree cannot replay.
  Value inputValue = linalgOp.getRegionInputArgs().front();
  if (reducedValue != inputValue) {
    auto extf = dyn_cast_or_null<arith::ExtFOp>(reducedValue.getDefiningOp());
    if (!extf || extf.getIn() != inputValue) {
      return false;
    }
  }

  if (!linalgOp.getMatchingIndexingMap(linalgOp.getDpsInputOperand(0))
           .isIdentity()) {
    return false;
  }
  return true;
}

/// Tree reduction first tiles only its parallel dimensions and returns that
/// loop nest for sibling fusion.  A regular elementwise sibling normally tiles
/// in iteration-space order instead.  Keep such siblings in one fused node
/// only when they can expose the same parallel loop nest.
static bool
canShareTreeReductionSiblingLoop(Operation *candidate,
                                 const std::shared_ptr<FusedNode> &node,
                                 PlanContext &ctx, bool treeReduce) {
  bool candidateUsesRegisterTree =
      treeReduce && hfusion::shouldUseRegisterTreeReduction(candidate);
  bool nodeUsesRegisterTree =
      treeReduce && llvm::any_of(node->ops(), [](Operation *op) {
        return hfusion::shouldUseRegisterTreeReduction(op);
      });

  // The direct register lowering replaces its containing tiled loop.  Keep
  // that loop dedicated to the reduction so no sibling computation can be
  // dropped by the replacement.  This is a structural rule, independent of
  // the concrete reduction shape.
  if (candidateUsesRegisterTree || nodeUsesRegisterTree)
    return false;

  Operation *treeReduction = nullptr;
  SmallVector<unsigned> candidateTreeDims =
      getTreeReductionParallelDims(candidate, treeReduce);
  for (Operation *fusedOp : node->ops()) {
    if (!getTreeReductionParallelDims(fusedOp, treeReduce).empty()) {
      treeReduction = fusedOp;
      break;
    }
  }
  // Downstream lowering is not correctness-safe when two distinct
  // split-reduction trees share one containing loop. Keep at most one tree in
  // a fused node; compatible elementwise siblings may still share its loop.
  if (treeReduction && !candidateTreeDims.empty())
    return false;
  if (!treeReduction && !candidateTreeDims.empty())
    treeReduction = candidate;
  if (!treeReduction) {
    // The node carries no tree-route candidate.  With the tree-reduce switch
    // on, an RA candidate still materializes a column-split loop while a
    // non-RA sibling materializes its own tile loops -- the two loop
    // configurations can never match for fuse_sibling, so keep them in
    // separate nodes instead of chaining a cross-class pair that the
    // interpreter rejects.  With the switch off the separation is merely
    // conservative.
    bool candidateRA = isTreeReduceRACandidate(candidate);
    bool nodeHasRA = llvm::any_of(
        node->ops(), [](Operation *op) { return isTreeReduceRACandidate(op); });
    if (candidateRA != nodeHasRA)
      return false;
    return true;
  }

  SmallVector<unsigned> parallelDims =
      getTreeReductionParallelDims(treeReduction, treeReduce);
  const FusableOpInfo &treeInfo = ctx.getInfo(treeReduction);
  auto isCompatible = [&](Operation *op) {
    const FusableOpInfo &info = ctx.getInfo(op);
    if (info.numLoops != treeInfo.numLoops)
      return false;
    // fuse_sibling requires the two loops' bound SSA values to be identical,
    // which only holds when the sibling materializes the same loop
    // configuration.  The configuration is decided by each leaf's route: an
    // RA candidate materializes a column-split loop ([0, 64] on a [16, 64]
    // reduction), while a plain-tiled sibling materializes its own tile
    // loops (an elementwise [16, 64] tiled [1, 64] makes a 16-trip batch
    // loop) — the two can never match and the interpreter rejects the pair
    // with "operations cannot be fused", failing the whole attempt.  The
    // per-op tile sizes are only finalized in computeTileSize() after
    // grouping, so the route class is the grouping-time proxy: keep only
    // leaves that materialize on the same route as the tree.
    bool candMaterializesRA = isTreeReduceRACandidate(op);
    bool treeMaterializesRA = isTreeReduceRACandidate(treeReduction);
    if (candMaterializesRA != treeMaterializesRA)
      return false;
    for (unsigned dim : parallelDims) {
      if (info.shape[dim] != treeInfo.shape[dim])
        return false;
    }

    SmallVector<unsigned> opParallelDims =
        getTreeReductionParallelDims(op, treeReduce);
    if (!opParallelDims.empty())
      return opParallelDims == parallelDims;

    // tile_reduction_using_for also exposes a fixed parallel-only loop nest
    // and does not consume tileInterchange.  It can share the tree sibling's
    // loop only when both reductions expose the same parallel dimensions.
    if (hfusion::shouldUseTileReductionUsingForV2(op)) {
      SmallVector<unsigned> fixedParallelDims;
      cast<linalg::LinalgOp>(op).getParallelDims(fixedParallelDims);
      return fixedParallelDims == parallelDims;
    }
    return true;
  };

  return isCompatible(candidate) && llvm::all_of(node->leafOps(), isCompatible);
}

static void
alignTreeReductionSiblingLoops(const std::shared_ptr<FusedNode> &node,
                               PlanContext &ctx, bool treeReduce) {
  SmallVector<unsigned> parallelDims;
  for (Operation *leaf : node->leafOps()) {
    parallelDims = getTreeReductionParallelDims(leaf, treeReduce);
    if (!parallelDims.empty())
      break;
  }
  if (parallelDims.empty())
    return;

  SmallVector<int64_t> commonAxes(parallelDims.begin(), parallelDims.end());
  for (Operation *leaf : node->leafOps())
    interchangeForLeafNodes(commonAxes, ctx.getInfo(leaf));
}

static bool isProducerConsumedImpl(Operation *target, Operation *source,
                                   DenseSet<Value> &visited) {
  if (!target || !source) {
    return false;
  }
  for (Value targetResult : target->getResults()) {
    if (visited.contains(targetResult)) {
      continue;
    }
    visited.insert(targetResult);
    // dfs check if any of the target result users is consumed by source op
    bool consumed =
        llvm::any_of(targetResult.getUsers(), [&](Operation *resultUser) {
          return source->isAncestor(resultUser) ||
                 isProducerConsumedImpl(resultUser, source, visited);
        });
    if (consumed) {
      return true;
    }
  }
  return false;
}

static bool isProducerConsumed(Operation *target, Operation *source) {
  DenseSet<Value> visited;
  if (target->isBeforeInBlock(source)) {
    return isProducerConsumedImpl(target, source, visited);
  }
  return isProducerConsumedImpl(source, target, visited);
}

/// Returns true if an op's results are used by "many" distinct users.
/// We count distinct owning operations across all result values.
static bool hasManyUsers(Operation *op, unsigned threshold = 2) {
  if (!op)
    return false;

  DenseSet<Operation *> users;
  for (Value res : op->getResults()) {
    for (OpOperand &use : res.getUses())
      users.insert(use.getOwner());
  }
  return users.size() >= threshold;
}

/// Pre validation for fusion opportunity of Linalg's
/// tileAndFuseFirstExtractUse.
///
/// Returns true if all consumers of the producer will fuse into a single loop.
/// When consumers fuse into different loops (different fusedNode labels), the
/// producer has no valid fusion opportunity and should remain a standalone op.
static bool hasFusionOpportunity(Operation *producer, PlanContext &ctx) {
  if (!producer)
    return false;

  auto tileableProducer = dyn_cast<TilingInterface>(producer);
  if (!tileableProducer)
    return false;

  if (llvm::any_of(tileableProducer->getUsers(), [&](Operation *user) {
        return !ctx.hasOpInfo(user) || !ctx.getInfo(user).fusedNode;
      })) {
    // Sanity check for nullptr
    return false;
  }

  LLVM_DEBUG(llvm::dbgs() << "======== FusionOpportunity ========\n");
  LLVM_DEBUG(llvm::dbgs() << "producer: " << *producer << "\n");
  // If all consumers share the same fusedNode (loop), producer can fuse there.
  std::set<std::string> consumerLabels;
  llvm::for_each(tileableProducer->getUsers(), [&](Operation *user) {
    const std::string &fusedNodeLabel =
        ctx.getInfo(user).fusedNode->getScopeLabel();
    LLVM_DEBUG(llvm::dbgs() << "fusedNodeLabel: " << fusedNodeLabel << "\n");
    consumerLabels.insert(fusedNodeLabel);
  });
  return consumerLabels.size() == 1;
}

// Among the producer's fusable users, pick the FusedNode whose ops
// appear earliest in the block and that passes all plan-level checks.
// Choosing the earliest minimizes disruption to the original op order;
// skipping non-fusable users avoids missing any viable fusion chance.
static std::shared_ptr<FusedNode>
findBestFusedNodeForProducer(Block *block, Operation *producer,
                             PlanContext &ctx, int64_t vectorLength) {
  // Since the producers and consumers of a transpose op have opposite axes, we
  // cannot fuse them into the same fusedNode. For vsstb pattern transpose, we
  // fuse the producers into this transpose op; for other pattern transpose, we
  // fuse this transpose op into its consumer ops. For example: if we have user
  // chain: op1 -> vsstb transpose -> op2, we will fuse op1 into transpose op;
  // if we have user chain: op1 -> normal transpose -> op2, we will fuse
  // transpose op into op2
  if (isVsstbPatternTransposeOp(producer))
    return nullptr;

  // Multi-consumer fusion (hasManyUsers && !hasFusionOpportunity) requires the
  // containing loop to yield the tiled result back to outside consumers, but
  // upstream replaceForWithNewSignature only supports linalg::GenericOp.
  //
  // Allowing fusion for a non-GenericOp producer leaves both the untiled
  // original and the tiled clone alive with the same label, causing vectorize
  // to abort on the untiled one (its iteration space no longer matches the tile
  // sizes).
  //
  // So bail out for non-GenericOp. Remove this guard once
  // replaceForWithNewSignature supports more producer types. The producer
  // stays in place regardless.
  if ((!ctx.getEnableMultipleConsumerFusion() ||
       !isa<linalg::GenericOp>(producer)) &&
      hasManyUsers(producer) && !hasFusionOpportunity(producer, ctx)) {
    return nullptr;
  }

  std::shared_ptr<FusedNode> bestFusedNode = nullptr;
  // Returns true when bestFusedNode is unset (first candidate) or `user` is in
  // a node appearing earlier in the block.
  // Relies on ops within a node being contiguous after consolidation, so any op
  // from bestFusedNode serves as a valid proxy for its block position.
  auto isBetter = [&bestFusedNode](auto *user) {
    if (!bestFusedNode)
      return true;
    return !bestFusedNode->contains(user) &&
           user->isBeforeInBlock(*bestFusedNode->ops().begin());
  };
  for (auto *user : producer->getUsers()) {
    if (!isOpInBlock(user, block) || !isFusableOp(user) || !isBetter(user))
      continue;
    // A user the planner left standalone has no node to host the producer.
    if (auto node = ctx.getInfo(user).fusedNode;
        node && node->canAccept(producer, AcceptContext::Producer) &&
        node->canFuseProducer(producer))
      bestFusedNode = node;
  }
  if (!bestFusedNode)
    return nullptr;

  FusableOpInfo &producerInfo = ctx.getInfo(producer);
  int numUsersInBestFusedNode = 0;
  for (auto *user : DenseSet<Operation *>(producer->getUsers().begin(),
                                          producer->getUsers().end())) {
    if (bestFusedNode->contains(user)) {
      numUsersInBestFusedNode++;
      if (isa<linalg::TransposeOp>(user) && !isVsstbPatternTransposeOp(user))
        return nullptr;
    }
  }

  if (numUsersInBestFusedNode > 1) {
    AffineMap map;
    for (OpOperand &use : producer->getUses()) {
      Operation *user = use.getOwner();
      if (bestFusedNode->contains(user)) {
        if (auto consumerLinalgOp = dyn_cast<linalg::LinalgOp>(user)) {
          if (!map) {
            map = consumerLinalgOp.getMatchingIndexingMap(&use);
          } else if (map != consumerLinalgOp.getMatchingIndexingMap(&use)) {
            return nullptr;
          }
        }
      }
    }
  }
  // If producer is reduction and user is broadcast, only fuse last-axis
  // reduction producer into last-axis broadcast op. Other fusion context will
  // generate memref.alloc inside VF and cannot be outlined, so give up fusing,
  // see issue:
  // https://codehub-y.huawei.com/CompilerKernel/BiShengCompiler/AscendNPU-IR/issues/638
  if (producerInfo.numReductionLoops > 0) {
    bool producerIsNonLastAxisReduce = false;
    auto producerLinalgOp = dyn_cast<linalg::LinalgOp>(producer);
    SmallVector<unsigned> reductionDims;
    producerLinalgOp.getReductionDims(reductionDims);
    if (reductionDims[0] != producerInfo.numLoops - 1)
      producerIsNonLastAxisReduce = true;

    for (OpOperand &use : producer->getUses()) {
      Operation *user = use.getOwner();
      if (bestFusedNode->contains(user)) {
        if (auto consumerLinalgOp = dyn_cast<linalg::LinalgOp>(user)) {
          AffineMap map = consumerLinalgOp.getMatchingIndexingMap(&use);
          if (map.getNumResults() < map.getNumDims()) {
            // last-axis broadcast, the affine map will be
            // `affine_map<(d0,d1)->(d0)>` non-last-axis broadcast, the affine
            // map will be `affine_map<(d0,d1)->(d1)>`
            for (auto indexAndResult : llvm::enumerate(map.getResults()))
              if (auto d = dyn_cast<AffineDimExpr>(indexAndResult.value()))
                if (d.getPosition() != indexAndResult.index())
                  return nullptr;
            if (producerIsNonLastAxisReduce)
              return nullptr;
          }
        }
      }
    }
  }

  return bestFusedNode;
}

// Fold the tail into partial results with a power-of-two reduction dimension
// size. Return the handle of the reduction that combines those partial results.
//
// Before:
//   %result = linalg.reduce ins(%input : tensor<6x64xf32>)
//       outs(%init : tensor<64xf32>) dimensions = [0] { ... }
//
// After:
//   %empty = tensor.empty() : tensor<4x64xf32>
//   %zero = linalg.fill ins(%cst : f32)
//       outs(%empty : tensor<4x64xf32>) -> tensor<4x64xf32>
//   // partials = [input[0] + input[4], input[1] + input[5],
//   //             input[2], input[3]]
//   %partials = scf.for %i = %c0 to %c6 step %c4
//       iter_args(%acc = %zero) -> tensor<4x64xf32> {
//     // For each valid row j: acc[j, :] += input[i + j, :].
//     ...
//   }
//   %result = linalg.reduce ins(%partials : tensor<4x64xf32>)
//       outs(%init : tensor<64xf32>) dimensions = [0] { ... }
//
// The returned handle refers to %result, which reduces mainRedSize partial
// rows.
static Value foldTreeReductionTail(
    ImplicitLocOpBuilder &builder, Value handle, ArrayRef<int64_t> tileSize,
    unsigned reductionDim, uint64_t mainRedSize, const std::string &label,
    llvm::function_ref<void(Value, const std::string &, ArrayRef<int64_t>)>
        annotateForVectorization) {
  SmallVector<int64_t> tailTileSizes(tileSize.size(), 0);
  tailTileSizes[reductionDim] = mainRedSize;

  auto tailTiling =
      builder.create<transform::TileReductionUsingForOp>(handle, tailTileSizes);

  Value fill = tailTiling.getFillOp().front();
  Value fold = tailTiling.getSplitLinalgOp();

  // Tile the fill and fold down to individual reduction elements.
  if (mainRedSize > static_cast<uint64_t>(tileSize[reductionDim])) {
    SmallVector<int64_t> indicator(tileSize.size(), 0);
    indicator[reductionDim] = 1;

    fill = builder.create<transform::TileUsingForOp>(fill, indicator)
               .getTiledLinalgOp();
    fold = builder.create<transform::TileUsingForOp>(fold, indicator)
               .getTiledLinalgOp();
  }

  annotateForVectorization(fill, label + "_tail_fill", tileSize);
  annotateForVectorization(fold, label + "_tail_reduce", tileSize);

  return tailTiling.getCombiningLinalgOp();
}

static uint64_t getMaxRowsPerTree(linalg::LinalgOp reductionOp) {
  // Take into account only the tensor inputs.
  // Scalar inputs do not generate VLoad operations.
  unsigned numTensorIns =
      llvm::count_if(reductionOp.getDpsInputs(),
                     [](Value inp) { return isa<TensorType>(inp.getType()); });

  // A limit of 16 vector loads per tree was chosen based on performance
  // measurements.
  constexpr unsigned maxVLoadsInsideLoop = 16;
  unsigned maxTreeSize =
      std::max<unsigned>(1u, maxVLoadsInsideLoop / numTensorIns);
  return llvm::bit_floor(maxTreeSize);
}

// Emit transform sequence to build reduction tree from the reduction op.
//
// Before:
//   %result = linalg.reduce ins(%input : tensor<8x64xf32>)
//       outs(%init : tensor<64xf32>) dimensions = [0] { ... }
//
// After:
//   // partials4 = [input[0] + input[4], input[1] + input[5],
//   //              input[2] + input[6], input[3] + input[7]]
//   // partials2 = [partials4[0] + partials4[2],
//   //              partials4[1] + partials4[3]]
//   // partial = partials2[0] + partials2[1]
//   // result = init + partial
static Value emitReductionTree(
    ImplicitLocOpBuilder &builder, Value reduceOpHandle, int64_t reductionSize,
    ArrayRef<int64_t> baseVectorSizes, unsigned reductionDim,
    const std::string &prefix,
    llvm::function_ref<void(Value, const std::string &, ArrayRef<int64_t>)>
        annotateForVectorization) {
  assert(reductionSize > 0 &&
         llvm::isPowerOf2_64(static_cast<uint64_t>(reductionSize)) &&
         "unexpected reduction size");

  auto makeTilingIndicator = [](size_t rank, unsigned dim) {
    SmallVector<int64_t> sizes(rank, 0);
    sizes[dim] = 1;
    return sizes;
  };

  auto unroll = [&builder](Value loop, int64_t factor) {
    if (factor <= 1)
      return;
    builder.create<transform::LoopUnrollOp>(loop,
                                            builder.getI64IntegerAttr(factor));
  };

  SmallVector<int64_t> vectorSizes(baseVectorSizes);

  // All generated reduction computations are tiled down to one element
  // along this iterator before vectorization.
  vectorSizes[reductionDim] = 1;

  auto tilingIndicator = makeTilingIndicator(vectorSizes.size(), reductionDim);

  // inner_parallel inserts a parallel iterator after the reduction.
  auto splitTilingIndicator =
      makeTilingIndicator(vectorSizes.size() + 1, reductionDim + 1);

  SmallVector<int64_t> splitVectorSizes = vectorSizes;
  splitVectorSizes.insert(splitVectorSizes.begin() + reductionDim + 1, 1);

  // Emit one transform sequence per tree level (e.g. 8 -> 4 -> 2 partial rows).
  // The final pair is handled below before combining with the original init.
  for (int64_t currentReductionSize = reductionSize; currentReductionSize > 2;
       currentReductionSize /= 2) {
    int64_t numPartials = currentReductionSize / 2;

    auto split = builder.create<transform::SplitReductionOp>(
        reduceOpHandle,
        /*splitFactor=*/numPartials,
        /*insertSplitDimension=*/reductionDim,
        /*innerParallel=*/true);

    // Preserve the fill annotation when tiling and fusing its producer.
    annotateForVectorization(split.getFillOp(), prefix + "_block_fill",
                             vectorSizes);

    auto splitTiling = builder.create<transform::FuseOp>(
        builder.getType<transform::AnyOpType>(),
        TypeRange{builder.getType<transform::AnyOpType>()},
        split.getSplitLinalgOp(),
        builder.getI64ArrayAttr(splitTilingIndicator));

    auto pairTiling = builder.create<transform::TileUsingForOp>(
        splitTiling.getTransformed(), tilingIndicator);

    // Annotate before cloning operations through unrolling.
    annotateForVectorization(pairTiling.getTiledLinalgOp(),
                             prefix + "_block_split_reduce", splitVectorSizes);

    unroll(pairTiling.getLoops().front(), 2);
    unroll(splitTiling.getLoops().front(), numPartials);

    reduceOpHandle = split.getCombiningLinalgOp();
  }

  // Accumulate the final pair separately from the original destination.
  if (reductionSize >= 2) {
    auto pairTiling = builder.create<transform::TileReductionUsingForOp>(
        reduceOpHandle, tilingIndicator);

    annotateForVectorization(pairTiling.getFillOp().front(),
                             prefix + "_pair_fill", vectorSizes);

    annotateForVectorization(pairTiling.getSplitLinalgOp(),
                             prefix + "_pair_reduce", vectorSizes);

    unroll(pairTiling.getForOp(), 2);

    reduceOpHandle = pairTiling.getCombiningLinalgOp();

    // Vectorization does not support linalg.reduce with dynamic sizes.
    // So we convert linalg.reduce to linalg.generic here.
    reduceOpHandle = builder.create<transform::GeneralizeOp>(
        builder.getType<transform::AnyOpType>(), reduceOpHandle);
  }

  annotateForVectorization(reduceOpHandle, prefix + "_combine", vectorSizes);

  return reduceOpHandle;
}

static Value tileReductionOpTreeReduce(
    OpBuilder &baseBuilder, transform::SequenceOp seqOp, Operation *op,
    Value &reduceOpHandle, SmallVector<int64_t> tileSize, std::string label,
    SmallVector<std::pair<std::string, SmallVector<int64_t>>>
        &otherVectorizableOps) {
  assert(isa<linalg::LinalgOp>(op) && "linalg op expected");
  auto reductionOp = cast<linalg::LinalgOp>(op);

  // `shouldUseTreeReduction` should guarantee that these constraints hold.
  assert(reductionOp.getNumParallelLoops() > 0);
  assert(reductionOp.getNumReductionLoops() == 1);
  assert(tileSize.size() == reductionOp.getNumLoops());

  ImplicitLocOpBuilder builder(seqOp->getLoc(), baseBuilder);

  SmallVector<unsigned> reductionDims;
  reductionOp.getReductionDims(reductionDims);
  unsigned reductionDim = reductionDims.front();
  uint64_t reductionSize = reductionOp.getStaticLoopRanges()[reductionDim];

  // Annotate every operation, but register each label for vectorization once.
  llvm::StringSet<> vectorizedLabels;
  auto annotateForVectorization =
      [&builder, &vectorizedLabels,
       &otherVectorizableOps](Value handle, const std::string &opLabel,
                              ArrayRef<int64_t> vectorSizes) {
        builder.create<transform::AnnotateOp>(handle, opLabel, nullptr);

        if (!vectorizedLabels.insert(opLabel).second)
          return;

        otherVectorizableOps.emplace_back(opLabel,
                                          SmallVector<int64_t>(vectorSizes));
      };

  // 1. Tile the original parallel dimensions.
  SmallVector<unsigned> parallelDims;
  reductionOp.getParallelDims(parallelDims);

  SmallVector<int64_t> parallelTileSizes(reductionOp.getNumLoops(), 0);
  for (unsigned dim : parallelDims)
    parallelTileSizes[dim] = tileSize[dim];

  auto tiledReduction = builder.create<transform::TileUsingForOp>(
      reduceOpHandle, parallelTileSizes);

  Value outerLoop = tiledReduction.getLoops().front();
  reduceOpHandle = tiledReduction.getTiledLinalgOp();

  // 2. Fold the tail into the largest power-of-two prefix.
  uint64_t mainRedSize = llvm::bit_floor(reductionSize);
  if (reductionSize != mainRedSize)
    reduceOpHandle =
        foldTreeReductionTail(builder, reduceOpHandle, tileSize, reductionDim,
                              mainRedSize, label, annotateForVectorization);

  // Apply cleanup to avoid redundant extract/insert slices.
  auto cleanup = [&builder](Value loop) {
    builder.create<transform::ApplyPatternsOp>(loop, [](OpBuilder &innerBuilder,
                                                        Location loc) {
      innerBuilder.create<transform::ApplyCanonicalizationPatternsOp>(loc);
      innerBuilder
          .create<transform::ApplyMergeConsecutiveInsertExtractSlicePatternsOp>(
              loc);
      innerBuilder.create<transform::ApplyForwardExtractSlicePatternsOp>(loc);
    });
  };

  // 3. Build the main tree-reduce transform sequence.

  // Choose a row count that emits at most 16 input vector loads per tree.
  // Account for the possibility that the reduction is fused with another op.
  // For example, a reduction fused with mul reads 2 tensor inputs per row,
  // so each tree handles at most 8 rows.
  uint64_t maxRowsPerTree = getMaxRowsPerTree(reductionOp);

  uint64_t currentReductionSize = mainRedSize;
  unsigned stage = 0;

  while (currentReductionSize > maxRowsPerTree) {
    const uint64_t treeDepth = currentReductionSize / maxRowsPerTree;
    const std::string prefix = label + "_stage_" + std::to_string(stage++);

    // Split the current reduction into two reductions (%partials and
    // %combined):
    //
    // For example, with 16 input rows and groups of 4:
    // Before:
    //   %combined = linalg.reduce ins(%input : tensor<16x64xf32>)
    //       outs(%init : tensor<64xf32>) dimensions = [0] { ... }
    // After:
    //   %rows = tensor.expand_shape %input [[0, 1], [2]]
    //       output_shape [4, 4, 64] : tensor<16x64xf32>
    //       into tensor<4x4x64xf32>
    //   %empty = tensor.empty() : tensor<4x64xf32>
    //   %zero = linalg.fill ins(%cst : f32)
    //       outs(%empty : tensor<4x64xf32>) -> tensor<4x64xf32>
    //   %partials = linalg.reduce ins(%rows : tensor<4x4x64xf32>)
    //       outs(%zero : tensor<4x64xf32>) dimensions = [0] { ... }
    //   %combined = linalg.reduce ins(%partials : tensor<4x64xf32>)
    //       outs(%init : tensor<64xf32>) dimensions = [0] { ... }
    auto grouped = builder.create<transform::SplitReductionOp>(
        reduceOpHandle,
        /*splitFactor=*/treeDepth,
        /*insertSplitDimension=*/reductionDim,
        /*innerParallel=*/true);

    SmallVector<int64_t> groupFillVectorSizes = tileSize;
    groupFillVectorSizes[reductionDim] = 1;
    annotateForVectorization(grouped.getFillOp(), prefix + "_group_fill",
                             groupFillVectorSizes);

    SmallVector<int64_t> groupIndicator(tileSize.size() + 1, 0);
    groupIndicator[reductionDim + 1] = 1;

    // Tile the %partials reduction by its parallel dimension.
    // Each %row is a reduction over one parallel slice.
    // The next step converts this reduction into a tree.
    //
    // Before:
    //   %zero = linalg.fill ... -> tensor<4x64xf32>
    //   %partials = linalg.reduce ins(%rows : tensor<4x4x64xf32>)
    //       outs(%zero : tensor<4x64xf32>) dimensions = [0] { ... }
    // After:
    //   scf.for %j = %c0 to %c4 step %c1 {
    //     %zero_row = linalg.fill ... -> tensor<1x64xf32>
    //     %row = linalg.reduce ins(%tile : tensor<4x1x64xf32>)
    //         outs(%zero_row : tensor<1x64xf32>) dimensions = [0] { ... }
    //   }
    auto groupTiling = builder.create<transform::FuseOp>(
        builder.getType<transform::AnyOpType>(),
        TypeRange{builder.getType<transform::AnyOpType>()},
        grouped.getSplitLinalgOp(), builder.getI64ArrayAttr(groupIndicator));

    SmallVector<int64_t> innerVectorSizes = tileSize;
    innerVectorSizes.insert(innerVectorSizes.begin() + reductionDim + 1, 1);

    // Build the reduction tree from the %row reduction.
    emitReductionTree(builder, groupTiling.getTransformed(), maxRowsPerTree,
                      innerVectorSizes, reductionDim, prefix + "_group",
                      annotateForVectorization);
    cleanup(groupTiling.getLoops().front());

    // At the next loop iteration handle the %combined.
    reduceOpHandle = grouped.getCombiningLinalgOp();
    currentReductionSize = treeDepth;

    // The combining reduction has one tensor input, so its tree can handle
    // up to 16 rows within the same vector-load budget.
    constexpr unsigned maxRowsPerTreeForSingleInput = 16;
    maxRowsPerTree = maxRowsPerTreeForSingleInput;
  }

  // The remaining elements fit in a tree of at most maxRowsPerTree elements.
  reduceOpHandle = emitReductionTree(
      builder, reduceOpHandle, currentReductionSize, tileSize, reductionDim,
      label + "_finish", annotateForVectorization);
  cleanup(outerLoop);

  return outerLoop;
}

/// Tile a canonical RA reduction normally, but mark its dedicated loop for
/// the post-vectorization direct register-tree rewrite.  Unlike
/// tileReductionOpTreeReduce this does not create tensor.empty/fill/split
/// intermediates for the pairwise levels.
static Value
tileReductionOpRegisterTree(OpBuilder &builder, transform::SequenceOp seqOp,
                            Value linalgOpHandle, ArrayRef<int64_t> tileSize,
                            ArrayRef<int64_t> tileInterchange = {}) {
  auto tilingResult = builder.create<transform::TileUsingForOp>(
      seqOp.getLoc(), linalgOpHandle, tileSize, tileInterchange);
  Value loop = tilingResult.getLoops().front();
  builder.create<transform::AnnotateOp>(
      seqOp.getLoc(), loop,
      builder.getStringAttr(hfusion::kRegisterTreeReductionLoopAttr), nullptr);
  return loop;
}

/// For reduction op, tile_reduction_using_for has better performance than
/// tile_using_for. Firstly we should tile parallel axis by tile_using_for,
/// then tile reduction axis by tile_reduction_using_for.
static Value
tileReductionOp(OpBuilder &builder, transform::SequenceOp seqOp, Operation *op,
                Value &linalgOpHandle, SmallVector<int64_t> tileSize,
                std::string label,
                SmallVector<std::pair<std::string, SmallVector<int64_t>>>
                    &otherVectorizableOps) {
  assert(isa<linalg::LinalgOp>(op));
  auto reductionOp = cast<linalg::LinalgOp>(op);
  assert(reductionOp.getNumParallelLoops() > 0);
  assert(reductionOp.getNumReductionLoops() == 1);
  auto loc = seqOp->getLoc();
  // get parallel axis and tile.
  SmallVector<unsigned> parallelDims;
  reductionOp.getParallelDims(parallelDims);
  SmallVector<int64_t> parallelAxisTileSize(reductionOp.getNumLoops(), 0);
  for (auto i : parallelDims)
    parallelAxisTileSize[i] = tileSize[i];
  transform::TileUsingForOp parallelAxisTilingResult =
      builder.create<transform::TileUsingForOp>(loc, linalgOpHandle,
                                                parallelAxisTileSize);
  // get reduction axis and tile.
  SmallVector<unsigned> reductionDims;
  reductionOp.getReductionDims(reductionDims);
  SmallVector<int64_t> reductionAxisTileSize(reductionOp.getNumLoops(), 0);
  for (auto i : reductionDims)
    reductionAxisTileSize[i] = tileSize[i];
  transform::TileReductionUsingForOp reductionAxisTilingResult =
      builder.create<transform::TileReductionUsingForOp>(
          loc, parallelAxisTilingResult.getTiledLinalgOp(),
          reductionAxisTileSize);
  builder.create<transform::AnnotateOp>(
      loc, reductionAxisTilingResult.getForOp(), "reductionLoop", nullptr);
  // fillOp and combiningLinalgOp should also be vectorized, here we add them
  // into otherVectorizableOps which will be vectorized after tiling and
  // fusing.
  for (auto it : llvm::enumerate(reductionAxisTilingResult.getFillOp())) {
    Value fillOp = it.value();
    std::string fillOpLabel = label + "_fill_" + std::to_string(it.index());
    builder.create<transform::AnnotateOp>(loc, fillOp, fillOpLabel, nullptr);
    otherVectorizableOps.push_back(std::make_pair(fillOpLabel, tileSize));
  }
  std::string splitLinalgOpLabel = label + "_split";
  builder.create<transform::AnnotateOp>(
      loc, reductionAxisTilingResult.getSplitLinalgOp(), splitLinalgOpLabel,
      nullptr);
  otherVectorizableOps.push_back(std::make_pair(splitLinalgOpLabel, tileSize));
  // If combiningLinalgOp(is a linalg.reduce op) has dyncamic shape, it
  // cannot be vectorized, so we convert it to a linalg.generic op.
  Value generalizedCombiningLinalgOp = builder.create<transform::GeneralizeOp>(
      loc, builder.getType<transform::AnyOpType>(),
      reductionAxisTilingResult.getCombiningLinalgOp());
  std::string combiningLinalgOpLabel = label + "_combining";
  builder.create<transform::AnnotateOp>(loc, generalizedCombiningLinalgOp,
                                        combiningLinalgOpLabel, nullptr);
  otherVectorizableOps.push_back(
      std::make_pair(combiningLinalgOpLabel, tileSize));
  return parallelAxisTilingResult.getLoops().front();
}

// Wrap each fused node's ops — which are contiguous and block-ordered — in a
// single scope.scope. scope.scope is not isolated-from-above, so operands
// defined before the node stay visible inside the region for free; only results
// consumed by ops outside the node need to be forwarded through scope.return.
// It carries `no_inline` so the later canonicalization/InlineScope passes leave
// it in place (unlike scf.execute_region, which canonicalization eagerly
// inlines away). The scope keeps every op the node lowers to, including the
// final combining vector ops of a full (0-d) reduction that land after the
// reduction loop, in one region so OutlineVectorFunction is able to recognize
// them as an outline target.
// TODO: Provide scope-based outlining (see #651, 1.2-1.3). At this time it is
// used only to check that scope wrapping doesn't alter the semantics.
static void wrapNodesInScope(Block *block, PlanContext &ctx) {
  if (ctx.nodes().empty())
    return;
  MLIRContext *context = block->getParentOp()->getContext();
  for (auto &node : ctx.nodes()) {
    Operation *first = *node->ops().begin();

    analysis::VFFusionBlock fusionBlock;
    for (Operation *op : node->ops())
      fusionBlock.fuseOp(op);
    SmallVector<Value> liveOut = fusionBlock.recomputeOutputs().takeVector();

    SmallVector<Type> liveOutTypes;
    liveOutTypes.reserve(liveOut.size());
    for (Value v : liveOut)
      liveOutTypes.push_back(v.getType());

    OpBuilder b(context);
    b.setInsertionPoint(first);
    auto scopeOp = b.create<scope::ScopeOp>(first->getLoc(), liveOutTypes,
                                            /*no_inline=*/true);
    scopeOp.getRegion().emplaceBlock();
    Block *regionBlock = &scopeOp.getRegion().front();

    for (Operation *op : node->ops())
      op->moveBefore(regionBlock, regionBlock->end());

    b.setInsertionPointToEnd(regionBlock);
    b.create<scope::ReturnOp>(scopeOp.getLoc(), liveOut);

    for (auto [idx, v] : llvm::enumerate(liveOut))
      v.replaceUsesWithIf(scopeOp.getResult(idx), [&](OpOperand &use) {
        return !scopeOp->isProperAncestor(use.getOwner());
      });

    // Mark the scope with the node's own `outlined-scope-target-N` label so
    // later phases treat the ops it contains as an outline target.
    scopeOp->setAttr(node->getScopeLabel(), b.getUnitAttr());
    scopeOp->setAttr(kNodeScopeAttr, b.getUnitAttr());
  }
}

static void
collectFusableFuncInModule(ModuleOp moduleOp,
                           SmallVector<func::FuncOp> &fusableFuncList) {
  moduleOp->walk([&](func::FuncOp func) {
    auto fusionKind = mlir::hfusion::tryGetFusionKind(func);
    if (hacc::utils::isDevice(func)) {
      if (fusionKind.has_value() &&
          (fusionKind.value() == mlir::hfusion::FusionKind::ShallowCV ||
           fusionKind.value() == mlir::hfusion::FusionKind::SingleCube)) {
        // Skip this for now
      } else
        fusableFuncList.push_back(func);
    }
  });
}

class AutoVectorizeV2 : public impl::AutoVectorizeV2Base<AutoVectorizeV2> {
public:
  explicit AutoVectorizeV2(const AutoVectorizeV2Options &options)
      : AutoVectorizeV2Base(options) {}
  void runOnOperation() override;

private:
  void buildTileAndFuseTransformSequenceForBlock(
      OpBuilder &builder, transform::SequenceOp seqOp, Block *block,
      SmallVector<std::pair<std::string, SmallVector<int64_t>>>
          &otherVectorizableOps,
      PlanContext &result);
  void buildVectorizeTransformSequence(
      OpBuilder &builder, transform::SequenceOp seqOp,
      SmallVector<std::pair<std::string, SmallVector<int64_t>>>
          &otherVectorizableOps,
      PlanContext &result);
  Value getOpTransformHandle(StringRef label, OpBuilder &builder,
                             transform::SequenceOp seqOp);
  void planFuseSiblingForLeafNodes(Block *block, PlanContext &result);
  void planFuseProducersIntoConsumers(Block *block, PlanContext &result);
  void planFuseProducerIntoFusedNode(Block *block, Operation *producer,
                                     PlanContext &result);
  void tileAndFuseSiblingForLeafNodes(
      OpBuilder &builder, transform::SequenceOp seqOp, PlanContext &result,
      SmallVector<std::pair<std::string, SmallVector<int64_t>>>
          &otherVectorizableOps);
  void fuseProducersIntoConsumers(
      OpBuilder &builder, transform::SequenceOp seqOp, PlanContext &result,
      SmallVector<std::pair<std::string, SmallVector<int64_t>>>
          &otherVectorizableOps);
  void applyCleanUp(OpBuilder &builder, transform::SequenceOp seqOp,
                    StringRef tiledLoopLabel = {});
  void sortFunc(func::FuncOp func);
  transform::SequenceOp buildTransformSequence(func::FuncOp func,
                                               RetriedOptions &retryCtx,
                                               OpBuilder &builder);
  void emitTransformSequenceIR(func::FuncOp func, RetriedOptions &retryCtx,
                               OpBuilder &builder);
  LogicalResult runAttempt(func::FuncOp func, RetriedOptions &retryCtx,
                           OpBuilder &builder, IRRewriter &rewriter);
  LogicalResult vectorize(func::FuncOp func, RetriedOptions &retryCtx,
                          OpBuilder &builder);
};

void AutoVectorizeV2::planFuseSiblingForLeafNodes(Block *block,
                                                  PlanContext &ctx) {
  // Collect leafNodes in the block
  SmallVector<Operation *> leafNodes;
  block->walk([&](Operation *op) {
    if (isOpInBlock(op, block) && isFusableOutputNode(op, ctx)) {
      leafNodes.push_back(op);
    }
  });
  if (leafNodes.empty())
    return;
  // Group leafNodes, all leafNodes in the same group will be fused siblings
  for (auto *leafNode : leafNodes) {
    if (ctx.size() == 0) {
      ctx.add(leafNode);
      continue;
    }
    if (isMemrefLinalgOp(leafNode)) {
      ctx.add(leafNode);
      continue;
    }

    bool isInserted = false;
    for (auto &node : ctx.nodes()) {
      if (!node->canAccept(leafNode))
        continue;
      if (!canShareTreeReductionSiblingLoop(leafNode, node, ctx, treeReduce))
        continue;
      if (llvm::any_of(node->leafOps(), [&](Operation *otherLeafNode) {
            return isProducerConsumed(leafNode, otherLeafNode);
          }))
        continue;
      node->addLeaf(leafNode);
      isInserted = true;
      break;
    }

    if (!isInserted) {
      ctx.add(leafNode);
    }
  }
}

// Determine how to fuse producers layer by layer.
void AutoVectorizeV2::planFuseProducersIntoConsumers(Block *block,
                                                     PlanContext &ctx) {
  std::queue<Operation *> queue;
  for (auto &node : ctx.nodes()) {
    for (Operation *leafNode : node->leafOps()) {
      queue.push(leafNode);
    }
  }
  while (!queue.empty()) {
    auto *consumer = queue.front();
    queue.pop();
    for (Value operand : consumer->getOperands()) {
      Operation *producer = operand.getDefiningOp();
      if (isFusableOp(producer)) {
        // This producer has already been processed in the traversal.
        if (!isOpInBlock(producer, block) || ctx.getInfo(producer).processed)
          continue;

        // Traverse only after every fusable user has been processed, whether
        // it was merged into a node or deliberately left standalone.
        if (llvm::all_of(producer->getUsers(), [&](Operation *user) {
              if (isFusableOp(user))
                return ctx.getInfo(user).processed;
              return true;
            })) {
          planFuseProducerIntoFusedNode(block, producer, ctx);
          // Record that the traversal handled this producer, regardless of
          // whether it was merged into a node.
          ctx.getInfo(producer).processed = true;
          queue.push(producer);
        }
      }
    }
  }
}

void AutoVectorizeV2::planFuseProducerIntoFusedNode(Block *block,
                                                    Operation *producer,
                                                    PlanContext &ctx) {
  FusableOpInfo &producerInfo = ctx.getInfo(producer);
  std::shared_ptr<FusedNode> bestFusedNode =
      findBestFusedNodeForProducer(block, producer, ctx, vectorLength);
  // Apply the same one-tree-per-node invariant when a reduction is accepted as
  // a producer rather than entering the fallback-leaf path below.
  if (bestFusedNode) {
    bool producerUsesRegisterTree =
        treeReduce && hfusion::shouldUseRegisterTreeReduction(producer);
    bool nodeUsesRegisterTree =
        treeReduce && llvm::any_of(bestFusedNode->ops(), [](Operation *op) {
          return hfusion::shouldUseRegisterTreeReduction(op);
        });
    if (producerUsesRegisterTree || nodeUsesRegisterTree ||
        (!getTreeReductionParallelDims(producer, treeReduce).empty() &&
         llvm::any_of(bestFusedNode->ops(), [&](Operation *fusedOp) {
           return !getTreeReductionParallelDims(fusedOp, treeReduce).empty();
         })))
      bestFusedNode.reset();
  }
  if (bestFusedNode) {
    bestFusedNode->addProducer(producer);

    // consumer leafNodes should interchange when tiling because of reduction
    // producer.
    if (producerInfo.numReductionLoops) {
      for (OpOperand &use : producer->getUses()) {
        Operation *user = use.getOwner();
        if (bestFusedNode->containsLeaf(user)) {
          // FIXME: here only find common axis for LinalgOp, also should find
          // for non LinalgOp(interleave, deinterleave...)
          if (auto consumer = dyn_cast<linalg::LinalgOp>(user)) {
            SmallVector<int64_t> commonAxis;
            AffineMap indexingMap = consumer.getMatchingIndexingMap(&use);
            for (AffineExpr e : indexingMap.getResults()) {
              if (auto d = dyn_cast<AffineDimExpr>(e)) {
                commonAxis.push_back(d.getPosition());
              }
            }
            for (Operation *leafNode : bestFusedNode->leafOps())
              interchangeForLeafNodes(commonAxis, ctx.getInfo(leafNode));
            break;
          }
        }
      }
    }
  } else {
    // expand_shape has no tile transform of its own — only vsstb-fused paths
    // can tile it.
    // Leaving it standalone is fine: the caller marks it processed, so it no
    // longer blocks its producers.
    if (isExpandShapeOpCanFuseIntoVsstbPatternTranspose(producer))
      return;

    bool isInserted = false;
    for (auto &node : ctx.nodes()) {
      if (!node->canAccept(producer, AcceptContext::FallbackLeaf))
        continue;
      if (!canShareTreeReductionSiblingLoop(producer, node, ctx, treeReduce))
        continue;
      if (llvm::any_of(node->leafOps(), [&](Operation *otherLeafNode) {
            return isProducerConsumed(producer, otherLeafNode);
          }))
        continue;
      node->addLeaf(producer);
      isInserted = true;
      break;
    }
    if (!isInserted) {
      ctx.add(producer);
    }
  }
}

Value AutoVectorizeV2::getOpTransformHandle(StringRef label, OpBuilder &builder,
                                            transform::SequenceOp seqOp) {
  DictionaryAttr opAttr = builder.getDictionaryAttr(
      builder.getNamedAttr(label, builder.getUnitAttr()));
  Value linalgOpHandle =
      builder
          .create<transform::MatchOp>(
              seqOp.getLoc(), builder.getType<transform::AnyOpType>(),
              seqOp.getBodyBlock()->getArguments().front(), ArrayAttr(),
              transform::MatchInterfaceEnumAttr{}, opAttr, DictionaryAttr{},
              TypeAttr{}, ArrayAttr{})
          .getResults();
  return linalgOpHandle;
}

//===----------------------------------------------------------------------===//
// The three-step plan: outer tile, column split, structured.tree_reduce_ra.
//===----------------------------------------------------------------------===//

// Emits the three-step RA tree-reduce plan for a candidate: tile the outer
// parallel (batch) dims so the tree body sees one batch element per
// iteration, split the innermost parallel dim into vector-length column
// chunks, then emit the structured.tree_reduce_ra op that rewrites the
// reduction axis in place.  Only loops that provably make more than one trip
// are emitted: a single-trip tile loop would be erased mid-sequence by
// eliminate-single-iteration-scf-for (producer fusion runs that pass
// function-wide) and strand the tree outside every labeled loop.
static Value emitTreeReduceRAPlan(OpBuilder &builder,
                                  transform::SequenceOp seqOp, Operation *op,
                                  Value handle, FusableOpInfo &info,
                                  PlanContext &ctx) {
  auto linalgOp = cast<linalg::LinalgOp>(op);
  auto loc = seqOp->getLoc();
  SmallVector<unsigned> reductionDims;
  linalgOp.getReductionDims(reductionDims);
  unsigned reductionDim = reductionDims.front();
  unsigned numLoops = linalgOp.getNumLoops();
  auto inputTy =
      cast<RankedTensorType>(linalgOp.getDpsInputOperand(0)->get().getType());
  // The column chunk is sized in f32-equivalent elements (64 lanes =
  // 2048 bits, the width the AVE lowering accepts) for every float candidate
  // — a narrow (f16/bf16) chunk of 64 elements upcasts to a 64-lane f32
  // compute vector; a 128-lane narrow chunk would upcast to a 4096-bit f32
  // vector that crashes the AVE bits check.  ctx.getVectorLength() is a byte
  // length (256 = 8 blocks × 32 bytes), so kF32ByteWidth (4) f32
  // bytes/element gives the 64-element chunk.
  constexpr int64_t kF32ByteWidth = 4;
  const int64_t VL = ctx.getVectorLength() / kF32ByteWidth;

  // Outer parallel tile: batch dims (before the reduction) tiled by the plan
  // size, the reduction and the vector-chunk dim left to the steps below.
  // The plan size is 1 here, so only batch dims wider than their tile make a
  // multi-trip loop; narrower ones stay inside the op.
  SmallVector<int64_t> outerSizes(numLoops, 0);
  bool hasOuterLoop = false;
  for (unsigned d = 0; d + 1 < numLoops; ++d) {
    if (d == reductionDim || inputTy.getDimSize(d) <= info.tileSize[d])
      continue;
    // The tree reads every tiled batch dimension at offset 0, so a tiled
    // dimension must keep exactly one row in the slice; a multi-row tile
    // (the vsstb multi-axis tile path can emit one) would fold only row 0.
    // The interpreter-side emitTreeReduceRA enforces the same contract with
    // a definite failure.
    assert(info.tileSize[d] == 1 && "RA tree plan tiles batch dims by 1 only");
    outerSizes[d] = info.tileSize[d];
    hasOuterLoop = true;
  }

  Value tiledHandle = handle;
  Value outerLoopHandle;
  if (hasOuterLoop) {
    auto outerTile =
        builder.create<transform::TileUsingForOp>(loc, handle, outerSizes);
    tiledHandle = outerTile.getTiledLinalgOp();
    outerLoopHandle = outerTile.getLoops().front();
  }

  // Inner column split: chunk the innermost parallel dim into vector-length
  // pieces, so each tree iteration folds R rows for one chunk.  The split is
  // emitted unconditionally: candidates with an inner extent above the chunk
  // size make a multi-trip loop, candidates at or below it (e.g. [32,32],
  // [16,64]) make a single-trip loop.  Either way the mask stays
  // loop-dependent: tiling materializes the column slice extent as affine.min
  // over the loop induction variable, so create_mask binds a runtime
  // tensor.dim and LICM cannot hoist a constant mask out of the labeled
  // loops.  A single-trip column loop survives the leaf path (applyCleanUp
  // runs no function-wide single-iteration elimination), but
  // fuseProducersIntoConsumers runs eliminate-single-iteration-scf-for
  // function-wide after every producer fusion.  The unwind can only strand
  // the tree when the labeled host loop is itself single-trip, and that
  // combination is not reachable today: a redDim=0 output (the only shape
  // whose sole host is the single-trip column loop) produces a 1-D result,
  // and 1-D consumers never fuse (measured), so the function-wide
  // elimination never runs for it.  Whether some future consumer topology
  // changes that is a known limitation to be settled by outline/verifier
  // end-to-end tests.
  SmallVector<int64_t> innerSizes(numLoops, 0);
  innerSizes[numLoops - 1] = VL;
  auto innerTile =
      builder.create<transform::TileUsingForOp>(loc, tiledHandle, innerSizes);
  tiledHandle = innerTile.getTiledLinalgOp();
  Value columnLoopHandle = innerTile.getLoops().front();

  LLVM_DEBUG({
    std::string outerStr;
    std::string innerStr;
    llvm::raw_string_ostream osO(outerStr);
    llvm::raw_string_ostream osI(innerStr);
    llvm::interleaveComma(outerSizes, osO);
    llvm::interleaveComma(innerSizes, osI);
    llvm::dbgs() << "[tree-reduce-ra] plan outerTile=[" << osO.str()
                 << "] colTile=[" << osI.str() << "] colLoopTrips="
                 << (inputTy.getDimSize(numLoops - 1) + VL - 1) / VL << "\n";
  });

  // In-place vs buffered: the tree may write its fold results back into the
  // input rows only when the input's root value has no observers besides
  // this reduction (see inputExclusiveForTreeReduce) and the rows can hold
  // the f32 partials the tree folds.  A narrow (f16/bf16) input keeps the
  // buffered route: its rows cannot receive the f32 vectors the tree
  // reads/writes, and a narrow working buffer would round every fold step.
  // Shared inputs (e.g. an exp tensor that a later division reads) keep the
  // buffered route as well.
  bool inPlace =
      inputExclusiveForTreeReduce(linalgOp) && inputTy.getElementType().isF32();
  LLVM_DEBUG({
    llvm::dbgs() << "[tree-reduce-ra] inPlace=" << (inPlace ? "true" : "false")
                 << "\n";
  });

  builder.create<transform::TreeReduceRAOp>(loc, tiledHandle,
                                            static_cast<int64_t>(VL), inPlace);

  return outerLoopHandle ? outerLoopHandle : columnLoopHandle;
}

void AutoVectorizeV2::tileAndFuseSiblingForLeafNodes(
    OpBuilder &builder, transform::SequenceOp seqOp, PlanContext &ctx,
    SmallVector<std::pair<std::string, SmallVector<int64_t>>>
        &otherVectorizableOps) {
  auto loc = seqOp->getLoc();
  for (auto &node : ctx.nodes()) {
    alignTreeReductionSiblingLoops(node, ctx, treeReduce);
    // RA-shape candidates take the tree_reduce_ra materialization route;
    // non-RA ops keep their plain tiling.  Fusing a single-trip column loop
    // marks its working tensor multi_buffer=2 (MarkMultiBufferPass), which
    // can overflow the UB budget — PlanMemory reports the failure and the
    // pipeline retries.
    SmallVector<Value> tiledLoopHandles;
    bool hasFillOp = false;
    for (Operation *leafNode : node->leafOps()) {
      if (mlir::hfusion::isFillOp(leafNode))
        hasFillOp = true;
      FusableOpInfo &leafNodeInfo = ctx.getInfo(leafNode);
      Value leafNodeHandle =
          getOpTransformHandle(leafNodeInfo.label, builder, seqOp);
      if (hfusion::shouldUseTileReductionUsingForV2(leafNode)) {
        tiledLoopHandles.push_back(tileReductionOp(
            builder, seqOp, leafNode, leafNodeHandle, leafNodeInfo.tileSize,
            leafNodeInfo.label, otherVectorizableOps));
      } else if (treeReduce &&
                 hfusion::shouldUseRegisterTreeReduction(leafNode)) {
        tiledLoopHandles.push_back(tileReductionOpRegisterTree(
            builder, seqOp, leafNodeHandle, leafNodeInfo.tileSize,
            leafNodeInfo.tileInterchange));
      } else if (treeReduce && hfusion::shouldUseTreeReduction(leafNode)) {
        tiledLoopHandles.push_back(tileReductionOpTreeReduce(
            builder, seqOp, leafNode, leafNodeHandle, leafNodeInfo.tileSize,
            leafNodeInfo.label, otherVectorizableOps));
      } else if (treeReduce && isTreeReduceRACandidate(leafNode)) {
        // Gated by the same tree-reduce switch as the legacy lanes above, so
        // mode=off / --enable-tree-reduce=false disables this route too; the
        // legacy lanes claim their shapes first, this lane takes the rest.
        tiledLoopHandles.push_back(emitTreeReduceRAPlan(
            builder, seqOp, leafNode, leafNodeHandle, leafNodeInfo, ctx));
      } else {
        transform::TileUsingForOp tilingResult =
            builder.create<transform::TileUsingForOp>(
                loc, leafNodeHandle, leafNodeInfo.tileSize,
                leafNodeInfo.tileInterchange);
        tiledLoopHandles.push_back(tilingResult.getLoops().front());
        if (isVsstbPatternTransposeOp(leafNode)) {
          assert(tilingResult.getLoops().size() >= 2);
          builder.create<transform::AnnotateOp>(
              loc, tilingResult.getLoops()[1],
              builder.getStringAttr("unroll_for_vsstb"), nullptr);
        }
      }
    }
    // Establish the slice boundary before the first global cleanup. Reuse the
    // node label that is preserved when the sibling loops are fused.
    for (Value loop : tiledLoopHandles)
      builder.create<transform::AnnotateOp>(loc, loop, node->getLoopLabel(),
                                            nullptr);
    assert(!std::empty(tiledLoopHandles) &&
           "every leaf must produce at least one loop handle");
    applyCleanUp(builder, seqOp);
    Value fusedLoopHandle = tiledLoopHandles.front();
    for (Value nextLoopHandle : llvm::drop_begin(tiledLoopHandles)) {
      fusedLoopHandle =
          builder
              .create<transform::LoopFuseSiblingOp>(
                  loc, builder.getType<transform::AnyOpType>(),
                  /*target=*/fusedLoopHandle, /*source=*/nextLoopHandle)
              .getFusedLoop();
      fusedLoopHandle = builder
                            .create<transform::LoopFuseNestedSiblingsOp>(
                                loc, builder.getType<transform::AnyOpType>(),
                                fusedLoopHandle, /*recursive=*/true)
                            .getTransformed();
    }
    if (hasFillOp)
      builder.create<transform::AnnotateOp>(loc, fusedLoopHandle,
                                            "outlinedLoopWithFill", nullptr);
    builder.create<transform::AnnotateOp>(loc, fusedLoopHandle,
                                          node->getLoopLabel(), nullptr);
    if (tiledLoopHandles.size() > 1)
      applyCleanUp(builder, seqOp);
  }
}

void AutoVectorizeV2::fuseProducersIntoConsumers(
    OpBuilder &builder, transform::SequenceOp seqOp, PlanContext &ctx,
    SmallVector<std::pair<std::string, SmallVector<int64_t>>>
        &otherVectorizableOps) {
  auto loc = seqOp.getLoc();
  for (auto &node : ctx.nodes())
    for (Operation *producer : node->producerOps()) {
      FusableOpInfo &producerInfo = ctx.getInfo(producer);
      Value producerHandle =
          getOpTransformHandle(producerInfo.label, builder, seqOp);
      std::shared_ptr<FusedNode> fusedNode = producerInfo.fusedNode;
      Value containingLoopHandle =
          getOpTransformHandle(fusedNode->getLoopLabel(), builder, seqOp);
      builder.create<transform::ApplyPatternsOp>(
          loc, containingLoopHandle, [](OpBuilder &innerBuilder, Location loc) {
            innerBuilder.create<transform::ApplyCanonicalizationPatternsOp>(
                loc);
          });
      builder.create<transform::MergeProducerExtractUsesOp>(
          loc, producerHandle, containingLoopHandle);
      transform::FuseIntoContainingOp fuseIntoOp =
          builder.create<transform::FuseIntoContainingOp>(
              loc, builder.getType<transform::AnyOpType>(),
              builder.getType<transform::AnyOpType>(), producerHandle,
              containingLoopHandle);
      Value fusedOp = fuseIntoOp.getFusedOp();
      Value newContainingLoopHandle = fuseIntoOp.getNewContainingOp();
      if (hfusion::shouldUseTileReductionUsingForV2(producer)) {
        tileReductionOp(builder, seqOp, producer, fusedOp,
                        producerInfo.tileSize, producerInfo.label,
                        otherVectorizableOps);
      } else if (treeReduce &&
                 hfusion::shouldUseRegisterTreeReduction(producer)) {
        tileReductionOpRegisterTree(builder, seqOp, fusedOp,
                                    producerInfo.tileSize);
      } else if (treeReduce && hfusion::shouldUseTreeReduction(producer)) {
        tileReductionOpTreeReduce(builder, seqOp, producer, fusedOp,
                                  producerInfo.tileSize, producerInfo.label,
                                  otherVectorizableOps);
      } else if (treeReduce && isTreeReduceRACandidate(producer)) {
        // Every RA candidate (leaf or producer) takes the materialization
        // route of the AV2 tree-reduce.  The producer is already fused into
        // the containing loop, so its tree-reduce loops nest inside the
        // labeled containing loop.
        emitTreeReduceRAPlan(builder, seqOp, producer, fusedOp, producerInfo,
                             ctx);
      } else if (!isa<tensor::ExpandShapeOp>(producer)) {
        builder.create<transform::TileUsingForOp>(loc, fusedOp,
                                                  producerInfo.tileSize);
      }
      builder.create<transform::ApplyPatternsOp>(
          loc, newContainingLoopHandle,
          [](OpBuilder &innerBuilder, Location loc) {
            innerBuilder.create<transform::ApplyCanonicalizationPatternsOp>(
                loc);
          });
      Value funcHandle = builder.create<transform::MatchOp>(
          loc, seqOp.getBodyBlock()->getArguments().front(),
          ArrayRef<StringRef>({func::FuncOp::getOperationName()}));
      builder.create<transform::EliminateSingleIterationScfForOp>(loc,
                                                                  funcHandle);
      applyCleanUp(builder, seqOp, fusedNode->getLoopLabel());
    }
}

void AutoVectorizeV2::buildTileAndFuseTransformSequenceForBlock(
    OpBuilder &builder, transform::SequenceOp seqOp, Block *block,
    SmallVector<std::pair<std::string, SmallVector<int64_t>>>
        &otherVectorizableOps,
    PlanContext &ctx) {
  ctx.resetForBlock();
  ctx.constraint().compute(block, ctx);
  planFuseSiblingForLeafNodes(block, ctx);
  planFuseProducersIntoConsumers(block, ctx);
  // Only multi-op nodes went through consolidation. Verify their common
  // parent once, after both planning steps have finished reordering the block.
  if (llvm::any_of(ctx.nodes(),
                   [](const auto &node) { return node->size() > 1; }) &&
      failed(verify(block->getParentOp())))
    llvm::report_fatal_error("AV2 fusion planning produced invalid IR");
  ctx.computeTileSize();
  if (ctx.getEnableScopeWrapping())
    wrapNodesInScope(block, ctx);
#ifndef NDEBUG
  LLVM_DEBUG(llvm::dbgs() << "========Dumping LeafNodeGroups begin========\n");
  for (auto &node : ctx.nodes()) {
    LLVM_DEBUG(llvm::dbgs() << "========Dumping group========\n");
    for (auto op : node->leafOps()) {
      LLVM_DEBUG(llvm::dbgs() << *op);
      LLVM_DEBUG(llvm::dbgs() << "\n");
      LLVM_DEBUG(llvm::dbgs() << "----shape:[");
      for (auto i : ctx.getInfo(op).shape)
        LLVM_DEBUG(llvm::dbgs() << i << ",");
      LLVM_DEBUG(llvm::dbgs() << "]----\n");
      LLVM_DEBUG(llvm::dbgs() << "----tilesize:[");
      for (auto i : ctx.getInfo(op).tileSize)
        LLVM_DEBUG(llvm::dbgs() << i << ",");
      LLVM_DEBUG(llvm::dbgs() << "]----\n");
    }
    LLVM_DEBUG(llvm::dbgs() << "\n");
  }
  LLVM_DEBUG(llvm::dbgs() << "====Dumping ProducersToBeFusedInto begin====\n");
  for (auto &node : ctx.nodes()) {
    for (auto op : node->producerOps()) {
      LLVM_DEBUG(llvm::dbgs() << *op);
      LLVM_DEBUG(llvm::dbgs() << "\n");
      LLVM_DEBUG(llvm::dbgs() << "----shape:[");
      for (auto i : ctx.getInfo(op).shape)
        LLVM_DEBUG(llvm::dbgs() << i << ",");
      LLVM_DEBUG(llvm::dbgs() << "]----\n");
      LLVM_DEBUG(llvm::dbgs() << "----tilesize:[");
      for (auto i : ctx.getInfo(op).tileSize)
        LLVM_DEBUG(llvm::dbgs() << i << ",");
      LLVM_DEBUG(llvm::dbgs() << "]----\n");
    }
  }
#endif
  tileAndFuseSiblingForLeafNodes(builder, seqOp, ctx, otherVectorizableOps);
  fuseProducersIntoConsumers(builder, seqOp, ctx, otherVectorizableOps);
}

void AutoVectorizeV2::buildVectorizeTransformSequence(
    OpBuilder &builder, transform::SequenceOp seqOp,
    SmallVector<std::pair<std::string, SmallVector<int64_t>>>
        &otherVectorizableOps,
    PlanContext &result) {
  auto loc = seqOp.getLoc();
  for (auto info : result.opInfos()) {
    // Standalone processed ops carry no tile size; do not vectorize them.
    if (info.second.processed && !info.second.fusedNode)
      continue;
    // Here only vectorize LinalgOp, interleave/deinterleave will be vectorized
    // in convert-hfusion-to-hivmave pass.
    if (isa<linalg::LinalgOp>(info.first)) {
      FusableOpInfo &opInfo = info.second;
      builder.create<transform::VectorizeOp>(
          loc, getOpTransformHandle(opInfo.label, builder, seqOp),
          SmallVector<Value>(), opInfo.tileSize, nullptr,
          SmallVector<bool>(opInfo.tileSize.size(), false));
    }
  }
  for (auto vectorizableOp : otherVectorizableOps) {
    builder.create<transform::VectorizeOp>(
        loc, getOpTransformHandle(vectorizableOp.first, builder, seqOp),
        SmallVector<Value>(), vectorizableOp.second, nullptr,
        SmallVector<bool>(vectorizableOp.second.size(), false));
  }
}

void AutoVectorizeV2::applyCleanUp(OpBuilder &builder,
                                   transform::SequenceOp seqOp,
                                   StringRef tiledLoopLabel) {
  auto loopLikeAttr = transform::MatchInterfaceEnumAttr::get(
      builder.getContext(), transform::MatchInterfaceEnum::LoopLikeInterface);
  Value loopLikeHandle = builder
                             .create<transform::MatchOp>(
                                 builder.getInsertionPoint()->getLoc(),
                                 builder.getType<transform::AnyOpType>(),
                                 seqOp.getBodyBlock()->getArguments().front(),
                                 ArrayAttr(), loopLikeAttr, DictionaryAttr(),
                                 DictionaryAttr{}, TypeAttr{}, ArrayAttr{})
                             .getResults();
  builder.create<transform::ApplyLoopInvariantCodeMotionWithSliceBoundaryOp>(
      loopLikeHandle.getLoc(), loopLikeHandle);

  Location loc = seqOp.getLoc();
  Value target;
  if (tiledLoopLabel.empty()) {
    target = builder.create<transform::MatchOp>(
        loc, seqOp.getBodyBlock()->getArgument(0),
        ArrayRef<StringRef>({func::FuncOp::getOperationName()}));
  } else {
    // Loop promotion consumes the function handle. Match the labeled consumer
    // again to find its current parent.
    Value tiledLoop = getOpTransformHandle(tiledLoopLabel, builder, seqOp);
    target = builder.create<transform::GetParentOp>(
        loc, builder.getType<transform::AnyOpType>(), tiledLoop,
        /*isolated_from_above=*/false, /*allow_empty_results=*/false,
        /*op_name=*/nullptr);
  }
  auto bodyBuilder = [](OpBuilder &innerBuilder, Location loc) {
    innerBuilder.create<transform::ApplyCanonicalizationPatternsOp>(loc);
    innerBuilder
        .create<transform::ApplyMergeConsecutiveInsertExtractSlicePatternsOp>(
            loc);
  };
  transform::ApplyPatternsOp applyPatternsOp =
      builder.create<transform::ApplyPatternsOp>(loc, target, bodyBuilder);
  applyPatternsOp.setApplyCse(true);
  applyPatternsOp.setDisablePatternsAttr(builder.getArrayAttr(
      SmallVector<Attribute>{builder.getStringAttr("SimplifyTrivialLoops")}));
}

transform::SequenceOp AutoVectorizeV2::buildTransformSequence(
    func::FuncOp func, RetriedOptions &retryCtx, OpBuilder &builder) {
  analysis::VFStackInfoBuilder vfStack{retryCtx.enableVFStackLimit};
  PlanContext ctx(retryCtx, vfStack, enableScopeWrapping);
  ctx.initFusableOpInfoFrom(func);
  SmallVector<std::pair<std::string, SmallVector<int64_t>>>
      otherVectorizableOps;

  transform::SequenceOp seqOp = buildTransformSequenceOp(builder, func);
  func.walk([&](Block *block) {
    if (scope::utils::isInCubeScope(block->getParentOp()) ||
        isCubeScopeOp(block->getParentOp()))
      return;

    if (isa<func::FuncOp, scf::ForOp, scf::IfOp, scf::WhileOp, scope::ScopeOp>(
            block->getParentOp()))
      buildTileAndFuseTransformSequenceForBlock(builder, seqOp, block,
                                                otherVectorizableOps, ctx);
  });
  // Normalize each scope after tiling: the reduction tiling creates the
  // accumulator tensor.empty inside the scope, and NormalizeScopeOp extracts it
  // so outlining forwards it as a VF argument instead of cloning a memref.alloc
  // into the VF body.
  if (enableScopeWrapping) {
    auto scopeMatch = builder.create<transform::MatchOp>(
        seqOp.getLoc(), seqOp.getBodyBlock()->getArguments().front(),
        ArrayRef<StringRef>({scope::ScopeOp::getOperationName()}));
    scopeMatch.setOpAttrsAttr(builder.getDictionaryAttr(
        builder.getNamedAttr(kNodeScopeAttr, builder.getUnitAttr())));
    builder.create<transform::NormalizeScopeOp>(seqOp.getLoc(),
                                                scopeMatch.getResults());
  }
  buildVectorizeTransformSequence(builder, seqOp, otherVectorizableOps, ctx);
  return seqOp;
}

void AutoVectorizeV2::emitTransformSequenceIR(func::FuncOp func,
                                              RetriedOptions &retryCtx,
                                              OpBuilder &builder) {
  // Emit mode materializes the payload tags and transform sequence for
  // debugging/replay only. It intentionally does not call the transform
  // interpreter, so the payload IR is left unvectorized.
  transform::SequenceOp seqOp = buildTransformSequence(func, retryCtx, builder);
  StringRef funcName = func.getSymName();
  func->setAttr(transform::TransformDialect::kTargetTagAttrName,
                builder.getStringAttr(
                    hfusion::auto_vectorize::getPayloadRootTag(funcName)));
  seqOp->setAttr(transform::TransformDialect::kTargetTagAttrName,
                 builder.getStringAttr(
                     hfusion::auto_vectorize::getTransformRootTag(funcName)));
}

LogicalResult AutoVectorizeV2::vectorize(func::FuncOp func,
                                         RetriedOptions &retryCtx,
                                         OpBuilder &builder) {
  transform::SequenceOp seqOp = buildTransformSequence(func, retryCtx, builder);

  transform::TransformOptions transformOptions;
  transformOptions.enableExpensiveChecks(false);
  LogicalResult result = transform::applyTransformNamedSequence(
      func, seqOp, func->getParentOfType<ModuleOp>(), transformOptions);
  seqOp->erase();
  if (failed(result))
    return failure();

  if (failed(hfusion::liftScalarProducers(func)))
    return failure();

  hfusion::AutoVectorizeVerifier verifier;
  // Report the offending operation when no further AV2 retry is available.
  return failure(
      failed(verifier.verifyFreeVectorRegion(true)
                 .emitDiagnostics(!retryCtx.enableMultipleConsumerFusion)
                 .check(func)));
}

void AutoVectorizeV2::sortFunc(func::FuncOp func) {
  func.walk([&](Block *block) {
    if (isa<func::FuncOp, scf::ForOp, scf::WhileOp, scf::IfOp, scope::ScopeOp>(
            block->getParentOp()))
      sortTopologically(block);
  });
}

LogicalResult AutoVectorizeV2::runAttempt(func::FuncOp func,
                                          RetriedOptions &retryCtx,
                                          OpBuilder &builder,
                                          IRRewriter &rewriter) {
  std::string funcName = func.getSymName().str();

  builder.setInsertionPointAfter(func);
  func::FuncOp cloned = cast<func::FuncOp>(builder.clone(*func));
  SymbolTable::setSymbolName(cloned, "cloned_" + funcName);

  if (succeeded(vectorize(cloned, retryCtx, builder))) {
    rewriter.eraseOp(func);
    SymbolTable::setSymbolName(cloned, funcName);
    sortFunc(cloned);
    return success();
  }

  LLVM_DEBUG(llvm::dbgs() << "========Failed========\n");
  rewriter.eraseOp(cloned);
  return failure();
}

static bool isSIMDFunc(func::FuncOp func) {
  if (auto pmAttr = func->getAttrOfType<StringAttr>("parallel_mode"))
    return pmAttr.getValue() == "simd";
  // Fallback: scan for SIMT ops via standard codebase APIs.
  bool hasSIMT = false;
  func.walk([&](Operation *inner) {
    if (hfusion::isSimtOps(inner) || hivm::util::isSIMTVF(inner)) {
      hasSIMT = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !hasSIMT;
}

// Minimum tensor-element count above which an intermediate result between
// VFs is considered large enough to risk UB overflow when multiplied by
// tt.num_stages.
static constexpr int64_t kLargeTensorMinElements = 4096;

// Inline private _fused_ calls whose return tensors are large enough to
// overflow UB if left as cross-VF intermediate buffers.
static DenseSet<func::FuncOp>
inlineFusedCalls(func::FuncOp func, ModuleOp moduleOp, IRRewriter &rewriter) {
  SmallVector<func::CallOp> callsToInline;
  func.walk([&](func::CallOp callOp) {
    auto callee = moduleOp.lookupSymbol<func::FuncOp>(callOp.getCallee());
    if (!callee || !callee.isPrivate() ||
        !callee.getSymName().contains("_fused_")) {
      return;
    }
    bool hasLargeResult = false;
    for (Type t : callee.getResultTypes()) {
      if (auto tensorTy = dyn_cast<RankedTensorType>(t)) {
        if (tensorTy.hasStaticShape() &&
            ShapedType::getNumElements(tensorTy.getShape()) >
                kLargeTensorMinElements) {
          hasLargeResult = true;
          break;
        }
      }
    }
    if (hasLargeResult) {
      callsToInline.push_back(callOp);
    }
  });

  DenseSet<func::FuncOp> inlinedFuncs;
  for (auto callOp : callsToInline) {
    auto callee = moduleOp.lookupSymbol<func::FuncOp>(callOp.getCallee());
    if (!callee)
      continue;

    IRRewriter::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(callOp);
    IRMapping mapping;
    for (auto [arg, operand] :
         llvm::zip(callee.getArguments(), callOp.getOperands()))
      mapping.map(arg, operand);

    for (auto &op : callee.getBody().front()) {
      if (isa<func::ReturnOp>(op)) {
        for (auto [result, retVal] :
             llvm::zip(callOp->getResults(), op.getOperands()))
          result.replaceAllUsesWith(mapping.lookup(retVal));
      } else {
        rewriter.clone(op, mapping);
      }
    }
    rewriter.eraseOp(callOp);
    inlinedFuncs.insert(callee);
  }
  return inlinedFuncs;
}

void AutoVectorizeV2::runOnOperation() {
  ModuleOp op = getOperation();
  MLIRContext *context = op->getContext();
  IRRewriter rewriter(context);
  OpBuilder builder(context);

  SmallVector<func::FuncOp> fusableFuncList;
  collectFusableFuncInModule(op, fusableFuncList);

  // Inline VFFusionPass _fused_ sub-functions with large return tensors.
  // TODO: remove it after better solution.
  DenseSet<func::FuncOp> allInlined;
  for (func::FuncOp func : fusableFuncList) {
    if (hacc::utils::isDevice(func) && isSIMDFunc(func)) {
      auto inlined = inlineFusedCalls(func, op, rewriter);
      allInlined.insert(inlined.begin(), inlined.end());
    }
  }
  llvm::erase_if(fusableFuncList,
                 [&](func::FuncOp f) { return allInlined.contains(f); });
  for (auto callee : allInlined)
    rewriter.eraseOp(callee);

  for (func::FuncOp func : fusableFuncList) {
    RetriedOptions retryCtx{maxFusedOps, enableMultipleConsumerFusion,
                            enableCrossIfFusion, enableVFStackLimit,
                            vectorLength};
    if (emitTransformSequence) {
      // Emit payload IR with transform sequence.
      emitTransformSequenceIR(func, retryCtx, builder);
      // Return early to avoid applying the transform sequence.
      continue;
    }

    LogicalResult result = runAttempt(func, retryCtx, builder, rewriter);
    // FIXME: Simplification during fuse removes the extract_slice, which
    // prevents the tile_and_fuse path that relies on multiple-consumer fusion
    // dependencies, causing errors. Remove this workaround once the root cause
    // is properly fixed.
    if (failed(result) && retryCtx.enableMultipleConsumerFusion) {
      func.emitWarning() << "AutoVectorizeV2 failed; "
                            "retrying with enableMultipleConsumerFusion=false";
      retryCtx.enableMultipleConsumerFusion = false;
      result = runAttempt(func, retryCtx, builder, rewriter);
    }
    if (failed(result)) {
      func.emitWarning() << "AutoVectorizeV2 failed;";
      signalPassFailure();
    }
  }
  // Cost-selection attributes are internal communication between VFFusion
  // and AutoVectorizeV2.  Do not leak them into the lowered module.
  op->removeAttr(hfusion::kTreeReductionSelectionFrozenAttr);
  op->removeAttr(hfusion::kRegularTreeReductionScopeAttr);
  op.walk([](Operation *nestedOp) {
    nestedOp->removeAttr(hfusion::kRegisterTreeReductionSelectedAttr);
    nestedOp->removeAttr(hfusion::kRegularTreeReductionSelectedAttr);
    nestedOp->removeAttr(hfusion::kTreeInputReusableAttr);
  });
}

} // namespace

std::unique_ptr<Pass> mlir::hfusion::createHFusionAutoVectorizeV2Pass(
    const AutoVectorizeV2Options &options) {
  return std::make_unique<AutoVectorizeV2>(options);
}
