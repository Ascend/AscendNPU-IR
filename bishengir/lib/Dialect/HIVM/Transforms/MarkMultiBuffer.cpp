//===----------------------- MarkMultiBuffer.cpp --------------------------===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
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
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/MultiBufferMode.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"

#include <algorithm>
#include <cstdint>
#include <string>

#define DEBUG_TYPE "hivm-mark-multi-buffer"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define DBGSNL() (llvm::dbgs() << "\n")

namespace mlir {
#define GEN_PASS_DEF_MARKMULTIBUFFER
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"

} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

//===----------------------------------------------------------------------===//
// MarkMultiBufferPass
//===----------------------------------------------------------------------===//
namespace {

struct MarkMultiBufferPass
    : public impl::MarkMultiBufferBase<MarkMultiBufferPass> {
  using MarkMultiBufferBase<MarkMultiBufferPass>::MarkMultiBufferBase;

  explicit MarkMultiBufferPass(const MarkMultiBufferOptions &options)
      : MarkMultiBufferBase(options) {}

public:
  void runOnOperation() override;
};

FailureOr<Operation *> tracebackForWorkspace(Value val) {
  // Workspace couldn't be any block argument currently
  if (isa<BlockArgument>(val))
    return failure();

  return TypeSwitch<Operation *, FailureOr<Operation *>>(val.getDefiningOp())
      .Case<bishengir::memref_ext::AllocWorkspaceOp>(
          [&](bishengir::memref_ext::AllocWorkspaceOp op) { return op; })
      .Case<bufferization::ToTensorOp>([&](bufferization::ToTensorOp op) {
        return tracebackForWorkspace(op.getMemref());
      })
      .Case<mlir::ViewLikeOpInterface>([&](ViewLikeOpInterface viewLikeOp) {
        return tracebackForWorkspace(viewLikeOp.getViewSource());
      })
      .Default([&](Operation *op) { return failure(); });
}

static Value traceToRootMemref(Value v) {
  auto isRoot = [](Value v) {
    Operation *op = v.getDefiningOp();
    if (!op) {
      return true;
    }

    return !isa<memref::MemorySpaceCastOp, bufferization::ToTensorOp,
                ViewLikeOpInterface>(op);
  };

  auto vals = utils::tracebackMemRefVecByTargetFn(v, isRoot);

  if (vals.size() == 1) {
    return vals.front();
  }

  return Value();
}

static scope::ScopeOp traceToParentPreloadScope(Operation *op) {
  // A nested fusion boundary does not define a new preload stage. Trace through
  // such scopes to the innermost scope carrying the operation's stage number.
  for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
    if (auto scopeOp = dyn_cast<scope::ScopeOp>(p);
        scopeOp && scopeOp->hasAttr(hivm::PreloadNumAttr::name))
      return scopeOp;
  return nullptr;
}

bool hasWrite(Operation *op, Value targetMemref) {
  if (isa<scope::ScopeOp>(op)) {
    return false;
  }
  if (isa<annotation::MarkOp>(op)) {
    return false;
  }

  SmallVector<MemoryEffects::EffectInstance> effects;
  utils::collectAllEffects(op, effects);

  for (auto &eff : effects) {
    Value v = eff.getValue();
    if (!v) {
      continue;
    }
    Value rootV = traceToRootMemref(v);
    Value rootT = traceToRootMemref(targetMemref);
    if (isa<MemoryEffects::Write>(eff.getEffect()) && rootV == rootT) {
      return true;
    }
  }
  return false;
}

bool hasRead(Operation *op, Value targetMemref) {
  if (isa<scope::ScopeOp>(op)) {
    return false;
  }
  if (isa<annotation::MarkOp>(op)) {
    return false;
  }

  SmallVector<MemoryEffects::EffectInstance> effects;
  utils::collectAllEffects(op, effects);

  for (auto &eff : effects) {
    Value v = eff.getValue();
    if (!v) {
      continue;
    }
    Value rootV = traceToRootMemref(v);
    Value rootT = traceToRootMemref(targetMemref);
    if (isa<MemoryEffects::Read>(eff.getEffect()) && rootV == rootT) {
      return true;
    }
  }
  return false;
}

static bool isPassthroughOpForTrace(Operation *op) {
  return isa<memref::MemorySpaceCastOp>(op) ||
         isa<bufferization::ToTensorOp>(op) || isa<ViewLikeOpInterface>(op);
}

void traceToScopes(Operation *op, SmallVectorImpl<scope::ScopeOp> &scopes,
                   DenseSet<Operation *> &visited) {
  if (!visited.insert(op).second) {
    return;
  }
  if (isa<annotation::MarkOp>(op)) {
    return;
  }
  if (auto scopeOp = traceToParentPreloadScope(op)) {
    scopes.push_back(scopeOp);
    return;
  }
  for (OpResult res : op->getResults()) {
    for (Operation *user : res.getUsers()) {
      if (auto scopeOp = traceToParentPreloadScope(user)) {
        scopes.push_back(scopeOp);
      } else {
        traceToScopes(user, scopes, visited);
      }
    }
  }
}

void traceForwardToScopes(Value v,
                          SmallVectorImpl<scope::ScopeOp> &producerScopes,
                          SmallVectorImpl<scope::ScopeOp> &consumerScopes) {
  DenseSet<Operation *> visited;
  for (Operation *user : v.getUsers()) {
    if (isa<annotation::MarkOp>(user)) {
      continue;
    }

    bool hasMemoryEffect = false;
    if (hasWrite(user, v)) {
      hasMemoryEffect = true;
      traceToScopes(user, producerScopes, visited);
    }
    if (hasRead(user, v)) {
      hasMemoryEffect = true;
      traceToScopes(user, consumerScopes, visited);
    }

    if (!hasMemoryEffect) {
      if (isPassthroughOpForTrace(user)) {
        for (OpResult res : user->getResults()) {
          traceForwardToScopes(res, producerScopes, consumerScopes);
        }
      }
    }
  }
}

/// Whether the op is already marked multi_buffer attr.
static bool isMarked(Operation *op) {
  bool marked = utils::getAnnotateOpWithAttr(op->getResult(0),
                                             hivm::MultiBufferAttr::name)
                    .has_value();
  if (marked)
    LLVM_DEBUG(DBGS() << "already marked, skip.\n");
  return marked;
}

static void mark(mlir::Operation *op, PatternRewriter &rewriter,
                 unsigned numBuffer = 2, bool isPreload = false) {
  // result of allocOp or memref_ext::AllocWorkspaceOp
  auto mem = op->getResult(0);

  annotation::MarkOp markOp;
  if (auto maybeMarkOp =
          utils::getAnnotateOpWithAttr(mem, hivm::MultiBufferAttr::name)) {
    markOp = cast<annotation::MarkOp>(*maybeMarkOp);
  }

  if (!markOp) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointAfter(op);
    markOp = rewriter.create<annotation::MarkOp>(op->getLoc(), mem);
  }

  markOp->setAttr(hivm::MultiBufferAttr::name,
                  rewriter.getI32IntegerAttr(numBuffer));
  if (isPreload) {
    markOp->setAttr(hivm::PreloadLocalBufferAttr::name, rewriter.getUnitAttr());
  }
}

static std::optional<int32_t>
getMaxProducerPreloadNum(SmallVector<scope::ScopeOp> &producerScopes) {
  std::optional<int32_t> maxProducerPreloadNum;
  for (auto scopeOp : producerScopes) {
    auto preloadNumAttr = scopeOp->template getAttrOfType<IntegerAttr>(
        hivm::PreloadNumAttr::name);
    if (!preloadNumAttr) {
      continue;
    }
    int32_t preloadNum = preloadNumAttr.getInt();
    if (maxProducerPreloadNum.has_value()) {
      maxProducerPreloadNum =
          std::max(maxProducerPreloadNum.value(), preloadNum);
    } else {
      maxProducerPreloadNum = preloadNum;
    }
  }
  return maxProducerPreloadNum;
}

static std::optional<int32_t>
getMinConsumerPreloadNum(SmallVector<scope::ScopeOp> &consumerScopes) {
  std::optional<int32_t> minConsumerPreloadNum;
  for (auto scopeOp : consumerScopes) {
    auto preloadNumAttr = scopeOp->template getAttrOfType<IntegerAttr>(
        hivm::PreloadNumAttr::name);
    if (!preloadNumAttr) {
      continue;
    }
    int32_t preloadNum = preloadNumAttr.getInt();
    if (minConsumerPreloadNum.has_value()) {
      minConsumerPreloadNum =
          std::min(minConsumerPreloadNum.value(), preloadNum);
    } else {
      minConsumerPreloadNum = preloadNum;
    }
  }
  return minConsumerPreloadNum;
}

static std::optional<int32_t>
getConsumerPreloadNum(Value scopeResult, int32_t producerPreloadNum) {
  SmallVector<scope::ScopeOp> consumerScopes;
  DenseSet<Operation *> visited;
  for (Operation *user : scopeResult.getUsers()) {
    traceToScopes(user, consumerScopes, visited);
  }

  std::optional<int32_t> consumerPreloadNum =
      getMinConsumerPreloadNum(consumerScopes);

  return consumerPreloadNum;
}

struct MarkScopeTightlyMultiBuffer : public OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern<memref::AllocOp>::OpRewritePattern;

  explicit MarkScopeTightlyMultiBuffer(MLIRContext *ctx)
      : OpRewritePattern<memref::AllocOp>(ctx) {}

  LogicalResult matchAndRewrite(memref::AllocOp allocOp,
                                PatternRewriter &rewriter) const override {
    if (auto scopeOp = dyn_cast<scope::ScopeOp>(allocOp->getParentOp())) {
      return failure();
    }

    Value targetMemref = allocOp.getResult();
    if (isMarked(allocOp)) {
      return failure();
    }
    if (!utils::getAnnotateOpWithAttr(allocOp.getResult(),
                                      hivm::HIVMTightlyCoupledBufferAttr::name)
             .has_value()) {
      return failure();
    }

    // Step 1: trace forward from alloc to find all reachable scopes
    SmallVector<scope::ScopeOp> producerScopes;
    SmallVector<scope::ScopeOp> consumerScopes;

    traceForwardToScopes(targetMemref, producerScopes, consumerScopes);

    std::optional<int32_t> producerPreloadNum =
        getMaxProducerPreloadNum(producerScopes);
    std::optional<int32_t> consumerPreloadNum =
        getMinConsumerPreloadNum(consumerScopes);

    if (!producerPreloadNum.has_value() || !consumerPreloadNum.has_value()) {
      return failure();
    }

    int32_t numBuffer =
        producerPreloadNum.value() - consumerPreloadNum.value() + 1;
    if (numBuffer <= 0) {
      return failure();
    }

    // apply mark
    mark(allocOp, rewriter, numBuffer, true);
    return success();
  }
};

static Value unwrapUnnumberedNestedScope(Value value, scope::ScopeOp stage) {
  while (auto result = dyn_cast<OpResult>(value)) {
    auto inner = dyn_cast<scope::ScopeOp>(result.getOwner());
    if (!inner || inner->hasAttr(hivm::PreloadNumAttr::name) ||
        !stage->isProperAncestor(inner))
      break;
    Region &region = inner.getRegion();
    if (region.empty())
      break;
    auto innerRet = dyn_cast<scope::ReturnOp>(region.front().getTerminator());
    unsigned idx = result.getResultNumber();
    if (!innerRet || idx >= innerRet.getNumOperands())
      break;
    value = innerRet.getOperand(idx);
  }
  return value;
}

static std::optional<memref::AllocOp>
traceScopeReturnToAlloc(Value returnOperand, scope::ScopeOp stage) {
  Value value = unwrapUnnumberedNestedScope(returnOperand, stage);
  if (auto toTensor = value.getDefiningOp<bufferization::ToTensorOp>())
    return utils::tracebackMemRefToAlloc(toTensor.getMemref());
  if (isa<BaseMemRefType>(value.getType()))
    return utils::tracebackMemRefToAlloc(value);
  return std::nullopt;
}

struct MarkScopeMultiBuffer : public OpRewritePattern<scope::ScopeOp> {
  using OpRewritePattern<scope::ScopeOp>::OpRewritePattern;

  explicit MarkScopeMultiBuffer(MLIRContext *ctx)
      : OpRewritePattern<scope::ScopeOp>(ctx) {}

  LogicalResult matchAndRewrite(scope::ScopeOp scopeOp,
                                PatternRewriter &rewriter) const override {
    // Filter preload_num == 0
    auto preloadNumAttr =
        scopeOp->getAttrOfType<IntegerAttr>(hivm::PreloadNumAttr::name);
    if (!preloadNumAttr || preloadNumAttr.getInt() == 0)
      return failure();
    int32_t producerPreloadNum = preloadNumAttr.getInt();

    Block &block = scopeOp.getRegion().front();
    auto returnOp = cast<scope::ReturnOp>(block.getTerminator());

    bool anyAllocHasBeenMarked = false;
    for (auto [returnOperand, scopeResult] :
         llvm::zip_equal(returnOp->getOperands(), scopeOp->getResults())) {
      auto maybeConsumerPreloadNum =
          getConsumerPreloadNum(scopeResult, producerPreloadNum);
      if (!maybeConsumerPreloadNum)
        continue;

      std::optional<memref::AllocOp> maybeAllocOp =
          traceScopeReturnToAlloc(returnOperand, scopeOp);

      if (!maybeAllocOp)
        continue;
      memref::AllocOp allocOp = *maybeAllocOp;
      auto maybeAddressSpace = getOptionalHIVMAddressSpace(allocOp.getType());
      if (maybeAddressSpace && *maybeAddressSpace == hivm::AddressSpace::GM)
        continue;

      int32_t requiredBufferNum =
          producerPreloadNum - *maybeConsumerPreloadNum + 1;
      std::optional<int32_t> existingBufferNum;
      if (auto maybeMarkOp = utils::getAnnotateOpWithAttr(
              allocOp.getResult(), hivm::MultiBufferAttr::name)) {
        if (auto attr =
                (*maybeMarkOp)
                    ->getAttrOfType<IntegerAttr>(hivm::MultiBufferAttr::name)) {
          existingBufferNum = static_cast<int32_t>(attr.getInt());
        }
      }
      uint32_t numBuffer =
          std::max<uint32_t>(static_cast<uint32_t>(requiredBufferNum),
                             existingBufferNum.value_or(0));

      bool isPreloadLocalBufferMarked =
          utils::getAnnotateOpWithAttr(allocOp.getResult(),
                                       hivm::PreloadLocalBufferAttr::name)
              .has_value();
      if (existingBufferNum && *existingBufferNum >= requiredBufferNum &&
          isPreloadLocalBufferMarked)
        continue;

      mark(allocOp, rewriter, numBuffer, true);
      anyAllocHasBeenMarked = true;
    }

    return success(anyAllocHasBeenMarked);
  }
};

template <typename CopyOpType>
struct MarkMultiBuffer : public OpRewritePattern<CopyOpType> {
  using OpRewritePattern<CopyOpType>::OpRewritePattern;

  const unsigned multiBufferNum;

  explicit MarkMultiBuffer(MLIRContext *ctx, unsigned multiBufferNum = 2)
      : OpRewritePattern<CopyOpType>(ctx), multiBufferNum(multiBufferNum) {}

  LogicalResult matchAndRewrite(CopyOpType copyLikeOp,
                                PatternRewriter &rewriter) const override {
    auto markBufferFunc = [&](mlir::Value &v) -> LogicalResult {
      auto *allocOp = utils::tracebackMemRef(v).getDefiningOp();
      if (!utils::isAllocLikeOp(allocOp)) {
        return failure();
      }
      if (isMarked(allocOp)) {
        return failure();
      }
      auto parentLoop = mlir::hivm::getParentLoop(allocOp->getResult(0));
      if (!parentLoop) {
        LLVM_DEBUG(DBGS() << " allocOp has no proper parent loop.\n");
        return failure();
      }

      // Allow scf::ForOp and scf::WhileOp ancestors. scf.while is supported
      // via the alloca-based counter scheme implemented in
      // MultiBufferLoopAdapter; other LoopLike ops (scf.parallel,
      // scf.forall, ...) are not yet supported because their semantics break
      // the per-iteration slot rotation invariant.
      while (parentLoop) {
        if (!isa<scf::ForOp, scf::WhileOp>(parentLoop)) {
          LLVM_DEBUG(DBGS() << "Unsupported loop type for multi-buffer: "
                            << parentLoop->getName() << "\n");
          return failure();
        }
        parentLoop = parentLoop->getParentOfType<LoopLikeOpInterface>();
      }

      // Do mark operations
      mark(allocOp, rewriter, multiBufferNum);
      return success();
    };

    if (!copyLikeOp.hasPureBufferSemantics()) {
      LLVM_DEBUG(DBGS() << copyLikeOp
                        << "mark allocOp with multi-buffer is designed for "
                           "pure buffer state");

      return failure();
    }

    auto src = copyLikeOp.getSrc();
    auto dst = copyLikeOp.getDst();
    if (!dyn_cast<BaseMemRefType>(src.getType()).getMemorySpace() ||
        !dyn_cast<BaseMemRefType>(dst.getType()).getMemorySpace())
      return failure();

    if (getHIVMAddressSpace(src.getType()) != hivm::AddressSpace::GM) {
      return markBufferFunc(src);
    }

    if (getHIVMAddressSpace(dst.getType()) != hivm::AddressSpace::GM) {
      return markBufferFunc(dst);
    }

    return failure();
  }
};

// For workspace scene, it's distinct from marking ub multiple buffer that here
// only aims for `write workspace in loop`.
// Following pattern matches writing operations including storeOp and fixpipeOp,
// then it checks whether store dst is workspace and workspace is in loop
template <typename StoreOpType>
class MarkWorkspaceMultiBuffer : public OpRewritePattern<StoreOpType> {
  const unsigned multiBufferNum;

  LogicalResult matchAndRewrite(StoreOpType storeLikeOp,
                                PatternRewriter &rewriter) const override {
    if (!storeLikeOp.hasPureTensorSemantics()) {
      LLVM_DEBUG(DBGS() << storeLikeOp
                        << "mark allocWorkSpaceOp with "
                           "multi-buffer is designed for pure tensor state");
      return failure();
    }

    assert(storeLikeOp.getNumDpsInits() == 1);
    Value dst = storeLikeOp.getDpsInitOperand(0)->get();
    auto allocWorksapce = tracebackForWorkspace(dst);
    if (failed(allocWorksapce))
      return failure();

    // Already marked
    if (::isMarked(*allocWorksapce))
      return failure();

    // It cannot do multi buffer opt without parent loop
    if (!isa<LoopLikeOpInterface>((*allocWorksapce)->getParentOp()))
      return failure();

    ::mark(*allocWorksapce, rewriter, multiBufferNum);
    return success();
  }

public:
  explicit MarkWorkspaceMultiBuffer(MLIRContext *ctx, unsigned multiBufferNum)
      : OpRewritePattern<StoreOpType>(ctx), multiBufferNum(multiBufferNum) {}
};

void MarkMultiBufferPass::runOnOperation() {
  auto funcOp = getOperation();
  if (!enableAuto) {
    LLVM_DEBUG(
        DBGS() << "enableAuto is false, no need to mark automatically.\n");
    if (enablePreload) {
      RewritePatternSet patterns(&getContext());
      patterns.insert<MarkScopeTightlyMultiBuffer>(patterns.getContext());
      patterns.insert<MarkScopeMultiBuffer>(patterns.getContext());

      if (failed(applyPatternsGreedily(funcOp, std::move(patterns))))
        signalPassFailure();
    }

    return;
  }
  if (hacc::utils::isHost(funcOp))
    return;

  RewritePatternSet patterns(&getContext());

  auto funcCoreType = queryFuncCoreType(funcOp);
  const bool isMixFuncCore =
      funcCoreType.has_value() &&
      (funcCoreType.value() == TFuncCoreType::MIX ||
       funcOp->getAttrOfType<UnitAttr>(hivm::TPartOfMixAttr::name));
  patterns.insert<MarkScopeTightlyMultiBuffer>(patterns.getContext());
  patterns.insert<MarkScopeMultiBuffer>(patterns.getContext());
  MultiBufferMode mode;
  mode.gm = limitAutoMultiBufferOnlyForLocalBuffer
                ? 1u
                : (workspaceMultiBufferNum == 0 ? 1u : workspaceMultiBufferNum);
  mode.l1 = 2;
  mode.l0c =
      (limitAutoMultiBufferOfLocalBuffer == MultiBufferStrategy::CUBE_NO_L0C)
          ? 1u
          : 2u;
  mode.ub = 2;
  // Legacy MIX-only side gates. Skipped when --multibuffer-mode is set so the
  // new option can express "only L1" (gm=1,l1=2,l0c=1,ub=1) without going
  // through only-cube/vector.
  if (multiBufferMode.empty() && isMixFuncCore) {
    if (limitMixAutoMultiBufferBuffer == MultiBufferStrategy::ONLY_VECTOR) {
      mode.l1 = 1;
      mode.l0c = 1;
    } else if (limitMixAutoMultiBufferBuffer ==
               MultiBufferStrategy::ONLY_CUBE) {
      mode.ub = 1;
    }
  }
  if (!multiBufferMode.empty()) {
    std::string parseError;
    if (failed(parseMultiBufferMode(multiBufferMode, mode, parseError))) {
      funcOp.emitError() << "invalid --multibuffer-mode: " << parseError;
      return signalPassFailure();
    }
  }
  if (gmMultiBufferNum != 0)
    mode.gm = gmMultiBufferNum;
  if (l1MultiBufferNum != 0)
    mode.l1 = l1MultiBufferNum;
  if (l0cMultiBufferNum != 0)
    mode.l0c = l0cMultiBufferNum;
  if (ubMultiBufferNum != 0)
    mode.ub = ubMultiBufferNum;
  // Overflow fallback and compile-time disable-* flags never re-enable.
  if (disableMultiBufferOnL1)
    mode.l1 = 1;
  if (disableMultiBufferOnL0C)
    mode.l0c = 1;
  if (disableMultiBufferOnUB)
    mode.ub = 1;

  if (mode.l1 > 1)
    patterns.insert<MarkMultiBuffer<hivm::ND2NZOp>>(patterns.getContext(),
                                                    mode.l1);
  if (mode.l0c > 1)
    patterns.insert<MarkMultiBuffer<hivm::FixpipeOp>>(patterns.getContext(),
                                                      mode.l0c);
  if (mode.ub > 1) {
    patterns.insert<MarkMultiBuffer<hivm::LoadOp>>(patterns.getContext(),
                                                   mode.ub);
    patterns.insert<MarkMultiBuffer<hivm::StoreOp>>(patterns.getContext(),
                                                    mode.ub);
  }
  if (mode.gm > 1 && isMixFuncCore)
    patterns.insert<MarkWorkspaceMultiBuffer<hivm::StoreOp>,
                    MarkWorkspaceMultiBuffer<hivm::FixpipeOp>>(
        patterns.getContext(), mode.gm);

  if (failed(applyPatternsGreedily(funcOp, std::move(patterns))))
    signalPassFailure();
}
} // end anonymous namespace

std::unique_ptr<Pass>
mlir::hivm::createMarkMultiBufferPass(const MarkMultiBufferOptions &options) {
  return std::make_unique<MarkMultiBufferPass>(options);
}
