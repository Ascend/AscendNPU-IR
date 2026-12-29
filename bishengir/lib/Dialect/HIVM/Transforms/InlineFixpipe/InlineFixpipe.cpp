//===---------------------- InlineFixpipe.cpp -----------------------------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

// This pass converts ops to hivm.fixpipe.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Config/bishengir-config.h"
#include "bishengir/Conversion/Passes.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/Contracts/FixpipePreQuantContract.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/FixpipeCapabilityQuery.h"
#include "bishengir/Dialect/HIVM/Transforms/FixpipeUtils.h"
#include "bishengir/Dialect/HIVM/Transforms/InlineFixpipe/InlineFixpipeFallback.h"
#include "bishengir/Dialect/HIVM/Transforms/InlineFixpipe/InlineFixpipeFusion.h"
#include "bishengir/Dialect/HIVM/Transforms/InlineFixpipe/InlineFixpipeUtils.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/MemRef/IR/MemRefImpl.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
#define GEN_PASS_DEF_INLINEFIXPIPE
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

#define DEBUG_TYPE "hivm-inline-fixpipe"
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE "] ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir::hivm {

struct InlineFixpipe : public impl::InlineFixpipeBase<InlineFixpipe> {
  using Base::Base;
  void runOnOperation() override;
};

/// when all the activationOps are ready, there should be relu, leaky-relu and
/// p-relu
bool isActivationOp(Operation *op) { return isa<hivm::VReluOp>(op); }

static int64_t getSiftedUsersNum(Value v) {
  const DenseSet<Operation *> container(v.getUsers().begin(),
                                        v.getUsers().end());
  auto filteredRange = llvm::make_filter_range(container, [](Operation *op) {
    return !isa<annotation::MarkOp, hivm::DebugOp, tensor::DimOp>(op);
  });
  return DenseSet<Operation *>(filteredRange.begin(), filteredRange.end())
      .size();
}

//===----------------------------------------------------------------------===//
// InlineFixpipeOpPattern
//===----------------------------------------------------------------------===//
// Fixpipe can complete 3 inner action with origin matrixC operand following
// conditions
//   1. cast or quantization
//   2. relu and other activation function
//   3. store or layout
// Potential optimization is to fuse condition 1&2&3 into fixpipe.

struct InlineFixpipeOpPattern : public OpRewritePattern<FixpipeOp> {
public:
  InlineFixpipeOpPattern(MLIRContext *context, bool inlineQuantScale)
      : OpRewritePattern<FixpipeOp>(context),
        inlineQuantScale(inlineQuantScale) {}

  LogicalResult matchAndRewrite(FixpipeOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getResultTensor())
      return failure();

    auto fixpipeResTensor = op.getResultTensor();
    if (fixpipeResTensor.getUsers().empty())
      return failure();

    if (getSiftedUsersNum(fixpipeResTensor) != 1)
      return failure();

    return inlineFixpipeOp(rewriter, op);
  }

private:
  LogicalResult inlineFixpipeOp(PatternRewriter &rewriter, FixpipeOp op) const {
    bool matched = false;
    auto loc = op.getLoc();
    Operation *curOp = nullptr;
    for (Operation *maybeDebugOp :
         llvm::make_early_inc_range(op.getResultTensor().getUsers())) {
      if (isa<hivm::DebugOp>(maybeDebugOp) && !op->getAttr(usedForDebugOp)) {
        rewriter.setInsertionPoint(op);
        FixpipeOp clonedFixpipeOp = FixpipeOp::clone(rewriter, op);
        clonedFixpipeOp->setAttr(usedForDebugOp, rewriter.getBoolAttr(true));
        Value clonedResult = clonedFixpipeOp->getResult(0);
        hivm::DebugOp debugOp = cast<hivm::DebugOp>(maybeDebugOp);
        rewriter.modifyOpInPlace(
            debugOp, [&]() { debugOp.getArgMutable().assign(clonedResult); });
      } else if (isa<annotation::MarkOp>(maybeDebugOp)) {
        // A mark does not consume the tensor. The real user (the transpose
        // OptimizeTransposePlacement just parked here) stays eligible.
        continue;
      } else {
        curOp = maybeDebugOp;
      }
    }
    // FixPipe followed by debugOp only, no need to inline
    if (curOp == nullptr)
      return success();
    // Avoid fusing fixpipe into a VECTOR-scope store (mix AIC/AIV).
    if (isInsideVectorScope(curOp))
      return failure();

    // An L1 cube consumer wants NZ2NZ. Query that destination: C220 rows
    // are GM-only, so the candidate is not Native and the mode stays nz2nd.
    if (op.getDmaMode() != FixpipeDMAMode::NZ2NZ) {
      if (all_of(op->getUsers(), [](auto *user) {
            if (isa<annotation::MarkOp>(user))
              return true;
            return isa<
#define GET_OP_LIST
#include "bishengir/Dialect/HIVM/IR/HIVMMacroOps.cpp.inc"
                >(user);
          })) {
        FixpipeOp converted = convertNz2NdFixpipeToNz2Nz(rewriter, op);
        // Capability miss leaves the op unchanged; do not claim a rewrite.
        if (converted.getDmaMode() == FixpipeDMAMode::NZ2NZ)
          return success();
      }
    }

    // 1. cast or quantization (single VCast or a single-use VCast chain).
    //    Quant mode is decided from first-cast input type to last-cast output
    //    type so decomposed casts (e.g. i32->i16->i8) still fuse as S322I8.
    auto castOp = dyn_cast_if_present<hivm::VCastOp>(curOp);
    if (op.getFixpipeState() <= op.needFixpipePreFuse() && castOp) {
      SmallVector<hivm::VCastOp> castChain = collectVCastChain(castOp);
      if (canInlineFixpipeWithQuant(op, castChain) &&
          inlineFixpipeWithQuant(rewriter, loc, op, castChain,
                                 op.getDpsInputOperand(0)->get()))
        matched = true;
    } else if (op.getFixpipeState() <= op.needFixpipePreFuse() &&
               isActivationOp(curOp)) {
      // 2. relu and other activation function
      auto reluOp = llvm::dyn_cast_if_present<hivm::VReluOp>(curOp);
      if (reluOp && canInlineFixpipeWithRelu(op, reluOp)) {
        matched = true;
        inlineFixpipeWithRelu(rewriter, loc, op, reluOp);
      }
    } else if (auto storeOp = llvm::dyn_cast_if_present<hivm::StoreOp>(curOp)) {
      //   3. store or layout
      if (failed(matchFixpipeStoreInlinable(rewriter, op, storeOp)))
        return failure();
      if (inlineFixpipeWithStore(rewriter, loc, op, storeOp,
                                 op.getDpsInputOperand(0)->get()))
        matched = true;
    } else if (auto vMulOp = dyn_cast<hivm::VMulOp>(curOp);
               vMulOp &&
               (inlineQuantScale || hasQuantScaleCompileHint(vMulOp)) &&
               isUserQuantScaleInlinable(op, vMulOp) &&
               inlineFixpipeWithQuantScale(rewriter, op, vMulOp)) {
      matched = true;
    } else if (isUserTransposeInlinable(op, curOp)) {
      matched = inlineFixpipeWithTranspose(rewriter, op,
                                           cast<hivm::VTransposeOp>(curOp));
    } else if (auto extractSliceOp =
                   dyn_cast_if_present<tensor::ExtractSliceOp>(curOp);
               isUserSliceSwappable(op, extractSliceOp)) {
      // change to fixpipe op + extract_slice to extract_slice + fixpipe op
      if (op->getBlock() == extractSliceOp->getBlock() &&
          swapFixpipeWithExtractSlice(rewriter, loc, op, extractSliceOp))
        matched = true;
    } else if (isa<scf::YieldOp>(curOp) &&
               isa<scf::ForOp>(curOp->getParentOp()) &&
               !op->getAttr(fixpipeDoNotMoveOutOfScfFor) &&
               !op.getSource().getDefiningOp<hivm::BatchMmadL1Op>()) {
      // Move fixpipe out of scf.for.
      // The BatchMmadL1 case is excluded because TileBatchMMIntoLoop requires
      // `BatchMmadL1 -> Fixpipe` use chain to stay in the same block.
      // Do not hoist a type-converting fixpipe out of a loop-carried value:
      // hoisting rewires the yield to the fixpipe source, which would change
      // the loop yield type.
      if (op.getSource().getType() != op.getResultTensor().getType())
        return rewriter.notifyMatchFailure(
            op, "fixpipe converts the loop-carried value type");
      auto scfForOp = dyn_cast_if_present<scf::ForOp>(curOp->getParentOp());
      if (moveFixpipeOutOfScfFor(rewriter, loc, op, scfForOp,
                                 op.getResultTensor()))
        matched = true;
    } else if (isa<scf::YieldOp>(curOp) &&
               isa<scf::IfOp>(curOp->getParentOp()) &&
               curOp->getParentOp()->hasAttr(kFallbackNotExec)) {
      // Sink the outer consumer chain into both fallback_not_exec branches.
      // Cast / transpose / extract_slice / store fusion is left to the
      // existing greedy InlineFixpipe patterns on the Cube-side fixpipe.
      if (succeeded(sinkFixpipeIntoFallbackIf(
              rewriter, loc, op, cast<scf::IfOp>(curOp->getParentOp()))))
        matched = true;
    }
    return matched ? success() : failure();
  }

  const bool inlineQuantScale;
};

/// The fixpipe immediately before `yieldOp`, and the yield operand that carries
/// its result. Hoisting moves that fixpipe after the if, so nothing else in the
/// block may sit between it and the yield. Only one op can occupy that
/// position, so a multi-result yield contributes at most one fixpipe.
struct YieldedFixpipe {
  unsigned resultIdx;
  FixpipeOp fixpipe;
};

static std::optional<YieldedFixpipe>
getYieldedBranchFixpipe(scf::YieldOp yieldOp) {
  auto fixpipe = dyn_cast_or_null<FixpipeOp>(yieldOp->getPrevNode());
  if (!fixpipe)
    return std::nullopt;
  Value result = fixpipe.getResultTensor();
  // Additional users would observe a branch-local value once the fixpipe is
  // removed. The yield operand is that single use.
  if (!result || !result.hasOneUse())
    return std::nullopt;
  std::optional<unsigned> resultIdx;
  for (auto [idx, operand] : llvm::enumerate(yieldOp.getOperands())) {
    if (operand != result)
      continue;
    resultIdx = idx;
    break;
  }
  if (!resultIdx)
    return std::nullopt;
  return YieldedFixpipe{*resultIdx, fixpipe};
}

/// The hoisted fixpipe keeps the then destination. The same SSA value is one
/// buffer. Two `tensor.empty` results are interchangeable scratch only when
/// they have the same type, the same dynamic-size operands, and the same
/// attributes: `tensor.empty(%d0)` and `tensor.empty(%d1)` have one type but
/// different extents, and `address_space` names a different buffer.
static bool areEquivalentDestinations(Value lhsDst, Value rhsDst) {
  if (lhsDst == rhsDst)
    return true;
  auto lhsEmpty = lhsDst.getDefiningOp<tensor::EmptyOp>();
  auto rhsEmpty = rhsDst.getDefiningOp<tensor::EmptyOp>();
  if (!lhsEmpty || !rhsEmpty || lhsEmpty.getType() != rhsEmpty.getType())
    return false;
  if (!llvm::equal(lhsEmpty.getDynamicSizes(), rhsEmpty.getDynamicSizes()))
    return false;
  return OperationEquivalence::isEquivalentTo(
      lhsEmpty, rhsEmpty, OperationEquivalence::ignoreValueEquivalence,
      /*markEquivalent=*/nullptr, OperationEquivalence::IgnoreLocations);
}

/// Sources are the branch-local MMAD results and become the merged if result,
/// so only the other operands need to be available after the if.
static bool areEquivalentBranchFixpipes(FixpipeOp lhs, FixpipeOp rhs) {
  if (lhs.getSrc().getType() != rhs.getSrc().getType() ||
      lhs.getResultTensor().getType() != rhs.getResultTensor().getType() ||
      !areEquivalentDestinations(lhs.getDst(), rhs.getDst()) ||
      lhs.getQuantScale() != rhs.getQuantScale() ||
      lhs.getUnitFlagCond() != rhs.getUnitFlagCond())
    return false;
  return OperationEquivalence::isEquivalentTo(
      lhs, rhs, OperationEquivalence::ignoreValueEquivalence,
      /*markEquivalent=*/nullptr, OperationEquivalence::IgnoreLocations);
}

/// True when `value` is available at the program point immediately after
/// `ifOp`.
static bool dominatesAfterIf(Value value, scf::IfOp ifOp) {
  if (Operation *def = value.getDefiningOp())
    return !ifOp->isAncestor(def);
  // A block argument of a region inside the if does not dominate that point.
  return !ifOp->isAncestor(
      cast<BlockArgument>(value).getOwner()->getParentOp());
}

/// The hoisted fixpipe reuses the then-branch destination.
/// areEquivalentDestinations has already required a non-empty destination to
/// be the same value in both branches, and two empties to share dynamic sizes
/// and attributes. A destination defined outside the if already dominates the
/// hoist point and stays where it is. One defined inside is movable only when
/// that cannot strand a user or an operand: the op has a single use, no memory
/// effects, and every operand dominates the if. The defining op is not assumed
/// to be tensor.empty.
static bool canReuseDstAfterIf(Value dst, scf::IfOp ifOp) {
  Operation *dstOp = dst.getDefiningOp();
  if (!dstOp || !ifOp->isProperAncestor(dstOp))
    return true;
  if (!dstOp->hasOneUse() || !isMemoryEffectFree(dstOp))
    return false;
  return llvm::all_of(dstOp->getOperands(), [&](Value operand) {
    return dominatesAfterIf(operand, ifOp);
  });
}

static void hoistFixpipeFromIf(PatternRewriter &rewriter, scf::IfOp ifOp,
                               unsigned resultIdx, FixpipeOp thenFixpipe,
                               FixpipeOp elseFixpipe) {
  Value thenSrc = thenFixpipe.getSrc();
  Value thenDst = thenFixpipe.getDst();
  rewriter.replaceAllUsesWith(thenFixpipe.getResultTensor(), thenSrc);
  rewriter.replaceAllUsesWith(elseFixpipe.getResultTensor(),
                              elseFixpipe.getSrc());
  rewriter.setInsertionPointAfter(ifOp);
  FixpipeOp hoisted = FixpipeOp::clone(rewriter, thenFixpipe, thenSrc, thenDst);
  // Only a branch-local destination needs to move. canReuseDstAfterIf has
  // already rejected defs whose users or operands would not survive the move.
  if (Operation *dstOp = thenDst.getDefiningOp();
      dstOp && ifOp->isProperAncestor(dstOp))
    rewriter.moveOpBefore(dstOp, hoisted);
  Value ifResult = ifOp.getResult(resultIdx);
  // A `bind_buffer` mark records where a value's storage lives. Right after
  // this hoist `ifResult` carries the fixpipe source (see the operand
  // reassignment below), i.e. the L0C result, while the hoisted fixpipe result
  // is a fresh UB tensor. Moving such a mark onto the fixpipe result lets the
  // later store fusion re-point it at the (external GM) store destination,
  // where BindBuffer cannot trace back to an alloc and fails the whole
  // pipeline with "Failed to bind all allocs". Keep it on `ifResult`.
  // Only type-preserving hoists may keep the mark on `ifResult`: when the
  // fixpipe converts the element type (pre_quant / quantized), `ifResult` is
  // retyped to the source type below and would no longer match the buffer the
  // mark points at.
  const bool typePreserving =
      thenSrc.getType() == thenFixpipe.getResultTensor().getType();
  rewriter.replaceUsesWithIf(
      ifResult, hoisted.getResultTensor(), [typePreserving](OpOperand &use) {
        auto markOp = dyn_cast<annotation::MarkOp>(use.getOwner());
        if (!markOp ||
            !markOp.isAnnotatedByDynamicAttr(memref::kBindBufferAttrName))
          return true;
        return !typePreserving;
      });
  rewriter.modifyOpInPlace(ifOp,
                           [&]() { ifResult.setType(thenSrc.getType()); });
  rewriter.modifyOpInPlace(hoisted,
                           [&]() { hoisted.getSrcMutable().assign(ifResult); });
  rewriter.eraseOp(thenFixpipe);
  rewriter.eraseOp(elseFixpipe);
}

/// Hoist the matching fixpipes that sit immediately before both yields of an
/// scf.if. A multi-result if still hoists one result: the operand produced by
/// that fixpipe, which has to be the same index in both branches.
///
/// Rooted at scf.if, unlike MoveFixpipeIntoScfIfBranchPattern and
/// sinkFixpipeIntoFallbackIf, because this rewrite is valid only when both
/// branches yield an equivalent fixpipe at the same result index, whereas
/// those patterns each move a single fixpipe into one branch.
///
/// Before:
///   %res = scf.if %cond {
///     %then_fix = hivm.hir.fixpipe ins(%then_src) ...
///     scf.yield %then_fix
///   } else {
///     %else_fix = hivm.hir.fixpipe ins(%else_src) ...
///     scf.yield %else_fix
///   }
///
/// After:
///   %res = scf.if %cond {
///     scf.yield %then_src
///   } else {
///     scf.yield %else_src
///   }
///   %fix = hivm.hir.fixpipe ins(%res) ...
struct MoveFixpipeOutOfScfIfPattern : public OpRewritePattern<scf::IfOp> {
  using OpRewritePattern<scf::IfOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::IfOp ifOp,
                                PatternRewriter &rewriter) const override {
    if (ifOp.getElseRegion().empty())
      return failure();

    std::optional<YieldedFixpipe> thenFixpipe =
        getYieldedBranchFixpipe(ifOp.thenYield());
    std::optional<YieldedFixpipe> elseFixpipe =
        getYieldedBranchFixpipe(ifOp.elseYield());
    if (!thenFixpipe || !elseFixpipe ||
        thenFixpipe->resultIdx != elseFixpipe->resultIdx ||
        !areEquivalentBranchFixpipes(thenFixpipe->fixpipe,
                                     elseFixpipe->fixpipe) ||
        !canReuseDstAfterIf(thenFixpipe->fixpipe.getDst(), ifOp))
      return failure();

    hoistFixpipeFromIf(rewriter, ifOp, thenFixpipe->resultIdx,
                       thenFixpipe->fixpipe, elseFixpipe->fixpipe);
    return success();
  }
};

void populateInlineFixpipePatterns(RewritePatternSet &patterns,
                                   bool inlineQuantScale) {
  patterns.add<InlineFixpipeOpPattern>(patterns.getContext(), inlineQuantScale);
}

/// Move fixpipe from after scf.for into the scf.if branch that yields the loop
/// result.
///
/// Before:
///   %res = scf.for ... { scf.yield %mmad }
///   %fix = hivm.hir.fixpipe ins(%res) ...
///   %if = scf.if ... {
///     ...
///   } else {
///     scf.yield %res
///   }
///
/// After:
///   %res = scf.for ... { scf.yield %mmad }
///   %if = scf.if ... {
///     ...
///   } else {
///     %fix = hivm.hir.fixpipe ins(%res) ...
///     scf.yield %fix
///   }
struct MoveFixpipeIntoScfIfBranchPattern : public OpRewritePattern<FixpipeOp> {
  using OpRewritePattern<FixpipeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(FixpipeOp fixpipe,
                                PatternRewriter &rewriter) const override {
    auto fixpipeResTensor = fixpipe.getResultTensor();
    if (!fixpipeResTensor)
      return rewriter.notifyMatchFailure(fixpipe,
                                         "fixpipe has no result tensor");

    if (!fixpipeResTensor.hasOneUse())
      return rewriter.notifyMatchFailure(fixpipe,
                                         "fixpipe result has multiple uses");

    scf::YieldOp yieldOp =
        dyn_cast<scf::YieldOp>(*fixpipeResTensor.user_begin());
    if (!yieldOp)
      return rewriter.notifyMatchFailure(
          fixpipe, "fixpipe result is not yielded by an scf.yield");

    if (fixpipe->getParentRegion() == yieldOp->getParentRegion())
      return rewriter.notifyMatchFailure(
          fixpipe, "fixpipe is already in the same region as the yield");

    auto ifOp = dyn_cast<scf::IfOp>(yieldOp->getParentOp());
    if (!ifOp)
      return rewriter.notifyMatchFailure(yieldOp,
                                         "fixpipe yield parent is not scf.if");

    LDBG("MoveFixpipeIntoScfIfBranch for " << fixpipe);
    rewriter.moveOpBefore(fixpipe, yieldOp);
    return success();
  }
};

static void populateMoveFixpipePatterns(RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<MoveFixpipeIntoScfIfBranchPattern>(ctx);
  patterns.add<MoveFixpipeOutOfScfIfPattern>(ctx);
}

static void eraseInlinableQuantScaleMarkOps(Operation *op) {
  SmallVector<annotation::MarkOp> inlinableQuantScaleMarkOps;
  op->walk([&](annotation::MarkOp markOp) {
    if (markOp->hasAttrOfType<UnitAttr>(utils::kInlinableQuantScaleAttr))
      inlinableQuantScaleMarkOps.push_back(markOp);
  });
  for (annotation::MarkOp markOp : inlinableQuantScaleMarkOps)
    markOp.erase();
}

void InlineFixpipe::runOnOperation() {
  ModuleTargetAnalysis &targets = getAnalysis<ModuleTargetAnalysis>();
  ModuleTargetAnalysisScope targetScope(targets);

  RewritePatternSet moveFixpipePatterns(&getContext());
  mlir::hivm::populateMoveFixpipePatterns(moveFixpipePatterns);
  if (failed(applyPatternsGreedily(getOperation(),
                                   std::move(moveFixpipePatterns)))) {
    signalPassFailure();
    return;
  }

  RewritePatternSet patterns(&getContext());
  populateInlineFixpipePatterns(patterns, inlineQuantScale);
  if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
    signalPassFailure();
    return;
  }

  eraseInlinableQuantScaleMarkOps(getOperation());
  markAnalysesPreserved<ModuleTargetAnalysis>();
}

std::unique_ptr<Pass>
createInlineFixpipePass(const InlineFixpipeOptions &options) {
  return std::make_unique<InlineFixpipe>(options);
}

} // namespace mlir::hivm
