//===- NormalizeMatmul.cpp - normalize hivm matmul op.---------------------===//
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

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Scope/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"

#include <cassert>
#include <type_traits>

namespace mlir {
#define GEN_PASS_DEF_NORMALIZEMATMUL
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

#define DEBUG_TYPE "hivm-normalize-matmul"
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir {
namespace hivm {
bool isSatisfiedBrcForPerChannel(hivm::VBrcOp brcOp,
                                 Operation *hookOp = nullptr);
} // namespace hivm
} // namespace mlir

namespace {

/// Hint that we only need to pad the k-dimension for Dot.
constexpr llvm::StringLiteral kDotPadOnlyK = "dot_pad_only_k";

constexpr StringLiteral kAlreadySetRealMKN = "already_set_real_mkn";
constexpr StringLiteral kNormalizedInitOrBias = "normalized_init_or_bias";
constexpr StringLiteral kMayNotExec = "may_not_exec";
constexpr StringLiteral kFallBackNotExec = "fallback_not_exec";

// Set on an mmad whose CCF still owes a tail fallback. Emission is deferred to
// ReuseL0CAddIfPattern, which can see the CCF's consumer and so can tell
// whether a fallback is needed at all.
constexpr StringLiteral kDeferredTailFallback = "deferred_tail_fallback";

// Tags the i1 that records whether the L0C block was left dirty by an earlier
// CCF, so that a later CCF can reuse it instead of rebuilding the predicate.
constexpr StringLiteral kCounterPrevious = "counter_previous";

// Marker set by FoldFractalVtransposePattern to distinguish a real 2D transpose
// from a fractal layout indicator (nZ vs zN) in extractRealMKN.
constexpr StringLiteral kFractalVtransposeFolded = "fractal_vtranspose_folded";

// Keep an existing unit attr: it already covers every result. Otherwise record
// `resultIdx` in the same i32 array form as `normalized_in_L0C`.
static void addRemainInL0CIndex(Operation *op, unsigned resultIdx) {
  llvm::StringLiteral attrName = hivm::RemainInL0CAttr::name;
  Builder builder(op->getContext());
  utils::insertIntegerAttrToArrayAttr(op, attrName, resultIdx, builder);
}

enum class CCFKind { For, While, If, Other };

static CCFKind getCCFKind(Operation *op) {
  if (isa<scf::ForOp>(op))
    return CCFKind::For;
  if (isa<scf::WhileOp>(op))
    return CCFKind::While;
  if (isa<scf::IfOp>(op))
    return CCFKind::If;
  return CCFKind::Other;
}

static bool isCCFOp(Operation *op) { return getCCFKind(op) != CCFKind::Other; }

static bool isLoopCCFOp(Operation *op) {
  CCFKind kind = getCCFKind(op);
  return kind == CCFKind::For || kind == CCFKind::While;
}

static ValueRange getLoopCCFInits(Operation *loopOp) {
  switch (getCCFKind(loopOp)) {
  case CCFKind::For:
    return cast<scf::ForOp>(loopOp).getInitArgs();
  case CCFKind::While:
    return cast<scf::WhileOp>(loopOp).getInits();
  default:
    llvm_unreachable("unsupported loop ccf op");
  }
}

static MutableArrayRef<OpOperand> getLoopCCFInitsMutable(Operation *loopOp) {
  switch (getCCFKind(loopOp)) {
  case CCFKind::For:
    return cast<scf::ForOp>(loopOp).getInitArgsMutable();
  case CCFKind::While:
    return cast<scf::WhileOp>(loopOp).getInitsMutable();
  default:
    llvm_unreachable("unsupported loop ccf op");
  }
}

// scf.for has a leading induction variable before its iter args; scf.while
// does not.
static unsigned getLoopCCFInductionVarOffset(Operation *loopOp) {
  return isa<scf::ForOp>(loopOp) ? 1 : 0;
}

/// Resolve the architecture from the nearest enclosing ModuleOp that carries
/// `hacc.target`; tests may wrap funcs in a nested module without the attr.
bool isRegBasedFor(Operation *from) {
  for (Operation *p = from; p; p = p->getParentOp()) {
    if (auto moduleOp = dyn_cast<ModuleOp>(p)) {
      if (hacc::utils::getTargetDevice(moduleOp).has_value())
        return hacc::utils::isRegBasedArch(moduleOp);
    }
  }
  if (auto moduleOp = dyn_cast<ModuleOp>(from))
    return hacc::utils::isRegBasedArch(moduleOp);
  if (auto moduleOp = from->getParentOfType<ModuleOp>())
    return hacc::utils::isRegBasedArch(moduleOp);
  return false;
}

bool isNotWritten(Operation *val) {
  return llvm::none_of(val->getUses(), [&val](OpOperand &user) {
    Operation *maybeWriter = user.getOwner();
    auto maybeCopyOpInterface = dyn_cast<CopyOpInterface>(maybeWriter);
    return maybeCopyOpInterface &&
           maybeCopyOpInterface.getTarget().getDefiningOp() == val;
  });
}

Operation *getSingleWriter(Operation *val) {
  for (OpOperand &user : val->getUses()) {
    Operation *maybeWriter = user.getOwner();
    if (!isa<CopyOpInterface>(maybeWriter))
      continue;

    Operation *dstOp =
        cast<CopyOpInterface>(maybeWriter).getTarget().getDefiningOp();
    if (dstOp != val)
      continue;

    return maybeWriter;
  }
  return nullptr;
}

static bool isConstZero(Value v) {
  if (!v)
    return false;

  auto type = getElementTypeOrSelf(v);
  if (isa<FloatType>(type)) {
    if (matchPattern(v, m_PosZeroFloat()) ||
        matchPattern(v, m_NegZeroFloat())) {
      return true;
    }
  } else if (type.isIntOrIndex()) {
    if (matchPattern(v, m_Zero())) {
      return true;
    }
  }
  return false;
}

/// Optimize padding on L1 if we're given the hint.
bool tryOptimizePad(Operation *maybeLoadOp, Value mmadSource,
                    PatternRewriter &rewriter) {
  if (isa<BlockArgument>(mmadSource))
    return false;

  bool padKOnly =
      utils::getAnnotateOpWithAttr(mmadSource, kDotPadOnlyK).has_value();
  if (!padKOnly)
    return false;

  auto loadOp = dyn_cast_if_present<hivm::LoadOp>(maybeLoadOp);
  if (!loadOp)
    return false;

  if (!isConstZero(loadOp.getPadValue()))
    return false;

  LDBG("removing pad for load op: " << *loadOp);
  rewriter.modifyOpInPlace(loadOp, [&loadOp]() {
    loadOp.setPadModeAttr(hivm::PadModeAttr());
    loadOp.getPadValueMutable().clear();
    loadOp.getLeftPaddingNumMutable().clear();
    loadOp.getRightPaddingNumMutable().clear();
    loadOp.setInitOutBuffer(false);
    loadOp.getInitConditionMutable().clear();
  });
  return true;
}

SmallVector<Value> getShapeFromMixedSizes(ArrayRef<OpFoldResult> mixedSizes,
                                          Location loc,
                                          PatternRewriter &rewriter) {
  SmallVector<Value> sizes;
  for (OpFoldResult size : mixedSizes) {
    sizes.push_back(mlir::getValueOrCreateConstantIndexOp(rewriter, loc, size));
  }
  return sizes;
}

/// Express the selected main or tail shape in the coordinate system seen by
/// `val` by replaying collapse_shape operations from `rootAlloc` to `val`.
SmallVector<Value> applyMemRefCollapseShapes(Value val,
                                             memref::AllocOp rootAlloc,
                                             SmallVector<Value> shape,
                                             Location loc,
                                             PatternRewriter &rewriter) {
  if (auto toTensor = val.getDefiningOp<bufferization::ToTensorOp>())
    val = toTensor.getMemref();

  SmallVector<memref::CollapseShapeOp> collapseOps;
  Value current = val;
  while (current != rootAlloc.getResult()) {
    if (auto collapse = current.getDefiningOp<memref::CollapseShapeOp>()) {
      collapseOps.push_back(collapse);
      current = collapse.getSrc();
      continue;
    }
    if (current.getDefiningOp<memref::ExpandShapeOp>()) {
      // TODO: Map the selected main/tail shape into the 2D coordinate system
      // produced by memref.expand_shape.
      return shape;
    }
    if (auto view =
            dyn_cast_if_present<ViewLikeOpInterface>(current.getDefiningOp())) {
      current = view.getViewSource();
      continue;
    }
    // Preserve the previous behavior for unsupported def-use chains.
    return shape;
  }

  for (memref::CollapseShapeOp collapse : llvm::reverse(collapseOps)) {
    SmallVector<Value> collapsedShape;
    for (ReassociationIndices group : collapse.getReassociationIndices()) {
      assert(!group.empty() && "expected non-empty reassociation group");
      Value size = shape[group.front()];
      for (int64_t dim : llvm::drop_begin(group))
        size = rewriter.create<arith::MulIOp>(loc, size, shape[dim]);
      collapsedShape.push_back(size);
    }
    shape = std::move(collapsedShape);
  }
  return shape;
}

// If value is from memref, we get shape from memref.subview or memref.alloc.
// If value is from tensor, we get shape from value directly.
FailureOr<SmallVector<Value>>
getRealShapeFromMemrefOrTensor(Value val, Location loc,
                               PatternRewriter &rewriter) {
  // Assume this is a memref.space_cast from a tight couple buffer.
  // Assume it must be a static shape.
  // TODO: Properly get the shape.
  if (auto toTensor =
          dyn_cast_if_present<bufferization::ToTensorOp>(val.getDefiningOp())) {
    if (auto memspace = dyn_cast_if_present<memref::MemorySpaceCastOp>(
            toTensor.getMemref().getDefiningOp())) {
      return getShapeFromMixedSizes(
          memref::getMixedSizes(rewriter, loc, memspace->getResult(0)), loc,
          rewriter);
    }
  }
  if (isa<RankedTensorType>(val.getType()) &&
      !val.getDefiningOp<bufferization::ToTensorOp>())
    return getShapeFromMixedSizes(tensor::getMixedSizes(rewriter, loc, val),
                                  loc, rewriter);

  FailureOr<memref::AllocOp> status = getMemRefAlloc(val);
  if (failed(status)) {
    if (isa<MemRefType>(val.getType()))
      return getShapeFromMixedSizes(memref::getMixedSizes(rewriter, loc, val),
                                    loc, rewriter);
    return getShapeFromMixedSizes(tensor::getMixedSizes(rewriter, loc, val),
                                  loc, rewriter);
  }

  memref::AllocOp rootAlloc = *(status);
  SmallVector<Operation *> candidateSubViews;
  // Find all SubViewOps that uses the root AllocOp.
  for (OpOperand &user : rootAlloc->getUses()) {
    if (auto target = dyn_cast<memref::SubViewOp>(user.getOwner())) {
      candidateSubViews.push_back(user.getOwner());
    }
  }
  // If there is no SubView, return Alloc's shape
  if (candidateSubViews.empty()) {
    auto shape = getValueListFromMixedTypeLists(
        rootAlloc.getDynamicSizes(), rootAlloc.getMemref().getType().getShape(),
        val.getLoc(), rewriter);
    return applyMemRefCollapseShapes(val, rootAlloc, std::move(shape), loc,
                                     rewriter);
  }
  // Filter the SubViewOps that is NOT written into.
  candidateSubViews.erase(llvm::remove_if(candidateSubViews, isNotWritten),
                          candidateSubViews.end());
  if (candidateSubViews.size() != 1) {
    LDBG("candidate subview size : " << candidateSubViews.size());
    return rootAlloc.emitError("Don't support the case when the root alloc "
                               "is subview-ed and written to multiple times");
  }

  auto *writerOp = getSingleWriter(candidateSubViews.front());
  assert(writerOp != nullptr);
  // We can only optimize the padding on L1 if the users explicitly
  // give us the hint that they only want to pad the K-dimension.
  // Otherwise, if we only use the real M and real N to calculate mmad,
  // there will be dirty data on the non-padded region.
  bool optimized = tryOptimizePad(writerOp, val, rewriter);
  auto subview = dyn_cast<memref::SubViewOp>(*candidateSubViews.begin());
  if (!optimized) {
    LDBG("Using main block size for mmadL1");
    auto shape = getValueListFromMixedTypeLists(
        rootAlloc.getDynamicSizes(), rootAlloc.getMemref().getType().getShape(),
        val.getLoc(), rewriter);
    return applyMemRefCollapseShapes(val, rootAlloc, std::move(shape), loc,
                                     rewriter);
  }
  LDBG("Using tail block size for mmadL1");
  assert(subview != nullptr);
  auto tailShape = getValueListFromMixedTypeLists(
      subview.getSizes(), subview.getStaticSizes(), val.getLoc(), rewriter);
  return applyMemRefCollapseShapes(val, rootAlloc, std::move(tailShape), loc,
                                   rewriter);
}

inline Value getBiasInputForPerChannelAdd(Value v) {
  auto defOp = traceDefOp<hivm::VBrcOp>(v);
  assert(defOp.has_value());
  auto brcOp = cast<hivm::VBrcOp>(defOp.value());
  Value src = brcOp.getSrc();
  if (auto expandShapeOp = src.getDefiningOp<tensor::ExpandShapeOp>())
    src = extractMmadBiasFromPotentialUnitDimExpand(src);

  // Consider fp16 to fp32 inner conversion form l1ToBias
  if (auto castOp = src.getDefiningOp<hivm::VCastOp>())
    if (getElementTypeOrSelf(castOp.getSingleSrc().getType()).isF16() &&
        getElementTypeOrSelf(castOp.getSingleDst().getType()).isF32())
      src = castOp.getSingleSrc();

  if (auto expandShapeOp = src.getDefiningOp<tensor::ExpandShapeOp>())
    src = extractMmadBiasFromPotentialUnitDimExpand(src);

  return src;
}

struct NormalizeMatmulPass
    : public impl::NormalizeMatmulBase<NormalizeMatmulPass> {
  using Base::Base;
  void runOnOperation() override;
};

FailureOr<SmallVector<Value>>
extractRealMKN(LocalMatmulLikeOpInterface matmulOp, PatternRewriter &rewriter) {
  auto loc = matmulOp.getLoc();
  SmallVector<Value> mkn;
  const bool isBatchMmad = isa<BatchMmadL1Op>(matmulOp.getOperation());
  const size_t batchIndexBias = isBatchMmad ? 1 : 0;
  auto realMK =
      getRealShapeFromMemrefOrTensor(matmulOp.getMatmulA(), loc, rewriter);
  const int matrixSize = 2;
  const int matrixFractalSize = 4;
  if (failed(realMK) ||
      ((*realMK).size() != matrixSize + batchIndexBias &&
       (*realMK).size() != matrixFractalSize + batchIndexBias)) {
    return failure();
  }
  auto realKN =
      getRealShapeFromMemrefOrTensor(matmulOp.getMatmulB(), loc, rewriter);
  if (failed(realKN) ||
      ((*realKN).size() != matrixSize + batchIndexBias &&
       (*realKN).size() != matrixFractalSize + batchIndexBias)) {
    return failure();
  }
  // set m, k, n
  // TODO: m is set to be l1M for group gemm scenario (use kDotPadOnlyK),
  //       which should be enhanced.
  Value realM;
  // On a Fractal->ND convert_layout operand the transpose flag encodes the
  // fractal layout (nZ vs zN) rather than a 2D transpose, so it must not swap
  // m and k. Once FoldFractalVtransposePattern has absorbed a real vtranspose
  // into the flag it also marks the op, and the flag means a 2D transpose
  // again.
  auto isFractalSpaceTranspose = [&](Value v) -> bool {
    auto convert = v.getDefiningOp<ConvertLayoutOp>();
    if (!convert)
      return false;
    if (convert.getSrcLayout().getDataLayout() != hivm::DataLayout::Fractal ||
        !convert.getDstLayout().isNDLayout())
      return false;
    return !matmulOp->hasAttr(kFractalVtransposeFolded);
  };
  if ((*realMK).size() == matrixFractalSize + batchIndexBias) {
    // Fractal 4D shape
    if (matmulOp.isMatmulATransposed()) {
      realM = rewriter.create<arith::MulIOp>(loc, (*realMK)[0 + batchIndexBias],
                                             (*realMK)[3 + batchIndexBias]);
    } else {
      realM = rewriter.create<arith::MulIOp>(loc, (*realMK)[1 + batchIndexBias],
                                             (*realMK)[2 + batchIndexBias]);
    }
  } else {
    // Original 2D shape logic
    if (matmulOp.isMatmulATransposed() &&
        !isFractalSpaceTranspose(matmulOp.getMatmulA())) {
      realM = (*realMK)[1 + batchIndexBias];
    } else {
      realM = (*realMK)[0 + batchIndexBias];
    }
  }

  if (utils::getAnnotateOpWithAttr(matmulOp.getMatmulA(), kDotPadOnlyK)
          .has_value()) {
    auto cType = dyn_cast<RankedTensorType>(matmulOp.getMatmulC().getType());
    if (cType && cType.hasStaticShape()) {
      const size_t l1MIdx = isBatchMmad ? 1 : 0;
      int64_t l1M = cType.getShape()[l1MIdx + batchIndexBias];
      realM = rewriter.create<arith::ConstantIndexOp>(loc, l1M);
    }
  }

  mkn.push_back(realM);
  if ((*realMK).size() == matrixFractalSize + batchIndexBias) {
    if (matmulOp.isMatmulATransposed()) {
      mkn.push_back(rewriter.create<arith::MulIOp>(
          loc, (*realMK)[1 + batchIndexBias], (*realMK)[2 + batchIndexBias]));
    } else {
      mkn.push_back(rewriter.create<arith::MulIOp>(
          loc, (*realMK)[0 + batchIndexBias], (*realMK)[3 + batchIndexBias]));
    }
  } else {
    if (matmulOp.isMatmulATransposed() &&
        !isFractalSpaceTranspose(matmulOp.getMatmulA())) {
      mkn.push_back((*realMK)[0 + batchIndexBias]);
    } else {
      mkn.push_back((*realMK)[1 + batchIndexBias]);
    }
  }
  if ((*realKN).size() == matrixFractalSize + batchIndexBias) {
    if (matmulOp.isMatmulBTransposed()) {
      mkn.push_back(rewriter.create<arith::MulIOp>(
          loc, (*realKN)[1 + batchIndexBias], (*realKN)[2 + batchIndexBias]));
    } else {
      mkn.push_back(rewriter.create<arith::MulIOp>(
          loc, (*realKN)[0 + batchIndexBias], (*realKN)[3 + batchIndexBias]));
    }
  } else {
    if (matmulOp.isMatmulBTransposed() &&
        !isFractalSpaceTranspose(matmulOp.getMatmulB())) {
      mkn.push_back((*realKN)[0 + batchIndexBias]);
    } else {
      mkn.push_back((*realKN)[1 + batchIndexBias]);
    }
  }
  return mkn;
}

struct SetRealMKNPattern
    : public OpInterfaceRewritePattern<LocalMatmulLikeOpInterface> {
  using OpInterfaceRewritePattern<
      LocalMatmulLikeOpInterface>::OpInterfaceRewritePattern;

  LogicalResult matchAndRewrite(LocalMatmulLikeOpInterface mmadLikeOp,
                                PatternRewriter &rewriter) const override {
    Operation *op = mmadLikeOp.getOperation();
    if (op->hasAttr(kAlreadySetRealMKN))
      return rewriter.notifyMatchFailure(op, "Pattern already applied");

    auto mkn = extractRealMKN(mmadLikeOp, rewriter);
    if (failed(mkn)) {
      op->emitError(
          "NormalizeMatmul SetRealMKNPattern failed to extract M/K/N");
      return failure();
    }

    // This pattern is intended to run only once. We clone the op and use
    // `GreedyRewriteStrictness::ExistingOps` to achieve this.
    Operation *newOp = rewriter.clone(*op);
    cast<LocalMatmulLikeOpInterface>(newOp).setMatmulRealMKN(
        (*mkn)[0], (*mkn)[1], (*mkn)[2]);
    rewriter.replaceOp(op, newOp);
    newOp->setAttr(kAlreadySetRealMKN, rewriter.getUnitAttr());
    return success();
  }
};

static bool tracesToLocalMatmulLike(Value v) {
  return traceDefOp<MmadL1Op>(v).has_value() ||
         traceDefOp<BatchMmadL1Op>(v).has_value() ||
         traceDefOp<MmadMxL1Op>(v).has_value();
}

static LocalMatmulLikeOpInterface
cloneLocalMatmulLikeOp(PatternRewriter &rewriter,
                       LocalMatmulLikeOpInterface op) {
  return cast<LocalMatmulLikeOpInterface>(rewriter.clone(*op.getOperation()));
}

/// Input IR:
///
/// ```
/// %2 = ops // not 0 const
/// %3 = hivm.hir.mmadL1 ins(*)
///        outs(%2 : tensor<16x32xf32>) -> tensor<16x32xf32>
/// ```
///
/// is converted into:
/// ```
/// %2 = ops
/// %3 = tensor.empty() : tensor<16x32xf32>
/// %4 = hivm.hir.mmadL1 ins(*)
///        outs(%3 : tensor<16x32xf32>) -> tensor<16x32xf32>
/// %5 = hivm.hir.vadd ins(%2, %4: tensor<1x32xf32>) outs(%2 :
/// tensor<16x32xf32>)
/// ```
LogicalResult decomposeMatmulWithElementwiseAdd(PatternRewriter &rewriter,
                                                LocalMatmulLikeOpInterface op) {
  auto newMmadInit =
      mlir::utils::createEmptyOp(rewriter, op.getLoc(), op.getMatmulC());
  auto newMmad = cloneLocalMatmulLikeOp(rewriter, op);
  newMmad.setMatmulC(newMmadInit);
  Value constTrue = rewriter.create<arith::ConstantIntOp>(op.getLoc(), 1, 1);
  newMmad.setInitCondition(constTrue);
  auto addInit =
      mlir::utils::createEmptyOp(rewriter, op.getLoc(), op.getMatmulC());
  auto addOp = rewriter.create<hivm::VAddOp>(
      op.getLoc(), TypeRange{newMmad.getOperation()->getResult(0).getType()},
      ValueRange{newMmad.getOperation()->getResult(0), op.getMatmulC()},
      ValueRange{addInit});

  rewriter.replaceOp(op.getOperation(), addOp.getResult());
  return success();
}

/// C is a direct broadcast of constant zero. The mmad's own L0C zero-init
/// (init condition = true) already accounts for it, so no vadd / extra
/// tensor.empty UB buffer is needed. Only the direct defining op qualifies: a
/// loop-carried accumulator whose vbrc is just the initial value holds real
/// data from iteration 1 on, so folding would lose the cross-loop
/// accumulation.
///
/// Input IR:
///
/// ```
/// %0 = tensor.empty()
/// %1 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%0 : tensor<16x32xf32>)
///        -> tensor<16x32xf32>
/// %2 = hivm.hir.mmadL1 ins(%a, %b, %false, %c16, %c16, %c16 : ...)
///        outs(%1 : tensor<16x32xf32>) -> tensor<16x32xf32>
/// ```
///
/// is converted into:
/// ```
/// %0 = tensor.empty() : tensor<16x32xf32>
/// %1 = hivm.hir.mmadL1 ins(%a, %b, %true, %c16, %c16, %c16 : ...)
///        outs(%0 : tensor<16x32xf32>) -> tensor<16x32xf32>
/// ```
LogicalResult decomposeMatmulWithZeroInitC(PatternRewriter &rewriter,
                                           LocalMatmulLikeOpInterface op) {
  auto newMmadInit =
      mlir::utils::createEmptyOp(rewriter, op.getLoc(), op.getMatmulC());
  auto newMmad = cloneLocalMatmulLikeOp(rewriter, op);
  newMmad.setMatmulC(newMmadInit);
  Value constTrue = rewriter.create<arith::ConstantIntOp>(op.getLoc(), 1, 1);
  newMmad.setInitCondition(constTrue);
  rewriter.replaceOp(op.getOperation(), newMmad.getOperation()->getResult(0));
  return success();
}

/// Input IR:
///
/// ```
/// %0 = tensor.empty()
/// scf.for ... iter_args(%arg0 = %0)
/// %1 = hivm.hir.mmadL1 ins(*)
///        outs(%arg0 : tensor<16x32xf32>) -> tensor<16x32xf32>
/// ```
///
/// is converted into:
/// ```
/// %0 = tensor.empty()
/// %1 = hivm.vbrc (0, %0) -> tensor<16x32xf32>
/// scf.for ... iter_args(%arg0 = %1)
//  %2 = tensor.empty() : tensor<16x32xf32>
/// %3 = hivm.hir.mmadL1 ins(*)
///        outs(%2 : tensor<16x32xf32>) -> tensor<16x32xf32>
/// %4 = hivm.hir.vadd ins(%arg0, %3) outs(%arg0)
/// ```
///
/// This is the mem-based answer to loop-carried accumulation: zero the buffer
/// before the loop and add the partial sums back afterwards. Where
/// NormalizeMmadCCFPattern applies it keeps the accumulation in L0C instead and
/// this decomposition never runs, so it now only serves the cases that pattern
/// declines.
LogicalResult
decomposeMatmulWithCrossLoopElementwiseAdd(PatternRewriter &rewriter,
                                           LocalMatmulLikeOpInterface op) {
  Location loc = op.getLoc();

  auto maybePreLoopEmptyOp = traceDefOp<tensor::EmptyOp>(op.getMatmulC());
  assert(maybePreLoopEmptyOp.has_value());

  auto preLoopEmptyOp = cast<tensor::EmptyOp>(maybePreLoopEmptyOp.value());
  rewriter.setInsertionPointAfterValue(preLoopEmptyOp);

  auto mmadCType = op.getMatmulC().getType();
  auto elemType = getElementTypeOrSelf(mmadCType);
  auto constZero = utils::createConstantOp<int>(rewriter, loc, elemType, 0);
  auto zeroFillOp = rewriter.create<hivm::VBrcOp>(
      loc, TypeRange{mmadCType}, constZero, preLoopEmptyOp.getResult());
  rewriter.replaceAllUsesExcept(preLoopEmptyOp.getResult(),
                                zeroFillOp->getResults()[0], zeroFillOp);

  rewriter.setInsertionPointAfter(op.getOperation());
  auto newMmadInit = mlir::utils::createEmptyOp(rewriter, loc, op.getMatmulC());
  auto newMmad = cloneLocalMatmulLikeOp(rewriter, op);
  newMmad.setMatmulC(newMmadInit);
  Value constTrue = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
  newMmad.setInitCondition(constTrue);

  auto addInit = mlir::utils::createEmptyOp(rewriter, loc, op.getMatmulC());
  auto addOp = rewriter.create<hivm::VAddOp>(
      loc, TypeRange{newMmad.getOperation()->getResult(0).getType()},
      ValueRange{newMmad.getOperation()->getResult(0), op.getMatmulC()},
      ValueRange{addInit});

  rewriter.replaceOp(op.getOperation(), addOp.getResult());
  return success();
}

/// Input IR:
///
/// ```
/// %arg = ...
/// %cond = arith.cmpi (...)
/// %mmad = mmadL1 ins(%A, %B, %cond, ...) outs(%arg)
///
/// ```
///
/// is converted into:
/// ```
/// %arg = ...
/// %cond = arith.cmpi (...)
/// %tmp = tensor.empty
/// %mmad = mmadL1 ins(%A, %B, true, ...) outs(%tmp)
///
/// %res = scf.if %cond {
///   yield %mmad
/// } else {
///   %bias = add ins(%arg, %mmad)
///   yield %bias
/// }
/// ```
LogicalResult
decomposeMatmulWithConditionalElementwiseAdd(PatternRewriter &rewriter,
                                             LocalMatmulLikeOpInterface op) {
  Location loc = op.getLoc();
  auto newMmadInit = mlir::utils::createEmptyOp(rewriter, loc, op.getMatmulC());
  auto newMmad = cloneLocalMatmulLikeOp(rewriter, op);
  newMmad.setMatmulC(newMmadInit);
  Value constTrue = rewriter.create<arith::ConstantIntOp>(op.getLoc(), 1, 1);
  newMmad.setInitCondition(constTrue);

  auto ifOp =
      rewriter.create<scf::IfOp>(loc, newMmad.getOperation()->getResultTypes(),
                                 op.getMatmulInitCondition(),
                                 /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(ifOp.thenBlock());
    rewriter.create<scf::YieldOp>(loc, newMmad.getOperation()->getResults());
  }
  {
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(ifOp.elseBlock());
    auto addInit = mlir::utils::createEmptyOp(rewriter, loc, op.getMatmulC());
    auto addOp = rewriter.create<hivm::VAddOp>(
        loc, TypeRange{newMmad.getOperation()->getResult(0).getType()},
        ValueRange{newMmad.getOperation()->getResult(0), op.getMatmulC()},
        ValueRange{addInit});
    rewriter.create<scf::YieldOp>(loc, addOp->getResults());
  }
  rewriter.replaceOp(op.getOperation(), ifOp.getResults());
  return success();
}

/// Input IR:
///
/// ```
/// %alloc = memref.alloc() : memref<1x32xf32>
/// hivm.hir.load ins(%bias : memref<1x32xf32>) outs(%alloc: memref<1x32xf32>)
/// %1 = bufferization.to_tensor %alloc restrict writable : memref<1x32xf32>
/// %2 = tensor.empty() : tensor<16x32xf32>
/// %3 = hivm.hir.vbrc ins(%1 : tensor<1x32xf32>) outs(%2 : tensor<16x32xf32>)
///        broadcast_dims = [0]
/// %4 = hivm.hir.mmadL1 ins(*) outs(%3 : tensor<16x32xf32>) ->
///        tensor<16x32xf32>
/// ```
///
/// is converted into
/// ```
/// %alloc = memref.alloc() : memref<1x32xf32>
/// hivm.hir.load ins(%bias : memref<1x32xf32>) outs(%alloc: memref<1x32xf32>)
/// %1 = bufferization.to_tensor %alloc restrict writable : memref<1x32xf32>
/// %2 = tensor.empty() : tensor<16x32xf32>
/// %3 = hivm.hir.mmadL1 ins(*, bias = %1) outs(%2 : tensor<16x32xf32>) ->
///        tensor<16x32xf32>
/// ```
LogicalResult decomposeMatmulWithPerChannelAdd(PatternRewriter &rewriter,
                                               LocalMatmulLikeOpInterface op) {
  auto perChannelValue = getBiasInputForPerChannelAdd(op.getMatmulC());
  auto newMmadInit =
      mlir::utils::createEmptyOp(rewriter, op.getLoc(), op.getMatmulC());
  auto newMmad = cloneLocalMatmulLikeOp(rewriter, op);
  newMmad.setMatmulC(newMmadInit);
  newMmad.setPerChannelBias(perChannelValue);
  Value constTrue = rewriter.create<arith::ConstantIntOp>(op.getLoc(), 1, 1);
  // reset init flag to true
  newMmad.setInitCondition(constTrue);
  rewriter.replaceOp(op.getOperation(), newMmad.getOperation());
  return success();
}

/// Input IR:
///
/// ```
/// %0 = tensor.empty() : tensor<16x128xf32>
/// %1 = scf.for %2 = lb to ub iter_args(%arg1 = %0) ->
///   (tensor<16x128xf32>) : i32 {
///  %2 = hivm.hir.mmadL1 ins(*) outs(%arg1 : tensor<16x128xf32>) ->
///         tensor<16x128xf32>
///  scf.yield ...
/// }
/// %2 = hivm.hir.vbrc ins(%bias : tensor<1x128xf32>)
///        outs(%5 : tensor<16x128xf32>)
///        broadcast_dims = [0] -> tensor<16x128xf32>
/// %3 = tensor.empty() : tensor<16x128xf32>
/// %4 = hivm.hir.vadd ins(%1, %2 : tensor<16x128xf32>, tensor<16x128xf32>)
///        outs(%3 : tensor<16x128xf32>) -> tensor<16x128xf32>
/// some_use(%4)
/// ```
///
/// is converted into
/// ```
/// %0 = tensor.empty() : tensor<16x128xf32>
/// %1 = scf.for %2 = lb to ub iter_args(%arg1 = %0) ->
///   (tensor<16x128xf32>) : i32 {
///    %2 = hivm.hir.mmadL1 ins(*, bias = %bias)
///           outs(%arg1 : tensor<16x128xf32>) -> tensor<16x128xf32>
///   scf.yield ...
/// }
/// some_use(%1)
/// ```
LogicalResult decomposeMatmulWithPostPerChannelAddWithSplitKAdd(
    PatternRewriter &rewriter, LocalMatmulLikeOpInterface op) {
  auto matmulOutput = op.getMatmulC();
  auto blockArg = dyn_cast_if_present<BlockArgument>(matmulOutput);
  assert(blockArg && "blockArg is not nullptr for split k");
  auto scfForOp =
      dyn_cast_if_present<scf::ForOp>(blockArg.getOwner()->getParentOp());
  assert(scfForOp && "scfForOp is not nullptr for split k");
  Value scfRes = scfForOp->getResults()[blockArg.getArgNumber() - 1];
  auto addOp = cast<hivm::VAddOp>(*scfRes.getUsers().begin());
  int64_t brcInputIndex = -1;
  int64_t matmulInputIndex = -1;
  auto addInputs = addOp.getSrc();
  for (int64_t i = 0; i < static_cast<int64_t>(addInputs.size()); i++) {
    if (traceDefOp<hivm::VBrcOp>(addInputs[i]).has_value()) {
      brcInputIndex = i;
    } else if (tracesToLocalMatmulLike(addInputs[i])) {
      matmulInputIndex = i;
    }
  }
  if (brcInputIndex == -1 || matmulInputIndex == -1) {
    return failure();
  }

  auto perChannelVal = getBiasInputForPerChannelAdd(addInputs[brcInputIndex]);
  op.setPerChannelBias(perChannelVal);
  rewriter.replaceAllUsesWith(addOp->getResults()[0], scfRes);
  return success();
}

/// Input IR:
///
/// ```
/// %alloc = memref.alloc()
/// %32 = bufferization.to_tensor %alloc
/// %33 = tensor.empty()
/// %34 = hivm.hir.vcast ins(%32) outs(%33)
/// %35 = tensor.empty()
/// %expanded = tensor.expand_shape %34
/// %36 = vbrc %expanded: (1, n) %35 :(m, n)
/// %mat = for split k (%iterator = %36) {
///   %acc_mad = mmadL1 dst(%iterator)
///   yield %acc_mad
/// }
/// ```
///
/// is converted into
/// ```
/// %0 = tensor.empty() : tensor<16x128xf32>
/// %1 = scf.for %arg12 = %lb to ub iter_args(%arg1 = %0) ->
///   (tensor<16x128xf32>) : i32 {
///   %init = arith.cmpi eq, %arg12, %lb : i32
///   %2 = hivm.hir.mmadL1 ins(*, %init, *, bias = %bias)
///           outs(%arg1 : tensor<16x128xf32>) -> tensor<16x128xf32>
///   scf.yield ...
/// }
/// some_use(%1)
/// ```
LogicalResult decomposeMatmulWithMMInitPerChannelAddWithSplitK(
    PatternRewriter &rewriter, LocalMatmulLikeOpInterface op) {
  auto perChannelValue = getBiasInputForPerChannelAdd(op.getMatmulC());
  op.setPerChannelBias(perChannelValue);

  auto matmulOutput = op.getMatmulC();
  auto blockArg = dyn_cast_if_present<BlockArgument>(matmulOutput);
  assert(blockArg && "blockArg is not nullptr for mm init per channel split k");
  auto scfForOp =
      dyn_cast_if_present<scf::ForOp>(blockArg.getOwner()->getParentOp());
  assert(scfForOp && "scfForOp is not nullptr for mm init per channel split k");

  rewriter.setInsertionPoint(op.getOperation());
  auto additionalCondition = rewriter.create<arith::CmpIOp>(
      op.getLoc(), arith::CmpIPredicate::eq, scfForOp.getLowerBound(),
      scfForOp.getInductionVar());
  op.setInitCondition(additionalCondition);

  rewriter.setInsertionPoint(scfForOp);
  auto newMmadInit =
      mlir::utils::createEmptyOp(rewriter, op.getLoc(), op.getMatmulC());
  auto blockArgIdx = blockArg.getArgNumber() - 1;
  scfForOp.getInitArgsMutable()[blockArgIdx].assign(newMmadInit);
  return success();
}

bool hasDebugUse(Value val) {
  for (OpOperand &use : val.getUses()) {
    Operation *userOp = use.getOwner();
    if (isa<hivm::DebugOp>(userOp)) {
      return true;
    }
    for (Value result : userOp->getResults()) {
      if (hasDebugUse(result)) {
        return true;
      }
    }
  }
  return false;
}

// Find the outer res of scf.if and scf.for block
// The %arg should be the output of op if in scf.for
// The output is carried by the corresponding yield operand.
struct CCFInfo {
  Value inVal;
  Value outVal;
  BlockArgument blockArg;
  Operation *insertPointOp = nullptr;
  bool isFailure = false;
  bool mayNotExec = false;

  static CCFInfo getFailure(CCFInfo &info) {
    info.isFailure = true;
    return info;
  }
};

static Operation *getAncestorInBlock(Operation *inner, const Block *block) {
  Operation *cur = inner;
  while (cur) {
    if (cur->getBlock() == block) {
      return cur;
    }
    cur = cur->getParentOp();
  }
  return nullptr;
}

// Common handling for the loop-shaped CCFs. scf.for and scf.while carry the
// accumulator through their loop-carried values and differ only in whether the
// body block args start with an induction variable and how "may not execute" is
// decided.
static CCFInfo normalizeLoopCCF(Operation *op, CCFInfo info, Operation *loopOp,
                                Block *bodyBlock, bool hasInductionVar,
                                bool mayNotExec, ValueRange inits,
                                ValueRange results) {
  auto blockArg = dyn_cast_if_present<BlockArgument>(info.inVal);
  if (!blockArg || blockArg.getOwner() != bodyBlock)
    return CCFInfo::getFailure(info);

  unsigned argIdx = blockArg.getArgNumber() - (hasInductionVar ? 1 : 0);

  // Relax single-use: allow uses that are scf.if else pass-throughs and the
  // op itself.
  for (OpOperand &use : blockArg.getUses()) {
    Operation *user = use.getOwner();
    // Allowed: the op itself (mmad or inner for/if that chains to mmad).
    if (getAncestorInBlock(user, op->getBlock()) == op)
      continue;
    // Allowed: scf.if else-yield that passes blockArg through unchanged.
    if (auto yieldOp = dyn_cast<scf::YieldOp>(user)) {
      if (yieldOp->getBlock() ==
          dyn_cast<scf::IfOp>(yieldOp->getParentOp()).elseBlock())
        continue;
    }
    return CCFInfo::getFailure(info);
  }

  // The accumulation result must be carried by the corresponding yield
  // operand. Other users are allowed: they observe the same logical matmul
  // result, but do not participate in the accumulation chain.
  auto yieldOp = cast<scf::YieldOp>(bodyBlock->getTerminator());
  if (yieldOp.getOperand(argIdx) != info.outVal)
    return CCFInfo::getFailure(info);

  info.mayNotExec = mayNotExec;
  info.blockArg = blockArg;
  info.inVal = inits[argIdx];
  info.outVal = results[argIdx];
  info.insertPointOp = loopOp;

  // If the loop result has annotation.mark {matmul_at_least_once}, the matmul
  // inside is guaranteed to execute at least once, so override mayNotExec to
  // false regardless of the loop's static execution guarantee.
  auto maybeMarkOp =
      utils::getAnnotateOpWithAttr(info.outVal, "matmul_at_least_once");
  if (maybeMarkOp.has_value())
    info.mayNotExec = false;
  return info;
}

CCFInfo getOutermostCCFInfo(Operation *op, CCFInfo info) {
  Operation *parentOp = op->getParentOp();
  if (!parentOp || !isCCFOp(parentOp))
    return info;

  switch (getCCFKind(parentOp)) {
  case CCFKind::For: {
    auto forOp = cast<scf::ForOp>(parentOp);
    bool mayNotExec = info.mayNotExec;
    IntegerAttr ubAttr, lbAttr;
    if (matchPattern(forOp.getUpperBound(), m_Constant(&ubAttr)) &&
        matchPattern(forOp.getLowerBound(), m_Constant(&lbAttr))) {
      if (ubAttr.getValue().sle(lbAttr.getValue()))
        mayNotExec = true;
    } else {
      mayNotExec = true;
    }
    return getOutermostCCFInfo(
        parentOp, normalizeLoopCCF(op, info, forOp, forOp.getBody(),
                                   /*hasInductionVar=*/true, mayNotExec,
                                   forOp.getInitArgs(), forOp.getResults()));
  }
  case CCFKind::While: {
    auto whileOp = cast<scf::WhileOp>(parentOp);
    // A while loop may run zero times, so it is always conservatively
    // may-not-exec unless the matmul_at_least_once annotation below proves
    // otherwise.
    return getOutermostCCFInfo(
        parentOp, normalizeLoopCCF(op, info, whileOp, whileOp.getAfterBody(),
                                   /*hasInductionVar=*/false,
                                   /*mayNotExec=*/true, whileOp.getInits(),
                                   whileOp.getResults()));
  }
  case CCFKind::If: {
    auto ifOp = cast<scf::IfOp>(parentOp);
    if (!ifOp.elseBlock())
      return CCFInfo::getFailure(info);
    auto thenYieldOp = cast<scf::YieldOp>(ifOp.thenBlock()->getTerminator());
    auto elseYieldOp = cast<scf::YieldOp>(ifOp.elseBlock()->getTerminator());

    unsigned resultIdx = 0;
    bool found = false;
    if (op->getBlock() == ifOp.thenBlock()) {
      for (unsigned i = 0; i < thenYieldOp->getNumOperands(); ++i) {
        if (thenYieldOp->getOperand(i) == info.outVal) {
          resultIdx = i;
          found = true;
          break;
        }
      }
    } else {
      for (unsigned i = 0; i < elseYieldOp->getNumOperands(); ++i) {
        if (elseYieldOp->getOperand(i) == info.outVal) {
          resultIdx = i;
          found = true;
          break;
        }
      }
    }
    if (!found)
      return CCFInfo::getFailure(info);

    // The res should only be used by yields in the if block.
    for (OpOperand &use : info.outVal.getUses()) {
      Operation *user = use.getOwner();
      auto yieldOp = dyn_cast<scf::YieldOp>(user);
      if (!yieldOp)
        return CCFInfo::getFailure(info);
      if (yieldOp->getBlock() != op->getBlock())
        return CCFInfo::getFailure(info);
      if (use.getOperandNumber() != resultIdx)
        return CCFInfo::getFailure(info);
    }

    if (op->getBlock() == ifOp.thenBlock()) {
      if (elseYieldOp->getOperand(resultIdx) != info.inVal)
        return CCFInfo::getFailure(info);
    } else {
      if (thenYieldOp->getOperand(resultIdx) != info.inVal)
        return CCFInfo::getFailure(info);
    }

    if (!matchPattern(ifOp.getCondition(), m_One())) {
      info.mayNotExec = true;
    }
    info.outVal = ifOp->getResult(resultIdx);
    info.insertPointOp = ifOp;
    break;
  }
  case CCFKind::Other:
    break;
  }

  return getOutermostCCFInfo(parentOp, info);
}

CCFInfo getResFromSingleUseChain(LocalMatmulLikeOpInterface op) {
  CCFInfo initInfo;
  initInfo.inVal = op.getMatmulC();
  initInfo.outVal = op.getOperation()->getResult(0);
  initInfo.insertPointOp = op.getOperation();
  return getOutermostCCFInfo(op.getOperation(), initInfo);
}

Value initCounter(PatternRewriter &rewriter, Operation &op) {
  rewriter.setInsertionPoint(&op);
  // Alloca + store 0 before the inner scf.for. Outer-loop body re-runs this
  // every outer iteration, so the counter resets per outer step.
  Location loc = op.getLoc();
  Value counterBuf = rewriter.create<memref::AllocaOp>(
      loc, MemRefType::get({}, rewriter.getI32Type()));
  // Mark the alloca so downstream passes can recognize it as the
  // normalize-matmul iteration counter.
  counterBuf.getDefiningOp()->setAttr(kNormalizeMatmulCounterAttr,
                                      rewriter.getUnitAttr());
  Value zeroI32 = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
  auto storeOp =
      rewriter.create<memref::StoreOp>(loc, zeroI32, counterBuf, ValueRange{});
  storeOp->setAttr(hivm::TCoreTypeAttr::name,
                   hivm::TCoreTypeAttr::get(rewriter.getContext(),
                                            hivm::TCoreType::CUBE_AND_VECTOR));
  return counterBuf;
}

Value updateInitCondition(PatternRewriter &rewriter,
                          LocalMatmulLikeOpInterface op, Value counterBuf) {
  rewriter.setInsertionPoint(op.getOperation());
  Location loc = op.getLoc();
  auto curCount =
      rewriter.create<memref::LoadOp>(loc, counterBuf, ValueRange{});
  curCount->setAttr(hivm::TCoreTypeAttr::name,
                    hivm::TCoreTypeAttr::get(rewriter.getContext(),
                                             hivm::TCoreType::CUBE_AND_VECTOR));
  Value zeroI32 = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
  auto firstIterCond = rewriter.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::eq, curCount, zeroI32);

  // In the same then-branch, right after matmul: counter += 1; store back.
  // Counter only advances on iterations where the scf.if condition fired,
  // which is exactly what the fallback below relies on.
  rewriter.setInsertionPointAfter(op.getOperation());
  Value oneI32 = rewriter.create<arith::ConstantIntOp>(loc, 1, 32);
  Value nextCount = rewriter.create<arith::AddIOp>(loc, curCount, oneI32);
  auto storeOp = rewriter.create<memref::StoreOp>(loc, nextCount, counterBuf,
                                                  ValueRange{});
  storeOp->setAttr(hivm::TCoreTypeAttr::name,
                   hivm::TCoreTypeAttr::get(rewriter.getContext(),
                                            hivm::TCoreType::CUBE_AND_VECTOR));
  return firstIterCond;
}

hivm::VAddOp createVadd(PatternRewriter &rewriter, Location loc, Type type,
                        Value operandL, Value operandR) {
  auto addInit = mlir::utils::createEmptyOp(rewriter, loc, operandL);
  auto addOp = rewriter.create<hivm::VAddOp>(loc, TypeRange{type},
                                             ValueRange{operandL, operandR},
                                             ValueRange{addInit});
  return addOp;
}

unsigned getResultIndex(Operation &op, Value val) {
  unsigned idx = 0;
  for (Value result : op.getResults()) {
    if (result == val)
      break;
    idx++;
  }
  return idx;
}

// Forward declaration
static bool couldReuse(Value ccfInVal);

// Set kNormalizedInL0C attribute with proper index for scf::ForOp, scf::IfOp,
// or UnitAttr for other operations. If the attribute already exists, append
// the new index to the existing list instead of overwriting.
void setNormalizedInL0CWithIndex(PatternRewriter &rewriter,
                                 Operation &insertPointOp, Value ccfOutVal) {
  // skip the case that insertPointOp is mmad
  if (!isCCFOp(&insertPointOp))
    return;
  unsigned resultIdx = getResultIndex(insertPointOp, ccfOutVal);

  // Check if attribute already exists
  SmallVector<Attribute> indices;
  if (auto existingAttr =
          insertPointOp.getAttrOfType<ArrayAttr>(kNormalizedInL0C)) {
    // Append existing indices
    for (Attribute attr : existingAttr) {
      indices.push_back(attr);
    }
  }

  // Add the new index (avoid duplicates)
  auto newIdxAttr = rewriter.getI32IntegerAttr(resultIdx);
  bool isDuplicate = false;
  for (Attribute attr : indices) {
    if (auto idxAttr = mlir::dyn_cast<IntegerAttr>(attr)) {
      if (idxAttr.getInt() == static_cast<int64_t>(resultIdx)) {
        isDuplicate = true;
        break;
      }
    }
  }
  if (!isDuplicate) {
    indices.push_back(newIdxAttr);
  }

  insertPointOp.setAttr(kNormalizedInL0C, rewriter.getArrayAttr(indices));
}

void setRemainInL0CAttr(PatternRewriter &rewriter, Value ccfInVal) {
  if (Operation *defOp = ccfInVal.getDefiningOp()) {
    utils::insertIntegerAttrToArrayAttr(defOp, hivm::RemainInL0CAttr::name,
                                        getResultIndex(*defOp, ccfInVal),
                                        rewriter);
  }
}

// True if `val` is the result of a CCF op that this pass already normalized to
// accumulate in L0C, i.e. its index is listed in the op's kNormalizedInL0C.
bool isCCFOpResultInL0C(Operation *defOp, Value val) {
  // Handle scf.if: both then and else branches must be reusable
  if (auto ifOp = dyn_cast_if_present<scf::IfOp>(defOp)) {
    unsigned resultIdx = getResultIndex(*defOp, val);
    Value thenYield = ifOp.thenYield().getOperand(resultIdx);
    if (!couldReuse(thenYield))
      return false;
    if (auto elseYield = ifOp.elseYield())
      return couldReuse(elseYield.getOperand(resultIdx));
    return true;
  }

  // Handle scf.for and scf.while: check the normalized_in_L0C attribute.
  if (isLoopCCFOp(defOp)) {
    unsigned resultIdx = getResultIndex(*defOp, val);
    if (auto attr = defOp->getAttrOfType<ArrayAttr>(kNormalizedInL0C)) {
      for (Attribute a : attr) {
        if (auto idxAttr = dyn_cast<IntegerAttr>(a))
          if (idxAttr.getInt() == static_cast<int64_t>(resultIdx))
            return true;
      }
    }
    return false;
  }

  return false;
}

// Locate the iteration counter that `initCounter` placed in front of `ccfOp`
// for the CCF result at `idx`. Scanning stops at the previous CCF so that
// counters belonging to an earlier loop are not picked up by mistake.
Value findCounterBufFor(Operation *ccfOp, unsigned idx) {
  for (Operation *prev = ccfOp->getPrevNode(); prev;
       prev = prev->getPrevNode()) {
    if (auto allocaOp = dyn_cast<memref::AllocaOp>(prev)) {
      auto attr =
          allocaOp->getAttrOfType<IntegerAttr>(kNormalizeMatmulCounterAttr);
      if (attr && attr.getInt() == static_cast<int64_t>(idx))
        return allocaOp.getResult();
    }
    if (isCCFOp(prev))
      break;
  }
  return Value();
}

// A following CCF or bare mmad clears L0C through its own init condition, so
// whatever this CCF leaves behind is never read and no zero fill is needed. The
// guard only matters when the chain ends here, e.g. at a store or a return.
bool needsTailFallback(Value ccfOutVal) {
  // scf.if keeps the accumulator in L0C, but the value is not a single use:
  //   %1 = mmad
  //   scf.if {
  //     %2 = mmad outs(%1)
  //     scf.yield %2
  //   } else {
  //     scf.yield %1
  //   }
  // %1 is the outs of the then mmad and the else yield. hasOneUse() below is
  // false, so it would insert a zero fill and drop %1 out of L0C. Skip the
  // fill when every use is inside the if and the if result stays in L0C.
  for (OpOperand &use : ccfOutVal.getUses()) {
    Operation *user = use.getOwner();
    auto yieldOp = dyn_cast<scf::YieldOp>(user);
    if (!yieldOp || getCCFKind(yieldOp->getParentOp()) != CCFKind::If)
      continue;

    auto ifOp = cast<scf::IfOp>(yieldOp->getParentOp());
    unsigned resultIdx = use.getOperandNumber();
    if (resultIdx >= ifOp->getNumResults() ||
        !isCCFOpResultInL0C(ifOp, ifOp->getResult(resultIdx)))
      continue;

    bool allUsesInsideIf =
        llvm::all_of(ccfOutVal.getUses(), [&ifOp](OpOperand &candidateUse) {
          return ifOp->isAncestor(candidateUse.getOwner());
        });
    if (allUsesInsideIf)
      return false;
  }

  if (!ccfOutVal.hasOneUse())
    return true;

  Operation *user = *ccfOutVal.getUsers().begin();
  if (isLoopCCFOp(user)) {
    for (auto [i, init] : llvm::enumerate(getLoopCCFInits(user))) {
      if (init == ccfOutVal && isCCFOpResultInL0C(user, user->getResult(i))) {
        return false;
      }
    }
  }

  return !isa<hivm::MmadL1Op, hivm::BatchMmadL1Op, hivm::MmadMxL1Op>(user);
}

// Build an i1 telling whether the L0C block feeding `ccfInVal` still holds data
// that has to be cleared: true means dirty, false means a producer definitely
// wrote it. A constant is returned whenever the answer is known statically,
// which lets the callers drop the runtime check entirely.
Value getOrCreateCounterPrevious(PatternRewriter &rewriter, Value ccfInVal,
                                 Location loc) {
  Operation *defOp = ccfInVal.getDefiningOp();
  if (!defOp)
    return rewriter.create<arith::ConstantIntOp>(loc, 1, 1);

  if (isCCFOp(defOp)) {
    // Not normalized: nothing accumulated in L0C, so treat it as dirty.
    if (!defOp->hasAttr(kNormalizedInL0C))
      return rewriter.create<arith::ConstantIntOp>(loc, 1, 1);

    // A loop without kMayNotExec always ran, so its mmad wrote L0C.
    if (!defOp->hasAttr(kMayNotExec))
      return rewriter.create<arith::ConstantIntOp>(loc, 0, 1);

    // Otherwise the producer may not have run and we need its counter.
    unsigned idx = getResultIndex(*defOp, ccfInVal);
    Value counterBuf = findCounterBufFor(defOp, idx);
    if (!counterBuf)
      return rewriter.create<arith::ConstantIntOp>(loc, 1, 1);

    // Reuse the predicate already built for this counter, if any.
    for (Operation *next = defOp->getNextNode(); next;
         next = next->getNextNode()) {
      if (auto andOp = dyn_cast<arith::AndIOp>(next)) {
        if (andOp->hasAttr(kCounterPrevious)) {
          for (Value operand : andOp->getOperands()) {
            if (auto cmpOp = operand.getDefiningOp<arith::CmpIOp>())
              if (auto loadOp = cmpOp.getLhs().getDefiningOp<memref::LoadOp>())
                if (loadOp.getMemRef() == counterBuf)
                  return andOp.getResult();
          }
        }
      }
      if (auto cmpOp = dyn_cast<arith::CmpIOp>(next)) {
        if (cmpOp->hasAttr(kCounterPrevious))
          if (auto loadOp = cmpOp.getLhs().getDefiningOp<memref::LoadOp>())
            if (loadOp.getMemRef() == counterBuf)
              return cmpOp.getResult();
      }
      if (isCCFOp(next))
        break;
    }

    // The L0C is dirty only if it was already dirty coming in *and* this
    // producer did not run. For an scf.if we cannot tell which block yields the
    // value, so stay conservative.
    Value counterPrevIn;
    if (getCCFKind(defOp) == CCFKind::For) {
      auto forOp = cast<scf::ForOp>(defOp);
      if (idx < forOp.getInitArgs().size())
        counterPrevIn =
            getOrCreateCounterPrevious(rewriter, forOp.getInitArgs()[idx], loc);
      else
        counterPrevIn = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
    } else {
      counterPrevIn = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
    }
    if (matchPattern(counterPrevIn, m_Zero()))
      return rewriter.create<arith::ConstantIntOp>(loc, 0, 1);

    rewriter.setInsertionPointAfter(defOp);
    auto postCount =
        rewriter.create<memref::LoadOp>(loc, counterBuf, ValueRange{});
    postCount->setAttr(
        hivm::TCoreTypeAttr::name,
        hivm::TCoreTypeAttr::get(rewriter.getContext(),
                                 hivm::TCoreType::CUBE_AND_VECTOR));
    Value zeroI32 = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
    auto neverRan = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::eq, postCount, zeroI32);
    if (matchPattern(counterPrevIn, m_One())) {
      neverRan->setAttr(kCounterPrevious, rewriter.getUnitAttr());
      return neverRan.getResult();
    }
    auto counterPrevOut =
        rewriter.create<arith::AndIOp>(loc, counterPrevIn, neverRan);
    counterPrevOut->setAttr(kCounterPrevious, rewriter.getUnitAttr());
    return counterPrevOut.getResult();
  }

  // A bare mmad always writes L0C.
  if (isa<hivm::MmadL1Op, hivm::BatchMmadL1Op, hivm::MmadMxL1Op>(defOp))
    return rewriter.create<arith::ConstantIntOp>(loc, 0, 1);
  return rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
}

void addTailFallback(PatternRewriter &rewriter, Operation &op,
                     LocalMatmulLikeOpInterface mmad, Value counterBuf,
                     Value ccfInVal, Value ccfOutVal, bool isAdd = false) {
  rewriter.setInsertionPointAfter(&op);
  Location loc = op.getLoc();
  auto postCount =
      rewriter.create<memref::LoadOp>(loc, counterBuf, ValueRange{});
  postCount->setAttr(
      hivm::TCoreTypeAttr::name,
      hivm::TCoreTypeAttr::get(rewriter.getContext(),
                               hivm::TCoreType::CUBE_AND_VECTOR));
  Value zeroI32 = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
  Value neverRan = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                  postCount, zeroI32);

  auto fallbackIf = rewriter.create<scf::IfOp>(
      loc, mmad.getOperation()->getResultTypes(), neverRan,
      /*withElseRegion=*/true);

  fallbackIf->setAttr(kFallBackNotExec, rewriter.getUnitAttr());

  // Then block
  {
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(fallbackIf.thenBlock());
    if (auto brcOp = ccfInVal.getDefiningOp<hivm::VBrcOp>()) {
      auto newVbrcOp =
          cast<hivm::VBrcOp>(rewriter.clone(*brcOp.getOperation()));
      rewriter.create<scf::YieldOp>(loc, ValueRange{newVbrcOp->getResult(0)});
    } else {
      rewriter.create<scf::YieldOp>(loc, ValueRange{ccfInVal});
    }
  }

  // Else block
  {
    OpBuilder::InsertionGuard g(rewriter);
    rewriter.setInsertionPointToStart(fallbackIf.elseBlock());
    if (isAdd) {
      auto addOp =
          createVadd(rewriter, loc, ccfOutVal.getType(), ccfInVal, ccfOutVal);
      rewriter.create<scf::YieldOp>(loc, ValueRange{addOp.getResults()[0]});
    } else {
      rewriter.create<scf::YieldOp>(loc, ValueRange{ccfOutVal});
    }
  }

  // replace user of output of CCF
  rewriter.replaceUsesWithIf(ccfOutVal, fallbackIf.getResult(0),
                             [&](OpOperand &operand) {
                               Operation *userOp = operand.getOwner();
                               return !fallbackIf->isAncestor(userOp);
                             });
}

// Check if previous L0C could be reuse
bool couldReuse(Value ccfInVal) {
  // check the user of previous L0C is a bare local matmul. BatchMmadL1Op counts
  // too: it writes L0C exactly like the others, and needsTailFallback /
  // getOrCreateCounterPrevious already treat it that way.
  if (Operation *defOp = ccfInVal.getDefiningOp()) {
    if (isa<hivm::MmadL1Op, hivm::BatchMmadL1Op, hivm::MmadMxL1Op>(defOp))
      return true;

    // check the user of previous L0C is output from mmadL1 in CCF. A CCF that
    // may not have run is still reusable, because the init condition derived
    // from getOrCreateCounterPrevious clears L0C on the paths where it did not.
    if (!isCCFOp(defOp))
      return false;
    return isCCFOpResultInL0C(defOp, ccfInVal);
  }

  return false;
}

struct BrcBiasInfo {
  MatmulBiasMode brcBiasMode = MatmulBiasMode::NoBias;
  Value perChannelValue;
  hivm::VAddOp addOp;
  Value biasBrcSrc;
  Value biasVbrcResult;
};

// Match PostPerChannelAddWithSplitK: ccfOutVal has one use that is VAddOp
// with a perChannel VBrcOp source. Covers:
//   vbrc(x,[0]) + vadd, empty() + vadd, vbrc(0) + vadd
static std::optional<BrcBiasInfo>
matchPostPerChannelAddWithSplitK(Value ccfOutVal, Operation *hookOp) {
  if (!ccfOutVal.hasOneUse())
    return std::nullopt;
  auto addOp = dyn_cast<hivm::VAddOp>(*ccfOutVal.getUsers().begin());
  if (!addOp)
    return std::nullopt;
  for (Value src : addOp.getSrc()) {
    if (auto brcOp = src.getDefiningOp<hivm::VBrcOp>()) {
      if (isSatisfiedBrcForPerChannel(brcOp, hookOp)) {
        BrcBiasInfo result;
        result.perChannelValue = getBiasInputForPerChannelAdd(src);
        result.addOp = addOp;
        result.biasBrcSrc = brcOp.getSrc();
        result.biasVbrcResult = src;
        result.brcBiasMode = MatmulBiasMode::PostPerChannelAddWithSplitK;
        return result;
      }
    }
  }
  return std::nullopt;
}

// Get the Bias mode — rules tried in priority order, first match wins:
//   1. PerChannelAdd:          ccfInVal = Vbrc(x, [0])
//   2. PostPerChannel(vbrc0):  ccfInVal = Vbrc(0) with perChannel vadd
//   3. ZeroInitNoAccumulation: ccfInVal = Vbrc(0) without vadd
//   4. ReuseL0C:               ccfInVal is reusable L0C from previous mmad
//   5. PostPerChannel(empty):  ccfInVal traces to empty() with perChannel vadd
//   6. NoBias:                 ccfInVal traces to empty() without vadd
//   7. ElementwiseAdd:         fallback x[n, m]
BrcBiasInfo getBrcBiasMode(CCFInfo ccfinfo) {
  // refer to getMatmulLikeBiasMode
  Value ccfInVal = ccfinfo.inVal;
  Value ccfOutVal = ccfinfo.outVal;
  if (auto brcOp = ccfInVal.getDefiningOp<hivm::VBrcOp>()) {
    if (isSatisfiedBrcForPerChannel(brcOp)) {
      BrcBiasInfo info;
      info.perChannelValue = getBiasInputForPerChannelAdd(ccfInVal);
      info.brcBiasMode = MatmulBiasMode::PerChannelAdd;
      return info;
    }
    if (isConstZero(brcOp.getSrc())) {
      auto postPerChannel =
          matchPostPerChannelAddWithSplitK(ccfOutVal, ccfinfo.insertPointOp);
      if (postPerChannel)
        return *postPerChannel;
      BrcBiasInfo info;
      info.brcBiasMode = MatmulBiasMode::ZeroInitNoAccumulation;
      return info;
    }
  }

  if (couldReuse(ccfInVal)) {
    BrcBiasInfo info;
    info.brcBiasMode = MatmulBiasMode::ReuseL0C;
    return info;
  }

  auto emptyOps =
      traceDefOps<tensor::EmptyOp>(ccfInVal,
                                   /*isSingleChain=*/false,
                                   /*traceMode=*/TraceResultMode::StrictSame);
  if (!emptyOps.empty()) {
    auto postPerChannel =
        matchPostPerChannelAddWithSplitK(ccfOutVal, ccfinfo.insertPointOp);
    if (postPerChannel)
      return *postPerChannel;
    BrcBiasInfo info;
    info.brcBiasMode = MatmulBiasMode::NoBias;
    return info;
  }

  BrcBiasInfo info;
  info.brcBiasMode = MatmulBiasMode::ElementwiseAdd;
  return info;
}

/// Try to hoist the bias definition chain (vbrc and its defining ops) before
/// the scf.for so that the add-bias can be inlined into the matmul
/// (PostPerChannelAddWithSplitK). Without the hoist, bias loaded after the
/// matmul loop is blocked by the dominance check in
/// isSatisfiedBrcForPerChannel.
///
/// All conditions of matchPostPerChannelAddWithSplitK except the dominance of
/// the bias definition are position-independent, so they are verified up
/// front: if any of them fails, the hoist can never enable the inline and is
/// skipped. The dominance itself is restored by construction, because the
/// hoist moves the whole defining chain of the vbrc source before the
/// scf.for.
static void tryHoistBiasChainForPostPerChannel(PatternRewriter &rewriter,
                                               const CCFInfo &ccfInfo) {
  auto forOp = dyn_cast<scf::ForOp>(ccfInfo.insertPointOp);
  if (!forOp)
    return;

  // Only hoist when the matmul is guaranteed to execute at least once.
  // If mayNotExec is true (non-constant loop bounds or ub<=lb without
  // matmul_at_least_once annotation), bias must remain after the loop so it
  // is added even when the loop body never runs.
  if (ccfInfo.mayNotExec)
    return;

  Value ccfOutVal = ccfInfo.outVal;
  if (!ccfOutVal.hasOneUse())
    return;

  auto addOp = dyn_cast<hivm::VAddOp>(*ccfOutVal.getUsers().begin());
  if (!addOp)
    return;

  // Find a per-channel vbrc source in vadd that is defined after forOp in the
  // same block.
  hivm::VBrcOp brcOp = nullptr;
  for (Value src : addOp.getSrc()) {
    if (auto brc = src.getDefiningOp<hivm::VBrcOp>()) {
      // Reuse the shared per-channel check (without hookOp it reduces to the
      // broadcast_dims check) to stay consistent with
      // matchPostPerChannelAddWithSplitK. The position checks below are hoist
      // specific: the bias must currently sit after forOp so the hoist is
      // needed, and in the same block so it can be moved.
      if (isSatisfiedBrcForPerChannel(brc) &&
          brc->getBlock() == forOp->getBlock() &&
          !brc->isBeforeInBlock(forOp.getOperation())) {
        brcOp = brc;
        break;
      }
    }
  }
  if (!brcOp)
    return;

  // The bias mode selection in getBrcBiasMode (PerChannelAdd / ReuseL0C /
  // ElementwiseAdd vs the matchPostPerChannelAddWithSplitK path) is
  // position-independent. Require the current mode to be one where
  // matchPostPerChannelAddWithSplitK was already tried and failed only on
  // dominance: ZeroInitNoAccumulation (const-zero vbrc init) or NoBias
  // (tensor.empty init). Any other mode cannot become
  // PostPerChannelAddWithSplitK by hoisting.
  MatmulBiasMode curMode = getBrcBiasMode(ccfInfo).brcBiasMode;
  if (curMode != MatmulBiasMode::ZeroInitNoAccumulation &&
      curMode != MatmulBiasMode::NoBias)
    return;

  // Collect all ops in the bias definition chain that need hoisting.
  // Post-order traversal: collect operands before the op itself so that
  // moving them in collection order preserves SSA dominance.
  SmallVector<Operation *, 16> opsToHoist;
  DenseSet<Operation *> visited;
  // Track if there's a nested-block op that needs hoisting but can't be
  // moved as a whole (e.g., linalg.fill inside scf.if). In that case we
  // abort to avoid hoisting an uninitialized bias buffer.
  bool hasUnhoistableNestedOp = false;

  auto collectOps = [&opsToHoist, &visited, &hasUnhoistableNestedOp, &forOp,
                     &brcOp](Operation *op, auto &self) -> void {
    if (!op || visited.count(op))
      return;
    visited.insert(op);

    // Only hoist ops in the same block as forOp. Ops in nested blocks (e.g.,
    // inside scf.if) cannot be moved individually without breaking the
    // region structure.
    if (op->getBlock() != forOp->getBlock()) {
      // If this nested op is after forOp, it's part of the bias init chain
      // but we can't hoist it safely. Mark as unhoistable.
      Operation *topOp = op;
      while (topOp->getParentOp() &&
             topOp->getParentOp() != forOp->getParentOp())
        topOp = topOp->getParentOp();
      if (topOp->getBlock() == forOp->getBlock() &&
          !topOp->isBeforeInBlock(forOp.getOperation()) &&
          topOp != forOp.getOperation()) {
        hasUnhoistableNestedOp = true;
        LDBG("Found unhoistable nested op in bias chain: " << *op);
      }
      for (Value operand : op->getOperands()) {
        if (auto *defOp = operand.getDefiningOp())
          self(defOp, self);
      }
      return;
    }

    // Stop if op is already before forOp (dominance already satisfied).
    if (op->isBeforeInBlock(forOp.getOperation()))
      return;

    // Don't hoist forOp itself.
    if (op == forOp.getOperation())
      return;

    // Collect operands first (post-order).
    for (Value operand : op->getOperands()) {
      if (auto *defOp = operand.getDefiningOp())
        self(defOp, self);
    }

    opsToHoist.push_back(op);

    // If this op produces a memref result, also collect ops that use that
    // memref to initialize the bias buffer (e.g., subview, load, copy, fill).
    // The relation between the bias buffer (alloc) and its writer
    // (hivm.hir.load) is via memory side effects, not SSA, so we must follow
    // users downward to capture the full init chain.
    //
    // To avoid hoisting unrelated users, only collect users that:
    // - are in the same block as forOp (not nested inside forOp/scf.if)
    // - are after forOp (need hoisting)
    // - are at or before brcOp (part of the bias init chain, not a later use)
    for (Value result : op->getResults()) {
      if (!isa<MemRefType>(result.getType()))
        continue;
      for (OpOperand &use : result.getUses()) {
        Operation *user = use.getOwner();
        if (user == op)
          continue;
        // Skip users in nested blocks (e.g., inside forOp or scf.if).
        if (user->getBlock() != forOp->getBlock())
          continue;
        // Skip users already before forOp (dominance already satisfied).
        if (user->isBeforeInBlock(forOp.getOperation()))
          continue;
        // Skip users after brcOp: they are not part of the bias init chain
        // that feeds brcOp. brcOp is the endpoint of the chain we hoist.
        if (brcOp->isBeforeInBlock(user) && user != brcOp.getOperation())
          continue;
        self(user, self);
      }
    }
  };

  collectOps(brcOp, collectOps);

  // Abort if the bias init chain contains ops in nested blocks (e.g., inside
  // scf.if) that cannot be hoisted as a whole. Hoisting only part of the
  // chain would leave the bias buffer uninitialized at the hoisted position.
  if (hasUnhoistableNestedOp) {
    LDBG("Abort hoisting: bias chain has unhoistable nested ops");
    return;
  }

  // Move ops to just before forOp. Always inserting at forOp keeps the
  // relative order: each subsequent op is placed right before forOp, i.e.,
  // after all previously moved ops, which matches the post-order collection.
  Operation *insertBefore = forOp.getOperation();
  for (Operation *op : opsToHoist)
    rewriter.moveOpBefore(op, insertBefore);

  LDBG("Hoisted bias chain before scf.for for PostPerChannelAddWithSplitK");
}

// Add counter and if block in the tail for the case that mmad is probably not
// executed
struct NormalizeCtx {
  LocalMatmulLikeOpInterface op;
  Value ccfInVal;
  Value ccfOutVal;
  Operation *insertPointOp = nullptr;
  BlockArgument blockArg;
  BrcBiasInfo biasInfo;
  bool mayNotExec = false;
  Value counterBuf;
  Value counterPrevious;
  Value newInit;
  LocalMatmulLikeOpInterface tmpNewMmad;
  Value initCondition;
  bool isUsingCounter = false;
};

class BiasModeStrategy {
public:
  virtual ~BiasModeStrategy() = default;
  virtual LogicalResult handle(PatternRewriter &rewriter,
                               NormalizeCtx &ctx) = 0;
};

static void setupCCFInitCondition(PatternRewriter &rewriter,
                                  NormalizeCtx &ctx) {
  ctx.initCondition = updateInitCondition(rewriter, ctx.op, ctx.counterBuf);
  ctx.isUsingCounter = true;
  // An scf.if parent used to be skipped. propagateRemainInL0C now copies
  // remain_in_l0c onto the if only when every branch stays in L0C, so the
  // mmad itself is marked the same way as one nested in scf.for / scf.while.
  addRemainInL0CIndex(ctx.tmpNewMmad, 0);
  addRemainInL0CIndex(ctx.op, 0);
}

class ReuseL0CStrategy : public BiasModeStrategy {
public:
  LogicalResult handle(PatternRewriter &rewriter, NormalizeCtx &ctx) override {
    if (ctx.insertPointOp != ctx.op) {
      ctx.op->setAttr(kNormalizedInL0C, rewriter.getUnitAttr());
      LDBG("ReuseL0C in for-loop or if: no need to decompose matmul");
      setRemainInL0CAttr(rewriter, ctx.ccfInVal);

      if (matchPattern(ctx.counterPrevious, m_Zero())) {
        // counterPrevious is compile-time false → L0C dirty, reuse directly.
        // Skip counter creation (updateInitCondition) since initCondition is
        // statically false; no need to track execution count. The next CCF's
        // counterPrevIn will also trace to a dirty source (matmul/normalized
        // ForOp), so it short-circuits to false regardless of this counter.
        addRemainInL0CIndex(ctx.tmpNewMmad, 0);
        addRemainInL0CIndex(ctx.op, 0);
        ctx.op.setInitCondition(ctx.counterPrevious);
      } else {
        setupCCFInitCondition(rewriter, ctx);
        rewriter.setInsertionPoint(ctx.op);
        ctx.initCondition = rewriter.create<arith::AndIOp>(
            ctx.op->getLoc(), ctx.counterPrevious, ctx.initCondition);
        ctx.op.setInitCondition(ctx.initCondition);
        if (ctx.mayNotExec) {
          ctx.insertPointOp->setAttr(kMayNotExec, rewriter.getUnitAttr());
          ctx.op->setAttr(kDeferredTailFallback, rewriter.getUnitAttr());
        }
      }
      setNormalizedInL0CWithIndex(rewriter, *ctx.insertPointOp, ctx.ccfOutVal);
      return success();
    }
    LDBG("ReuseL0C bare mmad: initCondition = counterPrevious");
    ctx.op->setAttr(kNormalizedInL0C, rewriter.getUnitAttr());
    setRemainInL0CAttr(rewriter, ctx.ccfInVal);
    ctx.op.setInitCondition(ctx.counterPrevious);
    return success();
  }
};

class DecomposeStrategyBase : public BiasModeStrategy {
public:
  virtual ~DecomposeStrategyBase() = default;
  LogicalResult handle(PatternRewriter &rewriter, NormalizeCtx &ctx) override {
    if (ctx.insertPointOp != ctx.op) {
      setupCCFInitCondition(rewriter, ctx);
      LDBG("initCondition using counter");
    } else {
      rewriter.setInsertionPoint(ctx.insertPointOp);
      ctx.initCondition =
          rewriter.create<arith::ConstantIntOp>(ctx.op->getLoc(), 1, 1);
      ctx.mayNotExec = false;
      LDBG("initCondition always true");
    }
    ctx.tmpNewMmad.setInitCondition(ctx.initCondition);

    if (failed(normalizeInitArg(rewriter, ctx)))
      return failure();

    mergeBias(rewriter, ctx);

    ctx.tmpNewMmad.getOperation()->setAttr(kNormalizedInL0C,
                                           rewriter.getUnitAttr());
    setNormalizedInL0CWithIndex(rewriter, *ctx.insertPointOp, ctx.ccfOutVal);
    if (ctx.mayNotExec)
      ctx.insertPointOp->setAttr(kMayNotExec, rewriter.getUnitAttr());

    handleTailFallback(rewriter, ctx);

    finalize(rewriter, ctx);
    return success();
  }

protected:
  virtual LogicalResult normalizeInitArg(PatternRewriter &rewriter,
                                         NormalizeCtx &ctx) {
    if (ctx.insertPointOp != ctx.op && ctx.blockArg) {
      Operation *loopOp = ctx.blockArg.getOwner()->getParentOp();
      if (isLoopCCFOp(loopOp)) {
        auto blockArgIdx =
            ctx.blockArg.getArgNumber() - getLoopCCFInductionVarOffset(loopOp);
        getLoopCCFInitsMutable(loopOp)[blockArgIdx].assign(ctx.newInit);
      } else {
        return rewriter.notifyMatchFailure(
            ctx.op, "expected the outermost init arg to be a block argument "
                    "of a for or while op");
      }
    } else {
      ctx.tmpNewMmad.setMatmulC(ctx.newInit);
    }
    return success();
  }

  virtual void mergeBias(PatternRewriter &rewriter, NormalizeCtx &ctx) {}

  virtual void handleTailFallback(PatternRewriter &rewriter,
                                  NormalizeCtx &ctx) = 0;

  static void finalize(PatternRewriter &rewriter, NormalizeCtx &ctx) {
    Operation *lastOperandDef = ctx.initCondition.getDefiningOp();
    for (auto operand : ctx.tmpNewMmad->getOperands()) {
      auto defOp = operand.getDefiningOp();
      if (!defOp)
        continue;
      if (defOp->getBlock() != lastOperandDef->getBlock())
        continue;
      if (lastOperandDef->isBeforeInBlock(defOp))
        lastOperandDef = defOp;
    }
    rewriter.setInsertionPointAfter(lastOperandDef);
    auto newMmad = cloneLocalMatmulLikeOp(rewriter, ctx.tmpNewMmad);
    rewriter.eraseOp(ctx.tmpNewMmad);
    rewriter.replaceOp(ctx.op, newMmad);
  }
};

class NoBiasStrategy : public DecomposeStrategyBase {
  LogicalResult normalizeInitArg(PatternRewriter &, NormalizeCtx &) override {
    return success();
  }
  void handleTailFallback(PatternRewriter &rewriter,
                          NormalizeCtx &ctx) override {
    if (ctx.mayNotExec && !isa<scf::IfOp>(ctx.insertPointOp))
      ctx.tmpNewMmad.getOperation()->setAttr(kDeferredTailFallback,
                                             rewriter.getUnitAttr());
  }
};

class ZeroInitStrategy : public DecomposeStrategyBase {
  void handleTailFallback(PatternRewriter &rewriter,
                          NormalizeCtx &ctx) override {
    if (!ctx.isUsingCounter) {
      LDBG("decompose matmul with zero init no accumulation");
      return;
    }
    // if-only ZeroInit: the else block already yields the zero bias
    // (vbrc(0)), which is exactly the fallback value AddIfPattern would
    // create. No deferred tail fallback IfOp needed.
    if (ctx.mayNotExec && !isa<scf::IfOp>(ctx.insertPointOp))
      ctx.tmpNewMmad.getOperation()->setAttr(kDeferredTailFallback,
                                             rewriter.getUnitAttr());
  }
};

class ElementwiseAddStrategy : public DecomposeStrategyBase {
  void handleTailFallback(PatternRewriter &rewriter,
                          NormalizeCtx &ctx) override {
    if (ctx.mayNotExec) {
      addTailFallback(rewriter, *ctx.insertPointOp, ctx.tmpNewMmad,
                      ctx.counterBuf, ctx.ccfInVal, ctx.ccfOutVal,
                      /*isAdd=*/true);
    } else {
      rewriter.setInsertionPointAfter(ctx.insertPointOp);
      Location loc = ctx.insertPointOp->getLoc();
      auto addOp = createVadd(rewriter, loc,
                              ctx.insertPointOp->getResults()[0].getType(),
                              ctx.insertPointOp->getResults()[0], ctx.ccfInVal);
      mlir::DominanceInfo domInfo(ctx.op->getParentOp());
      for (auto &use : llvm::make_early_inc_range(ctx.ccfOutVal.getUses())) {
        Operation *userOp = use.getOwner();
        if (!domInfo.properlyDominates(addOp, userOp))
          continue;
        if (userOp == addOp)
          continue;
        rewriter.modifyOpInPlace(userOp,
                                 [&]() { use.set(addOp.getResult()[0]); });
      }
    }
    LDBG("Default: decompose matmul with elemwise add");
  }
};

class PerChannelAddStrategy : public DecomposeStrategyBase {
  void mergeBias(PatternRewriter &rewriter, NormalizeCtx &ctx) override {
    ctx.tmpNewMmad.setPerChannelBias(ctx.biasInfo.perChannelValue);
    if (ctx.biasInfo.addOp) {
      rewriter.replaceAllUsesWith(ctx.biasInfo.addOp->getResults()[0],
                                  ctx.insertPointOp->getResults()[0]);
    }
    ctx.tmpNewMmad->setAttr(kNormalizedInitOrBias, rewriter.getUnitAttr());
  }
  void handleTailFallback(PatternRewriter &rewriter,
                          NormalizeCtx &ctx) override {
    if (ctx.mayNotExec && !isa<scf::IfOp>(ctx.insertPointOp))
      addTailFallback(rewriter, *ctx.insertPointOp, ctx.tmpNewMmad,
                      ctx.counterBuf, ctx.ccfInVal, ctx.ccfOutVal);
    LDBG("decompose matmul with other cases");
  }
};

class PostPerChannelAddStrategy : public DecomposeStrategyBase {
  void mergeBias(PatternRewriter &rewriter, NormalizeCtx &ctx) override {
    ctx.tmpNewMmad.setPerChannelBias(ctx.biasInfo.perChannelValue);
    if (ctx.biasInfo.addOp) {
      rewriter.replaceAllUsesWith(ctx.biasInfo.addOp->getResults()[0],
                                  ctx.ccfOutVal);
    }
    ctx.tmpNewMmad->setAttr(kNormalizedInitOrBias, rewriter.getUnitAttr());
  }
  void handleTailFallback(PatternRewriter &rewriter,
                          NormalizeCtx &ctx) override {
    if (!ctx.mayNotExec)
      return;
    // Insert fallback IfOp after the original vbrc (not after the CCF) so
    // that the vbrc and its src def-chain (vcast/expand_shape) dominate the
    // fallback then-block where the vbrc is cloned.
    addTailFallback(rewriter, *ctx.biasInfo.biasVbrcResult.getDefiningOp(),
                    ctx.tmpNewMmad, ctx.counterBuf, ctx.biasInfo.biasVbrcResult,
                    ctx.ccfOutVal);
    LDBG("decompose matmul with post per channel add");
  }
};

struct NormalizeMmadCCFPattern
    : public OpInterfaceRewritePattern<LocalMatmulLikeOpInterface> {
  using OpInterfaceRewritePattern<
      LocalMatmulLikeOpInterface>::OpInterfaceRewritePattern;

  LogicalResult matchAndRewrite(LocalMatmulLikeOpInterface op,
                                PatternRewriter &rewriter) const override {
    Operation *mmadOp = op.getOperation();
    // Accumulator normalization follows and replaces an SSA tensor result.
    if (mmadOp->getNumResults() == 0)
      return rewriter.notifyMatchFailure(mmadOp, "no tensor result");

    auto scopeOp = mmadOp->getParentOfType<scope::ScopeOp>();
    if (scopeOp && !scopeOp->hasAttr(hivm::MatmulLimitedInCubeAttr::name)) {
      LDBG("Affinity pattern already applied");
      return rewriter.notifyMatchFailure(mmadOp,
                                         "Affinity pattern already applied");
    }

    if (mmadOp->hasAttr(kNormalizedInL0C)) {
      LDBG("Pattern already applied");
      return rewriter.notifyMatchFailure(mmadOp, "Pattern already applied");
    }

    if (isa<BatchMmadL1Op>(mmadOp) && !isRegBasedFor(mmadOp))
      return rewriter.notifyMatchFailure(mmadOp, "skip membase BatchMmadL1Op");

    if (!matchPattern(op.getMatmulInitCondition(), m_Zero())) {
      LDBG("Init condition is not zero");
      return rewriter.notifyMatchFailure(mmadOp, "Init condition is not zero");
    }
    // Check if in CCF
    if (!mmadOp->getParentOfType<scf::ForOp>() &&
        !mmadOp->getParentOfType<scf::IfOp>()) {
      LDBG("Not in CCF");
    } else {
      LDBG("In CCF");
    }

    // get Mmad Pattern: isSingleUseChain blockOp
    auto ccfInfo = getResFromSingleUseChain(op);
    // If upper user enssure matmul limited in cube, we need to set mayNotExec
    // to false to avoid adding if condition.
    if (auto parantop = mmadOp->getParentOp()) {
      if (parantop->hasAttr(hivm::MatmulLimitedInCubeAttr::name)) {
        ccfInfo.mayNotExec = false;
      }
    }

    // Erase the annotation.mark {matmul_at_least_once} after consuming it.
    if (auto markOp = utils::getAnnotateOpWithAttr(ccfInfo.outVal,
                                                   "matmul_at_least_once"))
      rewriter.eraseOp(*markOp);

    // Try to hoist bias definition chain before the CCF (scf.for) when it's
    // a PostPerChannelAddWithSplitK candidate blocked by dominance.
    tryHoistBiasChainForPostPerChannel(rewriter, ccfInfo);

    // get bias Info
    BrcBiasInfo biasInfo = getBrcBiasMode(ccfInfo);
    LDBG("BiasMode:" << biasInfo.brcBiasMode);
    LDBG("skipOptimize:" << ccfInfo.isFailure);
    LDBG("mayNotExec:" << ccfInfo.mayNotExec);

    // create counter buffer
    NormalizeCtx ctx;
    ctx.op = op;
    ctx.ccfInVal = ccfInfo.inVal;
    ctx.ccfOutVal = ccfInfo.outVal;
    ctx.insertPointOp = ccfInfo.insertPointOp;
    ctx.blockArg = ccfInfo.blockArg;
    ctx.biasInfo = biasInfo;
    ctx.mayNotExec = ccfInfo.mayNotExec;

    if (ccfInfo.insertPointOp != mmadOp) {
      ctx.counterBuf = initCounter(rewriter, *ctx.insertPointOp);
      if (isCCFOp(ctx.insertPointOp)) {
        ctx.counterBuf.getDefiningOp()->setAttr(
            kNormalizeMatmulCounterAttr,
            rewriter.getI32IntegerAttr(
                getResultIndex(*ctx.insertPointOp, ctx.ccfOutVal)));
      }
    }
    ctx.counterPrevious =
        getOrCreateCounterPrevious(rewriter, ctx.ccfInVal, op->getLoc());

    // create new mmad op
    ctx.newInit = mlir::utils::createEmptyOp(
        rewriter, ctx.insertPointOp->getLoc(), ctx.ccfInVal);
    rewriter.setInsertionPointAfter(op);
    ctx.tmpNewMmad = cloneLocalMatmulLikeOp(rewriter, op);

    static ReuseL0CStrategy sReuseL0C;
    static NoBiasStrategy sNoBias;
    static ZeroInitStrategy sZeroInit;
    static ElementwiseAddStrategy sElemAdd;
    static PerChannelAddStrategy sPerChannel;
    static PostPerChannelAddStrategy sPostPerChannel;

    BiasModeStrategy *strategy = nullptr;
    switch (biasInfo.brcBiasMode) {
    case MatmulBiasMode::ReuseL0C:
      strategy = &sReuseL0C;
      break;
    case MatmulBiasMode::NoBias:
      strategy = &sNoBias;
      break;
    case MatmulBiasMode::ZeroInitNoAccumulation:
      strategy = &sZeroInit;
      break;
    case MatmulBiasMode::ElementwiseAdd:
      strategy = &sElemAdd;
      break;
    case MatmulBiasMode::PerChannelAdd:
      strategy = &sPerChannel;
      break;
    case MatmulBiasMode::PostPerChannelAddWithSplitK:
      strategy = &sPostPerChannel;
      break;
    default:
      return rewriter.notifyMatchFailure(op, "unknown bias mode");
    }
    return strategy->handle(rewriter, ctx);
  }
};

// Emits the tail fallback that NormalizeMmadCCFPattern deferred: when a CCF may
// not execute, its L0C result has to be zeroed before anyone reads it. Running
// as a separate pattern means the CCF's consumer is already visible, so the
// guard can be skipped whenever the consumer clears L0C by itself.
struct ReuseL0CAddIfPattern
    : public OpInterfaceRewritePattern<LocalMatmulLikeOpInterface> {
  using OpInterfaceRewritePattern<
      LocalMatmulLikeOpInterface>::OpInterfaceRewritePattern;

  LogicalResult matchAndRewrite(LocalMatmulLikeOpInterface op,
                                PatternRewriter &rewriter) const override {
    Operation *mmadOp = op.getOperation();
    if (mmadOp->getNumResults() == 0)
      return rewriter.notifyMatchFailure(mmadOp, "no tensor result");

    if (!mmadOp->hasAttr(kDeferredTailFallback))
      return failure();

    auto ccfInfo = getResFromSingleUseChain(op);
    Value ccfInVal = ccfInfo.inVal;
    Value ccfOutVal = ccfInfo.outVal;
    Operation *insertPointOp = ccfInfo.insertPointOp;
    Location loc = op.getLoc();

    // Drop the marker up front. Everything below only decides whether a guard
    // is needed, and no path may report failure once ops have been created.
    rewriter.modifyOpInPlace(
        mmadOp, [&]() { mmadOp->removeAttr(kDeferredTailFallback); });

    if (!needsTailFallback(ccfOutVal))
      return success();
    if (!isCCFOp(insertPointOp))
      return success();
    Value counterBuf = findCounterBufFor(
        insertPointOp, getResultIndex(*insertPointOp, ccfOutVal));
    if (!counterBuf)
      return success();

    // L0C provably holds real data, so there is nothing to clear.
    Value counterPrevious = getOrCreateCounterPrevious(rewriter, ccfInVal, loc);
    if (matchPattern(counterPrevious, m_Zero()))
      return success();

    rewriter.setInsertionPointAfter(insertPointOp);
    Value postCount =
        rewriter.create<memref::LoadOp>(loc, counterBuf, ValueRange{});
    postCount.getDefiningOp()->setAttr(
        hivm::TCoreTypeAttr::name,
        hivm::TCoreTypeAttr::get(rewriter.getContext(),
                                 hivm::TCoreType::CUBE_AND_VECTOR));
    Value zeroI32 = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
    Value neverRan = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::eq, postCount, zeroI32);
    Value ifCond = neverRan;
    if (!matchPattern(counterPrevious, m_One()))
      ifCond = rewriter.create<arith::AndIOp>(loc, counterPrevious, neverRan);

    auto fallbackIf = rewriter.create<scf::IfOp>(
        loc, TypeRange{ccfOutVal.getType()}, ifCond, /*withElseRegion=*/true);
    fallbackIf->setAttr(kFallBackNotExec, rewriter.getUnitAttr());

    // Then block: the CCF never ran, so materialize an explicit zero.
    {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(fallbackIf.thenBlock());
      auto shapedType = cast<ShapedType>(ccfOutVal.getType());
      Type elementType = shapedType.getElementType();
      Value zeroVal = rewriter.create<arith::ConstantOp>(
          loc, cast<TypedAttr>(rewriter.getZeroAttr(elementType)));
      Value emptyTensor = rewriter.create<tensor::EmptyOp>(
          loc, shapedType.getShape(), elementType);
      auto vbrcZero = rewriter.create<hivm::VBrcOp>(
          loc, TypeRange{ccfOutVal.getType()}, zeroVal, emptyTensor,
          rewriter.getDenseI64ArrayAttr(ArrayRef<int64_t>{}));
      rewriter.create<scf::YieldOp>(loc, ValueRange{vbrcZero.getResult()[0]});
    }

    // Else block: the accumulated result is valid.
    {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(fallbackIf.elseBlock());
      rewriter.create<scf::YieldOp>(loc, ValueRange{ccfOutVal});
    }

    rewriter.replaceUsesWithIf(ccfOutVal, fallbackIf.getResult(0),
                               [&](OpOperand &operand) {
                                 Operation *userOp = operand.getOwner();
                                 return !fallbackIf->isAncestor(userOp);
                               });
    return success();
  }
};

struct DecomposeMatmulWithBiasPattern
    : public OpInterfaceRewritePattern<LocalMatmulLikeOpInterface> {
  using OpInterfaceRewritePattern<
      LocalMatmulLikeOpInterface>::OpInterfaceRewritePattern;

  LogicalResult matchAndRewrite(LocalMatmulLikeOpInterface op,
                                PatternRewriter &rewriter) const override {
    Operation *mmadOp = op.getOperation();
    // Bias detection and decomposition follow tensor def-use chains, including
    // the matmul result yielded by a loop. A memref accumulator has no such SSA
    // result, and its buffer contents must not be replaced with tensor bias
    // ops.
    if (mmadOp->getNumResults() == 0)
      return rewriter.notifyMatchFailure(mmadOp, "no tensor result");

    if (mmadOp->hasAttr(kNormalizedInitOrBias) ||
        mmadOp->hasAttr(kNormalizedInL0C)) {
      LDBG("Pattern already applied");
      return rewriter.notifyMatchFailure(mmadOp, "Pattern already applied");
    }

    // PostPerChannel / MMInit folding leaves a per-channel bias operand; do not
    // further decompose as elementwise add on the loop-carried C.
    if (!isa<MmadMxL1Op>(mmadOp)) {
      if (auto mmad = dyn_cast<MmadL1Op>(mmadOp)) {
        if (mmad.getPerChannelBias()) {
          return rewriter.notifyMatchFailure(mmadOp,
                                             "already has per-channel bias");
        }
      } else if (auto batchMmad = dyn_cast<BatchMmadL1Op>(mmadOp)) {
        if (batchMmad.getPerChannelBias()) {
          return rewriter.notifyMatchFailure(mmadOp,
                                             "already has per-channel bias");
        }
      }
    }

    MatmulBiasMode biasMode = op.getMatmulBiasMode();
    if (biasMode == MatmulBiasMode::NoBias) {
      LDBG("no bias");
      return rewriter.notifyMatchFailure(mmadOp, "no bias");
    }
    if (op.shouldDecomposeBiasByElementAdd() && op.isInitConstant(true)) {
      LDBG("no need to decompose matmul with elemwise add since init is true");
      return failure();
    }
    if (op.shouldDecomposeBiasByElementAdd() && op.isInitConstant(false)) {
      if (auto brcOp = op.getMatmulC().getDefiningOp<hivm::VBrcOp>()) {
        if (isConstZero(brcOp.getSrc())) {
          LDBG("decompose matmul with zero-init C");
          return decomposeMatmulWithZeroInitC(rewriter, op);
        }
      }
      LDBG("decompose matmul with elemwise add");
      return decomposeMatmulWithElementwiseAdd(rewriter, op);
    }
    // Only reached when NormalizeMmadCCFPattern declined the op: it runs first
    // and keeps the accumulation in L0C, which is strictly better than hoisting
    // a zero fill out of the loop.
    if (op.shouldDecomposeBiasByCrossLoopElementAdd()) {
      LDBG("decompose matmul with crossloop elemwise add");
      return decomposeMatmulWithCrossLoopElementwiseAdd(rewriter, op);
    }
    if (biasMode == MatmulBiasMode::PerChannelAdd) {
      LDBG("decompose matmul with per channel add");
      return decomposeMatmulWithPerChannelAdd(rewriter, op);
    }
    // PerChannelAddWithSplitK is the mem-based spelling of the same rewrite the
    // reg-based path calls PostPerChannelAddWithSplitK.
    if (biasMode == MatmulBiasMode::PerChannelAddWithSplitK ||
        biasMode == MatmulBiasMode::PostPerChannelAddWithSplitK) {
      LDBG("decompose matmul with post per channel add with split k add");
      return decomposeMatmulWithPostPerChannelAddWithSplitKAdd(rewriter, op);
    }
    if (biasMode == MatmulBiasMode::MMInitPerChannelAddWithSplitK) {
      LDBG("decompose matmul with mm init per channel add with split k add");
      return decomposeMatmulWithMMInitPerChannelAddWithSplitK(rewriter, op);
    }

    Value mmadResult = mmadOp->getResult(0);
    if (scope::utils::isInCubeScope(mmadOp) && hasDebugUse(mmadResult)) {
      return failure();
    }

    if (op.shouldDecomposeBiasByElementAdd() &&
        !op.isInitConstant(std::nullopt)) {
      LDBG("decompose matmul with elemwise add and non-const init");
      return decomposeMatmulWithConditionalElementwiseAdd(rewriter, op);
    }

    return failure();
  }
};

/// The a_transpose/b_transpose flags transpose the two innermost axes of the
/// operand while loading it, so only a vtranspose with that exact permutation
/// can be folded away. hivm.hir.vtranspose merely requires *some* two axes to
/// be swapped, so permutations such as [2, 1, 0] on a rank-3 operand are legal
/// but not representable by the flag.
bool isInnermostAxisSwap(ArrayRef<int64_t> permutation) {
  const int64_t rank = static_cast<int64_t>(permutation.size());
  if (rank < 2)
    return false;
  for (int64_t dim = 0; dim < rank - 2; ++dim) {
    if (permutation[dim] != dim)
      return false;
  }
  return permutation[rank - 2] == rank - 1 && permutation[rank - 1] == rank - 2;
}

/// True if `src` has the shape `operand` would have before its two innermost
/// axes were swapped. Folding walks through view-like ops to reach the
/// vtranspose but then feeds its source straight to the mmad, so this rejects
/// the cases where an intervening view was silently dropped.
bool isSwappedInnermostShape(Value src, Value operand) {
  auto srcType = dyn_cast<ShapedType>(src.getType());
  auto operandType = dyn_cast<ShapedType>(operand.getType());
  if (!srcType || !operandType || !srcType.hasRank() || !operandType.hasRank())
    return false;
  const int64_t rank = operandType.getRank();
  if (srcType.getRank() != rank || rank < 2)
    return false;
  SmallVector<int64_t> expected(operandType.getShape());
  std::swap(expected[rank - 2], expected[rank - 1]);
  return succeeded(verifyCompatibleShape(srcType.getShape(), expected));
}

/// Look through ViewLike ops for a foldable VTransposeOp; stops at
/// ConvertLayoutOp, which is handled by FoldFractalVtransposePattern.
hivm::VTransposeOp lookThroughViewLikes(Value v) {
  Value cur = v;
  while (true) {
    if (auto vtrans = cur.getDefiningOp<hivm::VTransposeOp>())
      return isInnermostAxisSwap(vtrans.getPermutation())
                 ? vtrans
                 : hivm::VTransposeOp();
    if (cur.getDefiningOp<ConvertLayoutOp>())
      return hivm::VTransposeOp();
    auto viewOp = cur.getDefiningOp<ViewLikeOpInterface>();
    if (!viewOp)
      return hivm::VTransposeOp();
    cur = viewOp->getOperand(0);
  }
}

/// `dot_pad_only_k` is a hint consumed only by this pass: it decides whether
/// the L1 padding can be dropped and where the real M/N come from. Once the
/// patterns have read it, drop the marks. A leftover mark keeps the value it
/// annotates alive -- annotation.mark writes the marked value -- which is what
/// used to leave the already-folded vtranspose behind.
void removeDotPadOnlyKMarks(RewriterBase &rewriter, func::FuncOp funcOp) {
  SmallVector<annotation::MarkOp> marks;
  funcOp.walk([&](annotation::MarkOp markOp) {
    if (markOp.isAnnotatedBy(kDotPadOnlyK))
      marks.push_back(markOp);
  });
  for (annotation::MarkOp markOp : marks) {
    LDBG("dropping consumed dot_pad_only_k mark");
    rewriter.eraseOp(markOp);
  }
}

/// The `dot_pad_only_k` hint describes an mmad operand, so when the vtranspose
/// feeding that operand is folded into a_transpose/b_transpose the mark has to
/// follow the transpose source: the patterns that consume the hint (pad
/// optimization and real-M/N extraction) look it up on the mmad operand, which
/// after the fold is the transpose source, not its result.
void repointDotPadOnlyKMarks(PatternRewriter &rewriter, Value foldedValue,
                             Value newOperand) {
  SmallVector<annotation::MarkOp> marks;
  for (Operation *user : foldedValue.getUsers()) {
    auto markOp = dyn_cast<annotation::MarkOp>(user);
    if (markOp && markOp.isAnnotatedBy(kDotPadOnlyK))
      marks.push_back(markOp);
  }
  for (annotation::MarkOp markOp : marks) {
    LDBG("repointing dot_pad_only_k mark to the new mmad operand");
    rewriter.modifyOpInPlace(
        markOp, [&]() { markOp->replaceUsesOfWith(foldedValue, newOperand); });
  }
}

/// Absorb a vtranspose feeding A or B into the matching transpose flag, so the
/// transpose happens while loading the operand instead of as a separate op.
struct FoldVtransposePattern
    : public OpInterfaceRewritePattern<LocalMatmulLikeOpInterface> {
public:
  using OpInterfaceRewritePattern<
      LocalMatmulLikeOpInterface>::OpInterfaceRewritePattern;

  LogicalResult matchAndRewriteInterface(LocalMatmulLikeOpInterface op,
                                         PatternRewriter &rewriter) const {
    auto aVtrans = lookThroughViewLikes(op.getMatmulA());
    auto bVtrans = lookThroughViewLikes(op.getMatmulB());
    if (aVtrans && !isSwappedInnermostShape(aVtrans.getSrc(), op.getMatmulA()))
      aVtrans = hivm::VTransposeOp();
    if (bVtrans && !isSwappedInnermostShape(bVtrans.getSrc(), op.getMatmulB()))
      bVtrans = hivm::VTransposeOp();
    if (!aVtrans && !bVtrans)
      return rewriter.notifyMatchFailure(op, "no foldable vtranspose found");

    auto newOp = rewriter.clone(*op.getOperation());
    auto newMmad = cast<LocalMatmulLikeOpInterface>(newOp);
    bool setVtransposeFolded = false;

    auto foldSide = [&](hivm::VTransposeOp vtrans, bool isA) {
      Value src = vtrans.getSrc();
      if (auto convert = src.getDefiningOp<ConvertLayoutOp>())
        if (convert.getSrcLayout().getDataLayout() ==
                hivm::DataLayout::Fractal &&
            convert.getDstLayout().isNDLayout())
          setVtransposeFolded = true;
      if (isA) {
        newMmad.setMatmulA(src);
        newMmad.setMatmulATranspose(rewriter.getUnitAttr());
      } else {
        newMmad.setMatmulB(src);
        newMmad.setMatmulBTranspose(rewriter.getUnitAttr());
      }
      repointDotPadOnlyKMarks(rewriter, vtrans->getResult(0), src);
    };

    if (aVtrans)
      foldSide(aVtrans, /*isA=*/true);
    if (bVtrans)
      foldSide(bVtrans, /*isA=*/false);
    if (setVtransposeFolded)
      newMmad->setAttr(kFractalVtransposeFolded, rewriter.getUnitAttr());

    rewriter.replaceOp(op, newOp);
    return success();
  }

  LogicalResult matchAndRewrite(LocalMatmulLikeOpInterface op,
                                PatternRewriter &rewriter) const override {
    return matchAndRewriteInterface(op, rewriter);
  }
};

/// Return a ConvertLayoutOp with swapped innermost output_shape dims.
Value createSwappedConvertLayout(PatternRewriter &rewriter,
                                 ConvertLayoutOp oldConvert, Value newSource) {
  auto mixedShape = oldConvert.getMixedOutputShape();
  std::swap(mixedShape[mixedShape.size() - 2],
            mixedShape[mixedShape.size() - 1]);

  auto oldResultType = cast<RankedTensorType>(oldConvert.getResult().getType());
  SmallVector<int64_t> newShape(oldResultType.getShape());
  std::swap(newShape[newShape.size() - 2], newShape[newShape.size() - 1]);
  auto newResultType =
      RankedTensorType::get(newShape, oldResultType.getElementType());

  rewriter.setInsertionPoint(oldConvert);
  return rewriter
      .create<ConvertLayoutOp>(oldConvert.getLoc(), newResultType, newSource,
                               oldConvert.getSrcLayout(),
                               oldConvert.getDstLayout(), mixedShape)
      .getResult();
}

/// Absorb a vtranspose sitting behind a Fractal->ND convert_layout by swapping
/// the innermost dims of the convert's output shape instead.
std::optional<Value> absorbFractalVtranspose(PatternRewriter &rewriter,
                                             ConvertLayoutOp oldConvert) {
  if (oldConvert.getSrcLayout().getDataLayout() != hivm::DataLayout::Fractal ||
      !oldConvert.getDstLayout().isNDLayout())
    return std::nullopt;
  if (!isa<RankedTensorType>(oldConvert.getResult().getType()))
    return std::nullopt;

  auto vtrans = oldConvert.getSource().getDefiningOp<hivm::VTransposeOp>();
  if (!vtrans || !isInnermostAxisSwap(vtrans.getPermutation()))
    return std::nullopt;
  // A second transpose behind this one cancels it out; the single flag cannot
  // express that, so leave such chains to the canonicalizer.
  if (vtrans.getSrc().getDefiningOp<hivm::VTransposeOp>())
    return std::nullopt;

  return createSwappedConvertLayout(rewriter, oldConvert, vtrans.getSrc());
}

/// Absorb vtranspose ops behind a Fractal->ND convert_layout into the mmad
/// transpose flags, and set kFractalVtransposeFolded so extractRealMKN treats
/// those flags as real 2D transposes.
struct FoldFractalVtransposePattern
    : public OpInterfaceRewritePattern<LocalMatmulLikeOpInterface> {
public:
  using OpInterfaceRewritePattern<
      LocalMatmulLikeOpInterface>::OpInterfaceRewritePattern;

  LogicalResult matchAndRewriteInterface(LocalMatmulLikeOpInterface op,
                                         PatternRewriter &rewriter) const {
    std::optional<Value> newA, newB;
    if (auto convert = op.getMatmulA().getDefiningOp<ConvertLayoutOp>())
      newA = absorbFractalVtranspose(rewriter, convert);
    if (auto convert = op.getMatmulB().getDefiningOp<ConvertLayoutOp>())
      newB = absorbFractalVtranspose(rewriter, convert);
    if (!newA && !newB)
      return rewriter.notifyMatchFailure(
          op, "no Fractal->ND convert_layout with vtranspose on A or B");

    rewriter.modifyOpInPlace(op, [&]() {
      if (newA) {
        op.setMatmulA(*newA);
        if (!op.isMatmulATransposed())
          op.setMatmulATranspose(rewriter.getUnitAttr());
      }
      if (newB) {
        op.setMatmulB(*newB);
        if (!op.isMatmulBTransposed())
          op.setMatmulBTranspose(rewriter.getUnitAttr());
      }
      op->setAttr(kFractalVtransposeFolded, rewriter.getUnitAttr());
    });

    return success();
  }

  LogicalResult matchAndRewrite(LocalMatmulLikeOpInterface op,
                                PatternRewriter &rewriter) const override {
    return matchAndRewriteInterface(op, rewriter);
  }
};

void populateFoldVtransposePattern(RewritePatternSet &patterns) {
  patterns.add<FoldVtransposePattern, FoldFractalVtransposePattern>(
      patterns.getContext());
}

void populateSetRealMKNPattern(RewritePatternSet &patterns) {
  patterns.add<SetRealMKNPattern>(patterns.getContext());
}

void populateNormalizeMatmulPattern(RewritePatternSet &patterns) {
  // NormalizeMmadCCFPattern gets the higher benefit on purpose: where both
  // match, keeping the accumulation in L0C beats decomposing the bias into a
  // separate vector add.
  patterns.add<NormalizeMmadCCFPattern>(patterns.getContext(), /*benefit=*/2);
  patterns.add<DecomposeMatmulWithBiasPattern>(patterns.getContext(),
                                               /*benefit=*/1);
}

void populateAddIfPattern(RewritePatternSet &patterns) {
  patterns.add<ReuseL0CAddIfPattern>(patterns.getContext());
}

static bool isCubeMatmulOp(Operation *op) {
  return isa<hivm::MmadL1Op, hivm::BatchMmadL1Op, hivm::MmadMxL1Op>(op);
}

static bool isRemainCubeOp(Operation *op) {
  return isCubeMatmulOp(op) && op->hasAttr(hivm::RemainInL0CAttr::name);
}

// Yields that forward `resultIdx` out of `op`. scf.while's before region is
// skipped: its terminator is scf.condition, not scf.yield.
static SmallVector<OpOperand *> getForwardingYields(Operation *op,
                                                    unsigned resultIdx) {
  SmallVector<OpOperand *> yields;
  for (Region &region : op->getRegions()) {
    for (auto &block : region.getBlocks()) {
      auto yieldOp = dyn_cast<scf::YieldOp>(block.getTerminator());
      if (!yieldOp || resultIdx >= yieldOp.getNumOperands())
        continue;
      yields.push_back(&yieldOp->getOpOperand(resultIdx));
    }
  }
  return yields;
}

static bool allProducerRemainInL0c(OpResult result, DenseSet<Value> &onPath);

static bool loopResultListedInL0C(Operation *op, unsigned resultIdx) {
  auto listed = [resultIdx](ArrayAttr attr) {
    if (!attr)
      return false;
    return llvm::any_of(attr, [resultIdx](Attribute element) {
      auto index = dyn_cast<IntegerAttr>(element);
      return index && index.getInt() == static_cast<int64_t>(resultIdx);
    });
  };
  if (op->hasAttrOfType<UnitAttr>(kNormalizedInL0C) ||
      op->hasAttrOfType<UnitAttr>(hivm::RemainInL0CAttr::name))
    return true;
  return listed(op->getAttrOfType<ArrayAttr>(kNormalizedInL0C)) ||
         listed(op->getAttrOfType<ArrayAttr>(hivm::RemainInL0CAttr::name));
}

// A block argument is an L0C accumulator when its loop result is already
// marked, is the result currently being proved, or is fed by one. Function
// arguments and other non-carried values are not.
static bool isCarriedL0CBlockArg(BlockArgument arg, DenseSet<Value> &onPath) {
  Operation *parent = arg.getOwner()->getParentOp();
  unsigned resultIdx = 0;
  Value init;
  if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
    if (arg.getArgNumber() == 0)
      return false;
    resultIdx = arg.getArgNumber() - 1;
    if (resultIdx >= forOp.getNumResults())
      return false;
    init = forOp.getInitArgs()[resultIdx];
  } else if (auto whileOp = dyn_cast<scf::WhileOp>(parent)) {
    if (arg.getOwner() != whileOp.getAfterBody())
      return false;
    resultIdx = arg.getArgNumber();
    if (resultIdx >= whileOp.getNumResults())
      return false;
    init = whileOp.getInits()[resultIdx];
  } else {
    return false;
  }
  if (loopResultListedInL0C(parent, resultIdx) ||
      onPath.contains(parent->getResult(resultIdx)))
    return true;
  if (auto initArg = dyn_cast<BlockArgument>(init))
    return isCarriedL0CBlockArg(initArg, onPath);
  auto initResult = dyn_cast<OpResult>(init);
  if (!initResult)
    return false;
  return allProducerRemainInL0c(initResult, onPath);
}

// True when every path producing `result` stays in L0C.
static bool allProducerRemainInL0c(OpResult result, DenseSet<Value> &onPath) {
  Operation *def = result.getDefiningOp();
  if (!def)
    return false;

  if (isRemainCubeOp(def))
    return true;
  if (!isa<RegionBranchOpInterface>(def))
    return false;
  if (!onPath.insert(result).second)
    return true;

  unsigned idx = result.getResultNumber();
  SmallVector<OpOperand *> yields = getForwardingYields(def, idx);
  if (yields.empty())
    return false;

  for (OpOperand *site : yields) {
    Value yielded = site->get();
    if (auto blockArg = dyn_cast<BlockArgument>(yielded)) {
      if (!isCarriedL0CBlockArg(blockArg, onPath))
        return false;
      continue;
    }
    if (!allProducerRemainInL0c(cast<OpResult>(yielded), onPath))
      return false;
  }
  return true;
}

static void searchNormalizedInL0C(OpResult result) {
  DenseSet<Value> onPath;
  // The return value is true when any branch is not a remain cube. The op and
  // its yields are marked only when every forwarding yield returns false.
  if (!allProducerRemainInL0c(result, onPath))
    return;
  for (auto value : onPath)
    addRemainInL0CIndex(value.getDefiningOp(),
                        cast<OpResult>(value).getResultNumber());
}

// Start at every `normalized_in_L0C` result and search backward through
// scf.yield. `hasNonRemainSource` returns true when any branch is not a cube
// op with `remain_in_l0c`; an scf.if is marked only when every branch returns
// false.
void propagateRemainInL0C(func::FuncOp funcOp) {
  SmallVector<Operation *> normalizedOps;
  funcOp.walk([&](Operation *op) {
    if (op->hasAttr(kNormalizedInL0C))
      normalizedOps.push_back(op);
  });

  for (Operation *op : normalizedOps) {
    auto attr = op->getAttrOfType<ArrayAttr>(kNormalizedInL0C);
    if (!attr)
      continue;
    for (Attribute element : attr) {
      auto index = dyn_cast<IntegerAttr>(element);
      if (!index || index.getInt() < 0)
        continue;
      searchNormalizedInL0C(
          cast<OpResult>(op->getResult(static_cast<unsigned>(index.getInt()))));
    }
  }
}

LogicalResult runNormalizeMatmul(func::FuncOp funcOp, MLIRContext *context) {
  // Must run before SetRealMKN: folding a vtranspose into a_transpose/
  // b_transpose changes which operand dims m, k and n are read from.
  {
    RewritePatternSet patterns(context);
    populateFoldVtransposePattern(patterns);
    GreedyRewriteConfig config = GreedyRewriteConfig();
    config.strictMode = GreedyRewriteStrictness::ExistingOps;
    if (failed(applyPatternsGreedily(funcOp, std::move(patterns), config)))
      return failure();
  }
  {
    RewritePatternSet patterns(context);
    populateSetRealMKNPattern(patterns);
    GreedyRewriteConfig config = GreedyRewriteConfig();
    config.strictMode = GreedyRewriteStrictness::ExistingOps;
    if (failed(applyPatternsGreedily(funcOp, std::move(patterns), config)))
      return failure();
  }
  {
    RewritePatternSet patterns(context);
    populateNormalizeMatmulPattern(patterns);
    GreedyRewriteConfig config = GreedyRewriteConfig();
    // Enable `TopDownTraversal` to search more optimization, e.g.
    //
    // ```
    // %1 = mad
    // %2 = add ins (%1, ..)
    // %3 = mad outs(%2)
    // ```
    //
    // If top down, first mad and add will be optimized mmad with bias
    // ```
    // %2 = mad with bias (...)
    // %3 = mad outs(%2)
    // ```
    // then, no need to decompose the second mad to 'mad + add' anymore because
    // the mad result can be accumulated in L0C.
    //
    // But if it is BottomUpTraversal, the second mad will be decompose to
    // 'mad + add' and lose 'mad + mad' optimization.
    config.useTopDownTraversal = true;
    if (failed(applyPatternsGreedily(funcOp, std::move(patterns), config)))
      return failure();
  }
  // Block 3: AddIfPattern — all CCFs are normalized (kNormalizedInL0C set),
  // so isCCFOpResultInL0C will succeed. No timing issue.
  {
    RewritePatternSet patterns(context);
    populateAddIfPattern(patterns);
    GreedyRewriteConfig config = GreedyRewriteConfig();
    if (failed(applyPatternsGreedily(funcOp, std::move(patterns), config)))
      return failure();
  }
  // Every pattern that reads the `dot_pad_only_k` hint has run by now, so drop
  // the marks and collect what they were keeping alive -- typically the
  // vtranspose that FoldVtransposePattern replaced with
  // a_transpose/b_transpose.
  IRRewriter rewriter(context);
  removeDotPadOnlyKMarks(rewriter, funcOp);
  // runRegionDCE reports whether anything was erased, not success/failure.
  (void)runRegionDCE(rewriter, funcOp->getRegions());
  // normalized_in_L0C names the carried results. Copy remain_in_l0c onto the
  // yield path when one of those results comes from a remain-marked cube op.
  return success();
}

void clearNormalizedInL0CAttrs(func::FuncOp funcOp) {
  funcOp.walk([&](Operation *op) {
    if (op->hasAttr(kNormalizedInL0C))
      op->removeAttr(kNormalizedInL0C);
  });
}

void NormalizeMatmulPass::runOnOperation() {
  Operation *rootOp = getOperation();

  auto runOnFunc = [&](func::FuncOp funcOp) {
    if (failed(runNormalizeMatmul(funcOp, &getContext())))
      signalPassFailure();
  };

  if (auto funcOp = dyn_cast<func::FuncOp>(rootOp)) {
    runOnFunc(funcOp);
    return;
  }

  // Module-level (and nested modules): visit every func.
  rootOp->walk([&](func::FuncOp funcOp) {
    runOnFunc(funcOp);
    propagateRemainInL0C(funcOp);
  });
}

} // namespace

std::unique_ptr<Pass> mlir::hivm::createNormalizeMatmulPass() {
  return std::make_unique<NormalizeMatmulPass>();
}
