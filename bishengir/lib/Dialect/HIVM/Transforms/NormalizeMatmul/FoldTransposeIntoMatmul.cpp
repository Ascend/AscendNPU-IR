//===- FoldTransposeIntoMatmul.cpp - fold vtranspose to matmul ------------===//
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
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/Support/Casting.h"
#include "llvm/Support/LogicalResult.h"

namespace mlir {
#define GEN_PASS_DEF_FOLDTRANSPOSEINTOMATMUL
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {

/// True if `permutation` swaps only the two innermost axes, the only transpose
/// that a_transpose/b_transpose can express.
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

/// True if `src` matches `operand`'s shape with the two innermost axes swapped,
/// i.e. no intervening view changed the shape.
bool isSwappedInnermostShape(Value src, Value operand) {
  if (!utils::hasRank(src.getType()) || !utils::hasRank(operand.getType()))
    return false;
  auto srcType = cast<ShapedType>(src.getType());
  auto operandType = cast<ShapedType>(operand.getType());
  const int64_t rank = operandType.getRank();
  if (srcType.getRank() != rank || rank < 2)
    return false;
  SmallVector<int64_t> expected(operandType.getShape());
  std::swap(expected[rank - 2], expected[rank - 1]);
  return succeeded(verifyCompatibleShape(srcType.getShape(), expected));
}

/// Look through ViewLike ops for a foldable VTransposeOp; stops at
/// ConvertLayoutOp, which is handled by FoldFractalVtransposePattern.
std::optional<hivm::VTransposeOp> lookThroughViewLikes(Value v) {
  Value cur = v;
  while (true) {
    if (auto vtrans = cur.getDefiningOp<hivm::VTransposeOp>()) {
      if (!isInnermostAxisSwap(vtrans.getPermutation()))
        return std::nullopt;
      return vtrans;
    }
    if (cur.getDefiningOp<ConvertLayoutOp>())
      return std::nullopt;
    auto viewOp = cur.getDefiningOp<ViewLikeOpInterface>();
    if (!viewOp)
      return std::nullopt;
    cur = viewOp->getOperand(0);
  }
}

/// The `dot_pad_only_k` hint describes an mmad operand. Once the vtranspose
/// feeding that operand is folded into a_transpose/b_transpose, the mark has
/// to follow the transpose source: NormalizeMatmul looks the hint up on the
/// mmad operand, which after the fold is the transpose source.
void repointDotPadOnlyKMarks(PatternRewriter &rewriter, Value foldedValue,
                             Value newOperand) {
  SmallVector<annotation::MarkOp> marks;
  for (Operation *user : foldedValue.getUsers()) {
    auto markOp = dyn_cast<annotation::MarkOp>(user);
    if (markOp && markOp.isAnnotatedBy(kDotPadOnlyK))
      marks.push_back(markOp);
  }
  for (annotation::MarkOp markOp : marks) {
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
    std::optional<hivm::VTransposeOp> aVtrans =
        lookThroughViewLikes(op.getMatmulA());
    std::optional<hivm::VTransposeOp> bVtrans =
        lookThroughViewLikes(op.getMatmulB());
    if (aVtrans && !isSwappedInnermostShape(aVtrans->getSrc(), op.getMatmulA()))
      aVtrans = std::nullopt;
    if (bVtrans && !isSwappedInnermostShape(bVtrans->getSrc(), op.getMatmulB()))
      bVtrans = std::nullopt;
    if (!aVtrans && !bVtrans)
      return rewriter.notifyMatchFailure(op, "no foldable vtranspose found");

    auto newOp = rewriter.clone(*op.getOperation());
    auto newMmad = cast<LocalMatmulLikeOpInterface>(newOp);
    bool setVtransposeFolded = false;

    auto foldSide = [&](std::optional<hivm::VTransposeOp> vtrans, bool isA) {
      if (!vtrans)
        return;
      Value src = vtrans->getSrc();
      if (auto convert = src.getDefiningOp<ConvertLayoutOp>()) {
        if (convert.getSrcLayout().getDataLayout() ==
                hivm::DataLayout::Fractal &&
            convert.getDstLayout().isNDLayout()) {
          setVtransposeFolded = true;
        }
      }
      if (isA) {
        newMmad.setMatmulA(src);
        newMmad.setMatmulATranspose(rewriter.getUnitAttr());
      } else {
        newMmad.setMatmulB(src);
        newMmad.setMatmulBTranspose(rewriter.getUnitAttr());
      }
      repointDotPadOnlyKMarks(rewriter, (*vtrans)->getResult(0), src);
    };

    foldSide(aVtrans, /*isA=*/true);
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

/// Absorb a vtranspose sitting behind a Fractal->ND convert_layout by
/// swapping the innermost dims of the convert's output shape instead.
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

struct FoldTransposeIntoMatmulPass
    : public impl::FoldTransposeIntoMatmulBase<FoldTransposeIntoMatmulPass> {
  using Base::Base;

  void runOnOperation() override {
    auto funcOp = getOperation();
    MLIRContext *context = &getContext();

    RewritePatternSet patterns(context);
    patterns.add<FoldVtransposePattern, FoldFractalVtransposePattern>(context);

    GreedyRewriteConfig config;
    config.strictMode = GreedyRewriteStrictness::ExistingOps;

    if (failed(applyPatternsGreedily(funcOp, std::move(patterns), config)))
      return signalPassFailure();
  }
};

} // namespace

namespace mlir {
namespace hivm {

std::unique_ptr<Pass> createFoldTransposeIntoMatmulPass() {
  return std::make_unique<FoldTransposeIntoMatmulPass>();
}

} // namespace hivm
} // namespace mlir
