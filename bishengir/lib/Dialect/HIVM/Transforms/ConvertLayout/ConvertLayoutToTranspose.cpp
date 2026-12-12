//===-------------------- ConvertLayoutToTranspose.cpp --------------------===//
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

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/ConvertLayoutUtils.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include <bishengir/Dialect/Utils/Util.h>

#define DEBUG_TYPE "hivm-convert-layout-to-transpose"
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir {
#define GEN_PASS_DEF_CONVERTLAYOUTTOTRANSPOSE
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {
/// Build reassociation indices for expand/collapse shape
SmallVector<ReassociationIndices> buildReassociation() {
  return {{0, 1}, {2, 3}};
}

SmallVector<ReassociationIndices> buildExpandNReassociation() {
  return {{0}, {1, 2}};
}

SmallVector<ReassociationIndices> buildExpandMReassociation() {
  return {{0}, {1, 2}, {3}};
}

/// Apply a given permutation to a shape
SmallVector<OpFoldResult> applyShapePermutation(ArrayRef<OpFoldResult> shape,
                                                ArrayRef<int64_t> permutation) {
  SmallVector<OpFoldResult> result;
  result.reserve(shape.size());
  for (int64_t idx : permutation) {
    result.push_back(shape[idx]);
  }
  return result;
}

enum FractalPart : uint32_t {
  kFractalDst,
  kFractalSrc,
};

/// Common validation result for layout conversion patterns
struct LayoutConversionInfo {
  RankedTensorType inputType;
  RankedTensorType outputType;
  ArrayRef<int64_t> inputShape;
  bool hasBatch;
  Location loc;
};

/// Check if the conversion matches expected src/dst layouts.
bool checkFractalLayout(ConvertLayoutOp op, hivm::DataLayout expectedSrc,
                        hivm::DataLayout expectedDst) {
  auto srcLayout = op.getSrcLayoutAttr();
  auto dstLayout = op.getDstLayoutAttr();
  if (!srcLayout || !dstLayout)
    return false;

  return srcLayout.getDataLayout() == expectedSrc &&
         dstLayout.getDataLayout() == expectedDst;
}

LayoutConversionInfo extractConversionInfo(ConvertLayoutOp op) {
  auto inputType = cast<RankedTensorType>(op.getSource().getType());
  auto outputType = cast<RankedTensorType>(op.getResult().getType());

  bool hasBatch = inputType.getRank() % 2 == 1;

  return LayoutConversionInfo{inputType, outputType, inputType.getShape(),
                              hasBatch, op.getLoc()};
}

const SmallVector<int64_t> kMatrixNZLayoutPermutation = {2, 0, 1, 3};
/// Scale Fractal (zZ/nN): expand [Mt,f0,Kt,f1] then permute to [Mt,Kt,f0,f1].
const SmallVector<int64_t> kScaleZZLayoutPermutation = {0, 2, 1, 3};
const SmallVector<int64_t> kStaged3DPermutation = {1, 0, 2};

/// Align `size` up to multiple of `tile`: ceilDiv(size, tile) * tile
OpFoldResult alignUpOFR(PatternRewriter &rewriter, Location loc,
                        OpFoldResult size, int64_t tile) {
  MLIRContext *ctx = rewriter.getContext();
  AffineExpr d0 = getAffineDimExpr(0, ctx);
  auto map = AffineMap::get(
      /*dimCount=*/1, /*symbolCount=*/0,
      {((d0 + (tile - 1)).floorDiv(tile)) * tile}, ctx);
  return affine::makeComposedFoldedAffineApply(rewriter, loc, map, {size});
}

SmallVector<OpFoldResult> getZeroOffsets(PatternRewriter &rewriter,
                                         int64_t rank) {
  SmallVector<OpFoldResult> v(rank, rewriter.getIndexAttr(0));
  return v;
}

SmallVector<OpFoldResult> getUnitStrides(PatternRewriter &rewriter,
                                         int64_t rank) {
  SmallVector<OpFoldResult> v(rank, rewriter.getIndexAttr(1));
  return v;
}

bool isMatrixNDToFractal(ConvertLayoutOp op) {
  return checkFractalLayout(op, hivm::DataLayout::ND,
                            hivm::DataLayout::Fractal);
}

bool isScaleNDToFractal(ConvertLayoutOp op) {
  auto srcLayout = op.getSrcLayoutAttr();
  auto dstLayout = op.getDstLayoutAttr();
  if (!srcLayout || !dstLayout)
    return false;
  auto srcDL = srcLayout.getDataLayout();
  auto dstDL = dstLayout.getDataLayout();
  return (srcDL == hivm::DataLayout::SCALEA_ND &&
          dstDL == hivm::DataLayout::SCALEA_zZ) ||
         (srcDL == hivm::DataLayout::SCALEB_DN &&
          dstDL == hivm::DataLayout::SCALEB_nN);
}

/// Shared ND → fractal decompose for matrix Fractal and scale zZ/nN layouts.
struct NDToFractalDecompose : public OpRewritePattern<ConvertLayoutOp> {
  using LayoutMatcher = bool (*)(ConvertLayoutOp);

  NDToFractalDecompose(MLIRContext *context, LayoutMatcher matcher,
                       ArrayRef<int64_t> permutation, bool use3dTranspose)
      : OpRewritePattern<ConvertLayoutOp>(context), matcher(matcher),
        layoutPermutation(permutation.begin(), permutation.end()),
        use3dTranspose(use3dTranspose) {}

  LogicalResult
  rewriteWith4DTranspose(ConvertLayoutOp op, PatternRewriter &rewriter,
                         Value source,
                         ArrayRef<OpFoldResult> resultShape) const {
    auto reassociation = buildReassociation();
    auto inversedPermutation = utils::inversePermutation(layoutPermutation);
    auto mixedExpandedShape =
        applyShapePermutation(resultShape, inversedPermutation);

    auto expandedType =
        cast<ShapedType>(op.getResult().getType())
            .clone(decomposeMixedValues(mixedExpandedShape).first);

    auto expandOp = rewriter.create<tensor::ExpandShapeOp>(
        op.getLoc(), expandedType, source, reassociation);

    auto emptyTensor = rewriter.create<tensor::EmptyOp>(
        op.getLoc(), resultShape, getElementTypeOrSelf(op.getResult()));

    auto transposeOp = rewriter.create<hivm::VTransposeOp>(
        op.getLoc(), TypeRange(emptyTensor.getType()), expandOp.getResult(),
        emptyTensor, rewriter.getDenseI64ArrayAttr(layoutPermutation));
    rewriter.replaceOp(op, transposeOp.getResult());
    return success();
  }

  LogicalResult
  rewriteWith3DTranspose(ConvertLayoutOp op, PatternRewriter &rewriter,
                         Value source,
                         ArrayRef<OpFoldResult> resultShape) const {
    auto resultTy = cast<RankedTensorType>(op.getResult().getType());
    Type elemTy = resultTy.getElementType();
    auto srcMixedShape = tensor::getMixedSizes(rewriter, op.getLoc(), source);
    if (srcMixedShape.size() != 2) {
      return rewriter.notifyMatchFailure(
          op, "expected rank-2 source for staged decomposition");
    }

    // [M, N] -> [M, Nt, f1], then transpose [1,0,2], then [Nt, M] -> [Nt, Mt,
    // f0, f1].
    SmallVector<OpFoldResult> firstExpandedShape{
        srcMixedShape[0], resultShape[0], resultShape[3]};
    auto firstExpandedTy = RankedTensorType::get(
        decomposeMixedValues(firstExpandedShape).first, elemTy);
    auto firstExpand = rewriter.create<tensor::ExpandShapeOp>(
        op.getLoc(), firstExpandedTy, source, buildExpandNReassociation());

    SmallVector<OpFoldResult> transposedShape{resultShape[0], srcMixedShape[0],
                                              resultShape[3]};
    auto transposeEmpty =
        rewriter.create<tensor::EmptyOp>(op.getLoc(), transposedShape, elemTy);
    auto transpose3d = rewriter.create<hivm::VTransposeOp>(
        op.getLoc(), TypeRange(transposeEmpty.getType()),
        firstExpand.getResult(), transposeEmpty,
        rewriter.getDenseI64ArrayAttr(kStaged3DPermutation));

    auto secondExpand = rewriter.create<tensor::ExpandShapeOp>(
        op.getLoc(), resultTy, transpose3d.getResult()[0],
        buildExpandMReassociation());
    rewriter.replaceOp(op, secondExpand.getResult());
    return success();
  }

  /// Create a zero-padded 2D base tensor for ND -> Fractal conversion.
  ///
  /// The source tensor is padded to the inner M/N extents of its result.
  /// A live slice can occupy only part of a hardware tile. Padding values are
  /// initialized to zero using `hivm::VBrcOp`, then the original source is
  /// inserted at offset [0, 0] via `tensor::InsertSliceOp`.
  ///
  /// If the source shape is statically aligned to fractal tile sizes, this
  /// returns the original source directly (no extra ops).
  static FailureOr<Value>
  createEmptyPaddedBase(ConvertLayoutOp op, PatternRewriter &rewriter,
                        const LayoutConversionInfo &info) {
    auto fractalSizes = op.getDstLayout().getFractalSizesArray().value_or(
        SmallVector<int64_t>());
    if (fractalSizes.size() != 2 || fractalSizes[0] <= 0 ||
        fractalSizes[1] <= 0)
      return rewriter.notifyMatchFailure(op, "invalid fractal size");

    Value src = op.getSource();
    auto srcTy = cast<RankedTensorType>(src.getType());
    Type elemTy = srcTy.getElementType();

    auto resultShape = op.getMixedOutputShape();
    if (resultShape.size() != 4)
      return rewriter.notifyMatchFailure(op, "expected a rank-4 fractal shape");
    int64_t tileM =
        getConstantIntValue(resultShape[2]).value_or(fractalSizes[0]);
    int64_t tileN =
        getConstantIntValue(resultShape[3]).value_or(fractalSizes[1]);
    if (tileM <= 0 || tileN <= 0)
      return rewriter.notifyMatchFailure(op, "fractal sizes must be > 0");

    // Fast path: if statically known and already aligned, skip padding.
    int64_t mStatic = srcTy.getDimSize(0);
    int64_t nStatic = srcTy.getDimSize(1);
    bool mKnown = mStatic != ShapedType::kDynamic;
    bool nKnown = nStatic != ShapedType::kDynamic;
    if (mKnown && nKnown && (mStatic % tileM == 0) && (nStatic % tileN == 0))
      return src;

    auto toAttr = [](OpFoldResult ofr) -> OpFoldResult {
      if (auto value = getConstantIntValue(ofr)) {
        return getAsIndexOpFoldResult(ofr.getContext(), *value);
      }
      return ofr;
    };
    // Otherwise, build padded base (dynamic-safe).
    OpFoldResult m =
        toAttr(rewriter.createOrFold<tensor::DimOp>(info.loc, src, 0));
    OpFoldResult n =
        toAttr(rewriter.createOrFold<tensor::DimOp>(info.loc, src, 1));

    OpFoldResult alignedM = alignUpOFR(rewriter, info.loc, m, tileM);
    OpFoldResult alignedN = alignUpOFR(rewriter, info.loc, n, tileN);

    SmallVector<OpFoldResult> paddedShape{alignedM, alignedN};
    auto emptyPadded =
        rewriter.create<tensor::EmptyOp>(info.loc, paddedShape, elemTy);

    Value zero = rewriter.create<arith::ConstantOp>(
        info.loc, elemTy, rewriter.getZeroAttr(elemTy));

    auto paddedTy = cast<RankedTensorType>(emptyPadded.getType());
    auto vbrc =
        rewriter.create<hivm::VBrcOp>(info.loc, paddedTy, zero, emptyPadded);
    Value paddedInit = vbrc.getResult().front();

    auto offsets2 = getZeroOffsets(rewriter, 2);
    SmallVector<OpFoldResult> sizes2{m, n};
    auto strides2 = getUnitStrides(rewriter, 2);

    Value paddedSrc = rewriter.create<tensor::InsertSliceOp>(
        info.loc, src, paddedInit, offsets2, sizes2, strides2);

    return paddedSrc;
  }

  LogicalResult matchAndRewrite(ConvertLayoutOp op,
                                PatternRewriter &rewriter) const override {

    if (!matcher(op))
      return rewriter.notifyMatchFailure(op, "layout conversion not matched");

    // Uninit L1 ND leftover: rewrite to cbuf empty; do not emit vtranspose.
    if (isUninitL1NDConvertLayout(op)) {
      replaceUninitL1NDConvertWithEmpty(rewriter, op);
      return success();
    }

    LayoutConversionInfo info = extractConversionInfo(op);
    if (info.hasBatch)
      return rewriter.notifyMatchFailure(
          op, "Batch matmul is currently not supported");

    rewriter.setInsertionPointAfter(op);
    auto paddedSrc = createEmptyPaddedBase(op, rewriter, info);
    if (failed(paddedSrc))
      return paddedSrc;

    auto resultShape = op.getMixedOutputShape();
    if (!use3dTranspose)
      return rewriteWith4DTranspose(op, rewriter, paddedSrc.value(),
                                    resultShape);
    return rewriteWith3DTranspose(op, rewriter, paddedSrc.value(), resultShape);
  }

private:
  LayoutMatcher matcher;
  SmallVector<int64_t> layoutPermutation;
  bool use3dTranspose = true;
};

struct FractalToCanonicalDecompose : public OpRewritePattern<ConvertLayoutOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ConvertLayoutOp op,
                                PatternRewriter &rewriter) const override {
    if (!checkFractalLayout(op, hivm::DataLayout::Fractal,
                            hivm::DataLayout::ND))
      return rewriter.notifyMatchFailure(op, "not a Fractal -> ND conversion");

    auto info = extractConversionInfo(op);
    if (info.hasBatch)
      return rewriter.notifyMatchFailure(
          op, "Batch matmul is currently not supported");

    // [1, 2, 0, 3] moves three axes; VTranspose lowering supports one swap.
    // Stage it:
    //   [Nt, Mt, M0, N0] -- collapse(Mt, M0) --> [Nt, M, N0]
    //                    -- transpose(0, 1) --> [M, Nt, N0]
    //                    -- collapse(Nt, N0) --> [M, N]
    auto collapseM = rewriter.create<tensor::CollapseShapeOp>(
        info.loc, op.getSource(), buildExpandMReassociation());
    auto collapsedMixedShape =
        tensor::getMixedSizes(rewriter, info.loc, collapseM);
    auto transposedMixedShape =
        applyShapePermutation(collapsedMixedShape, kStaged3DPermutation);
    auto transposeEmpty = rewriter.create<tensor::EmptyOp>(
        info.loc, transposedMixedShape, getElementTypeOrSelf(op.getResult()));
    auto transpose3d = rewriter.create<hivm::VTransposeOp>(
        info.loc, TypeRange(transposeEmpty.getType()), collapseM,
        transposeEmpty, rewriter.getDenseI64ArrayAttr(kStaged3DPermutation));

    // Padded ND tensor; the slice below trims unaligned M/N tails.
    auto collapseOp = rewriter.create<tensor::CollapseShapeOp>(
        info.loc, transpose3d.getResult()[0], buildExpandNReassociation());

    // Slice to requested ND output shape (e.g. 130x145).
    auto outMixed = op.getMixedOutputShape();
    auto offsets2 = getZeroOffsets(rewriter, 2);
    auto strides2 = getUnitStrides(rewriter, 2);

    auto slice = rewriter.create<tensor::ExtractSliceOp>(
        info.loc, cast<RankedTensorType>(op.getResult().getType()),
        collapseOp.getResult(), offsets2, outMixed, strides2);

    rewriter.replaceOp(op, slice.getResult());
    return success();
  }
};

void populateConvertLayoutToTranspose(RewritePatternSet &patterns,
                                      MLIRContext *context,
                                      bool use3dTranspose) {
  patterns.add<NDToFractalDecompose>(context, isMatrixNDToFractal,
                                     ArrayRef(kMatrixNZLayoutPermutation),
                                     use3dTranspose);
  patterns.add<NDToFractalDecompose>(context, isScaleNDToFractal,
                                     ArrayRef(kScaleZZLayoutPermutation),
                                     /*use3dTranspose=*/false);
  patterns.add<FractalToCanonicalDecompose>(context);
}
} // namespace

struct ConvertLayoutToTransposePass
    : public impl::ConvertLayoutToTransposeBase<ConvertLayoutToTransposePass> {
  void runOnOperation() override {
    auto module = getOperation();
    MLIRContext *context = &getContext();

    RewritePatternSet patterns(context);
    populateConvertLayoutToTranspose(patterns, context, this->use3dTranspose);
    ConvertLayoutOp::getCanonicalizationPatterns(patterns, context);
    if (failed(applyPatternsGreedily(module, std::move(patterns))))
      signalPassFailure();
  }
};

std::unique_ptr<Pass> mlir::hivm::createConvertLayoutToTransposePass() {
  return std::make_unique<ConvertLayoutToTransposePass>();
}
