//===---------------------- NormalizeVector.cpp ---------------------------===//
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

#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/MathExt/IR/MathExt.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "bishengir/Dialect/Vector/Transforms/Passes.h"
#include "bishengir/Dialect/Vector/Transforms/Transforms.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include <limits>
#include <utility>
#define DEBUG_TYPE "normalize-vector"

namespace mlir {
#define GEN_PASS_DEF_NORMALIZEVECTOR
#include "bishengir/Dialect/Vector/Transforms/Passes.h.inc"

} // namespace mlir

using namespace mlir;
using namespace mlir::vector;
using namespace mlir::hivm;
using namespace mlir::hivm::util;

namespace {

struct NormalizeVectorPass
    : public impl::NormalizeVectorBase<NormalizeVectorPass> {
  using NormalizeVectorBase<NormalizeVectorPass>::NormalizeVectorBase;

  void runOnOperation() override;
};

} // namespace

// Generate dense attribute with init value
static DenseElementsAttr
getDenseAttrForSelect(VectorType srcType, PatternRewriter &rewriter,
                      vector::CombiningKind reduceKind) {
  // For max related reduction kind, only use the minimize value as
  // 'false' element indicated by outerMask could ensure correctness,
  // For min related reduction kind, use the maximum value.
  // For add/or, use 0, and mul/and, use 1.
  Type elemTy = srcType.getElementType();
  DenseElementsAttr denseAttr;
  if (elemTy.isF32() || elemTy.isF16()) {
    const llvm::fltSemantics &semantics =
        mlir::cast<FloatType>(elemTy).getFloatSemantics();
    llvm::APFloat initVal(semantics);
    switch (reduceKind) {
    case vector::CombiningKind::MAXNUMF:
    case vector::CombiningKind::MAXIMUMF:
      initVal = llvm::APFloat::getInf(semantics, /*Negative*/ true);
      break;
    case vector::CombiningKind::MINNUMF:
    case vector::CombiningKind::MINIMUMF:
      initVal = llvm::APFloat::getInf(semantics);
      break;
    case vector::CombiningKind::ADD:
      initVal = llvm::APFloat::getZero(semantics);
      break;
    case vector::CombiningKind::MUL:
      initVal = llvm::APFloat::getOne(semantics);
      break;
    default:
      llvm::report_fatal_error("Unsupport reduce kind.");
      break;
    }
    denseAttr =
        DenseElementsAttr::get(srcType, rewriter.getFloatAttr(elemTy, initVal));
  } else if (elemTy.isUnsignedInteger() || elemTy.isInteger()) {
    llvm::APInt initVal;
    unsigned width = elemTy.getIntOrFloatBitWidth();
    switch (reduceKind) {
    case vector::CombiningKind::ADD:
    case vector::CombiningKind::OR:
    case vector::CombiningKind::XOR:
      initVal = llvm::APInt::getZero(width);
      break;
    case vector::CombiningKind::MUL:
      initVal = llvm::APInt(width, 1);
      break;
    case vector::CombiningKind::AND:
      initVal = llvm::APInt::getAllOnes(width);
      break;
    case vector::CombiningKind::MAXSI:
      initVal = llvm::APInt::getSignedMinValue(width);
      break;
    case vector::CombiningKind::MINSI:
      initVal = llvm::APInt::getSignedMaxValue(width);
      break;
    case vector::CombiningKind::MAXUI:
      initVal = llvm::APInt::getMinValue(width);
      break;
    case vector::CombiningKind::MINUI:
      initVal = llvm::APInt::getMaxValue(width);
      break;
    default:
      llvm::report_fatal_error("Unsupport reduce kind.");
      break;
    }
    denseAttr = DenseElementsAttr::get(
        srcType, rewriter.getIntegerAttr(elemTy, initVal));
  } else {
    llvm::report_fatal_error("Unsupport element data type.");
  }

  return denseAttr;
}

/// Rewrites vector.create_mask 'op' to drop non-scalable one dimensions.
static FailureOr<Value>
createMaskDropNonScalableUnitDims(PatternRewriter &rewriter, Location loc,
                                  vector::CreateMaskOp op) {
  auto type = op.getType();
  VectorType reducedType = trimNonScalableUnitDims(type);
  if (reducedType.getRank() == type.getRank())
    return failure();

  SmallVector<Value> reducedOperands;
  for (auto [dim, dimIsScalable, operand] : llvm::zip_equal(
           type.getShape(), type.getScalableDims(), op.getOperands())) {
    if (dim == 1 && !dimIsScalable) {
      // If the mask for the unit dim is not a constant of 1, do nothing.
      auto constant = operand.getDefiningOp<arith::ConstantIndexOp>();
      if (!constant || (constant.value() != 1))
        return failure();
      continue;
    }
    reducedOperands.push_back(operand);
  }
  return rewriter
      .create<vector::CreateMaskOp>(loc, reducedType, reducedOperands)
      .getResult();
}

static SmallVector<int64_t> getNonOneReductionShape(ArrayAttr reductionDimsAttr,
                                                    VectorType vecType) {
  auto vecShape = vecType.getShape();
  auto values = reductionDimsAttr.getAsRange<IntegerAttr>();
  SmallVector<int64_t> reductionDims;

  for (auto intAttr : values)
    reductionDims.push_back(intAttr.getInt());

  SmallVector<int64_t> nonOneDim;
  for (int64_t dim : reductionDims) {
    if (vecShape[dim] != 1) {
      // We found a non-unit reduction dimension
      nonOneDim.push_back(vecShape[dim]);
    }
  }
  return nonOneDim;
}

static FailureOr<Value> maskDropNonScalableUnitDims(PatternRewriter &rewriter,
                                                    Location loc, Value mask) {
  VectorType maskType = cast<VectorType>(mask.getType());
  if (!isOneDimLikeVecType(maskType))
    return failure();

  if (auto createMaskOp = mask.getDefiningOp<vector::CreateMaskOp>()) {
    FailureOr<Value> rankReducedCreateMask =
        createMaskDropNonScalableUnitDims(rewriter, loc, createMaskOp);
    if (failed(rankReducedCreateMask))
      return failure();
    return *rankReducedCreateMask;
  } else if (mask.getDefiningOp<vector::ConstantMaskOp>()) {
    VectorType castedMaskType =
        VectorType::get(ArrayRef<int64_t>{maskType.getShape().back()},
                        maskType.getElementType());
    return rewriter.create<vector::ShapeCastOp>(loc, castedMaskType, mask)
        .getResult();
  }

  return failure();
}

/// Converts multi-dim vector.multi_reduction into vector.reduction
/// clang-format off
/// Before conversion:
/// ```mlir
///   %reduction = vector.mask %mask {
///                vector.multi_reduction <add>, %v, %acc[1] : vector<1x64xf32>
///                to vector<1xf32> } : vector<1x64xi1> -> vector<1xf32>
/// ```
/// After conversion:
/// ```mlir
///   %acc_scalar = builtin.unrealized_conversion_cast %acc : vector<1xf32> to
///   f32
///   %reduction = vector.mask %mask {
///                vector.reduction <add>, %v, %acc_scalar : vector<64xf32> into
///                f32 } : vector<64xi1> -> f32
///   %cast = builtin.unrealized_conversion_cast %reduction : f32 to
///   vector<1xf32>
/// ```
/// clang-format on
struct OneDimAccMultiReductionToReduction
    : public OpRewritePattern<vector::MultiDimReductionOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::MultiDimReductionOp multiReductionOp,
                                PatternRewriter &rewriter) const override {

    auto dst = multiReductionOp.getDest();
    // unit dim reduction is handle in another pattern
    if (dst.getType().isIntOrFloat())
      return failure();

    auto reductionDims = multiReductionOp.getReductionDims();

    Value src = multiReductionOp.getSource();
    VectorType srcType = cast<VectorType>(src.getType());

    auto nonOneDim = getNonOneReductionShape(reductionDims, srcType);
    assert(nonOneDim.size() > 0);

    Value acc = multiReductionOp.getAcc();
    VectorType accType = cast<VectorType>(acc.getType());
    if (accType.getRank() != 1 && accType.getShape()[0] != 1)
      return failure();

    // Vector mask setup.
    OpBuilder::InsertionGuard guard(rewriter);
    auto maskableOp =
        cast<vector::MaskableOpInterface>(multiReductionOp.getOperation());
    Operation *rootOp;
    if (maskableOp.isMasked()) {
      rewriter.setInsertionPoint(maskableOp.getMaskingOp());
      rootOp = maskableOp.getMaskingOp();
    } else
      rootOp = multiReductionOp;

    Location loc = multiReductionOp.getLoc();
    Type elemType = srcType.getElementType();

    VectorType castedSrcType =
        VectorType::get({srcType.getNumElements()}, elemType);
    Value castedSrc =
        rewriter.create<vector::ShapeCastOp>(loc, castedSrcType, src);
    Value castedAcc =
        rewriter.create<UnrealizedConversionCastOp>(loc, elemType, acc)
            .getResult(0);
    Operation *reductionOp = rewriter.create<vector::ReductionOp>(
        loc, multiReductionOp.getKind(), castedSrc, castedAcc);
    if (multiReductionOp->hasAttr("withoutInitMergeOp"))
      reductionOp->setAttr("withoutInitMergeOp", rewriter.getUnitAttr());

    // If masked, slice the mask and mask the new reduction operation.
    if (maskableOp.isMasked()) {
      Value mask = maskableOp.getMaskingOp().getMask();
      FailureOr<Value> maskDropDims =
          maskDropNonScalableUnitDims(rewriter, loc, mask);
      if (failed(maskDropDims))
        return failure();
      mask = *maskDropDims;
      reductionOp = mlir::vector::maskOperation(rewriter, reductionOp, mask);
    }

    Value result = rewriter
                       .create<UnrealizedConversionCastOp>(
                           loc, dst.getType(), reductionOp->getResult(0))
                       .getResult(0);

    rewriter.replaceOp(rootOp, result);
    return success();
  }
};

/// Add `withoutInitMergeOp` attribute to `vector.multi_reduction` if the init
/// value comes from function argument.
/// Then VectorToHIVMAVE will apply to reduction op with `withoutInitMergeOp`
/// attribute to remove unnecessary operations for reduce init value.
///
/// before:
///   %1 = vector.broadcast %arg0 : f32 to vector<1xf32>
///   vector.multi_reduction %0, %1 [1] : vector<1x64xf32> to vector<1xf32>
///
/// after `TagMultiReductionInit` and `OneDimAccMultiReductionToReduction`:
///   %1 = vector.broadcast %arg0 : f32 to vector<1xf32>
///   %2 = builtin.unrealized_conversion_cast %1 : vector<1xf32> to f32
///   vector.reduction %2, %3 {withoutInitMergeOp} : vector<64xf32> into f32
///
/// after ConvertVectorToHIVMAVE:
///   %1 = ave.hir.reduction <max>, ...: vector<64xf32>, vector<64xi1>
///   this will not be generated: arith.maximumf %..., %1 : vector<64xf32>
struct TagMultiReductionInit
    : public OpRewritePattern<vector::MultiDimReductionOp> {
  using OpRewritePattern<vector::MultiDimReductionOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::MultiDimReductionOp op,
                                PatternRewriter &rewriter) const override {
    // 1. Check if the attribute already exists
    StringRef attrName = "withoutInitMergeOp";
    if (op->hasAttr(attrName)) {
      return failure();
    }

    // 2. Get the accumulator/init operand.
    Value acc = op.getAcc();

    // 3. Look through vector.broadcast if present.
    // We check if the value is defined by a BroadcastOp. If so, we swap 'acc'
    // to look at the source of the broadcast instead.
    if (auto broadcastOp = acc.getDefiningOp<vector::BroadcastOp>()) {
      acc = broadcastOp.getSource();
    }

    // 4. Mark Attribute if the value comes from Arith Scalar Constant.
    auto constAcc = acc.getDefiningOp<arith::ConstantOp>();
    if (constAcc && constAcc.getType().isIntOrIndexOrFloat()) {
      markAttr(op, attrName, rewriter);
      return success();
    }

    // 5. Verify the value is a BlockArgument.
    auto blockArg = dyn_cast<BlockArgument>(acc);
    if (!blockArg) {
      return failure();
    }

    // 6. Verify the BlockArgument belongs to a Function (and is not an iter
    // arg).
    // - Get the block owning the argument.
    // - Check if the parent operation is a func::FuncOp.
    // - Check if this block is the entry block of that function.
    // Note: Loop iter args (scf.for) belong to blocks nested inside the
    // function, not the entry block.
    Block *ownerBlock = blockArg.getOwner();
    auto funcOp = dyn_cast_or_null<func::FuncOp>(ownerBlock->getParentOp());
    if (!funcOp || !ownerBlock->isEntryBlock()) {
      return failure();
    }

    markAttr(op, attrName, rewriter);
    return success();
  }

private:
  void markAttr(Operation *op, StringRef attrName,
                PatternRewriter &rewriter) const {
    rewriter.modifyOpInPlace(
        op, [&] { op->setAttr(attrName, rewriter.getUnitAttr()); });
  }
};

/// Converts one-dim vector.multi_reduction into vector.reduction
/// clang-format off
/// Before conversion:
/// ```mlir
///  %acc_scalar = vector.extractelement %acc[] : vector<f32>
///  %reduction = vector.multi_reduction <add>, %v, %acc_scalar[0] :
///  vector<64xf32> to f32
///  %brc = vector.broadcast %reduction : f32 to vector<64xf32>
/// ```
/// After conversion:
/// ```mlir
///  %acc_scalar = builtin.unrealized_conversion_cast %acc : vector<f32> to f32
///  %reduction = vector.reduction <add>, %v, %acc_scalar : vector<64xf32> into
///  f32
///  %cast = builtin.unrealized_conversion_cast %reduction : f32 to vector<f32>
///  %brc = vector.broadcast %cast : vector<f32> to vector<64xf32>
/// ```
/// clang-format on
struct UnitDimMultiReductionToReduction
    : public OpRewritePattern<vector::MultiDimReductionOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::MultiDimReductionOp multiReductionOp,
                                PatternRewriter &rewriter) const override {
    Value src = multiReductionOp.getSource();
    Value dst = multiReductionOp.getDest();
    Value acc = multiReductionOp.getAcc();
    VectorType srcType = cast<VectorType>(src.getType());
    if (!isOneDimLikeVecType(srcType) || !dst.getType().isIntOrFloat() ||
        !acc.getType().isIntOrFloat()) {
      return failure();
    }
    auto maskableOp =
        cast<vector::MaskableOpInterface>(multiReductionOp.getOperation());
    if (maskableOp.isMasked()) {
      return rewriteReductionWithMask(multiReductionOp, rewriter);
    }
    return rewriteReductionWithoutMask(multiReductionOp, rewriter);
  }

  Value castVectorShapeIfNeedConvert(VectorType vecType, Value vec,
                                     bool needConvert,
                                     PatternRewriter &rewriter,
                                     Location &loc) const {
    if (needConvert) {
      auto vecCastedType =
          VectorType::get(vecType.getShape().back(), vecType.getElementType());
      return rewriter.create<vector::ShapeCastOp>(loc, vecCastedType, vec);
    }
    return vec;
  }

  LogicalResult
  rewriteReductionWithoutMask(vector::MultiDimReductionOp multiReductionOp,
                              PatternRewriter &rewriter) const {
    Value src = multiReductionOp.getSource();
    Value dst = multiReductionOp.getDest();
    Value acc = multiReductionOp.getAcc();
    VectorType srcType = cast<VectorType>(src.getType());
    Operation *rootOp = multiReductionOp;
    Operation *user = *dst.getUsers().begin();
    Location loc = rootOp->getLoc();
    OpBuilder::InsertionGuard guard(rewriter);
    auto accDefOp = acc.getDefiningOp<vector::ExtractElementOp>();
    if (!accDefOp || dst.use_empty()) {
      return failure();
    }
    Value curSrc = src;
    bool needConvert = srcType.getRank() > 1;
    curSrc =
        castVectorShapeIfNeedConvert(srcType, src, needConvert, rewriter, loc);
    auto dstBrc = dyn_cast<vector::BroadcastOp>(user);
    if (!dstBrc) {
      return failure();
    }
    auto accUcc = rewriter.create<UnrealizedConversionCastOp>(
        loc, acc.getType(), accDefOp.getVector());
    auto reductionOp = rewriter.create<vector::ReductionOp>(
        loc, multiReductionOp.getKind(), curSrc, accUcc->getResult(0));
    if (multiReductionOp->hasAttr("withoutInitMergeOp"))
      reductionOp->setAttr("withoutInitMergeOp", rewriter.getUnitAttr());
    if (utils::isScalarLike(dstBrc)) {
      auto dstUcc = rewriter.create<UnrealizedConversionCastOp>(
          loc, dstBrc.getResultVectorType(), reductionOp->getResult(0));
      rewriter.replaceAllUsesWith(dstBrc.getResult(), dstUcc->getResult(0));
    } else {
      auto dstUcc = rewriter.create<UnrealizedConversionCastOp>(
          loc,
          VectorType::get(ArrayRef<int64_t>(),
                          dstBrc.getResultVectorType().getElementType()),
          reductionOp->getResult(0));
      rewriter.modifyOpInPlace(dstBrc, [&]() {
        dstBrc.getSourceMutable().set(dstUcc->getResult(0));
      });
    }
    rewriter.replaceOp(rootOp, reductionOp);
    return success();
  }

  LogicalResult
  rewriteReductionWithMask(vector::MultiDimReductionOp multiReductionOp,
                           PatternRewriter &rewriter) const {
    Value src = multiReductionOp.getSource();
    Value dst = multiReductionOp.getDest();
    Value acc = multiReductionOp.getAcc();
    VectorType srcType = cast<VectorType>(src.getType());
    auto maskableOp =
        cast<vector::MaskableOpInterface>(multiReductionOp.getOperation());
    Operation *rootOp = maskableOp.getMaskingOp();
    Operation *user = *rootOp->getOpResult(0).getUsers().begin();
    Location loc = rootOp->getLoc();
    rewriter.setInsertionPoint(maskableOp.getMaskingOp());
    OpBuilder::InsertionGuard guard(rewriter);
    auto accDefOp = acc.getDefiningOp<vector::ExtractElementOp>();
    if (!accDefOp || dst.use_empty()) {
      return failure();
    }
    Value curSrc = src;
    bool needConvert = srcType.getRank() > 1;
    curSrc =
        castVectorShapeIfNeedConvert(srcType, src, needConvert, rewriter, loc);
    auto dstBrc = dyn_cast<vector::BroadcastOp>(user);
    if (!dstBrc) {
      return failure();
    }
    auto accUcc = rewriter.create<UnrealizedConversionCastOp>(
        loc, acc.getType(), accDefOp.getVector());
    vector::CombiningKind reduceKind = multiReductionOp.getKind();
    bool maskBySelect = false;
    Value outerMask = maskableOp.getMaskingOp().getMask();

    Value srcMask;
    Operation *srcDefOp = src.getDefiningOp();
    if (isa<vector::TransferReadOp>(srcDefOp)) {
      srcMask = dyn_cast<vector::TransferReadOp>(srcDefOp).getMask();
    } else if (isa<vector::MaskedLoadOp>(srcDefOp)) {
      srcMask = dyn_cast<vector::MaskedLoadOp>(srcDefOp).getMask();
    }
    // For vector.mask %mask {vector.multi_reduction <kind> %vec, %scalar}
    // If %mask is different with mask used in %vec defining, we should select
    // elements in %vec first using %mask, then generate a new
    // vector.reduction <kind> %new_vec %scalar to replace the vector.mask,
    // this could ensure every element masked by %mask in %vec participate
    // in reduction.
    if (outerMask != srcMask) {
      // Select src vector using outerMask
      auto vectorMask = castVectorShapeIfNeedConvert(
          llvm::cast<VectorType>(outerMask.getType()), outerMask, needConvert,
          rewriter, loc);
      DenseElementsAttr denseAttr = getDenseAttrForSelect(
          cast<VectorType>(curSrc.getType()), rewriter, reduceKind);
      arith::ConstantOp cstOpForSel =
          rewriter.create<arith::ConstantOp>(loc, denseAttr);
      arith::SelectOp selOp = rewriter.create<arith::SelectOp>(
          loc, vectorMask, curSrc, cstOpForSel);
      curSrc = selOp->getResult(0);
      maskBySelect = true;
    }
    auto reductionOp = rewriter.create<vector::ReductionOp>(
        loc, multiReductionOp.getKind(), curSrc, accUcc->getResult(0));
    Operation *res = reductionOp;
    if (!maskBySelect) {
      Value vectorMask = maskableOp.getMaskingOp().getMask();
      vectorMask = castVectorShapeIfNeedConvert(
          llvm::cast<VectorType>(vectorMask.getType()), vectorMask, needConvert,
          rewriter, loc);
      res = mlir::vector::maskOperation(rewriter, reductionOp, vectorMask);
    }
    if (utils::isScalarLike(dstBrc)) {
      auto dstUcc = rewriter.create<UnrealizedConversionCastOp>(
          loc, dstBrc.getResultVectorType(), res->getResult(0));
      rewriter.replaceAllUsesWith(dstBrc.getResult(), dstUcc->getResult(0));
    } else {
      auto dstUcc = rewriter.create<UnrealizedConversionCastOp>(
          loc,
          VectorType::get(ArrayRef<int64_t>(),
                          dstBrc.getResultVectorType().getElementType()),
          res->getResult(0));
      rewriter.modifyOpInPlace(dstBrc, [&]() {
        dstBrc.getSourceMutable().set(dstUcc->getResult(0));
      });
    }
    rewriter.replaceOp(rootOp, res);
    return success();
  }
};

/// Convert multi-dim vector::broadcast
/// clang-format off
/// Before conversion:
/// ```mlir
/// %6 = vector.xxx : vector<1x64xf32>
/// %7 = vector.broadcast %6 : vector<1x64xf32> to vector<1x1x64xf32>
/// ```
/// After Conversion:
/// ```mlir
/// %6 = vector.xxx : vector<1x64xf32>
/// %7 = vector.shape_cast %6 : vector<1x64xf32> to vector<1x1x64xf32>
/// ```
/// This pattern will also take effect on other broadcast form such as
/// vector<1x64xf32> to vector<64x1x1xf32>
/// clang-format on
struct ShapeCastUnitDimsForBrc : public OpRewritePattern<vector::BroadcastOp> {
  using OpRewritePattern<vector::BroadcastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::BroadcastOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<VectorType>(op.getSourceType())) {
      return failure();
    }
    VectorType srcType = cast<VectorType>(op.getSourceType());
    VectorType dstType = op.getResultVectorType();
    if (srcType.getRank() != dstType.getRank() &&
        srcType.getNumElements() == dstType.getNumElements()) {
      Value dupSrc = op.getSource();
      Location loc = op->getLoc();
      auto findValidDim = [=](int64_t size) { return size != 1; };
      if (llvm::count_if(srcType.getShape(), findValidDim) == 1 &&
          llvm::count_if(dstType.getShape(), findValidDim) == 1) {
        auto reshapeOp =
            rewriter.create<vector::ShapeCastOp>(loc, dstType, dupSrc);
        rewriter.replaceOp(op, reshapeOp);
        return success();
      }
    }
    return failure();
  }
};

/// Handle specific multi-dim vector::transpose pattern
/// clang-format off
/// Before conversion:
/// ```mlir
/// %8 = vector.xxx %7 : vector<1x1x64xf32>
/// %9 = vector.transpose %8, [1, 0, 2]: vector<1x1x64xf32> to
///                                      vector<1x1x64xf32>
/// %10 = vector.xxxx %9 : vector<1x1x64xf32>
/// ```
/// The size of reshaped dims are all one, so the use of vector.transpose result
/// could be replaced by its operand vector
/// After Conversion:
/// ```mlir
/// %8 = vector.xxx %7 : vector<1x1x64xf32>
/// %10 = vector.xxxx %8 : vector<1x1x64xf32>
/// ```
/// clang-format on
struct UnitDimsVecTransposeNormalize
    : public OpRewritePattern<vector::TransposeOp> {
  using OpRewritePattern<vector::TransposeOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::TransposeOp op,
                                PatternRewriter &rewriter) const override {
    VectorType srcTy = op.getSourceVectorType();
    if (srcTy == op.getResultVectorType()) {
      auto vec = op.getVector();
      auto permArr = op.getPermutation();
      auto shapes = srcTy.getShape();
      for (size_t i = 0; i < permArr.size(); i++) {
        if (permArr[i] != ssize_t(i) && shapes[i] != 1) {
          return failure();
        }
      }
      op.getResult().replaceAllUsesWith(vec);
      return success();
    }
    return failure();
  }
};

namespace {

/// copy from VectorTransferOpTransforms.cpp
/// Returns the number of dims that aren't unit dims.
static int getReducedRank(ArrayRef<int64_t> shape) {
  return llvm::count_if(shape, [](int64_t dimSize) { return dimSize != 1; });
}

/// This is a copy with the same function in VectorTransferOpTransforms.cpp
/// Rewrites vector.constant_mask 'op' to drop non-scalable one dimensions.
/// before conversion:
/// %4 = vector.constant_mask [1, 1, 1, 1, 6] : vector<1x1x1x1x64xi1>
/// after conversion:
/// %4 = vector.constant_mask [6] : vector<64xi1>
static FailureOr<Value>
constMaskDropNonScalableUnitDims(PatternRewriter &rewriter, Location loc,
                                 vector::ConstantMaskOp constMaskOP) {

  ArrayRef<Attribute> maskDimSizes = constMaskOP.getMaskDimSizes().getValue();
  size_t numMaskOperands = maskDimSizes.size();
  if (numMaskOperands == 1)
    return failure();
  VectorType reducedType = trimNonScalableUnitDims(
      cast<VectorType>(constMaskOP->getResultTypes()[0]));
  auto origIndex =
      cast<IntegerAttr>(maskDimSizes[numMaskOperands - 1]).getInt();
  IntegerAttr maskIndexAttr = rewriter.getI64IntegerAttr(origIndex);
  SmallVector<Attribute> newMaskDimSizes;
  newMaskDimSizes.push_back(maskIndexAttr);
  return rewriter
      .create<vector::ConstantMaskOp>(loc, reducedType,
                                      rewriter.getArrayAttr(newMaskDimSizes))
      .getResult();
}

/// This is a copy with the same function in VectorTransferOpTransforms.cpp
static FailureOr<Value>
dropNonScalableUnitDimsForMask(PatternRewriter &rewriter, Location loc,
                               Value maskOp) {
  auto createMaskOp = maskOp.getDefiningOp<vector::CreateMaskOp>();
  auto constMaskOP = maskOp.getDefiningOp<vector::ConstantMaskOp>();
  if (createMaskOp) {
    FailureOr<Value> rankReducedCreateMask =
        createMaskDropNonScalableUnitDims(rewriter, loc, createMaskOp);
    if (failed(rankReducedCreateMask))
      return failure();
    return rankReducedCreateMask;
  } else if (constMaskOP) {
    FailureOr<Value> rankReducedConstMask =
        constMaskDropNonScalableUnitDims(rewriter, loc, constMaskOP);
    if (failed(rankReducedConstMask))
      return failure();
    return rankReducedConstMask;
  } else {
    return failure();
  }
}

/// Drop unit dims for shape_cast op, but if the mask has only one dim, do
/// nothing :
/// %0 = vector.constant_mask [1, 1, 1, 1, 6] : vector<1x1x1x1x64xi1>
/// %1 = vector.shape_cast %0 : vector<1x1x1x1x64xi1> to vector<64xi1>
/// %2 = op .. %1

/// after conversion:

/// %3 = vector.constant_mask [6] : vector<64xi1>
/// %4 = op .. %3
class ShapeCastDropUnitDimsForMultiDimVectorPattern
    : public OpRewritePattern<vector::ShapeCastOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::ShapeCastOp shapeCastOp,
                                PatternRewriter &rewriter) const override {
    auto loc = shapeCastOp.getLoc();
    Value dstVec = shapeCastOp.getResult();
    VectorType dstType = dyn_cast<VectorType>(dstVec.getType());
    Value srcVec = shapeCastOp.getSource();
    VectorType srcType = dyn_cast<VectorType>(srcVec.getType());
    if (!dstType || !srcType)
      return failure();
    if (dstType.getRank() != 1)
      return failure();
    if (getReducedRank(srcType.getShape()) > 1)
      return failure();

    auto reducedMask = dropNonScalableUnitDimsForMask(rewriter, loc, srcVec);
    if (failed(reducedMask))
      return failure();
    dstVec.replaceAllUsesWith(reducedMask.value());
    return success();
  }
};

/// ```mlir
/// %low, %high = arith.mulsi_extended %arg0, %zero: vector<1x64xi32>
///  ==>
/// %0 = vector.shape_cast %arg0 : vector<1x64xi32> to vector<64xi32>
/// %1 = vector.shape_cast %zero : vector<1x64xi32> to vector<64xi32>
/// %low, %high = arith.mulsi_extended %arg0, %zero: vector<64xi32>
/// %2 = vector.shape_cast %high : vector<64xi32> to vector<1x64xi32>
/// ```
template <typename MulExtendedOp>
struct DropUnitDimFromMulExtendedOp : public OpRewritePattern<MulExtendedOp> {
  using OpRewritePattern<MulExtendedOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(MulExtendedOp op,
                                PatternRewriter &rewriter) const override {

    auto resultLowType = dyn_cast<VectorType>(op.getLow().getType());
    auto resultHighType = dyn_cast<VectorType>(op.getHigh().getType());
    if (!resultLowType || !resultHighType || resultLowType.getRank() < 2)
      return failure();

    auto lhsType = dyn_cast<VectorType>(op.getLhs().getType());
    auto rhsType = dyn_cast<VectorType>(op.getRhs().getType());
    if (!lhsType || !rhsType || lhsType.getRank() < 2)
      return failure();

    bool hasUnitDim =
        llvm::any_of(lhsType.getShape(), [](int64_t dim) { return dim == 1; });
    if (!hasUnitDim)
      return rewriter.notifyMatchFailure(op, "No unit dimension to remove.");

    auto loc = op.getLoc();
    auto flattenType = [&](VectorType type) -> VectorType {
      SmallVector<int64_t> newShape;
      for (int64_t dim : type.getShape()) {
        if (dim != 1)
          newShape.push_back(dim);
      }
      return VectorType::get(newShape, type.getElementType());
    };

    Value flatLhs = rewriter.create<vector::ShapeCastOp>(
        loc, flattenType(lhsType), op.getLhs());
    Value flatRhs = rewriter.create<vector::ShapeCastOp>(
        loc, flattenType(rhsType), op.getRhs());

    auto newResultType = flattenType(resultLowType);
    auto newOp = rewriter.create<MulExtendedOp>(loc,
                                                newResultType, // low
                                                newResultType, // high
                                                flatLhs, flatRhs);

    Value newLow = rewriter.create<vector::ShapeCastOp>(loc, resultLowType,
                                                        newOp.getLow());
    Value newHigh = rewriter.create<vector::ShapeCastOp>(loc, resultHighType,
                                                         newOp.getHigh());

    rewriter.replaceOp(op, {newLow, newHigh});
    return success();
  }
};

/// Pattern to convert multi-dimensional create_mask operations to 1D and cast
/// back

/// Before:

///  %6 = vector.create_mask %c1, %0 : vector<1x64xi1>
///  %7 = vector.transfer_read %subview_1[%c0, %c0], %cst, %6
// {in_bounds = [true, true, true], permutation_map = affine_map<(d0, d1) -> (0,
// d0, d1)>} : memref<1x?xf32, strided<[255, 1], offset: ?>,
// #hivm.address_space<ub>>, vector<1x1x64xf32>

/// After conversion:

///  %6 = vector.create_mask %0 : vector<64xi1>
///  %7 = vector.shape_cast %6 : vector<64xi1> to vector<1x64xi1>
///  %8 = vector.transfer_read %subview_1[%c0, %c0], %cst, %7 {in_bounds =
///  [true, true, true], permutation_map = affine_map<(d0, d1) -> (0, d0, d1)>}
///  : memref<1x?xf32, strided<[255, 1], offset: ?>, #hivm.address_space<ub>>,
///  vector<1x1x64xf32>
/// Pattern to convert multi-dimensional create_mask operations to 1D and cast
/// back
/// Clamp a `create_mask` bound into `[0, extent]`.
///
/// `create_mask` clamps its own bound when it builds the mask, but a bound
/// that feeds arithmetic has to be clamped before it is used, or an
/// out-of-range value changes the result of that arithmetic rather than being
/// capped at the end.
static Value clampBoundToExtent(PatternRewriter &rewriter, Location loc,
                                Value bound, int64_t extent) {
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value cap = rewriter.create<arith::ConstantIndexOp>(loc, extent);
  bound = rewriter.create<arith::MaxSIOp>(loc, bound, zero);
  return rewriter.create<arith::MinSIOp>(loc, bound, cap);
}

/// Decide whether a mask with per-dim `bounds` over a vector of `shape` has an
/// active region that is a prefix of the row-major lane order, and if so which
/// dim decides the prefix length.
///
/// A lane at coordinate (c0, ..., cn-1) is active iff `cd < bounds[d]` for
/// every d.  That set is a row-major prefix exactly when the bounds look like
///
///     [1, ..., 1, b_k, extent_k+1, ..., extent_n-1]
///      ~~~~~~~~~   |   ~~~~~~~~~~~~~~~~~~~~~~~~~~~
///       pinned     |        fully covered
///                  `-- the only dim that may be partial or dynamic
///
/// because the active lanes are then exactly the first
/// `b_k * extent_k+1 * ... * extent_n-1` of them.  Any other shape *moves*
/// active lanes instead of truncating them, so no single prefix length
/// describes it: bounds [2, 16] over <2x32> activate lanes 0..15 and 32..47.
///
/// `bounds[d] == std::nullopt` marks a bound that is not a compile-time
/// constant.  A leading dim of extent 1 may still have such a bound: that dim
/// holds a single slice, so a non-empty mask pins its coordinate to 0 no matter
/// what the bound turns out to be, and an empty one is covered by the factor
/// the caller multiplies in.  A leading dim of larger extent needs a constant
/// 1, because only that proves its coordinate cannot advance.
///
/// Returns the pivot index, or nullopt when the region is not a prefix.
/// `ConvertConstantMaskTo1D` below checks the same condition directly on its
/// constant bounds; keep the two in step.
static std::optional<unsigned>
maskPrefixPivotDim(ArrayRef<std::optional<int64_t>> bounds,
                   ArrayRef<int64_t> shape) {
  // A bound that activates nothing empties the mask, which is the empty
  // prefix.  Report it as the pivot so the length computed from it works out
  // to zero.
  for (unsigned d = 0; d < bounds.size(); ++d)
    if (bounds[d] && *bounds[d] <= 0)
      return d;

  unsigned pivot = 0;
  while (pivot < bounds.size() &&
         (shape[pivot] == 1 || (bounds[pivot] && *bounds[pivot] == 1)))
    ++pivot;
  // Every bound is 1: a single active lane, the prefix of length 1.
  if (pivot == bounds.size())
    return bounds.size() - 1;

  // Everything inside the pivot must be covered in full, or the pivot's
  // coordinate would not advance the lane index contiguously.
  for (unsigned d = pivot + 1; d < bounds.size(); ++d)
    if (!bounds[d] || *bounds[d] < shape[d])
      return std::nullopt;
  return pivot;
}

struct ConvertCreateMaskTo1D : public OpRewritePattern<vector::CreateMaskOp> {
  using OpRewritePattern<vector::CreateMaskOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::CreateMaskOp op,
                                PatternRewriter &rewriter) const override {
    auto maskType = dyn_cast<VectorType>(op.getType());
    if (!maskType || maskType.getRank() <= 1)
      return failure();
    Location loc = op.getLoc();
    auto shape = maskType.getShape();
    if (op->getNumOperands() != shape.size())
      return failure();

    // Flattening to a 1-D `create_mask` only keeps the active lanes in place
    // when the active region is a row-major prefix; `maskPrefixPivotDim`
    // decides that and names the dim whose bound sets the prefix length.
    //
    // TODO: a mask with two dynamic bounds on dims of extent > 1, or a
    // constant inner bound that does not cover its dim, stays
    // multi-dimensional.  Proving those a prefix needs a runtime comparison
    // rather than a static check.
    SmallVector<std::optional<int64_t>> bounds;
    bounds.reserve(shape.size());
    for (Value bound : op->getOperands()) {
      APInt constBound;
      bounds.push_back(matchPattern(bound, m_ConstantInt(&constBound))
                           ? std::optional<int64_t>(constBound.getSExtValue())
                           : std::nullopt);
    }
    std::optional<unsigned> pivot = maskPrefixPivotDim(bounds, shape);
    if (!pivot)
      return rewriter.notifyMatchFailure(
          op, "multi-dim mask active region is not a row-major prefix");

    // The dims inside the pivot are fully covered, so each step of the pivot's
    // coordinate advances the lane index by their combined extent.
    int64_t innerExtent = 1;
    for (unsigned d = *pivot + 1; d < shape.size(); ++d)
      innerExtent *= shape[d];

    // The pivot's bound has to be capped at the pivot dim's own extent.
    // `create_mask` does cap the bound it is handed, but only against the
    // length of the vector it builds, and after flattening that length is the
    // product of every extent rather than the pivot dim's extent.  A bound
    // between the two -- say 100 on the pivot dim of a <2x64xi1> mask, whose
    // flat length is 128 -- would activate lanes that the multi-dim mask
    // leaves inactive.  Capping also keeps the multiply below from scaling an
    // out-of-range bound into a different range.
    Value totalSize = op->getOperand(*pivot);
    if (std::optional<int64_t> constBound = bounds[*pivot]) {
      // Capping a constant needs no arithmetic, so an in-range bound (the
      // common case) reuses the operand and leaves the IR as it was.
      if (*constBound > shape[*pivot])
        totalSize = rewriter.create<arith::ConstantIndexOp>(loc, shape[*pivot]);
    } else {
      totalSize = clampBoundToExtent(rewriter, loc, totalSize, shape[*pivot]);
    }
    if (innerExtent != 1) {
      Value scale = rewriter.create<arith::ConstantIndexOp>(loc, innerExtent);
      totalSize = rewriter.create<arith::MulIOp>(loc, totalSize, scale);
    }

    // A leading dim of extent 1 contributes a factor of 1 once its bound
    // activates that single slice, and 0 when it does not.  Only a dynamic
    // bound needs the factor emitted: a constant one is known to activate the
    // slice, since the pivot walk above already returned for every bound that
    // activates nothing.  Clamping to the extent first is what keeps a bound
    // of, say, 5 on a unit dim from scaling the length instead of contributing
    // a plain 1.
    for (unsigned d = 0; d < *pivot; ++d) {
      if (bounds[d])
        continue;
      Value factor =
          clampBoundToExtent(rewriter, loc, op->getOperand(d), shape[d]);
      totalSize = rewriter.create<arith::MulIOp>(loc, totalSize, factor);
    }

    int64_t returnTotalElements = maskType.getNumElements();
    VectorType flatMaskType =
        VectorType::get({returnTotalElements}, rewriter.getI1Type());
    // create the 1D mask with a single operand
    Value flatMask = rewriter.create<vector::CreateMaskOp>(
        loc, flatMaskType, ValueRange{totalSize});
    // cast back to original shape so consumers get the right shape
    Value originalShapeMask =
        rewriter.create<vector::ShapeCastOp>(loc, maskType, flatMask);

    rewriter.replaceOp(op, originalShapeMask);
    return success();
  }
};
struct ConvertConstantMaskTo1D
    : public OpRewritePattern<vector::ConstantMaskOp> {
  using OpRewritePattern<vector::ConstantMaskOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::ConstantMaskOp op,
                                PatternRewriter &rewriter) const override {
    auto maskType = dyn_cast<VectorType>(op.getType());
    if (!maskType || maskType.getRank() <= 1)
      return failure();
    Location loc = op.getLoc();
    // get the mask dimension sizes attribute
    auto maskDimSizesAttr = op.getMaskDimSizes();
    if (!maskDimSizesAttr)
      return failure();
    auto shape = maskType.getShape();
    if (maskDimSizesAttr.size() != shape.size())
      return failure();

    SmallVector<int64_t> maskBounds;
    for (Attribute attr : maskDimSizesAttr.getValue()) {
      auto intAttr = mlir::dyn_cast<IntegerAttr>(attr);
      if (!intAttr)
        return failure();
      maskBounds.push_back(
          static_cast<int64_t>(intAttr.getValue().getZExtValue()));
    }

    // Flattening a multi-dim mask to `constant_mask [N]` (a prefix of N true
    // lanes) is only valid when the active region really is a prefix of the
    // row-major lane order.  That holds iff every dim that keeps more than
    // one active slice has all of its inner dims fully active:
    //
    //   mask [2, 32] on <2x32>  -> lanes 0..63   true   (prefix, OK)
    //   mask [1, 16] on <2x32>  -> lanes 0..15   true   (prefix, OK)
    //   mask [2, 16] on <2x32>  -> [T16, F16, T16, F16] (NOT a prefix)
    //
    // Multiplying the bounds of a non-prefix mask (2 * 16 = 32 ->
    // `constant_mask [32]`) keeps the active lane *count* but moves the
    // active lane *positions*: lanes 16..31 flipped to true and 32..47 to
    // false.  Bail out instead of silently changing semantics; the mask then
    // stays multi-dimensional for the consumer to handle.
    //
    // This is the same condition `maskPrefixPivotDim` above states for
    // `create_mask`, phrased directly on the constant bounds; keep the two in
    // step.  It is deliberately not routed through that helper: the helper
    // also accepts a zero bound behind a partial one (bounds [2, 0]), which
    // this check rejects, and widening the constant path is out of scope here.
    for (int64_t d = 0; d < static_cast<int64_t>(shape.size()); ++d) {
      if (maskBounds[d] <= 1)
        continue;
      for (int64_t inner = d + 1; inner < static_cast<int64_t>(shape.size());
           ++inner) {
        if (maskBounds[inner] != shape[inner])
          return rewriter.notifyMatchFailure(
              op, "multi-dim mask active region is not a row-major prefix");
      }
    }

    // The active region is a prefix, so its length is simply the product of
    // the per-dim bounds.
    int64_t returnTotalElements = maskType.getNumElements();
    int64_t activeLanes = 1;
    for (int64_t d = 0; d < static_cast<int64_t>(shape.size()); ++d)
      activeLanes *= maskBounds[d];

    // create 1D mask type (flat)
    VectorType flatMaskType =
        VectorType::get({returnTotalElements}, rewriter.getI1Type());
    auto flatMaskDimSizesAttr = rewriter.getI64ArrayAttr({activeLanes});
    // create the 1D constant_mask and cast back to original shape
    Value flatMask = rewriter.create<vector::ConstantMaskOp>(
        loc, flatMaskType, flatMaskDimSizesAttr);
    Value originalShapeMask =
        rewriter.create<vector::ShapeCastOp>(loc, maskType, flatMask);
    rewriter.replaceOp(op, originalShapeMask);
    return success();
  }
};

struct FixBitTypeBroadcastTransferReadPattern
    : public OpRewritePattern<vector::TransferReadOp> {
  using OpRewritePattern<vector::TransferReadOp>::OpRewritePattern;

  // Rewrites:
  //   %r = vector.transfer_read %src[...], %pad, %mask
  //       {permutation_map = <with broadcast>}
  //       : tensor<...xi1>, vector<...xi1>
  // into:
  //   %read   = vector.transfer_read %src[...], %pad, %mask
  //             {in_bounds = <preserved from source>}
  //             : tensor<...xi1>, vector<...xi1>  // broadcast dims -> 1
  //   %one    = arith.constant dense<1.0> : vector<...xf16>
  //   %zero0  = arith.constant dense<0.0> : vector<...xf16>
  //   %sel    = arith.select %read, %one, %zero0 : vector<...xf16>
  //   %bcast  = vector.broadcast %sel : vector<...xf16> to vector<...xf16>
  //   %zero   = arith.constant dense<0.0> : vector<...xf16>
  //   %r      = arith.cmpf une %bcast, %zero : vector<...xf16> ->
  //   vector<...xi1>
  LogicalResult matchAndRewrite(vector::TransferReadOp op,
                                PatternRewriter &rewriter) const override {
    // Skip transfer_reads inside vector.mask 鈥?replacing a single op with
    // a chain would break the mask (which requires exactly one body op).
    if (isa<vector::MaskOp>(op->getParentOp()))
      return failure();
    auto resultVecType = op.getVectorType();
    auto elemType = resultVecType.getElementType();
    auto intTy = dyn_cast<IntegerType>(elemType);
    if (!intTy || intTy.getIntOrFloatBitWidth() > 1)
      return failure();

    auto map = op.getPermutationMap();
    if (map.isEmpty())
      return failure();

    auto rank = resultVecType.getRank();

    SmallVector<bool> isNonBroadcastDim(rank, false);
    for (auto [idx, expr] : llvm::enumerate(map.getResults()))
      if (isa<AffineDimExpr>(expr))
        isNonBroadcastDim[idx] = true;

    // Only match if a broadcast dim has actual size > 1.
    auto hasActualBroadcast = llvm::any_of(
        llvm::seq<int>(0, rank), [&isNonBroadcastDim, &resultVecType](auto i) {
          return !isNonBroadcastDim[i] && resultVecType.getDimSize(i) > 1;
        });
    if (!hasActualBroadcast)
      return failure();

    // Don't transform if the target f16 vector exceeds the hardware
    // broadcast limit (VL_BITS / 16 bits per element).
    if (!ShapedType::isDynamic(resultVecType.getNumElements()) &&
        resultVecType.getNumElements() * 16 > hivm::util::VL_BITS)
      return failure();

    SmallVector<int64_t> intermediateShape(rank, 1);
    for (int64_t i = 0; i < rank; i++)
      if (isNonBroadcastDim[i])
        intermediateShape[i] = resultVecType.getDimSize(i);

    auto intermediateVecType = VectorType::get(intermediateShape, elemType);
    auto intermediateVecTypeF16 =
        VectorType::get(intermediateShape, rewriter.getF16Type());
    auto targetVecTypeF16 =
        VectorType::get(resultVecType.getShape(), rewriter.getF16Type());

    auto read = rewriter.create<vector::TransferReadOp>(
        op.getLoc(), intermediateVecType, op.getSource(), op.getIndices(), map,
        op.getPadding(), op.getMask(), op.getInBoundsAttr());

    auto oneVec = rewriter.create<arith::ConstantOp>(
        op.getLoc(), intermediateVecTypeF16,
        DenseElementsAttr::get(
            intermediateVecTypeF16,
            rewriter.getFloatAttr(rewriter.getF16Type(), 1.0)));
    auto zeroVec = rewriter.create<arith::ConstantOp>(
        op.getLoc(), intermediateVecTypeF16,
        rewriter.getZeroAttr(intermediateVecTypeF16));

    auto sel =
        rewriter.create<arith::SelectOp>(op.getLoc(), read, oneVec, zeroVec);

    auto bcast = rewriter.create<vector::BroadcastOp>(op.getLoc(),
                                                      targetVecTypeF16, sel);

    auto zero = rewriter.create<arith::ConstantOp>(
        op.getLoc(), targetVecTypeF16, rewriter.getZeroAttr(targetVecTypeF16));

    auto cmp = rewriter.create<arith::CmpFOp>(
        op.getLoc(), arith::CmpFPredicate::UNE, bcast, zero);

    rewriter.replaceOp(op, cmp);
    return success();
  }
};

// Lower the whole mask before normalizing its read: a vector.mask region may
// contain only one operation, whereas gather lowering creates several.
struct LowerMaskedTransferReadPattern
    : public OpRewritePattern<vector::MaskOp> {
  using OpRewritePattern<vector::MaskOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::MaskOp maskOp,
                                PatternRewriter &rewriter) const override {
    auto readOp =
        dyn_cast_or_null<vector::TransferReadOp>(maskOp.getMaskableOp());
    if (!readOp)
      return failure();
    // The transfer-to-gather pattern does not add a source-bounds predicate.
    // Leave potentially out-of-bounds reads masked until that is supported.
    if (readOp.hasOutOfBoundsDim())
      return rewriter.notifyMatchFailure(maskOp,
                                         "requires an in-bounds transfer_read");

    Value outerMask = maskOp.getMask();
    Value innerMask = readOp.getMask();
    Value resultPadding = readOp.getPadding();
    Value passthru = maskOp.getPassthru();
    auto fallbackSelects = analyzeFallbackSelects(maskOp, readOp, rewriter);
    if (failed(fallbackSelects))
      return failure();
    auto [needsPaddingSelect, needsResultSelect] = *fallbackSelects;

    auto resultMask =
        getOrCreateAccessMask(maskOp.getLoc(), outerMask, innerMask, rewriter);
    if (failed(resultMask))
      return failure();

    if (passthru)
      resultPadding = rewriter.create<arith::ConstantOp>(
          maskOp.getLoc(), rewriter.getZeroAttr(resultPadding.getType()));

    Value result = rewriter.create<vector::TransferReadOp>(
        maskOp.getLoc(), readOp.getVectorType(), readOp.getSource(),
        readOp.getIndices(), readOp.getPermutationMap(), resultPadding,
        *resultMask, readOp.getInBounds());

    // If no outer select is needed, no padding select is needed either.
    // But padding select also requires the outer select to preserve passthru
    // in outer-inactive lanes. Therefore, only needsResultSelect is checked
    if (needsResultSelect)
      selectReadFallbacks(maskOp, readOp, result, needsPaddingSelect, rewriter);
    rewriter.replaceOp(maskOp, result);

    return success();
  }

private:
  static FailureOr<std::pair<bool, bool>>
  analyzeFallbackSelects(vector::MaskOp maskOp, vector::TransferReadOp readOp,
                         PatternRewriter &rewriter) {
    Value outerMask = maskOp.getMask();
    Value innerMask = readOp.getMask();
    Value passthru = maskOp.getPassthru();
    bool needsPaddingSelect = false;
    if (passthru && innerMask &&
        !isConstantZero(readOp.getPadding(), rewriter)) {
      if (!outerMask.getDefiningOp<vector::ConstantMaskOp>() ||
          !innerMask.getDefiningOp<vector::ConstantMaskOp>())
        return failure();
      needsPaddingSelect = hasInnerDisabledLanes(outerMask, innerMask);
    }
    bool needsResultSelect =
        passthru && (!isConstantZero(passthru, rewriter) || needsPaddingSelect);
    if (needsResultSelect &&
        (!outerMask.getDefiningOp<vector::ConstantMaskOp>() ||
         cast<VectorType>(outerMask.getType()).isScalable() ||
         readOp.getVectorType().isScalable()))
      return rewriter.notifyMatchFailure(
          maskOp, "requires fixed-size constant masks for fallback selection");
    return std::make_pair(needsPaddingSelect, needsResultSelect);
  }

  static FailureOr<Value> getOrCreateAccessMask(Location loc, Value outerMask,
                                                Value innerMask,
                                                PatternRewriter &rewriter) {
    if (!innerMask)
      return outerMask;
    auto outer = outerMask.getDefiningOp<vector::ConstantMaskOp>();
    auto inner = innerMask.getDefiningOp<vector::ConstantMaskOp>();
    if (!outer || !inner || outerMask.getType() != innerMask.getType() ||
        outer.getVectorType().isScalable())
      return failure();

    auto intersection = llvm::map_to_vector(
        llvm::zip(outer.getMaskDimSizes(), inner.getMaskDimSizes()),
        [](auto bounds) {
          auto [outerBound, innerBound] = bounds;
          return std::min(cast<IntegerAttr>(outerBound).getInt(),
                          cast<IntegerAttr>(innerBound).getInt());
        });
    return rewriter
        .create<vector::ConstantMaskOp>(loc,
                                        cast<VectorType>(outerMask.getType()),
                                        rewriter.getI64ArrayAttr(intersection))
        .getResult();
  }

  // transfer_read masks describe source elements before permutation, whereas
  // arith.select masks describe result elements. Reorder the mask bounds and
  // expand them across broadcast dimensions, keeping empty masks empty. Then
  // flatten the mask without changing which result elements are enabled.
  static Value createResultMask(vector::TransferReadOp readOp, Value mask,
                                PatternRewriter &rewriter) {
    auto constantMask = mask.getDefiningOp<vector::ConstantMaskOp>();
    auto bounds = llvm::map_to_vector(
        constantMask.getMaskDimSizes(),
        [](Attribute bound) { return cast<IntegerAttr>(bound).getInt(); });
    auto map = compressUnusedDims(readOp.getPermutationMap());
    auto resultBounds = map.compose(bounds);
    auto resultType = readOp.getVectorType();
    if (llvm::is_contained(bounds, 0)) {
      resultBounds.assign(resultBounds.size(), 0);
    } else {
      // A zero expression denotes broadcast, not an empty mask dimension.
      // Repeat the source mask across the full size of that result dimension.
      for (auto [dim, expr] : llvm::enumerate(map.getResults()))
        if (isa<AffineConstantExpr>(expr))
          resultBounds[dim] = resultType.getDimSize(dim);
    }
    auto maskType = resultType.clone(rewriter.getI1Type());
    Value resultMask = rewriter.create<vector::ConstantMaskOp>(
        readOp.getLoc(), maskType, rewriter.getI64ArrayAttr(resultBounds));
    auto flatType =
        VectorType::get({resultType.getNumElements()}, rewriter.getI1Type());
    return rewriter.create<vector::ShapeCastOp>(readOp.getLoc(), flatType,
                                                resultMask);
  }

  // The access predicate is (outer && inner), but the fallback values are
  // independent: inner-disabled active lanes get padding, outer-disabled
  // lanes get the outer passthru. Restore them after the zero-filled read,
  // retaining the zero fallback required by gather lowering.
  static void selectReadFallbacks(vector::MaskOp maskOp,
                                  vector::TransferReadOp readOp, Value &read,
                                  bool needsPaddingSelect,
                                  PatternRewriter &rewriter) {
    auto loc = maskOp.getLoc();
    auto resultType = readOp.getVectorType();
    auto flatType = VectorType::get({resultType.getNumElements()},
                                    resultType.getElementType());
    Value flatRead = rewriter.create<vector::ShapeCastOp>(loc, flatType, read);
    if (needsPaddingSelect) {
      Value padding = rewriter.create<vector::BroadcastOp>(loc, flatType,
                                                           readOp.getPadding());
      Value innerMask = createResultMask(readOp, readOp.getMask(), rewriter);
      flatRead =
          rewriter.create<arith::SelectOp>(loc, innerMask, flatRead, padding);
    }
    Value outerMask = createResultMask(readOp, maskOp.getMask(), rewriter);
    Value passthru = rewriter.create<vector::ShapeCastOp>(loc, flatType,
                                                          maskOp.getPassthru());
    Value result =
        rewriter.create<arith::SelectOp>(loc, outerMask, flatRead, passthru);
    read = rewriter.create<vector::ShapeCastOp>(loc, resultType, result);
  }

  // Padding is needed where outer is true and inner is false: the inner
  // rectangle has a smaller bound in at least one dimension.
  static bool hasInnerDisabledLanes(Value outer, Value inner) {
    auto outerMask = outer.getDefiningOp<vector::ConstantMaskOp>();
    auto innerMask = inner.getDefiningOp<vector::ConstantMaskOp>();
    for (auto [outerBound, innerBound] :
         llvm::zip(outerMask.getMaskDimSizes(), innerMask.getMaskDimSizes()))
      if (cast<IntegerAttr>(outerBound).getInt() >
          cast<IntegerAttr>(innerBound).getInt())
        return true;
    return false;
  }

  static bool isConstantZero(Value value, PatternRewriter &rewriter) {
    Attribute constant;
    return matchPattern(value, m_Constant(&constant)) &&
           constant == rewriter.getZeroAttr(value.getType());
  }
};

class TransferReadToGatheringLoadPattern
    : public OpRewritePattern<vector::TransferReadOp> {
  using OpRewritePattern::OpRewritePattern;

  /// Read packed i1 values through a byte alias when every addressed bit is
  /// the low bit of its byte. There is no native i1 gather.
  LogicalResult rewriteByteAlignedI1Read(vector::TransferReadOp read,
                                         PatternRewriter &rewriter,
                                         MemRefType memrefType,
                                         int64_t bitStride) const {
    auto vecType = read.getVectorType();
    auto memorySpace = memrefType.getMemorySpace();
    SmallVector<int64_t> sourceStrides;
    int64_t bitOffset;
    // The offset must be statically byte-aligned to select the low bit.
    if (!memrefType.hasStaticShape() ||
        failed(getStridesAndOffset(memrefType, sourceStrides, bitOffset)) ||
        ShapedType::isDynamic(bitOffset) || bitOffset < 0 ||
        bitOffset % BITS_PER_BYTE != 0 || bitStride % BITS_PER_BYTE != 0 ||
        memorySpace != hivm::AddressSpaceAttr::get(rewriter.getContext(),
                                                   hivm::AddressSpace::UB) ||
        !matchPattern(read.getPadding(), m_Zero()) ||
        isa<vector::MaskOp>(read->getParentOp()))
      return rewriter.notifyMatchFailure(
          read, "requires a byte-aligned UB view and false padding outside "
                "vector.mask");

    int64_t byteStride = bitStride / BITS_PER_BYTE;
    int64_t numElements = memrefType.getDimSize(0);
    int64_t numLanes = vecType.getNumElements();
    // The B8 gather path uses a single register of unsigned i16 indices here.
    // Bounding the byte view as well also keeps its size arithmetic in range.
    if (numElements == 0 || numLanes > VL_B16 ||
        std::max(numElements, numLanes) - 1 >
            std::numeric_limits<uint16_t>::max() / byteStride)
      return rewriter.notifyMatchFailure(read,
                                         "exceeds B8 gather index limits");

    int64_t byteOffset = bitOffset / BITS_PER_BYTE;
    int64_t byteSpan = (numElements - 1) * byteStride + 1;

    Location loc = read.getLoc();
    auto i8Type = rewriter.getI8Type();
    Value ptr = rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(
        loc, read.getSource());
    Value addr =
        rewriter.create<arith::IndexCastUIOp>(loc, rewriter.getI64Type(), ptr);
    // pointer_cast's LLVM lowering requires a contiguous descriptor. The
    // subview applies the original offset and stride in bytes to that alias.
    auto storageType = MemRefType::get({byteOffset + byteSpan}, i8Type,
                                       AffineMap(), memorySpace);
    Value storage =
        rewriter.create<hivm::PointerCastOp>(loc, storageType, addr);
    Value bytes = rewriter.create<memref::SubViewOp>(
        loc, storage, ArrayRef<int64_t>{byteOffset},
        ArrayRef<int64_t>{numElements}, ArrayRef<int64_t>{byteStride});
    auto byteVecType = vecType.clone(i8Type);
    Value zero =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getI8IntegerAttr(0));
    Value loaded = rewriter.create<vector::TransferReadOp>(
        loc, byteVecType, bytes, read.getIndices(), read.getPermutationMap(),
        zero, read.getMask(), read.getInBoundsAttr());
    Value one = rewriter.create<arith::ConstantOp>(
        loc, byteVecType,
        DenseElementsAttr::get(byteVecType, rewriter.getI8IntegerAttr(1)));
    Value lowBit = rewriter.create<arith::AndIOp>(loc, loaded, one);
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(read, arith::CmpIPredicate::eq,
                                               lowBit, one);
    return success();
  }

  /// Decide whether `readop` can be rewritten as a gather and, if so, collect
  /// what the rewrite needs: the source and destination types, the physical
  /// `strides`, and the mask description (`isFullMask`, `constantMaskBounds`).
  ///
  /// None of the `analyze*` helpers creates IR, so each one is free to bail
  /// out -- see `matchAndRewrite` for why every rejecting check has to run
  /// before the first `rewriter.create`.
  LogicalResult analyzeTransferRead(vector::TransferReadOp readop,
                                    PatternRewriter &rewriter,
                                    AffineMap &permMap, MemRefType &memrefType,
                                    VectorType &destType, bool &isFullMask,
                                    SmallVector<int64_t, 4> &constantMaskBounds,
                                    SmallVector<int64_t, 4> &strides) const {
    // check the permutation map
    if (!permMap.isPermutation())
      return rewriter.notifyMatchFailure(readop, "unsupported permutation map");

    // Broadcasts are handled by the existing broadcast lowering.
    if (permMap.isConstant())
      return failure();

    memrefType = dyn_cast<MemRefType>(readop.getSource().getType());
    if (!memrefType || !memrefType.hasRank())
      return failure();
    destType = dyn_cast<VectorType>(readop.getResult().getType());
    if (!destType || !destType.hasStaticShape())
      return failure();

    if (permMap.isIdentity()) {
      if (failed(analyzeIdentityLayout(readop, memrefType, destType, strides)))
        return failure();
      return analyzeIdentityMask(readop, memrefType, isFullMask,
                                 constantMaskBounds);
    }

    return analyzePermutedRead(readop, permMap, memrefType, isFullMask,
                               constantMaskBounds, strides);
  }

  /// Identity path, layout half: accept only a read whose tile is laid out
  /// with a gap, which is what makes a contiguous load wrong, and fill in
  /// `strides`.
  LogicalResult analyzeIdentityLayout(vector::TransferReadOp readop,
                                      MemRefType memrefType,
                                      VectorType destType,
                                      SmallVector<int64_t, 4> &strides) const {
    // Out-of-bounds reads need the transfer_read padding semantics, which
    // the gather path does not reproduce for partially in-bounds dims.
    if (readop.hasOutOfBoundsDim())
      return failure();
    int64_t offset;
    if (failed(getStridesAndOffset(memrefType, strides, offset)))
      return failure();
    // A negative or dynamic stride cannot be turned into a static index
    // vector.
    if (llvm::any_of(strides, [](int64_t stride) {
          return ShapedType::isDynamic(stride) || stride < 1;
        }))
      return failure();

    int64_t rank = memrefType.getRank();
    if (rank == 1) {
      // For a 1-D view, unit stride is contiguous even with a dynamic
      // extent, so only a real stride needs the gather path.
      if (memrefType.getDimSize(0) == 1 || strides.front() <= 1)
        return failure();
      return success();
    }

    // For rank > 1 the index vector is materialized from the static
    // extents, so every dim must be static.
    if (!memrefType.hasStaticShape())
      return failure();
    if (memrefType.getNumElements() == 1)
      return failure();
    // Detect whether the *tile being read* is densely packed.  Contiguity
    // follows the tile extents, not the source extents: reading
    // vector<2x32> out of memref<2x64, strided<[32, 1]>> touches lanes
    // 0..63 and is contiguous, while the same tile out of a packed
    // memref<2x64> (strides [64, 1]) touches 0..31 and 64..95 and is not.
    // Note: identity permutation alone does not imply contiguity, and
    // checking only the innermost stride is not enough either.
    //
    // A dim whose tile extent is 1 is never stepped through, so its source
    // stride cannot separate anything and must not be compared: reading
    // vector<1x32> out of memref<2x64> touches 0..31 and is contiguous even
    // though the row stride 64 does not match. Its extent still multiplies
    // into `expectedStride` (by one), keeping the accumulated inner size right.
    auto tileShape = destType.getShape();
    bool isPacked = true;
    int64_t expectedStride = 1;
    for (int64_t d = rank - 1; d >= 0; --d) {
      if (tileShape[d] != 1 && strides[d] != expectedStride) {
        isPacked = false;
        break;
      }
      expectedStride *= tileShape[d];
    }
    if (isPacked)
      return failure();

    return success();
  }

  /// Identity path, mask half: classify the mask as full, or record its
  /// per-dim bounds in `constantMaskBounds`.
  LogicalResult
  analyzeIdentityMask(vector::TransferReadOp readop, MemRefType memrefType,
                      bool &isFullMask,
                      SmallVector<int64_t, 4> &constantMaskBounds) const {
    isFullMask = true;
    if (auto mask = readop.getMask()) {
      auto constantMask = mask.getDefiningOp<vector::ConstantMaskOp>();
      if (!constantMask) {
        // A non-constant mask cannot be flattened per lane at compile time.
        // A rank-1 mask, however, already matches the flattened gather lane
        // order and is reused as-is by the rewrite, so it needs no
        // flattening (dynamic tail masks from loop peeling hit this path).
        //
        // FIXME: a multi-dim runtime mask on a strided source is not
        // supported.  Rejecting it here falls back to the contiguous
        // VFLoad, which loses the stride semantics -- a match failure is
        // not a correctness guarantee.  A stride-aware runtime mask path is
        // needed; this is a pre-existing gap, not a regression.
        if (cast<VectorType>(mask.getType()).getRank() != 1)
          return failure();
      } else if (!constantMask.isAllOnesMask()) {
        // Keep inactive indices zero, as on the existing constant-mask path,
        // so that a large stride does not overflow unused gather indices.
        for (auto v : constantMask.getMaskDimSizes())
          constantMaskBounds.push_back(
              cast<IntegerAttr>(v).getValue().getSExtValue());
        // `computeGatherIndicesAndMasks` indexes `constantMaskBounds` with
        // the source dim, so a mask that does not cover every dim would read
        // out of bounds.
        if (constantMaskBounds.size() !=
            static_cast<size_t>(memrefType.getRank()))
          return failure();
        isFullMask = false;
      }
    }
    return success();
  }

  /// Permuted (transposing) path: check the shape and the mask, fill in
  /// `strides`, and decline a transpose whose permuted dims are masked down
  /// to a single element, which needs no gather.
  LogicalResult analyzePermutedRead(vector::TransferReadOp readop,
                                    AffineMap permMap, MemRefType memrefType,
                                    bool &isFullMask,
                                    SmallVector<int64_t, 4> &constantMaskBounds,
                                    SmallVector<int64_t, 4> &strides) const {
    // must have static shape
    // dynamic shape size is represented by a large negative number
    auto shape = memrefType.getShape();
    for (auto dim : shape) {
      if (dim < 1) {
        return failure();
      }
    }
    // make sure the mask is a vector.constant_mask or a full mask
    // (we currently cannot handle non-constant mask because we cannot
    // apply inverse affine transform to them for now.)
    auto originalMask = readop.getMask();
    isFullMask = !originalMask;
    if (originalMask) {
      auto constMask = originalMask.getDefiningOp<vector::ConstantMaskOp>();
      if (!constMask)
        return failure();
      isFullMask = constMask.isAllOnesMask();
      if (!isFullMask)
        for (Attribute bound : constMask.getMaskDimSizes())
          constantMaskBounds.push_back(cast<IntegerAttr>(bound).getInt());
    }
    // Extract physical strides from both strided and affine layouts.
    int64_t offset;
    if (failed(getStridesAndOffset(memrefType, strides, offset)) ||
        llvm::any_of(strides, [](int64_t stride) { return stride < 1; }))
      return failure();

    // if transpose dim with 1 mask value
    // no need to change transfer_read to gather
    bool permDimWithOneMask = true;
    if (!constantMaskBounds.empty()) {
      for (unsigned int i = 0; i < permMap.getNumResults(); i++) {
        unsigned int targetDim = permMap.getDimPosition(i);
        if (i != targetDim) {
          if (constantMaskBounds[i] != 1 ||
              constantMaskBounds[targetDim] != 1) {
            permDimWithOneMask = false;
            break;
          }
        }
      }
      if (permDimWithOneMask)
        return failure();
    }

    return success();
  }

  void computeGatherIndicesAndMasks(
      vector::TransferReadOp readop, AffineMap permMap, MemRefType memrefType,
      VectorType destType, SmallVector<int64_t, 4> &strides, bool &isFullMask,
      SmallVector<int64_t, 4> &constantMaskBounds,
      SmallVector<APInt, 0> &gatherIndices, SmallVector<bool, 0> &gatherMasks,
      int64_t &firstEnabledBit, int64_t &lastEnabledBit,
      int64_t &firstDisabledBit, int64_t &lastDisabledBit,
      int64_t &totalDestSize, bool &indexOverflow) const {
    // try to find all gather indices
    // we need to look at the result vector type to find the range
    // for all the source dimensions
    auto destShape = destType.getShape();
    for (unsigned i = 0; i < destShape.size(); ++i)
      totalDestSize *= destShape[i];

    // permMap maps the memref index space onto the result vector index space,
    // so recovering the memref indices of a result element requires the
    // *inverse* map. For a 2-D transpose they're the same, but not for a
    // 3-D one, like (d0, d1, d2) -> (d1, d2, d0)
    AffineMap invPermMap = inversePermutation(permMap);
    if (!invPermMap)
      llvm::report_fatal_error("expected an invertible permutation map");

    unsigned elementBitWidth = memrefType.getElementTypeBitWidth();
    SmallVector<int64_t, 0> composeIndices(destShape.size(), 0);
    gatherIndices.reserve(totalDestSize);

    // also prepare to convert the masks
    gatherMasks.reserve(totalDestSize);

    composeIndices.back() = -1; // cancel out the first +1
    for (int64_t i = 0; i < totalDestSize; ++i) {
      composeIndices.back() += 1;
      for (unsigned dim = destShape.size() - 1; dim >= 1; dim--) {
        if (composeIndices[dim] < destShape[dim])
          break;
        composeIndices[dim] = 0;
        composeIndices[dim - 1] += 1;
      }

      auto composeResult = invPermMap.compose(composeIndices);
      if (composeResult.size() != strides.size())
        llvm::report_fatal_error("Unexpected dimension mismatch");

      bool isEnabled = true;
      // check if this index is masked off
      if (!isFullMask) {
        for (unsigned dim = 0; dim < composeResult.size(); ++dim) {
          if (composeResult[dim] >= constantMaskBounds[dim]) {
            isEnabled = false;
            break;
          }
        }
        gatherMasks.push_back(isEnabled);
        if (isEnabled) {
          lastEnabledBit = i;
          if (firstEnabledBit == -1)
            firstEnabledBit = i;
        } else {
          lastDisabledBit = i;
          if (firstDisabledBit == -1)
            firstDisabledBit = i;
        }
      }
      // compute the gather index
      // we only compute it when the mask enables this element
      // because large strides can make the index overflow
      //
      // The zeroed tail must stay: a masked-off lane often maps to a
      // coordinate outside the source (that is what the mask is for -- see
      // @transpose_2d_outlined_vf_0 in normalize_vector.mlir, where 112 of 128
      // lanes are out of a 16x1 source), so computing its "real" index would
      // address past the end of the memref.
      //
      // The flat tail this leaves is not a staircase, which used to make the
      // index constant unlowerable.  `ConstantOpToHivmSegmentedVCILowering`
      // now fits its closed form to the active prefix and writes the tail back
      // with a prefix predicate, so the convention is honoured on the consumer
      // side (see `emitActivePrefixSelect` in ArithToHIVMAVE.cpp).
      int64_t index = 0;
      if (isFullMask || isEnabled) {
        for (unsigned dim = 0; dim < strides.size(); ++dim)
          index += composeResult[dim] * strides[dim];
      }
      if (elementBitWidth == 8) {
        gatherIndices.push_back(APInt(16, index));
      } else {
        gatherIndices.push_back(APInt(elementBitWidth, index));
      }
      if (elementBitWidth == 8 || elementBitWidth == 16) {
        if (index > (int64_t)APInt::getMaxValue(16).getZExtValue())
          indexOverflow = true;
      }
    }
    if (!isFullMask && lastDisabledBit == -1)
      isFullMask = true;
  }

  SmallVector<Value, 2> createIndexVector(vector::TransferReadOp readop,
                                          PatternRewriter &rewriter,
                                          MemRefType memrefType,
                                          SmallVector<APInt, 0> &gatherIndices,
                                          int64_t totalDestSize) const {
    SmallVector<Value, 2> indexVecValues;

    // B8 gather indices are computed as 16-bit values because an 8-bit
    // element type cannot represent the full range of memref-relative byte
    // offsets a gather may need to index. A single HIVM AVE tile register
    // can hold at most 128 16-bit indices so only a B8 gather wider than
    // that needs its index vector split across two registers. A narrower B8
    // gather fits a single native gather directly.
    bool isB8 = memrefType.getElementTypeBitWidth() == 8;
    unsigned indexBitWidth = isB8 ? 16 : memrefType.getElementTypeBitWidth();
    IntegerType indexVecElementType =
        IntegerType::get(rewriter.getContext(), indexBitWidth);
    auto indexVecType = VectorType::get(totalDestSize, indexVecElementType);

    int64_t subIndexLanes =
        mlir::utils::getHIVMTileSliceMinNumElts(indexVecElementType);
    bool isDualGather = isB8 && totalDestSize > subIndexLanes;

    auto checkIndex = [](const SmallVector<APInt, 0> &src,
                         const DenseElementsAttr &attr) {
      auto values = llvm::to_vector<0>(attr.getValues<APInt>());
      for (unsigned i = 0; i < values.size(); ++i) {
        if (values[i].getSExtValue() != src[i].getSExtValue()) {
          llvm::report_fatal_error("Sub index value error");
        }
      }
    };

    if (isDualGather) {
      SmallVector<APInt, 0> gatherIndices1, gatherIndices2;
      for (unsigned i = 0; i < gatherIndices.size(); ++i) {
        (i % 2 == 0) ? gatherIndices1.push_back(gatherIndices[i])
                     : gatherIndices2.push_back(gatherIndices[i]);
      }
      // Below the full VL width each half holds fewer than subIndexLanes
      // real indices. Fill the rest with offset 0
      gatherIndices1.resize(subIndexLanes, APInt(indexBitWidth, 0));
      gatherIndices2.resize(subIndexLanes, APInt(indexBitWidth, 0));

      IntegerType i16Type = IntegerType::get(
          rewriter.getContext(), 16, indexVecElementType.getSignedness());
      VectorType subIndexVecType = VectorType::get(subIndexLanes, i16Type);

      auto processIndexVec =
          [&indexVecElementType, &i16Type, &subIndexVecType, &rewriter,
           &readop](const SmallVector<APInt, 0> &srcI8Indices)
          -> std::tuple<SmallVector<APInt, 0>, DenseElementsAttr, Value> {
        SmallVector<APInt, 0> dstI16Indices;
        dstI16Indices.reserve(srcI8Indices.size());
        for (const auto &idx : srcI8Indices) {
          if (indexVecElementType.isSigned()) {
            dstI16Indices.push_back(idx.sext(16));
          } else {
            dstI16Indices.push_back(idx.zext(16));
          }
        }

        SmallVector<Attribute, 128> indexAttrs;
        indexAttrs.reserve(dstI16Indices.size());
        for (const auto &idx : dstI16Indices) {
          indexAttrs.push_back(IntegerAttr::get(i16Type, idx));
        }
        DenseElementsAttr indexVecAttr =
            DenseElementsAttr::get(subIndexVecType, indexAttrs);

        Value indexVecValue =
            rewriter.create<arith::ConstantOp>(readop.getLoc(), indexVecAttr);

        return {dstI16Indices, indexVecAttr, indexVecValue};
      };

      auto [indices1_i16, attr1, value1] = processIndexVec(gatherIndices1);
      auto [indices2_i16, attr2, value2] = processIndexVec(gatherIndices2);

      checkIndex(indices1_i16, attr1);
      checkIndex(indices2_i16, attr2);

      indexVecValues.push_back(value1);
      indexVecValues.push_back(value2);
    } else {
      // other type
      DenseElementsAttr indexVecAttr = DenseElementsAttr::get(
          indexVecType, llvm::ArrayRef<APInt>(gatherIndices));
      auto indexVecValue =
          rewriter.create<arith::ConstantOp>(readop.getLoc(), indexVecAttr);

      checkIndex(gatherIndices, indexVecAttr);
      indexVecValues.push_back(indexVecValue);
    }

    return indexVecValues;
  }

  Value createPaddingValue(vector::TransferReadOp readop,
                           PatternRewriter &rewriter, VectorType destType,
                           int64_t totalDestSize) const {

    // convert the padding value from scalar to vector
    auto padding = readop.getPadding();
    if (auto constantPadding =
            dyn_cast<arith::ConstantOp>(padding.getDefiningOp())) {
      // create a vector padding
      VectorType resultType =
          VectorType::get({totalDestSize}, destType.getElementType());
      auto passthru =
          DenseElementsAttr::get(resultType, constantPadding.getValueAttr());
      padding = rewriter.create<arith::ConstantOp>(padding.getLoc(), resultType,
                                                   passthru);
    } else {
      llvm::report_fatal_error(
          "TODO support non-constant padding value for "
          "vector.transfer_read -> vector.gather transform");
    }
    return padding;
  }

  LogicalResult matchAndRewrite(vector::TransferReadOp readop,
                                PatternRewriter &rewriter) const override {
    auto maskableOp = cast<vector::MaskableOpInterface>(readop.getOperation());
    if (maskableOp.isMasked())
      return rewriter.notifyMatchFailure(
          readop, "requires lowering the enclosing vector.mask first");

    // Convert permuted or 1-D identity-strided reads using the existing
    // physical offset computation and gather lowering.
    auto permMap = readop.getPermutationMap();
    MemRefType memrefType;
    VectorType destType;
    bool isFullMask = false;
    SmallVector<int64_t, 4> constantMaskBounds, strides;
    if (failed(analyzeTransferRead(readop, rewriter, permMap, memrefType,
                                   destType, isFullMask, constantMaskBounds,
                                   strides)))
      return failure();

    if (memrefType.getElementType().isInteger(1)) {
      if (!permMap.isIdentity() || memrefType.getRank() != 1)
        return rewriter.notifyMatchFailure(
            readop, "requires a rank-one identity read for packed i1");
      return rewriteByteAlignedI1Read(readop, rewriter, memrefType,
                                      strides.front());
    }

    SmallVector<APInt, 0> gatherIndices;
    SmallVector<bool, 0> gatherMasks;
    int64_t firstEnabledBit{-1}, lastEnabledBit{-1}, firstDisabledBit{-1},
        lastDisabledBit{-1};
    int64_t totalDestSize = 1;
    bool indexOverflow = false;
    computeGatherIndicesAndMasks(readop, permMap, memrefType, destType, strides,
                                 isFullMask, constantMaskBounds, gatherIndices,
                                 gatherMasks, firstEnabledBit, lastEnabledBit,
                                 firstDisabledBit, lastDisabledBit,
                                 totalDestSize, indexOverflow);
    // Not support gather index overflow.
    // Such as, gather B8/B16 type date with 65537 index.
    // Todo: Use template lib to extend scenarios.
    if (indexOverflow)
      return failure();
    // A B8 gather wider than one native gather (128 16-bit indices) is split
    // into two sub-gathers by index parity. Two sub-gathers cover at most VL
    // elements; nothing wider is supported.
    if (memrefType.getElementTypeBitWidth() == hivm::util::BITS_PER_BYTE &&
        totalDestSize > hivm::util::VL) {
      return readop.emitError()
             << "unsupported B8 transpose gather width " << totalDestSize
             << ": expected <= " << hivm::util::VL;
    }

    // A rank-1 identity mask already matches the flattened gather lane order,
    // so it can be reused as is.
    bool reuseOriginalMask =
        permMap.isIdentity() && readop.getMask() &&
        cast<VectorType>(readop.getMask().getType()).getRank() == 1;
    // Validate rebuilt masks before creating IR. Only rank-1 identity masks
    // can be reused directly without rebuilding them as a prefix.
    // A prefix has no enabled lanes after the first disabled lane. This also
    // accepts empty and one-lane masks without special-casing their endpoints.
    bool hasDisabledLanes = firstDisabledBit != -1;
    int64_t enabledPrefix =
        (!isFullMask && hasDisabledLanes) ? firstDisabledBit : totalDestSize;

    if (!reuseOriginalMask && !isFullMask && lastEnabledBit >= enabledPrefix)
      return failure();
    if (!readop.getPadding().getDefiningOp<arith::ConstantOp>())
      return rewriter.notifyMatchFailure(readop, "requires constant padding");

    auto indexVecValues = createIndexVector(readop, rewriter, memrefType,
                                            gatherIndices, totalDestSize);
    Value finalResult;
    Value newMask;
    VectorType maskType =
        VectorType::get({totalDestSize}, rewriter.getI1Type());
    if (reuseOriginalMask) {
      newMask = readop.getMask();
    } else {
      newMask = rewriter.create<vector::ConstantMaskOp>(
          readop.getLoc(), maskType, rewriter.getI64ArrayAttr({enabledPrefix}));
    }

    if (indexVecValues.size() == 2) {
      auto eltType = destType.getElementType();
      VectorType subDestType = VectorType::get({totalDestSize}, eltType);
      Value padding =
          createPaddingValue(readop, rewriter, subDestType, totalDestSize);

      auto gather = rewriter.create<vector::GatherOp>(
          readop.getLoc(), subDestType, readop.getSource(), readop.getIndices(),
          indexVecValues[0], newMask, padding);
      auto subIndex2ConstantOp =
          indexVecValues[1].getDefiningOp<arith::ConstantOp>();
      auto subIndex2Attr =
          mlir::dyn_cast<DenseElementsAttr>(subIndex2ConstantOp.getValueAttr());
      gather->setAttr("secondary_index", subIndex2Attr);
      finalResult = gather.getResult();
    } else {
      VectorType resultType =
          VectorType::get({totalDestSize}, destType.getElementType());
      Value padding =
          createPaddingValue(readop, rewriter, destType, totalDestSize);
      auto gather = rewriter.create<vector::GatherOp>(
          readop.getLoc(), resultType, readop.getSource(), readop.getIndices(),
          indexVecValues[0], newMask, padding);
      finalResult = gather.getResult();
    }

    if (destType.getRank() > 1) {
      finalResult = rewriter.create<vector::ShapeCastOp>(readop.getLoc(),
                                                         destType, finalResult);
    }
    rewriter.replaceOp(readop, finalResult);
    return success();
  }
};

struct TruncfScalarToVector : public OpRewritePattern<arith::TruncFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::TruncFOp op,
                                PatternRewriter &rewriter) const final {
    Value truncResult = op.getResult();
    if (!truncResult.hasOneUse())
      return failure();
    auto *user = *truncResult.user_begin();
    auto broadcastOp = dyn_cast<vector::BroadcastOp>(user);
    if (!broadcastOp)
      return failure();
    Value truncInput = op.getOperand();
    Type truncInputType = truncInput.getType();
    if (isa<ShapedType>(truncInputType))
      return failure();
    VectorType broadcastResultType = broadcastOp.getResultVectorType();
    if (!broadcastResultType.getElementType().isBF16())
      return failure();
    Location loc = op.getLoc();
    VectorType intermediateType =
        VectorType::get(broadcastResultType.getShape(), truncInputType);
    Value broadcastScalar =
        rewriter.create<vector::BroadcastOp>(loc, intermediateType, truncInput);
    Value newTrunc = rewriter.create<arith::TruncFOp>(loc, broadcastResultType,
                                                      broadcastScalar);
    rewriter.replaceOp(broadcastOp, newTrunc);
    if (op->use_empty()) {
      rewriter.eraseOp(op);
    }
    return success();
  }
};

/// Materialize `scalar` as a vector of type `vecType` for the scalar-to-vector
/// patterns below. Block arguments and `arith.constant`s have no vector
/// producer for a conversion cast to fold with, so they are broadcast
/// (a constant broadcast folds to a splat constant). Any other scalar is the
/// cast-back of an already vectorized op, and a conversion cast folds with it.
static Value materializeScalarAsVector(PatternRewriter &rewriter, Location loc,
                                       Value scalar, VectorType vecType) {
  if (isa<BlockArgument>(scalar) ||
      isa_and_nonnull<arith::ConstantOp>(scalar.getDefiningOp()))
    return rewriter.create<vector::BroadcastOp>(loc, vecType, scalar);
  return rewriter.create<UnrealizedConversionCastOp>(loc, vecType, scalar)
      .getResult(0);
}

template <typename... OpTypes> struct ScalarToVectorOpList {
  template <template <typename> class Pattern>
  static void addPatterns(RewritePatternSet &patterns) {
    patterns.add<Pattern<OpTypes>...>(patterns.getContext());
  }
  static bool contains(Operation *op) { return isa<OpTypes...>(op); }
};

/// The scalar ops this pass rewrites to vector form
using UnaryScalarToVectorOps =
    ScalarToVectorOpList<math::AbsFOp, math::LogOp, math::RoundOp,
                         mathExt::SqrtFHPOp>;
using BinaryScalarToVectorOps =
    ScalarToVectorOpList<mathExt::DivFHPOp, arith::AndIOp, arith::XOrIOp,
                         arith::MulFOp, arith::SubFOp, arith::CmpFOp>;

/// Whether one of this pass' scalar-to-vector patterns also rewrites `op` to
/// vector form, so that a vector result feeding it needs no cast back to
/// scalar
static bool isVectorizable(Operation *op) {
  if (UnaryScalarToVectorOps::contains(op) ||
      BinaryScalarToVectorOps::contains(op))
    return true;
  // FmaOpScalarToVectorPattern is not a list entry: it only fires when every
  // operand is f32, so repeat that guard here.
  if (auto fma = dyn_cast<math::FmaOp>(op)) {
    auto types = fma.getOperandTypes();
    return std::all_of(types.begin(), types.end(),
                       [](Type t) { return t.isF32(); });
  }
  return false;
}

/// Before conversion:
/// ```mlir
///    %17 = arith.cmpf oeq, %arg3, %arg10 : f32
/// ```
/// After conversion:
/// ```mlir
///    %19 = vector.broadcast %arg3 : f32 to vector<64xf32>
///    %20 = vector.broadcast %arg10 : f32 to vector<64xf32>
///    %21 = arith.cmpf oeq, %19, %a20 : vector<64xf32>
/// ```
template <typename BinaryOpType>
struct BinaryScalarOpToVectorPattern : public OpRewritePattern<BinaryOpType> {
  using OpRewritePattern<BinaryOpType>::OpRewritePattern;
  LogicalResult matchAndRewrite(BinaryOpType op,
                                PatternRewriter &rewriter) const override {
    if (isa<VectorType>(op.getResult().getType()))
      return failure();
    auto lhs = op.getLhs();
    auto rhs = op.getRhs();
    Type lhsType = lhs.getType();
    Type rhsType = rhs.getType();
    Type resultType = op.getType();
    if (!((lhsType.isF32() && rhsType.isF32()) ||
          (lhsType.isInteger(1) && rhsType.isInteger(1))))
      return failure();
    int numOperands = static_cast<int>(op.getNumOperands());
    if (numOperands != 2)
      return failure();
    // Reject if any user is neither a broadcast, a conversion cast inserted
    // by sibling patterns, nor an op this pass will vectorize: the cast-back
    // we'd emit cannot be folded (its producer is a vector op) and leaks to
    // LLVM lowering, where the AIC vec backend cannot select it.
    for (auto user : op->getUsers()) {
      if (isa<vector::BroadcastOp, UnrealizedConversionCastOp>(user))
        continue;
      if (!isVectorizable(user))
        return failure();
    }
    Value leftOperand = op.getOperand(0);
    Value rightOperand = op.getOperand(1);

    auto leftBlockArg = dyn_cast<BlockArgument>(leftOperand);
    auto rightBlockArg = dyn_cast<BlockArgument>(rightOperand);
    VectorType vecType = VectorType::get({64}, resultType);
    Location loc = op.getLoc();
    if (!leftBlockArg && rightBlockArg) {
      VectorType cmpVecType = VectorType::get({64}, rewriter.getF32Type());
      if constexpr (std::is_same_v<BinaryOpType, arith::CmpFOp>) {
        arith::CmpFPredicate predicate = op.getPredicate();
        Value lhsVec =
            materializeScalarAsVector(rewriter, loc, lhs, cmpVecType);
        auto rhsVec =
            rewriter.create<vector::BroadcastOp>(loc, cmpVecType, rhs);
        auto vectorCmp = rewriter.create<BinaryOpType>(
            loc, cmpVecType.clone(rewriter.getI1Type()), predicate, lhsVec,
            rhsVec.getResult());
        rewriter.replaceOp(op, vectorCmp);
        return success();
      } else if constexpr (std::is_same_v<BinaryOpType, mathExt::DivFHPOp> ||
                           std::is_same_v<BinaryOpType, arith::AndIOp> ||
                           std::is_same_v<BinaryOpType, arith::XOrIOp> ||
                           std::is_same_v<BinaryOpType, arith::MulFOp> ||
                           std::is_same_v<BinaryOpType, arith::SubFOp>) {
        Value lhsVec = materializeScalarAsVector(rewriter, loc, lhs, vecType);
        auto rhsVec = rewriter.create<vector::BroadcastOp>(loc, vecType, rhs);
        auto vecResult = rewriter.create<BinaryOpType>(loc, vecType, lhsVec,
                                                       rhsVec.getResult());
        rewriter.replaceOp(op, vecResult);
        return success();
      }
    } else if (leftBlockArg && !rightBlockArg) {
      if constexpr (std::is_same_v<BinaryOpType, arith::CmpFOp>) {
        VectorType cmpVecType = VectorType::get({64}, rewriter.getF32Type());
        arith::CmpFPredicate predicate = op.getPredicate();
        Value rhsVec =
            materializeScalarAsVector(rewriter, loc, rhs, cmpVecType);
        auto lhsVec =
            rewriter.create<vector::BroadcastOp>(loc, cmpVecType, lhs);
        auto vectorCmp = rewriter.create<BinaryOpType>(
            loc, cmpVecType.clone(rewriter.getI1Type()), predicate,
            lhsVec.getResult(), rhsVec);
        rewriter.replaceOp(op, vectorCmp);
        return success();
      } else if constexpr (std::is_same_v<BinaryOpType, mathExt::DivFHPOp> ||
                           std::is_same_v<BinaryOpType, arith::AndIOp> ||
                           std::is_same_v<BinaryOpType, arith::XOrIOp> ||
                           std::is_same_v<BinaryOpType, arith::MulFOp> ||
                           std::is_same_v<BinaryOpType, arith::SubFOp>) {
        Value rhsVec = materializeScalarAsVector(rewriter, loc, rhs, vecType);
        auto lhsVec = rewriter.create<vector::BroadcastOp>(loc, vecType, lhs);
        auto vecResult = rewriter.create<BinaryOpType>(
            loc, vecType, lhsVec.getResult(), rhsVec);
        rewriter.replaceOp(op, vecResult);
        return success();
      }
    } else if (!leftBlockArg && !rightBlockArg) {
      if constexpr (std::is_same_v<BinaryOpType, arith::CmpFOp>) {
        VectorType cmpVecType = VectorType::get({64}, rewriter.getF32Type());
        arith::CmpFPredicate predicate = op.getPredicate();
        Value lhsVec =
            materializeScalarAsVector(rewriter, loc, lhs, cmpVecType);
        Value rhsVec =
            materializeScalarAsVector(rewriter, loc, rhs, cmpVecType);
        auto vectorCmp = rewriter.create<BinaryOpType>(
            loc, cmpVecType.clone(rewriter.getI1Type()), predicate, lhsVec,
            rhsVec);
        rewriter.replaceOp(op, vectorCmp);
        return success();
      } else if constexpr (std::is_same_v<BinaryOpType, mathExt::DivFHPOp> ||
                           std::is_same_v<BinaryOpType, arith::AndIOp> ||
                           std::is_same_v<BinaryOpType, arith::XOrIOp> ||
                           std::is_same_v<BinaryOpType, arith::MulFOp> ||
                           std::is_same_v<BinaryOpType, arith::SubFOp>) {
        Value lhsVec = materializeScalarAsVector(rewriter, loc, lhs, vecType);
        Value rhsVec = materializeScalarAsVector(rewriter, loc, rhs, vecType);
        auto vecResult =
            rewriter.create<BinaryOpType>(loc, vecType, lhsVec, rhsVec);
        rewriter.replaceOp(op, vecResult);
        return success();
      }
    } else {
      if constexpr (std::is_same_v<BinaryOpType, arith::CmpFOp>) {
        VectorType cmpVecType = VectorType::get({64}, rewriter.getF32Type());
        arith::CmpFPredicate predicate = op.getPredicate();
        auto lhsVec =
            rewriter.create<vector::BroadcastOp>(loc, cmpVecType, lhs);
        auto rhsVec =
            rewriter.create<vector::BroadcastOp>(loc, cmpVecType, rhs);
        auto vectorCmp = rewriter.create<BinaryOpType>(
            loc, cmpVecType.clone(rewriter.getI1Type()), predicate,
            lhsVec.getResult(), rhsVec.getResult());
        rewriter.replaceOp(op, vectorCmp);
        return success();
      } else if constexpr (std::is_same_v<BinaryOpType, mathExt::DivFHPOp> ||
                           std::is_same_v<BinaryOpType, arith::AndIOp> ||
                           std::is_same_v<BinaryOpType, arith::XOrIOp> ||
                           std::is_same_v<BinaryOpType, arith::MulFOp> ||
                           std::is_same_v<BinaryOpType, arith::SubFOp>) {
        auto lhsVec = rewriter.create<vector::BroadcastOp>(loc, vecType, lhs);
        auto rhsVec = rewriter.create<vector::BroadcastOp>(loc, vecType, rhs);
        auto vecResult = rewriter.create<BinaryOpType>(
            loc, vecType, lhsVec.getResult(), rhsVec.getResult());
        rewriter.replaceOp(op, vecResult);
        return success();
      }
    }
    return failure();
  }
};

/// Before conversion:
/// ```mlir
///    %1 = math.absf %arg3 : f32
/// ```
/// After conversion:
/// ```mlir
///    %1 = vector.broadcast %arg3 : f32 to vector<64xf32>
///    %2 = math.absf %1 : vector<64xf32>
/// ```
template <typename UnaryOpType>
struct UnaryScalarOpToVectorPattern : public OpRewritePattern<UnaryOpType> {
  using OpRewritePattern<UnaryOpType>::OpRewritePattern;

  LogicalResult matchAndRewrite(UnaryOpType op,
                                PatternRewriter &rewriter) const override {
    if (isa<VectorType>(op.getResult().getType()))
      return failure();
    Value operand = op.getOperand();
    Type operandType = operand.getType();
    if (!operandType.isF32()) {
      return failure();
    }
    VectorType vectorType = VectorType::get({64}, operandType);
    Location loc = op.getLoc();

    // Reject if any user is neither a broadcast, a conversion cast inserted
    // by sibling patterns, nor an op this pass will vectorize: the cast-back
    // we'd emit cannot be folded (its producer is a vector op) and leaks to
    // LLVM lowering, where the AIC vec backend cannot select it.
    SmallVector<vector::BroadcastOp, 4> broadcastUsers;
    for (auto user : op->getUsers()) {
      if (auto broadcastUser = dyn_cast<vector::BroadcastOp>(user)) {
        broadcastUsers.push_back(broadcastUser);
        continue;
      }
      if (isa<UnrealizedConversionCastOp>(user))
        continue;
      if (!isVectorizable(user))
        return failure();
    }

    // Create vector operand
    Value vecOperand =
        materializeScalarAsVector(rewriter, loc, operand, vectorType);

    // Create vector unary op
    auto vecOp = rewriter.create<UnaryOpType>(loc, vecOperand);
    copyRoundAttributes(op, vecOp);

    // Replace broadcast users
    for (auto broadcastUser : broadcastUsers) {
      rewriter.replaceOp(broadcastUser, vecOp.getResult());
    }

    // Handle remaining uses
    if (!op->use_empty()) {
      auto castOp = rewriter.create<UnrealizedConversionCastOp>(
          loc, operandType, vecOp.getResult());
      rewriter.replaceOp(op, castOp.getResult(0));
    }
    return success();
  }

  void copyRoundAttributes(Operation *src, Operation *dst) const {
    if constexpr (std::is_same_v<UnaryOpType, math::RoundOp>) {
      if (auto enableSaturate =
              src->template getAttrOfType<BoolAttr>("enable_saturate"))
        dst->setAttr("enable_saturate", enableSaturate);
      if (auto roundMode = src->template getAttrOfType<Attribute>("round_mode"))
        dst->setAttr("round_mode", roundMode);
      if (auto unsignedMode =
              src->template getAttrOfType<Attribute>("unsigned_mode"))
        dst->setAttr("unsigned_mode", unsignedMode);
    }
  }
};

struct FmaOpScalarToVectorPattern : public OpRewritePattern<math::FmaOp> {
  using OpRewritePattern<math::FmaOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(math::FmaOp op,
                                PatternRewriter &rewriter) const override {
    auto opTypes = op.getOperandTypes();

    bool nonVecArgsAreF32 = std::all_of(opTypes.begin(), opTypes.end(),
                                        [](Type t) { return t.isF32(); });

    if (!nonVecArgsAreF32) {
      return failure();
    }

    auto loc = op.getLoc();
    auto operandType = op.getC().getType();
    auto vectorType = VectorType::get({64}, operandType);

    SmallVector<vector::BroadcastOp, 4> broadCastUsers;
    for (auto user : op->getUsers()) {
      if (auto bcUser = dyn_cast<vector::BroadcastOp>(user)) {
        broadCastUsers.push_back(bcUser);
      }
    }

    SmallVector<Value, 3> vOperands;
    for (auto operand : op->getOperands()) {
      Value vOperand =
          materializeScalarAsVector(rewriter, loc, operand, vectorType);
      vOperands.push_back(vOperand);
    }

    auto vecFmaOp = rewriter.create<math::FmaOp>(loc, vectorType, vOperands);

    for (auto bcUser : broadCastUsers) {
      rewriter.replaceOp(bcUser, vecFmaOp.getResult());
    }

    if (!op->use_empty()) {
      auto castOp = rewriter.create<UnrealizedConversionCastOp>(
          loc, operandType, vecFmaOp.getResult());
      rewriter.replaceOp(op, castOp.getResult(0));
    }

    return success();
  }
};

// Vectorize a single-use scalar chain ending in `vector.broadcast %scalar :
// T to vector<64xT>` (T = f32 or i32). Each link is a bit-exact op (bitcast
// / andi / addi / subi / muli / minsi / maxsi / math.absf). Vectorizing the
// whole chain at once avoids leaving a scalar `arith.bitcast f32<->i32`,
// whose LLVM lowering the AIC vec backend cannot select.
struct ScalarChainBroadcastToVectorPattern
    : public OpRewritePattern<vector::BroadcastOp> {
  using OpRewritePattern<vector::BroadcastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::BroadcastOp brcOp,
                                PatternRewriter &rewriter) const override {
    Value src = brcOp.getOperand();
    Type scalarType = src.getType();
    VectorType vecType =
        mlir::dyn_cast<VectorType>(brcOp.getResult().getType());
    if (!vecType || vecType.getRank() != 1 || vecType.getNumElements() != 64)
      return failure();
    if (!scalarType.isF32() && !scalarType.isInteger(32))
      return failure();

    SmallVector<Operation *, 8> chain;
    Value cur = src;
    while (auto defOp = cur.getDefiningOp()) {
      if (!isScalarChainOp(defOp) || !defOp->hasOneUse())
        break;
      chain.push_back(defOp);
      cur = defOp->getOperand(0);
    }
    if (chain.empty())
      return failure();

    // Only fire when the chain actually contains a bitcast. Vectorizing a
    // chain of, say, pure arithmetic ops that happen to end in a broadcast is
    // not necessary (the scalar form lowers fine to LLVM) and could mask a
    // genuine remaining scalar bitcast elsewhere.
    if (!llvm::any_of(chain,
                      [](Operation *op) { return isa<arith::BitcastOp>(op); }))
      return failure();

    Location loc = brcOp.getLoc();
    VectorType rootVecType = VectorType::get({64}, cur.getType());
    Value curVec = materializeScalarAsVector(rewriter, loc, cur, rootVecType);

    for (auto it = chain.rbegin(), e = chain.rend(); it != e; ++it) {
      Operation *op = *it;
      VectorType opVecType = VectorType::get({64}, op->getResult(0).getType());
      if (auto bc = dyn_cast<arith::BitcastOp>(op)) {
        curVec = rewriter.create<arith::BitcastOp>(loc, opVecType, curVec);
      } else if (auto andi = dyn_cast<arith::AndIOp>(op)) {
        curVec = rewriter.create<arith::AndIOp>(
            loc, opVecType, curVec,
            broadcastOrCast(rewriter, loc, andi.getRhs(), opVecType));
      } else if (auto addi = dyn_cast<arith::AddIOp>(op)) {
        curVec = rewriter.create<arith::AddIOp>(
            loc, opVecType, curVec,
            broadcastOrCast(rewriter, loc, addi.getRhs(), opVecType));
      } else if (auto subi = dyn_cast<arith::SubIOp>(op)) {
        curVec = rewriter.create<arith::SubIOp>(
            loc, opVecType, curVec,
            broadcastOrCast(rewriter, loc, subi.getRhs(), opVecType));
      } else if (auto muli = dyn_cast<arith::MulIOp>(op)) {
        curVec = rewriter.create<arith::MulIOp>(
            loc, opVecType, curVec,
            broadcastOrCast(rewriter, loc, muli.getRhs(), opVecType));
      } else if (auto minsi = dyn_cast<arith::MinSIOp>(op)) {
        curVec = rewriter.create<arith::MinSIOp>(
            loc, opVecType, curVec,
            broadcastOrCast(rewriter, loc, minsi.getRhs(), opVecType));
      } else if (auto maxsi = dyn_cast<arith::MaxSIOp>(op)) {
        curVec = rewriter.create<arith::MaxSIOp>(
            loc, opVecType, curVec,
            broadcastOrCast(rewriter, loc, maxsi.getRhs(), opVecType));
      } else if (auto cmpi = dyn_cast<arith::CmpIOp>(op)) {
        // CmpIOp result is i1; operands carry the comparison value type.
        // curVec and the rhs operand are vectorized at the operand's element
        // type, not the i1 result type.
        VectorType cmpOperandVecType =
            VectorType::get({64}, cmpi.getLhs().getType());
        curVec = rewriter.create<arith::CmpIOp>(
            loc, opVecType, cmpi.getPredicate(), curVec,
            broadcastOrCast(rewriter, loc, cmpi.getRhs(), cmpOperandVecType));
      } else if (auto select = dyn_cast<arith::SelectOp>(op)) {
        // Select is a fork: spine continues on the condition (operand 0);
        // true_val/false_val are side inputs broadcast/cast to the result
        // element type.
        curVec = rewriter.create<arith::SelectOp>(
            loc, opVecType, curVec,
            broadcastOrCast(rewriter, loc, select.getTrueValue(), opVecType),
            broadcastOrCast(rewriter, loc, select.getFalseValue(), opVecType));
      } else if (isa<math::AbsFOp>(op)) {
        curVec = rewriter.create<math::AbsFOp>(loc, opVecType, curVec);
      } else {
        return failure();
      }
    }

    rewriter.replaceOp(brcOp, curVec);
    for (auto *op : chain)
      rewriter.eraseOp(op);
    return success();
  }

private:
  static bool isScalarChainOp(Operation *op) {
    return isa<arith::BitcastOp, arith::AndIOp, arith::AddIOp, arith::MinSIOp,
               arith::MaxSIOp, arith::SubIOp, arith::MulIOp, math::AbsFOp,
               arith::SelectOp, arith::CmpIOp>(op);
  }

  static Value broadcastOrCast(PatternRewriter &rewriter, Location loc,
                               Value scalar, VectorType vecType) {
    return materializeScalarAsVector(rewriter, loc, scalar, vecType);
  }
};

} // namespace
/// This pass normalizes vector ops to meet HIVM requirements:
///  1. drop unit dims for elementwise and TransferRead/Write ops
///  2. convert vector.multi_reduction to vector.reduction
void NormalizeVectorPass::runOnOperation() {
  MLIRContext *ctx = &getContext();
  auto funcOp = getOperation();

  // To avoid non-deterministic optimization problems, some patterns should only
  // be applied after the dependent patterns finished.
  RewritePatternSet initPatterns(ctx);
  // `TagMultiReductionInit` happens before `OneDimAccMultiReductionToReduction`
  // Transfer reads must leave vector.mask regions before gather lowering.
  initPatterns.add<TagMultiReductionInit, LowerMaskedTransferReadPattern>(ctx);
  if (failed(applyPatternsGreedily(funcOp, std::move(initPatterns)))) {
    signalPassFailure();
  }

  RewritePatternSet patterns(ctx);
  vector::populateDropUnitDimWithShapeCastPatterns(patterns);
  vector::populateVectorTransferDropUnitDimsPatterns(patterns);
  vector::populateFlattenVectorOpsPattern(patterns);

  patterns.add<OneDimAccMultiReductionToReduction,
               DropUnitDimFromMulExtendedOp<arith::MulSIExtendedOp>,
               DropUnitDimFromMulExtendedOp<arith::MulUIExtendedOp>,
               ShapeCastDropUnitDimsForMultiDimVectorPattern,
               UnitDimMultiReductionToReduction, utils::ForOpLegalization<true>,
               ShapeCastUnitDimsForBrc, UnitDimsVecTransposeNormalize,
               ConvertCreateMaskTo1D, ConvertConstantMaskTo1D,
               TruncfScalarToVector, FixBitTypeBroadcastTransferReadPattern>(
      patterns.getContext());
  if (funcOp->hasAttr(hivm::VectorFunctionAttr::name)) {
    UnaryScalarToVectorOps::addPatterns<UnaryScalarOpToVectorPattern>(patterns);
    BinaryScalarToVectorOps::addPatterns<BinaryScalarOpToVectorPattern>(
        patterns);
    patterns
        .add<FmaOpScalarToVectorPattern, ScalarChainBroadcastToVectorPattern>(
            patterns.getContext());
  }
  patterns.add<TransferReadToGatheringLoadPattern>(patterns.getContext());
  vector::ExtractOp::getCanonicalizationPatterns(patterns, ctx);
  vector::ShapeCastOp::getCanonicalizationPatterns(patterns, ctx);

  if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
    signalPassFailure();
  }
}

std::unique_ptr<Pass> vector::createNormalizeVectorPass() {
  return std::make_unique<NormalizeVectorPass>();
}
