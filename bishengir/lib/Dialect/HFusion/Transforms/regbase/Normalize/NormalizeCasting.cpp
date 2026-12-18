//===- NormalizeCasting.cpp ----------------------------------*- C++ -*-===//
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

#include "bishengir/Dialect/HFusion/Transforms/regbase/NormalizePatterns.h"
#include "bishengir/Dialect/HFusion/Transforms/regbase/NormalizeTraitsBase.h"
#include "bishengir/Dialect/HFusion/Transforms/regbase/NormalizeUtils.h"
#include "bishengir/Transforms/regbase/Normalize/NormalizeCastingTemplate.h"

namespace mlir::hfusion {
struct HFusionNormalizeCastLoweringTraits : public hfusion::NormalizeTraitsBase {
  static constexpr bool supportsF16ToI8TruncOverflowPreprocess = true;

  static bool shouldNormalizeCast(hfusion::CastOp op) {
    const bool hasSaturateOverflowMode =
        mlir::hasSaturateOverflowModeAnnotation(op);
    return op.hasPureTensorSemantics() &&
           (hasSaturateOverflowMode ||
            !mlir::isTerminalNativeSaturateCast<HFusionNormalizeCastLoweringTraits>(op));
  }

  static bool hasOverflowEnabled(hfusion::CastOp op) {
    return op.getEnableOverflow();
  }

  static bool hasSaturateEnabled(hfusion::CastOp op) {
    return op.getEnableSaturate();
  }

  static bool isUnsignedCast(hfusion::CastOp op) {
    return op.getCast() == hfusion::TypeFn::cast_unsigned;
  }


  static Value buildZeroForCompare(PatternRewriter &rewriter, Location loc,
                                   hfusion::CastOp, Value input) {
    Type elementType = getElementTypeOrSelf(input.getType());
    return rewriter
        .create<arith::ConstantOp>(loc, elementType,
                                   rewriter.getFloatAttr(elementType, 0.0))
        .getResult();
  }
};

struct HFusionNormalizeBrcCastTraits : public hfusion::NormalizeTraitsBase {
  static bool shouldNormalizeBrcCast(hfusion::CastOp op) {
    return op.hasPureTensorSemantics();
  }

  static bool shouldSkipBrcCast(hfusion::CastOp, Operation *defOp, Type srcTy,
                                TensorType dstTy) {
    // Disable conversion from brc f16 + cast i8/bool as combined with
    // NormalizeToTargetType pass causes infinite loop.
    return isa<linalg::BroadcastOp>(defOp) && isF16ElemType(srcTy) &&
           (isI1ElemType(dstTy) || isI8ElemType(dstTy));
  }
};

struct HFusionNormalizeFillCastToTensorBrcTraits
    : public hfusion::NormalizeTraitsBase {
  static bool shouldNormalizeFillCastToTensorBrc(hfusion::CastOp op) {
    return op.hasPureTensorSemantics();
  }
};

struct HFusionNormalizeTruncfTraits : public hfusion::NormalizeTraitsBase {
  static bool isInsideDialectCast(Operation &op) {
    return isa<hfusion::CastOp>(op.getParentOp());
  }
};

struct HFusionNormalizeScalarExtensionTraits
    : public hfusion::NormalizeTraitsBase {
  template <typename OpTy> static bool shouldSkipScalarExtension(OpTy op) {
    return isa<hfusion::CastOp>(op->getParentOp()) ||
           isa<linalg::MatmulOp>(op->getParentOp()) ||
           isa<linalg::BatchMatmulOp>(op->getParentOp());
  }
};

struct HFusionNormalizeAnyToF32UnaryRecOpTraits
    : public hfusion::NormalizeTraitsBase {
  static bool shouldNormalizeAnyToF32UnaryRec(hfusion::ElemwiseUnaryOp op) {
    return op.hasPureTensorSemantics() && op.getFun() == hfusion::UnaryFn::rec;
  }
};

struct HFusionNormalizeScalarCastTraits : public hfusion::NormalizeTraitsBase {
  static bool shouldNormalizeScalarCast(hfusion::CastOp op) {
    return op.hasPureTensorSemantics();
  }

  static Value castScalarFromRankZeroTensor(PatternRewriter &rewriter,
                                            Location loc, hfusion::CastOp op,
                                            Value scalar, Type dstType) {
    auto tensorType = RankedTensorType::get({1}, scalar.getType());
    Value fromElementsOp =
        rewriter.create<tensor::FromElementsOp>(loc, tensorType, scalar);
    bool isIntegerCast = scalar.getType().isInteger() && dstType.isInteger();
    Value castOp = hfusion::castTo(
        rewriter, fromElementsOp, dstType, op.getRoundMode(), std::nullopt,
        op.getEnableOverflow(), op.getEnableSaturate(),
        isIntegerCast ? op.getCast() : hfusion::TypeFn::cast_signed,
        getCastUnsignedMode(op));
    auto c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    return rewriter.create<tensor::ExtractOp>(loc, castOp, ValueRange{c0});
  }
};

struct HFusionNormalizeSortTraits : public hfusion::NormalizeTraitsBase {
  static bool isSupportedSortElementType(Type elemType) {
    auto floatType = dyn_cast<FloatType>(elemType);
    if (floatType && (floatType.isF16() || floatType.isF32()))
      return true;

    auto intType = dyn_cast<IntegerType>(elemType);
    return intType && (intType.isInteger(32) || intType.isInteger(64));
  }

  static Value createSortOp(PatternRewriter &rewriter, hfusion::SortOp op,
                            Value input) {
    return rewriter
        .create<hfusion::SortOp>(op.getLoc(), input.getType(), input,
                                 op.getDescending(), op.getSortAxis())
        ->getResult(0);
  }
};

using NormalizeBrcCastRegBase =
    NormalizeBrcCastTemplate<hfusion::CastOp, HFusionNormalizeBrcCastTraits>;
using NormalizefillCastToTensorBrcRegBase =
    NormalizeFillCastToTensorBrcTemplate<
        hfusion::CastOp, HFusionNormalizeFillCastToTensorBrcTraits>;

/// Eliminates a canceling truncate/extend pair:
///   extf(truncf(x)) = x
///
/// Example:
///   `arith.extf (arith.truncf %x : f32 to f16) : f16 to f32`
/// becomes `%x` when the outer result type matches the original input type.
struct NormalizeTruncfExtfOpRegBase : public OpRewritePattern<arith::ExtFOp> {
  using OpRewritePattern<arith::ExtFOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::ExtFOp extOp,
                                PatternRewriter &rewriter) const override {
    auto src = extOp.getIn();
    if (isa<BlockArgument>(src)) {
      return failure();
    }
    auto defOp = src.getDefiningOp<arith::TruncFOp>();
    if (!defOp || defOp.getIn().getType() != extOp.getOut().getType()) {
      return failure();
    }
    rewriter.replaceAllUsesWith(extOp.getOut(), defOp.getIn());
    return success();
  }
};

/// Rewrites scalar `truncf` to bf16 or FP8 through a length-1 tensor cast:
///   truncf(x : f32 -> bf16) = extract(cast(from_elements(x)))
///
/// This is used when the dialect supports the tensor cast path but not the
/// direct scalar `f32 -> bf16/FP8` truncation. Example:
///   `arith.truncf %x : f32 to bf16`
/// becomes `tensor.extract(cast(tensor.from_elements %x))`.
struct NormalizeTruncfToTensorOpRegBase
    : public OpRewritePattern<arith::TruncFOp> {
  using OpRewritePattern<arith::TruncFOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::TruncFOp op,
                                PatternRewriter &rewriter) const override {
    Value src = op.getIn();
    Value dst = op.getOut();
    Type srcType = src.getType();
    Type dstType = dst.getType();

    if (!srcType.isF32() ||
        !isa<BFloat16Type, Float8E4M3FNType, Float8E5M2Type>(dstType) ||
        HFusionNormalizeTruncfTraits::isInsideDialectCast(*op)) {
      return failure();
    }

    // Fold constants before scalarizing through a length-1 tensor.  Keeping
    // the tensor cast for a constant can materialize a global tensor during
    // bufferization.  If the value crosses an outlined SIMD/SIMT boundary,
    // that leaves a tensor arith.truncf in the SIMD module, which cannot be
    // lowered by the RegBase backend.
    if (auto constantOp = src.getDefiningOp<arith::ConstantOp>()) {
      if (auto floatAttr = dyn_cast<FloatAttr>(constantOp.getValue())) {
        auto foldedAttr = rewriter.getFloatAttr(
            dstType, floatAttr.getValue().convertToDouble());
        rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, dstType, foldedAttr);
        return success();
      }
    }

    Value result = HFusionNormalizeTruncfTraits::castScalarThroughTensor(
        rewriter, op.getLoc(), src, dstType);
    rewriter.replaceOp(op, result);
    return success();
  }
};

template <typename CastOp>
using NormalizeScalarExtensionRegBase =
    NormalizeScalarExtensionTemplate<CastOp,
                                     HFusionNormalizeScalarExtensionTraits>;
using NormalizeAnyToF32UnaryRecOpRegBase =
    NormalizeAnyToF32UnaryRecOpTemplate<hfusion::ElemwiseUnaryOp,
                                        HFusionNormalizeAnyToF32UnaryRecOpTraits>;
using NormalizeCastLoweringOpRegBase =
    NormalizeCastLoweringOpTemplate<hfusion::CastOp,
                                    HFusionNormalizeCastLoweringTraits>;
using NormalizeScalarCastOpRegBase =
    NormalizeScalarCastOpTemplate<hfusion::CastOp,
                                  HFusionNormalizeScalarCastTraits>;
using NormalizeSortOpRegBase =
    NormalizeSortOpTemplate<hfusion::SortOp, HFusionNormalizeSortTraits>;

void populateNormalizeCastingPatterns(RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<NormalizeBrcCastRegBase>(ctx);
  patterns.add<NormalizefillCastToTensorBrcRegBase>(ctx);
  patterns.add<NormalizeAnyToF32UnaryRecOpRegBase>(ctx);
  patterns.add<NormalizeCastLoweringOpRegBase>(ctx);
}

void populateNormalizePreScalarCastingPatterns(RewritePatternSet &patterns) {
  patterns.add<NormalizeTruncfExtfOpRegBase>(patterns.getContext());
}

void populateNormalizeFinalCastingPatterns(RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<NormalizeTruncfToTensorOpRegBase>(ctx);
  patterns.add<NormalizeScalarExtensionRegBase<arith::ExtFOp>>(ctx);
  if (NormalizeTraitsBase::isRegbasedArch())
    patterns.add<NormalizeScalarCastOpRegBase>(ctx);
}

void populateNormalizeSortPatterns(RewritePatternSet &patterns) {
  patterns.add<NormalizeSortOpRegBase>(patterns.getContext());
}
} // namespace mlir::hfusion
