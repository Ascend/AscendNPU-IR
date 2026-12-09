//===- NormalizeComparison.cpp ----------------------------------*- C++ -*-===//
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
#include "bishengir/Dialect/Utils/Util.h"
#include "bishengir/Transforms/regbase/Normalize/NormalizeComparisonTemplate.h"
#include "bishengir/Transforms/regbase/Normalize/Utils/Kinds.h"

namespace mlir::hfusion {

/// normalize the specific cmp pattern to cast op
/// eg.
///  scalar = const 0
///  src0 = fill(scalar, dst) -> i8
///  y = hfusion.cmpi x, src0 {vne} ->  i1
/// is normalized to
///  y = hfusion.cast x -> i1
///
/// Accepts either `cmp(x, zero)` or `cmp(zero, x)`.
struct NormalizeCmpToCastOpRegBase : public OpRewritePattern<CompareOp> {
  using OpRewritePattern<CompareOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CompareOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() || op.getCompareFn() != CompareFn::vne) {
      return failure();
    }

    auto dpsOp = llvm::dyn_cast<DestinationStyleOpInterface>(op.getOperation());
    if (!dpsOp) {
      op->emitError("NormalizeCmpToCastOpRegBase: operation does not implement "
                    "DestinationStyleOpInterface");
      return failure();
    }

    auto inputs = dpsOp.getDpsInputs();
    Value lhs = inputs[0];
    Value rhs = inputs[1];
    bool lhsIsZero = isZeroTensorProducer(lhs);
    bool rhsIsZero = isZeroTensorProducer(rhs);
    if (!lhsIsZero && !rhsIsZero) {
      return failure();
    }

    Value inputToCast = lhsIsZero && !rhsIsZero ? rhs : lhs;
    Value output = dpsOp.getDpsInits()[0];
    Value cast = NormalizeTraitsBase::createCastOp(
        rewriter, op->getLoc(), inputToCast,
        getElementTypeOrSelf(output.getType()), CastRoundKind::RInt, output);
    rewriter.replaceOp(op, cast);
    return success();
  }

private:
  /// Returns true only for the original HFusion zero-tensor producer shape
  /// accepted by this pattern: `linalg.fill(0) -> tensor<...>`.
  static bool isZeroTensorProducer(Value value) {
    auto fillOp = value.getDefiningOp<linalg::FillOp>();
    if (!fillOp) {
      return false;
    }
    auto cstOp = fillOp.getInputs()[0].getDefiningOp<arith::ConstantIntOp>();
    return cstOp && cstOp.value() == 0;
  }
};

/// Normalizes `cmp vne` to `not(cmp veq)` so that NaN values are handled
/// correctly.
///
/// Example:
///   y = cmp x, z {vne} -> i1
/// becomes:
///   tmp = cmp x, z {veq} -> i1
///   y = not tmp -> i1
struct NormalizeCmpVneOpRegBase : public OpRewritePattern<CompareOp> {
  using OpRewritePattern<CompareOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CompareOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() || op.getCompareFn() != CompareFn::vne) {
      return failure();
    }

    auto dpsOp = llvm::dyn_cast<DestinationStyleOpInterface>(op.getOperation());
    if (!dpsOp) {
      op->emitError("NormalizeCmpVneOpRegBase: operation does not implement "
                    "DestinationStyleOpInterface");
      return failure();
    }

    auto inputs = dpsOp.getDpsInputs();
    Value output = dpsOp.getDpsInits()[0];
    Location loc = op->getLoc();

    Value veqResult = NormalizeTraitsBase::createCmpOp(
        rewriter, loc, inputs[0], inputs[1], CompareKind::EQ);
    Value vnotResult = NormalizeTraitsBase::createUnaryOp(
        rewriter, loc, veqResult, output, UnaryKind::Not);

    rewriter.replaceOp(op, vnotResult);
    return success();
  }
};

struct HFusionCmpTraits : public NormalizeTraitsBase {
  static bool shouldNormalizeCmp(CompareOp op) {
    // hfusion::CompareOp is used in cast op when casting to bool(int1).
    // Overflowmode annotation mark is useless in this case,
    // and would cause redundant vf in PreVectorizationFusion Pass.
    // So here we pair and delete overflow mark on CompareOp.
    return op.hasPureTensorSemantics();
  }
};

using NormalizeCmpOp = mlir::NormalizeCmpOpTemplate<CompareOp, HFusionCmpTraits>;

struct HFusionIsInfNanNormalizeTraitsBase : public NormalizeTraitsBase {
  static bool isSupportedElementType(Type elemType) {
    return elemType.isF16() || elemType.isBF16() || elemType.isF32();
  }

  // HFusion isinf/isnan are not DestinationStyleOpInterface ops today.
  // They expose one input / one result through getInput()/getOutput(), so the
  // shared template cannot use the same DPS accessor shape as HIVM here.
  template <typename OpTy>
  static Value getInput(OpTy op) {
    return op.getInput();
  }

  template <typename OpTy>
  static Value getOutput(OpTy op) {
    return op.getOutput();
  }

  /// Converts the intermediate integer mask in `{0, 1}` to the final bool
  /// result tensor by reusing the op's destination and issuing an explicit
  /// `hfusion.cast(... -> i1)`.
  static Value lowerIntMaskToBoolResult(PatternRewriter &rewriter, Location loc,
                                        Value input, Value output) {
    return NormalizeTraitsBase::createCastOp(
        rewriter, loc, input, getElementTypeOrSelf(output.getType()),
        CastRoundKind::RInt, output);
  }
};

/// Normalizes `hfusion.is_inf` to existing HFusion primitive ops:
///   bitcast -> vand(sign_mask) -> add(-inf_bits) -> bitcast -> abs
///   -> bitcast -> min_signed(1) -> mul(-1) -> add(1) -> cast(i1)
struct HFusionIsInfTraits : public HFusionIsInfNanNormalizeTraitsBase {
  static bool shouldNormalize(hfusion::IsInfOp) { return true; }
};

/// Normalizes `hfusion.is_nan` to existing HFusion primitive ops:
///   bitcast -> vand(sign_mask) -> add(-inf_bits) -> min_signed(1)
///   -> max_signed(0) -> cast(i1)
struct HFusionIsNanTraits : public HFusionIsInfNanNormalizeTraitsBase {
  static bool shouldNormalize(hfusion::IsNanOp) { return true; }
};

using NormalizeIsInfOpRegBase =
    mlir::NormalizeIsInfOpTemplate<hfusion::IsInfOp, HFusionIsInfTraits>;
using NormalizeIsNanOpRegBase =
    mlir::NormalizeIsNanOpTemplate<hfusion::IsNanOp, HFusionIsNanTraits>;

/// normalize i8/i32 CompareOp
///   i8 -> f16
///   i32 -> i64 (except vne and veq)
///
/// Branch 1: normalize `i8` compare to `f16` compare.
/// Example:
///   x0 = [1, -3, 7, 0] : tensor<4xi8>
///   x1 = [1,  2, 7, 9] : tensor<4xi8>
///   y = cmp x0, x1 {veq}
/// is normalized to:
///   x0_cast = cast x0 -> tensor<...xf16>
///   x1_cast = cast x1 -> tensor<...xf16>
///   y = cmp x0_cast, x1_cast {veq}
///
/// Branch 2: normalize ordered `i32` compare to `i64` compare.
/// Example:
///   x0 = [10, -5,  3, 8] : tensor<4xi32>
///   x1 = [12, -5, -1, 9] : tensor<4xi32>
///   y = cmp x0, x1 {vlt}
/// is normalized to:
///   x0_cast = cast x0 -> tensor<...xi64>
///   x1_cast = cast x1 -> tensor<...xi64>
///   y = cmp x0_cast, x1_cast {vlt}
///
/// The widened compare is described by the predicate to use on the widened
/// operands and whether those operands must be cast as unsigned.
struct NormalizeI8I32CmpOpRegBase : public OpRewritePattern<CompareOp> {
  using OpRewritePattern<CompareOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CompareOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    auto dpsOp = llvm::dyn_cast<DestinationStyleOpInterface>(op.getOperation());
    if (!dpsOp) {
      op->emitError("NormalizeI8I32CmpOpRegBase: operation does not implement "
                    "DestinationStyleOpInterface");
      return failure();
    }

    auto inputs = dpsOp.getDpsInputs();
    Value lhs = inputs[0];
    Value rhs = inputs[1];
    Type lhsElemType = getElementTypeOrSelf(lhs.getType());
    Type rhsElemType = getElementTypeOrSelf(rhs.getType());
    if (lhsElemType != rhsElemType) {
      op->emitError(
          "NormalizeI8I32CmpOpRegBase: lhs and rhs elemType mismatch");
      return failure();
    }

    CompareFn compareFn = op.getCompareFn();
    bool isEqOrNe = compareFn == CompareFn::veq || compareFn == CompareFn::vne;

    Type targetType;
    if (lhsElemType.isInteger(8)) {
      targetType = rewriter.getF16Type();
    } else if (lhsElemType.isInteger(32) && !isEqOrNe) {
      targetType = rewriter.getI64Type();
    } else {
      return failure();
    }

    Value lhsInit = utils::createEmptyOpWithTargetElemType(
        rewriter, op->getLoc(), lhs, targetType);
    Value castLhs = NormalizeTraitsBase::createCastOp(
        rewriter, op->getLoc(), lhs, targetType, CastRoundKind::Default,
        lhsInit);
    Value rhsInit = utils::createEmptyOpWithTargetElemType(
        rewriter, op->getLoc(), rhs, targetType);
    Value castRhs = NormalizeTraitsBase::createCastOp(
        rewriter, op->getLoc(), rhs, targetType, CastRoundKind::Default,
        rhsInit);
    Value cmp = NormalizeTraitsBase::createCmpOp(rewriter, op->getLoc(),
                                                 castLhs, castRhs, op);
    rewriter.replaceOp(op, cmp);
    return success();
  }
};

/// Normalizes `vxor(x, y)` to:
///   tmp_or = vor(x, y)
///   tmp_and = vand(x, y)
///   tmp_not = vnot(tmp_and)
///   result = vand(tmp_not, tmp_or)
struct NormalizeXorOpRegBase
    : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() ||
        op.getFun() != hfusion::BinaryFn::vxor) {
      return failure();
    }

    auto dpsOp = llvm::dyn_cast<DestinationStyleOpInterface>(op.getOperation());
    if (!dpsOp) {
      op->emitError("NormalizeXorOpRegBase: operation does not implement "
                    "DestinationStyleOpInterface");
      return failure();
    }

    Value lhs = dpsOp.getDpsInputs()[0];
    Value rhs = dpsOp.getDpsInputs()[1];
    Value output = dpsOp.getDpsInits()[0];
    Location loc = op->getLoc();
    Value orInit = utils::createEmptyOp(rewriter, loc, output);
    Value orValue = NormalizeTraitsBase::createBinaryOp(rewriter, loc, lhs, rhs,
                                                        orInit, BinaryKind::Or);
    Value andInit = utils::createEmptyOp(rewriter, loc, output);
    Value andValue = NormalizeTraitsBase::createBinaryOp(
        rewriter, loc, lhs, rhs, andInit, BinaryKind::And);
    Value notValue = NormalizeTraitsBase::createUnaryOp(
        rewriter, loc, andValue, andValue, UnaryKind::Not);
    Value resultInit = utils::createEmptyOp(rewriter, loc, output);
    Value result = NormalizeTraitsBase::createBinaryOp(
        rewriter, loc, notValue, orValue, resultInit, BinaryKind::And);
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// normalize shift i8 as bellow
/// eg.
///   %res = shift %src : i8
/// is normalized to
///   %tmp0 = cast %src i8 to i16
///   %tmp1 = shift %tmp0 : i16
///   %res = cast %tmp1 i16 to i8
struct HFusionShiftI8ToI16Traits : public NormalizeTraitsBase {
  static bool shouldNormalizeShift(hfusion::ElemwiseBinaryOp op) {
    if (!op.hasPureTensorSemantics())
      return false;
    auto fun = op.getFun();
    return fun == hfusion::BinaryFn::shli || fun == hfusion::BinaryFn::shrsi ||
           fun == hfusion::BinaryFn::shrui;
  }

  static CastSignKind getShiftCastSignKind(hfusion::ElemwiseBinaryOp op) {
    auto fun = op.getFun();
    return (fun == hfusion::BinaryFn::shrui || fun == hfusion::BinaryFn::shli)
               ? CastSignKind::Unsigned
               : CastSignKind::Signed;
  }
};

using NormalizeShiftI8ToI16RegBase =
    mlir::NormalizeShiftI8ToI16OpTemplate<hfusion::ElemwiseBinaryOp,
                                          HFusionShiftI8ToI16Traits>;

void populateNormalizeI8I32CmpPatterns(RewritePatternSet &patterns) {
  if (NormalizeTraitsBase::isMembasedArch())
    patterns.add<NormalizeI8I32CmpOpRegBase>(patterns.getContext());
}

void populateNormalizeCmpToCastPatterns(RewritePatternSet &patterns) {
  if (NormalizeTraitsBase::isMembasedArch())
    patterns.add<NormalizeCmpToCastOpRegBase>(patterns.getContext());
}

void populateNormalizeComparisonCleanupPatterns(RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<NormalizeCmpOp>(ctx);
  patterns.add<NormalizeIsInfOpRegBase>(ctx);
  patterns.add<NormalizeIsNanOpRegBase>(ctx);
}

void populateNormalizeBitwiseComparisonPatterns(RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  if (NormalizeTraitsBase::isMembasedArch()) {
    patterns.add<NormalizeXorOpRegBase>(ctx);
    patterns.add<NormalizeShiftI8ToI16RegBase>(ctx);
  }
}

void populateNormalizeShiftI8ToI16(RewritePatternSet &patterns) {
  if (NormalizeTraitsBase::isRegbasedArch())
    patterns.add<NormalizeShiftI8ToI16RegBase>(patterns.getContext());
}

void populateNormalizeCmpVnePatterns(RewritePatternSet &patterns) {
  if (NormalizeTraitsBase::isMembasedArch())
    patterns.add<NormalizeCmpVneOpRegBase>(patterns.getContext());
}
} // namespace mlir::hfusion
