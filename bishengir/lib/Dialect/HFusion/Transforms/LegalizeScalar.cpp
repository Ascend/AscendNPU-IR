//===--------- LegalizeScalar.cpp - Legalize Scalar Op Pass ---------------===//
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

#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/IR/HFusionImpl.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tosa/Utils/ConversionUtils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "hfusion-legalize-scalar"

namespace mlir {
#define GEN_PASS_DEF_LEGALIZESCALARPASS
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hfusion;

template <typename OpType>
struct LegalizeScalarArithOps : public OpRewritePattern<OpType> {
public:
  using OpRewritePattern<OpType>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpType op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    Type elemType = lhs.getType();

    if (op->template getParentOfType<linalg::LinalgOp>()) {
      return failure();
    }

    if constexpr (std::is_same_v<arith::AddFOp, OpType>) {
      if (!elemType.isBF16()) {
        return failure();
      }
    } else if constexpr (std::is_same_v<arith::SubFOp, OpType>) {
      if (!elemType.isBF16()) {
        return failure();
      }
    } else if constexpr (std::is_same_v<arith::MulFOp, OpType>) {
      if (!elemType.isBF16()) {
        return failure();
      }
    } else if constexpr (std::is_same_v<arith::DivFOp, OpType>) {
      if (!elemType.isBF16()) {
        return failure();
      }
    } else if constexpr (std::is_same_v<arith::RemFOp, OpType>) {
      if (!(elemType.isF16() || elemType.isBF16() || elemType.isF32())) {
        return failure();
      }
    } else if constexpr (std::is_same_v<arith::MinimumFOp, OpType> ||
                         std::is_same_v<arith::MaximumFOp, OpType>) {
      if (!elemType.isF16()) {
        return failure();
      }
    } else if constexpr (std::is_same_v<arith::CmpFOp, OpType>) {
      if (!elemType.isBF16()) {
        return failure();
      }
    }

    auto tensorTy = RankedTensorType::get({1}, elemType);
    Value lhsTensor =
        rewriter.create<tensor::FromElementsOp>(loc, tensorTy, lhs);
    Value rhsTensor =
        rewriter.create<tensor::FromElementsOp>(loc, tensorTy, rhs);

    Value tensorOp;
    if constexpr (std::is_same_v<arith::CmpFOp, OpType>) {
      tensorOp = rewriter.create<arith::CmpFOp>(loc, op.getPredicate(),
                                                lhsTensor, rhsTensor);
    } else if constexpr (std::is_same_v<arith::MinimumFOp, OpType> ||
                         std::is_same_v<arith::MaximumFOp, OpType>) {
      tensorOp = rewriter.create<OpType>(loc, lhsTensor, rhsTensor,
                                         op.getFastmathAttr());
    } else {
      tensorOp = rewriter.create<OpType>(loc, lhsTensor, rhsTensor);
    }
    auto extractIndex = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    SmallVector<Value> indices = {extractIndex};
    auto extractOp = rewriter.create<tensor::ExtractOp>(loc, tensorOp, indices);

    rewriter.replaceOp(op, extractOp);
    return success();
  }
};

struct LegalizeSelectLikeUiToFp : public OpRewritePattern<arith::UIToFPOp> {
  using OpRewritePattern<arith::UIToFPOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::UIToFPOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    Value input = op.getIn();
    Value output = op.getOut();
    if (!input.getType() || !output.getType()) {
      return failure();
    }

    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto outputType = dyn_cast<RankedTensorType>(output.getType());
    if (!inputType || !outputType) {
      return failure();
    }
    if (inputType.getRank() != outputType.getRank()) {
      return failure();
    }
    auto inputRank = inputType.getRank();

    if (!inputType.getElementType().isInteger(1)) {
      return failure();
    }
    auto outputElementType = dyn_cast<FloatType>(outputType.getElementType());
    if (!outputElementType) {
      return failure();
    }

    for (int i = 0; i < inputRank; i++) {
      auto inDim = inputType.getDimSize(i);
      auto outDim = outputType.getDimSize(i);
      if (ShapedType::isDynamic(inDim) || ShapedType::isDynamic(outDim)) {
        return failure();
      }
      if (inDim != outDim) {
        return failure();
      }
    }
    auto zeros = createFilledTensor(rewriter, loc, outputType, 0);
    auto ones = createFilledTensor(rewriter, loc, outputType, 1);
    auto outEmpty = utils::createEmptyOp(rewriter, loc, output);
    auto select = rewriter.create<hfusion::SelectOp>(
        loc, TypeRange{outputType}, ValueRange{input, ones, zeros},
        ValueRange{outEmpty});

    rewriter.replaceOp(op, select);
    return success();
  }

private:
  static Value createFilledTensor(PatternRewriter &rewriter, Location loc,
                                  RankedTensorType type, double value) {
    auto elementType = cast<FloatType>(type.getElementType());

    Value scalar = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elementType, value));
    Value empty =
        rewriter.create<tensor::EmptyOp>(loc, type.getShape(), elementType);
    return rewriter.create<linalg::FillOp>(loc, scalar, empty).getResult(0);
  }
};

template <typename OpType>
struct LegalizeScalarMathOps : public OpRewritePattern<OpType> {
public:
  using OpRewritePattern<OpType>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpType op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getOperand();
    Type elemType = op.getResult().getType();

    if (op->template getParentOfType<linalg::LinalgOp>()) {
      return failure();
    }

    if constexpr (std::is_same_v<math::SqrtOp, OpType>) {
      if (!(elemType.isF16() || elemType.isBF16())) {
        return failure();
      }
    }

    auto tensorTy = RankedTensorType::get({1}, elemType);
    Value inputTensor =
        rewriter.create<tensor::FromElementsOp>(loc, tensorTy, input);

    Value tensorOp = rewriter.create<OpType>(loc, inputTensor);
    auto extractIndex = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    SmallVector<Value> indices = {extractIndex};
    auto extractOp = rewriter.create<tensor::ExtractOp>(loc, tensorOp, indices);

    rewriter.replaceOp(op, extractOp);
    return success();
  }
};

template <typename OpType>
struct LegalizeScalarCastOps : public OpRewritePattern<OpType> {
public:
  using OpRewritePattern<OpType>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpType op,
                                PatternRewriter &rewriter) const final {
    Location loc = op.getLoc();
    Value input = op.getOperand();
    Type inType = input.getType();
    Type outType = op.getResult().getType();

    if (op->template getParentOfType<linalg::LinalgOp>()) {
      return failure();
    }

    if constexpr (std::is_same_v<arith::SIToFPOp, OpType>) {
      const bool isI8ToBF16 = inType.isInteger(8) && outType.isBF16();
      const bool isI32ToBF16 = inType.isInteger(32) && outType.isBF16();
      if (!(isI8ToBF16 || isI32ToBF16)) {
        return failure();
      }
    } else if constexpr (std::is_same_v<arith::FPToSIOp, OpType>) {
      const bool isBF16ToI8 = inType.isBF16() && outType.isInteger(8);
      const bool isBF16ToI16 = inType.isBF16() && outType.isInteger(16);
      const bool isBF16ToI32 = inType.isBF16() && outType.isInteger(32);
      if (!(isBF16ToI8 || isBF16ToI16 || isBF16ToI32)) {
        return failure();
      }
    } else if constexpr (std::is_same_v<arith::UIToFPOp, OpType>) {
      const bool isU8ToBF16 = inType.isInteger(8) && outType.isBF16();
      const bool isU32ToBF16 = inType.isInteger(32) && outType.isBF16();
      if (!(isU8ToBF16 || isU32ToBF16)) {
        return failure();
      }
    } else if constexpr (std::is_same_v<arith::FPToUIOp, OpType>) {
      const bool isBF16ToU8 = inType.isBF16() && outType.isInteger(8);
      const bool isBF16ToU16 = inType.isBF16() && outType.isInteger(16);
      if (!(isBF16ToU8 || isBF16ToU16)) {
        return failure();
      }
    }

    auto inTensorTy = RankedTensorType::get({1}, inType);
    auto outTensorTy = RankedTensorType::get({1}, outType);
    auto i32TensorTy = RankedTensorType::get({1}, rewriter.getI32Type());
    Value inTensor =
        rewriter.create<tensor::FromElementsOp>(loc, inTensorTy, input);

    Value tensorOp;
    if constexpr (std::is_same_v<arith::FPToSIOp, OpType>) {
      const bool isBF16ToI8 = inType.isBF16() && outType.isInteger(8);
      const bool isBF16ToI16 = inType.isBF16() && outType.isInteger(16);
      if (isBF16ToI8 || isBF16ToI16) {
        Value i32TensorOp =
            rewriter.create<arith::FPToSIOp>(loc, i32TensorTy, inTensor);
        tensorOp =
            rewriter.create<arith::TruncIOp>(loc, outTensorTy, i32TensorOp);
      }
    } else if constexpr (std::is_same_v<arith::FPToUIOp, OpType>) {
      const bool isBF16ToU8 = inType.isBF16() && outType.isInteger(8);
      const bool isBF16ToU16 = inType.isBF16() && outType.isInteger(16);
      if (isBF16ToU8 || isBF16ToU16) {
        Value i32TensorOp =
            rewriter.create<arith::FPToUIOp>(loc, i32TensorTy, inTensor);
        tensorOp =
            rewriter.create<arith::TruncIOp>(loc, outTensorTy, i32TensorOp);
      }
    } else {
      tensorOp = rewriter.create<OpType>(loc, outTensorTy, inTensor);
    }
    auto extractIndex = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    SmallVector<Value> indices = {extractIndex};
    auto extractOp = rewriter.create<tensor::ExtractOp>(loc, tensorOp, indices);

    rewriter.replaceOp(op, extractOp);
    return success();
  }
};

/// For narrow unsigned integer to bf16 conversions the hardware does not
/// natively support the direct cast. Extend the operand to i32 first, then
/// promote i32 to bf16 via tensor<1> (same strategy as
/// LegalizeScalarCastOps<UIToFPOp>).
///
/// Before:
///   %res = arith.uitofp %a : i16 to bf16
/// After:
///   %ext = arith.extui %a : i16 to i32
///   %ta = tensor.from_elements %ext : tensor<1xi32>
///   %tr = arith.uitofp %ta : tensor<1xi32> to tensor<1xbf16>
///   %res = tensor.extract %tr[%c0] : tensor<1xbf16>
struct LegalizeNarrowUIToBF16 : public OpRewritePattern<arith::UIToFPOp> {
  using OpRewritePattern<arith::UIToFPOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::UIToFPOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = op.getType();
    if (!resultType.isBF16()) {
      return failure();
    }

    auto operandType = op.getOperand().getType();
    auto intOperandType = dyn_cast<IntegerType>(operandType);
    if (!intOperandType || intOperandType.getWidth() >= 32) {
      return failure();
    }

    auto loc = op.getLoc();
    auto i32Type = rewriter.getI32Type();

    Value extI32 =
        rewriter.create<arith::ExtUIOp>(loc, i32Type, op.getOperand());

    auto inTensorTy = RankedTensorType::get({1}, i32Type);
    auto outTensorTy = RankedTensorType::get({1}, resultType);
    Value inTensor =
        rewriter.create<tensor::FromElementsOp>(loc, inTensorTy, extI32);
    Value tensorOp =
        rewriter.create<arith::UIToFPOp>(loc, outTensorTy, inTensor);
    auto extractIndex = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    SmallVector<Value> indices = {extractIndex};
    auto extractOp = rewriter.create<tensor::ExtractOp>(loc, tensorOp, indices);

    rewriter.replaceOp(op, extractOp);
    return success();
  }
};

/// For narrow signed integer to bf16 conversions the hardware does not
/// natively support the direct cast. Extend the operand to i32 first, then
/// promote i32 to bf16 via tensor<1> (same strategy as
/// LegalizeScalarCastOps<SIToFPOp>).
///
/// Before:
///   %res = arith.sitofp %a : i16 to bf16
/// After:
///   %ext = arith.extsi %a : i16 to i32
///   %ta = tensor.from_elements %ext : tensor<1xi32>
///   %tr = arith.sitofp %ta : tensor<1xi32> to tensor<1xbf16>
///   %res = tensor.extract %tr[%c0] : tensor<1xbf16>
struct LegalizeNarrowSIToBF16 : public OpRewritePattern<arith::SIToFPOp> {
  using OpRewritePattern<arith::SIToFPOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SIToFPOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = op.getType();
    if (!resultType.isBF16()) {
      return failure();
    }

    auto operandType = op.getOperand().getType();
    auto intOperandType = dyn_cast<IntegerType>(operandType);
    if (!intOperandType || intOperandType.getWidth() >= 32) {
      return failure();
    }

    auto loc = op.getLoc();
    auto i32Type = rewriter.getI32Type();

    Value extI32 =
        rewriter.create<arith::ExtSIOp>(loc, i32Type, op.getOperand());

    auto inTensorTy = RankedTensorType::get({1}, i32Type);
    auto outTensorTy = RankedTensorType::get({1}, resultType);
    Value inTensor =
        rewriter.create<tensor::FromElementsOp>(loc, inTensorTy, extI32);
    Value tensorOp =
        rewriter.create<arith::SIToFPOp>(loc, outTensorTy, inTensor);
    auto extractIndex = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    SmallVector<Value> indices = {extractIndex};
    auto extractOp = rewriter.create<tensor::ExtractOp>(loc, tensorOp, indices);

    rewriter.replaceOp(op, extractOp);
    return success();
  }
};

/// For i64 to bf16 sitofp conversions the hardware does not natively support
/// the direct cast. Convert i64 to f32 first, then truncate f32 to bf16.
///
/// Before:
///   %res = arith.sitofp %a : i64 to bf16
/// After:
///   %f32 = arith.sitofp %a : i64 to f32
///   %res = arith.truncf %f32 : f32 to bf16
struct LegalizeWideSIToNarrowFP : public OpRewritePattern<arith::SIToFPOp> {
  using OpRewritePattern<arith::SIToFPOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SIToFPOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = op.getType();
    if (!resultType.isBF16()) {
      return failure();
    }

    auto operandType = op.getOperand().getType();
    auto intOperandType = dyn_cast<IntegerType>(operandType);
    if (!intOperandType || intOperandType.getWidth() <= 32) {
      return failure();
    }

    auto loc = op.getLoc();
    auto f32Type = rewriter.getF32Type();

    Value f32Val =
        rewriter.create<arith::SIToFPOp>(loc, f32Type, op.getOperand());
    Value bf16Val = rewriter.create<arith::TruncFOp>(loc, resultType, f32Val);

    rewriter.replaceOp(op, bf16Val);
    return success();
  }
};

/// For u64 to f16/bf16 uitofp conversions the hardware does not natively
/// support the direct cast. Convert u64 to f32 first, then truncate f32 to
/// the target type.
///
/// Before:
///   %res = arith.uitofp %a : u64 to bf16
/// After:
///   %f32 = arith.uitofp %a : u64 to f32
///   %res = arith.truncf %f32 : f32 to bf16
///
/// Before:
///   %res = arith.uitofp %a : u64 to f16
/// After:
///   %f32 = arith.uitofp %a : u64 to f32
///   %res = arith.truncf %f32 : f32 to f16
struct LegalizeWideUIToNarrowFP : public OpRewritePattern<arith::UIToFPOp> {
  using OpRewritePattern<arith::UIToFPOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::UIToFPOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = op.getType();
    if (!isa<Float16Type, BFloat16Type>(resultType)) {
      return failure();
    }

    auto operandType = op.getOperand().getType();
    auto intOperandType = dyn_cast<IntegerType>(operandType);
    if (!intOperandType || intOperandType.getWidth() <= 32) {
      return failure();
    }

    auto loc = op.getLoc();
    auto f32Type = rewriter.getF32Type();

    Value f32Val =
        rewriter.create<arith::UIToFPOp>(loc, f32Type, op.getOperand());
    Value truncVal = rewriter.create<arith::TruncFOp>(loc, resultType, f32Val);

    rewriter.replaceOp(op, truncVal);
    return success();
  }
};

/// Scalar fp8 narrowing and widening casts are not lowered directly by the
/// RegBase backend; a scalar f32 to f8E4M3FN truncf would otherwise reach the
/// backend and degrade into a truncation of the low byte of the f32 bit
/// pattern. Route both directions through a length-1 tensor so the existing
/// tensor cast path (ArithToHFusion -> hfusion.cast with RINT) handles them.
///
/// The match is restricted to the type pairs that path actually supports,
/// f16/bf16/f32 <-> f8E4M3FN/f8E5M2 in the matching direction. Promoting
/// anything else, f64 <-> fp8 for instance, would only move the failure into
/// ArithToHFusion::selectRoundMode, which reports a fatal error for those
/// pairs.
///
/// Before:
///   %res = arith.truncf %x : f32 to f8E4M3FN
/// After:
///   %t   = tensor.from_elements %x : tensor<1xf32>
///   %c   = arith.truncf %t : tensor<1xf32> to tensor<1xf8E4M3FN>
///   %res = tensor.extract %c[%c0] : tensor<1xf8E4M3FN>
template <typename CastOpType>
struct LegalizeScalarFp8Cast : public OpRewritePattern<CastOpType> {
  using OpRewritePattern<CastOpType>::OpRewritePattern;

  LogicalResult matchAndRewrite(CastOpType op,
                                PatternRewriter &rewriter) const override {
    Type srcType = op.getIn().getType();
    Type dstType = op.getOut().getType();

    // Match only the directions and type pairs the tensor cast path supports.
    // The predicates look through shaped types, so tensor casts are rejected
    // by the explicit guard below rather than falling out of these checks.
    if constexpr (std::is_same_v<CastOpType, arith::TruncFOp>) {
      if (!isWideFloatElementType(srcType) || !isFp8ElementType(dstType))
        return failure();
    } else {
      if (!isFp8ElementType(srcType) || !isWideFloatElementType(dstType))
        return failure();
    }
    // Tensor casts already take the hfusion.cast path.
    if (isa<ShapedType>(srcType) || isa<ShapedType>(dstType))
      return failure();
    if (op->template getParentOfType<linalg::LinalgOp>())
      return failure();

    // The tensor cast path always rounds to nearest even (it derives the mode
    // from the element types, see ArithToHFusion::selectRoundMode). Honoring
    // any other explicit mode is therefore impossible here, and emitting a
    // differently rounded result is not an acceptable substitute, so reject
    // the cast with a diagnostic. A request for to_nearest_even matches what
    // the path produces and is accepted silently.
    if (auto roundingOp =
            dyn_cast<arith::ArithRoundingModeInterface>(op.getOperation())) {
      if (auto modeAttr = roundingOp.getRoundingModeAttr()) {
        if (modeAttr.getValue() != arith::RoundingMode::to_nearest_even) {
          op->emitError("[hfusion-legalize-scalar]: rounding mode '")
              << arith::stringifyRoundingMode(modeAttr.getValue())
              << "' is not supported for a scalar fp8 cast; the tensor "
                 "lowering pipeline only implements round-to-nearest-even";
          return failure();
        }
      }
    }

    Location loc = op.getLoc();
    auto srcTensorTy = RankedTensorType::get({1}, srcType);
    auto dstTensorTy = RankedTensorType::get({1}, dstType);

    Value srcTensor =
        rewriter.create<tensor::FromElementsOp>(loc, srcTensorTy, op.getIn());
    // Forward the optional attributes; the default builder would drop them.
    Value castTensor;
    if constexpr (std::is_same_v<CastOpType, arith::TruncFOp>) {
      castTensor = rewriter.create<arith::TruncFOp>(loc, dstTensorTy, srcTensor,
                                                    op.getRoundingmodeAttr(),
                                                    op.getFastmathAttr());
    } else {
      castTensor = rewriter.create<arith::ExtFOp>(loc, dstTensorTy, srcTensor,
                                                  op.getFastmathAttr());
    }
    auto c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value extracted =
        rewriter.create<tensor::ExtractOp>(loc, castTensor, ValueRange{c0});

    rewriter.replaceOp(op, extracted);
    return success();
  }

private:
  static bool isFp8ElementType(Type type) {
    Type elemType = getElementTypeOrSelf(type);
    return isa<Float8E4M3FNType>(elemType) || isa<Float8E5M2Type>(elemType);
  }

  // The wider side of the pairs ArithToHFusion::selectRoundMode accepts for an
  // fp8 cast. f64 is deliberately excluded: that pair is not supported there.
  static bool isWideFloatElementType(Type type) {
    Type elemType = getElementTypeOrSelf(type);
    return elemType.isF32() || elemType.isF16() || elemType.isBF16();
  }
};

void populateLegalizeScalarConversionPatterns(RewritePatternSet &patterns) {
  patterns.add<LegalizeScalarArithOps<arith::AddFOp>>(patterns.getContext());
  patterns.add<LegalizeScalarArithOps<arith::SubFOp>>(patterns.getContext());
  patterns.add<LegalizeScalarArithOps<arith::MulFOp>>(patterns.getContext());
  patterns.add<LegalizeScalarArithOps<arith::DivFOp>>(patterns.getContext());
  patterns.add<LegalizeScalarArithOps<arith::RemFOp>>(patterns.getContext());
  patterns.add<LegalizeScalarArithOps<arith::CmpFOp>>(patterns.getContext());
  patterns.add<LegalizeScalarArithOps<arith::MinimumFOp>>(
      patterns.getContext());
  patterns.add<LegalizeScalarArithOps<arith::MaximumFOp>>(
      patterns.getContext());
  patterns.add<LegalizeScalarMathOps<math::SqrtOp>>(patterns.getContext());
  patterns.add<LegalizeScalarCastOps<arith::SIToFPOp>>(patterns.getContext());
  patterns.add<LegalizeScalarCastOps<arith::FPToSIOp>>(patterns.getContext());
  patterns.add<LegalizeScalarCastOps<arith::UIToFPOp>>(patterns.getContext());
  patterns.add<LegalizeScalarCastOps<arith::FPToUIOp>>(patterns.getContext());
  patterns.add<LegalizeSelectLikeUiToFp>(patterns.getContext());
  patterns.add<LegalizeNarrowUIToBF16>(patterns.getContext());
  patterns.add<LegalizeNarrowSIToBF16>(patterns.getContext());
  patterns.add<LegalizeWideSIToNarrowFP>(patterns.getContext());
  patterns.add<LegalizeWideUIToNarrowFP>(patterns.getContext());
  patterns.add<LegalizeScalarFp8Cast<arith::TruncFOp>>(patterns.getContext());
  patterns.add<LegalizeScalarFp8Cast<arith::ExtFOp>>(patterns.getContext());
}

namespace {
struct LegalizeScalarPass
    : public impl::LegalizeScalarPassBase<LegalizeScalarPass> {
  void runOnOperation() override;
};
} // namespace

void LegalizeScalarPass::runOnOperation() {
  auto module = getOperation();
  RewritePatternSet patterns(&getContext());
  populateLegalizeScalarConversionPatterns(patterns);
  if (failed(applyPatternsGreedily(module, std::move(patterns)))) {
    signalPassFailure();
  }
}

std::unique_ptr<Pass> mlir::hfusion::createLegalizeScalarPass() {
  return std::make_unique<LegalizeScalarPass>();
}
