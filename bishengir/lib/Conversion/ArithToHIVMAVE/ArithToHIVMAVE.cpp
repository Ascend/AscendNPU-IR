//===- ArithToHIVMAVE.cpp - convert arith op to ave op --------------------===//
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

#include "bishengir/Conversion/ArithToHIVMAVE/ArithToHIVMAVE.h"
#include "bishengir/Conversion/HFusionToHIVM/Utils.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVMAVE/Utils/Utils.h"
#include "bishengir/Dialect/HIVMRegbaseIntrins/Utils/RegbaseUtils.h"
#include "bishengir/Dialect/MathExt/IR/MathExt.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#include <type_traits>

#define DEBUG_TYPE "convert-arith-to-hivmave"
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")

namespace mlir {
#define GEN_PASS_DEF_CONVERTARITHTOHIVMAVE
#include "bishengir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace hivm;
using namespace hivmave;
using namespace mlir::hivm::util;

static bool isEligibleVectorType(Type type) {
  if (auto vecType = dyn_cast<VectorType>(type)) {
    unsigned factor = vecType.getElementType().isInteger(64) ? 2 : 1;
    return vecType.getShape().size() == 1 &&
           vecType.getShape()[0] * vecType.getElementTypeBitWidth() <=
               factor * util::VL_BITS;
  }
  return false;
}
namespace {
template <typename T> bool isExactValueEqual(const T &lhs, const T &rhs) {
  if constexpr (std::is_floating_point_v<T>) {
    llvm::APFloat lhsValue(lhs);
    llvm::APFloat rhsValue(rhs);
    return lhsValue.compare(rhsValue) == llvm::APFloat::cmpEqual;
  } else {
    return lhs == rhs;
  }
}

template <typename ArithUnaryOp, typename HivmVFUnaryOp>
struct UnaryOpPattern : public OpConversionPattern<ArithUnaryOp> {
  using OpConversionPattern<ArithUnaryOp>::OpConversionPattern;

  using ArithUnaryOpAdaptor =
      typename OpConversionPattern<ArithUnaryOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(ArithUnaryOp op, ArithUnaryOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto src = adaptor.getOperands()[0];
    auto resType = op.getResult().getType();

    // TODO: need to check whether the operation is in the vector function.
    VectorType resVecType = mlir::dyn_cast<VectorType>(resType);
    if (!resVecType || resVecType.getShape().size() != 1) {
      LLVM_DEBUG(DBGS() << "legalize" << ArithUnaryOp::getOperationName()
                        << "failed."
                        << "\n";);
      return failure();
    }

    Value mask =
        hivmave::findReuseableMaskOrCreateOne(op, resVecType, rewriter);

    auto res = rewriter.create<HivmVFUnaryOp>(loc, resType, src, mask);
    rewriter.replaceOp(op, res);
    return success();
  }
};

template <typename ArithBinaryOp, typename HivmVFBinaryOp>
struct BinaryOpPattern : public OpConversionPattern<ArithBinaryOp> {
  using OpConversionPattern<ArithBinaryOp>::OpConversionPattern;

  using ArithBinaryOpAdaptor =
      typename OpConversionPattern<ArithBinaryOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(ArithBinaryOp op, ArithBinaryOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto lhs = adaptor.getLhs();
    auto rhs = adaptor.getRhs();
    auto resType = op.getResult().getType();

    // TODO: need to check whether the operation is in the vector function.
    VectorType resVecType = mlir::dyn_cast<VectorType>(resType);
    if (!resVecType || resVecType.getShape().size() != 1) {
      LLVM_DEBUG(DBGS() << "legalize" << ArithBinaryOp::getOperationName()
                        << "failed."
                        << "\n";);
      return failure();
    }

    Value mask =
        hivmave::findReuseableMaskOrCreateOne(op, resVecType, rewriter);

    HivmVFBinaryOp res;

    if constexpr (std::is_same_v<ArithBinaryOp, arith::DivUIOp>) {
      res = rewriter.create<HivmVFBinaryOp>(
          loc, resType, lhs, rhs, mask,
          TypeFnAttr::get(op->getContext(), TypeFn::cast_unsigned));
    } else if constexpr (std::is_same_v<ArithBinaryOp, arith::DivSIOp> ||
                         std::is_same_v<ArithBinaryOp, arith::DivFOp>) {
      res = rewriter.create<HivmVFBinaryOp>(
          loc, resType, lhs, rhs, mask,
          TypeFnAttr::get(op->getContext(), TypeFn::cast_signed));
    } else {
      res = rewriter.create<HivmVFBinaryOp>(loc, resType, lhs, rhs, mask);
    }

    // Set this attribute for later use in reduceInitElimination.
    if (op->hasAttr("reductionOp")) {
      res->setAttr("reductionOp", rewriter.getUnitAttr());
    }
    rewriter.replaceOp(op, res);
    return success();
  }
};

template <typename ArithMulExtendOp, typename HivmVFVMULLOp, TypeFn Cast>
struct ArithMulExtendOpPattern : public OpConversionPattern<ArithMulExtendOp> {
  using OpConversionPattern<ArithMulExtendOp>::OpConversionPattern;

  using ArithBinaryOpAdaptor =
      typename OpConversionPattern<ArithMulExtendOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(ArithMulExtendOp op, ArithBinaryOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto lhs = adaptor.getLhs();
    auto rhs = adaptor.getRhs();
    auto lowResType = op.getResult(0).getType();
    auto highResType = op.getResult(1).getType();
    auto resType = op.getResultTypes();
    VectorType lowResVecType = mlir::dyn_cast<VectorType>(lowResType);
    VectorType highResVecType = mlir::dyn_cast<VectorType>(highResType);

    if (!lowResVecType || !highResVecType || resType.size() != 2) {
      LLVM_DEBUG(DBGS() << "legalize" << ArithMulExtendOp::getOperationName()
                        << "failed."
                        << "\n";);
      return failure();
    }

    Value mask =
        hivmave::findReuseableMaskOrCreateOne(op, lowResVecType, rewriter);

    HivmVFVMULLOp res = rewriter.create<HivmVFVMULLOp>(
        loc, resType, lhs, rhs, mask, TypeFnAttr::get(op->getContext(), Cast));
    rewriter.replaceOp(op, {res->getResult(0), res->getResult(1)});
    return success();
  }
};

struct RoundOpPattern : public OpConversionPattern<math::RoundOp> {
  using OpConversionPattern<math::RoundOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::RoundOp op, math::RoundOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto resType = op.getResult().getType();
    auto src = adaptor.getOperands()[0];

    VectorType resVecType = mlir::dyn_cast<VectorType>(resType);
    if (!resVecType) {
      return failure();
    }

    Value mask =
        hivmave::findReuseableMaskOrCreateOne(op, resVecType, rewriter);

    hfusion::RoundModeAttr roundingAttr =
        op->template getAttrOfType<hfusion::RoundModeAttr>("round_mode");
    if (!roundingAttr)
      roundingAttr = hfusion::RoundModeAttr::get(op->getContext(),
                                                 hfusion::RoundMode::ROUND);
    hivm::RoundMode hvRndMode =
        hfusion_conversion_utils::mapRoundModeHFusionToHiVM(
            roundingAttr.getValue());
    hivm::RoundModeAttr rnd =
        hivm::RoundModeAttr::get(op->getContext(), hvRndMode);

    if (roundingAttr.getValue() == hfusion::RoundMode::TRUNCWITHOVERFLOW ||
        roundingAttr.getValue() == hfusion::RoundMode::ODD) {
      llvm::report_fatal_error("Cannot support rounding mode");
    }

    hivmave::VFVtrcOp res =
        rewriter.create<hivmave::VFVtrcOp>(loc, resVecType, src, rnd, mask);
    rewriter.replaceOp(op, res);
    return success();
  }
};

static bool isSignedI8DestMode(hivm::UnsignedMode mode, bool hasUniAttr) {
  if (!hasUniAttr)
    return true;
  return mode == hivm::UnsignedMode::SI2SI || mode == hivm::UnsignedMode::UI2SI;
}

/// Wrapping narrow to 8-bit lanes. The shared helper masks the low byte first
/// because the direct narrowing conversions saturate; see its declaration.
static Operation *createSignedWrapTruncToI8(ConversionPatternRewriter &rewriter,
                                            Location loc, Value src, Value mask,
                                            VectorType outVecType, BoolAttr sat,
                                            VCVT_PartTypeAttr part,
                                            VCVT_PPTypeAttr pp,
                                            hivm::UnsignedModeAttr s2uAttr) {
  return hivmave::createSignedWrapTruncToI8(rewriter, loc, src, mask,
                                            outVecType, sat, part, pp, s2uAttr);
}

template <typename OpToBeConverted>
struct VFTypeConvertionPattern : public OpConversionPattern<OpToBeConverted> {
  using OpConversionPattern<OpToBeConverted>::OpConversionPattern;

  using VFTypeConversionOpAdaptor =
      typename OpConversionPattern<OpToBeConverted>::OpAdaptor;

  LogicalResult
  matchAndRewrite(OpToBeConverted op, VFTypeConversionOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value in = op.getIn();
    Value out = op.getOut();
    Type inType = in.getType();
    Type outType = out.getType();
    if (!(isa<VectorType>(inType) && isa<VectorType>(outType)))
      return failure();
    VectorType inVecType = cast<VectorType>(inType);
    VectorType outVecType = cast<VectorType>(outType);
    Type inElemType = inVecType.getElementType();
    Type outElemType = outVecType.getElementType();
    // When convert data type, the bit width of mask should be consistent with
    // the data type of the larger. For example, if convert i32 to i8, the bit
    // width of mask should be 4, if convert i8 to i32, the bit width of mask
    // should also be 4.
    Value adjustedMask =
        hivmave::findReuseableMaskOrCreateOne(op, outVecType, rewriter);

    // TODO: set these dynamically
    VCVT_PartTypeAttr part =
        VCVT_PartTypeAttr::get(rewriter.getContext(), VCVT_PartType::PART_EVEN);
    VCVT_PPTypeAttr pp =
        VCVT_PPTypeAttr::get(rewriter.getContext(), VCVT_PPType::PP0);

    // When SPR.CTRL[60]=1'b0 (previously init in InitEntryKernel), set `sat` to
    // false for non-saturation mode for `VCVTFI`, `VCVTII` and `VCVTFF` from
    // wider dynamic range to narrower dynamic range.
    // For `VCVTFF` with fdst == f32, e.g. VCVTFF.f162f32, and VTRC.f32 of
    // `VTRC`, only non-saturation mode is supported, with all these attributes
    // neglected.
    BoolAttr sat = rewriter.getBoolAttr(false);

    // Check enable_saturate
    if (auto enableSaturate =
            op->template getAttrOfType<mlir::BoolAttr>("enable_saturate")) {
      sat = enableSaturate;
    }

    hfusion::RoundMode roundingMode;
    hfusion::RoundModeAttr roundingAttr =
        op->template getAttrOfType<hfusion::RoundModeAttr>("round_mode");
    if (!roundingAttr)
      roundingMode = hfusion::RoundMode::ROUND;
    else
      roundingMode = roundingAttr.getValue();

    hivm::RoundMode hvRndMode =
        hfusion_conversion_utils::mapRoundModeHFusionToHiVM(roundingMode);
    hivm::RoundModeAttr rnd =
        hivm::RoundModeAttr::get(op->getContext(), hvRndMode);

    hfusion::UnsignedMode unsignedMode;
    hfusion::UnsignedModeAttr unsignedAttr =
        op->template getAttrOfType<hfusion::UnsignedModeAttr>("unsigned_mode");
    if (!unsignedAttr)
      unsignedMode = hfusion::UnsignedMode::SI2SI;
    else
      unsignedMode = unsignedAttr.getValue();

    hivm::UnsignedMode hvUniMode =
        hfusion_conversion_utils::mapUnsignedModeHFusionToHiVM(unsignedMode);
    hivm::UnsignedModeAttr uni =
        hivm::UnsignedModeAttr::get(op->getContext(), hvUniMode);

    Operation *newOp;
    if constexpr (std::is_same_v<OpToBeConverted, arith::ExtUIOp>) {
      if (inElemType.isSignlessInteger(8) && outElemType.isSignlessInteger(32))
        newOp = rewriter.create<VFExtUIOp>(loc, outVecType, in, adjustedMask,
                                           nullptr, pp);
      else if (outElemType.isSignlessInteger(64) &&
               (inElemType.isSignlessInteger(1) ||
                inElemType.isSignlessInteger(8) ||
                inElemType.isSignlessInteger(16))) {
        auto newElemType = rewriter.getIntegerType(32);
        auto newOutVecType =
            VectorType::get(outVecType.getShape(), newElemType);
        // i8/i16/bool -> i64
        Value maskForI32 =
            hivmave::findReuseableMaskOrCreateOne(op, newOutVecType, rewriter);
        auto i32Op =
            inElemType.isSignlessInteger(8)
                ? rewriter.create<VFExtUIOp>(loc, newOutVecType, in, maskForI32,
                                             nullptr, pp)
                : rewriter.create<VFExtUIOp>(loc, newOutVecType, in, maskForI32,
                                             part, nullptr);
        // i32 -> i64
        Value maskForI64 =
            hivmave::findReuseableMaskOrCreateOne(i32Op, outVecType, rewriter);
        newOp = rewriter.create<VFExtUIOp>(loc, outVecType, i32Op.getResult(),
                                           maskForI64, part, nullptr);
      } else
        newOp = rewriter.create<VFExtUIOp>(loc, outVecType, in, adjustedMask,
                                           part, nullptr);
    } else if constexpr (std::is_same_v<OpToBeConverted, arith::ExtSIOp>) {
      if (inElemType.isSignlessInteger(8) && outElemType.isSignlessInteger(32))
        newOp = rewriter.create<VFExtSIOp>(loc, outVecType, in, adjustedMask,
                                           nullptr, pp);

      // In the initial pass, the transition to i32 is added, but both the
      // PreVectorizationFusion and Canonicalizer passes optimize this process.
      // Therefore, the final choice is to add the i32 transition in the
      // HIVM-level pass ConvertArithToHIVMAVE.
      else if ((inElemType.isSignlessInteger(1) &&
                outElemType.isSignlessInteger(64)) ||
               (inElemType.isSignlessInteger(8) &&
                outElemType.isSignlessInteger(64)) ||
               (inElemType.isSignlessInteger(16) &&
                outElemType.isSignlessInteger(64))) {
        auto newElemType = rewriter.getIntegerType(32);
        auto newOutVecType =
            VectorType::get(outVecType.getShape(), newElemType);
        // i8/i16/bool -> i64
        Value maskForI32 =
            hivmave::findReuseableMaskOrCreateOne(op, newOutVecType, rewriter);
        auto i32Op =
            inElemType.isSignlessInteger(8)
                ? rewriter.create<VFExtSIOp>(loc, newOutVecType, in, maskForI32,
                                             nullptr, pp)
                : rewriter.create<VFExtSIOp>(loc, newOutVecType, in, maskForI32,
                                             part, nullptr);
        // i32 -> i64
        Value maskForI64 =
            hivmave::findReuseableMaskOrCreateOne(i32Op, outVecType, rewriter);
        newOp = rewriter.create<VFExtSIOp>(loc, outVecType, i32Op.getResult(),
                                           maskForI64, part, nullptr);
      } else
        newOp = rewriter.create<VFExtSIOp>(loc, outVecType, in, adjustedMask,
                                           part, nullptr);
    } else if constexpr (std::is_same_v<OpToBeConverted, arith::ExtFOp>) {
      // mode is optional; default Merging.
      newOp = rewriter.create<VFExtFOp>(loc, outVecType, in, adjustedMask, part,
                                        nullptr);
    } else if constexpr (std::is_same_v<OpToBeConverted, arith::TruncIOp>) {
      const bool isI32ToI8 =
          inElemType.isSignlessInteger(32) && outElemType.isSignlessInteger(8);
      const bool isI64ToI16 =
          inElemType.isSignlessInteger(64) && outElemType.isSignlessInteger(16);
      const bool isI64ToI8 =
          inElemType.isSignlessInteger(64) && outElemType.isSignlessInteger(8);
      if (isI32ToI8) {
        hivm::UnsignedModeAttr u2uAttr = hivm::UnsignedModeAttr::get(
            op->getContext(), hivm::UnsignedMode::UI2UI);
        hivm::UnsignedModeAttr s2uAttr = hivm::UnsignedModeAttr::get(
            op->getContext(), hivm::UnsignedMode::SI2UI);
        const bool saturate = sat.getValue();
        const bool signedI8Dest =
            isSignedI8DestMode(hvUniMode, unsignedAttr != nullptr);
        // Wrap truncation keeps the low 8 bits for signed and unsigned
        // destinations alike. Direct s322u8/u322u8 saturates outside
        // [0, 255] even with the sat flag cleared, so mask 0xFF first in
        // every destination mode.
        if (!saturate) {
          newOp =
              createSignedWrapTruncToI8(rewriter, loc, in, adjustedMask,
                                        outVecType, sat, nullptr, pp, s2uAttr);
        } else if (signedI8Dest) {
          auto f16VecType =
              VectorType::get(inVecType.getShape(), rewriter.getF16Type());
          Value maskF16 =
              hivmave::findReuseableMaskOrCreateOne(op, f16VecType, rewriter);
          if (hvUniMode == hivm::UnsignedMode::UI2SI) {
            // No u322s8. VFUIntToFp is u8->f16 only; VFSIntToFp would treat
            // bits as signed, so values >= 2^31 (e.g. 3e9) saturate to -128
            // instead of 127. Saturate u32->u8, then u8->f16->s8.
            auto u8Op = rewriter.create<VFTruncIOp>(
                loc, outVecType, in, adjustedMask, sat, nullptr, pp, u2uAttr);
            auto f16Op = rewriter.create<VFUIntToFpOp>(
                loc, f16VecType, u8Op.getResult(), maskF16, nullptr, part);
            newOp = rewriter.create<VFFpToSIntOp>(
                loc, outVecType, f16Op.getResult(), maskF16, rnd, sat, part);
          } else {
            // No s322s8: saturate SI2SI through f32/f16, which keep sign.
            auto f32VecType =
                VectorType::get(inVecType.getShape(), rewriter.getF32Type());
            Value maskF32 =
                hivmave::findReuseableMaskOrCreateOne(op, f32VecType, rewriter);
            auto f32Op = rewriter.create<VFSIntToFpOp>(loc, f32VecType, in,
                                                       maskF32, rnd, nullptr);
            // mode is optional; default Merging.
            auto f16Op =
                rewriter.create<VFTruncFOp>(loc, f16VecType, f32Op.getResult(),
                                            maskF32, rnd, sat, part, nullptr);
            newOp = rewriter.create<VFFpToSIntOp>(
                loc, outVecType, f16Op.getResult(), maskF16, rnd, sat, part);
          }
        } else if (hvUniMode == hivm::UnsignedMode::SI2UI) {
          newOp = rewriter.create<VFTruncIOp>(loc, outVecType, in, adjustedMask,
                                              sat, nullptr, pp, s2uAttr);
        } else if (hvUniMode == hivm::UnsignedMode::UI2UI) {
          newOp = rewriter.create<VFTruncIOp>(loc, outVecType, in, adjustedMask,
                                              sat, nullptr, pp, u2uAttr);
        } else {
          newOp = rewriter.create<VFTruncIOp>(loc, outVecType, in, adjustedMask,
                                              sat, nullptr, pp, nullptr);
        }
      } else if (isI64ToI8 || isI64ToI16) {
        if (sat.getValue()) {
          hivm::UnsignedModeAttr u2uAttr = hivm::UnsignedModeAttr::get(
              op->getContext(), hivm::UnsignedMode::UI2UI);
          hivm::UnsignedModeAttr u2sAttr = hivm::UnsignedModeAttr::get(
              op->getContext(), hivm::UnsignedMode::UI2SI);
          hivm::UnsignedModeAttr s2uAttr = hivm::UnsignedModeAttr::get(
              op->getContext(), hivm::UnsignedMode::SI2UI);
          auto newElemType = rewriter.getIntegerType(32);
          auto newOutVecType =
              VectorType::get(outVecType.getShape(), newElemType);
          Value maskForU32 = hivmave::findReuseableMaskOrCreateOne(
              op, newOutVecType, rewriter);
          if (isI64ToI16) {
            if (hvUniMode == hivm::UnsignedMode::SI2UI) {
              auto u32Op = rewriter.create<VFTruncIOp>(loc, newOutVecType, in,
                                                       maskForU32, sat, part,
                                                       nullptr, s2uAttr);
              newOp = rewriter.create<VFTruncIOp>(
                  loc, outVecType, u32Op.getResult(), adjustedMask, sat, part,
                  nullptr, u2uAttr);
            } else if (hvUniMode == hivm::UnsignedMode::UI2SI) {
              auto u32Op = rewriter.create<VFTruncIOp>(loc, newOutVecType, in,
                                                       maskForU32, sat, part,
                                                       nullptr, u2uAttr);
              newOp = rewriter.create<VFTruncIOp>(
                  loc, outVecType, u32Op.getResult(), adjustedMask, sat, part,
                  nullptr, u2sAttr);
            } else if (hvUniMode == hivm::UnsignedMode::UI2UI) {
              auto u32Op = rewriter.create<VFTruncIOp>(loc, newOutVecType, in,
                                                       maskForU32, sat, part,
                                                       nullptr, u2uAttr);
              newOp = rewriter.create<VFTruncIOp>(
                  loc, outVecType, u32Op.getResult(), adjustedMask, sat, part,
                  nullptr, u2uAttr);
            } else {
              auto u32Op = rewriter.create<VFTruncIOp>(loc, newOutVecType, in,
                                                       maskForU32, sat, part,
                                                       nullptr, s2uAttr);
              newOp = rewriter.create<VFTruncIOp>(
                  loc, outVecType, u32Op.getResult(), adjustedMask, sat, part,
                  nullptr, u2sAttr);
            }
          } else {
            if (hvUniMode == hivm::UnsignedMode::SI2UI) {
              auto u32Op = rewriter.create<VFTruncIOp>(loc, newOutVecType, in,
                                                       maskForU32, sat, part,
                                                       nullptr, s2uAttr);
              newOp = rewriter.create<VFTruncIOp>(
                  loc, outVecType, u32Op.getResult(), adjustedMask, sat,
                  nullptr, pp, u2uAttr);
            } else if (hvUniMode == hivm::UnsignedMode::UI2SI) {
              // vcvt instr donot support int to int8,
              // use u64->u32->u8->f16->s8 to transfer in saturation mode.
              auto u32Op = rewriter.create<VFTruncIOp>(loc, newOutVecType, in,
                                                       maskForU32, sat, part,
                                                       nullptr, u2uAttr);
              auto u8Op = rewriter.create<VFTruncIOp>(
                  loc, outVecType, u32Op.getResult(), adjustedMask, sat,
                  nullptr, pp, u2uAttr);
              auto f16ElemType = rewriter.getF16Type();
              auto f16OutVecType =
                  VectorType::get(outVecType.getShape(), f16ElemType);
              Value maskForF16 = hivmave::findReuseableMaskOrCreateOne(
                  op, f16OutVecType, rewriter);
              auto f16Op = rewriter.create<VFUIntToFpOp>(
                  loc, f16OutVecType, u8Op.getResult(), adjustedMask, nullptr,
                  part);
              newOp = rewriter.create<VFFpToSIntOp>(
                  loc, outVecType, f16Op.getResult(), adjustedMask, rnd, sat,
                  part);
            } else if (hvUniMode == hivm::UnsignedMode::UI2UI) {
              auto u32Op = rewriter.create<VFTruncIOp>(loc, newOutVecType, in,
                                                       maskForU32, sat, part,
                                                       nullptr, u2uAttr);
              newOp = rewriter.create<VFTruncIOp>(
                  loc, outVecType, u32Op.getResult(), adjustedMask, sat,
                  nullptr, pp, u2uAttr);
            } else {
              auto u32Op = rewriter.create<VFTruncIOp>(loc, newOutVecType, in,
                                                       maskForU32, sat, part,
                                                       nullptr, s2uAttr);
              auto u8Op = rewriter.create<VFTruncIOp>(
                  loc, outVecType, u32Op.getResult(), adjustedMask, sat,
                  nullptr, pp, u2uAttr);
              auto f16ElemType = rewriter.getF16Type();
              auto f16OutVecType =
                  VectorType::get(outVecType.getShape(), f16ElemType);
              Value maskForF16 = hivmave::findReuseableMaskOrCreateOne(
                  op, f16OutVecType, rewriter);
              auto f16Op = rewriter.create<VFUIntToFpOp>(
                  loc, f16OutVecType, u8Op.getResult(), adjustedMask, nullptr,
                  part);
              newOp = rewriter.create<VFFpToSIntOp>(
                  loc, outVecType, f16Op.getResult(), adjustedMask, rnd, sat,
                  part);
            }
          }
        } else {
          auto newElemType = rewriter.getIntegerType(32);
          auto newOutVecType =
              VectorType::get(outVecType.getShape(), newElemType);
          // i64 -> i32
          Value maskForI32 = hivmave::findReuseableMaskOrCreateOne(
              op, newOutVecType, rewriter);
          auto i32Op = rewriter.create<VFTruncIOp>(
              loc, newOutVecType, in, maskForI32, sat, part, nullptr, nullptr);
          hivm::UnsignedModeAttr s2uAttr = hivm::UnsignedModeAttr::get(
              op->getContext(), hivm::UnsignedMode::SI2UI);
          // i32 -> i8/i16. Wrap truncation to i8 needs the 0xFF mask for
          // every destination mode; direct s322u8/u322u8 saturates even with
          // the sat flag cleared.
          if (outElemType.isSignlessInteger(8)) {
            newOp = createSignedWrapTruncToI8(rewriter, loc, i32Op.getResult(),
                                              adjustedMask, outVecType, sat,
                                              nullptr, pp, s2uAttr);
          } else {
            newOp = outElemType.isSignlessInteger(8)
                        ? rewriter.create<VFTruncIOp>(
                              loc, outVecType, i32Op.getResult(), adjustedMask,
                              sat, nullptr, pp, nullptr)
                        : rewriter.create<VFTruncIOp>(
                              loc, outVecType, i32Op.getResult(), adjustedMask,
                              sat, part, nullptr, nullptr);
          }
        }
      } else if (inElemType.isSignlessInteger(16) &&
                 outElemType.isSignlessInteger(8) && !sat.getValue()) {
        // Wrap truncation to i8 keeps the low 8 bits for signed and
        // unsigned destinations alike; direct s162u8/u162u8 saturates.
        hivm::UnsignedModeAttr s2uAttr = hivm::UnsignedModeAttr::get(
            op->getContext(), hivm::UnsignedMode::SI2UI);
        newOp =
            createSignedWrapTruncToI8(rewriter, loc, in, adjustedMask,
                                      outVecType, sat, part, nullptr, s2uAttr);
      } else
        newOp = rewriter.create<VFTruncIOp>(loc, outVecType, in, adjustedMask,
                                            sat, part, nullptr, uni);
    } else if constexpr (std::is_same_v<OpToBeConverted, arith::TruncFOp>) {
      // mode is optional; default Merging.
      newOp = rewriter.create<VFTruncFOp>(loc, outVecType, in, adjustedMask,
                                          rnd, sat, part, nullptr);
    } else if constexpr (std::is_same_v<OpToBeConverted, arith::SIToFPOp>) {
      if (inElemType.isSignlessInteger(64))
        newOp = rewriter.create<VFSIntToFpOp>(loc, outVecType, in, adjustedMask,
                                              rnd, part);
      else if (inElemType.getIntOrFloatBitWidth() ==
               outElemType.getIntOrFloatBitWidth())
        newOp = rewriter.create<VFSIntToFpOp>(loc, outVecType, in, adjustedMask,
                                              rnd, nullptr);
      else
        newOp = rewriter.create<VFSIntToFpOp>(loc, outVecType, in, adjustedMask,
                                              nullptr, part);
    } else if constexpr (std::is_same_v<OpToBeConverted, arith::UIToFPOp>) {
      if (inElemType.isSignlessInteger(8) && outElemType.isF16())
        newOp = rewriter.create<VFUIntToFpOp>(loc, outVecType, in, adjustedMask,
                                              nullptr, part);
      else if (inElemType.isSignlessInteger(16)) {
        auto newElemType = rewriter.getIntegerType(32);
        auto newOutVecType =
            VectorType::get(outVecType.getShape(), newElemType);
        // u16 -> i32
        Value maskForI32 =
            hivmave::findReuseableMaskOrCreateOne(op, newOutVecType, rewriter);
        auto i32Op = rewriter.create<VFExtUIOp>(loc, newOutVecType, in,
                                                maskForI32, part, nullptr);
        // i32 -> f32
        Value maskForf32 =
            hivmave::findReuseableMaskOrCreateOne(i32Op, outVecType, rewriter);
        newOp = rewriter.create<VFSIntToFpOp>(
            loc, outVecType, i32Op.getResult(), maskForf32, rnd, nullptr);
      } else
        newOp = rewriter.create<VFUIntToFpOp>(loc, outVecType, in, adjustedMask,
                                              rnd, part);
    } else if constexpr (std::is_same_v<OpToBeConverted, arith::FPToSIOp> ||
                         std::is_same_v<OpToBeConverted, arith::FPToUIOp>) {
      // arith.fptosi / arith.fptoui truncate toward zero (IEEE 754 / C
      // semantics), e.g. (int)1.75 == 1. These ops carry no round_mode, so
      // the shared `rnd` above would default them to ROUND and compute 1.75
      // as 2. Derive the default for this conversion from the project cast
      // rules (utils::selectRoundMode), which map every float->int cast to
      // TRUNC; an explicit round_mode on the op is still honored via `rnd`.
      // Note: this probe only recognizes an hfusion::RoundModeAttr
      // "round_mode". An arith.fptosi/fptoui produced on the HIVM->Arith path
      // (HIVMToArith.cpp re-attaches a vcast's round_mode as an
      // hivm::RoundModeAttr) is therefore treated here as having no round_mode
      // and defaults to TRUNC. That is safe on the current pipeline because
      // HIVMToArith only feeds HIVMToTritonGPU and never reaches
      // ArithToHIVMAVE; if the two are ever combined, honoring an
      // hivm::RoundModeAttr here (op->hasAttr("round_mode") + generic attr
      // conversion) must be revisited so an explicit rint/truncwithoverflow is
      // not silently dropped.
      hivm::RoundModeAttr fpToIntRnd = rnd;
      if (!op->template getAttrOfType<hfusion::RoundModeAttr>("round_mode"))
        fpToIntRnd = hivm::RoundModeAttr::get(
            op->getContext(),
            hfusion_conversion_utils::mapRoundModeHFusionToHiVM(
                mlir::utils::selectRoundMode<hfusion::RoundMode>(inElemType,
                                                                 outElemType)));
      if constexpr (std::is_same_v<OpToBeConverted, arith::FPToSIOp>) {
        if (inElemType.isF16() && outElemType.isSignlessInteger(32))
          newOp = rewriter.create<VFFpToSIntOp>(
              loc, outVecType, in, adjustedMask, fpToIntRnd, nullptr, part);
        else if (inElemType.getIntOrFloatBitWidth() ==
                 outElemType.getIntOrFloatBitWidth())
          newOp = rewriter.create<VFFpToSIntOp>(
              loc, outVecType, in, adjustedMask, fpToIntRnd,
              rewriter.getBoolAttr(true), nullptr);
        else
          newOp = rewriter.create<VFFpToSIntOp>(
              loc, outVecType, in, adjustedMask, fpToIntRnd, sat, part);
      } else {
        newOp = rewriter.create<VFFpToUIntOp>(loc, outVecType, in, adjustedMask,
                                              fpToIntRnd, sat, part);
      }
    } else
      return failure();

    rewriter.replaceOp(op, newOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// ConstantOp
//===----------------------------------------------------------------------===//

/// Conversion pattern for dense arith.constant.
///
/// Broadcast pattern handles splat dense arith.constant
///
///  BEFORE:
///  ```mlir
///  %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
///  %7 = hivm.hir.ave.pge <ALL> :
///  %8 = hivm.hir.ave.add %6, %cst, %7 : vector<64xf32>, vector<64xi1>
///  ```
///
///  AFTER:
///  ```mlir
///  %cst = arith.constant 1.000000e+00 : f32
///  %8 = hivm.hir.ave.pge <ALL> : vector<64xi1>
///  %9 = hivm.hir.ave.broadcast %cst, %8
///  %10 = hivm.hir.ave.add %6, %9, %7 : vector<64xf32>, vector<256xi1>
///
///  Another example of two dim arith.constant:
///  BEFORE:
///  ```mlir
///  %cst = arith.constant dense<1.000000e+00> : vector<4x16xf32>
///  ```
///
///  AFTER:
///  ```mlir
///  %cst = arith.constant 1.000000e+00 : f32
///  %8 = hivm.hir.ave.pge <ALL> : vector<64xi1>
///  %9 = hivm.hir.ave.broadcast %cst, %8
///
struct ConstantOpToHivmBroadcastLowering
    : public OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern<arith::ConstantOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp constantOp,
                  arith::ConstantOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto tileType = dyn_cast<VectorType>(constantOp.getResult().getType());
    auto denseAttr = dyn_cast<DenseElementsAttr>(constantOp.getValueAttr());

    if (!tileType || !denseAttr || !denseAttr.isSplat())
      return failure();
    if (!(mlir::utils::isValidHIVMTileVectorType(tileType) ||
          mlir::utils::isValidTwoDimVectorType(tileType)))
      return failure();
    auto tileElementType = tileType.getElementType();

    auto loc = constantOp.getLoc();
    Value scalarValue;
    if (llvm::isa<FloatType>(tileElementType)) {
      auto initVal = denseAttr.getSplatValue<APFloat>();
      scalarValue = rewriter.create<arith::ConstantOp>(
          loc, tileElementType,
          rewriter.getFloatAttr(tileElementType, initVal));
    }
    if (llvm::isa<IntegerType>(tileElementType)) {
      auto initVal = denseAttr.getSplatValue<APInt>();
      if (tileElementType.isInteger(1)) {
        bool allTrue = denseAttr.getValues<bool>()[0];
        // Flatten [1, N] to [N] for createPRegFromConstantOp / PGE, then
        // unrealized-conversion-cast back to [1, N].
        VectorType pgeTy = tileType;
        if (tileType.getRank() == 2 && tileType.getShape()[0] == 1)
          pgeTy = VectorType::get({tileType.getShape()[1]},
                                  tileType.getElementType());
        scalarValue = createMaskByPGE(pgeTy, rewriter, loc, allTrue);
        if (pgeTy != tileType)
          scalarValue = rewriter
                            .create<UnrealizedConversionCastOp>(loc, tileType,
                                                                scalarValue)
                            ->getResult(0);
        rewriter.replaceOp(constantOp, scalarValue);
        return success();
      } else
        scalarValue = rewriter.create<arith::ConstantOp>(
            loc, tileElementType,
            rewriter.getIntegerAttr(tileElementType, initVal));
    }
    Operation *brcOp = nullptr;
    // Check if the tile element type is FP8 (f8e4m3fn or f8e5m2)
    if ((isa<Float8E4M3FNType>(tileElementType) ||
         isa<Float8E5M2Type>(tileElementType)) &&
        tileType.getRank() <= 1) {
      auto resType = constantOp.getResult().getType();
      VectorType resVecType = mlir::dyn_cast<VectorType>(resType);
      if (!resVecType || resVecType.getShape().size() != 1)
        return failure();
      auto vecSize = resVecType.getShape();
      auto i8VecTy = VectorType::get({vecSize}, rewriter.getI8Type());
      // Check if the constant attribute is zero (splat value)
      if (denseAttr.getSplatValue<APFloat>().isZero()) {
        // Keep the same process logic for scalar value as i8 did above
        scalarValue = rewriter.create<arith::ConstantOp>(
            loc, rewriter.getIntegerType(8),
            rewriter.getIntegerAttr(rewriter.getIntegerType(8), 0));
      }
      // Broadcast the scalar value to i8 vector type and cast back
      brcOp = getBroadcastOp(scalarValue, i8VecTy, rewriter, loc);
      rewriter.replaceOpWithNewOp<vector::BitCastOp>(
          constantOp, TypeRange{tileType}, brcOp->getResult(0));
      return success();
    }

    if (tileType.getRank() > 1) {
      auto trimmedType = trimNonScalableUnitDims(tileType);
      trimmedType = VectorType::get({trimmedType.getNumElements()},
                                    trimmedType.getElementType());
      brcOp = getBroadcastOp(scalarValue, trimmedType, rewriter, loc);
      if (tileType != trimmedType) {
        auto ucc = rewriter.create<UnrealizedConversionCastOp>(
            loc, tileType, brcOp->getResult(0));
        rewriter.replaceOp(constantOp, ucc.getResult(0));
      } else
        rewriter.replaceOp(constantOp, brcOp);
    } else {
      brcOp = getBroadcastOp(scalarValue, tileType, rewriter, loc);

      rewriter.replaceOp(constantOp, brcOp);
    }
    return success();
  }
};

/// Conversion pattern for dense arith.constant.
///
/// Plt pattern handles binary dense arith.constant
///
///  BEFORE:
///  ```mlir
///  %cst = arith.constant dense<[1, 1, 1, 1, 1, 0, 0,..., 0]>: vector<64xi8>
///  ```
///
///  AFTER:
///  ```mlir
///  %c5 = arith.constant 5 : index
///  %res, %new_true_shape = ave.hir.plt %c5 : vector<64xi1>, index
///  %0 = ave.hir.pge <ALL> : vector<64xi1>
///  %c1_i8 = arith.constant 1 : i8
///  %1 = ave.hir.broadcast %c1_i8, %0 : i8, vector<64xi1> -> vector<64xi8>
///  %c0_i8 = arith.constant 0 : i8
///  %2 = ave.hir.broadcast %c0_i8, %0 : i8, vector<64xi1> -> vector<64xi8>
///  %3 = ave.hir.vsel %res, %1, %2 : vector<64xi1>, vector<64xi8>
///  ```
struct ConstantOpToHivmPLTLowering
    : public OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern<arith::ConstantOp>::OpConversionPattern;

  template <typename T> struct APTypeHelper;

  template <> struct APTypeHelper<APInt> {

    static APInt createDefault(Type elementType) {
      return APInt(elementType.getIntOrFloatBitWidth(), 0);
    }

    static Value createScalar(ConversionPatternRewriter &rewriter,
                              const Location &loc, VectorType tileType,
                              Type elementType, const APInt &value,
                              Value mask) {
      auto constValue = rewriter.create<arith::ConstantOp>(
          loc, elementType, rewriter.getIntegerAttr(elementType, value));
      return rewriter.create<hivmave::VFBroadcastScalarMaskOp>(
          loc, tileType, constValue, mask);
    }
  };

  template <> struct APTypeHelper<llvm::APFloat> {

    static APFloat createDefault(Type elementType) {
      auto floatType = mlir::cast<FloatType>(elementType);
      return APFloat(floatType.getFloatSemantics());
    }

    static Value createScalar(ConversionPatternRewriter &rewriter,
                              const Location &loc, VectorType tileType,
                              Type elementType, const APFloat &value,
                              Value mask) {
      auto constValue = rewriter.create<arith::ConstantOp>(
          loc, elementType, rewriter.getFloatAttr(elementType, value));
      return rewriter.create<hivmave::VFBroadcastScalarMaskOp>(
          loc, tileType, constValue, mask);
    }
  };

  template <typename T>
  LogicalResult
  extractTwoValuesAndCreateBoolArray(DenseElementsAttr denseAttr,
                                     int64_t vectorLength, T &value1, T &value2,
                                     SmallVector<bool> &boolValues) const {

    SmallVector<T> distinctValues;
    for (int i = 0; i < vectorLength; ++i) {
      T currentValue = denseAttr.getValues<T>()[i];
      if (llvm::find(distinctValues, currentValue) == distinctValues.end()) {
        distinctValues.push_back(currentValue);
        if (distinctValues.size() > 2) {
          return failure();
        }
      }
    }

    if (distinctValues.size() != 2) {
      return failure();
    }

    value1 = distinctValues[0];
    value2 = distinctValues[1];

    boolValues.clear();
    boolValues.reserve(vectorLength);
    for (int i = 0; i < vectorLength; ++i) {
      T currentValue = denseAttr.getValues<T>()[i];
      boolValues.push_back(currentValue == value1);
    }

    return success();
  }

  struct SegmentChange {
    size_t position;
    bool value;
  };

  SmallVector<SegmentChange>
  collectSegmentChanges(ArrayRef<bool> boolValues) const {
    SmallVector<SegmentChange> changes;

    if (boolValues.empty())
      return changes;

    bool currentValue = boolValues[0];

    for (size_t i = 1; i < boolValues.size(); ++i) {
      if (boolValues[i] != currentValue) {
        changes.push_back({i - 1, currentValue});
        currentValue = boolValues[i];
      }
    }
    return changes;
  }

  template <typename TileElementType, typename APType>
  LogicalResult
  processConstantOp(arith::ConstantOp constantOp, DenseElementsAttr denseAttr,
                    TileElementType tileElementType, VectorType tileType,
                    ConversionPatternRewriter &rewriter) const {

    // To handle float binary case like [5.0, 5.0, 5.0, 6.0, 6.0, 6.0,..., 6.0]
    // Handwritten cases can be handled, but real cases have not been
    // encountered. Possesses the corresponding ability but has not undergone
    // the corresponding test.
    if (!mlir::isa<IntegerType>(tileElementType) ||
        !(tileElementType.isInteger(8) || tileElementType.isInteger(16) ||
          tileElementType.isInteger(32))) {
      return rewriter.notifyMatchFailure(
          constantOp, "Currently, only support integer type i8/i16/i32.");
    }

    auto constUsers = llvm::to_vector<6>(constantOp->getUsers());
    sort(constUsers.begin(), constUsers.end());
    Operation *firstUser = *constUsers.begin();
    auto loc = firstUser->getLoc();

    int64_t vectorLength = tileType.getNumElements();
    APType value1 = APTypeHelper<APType>::createDefault(tileElementType);
    APType value2 = APTypeHelper<APType>::createDefault(tileElementType);
    SmallVector<bool> boolValues;

    if (failed(extractTwoValuesAndCreateBoolArray(
            denseAttr, vectorLength, value1, value2, boolValues))) {
      return failure();
    }

    Value resOp;
    auto segmentChanges = collectSegmentChanges(boolValues);
    auto init = segmentChanges.front();

    // Could not handle complex binary case like [5, 5, 5, 5, 6, 6, 6, 6, 5, 5,
    // 5, 5,...]
    if (segmentChanges.size() > 1) {
      return rewriter.notifyMatchFailure(
          constantOp, "Currently, do not handle complex case.");
    }

    auto i1VectorType = VectorType::get(vectorLength, rewriter.getI1Type());
    resOp =
        rewriter
            .create<hivmave::VFPltOp>(
                loc, i1VectorType, rewriter.getIndexType(),
                rewriter.create<arith::ConstantIndexOp>(loc, init.position + 1))
            ->getResult(0);

    Value mask = hivmave::findReuseableMaskOrCreateOne(constantOp, i1VectorType,
                                                       rewriter);
    auto scalarValue1 = APTypeHelper<APType>::createScalar(
        rewriter, loc, tileType, tileElementType, value1, mask);
    auto scalarValue2 = APTypeHelper<APType>::createScalar(
        rewriter, loc, tileType, tileElementType, value2, mask);

    resOp = rewriter.create<VFSelectOp>(loc, tileType, resOp, scalarValue1,
                                        scalarValue2);

    rewriter.replaceOp(constantOp, resOp);

    return success();
  }

  LogicalResult
  matchAndRewrite(arith::ConstantOp constantOp,
                  arith::ConstantOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto tileType = dyn_cast<VectorType>(constantOp.getResult().getType());
    auto denseAttr = dyn_cast<DenseElementsAttr>(constantOp.getValueAttr());

    if (!tileType || tileType.getRank() != 1)
      return failure();

    if (!denseAttr || denseAttr.isSplat())
      return failure();

    auto elementType = tileType.getElementType();
    // 1.Convert binary dense vector into boolean array.
    // 2.Combine instructions based on boolean array.
    // 3.Use vsel to convert vector from boolean to real type.
    if (mlir::isa<IntegerType>(elementType)) {
      IntegerType tileElementType = dyn_cast<IntegerType>(elementType);
      return processConstantOp<IntegerType, APInt>(
          constantOp, denseAttr, tileElementType, tileType, rewriter);
    } else if (mlir::isa<FloatType>(elementType)) {
      FloatType tileElementType = dyn_cast<FloatType>(elementType);
      return processConstantOp<FloatType, APFloat>(
          constantOp, denseAttr, tileElementType, tileType, rewriter);
    } else {
      return rewriter.notifyMatchFailure(
          constantOp, "we currently handle integer-type or float16/32");
    }
  }
};

///
/// Restore the constant tail of a vector whose leading `activeLen` lanes were
/// rebuilt from a closed form.
///
/// A constant feeding a masked consumer ends in a run of one repeated value:
/// `NormalizeVector` zeroes the gather index of every masked-off lane, so an
/// otherwise regular index vector arrives here as "regular prefix + flat
/// tail".  Recognising only the prefix is not enough -- the rewritten value
/// must still equal the original on every lane, because the constant may have
/// other users -- so the tail is written back with a prefix predicate and a
/// select.
///
/// Returns failure when no prefix predicate can be built for `activeLen`;
/// callers must then decline the rewrite rather than emit a wrong constant.
static FailureOr<Value>
emitActivePrefixSelect(ConversionPatternRewriter &rewriter, Location loc,
                       VectorType tileType, Value sequence, Value tailSplat,
                       int64_t activeLen, int64_t totalLen) {
  // A predicate register holds at most one bit per VL lane.
  if (activeLen < 0 || activeLen >= static_cast<int64_t>(util::VL_BITS))
    return failure();

  auto maskType = VectorType::get({totalLen}, rewriter.getI1Type());
  Value pred;
  // `pge` covers a fixed set of lane counts; `plt` builds the prefix for any
  // other active length.
  if (auto pgePattern = getPgePatternAttr(rewriter, activeLen, totalLen);
      succeeded(pgePattern)) {
    pred = rewriter.create<hivmave::VFPgeOp>(loc, maskType, pgePattern.value())
               ->getResult(0);
  } else {
    Value trueShape = rewriter.create<arith::ConstantIndexOp>(loc, activeLen);
    pred = rewriter
               .create<hivmave::VFPltOp>(loc, maskType, rewriter.getIndexType(),
                                         trueShape)
               ->getResult(0);
  }

  return rewriter
      .create<hivmave::VFSelectOp>(loc, tileType, pred, sequence, tailSplat)
      .getResult();
}

/// Length of the leading region of `values` that is followed by a run of
/// repeated lanes, or `values.size()` when there is no such tail.
///
/// A single trailing lane that happens to equal its predecessor cannot be
/// told apart from a closed form that simply ends there, so require a run of
/// at least two.
static int64_t constantTailStart(ArrayRef<APInt> values) {
  int64_t n = static_cast<int64_t>(values.size());
  int64_t tail = values.back().getSExtValue();
  int64_t start = n;
  while (start > 0 && values[start - 1].getSExtValue() == tail)
    --start;
  return (n - start >= 2) ? start : n;
}

/// VCI/VCP pattern handles integer constant vectors that can be generated
/// from existing vector instructions (VCI/VCP)
///
///  BEFORE:
///  ```mlir
///  %cst = arith.constant dense<0, 1, ..., 63> : vector<64xi32>
///  ```
///
///  AFTER:
///  ```mlir
///  %cst = hivm.hir.ave.vci 0 : vector<64xi32>
///  ```
struct ConstantOpToHivmVCIVCPLowering
    : public OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern<arith::ConstantOp>::OpConversionPattern;

  template <typename T>
  static arith::ConstantOp ConstantCreateHelper(OpBuilder &rewriter,
                                                Location loc, Type elementType,
                                                T value) {
    if (mlir::isa<IndexType>(elementType) && std::is_integral_v<T>) {
      return rewriter.create<arith::ConstantOp>(
          loc, elementType, IntegerAttr::get(elementType, value));
    } else if (mlir::isa<IntegerType>(elementType) && std::is_integral_v<T>) {
      return rewriter.create<arith::ConstantOp>(
          loc, IntegerAttr::get(elementType, value));
    } else if (mlir::isa<FloatType>(elementType)) {
      return rewriter.create<arith::ConstantOp>(
          loc, FloatAttr::get(elementType, value));
    } else {
      return arith::ConstantOp();
    }
  }

  template <typename T> struct APTypeHelper;

  template <> struct APTypeHelper<APInt> {
    using ElementType = int64_t;

    static ElementType extract(const APInt &x) { return x.getSExtValue(); }

    static ElementType extractZ(const APInt &x) { return x.getZExtValue(); }

    static void divrem(const ElementType &dividedNum,
                       const ElementType &divisorNum, APInt &newValue,
                       ElementType &remainder) {
      APInt divided(64, dividedNum);
      APInt::sdivrem(divided, divisorNum, newValue, remainder);
    }

    static bool isInteger(const ElementType &x) {
      (void)x;
      return true;
    }

    static std::tuple<bool, ElementType, ElementType, std::vector<APInt>>
    extractArithmeticSequenceParams(DenseElementsAttr denseAttr,
                                    unsigned valueCheckRange) {
      auto values = llvm::to_vector<0>(denseAttr.getValues<APInt>());
      std::vector<APInt> quotients;
      auto extractFunc = APTypeHelper<APInt>::extract;
      if (denseAttr.getElementType().isSignlessInteger())
        extractFunc = APTypeHelper<APInt>::extractZ;
      ElementType addValue = extractFunc(values[0]);
      ElementType mulValue = extractFunc(values[1]) - addValue;

      if (mulValue == 0)
        return std::make_tuple(false, 0, 0, quotients);

      for (unsigned i = 0; i < valueCheckRange; ++i) {
        APInt newValue;
        ElementType remainder = 0;

        ElementType scoreDiff = extractFunc(values[i]) - addValue;
        divrem(scoreDiff, mulValue, newValue, remainder);

        if (remainder != 0 || newValue.slt(0))
          return std::make_tuple(false, 0, 0, quotients);

        quotients.push_back(newValue);
      }

      return std::make_tuple(true, addValue, mulValue, quotients);
    }
  };
  template <> struct APTypeHelper<APFloat> {
    using ElementType = float;

    static ElementType extract(const APFloat &v) {
      return v.convertToFloat(); // RianF 用double吗
    }

    static void divrem(const ElementType &dividendNum,
                       const ElementType &divisorNum, APInt &quotientAPInt,
                       ElementType &remainderFloat) {
      APFloat dividend(dividendNum);
      APFloat divisor(divisorNum);

      // Integer quotient
      APFloat quotient = dividend;
      quotient.divide(divisor, APFloat::rmNearestTiesToEven);
      bool ignored = false;
      APSInt quotientAPSInt(64, true);
      quotient.convertToInteger(quotientAPSInt, APFloat::rmTowardZero,
                                &ignored);
      quotientAPInt = static_cast<llvm::APInt>(quotientAPSInt);

      // remainder
      dividend.remainder(divisor);
      remainderFloat = dividend.convertToFloat();
    }

    static bool isInteger(const ElementType &x) {
      APFloat tmp(x);
      return tmp.isInteger();
    }

    static std::tuple<bool, ElementType, ElementType, std::vector<APInt>>
    extractArithmeticSequenceParams(DenseElementsAttr denseAttr,
                                    unsigned valueCheckRange) {
      auto values = llvm::to_vector<0>(denseAttr.getValues<APFloat>());
      std::vector<APInt> quotients;

      // NaN values break every float comparison below (NaN > epsilon is always
      // false, NaN == 0 is false, ...), so a NaN splat would be misdetected as
      // an arithmetic sequence and lowered to ave.hir.vci which does not accept
      // bf16. Reject NaN early and let the normal splat lowering handle it.
      if (llvm::any_of(values, [](const APFloat &v) { return v.isNaN(); }))
        return std::make_tuple(false, 0.0f, 0.0f, quotients);

      double epsilon;
      if (denseAttr.getElementType().isF16() ||
          denseAttr.getElementType().isBF16())
        epsilon = 1e-3;
      else if (denseAttr.getElementType().isF32())
        epsilon = 1e-4;
      else {
        // currently, only support f16 or f32
        return std::make_tuple(false, 0.0f, 0.0f, quotients);
      }

      std::vector<ElementType> diffs;
      diffs.reserve(valueCheckRange - 1);
      std::transform(values.begin() + 1, values.begin() + valueCheckRange,
                     values.begin(), std::back_inserter(diffs),
                     [](const APFloat &curr, const APFloat &prev) {
                       return extract(curr) - extract(prev);
                     });

      auto [min_iter, max_iter] =
          std::minmax_element(diffs.begin(), diffs.end());
      ElementType dmin = *min_iter;
      ElementType dmax = *max_iter;

      if (std::abs(dmax - dmin) > 2 * epsilon) {
        return std::make_tuple(false, 0.0f, 0.0f, quotients);
      }

      ElementType addValue = extract(values[0]);
      ElementType mulValue =
          std::accumulate(diffs.begin(), diffs.end(), 0.0) / diffs.size();

      // Avoid divide 0
      if (std::abs(mulValue) < 1e-7) {
        return std::make_tuple(false, 0.0f, 0.0f, quotients);
      }

      for (unsigned i = 0; i < valueCheckRange; ++i) {
        double x = static_cast<double>(i);
        double y_actual = extract(values[i]);
        double y_expected = addValue + mulValue * x;
        double error = std::abs(y_actual - y_expected);

        if (error > epsilon) {
          return std::make_tuple(false, 0.0f, 0.0f, quotients);
        }

        quotients.emplace_back(64, static_cast<int64_t>(std::round(x)));
      }

      return std::make_tuple(true, addValue, mulValue, quotients);
    }
  };

  /// helper class to wrap the logic of integer pattern checking
  template <typename T> struct PatternValueCheckerBase {
    virtual ~PatternValueCheckerBase() = default;
    virtual bool checkValue(unsigned index, int64_t value) = 0;
    virtual bool isSupportI8() const = 0;
    virtual bool isSupportI16() const = 0;
    virtual bool isSupportI32() const = 0;
    virtual bool isSupportI64() const = 0;
    virtual bool isSupportF8() const = 0;
    virtual bool isSupportF16() const = 0;
    virtual bool isSupportF32() const = 0;
    // common base data and functions
    bool isInvalid = false;
    bool processValue(unsigned index, int64_t value) {
      if (!isInvalid && !static_cast<T *>(this)->checkValue(index, value)) {
        isInvalid = true;
      }
      return !isInvalid;
    }
    operator bool() const { return !isInvalid; }
    bool checkDataType(Type elementType) {
      if (isInvalid)
        return !isInvalid;
      auto bitWidth = elementType.getIntOrFloatBitWidth();
      if (elementType.isInteger()) {
        switch (bitWidth) {
        case 8:
          isInvalid = !isSupportI8();
          break;
        case 16:
          isInvalid = !isSupportI16();
          break;
        case 32:
          isInvalid = !isSupportI32();
          break;
        case 64:
          isInvalid = !isSupportI64();
          break;
        default:
          isInvalid = true;
          break;
        }
      } else if (llvm::isa<FloatType>(elementType)) {
        switch (bitWidth) {
        case 8:
          isInvalid = !isSupportF8();
          break;
        case 16:
          isInvalid = !isSupportF16();
          break;
        case 32:
          isInvalid = !isSupportF32();
          break;
        default:
          isInvalid = true;
          break;
        }
      }
      return !isInvalid;
    }
  };
  template <typename ElementType>
  struct VCIPattern : public PatternValueCheckerBase<VCIPattern<ElementType>> {
    // 0, 1, 2, 3, 4, 5, 6, 7, ...
    bool checkValue(unsigned index, int64_t value) override {
      return value == index;
    }
    bool isSupportI8() const override { return true; }
    bool isSupportI16() const override { return true; }
    bool isSupportI32() const override { return true; }
    bool isSupportI64() const override { return true; }
    bool isSupportF8() const override { return true; }
    bool isSupportF16() const override { return true; }
    bool isSupportF32() const override { return true; }
    Operation *createInstr(ConversionPatternRewriter &rewriter, Location loc,
                           Type destType, Type elementType,
                           ElementType &mulValue, ElementType &addValue) {
      /** Pattern1 */
      ElementType baseValue = 0;
      if (isExactValueEqual(mulValue, ElementType{1}) ||
          isExactValueEqual(mulValue, ElementType{-1})) {
        baseValue = addValue;
        addValue = 0;
      }
      auto baseValueOp = ConstantCreateHelper<ElementType>(
          rewriter, loc, elementType, baseValue);
      if (!baseValueOp) {
        return nullptr;
      }
      auto vciType = hivmave::VCIType::INCREASE;
      /** Pattern1 */
      if (isExactValueEqual(mulValue, ElementType{-1})) {
        mulValue = 1;
        vciType = hivmave::VCIType::DECREASE;
      }
      auto vciOp = rewriter.create<hivmave::VFVCIOp>(
          loc, destType, baseValueOp.getResult(), vciType);
      return vciOp;
    }
  };
  template <unsigned pat, unsigned chnX, unsigned toY>
  struct VCPPattern
      : public PatternValueCheckerBase<VCPPattern<pat, chnX, toY>> {
    bool checkValue(unsigned index, int64_t value) override {
      return value == (index / chnX) * toY + index % chnX;
    }
    bool isSupportI8() const override { return false; }
    bool isSupportI16() const override { return true; }
    bool isSupportI32() const override { return true; }
    bool isSupportI64() const override { return false; }
    bool isSupportF8() const override { return false; }
    bool isSupportF16() const override { return false; }
    bool isSupportF32() const override { return false; }
    unsigned getPatID() const { return pat; }
  };

  // the base version (without typename... Args) handles leaf case (1 pattern)
  // the composite version (with the variadic Args) handles >1 pattern case
  template <typename PatternT>
  static unsigned checkDataType(Type elementType, PatternT &p) {
    if (p.checkDataType(elementType))
      return 1;
    return 0;
  }
  template <typename PatternT, typename... Args>
  static unsigned checkDataType(Type elementType, PatternT &p, Args &&...args) {
    return checkDataType(elementType, p) + checkDataType(elementType, args...);
  }
  template <typename PatternT>
  static unsigned processValue(unsigned index, int64_t value, PatternT &p) {
    if (p.processValue(index, value))
      return 1;
    return 0;
  }
  template <typename PatternT, typename... Args>
  static unsigned processValue(unsigned index, int64_t value, PatternT &p,
                               Args &&...args) {
    return processValue(index, value, p) + processValue(index, value, args...);
  }

  template <typename ElementType>
  Operation *
  createMulAddIfNeeded(ConversionPatternRewriter &rewriter, Operation *defineOp,
                       arith::ConstantOp constantOp, Type elementType,
                       ElementType mulValue, ElementType addValue) const {
    /** Pattern1 */
    if (isExactValueEqual(mulValue, ElementType{1}) &&
        isExactValueEqual(addValue, ElementType{0})) {
      return defineOp;
    }
    /** Pattern2 */
    VectorType resultType = cast<VectorType>(constantOp.getType());
    auto loc = constantOp.getLoc();
    auto mask = createMaskByPGE(resultType, rewriter, loc);
    if (!isExactValueEqual(mulValue, ElementType{1})) {
      auto mulValueOp = ConstantCreateHelper<ElementType>(
          rewriter, loc, elementType, mulValue);
      if (!mulValueOp)
        return nullptr;
      auto vmulOp = rewriter.create<hivmave::VFMulsOp>(
          loc, resultType, defineOp->getResult(0), mulValueOp.getResult(),
          mask);
      defineOp = vmulOp;
    }
    if (!isExactValueEqual(addValue, ElementType{0})) {
      auto addValueOp = ConstantCreateHelper<ElementType>(
          rewriter, loc, elementType, addValue);
      if (!addValueOp)
        return nullptr;
      auto vaddOp = rewriter.create<hivmave::VFAddsOp>(
          loc, resultType, defineOp->getResult(0), addValueOp.getResult(),
          mask);
      defineOp = vaddOp;
    }
    return defineOp;
  }

  /** Pattern3 */
  template <typename APType>
  unsigned adjustForTailPadding(const SmallVector<APType, 0> &values) const {
    // we may have vectors with a constant (e.g., 0) at the end
    // in case the result is feed into a masked operation
    // (e.g., vector.gather using only the first 16 value of i16 vector)
    // we still want to be able to match these instructions
    using ElementType = typename APTypeHelper<APType>::ElementType;
    unsigned range = values.size();
    ElementType tailPaddingValue = APTypeHelper<APType>::extract(values.back());
    if (isExactValueEqual(APTypeHelper<APType>::extract(values[range - 2]),
                          tailPaddingValue)) {
      // we indeed has tail padding
      // the last two has already been checked, so we skip them
      range = values.size() - 2;
      for (unsigned i = values.size() - 3; i >= 1; --i) {
        if (!isExactValueEqual(APTypeHelper<APType>::extract(values[i]),
                               tailPaddingValue))
          break;
        range = i;
      }
    } else if (isExactValueEqual(tailPaddingValue, ElementType{0}) &&
               range > 0) {
      // we have only one tail padding
      --range;
    }
    return range;
  }

  /** Pattern3 */
  // NOTE: this is an older, inline copy of what `emitActivePrefixSelect` does
  // for `ConstantOpToHivmSegmentedVCILowering`.  It should be migrated onto
  // that helper so the "regular prefix + flat tail" convention has a single
  // implementation, but its `plt` fallback below passes the *full* vector
  // length as the true shape rather than `valueCheckRange`, so migrating it
  // would change behaviour on a path no test covers.  Left as is on purpose.
  template <typename TileElementType, typename APType>
  Operation *
  handleTailPadding(ConversionPatternRewriter &rewriter,
                    arith::ConstantOp constantOp, VectorType tileType,
                    const SmallVector<APType, 0> &values,
                    unsigned valueCheckRange, TileElementType tileElemType,
                    Operation *defineOp) const {
    using ElementType = typename APTypeHelper<APType>::ElementType;

    auto loc = constantOp.getLoc();
    ElementType tailPaddingValue = APTypeHelper<APType>::extract(values.back());
    auto scalarValue = ConstantCreateHelper<ElementType>(
        rewriter, loc, tileElemType, tailPaddingValue);
    if (!scalarValue)
      return nullptr;
    auto brcOp = getBroadcastOp(scalarValue, tileType, rewriter, loc);
    auto maskType =
        VectorType::get({tileType.getNumElements()}, rewriter.getI1Type());
    auto pgePatternAttr =
        getPgePatternAttr(rewriter, valueCheckRange, values.size());

    Operation *p = nullptr;
    if (failed(pgePatternAttr)) {
      auto resType = cast<VectorType>(constantOp.getResult().getType());
      VectorType resVecType = mlir::dyn_cast<VectorType>(resType);
      if (!resVecType || !isOneDimLikeVecType(resVecType))
        llvm::report_fatal_error("Not a 1D-like vector");

      // Only the first valueCheckRange lanes take the generated sequence; the
      // tail must keep the padding value.
      int boundCst = static_cast<int>(valueCheckRange);
      if (boundCst < 256) {
        auto trueShape = rewriter.create<arith::ConstantIndexOp>(loc, boundCst);
        p = rewriter.create<hivmave::VFPltOp>(
            loc, maskType, rewriter.getIndexType(), trueShape);

      } else
        llvm::report_fatal_error(
            "TODO support irregular length for arith.constant dense values");

    } else
      p = rewriter.create<hivmave::VFPgeOp>(loc, maskType,
                                            pgePatternAttr.value());

    auto sel = rewriter.create<hivmave::VFSelectOp>(
        loc, tileType, p->getResult(0), defineOp->getResult(0),
        brcOp->getResult(0));
    return sel;
  }

  template <typename TileElementType, typename APType>
  LogicalResult
  processConstantOp(arith::ConstantOp constantOp, DenseElementsAttr denseAttr,
                    TileElementType tileElementType, VectorType tileType,
                    ConversionPatternRewriter &rewriter) const {
    using ElementType = typename APTypeHelper<APType>::ElementType;

    VCIPattern<ElementType> p_vci;
    VCPPattern<0, 4, 8> p_vcp0;
    VCPPattern<1, 4, 16> p_vcp1;
    VCPPattern<2, 4, 32> p_vcp2;
    VCPPattern<3, 8, 16> p_vcp3;
    VCPPattern<4, 8, 32> p_vcp4;
#define PATTERN_LIST p_vci, p_vcp0, p_vcp1, p_vcp2, p_vcp3, p_vcp4
    if (checkDataType(tileElementType, PATTERN_LIST) == 0)
      return failure();

    // try to decompose the integer vector as <0, 1, 2, 3, ...> * A + B
    auto values = llvm::to_vector<0>(denseAttr.getValues<APType>());

    unsigned valueCheckRange = adjustForTailPadding<APType>(values);
    if (valueCheckRange == 1)
      // patterns like [x, 0, 0, ...] are not supported here
      // (we should use a single vsel for them)
      return failure();

    auto [isArithmeticSeq, addValue, mulValue, quotients] =
        APTypeHelper<APType>::extractArithmeticSequenceParams(denseAttr,
                                                              valueCheckRange);

    if (!isArithmeticSeq || isExactValueEqual(mulValue, ElementType{0}))
      return failure();

    for (unsigned i = 0; i < valueCheckRange; ++i) {
      if (processValue(i, quotients[i].getSExtValue(), PATTERN_LIST) == 0)
        return failure();
    }
    // VCP-only matches are not implemented here. Let other patterns, such as
    // segmented VCI lowering, try the constant before creating any IR.
    if (!p_vci)
      return rewriter.notifyMatchFailure(
          constantOp, "VCP-only constant is not supported by this lowering");

    Operation *defineOp =
        p_vci.createInstr(rewriter, constantOp.getLoc(), denseAttr.getType(),
                          tileElementType, mulValue, addValue);
    if (defineOp == nullptr)
      return failure();

    defineOp = createMulAddIfNeeded<ElementType>(
        rewriter, defineOp, constantOp, tileElementType, mulValue, addValue);
    if (defineOp == nullptr)
      return failure();

    if (valueCheckRange != values.size())
      defineOp = handleTailPadding<TileElementType, APType>(
          rewriter, constantOp, tileType, values, valueCheckRange,
          tileElementType, defineOp);
    if (defineOp == nullptr)
      return failure();
    rewriter.replaceOp(constantOp, defineOp);
    return success();
  }

  /** Support for converting arithmetic sequences to VCI
    Pattern1: [2, 3, 4, ...] -> vci
    Pattern2: [2, 4, 6, ...] -> vci + vmul + vadd
    Pattern3: [2, 4, 6, ..., 6] -> vci + vmul + vadd + vsel
   */
  LogicalResult
  matchAndRewrite(arith::ConstantOp constantOp,
                  arith::ConstantOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto tileType = dyn_cast<VectorType>(constantOp.getResult().getType());
    if (!tileType || !mlir::utils::isValidHIVMTileVectorType(tileType))
      return failure();

    // only consider dense arith.constant that has enough elements
    auto denseAttr = dyn_cast<DenseElementsAttr>(constantOp.getValueAttr());
    if (!denseAttr || denseAttr.getNumElements() < 4)
      return failure();
    // we currently handle integer-type indices or float16/32
    Type eltType = denseAttr.getElementType();
    if (mlir::isa<IntegerType>(eltType)) {
      IntegerType tileElementType = dyn_cast<IntegerType>(eltType);
      return processConstantOp<IntegerType, APInt>(
          constantOp, denseAttr, tileElementType, tileType, rewriter);
    } else if (mlir::isa<FloatType>(eltType)) {
      FloatType tileElementType = dyn_cast<FloatType>(eltType);
      return processConstantOp<FloatType, APFloat>(
          constantOp, denseAttr, tileElementType, tileType, rewriter);
    } else {
      return rewriter.notifyMatchFailure(
          constantOp, "we currently handle integer-type indices or float16/32");
    }
  }
};

///
/// Piecewise-arithmetic pattern handles integer index vectors that are
/// arithmetic within fixed-size segments but have a constant gap between
/// segments.  These are produced by lowering a rank > 1 identity
/// `vector.transfer_read` on a strided (non-packed) memref to `vector.gather`:
/// the gather index of lane k is
///
///   offset(k) = sum_d coord_d(k) * stride_d
///
/// which, for a 2-D `memref<RxC, strided<[S0, S1]>>`, is
///
///   offset(k) = (k / C) * S0 + (k % C) * S1
///
/// For `memref<2x32xf32, strided<[64, 1]>>` that is
/// `[0..31, 64..95]` - arithmetic inside each 32-lane row, but with a jump of
/// 33 between rows, so `ConstantOpToHivmVCIVCPLowering` (which requires a
/// single global common difference) rejects it.
///
/// This pattern decomposes such a vector as
///
///   offset(k) = innerStep * k + segGap * (k / segLen) + base
///
/// and emits it with VCI plus vector-scalar arithmetic:
///
///  BEFORE:
///  ```mlir
///  %cst = arith.constant dense<[0,1,...,31,64,65,...,95]> : vector<64xi32>
///  ```
///
///  AFTER:
///  ```mlir
///  %idx  = ave.hir.vci 0 <INCREASE>            // [0, 1, ..., 63]
///  %seg  = ave.hir.vshrs %idx, 5              // [0 x32, 1 x32]
///  %gap  = ave.hir.vmuls %seg, segGap          // [0 x32, 32 x32]
///  %lin  = ave.hir.vmuls %idx, innerStep       // [0, 1, ..., 63]
///  %cst  = ave.hir.vadd  %lin, %gap            // [0..31, 64..95]
///  ```
///
/// Only integer element types are handled: these vectors are gather indices,
/// and a float index vector is never produced by that path.
struct ConstantOpToHivmSegmentedVCILowering
    : public OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern<arith::ConstantOp>::OpConversionPattern;

  // One `gap * (k / len)` staircase term.
  struct GapTerm {
    int64_t len;
    int64_t gap;
  };

  // Describes
  //   value(k) = base + innerStep * k + sum_j gap_j * (k / len_j)
  // One term per source dim that introduces a jump, so a rank-N read needs at
  // most N-1 terms.
  struct SegmentedForm {
    int64_t base;
    int64_t innerStep;
    SmallVector<GapTerm, 3> terms;
  };

  // A rank-N read contributes at most N-1 staircase terms; cap the search so a
  // pathological vector cannot blow up compile time, and so we never emit an
  // unreasonably long instruction sequence.
  //
  // TODO: the producer in NormalizeVector accepts a higher rank than this
  // consumer supports: vector<2x2x2x2x4xf32> with strides [256, 128, 64, 16, 1]
  // needs four gap terms and cannot be lowered here.  Either share one
  // representability check with the producer, or raise this cap after
  // evaluating the instruction count and register pressure it costs.
  static constexpr int64_t kMaxGapTerms = 3;

  /// Try to recover a `SegmentedForm` from `values`.
  /// Returns std::nullopt when the vector does not have that shape.
  ///
  /// Peels staircase terms from the innermost (shortest) segment outwards:
  /// after subtracting the linear part, the residual is piecewise constant,
  /// and each distinct step is one `gap * (k / len)` term.
  ///
  /// TODO: NormalizeVector already knows the shape and the strides, so it
  /// could hand over a structured index description instead of enumerating a
  /// dense index vector that this matcher then has to reverse-engineer.  That
  /// implicit cross-pass contract should be replaced by a shared
  /// representability check when the pipeline is refactored.
  static std::optional<SegmentedForm>
  matchSegmentedForm(ArrayRef<APInt> values) {
    int64_t n = static_cast<int64_t>(values.size());
    // Need at least two full segments to observe a gap.
    if (n < 4)
      return std::nullopt;

    auto at = [&values](int64_t i) { return values[i].getSExtValue(); };

    int64_t base = at(0);
    int64_t innerStep = at(1) - at(0);

    // Strip the linear part; what remains must be a sum of staircases.
    SmallVector<int64_t, 0> resid;
    resid.reserve(n);
    for (int64_t k = 0; k < n; ++k)
      resid.push_back(at(k) - (base + innerStep * k));

    SegmentedForm form{base, innerStep, {}};
    while (true) {
      // Find the first lane where the residual steps; that lane index is the
      // segment length of the innermost remaining staircase.
      int64_t stepAt = -1;
      for (int64_t i = 1; i < n; ++i) {
        if (resid[i] != resid[i - 1]) {
          stepAt = i;
          break;
        }
      }
      // Residual is flat: it must be all zero (the constant part was already
      // folded into `base`), otherwise this is not a sum of staircases.
      if (stepAt < 0)
        break;

      // Require the first boundary to be followed by one complete segment,
      // rather than inferring a staircase from a jump near the end.  A later
      // final segment may be partial: masked gathers commonly end their active
      // prefix in the middle of one.
      if (n / stepAt < 2)
        return std::nullopt;
      if (static_cast<int64_t>(form.terms.size()) >= kMaxGapTerms)
        return std::nullopt;

      int64_t gap = resid[stepAt] - resid[stepAt - 1];
      if (gap == 0)
        return std::nullopt;
      for (int64_t k = 0; k < n; ++k)
        resid[k] -= gap * (k / stepAt);
      form.terms.push_back({stepAt, gap});
    }

    if (llvm::any_of(resid, [](int64_t r) { return r != 0; }))
      return std::nullopt;

    // No staircase at all: a plain arithmetic sequence, which the cheaper
    // VCI/VCP pattern already handles.  Do not steal it.
    if (form.terms.empty())
      return std::nullopt;

    // Verify the recovered closed form against every lane.  This is the
    // safety net that guarantees we never emit arithmetic that disagrees with
    // the original constant.
    for (int64_t k = 0; k < n; ++k) {
      int64_t expected = form.base + form.innerStep * k;
      for (const GapTerm &t : form.terms)
        expected += t.gap * (k / t.len);
      if (at(k) != expected)
        return std::nullopt;
    }
    return form;
  }

  LogicalResult
  matchAndRewrite(arith::ConstantOp constantOp,
                  arith::ConstantOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto tileType = dyn_cast<VectorType>(constantOp.getResult().getType());
    if (!tileType || !mlir::utils::isValidHIVMTileVectorType(tileType))
      return failure();

    auto denseAttr = dyn_cast<DenseElementsAttr>(constantOp.getValueAttr());
    if (!denseAttr || denseAttr.isSplat())
      return failure();

    auto elemType = dyn_cast<IntegerType>(tileType.getElementType());
    if (!elemType)
      return failure();
    // `ave.hir.vdiv` is defined for i16/i32/i64 only, and an 8-bit index
    // cannot address a strided view large enough to need this pattern.
    //
    // TODO: the rank>1 gather path picks its index width from the element
    // bit width, while this lowering has its own type restrictions.  Document
    // the supported dtype / index-range matrix and cover narrow-index
    // boundaries and non-zero offsets, so the two ends cannot drift apart.
    unsigned width = elemType.getWidth();
    if (width != 16 && width != 32 && width != 64)
      return failure();

    auto values = llvm::to_vector<0>(denseAttr.getValues<APInt>());
    // Try the whole vector first, so every case that matched before still
    // takes the cheaper form with no tail select.
    int64_t activeLen = static_cast<int64_t>(values.size());
    auto formOr = matchSegmentedForm(values);
    if (!formOr) {
      // An index vector for a masked gather ends in a flat tail (the index of
      // every masked-off lane is zeroed), which is not a staircase.  Retry on
      // the active prefix; the tail is written back below so the rewritten
      // value still equals the original on every lane.
      int64_t prefixLen = constantTailStart(values);
      if (prefixLen != activeLen) {
        formOr = matchSegmentedForm(
            ArrayRef<APInt>(values).take_front(static_cast<size_t>(prefixLen)));
        if (formOr)
          activeLen = prefixLen;
      }
    }
    if (!formOr)
      return rewriter.notifyMatchFailure(
          constantOp, "not a piecewise-arithmetic index vector");
    SegmentedForm form = *formOr;

    Location loc = constantOp.getLoc();
    Value mask = findReuseableMaskOrCreateOne(constantOp, tileType, rewriter);

    auto makeScalar = [&](int64_t v) -> Value {
      return rewriter.create<arith::ConstantOp>(
          loc, rewriter.getIntegerAttr(elemType, v));
    };

    // %idx = vci 0 : [0, 1, 2, ...]
    Value zero = makeScalar(0);
    Value idx = rewriter.create<hivmave::VFVCIOp>(loc, tileType, zero,
                                                  hivmave::VCIType::INCREASE);

    // result = innerStep * idx
    Value result = idx;
    if (form.innerStep != 1)
      result = rewriter.create<hivmave::VFMulsOp>(
          loc, tileType, idx, makeScalar(form.innerStep), mask);

    // result += gap_j * (idx / len_j) for every staircase term
    // VCI produces non-negative lane numbers. For power-of-two lengths,
    // use a logical shift where the backend has a native scalar shift.
    // HFusion's NormalizePow2DivUIToShift (NormalizeConstDivRem.cpp) performs
    // the same rewrite on linalg.elemwise_binary. This division only arises
    // later, when we lower a vector arith.constant to AVE operations.
    for (const GapTerm &term : form.terms) {
      Value seg;
      if (width != 64 && llvm::isPowerOf2_64(term.len)) {
        Value isSigned = rewriter.create<arith::ConstantIntOp>(loc, false, 1);
        seg = rewriter.create<hivmave::VFShrsOp>(
            loc, tileType, idx, makeScalar(llvm::Log2_64(term.len)), mask,
            isSigned);
      } else {
        Value lenSplat =
            getBroadcastOp(makeScalar(term.len), tileType, rewriter, loc)
                ->getResult(0);
        seg = rewriter.create<hivmave::VFDivOp>(
            loc, tileType, idx, lenSplat, mask,
            TypeFnAttr::get(constantOp->getContext(), TypeFn::cast_unsigned));
      }

      Value gapTerm = seg;
      if (term.gap != 1)
        gapTerm = rewriter.create<hivmave::VFMulsOp>(
            loc, tileType, seg, makeScalar(term.gap), mask);

      result = rewriter.create<hivmave::VFAddOp>(loc, tileType, result, gapTerm,
                                                 mask);
    }

    if (form.base != 0)
      result = rewriter.create<hivmave::VFAddsOp>(loc, tileType, result,
                                                  makeScalar(form.base), mask);

    // The closed form was only fitted to the active prefix, so put the
    // original tail value back on the remaining lanes.
    if (activeLen != static_cast<int64_t>(values.size())) {
      Value tailSplat = getBroadcastOp(makeScalar(values.back().getSExtValue()),
                                       tileType, rewriter, loc)
                            ->getResult(0);
      FailureOr<Value> selected = emitActivePrefixSelect(
          rewriter, loc, tileType, result, tailSplat, activeLen,
          static_cast<int64_t>(values.size()));
      if (failed(selected))
        return rewriter.notifyMatchFailure(
            constantOp, "cannot build a prefix predicate for the active lanes");
      result = *selected;
    }

    rewriter.replaceOp(constantOp, result);
    return success();
  }
};

template <typename ArithCmpOp>
static hivmave::CmpType getHIVMCmpType(ArithCmpOp op) {
  hivmave::CmpType cmpType;
  if constexpr (std::is_same_v<ArithCmpOp, arith::CmpFOp>) {
    arith::CmpFPredicate pred = op.getPredicate();
    // ignore orderness for now
    if (pred == arith::CmpFPredicate::OEQ ||
        pred == arith::CmpFPredicate::UEQ) {
      cmpType = CmpType::EQ;
    } else if (pred == arith::CmpFPredicate::OGT ||
               pred == arith::CmpFPredicate::UGT) {
      cmpType = CmpType::GT;
    } else if (pred == arith::CmpFPredicate::OGE ||
               pred == arith::CmpFPredicate::UGE) {
      cmpType = CmpType::GE;
    } else if (pred == arith::CmpFPredicate::OLT ||
               pred == arith::CmpFPredicate::ULT) {
      cmpType = CmpType::LT;
    } else if (pred == arith::CmpFPredicate::OLE ||
               pred == arith::CmpFPredicate::ULE) {
      cmpType = CmpType::LE;
    } else if (pred == arith::CmpFPredicate::ONE ||
               pred == arith::CmpFPredicate::UNE) {
      cmpType = CmpType::NE;
    } else {
      llvm::report_fatal_error("unsupported CmpFPredicate!");
    }
  } else if constexpr (std::is_same_v<ArithCmpOp, arith::CmpIOp>) {
    arith::CmpIPredicate pred = op.getPredicate();
    if (pred == arith::CmpIPredicate::eq) {
      cmpType = CmpType::EQ;
    } else if (pred == arith::CmpIPredicate::sgt) {
      cmpType = CmpType::GT;
    } else if (pred == arith::CmpIPredicate::sge) {
      cmpType = CmpType::GE;
    } else if (pred == arith::CmpIPredicate::slt) {
      cmpType = CmpType::LT;
    } else if (pred == arith::CmpIPredicate::sle) {
      cmpType = CmpType::LE;
    } else if (pred == arith::CmpIPredicate::ule) {
      cmpType = CmpType::ULE;
    } else if (pred == arith::CmpIPredicate::uge) {
      cmpType = CmpType::UGE;
    } else if (pred == arith::CmpIPredicate::ult) {
      cmpType = CmpType::ULT;
    } else if (pred == arith::CmpIPredicate::ugt) {
      cmpType = CmpType::UGT;
    } else if (pred == arith::CmpIPredicate::ne) {
      cmpType = CmpType::NE;
    } else {
      llvm::report_fatal_error("unsupported CmpIPredicate!");
    }
  }
  return cmpType;
}

template <typename ArithCmpOp, typename HivmVFCmpOp>
struct CmpOpPattern : public OpConversionPattern<ArithCmpOp> {
  using OpConversionPattern<ArithCmpOp>::OpConversionPattern;

  using ArithCmpOpAdaptor = typename OpConversionPattern<ArithCmpOp>::OpAdaptor;

  // If the vector shape is [1, N] (rank-2 with leading unit dim), flatten
  // inputs to rank-1 [N], run the 1D conversion (handling both the VFCmpOp
  // and the PregNot/PregOr/PregAnd i1-to-i1 paths), then reshape the result
  // back to [1, N].
  LogicalResult matchWithFlatten(ArithCmpOp op, ArithCmpOpAdaptor adaptor,
                                 ConversionPatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto resType = op.getResult().getType();
    auto lhs = adaptor.getLhs();
    auto rhs = adaptor.getRhs();

    VectorType resVecType = mlir::dyn_cast<VectorType>(resType);
    VectorType srcVecType = mlir::dyn_cast<VectorType>(lhs.getType());
    if (!resVecType || !srcVecType)
      return failure();

    auto shape = resVecType.getShape();
    if (shape.size() != 2 || shape[0] != 1)
      return failure();

    int64_t flatLen = shape[1];
    auto flatTy = VectorType::get({flatLen}, resVecType.getElementType());
    auto flatSrcTy = VectorType::get({flatLen}, srcVecType.getElementType());

    Value flatLhs =
        rewriter.create<UnrealizedConversionCastOp>(loc, flatSrcTy, lhs)
            ->getResult(0);
    Value flatRhs =
        rewriter.create<UnrealizedConversionCastOp>(loc, flatSrcTy, rhs)
            ->getResult(0);

    Value mask = hivmave::findReuseableMaskOrCreateOne(op, flatTy, rewriter);
    Value flatResult;

    // Handle i1-to-i1 predicates (Preg path) on flattened types.
    if (srcVecType.getElementType().isInteger(1) &&
        resVecType.getElementType().isInteger(1)) {
      auto elemBitWidthAttr =
          MaskWidthAttr::get(rewriter.getContext(), MaskWidth::B8);

      if constexpr (std::is_same_v<ArithCmpOp, arith::CmpIOp>) {
        auto pred = op.getPredicate();
        if (pred == arith::CmpIPredicate::uge) {
          auto notRhs = rewriter.create<hivmave::PregNotOp>(
              loc, flatTy, elemBitWidthAttr, flatRhs, mask);
          flatResult = rewriter.create<hivmave::PregOrOp>(
              loc, flatTy, elemBitWidthAttr, flatLhs, notRhs, mask);
        } else if (pred == arith::CmpIPredicate::ugt) {
          auto notRhs = rewriter.create<hivmave::PregNotOp>(
              loc, flatTy, elemBitWidthAttr, flatRhs, mask);
          flatResult = rewriter.create<hivmave::PregAndOp>(
              loc, flatTy, elemBitWidthAttr, flatLhs, notRhs, mask);
        } else if (pred == arith::CmpIPredicate::ule) {
          auto notLhs = rewriter.create<hivmave::PregNotOp>(
              loc, flatTy, elemBitWidthAttr, flatLhs, mask);
          flatResult = rewriter.create<hivmave::PregOrOp>(
              loc, flatTy, elemBitWidthAttr, notLhs, flatRhs, mask);
        } else if (pred == arith::CmpIPredicate::ult) {
          auto notLhs = rewriter.create<hivmave::PregNotOp>(
              loc, flatTy, elemBitWidthAttr, flatLhs, mask);
          flatResult = rewriter.create<hivmave::PregAndOp>(
              loc, flatTy, elemBitWidthAttr, notLhs, flatRhs, mask);
        }
      }
    }

    // Fall back to VFCmpOp for non-i1-to-i1 comparisons on flattened types.
    if (!flatResult) {
      hivmave::CmpType cmpType = getHIVMCmpType<ArithCmpOp>(op);
      flatResult = rewriter.create<HivmVFCmpOp>(loc, flatTy, cmpType, flatLhs,
                                                flatRhs, mask);
    }

    rewriter.replaceOpWithNewOp<UnrealizedConversionCastOp>(op, resType,
                                                            flatResult);
    return success();
  }

  LogicalResult
  matchAndRewrite(ArithCmpOp op, ArithCmpOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto lhs = adaptor.getLhs();
    auto rhs = adaptor.getRhs();
    auto resType = op.getResult().getType();

    VectorType resVecType = mlir::dyn_cast<VectorType>(resType);
    VectorType srcVecType = mlir::dyn_cast<VectorType>(lhs.getType());

    if (!resVecType || !srcVecType)
      return failure();

    // Handle [1, N] rank-2 vector by flattening to rank-1.
    if (resVecType.getShape().size() == 2 && resVecType.getShape()[0] == 1)
      return matchWithFlatten(op, adaptor, rewriter);

    if (resVecType.getShape().size() != 1)
      return failure();

    Value mask =
        hivmave::findReuseableMaskOrCreateOne(op, resVecType, rewriter);

    if (srcVecType.getElementType().isInteger(1) &&
        resVecType.getElementType().isInteger(1)) {
      auto elemBitWidthAttr =
          MaskWidthAttr::get(rewriter.getContext(), MaskWidth::B8);

      if constexpr (std::is_same_v<ArithCmpOp, arith::CmpIOp>) {
        auto pred = op.getPredicate();
        if (pred == arith::CmpIPredicate::uge) {
          auto notRhs = rewriter.create<hivmave::PregNotOp>(
              loc, resType, elemBitWidthAttr, rhs, mask);
          auto res = rewriter.create<hivmave::PregOrOp>(
              loc, resType, elemBitWidthAttr, lhs, notRhs, mask);
          rewriter.replaceOp(op, res);
          return success();
        } else if (pred == arith::CmpIPredicate::ugt) {
          auto notRhs = rewriter.create<hivmave::PregNotOp>(
              loc, resType, elemBitWidthAttr, rhs, mask);
          auto res = rewriter.create<hivmave::PregAndOp>(
              loc, resType, elemBitWidthAttr, lhs, notRhs, mask);
          rewriter.replaceOp(op, res);
          return success();
        } else if (pred == arith::CmpIPredicate::ule) {
          auto notLhs = rewriter.create<hivmave::PregNotOp>(
              loc, resType, elemBitWidthAttr, lhs, mask);
          auto res = rewriter.create<hivmave::PregOrOp>(
              loc, resType, elemBitWidthAttr, notLhs, rhs, mask);
          rewriter.replaceOp(op, res);
          return success();
        } else if (pred == arith::CmpIPredicate::ult) {
          auto notLhs = rewriter.create<hivmave::PregNotOp>(
              loc, resType, elemBitWidthAttr, lhs, mask);
          auto res = rewriter.create<hivmave::PregAndOp>(
              loc, resType, elemBitWidthAttr, notLhs, rhs, mask);
          rewriter.replaceOp(op, res);
          return success();
        }
      }
    }

    hivmave::CmpType cmpType = getHIVMCmpType<ArithCmpOp>(op);

    auto res =
        rewriter.create<HivmVFCmpOp>(loc, resType, cmpType, lhs, rhs, mask);

    rewriter.replaceOp(op, res);
    return success();
  }
};

struct SelectOpPattern : public OpConversionPattern<arith::SelectOp> {
  using OpConversionPattern<arith::SelectOp>::OpConversionPattern;

  using SelectOpAdaptor =
      typename OpConversionPattern<arith::SelectOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(arith::SelectOp op, SelectOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto trueVal = op.getTrueValue();
    auto falseVal = op.getFalseValue();
    auto condition = op.getCondition();
    auto resType = op.getResult().getType();

    VectorType resVecType = mlir::dyn_cast<VectorType>(resType);

    if (!resVecType)
      return failure();

    // Handle [1, N] rank-2 vector by flattening to rank-1.
    if (resVecType.getShape().size() == 2 && resVecType.getShape()[0] == 1) {
      int64_t flatLen = resVecType.getShape()[1];
      auto flatResTy = VectorType::get({flatLen}, resVecType.getElementType());
      auto flatCondTy = VectorType::get(
          {flatLen},
          mlir::cast<VectorType>(condition.getType()).getElementType());
      auto flatValTy = VectorType::get(
          {flatLen},
          mlir::cast<VectorType>(trueVal.getType()).getElementType());

      Value flatCond =
          rewriter
              .create<UnrealizedConversionCastOp>(loc, flatCondTy, condition)
              ->getResult(0);
      Value flatTrue =
          rewriter.create<UnrealizedConversionCastOp>(loc, flatValTy, trueVal)
              ->getResult(0);
      Value flatFalse =
          rewriter.create<UnrealizedConversionCastOp>(loc, flatValTy, falseVal)
              ->getResult(0);

      Value flatResult;
      // Check if the result type is FP8: f8e5m2 or f8e4m3fn
      if (resVecType.getElementType().isFloat8E5M2() ||
          resVecType.getElementType().isFloat8E4M3FN()) {
        auto i8VecTy = VectorType::get({flatLen}, rewriter.getI8Type());
        Value flatTrueI8 =
            rewriter.create<vector::BitCastOp>(loc, i8VecTy, flatTrue);
        Value flatFalseI8 =
            rewriter.create<vector::BitCastOp>(loc, i8VecTy, flatFalse);
        auto sel = rewriter.create<hivmave::VFSelectOp>(
            loc, i8VecTy, flatCond, flatTrueI8, flatFalseI8);
        flatResult = rewriter.create<vector::BitCastOp>(loc, flatResTy, sel);
      } else {
        flatResult = rewriter.create<hivmave::VFSelectOp>(
            loc, flatResTy, flatCond, flatTrue, flatFalse);
      }
      rewriter.replaceOpWithNewOp<UnrealizedConversionCastOp>(op, resType,
                                                              flatResult);
      return success();
    }

    if (resVecType.getShape().size() != 1)
      return failure();

    // Check if the result type is FP8: f8e5m2 or f8e4m3fn
    auto resDtype = resVecType.getElementType();
    if (isa<Float8E5M2Type>(resDtype) || isa<Float8E4M3FNType>(resDtype)) {
      auto vecSize = resVecType.getShape();
      // Create i8 vector type
      auto i8VecTy = VectorType::get({vecSize}, rewriter.getI8Type());

      // Bitcast the result of VFSelectOp from f8e5m2 to i8
      trueVal = rewriter.create<vector::BitCastOp>(loc, i8VecTy, trueVal);
      falseVal = rewriter.create<vector::BitCastOp>(loc, i8VecTy, falseVal);
      // Create VFSelectOp
      auto res = rewriter.create<hivmave::VFSelectOp>(loc, i8VecTy, condition,
                                                      trueVal, falseVal);

      rewriter.replaceOpWithNewOp<vector::BitCastOp>(op, TypeRange{resType},
                                                     res);

      return success();
    }

    auto res = rewriter.create<hivmave::VFSelectOp>(loc, resType, condition,
                                                    trueVal, falseVal);
    rewriter.replaceOp(op, res);
    return success();
  }
};

struct BitcastOpPattern : public OpConversionPattern<arith::BitcastOp> {
  using OpConversionPattern<arith::BitcastOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::BitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resType = op.getResult().getType();
    auto resVecType = mlir::dyn_cast<VectorType>(resType);

    if (!resVecType)
      return failure();

    rewriter.replaceOpWithNewOp<vector::BitCastOp>(op, resType,
                                                   adaptor.getIn());
    return success();
  }
};

struct ArithToHIVMAVEPass
    : public impl::ConvertArithToHIVMAVEBase<ArithToHIVMAVEPass> {
  using Base::Base;

  void runOnOperation() override {
    ConversionTarget target(getContext());
    target.addLegalDialect<hivmave::AVEDialect, BuiltinDialect,
                           vector::VectorDialect, hivm::HIVMDialect>();
    target.addDynamicallyLegalOp<arith::ConstantOp>([&](arith::ConstantOp op) {
      return !isa<VectorType>(op->getResult(0).getType());
    });
    RewritePatternSet patterns(&getContext());
    hivmave::populateArithToHIVMAVEConversionPatterns(patterns);
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace

static bool isXorWithAllTruePge(Value src) {
  if (isa<BlockArgument>(src))
    return false;
  // since applyPartialConversion is always top‑down, so it is garanteed
  // arith.constant is converted to pge/brc
  auto defOp = src.getDefiningOp<hivmave::VFPgeOp>();
  if (!defOp)
    return false;
  return defOp.getPattern() == PgePattern::ALL;
}

struct XOrIOpLowering : public OpConversionPattern<arith::XOrIOp> {
  using OpConversionPattern<arith::XOrIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::XOrIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();
    Type resType = op.getType();
    Value notOperand = nullptr;
    VectorType resVecType = dyn_cast<VectorType>(resType);
    if (!resVecType || resVecType.getShape().size() != 1) {
      return failure();
    }
    Type elemType = resVecType.getElementType();
    Value mask =
        hivmave::findReuseableMaskOrCreateOne(op, resVecType, rewriter);
    Value res;
    if (elemType.isInteger(1)) {
      auto elemBitWidthAttr =
          MaskWidthAttr::get(rewriter.getContext(), MaskWidth::B8);
      notOperand = isXorWithAllTruePge(lhs) ? rhs : notOperand;
      notOperand = isXorWithAllTruePge(rhs) ? lhs : notOperand;
      if (notOperand) {
        Value notOp = (notOperand == rhs) ? rhs : lhs;
        res = rewriter.create<hivmave::PregNotOp>(
            loc, resVecType, elemBitWidthAttr, notOp, mask);
      } else {
        res = rewriter.create<hivmave::PregXorOp>(
            loc, resVecType, elemBitWidthAttr, lhs, rhs, mask);
      }
    } else {
      if (!isEligibleVectorType(resType))
        return failure();
      notOperand = isAllNegOnesVector(lhs) ? rhs : notOperand;
      notOperand = isAllNegOnesVector(rhs) ? lhs : notOperand;
      if (notOperand)
        res = rewriter.create<hivmave::VFNotOp>(loc, resType, notOperand, mask);
      else
        res = rewriter.create<hivmave::VFXorOp>(loc, resType, lhs, rhs, mask);
    }
    rewriter.replaceOp(op, res);
    return success();
  }

private:
  // check if a value is a constant vector of all ones (-1)
  bool isAllNegOnesVector(Value value) const {
    if (auto broadcastOp =
            value.getDefiningOp<hivmave::VFBroadcastScalarMaskOp>()) {
      Value scalar = broadcastOp->getOperand(0);
      Type vecType = broadcastOp.getType();
      VectorType resVecType = dyn_cast<VectorType>(vecType);
      if (!resVecType)
        return false;
      Type elemType = resVecType.getElementType();
      if (!elemType.isIntOrIndex())
        return false;
      unsigned elemWidth = elemType.getIntOrFloatBitWidth();
      if (auto constOp = scalar.getDefiningOp<arith::ConstantOp>()) {
        if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue())) {
          APInt scalarValue = intAttr.getValue();
          if (scalarValue.getBitWidth() < elemWidth)
            return false;
          APInt elemBits = scalarValue.extractBits(elemWidth, 0);
          return elemBits.isAllOnes();
        }
      }
    }
    return false;
  }
};

template <typename SourceOp>
struct ShiftOpLowering : public OpConversionPattern<SourceOp> {
  using OpConversionPattern<SourceOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();
    Type resType = op.getType();

    VectorType resVecType = dyn_cast<VectorType>(resType);
    if (!isEligibleVectorType(resType)) {
      return failure();
    }

    Value mask =
        hivmave::findReuseableMaskOrCreateOne(op, resVecType, rewriter);

    if constexpr (std::is_same_v<SourceOp, arith::ShLIOp>) {
      Value boolConst =
          rewriter.create<arith::ConstantOp>(loc, rewriter.getBoolAttr(false));
      auto shlOp = rewriter.create<hivmave::VFShlOp>(loc, resType, lhs, rhs,
                                                     mask, boolConst);
      rewriter.replaceOp(op, shlOp.getResult());
    } else if constexpr (std::is_same_v<SourceOp, arith::ShRSIOp>) {
      Value boolConst =
          rewriter.create<arith::ConstantOp>(loc, rewriter.getBoolAttr(true));
      auto shrOp = rewriter.create<hivmave::VFShrOp>(loc, resType, lhs, rhs,
                                                     mask, boolConst);
      rewriter.replaceOp(op, shrOp.getResult());
    } else if constexpr (std::is_same_v<SourceOp, arith::ShRUIOp>) {
      Value boolConst =
          rewriter.create<arith::ConstantOp>(loc, rewriter.getBoolAttr(false));
      auto shrOp = rewriter.create<hivmave::VFShrOp>(loc, resType, lhs, rhs,
                                                     mask, boolConst);
      rewriter.replaceOp(op, shrOp.getResult());
    }

    return success();
  }
};

template <typename SourceOp>
struct LogicOpLowering : public OpConversionPattern<SourceOp> {
  using OpConversionPattern<SourceOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto lhs = adaptor.getLhs();
    auto rhs = adaptor.getRhs();
    auto resType = op.getResult().getType();
    VectorType resVecType = mlir::dyn_cast<VectorType>(resType);
    if (!resVecType || !isOneDimLikeVecType(resVecType)) {
      LLVM_DEBUG(DBGS() << "legalize " << SourceOp::getOperationName()
                        << " failed: Not a 1D-like vector\n";);
      return failure();
    }
    Type elemType = resVecType.getElementType();
    Value mask =
        hivmave::findReuseableMaskOrCreateOne(op, resVecType, rewriter);
    if (elemType.isInteger(1)) {
      auto elemBitWidthAttr =
          MaskWidthAttr::get(rewriter.getContext(), MaskWidth::B8);
      Value res;
      if (std::is_same<SourceOp, arith::AndIOp>::value) {
        res = rewriter.create<hivmave::PregAndOp>(
            loc, resType, elemBitWidthAttr, lhs, rhs, mask);
      } else if (std::is_same<SourceOp, arith::OrIOp>::value) {
        res = rewriter.create<hivmave::PregOrOp>(loc, resType, elemBitWidthAttr,
                                                 lhs, rhs, mask);
      } else {
        LLVM_DEBUG(DBGS() << "Unsupported operation: "
                          << SourceOp::getOperationName() << "\n";);
        return failure();
      }
      rewriter.replaceOp(op, res);
      return success();
    } else {
      if (std::is_same<SourceOp, arith::AndIOp>::value) {
        rewriter.replaceOpWithNewOp<hivmave::VFAndOp>(op, resType, lhs, rhs,
                                                      mask);
        return success();
      } else if (std::is_same<SourceOp, arith::OrIOp>::value) {
        rewriter.replaceOpWithNewOp<hivmave::VFOrOp>(op, resType, lhs, rhs,
                                                     mask);
        return success();
      }
    }
    return failure();
  }
};

struct FmaOpLowering : public OpConversionPattern<math::FmaOp> {
  using OpConversionPattern<math::FmaOp>::OpConversionPattern;

  using FmaOpAdaptor = typename OpConversionPattern<math::FmaOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(math::FmaOp op, FmaOpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto a = adaptor.getA();
    auto b = adaptor.getB();
    auto c = adaptor.getC();

    auto resType = op.getResult().getType();

    VectorType resVecType = mlir::dyn_cast<VectorType>(resType);
    if (!resVecType || resVecType.getShape().size() != 1) {
      return failure();
    }
    Type elementType = resVecType.getElementType();
    if (!elementType.isF16() && !elementType.isBF16() && !elementType.isF32()) {
      return rewriter.notifyMatchFailure(
          op, "AVE fused multiply-add supports only f16, bf16, and f32");
    }

    Value mask =
        hivmave::findReuseableMaskOrCreateOne(op, resVecType, rewriter);

    // Both AVE FMA ops use their first operand as the accumulator:
    //   dst = src1 * src2 + dst
    // Preserve math.fma(a, b, c) by passing c as dst. Only the dav-920r1
    // (Ascend960) toolchain provides vfma; keep vmula for the other regbased
    // targets (e.g. Ascend950).
    auto moduleOp = op->getParentOfType<ModuleOp>();
    Value res;
    if (moduleOp && mlir::hacc::utils::isAscend960(moduleOp))
      res = rewriter.create<hivmave::VFmaOp>(loc, resType, c, a, b, mask);
    else
      res = rewriter.create<hivmave::VFMulaOp>(loc, resType, c, a, b, mask);
    rewriter.replaceOp(op, res);
    return success();
  }
};

void mlir::hivmave::populateArithToHIVMAVEConversionPatterns(
    RewritePatternSet &patterns) {
  patterns.add<
      BinaryOpPattern<arith::AddFOp, hivmave::VFAddOp>,
      BinaryOpPattern<arith::AddIOp, hivmave::VFAddOp>,
      BinaryOpPattern<arith::SubFOp, hivmave::VFSubOp>,
      BinaryOpPattern<arith::SubIOp, hivmave::VFSubOp>,
      BinaryOpPattern<arith::MulFOp, hivmave::VFMulOp>,
      BinaryOpPattern<arith::MulIOp, hivmave::VFMulOp>,
      BinaryOpPattern<arith::DivFOp, hivmave::VFDivOp>,
      BinaryOpPattern<arith::DivSIOp, hivmave::VFDivOp>,
      BinaryOpPattern<arith::DivUIOp, hivmave::VFDivOp>,
      BinaryOpPattern<arith::MaxSIOp, hivmave::VMaxSIOp>,
      BinaryOpPattern<arith::MaxUIOp, hivmave::VMaxUIOp>,
      BinaryOpPattern<arith::MinSIOp, hivmave::VMinSIOp>,
      BinaryOpPattern<arith::MinUIOp, hivmave::VMinUIOp>,
      BinaryOpPattern<arith::RemSIOp, hivmave::VFModOp>,
      BinaryOpPattern<arith::RemUIOp, hivmave::VFModUIOp>,
      BinaryOpPattern<arith::MaximumFOp, hivmave::VFMaxOp>,
      BinaryOpPattern<arith::MinimumFOp, hivmave::VFMinOp>,
      BinaryOpPattern<mathExt::DivFHPOp, hivmave::VFDivFHPOp>,
      ArithMulExtendOpPattern<arith::MulSIExtendedOp, hivmave::VFVMULLOp,
                              TypeFn::cast_signed>,
      ArithMulExtendOpPattern<arith::MulUIExtendedOp, hivmave::VFVMULLOp,
                              TypeFn::cast_unsigned>,
      LogicOpLowering<arith::AndIOp>, LogicOpLowering<arith::OrIOp>,
      XOrIOpLowering, ShiftOpLowering<arith::ShLIOp>,
      ShiftOpLowering<arith::ShRSIOp>, ShiftOpLowering<arith::ShRUIOp>,
      CmpOpPattern<arith::CmpFOp, hivmave::VFCmpOp>,
      CmpOpPattern<arith::CmpIOp, hivmave::VFCmpOp>,
      UnaryOpPattern<math::SqrtOp, hivmave::VFSqrtOp>,
      UnaryOpPattern<mathExt::SqrtFHPOp, hivmave::VFSqrtFHPOp>,
      UnaryOpPattern<math::RsqrtOp, hivmave::VFRsqrtOp>,
      UnaryOpPattern<arith::NegFOp, hivmave::VFNegOp>,
      UnaryOpPattern<math::ExpOp, hivmave::VFExpOp>,
      UnaryOpPattern<math::AbsFOp, hivmave::VFAbsOp>,
      UnaryOpPattern<math::AbsIOp, hivmave::VFAbsOp>, RoundOpPattern,
      UnaryOpPattern<math::LogOp, hivmave::VFLnOp>,
      VFTypeConvertionPattern<arith::ExtFOp>,
      VFTypeConvertionPattern<arith::TruncFOp>,
      VFTypeConvertionPattern<arith::ExtSIOp>,
      VFTypeConvertionPattern<arith::ExtUIOp>,
      VFTypeConvertionPattern<arith::TruncIOp>,
      VFTypeConvertionPattern<arith::SIToFPOp>,
      VFTypeConvertionPattern<arith::UIToFPOp>,
      VFTypeConvertionPattern<arith::FPToSIOp>,
      VFTypeConvertionPattern<arith::FPToUIOp>, ConstantOpToHivmPLTLowering,
      ConstantOpToHivmBroadcastLowering, ConstantOpToHivmVCIVCPLowering,
      SelectOpPattern, BitcastOpPattern, FmaOpLowering>(patterns.getContext());
  // Lower benefit than `ConstantOpToHivmVCIVCPLowering`: a plain arithmetic
  // sequence must keep using the cheaper VCI/VCP form, and this pattern only
  // runs for the piecewise-arithmetic index vectors that one rejects.
  patterns.add<ConstantOpToHivmSegmentedVCILowering>(patterns.getContext(),
                                                     /*benefit=*/0);
}

std::unique_ptr<Pass> mlir::createArithToHIVMAVEConversionPass() {
  return std::make_unique<ArithToHIVMAVEPass>();
}
