//===- Normalize .cpp -------------------- Normalize HFusion  -------------===//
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
//
// This pass is for normalizing HFusion.
//
//===----------------------------------------------------------------------===//
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/IR/HFusionImpl.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace mlir {
#define GEN_PASS_DEF_NORMALIZE
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"
} // namespace mlir

#define DEBUG_TYPE "hfusion-normalize-ops"

using namespace mlir;
using namespace mlir::hfusion;

static constexpr llvm::StringLiteral kAlreadyInitalizeInit = "already_denaned";

/// Set the sign of `magnitude` to the sign of `sign`, preserving the magnitude
/// bits (including the sign of zero).
static Value buildCopysign(OpBuilder &builder, Location loc, Value magnitude,
                           Value sign) {
  auto empty = utils::createEmptyOp(builder, loc, magnitude);
  return builder
      .create<hfusion::ElemwiseBinaryOp>(
          loc, TypeRange{empty.getType()}, ValueRange{magnitude, sign},
          ValueRange{empty},
          ArrayRef<NamedAttribute>{builder.getNamedAttr(
              "fun", hfusion::BinaryFnAttr::get(builder.getContext(),
                                                hfusion::BinaryFn::copysign))})
      ->getResult(0);
}

// norm(x,x_round,offset) = x-x_round*(pi1+pi2+pi3+pi4+pi5)+offset
// (pi1+pi2+pi3+pi4+pi5) approximates pi
static Value norm(PatternRewriter &rewriter, Location loc, Value x,
                  Value xRound, const llvm::SmallVector<double> &piApproParams,
                  std::optional<float> offset = std::nullopt) {
  auto emptyOp = utils::createEmptyOp(rewriter, loc, x);
  auto elementType = getElementTypeOrSelf(x.getType());
  Value resValue = x;
  for (double piApproParam : piApproParams) {
    auto piApproPara = rewriter.create<arith::ConstantOp>(
        loc, elementType, rewriter.getFloatAttr(elementType, piApproParam));
    auto kp = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                      linalg::BinaryFn, linalg::BinaryFnAttr>(
                  rewriter, loc, linalg::BinaryFn::mul,
                  ValueRange{xRound, piApproPara}, ValueRange(emptyOp))
                  ->getResult(0);
    auto x1 = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                      linalg::BinaryFn, linalg::BinaryFnAttr>(
                  rewriter, loc, linalg::BinaryFn::sub,
                  ValueRange{resValue, kp}, ValueRange(emptyOp))
                  ->getResult(0);
    resValue = x1;
  }
  if (offset.has_value()) {
    auto offsetConstant = rewriter.create<arith::ConstantOp>(
        loc, elementType, rewriter.getFloatAttr(elementType, offset.value()));
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, linalg::BinaryFn::add,
               ValueRange{resValue, offsetConstant}, ValueRange(emptyOp))
        ->getResult(0);
  }
  return resValue;
}

static SmallVector<double> getTaylerParams(hfusion::TaylerMode taylerMode,
                                           int taylerExpansionNum) {
  SmallVector<double> taylerParams;
  switch (taylerMode) {
  case hfusion::TaylerMode::SIN: {
    taylerParams.push_back(1);
    double taylerAccumulation = 1.0;
    for (int i = 1; i < taylerExpansionNum; i++) {
      taylerAccumulation = taylerAccumulation * (2 * i) * (2 * i + 1) * (-1);
      taylerParams.push_back(1 / taylerAccumulation);
    }
    return taylerParams;
  }
  case hfusion::TaylerMode::ATAN: {
    taylerParams.push_back(1);
    double taylerAccumulation = 1.0;
    for (int i = 1; i < taylerExpansionNum; i++) {
      taylerAccumulation = (i % 2 == 0) ? (2 * i + 1) : (2 * i + 1) * (-1);
      taylerParams.push_back(1 / taylerAccumulation);
    }
    return taylerParams;
  }
  }
  llvm::report_fatal_error("unsupported TaylerMode");
}

static Value getSinSign(PatternRewriter &rewriter, Location loc, Value x) {
  // sign(x)=floor(x/2)*4- x_round*(2)+1
  auto emptyOp = utils::createEmptyOp(rewriter, loc, x);
  auto elementType = getElementTypeOrSelf(x.getType());
  auto half = rewriter.create<arith::ConstantOp>(
      loc, elementType, rewriter.getFloatAttr(elementType, 0.5));
  auto kHalf = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
                   rewriter, loc, linalg::BinaryFn::mul, ValueRange{x, half},
                   ValueRange(emptyOp))
                   ->getResult(0);
  auto kHalfFloor = hfusion::castTo(rewriter, kHalf, rewriter.getF32Type(),
                                    hfusion::RoundMode::FLOOR);
  auto constFour = rewriter.create<arith::ConstantOp>(
      loc, elementType, rewriter.getFloatAttr(elementType, 4.0));
  auto kHalfFloor4 =
      hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                              linalg::BinaryFnAttr>(
          rewriter, loc, linalg::BinaryFn::mul,
          ValueRange{kHalfFloor, constFour}, ValueRange(emptyOp))
          ->getResult(0);

  auto constMinusTwo = rewriter.create<arith::ConstantOp>(
      loc, elementType, rewriter.getFloatAttr(elementType, -2.0));
  auto k2 = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                    linalg::BinaryFnAttr>(
                rewriter, loc, linalg::BinaryFn::mul,
                ValueRange{x, constMinusTwo}, ValueRange(emptyOp))
                ->getResult(0);

  auto sign = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                      linalg::BinaryFn, linalg::BinaryFnAttr>(
                  rewriter, loc, linalg::BinaryFn::add,
                  ValueRange{kHalfFloor4, k2}, ValueRange(emptyOp))
                  ->getResult(0);

  auto constOne = rewriter.create<arith::ConstantOp>(
      loc, elementType, rewriter.getFloatAttr(elementType, 1.0));
  auto sign1 = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
                   rewriter, loc, linalg::BinaryFn::add,
                   ValueRange{sign, constOne}, ValueRange(emptyOp))
                   ->getResult(0);
  return sign1;
}

inline double getFPMAX(FloatType fType) {
  if (fType.isF32()) {
    // TODO: make confirmation why TBE process it specially
    return (double)std::pow(2, fType.getWidth() + 30);
  }

  return (double)std::pow(2, fType.getWidth() - 1);
}

inline double getFPMIN(FloatType fType) {
  if (fType.isF32()) {
    // TODO: make confirmation why TBE process it specially
    return (double)std::pow(2, -((int)fType.getWidth() + 30));
  }

  return (double)std::pow(2, -((int)fType.getWidth() - 1));
}

static Value getAtanSign(PatternRewriter &rewriter, Location loc, Value x) {
  // sign(x) = FP_MAX * x /(FP_MIN + FP_MAX *|x|)
  auto elementType = getElementTypeOrSelf(x.getType());
  assert(isa<FloatType>(elementType) && "Only support floatType");
  auto elemFloatType = llvm::dyn_cast<FloatType>(elementType);
  auto FpMaxOp = rewriter.create<arith::ConstantOp>(
      loc, elementType,
      rewriter.getFloatAttr(rewriter.getF32Type(), getFPMAX(elemFloatType)));
  auto FpMinOp = rewriter.create<arith::ConstantOp>(
      loc, elementType,
      rewriter.getFloatAttr(rewriter.getF32Type(), getFPMIN(elemFloatType)));

  auto mulInit = utils::createEmptyOp(rewriter, loc, x);
  auto mulOp = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
      rewriter, loc, linalg::BinaryFn::mul,
      ValueRange{x, FpMaxOp->getResults()[0]}, ValueRange(mulInit));

  auto addInit = utils::createEmptyOp(rewriter, loc, x);
  auto absOP = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                      linalg::UnaryFnAttr>(
      rewriter, loc, linalg::UnaryFn::abs, ValueRange{mulOp->getResults()[0]},
      ValueRange(addInit));
  auto addOp = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
      rewriter, loc, linalg::BinaryFn::add,
      ValueRange{absOP->getResults()[0], FpMinOp->getResults()[0]},
      ValueRange(addInit));

  auto divOP = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
      rewriter, loc, linalg::BinaryFn::div,
      ValueRange({mulOp->getResults()[0], addOp->getResults()[0]}),
      ValueRange(mulInit));
  return divOP->getResults()[0];
}

template <hfusion::TaylerMode taylerMode>
static Value sign(PatternRewriter &rewriter, Location loc, Value x) {
  switch (taylerMode) {
  case hfusion::TaylerMode::SIN: {
    return getSinSign(rewriter, loc, x);
  }
  case hfusion::TaylerMode::ATAN: {
    return getAtanSign(rewriter, loc, x);
  }
  }
  llvm::report_fatal_error("unsupported TaylerMode");
}

Value constructTaylerSeries(PatternRewriter &rewriter, Location loc,
                            Value lastTaylerTerm, Value emptyOp, Value xPow,
                            int taylerExpansionNum,
                            const SmallVector<double> &taylerParams) {
  Value partialRes = lastTaylerTerm;
  auto elementType = getElementTypeOrSelf(xPow.getType());
  for (int i = 0; i < taylerExpansionNum - 2; i++) {
    auto curTaylerParam = rewriter.create<arith::ConstantOp>(
        loc, elementType,
        rewriter.getFloatAttr(elementType,
                              taylerParams[taylerExpansionNum - i - 2]));
    auto curTayerTerm =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add,
            ValueRange{partialRes, curTaylerParam}, ValueRange(emptyOp))
            ->getResult(0);
    auto curRes =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{curTayerTerm, xPow}, ValueRange(emptyOp))
            ->getResult(0);
    partialRes = curRes;
  }
  return partialRes;
}

// tayler x =
// taylerParams[0]*x+taylerParams[1]*x^3+...+taylerParams[i]*x^(2*i+1)
template <hfusion::TaylerMode taylerMode>
static Value tayler(PatternRewriter &rewriter, Location loc, Value x,
                    int taylerExpansionNum) {
  SmallVector<double> taylerParams =
      getTaylerParams(taylerMode, taylerExpansionNum);

  auto emptyOp = utils::createEmptyOp(rewriter, loc, x);
  auto xPow = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                      linalg::BinaryFn, linalg::BinaryFnAttr>(
                  rewriter, loc, linalg::BinaryFn::mul, ValueRange{x, x},
                  ValueRange(emptyOp))
                  ->getResult(0);

  // Step 1: init the last taylerTerm
  auto elementType = getElementTypeOrSelf(x.getType());
  auto lastTaylerParam = rewriter.create<arith::ConstantOp>(
      loc, elementType,
      rewriter.getFloatAttr(elementType, taylerParams[taylerExpansionNum - 1]));
  auto lastTaylerTerm =
      hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                              linalg::BinaryFnAttr>(
          rewriter, loc, linalg::BinaryFn::mul,
          ValueRange{xPow, lastTaylerParam}, ValueRange(emptyOp))
          ->getResult(0);

  // Step 2: construct the tayler series
  // for i in [0,n-i-2):
  //    partialRes = (partialRes+TaylerParams[n-i-2])*(x^2)
  Value partialRes =
      constructTaylerSeries(rewriter, loc, lastTaylerTerm, emptyOp, xPow,
                            taylerExpansionNum, taylerParams);

  // partialRes1 = (partialRes+1)
  auto constOne = rewriter.create<arith::ConstantOp>(
      loc, elementType, rewriter.getFloatAttr(elementType, 1.0));
  auto partialRes1 =
      hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                              linalg::BinaryFnAttr>(
          rewriter, loc, linalg::BinaryFn::add,
          ValueRange{partialRes, constOne}, ValueRange(emptyOp))
          ->getResult(0);
  // Step 3: multiple common coef
  // tayler(x) = partialRes1*x
  auto res = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                     linalg::BinaryFnAttr>(
                 rewriter, loc, linalg::BinaryFn::mul,
                 ValueRange{partialRes1, x}, ValueRange(emptyOp))
                 ->getResult(0);
  return res;
}

namespace mlir::hfusion {
template <class Derived>
class NormalizeTrigBase : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  explicit NormalizeTrigBase(MLIRContext *ctx, PatternBenefit benefit = 1)
      : OpRewritePattern<hfusion::ElemwiseUnaryOp>(ctx, benefit) {}
  virtual ~NormalizeTrigBase() = default;
  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();
    if (op.getFun() != Derived::kUnaryFn)
      return failure();

    // ---------- FP16 → FP32 ----------
    auto inTy = getElementTypeOrSelf(op.getInputs()[0].getType());
    Value input = op.getDpsInputs()[0];
    if (inTy.isF16())
      input = hfusion::castTo(rewriter, input, rewriter.getF32Type(),
                              hfusion::RoundMode::ROUND);

    auto loc = op->getLoc();
    auto empty = utils::createEmptyOp(rewriter, loc, input);

    // Phase‑1 & Phase‑2
    auto roundInputs = static_cast<const Derived *>(this)->PrepRoundInput(
        rewriter, loc, input, empty);
    auto xFixed = static_cast<const Derived *>(this)->CalculateXFixed(
        rewriter, loc, input, roundInputs, empty);

    // Phase‑3 & Phase‑4
    auto sign = CalculateSign(rewriter, loc, roundInputs[0], empty);
    auto result = static_cast<const Derived *>(this)->CalculateResult(
        rewriter, loc, sign, xFixed, empty);

    // ---------- post process ----------
    Value finalRes =
        static_cast<const Derived *>(this)->postProcess(rewriter, loc, result);

    // ---------- FP32 → FP16 ----------
    if (inTy.isF16())
      finalRes = hfusion::castTo(rewriter, finalRes, rewriter.getF16Type(),
                                 hfusion::RoundMode::ROUND);

    rewriter.replaceOp(op, finalRes);
    return success();
  }

protected:
  template <mlir::linalg::BinaryFn T>
  Value createLinalgBinOp(PatternRewriter &rewriter, Location loc, Value inp1,
                          Value inp2, Value out) const {
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, T, ValueRange({inp1, inp2}), out)
        ->getResult(0);
  }

  // a*b + c
  Value mulAdd(PatternRewriter &rewriter, Location loc, Value a, Value b,
               Value c, Value out) const {
    auto mul =
        createLinalgBinOp<linalg::BinaryFn::mul>(rewriter, loc, a, b, out);
    return createLinalgBinOp<linalg::BinaryFn::add>(rewriter, loc, mul, c, out);
  }

  // c - a*b
  Value subMul(PatternRewriter &rewriter, Location loc, Value a, Value b,
               Value c, Value out) const {
    auto mul =
        createLinalgBinOp<linalg::BinaryFn::mul>(rewriter, loc, a, b, out);
    return createLinalgBinOp<linalg::BinaryFn::sub>(rewriter, loc, c, mul, out);
  }

  Value f32Const(PatternRewriter &rewriter, Location loc, float v) const {
    auto f32 = rewriter.getF32Type();
    return rewriter.create<arith::ConstantOp>(loc, f32,
                                              rewriter.getFloatAttr(f32, v));
  }
  // ---------- Phase‑3 ----------
  Value CalculateSign(PatternRewriter &rewriter, Location loc, Value roundInput,
                      Value &empty) const {
    // kover2 = roundInput * HALF
    auto kover2 = createLinalgBinOp<linalg::BinaryFn::mul>(
        rewriter, loc, roundInput, f32Const(rewriter, loc, trig::HALF), empty);
    // floor(kover2)
    auto koverFloor = hfusion::castTo(rewriter, kover2, rewriter.getF32Type(),
                                      hfusion::RoundMode::FLOOR);
    // koverFloor * FOUR
    auto koverFloorM4 = createLinalgBinOp<linalg::BinaryFn::mul>(
        rewriter, loc, koverFloor, f32Const(rewriter, loc, trig::FOUR), empty);
    // k2 = roundInput * NEG_TWO
    auto k2 = createLinalgBinOp<linalg::BinaryFn::mul>(
        rewriter, loc, roundInput, f32Const(rewriter, loc, trig::NEG_TWO),
        empty);
    // sign = koverFloorM4 + k2 + ONE
    auto tmp = createLinalgBinOp<linalg::BinaryFn::add>(
        rewriter, loc, koverFloorM4, k2, empty);
    return createLinalgBinOp<linalg::BinaryFn::add>(
        rewriter, loc, tmp, f32Const(rewriter, loc, trig::ONE), empty);
  }
  // ---------- Phase‑4 ----------
  virtual Value CalculateResult(PatternRewriter &rewriter, Location loc,
                                Value sign, Value xFixed, Value &empty) const {
    // xPow = xFixed * xFixed
    auto xPow = createLinalgBinOp<linalg::BinaryFn::mul>(rewriter, loc, xFixed,
                                                         xFixed, empty);

    // (xPow * RES_MUL_SCA) + RES_ADD_UP
    auto res =
        mulAdd(rewriter, loc, xPow, f32Const(rewriter, loc, trig::RES_MUL_SCA),
               f32Const(rewriter, loc, trig::RES_ADD_UP), empty);

    // (res * xPow) + coeff
    res = mulAdd(rewriter, loc, res, xPow,
                 f32Const(rewriter, loc, trig::COEF_2), empty);
    res = mulAdd(rewriter, loc, res, xPow,
                 f32Const(rewriter, loc, trig::COEF_3), empty);
    res = mulAdd(rewriter, loc, res, xPow, f32Const(rewriter, loc, trig::ONE),
                 empty);

    // res * xFixed * sign
    res = createLinalgBinOp<linalg::BinaryFn::mul>(rewriter, loc, res, xFixed,
                                                   empty);
    return createLinalgBinOp<linalg::BinaryFn::mul>(rewriter, loc, res, sign,
                                                    empty);
  };

  // Phase‑1
  virtual SmallVector<Value> PrepRoundInput(PatternRewriter &rewriter,
                                            Location loc, Value input,
                                            Value &empty) const = 0;

  // Phase‑2
  virtual Value CalculateXFixed(PatternRewriter &rewriter, Location loc,
                                Value input, SmallVector<Value> roundInputs,
                                Value &empty) const = 0;

  virtual Value postProcess(PatternRewriter &rewriter, Location loc,
                            Value input) const {
    return input;
  }
};

/// normalize sin(x) implementation
/// Sin value precision is improved by using various precision levels of PI
/// Using an assortment of arithmetic operations, the Taylor expansion is
/// mimicked to calculate the value of Sin(X) where X is in radians.
struct NormalizeSinOp : public NormalizeTrigBase<NormalizeSinOp> {
  using NormalizeTrigBase<NormalizeSinOp>::NormalizeTrigBase;
  static constexpr hfusion::UnaryFn kUnaryFn = hfusion::UnaryFn::sin;
  // ---------- Phase‑1 ----------
  SmallVector<Value> PrepRoundInput(PatternRewriter &rewriter, Location loc,
                                    Value input, Value &empty) const override {
    // input * PI_FOR_X_DIV
    auto vmul = createLinalgBinOp<linalg::BinaryFn::mul>(
        rewriter, loc, input, f32Const(rewriter, loc, trig::PI_FOR_X_DIV),
        empty);
    // vmul * ONE_OVER_2048
    auto vmul0 = createLinalgBinOp<linalg::BinaryFn::mul>(
        rewriter, loc, vmul, f32Const(rewriter, loc, trig::ONE_OVER_2048),
        empty);
    // rounding
    auto roundPiDiv = hfusion::castTo(rewriter, vmul, rewriter.getF32Type(),
                                      hfusion::RoundMode::ROUND);
    auto roundPiDiv0 = hfusion::castTo(rewriter, vmul0, rewriter.getF32Type(),
                                       hfusion::RoundMode::ROUND);
    // roundPiDiv1 = roundPiDiv - roundPiDiv0 * CONST_2048
    roundPiDiv0 = createLinalgBinOp<linalg::BinaryFn::mul>(
        rewriter, loc, roundPiDiv0, f32Const(rewriter, loc, trig::CONST_2048),
        empty);
    auto roundPiDiv1 = createLinalgBinOp<linalg::BinaryFn::sub>(
        rewriter, loc, roundPiDiv, roundPiDiv0, empty);
    return {roundPiDiv, roundPiDiv0, roundPiDiv1};
  }

  // ---------- Phase‑2 ----------
  Value CalculateXFixed(PatternRewriter &rewriter, Location loc, Value input,
                        SmallVector<Value> roundInputs,
                        Value &empty) const override {
    const float coeffs[4] = {trig::PI_0, trig::PI_1, trig::PI_2, trig::PI_3};
    Value xFixed = input;
    for (int i = 0; i < 4; ++i) {
      // xFixed = xFixed - roundPiDivx * PI_X
      xFixed = subMul(rewriter, loc, f32Const(rewriter, loc, coeffs[i]),
                      roundInputs[1], xFixed, empty);
      xFixed = subMul(rewriter, loc, f32Const(rewriter, loc, coeffs[i]),
                      roundInputs[2], xFixed, empty);
    }
    return xFixed;
  }
};

/// normalize cos(x) implementation
/// Cos value precision is improved by using various precision levels of PI
/// Using an assortment of arithmetic operations, the Taylor expansion is
/// mimicked to calculate the value of Cos(X) where X is in radians.
struct NormalizeCosOp : public NormalizeTrigBase<NormalizeCosOp> {
  using NormalizeTrigBase<NormalizeCosOp>::NormalizeTrigBase;
  static constexpr hfusion::UnaryFn kUnaryFn = hfusion::UnaryFn::cos;

  // ---------- Phase‑1 ----------
  SmallVector<Value> PrepRoundInput(PatternRewriter &rewriter, Location loc,
                                    Value input, Value &empty) const override {
    // input * COS_PI_FOR_X_DIV
    auto vmul = createLinalgBinOp<linalg::BinaryFn::mul>(
        rewriter, loc, input, f32Const(rewriter, loc, trig::PI_FOR_X_DIV),
        empty);
    // vmul + COS_HALF
    auto vmul1 = createLinalgBinOp<linalg::BinaryFn::add>(
        rewriter, loc, vmul, f32Const(rewriter, loc, trig::HALF), empty);
    // vmul * COS_ONE_OVER_2048
    auto vmul0 = createLinalgBinOp<linalg::BinaryFn::mul>(
        rewriter, loc, vmul, f32Const(rewriter, loc, trig::ONE_OVER_2048),
        empty);
    // rounding
    auto roundPiDiv = hfusion::castTo(rewriter, vmul1, rewriter.getF32Type(),
                                      hfusion::RoundMode::ROUND);
    auto roundPiDiv0 = hfusion::castTo(rewriter, vmul0, rewriter.getF32Type(),
                                       hfusion::RoundMode::ROUND);
    // roundPiDiv1 = roundPiDiv - roundPiDiv0 * COS_CONST_2048
    roundPiDiv0 = createLinalgBinOp<linalg::BinaryFn::mul>(
        rewriter, loc, roundPiDiv0, f32Const(rewriter, loc, trig::CONST_2048),
        empty);
    auto roundPiDiv1 = createLinalgBinOp<linalg::BinaryFn::sub>(
        rewriter, loc, roundPiDiv, roundPiDiv0, empty);
    return {roundPiDiv, roundPiDiv0, roundPiDiv1};
  }
  // ---------- Phase‑2 ----------
  Value CalculateXFixed(PatternRewriter &rewriter, Location loc, Value input,
                        SmallVector<Value> roundInputs,
                        Value &empty) const override {
    Value xFixed = input;

    // xFixed = xFixed - roundPiDivx * PI_X
    xFixed = subMul(rewriter, loc, f32Const(rewriter, loc, trig::PI_0),
                    roundInputs[1], xFixed, empty);
    xFixed = subMul(rewriter, loc, f32Const(rewriter, loc, trig::PI_0),
                    roundInputs[2], xFixed, empty);

    xFixed = subMul(rewriter, loc, f32Const(rewriter, loc, trig::PI_1),
                    roundInputs[1], xFixed, empty);
    xFixed = createLinalgBinOp<linalg::BinaryFn::add>(
        rewriter, loc, xFixed, f32Const(rewriter, loc, trig::COS_PI_DOWN),
        empty);
    xFixed = subMul(rewriter, loc, f32Const(rewriter, loc, trig::PI_1),
                    roundInputs[2], xFixed, empty);

    xFixed = subMul(rewriter, loc, f32Const(rewriter, loc, trig::PI_2),
                    roundInputs[1], xFixed, empty);
    xFixed = subMul(rewriter, loc, f32Const(rewriter, loc, trig::PI_2),
                    roundInputs[2], xFixed, empty);

    xFixed = subMul(rewriter, loc, f32Const(rewriter, loc, trig::PI_3),
                    roundInputs[1], xFixed, empty);
    xFixed = subMul(rewriter, loc, f32Const(rewriter, loc, trig::PI_3),
                    roundInputs[2], xFixed, empty);

    xFixed = createLinalgBinOp<linalg::BinaryFn::add>(
        rewriter, loc, xFixed,
        f32Const(rewriter, loc, trig::COS_PI_RESDOWN_ADDS_NEG), empty);
    return xFixed;
  }
  Value postProcess(PatternRewriter &rewriter, Location loc,
                    Value input) const override {
    return ClipInput(rewriter, loc, input, trig::COS_CLIP_HIGH,
                     trig::COS_CLIP_LOW);
  }
};

static bool isZero(Value v) {
  auto fillOp = v.getDefiningOp<linalg::FillOp>();
  if (!fillOp) {
    return false;
  }
  auto cstOp = fillOp.getInputs()[0].getDefiningOp<arith::ConstantIntOp>();
  if (!cstOp) {
    return false;
  }
  return (cstOp.value() == 0);
}
// ============================================================================
// lgamma(x) = ln|Γ(x)| implementation
// ============================================================================
//   lgamma(z + 1) = (log(2) + log(pi)) / 2
//                   + (z + 1/2) * log(t(z))
//                   - t(z) + log(a(z))
//   where t(z) = z + g + 1/2
//         a(z) = c0 + sum(k=1..n, c[k] / (z + k))
//
// For x < 0.5, use Euler's reflection formula:
//   lgamma(x) = log(pi) - lgamma(1-x) - log(|sin(pi*x)|)
// ============================================================================
struct NormalizeLgammaOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

  // Bundle of values computed during input preparation, shared across stages
  struct InputContext {
    Value x; // possibly upcast to f32
    Value empty;
    Value half;
    Value one;
    Value needToReflect;
    Value z;
    Value absX;
  };

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();
    if (op.getFun() != hfusion::UnaryFn::lgamma)
      return failure();

    Value rawX = op.getInputs()[0];
    auto inType = getElementTypeOrSelf(rawX.getType());
    assert((inType.isF16() || inType.isF32()) &&
           "only support input Type is f16 or f32");

    Location loc = op->getLoc();

    // [1] FP16->FP32, compute shared values and z
    InputContext ctx = prepareInput(rewriter, loc, rawX, inType);

    // [2] Lanczos approximation: lgamma(z+1)
    Value lgamma =
        computeLanczosLgamma(rewriter, loc, ctx.z, ctx.half, ctx.empty);

    // [3] Reflection formula for x < 0.5
    Value lgammaReflection = computeReflection(rewriter, loc, ctx.absX, lgamma,
                                               ctx.half, ctx.one, ctx.empty);

    // [4] inf handling + needToReflect select + FP32->FP16
    Value result = applySpecialValues(rewriter, loc, ctx, lgamma,
                                      lgammaReflection, inType);

    rewriter.replaceOp(op, result);
    return success();
  }

protected:
  // [1] FP16->FP32 upcast if needed; compute empty, half, one,
  //     needToReflect, z, absX for use in subsequent stages.
  InputContext prepareInput(PatternRewriter &rewriter, Location loc, Value x,
                            Type inType) const {
    if (inType.isF16())
      x = hfusion::castTo(rewriter, x, rewriter.getF32Type(),
                          hfusion::RoundMode::ROUND);

    auto empty = utils::createEmptyOp(rewriter, loc, x);
    Value half = f32Const(rewriter, loc, 0.5);
    Value one = f32Const(rewriter, loc, 1.0);

    // If the input is less than 0.5 use Euler's reflection formula.
    //   z = -x      if x < 0.5
    //   z = x - 1   otherwise
    Value needToReflect =
        hfusion::createCmpOp(rewriter, loc, x, half, hfusion::CompareFn::vlt)
            ->getResult(0);
    Value negX = createUnaryOp(rewriter, loc, linalg::UnaryFn::negf, x, empty);
    Value xSubOne =
        createBinOp(rewriter, loc, linalg::BinaryFn::sub, x, one, empty);
    Value z = createSelect(rewriter, loc, needToReflect, negX, xSubOne);
    Value absX = createUnaryOp(rewriter, loc, linalg::UnaryFn::abs, x, empty);

    return {x, empty, half, one, needToReflect, z, absX};
  }

  // [2] Compute lgamma(z+1) using the Lanczos approximation:
  //   a(z)   = c0 + sum(k=1..n, c[k] / (z + k))
  //   log(t) = log(g + 1/2) + log1p(z / (g + 1/2))
  //   r      = (z + 1/2 - t / log(t)) * log(t)
  //   result = log(sqrt(2*pi)) + r + log(a(z))
  Value computeLanczosLgamma(PatternRewriter &rewriter, Location loc, Value z,
                             Value half, Value empty) const {
    // Materialize a(z) = c0 + sum(k=1..n, c[k] / (z + k))
    Value a = f32Const(rewriter, loc, lgamma_const::LANCZOS_C0);
    for (size_t i = 0; i < std::size(lgamma_const::LANCZOS_COEFFS); ++i) {
      Value coeff = f32Const(rewriter, loc, lgamma_const::LANCZOS_COEFFS[i]);
      Value oneBasedIndex = f32Const(rewriter, loc, static_cast<double>(i + 1));
      Value zPlusK = createBinOp(rewriter, loc, linalg::BinaryFn::add, z,
                                 oneBasedIndex, empty);
      Value quotient = createBinOp(rewriter, loc, linalg::BinaryFn::div, coeff,
                                   zPlusK, empty);
      a = createBinOp(rewriter, loc, linalg::BinaryFn::add, a, quotient, empty);
    }

    // Materialize log(t) = log(g + 1/2) + log1p(z / (g + 1/2))
    constexpr double gPlusHalf = lgamma_const::LANCZOS_G + 0.5;
    Value lanczosPlusHalf = f32Const(rewriter, loc, gPlusHalf);
    Value t = createBinOp(rewriter, loc, linalg::BinaryFn::add, lanczosPlusHalf,
                          z, empty);
    Value logTerm = f32Const(rewriter, loc, std::log(gPlusHalf));
    Value zDivLanczosPlusHalf = createBinOp(
        rewriter, loc, linalg::BinaryFn::div, z, lanczosPlusHalf, empty);
    Value log1pTerm =
        hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                               hfusion::UnaryFnAttr>(
            rewriter, loc, hfusion::UnaryFn::log1p,
            ValueRange{zDivLanczosPlusHalf}, empty)
            ->getResult(0);
    Value logT = createBinOp(rewriter, loc, linalg::BinaryFn::add, logTerm,
                             log1pTerm, empty);

    // Materialize r = (z + 1/2 - t / log(t)) * log(t)
    Value zPlusHalf =
        createBinOp(rewriter, loc, linalg::BinaryFn::add, z, half, empty);
    Value tDivLogT =
        createBinOp(rewriter, loc, linalg::BinaryFn::div, t, logT, empty);
    Value rInner = createBinOp(rewriter, loc, linalg::BinaryFn::sub, zPlusHalf,
                               tDivLogT, empty);
    Value r =
        createBinOp(rewriter, loc, linalg::BinaryFn::mul, rInner, logT, empty);

    // lgamma(z+1) = log(sqrt(2*pi)) + r + log(a(z))
    Value logA = createUnaryOp(rewriter, loc, linalg::UnaryFn::log, a, empty);
    Value logSqrt2Pi = f32Const(rewriter, loc, 0.5 * std::log(2.0 * M_PI));
    Value lgamma =
        createBinOp(rewriter, loc, linalg::BinaryFn::add, logSqrt2Pi, r, empty);
    lgamma =
        createBinOp(rewriter, loc, linalg::BinaryFn::add, lgamma, logA, empty);
    return lgamma;
  }

  // [3] Compute lgamma(x) via Euler's reflection formula for x < 0.5:
  //   lgamma(x) = log(pi) - log(|sin(pi * x)|) - lgamma(1 - x)
  // Uses abs(frac(x)) with [0, 0.5] symmetry to avoid precision loss near
  // poles.
  Value computeReflection(PatternRewriter &rewriter, Location loc, Value absX,
                          Value lgamma, Value half, Value one,
                          Value empty) const {
    // abs(frac(x)) = abs(x) - floor(abs(x))
    Value floorAbsX =
        createUnaryOp(rewriter, loc, linalg::UnaryFn::floor, absX, empty);
    Value absFrac = createBinOp(rewriter, loc, linalg::BinaryFn::sub, absX,
                                floorAbsX, empty);

    // Symmetry: absFrac > 0.5 -> use (1 - absFrac) for better precision near
    // integers
    Value reduceAbsFrac = hfusion::createCmpOp(rewriter, loc, absFrac, half,
                                               hfusion::CompareFn::vgt)
                              ->getResult(0);
    Value oneMinusAbsFrac =
        createBinOp(rewriter, loc, linalg::BinaryFn::sub, one, absFrac, empty);
    absFrac =
        createSelect(rewriter, loc, reduceAbsFrac, oneMinusAbsFrac, absFrac);

    // reflectionDenom = log(|sin(pi * absFrac)|)
    Value pi = f32Const(rewriter, loc, M_PI);
    Value piAbsFrac =
        createBinOp(rewriter, loc, linalg::BinaryFn::mul, pi, absFrac, empty);
    Value sinPiAbsFrac =
        hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                               hfusion::UnaryFnAttr>(
            rewriter, loc, hfusion::UnaryFn::sin, ValueRange{piAbsFrac}, empty)
            ->getResult(0);
    Value reflectionDenom =
        createUnaryOp(rewriter, loc, linalg::UnaryFn::log, sinPiAbsFrac, empty);

    // lgammaReflection = log(pi) - reflectionDenom - lgamma
    Value logPi = f32Const(rewriter, loc, std::log(M_PI));
    Value lgammaReflection = createBinOp(rewriter, loc, linalg::BinaryFn::sub,
                                         logPi, reflectionDenom, empty);
    lgammaReflection = createBinOp(rewriter, loc, linalg::BinaryFn::sub,
                                   lgammaReflection, lgamma, empty);

    // Avoid -inf - inf = nan: if reflectionDenom is +/-inf, return
    // -reflectionDenom instead
    Value posInf =
        f32Const(rewriter, loc, std::numeric_limits<float>::infinity());
    Value absReflectionDenom = createUnaryOp(
        rewriter, loc, linalg::UnaryFn::abs, reflectionDenom, empty);
    Value finiteReflectionDenom =
        hfusion::createCmpOp(rewriter, loc, absReflectionDenom, posInf,
                             hfusion::CompareFn::vlt)
            ->getResult(0);
    Value negReflectionDenom = createUnaryOp(
        rewriter, loc, linalg::UnaryFn::negf, reflectionDenom, empty);
    lgammaReflection = createSelect(rewriter, loc, finiteReflectionDenom,
                                    lgammaReflection, negReflectionDenom);

    return lgammaReflection;
  }

  // [4] Select main/reflected result, clamp +/-inf input to +inf output,
  //     then cast back to FP16 if the original input was FP16.
  Value applySpecialValues(PatternRewriter &rewriter, Location loc,
                           const InputContext &ctx, Value lgamma,
                           Value lgammaReflection, Type inType) const {
    // Select whether or not to rely on the reflection
    Value result = createSelect(rewriter, loc, ctx.needToReflect,
                                lgammaReflection, lgamma);

    // Materialize +/-inf behavior: lgamma(+/-inf) = +inf
    Value posInf =
        f32Const(rewriter, loc, std::numeric_limits<float>::infinity());
    Value xIsInf = hfusion::createCmpOp(rewriter, loc, ctx.absX, posInf,
                                        hfusion::CompareFn::vge)
                       ->getResult(0);
    Value posInfTensor =
        rewriter.create<linalg::FillOp>(loc, posInf, ctx.empty).getResult(0);
    result = createSelect(rewriter, loc, xIsInf, posInfTensor, result);

    // FP32 -> FP16 if needed
    if (inType.isF16())
      result = hfusion::castTo(rewriter, result, rewriter.getF16Type(),
                               hfusion::RoundMode::ROUND);
    return result;
  }

  Value f32Const(PatternRewriter &rewriter, Location loc, double v) const {
    auto f32 = rewriter.getF32Type();
    return rewriter.create<arith::ConstantOp>(loc, f32,
                                              rewriter.getFloatAttr(f32, v));
  }

  Value createSelect(PatternRewriter &rewriter, Location loc, Value cond,
                     Value trueVal, Value falseVal) const {
    auto selEmpty = utils::createEmptyOp(rewriter, loc, trueVal);
    return rewriter
        .create<hfusion::SelectOp>(loc, TypeRange{selEmpty.getType()},
                                   ValueRange{cond, trueVal, falseVal},
                                   ValueRange{selEmpty})
        .getResult(0);
  }

  Value createBinOp(PatternRewriter &rewriter, Location loc,
                    linalg::BinaryFn fn, Value inp1, Value inp2,
                    Value out) const {
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, fn, ValueRange({inp1, inp2}), out)
        ->getResult(0);
  }

  Value createUnaryOp(PatternRewriter &rewriter, Location loc,
                      linalg::UnaryFn fn, Value inp, Value out) const {
    return hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                  linalg::UnaryFnAttr>(
               rewriter, loc, fn, ValueRange{inp}, ValueRange{out})
        ->getResult(0);
  }
};

/// Normalize signbit(x) using bitwise operations on IEEE 754 values.
struct NormalizeSignBitOp : public OpRewritePattern<SignBitOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(SignBitOp op,
                                PatternRewriter &rewriter) const override {
    Value input = op.getInput();
    auto loc = op.getLoc();

    auto inputTensorType = mlir::dyn_cast<RankedTensorType>(input.getType());
    if (!inputTensorType) {
      return failure();
    }

    auto elementType = getElementTypeOrSelf(input.getType());
    Type intType;
    uint64_t maskVal;

    if (elementType.isF32()) {
      intType = rewriter.getI32Type();
      maskVal = 0x80000000U;
    } else if (elementType.isF16() || elementType.isBF16()) {
      intType = rewriter.getI16Type();
      maskVal = 0x8000U;
    } else {
      llvm::report_fatal_error("unsupported data type");
    }

    auto intTensorType = inputTensorType.clone(intType);

    Value emptyInt1 = rewriter.create<tensor::EmptyOp>(
        loc, intTensorType.getShape(), intType);
    Value bitcasted = rewriter
                          .create<hfusion::BitcastOp>(
                              loc, TypeRange{intTensorType}, ValueRange{input},
                              ValueRange{emptyInt1})
                          .getResult(0);

#ifndef BSPUB_DAVINCI_BISHENGIR_A5
    Value maskScalar =
        rewriter.create<arith::ConstantIntOp>(loc, maskVal, intType);
#else
    Value maskScalar =
        rewriter.create<arith::ConstantIntOp>(loc, intType, maskVal);
#endif
    Value emptyInt2 = rewriter.create<tensor::EmptyOp>(
        loc, intTensorType.getShape(), intType);
    auto vandAttr = hfusion::BinaryFnAttr::get(rewriter.getContext(),
                                               hfusion::BinaryFn::vand);
    Value andResult =
        rewriter
            .create<hfusion::ElemwiseBinaryOp>(
                loc, TypeRange{intTensorType},
                ValueRange{bitcasted, maskScalar}, ValueRange{emptyInt2},
                ArrayRef<NamedAttribute>{
                    rewriter.getNamedAttr("fun", vandAttr)})
            .getResult(0);

#ifndef BSPUB_DAVINCI_BISHENGIR_A5
    Value zeroScalar = rewriter.create<arith::ConstantIntOp>(loc, 0, intType);
#else
    Value zeroScalar = rewriter.create<arith::ConstantIntOp>(loc, intType, 0);
#endif
    auto i1TensorType = inputTensorType.clone(rewriter.getI1Type());
    Value emptyI1 = rewriter.create<tensor::EmptyOp>(
        loc, i1TensorType.getShape(), rewriter.getI1Type());
    auto vneAttr = hfusion::CompareFnAttr::get(rewriter.getContext(),
                                               hfusion::CompareFn::vne);
    Value cmpResult =
        rewriter
            .create<hfusion::CompareOp>(
                loc, TypeRange{i1TensorType}, ValueRange{andResult, zeroScalar},
                ValueRange{emptyI1},
                ArrayRef<NamedAttribute>{
                    rewriter.getNamedAttr("compare_fn", vneAttr)})
            .getResult(0);

    rewriter.replaceOp(op, cmpResult);
    return success();
  }
};

class NormalizeInvTrigBase : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

protected:
  Value f32Const(PatternRewriter &rewriter, Location loc, float v) const {
    auto f32 = rewriter.getF32Type();
    return rewriter.create<arith::ConstantOp>(loc, f32,
                                              rewriter.getFloatAttr(f32, v));
  }

  // Calculate: a * b + c
  Value mulAdd(PatternRewriter &rewriter, Location loc, Value a, Value b,
               Value c, Value out) const {
    auto mul = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
                   rewriter, loc, linalg::BinaryFn::mul, ValueRange{a, b}, out)
                   ->getResult(0);
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, linalg::BinaryFn::add, ValueRange{mul, c}, out)
        ->getResult(0);
  }

  // Minimax polynomial P(t) via Horner scheme
  // P(t) = P0 + t*(P1 + t*P2)
  // single polynomial on [0, 0.25], shared by asin AND acos
  // asin(x_in) ≈ x_in + x_in*t*P(t), t = x_in²
  Value calculateHornerPolyP(PatternRewriter &rewriter, Location loc,
                             Value t) const {
    auto empty = utils::createEmptyOp(rewriter, loc, t);

    Value p = f32Const(rewriter, loc, trig::INVTRIG_P2);
    p = mulAdd(rewriter, loc, p, t, f32Const(rewriter, loc, trig::INVTRIG_P1),
               empty);
    p = mulAdd(rewriter, loc, p, t, f32Const(rewriter, loc, trig::INVTRIG_P0),
               empty);
    return p;
  }

  Value createSelect(PatternRewriter &rewriter, Location loc, Value cond,
                     Value t, Value f) const {
    auto empty = utils::createEmptyOp(rewriter, loc, t);
    return rewriter
        .create<hfusion::SelectOp>(loc, TypeRange(empty),
                                   ValueRange{cond, t, f}, ValueRange(empty))
        ->getResult(0);
  }
};

/// acos(x)
/// 1. x_in = |a|<0.5 ? |a| : sqrt((1-|a|)/2)
/// 2. t = x_in², Horner P(t), asin_x = x_in + x_in*t*P
/// 3. |a|<0.5: acos = a>=0 ? π/2-asin_x : π/2+asin_x
///    |a|>=0.5: acos = a>=0 ? 2*asin_x : π-2*asin_x
struct NormalizeAcosOp : public NormalizeInvTrigBase {
  using NormalizeInvTrigBase::NormalizeInvTrigBase;

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() || op.getFun() != hfusion::UnaryFn::acos) {
      return failure();
    }

    Location loc = op.getLoc();
    Value input = op.getDpsInputs()[0];
    auto inTy = getElementTypeOrSelf(input.getType());
    bool isF16 = inTy.isF16();

    if (isF16) {
      input = hfusion::castTo(rewriter, input, rewriter.getF32Type(),
                              hfusion::RoundMode::ROUND);
    }

    // -------------------------------------------------------------
    // Pre-computation for polynomial
    // -------------------------------------------------------------
    Value xAbs, isSmall, xIn;
    std::tie(xAbs, isSmall, xIn) = preprocess(rewriter, loc, input);

    // -------------------------------------------------------------
    // Polynomial approximation for asin(x)
    // -------------------------------------------------------------
    Value asinX = calculateAsinApproximation(rewriter, loc, xIn);

    // -------------------------------------------------------------
    // Combine results based on input ranges
    // -------------------------------------------------------------
    Value result = combine(rewriter, loc, input, asinX, isSmall);

    if (isF16) {
      result = hfusion::castTo(rewriter, result, rewriter.getF16Type(),
                               hfusion::RoundMode::ROUND);
    }

    rewriter.replaceOp(op, result);
    return success();
  }

private:
  // Pre-process input: calculate |a|, isSmall condition, and x_in for poly
  std::tuple<Value, Value, Value> preprocess(PatternRewriter &rewriter,
                                             Location loc, Value input) const {
    auto empty = utils::createEmptyOp(rewriter, loc, input);
    // |a|
    Value xAbs =
        hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                               linalg::UnaryFnAttr>(
            rewriter, loc, linalg::UnaryFn::abs, ValueRange{input}, empty)
            ->getResult(0);
    // z = (1 - |a|) * 0.5
    Value oneMinusAbs =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::sub,
            ValueRange{f32Const(rewriter, loc, 1.0f), xAbs}, empty)
            ->getResult(0);
    Value z = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                      linalg::BinaryFn, linalg::BinaryFnAttr>(
                  rewriter, loc, linalg::BinaryFn::mul,
                  ValueRange{oneMinusAbs, f32Const(rewriter, loc, 0.5f)}, empty)
                  ->getResult(0);
    // s = sqrt(z)
    Value s = hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                                     hfusion::UnaryFnAttr>(
                  rewriter, loc, hfusion::UnaryFn::sqrt, ValueRange{z}, empty)
                  ->getResult(0);
    // isSmall = |a| < 0.5
    Value isSmall = createCmpOp(rewriter, loc, xAbs,
                                f32Const(rewriter, loc, 0.5f), CompareFn::vlt)
                        ->getResult(0);
    // x_in = isSmall ? |a| : s
    Value xIn = createSelect(rewriter, loc, isSmall, xAbs, s);
    return std::make_tuple(xAbs, isSmall, xIn);
  }

  // Calculate asin(x_in) ≈ x_in + x_in*t*P(t), where t = x_in²
  Value calculateAsinApproximation(PatternRewriter &rewriter, Location loc,
                                   Value xIn) const {
    auto empty = utils::createEmptyOp(rewriter, loc, xIn);
    // t = x_in * x_in
    Value t =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{xIn, xIn}, empty)
            ->getResult(0);
    // Horner: p = P(t)
    Value p = calculateHornerPolyP(rewriter, loc, t);
    // x_in * t
    Value xT =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{xIn, t}, empty)
            ->getResult(0);
    // x_in * t * P
    Value xTP =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{xT, p}, empty)
            ->getResult(0);
    // asin_x = x_in + x_in*t*P
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, linalg::BinaryFn::add, ValueRange{xIn, xTP},
               empty)
        ->getResult(0);
  }

  // Combine results for the four cases of acos
  Value combine(PatternRewriter &rewriter, Location loc, Value input,
                Value asinX, Value isSmall) const {
    auto empty = utils::createEmptyOp(rewriter, loc, input);
    Value piHalf = f32Const(rewriter, loc, trig::PI_O_2);
    // small_pos = π/2 - asin_x
    Value smallPos =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::sub, ValueRange{piHalf, asinX},
            empty)
            ->getResult(0);
    // small_neg = π/2 + asin_x
    Value smallNeg =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add, ValueRange{piHalf, asinX},
            empty)
            ->getResult(0);
    // big_pos = 2 * asin_x
    Value bigPos =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{asinX, f32Const(rewriter, loc, 2.0f)}, empty)
            ->getResult(0);
    // big_neg = π - 2*asin_x
    Value bigNeg =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::sub,
            ValueRange{f32Const(rewriter, loc, trig::PI), bigPos}, empty)
            ->getResult(0);
    // a < 0 ?
    Value isNeg = createCmpOp(rewriter, loc, input,
                              f32Const(rewriter, loc, 0.0f), CompareFn::vlt)
                      ->getResult(0);
    // resSmall = isNeg ? smallNeg : smallPos
    Value resSmall = createSelect(rewriter, loc, isNeg, smallNeg, smallPos);
    // resLarge = isNeg ? bigNeg : bigPos
    Value resLarge = createSelect(rewriter, loc, isNeg, bigNeg, bigPos);
    // result = isSmall ? resSmall : resLarge
    return createSelect(rewriter, loc, isSmall, resSmall, resLarge);
  }
};

/// asin(x)
/// 1. x_in = |a|<0.5 ? |a| : sqrt((1-|a|)/2)
/// 2. t = x_in², Horner P(t), asin_x = x_in + x_in*t*P
/// 3. |a|<0.5: result = asin_x
///    |a|>=0.5: result = π/2 - 2*asin_x
/// 4. result = sign(a) * result
struct NormalizeAsinOp : public NormalizeInvTrigBase {
  using NormalizeInvTrigBase::NormalizeInvTrigBase;

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() || op.getFun() != hfusion::UnaryFn::asin) {
      return failure();
    }

    Location loc = op.getLoc();
    Value input = op.getDpsInputs()[0];
    auto inTy = getElementTypeOrSelf(input.getType());
    bool isF16 = inTy.isF16();

    if (isF16) {
      input = hfusion::castTo(rewriter, input, rewriter.getF32Type(),
                              hfusion::RoundMode::ROUND);
    }

    // -------------------------------------------------------------
    // Pre-computation for polynomial
    // -------------------------------------------------------------
    Value xAbs, isSmall, xIn;
    std::tie(xAbs, isSmall, xIn) = preprocess(rewriter, loc, input);

    // -------------------------------------------------------------
    // Polynomial approximation for asin(x)
    // -------------------------------------------------------------
    Value asinX = calculateAsinApproximation(rewriter, loc, xIn);

    // -------------------------------------------------------------
    // Combine results based on input ranges
    // -------------------------------------------------------------
    Value result = combine(rewriter, loc, input, asinX, isSmall);

    if (isF16) {
      result = hfusion::castTo(rewriter, result, rewriter.getF16Type(),
                               hfusion::RoundMode::ROUND);
    }

    rewriter.replaceOp(op, result);
    return success();
  }

private:
  // Pre-process input: calculate |a|, isSmall condition, and x_in for poly
  std::tuple<Value, Value, Value> preprocess(PatternRewriter &rewriter,
                                             Location loc, Value input) const {
    auto empty = utils::createEmptyOp(rewriter, loc, input);
    // |a|
    Value xAbs =
        hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                               linalg::UnaryFnAttr>(
            rewriter, loc, linalg::UnaryFn::abs, ValueRange{input}, empty)
            ->getResult(0);
    // z = (1 - |a|) * 0.5
    Value oneMinusAbs =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::sub,
            ValueRange{f32Const(rewriter, loc, 1.0f), xAbs}, empty)
            ->getResult(0);
    Value z = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                      linalg::BinaryFn, linalg::BinaryFnAttr>(
                  rewriter, loc, linalg::BinaryFn::mul,
                  ValueRange{oneMinusAbs, f32Const(rewriter, loc, 0.5f)}, empty)
                  ->getResult(0);
    // s = sqrt(z)
    Value s = hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                                     hfusion::UnaryFnAttr>(
                  rewriter, loc, hfusion::UnaryFn::sqrt, ValueRange{z}, empty)
                  ->getResult(0);
    // isSmall = |a| < 0.5
    Value isSmall = createCmpOp(rewriter, loc, xAbs,
                                f32Const(rewriter, loc, 0.5f), CompareFn::vlt)
                        ->getResult(0);
    // x_in = isSmall ? |a| : s
    Value xIn = createSelect(rewriter, loc, isSmall, xAbs, s);
    return std::make_tuple(xAbs, isSmall, xIn);
  }

  // Calculate asin(x_in) ≈ x_in + x_in*t*P(t), where t = x_in²
  Value calculateAsinApproximation(PatternRewriter &rewriter, Location loc,
                                   Value xIn) const {
    auto empty = utils::createEmptyOp(rewriter, loc, xIn);
    // t = x_in * x_in
    Value t =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{xIn, xIn}, empty)
            ->getResult(0);
    // Horner: p = P(t)
    Value p = calculateHornerPolyP(rewriter, loc, t);
    // x_in * t
    Value xT =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{xIn, t}, empty)
            ->getResult(0);
    // x_in * t * P
    Value xTP =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{xT, p}, empty)
            ->getResult(0);
    // asin_x = x_in + x_in*t*P
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, linalg::BinaryFn::add, ValueRange{xIn, xTP},
               empty)
        ->getResult(0);
  }

  // Combine results for the two cases of asin and apply sign
  Value combine(PatternRewriter &rewriter, Location loc, Value input,
                Value asinX, Value isSmall) const {
    auto empty = utils::createEmptyOp(rewriter, loc, input);
    // 2 * asin_x
    Value twoAsinX =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{asinX, f32Const(rewriter, loc, 2.0f)}, empty)
            ->getResult(0);
    // π/2 - 2*asin_x
    Value bigResult =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::sub,
            ValueRange{f32Const(rewriter, loc, trig::PI_O_2), twoAsinX}, empty)
            ->getResult(0);
    // resultAbs = isSmall ? asin_x : bigResult
    Value resultAbs = createSelect(rewriter, loc, isSmall, asinX, bigResult);
    // Apply sign: result = a < 0 ? -resultAbs : resultAbs
    Value negResultAbs =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{resultAbs, f32Const(rewriter, loc, -1.0f)}, empty)
            ->getResult(0);
    Value isNeg = createCmpOp(rewriter, loc, input,
                              f32Const(rewriter, loc, 0.0f), CompareFn::vlt)
                      ->getResult(0);
    return createSelect(rewriter, loc, isNeg, negResultAbs, resultAbs);
  }
};

/// atanh(x)
/// Two-path piecewise implementation:
/// 1. |x| < 0.5:  atanh(x) = 0.5 * log1p(2|x| + 2|x|²/(1-|x|))
/// 2. |x| >= 0.5: atanh(x) = 0.5 * log1p(2|x|/(1-|x|))
/// Final result is multiplied by sign(x).
struct NormalizeAtanhOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() ||
        op.getFun() != hfusion::UnaryFn::atanh) {
      return failure();
    }

    Value input = op.getDpsInputs()[0];
    auto inTy = getElementTypeOrSelf(input.getType());

    // FP16 -> FP32 for precision
    if (inTy.isF16()) {
      input = hfusion::castTo(rewriter, input, rewriter.getF32Type(),
                              hfusion::RoundMode::ROUND);
    }

    Location loc = op.getLoc();
    Value resultAbs = calculateAbsAtanh(rewriter, loc, input);
    Value result = applySign(rewriter, loc, input, resultAbs);

    // FP32 -> FP16
    if (inTy.isF16()) {
      result = hfusion::castTo(rewriter, result, rewriter.getF16Type(),
                               hfusion::RoundMode::ROUND);
    }

    rewriter.replaceOp(op, result);
    return success();
  }

private:
  Value f32Const(PatternRewriter &rewriter, Location loc, float v) const {
    auto f32 = rewriter.getF32Type();
    return rewriter.create<arith::ConstantOp>(loc, f32,
                                              rewriter.getFloatAttr(f32, v));
  }

  Value createSelect(PatternRewriter &rewriter, Location loc, Value cond,
                     Value t, Value f) const {
    auto empty = utils::createEmptyOp(rewriter, loc, t);
    return rewriter
        .create<hfusion::SelectOp>(loc, TypeRange(empty),
                                   ValueRange{cond, t, f}, ValueRange(empty))
        ->getResult(0);
  }

  // Case 1: |x| < 0.5, atanh(x) = 0.5 * log1p(2x + 2x^2/(1-x))
  Value calculateSmallAbs(PatternRewriter &rewriter, Location loc, Value xAbs,
                          Value oneMinusX, Value twoX) const {
    auto empty = utils::createEmptyOp(rewriter, loc, xAbs);
    // 2 * |x| * |x|
    Value twoXSq =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{twoX, xAbs}, empty)
            ->getResult(0);
    // (2 * |x| * |x|) / (1 - |x|)
    Value term2 =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::div, ValueRange{twoXSq, oneMinusX},
            empty)
            ->getResult(0);
    // numerator_small = 2|x| + ...
    Value numSmall =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add, ValueRange{twoX, term2},
            empty)
            ->getResult(0);
    // log1p(numerator_small)
    Value log1pSmall =
        hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                               hfusion::UnaryFnAttr>(
            rewriter, loc, hfusion::UnaryFn::log1p, ValueRange{numSmall}, empty)
            ->getResult(0);
    // resSmall = 0.5 * ...
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, linalg::BinaryFn::mul,
               ValueRange{f32Const(rewriter, loc, 0.5f), log1pSmall}, empty)
        ->getResult(0);
  }

  // Case 2: 0.5 <= |x| < 1, atanh(x) = 0.5 * log1p(2x / (1-x))
  Value calculateLargeAbs(PatternRewriter &rewriter, Location loc,
                          Value oneMinusX, Value twoX) const {
    auto empty = utils::createEmptyOp(rewriter, loc, twoX);
    // numerator_large = 2|x| / (1-|x|)
    Value numLarge =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::div, ValueRange{twoX, oneMinusX},
            empty)
            ->getResult(0);
    // log1p(numerator_large)
    Value log1pLarge =
        hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                               hfusion::UnaryFnAttr>(
            rewriter, loc, hfusion::UnaryFn::log1p, ValueRange{numLarge}, empty)
            ->getResult(0);
    // resLarge = 0.5 * ...
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, linalg::BinaryFn::mul,
               ValueRange{f32Const(rewriter, loc, 0.5f), log1pLarge}, empty)
        ->getResult(0);
  }

  // Calculate |atanh(x)|
  Value calculateAbsAtanh(PatternRewriter &rewriter, Location loc,
                          Value input) const {
    auto empty = utils::createEmptyOp(rewriter, loc, input);
    // Common Ops: abs(x)
    Value xAbs =
        hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                               linalg::UnaryFnAttr>(
            rewriter, loc, linalg::UnaryFn::abs, ValueRange{input}, empty)
            ->getResult(0);
    // 1 - |x|
    Value oneMinusX =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::sub,
            ValueRange{f32Const(rewriter, loc, 1.0f), xAbs}, empty)
            ->getResult(0);
    // 2 * |x|
    Value twoX =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{f32Const(rewriter, loc, 2.0f), xAbs}, empty)
            ->getResult(0);

    // -------------------------------------------------------------
    // Case 1: |x| < 0.5
    // -------------------------------------------------------------
    Value resSmall = calculateSmallAbs(rewriter, loc, xAbs, oneMinusX, twoX);

    // -------------------------------------------------------------
    // Case 2: 0.5 <= |x| < 1
    // -------------------------------------------------------------
    Value resLarge = calculateLargeAbs(rewriter, loc, oneMinusX, twoX);

    // -------------------------------------------------------------
    // Combine Selection
    // -------------------------------------------------------------
    // Condition: |x| < 0.5 ?
    Value isSmall = createCmpOp(rewriter, loc, xAbs,
                                f32Const(rewriter, loc, 0.5f), CompareFn::vlt)
                        ->getResult(0);
    return createSelect(rewriter, loc, isSmall, resSmall, resLarge);
  }

  // Apply sign to the result: sign(x) * |atanh(x)|
  Value applySign(PatternRewriter &rewriter, Location loc, Value input,
                  Value resultAbs) const {
    auto empty = utils::createEmptyOp(rewriter, loc, input);
    // result = x < 0 ? -resultAbs : resultAbs
    Value negResultAbs =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{resultAbs, f32Const(rewriter, loc, -1.0f)}, empty)
            ->getResult(0);
    Value isNeg = createCmpOp(rewriter, loc, input,
                              f32Const(rewriter, loc, 0.0f), CompareFn::vlt)
                      ->getResult(0);
    return createSelect(rewriter, loc, isNeg, negResultAbs, resultAbs);
  }
};

/// acosh(x)
/// Three-path piecewise implementation for x >= 1:
/// 1. x >= 1e8 (large): acosh(x) ≈ log(x) + log(2)
/// 2. 2 <= x < 1e8 (medium): acosh(x) = log(x + sqrt((x-1)(x+1)))
/// 3. 1 <= x < 2 (small): acosh(x) = log1p(z + sqrt(z²+2z)), where z=x-1
/// Handles domain errors (x < 1 -> NaN) and boundary (x=1 -> 0).
struct NormalizeAcoshOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() ||
        op.getFun() != hfusion::UnaryFn::acosh) {
      return failure();
    }

    Value input = op.getDpsInputs()[0];
    auto inTy = getElementTypeOrSelf(input.getType());

    // FP16 -> FP32 for precision
    if (inTy.isF16()) {
      input = hfusion::castTo(rewriter, input, rewriter.getF32Type(),
                              hfusion::RoundMode::ROUND);
    }

    Location loc = op.getLoc();
    Value finalRes = calculateAcosh(rewriter, loc, input);

    // FP32 -> FP16
    if (inTy.isF16()) {
      finalRes = hfusion::castTo(rewriter, finalRes, rewriter.getF16Type(),
                                 hfusion::RoundMode::ROUND);
    }

    rewriter.replaceOp(op, finalRes);
    return success();
  }

private:
  Value f32Const(PatternRewriter &rewriter, Location loc, float v) const {
    auto f32 = rewriter.getF32Type();
    return rewriter.create<arith::ConstantOp>(loc, f32,
                                              rewriter.getFloatAttr(f32, v));
  }

  Value createSelect(PatternRewriter &rewriter, Location loc, Value cond,
                     Value t, Value f, Value init) const {
    return rewriter
        .create<hfusion::SelectOp>(loc, TypeRange(init), ValueRange{cond, t, f},
                                   ValueRange(init))
        ->getResult(0);
  }

  // Path 1: x >= 1e8, acosh(x) ~= log(x) + log(2)
  Value pathLarge(PatternRewriter &rewriter, Location loc, Value input) const {
    auto empty = utils::createEmptyOp(rewriter, loc, input);
    Value log2 = f32Const(rewriter, loc, 0.69314718056f); // M_LN2
    // log(x)
    Value logX =
        hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                               linalg::UnaryFnAttr>(
            rewriter, loc, linalg::UnaryFn::log, ValueRange{input}, empty)
            ->getResult(0);
    // log(x) + log(2)
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, linalg::BinaryFn::add, ValueRange{logX, log2},
               empty)
        ->getResult(0);
  }

  // Path 2: 2.0 <= x < 1e8, acosh(x) = log(x + sqrt((x - 1)(x + 1)))
  Value pathMedium(PatternRewriter &rewriter, Location loc, Value input,
                   Value one) const {
    auto empty = utils::createEmptyOp(rewriter, loc, input);
    // x - 1
    Value xMinus1 =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::sub, ValueRange{input, one}, empty)
            ->getResult(0);
    // x + 1
    Value xPlus1 =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add, ValueRange{input, one}, empty)
            ->getResult(0);
    // (x-1)*(x+1)
    Value termMedium =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{xMinus1, xPlus1},
            empty)
            ->getResult(0);
    // sqrt(...)
    Value sqrtMedium =
        hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                               hfusion::UnaryFnAttr>(
            rewriter, loc, hfusion::UnaryFn::sqrt, ValueRange{termMedium},
            empty)
            ->getResult(0);
    // x + sqrt(...)
    Value argMedium =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add, ValueRange{input, sqrtMedium},
            empty)
            ->getResult(0);
    // log(...)
    return hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                  linalg::UnaryFnAttr>(
               rewriter, loc, linalg::UnaryFn::log, ValueRange{argMedium},
               empty)
        ->getResult(0);
  }

  // Path 3: 1 <= x < 2.0, acosh(x) = log1p(z + sqrt(z*z + 2z)) where z = x-1
  Value pathSmall(PatternRewriter &rewriter, Location loc, Value xMinus1,
                  Value two) const {
    auto empty = utils::createEmptyOp(rewriter, loc, xMinus1);
    Value z = xMinus1;
    // z*z
    Value zSq =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{z, z}, empty)
            ->getResult(0);
    // 2*z
    Value twoZ =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{two, z}, empty)
            ->getResult(0);
    // z^2 + 2z
    Value innerSmall =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add, ValueRange{zSq, twoZ}, empty)
            ->getResult(0);
    // sqrt(...)
    Value sqrtSmall =
        hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                               hfusion::UnaryFnAttr>(
            rewriter, loc, hfusion::UnaryFn::sqrt, ValueRange{innerSmall},
            empty)
            ->getResult(0);
    // z + sqrt(...)
    Value argSmall =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add, ValueRange{z, sqrtSmall},
            empty)
            ->getResult(0);
    // log1p(...)
    return hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                                  hfusion::UnaryFnAttr>(
               rewriter, loc, hfusion::UnaryFn::log1p, ValueRange{argSmall},
               empty)
        ->getResult(0);
  }

  // Main calculation logic for acosh
  Value calculateAcosh(PatternRewriter &rewriter, Location loc,
                       Value input) const {
    auto empty = utils::createEmptyOp(rewriter, loc, input);
    // Constants
    Value one = f32Const(rewriter, loc, 1.0f);
    Value two = f32Const(rewriter, loc, 2.0f);
    Value largeThresh = f32Const(rewriter, loc, 1.0e8f);

    // -------------------------------------------------------------
    // Path 1: x >= 1e8
    // -------------------------------------------------------------
    Value resLarge = pathLarge(rewriter, loc, input);

    // -------------------------------------------------------------
    // Path 2: 2.0 <= x < 1e8
    // -------------------------------------------------------------
    Value resMedium = pathMedium(rewriter, loc, input, one);

    // -------------------------------------------------------------
    // Path 3: 1 <= x < 2.0
    // -------------------------------------------------------------
    Value xMinus1 =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::sub, ValueRange{input, one}, empty)
            ->getResult(0);
    Value resSmall = pathSmall(rewriter, loc, xMinus1, two);

    // -------------------------------------------------------------
    // Combine Results
    // -------------------------------------------------------------
    // x >= 2.0 ?
    Value condMedium =
        createCmpOp(rewriter, loc, input, two, CompareFn::vge)->getResult(0);
    Value res1 =
        createSelect(rewriter, loc, condMedium, resMedium, resSmall, empty);
    // x >= 1e8 ?
    Value condLarge =
        createCmpOp(rewriter, loc, input, largeThresh, CompareFn::vge)
            ->getResult(0);
    Value resultAbs =
        createSelect(rewriter, loc, condLarge, resLarge, res1, empty);

    // -------------------------------------------------------------
    // Handle Domain Error (x < 1.0) and Exact 1.0
    // -------------------------------------------------------------
    Value nanVal = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getF32Type(),
        rewriter.getFloatAttr(rewriter.getF32Type(),
                              std::numeric_limits<float>::quiet_NaN()));
    Value condDomain =
        createCmpOp(rewriter, loc, input, one, CompareFn::vlt)->getResult(0);
    Value resWithNan =
        createSelect(rewriter, loc, condDomain, nanVal, resultAbs, empty);

    Value zero = f32Const(rewriter, loc, 0.0f);
    Value condOne =
        createCmpOp(rewriter, loc, input, one, CompareFn::veq)->getResult(0);
    return createSelect(rewriter, loc, condOne, zero, resWithNan, empty);
  }
};

/// asinh(x)
/// 1. z = |x|, sgn = x < 0 ? -1.0 : 1.0
/// 2. Small (|x| < 2⁻¹²): mag = z (Taylor approximation)
/// 3. Large (|x| >= 10⁸): mag = ln(z) + ln(2) (Avoids z² overflow)
/// 4. Normal (else): mag = ln(z + sqrt(z² + 1))
/// 5. asinh(x) = sgn * mag (Odd function symmetry)
///
/// NormalizeAsinhOp: Decomposes asinh(x) into high-performance base
/// instructions. This implementation balances precision and performance using a
/// three-path piecewise approach based on the input magnitude.
struct NormalizeAsinhOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    // Only process asinh operations within the hfusion dialect
    if (!op.hasPureTensorSemantics() ||
        op.getFun() != hfusion::UnaryFn::asinh) {
      return failure();
    }

    Value input = op.getDpsInputs()[0];
    auto inTy = getElementTypeOrSelf(input.getType());

    // -------------------------------------------------------------------------
    // Step 1: Precision Promotion (FP16 -> FP32)
    // FP16 has a limited dynamic range (max 65504). Calculating x^2 can easily
    // cause overflow or significant rounding errors. Promoting to FP32 for
    // intermediate transcendental calculations is the standard approach for
    // NPU.
    // -------------------------------------------------------------------------
    if (inTy.isF16()) {
      input = hfusion::castTo(rewriter, input, rewriter.getF32Type(),
                              hfusion::RoundMode::ROUND);
    }

    Location loc = op.getLoc();
    // Call the core computation logic to generate the piecewise subgraph
    Value finalRes = calculateAsinh(rewriter, loc, input);

    // -------------------------------------------------------------------------
    // Step 2: Demotion (FP32 -> FP16)
    // Cast the result back to FP16 only if the original input was FP16.
    // -------------------------------------------------------------------------
    if (inTy.isF16()) {
      finalRes = hfusion::castTo(rewriter, finalRes, rewriter.getF16Type(),
                                 hfusion::RoundMode::ROUND);
    }

    // Replace the original operator with the normalized sequence
    rewriter.replaceOp(op, finalRes);
    return success();
  }

private:
  /// Helper: Create a F32 scalar constant
  Value f32Const(PatternRewriter &rewriter, Location loc, float v) const {
    auto f32 = rewriter.getF32Type();
    return rewriter.create<arith::ConstantOp>(loc, f32,
                                              rewriter.getFloatAttr(f32, v));
  }
  /// Helper: Create a hfusion.select operation to leverage NPU vsel
  /// instructions
  Value createSelect(PatternRewriter &rewriter, Location loc, Value cond,
                     Value t, Value f, Value init) const {
    return rewriter
        .create<hfusion::SelectOp>(loc, TypeRange(init), ValueRange{cond, t, f},
                                   ValueRange(init))
        ->getResult(0);
  }

  /// Path for large values: ln(|x|) + ln(2)
  /// Used when |x| >= 10⁸ to prevent z² from overflowing FP32 range.
  Value pathLarge(PatternRewriter &rewriter, Location loc,
                  Value absInput) const {
    auto empty = utils::createEmptyOp(rewriter, loc, absInput);
    // Precomputed ln(2)
    Value ln2 = f32Const(rewriter, loc, 0.69314718f);
    // Calculate log(|x|), which maps to NPU vlog instruction
    Value logX =
        hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                               linalg::UnaryFnAttr>(
            rewriter, loc, linalg::UnaryFn::log, ValueRange{absInput}, empty)
            ->getResult(0);
    // Final result for large path: ln(z) + ln(2)
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, linalg::BinaryFn::add, ValueRange{logX, ln2},
               empty)
        ->getResult(0);
  }

  /// Path for normal values: ln(|x| + sqrt(|x|² + 1))
  /// Used for the range 2⁻¹² <= |x| < 10⁸.
  Value pathNormal(PatternRewriter &rewriter, Location loc,
                   Value absInput) const {
    auto empty = utils::createEmptyOp(rewriter, loc, absInput);
    Value one = f32Const(rewriter, loc, 1.0f);

    // Calculate |x|^2
    Value z2 = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
                   rewriter, loc, linalg::BinaryFn::mul,
                   ValueRange{absInput, absInput}, empty)
                   ->getResult(0);
    // Calculate |x|^2 + 1
    Value z2p1 =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add, ValueRange{z2, one}, empty)
            ->getResult(0);

    // Calculate sqrt(|x|^2 + 1) using NPU vsqrt instruction
    Value sqrtVal =
        hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                               hfusion::UnaryFnAttr>(
            rewriter, loc, hfusion::UnaryFn::sqrt, ValueRange{z2p1}, empty)
            ->getResult(0);

    // Calculate ln(|x| + sqrt(...))
    Value argLog =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add, ValueRange{absInput, sqrtVal},
            empty)
            ->getResult(0);

    return hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                  linalg::UnaryFnAttr>(
               rewriter, loc, linalg::UnaryFn::log, ValueRange{argLog}, empty)
        ->getResult(0);
  }
  /// Core orchestration: Implements piecewise selection and sign restoration
  Value calculateAsinh(PatternRewriter &rewriter, Location loc,
                       Value input) const {
    auto empty = utils::createEmptyOp(rewriter, loc, input);
    Value zero = f32Const(rewriter, loc, 0.0f);
    Value largeThr = f32Const(rewriter, loc, 1.0e8f);
    Value smallThr = f32Const(rewriter, loc, 2.44140625e-4f); // 2^-12

    // 1. Get magnitude z = |x|
    Value absInput =
        hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                               linalg::UnaryFnAttr>(
            rewriter, loc, linalg::UnaryFn::abs, ValueRange{input}, empty)
            ->getResult(0);

    // 2. Pre-construct path results (Greedy rewrite pattern)
    Value resLarge = pathLarge(rewriter, loc, absInput);
    Value resNormal = pathNormal(rewriter, loc, absInput);
    // pathSmall directly reuses absInput (|x| < 2^-12)

    // 3. Nested selection logic for magnitude (Magnitude = f(z))
    // Decision A: If z < 2^-12, return z (Small Path); else return normal
    // result
    Value condSmall =
        createCmpOp(rewriter, loc, absInput, smallThr, CompareFn::vlt)
            ->getResult(0);
    Value res1 =
        createSelect(rewriter, loc, condSmall, absInput, resNormal, empty);

    // Decision B: If z >= 10^8, return resLarge (Large Path); else return
    // result from Decision A
    Value condLarge =
        createCmpOp(rewriter, loc, absInput, largeThr, CompareFn::vge)
            ->getResult(0);
    Value mag = createSelect(rewriter, loc, condLarge, resLarge, res1, empty);

    // 4. Restore sign using the odd function property: asinh(-x) = -asinh(x)
    // Logic: result = (input < 0) ? -mag : mag
    Value isNeg =
        createCmpOp(rewriter, loc, input, zero, CompareFn::vlt)->getResult(0);
    Value negOne = f32Const(rewriter, loc, -1.0f);
    Value negMag =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{mag, negOne},
            empty)
            ->getResult(0);

    return createSelect(rewriter, loc, isNeg, negMag, mag, empty);
  }
};

/// normalize the specific cmp pattern to cast op in the non-bool scenario.
/// eg.
///  scalar = const 0
///  src0 = fill(scalar, dst) -> i8
///  y = hfusion.cmpi x, src0 {vne} ->  i1
/// is normalized to
///  y = hfusion.cast x -> i1
///
/// erase the redundant cmp op in the bool scenario.
/// eg.
///  src0 = fill(false, dst) -> i1
///  y = hfusion.cmpi x, src0 {vne} ->  i1
///  use y
/// is normalized to
///  use x

struct NormalizeCmpToCastOp : public OpRewritePattern<CompareOp> {
public:
  using OpRewritePattern<CompareOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CompareOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    // Whether comparing with const zero
    size_t nonZeroSrcIndx = 0;
    llvm::SmallVector<Value> inputs = op.getInputs();
    if (isZero(inputs[0])) {
      nonZeroSrcIndx = 1;
    } else if (isZero(inputs[1])) {
      nonZeroSrcIndx = 0;
    } else {
      return failure();
    }

    if (op.getCompareFn() != CompareFn::vne) {
      return failure();
    }

    // The result of `bool value vne const 0` equals the origin value.
    Value &src = inputs[nonZeroSrcIndx];
    auto tensorType = dyn_cast<RankedTensorType>(src.getType());
    bool isSrcBool = (tensorType && tensorType.getElementTypeBitWidth() == 1);
    if (isSrcBool) {
      // Erase redundant CompareOp
      rewriter.replaceAllUsesWith(op->getResults()[0], src);
      rewriter.eraseOp(op);
      return success();
    }

    hfusion::RoundMode rounding = hfusion::RoundMode::RINT;
    auto roundingAttr = rewriter.getAttr<hfusion::RoundModeAttr>(rounding);
    auto modeAttr = rewriter.getNamedAttr(hfusion::RoundModeAttr::getMnemonic(),
                                          roundingAttr);
    auto castOp = rewriter.create<hfusion::CastOp>(
        op->getLoc(), TypeRange(op.getResults()),
        ValueRange{inputs[nonZeroSrcIndx]}, ValueRange{op.getOutputs()[0]},
        ArrayRef{modeAttr});
    rewriter.replaceOp(op, castOp);

    return success();
  }
};

namespace {
/// Normalize cmp Vne to Not(cmp Veq)
/// Because ne will work incorrectly, if src element value is NAN
/// eg.
///  y = hfusion.compare x, z {vne} ->  i1
/// is normalized to
/// tmp = hfusion.compare x, z {veq} ->  i1
///  y = hfusion.elemwise {unary <vnot>} tmp -> i1
struct NormalizeCmpVne : public OpRewritePattern<CompareOp> {
public:
  using OpRewritePattern<CompareOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CompareOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();
    if (op.getCompareFn() != CompareFn::vne)
      return failure();
    Value lhs = op.getInputs()[0];
    Value rhs = op.getInputs()[1];

    // create eq op
    // replace OG op with not op
    auto veqOp = createCmpOp(rewriter, op->getLoc(), lhs, rhs, CompareFn::veq);
    auto vnotOp =
        hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                               hfusion::UnaryFnAttr>(
            rewriter, op->getLoc(), hfusion::UnaryFn::vnot,
            ValueRange{veqOp->getResults()}, ValueRange(op.getOutputs()));
    rewriter.replaceOp(op, vnotOp);

    return success();
  }
};
} // namespace

/// normalize negf op to mul op
/// eg.
///  y = linalg.elemwise_unary {negf} (x)
///  is normalized to
///  y = linalg.elemwise_binary {mul} (x, -1)
struct NormalizeNegToMul : public OpRewritePattern<linalg::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<linalg::ElemwiseUnaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    if (op.getFun() != linalg::UnaryFn::negf) {
      return failure();
    }

    auto input = op.getDpsInputs()[0];
    auto elementType = getElementTypeOrSelf(input.getType());
    Value one = rewriter.create<arith::ConstantOp>(
        op->getLoc(), elementType, rewriter.getFloatAttr(elementType, -1.0));
    auto mulOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, op->getLoc(), linalg::BinaryFn::mul,
            ValueRange{input, one}, ValueRange(op.getDpsInits()[0]));
    rewriter.replaceOp(op, mulOp);
    return success();
  }
};

/// normalize div op to rec op
/// eg.
///  y = linalg.div(1, x)
///  is normalized to
///  y = hfuson.elemwise_unary {rec}(x)
struct NormalizeDivVSToRec : public OpRewritePattern<linalg::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<linalg::ElemwiseBinaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    if (op.getFun() != linalg::BinaryFn::div) {
      return failure();
    }

    auto inputs = op.getDpsInputs();
    auto input0Type = inputs[0].getType();
    if (!input0Type.isIntOrFloat()) {
      return failure();
    }

    auto elemType = getElementTypeOrSelf(input0Type);
    if (elemType.isF32() || elemType.isBF16()) {
      // rec accuracy is not enough for f32, and bf16 will be cast to f32
      // finally
      return failure();
    }

    auto input0ConstOp =
        dyn_cast_or_null<arith::ConstantOp>(inputs[0].getDefiningOp());
    if (!input0ConstOp) {
      return failure();
    }
    auto constFloatAttr = dyn_cast<FloatAttr>(input0ConstOp.getValue());
    if (!constFloatAttr) {
      return failure();
    }
    llvm::APFloat oneFloat(constFloatAttr.getValue().getSemantics(), 1);
    if (!input0ConstOp || constFloatAttr.getValue() != oneFloat) {
      return failure();
    }

    auto recOP = hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp,
                                        hfusion::UnaryFn, hfusion::UnaryFnAttr>(
        rewriter, op->getLoc(), hfusion::UnaryFn::rec, ValueRange{inputs[1]},
        ValueRange(op.getDpsInits()[0]));
    rewriter.replaceOp(op, recOP);
    return success();
  }
};

/// normalize rsqrt op to rec(sqrt) op
/// eg.
///  y = hfusion elemwise unary {rsqrt} (x)
///  is normalized to
///  tmp = hfusion elemwise unary {sqrt} (x)
///  y = hfuson.elemwise_unary {rec}(tmp)
struct NormalizeRSqrtOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    if (op.getFun() != hfusion::UnaryFn::rsqrt) {
      return failure();
    }

    auto input = op.getDpsInputs()[0];
    auto emptyOp = utils::createEmptyOp(rewriter, op->getLoc(), input);

    auto sqrtOP =
        hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                               hfusion::UnaryFnAttr>(
            rewriter, op->getLoc(), hfusion::UnaryFn::sqrt, ValueRange{input},
            ValueRange(emptyOp));

    auto recInput = sqrtOP->getResults();
    auto recOP = hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp,
                                        hfusion::UnaryFn, hfusion::UnaryFnAttr>(
        rewriter, op->getLoc(), hfusion::UnaryFn::rec, ValueRange{recInput},
        ValueRange(op.getDpsInits()[0]));
    rewriter.replaceOp(op, recOP);
    return success();
  }
};

/// normalize logb(x) to ln(x) / ln(b) when log base b is not e
/// eg.
/// y = hfusion elemwise unary {log2} (x)
///  is normalized to
///  y = linalg.elemwise_unary {log}(x) / linalg.elemwise_unary {log}(2)
struct NormalizeLogLikeOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    auto hfusionFun = op.getFun();
    if (hfusionFun != hfusion::UnaryFn::log2 &&
        hfusionFun != hfusion::UnaryFn::log10) {
      return failure();
    }

    auto inType = getElementTypeOrSelf(op.getInputs()[0].getType());
    assert((inType.isF16() || inType.isF32()) &&
           "only support input Type is f16 or f32");

    Value input = op.getDpsInputs()[0];
    Value output = op.getOutputs()[0];
    if (inType.isF16()) {
      // for precision, cast input to fp32 and compute and then cast it back.
      input = castTo(rewriter, op.getDpsInputs()[0], rewriter.getF32Type());
      output = castTo(rewriter, op.getOutputs()[0], rewriter.getF32Type());
    }

    auto res = logBaseChange(rewriter, op, hfusionFun, input, output);

    if (inType.isF16()) {
      auto roundingAttr =
          rewriter.getAttr<hfusion::RoundModeAttr>(hfusion::RoundMode::RINT);
      auto modeAttr = rewriter.getNamedAttr(
          hfusion::RoundModeAttr::getMnemonic(), roundingAttr);
      auto resF16 = rewriter.create<hfusion::CastOp>(
          op.getLoc(), TypeRange(op.getResults()), ValueRange(res),
          ValueRange(op.getOutputs()[0]), modeAttr);
      rewriter.replaceOp(op, resF16);
    } else {
      rewriter.replaceOp(op, res);
    }

    return success();
  }

private:
  float getBaseNum(hfusion::UnaryFn hfusionFun) const {
    if (hfusionFun == hfusion::UnaryFn::log2) {
      return 2;
    } else if (hfusionFun == hfusion::UnaryFn::log10) {
      return 10;
    }
    llvm::report_fatal_error("unsupport log op");
  }

  Value logBaseChange(PatternRewriter &rewriter, hfusion::ElemwiseUnaryOp op,
                      hfusion::UnaryFn hfusionFun, Value input,
                      Value output) const {
    auto emptyLnCntOp = utils::createEmptyOp(rewriter, op->getLoc(), input);
    auto emptyOutOp = utils::createEmptyOp(rewriter, op->getLoc(), output);
    auto lnOp = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                       linalg::UnaryFnAttr>(
        rewriter, op->getLoc(), linalg::UnaryFn::log, ValueRange{input},
        ValueRange(emptyLnCntOp));

    auto elementType = getElementTypeOrSelf(input.getType());

    float logBase = getBaseNum(hfusionFun);

    auto logBaseValue = rewriter.create<arith::ConstantOp>(
        op->getLoc(), elementType, rewriter.getFloatAttr(elementType, logBase));

    auto fillOp = rewriter.create<linalg::FillOp>(
        op->getLoc(), TypeRange(emptyOutOp), ValueRange{logBaseValue},
        ValueRange{emptyLnCntOp});
    auto ln2Op = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                        linalg::UnaryFn, linalg::UnaryFnAttr>(
        rewriter, op->getLoc(), linalg::UnaryFn::log,
        ValueRange{fillOp.getResults()[0]}, ValueRange(emptyLnCntOp));
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, op->getLoc(), linalg::BinaryFn::div,
               ValueRange({lnOp->getResults()[0], ln2Op->getResults()[0]}),
               ValueRange(emptyOutOp))
        ->getResults()[0];
  }
};

/// normalize log1p(x) to ln(x + 1)
/// eg.
/// y = hfusion elemwise unary {log1p} (x)
///  is normalized to
///  y = linalg.elemwise_unary {log}(x + 1)
struct NormalizeLog1pOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    auto hfusionFun = op.getFun();
    if (hfusionFun != hfusion::UnaryFn::log1p) {
      return failure();
    }

#ifndef NDEBUG
    auto inType = getElementTypeOrSelf(op.getInputs()[0].getType());
    assert((inType.isF16() || inType.isF32()) &&
           "only support input Type is f16 or f32");
#endif

    auto input = op.getDpsInputs()[0];
    auto emptyOp = utils::createEmptyOp(rewriter, op->getLoc(), input);
    auto elementType = getElementTypeOrSelf(input.getType());
    float logOffset;
    if (hfusionFun == hfusion::UnaryFn::log1p) {
      logOffset = 1;
    } else {
      llvm::report_fatal_error("unsupport log op");
    }
    Value plusValue = rewriter.create<arith::ConstantOp>(
        op->getLoc(), elementType,
        rewriter.getFloatAttr(elementType, logOffset));
    auto addOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, op->getLoc(), linalg::BinaryFn::add,
            ValueRange({input, plusValue}), ValueRange(emptyOp));

    auto emptyResOp = utils::createEmptyOp(rewriter, op->getLoc(), input);
    auto lnOp = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                       linalg::UnaryFnAttr>(
        rewriter, op->getLoc(), linalg::UnaryFn::log,
        ValueRange{addOp->getResults()}, ValueRange(emptyResOp));

    rewriter.replaceOp(op, lnOp);
    return success();
  }
};

///  Normalize mod op to a canonical form that matches Triton dialect:
///    z = x % y
///  is normalized to
///    q = trunc(x / y)                // truncation toward zero
///    z = x - q * y
///  This matches:
///    41 % 20    = 1
///    41 % (-20) = 1
///    (-72) % 8  = 0
///  int/fp16/bf16 types are converted to fp32 for the division to get
///  better numerical behavior.
static constexpr llvm::StringLiteral normalizeModAlreadyHandle =
    "already_handle_mod_zero";
struct NormalizeModOp : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;

  std::optional<Value> handleInfinityModulus(PatternRewriter &rewriter,
                                             Location loc, Value xF32,
                                             Value yF32, Value result) const {
    auto yType = mlir::dyn_cast<ShapedType>(yF32.getType());
    if (!yType) {
      return std::nullopt;
    }
    Type boolType =
        RankedTensorType::get(yType.getShape(), rewriter.getIntegerType(1));
    auto isInf = rewriter.create<hfusion::IsInfOp>(loc, boolType, yF32);
    auto correctResult = utils::createEmptyOp(rewriter, loc, result);
    return rewriter
        .create<hfusion::SelectOp>(loc, TypeRange{correctResult.getType()},
                                   ValueRange{isInf, xF32, result},
                                   ValueRange{correctResult})
        .getResults()[0];
  }
  /// res = x % y
  /// =>
  /// handleZeroModulusRes = (y == 0) ? -1 : res;
  Value handleZeroModulus(PatternRewriter &rewriter, Location loc, Value yF32,
                          Value result, float replaceValue) const {
    auto yType = yF32.getType();
    Value tensorY = yF32;

    // TODO: delete fillop after compare op supporting scalar-scalar operation
    if (!isa<ShapedType>(yType)) {
      auto yTensor = utils::createEmptyOp(rewriter, loc, result);
      tensorY =
          rewriter.create<linalg::FillOp>(loc, yF32, yTensor).getResults()[0];
    }

    auto elemType =
        getElementTypeOrSelf(dyn_cast<TensorType>(result.getType()));

    auto constZero = utils::createConstantOp<float>(rewriter, loc, elemType, 0);
    auto zeroFlag =
        createCmpOp(rewriter, loc, tensorY, constZero, CompareFn::veq)
            ->getResult(0);

    Value negOneValue =
        utils::createConstantOp<float>(rewriter, loc, elemType, replaceValue);

    auto emptyResTensor = utils::createEmptyOp(rewriter, loc, result);
    return rewriter
        .create<hfusion::SelectOp>(loc, TypeRange(emptyResTensor.getType()),
                                   ValueRange{zeroFlag, negOneValue, result},
                                   ValueRange{emptyResTensor})
        .getResult(0);
  }

  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    // Support both signed and unsigned modulo.
    auto fun = op.getFun();
    if (fun != hfusion::BinaryFn::mod && fun != hfusion::BinaryFn::modui) {
      return failure();
    }

    auto resTensor = op.getResultTensors()[0];
    auto resTy = dyn_cast<TensorType>(resTensor.getType());
    if (!resTy) {
      return failure();
    }

    auto loc = op.getLoc();
    auto elemType = getElementTypeOrSelf(resTy);
    // Only support int/index/float.
    if (!elemType.isIntOrIndexOrFloat())
      return failure();

    // Original inputs in their original dtype.
    Value xOrig = op.getInputs()[0];
    Value yOrig = op.getInputs()[1];
    if (elemType.isInteger(64) || elemType.isInteger(32)) {
      if (op->getAttr(normalizeModAlreadyHandle))
        return failure();
      auto clonedMod = rewriter.clone(*op.getOperation());
      Value normalModResult = clonedMod->getResult(0);
      clonedMod->setAttr(normalizeModAlreadyHandle, rewriter.getBoolAttr(true));

      Value modWithZeroHandled =
          handleZeroModulus(rewriter, loc, yOrig, normalModResult, -1);

      op->setAttr(normalizeModAlreadyHandle, rewriter.getBoolAttr(true));
      rewriter.replaceOp(op, modWithZeroHandled);
      return success();
    }

    // step 1: x_f32 = cast(x) => f32
    //         y_f32 = cast(y) => f32
    Value xF32 = xOrig;
    Value yF32 = yOrig;
    hfusion::TypeFn cast_integer_type = (fun == hfusion::BinaryFn::mod)
                                            ? hfusion::TypeFn::cast_signed
                                            : hfusion::TypeFn::cast_unsigned;
    if (!elemType.isF32()) {
      if (elemType.isIntOrIndex()) {
        // For integer → f32 casts, force TRUNC rounding mode to match
        // C-like modulo semantics and the existing tests.
        xF32 = hfusion::castTo(rewriter, xOrig, rewriter.getF32Type(),
                               hfusion::RoundMode::TRUNC, cast_integer_type);
        yF32 = hfusion::castTo(rewriter, yOrig, rewriter.getF32Type(),
                               hfusion::RoundMode::TRUNC, cast_integer_type);
      } else {
        // For non-integer element types (e.g. f16/bf16) just cast to f32.
        xF32 = hfusion::castTo(rewriter, xOrig, rewriter.getF32Type());
        yF32 = hfusion::castTo(rewriter, yOrig, rewriter.getF32Type());
      }
    }

    // step 2: q_f32 = truncate_div(x_f32, y_f32)
    auto emptyDivTensor = utils::createEmptyOpWithTargetElemType(
        rewriter, op->getLoc(), resTensor, rewriter.getF32Type());
    Operation *divOp = nullptr;
    std::optional<Operation **> divF32 = &divOp;
    auto truncDivF32 = hfusion::divWithRoundMode(
        rewriter, loc, rewriter.getF32Type(), xF32, yF32, emptyDivTensor,
        hfusion::RoundMode::TRUNC, divF32);
    assert((divF32 != std::nullopt) && (*divF32.value()) != nullptr &&
           "div operation cannot be null!");

    // step 3: q = q_f32 castTo elemType
    Value q = elemType.isInteger()
                  ? truncDivF32
                  : hfusion::castTo(rewriter, truncDivF32, elemType, false);
    Value y = elemType.isInteger() ? yF32 : yOrig;
    Value x = elemType.isInteger() ? xF32 : xOrig;
    auto calElemType = elemType.isInteger() ? rewriter.getF32Type() : elemType;

    // step 4: mul = y * q   (computed in original dtype)
    auto emptyMulTensor = utils::createEmptyOpWithTargetElemType(
        rewriter, op->getLoc(), resTensor, calElemType);
    auto mul = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
                   rewriter, loc, linalg::BinaryFn::mul, ValueRange{y, q},
                   emptyMulTensor)
                   ->getResults()[0];

    // step 5: res = x - mul (still in original dtype)
    auto emptyResTensor = utils::createEmptyOpWithTargetElemType(
        rewriter, op->getLoc(), resTensor, calElemType);
    auto res = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
                   rewriter, loc, linalg::BinaryFn::sub, ValueRange{x, mul},
                   emptyResTensor)
                   ->getResults()[0];

    if (elemType.isInteger()) {
      float replaceValue = fun == hfusion::BinaryFn::mod ? -1 : 255;
      auto resWithZeroModulus =
          handleZeroModulus(rewriter, loc, yF32, res, replaceValue);
      Value tmpModRes = resWithZeroModulus;
      if (elemType.isInteger(8)) {
        tmpModRes = hfusion::castTo(rewriter, resWithZeroModulus,
                                    rewriter.getF16Type(), false);
      }
      auto resOrig = hfusion::castTo(rewriter, tmpModRes, elemType, false,
                                     cast_integer_type);
      rewriter.replaceOp(op, resOrig);
      return success();
    }

    // For other types, res is already in elemType, without Torch-specific logic
    // (no rem + y, no z = -1 if y == 0).
    rewriter.replaceOp(op, res);
    return success();
  }
};

///  TODO: hfusion::binaryfn::floormod unsupport right now
///  normalize mod op to rec op
///   z = x % y
///  is normalized to
///   z = x - x // y * y
struct NormalizeFloorModOp
    : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    auto fun = op.getFun();
    if (fun != hfusion::BinaryFn::mod && fun != hfusion::BinaryFn::modui) {
      return failure();
    }

    Type elemType = getElementTypeOrSelf(op.getInputs()[0].getType());
    if (!elemType.isIntOrIndexOrFloat()) {
      return failure();
    }
    if (elemType.isInteger(8)) {
      // i8 mod must be converted to f16 mod before
      return failure();
    }

    /// step 1: div = x / y
    auto emptyDivTensor =
        utils::createEmptyOp(rewriter, op->getLoc(), op.getInputs()[0]);
    auto divOP =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, op->getLoc(), linalg::BinaryFn::div,
            ValueRange(op.getInputs()), ValueRange(emptyDivTensor));

    Operation *tempOp = divOP;

    /// step 2: floor = floor(res)
    if (isa<FloatType>(elemType)) {
      // insert extra floor for float mod
      auto emptyFloorTensor =
          utils::createEmptyOp(rewriter, op->getLoc(), op.getInputs()[0]);
      auto floorOp =
          hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                 linalg::UnaryFnAttr>(
              rewriter, op->getLoc(), linalg::UnaryFn::floor,
              ValueRange{divOP->getResults()[0]}, ValueRange(emptyFloorTensor));
      tempOp = floorOp;
    }

    /// step 3:
    /// for int mod: mul = div * y
    /// for float mod: mul = floor * y
    auto emptyMulTensor =
        utils::createEmptyOp(rewriter, op->getLoc(), op.getInputs()[0]);
    auto mulOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, op->getLoc(), linalg::BinaryFn::mul,
            ValueRange({tempOp->getResults()[0], op.getInputs()[1]}),
            ValueRange(emptyMulTensor));
    /// step 4: mod = x - mul
    auto emptySubTensor =
        utils::createEmptyOp(rewriter, op->getLoc(), op.getInputs()[0]);
    auto subOP =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, op->getLoc(), linalg::BinaryFn::sub,
            ValueRange({op.getInputs()[0], mulOp->getResults()[0]}),
            ValueRange(emptySubTensor));

    rewriter.replaceOp(op, subOP);
    return success();
  }
};

struct NormalizeCeilandFloorOp
    : public OpRewritePattern<linalg::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<linalg::ElemwiseUnaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    if (op.getFun() != linalg::UnaryFn::ceil &&
        op.getFun() != linalg::UnaryFn::floor) {
      return failure();
    }

    auto inType = getElementTypeOrSelf(op.getInputs()[0].getType());
    auto outType = getElementTypeOrSelf(op.getOutputs()[0].getType());

    assert(!inType.isInteger() && "Cast in floor/ceil mode doesn't support "
                                  "integer type input");
    OpBuilder builder(op);
    Value src = op.getInputs()[0];
    hfusion::RoundMode roundMode = op.getFun() == linalg::UnaryFn::ceil
                                       ? hfusion::RoundMode::CEIL
                                       : hfusion::RoundMode::FLOOR;
    if ((inType.isF16() || inType.isBF16()) && inType == outType) {
      // 910B only support fp32 ceil and floor, so change to fp16->fp32,
      // fp32 ceil/floor and fp32->fp16
      // TODO: add platform info to isHWSupportCeilFLoor(Type)

      // Step1: cast to fp32 to do ceil or floor
      auto intermediate = hfusion::castTo(builder, src, rewriter.getF32Type(),
                                          hfusion::RoundMode::RINT);
      // Step2: enable fp32 cast ability with ceil or floor mode
      // Otherwise, cast fp32 to B16 type in ceil or floor mode just changes
      // precision loss part.
      src = hfusion::castTo(builder, intermediate, rewriter.getF32Type(),
                            roundMode);
    }
    auto castOp =
        hfusion::castTo(builder, src, outType, roundMode, op.getOutputs()[0]);
    rewriter.replaceOp(op, castOp);
    return success();
  }
};

/// normalize nearbyint(x) to cast with RINT round mode.
///
/// nearbyint returns the nearest integral value in floating-point format. The
/// IR does not model floating-point exception flags, so this uses HFusion RINT
/// semantics: round to nearest, ties to even.
struct NormalizeNearbyintOp
    : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();
    if (op.getFun() != hfusion::UnaryFn::nearbyint)
      return failure();

    Value originalSrc = op.getInputs()[0];
    Value src = originalSrc;
    Value dst = op.getOutputs()[0];
    Type inType = getElementTypeOrSelf(src.getType());
    Type outType = getElementTypeOrSelf(dst.getType());
    if (!(inType.isF16() || inType.isBF16() || inType.isF32()) ||
        !(outType.isF16() || outType.isBF16() || outType.isF32()))
      llvm::report_fatal_error(
          "nearbyint normalize only supports f16, bf16 or f32");

    OpBuilder builder(op);
    if ((inType.isF16() || inType.isBF16()) && inType == outType) {
      src = hfusion::castTo(builder, src, rewriter.getF32Type(),
                            hfusion::RoundMode::RINT);
      src = hfusion::castTo(builder, src, rewriter.getF32Type(),
                            hfusion::RoundMode::RINT);
    }

    Value result =
        hfusion::castTo(builder, src, outType, hfusion::RoundMode::RINT, dst);
    Value signSrc = originalSrc;
    if (inType != outType)
      signSrc = hfusion::castTo(builder, originalSrc, outType,
                                hfusion::RoundMode::ROUND);
    result = buildCopysign(builder, op.getLoc(), result, signSrc);
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// normalize 2^x to exp{ln(2)*x}
/// eg.
/// y = hfusion elemwise unary {exp2} (x)
/// is normalized to
///  y = linalg.elemwise_unary{vexp}(ln2 * x)
struct NormalizeExp2Op : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    if (op.getFun() != hfusion::UnaryFn::exp2) {
      return failure();
    }

    Value src = op.getInputs()[0];
    auto inType = getElementTypeOrSelf(src.getType());
    assert((inType.isF16() || inType.isF32()) &&
           "only support input Type is f16 or f32");

    if (inType.isF16()) {
      // TODO: remove cast after enable automatical high precision computing
      src = hfusion::castTo(rewriter, src, rewriter.getF32Type(),
                            hfusion::RoundMode::ROUND);
    }

    auto elementType = getElementTypeOrSelf(src.getType());
    Value constLnTwo = rewriter.create<arith::ConstantOp>(
        op->getLoc(), elementType,
        rewriter.getFloatAttr(elementType, std::log(2)));

    auto emptyLnCntOp = utils::createEmptyOp(rewriter, op->getLoc(), src);
    auto *mulOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, op->getLoc(), linalg::BinaryFn::mul,
            ValueRange({src, constLnTwo}), ValueRange(emptyLnCntOp));

    auto emptyResOp = utils::createEmptyOp(rewriter, op->getLoc(), src);
    auto *expOp = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                         linalg::UnaryFn, linalg::UnaryFnAttr>(
        rewriter, op->getLoc(), linalg::UnaryFn::exp,
        ValueRange{mulOp->getResults()[0]}, ValueRange(emptyResOp));

    Value res = expOp->getResult(0);
    if (inType.isF16()) {
      // TODO: remove cast after enable automatical high precision computing
      res = hfusion::castTo(rewriter, res, rewriter.getF16Type(),
                            hfusion::RoundMode::ROUND);
    }

    rewriter.replaceOp(op, res);
    return success();
  }
};

struct NormalizeArgMinMaxOp
    : public OpRewritePattern<hfusion::ReduceWithIndexOp> {
  using OpRewritePattern<hfusion::ReduceWithIndexOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ReduceWithIndexOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    Value src = op.getInputs()[0];

    // In this pattern we do not remove/replace reduce operation
    // so infinity application happens. To avoid infinity pattern
    // match I've added this attribute to check that reduce op
    // is already visited
    // (such way was already introduced in HIVMDecompose)
    if (op->hasAttr(kAlreadyInitalizeInit)) {
      return failure();
    }

    Type elemType = getElementTypeOrSelf(src);
    if (elemType.isInteger()) {
      return failure();
    }

    rewriter.setInsertionPointAfter(op);
    Location loc = op.getLoc();
    auto kind = op.getReduceKind();
    auto leftTie = op.getTieBreakLeftAttr();
    auto dims = op.getDimensions();
    bool isMin = kind.getReduceWithIndexKind() == ReduceWithIndexKind::MIN;

    auto infSign = isMin ? -1 : 1;
    double signedInf = infSign * std::numeric_limits<double>::infinity();

    auto infValue =
        utils::createConstantOp<double>(rewriter, loc, elemType, signedInf);
    auto zeroValue =
        utils::createConstantOp<double>(rewriter, loc, elemType, 0.);

    auto srcMask = utils::createEmptyOpWithTargetElemType(rewriter, loc, src,
                                                          rewriter.getI1Type());
    auto srcNanMask =
        rewriter.create<hfusion::IsNanOp>(loc, srcMask.getType(), src)
            .getResult();

    auto srcNanMasked = utils::createEmptyOp(rewriter, loc, src);
    srcNanMasked = rewriter
                       .create<hfusion::SelectOp>(
                           loc, TypeRange(srcNanMasked),
                           ValueRange({srcNanMask, infValue, zeroValue}),
                           ValueRange(srcNanMasked))
                       .getResults()[0];

    SmallVector<Value> inputVals = {srcNanMasked};
    // If size > 1 => We have custom indexes tensor
    if (op.getInputs().size() > 1) {
      inputVals.push_back(op.getInputs()[1]);
    }
    auto srcNanVals = utils::createEmptyOp(rewriter, loc, op.getResults()[0]);
    auto srcNanIdxs = utils::createEmptyOp(rewriter, loc, op.getResults()[1]);
    auto srcNanReduceOp = rewriter.create<hfusion::ReduceWithIndexOp>(
        loc, TypeRange{srcNanVals.getType(), srcNanIdxs.getType()},
        /*input*/ inputVals,
        /*outputValue&Index*/
        ValueRange{srcNanVals, srcNanIdxs}, kind, leftTie, dims);
    copyIndexOperandIsPositionMarker(op, srcNanReduceOp);
    srcNanVals = srcNanReduceOp.getResults()[0];
    srcNanIdxs = srcNanReduceOp.getResults()[1];

    auto valsMask = utils::createEmptyOpWithTargetElemType(
        rewriter, loc, srcNanVals, rewriter.getI1Type());
    auto valsInfMask =
        rewriter.create<hfusion::IsInfOp>(loc, valsMask.getType(), srcNanVals)
            .getResult();

    auto newOutput = utils::createEmptyOp(rewriter, loc, srcNanIdxs);
    auto finalSelectOp = rewriter.create<hfusion::SelectOp>(
        loc, TypeRange(newOutput),
        ValueRange({valsInfMask, srcNanIdxs, op.getResults()[1]}),
        ValueRange(newOutput));

    rewriter.replaceAllUsesExcept(op.getResults()[1],
                                  finalSelectOp.getResults()[0], finalSelectOp);
    rewriter.modifyOpInPlace(op, [&]() {
      op->setAttr(kAlreadyInitalizeInit, UnitAttr::get(op->getContext()));
    });
    rewriter.modifyOpInPlace(srcNanReduceOp, [&]() {
      srcNanReduceOp->setAttr(kAlreadyInitalizeInit,
                              UnitAttr::get(op->getContext()));
    });

    return success();
  }
};

/// normalize atan2(y, x) by quadrant restoration
/// formula:
///   atan2(y, x) = angle between point (x, y) and positive x-axis
/// range:
///   atan2(y, x) in (-pi, pi]
/// implementation:
///   1. Reduce to first quadrant by t = min(|x|, |y|) / max(|x|, |y|)
///   2. Approximate atan(t) by Horner polynomial
///   3. Recover first-quadrant angle:
///      a1 = swap(|y| > |x|) ? (pi/2 - a) : a
///   4. Restore quadrant by signs of x and y
///   5. Special case: atan2(0, 0) = 0
class NormalizeAtan2Base : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;

protected:
  Value f32Const(PatternRewriter &rewriter, Location loc, float v) const {
    auto f32 = rewriter.getF32Type();
    return rewriter.create<arith::ConstantOp>(loc, f32,
                                              rewriter.getFloatAttr(f32, v));
  }

  Value tensorConstLike(PatternRewriter &rewriter, Location loc,
                        Value reference, float v) const {
    auto elemType = getElementTypeOrSelf(reference.getType());
    Value scalar = rewriter.create<arith::ConstantOp>(
        loc, elemType, rewriter.getFloatAttr(elemType, v));
    auto empty = utils::createEmptyOp(rewriter, loc, reference);
    return rewriter
        .create<linalg::FillOp>(loc, ValueRange{scalar}, ValueRange{empty})
        ->getResult(0);
  }

  Value createUnary(PatternRewriter &rewriter, Location loc, linalg::UnaryFn fn,
                    Value input) const {
    auto empty = utils::createEmptyOp(rewriter, loc, input);
    return hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                  linalg::UnaryFnAttr>(
               rewriter, loc, fn, ValueRange{input}, ValueRange{empty})
        ->getResult(0);
  }

  Value createBinary(PatternRewriter &rewriter, Location loc,
                     linalg::BinaryFn fn, Value lhs, Value rhs,
                     Value outLike) const {
    auto empty = utils::createEmptyOp(rewriter, loc, outLike);
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, fn, ValueRange{lhs, rhs}, ValueRange{empty})
        ->getResult(0);
  }

  Value createCmp(PatternRewriter &rewriter, Location loc, Value lhs, Value rhs,
                  CompareFn fn) const {
    return createCmpOp(rewriter, loc, lhs, rhs, fn)->getResult(0);
  }

  Value createSelect(PatternRewriter &rewriter, Location loc, Value cond,
                     Value t, Value f) const {
    auto empty = utils::createEmptyOp(rewriter, loc, t);
    return rewriter
        .create<hfusion::SelectOp>(loc, TypeRange{empty.getType()},
                                   ValueRange{cond, t, f}, ValueRange{empty})
        ->getResult(0);
  }

  Value createVand(PatternRewriter &rewriter, Location loc, Value lhs,
                   Value rhs) const {
    return createVandOp(rewriter, loc, lhs, rhs)->getResult(0);
  }

  Value mulAdd(PatternRewriter &rewriter, Location loc, Value a, Value b,
               Value c, Value outLike) const {
    Value mul =
        createBinary(rewriter, loc, linalg::BinaryFn::mul, a, b, outLike);
    return createBinary(rewriter, loc, linalg::BinaryFn::add, mul, c, outLike);
  }
};

struct NormalizeAtan2Op : public NormalizeAtan2Base {
public:
  using NormalizeAtan2Base::NormalizeAtan2Base;

  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() ||
        op.getFun() != hfusion::BinaryFn::atan2) {
      return failure();
    }

    Location loc = op.getLoc();
    Value y = op.getInputs()[0];
    Value x = op.getInputs()[1];

    auto inType = getElementTypeOrSelf(y.getType());
    auto xType = getElementTypeOrSelf(x.getType());
    if ((!inType.isF16() && !inType.isF32()) || inType != xType) {
      return failure();
    }

    bool isF16 = inType.isF16();
    if (isF16) {
      y = hfusion::castTo(rewriter, y, rewriter.getF32Type(),
                          hfusion::RoundMode::ROUND);
      x = hfusion::castTo(rewriter, x, rewriter.getF32Type(),
                          hfusion::RoundMode::ROUND);
    }

    Value ax, ay, swapMask, maxv, minv, safeMaxv;
    std::tie(ax, ay, swapMask, maxv, minv, safeMaxv) =
        preprocess(rewriter, loc, x, y);

    Value a = calculateFirstQuadrantAtan(rewriter, loc, y, minv, safeMaxv);
    Value a1 = recoverFirstQuadrant(rewriter, loc, y, a, swapMask);
    Value theta = restoreQuadrant(rewriter, loc, x, y, a1);
    Value result = handleOrigin(rewriter, loc, x, y, theta);

    if (isF16) {
      result = hfusion::castTo(rewriter, result, rewriter.getF16Type(),
                               hfusion::RoundMode::ROUND);
    }

    rewriter.replaceOp(op, result);
    return success();
  }

private:
  // Preprocess:
  //   ax = |x|, ay = |y|
  //   swapMask = ay > ax
  //   maxv = swapMask ? ay : ax
  //   minv = swapMask ? ax : ay
  //   safeMaxv = maxv == 0 ? 1 : maxv
  std::tuple<Value, Value, Value, Value, Value, Value>
  preprocess(PatternRewriter &rewriter, Location loc, Value x, Value y) const {
    Value ax = createUnary(rewriter, loc, linalg::UnaryFn::abs, x);
    Value ay = createUnary(rewriter, loc, linalg::UnaryFn::abs, y);

    Value swapMask = createCmp(rewriter, loc, ay, ax, CompareFn::vgt);
    Value maxv = createSelect(rewriter, loc, swapMask, ay, ax);
    Value minv = createSelect(rewriter, loc, swapMask, ax, ay);

    Value zeroLike = tensorConstLike(rewriter, loc, maxv, 0.0f);
    Value oneLike = tensorConstLike(rewriter, loc, maxv, 1.0f);

    Value maxIsZero = createCmp(rewriter, loc, maxv, zeroLike, CompareFn::veq);
    Value safeMaxv = createSelect(rewriter, loc, maxIsZero, oneLike, maxv);

    return std::make_tuple(ax, ay, swapMask, maxv, minv, safeMaxv);
  }

  // First-quadrant atan approximation:
  //   t = minv / safeMaxv
  //   t2 = t * t
  //   poly = c0 + t2*(c1 + t2*(c2 + t2*(c3 + t2*(c4 + t2*c5))))
  //   a = t * poly
  Value calculateFirstQuadrantAtan(PatternRewriter &rewriter, Location loc,
                                   Value outLike, Value minv,
                                   Value safeMaxv) const {
    Value t = createBinary(rewriter, loc, linalg::BinaryFn::div, minv, safeMaxv,
                           outLike);
    Value t2 =
        createBinary(rewriter, loc, linalg::BinaryFn::mul, t, t, outLike);

    Value c0 = f32Const(rewriter, loc, 0.99998005f);
    Value c1 = f32Const(rewriter, loc, -0.33269410f);
    Value c2 = f32Const(rewriter, loc, 0.19401768f);
    Value c3 = f32Const(rewriter, loc, -0.12123907f);
    Value c4 = f32Const(rewriter, loc, 0.05292646f);
    Value c5 = f32Const(rewriter, loc, -0.01171914f);

    Value poly = c5;
    poly = mulAdd(rewriter, loc, poly, t2, c4, outLike);
    poly = mulAdd(rewriter, loc, poly, t2, c3, outLike);
    poly = mulAdd(rewriter, loc, poly, t2, c2, outLike);
    poly = mulAdd(rewriter, loc, poly, t2, c1, outLike);
    poly = mulAdd(rewriter, loc, poly, t2, c0, outLike);

    return createBinary(rewriter, loc, linalg::BinaryFn::mul, t, poly, outLike);
  }

  // Recover first-quadrant angle:
  //   a1 = swapMask ? (pi/2 - a) : a
  Value recoverFirstQuadrant(PatternRewriter &rewriter, Location loc,
                             Value outLike, Value a, Value swapMask) const {
    Value halfPiLike = tensorConstLike(rewriter, loc, outLike, 1.57079632679f);
    Value halfPiMinusA = createBinary(rewriter, loc, linalg::BinaryFn::sub,
                                      halfPiLike, a, outLike);
    return createSelect(rewriter, loc, swapMask, halfPiMinusA, a);
  }

  // Restore quadrant:
  //   if x < 0 and y >= 0: theta = pi - a1
  //   if x < 0 and y < 0 : theta = a1 - pi
  //   if x >= 0 and y < 0: theta = -a1
  //   else               : theta = a1
  Value restoreQuadrant(PatternRewriter &rewriter, Location loc, Value x,
                        Value y, Value a1) const {
    Value zeroX = tensorConstLike(rewriter, loc, x, 0.0f);
    Value zeroA = tensorConstLike(rewriter, loc, a1, 0.0f);
    Value piLike = tensorConstLike(rewriter, loc, a1, 3.14159265359f);
    Value negOne = f32Const(rewriter, loc, -1.0f);

    Value xNeg = createCmp(rewriter, loc, x, zeroX, CompareFn::vlt);
    Value yNeg = createCmp(rewriter, loc, y, zeroX, CompareFn::vlt);
    Value yGeZero = createCmp(rewriter, loc, y, zeroX, CompareFn::vge);

    Value q2Mask = createVand(rewriter, loc, xNeg, yGeZero);
    Value q3Mask = createVand(rewriter, loc, xNeg, yNeg);

    Value negA1 =
        createBinary(rewriter, loc, linalg::BinaryFn::mul, a1, negOne, a1);
    Value piMinusA =
        createBinary(rewriter, loc, linalg::BinaryFn::sub, piLike, a1, a1);
    Value aMinusPi =
        createBinary(rewriter, loc, linalg::BinaryFn::sub, a1, piLike, a1);

    Value theta = createSelect(rewriter, loc, yNeg, negA1, a1);
    theta = createSelect(rewriter, loc, q2Mask, piMinusA, theta);
    theta = createSelect(rewriter, loc, q3Mask, aMinusPi, theta);

    Value isNan = createCmp(rewriter, loc, a1, a1, CompareFn::vne);
    return createSelect(rewriter, loc, isNan, zeroA, theta);
  }

  // Special case:
  //   atan2(0, 0) = 0
  Value handleOrigin(PatternRewriter &rewriter, Location loc, Value x, Value y,
                     Value theta) const {
    Value zeroX = tensorConstLike(rewriter, loc, x, 0.0f);
    Value zeroTheta = tensorConstLike(rewriter, loc, theta, 0.0f);

    Value xZero = createCmp(rewriter, loc, x, zeroX, CompareFn::veq);
    Value yZero = createCmp(rewriter, loc, y, zeroX, CompareFn::veq);
    Value originMask = createVand(rewriter, loc, xZero, yZero);

    return createSelect(rewriter, loc, originMask, zeroTheta, theta);
  }
};

/// normalize copysign(x, y) implementation.
///
/// Preserve the magnitude bits from x and the sign bit from y:
///   bitcast((bitcast(x) & magnitude_mask) | (bitcast(y) & sign_mask))
struct NormalizeCopysignOp
    : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();
    if (op.getFun() != hfusion::BinaryFn::copysign)
      return failure();

    Value magnitude = op.getInputs()[0];
    Value sign = op.getInputs()[1];
    auto magnitudeTensorType = dyn_cast<RankedTensorType>(magnitude.getType());
    if (!magnitudeTensorType || !isa<RankedTensorType>(sign.getType()))
      return failure();
    auto elementType = getElementTypeOrSelf(magnitude.getType());
    Type intType;
    uint64_t magnitudeMaskVal;
    uint64_t signMaskVal;
    if (elementType.isF32()) {
      intType = rewriter.getI32Type();
      magnitudeMaskVal = 0x7FFFFFFFU;
      signMaskVal = 0x80000000U;
    } else if (elementType.isF16() || elementType.isBF16()) {
      intType = rewriter.getI16Type();
      magnitudeMaskVal = 0x7FFFU;
      signMaskVal = 0x8000U;
    } else {
      llvm::report_fatal_error("only support input Type is f16, bf16 or f32");
    }

    Location loc = op->getLoc();
    auto intTensorType = magnitudeTensorType.clone(intType);
    Value magnitudeBits = buildBitcast(rewriter, loc, magnitude, intTensorType);
    Value signBits = buildBitcast(rewriter, loc, sign, intTensorType);
    Value magnitudeMask = rewriter.create<arith::ConstantOp>(
        loc, intType, rewriter.getIntegerAttr(intType, magnitudeMaskVal));
    Value signMask = rewriter.create<arith::ConstantOp>(
        loc, intType, rewriter.getIntegerAttr(intType, signMaskVal));

    Value maskedMagnitude = buildBinary(rewriter, loc, hfusion::BinaryFn::vand,
                                        magnitudeBits, magnitudeMask);
    Value maskedSign =
        buildBinary(rewriter, loc, hfusion::BinaryFn::vand, signBits, signMask);
    Value resultBits = buildBinary(rewriter, loc, hfusion::BinaryFn::vor,
                                   maskedMagnitude, maskedSign);
    Value result = buildBitcast(rewriter, loc, resultBits, magnitude.getType());

    rewriter.replaceOp(op, result);
    return success();
  }

private:
  Value buildBitcast(PatternRewriter &rewriter, Location loc, Value input,
                     Type resultType) const {
    auto resultTensorType = cast<RankedTensorType>(resultType);
    Value empty = rewriter.create<tensor::EmptyOp>(
        loc, resultTensorType.getShape(), resultTensorType.getElementType());
    return rewriter
        .create<hfusion::BitcastOp>(loc, TypeRange{resultType},
                                    ValueRange{input}, ValueRange{empty})
        ->getResult(0);
  }

  Value buildBinary(PatternRewriter &rewriter, Location loc,
                    hfusion::BinaryFn fn, Value lhs, Value rhs) const {
    auto empty = utils::createEmptyOp(rewriter, loc, lhs);
    return rewriter
        .create<hfusion::ElemwiseBinaryOp>(
            loc, TypeRange{empty.getType()}, ValueRange{lhs, rhs},
            ValueRange{empty},
            ArrayRef<NamedAttribute>{rewriter.getNamedAttr(
                "fun", hfusion::BinaryFnAttr::get(rewriter.getContext(), fn))})
        ->getResult(0);
  }
};

/// normalize expm1(x) to exp(x) - 1
/// eg.
/// y = hfusion elemwise unary {expm1} (x)
/// is normalized to
///  y = linalg.elemwise_unary{exp}(x) -1
static Value createScalarConst(PatternRewriter &rewriter, Location loc,
                               Type elemType, float value) {
  return rewriter
      .create<arith::ConstantOp>(loc, elemType,
                                 rewriter.getFloatAttr(elemType, value))
      ->getResult(0);
}

static Value createTensorConst(PatternRewriter &rewriter, Location loc,
                               Value reference, float value) {
  auto elementType = getElementTypeOrSelf(reference.getType());
  auto constOp = rewriter.create<arith::ConstantOp>(
      loc, elementType, rewriter.getFloatAttr(elementType, value));
  auto empty = utils::createEmptyOp(rewriter, loc, reference);
  return rewriter
      .create<linalg::FillOp>(loc, ValueRange{constOp->getResult(0)},
                              ValueRange{empty})
      ->getResult(0);
}

static Value createCmpMask(PatternRewriter &rewriter, Location loc, Value src,
                           float threshold, arith::CmpFPredicate predicate) {
  Value thresholdTensor = createTensorConst(rewriter, loc, src, threshold);
  return rewriter.create<arith::CmpFOp>(loc, predicate, src, thresholdTensor)
      ->getResult(0);
}

/// normalize sinh(x) implementation
///
/// Formula:
///   sinh(x) = (exp(x) - exp(-x)) / 2
///
/// For better numerical stability, use range-based handling:
///   if x > 5:
///     result = 0.5 * exp(x)
///   else if x < -5:
///     result = -0.5 * exp(-x)
///   else if -0.1 < x < 0.1:
///     result = x
///   else:
///     result = (exp(x) - exp(-x)) * 0.5
struct NormalizeSinhOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();
    if (op.getFun() != hfusion::UnaryFn::sinh)
      return failure();

    Value src = op.getInputs()[0];
    auto inType = getElementTypeOrSelf(src.getType());
    assert((inType.isF16() || inType.isF32()) &&
           "only support input Type is f16 or f32");

    if (inType.isF16()) {
      src = hfusion::castTo(rewriter, src, rewriter.getF32Type(),
                            hfusion::RoundMode::ROUND);
    }

    Value res = buildSinh(rewriter, op->getLoc(), src);

    if (inType.isF16()) {
      res = hfusion::castTo(rewriter, res, rewriter.getF16Type(),
                            hfusion::RoundMode::ROUND);
    }

    rewriter.replaceOp(op, res);
    return success();
  }

private:
  Value buildSinh(PatternRewriter &rewriter, Location loc, Value src) const {
    auto elementType = getElementTypeOrSelf(src.getType());

    Value negOne = createScalarConst(rewriter, loc, elementType, -1.0f);
    Value half = createScalarConst(rewriter, loc, elementType, 0.5f);
    Value negHalf = createScalarConst(rewriter, loc, elementType, -0.5f);

    auto exp0Empty = utils::createEmptyOp(rewriter, loc, src);
    Value exp0 = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                        linalg::UnaryFn, linalg::UnaryFnAttr>(
                     rewriter, loc, linalg::UnaryFn::exp, ValueRange{src},
                     ValueRange{exp0Empty})
                     ->getResult(0);

    auto negXEmpty = utils::createEmptyOp(rewriter, loc, src);
    Value negX =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{src, negOne},
            ValueRange{negXEmpty})
            ->getResult(0);

    auto exp1Empty = utils::createEmptyOp(rewriter, loc, src);
    Value exp1 = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                        linalg::UnaryFn, linalg::UnaryFnAttr>(
                     rewriter, loc, linalg::UnaryFn::exp, ValueRange{negX},
                     ValueRange{exp1Empty})
                     ->getResult(0);

    auto subEmpty = utils::createEmptyOp(rewriter, loc, src);
    Value sub = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                        linalg::BinaryFn, linalg::BinaryFnAttr>(
                    rewriter, loc, linalg::BinaryFn::sub,
                    ValueRange{exp0, exp1}, ValueRange{subEmpty})
                    ->getResult(0);

    auto midResEmpty = utils::createEmptyOp(rewriter, loc, src);
    Value midRes =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{sub, half},
            ValueRange{midResEmpty})
            ->getResult(0);

    auto largePosEmpty = utils::createEmptyOp(rewriter, loc, src);
    Value largePos =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{exp0, half},
            ValueRange{largePosEmpty})
            ->getResult(0);

    auto largeNegEmpty = utils::createEmptyOp(rewriter, loc, src);
    Value largeNeg =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{exp1, negHalf},
            ValueRange{largeNegEmpty})
            ->getResult(0);

    Value gtMask =
        createCmpMask(rewriter, loc, src, 5.0f, arith::CmpFPredicate::OGT);
    Value ltMask =
        createCmpMask(rewriter, loc, src, -5.0f, arith::CmpFPredicate::OLT);
    Value smallNegMask =
        createCmpMask(rewriter, loc, src, -0.1f, arith::CmpFPredicate::OGT);
    Value smallPosMask =
        createCmpMask(rewriter, loc, src, 0.1f, arith::CmpFPredicate::OLT);

    Value smallMask =
        rewriter.create<arith::AndIOp>(loc, smallNegMask, smallPosMask);

    Value base = rewriter.create<arith::SelectOp>(loc, smallMask, src, midRes);
    Value tmp = rewriter.create<arith::SelectOp>(loc, gtMask, largePos, base);
    return rewriter.create<arith::SelectOp>(loc, ltMask, largeNeg, tmp);
  }
};

/// normalize cosh(x) implementation
///
/// Formula:
///   cosh(x) = (exp(x) + exp(-x)) / 2
struct NormalizeCoshOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();
    if (op.getFun() != hfusion::UnaryFn::cosh)
      return failure();

    Value src = op.getInputs()[0];
    auto inType = getElementTypeOrSelf(src.getType());
    if (!inType.isF16() && !inType.isF32())
      llvm::report_fatal_error("only support input Type is f16 or f32");

    if (inType.isF16()) {
      src = hfusion::castTo(rewriter, src, rewriter.getF32Type(),
                            hfusion::RoundMode::ROUND);
    }

    Value res = buildCosh(rewriter, op->getLoc(), src);

    if (inType.isF16()) {
      res = hfusion::castTo(rewriter, res, rewriter.getF16Type(),
                            hfusion::RoundMode::ROUND);
    }

    rewriter.replaceOp(op, res);
    return success();
  }

private:
  Value buildCosh(PatternRewriter &rewriter, Location loc, Value src) const {
    auto elementType = getElementTypeOrSelf(src.getType());

    Value negOne = createScalarConst(rewriter, loc, elementType, -1.0f);
    Value half = createScalarConst(rewriter, loc, elementType, 0.5f);

    auto exp0Empty = utils::createEmptyOp(rewriter, loc, src);
    Value exp0 = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                        linalg::UnaryFn, linalg::UnaryFnAttr>(
                     rewriter, loc, linalg::UnaryFn::exp, ValueRange{src},
                     ValueRange{exp0Empty})
                     ->getResult(0);

    auto negXEmpty = utils::createEmptyOp(rewriter, loc, src);
    Value negX =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{src, negOne},
            ValueRange{negXEmpty})
            ->getResult(0);

    auto exp1Empty = utils::createEmptyOp(rewriter, loc, src);
    Value exp1 = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                        linalg::UnaryFn, linalg::UnaryFnAttr>(
                     rewriter, loc, linalg::UnaryFn::exp, ValueRange{negX},
                     ValueRange{exp1Empty})
                     ->getResult(0);

    auto addEmpty = utils::createEmptyOp(rewriter, loc, src);
    Value add = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                        linalg::BinaryFn, linalg::BinaryFnAttr>(
                    rewriter, loc, linalg::BinaryFn::add,
                    ValueRange{exp0, exp1}, ValueRange{addEmpty})
                    ->getResult(0);

    auto resEmpty = utils::createEmptyOp(rewriter, loc, src);
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, linalg::BinaryFn::mul, ValueRange{add, half},
               ValueRange{resEmpty})
        ->getResult(0);
  }
};

/// normalize expm1(x) to exp(x) - 1
/// eg.
/// y = hfusion elemwise unary {expm1} (x)
/// is normalized to
///  y = linalg.elemwise_unary{exp}(x) -1
struct NormalizeExpM1Op : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    auto hfusionFun = op.getFun();
    if (hfusionFun != hfusion::UnaryFn::expm1) {
      return failure();
    }

    Value src = op.getInputs()[0];
    auto inType = getElementTypeOrSelf(src.getType());
    assert((inType.isF16() || inType.isF32()) &&
           "only support input Type is f16 or f32");

    if (inType.isF16()) {
      // TODO: remove cast after enable automatical high precision computing
      src = hfusion::castTo(rewriter, src, rewriter.getF32Type(),
                            hfusion::RoundMode::ROUND);
    }

    auto elementType = getElementTypeOrSelf(src.getType());
    float downOffset;
    if (hfusionFun == hfusion::UnaryFn::expm1) {
      downOffset = 1;
    } else {
      llvm::report_fatal_error("unsupport exp op");
    }
    Value subValue = rewriter.create<arith::ConstantOp>(
        op->getLoc(), elementType,
        rewriter.getFloatAttr(elementType, downOffset));

    auto emptyExpOp = utils::createEmptyOp(rewriter, op->getLoc(), src);
    auto *expOp = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                         linalg::UnaryFn, linalg::UnaryFnAttr>(
        rewriter, op->getLoc(), linalg::UnaryFn::exp, ValueRange{src},
        ValueRange(emptyExpOp));

    auto emptyResOp = utils::createEmptyOp(rewriter, op->getLoc(), src);
    auto *subOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, op->getLoc(), linalg::BinaryFn::sub,
            ValueRange({expOp->getResults()[0], subValue}),
            ValueRange(emptyResOp));
    Value res = subOp->getResult(0);
    if (inType.isF16()) {
      // TODO: remove cast after enable automatical high precision computing
      res = hfusion::castTo(rewriter, res, rewriter.getF16Type(),
                            hfusion::RoundMode::ROUND);
    }
    rewriter.replaceOp(op, res);
    return success();
  }
};

// get polyexpr in the format [(input + p1) * squareSrc + p2] * squareSrc + ...,
// enableLastMulTerm = false means [(input + p1) * squareSrc + p2] + ... remove
// the last multiplication by squareSrc.
static Value genPolyExpr(PatternRewriter &rewriter, Location loc,
                         const Value squareSrc, Value input,
                         const llvm::SmallVector<double> &numerCoeff,
                         bool enableLastMulTerm = true) {
  auto inType = getElementTypeOrSelf(squareSrc.getType());

  Value resInit = utils::createEmptyOp(rewriter, loc, input);
  Value res = input;
  auto numberCoeffSize = numerCoeff.size();
  for (size_t i = 0; i < numberCoeffSize; i++) {
    arith::ConstantOp constOp = rewriter.create<arith::ConstantOp>(
        loc, inType, rewriter.getFloatAttr(inType, numerCoeff[i]));
    auto *addOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add,
            ValueRange{res, constOp->getResults()[0]}, ValueRange(resInit));
    if (enableLastMulTerm || i != (numberCoeffSize - 1)) {
      auto *mulOp =
          hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                  linalg::BinaryFnAttr>(
              rewriter, loc, linalg::BinaryFn::mul,
              ValueRange{addOp->getResults()[0], squareSrc},
              ValueRange(resInit));
      res = mulOp->getResults()[0];
    } else {
      res = addOp->getResults()[0];
    }
  }
  return res;
}

/// step 1. clip x into [-3.92,3.92]
/// step 2. numer=((((((CST0*y)+T1)*y+T2)*y+T3)*y+T4)*y+T5)*x, y=x^2
/// step 3. demon=((((y+P1)*y+P2)*y+P3)*y+P4)*y+P5, y=x^2
/// step 4: erf(x) = numer / denom
struct NormalizeErfOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }
    auto hfusionFun = op.getFun();
    if (hfusionFun != hfusion::UnaryFn::erf) {
      return failure();
    }

    Value src = op.getInputs()[0];
    auto inType = getElementTypeOrSelf(src);
    assert((inType.isF16() || inType.isF32()) &&
           "only support input Type is f16 or f32");

    if (getElementTypeOrSelf(src).isF16()) {
      // for high precision, cast src to fp32 and compute and then cast it back
      // TODO: remove cast after enable automatical high precision computing
      src = hfusion::castTo(rewriter, src, rewriter.getF32Type(),
                            hfusion::RoundMode::ROUND);
    }

    // 1. clip input into [-3.92, 3.92]
    auto loc = op->getLoc();
    Value clipedInput = ClipInput(rewriter, loc, src, 3.92, -3.92);

    // 2. step 2 numer=((((((CST0*y)+T1)*y+T2)*y+T3)*y+T4)*y+T5)*x,
    auto squareInput = utils::createEmptyOp(rewriter, loc, clipedInput);
    auto *squareOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{clipedInput, clipedInput}, ValueRange(squareInput));

    // 2.1. first z = CST0*y,CST0=0.53443748819e-1,
    double CST0 = 0.53443748819e-1;
    auto numerInit = utils::createEmptyOp(rewriter, loc, clipedInput);
    auto constValInit = rewriter.create<arith::ConstantOp>(
        loc, getElementTypeOrSelf(src),
        rewriter.getFloatAttr(getElementTypeOrSelf(src), CST0));
    auto *numerInitOp = hfusion::createBinaryOp<
        linalg::ElemwiseBinaryOp, linalg::BinaryFn, linalg::BinaryFnAttr>(
        rewriter, loc, linalg::BinaryFn::mul,
        ValueRange{squareOp->getResults()[0], constValInit->getResults()[0]},
        ValueRange(numerInit));

    // 2.2. get polyexpr in the format z = (((((z+T1)*y+T2)*y+T3)*y+T4)*y+T5)
    // {T1, T2, T3, T4, T5}={0.75517016694e1, 0.10162808918e3, 0.13938061484e4,
    // 0.50637915060e4, 0.29639384698e5}
    const llvm::SmallVector<double> numerCoeff{0.75517016694e1, 0.10162808918e3,
                                               0.13938061484e4, 0.50637915060e4,
                                               0.29639384698e5};
    Value numerRes =
        genPolyExpr(rewriter, loc, squareOp->getResults()[0],
                    numerInitOp->getResults()[0], numerCoeff, false);

    // 2.3. mul x , z = z * x
    auto *numerResOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{clipedInput, numerRes}, ValueRange(numerInit));

    // 3. get denom
    // let y=x^2, demon=((((y+P1)*y+P2)*y+P3)*y+P4)*y+P5,
    // P={P1, P2, P3, P4, P5}={0.31212858877e2, 0.39856963806e3,
    // 0.30231248150e4, 0.13243365831e5, 0.26267224157e5}
    const llvm::SmallVector<double> demonCoeff{0.31212858877e2, 0.39856963806e3,
                                               0.30231248150e4, 0.13243365831e5,
                                               0.26267224157e5};
    Value demonRes = genPolyExpr(rewriter, loc, squareOp->getResults()[0],
                                 squareOp->getResults()[0], demonCoeff, false);

    // 4. res = numer / denom
    auto emptyResOp = utils::createEmptyOp(rewriter, op->getLoc(), clipedInput);
    Value res = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                        linalg::BinaryFn, linalg::BinaryFnAttr>(
                    rewriter, loc, linalg::BinaryFn::div,
                    ValueRange{numerResOp->getResults()[0], demonRes},
                    ValueRange(emptyResOp))
                    ->getResult(0);

    if (inType.isF16()) {
      // TODO: remove cast after enable automatical high precision computing
      res = hfusion::castTo(rewriter, res, rewriter.getF16Type(),
                            hfusion::RoundMode::ROUND);
    }

    rewriter.replaceOp(op, res);
    return success();
  }
};

namespace {

/// Membase integer division using signed estimates and modulo-i32 residuals.
/// For |b| >= 2 the initial quotient fits i32. Under the f32 error bound,
/// a - trunc(f32(a)/f32(b))*b also fits i32, even if the product does not.
/// Rounding the residual quotient to nearest makes the second residual smaller
/// than |b|; a final sign correction then gives the exact truncating quotient.
/// Do not attach signed/unsigned no-wrap flags to any of these integer ops.
class A3IntegerDivisionBuilder {
public:
  A3IntegerDivisionBuilder(PatternRewriter &rewriter, Location loc,
                           Value output)
      : rewriter(rewriter), loc(loc), output(output) {}

  Value build(Value a, Value b, RoundMode mode) {
    if (!isa<ShapedType>(a.getType()))
      a = materializeResult(a);
    if (Value result = buildConstantDivisor(a, b, mode))
      return result;

    Value one = intConstant(1);
    Value minusOne = intConstant(-1);
    Value isOne = compare(CompareFn::veq, b, one);
    Value isMinusOne = compare(CompareFn::veq, b, minusOne);
    Value special = bitwise(BinaryFn::vor, isOne, isMinusOne);

    // A final select alone is insufficient: INT_MAX/1 rounds to 2^31 in
    // f32, outside the range of fptosi. Replacing b by 2 keeps the estimate
    // safely in i32 even without clearing a. The final modulo-i32 multiply
    // also preserves INT_MIN / -1 as INT_MIN.
    // Zero divisors must be sanitized before either floating division.
    // Use 2 rather than 1 to keep INT_MAX's f32 estimate inside i32.
    Value isZero = compare(CompareFn::veq, b, intConstant(0));
    Value needsSafeDivisor = bitwise(BinaryFn::vor, special, isZero);
    Value safeB = select(needsSafeDivisor, intConstant(2), b);
    Value floatA = castTo(rewriter, a, rewriter.getF32Type());
    Value floatB = castTo(rewriter, safeB, rewriter.getF32Type());
    // Compute signs while the floating inputs are live. Conversion preserves
    // signs, even for i32 values that are not exactly representable in f32.
    Value negativeA = isNegative(floatA);
    Value negativeB = isNegative(floatB);
    Value estimate = binary(linalg::BinaryFn::div, floatA, floatB);
    Value m0 =
        castTo(rewriter, estimate, rewriter.getI32Type(), RoundMode::TRUNC);
    Value r0 = binary(linalg::BinaryFn::sub, a,
                      binary(linalg::BinaryFn::mul, m0, safeB));

    Value floatR0 = castTo(rewriter, r0, rewriter.getF32Type());
    Value correction =
        castTo(rewriter, binary(linalg::BinaryFn::div, floatR0, floatB),
               rewriter.getI32Type(), RoundMode::RINT);
    Value m1 = binary(linalg::BinaryFn::add, m0, correction);
    Value r1 = binary(linalg::BinaryFn::sub, a,
                      binary(linalg::BinaryFn::mul, m1, safeB));

    Value q = roundQuotient(m1, r1, mode, negativeA, negativeB);
    // Restore +/-1 after rounding: the surrogate a/2 can have a remainder.
    Value nonzeroQuotient =
        select(special, binary(linalg::BinaryFn::mul, a, b), q);
    return select(isZero, buildZeroDivisor(a), nonzeroQuotient);
  }

private:
  /// Given a = m*b + r and |r| < |b|, select the requested integer quotient.
  /// Floor/ceil do not need to first construct the truncating quotient.
  Value roundQuotient(Value m, Value r, RoundMode mode, Value negativeA,
                      Value negativeB) {
    Value zero = intConstant(0);
    Value one = intConstant(1);
    Value negativeR = isNegative(castTo(rewriter, r, rewriter.getF32Type()));
    Value nonzeroR = compare(CompareFn::vne, r, zero);
    if (mode != RoundMode::TRUNC) {
      Value condition =
          compare(mode == RoundMode::FLOOR ? CompareFn::vne : CompareFn::veq,
                  negativeR, negativeB);
      Value delta =
          select(bitwise(BinaryFn::vand, nonzeroR, condition), one, zero);
      return binary(mode == RoundMode::FLOOR ? linalg::BinaryFn::sub
                                             : linalg::BinaryFn::add,
                    m, delta);
    }
    Value negativeQ = compare(CompareFn::vne, negativeA, negativeB);
    Value wrongSign = compare(CompareFn::vne, negativeR, negativeA);
    Value adjust = bitwise(BinaryFn::vand, nonzeroR, wrongSign);
    Value step = select(negativeQ, one, intConstant(-1));
    return binary(linalg::BinaryFn::add, m, select(adjust, step, zero));
  }

  /// Recognize scalar/splat constants through explicit fills and broadcasts.
  /// A runtime scalar (even a loop invariant) is not a constant divisor.
  static std::optional<APInt> getConstantDivisor(Value value) {
    while (true) {
      if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
        Attribute attr = constant.getValue();
        if (auto integer = dyn_cast<IntegerAttr>(attr))
          return integer.getValue();
        if (auto dense = dyn_cast<DenseIntElementsAttr>(attr))
          if (dense.isSplat())
            return dense.getSplatValue<APInt>();
        return std::nullopt;
      }
      if (auto fill = value.getDefiningOp<linalg::FillOp>()) {
        value = fill.getInputs()[0];
        continue;
      }
      if (auto broadcast = value.getDefiningOp<linalg::BroadcastOp>()) {
        value = broadcast.getInput();
        continue;
      }
      return std::nullopt;
    }
  }

  Value materializeResult(Value value) {
    if (value.getType() == output.getType())
      return value;
    if (isa<ShapedType>(value.getType()))
      return binary(linalg::BinaryFn::add, value, intConstant(0));
    return rewriter
        .create<linalg::FillOp>(loc, value, empty(rewriter.getI32Type()))
        .getResult(0);
  }

  // For all rounding modes, division by zero returns INT_MIN for negative
  // dividends and INT_MAX for nonnegative dividends.
  Value buildZeroDivisor(Value a) {
    Value negative = compare(CompareFn::vlt, a, intConstant(0));
    return select(negative, intConstant(std::numeric_limits<int32_t>::min()),
                  intConstant(std::numeric_limits<int32_t>::max()));
  }

  Value buildConstantDivisor(Value a, Value b, RoundMode mode) {
    auto divisor = getConstantDivisor(b);
    if (!divisor || divisor->getBitWidth() != 32)
      return {};
    if (divisor->isZero())
      return buildZeroDivisor(a);
    bool negativeDivisor = divisor->isNegative();
    APInt magnitude = negativeDivisor ? -*divisor : *divisor;
    if (!magnitude.isPowerOf2())
      return {};

    if (divisor->isOne())
      return materializeResult(a);
    Value zero = intConstant(0);
    if (divisor->isAllOnes())
      return binary(linalg::BinaryFn::sub, zero, a);

    Value one = intConstant(1);
    Value negativeA = compare(CompareFn::vlt, a, zero);
    if (divisor->isMinSignedValue()) {
      if (mode == RoundMode::CEIL)
        return select(negativeA, one, zero);
      Value isMin = compare(CompareFn::veq, a,
                            intConstant(std::numeric_limits<int32_t>::min()));
      Value other = zero;
      if (mode == RoundMode::FLOOR)
        other = select(compare(CompareFn::vgt, a, zero), intConstant(-1), zero);
      return select(isMin, one, other);
    }

    // INT_MIN's magnitude is the i32 bit pattern 0x80000000. A logical
    // shift by 1..30 yields a representable positive quotient magnitude.
    Value magnitudeBits =
        select(negativeA, binary(linalg::BinaryFn::sub, zero, a), a);
    Value quotientMagnitude = bitwise(BinaryFn::shrui, magnitudeBits,
                                      intConstant(magnitude.logBase2()));
    Value negativeQ = negativeA;
    if (negativeDivisor)
      negativeQ = compare(CompareFn::veq, negativeA, boolConstant(false));
    Value q = select(negativeQ,
                     binary(linalg::BinaryFn::sub, zero, quotientMagnitude),
                     quotientMagnitude);
    if (mode == RoundMode::TRUNC)
      return q;

    Value lowBits = bitwise(
        BinaryFn::vand, magnitudeBits,
        intConstant(static_cast<int32_t>(magnitude.getZExtValue() - 1)));
    Value nonzeroR = compare(CompareFn::vne, lowBits, zero);
    Value condition = negativeQ;
    if (mode == RoundMode::CEIL)
      condition = compare(CompareFn::veq, negativeQ, boolConstant(false));
    Value delta =
        select(bitwise(BinaryFn::vand, condition, nonzeroR), one, zero);
    return binary(mode == RoundMode::FLOOR ? linalg::BinaryFn::sub
                                           : linalg::BinaryFn::add,
                  q, delta);
  }

  Value empty(Type elemType) {
    return utils::createEmptyOpWithTargetElemType(rewriter, loc, output,
                                                  elemType);
  }

  Value intConstant(int32_t value) {
    return rewriter.create<arith::ConstantIntOp>(loc, value, 32);
  }

  Value boolConstant(bool value) {
    return rewriter.create<arith::ConstantIntOp>(loc, value, 1);
  }

  Value isNegative(Value value) {
    Value zero =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getF32FloatAttr(0.0));
    return compare(CompareFn::vlt, value, zero);
  }

  Value binary(linalg::BinaryFn fn, Value lhs, Value rhs) {
    Value init = empty(getElementTypeOrSelf(lhs));
    return createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                          linalg::BinaryFnAttr>(rewriter, loc, fn,
                                                ValueRange{lhs, rhs}, init)
        ->getResult(0);
  }

  Value bitwise(BinaryFn fn, Value lhs, Value rhs) {
    if (!isa<ShapedType>(lhs.getType()) && !isa<ShapedType>(rhs.getType())) {
      if (fn == BinaryFn::vor)
        return rewriter.create<arith::OrIOp>(loc, lhs, rhs);
      if (fn == BinaryFn::vand)
        return rewriter.create<arith::AndIOp>(loc, lhs, rhs);
    }
    Value init = empty(getElementTypeOrSelf(lhs));
    return createBinaryOp<ElemwiseBinaryOp, BinaryFn, BinaryFnAttr>(
               rewriter, loc, fn, ValueRange{lhs, rhs}, init)
        ->getResult(0);
  }

  Value compare(CompareFn fn, Value lhs, Value rhs) {
    if (!isa<ShapedType>(lhs.getType()) && !isa<ShapedType>(rhs.getType())) {
      if (lhs.getType().isF32()) {
        assert(fn == CompareFn::vlt && "expected a scalar sign comparison");
        return rewriter.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OLT,
                                              lhs, rhs);
      }
      assert((fn == CompareFn::veq || fn == CompareFn::vne) &&
             "expected a scalar equality comparison");
      return rewriter.create<arith::CmpIOp>(loc,
                                            fn == CompareFn::veq
                                                ? arith::CmpIPredicate::eq
                                                : arith::CmpIPredicate::ne,
                                            lhs, rhs);
    }
    Value init = empty(rewriter.getI1Type());
    auto attr = rewriter.getNamedAttr("compare_fn",
                                      rewriter.getAttr<CompareFnAttr>(fn));
    return rewriter
        .create<CompareOp>(loc, TypeRange{init}, ValueRange{lhs, rhs},
                           ValueRange{init}, ArrayRef{attr})
        ->getResult(0);
  }

  Value select(Value condition, Value trueValue, Value falseValue) {
    if (!isa<ShapedType>(condition.getType()) &&
        !isa<ShapedType>(trueValue.getType()) &&
        !isa<ShapedType>(falseValue.getType()))
      return rewriter.create<arith::SelectOp>(loc, condition, trueValue,
                                              falseValue);
    Value init = empty(getElementTypeOrSelf(trueValue));
    return rewriter
        .create<SelectOp>(loc, TypeRange{init},
                          ValueRange{condition, trueValue, falseValue},
                          ValueRange{init})
        ->getResult(0);
  }

  PatternRewriter &rewriter;
  Location loc;
  Value output;
};

} // namespace

/// Compensate signed i32 division; preserve the legacy path for other types.
struct NormalizeDivSIandDivUIOp
    : public OpRewritePattern<linalg::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<linalg::ElemwiseBinaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    if ((op.getFun() != linalg::BinaryFn::div) &&
        (op.getFun() != linalg::BinaryFn::div_unsigned)) {
      return failure();
    }

    bool shouldCastToUnsigned = ShouldCastToUnsigned(op);

    auto loc = op->getLoc();
    // linalg::ElemwiseBinaryOp's Outputs and Results must be
    // variadic of ranked tensor of any type values.
    // If the Outputs operand is a scalar, mlir crashes.
    // If the Results operand is a scalar, the verifier reports error.
    auto resTensor = op.getResultTensors()[0];
    auto resTy = dyn_cast<TensorType>(resTensor.getType());
    auto elemTySrc = getElementTypeOrSelf(resTy);
    if (!elemTySrc.isInteger() || elemTySrc.isInteger(64)) {
      return failure();
    }

    // step1. res = divWithRoundMode(x, y, TRUNC)
    rewriter.setInsertionPoint(op);
    auto inputs = op.getDpsInputs();
    if (!shouldCastToUnsigned && elemTySrc.isInteger(32)) {
      Value result =
          A3IntegerDivisionBuilder(rewriter, loc, op.getDpsInits()[0])
              .build(inputs[0], inputs[1], RoundMode::TRUNC);
      rewriter.replaceOp(op, result);
      return success();
    }
    auto res = hfusion::divWithRoundModeAndCastType(
        rewriter, loc, elemTySrc, inputs[0], inputs[1], resTensor,
        hfusion::RoundMode::TRUNC,
        shouldCastToUnsigned ? hfusion::TypeFn::cast_unsigned
                             : hfusion::TypeFn::cast_signed);
    rewriter.replaceOp(op, res);
    return success();
  }

  bool ShouldCastToUnsigned(linalg::ElemwiseBinaryOp op) const {
    auto binOp = cast<linalg::ElemwiseBinaryOp>(op);
    linalg::BinaryFn func = binOp.getFun();
    static DenseSet<linalg::BinaryFn> binarySet = {
        linalg::BinaryFn::div_unsigned};
    return binarySet.contains(func);
  }
};

/// Returns whether the input value `v` is rec-like: Rec op or div op
/// with numerator of constant one. Set the denominator in place if true
static bool isRecLike(mlir::Value v, mlir::Value &denominator) {
  Operation *op = v.getDefiningOp();
  if (auto recOp = dyn_cast_or_null<hfusion::ElemwiseUnaryOp>(op)) {
    if (recOp.getFun() != hfusion::UnaryFn::rec) {
      return false;
    }
    denominator = recOp.getDpsInputs()[0];
    return true;
  }
  auto binOp = dyn_cast_or_null<linalg::ElemwiseBinaryOp>(op);
  if (!binOp) {
    return false;
  }
  if (binOp.getFun() != linalg::BinaryFn::div) {
    return false;
  }
  auto inputs = binOp.getDpsInputs();
  mlir::Value divLhs = inputs[0];
  mlir::Value divRhs = inputs[1];
  auto lhsConstOp = dyn_cast_or_null<arith::ConstantOp>(divLhs.getDefiningOp());
  if (!lhsConstOp) {
    return false;
  }

  denominator = divRhs;
  if (auto constFloatAttr = dyn_cast<FloatAttr>(lhsConstOp.getValue())) {
    llvm::APFloat floatOne(constFloatAttr.getValue().getSemantics(), 1);
    return constFloatAttr.getValue() == floatOne;
  }
  if (auto constIntAttr = dyn_cast<IntegerAttr>(lhsConstOp.getValue())) {
    return constIntAttr.getInt() == 1;
  }
  return false;
}

// replace `mulOp` with `newDivLhs/newDivRhs`
static void normalizeMulRecLikeByDiv(linalg::ElemwiseBinaryOp mulOp,
                                     Value newDivLhs, Value newDivRhs,
                                     PatternRewriter &rewriter) {
  assert(mulOp.getFun() == linalg::BinaryFn::mul &&
         "only support div-by-one used by mul bin op");
  auto initTensor = mulOp->getOperand(2);
  auto newDivResult =
      utils::createEmptyOp(rewriter, mulOp.getLoc(), initTensor);
  auto newDivOp =
      hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                              linalg::BinaryFnAttr>(
          rewriter, mulOp.getLoc(), linalg::BinaryFn::div,
          ValueRange{newDivLhs, newDivRhs}, ValueRange(newDivResult));
  rewriter.replaceOp(mulOp, newDivOp);
}

/// normalize mul rec(div-by-one)
/// (1/b) * a -> a/b
/// a * (1/b) -> a/b
struct NormalizeMulRec : public OpRewritePattern<linalg::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<linalg::ElemwiseBinaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }
    if (op.getFun() != linalg::BinaryFn::mul) {
      return failure();
    }
    auto inputs = op.getDpsInputs();
    mlir::Value mulLhs = inputs[0];
    mlir::Value mulRhs = inputs[1];
    mlir::Value denominator;
    if (isRecLike(mulLhs, denominator)) {
      /// (1/b) * a -> a/b
      normalizeMulRecLikeByDiv(op, mulRhs, denominator, rewriter);
      return success();
    }
    if (isRecLike(mulRhs, denominator)) {
      /// a * (1/b) -> a/b
      normalizeMulRecLikeByDiv(op, mulLhs, denominator, rewriter);
      return success();
    }
    return failure();
  }
};

static Value castInToF32ToOut(hfusion::CastOp &op, PatternRewriter &rewriter) {
  auto dstTy = getElementTypeOrSelf(op.getDpsInitOperand(0)->get());
  auto castSrcToF32 = castTo(rewriter, op.getDpsInputOperand(0)->get(),
                             rewriter.getF32Type(), op.getCast());
  auto castF32ToOut =
      hfusion::castTo(rewriter, castSrcToF32, dstTy, TypeFn::cast_signed);
  return castF32ToOut;
}

// i1/i8/i16 -> f16 -> targetType
static Value castSrcToFp16ToTargetType(hfusion::CastOp &op, Type targetType,
                                       PatternRewriter &rewriter) {
  Type f16Type = rewriter.getF16Type();
  Value dpsInput = op.getDpsInputOperand(0)->get();
  auto castSrcToF16 = castTo(rewriter, dpsInput, f16Type, op.getCast());
  return castTo(rewriter, castSrcToF16, targetType, TypeFn::cast_signed);
}

// i64/i8 -> i1
static Value castSrcTypeToI1ByVCmp(hfusion::CastOp &op, Type srcType,
                                   PatternRewriter &rewriter) {
  // 1. cast src to f16/f32
  Value inValue = op.getInputs()[0];
  Value castF16OrF32Value;
  if (srcType.isInteger(8)) {
    castF16OrF32Value =
        hfusion::castTo(rewriter, inValue, rewriter.getF16Type());
  } else if (srcType.isInteger(16)) {
    castF16OrF32Value = hfusion::castTo(
        rewriter, inValue, rewriter.getF16Type(), hfusion::RoundMode::RINT);
  } else if (srcType.isInteger(32)) {
    castF16OrF32Value = hfusion::castTo(
        rewriter, inValue, rewriter.getF32Type(), hfusion::RoundMode::RINT);
  } else if (srcType.isInteger(64)) {
    castF16OrF32Value = hfusion::castTo(
        rewriter, inValue, rewriter.getF32Type(), hfusion::RoundMode::RINT);
  } else if (srcType.isBF16()) {
    castF16OrF32Value = hfusion::castTo(
        rewriter, inValue, rewriter.getF32Type(), hfusion::RoundMode::RINT);
  } else if (srcType.isF32() || srcType.isF16()) {
    castF16OrF32Value = inValue;
  } else {
    llvm::report_fatal_error("unsupport srcType to i1.");
  }

  // 2. cast: f16/f32 -> i1, dst = vcmpvs_ne(src, 0)
  auto elementType = getElementTypeOrSelf(castF16OrF32Value);
  arith::ConstantOp constZero = rewriter.create<arith::ConstantOp>(
      op->getLoc(), elementType, rewriter.getFloatAttr(elementType, 0.0));

  Value castI1Value = createCmpOp(rewriter, op.getLoc(), castF16OrF32Value,
                                  constZero, CompareFn::vne)
                          ->getResult(0);
  return castI1Value;
}

// i8 -> f16 -> f32 -> i64
static Value castI8ToI64(hfusion::CastOp &op, PatternRewriter &rewriter) {
  // f32->i64
  Value i8ToF32Result =
      castSrcToFp16ToTargetType(op, rewriter.getF32Type(), rewriter);
  Type i64Type = rewriter.getIntegerType(64);
  auto castF32ToDst =
      castTo(rewriter, i8ToF32Result, i64Type, TypeFn::cast_signed);
  return castF32ToDst;
}

hfusion::CastMode getCastMode(hfusion::CastOp op) {
  auto inType = getElementTypeOrSelf(op.getInputs()[0].getType());
  auto outType = getElementTypeOrSelf(op.getOutputs()[0].getType());

  const bool isF32ToI16 = inType.isF32() && outType.isInteger(16);
  const bool isF32ToI8 = inType.isF32() && outType.isInteger(8);
  const bool isF16ToI8 = inType.isF16() && outType.isInteger(8);
  const bool isI64ToI32 = inType.isInteger(64) && outType.isInteger(32);
  const bool isI64ToI16 = inType.isInteger(64) && outType.isInteger(16);
  const bool isI64ToI8 = inType.isInteger(64) && outType.isInteger(8);
  const bool isI32ToI16 = inType.isInteger(32) && outType.isInteger(16);
  const bool isI32ToI8 = inType.isInteger(32) && outType.isInteger(8);
  const bool isI16ToI8 = inType.isInteger(16) && outType.isInteger(8);

  if (isF32ToI16)
    return hfusion::CastMode::F32TOI16;
  if (isF32ToI8)
    return hfusion::CastMode::F32TOI8;
  if (isF16ToI8)
    return hfusion::CastMode::F16TOI8;
  if (isI64ToI32)
    return hfusion::CastMode::I64TOI32;
  if (isI64ToI16)
    return hfusion::CastMode::I64TOI16;
  if (isI64ToI8)
    return hfusion::CastMode::I64TOI8;
  if (isI32ToI16)
    return hfusion::CastMode::I32TOI16;
  if (isI32ToI8)
    return hfusion::CastMode::I32TOI8;
  if (isI16ToI8)
    return hfusion::CastMode::I16TOI8;

  llvm::report_fatal_error("unsupported cast mode");
}

std::optional<StringRef> getAnnotateOverflowMode(hfusion::CastOp op) {
  std::optional<Operation *> overflowMode =
      utils::getAnnotateOpWithAttr(op.getResult(0), "overflow_mode");
  if (!overflowMode.has_value()) {
    return std::nullopt;
  }
  StringAttr overflowAttrVal =
      overflowMode.value()->getAttrOfType<StringAttr>("overflow_mode");
  return overflowAttrVal.getValue();
}

/// normalize cast from large bit width to small bit width, and dst's data type
/// is integer, when overflow mode is saturate.
/// if data is overflow, it will be saturated to the extreme in this scenario.
/// e.g. Input (float32): tensor([ 128.7000,  127.5000,  100.3000, -129.2000,
/// -128.4000]), Output(int8): tensor([ 127,  127,  100, -128, -128],
/// dtype=torch.int8)
LogicalResult handleSaturateOverFlowMode(hfusion::CastOp op,
                                         PatternRewriter &rewriter) {
  hfusion::CastMode castMode = getCastMode(op);
  Value castValue = op.getInputs()[0];
  auto outType = getElementTypeOrSelf(op.getOutputs()[0].getType());
  hfusion::TypeFn castIntegerType = op.getCast();

  switch (castMode) {
  case hfusion::CastMode::F32TOI16:
    castValue = hfusion::castTo(rewriter, castValue, outType,
                                hfusion::RoundMode::TRUNC, std::nullopt,
                                /*enableOverflow=*/false, castIntegerType);
    rewriter.replaceOp(op, castValue);
    return success();
  case hfusion::CastMode::F32TOI8:
    // step 1: cast f32 to f16 in TRUNC mode
    castValue = hfusion::castTo(rewriter, castValue, rewriter.getF16Type(),
                                hfusion::RoundMode::TRUNC, std::nullopt,
                                /*enableOverflow=*/false);
    // step 2: cast f16 to i8 in TRUNC mode
    castValue = hfusion::castTo(rewriter, castValue, outType,
                                hfusion::RoundMode::TRUNC, std::nullopt,
                                /*enableOverflow=*/false, castIntegerType);
    rewriter.replaceOp(op, castValue);
    return success();
  case hfusion::CastMode::F16TOI8:
    castValue = hfusion::castTo(rewriter, castValue, outType,
                                hfusion::RoundMode::TRUNC, std::nullopt,
                                /*enableOverflow=*/false, castIntegerType);
    rewriter.replaceOp(op, castValue);
    return success();
  case hfusion::CastMode::I64TOI32:
    castValue =
        hfusion::castTo(rewriter, castValue, outType, hfusion::RoundMode::RINT,
                        std::nullopt, /*enableOverflow=*/false);
    rewriter.replaceOp(op, castValue);
    return success();
  case hfusion::CastMode::I64TOI16:
    // step 1: cast i32 to f32 in TRUNC mode
    castValue = hfusion::castTo(rewriter, castValue, rewriter.getF32Type(),
                                hfusion::RoundMode::TRUNC, std::nullopt,
                                /*enableOverflow=*/false);
    // step 2: cast f32 to i16 in TRUNC mode
    castValue =
        hfusion::castTo(rewriter, castValue, outType, hfusion::RoundMode::TRUNC,
                        std::nullopt, /*enableOverflow=*/false);
    rewriter.replaceOp(op, castValue);
    return success();
  case hfusion::CastMode::I64TOI8:
    // step 1: cast i32 to f32 in TRUNC mode
    castValue = hfusion::castTo(rewriter, castValue, rewriter.getF32Type(),
                                hfusion::RoundMode::TRUNC, std::nullopt,
                                /*enableOverflow=*/false);
    // step 2: cast f32 to f16 in TRUNC mode
    castValue = hfusion::castTo(rewriter, castValue, rewriter.getF16Type(),
                                hfusion::RoundMode::TRUNC, std::nullopt,
                                /*enableOverflow=*/false);
    // step 3: cast f16 to i8 in TRUNC mode
    castValue =
        hfusion::castTo(rewriter, castValue, outType, hfusion::RoundMode::TRUNC,
                        std::nullopt, /*enableOverflow=*/false);
    rewriter.replaceOp(op, castValue);
    return success();
  case hfusion::CastMode::I32TOI16:
    castValue =
        hfusion::castTo(rewriter, castValue, outType, hfusion::RoundMode::RINT,
                        std::nullopt, /*enableOverflow=*/false);
    rewriter.replaceOp(op, castValue);
    return success();
  case hfusion::CastMode::I32TOI8:
    // step 1: cast i32 to f32 in TRUNC mode
    castValue = hfusion::castTo(rewriter, castValue, rewriter.getF32Type(),
                                hfusion::RoundMode::TRUNC, std::nullopt,
                                /*enableOverflow=*/false);
    // step 2: cast f32 to f16 in TRUNC mode
    castValue = hfusion::castTo(rewriter, castValue, rewriter.getF16Type(),
                                hfusion::RoundMode::TRUNC, std::nullopt,
                                /*enableOverflow=*/false);
    // step 3: cast f16 to i8 in TRUNC mode
    castValue =
        hfusion::castTo(rewriter, castValue, outType, hfusion::RoundMode::TRUNC,
                        std::nullopt, /*enableOverflow=*/false);
    rewriter.replaceOp(op, castValue);
    return success();
  case hfusion::CastMode::I16TOI8:
    // step 1: cast i16 to f16 in TRUNC mode
    castValue = hfusion::castTo(rewriter, castValue, rewriter.getF16Type(),
                                hfusion::RoundMode::TRUNC, std::nullopt,
                                /*enableOverflow=*/false);
    // step 2: cast f16 to i8 in TRUNC mode
    castValue =
        hfusion::castTo(rewriter, castValue, outType, hfusion::RoundMode::TRUNC,
                        std::nullopt, /*enableOverflow=*/false);
    rewriter.replaceOp(op, castValue);
    return success();
  }
}

LogicalResult handleTruncOverFlowMode(hfusion::CastOp op,
                                      PatternRewriter &rewriter) {
  auto inType = getElementTypeOrSelf(op.getInputs()[0].getType());
  auto outType = getElementTypeOrSelf(op.getOutputs()[0].getType());
  auto castIntegerType = op.getCast();

  const bool isF32ToI16 = inType.isF32() && outType.isInteger(16);
  const bool isF32ToI8 = inType.isF32() && outType.isInteger(8);
  const bool isF16ToI8 = inType.isF16() && outType.isInteger(8);
  const bool isI64ToI16 = inType.isInteger(64) && outType.isInteger(16);
  const bool isI64ToI8 = inType.isInteger(64) && outType.isInteger(8);
  const bool isI32ToI8 = inType.isInteger(32) && outType.isInteger(8);
  const bool isI16ToI8 = inType.isInteger(16) && outType.isInteger(8);
  Value castValue = op.getInputs()[0];
  // TODO: The round_mode will be flushed and will be fixed during
  // reconstruction.
  if (isF32ToI16 && op.getEnableOverflow()) {
    // step1: cast f32 to i32 in TRUNC mode
    Value castI32Value = hfusion::castTo(
        rewriter, castValue, rewriter.getI32Type(), hfusion::RoundMode::TRUNC,
        std::nullopt, true, castIntegerType);
    // step2: cast i32 to i16
    castValue = hfusion::castTo(rewriter, castI32Value, rewriter.getI16Type(),
                                hfusion::RoundMode::TRUNCWITHOVERFLOW);
    rewriter.replaceOp(op, castValue);
    return success();
  } else if (isF32ToI8) {
    // step 1: cast f32 to i32 in TRUNC mode
    // As it is TRUNCWITHOVERFLOW mode, lower 8 bits are extracted.
    // So unsigned handling is not required.
    castValue = hfusion::castTo(rewriter, castValue, rewriter.getI32Type(),
                                hfusion::RoundMode::TRUNC);
    // step 2: cast i32 to i8 in TRUNCWITHOVERFLOW mode
    castValue = hfusion::castTo(rewriter, castValue, outType,
                                hfusion::RoundMode::TRUNCWITHOVERFLOW);
    rewriter.replaceOp(op, castValue);
    return success();
  } else if (isF16ToI8 && op.getEnableOverflow()) {
    Value overflowResult = hfusion::OverflowProcess(
        rewriter, castValue, getElementTypeOrSelf(outType));
    castValue = hfusion::castTo(rewriter, overflowResult, outType,
                                hfusion::RoundMode::TRUNC, std::nullopt,
                                /*enableOverflow=*/false, castIntegerType);
    rewriter.replaceOp(op, castValue);
    return success();
  } else if (isI64ToI16 || isI64ToI8) {
    // step 1: cast i64 to i32 in TRUNCWITHOVERFLOW mode
    castValue = hfusion::castTo(rewriter, castValue, rewriter.getI32Type(),
                                hfusion::RoundMode::TRUNCWITHOVERFLOW);
    // step 2: cast i32 to i16/i8 in TRUNCWITHOVERFLOW mode
    castValue = hfusion::castTo(rewriter, castValue, outType,
                                hfusion::RoundMode::TRUNCWITHOVERFLOW);
    rewriter.replaceOp(op, castValue);
    return success();
  } else if ((isI32ToI8 || isI16ToI8) &&
             op.getRoundMode() != hfusion::RoundMode::TRUNCWITHOVERFLOW) {
    castValue = hfusion::castTo(rewriter, castValue, outType,
                                hfusion::RoundMode::TRUNCWITHOVERFLOW);
    rewriter.replaceOp(op, castValue);
    return success();
  }
  return failure();
}

static bool isI1ElemType(Type type) {
  Type elemType = getElementTypeOrSelf(type);
  return elemType.isInteger(1);
}

static bool isI8ElemType(Type type) {
  Type elemType = getElementTypeOrSelf(type);
  return elemType.isInteger(8);
}

static bool isI16ElemType(Type type) {
  Type elemType = getElementTypeOrSelf(type);
  return elemType.isInteger(16);
}

static bool isI64ElemType(Type type) {
  Type elemType = getElementTypeOrSelf(type);
  return elemType.isInteger(64);
}

static bool isF16ElemType(Type type) {
  Type elemType = getElementTypeOrSelf(type);
  return elemType.isF16();
}

template <typename srcType> static bool isElemType(Type valueType) {
  if constexpr (std::is_same_v<bool, srcType>) {
    return isI1ElemType(valueType);
  }
  if constexpr (std::is_same_v<int8_t, srcType>) {
    return isI8ElemType(valueType);
  }
  if constexpr (std::is_same_v<int16_t, srcType>) {
    return isI16ElemType(valueType);
  }
  if constexpr (std::is_same_v<float, srcType>) {
    return isF16ElemType(valueType);
  }
  return false;
}

static bool hasI1ElemType(const SmallVector<Value> &values) {
  return llvm::any_of(values,
                      [&](Value v) { return isI1ElemType(v.getType()); });
}

static bool hasI8ElemType(const SmallVector<Value> &values) {
  return llvm::any_of(values,
                      [&](Value v) { return isI8ElemType(v.getType()); });
}

[[maybe_unused]] static bool hasI16ElemType(const SmallVector<Value> &values) {
  return llvm::all_of(values,
                      [&](Value v) { return isI16ElemType(v.getType()); });
}

static bool hasF16ElemType(const SmallVector<Value> &values) {
  return llvm::any_of(values,
                      [&](Value v) { return isF16ElemType(v.getType()); });
}

template <typename srcType>
static bool hasElemType(const SmallVector<Value> &values) {
  if constexpr (std::is_same_v<bool, srcType>) {
    return hasI1ElemType(values);
  }
  if constexpr (std::is_same_v<int8_t, srcType>) {
    return hasI8ElemType(values);
  }
  if constexpr (std::is_same_v<int16_t, srcType>) {
    return hasI16ElemType(values);
  }
  if constexpr (std::is_same_v<float, srcType>) {
    return hasF16ElemType(values);
  }
  return false;
}

[[maybe_unused]] static bool allI1ElemType(const SmallVector<Value> &values) {
  return llvm::all_of(values,
                      [&](Value v) { return isI1ElemType(v.getType()); });
}

static bool allI8ElemType(const SmallVector<Value> &values) {
  return llvm::all_of(values,
                      [&](Value v) { return isI8ElemType(v.getType()); });
}

static bool allI16ElemType(const SmallVector<Value> &values) {
  return llvm::all_of(values,
                      [&](Value v) { return isI16ElemType(v.getType()); });
}

/// linalg.(fill/brc) + hfusion.cast
/// is normalized to
/// (arith/hfusion).cast + linalg.(fill/brc)
/// in order to cast quickly
struct NormalizeBrcCast : public OpRewritePattern<hfusion::CastOp> {
  std::optional<Value> getCastedValue(PatternRewriter &rewriter, Location loc,
                                      Value cst, Type srcType, Type dstType,
                                      hfusion::RoundMode roundMode,
                                      hfusion::TypeFn castType) const {
    auto srcElmTy = getElementTypeOrSelf(srcType);
    auto dstElmTy = getElementTypeOrSelf(dstType);

    hfusion::RoundMode defaultRounding =
        utils::selectRoundMode<hfusion::RoundMode>(srcElmTy, dstElmTy);
    bool scalarSrc = !isa<ShapedType>(cst.getType());
    // only scalar cast has default round mode (e.g arith.sitofp -> <trunc>)
    // do not use scalar castTo when round modes mismatch
    if (!(defaultRounding == roundMode) && scalarSrc)
      return std::nullopt;

    return hfusion::castTo(rewriter, cst, dstElmTy, roundMode, castType);
  }

public:
  using OpRewritePattern<CastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::CastOp castOp,
                                PatternRewriter &rewriter) const override {
    if (!castOp.hasPureTensorSemantics()) {
      return failure();
    }

    Value src = castOp.getDpsInputs()[0];
    if (isa<BlockArgument>(src))
      return failure();

    Operation *defOp = src.getDefiningOp();
    if (!isa<linalg::FillOp>(defOp) && !isa<linalg::BroadcastOp>(defOp))
      return failure();

    auto srcTy = src.getType();
    auto dstTy = dyn_cast<TensorType>(castOp.getOutputs()[0].getType());
    // Disable conversion from brc f16 + cast i8/bool as
    // combined with NormalizeToTargetType pass causes infinite loop
    if (isa<linalg::BroadcastOp>(defOp) && isF16ElemType(srcTy) &&
        (isI1ElemType(dstTy) || isI8ElemType(dstTy))) {
      return failure();
    }

    auto roundMode = castOp.getRoundMode();
    Location loc = castOp.getLoc();

    Value cst = isa<linalg::FillOp>(defOp)
                    ? dyn_cast<linalg::FillOp>(defOp).getInputs()[0]
                    : dyn_cast<linalg::BroadcastOp>(defOp).getInput();

    auto castedVal = getCastedValue(rewriter, loc, cst, srcTy, dstTy, roundMode,
                                    castOp.getCast());
    if (!castedVal.has_value())
      return rewriter.notifyMatchFailure(
          castOp, "either round mode or datatype is not supported!");
    Value emptyTensor =
        utils::createEmptyOp(rewriter, loc, castOp.getOutputs()[0]);
    auto *newFillOrBrcOp =
        isa<linalg::FillOp>(defOp)
            ? rewriter.create<linalg::FillOp>(loc, *castedVal, emptyTensor)
            : rewriter.create<linalg::BroadcastOp>(
                  loc, *castedVal, emptyTensor,
                  dyn_cast<linalg::BroadcastOp>(defOp).getDimensionsAttr());

    rewriter.replaceAllUsesWith(castOp.getResults(),
                                newFillOrBrcOp->getResults());
    rewriter.eraseOp(castOp);

    return success();
  }
};

/// convert scalar to point tensor + hfusion.cast + linalg.broadcast
/// on unsupported round modes to optimize linalg.fill + hfusion.cast
struct NormalizefillCastToTensorBrc : public OpRewritePattern<hfusion::CastOp> {
  std::optional<Value>
  getPointTensorCastedValue(PatternRewriter &rewriter, Location loc, Value cst,
                            Type srcType, Type dstType,
                            hfusion::RoundMode roundMode) const {
    auto srcElmTy = getElementTypeOrSelf(srcType);
    auto dstElmTy = getElementTypeOrSelf(dstType);

    hfusion::RoundMode defaultRounding =
        utils::selectRoundMode<hfusion::RoundMode>(srcElmTy, dstElmTy);
    bool scalarSrc = !isa<ShapedType>(cst.getType());
    if ((defaultRounding == roundMode) || !scalarSrc)
      return std::nullopt;

    auto pointSrcTensorType = RankedTensorType::get({}, cst.getType());
    Value pointSrcTensor =
        utils::createStaticShapeEmptyOp(rewriter, loc, pointSrcTensorType);
    auto newFillOp = rewriter.create<linalg::FillOp>(loc, cst, pointSrcTensor);

    return hfusion::castTo(rewriter, newFillOp->getResult(0), dstElmTy,
                           roundMode);
  }

public:
  using OpRewritePattern<CastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::CastOp castOp,
                                PatternRewriter &rewriter) const override {
    if (!castOp.hasPureTensorSemantics()) {
      return failure();
    }

    Value src = castOp.getDpsInputs()[0];
    if (isa<BlockArgument>(src))
      return failure();

    Operation *defOp = src.getDefiningOp();
    if (!isa<linalg::FillOp>(defOp))
      return failure();
    auto fillOp = dyn_cast<linalg::FillOp>(defOp);
    auto srcTy = src.getType();
    auto dstTy = dyn_cast<TensorType>(castOp.getOutputs()[0].getType());
    if (dstTy.getRank() == 0)
      return failure();

    auto roundMode = castOp.getRoundMode();
    Location loc = castOp.getLoc();

    Value cst = fillOp.getInputs()[0];

    auto castedVal =
        getPointTensorCastedValue(rewriter, loc, cst, srcTy, dstTy, roundMode);
    if (!castedVal.has_value())
      return rewriter.notifyMatchFailure(
          castOp, "either round mode or datatype is not supported!");
    Value emptyTensor =
        utils::createEmptyOp(rewriter, loc, castOp.getOutputs()[0]);
    SmallVector<int64_t> dim;
    for (int64_t i = 0; i < dstTy.getRank(); ++i)
      dim.push_back(i);

    auto brcOp =
        rewriter.create<linalg::BroadcastOp>(loc, *castedVal, emptyTensor, dim);

    rewriter.replaceAllUsesWith(castOp.getResults(), brcOp->getResults());
    rewriter.eraseOp(castOp);

    return success();
  }
};

struct NormalizetruncfExtf : public OpRewritePattern<arith::ExtFOp> {
public:
  using OpRewritePattern<arith::ExtFOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::ExtFOp extOp,
                                PatternRewriter &rewriter) const override {
    auto src = extOp.getIn();
    if (isa<BlockArgument>(src))
      return failure();
    auto defOp = src.getDefiningOp<arith::TruncFOp>();
    if (!defOp)
      return failure();
    if (defOp.getIn().getType() != extOp.getOut().getType())
      return failure();
    rewriter.replaceAllUsesWith(extOp.getOut(), defOp.getIn());
    return success();
  }
};

struct NormalizeAnyToF32UnaryRecOp
    : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    // currently, only applied to rec unary function
    if (op.getFun() != hfusion::UnaryFn::rec)
      return failure();

    Value inValue = op.getInputs()[0];
    Value outValue = op.getOutputs()[0];

    Type inType = getElementTypeOrSelf(inValue.getType());
    Type outType = getElementTypeOrSelf(outValue.getType());
    // currently, only need handle case where the input type is equal to output
    // type
    if (inType != outType)
      return failure();

    if (inType.isF32())
      return failure();

    Location loc = op->getLoc();

    // TODO: cast to more efficient data type
    auto castedInValue =
        hfusion::castTo(rewriter, inValue, rewriter.getF32Type());

    // create new elemwise_unary op
    auto resEmptyOp = utils::createEmptyOp(rewriter, loc, castedInValue);
    Operation *newOp =
        hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                               hfusion::UnaryFnAttr>(
            rewriter, loc, hfusion::UnaryFn::rec, castedInValue, resEmptyOp);

    // TODO: cast to more efficient data type
    auto castedOutValue =
        hfusion::castTo(rewriter, newOp->getResult(0), outType);
    rewriter.replaceOp(op, castedOutValue);
    return success();
  }
};

struct NormalizeCastLoweringOp : public OpRewritePattern<hfusion::CastOp> {
public:
  using OpRewritePattern<CastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::CastOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    auto inType = getElementTypeOrSelf(op.getInputs()[0].getType());
    auto outType = getElementTypeOrSelf(op.getOutputs()[0].getType());
    int64_t srcBitWidth = inType.getIntOrFloatBitWidth();
    int64_t dstBitWidth = outType.getIntOrFloatBitWidth();
    // TODO: support "enable_verflow" flag to control overflow mode in the
    // future
    if (srcBitWidth > dstBitWidth && outType.isInteger() &&
        !outType.isInteger(1)) {
      auto overflowMode = getAnnotateOverflowMode(op);
      if (overflowMode.has_value() && overflowMode->ends_with("saturate")) {
        // annotation.mark %s {overflow_mode = "saturate"}
        auto overflowModeAttr =
            utils::getAnnotateOpWithAttr(op->getResult(0), "overflow_mode");
        if (!overflowModeAttr.has_value())
          return failure();
        annotation::MarkOp markOp =
            dyn_cast<annotation::MarkOp>(overflowModeAttr.value());
        rewriter.eraseOp(markOp);
        return handleSaturateOverFlowMode(op, rewriter);
      }
      return handleTruncOverFlowMode(op, rewriter);
    }

    const bool isI64ToF16 = inType.isInteger(64) && outType.isF16();
    const bool isIntegerToBF16 =
        (inType.isInteger(64) || inType.isInteger(32) || inType.isInteger(16) ||
         inType.isInteger(8)) &&
        outType.isBF16();
    if (isI64ToF16 || isIntegerToBF16) {
      LLVM_DEBUG(llvm::dbgs()
                 << "match compound cast pattern from " << inType << " to "
                 << outType << ", and rewrite to cast (from " << inType
                 << " to f16) "
                 << "\n ");
      Value castResult = castInToF32ToOut(op, rewriter);
      rewriter.replaceOp(op, castResult);
      return success();
    }

    const bool isI8ToI64 = inType.isInteger(8) && outType.isInteger(64);
    if (isI8ToI64) {
      LLVM_DEBUG(llvm::dbgs()
                 << "match compound cast pattern from " << inType << " to "
                 << outType << ", and rewrite to cast (from " << inType
                 << " to f16 to f32 to " << outType << ")\n");
      Value castResult = castI8ToI64(op, rewriter);
      rewriter.replaceOp(op, castResult);
      return success();
    }

    const bool isI8ToF32 = inType.isInteger(8) && outType.isF32();
    const bool isI8ToI32 = inType.isInteger(8) && outType.isInteger(32);
    const bool isI8ToI16 = inType.isInteger(8) && outType.isInteger(16);
    if (isI8ToF32 || isI8ToI32 || isI8ToI16) {
      Type targetType = getElementTypeOrSelf(outType);
      Value castResult = castSrcToFp16ToTargetType(op, targetType, rewriter);
      rewriter.replaceOp(op, castResult);
      return success();
    }

    const bool isI1ToI64 = inType.isInteger(1) && outType.isInteger(64);
    if (isI1ToI64) {
      Value inValue = op.getInputs()[0];
      Value castF32Value = hfusion::castTo(
          rewriter, inValue, rewriter.getF32Type(), hfusion::RoundMode::RINT);

      Value castI64Value =
          hfusion::castTo(rewriter, castF32Value, rewriter.getI64Type());
      rewriter.replaceOp(op, castI64Value);
      return success();
    }

    const bool isI32ToF16 = inType.isInteger(32) && outType.isF16();
    if (isI32ToF16) {
      Value inValue = op.getInputs()[0];
      Value castF32Value =
          hfusion::castTo(rewriter, inValue, rewriter.getF32Type());

      Value castF16Value =
          hfusion::castTo(rewriter, castF32Value, rewriter.getF16Type());
      rewriter.replaceOp(op, castF16Value);
      return success();
    }

    const bool isI64ToI1 = inType.isInteger(64) && outType.isInteger(1);
    const bool isI32ToI1 = inType.isInteger(32) && outType.isInteger(1);
    const bool isI16ToI1 = inType.isInteger(16) && outType.isInteger(1);
    const bool isI8ToI1 = inType.isInteger(8) && outType.isInteger(1);
    const bool isBf16ToI1 = inType.isBF16() && outType.isInteger(1);
    const bool isF32ToI1 = inType.isF32() && outType.isInteger(1);
    const bool isF16ToI1 = inType.isF16() && outType.isInteger(1);
    if (isI64ToI1 || isI32ToI1 || isI16ToI1 || isI8ToI1 || isBf16ToI1 ||
        isF32ToI1 || isF16ToI1) {
      Value castResult = castSrcTypeToI1ByVCmp(op, inType, rewriter);
      rewriter.replaceOp(op, castResult);
      return success();
    }

    const bool isI16ToI64 = inType.isInteger(16) && outType.isInteger(64);
    if (isI16ToI64) {
      Value inValue = op.getInputs()[0];
      Value castF32Value = hfusion::castTo(
          rewriter, inValue, rewriter.getF32Type(), hfusion::RoundMode::RINT);

      Value castI64Value =
          hfusion::castTo(rewriter, castF32Value, rewriter.getI64Type());
      rewriter.replaceOp(op, castI64Value);
      return success();
    }

    const bool isI16ToI32 = inType.isInteger(16) && outType.isInteger(32);
    if (isI16ToI32) {
      Value inValue = op.getInputs()[0];
      Value castF32Value = hfusion::castTo(
          rewriter, inValue, rewriter.getF32Type(), hfusion::RoundMode::RINT);

      Value castI32Value =
          hfusion::castTo(rewriter, castF32Value, rewriter.getI32Type());
      rewriter.replaceOp(op, castI32Value);
      return success();
    }

    return failure();
  }
};

/// get the constant integer value which is used mask sign bit
/// e.g. 8 bit mask value is 0b01111111
Value getSignMaskConstValue(PatternRewriter &rewriter, Location loc,
                            int bitwidth) {
  if (bitwidth == 32) {
    arith::ConstantOp maskCstOp = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(0x7FFFFFFF));
    return maskCstOp->getResults()[0];
  }
  if (bitwidth == 16) {
    arith::ConstantOp maskCstOp = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI16IntegerAttr(0x7FFF));
    return maskCstOp->getResults()[0];
  }
  llvm::report_fatal_error("unsupported bitwidth");
}

/// get the complement of constant integer value of inf
/// e.g. 16 bit float inf is 0b0111110000000000
///      32 bit float inf is 0b01111111100000000000000000000000
Value getComplementOfInfConstValue(PatternRewriter &rewriter, Location loc,
                                   int bitwidth) {
  if (bitwidth == 32) {
    arith::ConstantOp maskCstOp = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(-1 * (0x7F800000)));
    return maskCstOp->getResults()[0];
  }
  if (bitwidth == 16) {
    arith::ConstantOp maskCstOp = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI16IntegerAttr(-1 * (0x7C00)));
    return maskCstOp->getResults()[0];
  }
  llvm::report_fatal_error("unsupported bitwidth");
}

/// mask the sign bit of f32/f16 type input
Value maskSignBit(PatternRewriter &rewriter, Location loc, Value input) {
  Type elemType = getElementTypeOrSelf(input.getType());
  Type castType = rewriter.getIntegerType(elemType.getIntOrFloatBitWidth());
  // 1. init mask constant
  // 2. vdup(7FFF) : (I32/I16)
  auto fillInit =
      utils::createEmptyOpWithTargetElemType(rewriter, loc, input, castType);
  auto fillOp = rewriter.create<linalg::FillOp>(
      loc,
      ValueRange{getSignMaskConstValue(rewriter, loc,
                                       elemType.getIntOrFloatBitWidth())},
      ValueRange{fillInit});
  auto bitcastEmptyOp =
      utils::createEmptyOpWithTargetElemType(rewriter, loc, fillInit, castType);
  auto shapedType = dyn_cast_if_present<ShapedType>(input.getType());
  auto bitcastOp = rewriter.create<hfusion::BitcastOp>(
      loc, TypeRange{shapedType.clone(castType)}, ValueRange{input},
      ValueRange{bitcastEmptyOp});
  auto bitcastInit = bitcastOp->getResults()[0];
  auto vandInit = utils::createEmptyOp(rewriter, loc, bitcastInit);

  // 3. vand(input, input, vdup) : (I32/I16)
  auto vandOP =
      hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                              hfusion::BinaryFnAttr>(
          rewriter, loc, hfusion::BinaryFn::vand,
          ValueRange{bitcastInit, fillOp->getResults()[0]},
          ValueRange{vandInit});
  return vandOP->getResults()[0];
}

/// minus the input with integer value of inf
Value minusInfConstValue(PatternRewriter &rewriter, Location loc, Value input) {
  // namely add complement of integer value of inf
  // e.g. vadd(input, input, -1 * f16_inf).
  auto addInit = utils::createEmptyOp(rewriter, loc, input);
  Type elemType = getElementTypeOrSelf(input.getType());
  auto addOp = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
      rewriter, loc, linalg::BinaryFn::add,
      ValueRange{input, getComplementOfInfConstValue(
                            rewriter, loc, elemType.getIntOrFloatBitWidth())},
      ValueRange{addInit});
  return addOp->getResults()[0];
}

struct NormalizeIsInfOp : public OpRewritePattern<hfusion::IsInfOp> {
public:
  using OpRewritePattern<hfusion::IsInfOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::IsInfOp op,
                                PatternRewriter &rewriter) const override {
    Value input = op.getInput();
    Type elemType = getElementTypeOrSelf(input.getType());
    if (!elemType.isF16() && !elemType.isBF16() && !elemType.isF32()) {
      return failure();
    }

    // step 1: mask sign bit.
    // 1. vdup(7FFF) : (I32/I16)
    auto loc = op->getLoc();
    auto maskedSignValue = maskSignBit(rewriter, loc, input);

    // step 2: compared with negtive Infinity
    // 3.vadd(input, input, neg_inf_bitcast_as_int).
    auto minusInfValue = minusInfConstValue(rewriter, loc, maskedSignValue);
    // 4.vabs(input, input) : (F16/F32)
    auto rebitcastEmptyOp = utils::createEmptyOpWithTargetElemType(
        rewriter, loc, minusInfValue, elemType);
    auto shapedType = dyn_cast_if_present<ShapedType>(input.getType());
    auto rebitcastOp = rewriter.create<hfusion::BitcastOp>(
        loc, TypeRange{shapedType.clone(elemType)}, ValueRange{minusInfValue},
        ValueRange{rebitcastEmptyOp});
    Value rebitcastInit = rebitcastOp->getResults()[0];
    auto absInit = utils::createEmptyOp(rewriter, loc, rebitcastInit);
    auto absOP = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                        linalg::UnaryFn, linalg::UnaryFnAttr>(
        rewriter, loc, linalg::UnaryFn::abs, ValueRange{rebitcastInit},
        ValueRange{absInit});

    // 5.vmin(input, input, 1) : (I32/I16)
    Type castType = rewriter.getIntegerType(elemType.getIntOrFloatBitWidth());
    auto bitcastOpForMinEmptyOp = utils::createEmptyOpWithTargetElemType(
        rewriter, loc, absOP->getResults()[0], castType);
    auto bitcastOpForMin = rewriter.create<hfusion::BitcastOp>(
        loc, TypeRange{shapedType.clone(castType)},
        ValueRange{absOP->getResults()[0]}, ValueRange{bitcastOpForMinEmptyOp});
    Value bitcastOpForMinInit = bitcastOpForMin.getResults()[0];
    auto minInit = utils::createEmptyOp(rewriter, loc, bitcastOpForMinInit);
    arith::ConstantOp posOneOp = rewriter.create<arith::ConstantOp>(
        loc, castType, rewriter.getIntegerAttr(castType, 1));
    auto minOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::min_signed,
            ValueRange{bitcastOpForMinInit, posOneOp->getResults()[0]},
            ValueRange{minInit});

    // 6.vmuls(input, input, -1) : (I32/I16)
    arith::ConstantOp negOneOp = rewriter.create<arith::ConstantOp>(
        loc, castType, rewriter.getIntegerAttr(castType, -1));
    auto mulOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange({minOp->getResults()[0], negOneOp->getResults()[0]}),
            minOp->getResults()[0]);

    // 7.vadds(input, input, 1) : (I32/I16)
    auto addsOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add,
            ValueRange({mulOp->getResults()[0], posOneOp->getResults()[0]}),
            mulOp->getResults()[0]);

    // 8.cast(input, int->i1)
    auto roundingAttr =
        rewriter.getAttr<hfusion::RoundModeAttr>(hfusion::RoundMode::RINT);
    auto modeAttr = rewriter.getNamedAttr(hfusion::RoundModeAttr::getMnemonic(),
                                          roundingAttr);
    hfusion::CastOp castToDst = rewriter.create<hfusion::CastOp>(
        loc, TypeRange(op.getOutput()), addsOp->getResults()[0], op.getOutput(),
        modeAttr);
    rewriter.replaceOp(op, castToDst);
    return success();
  }
};

struct NormalizeIsNanOp : public OpRewritePattern<hfusion::IsNanOp> {
public:
  using OpRewritePattern<hfusion::IsNanOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::IsNanOp op,
                                PatternRewriter &rewriter) const override {
    Value input = op.getInput();
    Type elemType = getElementTypeOrSelf(input.getType());
    if (!elemType.isF16() && !elemType.isBF16() && !elemType.isF32()) {
      return failure();
    }

    auto loc = op->getLoc();
    auto *itselfCmp = createCmpOp(rewriter, loc, op.getInput(), op.getInput(),
                                  CompareFn::vne);
    rewriter.replaceOp(op, itselfCmp);

    return success();
  }
};

/// Normalize tanh(x)=(exp(x)-exp(-x))/(exp(x)+exp(-x))
///                  =(exp(2x)-1)/(exp(2x)+1)
///                  =(exp(2x')-1)/(exp(2x')+1),
/// where x' = clip(x, [-8.8, 8.8]), so the epison error of tanh(x') <= 1e-8
struct NormalizeTanhOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    if (op.getFun() != hfusion::UnaryFn::tanh) {
      return failure();
    }

    if (!getElementTypeOrSelf(op.getType(0)).isF16() &&
        !getElementTypeOrSelf(op.getType(0)).isF32()) {
      return failure();
    }

    Value input = op.getDpsInputs()[0];
    auto elementType = getElementTypeOrSelf(input);
    if (elementType.isF16()) {
      // for high precision, cast src to fp32 and compute and then cast it back
      // TODO: remove cast after enable automatical high precision computing
      input = hfusion::castTo(rewriter, input, rewriter.getF32Type(),
                              hfusion::RoundMode::ROUND);
    }
    auto loc = op->getLoc();
    // step 1: When x's value is too large, exp(2x) will be overflow.
    // So clip it to [-8.8, 8.8], the epison is ie-8.
    auto clipedInput = ClipInput(rewriter, loc, input, 8.8, -8.8);

    // step 2.1: y = exp(2x)
    auto targetType = getElementTypeOrSelf(input);
    auto constTwo = rewriter.create<arith::ConstantOp>(
        loc, targetType, rewriter.getFloatAttr(rewriter.getF32Type(), 2.0));

    Value mulInit = utils::createEmptyOp(rewriter, loc, input);
    auto mulOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{clipedInput, constTwo->getResults()[0]}, mulInit);

    auto expOp = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                        linalg::UnaryFn, linalg::UnaryFnAttr>(
        rewriter, loc, linalg::UnaryFn::exp, mulOp->getResults()[0], mulInit);

    // step 2.2: numer = exp(2x) - 1
    auto constMinusOne = rewriter.create<arith::ConstantOp>(
        loc, targetType, rewriter.getFloatAttr(rewriter.getF32Type(), -1.0));
    Value numerInit = utils::createEmptyOp(rewriter, loc, input);
    auto numerRes =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add,
            ValueRange{expOp->getResults()[0], constMinusOne->getResults()[0]},
            numerInit);

    // step 2.3: demon = exp(2x) + 1
    auto constPosOne = rewriter.create<arith::ConstantOp>(
        loc, targetType, rewriter.getFloatAttr(rewriter.getF32Type(), 1.0));
    Value demonInit = utils::createEmptyOp(rewriter, loc, input);
    auto demonRes =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add,
            ValueRange{expOp->getResults()[0], constPosOne->getResults()[0]},
            demonInit);

    // step 2.4: tanh(x) = numer / demon
    Value res =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::div,
            ValueRange{numerRes->getResults()[0], demonRes->getResults()[0]},
            numerInit)
            ->getResult(0);

    if (elementType.isF16()) {
      // TODO: remove cast after enable automatical high precision computing
      res = hfusion::castTo(rewriter, res, rewriter.getF16Type(),
                            hfusion::RoundMode::ROUND);
    }
    rewriter.replaceOp(op, res);
    return success();
  }
};

/// Convert dense tensor/memref with only 1 element to scalar.
static std::optional<Value>
getScalarFromConstantOp(PatternRewriter &rewriter, Location loc,
                        arith::ConstantOp constant) {
  auto denseAttr = dyn_cast<DenseIntOrFPElementsAttr>(constant.getValue());
  if (!denseAttr) {
    return std::nullopt;
  }

  auto elemType = denseAttr.getElementType();
  if (!elemType.isIntOrIndexOrFloat()) {
    return std::nullopt;
  }

  TypedAttr typedAttr =
      elemType.isIntOrIndex()
          ? (TypedAttr)*denseAttr.getValues<IntegerAttr>().begin()
          : (TypedAttr)*denseAttr.getValues<FloatAttr>().begin();

  return rewriter.create<arith::ConstantOp>(loc, elemType, typedAttr);
}

/// Convert dense tensor/memref with only 1 element to scalar.
static std::optional<Value>
singleElemDenseTensorToScalar(Value operand, PatternRewriter &rewriter) {
  auto constantOp = operand.getDefiningOp<arith::ConstantOp>();
  if (!constantOp)
    return std::nullopt;

  auto shapedType = dyn_cast<ShapedType>(constantOp.getType());
  if (!shapedType)
    return std::nullopt;

  auto shape = shapedType.getShape();
  if (shape.size() > 1 || (!shape.empty() && shape[0] > 1))
    return std::nullopt;

  return getScalarFromConstantOp(rewriter, operand.getLoc(), constantOp);
}

template <typename OpType>
struct NormalizeScalarLikeTensorOp : public OpRewritePattern<OpType> {
public:
  using OpRewritePattern<OpType>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpType op,
                                PatternRewriter &rewriter) const override {
    bool isConverted = false;
    SmallVector<Value> inputsNew;
    for (auto inp : op.getInputs()) {
      auto inpNew = singleElemDenseTensorToScalar(inp, rewriter);
      if (inpNew.has_value()) {
        inputsNew.push_back(*inpNew);
        isConverted = true;
      } else {
        inputsNew.push_back(inp);
      }
    }

    SmallVector<Value> outputsNew;
    for (auto out : op.getOutputs()) {
      auto outNew = singleElemDenseTensorToScalar(out, rewriter);
      if (outNew.has_value()) {
        outputsNew.push_back(*outNew);
        isConverted = true;
      } else {
        outputsNew.push_back(out);
      }
    }

    if (!isConverted)
      return failure();

    IRMapping mapper;
    mapper.map(op.getInputs(), ValueRange(inputsNew));
    mapper.map(op.getOutputs(), ValueRange(outputsNew));

    Operation *clonedOp = rewriter.clone(*op, mapper);
    rewriter.replaceOp(op, clonedOp);
    return success();
  }
};

/// Convert linalg.broadcast to linalg.fill if input operand only has one elem.
struct NormalizeScalarLikeTensorLinalgBrcOp
    : public OpRewritePattern<linalg::BroadcastOp> {
public:
  using OpRewritePattern<linalg::BroadcastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::BroadcastOp op,
                                PatternRewriter &rewriter) const override {
    auto optInpNew = singleElemDenseTensorToScalar(op.getInput(), rewriter);
    if (!optInpNew.has_value())
      return failure();

    auto fillOp = rewriter.create<linalg::FillOp>(
        op->getLoc(), ValueRange(*optInpNew), op.getInit());
    rewriter.replaceOp(op, fillOp);
    return success();
  }
};

/// Unsigned integer compare predicates and their signed counterparts. The
/// unsigned predicates have no floating point lowering at all (buildCompareFn
/// in HFusionOps.cpp calls llvm::report_fatal_error on them), so they must be
/// replaced whenever the operands are promoted to a floating point type. Shared
/// by the i1 and the i8/i32 compare normalization below.
static DenseMap<hfusion::CompareFn, hfusion::CompareFn> cmpFnMap = {
    {hfusion::CompareFn::vule, hfusion::CompareFn::vle},
    {hfusion::CompareFn::vult, hfusion::CompareFn::vlt},
    {hfusion::CompareFn::vuge, hfusion::CompareFn::vge},
    {hfusion::CompareFn::vugt, hfusion::CompareFn::vgt},
};

/// normalize int32 compare op, Supports lt, le, gt, ge.
///   a >= b  <==>  max(a, b) == a
///   a <= b  <==>  max(a, b) == b
///   a > b   <==>  max(a, b) != b
///   a < b   <==>  max(a, b) != a
static LogicalResult enableOptimizationIntCmp(CompareOp op,
                                              PatternRewriter &rewriter) {
  mlir::Location loc = op->getLoc();
  Value lhs = op.getInputs()[0];
  Value rhs = op.getInputs()[1];
  Type elemType = getElementTypeOrSelf(lhs.getType());
  hfusion::CompareFn cmpFn = op.getCompareFn();

  auto maxInit =
      utils::createEmptyOpWithTargetElemType(rewriter, loc, lhs, elemType);
  Value maxVal =
      hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                              linalg::BinaryFnAttr>(
          rewriter, loc, linalg::BinaryFn::max_signed, ValueRange{lhs, rhs},
          ValueRange(maxInit))
          ->getResult(0);

  // Map original compare logic to equality/inequality based on maxVal
  Value targetToCompare;
  hfusion::CompareFn eqOrNeFn;

  switch (cmpFn) {
  case hfusion::CompareFn::vlt:
    targetToCompare = lhs;
    eqOrNeFn = hfusion::CompareFn::vne;
    break;
  case hfusion::CompareFn::vle:
    targetToCompare = rhs;
    eqOrNeFn = hfusion::CompareFn::veq;
    break;
  case hfusion::CompareFn::vgt:
    targetToCompare = rhs;
    eqOrNeFn = hfusion::CompareFn::vne;
    break;
  case hfusion::CompareFn::vge:
    targetToCompare = lhs;
    eqOrNeFn = hfusion::CompareFn::veq;
    break;
  default:
    return rewriter.notifyMatchFailure(
        op, "Unsupported comparison function for optimization");
  }

  // finalRes = (maxVal ==/!= targetToCompare)
  Operation *finalResOp =
      createCmpOp(rewriter, loc, maxVal, targetToCompare, eqOrNeFn);
  rewriter.replaceOp(op, finalResOp);

  return success();
}

/// normalize i8/i32 CompareOp
///   i8 -> f16
///   i32 -> i64 (except vne and veq)
/// e.g.
///   hfusion.compare ins(%src1, %src2 : tensor<6x6xi32>, tensor<6x6xi32>)
/// is normalized to
///   %cast1 = hfusion.cast %src1 : tensor<6x6xi32> to tensor<6x6xi64>
///   %cast2 = hfusion.cast %src2 : tensor<6x6xi32> to tensor<6x6xi64>
///   hfusion.compare ins(%cast1, %cast2 : tensor<6x6xi64>, tensor<6x6xi64>)
struct NormalizeI8I32CmpOp : public OpRewritePattern<CompareOp> {
public:
  using OpRewritePattern<CompareOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CompareOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    Value lhs = op.getInputs()[0];
    Value rhs = op.getInputs()[1];
    Type lhsElemType = getElementTypeOrSelf(lhs.getType());
#ifndef NDEBUG
    Type rhsElemType = getElementTypeOrSelf(rhs.getType());
    assert(lhsElemType == rhsElemType && "lhs and rhs elemType mismatch");
#endif

    Type targetType = rewriter.getI64Type();
    hfusion::CompareFn cmpFn = op.getCompareFn();
    if (lhsElemType.isInteger(8)) {
      targetType = rewriter.getF16Type();
    } else if (lhsElemType.isInteger(32) && cmpFn != hfusion::CompareFn::vne &&
               cmpFn != hfusion::CompareFn::veq) {
      targetType = rewriter.getI64Type();
    } else {
      return failure();
    }

    hfusion::RoundMode rounding =
        utils::selectRoundMode<hfusion::RoundMode>(lhsElemType, targetType);

    Value castLhs, castRhs;
    if (lhsElemType.isInteger(32) && cmpFn != hfusion::CompareFn::vne &&
        cmpFn != hfusion::CompareFn::veq && !cmpFnMap.contains(cmpFn)) {
      return enableOptimizationIntCmp(op, rewriter);
    }

    if (cmpFnMap.contains(cmpFn)) {
      castLhs =
          hfusion::castTo(rewriter, lhs, targetType, rounding, std::nullopt,
                          true, hfusion::TypeFn::cast_unsigned);
      castRhs =
          hfusion::castTo(rewriter, rhs, targetType, rounding, std::nullopt,
                          true, hfusion::TypeFn::cast_unsigned);
      cmpFn = cmpFnMap[cmpFn];
    } else {
      castLhs = hfusion::castTo(rewriter, lhs, targetType, rounding);
      castRhs = hfusion::castTo(rewriter, rhs, targetType, rounding);
    }

    auto newCmpOp =
        createCmpOp(rewriter, op->getLoc(), castLhs, castRhs, cmpFn);
    rewriter.replaceOp(op, newCmpOp);
    return success();
  }
};

template <typename FuncType, typename FuncAttrType, typename OpType>
static NamedAttribute getOpFunAttr(OpType op, PatternRewriter &rewriter) {
  FuncType func = op.getFunAttr().getValue();
  auto attr = rewriter.getAttr<FuncAttrType>(func);
  auto funAttr = rewriter.getNamedAttr("fun", attr);
  return funAttr;
}

template <typename OpType,
          typename = std::enable_if<
              std::is_same_v<OpType, linalg::ElemwiseBinaryOp> ||
              std::is_same_v<OpType, linalg::ElemwiseUnaryOp> ||
              std::is_same_v<OpType, hfusion::ElemwiseBinaryOp> ||
              std::is_same_v<OpType, hfusion::ElemwiseUnaryOp> ||
              std::is_same_v<OpType, hfusion::SelectOp>>>
static SmallVector<NamedAttribute> getOpAttr(OpType op,
                                             PatternRewriter &rewriter) {
  if constexpr (std::is_same_v<OpType, linalg::ElemwiseBinaryOp>) {
    return {getOpFunAttr<linalg::BinaryFn, linalg::BinaryFnAttr>(op, rewriter)};
  } else if constexpr (std::is_same_v<OpType, linalg::ElemwiseUnaryOp>) {
    return {getOpFunAttr<linalg::UnaryFn, linalg::UnaryFnAttr>(op, rewriter)};
  } else if constexpr (std::is_same_v<OpType, hfusion::ElemwiseBinaryOp>) {
    return {
        getOpFunAttr<hfusion::BinaryFn, hfusion::BinaryFnAttr>(op, rewriter)};
  } else if constexpr (std::is_same_v<OpType, hfusion::ElemwiseUnaryOp>) {
    return {getOpFunAttr<hfusion::UnaryFn, hfusion::UnaryFnAttr>(op, rewriter)};
  } else if constexpr (std::is_same_v<OpType, hfusion::SelectOp>) {
    // no extra attrs
    return {};
  } else
    llvm::report_fatal_error("Unsupport Normalize OpType.");
}

static void replaceI1ResultsWithTargetType(const SmallVector<Value> &oldResults,
                                           const SmallVector<Value> &newResults,
                                           PatternRewriter &rewriter,
                                           bool enableOverflow = true) {
  assert(oldResults.size() == newResults.size() &&
         "result sizes mismatch when replace op results");
  for (const auto [idx, oldResult] : llvm::enumerate(oldResults)) {
    Value newResult = newResults[idx];
    if (!isI1ElemType(oldResult.getType())) {
      rewriter.replaceAllUsesWith(oldResult, newResult);
      continue;
    }

    Value castResult =
        castTo(rewriter, newResult, rewriter.getI1Type(),
               hfusion::RoundMode::TRUNC, std::nullopt, enableOverflow);
    rewriter.replaceAllUsesWith(oldResult, castResult);
  }
}

struct CastOptions {
  bool isUnsignedOp = false;
  bool enableOverflow = true;
};

static void replaceI8ResultsWithTargetType(const SmallVector<Value> &oldResults,
                                           const SmallVector<Value> &newResults,
                                           PatternRewriter &rewriter,
                                           bool enableOverflow = true,
                                           bool isUnsigned = false) {
  assert(oldResults.size() == newResults.size() &&
         "result sizes mismatch when replace op results");
  for (const auto [idx, oldResult] : llvm::enumerate(oldResults)) {
    Value newResult = newResults[idx];
    if (!isI8ElemType(oldResult.getType())) {
      rewriter.replaceAllUsesWith(oldResult, newResult);
      continue;
    }

    Value castResult =
        castTo(rewriter, newResult, rewriter.getI8Type(),
               hfusion::RoundMode::TRUNC, std::nullopt, enableOverflow,
               isUnsigned ? hfusion::TypeFn::cast_unsigned
                          : hfusion::TypeFn::cast_signed);
    rewriter.replaceAllUsesWith(oldResult, castResult);
  }
}

static void
replaceI16ResultsWithTargetType(const SmallVector<Value> &oldResults,
                                const SmallVector<Value> &newResults,
                                PatternRewriter &rewriter) {
  assert(oldResults.size() == newResults.size() &&
         "result sizes mismatch when replace op results");
  for (const auto [idx, oldResult] : llvm::enumerate(oldResults)) {
    Value newResult = newResults[idx];
    if (!isI16ElemType(oldResult.getType())) {
      rewriter.replaceAllUsesWith(oldResult, newResult);
      continue;
    }

    Value overflowResult =
        hfusion::OverflowProcess(rewriter, newResult, rewriter.getI16Type());
    Value castResult = castTo(rewriter, overflowResult, rewriter.getI16Type());
    rewriter.replaceAllUsesWith(oldResult, castResult);
  }
}

template <typename targetType,
          typename = std::enable_if<(std::is_same_v<bool, targetType> ||
                                     std::is_same_v<int8_t, targetType>)>>
static void replaceResultsWithTargetType(const SmallVector<Value> &oldResults,
                                         const SmallVector<Value> &newResults,
                                         PatternRewriter &rewriter,
                                         std::optional<CastOptions> castOpts) {
  if constexpr (std::is_same_v<bool, targetType>) {
    replaceI1ResultsWithTargetType(oldResults, newResults, rewriter);
  }
  if constexpr (std::is_same_v<int8_t, targetType>) {
    if (castOpts.has_value()) {
      auto opts = castOpts.value();
      replaceI8ResultsWithTargetType(oldResults, newResults, rewriter,
                                     opts.enableOverflow, opts.isUnsignedOp);
    } else {
      replaceI8ResultsWithTargetType(oldResults, newResults, rewriter);
    }
  }
}

static SmallVector<Value> normalizeF16ToF32(PatternRewriter &rewriter,
                                            const SmallVector<Value> &values) {
  SmallVector<Value> result;
  for (Value v : values) {
    if (!isF16ElemType(v.getType())) {
      result.push_back(v);
      continue;
    }
    Value castResult = castTo(rewriter, v, rewriter.getF32Type());
    result.push_back(castResult);
  }
  return result;
}

template <typename srcType, typename targetType,
          typename = std::enable_if<(std::is_same_v<targetType, Float16Type> ||
                                     std::is_same_v<targetType, Float32Type>)>>
SmallVector<Value> normalizeSrcToTargetType(
    PatternRewriter &rewriter, const SmallVector<Value> &values,
    hfusion::TypeFn castType = hfusion::TypeFn::cast_signed) {
  SmallVector<Value> result;
  for (Value v : values) {
    if (!isElemType<srcType>(v.getType())) {
      result.push_back(v);
      continue;
    }

    Type dstType = rewriter.getType<targetType>();
    Value castResult = castTo(rewriter, v, dstType, castType);
    result.push_back(castResult);
  }
  return result;
}

SmallVector<Value> normalizeSrcToTargetIntegerType(
    PatternRewriter &rewriter, const SmallVector<Value> &values,
    unsigned srcBitWidth, unsigned targetBitWidth, hfusion::TypeFn castType) {
  SmallVector<Value> result;
  for (Value v : values) {
    auto shapedType = mlir::dyn_cast<ShapedType>(v.getType());
    if (!shapedType || !shapedType.getElementType().isInteger(srcBitWidth)) {
      result.push_back(v);
      continue;
    }

    Type dstElemType = rewriter.getIntegerType(targetBitWidth);
    Value castResult = castTo(rewriter, v, dstElemType, castType);
    result.push_back(castResult);
  }
  return result;
}

static arith::CmpFPredicate
getCmpFloatPredicate(arith::CmpIPredicate predicate) {
  switch (predicate) {
  case arith::CmpIPredicate::eq:
    return arith::CmpFPredicate::OEQ;
  case arith::CmpIPredicate::ne:
    return arith::CmpFPredicate::ONE;
  case arith::CmpIPredicate::slt:
    return arith::CmpFPredicate::OLT;
  case arith::CmpIPredicate::sle:
    return arith::CmpFPredicate::OLE;
  case arith::CmpIPredicate::sgt:
    return arith::CmpFPredicate::OGT;
  case arith::CmpIPredicate::sge:
    return arith::CmpFPredicate::OGE;
  case arith::CmpIPredicate::ult:
    return arith::CmpFPredicate::OLT;
  case arith::CmpIPredicate::ule:
    return arith::CmpFPredicate::OLE;
  case arith::CmpIPredicate::ugt:
    return arith::CmpFPredicate::OGT;
  case arith::CmpIPredicate::uge:
    return arith::CmpFPredicate::OGE;
  }
  llvm::report_fatal_error("unexpected arith::CmpIPredicate");
}

static Operation *cloneArithOp(PatternRewriter &rewriter, Location loc,
                               Operation *bodyOp, IRMapping &mapper) {
  const DenseMap<Value, Value> &valueMap = mapper.getValueMap();
  Value oldLhs = bodyOp->getOperand(0);
  Value oldRhs = bodyOp->getOperand(1);
  Value lhs = valueMap.at(oldLhs);
  Value rhs = valueMap.at(oldRhs);
  if (isa<arith::AddFOp>(bodyOp) || isa<arith::AddIOp>(bodyOp)) {
    auto newAddf = rewriter.create<arith::AddFOp>(loc, lhs, rhs);
    return newAddf;
  }
  if (isa<arith::MulFOp>(bodyOp) || isa<arith::MulIOp>(bodyOp)) {
    auto newMulf = rewriter.create<arith::MulFOp>(loc, lhs, rhs);
    return newMulf;
  }
  if (isa<arith::SubFOp>(bodyOp) || isa<arith::SubIOp>(bodyOp)) {
    auto newSubf = rewriter.create<arith::SubFOp>(loc, lhs, rhs);
    return newSubf;
  }
  if (auto cmpi = dyn_cast<arith::CmpIOp>(bodyOp)) {
    auto pred = getCmpFloatPredicate(cmpi.getPredicate());
    auto cmpf = rewriter.create<arith::CmpFOp>(loc, pred, lhs, rhs);
    return cmpf;
  }
  if (auto cmpf = dyn_cast<arith::CmpFOp>(bodyOp)) {
    auto newCmpf =
        rewriter.create<arith::CmpFOp>(loc, cmpf.getPredicate(), lhs, rhs);
    return newCmpf;
  }
  if (isa<arith::DivFOp>(bodyOp) || isa<arith::DivSIOp>(bodyOp) ||
      isa<arith::DivUIOp>(bodyOp)) {
    auto newDivf = rewriter.create<arith::DivFOp>(loc, lhs, rhs);
    return newDivf;
  }
  if (isa<arith::MaximumFOp>(bodyOp) || isa<arith::MaxSIOp>(bodyOp) ||
      isa<arith::MaxUIOp>(bodyOp)) {
    auto newMaxf = rewriter.create<arith::MaximumFOp>(loc, lhs, rhs);
    return newMaxf;
  }
  if (isa<arith::MinimumFOp>(bodyOp) || isa<arith::MinSIOp>(bodyOp) ||
      isa<arith::MinUIOp>(bodyOp)) {
    auto newMinf = rewriter.create<arith::MinimumFOp>(loc, lhs, rhs);
    return newMinf;
  }
  llvm::report_fatal_error("unsupported body op to map");
}

static Operation *mapReduceBodyOpToFloat(PatternRewriter &rewriter,
                                         Location loc, Operation *bodyOp,
                                         Type srcType, IRMapping &mapper) {
  if (isa<linalg::YieldOp>(bodyOp)) {
    return rewriter.clone(*bodyOp, mapper);
  }
  if (auto select = dyn_cast<arith::SelectOp>(bodyOp)) {
    Value cond = mapper.lookup(select.getCondition());
    Value trueValue = mapper.lookup(select.getTrueValue());
    Value falseValue = mapper.lookup(select.getFalseValue());
    auto newSelect = rewriter.create<arith::SelectOp>(
        loc, trueValue.getType(), cond, trueValue, falseValue);
    return newSelect;
  }
  // simply clone op with no f16 or i8 operand
  assert(bodyOp->getNumOperands() == 2 && "only support binary arith op");
  Value oldLhs = bodyOp->getOperand(0);
  Value oldRhs = bodyOp->getOperand(1);
  if (srcType == rewriter.getI8Type() && !isI8ElemType(oldLhs.getType()) &&
      !isI8ElemType(oldRhs.getType())) {
    return rewriter.clone(*bodyOp, mapper);
  }
  if (srcType == rewriter.getF16Type() && !isF16ElemType(oldLhs.getType()) &&
      !isF16ElemType(oldRhs.getType())) {
    return rewriter.clone(*bodyOp, mapper);
  }

  // convert arith op from srcType to targetType
  return cloneArithOp(rewriter, loc, bodyOp, mapper);
}

static Operation *createNewReduceOp(linalg::ReduceOp op,
                                    PatternRewriter &rewriter, Type srcType,
                                    Type targetType,
                                    SmallVector<Value> &newInputs,
                                    SmallVector<Value> &newInits) {
  bool isF16ToF32 = false;
  if (targetType == rewriter.getF32Type() && srcType == rewriter.getF16Type()) {
    isF16ToF32 = true;
  }

  IRMapping mapper;
  for (const auto &[idx, operand] : llvm::enumerate(op.getInputs())) {
    mapper.map(operand, newInputs[idx]);
  }
  for (const auto &[idx, operand] : llvm::enumerate(op.getInits())) {
    mapper.map(operand, newInits[idx]);
  }

  Operation *newOp = rewriter.cloneWithoutRegions(*op, mapper);
  // change f16 result types to targetType
  for (const auto &[idx, res] : llvm::enumerate(op->getResults())) {
    ShapedType shapedType = dyn_cast_or_null<ShapedType>(res.getType());
    bool isTargetType =
        isF16ToF32 ? isF16ElemType(shapedType) : isI8ElemType(shapedType);
    if (!shapedType || !isTargetType) {
      continue;
    }
    auto srcShapedType = shapedType.clone(targetType);
    newOp->getResult(idx).setType(srcShapedType);
  }

  // create reduce op inner region with srcType changed to targetType
  Region &newRegion = newOp->getRegions().front();
  Block *newBlock = rewriter.createBlock(&newRegion);
  rewriter.setInsertionPointToStart(newBlock);

  Block *block = &op.getRegion().front();
  for (BlockArgument bbArg : block->getArguments()) {
    // change op region block srcType arg using targetType
    Type argType = bbArg.getType();
    bool isSrcType = isF16ToF32 ? argType.isF16() : argType.isInteger(8);
    Type newArgType = (isSrcType ? targetType : argType);
    mapper.map(bbArg, newBlock->addArgument(newArgType, bbArg.getLoc()));
  }

  Location loc = newRegion.getLoc();
  for (Operation &bodyOp : *block) {
    // change op within region to targetType.
    Operation *newBodyOp =
        mapReduceBodyOpToFloat(rewriter, loc, &bodyOp, srcType, mapper);
    mapper.map(bodyOp.getResults(), newBodyOp->getResults());
  }
  rewriter.setInsertionPointAfter(newOp);
  return newOp;
}

static DenseSet<linalg::BinaryFn> unsignedLinalgBinFnSet = {
    linalg::BinaryFn::max_unsigned,
    linalg::BinaryFn::min_unsigned,
};
static DenseSet<linalg::BinaryFn> disableOverflowLinalgBinFnSet = {
    linalg::BinaryFn::max_unsigned,
    linalg::BinaryFn::min_unsigned,
};

template <typename OpType>
std::optional<CastOptions> getCastOptsForUint8(OpType op) {
  struct CastOptions castOpts;
  if constexpr (std::is_same_v<OpType, linalg::ElemwiseBinaryOp>) {
    // some ops' signed info can be determined by func
    auto binOp = cast<linalg::ElemwiseBinaryOp>(op);
    linalg::BinaryFn func = binOp.getFun();
    if (unsignedLinalgBinFnSet.contains(func)) {
      castOpts.isUnsignedOp = true;
    }
    if (disableOverflowLinalgBinFnSet.contains(func)) {
      castOpts.enableOverflow = false;
    }
    return castOpts;
  }

  return std::nullopt;
}

template <typename ElemType>
SmallVector<Value> normalizeToTargetType(PatternRewriter &rewriter,
                                         const SmallVector<Value> &values,
                                         Type targetType,
                                         std::optional<CastOptions> castOpts) {
  SmallVector<Value> result;
  for (Value v : values) {
    if (!isElemType<ElemType>(v.getType())) {
      result.push_back(v);
      continue;
    }
    Value castResult =
        castTo(rewriter, v, targetType,
               castOpts.has_value() && castOpts.value().isUnsignedOp
                   ? hfusion::TypeFn::cast_unsigned
                   : hfusion::TypeFn::cast_signed);
    result.push_back(castResult);
  }
  return result;
}

template <typename ElemType, typename OpType>
struct NormalizeToTargetType : public OpRewritePattern<OpType> {
public:
  using OpRewritePattern<OpType>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpType op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    if (!hasElemType<ElemType>(op.getInputs()) &&
        !hasElemType<ElemType>(op.getOutputs())) {
      return failure();
    }

    if (isSupportOperand<ElemType>(op)) {
      return failure();
    }

    bool computeByF16 = shoudComputeByF16(op);
    bool computeByF32 = shoudComputeByF32(op);
    if (!computeByF16 && !computeByF32) {
      return failure();
    }

    auto castOpts = getCastOptsForUint8(op);

    Type targetType;
    if (computeByF16) {
      targetType = rewriter.getF16Type();
    } else if (computeByF32) {
      targetType = rewriter.getF32Type();
    } else {
      llvm::report_fatal_error("Unsupported Op.");
    }
    SmallVector<Value> newInputs = normalizeToTargetType<ElemType>(
        rewriter, op.getInputs(), targetType, castOpts);
    SmallVector<Value> newOutputs = normalizeToTargetType<ElemType>(
        rewriter, op.getOutputs(), targetType, castOpts);
    Operation *newOp = createBodyOp(op, newInputs, newOutputs, rewriter);
    if (std::is_same_v<OpType, hfusion::SelectOp>) {
      replaceI8ResultsWithTargetType(op->getResults(), newOp->getResults(),
                                     rewriter, false);
    } else {
      // TODO: set argument enableOverflow = false inside for all non-arithmatic
      // op type
      replaceResultsWithTargetType<ElemType>(
          op->getResults(), newOp->getResults(), rewriter, castOpts);
    }
    return success();
  }

private:
  template <
      typename OpElemType,
      typename std::enable_if_t<!std::is_same_v<OpElemType, int8_t>, int> = 0>
  bool isSupportOperand(OpType op) const {
    return false;
  }

  template <
      typename OpElemType,
      typename std::enable_if_t<std::is_same_v<OpElemType, int8_t>, int> = 0>
  bool isSupportOperand(OpType op) const {
    if constexpr (std::is_same_v<OpType, linalg::FillOp> ||
                  std::is_same_v<OpType, linalg::BroadcastOp> ||
                  std::is_same_v<OpType, linalg::CopyOp> ||
                  std::is_same_v<OpType, hfusion::CastOp>) {
      return true;
    }

    if constexpr (std::is_same_v<OpType, hfusion::SelectOp>) {
      return false;
    }

    if constexpr (std::is_same_v<OpType, linalg::ElemwiseUnaryOp> ||
                  std::is_same_v<OpType, linalg::ElemwiseBinaryOp>) {
      // no linalg elemwise unary/binary op support i8
      return false;
    }

    if constexpr (std::is_same_v<OpType, hfusion::ElemwiseUnaryOp>) {
      // only part of hfusion elemwise unary op support i8
      auto unaryOp = cast<hfusion::ElemwiseUnaryOp>(op);
      hfusion::UnaryFn func = unaryOp.getFun();
      static DenseSet<hfusion::UnaryFn> unarySet = {hfusion::UnaryFn::vnot};
      return unarySet.contains(func);
    }

    if constexpr (std::is_same_v<OpType, hfusion::ElemwiseBinaryOp>) {
      // only part of hfusion elemwise binary op support both i8
      auto binOp = cast<hfusion::ElemwiseBinaryOp>(op);
      hfusion::BinaryFn func = binOp.getFun();
      // bit operation can support b8 operand
      static DenseSet<hfusion::BinaryFn> binarySet = {hfusion::BinaryFn::vor,
                                                      hfusion::BinaryFn::vand,
                                                      hfusion::BinaryFn::vxor};
      return binarySet.contains(func);
    }
    return false;
  }

  bool shoudComputeByF16(OpType op) const {
    if constexpr (std::is_same_v<OpType, hfusion::ElemwiseBinaryOp>) {
      auto binOp = cast<hfusion::ElemwiseBinaryOp>(op);
      hfusion::BinaryFn func = binOp.getFun();
      // can compute on i8 directly and no need cast to f16
      static DenseSet<hfusion::BinaryFn> binarySet = {
          // can compute on i8 directly and no need cast to f16
          hfusion::BinaryFn::shli, hfusion::BinaryFn::shrsi,
          hfusion::BinaryFn::shrui,
          // should compute on f32 for high precision and change to use float
          // ops to compute f32 data
          hfusion::BinaryFn::ceildivsi, hfusion::BinaryFn::floordivsi,
          hfusion::BinaryFn::ceildivui, hfusion::BinaryFn::mod,
          hfusion::BinaryFn::modui};
      return !binarySet.contains(func);
    } else if constexpr (std::is_same_v<OpType, linalg::ElemwiseBinaryOp>) {
      auto binOp = cast<linalg::ElemwiseBinaryOp>(op);
      linalg::BinaryFn func = binOp.getFun();
      // should compute on f32 for high precision
      static DenseSet<linalg::BinaryFn> binarySet = {
          linalg::BinaryFn::mul, linalg::BinaryFn::div_unsigned,
          linalg::BinaryFn::div, linalg::BinaryFn::add, linalg::BinaryFn::sub};
      return !binarySet.contains(func);
    }
    return true;
  }

  bool shoudComputeByF32(OpType op) const {
    if constexpr (std::is_same_v<OpType, hfusion::ElemwiseBinaryOp>) {
      auto binOp = cast<hfusion::ElemwiseBinaryOp>(op);
      hfusion::BinaryFn func = binOp.getFun();
      static DenseSet<hfusion::BinaryFn> binarySet = {hfusion::BinaryFn::mod,
                                                      hfusion::BinaryFn::modui};
      return binarySet.contains(func);
    } else if constexpr (std::is_same_v<OpType, linalg::ElemwiseBinaryOp>) {
      auto binOp = cast<linalg::ElemwiseBinaryOp>(op);
      linalg::BinaryFn func = binOp.getFun();
      static DenseSet<linalg::BinaryFn> binarySet = {
          linalg::BinaryFn::mul, linalg::BinaryFn::add, linalg::BinaryFn::sub};
      return binarySet.contains(func);
    }
    return false;
  }

  Operation *createBodyOp(OpType op, SmallVector<Value> &newInputs,
                          SmallVector<Value> &newOutputs,
                          PatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    SmallVector<NamedAttribute> attrs = getOpAttr(op, rewriter);
    if constexpr (std::is_same_v<OpType, hfusion::SelectOp> ||
                  std::is_same_v<OpType, linalg::ElemwiseUnaryOp> ||
                  std::is_same_v<OpType, hfusion::ElemwiseBinaryOp>) {
      // no attr needs to be changed
      return rewriter.create<OpType>(loc, ValueRange{newInputs},
                                     ValueRange{newOutputs}, attrs);
    }

    if constexpr (std::is_same_v<OpType, linalg::ElemwiseBinaryOp>) {
      static DenseMap<linalg::BinaryFn, hfusion::BinaryFn> binAttrMap = {
          {linalg::BinaryFn::max_unsigned, hfusion::BinaryFn::maxf},
          {linalg::BinaryFn::max_signed, hfusion::BinaryFn::maxf},
          {linalg::BinaryFn::min_unsigned, hfusion::BinaryFn::minf},
          {linalg::BinaryFn::min_signed, hfusion::BinaryFn::minf},
      };
      auto binOp = cast<linalg::ElemwiseBinaryOp>(op);
      linalg::BinaryFn linalgFn = binOp.getFunAttr().getValue();
      if (binAttrMap.contains(linalgFn)) {
        // convert linalg binary op to hfusion
        hfusion::BinaryFn hfusionFn = binAttrMap[linalgFn];
        return hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp,
                                       hfusion::BinaryFn,
                                       hfusion::BinaryFnAttr>(
            rewriter, loc, hfusionFn, ValueRange{newInputs},
            ValueRange{newOutputs});
      }
      // other linalg elemwise binary op can be created using origin attr
      return rewriter.create<linalg::ElemwiseBinaryOp>(
          loc, ValueRange{newInputs}, ValueRange{newOutputs}, attrs);
    }

    if constexpr (std::is_same_v<OpType, hfusion::ElemwiseUnaryOp>) {
      auto unaryOp = cast<hfusion::ElemwiseUnaryOp>(op);
      hfusion::UnaryFn unaryFn = unaryOp.getFun();
      if (unaryFn == hfusion::UnaryFn::absi) {
        // convert hfusion absi to linalg abs op
        return hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                      linalg::UnaryFnAttr>(
            rewriter, loc, linalg::UnaryFn::abs, ValueRange{newInputs},
            ValueRange(newOutputs));
      }
      // other hfusion elemwise binary op can be created using origin attr
      return rewriter.create<hfusion::ElemwiseUnaryOp>(
          loc, ValueRange{newInputs}, ValueRange{newOutputs}, attrs);
    }
    llvm::report_fatal_error("Unsupport OpType to create with F16 operand.");
  }
};

template <typename OpType>
struct NormalizeF16ToF32Type : public OpRewritePattern<OpType> {
public:
  using OpRewritePattern<OpType>::OpRewritePattern;

  LogicalResult matchAndRewrite(OpType op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    SmallVector<Value> inputs = op.getInputs();
    if (!hasF16ElemType(inputs) || !shouldComputeByF32(op)) {
      return failure();
    }

    normalizeOpF16ToF32(rewriter, op);
    return success();
  }

private:
  void normalizeOpF16ToF32(PatternRewriter &rewriter, OpType op) const {
    SmallVector<Value> inputs = op.getInputs();
    SmallVector<Value> outputs = op.getOutputs();

    SmallVector<Value> newInputs = normalizeF16ToF32(rewriter, inputs);
    SmallVector<Value> newOutputs = normalizeF16ToF32(rewriter, outputs);

    SmallVector<NamedAttribute> attrs = getOpAttr(op, rewriter);
    Operation *newOp = rewriter.create<OpType>(
        op.getLoc(), ValueRange{newInputs}, ValueRange{newOutputs}, attrs);
    Value castResult =
        castTo(rewriter, newOp->getResults()[0], rewriter.getF16Type());
    rewriter.replaceAllUsesWith(op->getResults()[0], castResult);
  }

  bool shouldComputeByF32(OpType op) const {
    // cast f32 to compute for high precision
    // linalg unaryFn op set
    if (std::is_same_v<OpType, linalg::ElemwiseUnaryOp>) {
      static DenseSet<linalg::UnaryFn> linalgUnarySet = {linalg::UnaryFn::log};
      if (auto unaryOp = cast<linalg::ElemwiseUnaryOp>(op)) {
        linalg::UnaryFn unaryFn = unaryOp.getFun();
        if (linalgUnarySet.contains(unaryFn)) {
          return true;
        }
      }
    }

    // hfusion binaryFn op set
    if (std::is_same_v<OpType, hfusion::ElemwiseBinaryOp>) {
      static DenseSet<hfusion::BinaryFn> hfusionBinarySet = {
          hfusion::BinaryFn::powf};
      if (auto binaryOp = cast<hfusion::ElemwiseBinaryOp>(op)) {
        hfusion::BinaryFn binaryFn = binaryOp.getFun();
        if (hfusionBinarySet.contains(binaryFn)) {
          return true;
        }
      }
    }

    // hfusion unaryFn op set
    if (std::is_same_v<OpType, hfusion::ElemwiseUnaryOp>) {
      static DenseSet<hfusion::UnaryFn> hfusionUnarySet = {
          hfusion::UnaryFn::rsqrt};
      if (auto unaryOp = cast<hfusion::ElemwiseUnaryOp>(op)) {
        hfusion::UnaryFn unaryFn = unaryOp.getFun();
        if (hfusionUnarySet.contains(unaryFn)) {
          return true;
        }
      }
    }
    return false;
  }
};

template <typename CumOpType>
struct NormalizeCumOpF16ToF32Type : public OpRewritePattern<CumOpType> {
public:
  using OpRewritePattern<CumOpType>::OpRewritePattern;

  LogicalResult matchAndRewrite(CumOpType op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> inputs = {op.getInput()};
    SmallVector<Value> outputs = {op.getOutput()};
    if ((!hasF16ElemType(inputs) && !hasF16ElemType(outputs)) ||
        !(std::is_same_v<CumOpType, hfusion::CumsumOp> ||
          std::is_same_v<CumOpType, hfusion::CumprodOp>)) {
      return failure();
    }
    auto newInputs = normalizeF16ToF32(rewriter, inputs);
    auto newOutputs = normalizeF16ToF32(rewriter, outputs);
    Operation *newOp = rewriter.create<CumOpType>(
        op.getLoc(), TypeRange{newOutputs}, newInputs[0], op.getCumDims(),
        op.getReverse());
    Value castResult =
        castTo(rewriter, newOp->getResults()[0], rewriter.getF16Type());
    rewriter.replaceAllUsesWith(op->getResults()[0], castResult);
    return success();
  }
};

template <>
struct NormalizeToTargetType<bool, linalg::ReduceOp>
    : public OpRewritePattern<linalg::ReduceOp> {
public:
  using OpRewritePattern<linalg::ReduceOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();

    SmallVector<Value> inputs = op.getInputs();
    SmallVector<Value> inits = op.getInits();
    if (!hasI1ElemType(inputs) && !hasI1ElemType(inits))
      return failure();
    Block &body = op.getCombiner().front();
    auto yieldOp = dyn_cast<linalg::YieldOp>(body.getTerminator());
    Operation *bodyOp = yieldOp.getValues()[0].getDefiningOp();
    if (isa<arith::AddIOp>(bodyOp)) {
      // i1 addition wraps modulo 2, which is equivalent to xor.
      replaceBinary<arith::XOrIOp>(bodyOp, rewriter);
      return success();
    }
    if (isa<arith::MaxUIOp, arith::MaxSIOp>(bodyOp)) {
      // Boolean max is equivalent to or.
      replaceBinary<arith::OrIOp>(bodyOp, rewriter);
      return success();
    }
    if (isa<arith::MulIOp, arith::MinUIOp, arith::MinSIOp>(bodyOp)) {
      // As it is a bool, `mul` and `min` can be converted into `and`.
      replaceBinary<arith::AndIOp>(bodyOp, rewriter);
      return success();
    }
    return failure();
  }

private:
  template <typename targetType>
  void replaceBinary(Operation *op, PatternRewriter &rewriter) const {
    if (op == nullptr) {
      return;
    }
    PatternRewriter::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(op->getBlock());
    auto targetOp = rewriter.create<targetType>(op->getLoc(), op->getOperand(0),
                                                op->getOperand(1));
    rewriter.modifyOpInPlace(op, [&]() { op->replaceAllUsesWith(targetOp); });
  }
};

/// Normalize an i1 XOR reduction to i16 because A3 reduction templates do not
/// provide bool specializations.
struct NormalizeReduceXorI1ToI16 : public OpRewritePattern<linalg::ReduceOp> {
public:
  using OpRewritePattern<linalg::ReduceOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics() || op.getInputs().size() != 1 ||
        op.getInits().size() != 1 || op->getNumResults() != 1)
      return failure();

    auto inputType = dyn_cast<RankedTensorType>(op.getInputs()[0].getType());
    auto initType = dyn_cast<RankedTensorType>(op.getInits()[0].getType());
    if (!inputType || !initType ||
        !inputType.getElementType().isInteger(1) ||
        !initType.getElementType().isInteger(1))
      return failure();

    Block &body = op.getCombiner().front();
    auto yieldOp = dyn_cast<linalg::YieldOp>(body.getTerminator());
    if (!yieldOp || yieldOp.getValues().size() != 1 ||
        body.getNumArguments() != 2 ||
        std::distance(body.begin(), body.end()) != 2)
      return failure();

    auto xorOp = dyn_cast_or_null<arith::XOrIOp>(
        yieldOp.getValues()[0].getDefiningOp());
    if (!xorOp)
      return failure();

    Value arg0 = body.getArgument(0);
    Value arg1 = body.getArgument(1);
    if (!((xorOp.getLhs() == arg0 && xorOp.getRhs() == arg1) ||
          (xorOp.getLhs() == arg1 && xorOp.getRhs() == arg0)))
      return failure();

    Location loc = op.getLoc();
    Type i16Type = rewriter.getI16Type();
    Value inputI16 = castTo(rewriter, op.getInputs()[0], i16Type);
    Value initI16 = castTo(rewriter, op.getInits()[0], i16Type);

    IRMapping mapper;
    mapper.map(op.getInputs()[0], inputI16);
    mapper.map(op.getInits()[0], initI16);
    Operation *newOp = rewriter.cloneWithoutRegions(*op, mapper);
    newOp->getResult(0).setType(initType.clone(i16Type));

    Region &newRegion = newOp->getRegion(0);
    Block *newBody = rewriter.createBlock(&newRegion);
    BlockArgument lhs = newBody->addArgument(i16Type, loc);
    BlockArgument rhs = newBody->addArgument(i16Type, loc);
    rewriter.setInsertionPointToStart(newBody);
    Value xorResult = rewriter.create<arith::XOrIOp>(loc, lhs, rhs);
    rewriter.create<linalg::YieldOp>(loc, xorResult);

    rewriter.setInsertionPointAfter(newOp);
    Value castBack = castTo(rewriter, newOp->getResult(0), rewriter.getI1Type());
    rewriter.replaceOp(op, castBack);
    return success();
  }
};

template <>
struct NormalizeToTargetType<bool, tensor::ConcatOp>
    : public OpRewritePattern<tensor::ConcatOp> {
public:
  using OpRewritePattern<tensor::ConcatOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ConcatOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> inputs = op.getInputs();
    SmallVector<Value> inits = op->getResults();
    if (!hasI1ElemType(inputs) && !hasI1ElemType(inits))
      return failure();

    auto newInputs =
        normalizeSrcToTargetType<bool, Float16Type>(rewriter, inputs);
    auto newOp = rewriter.create<tensor::ConcatOp>(op.getLoc(), op.getDim(),
                                                   ValueRange(newInputs));
    replaceI1ResultsWithTargetType({op.getResult()}, {newOp.getResult()},
                                   rewriter,
                                   /*enableOverflow*/ false);

    return success();
  }
};

// Copy operation is simulated by i16 (2 bytes each).
// Hardware requires 32-byte alignment, which translates to 16 consecutive i16
// elements.
static bool needToTransform(Value src, int64_t stride0) {
  auto type = mlir::cast<RankedTensorType>(src.getType());
  auto inType = getElementTypeOrSelf(src.getType());
  int64_t srcBitWidth = inType.getIntOrFloatBitWidth();

  if (type.getRank() > 1) {
    return true;
  }
  int64_t num = type.getDimSize(0);
  // 32 bytes -> 256 bits
  int alignment = 256 / srcBitWidth;

  // Require: misalignment with 32 bytes (i.e., num not multiple of 16) or
  // stride[0] not equal to 1
  return ((num % alignment) != 0) || (stride0 != 1);
}

// Rewrite pattern to normalize tensor.insert_slice operations with bool (i1)
// element type Converts bool source/dest to f16 type to enable NPU hardware
// acceleration
template <>
struct NormalizeToTargetType<bool, tensor::InsertSliceOp>
    : public OpRewritePattern<tensor::InsertSliceOp> {
public:
  using OpRewritePattern<tensor::InsertSliceOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::InsertSliceOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> tensors = {op.getSource(), op.getDest()};
    // Check if both tensors have i1 (boolean) element type
    // If not, skip this pattern
    if (!hasI1ElemType(tensors) ||
        !needToTransform(op.getSource(), op.getStaticStrides()[0]))
      return failure();

    SmallVector<Value> newTensors =
        normalizeSrcToTargetType<bool, Float16Type>(rewriter, tensors);
    auto newOp = rewriter.create<tensor::InsertSliceOp>(
        op.getLoc(), newTensors[0], newTensors[1], op.getMixedOffsets(),
        op.getMixedSizes(), op.getMixedStrides());
    // Replace the original bool result with the new f16 result
    replaceI1ResultsWithTargetType({op.getResult()}, {newOp.getResult()},
                                   rewriter,
                                   /*enableOverflow*/ false);
    return success();
  }
};

// Rewrite pattern to normalize tensor.insert_slice operations with int8 element
// type Converts int8 source/dest to f16 type for better NPU compatibility
template <>
struct NormalizeToTargetType<int8_t, tensor::InsertSliceOp>
    : public OpRewritePattern<tensor::InsertSliceOp> {
public:
  using OpRewritePattern<tensor::InsertSliceOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::InsertSliceOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> tensors = {op.getSource(), op.getDest()};
    // Check if both tensors have i8 (int8) element type
    // If not, skip this pattern
    if (!hasI8ElemType(tensors) ||
        !needToTransform(op.getSource(), op.getStaticStrides()[0]))
      return failure();

    SmallVector<Value> newTensors =
        normalizeSrcToTargetType<int8_t, Float16Type>(rewriter, tensors);
    auto newOp = rewriter.create<tensor::InsertSliceOp>(
        op.getLoc(), newTensors[0], newTensors[1], op.getMixedOffsets(),
        op.getMixedSizes(), op.getMixedStrides());
    // Replace the original int8 result with the new f16 result
    replaceI8ResultsWithTargetType({op.getResult()}, {newOp.getResult()},
                                   rewriter,
                                   /*enableOverflow*/ false);
    return success();
  }
};

template <>
struct NormalizeToTargetType<bool, CompareOp>
    : public OpRewritePattern<CompareOp> {
public:
  using OpRewritePattern<CompareOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CompareOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> inputs = op.getInputs();
    if (!hasI1ElemType(inputs))
      return failure();

    auto newInputs =
        normalizeSrcToTargetType<bool, Float16Type>(rewriter, inputs);
    Value newLhs = newInputs[0];
    Value newRhs = newInputs[1];
    // The operands were just normalized to f16, which cannot express the
    // unsigned integer predicates. i1 only holds 0/1, so the signed predicate
    // is equivalent.
    hfusion::CompareFn cmpFn = op.getCompareFn();
    if (auto it = cmpFnMap.find(cmpFn); it != cmpFnMap.end())
      cmpFn = it->second;
    auto *newOp = createCmpOp(rewriter, op->getLoc(), newLhs, newRhs, cmpFn);
    rewriter.replaceOp(op, newOp);

    return success();
  }
};

// If operand1 and operand2 are of type I1 cast them to I16 to avoid unsupported
// I1 for hivm.hir.vsel
template <>
struct NormalizeToTargetType<bool, SelectOp>
    : public OpRewritePattern<SelectOp> {
public:
  using OpRewritePattern<SelectOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SelectOp op,
                                PatternRewriter &rewriter) const override {

    SmallVector<Value> inputs = op.getInputs();
    Value operand0 = inputs[0];
    Value operand1 = inputs[1];
    Value operand2 = inputs[2];
    if (!isI1ElemType(operand1.getType()) ||
        !isI1ElemType(operand2.getType())) {
      return failure();
    }

    Type i16type = rewriter.getI16Type();
    Value castedLhs = castTo(rewriter, operand1, i16type);
    Value castedRhs = castTo(rewriter, operand2, i16type);

    auto newSelect = rewriter.create<hfusion::SelectOp>(
        op.getLoc(), ValueRange({operand0, castedLhs, castedRhs}),
        castTo(rewriter, op.getOutputs()[0], rewriter.getI16Type()));

    replaceI1ResultsWithTargetType(op->getResults(), newSelect->getResults(),
                                   rewriter, false);

    rewriter.eraseOp(op);

    return success();
  }
};

template <>
struct NormalizeToTargetType<bool, linalg::TransposeOp>
    : public OpRewritePattern<linalg::TransposeOp> {
public:
  using OpRewritePattern<linalg::TransposeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::TransposeOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> inputs = {op.getInput()};
    SmallVector<Value> inits = op.getDpsInits();
    if (!hasI1ElemType(inputs) && !hasI1ElemType(inits))
      return failure();

    auto newInputs =
        normalizeSrcToTargetType<bool, Float16Type>(rewriter, inputs);
    auto newInits =
        normalizeSrcToTargetType<bool, Float16Type>(rewriter, inits);
    auto newOp = rewriter.create<linalg::TransposeOp>(
        op.getLoc(), newInputs.front(), newInits.front(), op.getPermutation());
    replaceI1ResultsWithTargetType(op.getResult(), newOp->getResults(),
                                   rewriter,
                                   /*enableOverflow*/ false);

    return success();
  }
};

template <>
struct NormalizeToTargetType<int8_t, linalg::ReduceOp>
    : public OpRewritePattern<linalg::ReduceOp> {
public:
  using OpRewritePattern<linalg::ReduceOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }
    if (!shouldComputeByFloat(op)) {
      return failure();
    }
    SmallVector<Value> inputs = op.getInputs();
    SmallVector<Value> inits = op.getInits();
    if (!hasI8ElemType(inputs) && !hasI8ElemType(inits)) {
      return failure();
    }

    Block &body = op.getCombiner().front();
    auto yieldOp = dyn_cast<linalg::YieldOp>(body.getTerminator());
    Operation *bodyOp = yieldOp.getValues()[0].getDefiningOp();
    bool isUnsigned = isa<arith::MaxUIOp, arith::MinUIOp>(bodyOp);
    bool isMaxMinOp =
        isa<arith::MaxUIOp, arith::MinUIOp, arith::MaxSIOp, arith::MinSIOp>(
            bodyOp);
    auto castType = isa<arith::MaxUIOp, arith::MinUIOp>(bodyOp)
                        ? hfusion::TypeFn::cast_unsigned
                        : hfusion::TypeFn::cast_signed;

    FloatType targetType = nullptr;
    SmallVector<Value> newInputs;
    SmallVector<Value> newInits;
    if (shoudComputeI8ByF32(op)) {
      targetType = rewriter.getF32Type();
      newInputs = normalizeSrcToTargetType<int8_t, Float32Type>(
          rewriter, inputs, castType);
      newInits = normalizeSrcToTargetType<int8_t, Float32Type>(rewriter, inits,
                                                               castType);
    } else {
      targetType = rewriter.getF16Type();
      newInputs = normalizeSrcToTargetType<int8_t, Float16Type>(
          rewriter, inputs, castType);
      newInits = normalizeSrcToTargetType<int8_t, Float16Type>(rewriter, inits,
                                                               castType);
    }

    Operation *newOp = createNewReduceOp(op, rewriter, rewriter.getI8Type(),
                                         targetType, newInputs, newInits);
    bool enableOverflow = !isMaxMinOp;
    replaceI8ResultsWithTargetType(op->getResults(), newOp->getResults(),
                                   rewriter, enableOverflow, isUnsigned);
    return success();
  }

private:
  bool shouldComputeByFloat(linalg::ReduceOp reduceOp) const {
    Block &body = reduceOp.getCombiner().front();
    auto yieldOp = dyn_cast<linalg::YieldOp>(body.getTerminator());
    auto bodyOp = yieldOp.getValues()[0].getDefiningOp();
    // can compute on i8 directly and no need cast to float.
    if (isa<arith::XOrIOp>(bodyOp) || isa<arith::OrIOp>(bodyOp) ||
        isa<arith::AndIOp>(bodyOp)) {
      return false;
    }
    return true;
  }

  bool shoudComputeI8ByF32(linalg::ReduceOp op) const {
    Block *block = &op.getRegion().front();
    for (Operation &bodyOp : *block) {
      if (dyn_cast_or_null<arith::AddIOp>(bodyOp)) {
        return true;
      }
    }
    return false;
  }
};

template <typename OpType>
Operation *createInterleaveLikeOp(OpType op, SmallVector<Value> &newInputs,
                                  SmallVector<Value> &newOutputs,
                                  PatternRewriter &rewriter) {
  Location loc = op.getLoc();

  if constexpr (std::is_same_v<OpType, hfusion::InterleaveOp>) {
    return rewriter.create<hfusion::InterleaveOp>(loc, ValueRange(newOutputs),
                                                  ValueRange(newInputs));
  }
  if constexpr (std::is_same_v<OpType, hfusion::DeinterleaveOp>) {
    return rewriter.create<hfusion::DeinterleaveOp>(
        loc, TypeRange(newOutputs), newInputs[0],
        op.getDeInterLeaveChannelIdx());
  }
  llvm::report_fatal_error(
      "Unsupport interleaveLike OpType to create with F16 Operand.");
}

template <>
struct NormalizeToTargetType<int8_t, hfusion::InterleaveOp>
    : public OpRewritePattern<hfusion::InterleaveOp> {
public:
  using OpRewritePattern<hfusion::InterleaveOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::InterleaveOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> inputs = op.getInput();
    SmallVector<Value> inits = op.getODSResults(0);
    if (!hasI8ElemType(inputs) && !hasI8ElemType(inits)) {
      return failure();
    }

    auto newInputs =
        normalizeSrcToTargetType<int8_t, Float16Type>(rewriter, inputs);
    auto newInits =
        normalizeSrcToTargetType<int8_t, Float16Type>(rewriter, inits);
    Operation *newOp =
        createInterleaveLikeOp(op, newInputs, newInits, rewriter);
    replaceI8ResultsWithTargetType(op->getResults(), newOp->getResults(),
                                   rewriter, false);

    return success();
  }
};

template <>
struct NormalizeToTargetType<int8_t, hfusion::DeinterleaveOp>
    : public OpRewritePattern<hfusion::DeinterleaveOp> {
public:
  using OpRewritePattern<hfusion::DeinterleaveOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::DeinterleaveOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> inputs = op.getODSOperands(0);
    SmallVector<Value> inits = op.getODSResults(0);
    if (!hasI8ElemType(inputs) && !hasI8ElemType(inits)) {
      return failure();
    }

    auto newInputs =
        normalizeSrcToTargetType<int8_t, Float16Type>(rewriter, inputs);
    auto newInits =
        normalizeSrcToTargetType<int8_t, Float16Type>(rewriter, inits);
    Operation *newOp =
        createInterleaveLikeOp(op, newInputs, newInits, rewriter);
    replaceI8ResultsWithTargetType(op->getResults(), newOp->getResults(),
                                   rewriter, false);
    return success();
  }
};

template <>
struct NormalizeToTargetType<bool, hfusion::ReduceWithIndexOp>
    : public OpRewritePattern<hfusion::ReduceWithIndexOp> {
public:
  using OpRewritePattern<hfusion::ReduceWithIndexOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ReduceWithIndexOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();

    SmallVector<Value> inputs = op.getInputs();
    SmallVector<Value> inits = op.getInits();
    if (!hasI1ElemType(inputs) && !hasI1ElemType(inits))
      return failure();

    auto newInputs =
        normalizeSrcToTargetType<bool, Float16Type>(rewriter, inputs);
    auto newInits =
        normalizeSrcToTargetType<bool, Float16Type>(rewriter, inits);
    auto kind = op.getReduceKindAttr().getReduceWithIndexKind();
    if (kind == ReduceWithIndexKind::MINUI)
      kind = ReduceWithIndexKind::MIN;
    else if (kind == ReduceWithIndexKind::MAXUI)
      kind = ReduceWithIndexKind::MAX;
    Operation *newOp = rewriter.create<hfusion::ReduceWithIndexOp>(
        op.getLoc(), TypeRange{newInits[0].getType(), newInits[1].getType()},
        newInputs, newInits,
        ReduceWithIndexKindAttr::get(rewriter.getContext(), kind),
        op.getTieBreakLeftAttr(), op.getDimensionsAttr());
    hfusion::copyIndexOperandIsPositionMarker(op, newOp);
    replaceI1ResultsWithTargetType(op->getResults(), newOp->getResults(),
                                   rewriter);

    return success();
  }
};

template <>
struct NormalizeToTargetType<int8_t, hfusion::ReduceWithIndexOp>
    : public OpRewritePattern<hfusion::ReduceWithIndexOp> {
public:
  using OpRewritePattern<hfusion::ReduceWithIndexOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ReduceWithIndexOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    SmallVector<Value> inputs = op.getInputs();
    SmallVector<Value> inits = op.getInits();
    if (!hasI8ElemType(inputs) && !hasI8ElemType(inits)) {
      return failure();
    }

    auto kind = op.getReduceKindAttr().getReduceWithIndexKind();
    bool isUnsigned = false;
    switch (kind) {
    case ReduceWithIndexKind::MAXUI:
      isUnsigned = true;
      kind = ReduceWithIndexKind::MAX;
      break;
    case ReduceWithIndexKind::MINUI:
      isUnsigned = true;
      kind = ReduceWithIndexKind::MIN;
      break;
    default:
      break;
    }

    auto newCastType = isUnsigned ? TypeFn::cast_unsigned : TypeFn::cast_signed;
    auto newKindAttr =
        ReduceWithIndexKindAttr::get(rewriter.getContext(), kind);
    auto newInputs = normalizeSrcToTargetType<int8_t, Float16Type>(
        rewriter, inputs, newCastType);
    auto newInits = normalizeSrcToTargetType<int8_t, Float16Type>(
        rewriter, inits, newCastType);
    Operation *newOp = rewriter.create<hfusion::ReduceWithIndexOp>(
        op.getLoc(), TypeRange{newInits[0].getType(), newInits[1].getType()},
        newInputs, newInits, newKindAttr, op.getTieBreakLeftAttr(),
        op.getDimensionsAttr());
    hfusion::copyIndexOperandIsPositionMarker(op, newOp);
    rewriter.modifyOpInPlace(newOp, [&]() {
      newOp->setAttr(kAlreadyInitalizeInit, UnitAttr::get(newOp->getContext()));
    });
    replaceI8ResultsWithTargetType(op->getResults(), newOp->getResults(),
                                   rewriter, /*enableOverflow*/ false,
                                   isUnsigned);
    return success();
  }
};

template <>
struct NormalizeToTargetType<int64_t, hfusion::ReduceWithIndexOp>
    : public OpRewritePattern<hfusion::ReduceWithIndexOp> {
public:
  using OpRewritePattern<hfusion::ReduceWithIndexOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ReduceWithIndexOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    SmallVector<Value> inputs = op.getInputs();
    SmallVector<Value> inits = op.getInits();
    if (((inputs.size() < 2) || !isI64ElemType(inputs[1].getType())) &&
        !isI64ElemType(inits[1].getType())) {
      return failure();
    }
    SmallVector<Value> newInputs;
    SmallVector<Value> newInits;
    newInputs.push_back(inputs[0]);
    if (inputs.size() > 1) {
      Value castIndexInput = castTo(rewriter, inputs[1], rewriter.getI32Type());
      newInputs.push_back(castIndexInput);
    }
    newInits.push_back(inits[0]);
    Value castIndexInit = castTo(rewriter, inits[1], rewriter.getI32Type());
    newInits.push_back(castIndexInit);
    Operation *newOp = rewriter.create<hfusion::ReduceWithIndexOp>(
        op.getLoc(), TypeRange{newInits[0].getType(), newInits[1].getType()},
        newInputs, newInits, op.getReduceKindAttr(), op.getTieBreakLeftAttr(),
        op.getDimensionsAttr());
    hfusion::copyIndexOperandIsPositionMarker(op, newOp);
    Value oldValResult = op->getResult(0);
    Value newValResult = newOp->getResult(0);
    rewriter.replaceAllUsesWith(oldValResult, newValResult);
    Value oldIndexResult = op->getResult(1);
    Value newIndexResult = newOp->getResult(1);
    Value castIndexResult =
        castTo(rewriter, newIndexResult, rewriter.getI64Type());
    rewriter.replaceAllUsesWith(oldIndexResult, castIndexResult);
    return success();
  }
};

template <typename CumOpType>
struct NormalizeCumOpI8ToTargetType : public OpRewritePattern<CumOpType> {
public:
  using OpRewritePattern<CumOpType>::OpRewritePattern;

  LogicalResult matchAndRewrite(CumOpType op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> inputs = op.getODSOperands(0);
    SmallVector<Value> outputs = op.getODSResults(0);
    if (!hasI8ElemType(inputs) && !hasI8ElemType(outputs)) {
      return failure();
    }

    auto newInputs = normalizeSrcToTargetIntegerType(
        rewriter, inputs, /*srcBitWidth=*/8, /*targetBitWidth=*/32,
        hfusion::TypeFn::cast_signed);
    auto newOutputs = normalizeSrcToTargetIntegerType(
        rewriter, outputs, /*srcBitWidth=*/8, /*targetBitWidth=*/32,
        hfusion::TypeFn::cast_signed);

    Operation *newOp = rewriter.create<CumOpType>(
        op.getLoc(), TypeRange{newOutputs}, newInputs[0], op.getCumDims(),
        op.getReverse());
    replaceI8ResultsWithTargetType(op->getResults(), newOp->getResults(),
                                   rewriter);
    return success();
  }
};

template <>
struct NormalizeToTargetType<int8_t, hfusion::GatherOp>
    : public OpRewritePattern<hfusion::GatherOp> {
public:
  using OpRewritePattern<hfusion::GatherOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::GatherOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> source = op.getODSOperands(0);
    SmallVector<Value> indices = op.getODSOperands(1);
    SmallVector<Value> inits = op.getODSOperands(2);
    if (!hasI8ElemType(source) && !hasI8ElemType(inits)) {
      return failure();
    }

    auto newSource =
        normalizeSrcToTargetType<int8_t, Float16Type>(rewriter, source);
    auto newInits =
        normalizeSrcToTargetType<int8_t, Float16Type>(rewriter, inits);
    Operation *newOp = rewriter.create<hfusion::GatherOp>(
        op.getLoc(), newSource[0], indices[0], newInits[0], op.getAxis());
    replaceI8ResultsWithTargetType(op->getResults(), newOp->getResults(),
                                   rewriter, /*enableOverflow*/ false);

    return success();
  }
};

template <>
struct NormalizeToTargetType<int8_t, linalg::BroadcastOp>
    : public OpRewritePattern<linalg::BroadcastOp> {
public:
  using OpRewritePattern<linalg::BroadcastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::BroadcastOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    Value input = op.getInput();
    Value init = op.getInit();
    Location loc = op.getLoc();

    if (!isI8ElemType(input.getType()) && !isI8ElemType(init.getType())) {
      return failure();
    }

    Value newInput = hfusion::castTo(rewriter, input, rewriter.getF16Type(),
                                     hfusion::RoundMode::TRUNC);
    Value newInit = utils::createEmptyOpWithTargetElemType(
        rewriter, loc, init, rewriter.getF16Type());
    Value newBrcOp = rewriter
                         .create<linalg::BroadcastOp>(loc, newInput, newInit,
                                                      op.getDimensionsAttr())
                         ->getResult(0);
    Value newResult = hfusion::castTo(rewriter, newBrcOp, rewriter.getI8Type(),
                                      hfusion::RoundMode::TRUNC, init,
                                      /* enableOverflow = */ false);

    rewriter.replaceAllUsesWith(op->getResult(0), newResult);
    rewriter.eraseOp(op);

    return success();
  }
};

/// normalize x xor y into (!(x&y)) & (x|y)
struct NormalizeXorOp : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    if (op.getFun() != hfusion::BinaryFn::vxor) {
      return failure();
    }

    auto inputs = op.getDpsInputs();
    auto outs = op.getDpsInits();
    assert(!outs.empty() && isa<ShapedType>(outs[0].getType()));
    assert(inputs.size() == 2);

    // XOR with all ones values can be optimized as NOT operation
    LogicalResult res = simplifyVxorToVnot(rewriter, op);
    if (llvm::succeeded(res)) {
      return success();
    }

    // x|y
    auto emptyVorOp = utils::createEmptyOp(rewriter, op->getLoc(), outs[0]);
    auto orOp =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, op->getLoc(), hfusion::BinaryFn::vor, inputs,
            ValueRange(emptyVorOp));
    // x&y
    auto emptyVandOp = utils::createEmptyOp(rewriter, op->getLoc(), outs[0]);
    auto vandOp =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, op->getLoc(), hfusion::BinaryFn::vand, inputs,
            ValueRange(emptyVandOp));

    // !(x&y)
    auto vnotOp =
        hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                               hfusion::UnaryFnAttr>(
            rewriter, op->getLoc(), hfusion::UnaryFn::vnot,
            ValueRange{vandOp->getResults()}, ValueRange(vandOp->getResults()));

    // xorop
    auto emptyVxorOp = utils::createEmptyOp(rewriter, op->getLoc(), outs[0]);
    auto vxorOp =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, op->getLoc(), hfusion::BinaryFn::vand,
            ValueRange{vnotOp->getResults()[0], orOp->getResults()[0]},
            ValueRange(emptyVxorOp));
    rewriter.replaceOp(op, vxorOp);
    return success();
  }
};

class NormalizeMuli1i : public OpRewritePattern<linalg::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<linalg::ElemwiseBinaryOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return llvm::failure();
    }

    if (op.getFun() != linalg::BinaryFn::mul) {
      return failure();
    }

    auto inputs = op.getDpsInputs();
    Value operand1 = inputs[0];
    Value operand2 = inputs[1];
    if (!isI1ElemType(operand1.getType()) ||
        !isI1ElemType(operand2.getType())) {
      return failure();
    }
    Location loc = op.getLoc();

    auto *andOp = createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                 hfusion::BinaryFnAttr>(
        rewriter, loc, hfusion::BinaryFn::vand, ValueRange{operand1, operand2},
        op.getDpsInits()[0]);

    rewriter.replaceAllUsesWith(op->getResults(), andOp->getResults());
    rewriter.eraseOp(op);

    return success();
  }
};

/// step 1: normalize x into [-10000, 10000],
/// 1.1 when x's value is too large, the first caculator of _do_taylor will be
/// overflow.
/// 1.2 when epsilon is 0.0001, the approximate value of `tan(pi / 2 - 0.0001)`
/// is 10000, thus normalize data [-10000, 10000]
/// step 2: atan(x) = min(taylor(x), pi / 4 + taylor((x - 1)/(x+1)))
/// 2.1 if abs(x) <= 1,  atan(x) = x - x^3/3 + x^5/5 - x^7/7 ...
/// 2.2 if abs(x) > 1, atan(x) = arctan(1) + arctan((x - 1)/(x + 1)) = pi / 4 +
/// arctan((x - 1)/(x + 1)).
/// step 3: tayor(x) = min(taylor, taylor(y) + atan((x - y)/(1 + xy))).
/// It is with higher precision. where:
/// tan(y) = pi / 8, y = tan(pi / 8) = 0.4142135623730950
struct NormalizeAtanOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

  Value getatanTaylorRes(PatternRewriter &rewriter, Location loc, Value input,
                         int taylerExpansionNum) const {
    /// 1. nomalize x into (x-y)/(1+xy)
    const float M_PI_8 = M_PI / 8;
    const float TAN_M_PI_8 = std::tan(M_PI_8);
    auto elementType = getElementTypeOrSelf(input);
    arith::ConstantOp constOp = rewriter.create<arith::ConstantOp>(
        loc, elementType, rewriter.getFloatAttr(elementType, TAN_M_PI_8));
    Value emptyOne = utils::createEmptyOp(rewriter, loc, input);
    auto fillOp = rewriter.create<linalg::FillOp>(
        loc, TypeRange(emptyOne), ValueRange({constOp->getResults()[0]}),
        ValueRange({emptyOne}));
    /// mulOp = x*y
    auto mulInit = utils::createEmptyOp(rewriter, loc, input);
    auto *mulOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{input, fillOp->getResults()[0]}, mulInit);

    /// addOp = 1 + x*y
    arith::ConstantOp constOne = rewriter.create<arith::ConstantOp>(
        loc, elementType, rewriter.getFloatAttr(elementType, 1.0));
    auto *addOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add,
            ValueRange{mulOp->getResults()[0], constOne->getResults()[0]},
            mulInit);
    /// subOp = x - y
    auto subInit = utils::createEmptyOp(rewriter, loc, input);
    auto *subOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::sub,
            ValueRange{input, fillOp->getResults()[0]}, subInit);
    /// divOp = (x-y)/(1+xy)
    auto *divOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::div,
            ValueRange{subOp->getResults()[0], addOp->getResults()[0]},
            subInit);
    /// absOp = abs((x-y)/(1+xy))
    auto absOP = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                        linalg::UnaryFn, linalg::UnaryFnAttr>(
        rewriter, loc, linalg::UnaryFn::abs, ValueRange{divOp->getResults()[0]},
        ValueRange(subInit));

    /// 2: atan((x-y)/(1+xy))
    auto res1 = tayler<hfusion::TaylerMode::ATAN>(
        rewriter, loc, absOP->getResults()[0], taylerExpansionNum);

    /// 3: atan((x-y)/(1+xy)) + pi /8
    arith::ConstantOp constM_PI_8 = rewriter.create<arith::ConstantOp>(
        loc, elementType, rewriter.getFloatAttr(elementType, M_PI_8));
    auto *res2 =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add,
            ValueRange{res1, constM_PI_8->getResults()[0]}, subInit);
    return res2->getResults()[0];
  }

  /// if x > 0 and x < tan(pi/8):
  /// atan(x) = x - x^3/3 + x^5/5 - x^7/7 ...
  /// elif x > tan(pi/8) and x < tan(pi/4):
  /// atan(x) = atan(y) + atan((x-y)/(1+xy))
  Value atanTaylor(PatternRewriter &rewriter, Location loc, Value input,
                   int taylerExpansionNum) const {
    // step1: res0 = atan(x)
    auto res0 = tayler<hfusion::TaylerMode::ATAN>(rewriter, loc, input,
                                                  taylerExpansionNum);

    /// step 2: atan(x) = atan(y) + atan((x-y)/(1+xy))
    Value res2 = getatanTaylorRes(rewriter, loc, input, taylerExpansionNum);

    /// 3. atan(x) = min(res0, res2)
    auto atanInit = utils::createEmptyOp(rewriter, loc, input);
    auto *minOp =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, loc, hfusion::BinaryFn::minf, ValueRange{res0, res2},
            atanInit);
    return minOp->getResults()[0];
  }

  // y = (x - 1) / (x + 1)
  Value normalizeInputValue(PatternRewriter &rewriter, Location loc,
                            Value input) const {
    // 1.define one
    auto elementType = getElementTypeOrSelf(input);
    arith::ConstantOp positiveOne = rewriter.create<arith::ConstantOp>(
        loc, elementType, rewriter.getFloatAttr(elementType, 1.0));
    arith::ConstantOp negetiveOne = rewriter.create<arith::ConstantOp>(
        loc, elementType, rewriter.getFloatAttr(elementType, -1.0));

    // 2. sub = vadd(input, -one)
    auto subInit = utils::createEmptyOp(rewriter, loc, input);
    auto *subOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add,
            ValueRange{input, negetiveOne->getResults()[0]}, subInit);

    // 3. add = vadd(input, one)
    auto addInit = utils::createEmptyOp(rewriter, loc, input);
    auto *addOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add,
            ValueRange{input, positiveOne->getResults()[0]}, addInit);

    // 4. div = vdiv(sub, add)
    auto divInit = utils::createEmptyOp(rewriter, loc, input);
    auto *divOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::div,
            ValueRange{subOp->getResults()[0], addOp->getResults()[0]},
            divInit);
    // 5.vabs(div)
    auto absOP = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                        linalg::UnaryFn, linalg::UnaryFnAttr>(
        rewriter, loc, linalg::UnaryFn::abs, ValueRange{divOp->getResults()[0]},
        ValueRange(divInit));

    return absOP->getResults()[0];
  }

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }
    if (op.getFun() != hfusion::UnaryFn::atan) {
      return failure();
    }
    if (!getElementTypeOrSelf(op.getType(0)).isF16() &&
        !getElementTypeOrSelf(op.getType(0)).isF32()) {
      return failure();
    }

    Value input = op.getDpsInputs()[0];
    auto elementType = getElementTypeOrSelf(input);
    if (elementType.isF16()) {
      // for high precision, cast src to fp32 and compute and then cast it back
      // TODO: remove cast after enable automatical high precision computing
      input = hfusion::castTo(rewriter, input, rewriter.getF32Type(),
                              hfusion::RoundMode::ROUND);
    }

    auto loc = op->getLoc();
    /// step 1: normalize x into [-10000, 10000], and abs(x)
    auto clipedInput = ClipInput(rewriter, loc, input, 10000, -10000);
    auto clipedInit = utils::createEmptyOp(rewriter, loc, clipedInput);
    auto absOP = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                        linalg::UnaryFn, linalg::UnaryFnAttr>(
        rewriter, op->getLoc(), linalg::UnaryFn::abs, ValueRange{clipedInput},
        clipedInit);
    Value clipedRangeInput = absOP->getResults()[0];

    /// step 2: atan(x) = min(taylor(x), pi / 4 + taylor((x - 1)/(x+1)))
    /// res0 = taylor(x)
    auto res0 = atanTaylor(rewriter, loc, clipedRangeInput, 7);

    /// res1 = pi / 4 + taylor((x - 1)/(x+1)), where y = (x - 1)/(x+1)
    auto y = normalizeInputValue(rewriter, loc, clipedRangeInput);
    auto taylorY = atanTaylor(rewriter, loc, y, 7);
    arith::ConstantOp constM_PI_4 = rewriter.create<arith::ConstantOp>(
        loc, getElementTypeOrSelf(input),
        rewriter.getFloatAttr(getElementTypeOrSelf(input), M_PI_4));
    Value res1Op = utils::createEmptyOp(rewriter, loc, input);
    auto *res1 =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add,
            ValueRange{taylorY, constM_PI_4->getResults()[0]}, res1Op);

    /// atan(x) = min(res1, res2)
    Value atanInit = utils::createEmptyOp(rewriter, loc, input);
    auto *atan =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, loc, hfusion::BinaryFn::minf,
            ValueRange{res0, res1->getResults()[0]}, atanInit);

    /// res = sign(x) * atan(x)
    auto signX = sign<hfusion::TaylerMode::ATAN>(rewriter, loc, clipedInput);
    Value resInit = utils::createEmptyOp(rewriter, loc, input);
    Value res = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                        linalg::BinaryFn, linalg::BinaryFnAttr>(
                    rewriter, loc, linalg::BinaryFn::mul,
                    ValueRange{atan->getResults()[0], signX}, resInit)
                    ->getResult(0);
    if (elementType.isF16()) {
      // TODO: remove cast after enable automatical high precision computing
      res = hfusion::castTo(rewriter, res, rewriter.getF16Type(),
                            hfusion::RoundMode::ROUND);
    }
    rewriter.replaceOp(op, res);
    return success();
  }
};

/// normalize VSUB(s, v) to VADD(s,VMULS(v, -1)).
struct NormalizeSubVSToVMulAndVAdd
    : public OpRewritePattern<linalg::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<linalg::ElemwiseBinaryOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();

    if (op.getFun() != linalg::BinaryFn::sub)
      return failure();

    if (!isSVOp(op))
      return failure();

    auto inputs = op.getDpsInputs();
    Value vec = inputs[1];
    Type scalarType = inputs[0].getType();
    Location loc = op.getLoc();

    auto negOne = utils::createConstantOp<float>(rewriter, loc, scalarType, -1);
    Value empty = utils::createEmptyOp(rewriter, loc, vec);
    auto *mulOp = createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                 linalg::BinaryFnAttr>(
        rewriter, loc, linalg::BinaryFn::mul, ValueRange{vec, negOne}, empty);

    auto *addOp = createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                 linalg::BinaryFnAttr>(
        rewriter, loc, linalg::BinaryFn::add,
        ValueRange{inputs[0], mulOp->getResult(0)}, op.getDpsInits()[0]);

    rewriter.replaceAllUsesWith(op->getResults(), addOp->getResults());
    rewriter.eraseOp(op);
    return success();
  }
};

/// y = tan(x)
/// step1: xround = round(x / pi)
/// step2: Calculate res_down1 res_down2
///     p0=3.140625 p1=0.0009670257568359375 p2=6.2771141529083251953125e-7
///     p3=1.21644916362129151821136474609375e-10
///     p4=-1.0290623200529979163359041220560e-13
///     kpi0 = xround * p0; kpi1 = xround * p1...
///     res_down1=x-kpi0-kpi1+1.57079-kpi2+(-0.0000000437)-kpi_3-kpi_4
///     res_down2=x-kpi0-kpi1+(-1.57079)-kpi2+0.00000004371-kpi_3-kpi_4
/// step3: z = x - kpi0 - kpi1 - kpi2 - kpi3 - kpi4 z2 = z * z
/// step4: Calculate res_up res_down
///     CST0 = 0.0698520831551998762793
///     T1 = -6.8711573651634203789 T2 = 61.20362572811089435388
///     res_up = ((((z2*CST0)+T1)*z2)+T2)*z
///     res_down = (z2 - 24.8048928861126769186219) * res_down1 * res_down2
/// step5: y = res_up / res_down
/// note: Changing the order of operations within res_down1/res_down2 may
/// cause small precision errors.
struct NormalizeTanOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;

  Value getResDown(PatternRewriter &rewriter, Location loc, Value input,
                   const llvm::SmallVector<double> &offsetCoeff) const {
    Value resInit = utils::createEmptyOp(rewriter, loc, input);
    Value res = input;
    linalg::ElemwiseBinaryOp mulOp;
    auto inType = getElementTypeOrSelf(input.getType());
    for (double coeff : offsetCoeff) {
      arith::ConstantOp constOp = rewriter.create<arith::ConstantOp>(
          loc, inType, rewriter.getFloatAttr(inType, coeff));
      auto curRes =
          hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                  linalg::BinaryFnAttr>(
              rewriter, loc, linalg::BinaryFn::add,
              ValueRange{res, constOp->getResults()[0]}, ValueRange(resInit))
              ->getResult(0);
      res = curRes;
    }
    return res;
  }

  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    if (op.getFun() != hfusion::UnaryFn::tan) {
      return failure();
    }

    auto inType = getElementTypeOrSelf(op.getInputs()[0].getType());
    assert((inType.isF16() || inType.isF32()) &&
           "only support input Type is f16 or f32");

    Value input = op.getDpsInputs()[0];
    if (inType.isF16()) {
      // for precision, cast input to fp32 and compute and then cast it back.
      // TODO: remove cast after enable automatical high precision computing
      input = hfusion::castTo(rewriter, input, rewriter.getF32Type(),
                              hfusion::RoundMode::ROUND);
    }

    auto loc = op->getLoc();
    auto emptyOp = utils::createEmptyOp(rewriter, loc, input);
    auto elementType = getElementTypeOrSelf(input.getType());
    /// step 1: xround = round(x/pi)
    auto piRecOp = rewriter.create<arith::ConstantOp>(
        loc, elementType, rewriter.getFloatAttr(elementType, 1 / (double)M_PI));
    auto inputDivPi =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{input, piRecOp},
            ValueRange(emptyOp))
            ->getResult(0);
    auto xRound = hfusion::castTo(rewriter, inputDivPi, rewriter.getF32Type(),
                                  hfusion::RoundMode::ROUND);

    /// step2: Calculate res_down1 res_down2
    /// p0=3.140625 p1=0.0009670257568359375 p2=6.2771141529083251953125e-7
    /// p3=1.21644916362129151821136474609375e-10
    /// p4=-1.0290623200529979163359041220560e-13
    /// kpi0 = xround * p0; kpi1 = xround * p1...
    /// res_down1=x-kpi0-kpi1+1.57079-kpi2+(-0.0000000437)-kpi_3-kpi_4
    /// res_down2=x-kpi0-kpi1+(-1.57079)-kpi2+0.00000004371-kpi_3-kpi_4
    const llvm::SmallVector<double> piApproParams = {
        3.140625, 0.0009670257568359375, 6.2771141529083251953125e-7,
        1.21644916362129151821136474609375e-10,
        -1.0290623200529979163359041220560e-13};

    const llvm::SmallVector<double> piApproParamsPart1(
        piApproParams.begin(), piApproParams.begin() + 2);
    Value resDownPart1 = norm(rewriter, loc, input, xRound, piApproParamsPart1);
    Value resDown1 =
        getResDown(rewriter, loc, resDownPart1, {1.57079637050628662109375});
    Value resDown2 =
        getResDown(rewriter, loc, resDownPart1, {-1.57079637050628662109375});

    const llvm::SmallVector<double> piApproParamsPart2 = {piApproParams[2]};
    resDown1 = norm(rewriter, loc, resDown1, xRound, piApproParamsPart2);
    resDown2 = norm(rewriter, loc, resDown2, xRound, piApproParamsPart2);
    resDown1 =
        getResDown(rewriter, loc, resDown1, {-0.00000004371139000189375});
    resDown2 = getResDown(rewriter, loc, resDown2, {0.00000004371139000189375});

    const llvm::SmallVector<double> piApproParamsPart3(piApproParams.end() - 2,
                                                       piApproParams.end());
    resDown1 = norm(rewriter, loc, resDown1, xRound, piApproParamsPart3);
    resDown2 = norm(rewriter, loc, resDown2, xRound, piApproParamsPart3);

    /// step3: z = x - kpi0 - kpi1 - kpi2 - kpi3 - kpi4 z2 = z * z
    const llvm::SmallVector<double> extraPiApproParams(piApproParams.end() - 3,
                                                       piApproParams.end());
    auto normInput =
        norm(rewriter, loc, resDownPart1, xRound, extraPiApproParams);

    auto suareInit = utils::createEmptyOp(rewriter, loc, normInput);
    auto *squareOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{normInput, normInput}, ValueRange(suareInit));

    /// step4: Calculate res_up res_down
    /// CST0 = 0.0698520831551998762793
    /// T1 = -6.8711573651634203789 T2 = 61.20362572811089435388
    /// res_up = ((((z2 * CST0) + T1) * z2) + T2) * z
    /// res_down = (z2 - 24.8048928861126769186219) * res_down1 * res_down2
    double CST0 = 0.0698520831551998762793;
    auto numerInit = utils::createEmptyOp(rewriter, loc, normInput);
    auto constValInit = rewriter.create<arith::ConstantOp>(
        loc, getElementTypeOrSelf(input.getType()),
        rewriter.getFloatAttr(getElementTypeOrSelf(input.getType()), CST0));
    auto *numerInitOp = hfusion::createBinaryOp<
        linalg::ElemwiseBinaryOp, linalg::BinaryFn, linalg::BinaryFnAttr>(
        rewriter, loc, linalg::BinaryFn::mul,
        ValueRange{squareOp->getResults()[0], constValInit->getResults()[0]},
        ValueRange(numerInit));

    Value numerRes = genPolyExpr(
        rewriter, loc, squareOp->getResults()[0], numerInitOp->getResults()[0],
        llvm::SmallVector<double>{-6.8711573651634203789});

    auto constVal = rewriter.create<arith::ConstantOp>(
        loc, getElementTypeOrSelf(input.getType()),
        rewriter.getFloatAttr(getElementTypeOrSelf(input.getType()),
                              61.20362572811089435388));

    auto *numerAddOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::add,
            ValueRange{numerRes, constVal->getResults()[0]},
            ValueRange(numerRes));
    auto *numermulOp =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{numerAddOp->getResults()[0], normInput},
            ValueRange(numerRes));

    const double const1 = -24.8048928861126769186219;
    auto constValInit1 = rewriter.create<arith::ConstantOp>(
        loc, getElementTypeOrSelf(input.getType()),
        rewriter.getFloatAttr(getElementTypeOrSelf(input.getType()), const1));

    auto resDownInit = utils::createEmptyOp(rewriter, loc, normInput);
    auto *subOp = hfusion::createBinaryOp<
        linalg::ElemwiseBinaryOp, linalg::BinaryFn, linalg::BinaryFnAttr>(
        rewriter, loc, linalg::BinaryFn::add,
        ValueRange{squareOp->getResults()[0], constValInit1->getResults()[0]},
        ValueRange(resDownInit));
    auto *mulOp1 =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{subOp->getResults()[0], resDown1},
            ValueRange(resDownInit));
    auto *mulOp2 =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul,
            ValueRange{mulOp1->getResults()[0], resDown2},
            ValueRange(resDownInit));

    /// step 5: res = res_up/res_down
    auto emptyResOp = utils::createEmptyOp(rewriter, op->getLoc(), normInput);
    Value res =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::div,
            ValueRange{numermulOp->getResults()[0], mulOp2->getResults()[0]},
            ValueRange(emptyResOp))
            ->getResult(0);

    if (inType.isF16()) {
      // TODO: remove cast after enable automatical high precision computing
      res = hfusion::castTo(rewriter, res, rewriter.getF16Type(),
                            hfusion::RoundMode::ROUND);
    }

    rewriter.replaceOp(op, res);

    return success();
  }
};

/// normalize ilogb(x), which is exponent of frexp(x), to floor(log2(abs(x)))
struct NormalizeIlogbOp : public OpRewritePattern<hfusion::ElemwiseUnaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseUnaryOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::ElemwiseUnaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    if (op.getFun() != hfusion::UnaryFn::ilogb) {
      return failure();
    }

    Value input = op.getInputs()[0];
#ifndef NDEBUG
    auto inType = getElementTypeOrSelf(input.getType());
    assert((inType.isF16() || inType.isF32()) &&
           "only support input Type is f16 or f32");
#endif
    auto loc = op->getLoc();

    auto absEmptyOp = utils::createEmptyOp(rewriter, loc, input);

    auto xAbs =
        hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                               linalg::UnaryFnAttr>(
            rewriter, loc, linalg::UnaryFn::abs, input, ValueRange(absEmptyOp))
            ->getResult(0);

    auto log2EmptyOp = utils::createEmptyOp(rewriter, loc, input);

    auto xLog2 = hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp,
                                        hfusion::UnaryFn, hfusion::UnaryFnAttr>(
                     rewriter, loc, hfusion::UnaryFn::log2, xAbs,
                     ValueRange(log2EmptyOp))
                     ->getResult(0);

    auto floorEmptyOp = utils::createEmptyOp(rewriter, loc, input);
    auto xFloor = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                         linalg::UnaryFn, linalg::UnaryFnAttr>(
                      rewriter, loc, linalg::UnaryFn::floor, xLog2,
                      ValueRange(floorEmptyOp))
                      ->getResult(0);

    rewriter.replaceOp(op, xFloor);
    return success();
  }
};

/// Convert exponent value to f32 tensor type.
/// Supports i32, f16, f32 exponents.
static Value convertExpToFloat(PatternRewriter &rewriter, Location loc,
                               Value exp) {
  Type expType = getElementTypeOrSelf(exp.getType());
  if (expType.isInteger(32)) {
    // i32 -> f32 (values > 16M may lose precision, acceptable for exponent)
    return hfusion::castTo(rewriter, exp, rewriter.getF32Type());
  } else if (expType.isF16() || expType.isF32()) {
    return exp;
  } else {
    llvm::report_fatal_error("Type of exp is invalid");
  }
}

/// If exponent is NaN, returns NaN; otherwise returns the exp2 result.
static Value propagateNaNForExp2(PatternRewriter &rewriter, Location loc,
                                 Value expFloat, Value exp2Result) {
  // Create NaN mask for exponent
  auto isNanTensorType = utils::getTensorTypeWithSameShape(
      expFloat.getType(), rewriter.getI1Type());
  Value isNanMask =
      rewriter.create<IsNanOp>(loc, isNanTensorType, expFloat)->getResult(0);

  auto empty = utils::createEmptyOp(rewriter, loc, expFloat);
  // Select NaN -> expFloat (NaN), else -> exp2Result
  return rewriter
      .create<SelectOp>(loc, TypeRange(empty),
                        ValueRange({isNanMask, expFloat, exp2Result}),
                        ValueRange(empty))
      ->getResult(0);
}

/// Return the negative infinity constant for the given floating-point bitwidth
/// (16 or 32).
static Value getComplementOfInfFloatConstValue(PatternRewriter &rewriter,
                                               Location loc, int bitwidth,
                                               Value expFloat) {
  if (bitwidth == 32) {
    // 32-bit float -inf bit pattern: 0xFF800000
    arith::ConstantOp maskCstOp = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(getElementTypeOrSelf(expFloat.getType()),
                                   -1 * (0x7F800000)));
    return maskCstOp->getResults()[0];
  }
  if (bitwidth == 16) {
    // 16-bit float -inf bit pattern: 0xFC00
    arith::ConstantOp maskCstOp = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(getElementTypeOrSelf(expFloat.getType()),
                                   -1 * (0x7C00)));
    return maskCstOp->getResults()[0];
  }
  llvm::report_fatal_error("unsupported bitwidth");
}

/// Handle exponent infinities: +inf -> inf, -inf -> 0.0, else pass through.
static Value handleExponentInfinity(PatternRewriter &rewriter, Location loc,
                                    Value expFloat, Value nanOutOp) {
  auto expFloatType = getElementTypeOrSelf(expFloat.getType());
  Value constInf = getComplementOfInfFloatConstValue(
      rewriter, loc, expFloatType.getIntOrFloatBitWidth(), expFloat);

  // Create filler for infinity constant
  auto fillEmptyOp = utils::createEmptyOp(rewriter, loc, expFloat);
  auto fillInfOp = rewriter.create<linalg::FillOp>(loc, TypeRange(fillEmptyOp),
                                                   ValueRange({constInf}),
                                                   ValueRange({fillEmptyOp}));

  // Check positive infinity
  auto isPositiveInf =
      createCmpOp(rewriter, loc, expFloat, fillInfOp->getResult(0),
                  hfusion::CompareFn::veq)
          ->getResult(0);
  auto tempinfOut = utils::createEmptyOp(rewriter, loc, expFloat);
  // For +inf: keep expFloat (inf), otherwise keep nanOutOp (which may be NaN or
  // exp2 result)
  auto infOutOp = rewriter.create<SelectOp>(
      loc, TypeRange{tempinfOut},
      ValueRange({isPositiveInf, expFloat, nanOutOp}), ValueRange(tempinfOut));

  // Check any infinity (positive or negative) by comparing absolute value to
  // infinity constant
  auto absEmptyOp = utils::createEmptyOp(rewriter, loc, expFloat);
  auto absExp =
      hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                             linalg::UnaryFnAttr>(
          rewriter, loc, linalg::UnaryFn::abs, expFloat, ValueRange(absEmptyOp))
          ->getResult(0);
  auto isInf = createCmpOp(rewriter, loc, absExp, fillInfOp->getResult(0),
                           hfusion::CompareFn::veq)
                   ->getResult(0);

  // Negative infinity = isInf AND not isPositiveInf
  auto notPositiveInfInit = utils::createEmptyOp(rewriter, loc, isPositiveInf);
  auto notPositiveInf =
      hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                             hfusion::UnaryFnAttr>(
          rewriter, loc, hfusion::UnaryFn::vnot, ValueRange(isPositiveInf),
          ValueRange(notPositiveInfInit))
          ->getResult(0);
  auto isNegtiveInf =
      createVandOp(rewriter, loc, notPositiveInf, isInf)->getResult(0);

  // Constant 0.0 for -inf case
  auto constZeros = rewriter.create<arith::ConstantOp>(
      loc, expFloatType, rewriter.getFloatAttr(expFloatType, 0.0));
  auto fillZeroEmptyOp = utils::createEmptyOp(rewriter, loc, expFloat);
  auto fillZerosOp = rewriter.create<linalg::FillOp>(
      loc, TypeRange(fillZeroEmptyOp), ValueRange({constZeros}),
      ValueRange({fillZeroEmptyOp}));

  // Final selection: if negative infinity -> 0.0, else if positive infinity ->
  // inf (from infOutOp), otherwise -> previous result (nanOutOp from earlier
  // propagation)
  auto neginfOutInit = utils::createEmptyOp(rewriter, loc, expFloat);
  auto negiInfOutOp = rewriter.create<SelectOp>(
      loc, TypeRange{neginfOutInit},
      ValueRange({isNegtiveInf, fillZerosOp->getResults()[0],
                  infOutOp->getResults()[0]}),
      ValueRange(neginfOutInit));

  return negiInfOutOp->getResults()[0];
}

/// Normalize ldexp(x, exp) = x * 2^exp to multiplication operation
/// support: x -> f16/f32, exp -> f16/f32/int32
struct NormalizeLdexpOp : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    // Check if operation uses pure tensor semantics
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    if (op.getFun() != hfusion::BinaryFn::ldexp) {
      return failure();
    }

    // Get mantissa input (x)
    Value input = op.getInputs()[0];
    [[maybe_unused]] auto inType = getElementTypeOrSelf(input.getType());
    // Get exponent and convert to float (i32 -> f32, f16/f32 unchanged)
    Value exp = op.getInputs()[1];

#ifndef NDEBUG
    assert((inType.isF16() || inType.isF32()) &&
           "only support input Type is f16 or f32");
#endif
    auto loc = op->getLoc();

    Value expFloat = convertExpToFloat(rewriter, loc, exp);
    // Temporary tensor for result shape propagation
    auto mulEmptyRight = utils::createEmptyOp(rewriter, loc, expFloat);

    // Compute 2^exp using hardware-accelerated exp2 operation
    auto *mulRightOp =
        hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                               hfusion::UnaryFnAttr>(
            rewriter, op->getLoc(), hfusion::UnaryFn::exp2,
            ValueRange{expFloat}, ValueRange(mulEmptyRight));

    // Handle NaN exponent: propagate NaN to output
    Value nanOutOp = propagateNaNForExp2(rewriter, loc, expFloat,
                                         mulRightOp->getResults()[0]);
    // Handle infinite exponent: +inf -> +inf, -inf -> 0.0, normal values
    // unchanged
    Value expHandled =
        handleExponentInfinity(rewriter, loc, expFloat, nanOutOp);

    // Temporary tensor for multiplication result
    auto mulEmpty = utils::createEmptyOp(rewriter, loc, input);

    // Replace ldexp(x, exp) with x * (2^exp) after NaN/Inf corrections
    auto xMul = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                        linalg::BinaryFn, linalg::BinaryFnAttr>(
                    rewriter, loc, linalg::BinaryFn::mul,
                    ValueRange{input, expHandled}, ValueRange(mulEmpty))
                    ->getResult(0);

    // Replace the original ldexp op with multiplication
    rewriter.replaceOp(op, xMul);
    return success();
  }
};

/// normalize powf(baseNum, exponent) as below
/// powf(x, y) = 1, when abs(x) = 1 and abs(y) = inf
///            = nan, when x = -inf and y is not integer value or y is finite
///            = nan, when x < 0 and x is finite. and y is finite and y is not
///            integer
///            = x ^ y = exp(y * ln(|x|)), when x > 0
///            = x ^ y = ((-1) ^ y) * exp(y * ln|x|), when x <  0
///            = 1, when y == 0
/// so
/// partialRes0 = x ^ y = exp(y * ln(|x|)), when x > 0
///             = x ^ y = ((-1) ^ y) * exp(y * ln|x|), when x <  0
/// partialRes1 = select(abs(x)==1 && abs(y)==inf, 1, partialRes0)
/// partialRes2 = select((abs(x) != inf and x < 0 and abs(y) != inf
///               and floor(y) != y), nan, partialRes1), namely when x is
///               negative finite and y is finite and not integer, result is nan
/// pow(x, y) = select(y == 0, 1, partialRes2)
/// TODO : support nan boundary case
/// note: hardware vln will output -inf when x == 0
struct NormalizePowfOp : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;

  /// generate boundary condition when result is one, namely
  /// when abs(x) = 1 and abs(y) = inf, power(x, y) = 1
  Value genBoundaryConditionForOne(PatternRewriter &rewriter, Value baseNum,
                                   Value exponent, Location loc) const {
    /// step1: judge whether abs(x) = 1
    ///   1. absx = abs(x)
    auto absBaseInit = utils::createEmptyOp(rewriter, loc, baseNum);
    auto absBase = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                          linalg::UnaryFn, linalg::UnaryFnAttr>(
                       rewriter, loc, linalg::UnaryFn::abs, ValueRange(baseNum),
                       ValueRange(absBaseInit))
                       ->getResult(0);

    ///   2. mask0 = cmp_eq(absx, 1)
    auto elementType = getElementTypeOrSelf(baseNum.getType());
    arith::ConstantOp constOne = rewriter.create<arith::ConstantOp>(
        loc, elementType, rewriter.getFloatAttr(elementType, 1.0));
    auto mask0 =
        createCmpOp(rewriter, loc, absBase, constOne, hfusion::CompareFn::veq)
            ->getResult(0);

    /// step2: judge whether abs(y) = inf
    ///   1. absy = abs(y)
    auto absExpInit = utils::createEmptyOp(rewriter, loc, exponent);
    auto absExp = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                         linalg::UnaryFn, linalg::UnaryFnAttr>(
                      rewriter, loc, linalg::UnaryFn::abs, ValueRange(exponent),
                      ValueRange(absExpInit))
                      ->getResult(0);

    ///   2. mask1 = cmp_eq(absy, inf)
    arith::ConstantOp constInf = nullptr;
    if (elementType.isF16()) {
      constInf = rewriter.create<arith::ConstantOp>(
          loc, elementType, rewriter.getFloatAttr(elementType, 0x7C00));
    } else if (elementType.isF32()) {
      constInf = rewriter.create<arith::ConstantOp>(
          loc, elementType, rewriter.getFloatAttr(elementType, 0x7F800000));
    }
    auto mask1 =
        createCmpOp(rewriter, loc, absExp, constInf, hfusion::CompareFn::veq)
            ->getResult(0);

    /// step3: return boundary condition judgement
    /// 1. res = vand(mask0, mask1)
    return createVandOp(rewriter, loc, mask0, mask1)->getResult(0);
  }

  Value getSignbitOfBaseNum(PatternRewriter &rewriter, Location loc,
                            Value baseNum) const {
    auto elementType = getElementTypeOrSelf(baseNum.getType());
    auto bitWidth = elementType.getIntOrFloatBitWidth();
    Type intType = rewriter.getIntegerType(bitWidth);
    ///    1. x_uint = bitcast(x)
    auto shapedType = dyn_cast_if_present<ShapedType>(baseNum.getType());
    auto bitcastEmptyOp =
        utils::createEmptyOpWithTargetElemType(rewriter, loc, baseNum, intType);
    auto bitcastOp = rewriter.create<hfusion::BitcastOp>(
        loc, TypeRange{shapedType.clone(intType)}, ValueRange{baseNum},
        ValueRange{bitcastEmptyOp});

    ///    2. signbit = shr(x_uint, 31)
    arith::ConstantOp shiftValue = rewriter.create<arith::ConstantOp>(
        loc, intType, rewriter.getIntegerAttr(intType, bitWidth - 1));
    auto shrEmptyOp =
        utils::createEmptyOp(rewriter, loc, bitcastOp.getResults()[0]);
    auto signbit =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, loc, hfusion::BinaryFn::shrsi,
            ValueRange({bitcastOp.getResults()[0], shiftValue}),
            ValueRange{shrEmptyOp})
            ->getResult(0);

    ///    3. mask0 = cmp_eq(signbit, -1)
    arith::ConstantOp constOne = rewriter.create<arith::ConstantOp>(
        loc, intType, rewriter.getIntegerAttr(intType, -1));
    return createCmpOp(rewriter, loc, signbit, constOne, CompareFn::veq)
        ->getResult(0);
  }

  Value judgeIntegerValue(PatternRewriter &rewriter, Location loc,
                          Value baseNum, Value exponent) const {
    ///    1. y_floor = cast_floor(y)
    auto floorEmptyOp = utils::createEmptyOp(rewriter, loc, exponent);
    auto floor = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                        linalg::UnaryFn, linalg::UnaryFnAttr>(
                     rewriter, loc, linalg::UnaryFn::floor,
                     ValueRange({exponent}), ValueRange(floorEmptyOp))
                     ->getResult(0);

    ///    2. mask1 = cmp_eq(y, y_floor)
    return createCmpOp(rewriter, loc, floor, exponent, CompareFn::veq)
        ->getResult(0);
  }

  /// when the signbit of base number x is 1 and exponent y is int value
  ///  step1: judge the signbit of base number x
  ///    1. x_uint = bitcast(x)
  ///    2. signbit = shr(x_uint, 31)
  ///    3. mask0 = cmp_eq(signbit, -1)
  ///  step2: judge whether y is an integer value
  ///    1. y_floor = cast_floor(y)
  ///    2. mask1 = cmp_eq(y, y_floor)
  ///  step3.: return negative condition judgement
  ///    1. res = vand(mask0, mask1)
  Value isNegCondition(PatternRewriter &rewriter, Value baseNum, Value exponent,
                       Location loc) const {
    ///  step1: judge the signbit of base number x
    auto isNeg = getSignbitOfBaseNum(rewriter, loc, baseNum);

    ///  step2: judge whether y is an integer value
    auto isInteger = judgeIntegerValue(rewriter, loc, baseNum, exponent);

    ///  step3.: return negative condition judgement
    ///    1. res = vand(mask0, mask1)
    return createVandOp(rewriter, loc, isNeg, isInteger)->getResult(0);
  }

  /// caculate coef of (-1)^y
  /// (-1)^y = [-2 * (|y| % 2) + 1], when y is integer,
  /// otherwise invalid value calculateCoef
  Value calculateCof(PatternRewriter &rewriter, Location loc,
                     Value input) const {
    auto elementType = getElementTypeOrSelf(input.getType());
    arith::ConstantOp positiveOne = rewriter.create<arith::ConstantOp>(
        loc, elementType, rewriter.getFloatAttr(elementType, 1));

    arith::ConstantOp positiveTwo = rewriter.create<arith::ConstantOp>(
        loc, elementType, rewriter.getFloatAttr(elementType, 2));

    arith::ConstantOp negativeTwo = rewriter.create<arith::ConstantOp>(
        loc, elementType, rewriter.getFloatAttr(elementType, -2));

    auto absEmptyOp = utils::createEmptyOp(rewriter, loc, input);
    auto absBase = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                          linalg::UnaryFn, linalg::UnaryFnAttr>(
                       rewriter, loc, linalg::UnaryFn::abs, ValueRange(input),
                       ValueRange(absEmptyOp))
                       ->getResult(0);

    auto modEmptyOp = utils::createEmptyOp(rewriter, loc, input);
    auto mod =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, loc, hfusion::BinaryFn::mod,
            ValueRange({absBase, positiveTwo}), ValueRange(modEmptyOp))
            ->getResult(0);

    auto mulEmptyOp = utils::createEmptyOp(rewriter, loc, input);
    auto mul = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
                   rewriter, loc, linalg::BinaryFn::mul,
                   ValueRange({mod, negativeTwo}), ValueRange(mulEmptyOp))
                   ->getResult(0);

    auto addEmptyOp = utils::createEmptyOp(rewriter, loc, input);
    auto add = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
                   rewriter, loc, linalg::BinaryFn::add,
                   ValueRange({mul, positiveOne}), ValueRange(addEmptyOp))
                   ->getResult(0);

    return add;
  }

  /// calculate ((-1) ^ y) * exp(y * ln|x|), where x is baseNum and y is
  /// exponent
  Value calculateNegativeCompute(PatternRewriter &rewriter, mlir::Value baseNum,
                                 mlir::Value exponent, Location loc) const {
    auto lnEmptyOp = utils::createEmptyOp(rewriter, loc, baseNum);
    auto mulEmptyOp = utils::createEmptyOp(rewriter, loc, baseNum);
    auto coff = calculateCof(rewriter, loc, exponent);

    ///  step1: compute abs(baseNum)
    auto absEmptyOp = utils::createEmptyOp(rewriter, loc, baseNum);
    auto absBase = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                          linalg::UnaryFn, linalg::UnaryFnAttr>(
                       rewriter, loc, linalg::UnaryFn::abs, baseNum,
                       ValueRange(absEmptyOp))
                       ->getResult(0);

    ///  step2: compute ln(abs(baseNum))
    auto lnBase = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                         linalg::UnaryFn, linalg::UnaryFnAttr>(
                      rewriter, loc, linalg::UnaryFn::log,
                      ValueRange({absBase}), ValueRange(lnEmptyOp))
                      ->getResult(0);

    ///  step3: compute exponent*ln(abs(baseNum))
    auto mul = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
                   rewriter, loc, linalg::BinaryFn::mul,
                   ValueRange({lnBase, exponent}), ValueRange(mulEmptyOp))
                   ->getResult(0);

    ///  step4: compute exp(exponent*ln(abs(baseNum)))
    auto expEmptyOp = utils::createEmptyOp(rewriter, loc, baseNum);
    auto exp =
        hfusion::createBinaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                linalg::UnaryFnAttr>(
            rewriter, loc, linalg::UnaryFn::exp, mul, ValueRange(expEmptyOp))
            ->getResult(0);

    ///  step5: compute coef*exp(exponent*ln(abs(baseNum)))
    auto mulCoffEmptyOp = utils::createEmptyOp(rewriter, loc, baseNum);
    auto res = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
                   rewriter, loc, linalg::BinaryFn::mul,
                   ValueRange({exp, coff}), ValueRange(mulCoffEmptyOp))
                   ->getResult(0);
    return res;
  }

  /// calculate exp(y * ln|x|), where x is baseNum and y is exponent
  Value calculatePositiveCompute(PatternRewriter &rewriter, mlir::Value baseNum,
                                 mlir::Value exponent, Location loc) const {
    auto lnEmptyOp = utils::createEmptyOp(rewriter, loc, baseNum);
    auto mulEmptyOp = utils::createEmptyOp(rewriter, loc, baseNum);
    auto resEmptyOp = utils::createEmptyOp(rewriter, loc, baseNum);
    auto absEmptyOp = utils::createEmptyOp(rewriter, loc, baseNum);

    ///  step1: compute abs(baseNum)
    auto absBase = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                          linalg::UnaryFn, linalg::UnaryFnAttr>(
                       rewriter, loc, linalg::UnaryFn::abs, baseNum,
                       ValueRange(absEmptyOp))
                       ->getResult(0);
    ///  step2: compute ln(abs(baseNum))
    auto lnBase = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                         linalg::UnaryFn, linalg::UnaryFnAttr>(
                      rewriter, loc, linalg::UnaryFn::log, ValueRange(absBase),
                      ValueRange(lnEmptyOp))
                      ->getResult(0);

    ///  step3: compute exponent*ln(abs(baseNum))
    auto mul = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                       linalg::BinaryFn, linalg::BinaryFnAttr>(
                   rewriter, loc, linalg::BinaryFn::mul,
                   ValueRange({lnBase, exponent}), ValueRange(mulEmptyOp))
                   ->getResult(0);

    /// step4: compute exp(exponent*ln(abs(baseNum)))
    auto res = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                      linalg::UnaryFnAttr>(
                   rewriter, loc, linalg::UnaryFn::exp, ValueRange(mul),
                   ValueRange(resEmptyOp))
                   ->getResult(0);
    return res;
  }

  Value calculatePower(OpBuilder &rewriter, Location loc, Value baseNum,
                       int exponent) const {
    auto resEmptyOp = utils::createEmptyOp(rewriter, loc, baseNum);
    if (exponent <= 1) {
      return baseNum;
    }
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, linalg::BinaryFn::mul,
               ValueRange({baseNum, calculatePower(rewriter, loc, baseNum,
                                                   exponent - 1)}),
               ValueRange(resEmptyOp))
        ->getResult(0);
  }

  /// pow(x, 0.5) converts to sqrt(x)
  void createSqrtOp(hfusion::ElemwiseBinaryOp op, PatternRewriter &rewriter,
                    Value baseNum) const {
    Location loc = op->getLoc();
    auto resEmptyOp = utils::createEmptyOp(rewriter, loc, baseNum);
    auto res = hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp,
                                      hfusion::UnaryFn, hfusion::UnaryFnAttr>(
                   rewriter, loc, hfusion::UnaryFn::sqrt, ValueRange(baseNum),
                   ValueRange(resEmptyOp))
                   ->getResult(0);
    rewriter.replaceOp(op, res);
  }

  std::optional<float> getFillValue(Operation *fillOp) const {
    Value constValue = fillOp->getOperand(0);
    bool isInt = constValue.getType().isIntOrIndex();
    auto constOp =
        dyn_cast_or_null<arith::ConstantOp>(constValue.getDefiningOp());
    if (!constOp)
      return std::nullopt;
    if (isInt) {
      if (auto attr = dyn_cast<IntegerAttr>(constOp.getValue()))
        return llvm::APIntOps::RoundAPIntToFloat(attr.getValue());
      return std::nullopt;
    }
    if (auto attr = dyn_cast<FloatAttr>(constOp.getValue()))
      return attr.getValue().convertToFloat();
    return std::nullopt;
  }

  arith::ConstantOp getExponentConstOp(Value exponent,
                                       PatternRewriter &rewriter) const {
    if (auto castOp = exponent.getDefiningOp<hfusion::CastOp>()) {
      if (auto fillOp =
              castOp.getDpsInputs()[0].getDefiningOp<linalg::FillOp>()) {
        auto fillValue = getFillValue(fillOp);
        if (!fillValue)
          return nullptr;
        auto loc = castOp->getLoc();
        auto elementType =
            getElementTypeOrSelf(castOp.getDpsInits()[0].getType());
        auto insertInit = rewriter.create<arith::ConstantOp>(
            loc, elementType, rewriter.getFloatAttr(elementType, *fillValue));
        return insertInit;
      }
    }

    if (auto fillOp = exponent.getDefiningOp<linalg::FillOp>()) {
      return dyn_cast_if_present<arith::ConstantOp>(
          fillOp.getInputs()[0].getDefiningOp());
    }
    auto constOp =
        dyn_cast_or_null<arith::ConstantOp>(exponent.getDefiningOp());
    if (constOp == nullptr)
      return constOp;
    auto shapedType = dyn_cast<ShapedType>(constOp.getType());
    if (shapedType) {
      auto denseAttr = dyn_cast<DenseIntOrFPElementsAttr>(constOp.getValue());
      if (!denseAttr || !denseAttr.isSplat())
        return nullptr;
      auto scalarElem =
          getScalarFromConstantOp(rewriter, exponent.getLoc(), constOp);
      if (scalarElem.has_value())
        return dyn_cast_or_null<arith::ConstantOp>(scalarElem->getDefiningOp());
      return nullptr;
    }
    return constOp;
  }

  Value getExponent(PatternRewriter &rewriter, Value baseNum, Value exponent,
                    Location loc) const {
    auto singleElem = singleElemDenseTensorToScalar(exponent, rewriter);
    if (singleElem.has_value()) {
      auto fillEmptyOp = utils::createEmptyOp(rewriter, loc, baseNum);
      return rewriter
          .create<linalg::FillOp>(loc, TypeRange(fillEmptyOp),
                                  ValueRange{singleElem.value()},
                                  ValueRange(fillEmptyOp))
          ->getResult(0);
    }
    return exponent;
  }

  LogicalResult normalizedCstExponentPowf(PatternRewriter &rewriter,
                                          Location loc,
                                          hfusion::ElemwiseBinaryOp op,
                                          Value baseNum, Value exponent) const {
    auto exponentConstOp = getExponentConstOp(exponent, rewriter);
    if (!exponentConstOp)
      return failure();
    auto inType = getElementTypeOrSelf(baseNum.getType());
    auto constFloatAttr = dyn_cast<FloatAttr>(exponentConstOp.getValue());
    if (!constFloatAttr)
      return failure();
    auto constFloatValue = constFloatAttr.getValue();
    llvm::APFloat zeroFloat(constFloatValue.getSemantics(), 0);
    if (constFloatValue.isZero()) {
      auto oneConst = rewriter.create<arith::ConstantOp>(
          op->getLoc(), inType, rewriter.getFloatAttr(inType, 1));
      auto fillEmptyOp = utils::createEmptyOp(rewriter, loc, baseNum);
      auto fillOp = rewriter
                        .create<linalg::FillOp>(loc, TypeRange(fillEmptyOp),
                                                ValueRange{oneConst},
                                                ValueRange(fillEmptyOp))
                        ->getResult(0);
      rewriter.replaceOp(op, fillOp);
      return success();
    }

    llvm::APFloat halfFloat(constFloatValue.getSemantics(), "5e-1");
    if (constFloatValue == halfFloat) {
      createSqrtOp(op, rewriter, baseNum);
      return success();
    }

    float constValue = constFloatValue.convertToFloat();
    float intValue = std::round(constValue);
    const int upperLimit = 3;
    if (constFloatValue.isInteger() && intValue <= upperLimit &&
        intValue >= 1) {
      auto resPower =
          calculatePower(rewriter, loc, baseNum, static_cast<int>(intValue));
      rewriter.replaceOp(op, resPower);
      return success();
    }
    return failure();
  }

  /// is_inf = !(abs(input) == inf)
  Value isFinite(PatternRewriter &rewriter, Location loc, Value input) const {
    auto elementType = getElementTypeOrSelf(input.getType());
    // constantOp for inf
    auto constInf = utils::createConstantOp<double>(
        rewriter, loc, elementType, std::numeric_limits<double>::infinity());
    /// abs_input = abs(input)
    auto absInit = utils::createEmptyOp(rewriter, loc, input);
    auto absInput =
        hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                               linalg::UnaryFnAttr>(
            rewriter, loc, linalg::UnaryFn::abs, ValueRange(input),
            ValueRange(absInit))
            ->getResult(0);

    /// is_infinite = abs_input == inf
    auto isInfinite =
        createCmpOp(rewriter, loc, absInput, constInf, hfusion::CompareFn::veq)
            ->getResult(0);
    auto isFiniteInit = utils::createEmptyOp(rewriter, loc, isInfinite);

    /// is_finite = !is_infinite
    return hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                                  hfusion::UnaryFnAttr>(
               rewriter, loc, hfusion::UnaryFn::vnot, ValueRange(isInfinite),
               ValueRange(isFiniteInit))
        ->getResult(0);
  }

  /// is_nan = x < 0 and x is finite and y is finite and y is not integer
  Value isPowfNanResult(PatternRewriter &rewriter, Location loc, Value baseNum,
                        Value exponent) const {
    /// step1: mask1 = x < 0 and x is finite
    ///   1. is_neg = x < 0
    auto constZero = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getF32Type(),
        rewriter.getFloatAttr(rewriter.getF32Type(), 0.0));
    auto isNeg =
        createCmpOp(rewriter, loc, baseNum, constZero, hfusion::CompareFn::vlt)
            ->getResult(0);
    ///   2. is_x_finite = is_finite(x)
    auto isXFinite = isFinite(rewriter, loc, baseNum);
    auto mask1 = createVandOp(rewriter, loc, isNeg, isXFinite)->getResult(0);

    /// step2: mask2 = y is finite and y is not integer
    ///   1. is_y_finite = is_finite(y)
    auto isYFinite = isFinite(rewriter, loc, exponent);
    ///   2. is_y_float = !isInteger(y)
    auto isInteger = judgeIntegerValue(rewriter, loc, baseNum, exponent);
    auto vnotInit = utils::createEmptyOp(rewriter, loc, isInteger);
    auto isYFloat =
        hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                               hfusion::UnaryFnAttr>(
            rewriter, loc, hfusion::UnaryFn::vnot, ValueRange(isInteger),
            ValueRange(vnotInit))
            ->getResult(0);
    auto mask2 = createVandOp(rewriter, loc, isYFinite, isYFloat)->getResult(0);

    /// step3: is_nan = mask1 and mask2
    return createVandOp(rewriter, loc, mask1, mask2)->getResult(0);
  }

  // is_zero_pow_zero = y == 0
  Value isZeroPowZeroResult(PatternRewriter &rewriter, Location loc,
                            Value exponent) const {
    /// step1: mask = y == 0
    auto constZero = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getF32Type(),
        rewriter.getFloatAttr(rewriter.getF32Type(), 0.0));
    auto mask =
        createCmpOp(rewriter, loc, exponent, constZero, hfusion::CompareFn::veq)
            ->getResult(0);
    return mask;
  }

  LogicalResult normalizePowf(PatternRewriter &rewriter,
                              hfusion::ElemwiseBinaryOp op) const {
    auto inputs = op.getDpsInputs();
    Value baseNum = inputs[0];
    Value exponent = inputs[1];
    Location loc = op->getLoc();
    if (succeeded(
            normalizedCstExponentPowf(rewriter, loc, op, baseNum, exponent)))
      return success();

    // after support scalar value for hfusion op, delete the getExponet func
    // here and directly use the exponent
    auto expTensor = getExponent(rewriter, baseNum, exponent, loc);
    Value isNegativeCond = isNegCondition(rewriter, baseNum, expTensor, loc);
    Value negComRes =
        calculateNegativeCompute(rewriter, baseNum, expTensor, loc);
    Value posComRes =
        calculatePositiveCompute(rewriter, baseNum, exponent, loc);
    auto partialRes0InitOp = utils::createEmptyOp(rewriter, loc, baseNum);
    auto partialRes0 =
        rewriter
            .create<hfusion::SelectOp>(
                loc, TypeRange(partialRes0InitOp),
                ValueRange({isNegativeCond, negComRes, posComRes}),
                ValueRange(partialRes0InitOp))
            ->getResult(0);

    auto inType = getElementTypeOrSelf(baseNum.getType());
    Value constOne = rewriter.create<arith::ConstantOp>(
        loc, inType, rewriter.getFloatAttr(inType, 1.0));
    Value boundaryCondForOne =
        genBoundaryConditionForOne(rewriter, baseNum, expTensor, loc);
    auto partialRes1InitOp = utils::createEmptyOp(rewriter, loc, baseNum);
    auto partialRes1 =
        rewriter
            .create<hfusion::SelectOp>(
                loc, TypeRange(partialRes1InitOp),
                ValueRange({boundaryCondForOne, constOne, partialRes0}),
                ValueRange(partialRes1InitOp))
            ->getResult(0);

    auto floatTy = cast<mlir::FloatType>(inType);
    Value constNan = rewriter.create<arith::ConstantOp>(
        loc, inType,
        rewriter.getFloatAttr(inType,
                              APFloat::getNaN(floatTy.getFloatSemantics())));
    Value isNanCond = isPowfNanResult(rewriter, loc, baseNum, expTensor);
    auto partialRes2InitOp = utils::createEmptyOp(rewriter, loc, baseNum);
    auto partialRes2 = rewriter
                           .create<hfusion::SelectOp>(
                               loc, TypeRange(partialRes2InitOp),
                               ValueRange({isNanCond, constNan, partialRes1}),
                               ValueRange(partialRes2InitOp))
                           ->getResult(0);

    Value isZeroPowZeroCond = isZeroPowZeroResult(rewriter, loc, exponent);
    auto partialRes3InitOp = utils::createEmptyOp(rewriter, loc, baseNum);
    auto partialRes3 =
        rewriter
            .create<hfusion::SelectOp>(
                loc, TypeRange(partialRes3InitOp),
                ValueRange({isZeroPowZeroCond, constOne, partialRes2}),
                ValueRange(partialRes3InitOp))
            ->getResult(0);

    rewriter.replaceOp(op, partialRes3);
    return success();
  }

  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }
    if (op.getFun() != hfusion::BinaryFn::powf) {
      return failure();
    }

    auto inputs = op.getDpsInputs();
    Value baseNum = inputs[0];
    auto inType = getElementTypeOrSelf(baseNum.getType());
    if (!inType.isF16() && !inType.isF32())
      return failure();

    return normalizePowf(rewriter, op);
  }
};

/// Compensate signed i32 floor/ceil and preserve the legacy path otherwise.
/// The legacy floating-point normalization is as follows:
/// eg.
///   %res = ceildivsi/floordivsi %lhs, %rhs : i8
/// is normalized to
///   %lhsF32 = cast %src i8 to f32
///   %rhsF32 = cast %rhs i8 to f32
///   %divF32 = div %lhsF32, %rhsF32 : f32
///   %castF32 = ceilop/floorop %divF32
///   %res = cast %castF32 f32 to i8
struct NormalizeCDivandFloorDivIntOp
    : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    auto fun = op.getFun();
    if (!(fun == hfusion::BinaryFn::ceildivsi ||
          fun == hfusion::BinaryFn::ceildivui ||
          fun == hfusion::BinaryFn::floordivsi)) {
      return failure();
    }

    auto resTensor = op.getResultTensors()[0];
    auto resTy = dyn_cast<TensorType>(resTensor.getType());
    auto elemTySrc = getElementTypeOrSelf(resTy);
    if (!elemTySrc.isInteger()) {
      return failure();
    }

    // step1. res = divWithRoundMode(x, y, FLOOR/CEIL)
    rewriter.setInsertionPoint(op);
    auto inputs = llvm::to_vector(op.getDpsInputs());
    auto loc = op->getLoc();

    hfusion::RoundMode roundMode = (fun == hfusion::BinaryFn::ceildivsi ||
                                    fun == hfusion::BinaryFn::ceildivui)
                                       ? hfusion::RoundMode::CEIL
                                       : hfusion::RoundMode::FLOOR;
    if (fun != hfusion::BinaryFn::ceildivui && elemTySrc.isInteger(32)) {
      Value result =
          A3IntegerDivisionBuilder(rewriter, loc, op.getDpsInits()[0])
              .build(inputs[0], inputs[1], roundMode);
      rewriter.replaceOp(op, result);
      return success();
    }
    if (fun == hfusion::BinaryFn::ceildivui) {
      assert(elemTySrc.isInteger(8));
      inputs[0] = hfusion::castTo(rewriter, inputs[0], rewriter.getF32Type(),
                                  hfusion::TypeFn::cast_unsigned);
      inputs[1] = hfusion::castTo(rewriter, inputs[1], rewriter.getF32Type(),
                                  hfusion::TypeFn::cast_unsigned);
      auto res =
          hfusion::divWithRoundMode(rewriter, loc, rewriter.getF32Type(),
                                    inputs[0], inputs[1], resTensor, roundMode);
      res = hfusion::castTo(rewriter, res, rewriter.getI32Type(), roundMode);
      res = hfusion::castTo(rewriter, res, rewriter.getF16Type());
      res = hfusion::castTo(rewriter, res, elemTySrc, hfusion::RoundMode::TRUNC,
                            /*dst=*/std::nullopt,
                            /*enableOverflow=*/false,
                            hfusion::TypeFn::cast_unsigned);
      rewriter.replaceOp(op, res);
    } else {
      auto res = hfusion::divWithRoundMode(rewriter, loc, elemTySrc, inputs[0],
                                           inputs[1], resTensor, roundMode);
      rewriter.replaceOp(op, res);
    }
    return success();
  }
};

static void replaceF16ResultsWithF32(const SmallVector<Value> &oldResults,
                                     const SmallVector<Value> &newResults,
                                     PatternRewriter &rewriter) {
  assert(oldResults.size() == newResults.size() &&
         "result sizes mismatch when replace op results");
  for (const auto [idx, oldResult] : llvm::enumerate(oldResults)) {
    Value newResult = newResults[idx];
    if (!isF16ElemType(oldResult.getType())) {
      rewriter.replaceAllUsesWith(oldResult, newResult);
      continue;
    }

    Value castResult = castTo(rewriter, newResult, rewriter.getF16Type());
    rewriter.replaceAllUsesWith(oldResult, castResult);
  }
}

/// normalize f16 reduce_sum as bellow for high precision
/// eg.
///    reduce_sum f16
/// is normalized to
///    cast f16 to f32
///    reduce_sum f32
///    cast f32 to f16
struct NormalizeF16ReduceSum : public OpRewritePattern<linalg::ReduceOp> {
public:
  using OpRewritePattern<linalg::ReduceOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    SmallVector<Value> inputs = op.getInputs();
    SmallVector<Value> inits = op.getInits();

    if (!hasF16ElemType(inputs) && !hasF16ElemType(inits)) {
      return failure();
    }

    if (!shouldComputeF16ToF32(op)) {
      return failure();
    }

    SmallVector<Value> newInputs =
        normalizeSrcToTargetType<float, Float32Type>(rewriter, inputs);
    SmallVector<Value> newInits =
        normalizeSrcToTargetType<float, Float32Type>(rewriter, inits);
    Operation *newOp =
        createNewReduceOp(op, rewriter, rewriter.getF16Type(),
                          rewriter.getF32Type(), newInputs, newInits);
    replaceF16ResultsWithF32(op->getResults(), newOp->getResults(), rewriter);

    return success();
  }

private:
  bool shouldComputeF16ToF32(linalg::ReduceOp op) const {
    Block *block = &op.getRegion().front();
    for (Operation &bodyOp : *block) {
      if (dyn_cast_or_null<arith::AddFOp>(bodyOp)) {
        return true;
      }
    }
    return false;
  }
};

// ===----------------------------------------------------------------------===//
// VReduceOp RA [b, r, a]-> transpose [b, a, r] + AR reduce [b, a]
// ===----------------------------------------------------------------------===//

/// Normalize reduceRa_with_index to transpose + reduceAR_with_index +
/// reshape so its performance will be better in some cases
///
/// e.g.
/// %reduced:2 = hfusion.reduce_with_index
///               ins(%0, %1 : tensor<64x32xf32>, tensor<64x32xi32>)
///               outs(%25, %26 : tensor<32xf32>, tensor<32xi32>)
///               dimensions = [0]
///
/// will be normalized to
///
/// %empty_0 = tensor.empty() : tensor<32x64xf32>
/// %transposed_0 = linalg.transpose ins(%0 : tensor<64x32xf32>)
///                   outs(%empty_0 : tensor<32x64xf32>)
///                   permutation = [1, 0]
/// %empty_1 = tensor.empty() : tensor<32x64xi32>
/// %transposed_1 = linalg.transpose ins(%0 : tensor<64x32xi32>)
///                   outs(%empty_1 : tensor<32x64xi32>) permutation = [1,
///                   0]
/// %reduced:2 = hfusion.reduce_with_index
///     ins(%transposed_0, %transposed_1 : tensor<32x64xf32>,
///     tensor<32x64xi32>) outs(%25, %26 : tensor<32xf32>, tensor<32xi32>)
///     dimensions = [1]

struct ReduceWithIndexRAHighPerformance
    : public OpRewritePattern<hfusion::ReduceWithIndexOp> {
  using OpRewritePattern<hfusion::ReduceWithIndexOp>::OpRewritePattern;

  static Value getTransposedValue(Value source, const Location loc,
                                  PatternRewriter &rewriter,
                                  llvm::ArrayRef<int> order) {
    auto sourceType = cast<RankedTensorType>(source.getType());
    auto sourceRank = sourceType.getRank();

    SmallVector<int64_t> perm(order);
    SmallVector<int64_t> originalShape(sourceType.getShape());
    SmallVector<int64_t> transposedShape(sourceRank);
    for (int64_t i = 0; i < sourceRank; i++) {
      transposedShape[i] = originalShape[perm[i]];
    }

    Value transposeInit = rewriter.create<tensor::EmptyOp>(
        loc, transposedShape, sourceType.getElementType());

    Value transpose =
        rewriter.create<linalg::TransposeOp>(loc, source, transposeInit, perm)
            .getResults()[0];

    return transpose;
  }

  // limitation of memref'shape from hivm::transposeOp
  // if we have a tensor like [b, r, a]
  // if eleType is float16
  // The strides of both r, a need to be divisible by 16.
  // if eleType is float32
  // The stride of a or r needs to be divisible by 16,
  // and the other's needs to be divisible by 8.
  // reducedim must be a single one
  static bool
  isSizeCompatibleForTransposeForReduceOp(PatternRewriter &rewriter, Value src,
                                          SmallVector<int64_t> srcShape,
                                          int reduceDim) {
    auto floatEleType =
        dyn_cast<FloatType>(getElementTypeOrSelf(src.getType()));
    // at this level
    // reduce int have been transformed into reduce float for now
    if (!floatEleType) {
      return false;
    }
    const unsigned num_per_block =
        utils::INTR_BYTES_PER_BLOCK /
        (floatEleType.getWidth() / utils::INTR_BITS_PER_BYTE);

    // get total A axis size
    int totalRShape = srcShape[reduceDim];
    int totalAShape = 1;
    for (size_t i = static_cast<size_t>(reduceDim) + 1lu; i < srcShape.size();
         i++) {
      totalAShape *= srcShape[i];
    }

    // refer to the num of the registers
    // used in transpose operation
    const int registerCount = 16;

    if ((totalRShape % num_per_block == 0 &&
         totalAShape % registerCount == 0) ||
        (totalAShape % num_per_block == 0 && totalRShape % registerCount == 0))
      return true;

    return false;
  }

  Value reshapeOpRewriterHelper(Value input, ArrayRef<int64_t> reshape,
                                PatternRewriter &rewriter, Location loc) const {
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    // Prepare reshaped tensor type
    auto reshapeType =
        RankedTensorType::get(reshape, inputType.getElementType());
    // Prepare reshape info value
    auto reshapeInfo = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI64TensorAttr(reshape));
    return rewriter.create<tensor::ReshapeOp>(loc, reshapeType, input,
                                              reshapeInfo);
  }

  LogicalResult matchAndRewrite(hfusion::ReduceWithIndexOp op,
                                PatternRewriter &rewriter) const override {
    // reduceOp only handles tensors
    auto loc = op.getLoc();
    auto src = op.getInputs()[0];
    ShapedType srcShapeType = cast<ShapedType>(src.getType());
    ArrayRef<int64_t> srcShape = srcShapeType.getShape();

    auto srcShapeRank = srcShapeType.getRank();

    // only support one axis reduce
    // only handle transpose of ra
    auto reduceDims = op.getDimensions();
    auto reduceDim = reduceDims[0];
    if (reduceDims.size() > 1 || reduceDim == srcShapeRank - 1) {
      return failure();
    }

    SmallVector<Value> newInputs;
    newInputs.insert(newInputs.end(), op.getInputs().begin(),
                     op.getInputs().end());

    if (!isSizeCompatibleForTransposeForReduceOp(
            rewriter, src, SmallVector<int64_t>{srcShape}, reduceDim)) {
      return failure();
    }

    // knowing that we are processing with reduce ra with index
    // then we transpose the tensor
    // create transposeOp
    SmallVector<int32_t> transposePerm;
    for (int i = 0; i < srcShapeRank; i++) {
      if (i != reduceDim)
        transposePerm.push_back(i);
    }
    transposePerm.push_back(reduceDim);

    // create mapper to map the inputs to the new reduce op
    IRMapping mapper;
    for (const auto &[idx, operand] : llvm::enumerate(op.getInputs())) {
      newInputs[idx] = getTransposedValue(newInputs[idx], loc, rewriter,
                                          ArrayRef<int32_t>(transposePerm));
      mapper.map(operand, newInputs[idx]);
    }

    // clone & replace the reduceOp
    SmallVector<int64_t> newReduceDim{srcShapeRank - 1};
    auto newReduceOp = rewriter.clone(*op, mapper);
    dyn_cast<hfusion::ReduceWithIndexOp>(newReduceOp)
        .setDimensions(ArrayRef<int64_t>(newReduceDim));

    rewriter.replaceOp(op, newReduceOp);
    return success();
  }
};

/// Normalize signed or unsigned mulext(x, y) as below.
/// inputs: N-bit number x, y
/// step1: perform extension to generate 2N-bit operands from x and y
/// step2: multiply 2N-bit x and y to get mul_res
/// step3: get the high half of the operand by N-bit-right-shifting mul_res
/// step4: get the low half of the operand by N-bit-left-shifting
/// and later N-bit-right-shifting mul_res
/// step5: cast result back to origin type
/// outputs: the N-bit low and the N-bit high halves of the product.
template <typename MulExtOpType, bool IsUnsigned = false>
class NormalizeMulExtOp : public OpRewritePattern<MulExtOpType> {
public:
  using OpRewritePattern<MulExtOpType>::OpRewritePattern;
  LogicalResult matchAndRewrite(MulExtOpType op,
                                PatternRewriter &rewriter) const override {
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    auto lhsType = getElementTypeOrSelf(lhs.getType());
    auto rhsType = getElementTypeOrSelf(rhs.getType());
    if (!lhsType.isInteger(8) || !rhsType.isInteger(8)) {
      return failure();
    }

    // step1: perform extension.
    constexpr hfusion::TypeFn castKind = IsUnsigned
                                             ? hfusion::TypeFn::cast_unsigned
                                             : hfusion::TypeFn::cast_signed;
    Value lhsI16 =
        hfusion::castTo(rewriter, lhs, rewriter.getI16Type(), castKind);
    Value rhsI16 =
        hfusion::castTo(rewriter, rhs, rewriter.getI16Type(), castKind);

    // step2: multiply
    auto loc = op.getLoc();
    auto mulInit = utils::createEmptyOp(rewriter, loc, lhsI16);
    auto mulRes =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange({lhsI16, rhsI16}),
            ValueRange(mulInit))
            ->getResult(0);

    // step3: get the high half of the operand
    auto bitWidth = lhsType.getIntOrFloatBitWidth();
    arith::ConstantOp shiftValue = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI16Type(),
        rewriter.getIntegerAttr(rewriter.getI16Type(), bitWidth));
    auto shrHighBitInit = utils::createEmptyOp(rewriter, loc, lhsI16);
    auto shrHighBit =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, loc,
            IsUnsigned ? hfusion::BinaryFn::shrui : hfusion::BinaryFn::shrsi,
            ValueRange{mulRes, shiftValue}, ValueRange(shrHighBitInit))
            ->getResult(0);

    // step4: get the low half of the operand
    auto shlInit = utils::createEmptyOp(rewriter, loc, lhsI16);
    auto shlRes =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, loc, hfusion::BinaryFn::shli,
            ValueRange{mulRes, shiftValue}, ValueRange(shlInit))
            ->getResult(0);
    auto shrLowBitInit = utils::createEmptyOp(rewriter, loc, lhsI16);
    auto shrLowBit =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, loc,
            IsUnsigned ? hfusion::BinaryFn::shrui : hfusion::BinaryFn::shrsi,
            ValueRange{shlRes, shiftValue}, ValueRange(shrLowBitInit))
            ->getResult(0);

    // step5: cast result back to origin type i8
    auto roundMode = hfusion::RoundMode::TRUNCWITHOVERFLOW;
    auto highBitI8 =
        hfusion::castTo(rewriter, shrHighBit, rewriter.getI8Type(), roundMode);
    auto lowBitI8 =
        hfusion::castTo(rewriter, shrLowBit, rewriter.getI8Type(), roundMode);
    rewriter.replaceOp(op, {lowBitI8, highBitI8});
    return success();
  }
};

/// Normalize Powi from I8/I16 to Powf F32
/// Compute with F32, then cast back to I8/I16
/// For example:
/// result = hfusion.powi(i8 x, i8y)
/// is legalized to
/// x_1 = cast x from i8 to f32
/// y_1 = cast y from i8 to f32
/// z_1 = hfusion.powf(f32 x_1, f32 y_1)
/// result = cast z_1 from f32 to i8
struct NormalizeVPowiToPowf
    : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getFun() != hfusion::BinaryFn::powi) {
      return rewriter.notifyMatchFailure(op, "Doesn't match powi");
    }

    SmallVector<Value> inputs = op.getInputs();
    SmallVector<Value> outputs = op.getOutputs();
    SmallVector<Value> newInputs;
    SmallVector<Value> newOutputs;
    if (allI8ElemType(inputs) && allI8ElemType(outputs)) {
      newInputs =
          normalizeSrcToTargetType<int8_t, Float32Type>(rewriter, inputs);
      newOutputs =
          normalizeSrcToTargetType<int8_t, Float32Type>(rewriter, outputs);
    } else if (allI16ElemType(inputs) && allI16ElemType(outputs)) {
      newInputs =
          normalizeSrcToTargetType<int16_t, Float32Type>(rewriter, inputs);
      newOutputs =
          normalizeSrcToTargetType<int16_t, Float32Type>(rewriter, outputs);
    } else {
      return rewriter.notifyMatchFailure(op, "powi type is not i8 nor i16");
    }
    Operation *newOp =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(rewriter, op->getLoc(),
                                                       hfusion::BinaryFn::powf,
                                                       newInputs, newOutputs);
    if (allI8ElemType(outputs)) {
      replaceI8ResultsWithTargetType(op->getResults(), newOp->getResults(),
                                     rewriter);
    } else if (allI16ElemType(outputs)) {
      replaceI16ResultsWithTargetType(op->getResults(), newOp->getResults(),
                                      rewriter);
    }
    return success();
  }
};

/// Normalize maxnumf (minnumf) to maxf (minf).
/// eg.
/// dst = hfusion.elemwise_binary {maxnumf} (src0, src1)
/// is normalized to:
///   base = hfusion.elemwise_binary {maxf} (src0, src1)
///   src0_nan_mask = hfusion.isnan(src0)
///   tmp  = hfusion.select(src0_nan_mask, src1, base)
///   src1_nan_mask = hfusion.isnan(src1)
///   dst  = hfusion.select(src1_nan_mask, src0, tmp)
///
/// This implements "number-aware" min/max:
/// - if exactly one operand is NaN -> returns the other operand
/// - if both operands are NaN -> returns NaN
template <BinaryFn funFrom>
struct NormalizeMinMaxNumFOp
    : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;
  virtual ~NormalizeMinMaxNumFOp() = default;
  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    static_assert(funFrom == BinaryFn::maxnumf || funFrom == BinaryFn::minnumf,
                  "Argument mismatch. NormaliseMinMaxNumFOp expects "
                  "hfusion::BinaryFn::maxnumf or hfusion::BinaryFn::minnumf");
    if (!op.hasPureTensorSemantics())
      return failure();
    if (op.getFun() != funFrom)
      return failure();
    constexpr auto funTo =
        (funFrom == BinaryFn::maxnumf) ? BinaryFn::maxf : BinaryFn::minf;
    Value res = rewriteMinMaxNumFOp<funTo>(op, rewriter);
    rewriter.replaceOp(op, res);
    return success();
  }

private:
  /// Normalize maxnumf (minnumf) to maxf (minf).
  /// See comment before struct definition.
  template <hfusion::BinaryFn hfusionFn>
  Value rewriteMinMaxNumFOp(hfusion::ElemwiseBinaryOp op,
                            PatternRewriter &rewriter) const {
    static_assert(
        hfusionFn == BinaryFn::maxf || hfusionFn == BinaryFn::minf,
        "Normalization hfusion::BinaryFn::maxnumf (minnumf) allows "
        "only hfusion::BinaryFn::maxf (minf) to be used for replacement");
    Location loc = op->getLoc();
    Value src0 = op.getInputs()[0];
    Value src1 = op.getInputs()[1];
    // Masks: same shape as src tensors, element type i1.
    auto isNanResultTensorType =
        utils::getTensorTypeWithSameShape(src0.getType(), rewriter.getI1Type());
    // src0_nan_mask = hfusion.isnan(src0)
    Value src0NanMask =
        rewriter.create<IsNanOp>(loc, isNanResultTensorType, src0)
            ->getResult(0);
    // src1_nan_mask = hfusion.isnan(src1)
    Value src1NanMask =
        rewriter.create<IsNanOp>(loc, isNanResultTensorType, src1)
            ->getResult(0);

    // base = hfusion.elemwise_binary {maxf|minf} (src0, src1)
    auto baseOut = utils::createEmptyOp(rewriter, loc, src0);
    auto baseOp = createBinaryOp<ElemwiseBinaryOp, BinaryFn, BinaryFnAttr>(
        rewriter, loc, hfusionFn, ValueRange({src0, src1}),
        ValueRange(baseOut));
    Value base = baseOp->getResult(0);

    // tmp = hfusion.select(src0_nan_mask, src1, base)
    auto tmpOut = utils::createEmptyOp(rewriter, loc, src0);
    auto tmpOp = rewriter.create<SelectOp>(
        loc, TypeRange{tmpOut}, ValueRange({src0NanMask, src1, base}),
        ValueRange(tmpOut));
    Value tmp = tmpOp->getResult(0);

    // res = hfusion.select(src1_nan_mask, src0, tmp)
    auto resOut = utils::createEmptyOp(rewriter, loc, src0);
    auto resOp = rewriter.create<SelectOp>(loc, TypeRange{resOut},
                                           ValueRange({src1NanMask, src0, tmp}),
                                           ValueRange(resOut));
    return resOp->getResult(0);
  }
};

/// Normalize a maxnumf/minnumf reduction to maximumf/minimumf after replacing
/// NaN elements in the input with the corresponding reduction identity.
///
/// This preserves the number-aware semantics expected by maxnumf/minnumf while
/// using the NaN-propagating reduction supported by the target.
struct NormalizeReduceMinMaxNumFOp : public OpRewritePattern<linalg::ReduceOp> {
public:
  using OpRewritePattern<linalg::ReduceOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();

    Block &body = op.getCombiner().front();
    auto yieldOp = dyn_cast<linalg::YieldOp>(body.getTerminator());
    if (!yieldOp || yieldOp.getValues().size() != 1)
      return failure();

    Operation *bodyOp = yieldOp.getValues()[0].getDefiningOp();
    bool isMax = isa_and_nonnull<arith::MaxNumFOp>(bodyOp);
    if (!isMax && !isa_and_nonnull<arith::MinNumFOp>(bodyOp))
      return failure();

    Value src = op.getInputs().front();
    Type elemType = getElementTypeOrSelf(src.getType());
    if (!isa<FloatType>(elemType))
      return failure();

    Location loc = op.getLoc();
    double identity = isMax ? -std::numeric_limits<double>::infinity()
                            : std::numeric_limits<double>::infinity();
    Value identityValue =
        utils::createConstantOp<double>(rewriter, loc, elemType, identity);
    auto maskType =
        utils::getTensorTypeWithSameShape(src.getType(), rewriter.getI1Type());
    Value nanMask =
        rewriter.create<hfusion::IsNanOp>(loc, maskType, src)->getResult(0);
    Value selectOut = utils::createEmptyOp(rewriter, loc, src);
    Value newSrc =
        rewriter
            .create<hfusion::SelectOp>(loc, TypeRange{selectOut.getType()},
                                       ValueRange{nanMask, identityValue, src},
                                       ValueRange{selectOut})
            ->getResult(0);

    rewriter.modifyOpInPlace(op, [&]() { op->setOperand(0, newSrc); });
    PatternRewriter::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(bodyOp);
    Operation *newBodyOp =
        isMax ? static_cast<Operation *>(rewriter.create<arith::MaximumFOp>(
                    bodyOp->getLoc(), bodyOp->getOperand(0),
                    bodyOp->getOperand(1)))
              : static_cast<Operation *>(rewriter.create<arith::MinimumFOp>(
                    bodyOp->getLoc(), bodyOp->getOperand(0),
                    bodyOp->getOperand(1)));
    rewriter.replaceOp(bodyOp, newBodyOp->getResults());
    return success();
  }
};

template <>
struct NormalizeToTargetType<bool, hfusion::InterleaveOp>
    : public OpRewritePattern<hfusion::InterleaveOp> {
public:
  using OpRewritePattern<hfusion::InterleaveOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::InterleaveOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> inputs = op.getInput();
    SmallVector<Value> inits = op.getODSResults(0);
    if (!hasI1ElemType(inputs) && !hasI1ElemType(inits)) {
      return failure();
    }

    auto newInputs =
        normalizeSrcToTargetType<bool, Float16Type>(rewriter, inputs);
    auto newInits =
        normalizeSrcToTargetType<bool, Float16Type>(rewriter, inits);
    Operation *newOp =
        createInterleaveLikeOp(op, newInputs, newInits, rewriter);
    replaceI1ResultsWithTargetType(op->getResults(), newOp->getResults(),
                                   rewriter, false);

    return success();
  }
};

template <>
struct NormalizeToTargetType<bool, linalg::BroadcastOp>
    : public OpRewritePattern<linalg::BroadcastOp> {
public:
  using OpRewritePattern<linalg::BroadcastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::BroadcastOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    Value input = op.getInput();
    Value init = op.getInit();
    Location loc = op.getLoc();

    if (!isI1ElemType(input.getType()) && !isI1ElemType(init.getType())) {
      return failure();
    }

    Value newInput = hfusion::castTo(rewriter, input, rewriter.getF16Type(),
                                     hfusion::RoundMode::TRUNC);
    Value newInit = utils::createEmptyOpWithTargetElemType(
        rewriter, loc, init, rewriter.getF16Type());
    Value newBrcOp = rewriter
                         .create<linalg::BroadcastOp>(loc, newInput, newInit,
                                                      op.getDimensionsAttr())
                         ->getResult(0);
    Value newResult = hfusion::castTo(rewriter, newBrcOp, rewriter.getI1Type(),
                                      hfusion::RoundMode::TRUNC, init,
                                      /* enableOverflow = */ false);

    rewriter.replaceAllUsesWith(op->getResult(0), newResult);
    rewriter.eraseOp(op);
    return success();
  }
};

struct NormalizeGatherMaskOp : public OpRewritePattern<hfusion::GatherMaskOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::GatherMaskOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();

    auto srcElemTy = getElementTypeOrSelf(op.getSrc().getType());
    auto maskElemTy = getElementTypeOrSelf(op.getMask().getType());

    bool isSrcNeedCast = srcElemTy.isInteger(1) || srcElemTy.isInteger(8);
    bool isMaskNeedCast = maskElemTy.isInteger(8);

    if (!isSrcNeedCast && !isMaskNeedCast)
      return failure();

    if (!maskElemTy.isInteger(8) && !maskElemTy.isInteger(1))
      return failure();

    Location loc = op->getLoc();
    Value src = op.getSrc();
    Value mask = op.getMask();
    Value initData = op.getInit()[0];
    Value initSize = op.getInit()[1];

    const int64_t srcBitWidth =
        static_cast<int64_t>(srcElemTy.getIntOrFloatBitWidth());

    if (isSrcNeedCast) {
      src = hfusion::castTo(rewriter, src, rewriter.getF16Type(),
                            hfusion::RoundMode::RINT);
      initData = hfusion::castTo(rewriter, initData, rewriter.getF16Type(),
                                 hfusion::RoundMode::RINT);
    }

    if (isMaskNeedCast) {
      mask = hfusion::castTo(rewriter, mask, rewriter.getI1Type(),
                             hfusion::RoundMode::RINT);
    }

    auto newOp = rewriter.create<hfusion::GatherMaskOp>(
        loc, src, mask, ValueRange{initData, initSize});

    Value finalResult = newOp->getResults()[0];
    if (isSrcNeedCast) {
      finalResult = hfusion::castTo(rewriter, finalResult,
                                    rewriter.getIntegerType(srcBitWidth),
                                    hfusion::RoundMode::RINT);
    }
    Value finalSize = newOp->getResults()[1];

    rewriter.replaceOp(op, {finalResult, finalSize});
    return success();
  }
};

template <typename MatmulOpType>
struct NormalizeMatMulBase : public OpRewritePattern<MatmulOpType> {
  using OpRewritePattern<MatmulOpType>::OpRewritePattern;

  LogicalResult matchAndRewrite(MatmulOpType op,
                                PatternRewriter &rewriter) const override {

    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    auto dpsOp = cast<DestinationStyleOpInterface>(op.getOperation());
    Value output = dpsOp.getDpsInits()[0];
    if (!isF16ElemType(output.getType())) {
      return failure();
    }

    auto inputs = dpsOp.getDpsInputs();
    Value lhs = inputs[0];
    Value rhs = inputs[1];

    Value outputF32 = hfusion::castTo(rewriter, output, rewriter.getF32Type());

    auto newOp = rewriter.create<MatmulOpType>(op.getLoc(), outputF32.getType(),
                                               ValueRange{lhs, rhs}, outputF32);

    Value resultF16 =
        hfusion::castTo(rewriter, newOp.getResult(0), rewriter.getF16Type());

    rewriter.replaceAllUsesWith(op.getResult(0), resultF16);
    return success();
  }
};

// Lowers erfinv(x) with the same piecewise approximation used before:
//   w = -log(1 - x^2)
//   t = w - 2.5            if w < 5
//     = sqrt(w) - 3.0      otherwise
//   P_lo(t) = ((((((((a0 * t + a1) * t + a2) * t + a3) * t + a4) * t + a5) *
//                 t + a6) * t + a7) * t + a8)
//   P_hi(t) = ((((((((b0 * t + b1) * t + b2) * t + b3) * t + b4) * t + b5) *
//                 t + b6) * t + b7) * t + b8)
//   erfinv(x) ~= x * (w < 5 ? P_lo(t) : P_hi(t))
//   erfinv(+/-1) = +/-inf
struct NormalizeErfInvOp : public OpRewritePattern<hfusion::ErfInvOp> {
  using OpRewritePattern<hfusion::ErfInvOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ErfInvOp op,
                                PatternRewriter &rewriter) const override {
    Value input = op.getInput();
    auto inType = getElementTypeOrSelf(input.getType());
    if (!inType.isF16() && !inType.isF32()) {
      return failure();
    }

    if (inType.isF16()) {
      // for high precision, cast src to fp32 and compute and then cast it back
      // TODO: remove cast after enable automatical high precision computing
      input = hfusion::castTo(rewriter, input, rewriter.getF32Type(),
                              hfusion::RoundMode::ROUND);
    }

    auto loc = op->getLoc();
    auto elemType = getElementTypeOrSelf(input.getType());
    auto f32Empty = utils::createEmptyOp(rewriter, loc, input);
    auto i1Empty = utils::createEmptyOpWithTargetElemType(rewriter, loc, input,
                                                          rewriter.getI1Type());
    Value res = buildTensorErfInvApproximation(rewriter, loc, elemType, input,
                                               f32Empty, i1Empty);

    if (inType.isF16()) {
      // TODO: remove cast after enable automatical high precision computing
      res = hfusion::castTo(rewriter, res, rewriter.getF16Type(),
                            hfusion::RoundMode::ROUND);
    }

    rewriter.replaceOp(op, res);
    return success();
  }

private:
  static constexpr std::array<float, 9> kErfInvWLessThan5Constants = {
      2.81022636e-08f,  3.43273939e-07f, -3.5233877e-06f,
      -4.39150654e-06f, 0.00021858087f,  -0.00125372503f,
      -0.00417768164f,  0.246640727f,    1.50140941f};

  static constexpr std::array<float, 9> kErfInvWGreaterThan5Constants = {
      -0.000200214257f, 0.000100950558f, 0.00134934322f,
      -0.00367342844f,  0.00573950773f,  -0.0076224613f,
      0.00943887047f,   1.00167406f,     2.83297682f};

  Value buildTensorErfInvApproximation(PatternRewriter &rewriter, Location loc,
                                       Type elemType, Value input,
                                       Value f32Empty, Value i1Empty) const {
    Value w = computeW(rewriter, loc, elemType, input, f32Empty);
    Value wLessThanFive = createCompareOp(
        rewriter, loc, w, createFloatConst(rewriter, loc, elemType, 5.0),
        hfusion::CompareFn::vlt, i1Empty);
    Value adjustedW =
        createAdjustedW(rewriter, loc, elemType, w, wLessThanFive, f32Empty);
    Value polynomial = createPiecewisePolynomial(
        rewriter, loc, elemType, adjustedW, wLessThanFive, f32Empty);
    Value approximation = createBinOp(rewriter, loc, linalg::BinaryFn::mul,
                                      polynomial, input, f32Empty);
    return applyInfinityEdgeCase(rewriter, loc, elemType, input, approximation,
                                 i1Empty, f32Empty);
  }

  Value computeW(PatternRewriter &rewriter, Location loc, Type elemType,
                 Value input, Value outputLike) const {
    Value negOne = createFloatConst(rewriter, loc, elemType, -1.0);
    Value one = createFloatConst(rewriter, loc, elemType, 1.0);
    Value xSquare = createBinOp(rewriter, loc, linalg::BinaryFn::mul, input,
                                input, outputLike);
    Value negXSquare = createBinOp(rewriter, loc, linalg::BinaryFn::mul,
                                   xSquare, negOne, outputLike);
    Value oneMinusXSquare = createBinOp(rewriter, loc, linalg::BinaryFn::add,
                                        negXSquare, one, outputLike);
    Value logOneMinusXSquare = createUnaryOp(
        rewriter, loc, linalg::UnaryFn::log, oneMinusXSquare, outputLike);
    return createBinOp(rewriter, loc, linalg::BinaryFn::mul, logOneMinusXSquare,
                       negOne, outputLike);
  }

  Value createAdjustedW(PatternRewriter &rewriter, Location loc, Type elemType,
                        Value w, Value wLessThanFive, Value outputLike) const {
    Value wMinusTwoPointFive = createBinOp(
        rewriter, loc, linalg::BinaryFn::add, w,
        createFloatConst(rewriter, loc, elemType, -2.5), outputLike);
    Value sqrtW = createHFusionUnaryOp(rewriter, loc, hfusion::UnaryFn::sqrt, w,
                                       outputLike);
    Value sqrtWMinusThree = createBinOp(
        rewriter, loc, linalg::BinaryFn::add, sqrtW,
        createFloatConst(rewriter, loc, elemType, -3.0), outputLike);
    return createSelectOp(rewriter, loc, wLessThanFive, wMinusTwoPointFive,
                          sqrtWMinusThree, outputLike);
  }

  Value createPiecewisePolynomial(PatternRewriter &rewriter, Location loc,
                                  Type elemType, Value adjustedW,
                                  Value wLessThanFive, Value outputLike) const {
    Value polynomial =
        createSelectOp(rewriter, loc, wLessThanFive,
                       createFloatConst(rewriter, loc, elemType,
                                        kErfInvWLessThan5Constants[0]),
                       createFloatConst(rewriter, loc, elemType,
                                        kErfInvWGreaterThan5Constants[0]),
                       outputLike);

    for (size_t i = 1; i < kErfInvWLessThan5Constants.size(); ++i) {
      Value coefficient =
          createSelectOp(rewriter, loc, wLessThanFive,
                         createFloatConst(rewriter, loc, elemType,
                                          kErfInvWLessThan5Constants[i]),
                         createFloatConst(rewriter, loc, elemType,
                                          kErfInvWGreaterThan5Constants[i]),
                         outputLike);
      Value polynomialMulAdjustedW =
          createBinOp(rewriter, loc, linalg::BinaryFn::mul, polynomial,
                      adjustedW, outputLike);
      polynomial = createBinOp(rewriter, loc, linalg::BinaryFn::add,
                               polynomialMulAdjustedW, coefficient, outputLike);
    }
    return polynomial;
  }

  Value applyInfinityEdgeCase(PatternRewriter &rewriter, Location loc,
                              Type elemType, Value input, Value approximation,
                              Value i1Empty, Value outputLike) const {
    Value one = createFloatConst(rewriter, loc, elemType, 1.0);
    Value inf = createFloatConst(rewriter, loc, elemType,
                                 std::numeric_limits<double>::infinity());
    Value absInput =
        createUnaryOp(rewriter, loc, linalg::UnaryFn::abs, input, outputLike);
    Value absEqOne = createCompareOp(rewriter, loc, absInput, one,
                                     hfusion::CompareFn::veq, i1Empty);
    Value signedInf = createBinOp(rewriter, loc, linalg::BinaryFn::mul, input,
                                  inf, outputLike);
    return createSelectOp(rewriter, loc, absEqOne, signedInf, approximation,
                          outputLike);
  }

  Value createBinOp(PatternRewriter &rewriter, Location loc,
                    linalg::BinaryFn fun, Value lhs, Value rhs,
                    Value outputLike) const {
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, fun, ValueRange{lhs, rhs}, ValueRange{outputLike})
        ->getResult(0);
  }

  Value createUnaryOp(PatternRewriter &rewriter, Location loc,
                      linalg::UnaryFn fun, Value input,
                      Value outputLike) const {
    return hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                  linalg::UnaryFnAttr>(
               rewriter, loc, fun, ValueRange{input}, ValueRange{outputLike})
        ->getResult(0);
  }

  Value createHFusionUnaryOp(PatternRewriter &rewriter, Location loc,
                             hfusion::UnaryFn fun, Value input,
                             Value outputLike) const {
    return hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                                  hfusion::UnaryFnAttr>(
               rewriter, loc, fun, ValueRange{input}, ValueRange{outputLike})
        ->getResult(0);
  }

  Value createSelectOp(PatternRewriter &rewriter, Location loc, Value cond,
                       Value trueValue, Value falseValue,
                       Value outputLike) const {
    return rewriter
        .create<hfusion::SelectOp>(loc, TypeRange{outputLike},
                                   ValueRange{cond, trueValue, falseValue},
                                   ValueRange{outputLike})
        ->getResult(0);
  }

  Value createCompareOp(PatternRewriter &rewriter, Location loc, Value lhs,
                        Value rhs, CompareFn compareFn,
                        Value outputLike) const {
    auto cmpPredicateAttr = rewriter.getAttr<hfusion::CompareFnAttr>(compareFn);
    auto cmpModeAttr = rewriter.getNamedAttr(
        hfusion::CompareFnAttr::getMnemonic(), cmpPredicateAttr);
    return rewriter
        .create<hfusion::CompareOp>(
            loc, TypeRange{outputLike}, ValueRange{lhs, rhs},
            ValueRange{outputLike}, ArrayRef{cmpModeAttr})
        ->getResult(0);
  }

  Value createFloatConst(PatternRewriter &rewriter, Location loc, Type elemType,
                         double value) const {
    return rewriter.create<arith::ConstantOp>(
        loc, elemType, rewriter.getFloatAttr(elemType, value));
  }
};

// Lowers cyl_bessel_i0(x) with the Cephes i0e approximation:
//   z = abs(x)
//   cyl_bessel_i0(x) = exp(z) * i0e(z)
//   i0e(z) = chbevl(z / 2 - 2, A)                  if z <= 8
//          = chbevl(32 / z - 2, B) / sqrt(z)       otherwise
//   chbevl(t, c) is evaluated with the Clenshaw recurrence:
//     b0 = c0, b1 = 0, b2 = 0
//     if N > 1:
//       b1 = b0
//       b0 = t * b0 + c1
//     for i = 2 .. N - 1:
//       b2 = b1
//       b1 = b0
//       b0 = t * b1 - b2 + c[i]
//     chbevl(t, c) = 0.5 * (b0 - b2)
// The implementation below folds the first recurrence step but computes the
// same value.
struct NormalizeCylBesselI0Op
    : public OpRewritePattern<hfusion::CylBesselI0Op> {
  using OpRewritePattern<hfusion::CylBesselI0Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::CylBesselI0Op op,
                                PatternRewriter &rewriter) const override {
    Value input = op.getInput();
    auto inType = getElementTypeOrSelf(input.getType());
    if (!inType.isF16() && !inType.isF32()) {
      return failure();
    }

    if (inType.isF16()) {
      // for high precision, cast src to fp32 and compute and then cast it back
      // TODO: remove cast after enable automatical high precision computing
      input = hfusion::castTo(rewriter, input, rewriter.getF32Type(),
                              hfusion::RoundMode::ROUND);
    }

    auto loc = op->getLoc();
    auto elemType = getElementTypeOrSelf(input.getType());
    auto f32Empty = utils::createEmptyOp(rewriter, loc, input);
    auto i1Empty = utils::createEmptyOpWithTargetElemType(rewriter, loc, input,
                                                          rewriter.getI1Type());
    Value res = buildTensorCylBesselI0Approximation(rewriter, loc, elemType,
                                                    input, f32Empty, i1Empty);

    if (inType.isF16()) {
      // TODO: remove cast after enable automatical high precision computing
      res = hfusion::castTo(rewriter, res, rewriter.getF16Type(),
                            hfusion::RoundMode::ROUND);
    }

    rewriter.replaceOp(op, res);
    return success();
  }

private:
  static constexpr std::array<double, 30> kI0eCoeffsA = {
      -4.41534164647933937950E-18, 3.33079451882223809783E-17,
      -2.43127984654795469359E-16, 1.71539128555513303061E-15,
      -1.16853328779934516808E-14, 7.67618549860493561688E-14,
      -4.85644678311192946090E-13, 2.95505266312963983461E-12,
      -1.72682629144155570723E-11, 9.67580903537323691224E-11,
      -5.18979560163526290666E-10, 2.65982372468238665035E-9,
      -1.30002500998624804212E-8,  6.04699502254191894932E-8,
      -2.67079385394061173391E-7,  1.11738753912010371815E-6,
      -4.41673835845875056359E-6,  1.64484480707288970893E-5,
      -5.75419501008210370398E-5,  1.88502885095841655729E-4,
      -5.76375574538582365885E-4,  1.63947561694133579842E-3,
      -4.32430999505057594430E-3,  1.05464603945949983183E-2,
      -2.37374148058994688156E-2,  4.93052842396707084878E-2,
      -9.49010970480476444210E-2,  1.71620901522208775349E-1,
      -3.04682672343198398683E-1,  6.76795274409476084995E-1};

  static constexpr std::array<double, 25> kI0eCoeffsB = {
      -7.23318048787475395456E-18, -4.83050448594418207126E-18,
      4.46562142029675999901E-17,  3.46122286769746109310E-17,
      -2.82762398051658348494E-16, -3.42548561967721913462E-16,
      1.77256013305652638360E-15,  3.81168066935262242075E-15,
      -9.55484669882830764870E-15, -4.15056934728722208663E-14,
      1.54008621752140982691E-14,  3.85277838274214270114E-13,
      7.18012445138366623367E-13,  -1.79417853150680611778E-12,
      -1.32158118404477131188E-11, -3.14991652796324136454E-11,
      1.18891471078464383424E-11,  4.94060238822496958910E-10,
      3.39623202570838634515E-9,   2.26666899049817806459E-8,
      2.04891858946906374183E-7,   2.89137052083475648297E-6,
      6.88975834691682398426E-5,   3.36911647825569408990E-3,
      8.04490411014108831608E-1};

  Value buildTensorCylBesselI0Approximation(PatternRewriter &rewriter,
                                            Location loc, Type elemType,
                                            Value input, Value f32Empty,
                                            Value i1Empty) const {
    Value absInput =
        createUnaryOp(rewriter, loc, linalg::UnaryFn::abs, input, f32Empty);
    Value half = createFloatConst(rewriter, loc, elemType, 0.5);
    Value two = createFloatConst(rewriter, loc, elemType, 2.0);
    Value eight = createFloatConst(rewriter, loc, elemType, 8.0);
    Value thirtyTwo = createFloatConst(rewriter, loc, elemType, 32.0);

    Value zLe8 = buildSmallMagnitudeApproximation(
        rewriter, loc, elemType, absInput, half, two, f32Empty);
    Value zLe8Mask = createCompareOp(rewriter, loc, absInput, eight,
                                     hfusion::CompareFn::vle, i1Empty);
    Value safeAbsInput =
        createSelectOp(rewriter, loc, zLe8Mask, eight, absInput, f32Empty);
    Value zGt8 = buildLargeMagnitudeApproximation(
        rewriter, loc, elemType, safeAbsInput, half, two, thirtyTwo, f32Empty);

    Value i0e = createSelectOp(rewriter, loc, zLe8Mask, zLe8, zGt8, f32Empty);
    Value expAbsInput =
        createUnaryOp(rewriter, loc, linalg::UnaryFn::exp, absInput, f32Empty);
    return createBinOp(rewriter, loc, linalg::BinaryFn::mul, expAbsInput, i0e,
                       f32Empty);
  }

  Value buildSmallMagnitudeApproximation(PatternRewriter &rewriter,
                                         Location loc, Type elemType,
                                         Value absInput, Value half, Value two,
                                         Value outputLike) const {
    Value zHalf = createBinOp(rewriter, loc, linalg::BinaryFn::mul, absInput,
                              half, outputLike);
    Value zHalfMinusTwo = createBinOp(rewriter, loc, linalg::BinaryFn::sub,
                                      zHalf, two, outputLike);
    return evaluateChebyshev(rewriter, loc, elemType, zHalfMinusTwo,
                             kI0eCoeffsA, half, outputLike);
  }

  Value buildLargeMagnitudeApproximation(PatternRewriter &rewriter,
                                         Location loc, Type elemType,
                                         Value safeAbsInput, Value half,
                                         Value two, Value thirtyTwo,
                                         Value outputLike) const {
    Value thirtyTwoDivZ = createBinOp(rewriter, loc, linalg::BinaryFn::div,
                                      thirtyTwo, safeAbsInput, outputLike);
    Value thirtyTwoDivZMinusTwo = createBinOp(
        rewriter, loc, linalg::BinaryFn::sub, thirtyTwoDivZ, two, outputLike);
    Value zGt8 =
        evaluateChebyshev(rewriter, loc, elemType, thirtyTwoDivZMinusTwo,
                          kI0eCoeffsB, half, outputLike);
    Value sqrtAbsInput = createHFusionUnaryOp(
        rewriter, loc, hfusion::UnaryFn::sqrt, safeAbsInput, outputLike);
    return createBinOp(rewriter, loc, linalg::BinaryFn::div, zGt8, sqrtAbsInput,
                       outputLike);
  }

  Value createBinOp(PatternRewriter &rewriter, Location loc,
                    linalg::BinaryFn fun, Value lhs, Value rhs,
                    Value outputLike) const {
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, fun, ValueRange{lhs, rhs}, ValueRange{outputLike})
        ->getResult(0);
  }

  Value createUnaryOp(PatternRewriter &rewriter, Location loc,
                      linalg::UnaryFn fun, Value operand,
                      Value outputLike) const {
    return hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                  linalg::UnaryFnAttr>(
               rewriter, loc, fun, ValueRange{operand}, ValueRange{outputLike})
        ->getResult(0);
  }

  Value createHFusionUnaryOp(PatternRewriter &rewriter, Location loc,
                             hfusion::UnaryFn fun, Value operand,
                             Value outputLike) const {
    return hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                                  hfusion::UnaryFnAttr>(
               rewriter, loc, fun, ValueRange{operand}, ValueRange{outputLike})
        ->getResult(0);
  }

  Value createSelectOp(PatternRewriter &rewriter, Location loc, Value cond,
                       Value trueValue, Value falseValue,
                       Value outputLike) const {
    return rewriter
        .create<hfusion::SelectOp>(loc, TypeRange{outputLike},
                                   ValueRange{cond, trueValue, falseValue},
                                   ValueRange{outputLike})
        ->getResult(0);
  }

  Value createCompareOp(PatternRewriter &rewriter, Location loc, Value lhs,
                        Value rhs, CompareFn compareFn,
                        Value outputLike) const {
    auto cmpPredicateAttr = rewriter.getAttr<hfusion::CompareFnAttr>(compareFn);
    auto cmpModeAttr = rewriter.getNamedAttr(
        hfusion::CompareFnAttr::getMnemonic(), cmpPredicateAttr);
    return rewriter
        .create<hfusion::CompareOp>(
            loc, TypeRange{outputLike}, ValueRange{lhs, rhs},
            ValueRange{outputLike}, ArrayRef{cmpModeAttr})
        ->getResult(0);
  }

  Value createFloatConst(PatternRewriter &rewriter, Location loc, Type elemType,
                         double value) const {
    return rewriter.create<arith::ConstantOp>(
        loc, elemType, rewriter.getFloatAttr(elemType, value));
  }

  template <size_t N>
  Value evaluateChebyshev(PatternRewriter &rewriter, Location loc,
                          Type elemType, Value chebyInput,
                          const std::array<double, N> &coefficients, Value half,
                          Value outputLike) const {
    static_assert(N > 0, "coefficients should not be empty");

    Value b0 = createFloatConst(rewriter, loc, elemType, coefficients[0]);
    Value b1 = createFloatConst(rewriter, loc, elemType, 0.0);
    Value b2 = b1;

    if constexpr (N > 1) {
      auto inputMulB0 = createBinOp(rewriter, loc, linalg::BinaryFn::mul,
                                    chebyInput, b0, outputLike);
      b1 = b0;
      b0 = createBinOp(
          rewriter, loc, linalg::BinaryFn::add, inputMulB0,
          createFloatConst(rewriter, loc, elemType, coefficients[1]),
          outputLike);
    }

    for (size_t i = 2; i < N; ++i) {
      b2 = b1;
      b1 = b0;
      auto inputMulB1 = createBinOp(rewriter, loc, linalg::BinaryFn::mul,
                                    chebyInput, b1, outputLike);
      auto inputMulB1MinusB2 = createBinOp(rewriter, loc, linalg::BinaryFn::sub,
                                           inputMulB1, b2, outputLike);
      b0 = createBinOp(
          rewriter, loc, linalg::BinaryFn::add, inputMulB1MinusB2,
          createFloatConst(rewriter, loc, elemType, coefficients[i]),
          outputLike);
    }

    auto b0MinusB2 =
        createBinOp(rewriter, loc, linalg::BinaryFn::sub, b0, b2, outputLike);
    return createBinOp(rewriter, loc, linalg::BinaryFn::mul, b0MinusB2, half,
                       outputLike);
  }
};

// Lowers nextafter(x, y) with the same bit-stepping logic used before:
//   if isnan(x) or isnan(y): return isnan(x) ? x : y
//   if x == y: return y
//   if x == 0: return y == 0 ? y : bitcast(sign(y) | 1)
//   step = ((abs(x) > abs(y)) or (sign(x) != sign(y))) ? -1 : 1
//   return bitcast(bitcast(x) +/- 1ULP)
struct NormalizeNextAfterOp : public OpRewritePattern<hfusion::NextAfterOp> {
  using OpRewritePattern<hfusion::NextAfterOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::NextAfterOp op,
                                PatternRewriter &rewriter) const override {
    Value x = op.getX();
    Value y = op.getY();
    auto elemType = getElementTypeOrSelf(x.getType());
    auto yElemType = getElementTypeOrSelf(y.getType());
    if (elemType != yElemType) {
      return failure();
    }
    if (!elemType.isF16() && !elemType.isF32()) {
      return failure();
    }

    int bitWidth = elemType.getIntOrFloatBitWidth();
    int64_t signMaskVal = 0;
    int64_t absMaskVal = 0;
    if (!getSignAndAbsMasks(bitWidth, signMaskVal, absMaskVal)) {
      return failure();
    }

    auto loc = op.getLoc();
    Type intType = rewriter.getIntegerType(bitWidth);
    Value floatEmpty = utils::createEmptyOp(rewriter, loc, x);
    Value intEmpty =
        utils::createEmptyOpWithTargetElemType(rewriter, loc, x, intType);
    Value i1Empty = utils::createEmptyOpWithTargetElemType(
        rewriter, loc, x, rewriter.getI1Type());
    IntegerConstants constants =
        createIntegerConstants(rewriter, loc, intType, signMaskVal, absMaskVal);
    InputBits inputBits =
        createInputBits(rewriter, loc, x, y, intType, intEmpty);
    NaNAwareBits nanBits =
        createNaNAwareBits(rewriter, loc, x, y, inputBits, intEmpty, i1Empty);
    MagnitudeBits magnitudeBits =
        createMagnitudeBits(rewriter, loc, inputBits, constants, intEmpty);
    Value xAndYAreEqual =
        createCompare(rewriter, loc, x, y, CompareFn::veq, i1Empty);
    ZeroBits zeroBits =
        createZeroBits(rewriter, loc, magnitudeBits, constants, i1Empty);
    SignBits signBits =
        createSignBits(rewriter, loc, inputBits, constants, intEmpty);
    Value resultForXZeroYNonZero =
        createOr(rewriter, loc, signBits.ySign, constants.one, intEmpty);
    Value steppedResult =
        buildDirectionalStepBits(rewriter, loc, inputBits, magnitudeBits,
                                 signBits, constants, intEmpty, i1Empty);
    Value resultForXZero =
        createSelect(rewriter, loc, zeroBits.yIsZero, inputBits.yAsInt,
                     resultForXZeroYNonZero, intEmpty);
    Value resultAsInt = createSelect(rewriter, loc, zeroBits.xIsZero,
                                     resultForXZero, steppedResult, intEmpty);
    resultAsInt = createSelect(rewriter, loc, xAndYAreEqual, inputBits.yAsInt,
                               resultAsInt, intEmpty);
    resultAsInt =
        createSelect(rewriter, loc, nanBits.nanInput, nanBits.resultForNanAsInt,
                     resultAsInt, intEmpty);
    Value nextAfter =
        createBitcast(rewriter, loc, resultAsInt, elemType, floatEmpty);
    rewriter.replaceOp(op, nextAfter);
    return success();
  }

private:
  struct IntegerConstants {
    Value signMask;
    Value absMask;
    Value zero;
    Value one;
    Value minusOne;
  };

  struct InputBits {
    Value xAsInt;
    Value yAsInt;
  };

  struct NaNAwareBits {
    Value nanInput;
    Value resultForNanAsInt;
  };

  struct MagnitudeBits {
    Value xAbs;
    Value yAbs;
  };

  struct ZeroBits {
    Value xIsZero;
    Value yIsZero;
  };

  struct SignBits {
    Value xSign;
    Value ySign;
  };

  IntegerConstants createIntegerConstants(PatternRewriter &rewriter,
                                          Location loc, Type intType,
                                          int64_t signMaskVal,
                                          int64_t absMaskVal) const {
    return {
        createIntConst(rewriter, loc, intType, signMaskVal),
        createIntConst(rewriter, loc, intType, absMaskVal),
        createIntConst(rewriter, loc, intType, 0),
        createIntConst(rewriter, loc, intType, 1),
        createIntConst(rewriter, loc, intType, -1),
    };
  }

  InputBits createInputBits(PatternRewriter &rewriter, Location loc, Value x,
                            Value y, Type intType, Value intEmpty) const {
    Value xAsInt = createBitcast(rewriter, loc, x, intType, intEmpty);
    Value yAsInt = createBitcast(rewriter, loc, y, intType, intEmpty);
    return {xAsInt, yAsInt};
  }

  NaNAwareBits createNaNAwareBits(PatternRewriter &rewriter, Location loc,
                                  Value x, Value y, const InputBits &inputBits,
                                  Value intEmpty, Value i1Empty) const {
    Value xIsNan = createNotEqual(rewriter, loc, x, x, i1Empty);
    Value yIsNan = createNotEqual(rewriter, loc, y, y, i1Empty);
    Value nanInput = createOr(rewriter, loc, xIsNan, yIsNan, i1Empty);
    Value resultForNanAsInt = createSelect(
        rewriter, loc, xIsNan, inputBits.xAsInt, inputBits.yAsInt, intEmpty);
    return {nanInput, resultForNanAsInt};
  }

  MagnitudeBits createMagnitudeBits(PatternRewriter &rewriter, Location loc,
                                    const InputBits &inputBits,
                                    const IntegerConstants &constants,
                                    Value intEmpty) const {
    return {
        createAnd(rewriter, loc, inputBits.xAsInt, constants.absMask, intEmpty),
        createAnd(rewriter, loc, inputBits.yAsInt, constants.absMask, intEmpty),
    };
  }

  ZeroBits createZeroBits(PatternRewriter &rewriter, Location loc,
                          const MagnitudeBits &magnitudeBits,
                          const IntegerConstants &constants,
                          Value i1Empty) const {
    return {
        createCompare(rewriter, loc, magnitudeBits.xAbs, constants.zero,
                      CompareFn::veq, i1Empty),
        createCompare(rewriter, loc, magnitudeBits.yAbs, constants.zero,
                      CompareFn::veq, i1Empty),
    };
  }

  SignBits createSignBits(PatternRewriter &rewriter, Location loc,
                          const InputBits &inputBits,
                          const IntegerConstants &constants,
                          Value intEmpty) const {
    return {
        createAnd(rewriter, loc, inputBits.xAsInt, constants.signMask,
                  intEmpty),
        createAnd(rewriter, loc, inputBits.yAsInt, constants.signMask,
                  intEmpty),
    };
  }

  Value buildDirectionalStepBits(PatternRewriter &rewriter, Location loc,
                                 const InputBits &inputBits,
                                 const MagnitudeBits &magnitudeBits,
                                 const SignBits &signBits,
                                 const IntegerConstants &constants,
                                 Value intEmpty, Value i1Empty) const {
    Value signsDisagree =
        createNotEqual(rewriter, loc, signBits.xSign, signBits.ySign, i1Empty);
    Value xMagnitudeLargerThanY =
        createCompare(rewriter, loc, magnitudeBits.xAbs, magnitudeBits.yAbs,
                      CompareFn::vgt, i1Empty);
    Value resultHasSmallerMagnitude =
        createOr(rewriter, loc, xMagnitudeLargerThanY, signsDisagree, i1Empty);
    Value magnitudeAdjustment =
        createSelect(rewriter, loc, resultHasSmallerMagnitude,
                     constants.minusOne, constants.one, intEmpty);
    return createLinalgBinOp<linalg::BinaryFn::add>(
        rewriter, loc, inputBits.xAsInt, magnitudeAdjustment, intEmpty);
  }

  template <linalg::BinaryFn fun>
  Value createLinalgBinOp(PatternRewriter &rewriter, Location loc, Value lhs,
                          Value rhs, Value out) const {
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, fun, ValueRange{lhs, rhs}, ValueRange{out})
        ->getResult(0);
  }

  template <hfusion::BinaryFn fun>
  Value createHFusionBinOp(PatternRewriter &rewriter, Location loc, Value lhs,
                           Value rhs, Value out) const {
    return hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                   hfusion::BinaryFnAttr>(
               rewriter, loc, fun, ValueRange{lhs, rhs}, ValueRange{out})
        ->getResult(0);
  }

  Value createIntConst(PatternRewriter &rewriter, Location loc, Type intType,
                       int64_t value) const {
    return rewriter.create<arith::ConstantOp>(
        loc, intType, rewriter.getIntegerAttr(intType, value));
  }

  Value createBitcast(PatternRewriter &rewriter, Location loc, Value input,
                      Type targetElemType, Value out) const {
    auto shapedType = cast<ShapedType>(input.getType());
    return rewriter
        .create<hfusion::BitcastOp>(loc,
                                    TypeRange{shapedType.clone(targetElemType)},
                                    ValueRange{input}, ValueRange{out})
        ->getResult(0);
  }

  Value createCompare(PatternRewriter &rewriter, Location loc, Value lhs,
                      Value rhs, CompareFn compareFn, Value out) const {
    auto cmpPredicateAttr = rewriter.getAttr<hfusion::CompareFnAttr>(compareFn);
    auto cmpModeAttr = rewriter.getNamedAttr(
        hfusion::CompareFnAttr::getMnemonic(), cmpPredicateAttr);
    return rewriter
        .create<hfusion::CompareOp>(loc, TypeRange{out}, ValueRange{lhs, rhs},
                                    ValueRange{out}, ArrayRef{cmpModeAttr})
        ->getResult(0);
  }

  Value createVNot(PatternRewriter &rewriter, Location loc, Value input,
                   Value out) const {
    return hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                                  hfusion::UnaryFnAttr>(
               rewriter, loc, hfusion::UnaryFn::vnot, ValueRange{input},
               ValueRange{out})
        ->getResult(0);
  }

  Value createNotEqual(PatternRewriter &rewriter, Location loc, Value lhs,
                       Value rhs, Value out) const {
    auto eq = createCompare(rewriter, loc, lhs, rhs, CompareFn::veq, out);
    return createVNot(rewriter, loc, eq, out);
  }

  Value createSelect(PatternRewriter &rewriter, Location loc, Value cond,
                     Value trueValue, Value falseValue, Value out) const {
    return rewriter
        .create<hfusion::SelectOp>(loc, TypeRange{out},
                                   ValueRange{cond, trueValue, falseValue},
                                   ValueRange{out})
        ->getResult(0);
  }

  Value createAnd(PatternRewriter &rewriter, Location loc, Value lhs, Value rhs,
                  Value out) const {
    return createHFusionBinOp<hfusion::BinaryFn::vand>(rewriter, loc, lhs, rhs,
                                                       out);
  }

  Value createOr(PatternRewriter &rewriter, Location loc, Value lhs, Value rhs,
                 Value out) const {
    return createHFusionBinOp<hfusion::BinaryFn::vor>(rewriter, loc, lhs, rhs,
                                                      out);
  }

  bool getSignAndAbsMasks(int bitWidth, int64_t &signMask,
                          int64_t &absMask) const {
    if (bitWidth == 16) {
      signMask = 0x8000;
      absMask = 0x7FFF;
      return true;
    }
    if (bitWidth == 32) {
      signMask = 0x80000000LL;
      absMask = 0x7FFFFFFFLL;
      return true;
    }
    return false;
  }
};

// Lowers hypot for 2 or 3 inputs with dtype-specific compute paths.
// bf16 is accepted only for the 2-input form.
//
// Let inputs be v_i, i in [0, arity), where arity is 2 or 3.
// For f16/bf16, inputs are first promoted to f32. Then:
//   a_i = |v_i|
//   any_nan = OR_i isnan(v_i)
//   any_inf = OR_i (a_i == +inf)
//
// Direct path:
//   direct_sum = sum_i (a_i * a_i)
//   direct_result = sqrt(direct_sum)
//
// Scaled path:
//   scale = max_i a_i
//   safe_scale = scale == 0 ? 1 : scale
//   scaled_term_i =
//       0                          if scale == 0
//       1                          if a_i == scale
//       (a_i / safe_scale)^2       otherwise
//   scaled_sum = sum_i scaled_term_i
//   scaled_root = sqrt(scaled_sum)
//   if original dtype is bf16:
//     scaled_root =
//         scaled_root                                      if scale == 0 or
//         scaled_root == 0 0.5 * (scaled_root + scaled_sum / scaled_root)
//         otherwise
//   scaled_result = scale * scaled_root
//
// Final finite-result selection:
//   f32:
//     result = scaled_result
//   f16:
//     result = direct_result
//   bf16 (2-input only):
//     use_direct =
//         sqrt(min_f32_normal) <= scale <= sqrt(max_f32 / 2)
//     result = use_direct ? direct_result : scaled_result
//
// Special values are applied after the finite path:
//   result = any_nan ? NaN : result
//   result = any_inf ? +Inf : result
// Therefore +Inf wins if both NaN and Inf appear across operands.
//
// Cast-back:
//   f32: keep result as is
//   f16: cast f32 -> f16 with round-to-nearest-even (RINT)
//   bf16: first round to a bf16-exact f32 bit pattern, then cast with RINT
struct NormalizeHypotOp : public OpRewritePattern<hfusion::HypotOp> {
  using OpRewritePattern<hfusion::HypotOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::HypotOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    PreparedOperands operands;
    if (failed(prepareOperands(rewriter, op, operands)))
      return failure();

    HypotConstants constants =
        createHypotConstants(rewriter, loc, operands.computeElemType);
    Value floatEmpty =
        utils::createEmptyOp(rewriter, loc, operands.values.front());
    Value i1Empty = utils::createEmptyOpWithTargetElemType(
        rewriter, loc, operands.values.front(), rewriter.getI1Type());

    SmallVector<Value> absOperands =
        createAbsOperands(rewriter, loc, operands.values, floatEmpty);
    if (absOperands.size() != operands.values.size())
      return failure();
    SpecialValueMasks masks = createSpecialValueMasks(
        rewriter, loc, operands.values, absOperands, constants.inf, i1Empty);

    Value result;
    if (operands.originalElemType.isF16()) {
      result = createDirectHypotResult(rewriter, loc, absOperands, floatEmpty);
    } else {
      Value scale =
          createScale(rewriter, loc, absOperands, floatEmpty, i1Empty);
      Value scaleIsZero;
      Value safeScale = createSafeScale(rewriter, loc, constants, scale,
                                        floatEmpty, i1Empty, scaleIsZero);
      Value squareSum = createNormalizedSquareSum(
          rewriter, loc, absOperands, constants, scale, safeScale, scaleIsZero,
          floatEmpty, i1Empty);
      result =
          createHypotResult(rewriter, loc, operands, absOperands, constants,
                            scale, squareSum, scaleIsZero, floatEmpty, i1Empty);
    }
    result =
        applySpecialCases(rewriter, loc, constants, masks, result, floatEmpty);
    result = castResultToOriginalType(rewriter, loc, operands, result);

    rewriter.replaceOp(op, result);
    return success();
  }

private:
  struct PreparedOperands {
    SmallVector<Value> values;
    FloatType originalElemType;
    FloatType computeElemType;
    bool castBackToOriginal = false;

    bool isBinary() const { return values.size() == 2; }
  };

  struct SpecialValueMasks {
    Value anyInf;
    Value anyNan;
  };

  struct HypotConstants {
    Value nan;
    Value inf;
    Value one;
    Value zero;
  };

  bool hasSupportedHypotArity(ArrayRef<Value> operands) const {
    return operands.size() >= 2 && operands.size() <= 3;
  }

  LogicalResult prepareOperands(PatternRewriter &rewriter, hfusion::HypotOp op,
                                PreparedOperands &operands) const {
    operands.values = {op.getX(), op.getY()};
    if (Value z = op.getZ())
      operands.values.push_back(z);
    if (!hasSupportedHypotArity(operands.values))
      return failure();

    auto elemType = dyn_cast<FloatType>(
        getElementTypeOrSelf(operands.values.front().getType()));
    auto yElemType =
        dyn_cast<FloatType>(getElementTypeOrSelf(operands.values[1].getType()));
    if (!elemType || !yElemType || elemType != yElemType)
      return failure();
    if (!elemType.isBF16() && !elemType.isF16() && !elemType.isF32())
      return failure();
    if (!operands.isBinary()) {
      auto zElemType = dyn_cast<FloatType>(
          getElementTypeOrSelf(operands.values[2].getType()));
      if (!zElemType || zElemType != elemType)
        return failure();
      if (elemType.isBF16())
        return failure();
    }

    operands.originalElemType = elemType;
    operands.computeElemType = elemType;
    operands.castBackToOriginal = !elemType.isF32();
    if (!operands.castBackToOriginal)
      return success();

    operands.computeElemType = rewriter.getF32Type();
    for (Value &operand : operands.values) {
      operand = hfusion::castTo(rewriter, operand, operands.computeElemType,
                                hfusion::RoundMode::ROUND);
    }
    return success();
  }

  HypotConstants createHypotConstants(PatternRewriter &rewriter, Location loc,
                                      FloatType elemType) const {
    return {createFloatConst(rewriter, loc, elemType,
                             std::numeric_limits<double>::quiet_NaN()),
            createFloatConst(rewriter, loc, elemType,
                             std::numeric_limits<double>::infinity()),
            createFloatConst(rewriter, loc, elemType, 1.0),
            createFloatConst(rewriter, loc, elemType, 0.0)};
  }

  SmallVector<Value> createAbsOperands(PatternRewriter &rewriter, Location loc,
                                       ArrayRef<Value> operands,
                                       Value floatEmpty) const {
    SmallVector<Value> absOperands;
    absOperands.reserve(operands.size());
    for (Value operand : operands) {
      absOperands.push_back(createLinalgUnaryOp<linalg::UnaryFn::abs>(
          rewriter, loc, operand, floatEmpty));
    }
    return absOperands;
  }

  SpecialValueMasks createSpecialValueMasks(PatternRewriter &rewriter,
                                            Location loc,
                                            ArrayRef<Value> operands,
                                            ArrayRef<Value> absOperands,
                                            Value inf, Value i1Empty) const {
    Value anyInf = createOr(
        rewriter, loc, createIsInf(rewriter, loc, absOperands[0], inf, i1Empty),
        createIsInf(rewriter, loc, absOperands[1], inf, i1Empty), i1Empty);
    Value anyNan = createOr(
        rewriter, loc, createIsNan(rewriter, loc, operands[0], i1Empty),
        createIsNan(rewriter, loc, operands[1], i1Empty), i1Empty);
    for (size_t i = 2; i < operands.size(); ++i) {
      anyInf = createOr(
          rewriter, loc, anyInf,
          createIsInf(rewriter, loc, absOperands[i], inf, i1Empty), i1Empty);
      anyNan =
          createOr(rewriter, loc, anyNan,
                   createIsNan(rewriter, loc, operands[i], i1Empty), i1Empty);
    }
    return {anyInf, anyNan};
  }

  Value createScale(PatternRewriter &rewriter, Location loc,
                    ArrayRef<Value> absOperands, Value floatEmpty,
                    Value i1Empty) const {
    Value scale = createMax(rewriter, loc, absOperands[0], absOperands[1],
                            floatEmpty, i1Empty);
    for (Value absOperand : absOperands.drop_front(2))
      scale = createMax(rewriter, loc, scale, absOperand, floatEmpty, i1Empty);
    return scale;
  }

  Value createSafeScale(PatternRewriter &rewriter, Location loc,
                        const HypotConstants &constants, Value scale,
                        Value floatEmpty, Value i1Empty,
                        Value &scaleIsZero) const {
    scaleIsZero = createCompare(rewriter, loc, scale, constants.zero,
                                CompareFn::veq, i1Empty);
    return createSelect(rewriter, loc, scaleIsZero, constants.one, scale,
                        floatEmpty);
  }

  Value createNormalizedSquareSum(PatternRewriter &rewriter, Location loc,
                                  ArrayRef<Value> absOperands,
                                  const HypotConstants &constants, Value scale,
                                  Value safeScale, Value scaleIsZero,
                                  Value floatEmpty, Value i1Empty) const {
    Value normalizedXSquare = createNormalizedSquareTerm(
        rewriter, loc, absOperands[0], constants, scale, safeScale, scaleIsZero,
        floatEmpty, i1Empty);
    Value normalizedYSquare = createNormalizedSquareTerm(
        rewriter, loc, absOperands[1], constants, scale, safeScale, scaleIsZero,
        floatEmpty, i1Empty);
    Value squareSum = createLinalgBinOp<linalg::BinaryFn::add>(
        rewriter, loc, normalizedXSquare, normalizedYSquare, floatEmpty);
    for (Value absOperand : absOperands.drop_front(2)) {
      Value normalizedSquare = createNormalizedSquareTerm(
          rewriter, loc, absOperand, constants, scale, safeScale, scaleIsZero,
          floatEmpty, i1Empty);
      squareSum = createLinalgBinOp<linalg::BinaryFn::add>(
          rewriter, loc, squareSum, normalizedSquare, floatEmpty);
    }
    return squareSum;
  }

  Value createNormalizedSquareTerm(PatternRewriter &rewriter, Location loc,
                                   Value absInput,
                                   const HypotConstants &constants, Value scale,
                                   Value safeScale, Value scaleIsZero,
                                   Value floatEmpty, Value i1Empty) const {
    // The dominant term should be exactly 1 in real arithmetic. Selecting that
    // exact contribution avoids rounding noise from (scale / safeScale)^2.
    Value inputIsScale =
        createCompare(rewriter, loc, absInput, scale, CompareFn::veq, i1Empty);
    Value normalized =
        createNormalizedValue(rewriter, loc, absInput, safeScale, floatEmpty);
    Value normalizedSquare =
        createSquare(rewriter, loc, normalized, floatEmpty);
    Value nonZeroTerm = createSelect(rewriter, loc, inputIsScale, constants.one,
                                     normalizedSquare, floatEmpty);
    return createSelect(rewriter, loc, scaleIsZero, constants.zero, nonZeroTerm,
                        floatEmpty);
  }

  Value createNormalizedValue(PatternRewriter &rewriter, Location loc,
                              Value absInput, Value safeScale,
                              Value floatEmpty) const {
    return createLinalgBinOp<linalg::BinaryFn::div>(rewriter, loc, absInput,
                                                    safeScale, floatEmpty);
  }

  Value createSquare(PatternRewriter &rewriter, Location loc, Value normalized,
                     Value floatEmpty) const {
    return createLinalgBinOp<linalg::BinaryFn::mul>(rewriter, loc, normalized,
                                                    normalized, floatEmpty);
  }

  Value createHypotResult(PatternRewriter &rewriter, Location loc,
                          const PreparedOperands &operands,
                          ArrayRef<Value> absOperands,
                          const HypotConstants &constants, Value scale,
                          Value squareSum, Value scaleIsZero, Value floatEmpty,
                          Value i1Empty) const {
    Value scaledRoot = createHFusionUnaryOp<hfusion::UnaryFn::sqrt>(
        rewriter, loc, squareSum, floatEmpty);
    if (operands.originalElemType.isBF16()) {
      Value directResult =
          createDirectHypotResult(rewriter, loc, absOperands, floatEmpty);
      Value useDirectResult = createUseDirectHypotMask(
          rewriter, loc, constants, scale, absOperands.size(), i1Empty);
      scaledRoot =
          refineSqrtForBF16(rewriter, loc, constants, squareSum, scaledRoot,
                            scaleIsZero, floatEmpty, i1Empty);
      Value scaledResult = createLinalgBinOp<linalg::BinaryFn::mul>(
          rewriter, loc, scale, scaledRoot, floatEmpty);
      return createSelect(rewriter, loc, useDirectResult, directResult,
                          scaledResult, floatEmpty);
    }
    return createLinalgBinOp<linalg::BinaryFn::mul>(rewriter, loc, scale,
                                                    scaledRoot, floatEmpty);
  }

  Value createDirectHypotResult(PatternRewriter &rewriter, Location loc,
                                ArrayRef<Value> absOperands,
                                Value floatEmpty) const {
    Value xSquare = createSquare(rewriter, loc, absOperands[0], floatEmpty);
    Value ySquare = createSquare(rewriter, loc, absOperands[1], floatEmpty);
    Value squareSum = createLinalgBinOp<linalg::BinaryFn::add>(
        rewriter, loc, xSquare, ySquare, floatEmpty);
    for (Value absOperand : absOperands.drop_front(2)) {
      Value operandSquare = createSquare(rewriter, loc, absOperand, floatEmpty);
      squareSum = createLinalgBinOp<linalg::BinaryFn::add>(
          rewriter, loc, squareSum, operandSquare, floatEmpty);
    }
    return createHFusionUnaryOp<hfusion::UnaryFn::sqrt>(rewriter, loc,
                                                        squareSum, floatEmpty);
  }

  Value createUseDirectHypotMask(PatternRewriter &rewriter, Location loc,
                                 const HypotConstants &constants, Value scale,
                                 size_t arity, Value i1Empty) const {
    double directMinScale = std::sqrt(std::numeric_limits<float>::min());
    double directMaxScale = std::sqrt(std::numeric_limits<float>::max() /
                                      static_cast<double>(arity));
    Value minScale = createFloatConst(rewriter, loc, constants.zero.getType(),
                                      directMinScale);
    Value maxScale = createFloatConst(rewriter, loc, constants.zero.getType(),
                                      directMaxScale);
    Value scaleGeMin =
        createCompare(rewriter, loc, scale, minScale, CompareFn::vge, i1Empty);
    Value scaleLeMax =
        createCompare(rewriter, loc, scale, maxScale, CompareFn::vle, i1Empty);
    return createAnd(rewriter, loc, scaleGeMin, scaleLeMax, i1Empty);
  }

  Value refineSqrtForBF16(PatternRewriter &rewriter, Location loc,
                          const HypotConstants &constants, Value squareSum,
                          Value root, Value scaleIsZero, Value floatEmpty,
                          Value i1Empty) const {
    // For bf16 inputs the final answer is cast back from f32. A single Newton
    // step on sqrt(sum), where sum is already normalized into a small range,
    // reduces residual error enough to avoid rare multi-ulp bf16 mismatches.
    Value rootIsZero = createCompare(rewriter, loc, root, constants.zero,
                                     CompareFn::veq, i1Empty);
    Value skipRefine =
        createOr(rewriter, loc, scaleIsZero, rootIsZero, i1Empty);
    Value sumOverRoot = createLinalgBinOp<linalg::BinaryFn::div>(
        rewriter, loc, squareSum, root, floatEmpty);
    Value rootPlusCorrection = createLinalgBinOp<linalg::BinaryFn::add>(
        rewriter, loc, root, sumOverRoot, floatEmpty);
    Value half = createFloatConst(rewriter, loc, constants.zero.getType(), 0.5);
    Value refined = createLinalgBinOp<linalg::BinaryFn::mul>(
        rewriter, loc, rootPlusCorrection, half, floatEmpty);
    return createSelect(rewriter, loc, skipRefine, root, refined, floatEmpty);
  }

  Value applySpecialCases(PatternRewriter &rewriter, Location loc,
                          const HypotConstants &constants,
                          const SpecialValueMasks &masks, Value result,
                          Value floatEmpty) const {
    result = createSelect(rewriter, loc, masks.anyNan, constants.nan, result,
                          floatEmpty);
    return createSelect(rewriter, loc, masks.anyInf, constants.inf, result,
                        floatEmpty);
  }

  Value roundF32ToNearestEvenBF16Value(PatternRewriter &rewriter, Location loc,
                                       Value input) const {
    Type i32Type = rewriter.getI32Type();
    Value i32Empty =
        utils::createEmptyOpWithTargetElemType(rewriter, loc, input, i32Type);
    Value f32Empty = utils::createEmptyOp(rewriter, loc, input);
    Value bitPattern = createBitcast(rewriter, loc, input, i32Type, i32Empty);
    Value shift16 = createIntConst(rewriter, loc, i32Type, 16);
    Value one = createIntConst(rewriter, loc, i32Type, 1);
    Value biasBase = createIntConst(rewriter, loc, i32Type, 0x7FFF);
    Value truncationMask = createIntConst(rewriter, loc, i32Type, -65536);

    Value upperHalf = createHFusionBinOp<hfusion::BinaryFn::shrui>(
        rewriter, loc, bitPattern, shift16, i32Empty);
    Value lsb = createHFusionBinOp<hfusion::BinaryFn::vand>(
        rewriter, loc, upperHalf, one, i32Empty);
    Value roundBias = createLinalgBinOp<linalg::BinaryFn::add>(
        rewriter, loc, biasBase, lsb, i32Empty);
    Value biased = createLinalgBinOp<linalg::BinaryFn::add>(
        rewriter, loc, bitPattern, roundBias, i32Empty);
    Value roundedBits = createHFusionBinOp<hfusion::BinaryFn::vand>(
        rewriter, loc, biased, truncationMask, i32Empty);
    return createBitcast(rewriter, loc, roundedBits, rewriter.getF32Type(),
                         f32Empty);
  }

  Value castResultToOriginalType(PatternRewriter &rewriter, Location loc,
                                 const PreparedOperands &operands,
                                 Value result) const {
    if (!operands.castBackToOriginal)
      return result;
    if (operands.originalElemType.isBF16()) {
      // Round to a bf16-exact f32 value first so the subsequent cast becomes an
      // exact representation change instead of relying on backend tie-breaking
      // at f32->bf16 midpoint cases.
      result = roundF32ToNearestEvenBF16Value(rewriter, loc, result);
    }
    // Hypot computes low-precision results in f32, so cast-back should follow
    // IEEE round-to-nearest-even for both f16 and bf16.
    return hfusion::castTo(rewriter, result, operands.originalElemType,
                           hfusion::RoundMode::RINT);
  }

  template <linalg::BinaryFn fun>
  Value createLinalgBinOp(PatternRewriter &rewriter, Location loc, Value lhs,
                          Value rhs, Value out) const {
    return hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                   linalg::BinaryFnAttr>(
               rewriter, loc, fun, ValueRange{lhs, rhs}, ValueRange{out})
        ->getResult(0);
  }

  template <linalg::UnaryFn fun>
  Value createLinalgUnaryOp(PatternRewriter &rewriter, Location loc,
                            Value input, Value out) const {
    return hfusion::createUnaryOp<linalg::ElemwiseUnaryOp, linalg::UnaryFn,
                                  linalg::UnaryFnAttr>(
               rewriter, loc, fun, ValueRange{input}, ValueRange{out})
        ->getResult(0);
  }

  template <hfusion::UnaryFn fun>
  Value createHFusionUnaryOp(PatternRewriter &rewriter, Location loc,
                             Value input, Value out) const {
    return hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                                  hfusion::UnaryFnAttr>(
               rewriter, loc, fun, ValueRange{input}, ValueRange{out})
        ->getResult(0);
  }

  template <hfusion::BinaryFn fun>
  Value createHFusionBinOp(PatternRewriter &rewriter, Location loc, Value lhs,
                           Value rhs, Value out) const {
    return hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                   hfusion::BinaryFnAttr>(
               rewriter, loc, fun, ValueRange{lhs, rhs}, ValueRange{out})
        ->getResult(0);
  }

  Value createFloatConst(PatternRewriter &rewriter, Location loc, Type elemType,
                         double value) const {
    return rewriter.create<arith::ConstantOp>(
        loc, elemType, rewriter.getFloatAttr(elemType, value));
  }

  Value createIntConst(PatternRewriter &rewriter, Location loc, Type intType,
                       int64_t value) const {
    return rewriter.create<arith::ConstantOp>(
        loc, intType, rewriter.getIntegerAttr(intType, value));
  }

  Value createBitcast(PatternRewriter &rewriter, Location loc, Value input,
                      Type targetElemType, Value out) const {
    auto shapedType = cast<ShapedType>(input.getType());
    return rewriter
        .create<hfusion::BitcastOp>(loc,
                                    TypeRange{shapedType.clone(targetElemType)},
                                    ValueRange{input}, ValueRange{out})
        ->getResult(0);
  }

  Value createCompare(PatternRewriter &rewriter, Location loc, Value lhs,
                      Value rhs, CompareFn compareFn, Value out) const {
    auto cmpPredicateAttr = rewriter.getAttr<hfusion::CompareFnAttr>(compareFn);
    auto cmpModeAttr = rewriter.getNamedAttr(
        hfusion::CompareFnAttr::getMnemonic(), cmpPredicateAttr);
    return rewriter
        .create<hfusion::CompareOp>(loc, TypeRange{out}, ValueRange{lhs, rhs},
                                    ValueRange{out}, ArrayRef{cmpModeAttr})
        ->getResult(0);
  }

  Value createVNot(PatternRewriter &rewriter, Location loc, Value input,
                   Value out) const {
    return hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp, hfusion::UnaryFn,
                                  hfusion::UnaryFnAttr>(
               rewriter, loc, hfusion::UnaryFn::vnot, ValueRange{input},
               ValueRange{out})
        ->getResult(0);
  }

  Value createIsNan(PatternRewriter &rewriter, Location loc, Value input,
                    Value i1Out) const {
    auto equalSelf =
        createCompare(rewriter, loc, input, input, CompareFn::veq, i1Out);
    return createVNot(rewriter, loc, equalSelf, i1Out);
  }

  Value createIsInf(PatternRewriter &rewriter, Location loc, Value absInput,
                    Value inf, Value i1Out) const {
    return createCompare(rewriter, loc, absInput, inf, CompareFn::veq, i1Out);
  }

  Value createSelect(PatternRewriter &rewriter, Location loc, Value cond,
                     Value trueValue, Value falseValue, Value out) const {
    return rewriter
        .create<hfusion::SelectOp>(loc, TypeRange{out},
                                   ValueRange{cond, trueValue, falseValue},
                                   ValueRange{out})
        ->getResult(0);
  }

  Value createMax(PatternRewriter &rewriter, Location loc, Value lhs, Value rhs,
                  Value out, Value i1Out) const {
    auto lhsGtRhs =
        createCompare(rewriter, loc, lhs, rhs, CompareFn::vgt, i1Out);
    return createSelect(rewriter, loc, lhsGtRhs, lhs, rhs, out);
  }

  Value createOr(PatternRewriter &rewriter, Location loc, Value lhs, Value rhs,
                 Value out) const {
    return createHFusionBinOp<hfusion::BinaryFn::vor>(rewriter, loc, lhs, rhs,
                                                      out);
  }

  Value createAnd(PatternRewriter &rewriter, Location loc, Value lhs, Value rhs,
                  Value out) const {
    return createHFusionBinOp<hfusion::BinaryFn::vand>(rewriter, loc, lhs, rhs,
                                                       out);
  }
};

namespace {
std::optional<bool> getAnnotateSoftSIMDMode(hfusion::ElemwiseBinaryOp op) {
  std::optional<Operation *> softSIMDMode =
      utils::getAnnotateOpWithAttr(op.getResult(0), "soft_simd_mode");
  if (!softSIMDMode.has_value()) {
    return std::nullopt;
  }
  BoolAttr softSIMDAttrVal =
      softSIMDMode.value()->getAttrOfType<BoolAttr>("soft_simd_mode");
  if (!softSIMDAttrVal) {
    return std::nullopt;
  }
  return softSIMDAttrVal.getValue();
}

/// Compute mask and exp2 for valid shift
/// outputs:
///   mask: true        if shift_i in [0, maxShift) else false
///   exp2: 2 ^ shift_i if shift_i in [0, maxShift) else     0
std::tuple<Value, Value> createI32ValidExp2(PatternRewriter &rewriter,
                                            Location loc, Value shift,
                                            uint32_t maxShift) {
  Type i32 = rewriter.getI32Type();
  Value c0 = utils::createConstantOp(rewriter, loc, i32, 0);
  Value c2 = utils::createConstantOp(rewriter, loc, i32, 2);
  Value cmax = utils::createConstantOp(rewriter, loc, i32, maxShift);

  // compute mask
  Value negativeMask =
      createCmpOp(rewriter, loc, shift, c0, CompareFn::vge)->getResult(0);
  Value bitwidthMask =
      createCmpOp(rewriter, loc, shift, cmax, CompareFn::vlt)->getResult(0);

  Value maskEmpty = utils::createEmptyOp(rewriter, loc, negativeMask);
  Value mask =
      hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                              hfusion::BinaryFnAttr>(
          rewriter, loc, hfusion::BinaryFn::vand,
          ValueRange{negativeMask, bitwidthMask}, ValueRange{maskEmpty})
          ->getResult(0);

  // compute valid shift
  Value validShiftEmpty = utils::createEmptyOp(rewriter, loc, shift);
  Value validShift =
      rewriter
          .create<hfusion::SelectOp>(loc, TypeRange(validShiftEmpty.getType()),
                                     ValueRange{mask, shift, c0},
                                     ValueRange{validShiftEmpty})
          ->getResult(0);

  // compute 2 ^ valid_shift
  Value exp2Empty = utils::createEmptyOp(rewriter, loc, validShift);
  Value exp2 =
      hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                              hfusion::BinaryFnAttr>(
          rewriter, loc, hfusion::BinaryFn::powi, ValueRange{c2, validShift},
          ValueRange{exp2Empty})
          ->getResult(0);

  return {mask, exp2};
}

/// Compute fallback result for shri with invalid shift
/// outputs:
///     fallback: 0 if value_i >= 0 else -1
Value createI32ValueFallback(PatternRewriter &rewriter, Location loc,
                             Value value) {
  Type i32 = rewriter.getI32Type();
  Value c0 = utils::createConstantOp(rewriter, loc, i32, 0);
  Value cn1 = utils::createConstantOp(rewriter, loc, i32, -1);

  Value posValue =
      createCmpOp(rewriter, loc, value, c0, CompareFn::vge)->getResult(0);

  Value fallbackEmpty = utils::createEmptyOp(rewriter, loc, value);
  Value fallback =
      rewriter
          .create<hfusion::SelectOp>(loc, TypeRange{fallbackEmpty.getType()},
                                     ValueRange{posValue, c0, cn1},
                                     ValueRange{fallbackEmpty})
          ->getResult(0);

  return fallback;
}

} // namespace

/// Normalize tensor shli to powi and mul for SIMD
/// input:
///   dst = hfusion.elemwise_binary {shli} (value, shift)
/// range:
///   value, shift in [i8, i16, i32]
/// exception:
///   result_i is 0 if shift_i < -1 or shift_i > 31
/// detail:
///   # 1. cast to i32
///   shift = cast(shift) -> i32
///   value = cast(value) -> i32
///   # 2. compute masks for shift
///   mask = (shift >= 0) && (shift < 32)
///   # 3. compute for valid elems
///   valid_shift = select(mask, shift, 0)
///   valid_result = mul(value, pow(2, valid))
///   # 4. merge result
///   result = select(mask, valid_result, 0)
///   # 5. cast back
///   result = cast(result) -> origin [trunc-with-overflow]
struct NormalizeShiftLeftOp
    : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();
    if (op.getFun() != hfusion::BinaryFn::shli)
      return failure();

    // check annotation
    auto softSIMDMode = getAnnotateSoftSIMDMode(op);
    if (!(softSIMDMode.has_value() && softSIMDMode.value()))
      return failure();

    Location loc = op.getLoc();
    auto inputs = op.getDpsInputs();
    Value value = inputs[0];
    Value shift = inputs[1];
    Type valueElemType = getElementTypeOrSelf(value);
    Type shiftElemType = getElementTypeOrSelf(shift);
    if (valueElemType.isInteger(64) || shiftElemType.isInteger(64))
      return failure();

    // check tensor shape
    auto valueType = dyn_cast<RankedTensorType>(value.getType());
    auto shiftType = dyn_cast<RankedTensorType>(shift.getType());
    if (!valueType || !shiftType ||
        valueType.getShape() != shiftType.getShape()) {
      return failure();
    }

    // cast
    Type i32 = rewriter.getI32Type();
    Value valueAsI32 =
        (valueElemType == i32) ? value : hfusion::castTo(rewriter, value, i32);
    Value shiftAsI32 =
        (shiftElemType == i32) ? shift : hfusion::castTo(rewriter, shift, i32);

    // compute 2 ^ shift for valid elems
    // maxShift = 32: exp2 is a multiplier; i32 mul is modular, so 2^31
    // overflowing to negative is harmless -> shift == 31 stays valid
    auto [mask, exp2] = createI32ValidExp2(rewriter, loc, shiftAsI32, 32);

    // compute value * (2 ^ shift)
    Value resultAsI32Empty = utils::createEmptyOp(rewriter, loc, valueAsI32);
    Value resultAsI32 =
        hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                                linalg::BinaryFnAttr>(
            rewriter, loc, linalg::BinaryFn::mul, ValueRange{valueAsI32, exp2},
            ValueRange{resultAsI32Empty})
            ->getResult(0);

    // mask result for invalid
    Value c0 = utils::createConstantOp(rewriter, loc, i32, 0);
    Value maskedResultEmpty = utils::createEmptyOp(rewriter, loc, shiftAsI32);
    Value maskedResult = rewriter
                             .create<hfusion::SelectOp>(
                                 loc, TypeRange(maskedResultEmpty.getType()),
                                 ValueRange{mask, resultAsI32, c0},
                                 ValueRange{maskedResultEmpty})
                             ->getResult(0);

    // cast back
    Value result = (valueElemType == i32)
                       ? maskedResult
                       : hfusion::castTo(rewriter, maskedResult, valueElemType,
                                         hfusion::RoundMode::TRUNCWITHOVERFLOW,
                                         std::nullopt, /*enableOverflow*/ true);

    rewriter.replaceOp(op, result);
    return success();
  };
};

/// Normalize tensor shri to powi and div for SIMD
/// input:
///   dst = hfusion.elemwise_binary {shri} (value, shift)
/// range:
///   value, shift in [i8, i16]
/// exceptions:
///   result_i is  0 if (shift_i < -1 || shift_i > bitwidth) and value_i >= 0
///   result_i is -1 if (shift_i < -1 || shift_i > bitwidth) and value_i <  0
/// detail:
///   # 1. cast to i32
///   shift = cast(shift) -> i32
///   value = cast(value) -> i32
///   # 2. compute masks for shift
///   mask = (shift >= 0) && (shift < 32)
///   # 3. compute for valid elems
///   valid_shift = select(mask, shift, 0)
///   valid_result = floordiv(value, pow(2, valid))
///   other_result = 0 ? value >= 0 : 1
///   # 4. merge result
///   result = select(mask, valid_result, other_result)
///   # 5. cast back
///   result = cast(result) -> origin [trunc-with-overflow]
struct NormalizeShiftRightOp
    : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics())
      return failure();
    if (op.getFun() != hfusion::BinaryFn::shrsi)
      return failure();

    // check annotation
    auto softSIMDMode = getAnnotateSoftSIMDMode(op);
    if (!(softSIMDMode.has_value() && softSIMDMode.value()))
      return failure();

    Location loc = op.getLoc();
    auto inputs = op.getDpsInputs();
    Value value = inputs[0];
    Value shift = inputs[1];
    Type valueElemType = getElementTypeOrSelf(value);
    Type shiftElemType = getElementTypeOrSelf(shift);

    // check tensor shape
    auto valueType = dyn_cast<RankedTensorType>(value.getType());
    auto shiftType = dyn_cast<RankedTensorType>(shift.getType());
    if (!valueType || !shiftType ||
        valueType.getShape() != shiftType.getShape()) {
      return failure();
    }

    if (valueElemType.isInteger(32) || shiftElemType.isInteger(32) ||
        valueElemType.isInteger(64) || shiftElemType.isInteger(64)) {
      return failure();
    }

    // cast
    Type i32 = rewriter.getI32Type();
    Value valueAsI32 = hfusion::castTo(rewriter, value, i32);
    Value shiftAsI32 = hfusion::castTo(rewriter, shift, i32);

    // compute 2 ^ shift for valid elems
    // maxShift = 31: exp2 is a divisor; floordiv is non-modular, so exclude
    // 2^31 which overflows to a negative i32 -> wrong result
    auto [mask, exp2] = createI32ValidExp2(rewriter, loc, shiftAsI32, 31);

    // compute floor_div(value, exp2Shift)
    Value resultAsI32Empty = utils::createEmptyOp(rewriter, loc, valueAsI32);
    Value resultAsI32 =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, loc, hfusion::BinaryFn::floordivsi,
            ValueRange{valueAsI32, exp2}, ValueRange{resultAsI32Empty})
            ->getResult(0);

    // mask result for invalid
    Value fallback = createI32ValueFallback(rewriter, loc, valueAsI32);
    Value maskedEmpty = utils::createEmptyOp(rewriter, loc, resultAsI32);
    Value masked =
        rewriter
            .create<hfusion::SelectOp>(loc, TypeRange{maskedEmpty.getType()},
                                       ValueRange{mask, resultAsI32, fallback},
                                       ValueRange{maskedEmpty})
            ->getResult(0);

    // cast back
    Value result = hfusion::castTo(rewriter, masked, valueElemType,
                                   hfusion::RoundMode::TRUNCWITHOVERFLOW,
                                   std::nullopt, /*enableOverflow*/ true);

    rewriter.replaceOp(op, result);
    return success();
  }
};

/// normalize shift i8 (if not handled before)
/// eg.
///   %res = shift %src : i8
/// is normalized to
///   %tmp0 = cast %src i8 to i16
///   %tmp1 = shift %tmp0 : i16
///   %res = cast %tmp1 i16 to i8
struct NormalizeShiftI8ToI16
    : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureTensorSemantics()) {
      return failure();
    }

    auto fun = op.getFun();
    if (!(fun == hfusion::BinaryFn::shli || fun == hfusion::BinaryFn::shrsi ||
          fun == hfusion::BinaryFn::shrui)) {
      return failure();
    }

    if (fun == hfusion::BinaryFn::shli || fun == hfusion::BinaryFn::shrsi) {
      auto softSIMDMode = getAnnotateSoftSIMDMode(op);
      if (softSIMDMode.has_value() && softSIMDMode.value()) {
        return failure();
      }
    }

    Value input = op.getDpsInputs()[0];
    Type inputElemType = getElementTypeOrSelf(input.getType());
    if (!inputElemType.isInteger(8)) {
      return failure();
    }

    auto loc = op->getLoc();
    auto targetElemType = rewriter.getI16Type();
    auto shift = op.getDpsInputs()[1];
    hfusion::TypeFn cast_integer_type = (fun == hfusion::BinaryFn::shrui)
                                            ? hfusion::TypeFn::cast_unsigned
                                            : hfusion::TypeFn::cast_signed;
    Value inputOfI16 =
        hfusion::castTo(rewriter, input, targetElemType, cast_integer_type);
    Value shiftOfI16 =
        hfusion::castTo(rewriter, shift, targetElemType, cast_integer_type);

    auto shiftInit = utils::createEmptyOp(rewriter, loc, inputOfI16);
    Value resOfI16 =
        hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                                hfusion::BinaryFnAttr>(
            rewriter, loc, fun, ValueRange{inputOfI16, shiftOfI16},
            ValueRange(shiftInit))
            ->getResults()[0];

    auto srcElemType = rewriter.getI8Type();
    auto selectMode =
        utils::selectRoundMode<hfusion::RoundMode>(targetElemType, srcElemType);
    auto roundMode = (fun == hfusion::BinaryFn::shli)
                         ? hfusion::RoundMode::TRUNCWITHOVERFLOW
                         : selectMode;
    auto resOfI8 = hfusion::castTo(rewriter, resOfI16, srcElemType, roundMode,
                                   std::nullopt, true, cast_integer_type);

    rewriter.replaceOp(op, resOfI8);
    return success();
  }
};

/// Normalizes gather-like ops whose index operand is a non-i32 integer type
/// by casting the index tensor to i32.
///
/// Example:
///   gather(src, %index_i16, init) → cast %index_i16 → i32 →
///   gather(src, %index_i32, init)
struct NormalizeGatherIndexToI32 : public OpRewritePattern<hfusion::GatherOp> {
public:
  using OpRewritePattern<hfusion::GatherOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::GatherOp op,
                                PatternRewriter &rewriter) const override {
    // Step 1: guard on pure tensor semantics (common to both dialects) and let
    // the local trait apply dialect-specific constraints.
    if (!op.hasPureTensorSemantics())
      return failure();

    // Step 2: match a non-i32 integer index operand.
    Value index = op.getIndex();
    Type indexElemType = getElementTypeOrSelf(index.getType());
    if (!indexElemType.isInteger() || indexElemType.isInteger(32))
      return failure();

    // Step 3: cast the index tensor to i32 and rebuild the gather op.
    // The result type is derived from init, so it is unchanged by the index
    // cast and the op can be replaced in place.
    Value newIndex = hfusion::castTo(rewriter, index, rewriter.getI32Type());
    rewriter.replaceOpWithNewOp<hfusion::GatherOp>(op, op.getSrc(), newIndex,
                                                   op.getInit(), op.getAxis());
    return success();
  }
};

} // namespace mlir::hfusion

// Normalize scalar like tensor for linalg and hfusion ops.
void populateNormalizeScalarLikeHFusionPatterns(RewritePatternSet &patterns) {
  patterns.add<NormalizeScalarLikeTensorOp<hfusion::ElemwiseUnaryOp>>(
      patterns.getContext());
  patterns.add<NormalizeScalarLikeTensorOp<hfusion::ElemwiseBinaryOp>>(
      patterns.getContext());
  patterns.add<NormalizeScalarLikeTensorOp<hfusion::CompareOp>>(
      patterns.getContext());
  patterns.add<NormalizeScalarLikeTensorOp<hfusion::SelectOp>>(
      patterns.getContext());
  patterns.add<NormalizeScalarLikeTensorOp<hfusion::CastOp>>(
      patterns.getContext());
  patterns.add<NormalizeScalarLikeTensorOp<linalg::ElemwiseUnaryOp>>(
      patterns.getContext());
  patterns.add<NormalizeScalarLikeTensorOp<linalg::ElemwiseBinaryOp>>(
      patterns.getContext());
  patterns.add<NormalizeScalarLikeTensorLinalgBrcOp>(patterns.getContext());
}

void populateNormalizeI1ToTargetPatterns(RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<NormalizeToTargetType<bool, hfusion::InterleaveOp>>(ctx);
  patterns.add<NormalizeToTargetType<bool, linalg::BroadcastOp>>(ctx);
  patterns.add<NormalizeToTargetType<bool, linalg::ReduceOp>>(ctx);
  patterns.add<NormalizeReduceXorI1ToI16>(ctx);
  patterns.add<NormalizeToTargetType<bool, CompareOp>>(ctx);
  patterns.add<NormalizeToTargetType<bool, SelectOp>>(ctx);
  patterns.add<NormalizeToTargetType<bool, linalg::TransposeOp>>(ctx);
  patterns.add<NormalizeToTargetType<bool, tensor::ConcatOp>>(ctx);
  patterns.add<NormalizeToTargetType<bool, tensor::InsertSliceOp>>(ctx);
  patterns.add<NormalizeToTargetType<bool, hfusion::ReduceWithIndexOp>>(ctx);
  patterns.add<NormalizeMuli1i>(ctx);
}

void populateNormalizeI8ToTargetPatterns(RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<NormalizeToTargetType<int8_t, hfusion::ElemwiseBinaryOp>>(ctx);
  patterns.add<NormalizeToTargetType<int8_t, hfusion::ElemwiseUnaryOp>>(ctx);
  patterns.add<NormalizeToTargetType<int8_t, linalg::ElemwiseBinaryOp>>(ctx);
  patterns.add<NormalizeToTargetType<int8_t, linalg::ElemwiseUnaryOp>>(ctx);
  patterns.add<NormalizeToTargetType<int8_t, hfusion::SelectOp>>(ctx);
  patterns.add<NormalizeToTargetType<int8_t, linalg::ReduceOp>>(ctx);
  patterns.add<NormalizeToTargetType<int8_t, hfusion::InterleaveOp>>(ctx);
  patterns.add<NormalizeToTargetType<int8_t, hfusion::DeinterleaveOp>>(ctx);
  patterns.add<NormalizeToTargetType<int8_t, hfusion::ReduceWithIndexOp>>(ctx);
  patterns.add<NormalizeToTargetType<int8_t, hfusion::GatherOp>>(ctx);
  patterns.add<NormalizeToTargetType<int8_t, linalg::BroadcastOp>>(ctx);
  patterns.add<NormalizeToTargetType<int8_t, tensor::InsertSliceOp>>(ctx);
  patterns.add<NormalizeCumOpI8ToTargetType<hfusion::CumsumOp>>(ctx);
  patterns.add<NormalizeCumOpI8ToTargetType<hfusion::CumprodOp>>(ctx);
}

void populateNormalizeF16ToF32Patterns(RewritePatternSet &patterns) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<NormalizeF16ToF32Type<linalg::ElemwiseUnaryOp>>(ctx);
  patterns.add<NormalizeF16ToF32Type<hfusion::ElemwiseBinaryOp>>(ctx);
  patterns.add<NormalizeF16ToF32Type<hfusion::ElemwiseUnaryOp>>(ctx);
  patterns.add<NormalizeCumOpF16ToF32Type<hfusion::CumsumOp>>(ctx);
  patterns.add<NormalizeCumOpF16ToF32Type<hfusion::CumprodOp>>(ctx);
  patterns.add<NormalizeMatMulBase<linalg::BatchMatmulOp>>(ctx);
  patterns.add<NormalizeMatMulBase<linalg::MatmulOp>>(ctx);
}

void populateNormalizeHFusionPatterns(RewritePatternSet &patterns) {
  populateNormalizeF16ToF32Patterns(patterns);
  patterns.add<NormalizeGatherMaskOp>(patterns.getContext());
  patterns.add<NormalizeSinOp>(patterns.getContext());
  patterns.add<NormalizeCosOp>(patterns.getContext());
  patterns.add<NormalizeAsinOp>(patterns.getContext());
  patterns.add<NormalizeAcosOp>(patterns.getContext());
  patterns.add<NormalizeAcoshOp>(patterns.getContext());
  patterns.add<NormalizeAsinhOp>(patterns.getContext());
  patterns.add<NormalizeLgammaOp>(patterns.getContext());
  patterns.add<NormalizeAtanOp>(patterns.getContext());
  patterns.add<NormalizeAtan2Op>(patterns.getContext());
  patterns.add<NormalizeAtanhOp>(patterns.getContext());
  patterns.add<NormalizeTanOp>(patterns.getContext());
  patterns.add<NormalizeTanhOp>(patterns.getContext());
  patterns.add<NormalizeI8I32CmpOp>(patterns.getContext());
  patterns.add<NormalizeMulRec>(patterns.getContext());
  patterns.add<NormalizeCopysignOp>(patterns.getContext());
  patterns.add<NormalizeModOp>(patterns.getContext());
  patterns.add<NormalizeCmpToCastOp>(patterns.getContext());
  patterns.add<NormalizeNegToMul>(patterns.getContext());
  patterns.add<NormalizeDivVSToRec>(patterns.getContext());
  patterns.add<NormalizeVPowiToPowf>(patterns.getContext());
  patterns.add<NormalizeSubVSToVMulAndVAdd>(patterns.getContext());
  patterns.add<NormalizeRSqrtOp>(patterns.getContext());
  patterns.add<NormalizeCeilandFloorOp>(patterns.getContext());
  patterns.add<NormalizeNearbyintOp>(patterns.getContext());
  patterns.add<NormalizeLogLikeOp>(patterns.getContext());
  patterns.add<NormalizeLog1pOp>(patterns.getContext());
  patterns.add<NormalizeExp2Op>(patterns.getContext());
  patterns.add<NormalizeExpM1Op>(patterns.getContext());
  patterns.add<NormalizeSinhOp>(patterns.getContext());
  patterns.add<NormalizeCoshOp>(patterns.getContext());
  patterns.add<NormalizeErfOp>(patterns.getContext());
  patterns.add<NormalizeBrcCast>(patterns.getContext());
  patterns.add<NormalizefillCastToTensorBrc>(patterns.getContext());
  patterns.add<NormalizeAnyToF32UnaryRecOp>(patterns.getContext());
  patterns.add<NormalizeCastLoweringOp>(patterns.getContext());
  patterns.add<NormalizeIsInfOp>(patterns.getContext());
  patterns.add<NormalizeIsNanOp>(patterns.getContext());
  patterns.add<NormalizeXorOp>(patterns.getContext());
  patterns.add<NormalizeIlogbOp>(patterns.getContext());
  patterns.add<NormalizeLdexpOp>(patterns.getContext());
  patterns.add<NormalizePowfOp>(patterns.getContext());
  patterns.add<NormalizeMinMaxNumFOp<BinaryFn::maxnumf>>(patterns.getContext());
  patterns.add<NormalizeMinMaxNumFOp<BinaryFn::minnumf>>(patterns.getContext());
  patterns.add<NormalizeReduceMinMaxNumFOp>(patterns.getContext());
  patterns.add<NormalizeF16ReduceSum>(patterns.getContext());
  patterns.add<ReduceWithIndexRAHighPerformance>(patterns.getContext());
  patterns.add<NormalizetruncfExtf>(patterns.getContext());
  populateNormalizeScalarLikeHFusionPatterns(patterns);
  populateNormalizeI1ToTargetPatterns(patterns);
  populateNormalizeI8ToTargetPatterns(patterns);
  patterns.add<NormalizeCDivandFloorDivIntOp>(patterns.getContext());
  patterns.add<NormalizeMulExtOp<hfusion::MulExtOp>,
               NormalizeMulExtOp<hfusion::MulExtUiOp,
                                 /*IsUnsigned=*/true>>(patterns.getContext());
  patterns.add<NormalizeDivSIandDivUIOp>(patterns.getContext());
  patterns.add<NormalizeCmpVne>(patterns.getContext());
  patterns.add<NormalizeArgMinMaxOp>(patterns.getContext());
  patterns.add<NormalizeToTargetType<int64_t, hfusion::ReduceWithIndexOp>>(
      patterns.getContext());

  patterns.add<NormalizeSignBitOp>(patterns.getContext());

  patterns.add<NormalizeHypotOp>(patterns.getContext());
  patterns.add<NormalizeErfInvOp>(patterns.getContext());
  patterns.add<NormalizeCylBesselI0Op>(patterns.getContext());
  patterns.add<NormalizeNextAfterOp>(patterns.getContext());
  patterns.add<NormalizeShiftLeftOp>(patterns.getContext());
  patterns.add<NormalizeShiftRightOp>(patterns.getContext());
  patterns.add<NormalizeShiftI8ToI16>(patterns.getContext());
  patterns.add<NormalizeGatherIndexToI32>(patterns.getContext());
}

namespace mlir::hfusion {
void populateNormalizeAtomicPatterns(RewritePatternSet &patterns,
                                     bool supportsRegBaseAtomic);
} // namespace mlir::hfusion

namespace {
struct NormalizeHFusionPass : public impl::NormalizeBase<NormalizeHFusionPass> {
public:
  explicit NormalizeHFusionPass(const NormalizeOptions &options)
      : NormalizeBase(options) {}

  void runOnOperation() final {
    ModuleOp moduleOp = getOperation()->getParentOfType<ModuleOp>();
    if (hacc::utils::isRegBasedArch(moduleOp) || useRegBase) {
      if (failed(runNormalizeRegBase(getOperation(), enableHighPrecision,
                                     enableFastDiv, enableDivRemPow2,
                                     enableFma)))
        signalPassFailure();
      return;
    }
    RewritePatternSet patterns(&getContext());
    populateNormalizeHFusionPatterns(patterns);
    // Same atomic decompose as regbase. Hardware add/max/min stay atomic ops.
    populateNormalizeAtomicPatterns(patterns, /*supportsRegBaseAtomic=*/true);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
} // namespace

std::unique_ptr<Pass>
mlir::hfusion::createHFusionNormalizeOpsPass(const NormalizeOptions &options) {
  return std::make_unique<NormalizeHFusionPass>(options);
}
