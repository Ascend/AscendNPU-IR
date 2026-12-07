//===------- LegalizeFP8.cpp - Legalize FP8 type Pass -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===---------------------------------------------------------------===//

#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/IR/HFusionImpl.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Tosa/Utils/ConversionUtils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
#define GEN_PASS_DEF_LEGALIZEFP8PASS
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hfusion;

class LegalizeFP8Pass : public impl::LegalizeFP8PassBase<LegalizeFP8Pass> {
public:
  void runOnOperation() override;
};

template <typename FP8Type, typename = std::enable_if_t<
                                std::is_same_v<Float8E4M3FNType, FP8Type> ||
                                std::is_same_v<Float8E5M2Type, FP8Type>>>
static bool isFP8(Type type) {
  if constexpr (std::is_same_v<FP8Type, Float8E4M3FNType>) {
    return isa<Float8E4M3FNType>(type);
  } else if constexpr (std::is_same_v<FP8Type, Float8E5M2Type>) {
    return isa<Float8E5M2Type>(type);
  } else {
    llvm::report_fatal_error("Unexpected FP8 type");
    return false;
  }
}

template <typename FP8Type, typename = std::enable_if_t<
                                std::is_same_v<Float8E4M3FNType, FP8Type> ||
                                std::is_same_v<Float8E5M2Type, FP8Type>>>
static Type getFP8Ty(PatternRewriter &rewriter) {
  if constexpr (std::is_same_v<FP8Type, Float8E4M3FNType>) {
    return rewriter.getFloat8E4M3FNType();
  } else if constexpr (std::is_same_v<FP8Type, Float8E5M2Type>) {
    return rewriter.getFloat8E5M2Type();
  } else {
    llvm::report_fatal_error("Unexpected FP8 type");
    return Type();
  }
}

// TODO-A5: requires proper Dialect/Utils/Util.h porting
template <typename T> static T selectRoundMode(Type inType, Type outType) {
  if (isa<Float8E5M2Type>(inType) || isa<Float8E4M3FNType>(inType) ||
      isa<Float8E5M2Type>(outType) || isa<Float8E4M3FNType>(outType))
    return T::RINT;
  return mlir::utils::selectRoundMode<T>(inType, outType);
}

// TODO-A5: requires proper Dialect/Utils/Util.h porting
template <typename FP8Type, typename = std::enable_if_t<
                                std::is_same_v<Float8E4M3FNType, FP8Type> ||
                                std::is_same_v<Float8E5M2Type, FP8Type>>>
static Value castFP8ToF32(PatternRewriter &rewriter, Value src) {
  auto srcTy = getElementTypeOrSelf(src.getType());
  auto f32Ty = rewriter.getF32Type();
  auto roundMode = selectRoundMode<hfusion::RoundMode>(srcTy, f32Ty);
  return castTo(rewriter, src, f32Ty, roundMode);
}

// TODO-A5: requires proper Dialect/Utils/Util.h porting
static Value castF32ToFP8(PatternRewriter &rewriter, Value src, Type fp8Ty) {
  auto roundMode =
      selectRoundMode<hfusion::RoundMode>(rewriter.getF32Type(), fp8Ty);
  // Overflow semantics differ between the two FP8 formats and must be
  // requested explicitly:
  //  - Float8E4M3FN has no infinity encoding (exponent all-ones is NaN), so
  //    the only legal result for an overflowing value is the finite saturation
  //    to +/-448 (OCP FP8 `satfinite` conversion). Without `enable_saturate`
  //    the cast yields NaN for values at or beyond the RTNE overflow midpoint
  //    (464), which is not a valid result for such an arithmetic operation.
  //  - Float8E5M2 does have infinities, and the OCP spec mandates the
  //    non-saturating (`overflow` -> inf) conversion for it, so saturation must
  //    stay disabled here.
  // Note `castTo`'s shorter overloads hard-code `enableSaturate=false`, so the
  // flag has to be passed through the full overload.
  bool enableSaturate = isa<Float8E4M3FNType>(fp8Ty);
  return castTo(rewriter, src, fp8Ty, roundMode,
                /*dst=*/std::nullopt, /*enableOverflow=*/true, enableSaturate,
                hfusion::TypeFn::cast_signed, hfusion::UnsignedMode::SI2SI);
}

template <typename FP8Type, typename = std::enable_if_t<
                                std::is_same_v<Float8E4M3FNType, FP8Type> ||
                                std::is_same_v<Float8E5M2Type, FP8Type>>>
static bool hasFP8Semantic(Operation *op) {
  auto isFP8Semantic = [](auto oper) {
    auto elemTy = getElementTypeOrSelf(oper.getType());
    return isFP8<FP8Type>(elemTy);
  };
  return std::any_of(op->getOperands().begin(), op->getOperands().end(),
                     isFP8Semantic);
}

template <typename FP8Type, typename = std::enable_if_t<
                                std::is_same_v<Float8E4M3FNType, FP8Type> ||
                                std::is_same_v<Float8E5M2Type, FP8Type>>>
static bool isFP8ElemTypeSelect(Operation *op) {
  if (!isa<arith::SelectOp>(op)) {
    return false;
  }
  return hasFP8Semantic<FP8Type>(op);
}

template <typename FP8Type, typename = std::enable_if_t<
                                std::is_same_v<Float8E4M3FNType, FP8Type> ||
                                std::is_same_v<Float8E5M2Type, FP8Type>>>
static bool shouldLegalizeFP8Op(Operation *op) {
  if (!hasFP8Semantic<FP8Type>(op))
    return false;
  // Support the compare operation
  if (isa<hfusion::CompareOp>(op)) {
    return true;
  }
  if (isa<linalg::ElemwiseUnaryOp>(op)) {
    auto unaryOp = cast<linalg::ElemwiseUnaryOp>(op);
    auto funAttr = unaryOp.getFun();
    // Support the ceil,floor,abs,exp,log,sqrt operation
    using unary = linalg::UnaryFn;
    return llvm::is_contained({unary::ceil, unary::floor, unary::abs,
                               unary::exp, unary::log, unary::sqrt},
                              funAttr);
  }
  if (isa<linalg::ElemwiseBinaryOp>(op)) {
    auto binaryOp = cast<linalg::ElemwiseBinaryOp>(op);
    auto funAttr = binaryOp.getFun();
    // Support the div,mul,add,sub operation
    using binary = linalg::BinaryFn;
    return llvm::is_contained(
        {binary::div, binary::mul, binary::add, binary::sub}, funAttr);
  }
  if (isa<linalg::ReduceOp>(op)) {
    return true;
  }
  if (isa<hfusion::ElemwiseUnaryOp>(op)) {
    auto unaryOp = cast<hfusion::ElemwiseUnaryOp>(op);
    auto funAttr = unaryOp.getFun();
    // Support the sin,cos,erf,exp2,log2,rsqrt,sqrt_rn operation
    using unary = hfusion::UnaryFn;
    return llvm::is_contained({unary::sin, unary::cos, unary::erf, unary::exp2,
                               unary::log2, unary::rsqrt, unary::sqrt},
                              funAttr);
  }
  if (isa<hfusion::ElemwiseBinaryOp>(op)) {
    auto binaryOp = cast<hfusion::ElemwiseBinaryOp>(op);
    auto funAttr = binaryOp.getFun();
    // Support the minnumf,maxnumf,maxf,minf operation
    using binary = hfusion::BinaryFn;
    return llvm::is_contained(
        {binary::minnumf, binary::maxnumf, binary::maxf, binary::minf},
        funAttr);
  }
  if (isa<hfusion::CumsumOp>(op)) {
    return true;
  }
  if (isa<hfusion::ReduceWithIndexOp>(op)) {
    return true;
  }
  // TODO: In the future, consider enabling the bisheng compiler to support
  // printing of fp8 types at the underlying level.
  if (isa<hfusion::PrintOp>(op)) {
    return true;
  }
  return false;
}

template <typename Op, typename FP8Type>
static Operation *
createNewOp(PatternRewriter &rewriter, Op op,
            SmallVector<std::pair<Value, Value>> &mappedOperands,
            SmallVector<std::pair<unsigned, Value>> &positionalOperands) {

  IRMapping mapper;
  for (auto [original, replacement] : mappedOperands) {
    mapper.map(original, replacement);
  }

  auto *newOp = rewriter.cloneWithoutRegions(*op, mapper);

  for (auto [index, replacement] : positionalOperands) {
    newOp->setOperand(index, replacement);
  }

  auto *ctx = op->getContext();
  for (const auto &[idx, res] : llvm::enumerate(op->getResults())) {
    ShapedType shapedType = cast<ShapedType>(res.getType());
    if (!(shapedType && isFP8<FP8Type>(getElementTypeOrSelf(shapedType)))) {
      continue;
    }
    auto newResTy = shapedType.clone(Float32Type::get(ctx));
    newOp->getResult(idx).setType(newResTy);
  }

  if (op->getNumRegions() <= 0)
    return newOp;

  Region &newRegion = newOp->getRegions().front();
  Block *newBlock = rewriter.createBlock(&newRegion);
  rewriter.setInsertionPointToStart(newBlock);
  Block *block = &op->getRegion(0).front();
  auto targetType = rewriter.getF32Type();
  for (BlockArgument bbArg : block->getArguments()) {
    auto argType = bbArg.getType();
    Type newArgType = isFP8<FP8Type>(argType) ? targetType : argType;
    mapper.map(bbArg, newBlock->addArgument(newArgType, bbArg.getLoc()));
  }
  for (auto &bodyOp : *block) {
    auto *newBodyOp = rewriter.clone(bodyOp, mapper);
    if ((isFP8ElemTypeSelect<FP8Type>(&bodyOp)) ||
        (!isa<linalg::YieldOp>(bodyOp) && !isa<arith::CmpFOp>(bodyOp) &&
         !isa<linalg::IndexOp>(bodyOp) && !isa<arith::IndexCastOp>(bodyOp) &&
         !isa<arith::CmpIOp>(bodyOp) && !isa<arith::SelectOp>(bodyOp))) {
      newBodyOp->getResult(0).setType(Float32Type::get(ctx));
    }
  }
  return newOp;
}

template <typename Op, typename FP8Type>
static void createF32ElementTypeOpRegion(Op fp8Op, PatternRewriter &rewriter) {
  // Handle ops in region too
  for (size_t regionIndex = 0; regionIndex < fp8Op->getNumRegions();
       regionIndex++) {
    fp8Op->getRegion(regionIndex)
        .walk([&](Operation *opInRegion) -> WalkResult {
          if (!shouldLegalizeFP8Op<FP8Type>(opInRegion))
            WalkResult::advance();
          for (auto operand : opInRegion->getOperands()) {
            auto defOp = operand.getDefiningOp();
            if (!defOp)
              continue;
            if (defOp->getParentOp() != opInRegion->getParentOp()) {
              Value castedOperand =
                  isFP8<FP8Type>(getElementTypeOrSelf(operand.getType()))
                      ? castFP8ToF32<FP8Type>(rewriter, operand)
                      : operand;

              // only replace operand used in this regionOp, rely on later
              // CSE and DCE to eliminate duplicate value
              rewriter.replaceUsesWithIf(operand, castedOperand,
                                         [&](OpOperand &use) {
                                           Operation *op = use.getOwner();
                                           return op == opInRegion;
                                         });
            }
          }
          return WalkResult::advance();
        });
  }
}

template <typename Op, typename FP8Type>
static void createF32ElementTypeOp(Op fp8Op, PatternRewriter &rewriter) {
  RewriterBase::InsertionGuard g(rewriter);
  rewriter.setInsertionPoint(fp8Op);

  Type fp8Type = getFP8Ty<FP8Type>(rewriter);
  [[maybe_unused]] Type f32Type = rewriter.getF32Type();

  // Count all the OPs that require casting.
  SmallVector<std::pair<Value, Value>> mappedOperands;
  SmallVector<std::pair<unsigned, Value>> positionalOperands;
  for (OpOperand &operand : fp8Op->getOpOperands()) {
    Value oper = operand.get();
    Value castedOperand = oper;
    if (isFP8<FP8Type>(getElementTypeOrSelf(oper.getType()))) {
      auto linalgOp = dyn_cast<linalg::LinalgOp>(fp8Op.getOperation());

      // A destination supplies only shape when neither its block argument nor
      // the tensor itself is used in the payload, including nested regions.
      if (linalgOp && linalgOp.isDpsInit(&operand) &&
          !linalgOp.payloadUsesValueFromOperand(&operand) &&
          !llvm::any_of(oper.getUsers(), [&](Operation *user) {
            return fp8Op->isProperAncestor(user);
          })) {
        castedOperand = utils::createEmptyOpWithTargetElemType(
            rewriter, fp8Op.getLoc(), oper, f32Type);
        positionalOperands.emplace_back(operand.getOperandNumber(),
                                        castedOperand);
      } else {
        castedOperand = castFP8ToF32<FP8Type>(rewriter, oper);
        mappedOperands.emplace_back(oper, castedOperand);
      }
    } else {
      mappedOperands.emplace_back(oper, castedOperand);
    }
  }

  auto newOp = createNewOp<Op, FP8Type>(rewriter, fp8Op, mappedOperands,
                                        positionalOperands);
  createF32ElementTypeOpRegion<Operation *, FP8Type>(newOp, rewriter);

  rewriter.setInsertionPointAfter(newOp);
  SmallVector<Value> castedResults;
  for (auto res : newOp->getResults()) {
    auto resType = getElementTypeOrSelf(res.getType());
    Value castedResult =
        resType.isF32() ? castF32ToFP8(rewriter, res, fp8Type) : res;
    castedResults.push_back(castedResult);
  }

  rewriter.replaceOp(fp8Op, castedResults);
}

template <typename Op, typename FP8Type>
static LogicalResult legalizeFP8(Op op, PatternRewriter &rewriter) {
  if (!shouldLegalizeFP8Op<FP8Type>(op))
    return failure();

  createF32ElementTypeOp<Op, FP8Type>(op, rewriter);
  return success();
}

template <typename Op> struct LegalizeFP8E4M3 : public OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    return legalizeFP8<Op, Float8E4M3FNType>(op, rewriter);
  }
};

template <typename Op> struct LegalizeFP8E5M2 : public OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    return legalizeFP8<Op, Float8E5M2Type>(op, rewriter);
  }
};

template <typename OpType>
static void registerOne(RewritePatternSet &patterns) {
  patterns.add<LegalizeFP8E4M3<OpType>>(patterns.getContext());
  patterns.add<LegalizeFP8E5M2<OpType>>(patterns.getContext());
}

template <typename... OpTypes>
static void registerAll(RewritePatternSet &patterns) {
  (registerOne<OpTypes>(patterns), ...);
}

void populateLegalizeFP8Pattern(RewritePatternSet &patterns) {
  registerAll<mlir::linalg::ElemwiseUnaryOp, mlir::linalg::ElemwiseBinaryOp,
              mlir::linalg::ReduceOp, mlir::hfusion::CastOp,
              mlir::hfusion::CompareOp, mlir::hfusion::CumsumOp,
              mlir::hfusion::ElemwiseBinaryOp, mlir::hfusion::ElemwiseUnaryOp,
              mlir::hfusion::ReduceWithIndexOp, mlir::hfusion::PrintOp>(
      patterns);
}

void LegalizeFP8Pass::runOnOperation() {
  MLIRContext *context = &getContext();
  RewritePatternSet patterns(context);
  populateLegalizeFP8Pattern(patterns);
  if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
    return signalPassFailure();
}

std::unique_ptr<Pass> mlir::hfusion::createLegalizeFP8Pass() {
  return std::make_unique<LegalizeFP8Pass>();
}
