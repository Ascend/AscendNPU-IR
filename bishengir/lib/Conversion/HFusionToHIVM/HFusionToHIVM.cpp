//===- HFusionToHIVM.cpp - HFusion to HIVM dialect conversion -------------===//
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
// This file implements a pass to convert HFusion dialect to HIVM dialect.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/HFusionToHIVM/HFusionToHIVM.h"
#include "bishengir/Conversion/HFusionToHIVM/HFusionToHIVMPass.h"
#include "bishengir/Conversion/HFusionToHIVM/Utils.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMTraits.h"
#include "bishengir/Dialect/HIVM/Interfaces/ExtraBufferOpInterface.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Target/LLVMIR/Dialect/ArmNeon/ArmNeonToLLVMIRTranslation.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"
#include <cstdint>
#include <type_traits>

namespace mlir {
#define GEN_PASS_DEF_CONVERTHFUSIONTOHIVM
#include "bishengir/Conversion/Passes.h.inc"
} // namespace mlir

#define DEBUG_TYPE "hfusion-to-hivm-converter"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define DBGSNL() (llvm::dbgs() << "\n")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir::utils::debugger;
using namespace mlir;
using namespace mlir::hivm;

namespace {

static void copyAttrIfPresent(Operation *const &srcOp, Operation *const &dstOp,
                              StringRef attrName) {
  if (auto attr = srcOp->getAttr(attrName)) {
    if (!dstOp->getAttr(attrName))
      dstOp->setAttr(attrName, attr);
  }
}

//===----------------------------------------------------------------------===//
// HFusionToHIVMElemwiseOp
//===----------------------------------------------------------------------===//

class ElemwiseOpConvertor {
public:
  ElemwiseOpConvertor(OpBuilder b, Operation *op,
                      const HFusionToHIVMLoweringConfig &config)
      : b(b), op(op), config(config) {
    assert(hfusion::reshape_utils::isMarkedAsElementwiseOp(op) &&
           "ElemwiseOpConvertor only converts elemwise op");
  }

  template <typename OpTy, typename... Args> OpTy create(Args... args) {
    auto dpsOp = cast<DestinationStyleOpInterface>(op);
    auto inputs = dpsOp.getDpsInputs();
    auto inits = dpsOp.getDpsInits();
    if constexpr (OpTy::template hasTrait<
                      hivm::ExtraBufferOpInterface::Trait>()) {
      return b.create<OpTy>(op->getLoc(), op->getResultTypes(), inputs, inits,
                            /*temp_buffer=*/Value{}, args...);
    } else {
      return b.create<OpTy>(op->getLoc(), op->getResultTypes(), inputs, inits,
                            args...);
    }
  }

  bool isRegisterBased() const { return config.isRegBased; }
  OpBuilder &getBuilder() { return b; }
  Operation *getOp() { return op; }

private:
  OpBuilder b;
  Operation *op;
  const HFusionToHIVMLoweringConfig &config;
};

hivm::CompareMode mapCompareModeHFusionToHiVM(hfusion::CompareFn hsCmpMode) {
  switch (hsCmpMode) {
  case hfusion::CompareFn::veq:
    return hivm::CompareMode::EQ;
  case hfusion::CompareFn::vne:
    return hivm::CompareMode::NE;
  case hfusion::CompareFn::vle:
    return hivm::CompareMode::LE;
  case hfusion::CompareFn::vlt:
    return hivm::CompareMode::LT;
  case hfusion::CompareFn::vge:
    return hivm::CompareMode::GE;
  case hfusion::CompareFn::vgt:
    return hivm::CompareMode::GT;
  case hfusion::CompareFn::vule:
    return hivm::CompareMode::LE;
  case hfusion::CompareFn::vuge:
    return hivm::CompareMode::GE;
  case hfusion::CompareFn::vugt:
    return hivm::CompareMode::GT;
  case hfusion::CompareFn::vult:
    return hivm::CompareMode::LT;
  }
  llvm::report_fatal_error(
      "mapCompareModeHFusionToHiVM: unsupported hfusion::CompareFn");
}

bool isSignedCompareMode(hfusion::CompareFn hsCmpMode) {
  switch (hsCmpMode) {
  case hfusion::CompareFn::vule:
  case hfusion::CompareFn::vuge:
  case hfusion::CompareFn::vugt:
  case hfusion::CompareFn::vult:
    return false;
  default:
    return true;
  }
}

hivm::TypeFn mapCastHFusionToHiVM(hfusion::TypeFn casting) {
  switch (casting) {
  case hfusion::TypeFn::cast_signed:
    return hivm::TypeFn::cast_signed;
  case hfusion::TypeFn::cast_unsigned:
    return hivm::TypeFn::cast_unsigned;
  case hfusion::TypeFn::bitcast:
    return hivm::TypeFn::bitcast;
  }
  llvm::report_fatal_error("unsupported hfusion::TypeFn");
}

Operation *convertNegfToMulOp(ElemwiseOpConvertor &b) {
  auto elemwiseOp = cast<linalg::ElemwiseUnaryOp>(b.getOp());
  auto input = elemwiseOp.getDpsInputs()[0];
  auto elementType = getElementTypeOrSelf(input);

  OpBuilder &builder = b.getBuilder();
  Value negOne = builder.create<arith::ConstantOp>(
      elemwiseOp->getLoc(), elementType,
      builder.getFloatAttr(elementType, -1.0));

  auto operation = cast<DestinationStyleOpInterface>(b.getOp());
  Location location = operation->getLoc();
  auto resultTypes = operation->getResultTypes();
  auto inits = operation.getDpsInits();

  return builder.create<hivm::VMulOp>(location, resultTypes,
                                      ValueRange{input, negOne}, inits);
}

Operation *convertUnaryLinalgOp(ElemwiseOpConvertor &b, linalg::UnaryFn kind) {
  switch (kind) {
  case linalg::UnaryFn::exp:
    return b.create<hivm::VExpOp>();
  case linalg::UnaryFn::log:
    return b.create<hivm::VLnOp>();
  case linalg::UnaryFn::abs:
    return b.create<hivm::VAbsOp>();
  case linalg::UnaryFn::negf:
    return convertNegfToMulOp(b);
  default:
    llvm::report_fatal_error("unsupported linalg unary operation kind");
  }
}

Operation *convertBinaryLinalgOp(ElemwiseOpConvertor &b,
                                 linalg::BinaryFn kind) {
  bool useSignedForUnsigned = !b.isRegisterBased();
  switch (kind) {
  case linalg::BinaryFn::add:
    return b.create<hivm::VAddOp>();
  case linalg::BinaryFn::mul:
    return b.create<hivm::VMulOp>();
  case linalg::BinaryFn::sub:
    return b.create<hivm::VSubOp>();
  case linalg::BinaryFn::div:
    return b.create<hivm::VDivOp>();
  case linalg::BinaryFn::div_unsigned:
    return b.create<hivm::VDivOp>(useSignedForUnsigned);
  case linalg::BinaryFn::max_signed:
    return b.create<hivm::VMaxOp>();
  case linalg::BinaryFn::min_signed:
    return b.create<hivm::VMinOp>();
  case linalg::BinaryFn::max_unsigned:
    return b.create<hivm::VMaxOp>(useSignedForUnsigned);
  case linalg::BinaryFn::min_unsigned:
    return b.create<hivm::VMinOp>(useSignedForUnsigned);
  default:
    llvm::report_fatal_error("unsupported linalg binary operation kind");
  }
}

Operation *convertUnaryHFusionOp(ElemwiseOpConvertor &b,
                                 hfusion::UnaryFn kind) {
  Operation *hivmOp = nullptr;

  switch (kind) {
  case hfusion::UnaryFn::relu:
    hivmOp = b.create<hivm::VReluOp>();
    break;
  case hfusion::UnaryFn::sqrt:
    hivmOp = b.create<hivm::VSqrtOp>();
    break;
  case hfusion::UnaryFn::sqrtfhp:
    hivmOp = b.create<hivm::VSqrtOp>();
    cast<hivm::VSqrtOp>(hivmOp).setIsHP(true);
    break;
  case hfusion::UnaryFn::rsqrt:
    hivmOp = b.create<hivm::VRsqrtOp>();
    break;
  case hfusion::UnaryFn::rec:
    hivmOp = b.create<hivm::VRecOp>();
    break;
  case hfusion::UnaryFn::vnot:
    hivmOp = b.create<hivm::VNotOp>();
    break;
  case hfusion::UnaryFn::tanh:
    hivmOp = b.create<hivm::VTanhOp>();
    break;
  case hfusion::UnaryFn::sin:
    hivmOp = b.create<hivm::VSinOp>();
    break;
  case hfusion::UnaryFn::cos:
    hivmOp = b.create<hivm::VCosOp>();
    break;
  case hfusion::UnaryFn::absi:
    hivmOp = b.create<hivm::VAbsOp>();
    break;
  case hfusion::UnaryFn::erf:
    hivmOp = b.create<hivm::VErfOp>();
    break;
  default:
    llvm::report_fatal_error("unsupported hfusion unary operation kind");
  }
  copyAttrIfPresent(b.getOp(), hivmOp, "cast");
  return hivmOp;
}

Operation *convertBinaryHFusionOp(ElemwiseOpConvertor &b,
                                  hfusion::BinaryFn kind) {
  Operation *hivmOp = nullptr;

  switch (kind) {
  case hfusion::BinaryFn::vor:
    hivmOp = b.create<hivm::VOrOp>();
    break;
  case hfusion::BinaryFn::vand:
    hivmOp = b.create<hivm::VAndOp>();
    break;
  case hfusion::BinaryFn::minf:
    hivmOp = b.create<hivm::VMinOp>();
    break;
  case hfusion::BinaryFn::maxf:
    hivmOp = b.create<hivm::VMaxOp>();
    break;
  case hfusion::BinaryFn::powi:
    hivmOp = b.create<hivm::VPowOp>();
    break;
  case hfusion::BinaryFn::shli:
    hivmOp = b.create<hivm::VShLOp>();
    break;
  case hfusion::BinaryFn::shrsi:
  case hfusion::BinaryFn::shrui:
    hivmOp = b.create<hivm::VShROp>(
        /*is_signed=*/kind == hfusion::BinaryFn::shrsi, /*round=*/false);
    break;
  case hfusion::BinaryFn::divfhp:
    hivmOp =
        b.create<hivm::VDivOp>(/*is_signed=*/true, /*isHighPrecision=*/true);
    break;
  case hfusion::BinaryFn::modui:
    hivmOp = b.create<hivm::VModUIOp>();
    break;
  case hfusion::BinaryFn::mod:
    hivmOp = b.create<hivm::VModOp>();
    break;
  case hfusion::BinaryFn::vxor:
    hivmOp = b.create<hivm::VXorOp>();
    break;
  default:
    llvm::report_fatal_error("unsupported hfusion binary operation kind");
  }
  copyAttrIfPresent(b.getOp(), hivmOp, "cast");
  return hivmOp;
}

Operation *convertCastHFusionOp(ElemwiseOpConvertor &b) {
  auto castOp = cast<hfusion::CastOp>(b.getOp());
  auto hivmOp = b.create<hivm::VCastOp>(
      hfusion_conversion_utils::mapRoundModeHFusionToHiVM(
          castOp.getRoundMode()),
      mapCastHFusionToHiVM(castOp.getCast()));
  if (b.isRegisterBased()) {
    hivmOp->setAttr(castOp.getEnableOverflowAttrName(),
                    b.getBuilder().getBoolAttr(castOp.getEnableOverflow()));
    hivmOp->setAttr(castOp.getEnableSaturateAttrName(),
                    b.getBuilder().getBoolAttr(castOp.getEnableSaturate()));
    auto unsignedMode = hfusion_conversion_utils::mapUnsignedModeHFusionToHiVM(
        castOp.getUnsignedMode());
    hivmOp->setAttr(
        hivm::UnsignedModeAttr::name,
        hivm::UnsignedModeAttr::get(castOp.getContext(), unsignedMode));
  }
  return hivmOp;
}

Operation *convertCompareHFusionOp(ElemwiseOpConvertor &b) {
  auto mode = cast<hfusion::CompareOp>(b.getOp()).getCompareFn();
  bool isSigned = !b.isRegisterBased() || isSignedCompareMode(mode);
  return b.create<hivm::VCmpOp>(isSigned, mapCompareModeHFusionToHiVM(mode));
}

Operation *convertTernaryHFusionOp(ElemwiseOpConvertor &b,
                                   hfusion::TernaryFn kind) {
  return b.create<hivm::VSelOp>();
}

Value brcOperand(OpBuilder &b, Location loc, Value scalarVal,
                 Value brcInitVal) {
  Type brcInitType = brcInitVal.getType();
  const bool isTensorType = isa<TensorType>(brcInitType);

  // A rank-zero tensor/memref must be extracted before it can feed a scalar
  // vbrc.
  if (isa<TensorType>(scalarVal.getType()))
    scalarVal = b.create<tensor::ExtractOp>(loc, scalarVal, ArrayRef<Value>{});
  else if (isa<MemRefType>(scalarVal.getType()))
    scalarVal = b.create<memref::LoadOp>(loc, scalarVal, ArrayRef<Value>{});

  auto resultTypeRange = isTensorType ? TypeRange(brcInitVal) : TypeRange();
  auto vbrcOp =
      b.create<hivm::VBrcOp>(loc, resultTypeRange, scalarVal, brcInitVal,
                             b.getDenseI64ArrayAttr(ArrayRef<int64_t>{}));
  Value newVal = isTensorType ? vbrcOp.getResult()[0] : brcInitVal;

  return newVal;
}

bool isScalarOperand(Value val, bool registerBased) {
  auto const &type = val.getType();
  return type.isIntOrFloat() ||
         (registerBased &&
          (isa<IndexType>(type) ||
           (isa<ShapedType>(type) && cast<ShapedType>(type).getRank() == 0)));
}

void getInvalidScalarOperands(HIVMStructuredOp *hivmOp,
                              SmallVector<size_t> &scalarOperands,
                              bool registerBased) {
  Operation *op = hivmOp->getOperation();
  // TODO: remove the vsub and vdiv special process and support scalar operands
  // for hivm ops
  if (auto *vsubOp = dyn_cast<hivm::VSubOp>(hivmOp)) {
    Value lhs = vsubOp->getSrc()[0];
    Value rhs = vsubOp->getSrc()[1];
    // Regbase can splat the original signed zero directly in a vector register.
    // Keep the subtraction scalar so +0 - +0 still produces +0 instead of
    // turning the zero minuend into a broadcast operand.
    auto moduleOp = op->getParentOfType<ModuleOp>();
    if (moduleOp && hacc::utils::isAscend950(moduleOp) &&
        vsubOp->hasPureTensorSemantics() &&
        isa<RankedTensorType>(rhs.getType()) &&
        lhs.getType() == getElementTypeOrSelf(rhs.getType())) {
      auto constant = lhs.getDefiningOp<arith::ConstantFloatOp>();
      if (constant && constant.value().isZero())
        return;
    }
    if (lhs.getType().isIntOrFloat()) {
      scalarOperands.push_back(0);
      return;
    }
  }
  if (auto *vdivOp = dyn_cast<hivm::VDivOp>(hivmOp)) {
    Type scalarSrc0Type = vdivOp->getSrc()[0].getType();
    Type scalarSrc1Type = vdivOp->getSrc()[0].getType();
    if (scalarSrc0Type.isIntOrFloat() && scalarSrc1Type.isIntOrFloat()) {
      scalarOperands.push_back(0);
      return;
    }
  }
  for (size_t idx = 0; idx < op->getNumOperands() - 1; ++idx) {
    auto oprd = op->getOperand(idx);
    if (isScalarOperand(oprd, registerBased) &&
        hivmOp->isVectorOnlyOperand(idx)) {
      scalarOperands.push_back(idx);
    }
  }
}

void convertInvalidScalarOperandByBrc(
    Operation *op, SmallVector<size_t> &invalidscalarOperands) {
  OpBuilder b(op);
  Value dstVal = op->getOperand(op->getNumOperands() - 1);

  for (size_t idx : invalidscalarOperands) {
    Value scalar = op->getOperand(idx);
    Value empty = utils::createEmptyOpWithTargetElemType(
        b, op->getLoc(), dstVal, getElementTypeOrSelf(scalar));
    op->setOperand(idx, brcOperand(b, op->getLoc(), scalar, empty));
  }
}

LogicalResult tryConvertInvalidScalarOperandByCommutative(
    HIVMStructuredOp *hivmOp, SmallVector<size_t> &invalidscalarOperands,
    bool registerBased) {
  Operation *op = hivmOp->getOperation();
  if (!op->hasTrait<OpTrait::CommutativeOpTrait>()) {
    return failure();
  }
  // swap input operands if allowed by commutative law
  for (int64_t idx = 0; idx < hivmOp->getNumDpsInputs(); ++idx) {
    if (invalidscalarOperands.empty()) {
      return success();
    }
    Value operand = hivmOp->getDpsInputOperand(idx)->get();
    // cases where swapping operands is not possible
    // 1. current operand is scalar -- should not swap with another scalar
    // 2. current operand is vector, but only vector is allowed at current idx
    if (isScalarOperand(operand, registerBased) ||
        hivmOp->isVectorOnlyOperand(idx)) {
      continue;
    }

    auto invalidOperandIt = invalidscalarOperands.back();
    invalidscalarOperands.pop_back();

    Value scalarOperands = op->getOperand(invalidOperandIt);
    // swap operand and invalidOperandIt
    op->setOperand(invalidOperandIt, operand);
    op->setOperand(idx, scalarOperands);
  }

  return invalidscalarOperands.empty() ? success() : failure();
}

void convertInvalidScalarOperands(Operation *op, bool registerBased) {
  assert(isa<HIVMStructuredOp>(op));
  auto hivmOp = cast<HIVMStructuredOp>(op);
  SmallVector<size_t> scalarOperands;
  getInvalidScalarOperands(&hivmOp, scalarOperands, registerBased);

  if (scalarOperands.empty()) {
    return;
  }
  if (succeeded(tryConvertInvalidScalarOperandByCommutative(
          &hivmOp, scalarOperands, registerBased))) {
    return;
  }
  convertInvalidScalarOperandByBrc(op, scalarOperands);
}

LogicalResult
elementwiseMatchAndRewriteHelper(Operation *op, PatternRewriter &rewriter,
                                 const HFusionToHIVMLoweringConfig &config) {
  OpBuilder b(op);
  ElemwiseOpConvertor builder(b, op, config);
  Operation *hivmOp = nullptr;

  if (isa<linalg::ElemwiseUnaryOp>(op)) {
    linalg::UnaryFn kind = cast<linalg::ElemwiseUnaryOp>(op).getFun();
    hivmOp = convertUnaryLinalgOp(builder, kind);
  } else if (isa<linalg::ElemwiseBinaryOp>(op)) {
    linalg::BinaryFn kind = cast<linalg::ElemwiseBinaryOp>(op).getFun();
    hivmOp = convertBinaryLinalgOp(builder, kind);
  } else if (isa<hfusion::ElemwiseUnaryOp>(op)) {
    hfusion::UnaryFn kind = cast<hfusion::ElemwiseUnaryOp>(op).getFun();
    hivmOp = convertUnaryHFusionOp(builder, kind);
  } else if (isa<hfusion::ElemwiseBinaryOp>(op)) {
    hfusion::BinaryFn kind = cast<hfusion::ElemwiseBinaryOp>(op).getFun();
    hivmOp = convertBinaryHFusionOp(builder, kind);
  } else if (isa<hfusion::CastOp>(op)) {
    hivmOp = convertCastHFusionOp(builder);
  } else if (isa<hfusion::CompareOp>(op)) {
    hivmOp = convertCompareHFusionOp(builder);
  } else if (isa<hfusion::SelectOp>(op)) {
    hfusion::TernaryFn kind = hfusion::TernaryFn::select;
    hivmOp = convertTernaryHFusionOp(builder, kind);
  } else {
    llvm::report_fatal_error("undhandled conversion");
  }
  convertInvalidScalarOperands(hivmOp, config.isRegBased);
  rewriter.replaceOp(op, hivmOp->getResults());
  return success();
}

template <typename SrcOp>
class HFusionElemwiseOpConverter : public HFusionToHIVMPattern<SrcOp> {
public:
  using HFusionToHIVMPattern<SrcOp>::HFusionToHIVMPattern;

  LogicalResult matchAndRewrite(SrcOp op,
                                PatternRewriter &rewriter) const final {
    return elementwiseMatchAndRewriteHelper(op, rewriter, this->config);
  }
};

class ExtractScalarForBinaryShiftOp
    : public OpRewritePattern<hfusion::ElemwiseBinaryOp> {
public:
  using OpRewritePattern<hfusion::ElemwiseBinaryOp>::OpRewritePattern;
  explicit ExtractScalarForBinaryShiftOp(MLIRContext *context,
                                         PatternBenefit benefit = 100)
      : OpRewritePattern<hfusion::ElemwiseBinaryOp>(context, benefit) {}

  LogicalResult matchAndRewrite(hfusion::ElemwiseBinaryOp binOp,
                                PatternRewriter &rewriter) const final {
    hfusion::BinaryFn kind = binOp.getFun();
    DenseSet<hfusion::BinaryFn> supported = {hfusion::BinaryFn::shli,
                                             hfusion::BinaryFn::shrsi,
                                             hfusion::BinaryFn::shrui};
    if (!supported.contains(kind)) {
      return failure();
    }
    Value rhs = binOp.getInputs()[1];
    if (rhs.getType().isIntOrIndexOrFloat()) {
      return failure();
    }
    if (!utils::isScalarLike(rhs)) {
      return failure();
    }
    std::optional<Value> scalarMaybe =
        utils::extractScalarValue(rewriter, binOp->getLoc(), rhs);
    if (!scalarMaybe.has_value()) {
      return failure();
    }
    Value scalar = scalarMaybe.value();
    auto *rhsOperand = binOp.getDpsInputOperand(1);
    rewriter.modifyOpInPlace(binOp, [&]() { rhsOperand->assign(scalar); });
    return success();
  }
};

struct LinalgFillOpToHIVMBrcOp : public OpRewritePattern<linalg::FillOp> {
  using OpRewritePattern<linalg::FillOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::FillOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "linalg::FillOp should have pure buffer or tensor Semantics!");
    }
    auto inputs = op.getInputs();
    assert(inputs.size() == 1);
    auto inits = op.getDpsInits();
    assert(inits.size() == 1);
    auto resultTypeRange =
        op.hasPureBufferSemantics() ? TypeRange() : TypeRange(op->getResults());
    auto hivmVBrcOp = rewriter.create<hivm::VBrcOp>(
        op.getLoc(), resultTypeRange, inputs[0], inits[0],
        rewriter.getDenseI64ArrayAttr(ArrayRef<int64_t>{}));
    rewriter.replaceOp(op, hivmVBrcOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// LinalgBrcOpToHIVMBrcOp
//===----------------------------------------------------------------------===//
/// Convert linalg.broadcast to hivm.hir.vbrc, expand_shape is required.
/// e.g.
///   linalg.broadcast
///     ins(%input:memref<8x32xf32>)
///     outs(%init:memref<8x16x32xf32>)
///     dimensions = [1]
/// converts to
///   %tmp = memref.expand_shape %input [[0, 1], [2]]
///          : memref<8x32xf32> into memref<8x1x32xf32>
///   hivm.hir.vbrc
///     ins(%tmp:memref<8x1x32xf32>)
///     outs(%init:memref<8x16x32xf32>)
///     broadcast_dims = [1]
/// note that input's rank of linalg.broadcast is always less than init's rank,
/// while src'rank of hivm.hir.vbrc is the same as dst's rank.
struct LinalgBrcOpToHIVMBrcOp : public OpRewritePattern<linalg::BroadcastOp> {
  using OpRewritePattern<linalg::BroadcastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::BroadcastOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "linalg::BroadcastOp should have pure buffer or tensor Semantics!");
    }

    Value expandShapeOp = hfusion_conversion_utils::createExpandShapeOp(
        op, rewriter, op.getInput(), op.getInit().getType());
    auto resultTypeRange =
        op.hasPureBufferSemantics() ? TypeRange() : TypeRange(op.getResult());
    auto brcDimsAttr = op.getDimensionsAttr();
    auto hivmVBrcOp = rewriter.create<hivm::VBrcOp>(
        op.getLoc(), resultTypeRange, expandShapeOp, op.getInit(), brcDimsAttr);

    rewriter.replaceOp(op, hivmVBrcOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// LinalgToHIVMCopyOp
//===----------------------------------------------------------------------===//

struct LinalgToHIVMCopyOp : public OpRewritePattern<linalg::CopyOp> {
  using OpRewritePattern<linalg::CopyOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::CopyOp op,
                                PatternRewriter &rewriter) const override {
    // convert linalg::CopyOp to hivm::CopyOp
    auto src = cast<::mlir::Value>(*op.getInputs().begin());
    auto dst = cast<::mlir::Value>(*op.getOutputs().begin());
    auto res = op.getResultTensors();
    rewriter.replaceOpWithNewOp<hivm::CopyOp>(op, TypeRange(res), src, dst);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// LinalgToHIVMTransposeOp
//===----------------------------------------------------------------------===//

struct LinalgToHIVMTransposeOp : public OpRewritePattern<linalg::TransposeOp> {
  using OpRewritePattern<linalg::TransposeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::TransposeOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "linalg::TansposeOp should have pure buffer or tensor Semantics!");
    }
    Value outputValue =
        op.hasPureBufferSemantics() ? op.getInit() : op.getResult().getBase();

    Operation *withoutAlignMarkOp = nullptr;
    for (auto *user : outputValue.getUsers()) {
      if (auto markOp = dyn_cast<annotation::MarkOp>(user)) {
        if (markOp->getAttrDictionary().contains("transpose_without_align")) {
          withoutAlignMarkOp = user;
          break;
        }
      }
    }

    bool disableAlign = false;
    if (withoutAlignMarkOp) {
      rewriter.eraseOp(withoutAlignMarkOp);
      disableAlign = true;
    }

    auto resultTypeRange =
        op.hasPureBufferSemantics() ? TypeRange() : TypeRange(op.getResult());
    rewriter.replaceOpWithNewOp<hivm::VTransposeOp>(
        op, resultTypeRange, op.getInput(), op.getInit(),
        op.getPermutationAttr(), disableAlign);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMArangeOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMArangeOp : public OpRewritePattern<hfusion::ArangeOp> {
  using OpRewritePattern<hfusion::ArangeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ArangeOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "hfusion::ArangeOp should have pure buffer or tensor Semantics!");
    }
    auto resultTypeRange = op.hasPureBufferSemantics()
                               ? TypeRange()
                               : TypeRange(op->getResultTypes());
    rewriter.replaceOpWithNewOp<hivm::VArangeOp>(
        op, resultTypeRange, op.getInit(), op.getOffset(), op.getStrides());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMGatherOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMGatherOp : public HFusionToHIVMPattern<hfusion::GatherOp> {
  using HFusionToHIVMPattern::HFusionToHIVMPattern;

  LogicalResult matchAndRewrite(hfusion::GatherOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "hfusion::GatherOp should have pure buffer or tensor Semantics!");
    }

    int64_t axis = op.getAxis();
    if (!config.isRegBased && axis != op.getSrc().getType().getRank() - 1)
      return op.emitOpError(
          "can only lower hfusion.gather to hivm gather if axis is last dim");

    auto resultTypes = op.hasPureBufferSemantics()
                           ? TypeRange{}
                           : TypeRange(op->getResultTypes());
    auto gather = rewriter.create<hivm::VGatherOp>(
        op.getLoc(), resultTypes, op.getSrc(), op.getIndex(), op.getInit());
    if (config.isRegBased) {
      gather.setGatherAxis(axis);
      gather->setAttr(VFModeAttr::name,
                      VFModeAttr::get(op.getContext(), VFMode::SIMT));
    }
    rewriter.replaceOp(op, gather);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMGatherMaskOp
//===----------------------------------------------------------------------===//
struct HFusionToHIVMGatherMaskOp
    : public OpRewritePattern<hfusion::GatherMaskOp> {
  using OpRewritePattern<hfusion::GatherMaskOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::GatherMaskOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "hfusion::GatherMaskOp should have pure buffer or tensor Semantics!");
    }

    auto resultTypeRange = op.hasPureBufferSemantics()
                               ? TypeRange()
                               : TypeRange(op->getResultTypes());
    mlir::ValueRange dstOperands = op.getInit();
    rewriter.replaceOpWithNewOp<hivm::VGatherMaskOp>(
        op, resultTypeRange, op.getSrc(), op.getMask(), dstOperands);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionLoadOpToHIVMLoadOp
//===----------------------------------------------------------------------===//

struct HFusionLoadOpToHIVMLoadOp : public OpRewritePattern<hfusion::LoadOp> {
  using OpRewritePattern<hfusion::LoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::LoadOp op,
                                PatternRewriter &rewriter) const override {
    // convert hfusion::LoadOp to hivm::LoadOp
    auto src = cast<::mlir::Value>(*op.getInputs().begin());
    auto dst = cast<::mlir::Value>(*op.getOutputs().begin());
    auto res = op.getResultTensors();
    rewriter.replaceOpWithNewOp<hivm::LoadOp>(op, TypeRange(res), src, dst);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionStoreOpToHIVMStoreOp
//===----------------------------------------------------------------------===//

hivm::AtomicKind mapAtomicKindHFusionToHiVM(hfusion::AtomicKind hsAtKind,
                                            bool registerBased) {
  if (registerBased) {
    if (hsAtKind == hfusion::AtomicKind::UMAX)
      return hivm::AtomicKind::MAX;
    if (hsAtKind == hfusion::AtomicKind::UMIN)
      return hivm::AtomicKind::MIN;
  } else if (hsAtKind == hfusion::AtomicKind::CAS ||
             hsAtKind == hfusion::AtomicKind::XCHG) {
    llvm::report_fatal_error("Unsupported atomic kind");
  }

  switch (hsAtKind) {
  case (hfusion::AtomicKind::NONE):
    return hivm::AtomicKind::NONE;
  case (hfusion::AtomicKind::ADD):
    return hivm::AtomicKind::ADD;
  case (hfusion::AtomicKind::MAX):
    return hivm::AtomicKind::MAX;
  case (hfusion::AtomicKind::MIN):
    return hivm::AtomicKind::MIN;
  case (hfusion::AtomicKind::AND):
    return hivm::AtomicKind::AND;
  case (hfusion::AtomicKind::OR):
    return hivm::AtomicKind::OR;
  case (hfusion::AtomicKind::XOR):
    return hivm::AtomicKind::XOR;
  case (hfusion::AtomicKind::UMAX):
    return hivm::AtomicKind::UMAX;
  case (hfusion::AtomicKind::UMIN):
    return hivm::AtomicKind::UMIN;
  case (hfusion::AtomicKind::CAS):
    return hivm::AtomicKind::CAS;
  case (hfusion::AtomicKind::XCHG):
    return hivm::AtomicKind::XCHG;
  }
  llvm::report_fatal_error("Unsupported atomic kind");
}

struct HFusionStoreOpToHIVMStoreOp
    : public HFusionToHIVMPattern<hfusion::StoreOp> {
  using HFusionToHIVMPattern::HFusionToHIVMPattern;

  LogicalResult matchAndRewrite(hfusion::StoreOp op,
                                PatternRewriter &rewriter) const override {
    // convert hfusion::StoreOp to hivm::StoreOp
    auto src = cast<::mlir::Value>(*op.getInputs().begin());
    auto dst = cast<::mlir::Value>(*op.getOutputs().begin());
    auto res = op.getResultTensors();

    auto newStoreOp =
        rewriter.create<hivm::StoreOp>(op.getLoc(), TypeRange(res), src, dst);

    // Add atomic attr to hivm.store
    // hfusion.store has default atomic attr
    // then hivm.store should has one too.
    auto hsAtomicKind = op.getAtomicKind();
    hivm::AtomicKind hvAtomicKind =
        mapAtomicKindHFusionToHiVM(hsAtomicKind, config.isRegBased);
    newStoreOp.setAtomicKind(hvAtomicKind);
    if (auto alreadySync = op->getAttr("already_sync"))
      newStoreOp->setAttr("already_sync", alreadySync);

    rewriter.replaceOp(op, newStoreOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMBitcastOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMBitcastOp : public OpRewritePattern<hfusion::BitcastOp> {
  using OpRewritePattern<hfusion::BitcastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::BitcastOp op,
                                PatternRewriter &rewriter) const override {
    Value src = op.getInputs().front();
    Type dstType = op.getOutputs().front().getType();

    if (!op.hasPureTensorSemantics()) {
      return op->emitOpError(
          "hfusion.bitcast must be in Pure Tensor Semantics\n");
    }

    // TODO:  This check should be moved to verifier,
    // and/or change the design of hfusion.bitcast to non-destination style.
    if (!mlir::hfusion::reshape_utils::isContainerAllocator(
            op.getOutputs().front().getDefiningOp())) {
      LDBG("precision loss warning: hfusion.bitcast outs() must be a container "
           "allocator (empty tensor)");
    }

    hivm::BitcastOp hivmOp =
        rewriter.create<hivm::BitcastOp>(op->getLoc(), dstType, src);

    rewriter.replaceOp(op, hivmOp);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionPrintOpToHIVMDebugOp
//===----------------------------------------------------------------------===//

struct HFusionPrintOpToHIVMDebugOp : public OpRewritePattern<hfusion::PrintOp> {
  using OpRewritePattern<hfusion::PrintOp>::OpRewritePattern;

  static constexpr llvm::StringLiteral HIVMDebugTypePrint = "print";

  LogicalResult matchAndRewrite(hfusion::PrintOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.setInsertionPoint(op);
    Value opArg = op.getArg();

    // Keep the signedness of the printed value so that unsigned integers can
    // reach the unsigned print library entries (uint8_t/uint16_t/uint32_t).
    // The attribute must be read before the op is replaced: replaceOpWithNewOp
    // destroys `op`.
    auto isSignedAttr = op->getAttrOfType<DenseI32ArrayAttr>("is_signed");
    auto debugOp = rewriter.replaceOpWithNewOp<hivm::DebugOp>(
        op, HIVMDebugTypePrint, op.getPrefix(), op.getHex(), opArg);
    if (isSignedAttr)
      debugOp->setAttr("is_signed", isSignedAttr);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionAssertOpToHIVMDebugOp
//===----------------------------------------------------------------------===//

struct HFusionAssertOpToHIVMDebugOp
    : public OpRewritePattern<hfusion::AssertOp> {
  using OpRewritePattern<hfusion::AssertOp>::OpRewritePattern;

  static constexpr llvm::StringLiteral HIVMDebugTypeAssert = "assert";

  LogicalResult matchAndRewrite(hfusion::AssertOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.setInsertionPoint(op);

    (void)(rewriter.replaceOpWithNewOp<hivm::DebugOp>(
        op, HIVMDebugTypeAssert, op.getMsg(), false /* hex */, op.getCond()));

    return success();
  }
};

struct HFusionToHIVMBarrierOp : public OpRewritePattern<hfusion::BarrierOp> {
  using OpRewritePattern<hfusion::BarrierOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::BarrierOp op,
                                PatternRewriter &rewriter) const override {
    auto ctx = op.getContext();
    auto pipeAll = hivm::PipeAttr::get(ctx, hivm::PIPE::PIPE_ALL);
    rewriter.replaceOpWithNewOp<hivm::PipeBarrierOp>(op, pipeAll);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMMulExtOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMMulExtOp : public HFusionToHIVMPattern<hfusion::MulExtOp> {
  using HFusionToHIVMPattern::HFusionToHIVMPattern;

  LogicalResult matchAndRewrite(hfusion::MulExtOp op,
                                PatternRewriter &rewriter) const override {
    // convert hfusion::MulExtOp to hivm::VMulExtOp
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto hivmMulExtOp = rewriter.create<hivm::VMulExtOp>(
        op->getLoc(), op->getResultTypes(), ValueRange({lhs, rhs}),
        ValueRange{dsts});
    convertInvalidScalarOperands(hivmMulExtOp, config.isRegBased);
    rewriter.replaceOp(op, hivmMulExtOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMMulExtUiOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMMulExtUiOp
    : public HFusionToHIVMPattern<hfusion::MulExtUiOp> {
  using HFusionToHIVMPattern::HFusionToHIVMPattern;

  LogicalResult matchAndRewrite(hfusion::MulExtUiOp op,
                                PatternRewriter &rewriter) const override {
    // convert hfusion::MulExtUiOp to hivm::VMulExtUiOp
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto hivmMulExtUiOp = rewriter.create<hivm::VMulExtUiOp>(
        op->getLoc(), op->getResultTypes(), ValueRange({lhs, rhs}),
        ValueRange{dsts});
    convertInvalidScalarOperands(hivmMulExtUiOp, config.isRegBased);
    rewriter.replaceOp(op, hivmMulExtUiOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HfusionToHIVMInterleaveOp
//===----------------------------------------------------------------------===//
struct HfusionToHIVMInterleaveOp
    : public OpRewritePattern<hfusion::InterleaveOp> {
  using OpRewritePattern<hfusion::InterleaveOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::InterleaveOp op,
                                PatternRewriter &rewriter) const override {
    // convert hfusion::InterleaveOp to hivm::VInterleaveOp
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto hivmInterleaveOp = rewriter.create<hivm::VInterleaveOp>(
        op->getLoc(), op->getResultTypes(), ValueRange(op.getInput()), dsts[0],
        hfusion::InterleaveOp::getInterLeaveChannelNums());
    rewriter.replaceOp(op, hivmInterleaveOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMDeinterleaveOp
//===----------------------------------------------------------------------===//
class HFusionToHIVMDeinterleaveOp
    : public OpRewritePattern<hfusion::DeinterleaveOp> {
  using OpRewritePattern<hfusion::DeinterleaveOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::DeinterleaveOp op,
                                PatternRewriter &rewriter) const override {
    // convert hfusion::DeinterleaveOp to hivm::VDeinterleaveOp
    Value input = op.getInput();
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    hivm::DeinterleaveMode hivmDeinterleaveMode =
        hivm::symbolizeDeinterleaveMode(op.getDeInterLeaveChannelIdx()).value();

    // TODO: hfusion::DeinterleaveOp support channel num other than 2
    auto hivmDeinterleaveOp = rewriter.create<hivm::VDeinterleaveOp>(
        op->getLoc(), op->getResultTypes(), input, ValueRange{dsts},
        hfusion::DeinterleaveOp::getDeInterLeaveChannelNum(),
        hivmDeinterleaveMode);
    rewriter.replaceOp(op, hivmDeinterleaveOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMFlipOp
//===----------------------------------------------------------------------===//
struct HFusionToHIVMFlipOp : public OpRewritePattern<hfusion::FlipOp> {
  using OpRewritePattern<hfusion::FlipOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::FlipOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto hivmFlipOp = rewriter.create<hivm::VFlipOp>(
        op->getLoc(), op->getResultTypes(), op.getInput(), dsts[0],
        op.getFlipAxis());
    rewriter.replaceOp(op, hivmFlipOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMCumOp
//===----------------------------------------------------------------------===//

static bool mayUseSimtCumsumTemplate(hfusion::CumsumOp op) {
  auto srcType = cast<ShapedType>(op.getInput().getType());
  auto cumDims = op.getCumDims();
  if (cumDims.size() != 1)
    return false;
  for (auto [dim, size] : llvm::enumerate(srcType.getShape())) {
    if (static_cast<int64_t>(dim) != cumDims[0] && size != 1)
      return false;
  }
  return true;
}

template <typename HFUSIONOP, typename HIVMOP>
struct HFusionToHIVMCumOp : public HFusionToHIVMPattern<HFUSIONOP> {
  using HFusionToHIVMPattern<HFUSIONOP>::HFusionToHIVMPattern;

  LogicalResult matchAndRewrite(HFUSIONOP op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();

    auto newOp = rewriter.create<HIVMOP>(op.getLoc(), op->getResultTypes(),
                                         op.getInput(), dsts[0],
                                         op.getCumDims(), op.getReverse());
    if (this->config.isRegBased) {
      if constexpr (std::is_same_v<HFUSIONOP, hfusion::CumsumOp>) {
        if (mayUseSimtCumsumTemplate(op))
          newOp->setAttr(VFModeAttr::name,
                         VFModeAttr::get(op->getContext(), VFMode::SIMT));
      }
      // cummax/cummin carry a NaN-propagation flag (max/minimum vs max/minnum).
      // Forward it; cumsum/cumprod have no such attribute.
      if constexpr (std::is_same_v<HFUSIONOP, hfusion::CummaxOp> ||
                    std::is_same_v<HFUSIONOP, hfusion::CumminOp>) {
        newOp.setPropagateNan(op.getPropagateNan());
      }
      // The cancellation tag is set on the hfusion.cumsum by the detector walk
      // in HFusionGeneralizePass; propagate it to the new VCumsumOp so the
      // lowering (getOpLibraryCallName) routes to the compensated "_comp"
      // symbol.
      if (op->hasAttr("needs_compensation"))
        newOp->setAttr("needs_compensation", rewriter.getUnitAttr());
    }
    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};

// ===----------------------------------------------------------------------===//
// HFusionToHIVM AtomicRMWOp, AtomicCasOp and AtomicXchgOp
// ===----------------------------------------------------------------------===//

struct HFusionToHIVMAtomicRMWOp
    : public HFusionToHIVMPattern<hfusion::AtomicRMWOp> {
  using HFusionToHIVMPattern::HFusionToHIVMPattern;

  LogicalResult matchAndRewrite(hfusion::AtomicRMWOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto hivmAtomicOp = rewriter.create<hivm::AtomicRMWOp>(
        op->getLoc(), op->getResultTypes(), op.getInput(), op.getDst(),
        mapAtomicKindHFusionToHiVM(op.getAtomicKind(), config.isRegBased));
    if (auto alreadySync = op->getAttr("already_sync"))
      hivmAtomicOp->setAttr("already_sync", alreadySync);
    rewriter.replaceOp(op, hivmAtomicOp);
    return success();
  }
};

struct HFusionToHIVMAtomicCasOp
    : public OpRewritePattern<hfusion::AtomicCasOp> {
  using OpRewritePattern<hfusion::AtomicCasOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::AtomicCasOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto hivmAtomicOp = rewriter.create<hivm::AtomicCasOp>(
        op->getLoc(), op->getResultTypes(), op.getInput(), op.getDst());
    rewriter.replaceOp(op, hivmAtomicOp);
    return success();
  }
};

struct HFusionToHIVMAtomicXchgOp
    : public OpRewritePattern<hfusion::AtomicXchgOp> {
  using OpRewritePattern<hfusion::AtomicXchgOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::AtomicXchgOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    auto hivmAtomicOp = rewriter.create<hivm::AtomicXchgOp>(
        op->getLoc(), op->getResultTypes(), op.getInput(), op.getDst(),
        op.getMask());
    rewriter.replaceOp(op, hivmAtomicOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMConv1DOp
//===----------------------------------------------------------------------===//
struct HFusionToHIVMConv1DOp : public OpRewritePattern<hfusion::Conv1DOp> {
  using OpRewritePattern<hfusion::Conv1DOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::Conv1DOp op,
                                PatternRewriter &rewriter) const override {
    mlir::IntegerType int1Type = rewriter.getIntegerType(1);
    auto resType = op->getResults().front().getType();
    auto init = op.getInit();
    auto input = op.getInput();
    auto weight = op.getWeight();
    auto bias = op.getBias();
    auto group = op.getGroups();
    auto stride = op.getStride();
    auto padding = op.getPadding();
    auto dilation = op.getDilation();
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
    Value initCondition =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), 1, int1Type);
#else
    Value initCondition =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), int1Type, 1);
#endif
    rewriter.replaceOpWithNewOp<hivm::Conv1DL1Op>(
        op, resType, input, weight, bias, init, initCondition, ValueRange{},
        stride, padding, dilation, group);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMConv2DOp
//===----------------------------------------------------------------------===//
struct HFusionToHIVMConv2DOp : public OpRewritePattern<hfusion::Conv2DOp> {
  using OpRewritePattern<hfusion::Conv2DOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::Conv2DOp op,
                                PatternRewriter &rewriter) const override {
    mlir::IntegerType int1Type = rewriter.getIntegerType(1);
    auto resType = op->getResults().front().getType();
    auto init = op.getInit();
    auto input = op.getInput();
    auto weight = op.getWeight();
    auto bias = op.getBias();
    auto group = op.getGroups();
    auto stride = op.getStrideAttr();
    auto padding = op.getPaddingAttr();
    auto dilation = op.getDilationAttr();
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
    Value initCondition =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), 1, int1Type);
#else
    Value initCondition =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), int1Type, 1);
#endif
    rewriter.replaceOpWithNewOp<hivm::Conv2DL1Op>(
        op, resType, input, weight, bias, init, initCondition, ValueRange{},
        stride, padding, dilation, group);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMConv3DOp
//===----------------------------------------------------------------------===//
struct HFusionToHIVMConv3DOp : public OpRewritePattern<hfusion::Conv3DOp> {
  using OpRewritePattern<hfusion::Conv3DOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hfusion::Conv3DOp op,
                                PatternRewriter &rewriter) const override {
    mlir::IntegerType int1Type = rewriter.getIntegerType(1);
    auto resType = op->getResults().front().getType();
    auto init = op.getInit();
    auto input = op.getInput();
    auto weight = op.getWeight();
    auto bias = op.getBias();
    auto group = op.getGroups();
    auto stride = op.getStrideAttr();
    auto padding = op.getPaddingAttr();
    auto dilation = op.getDilationAttr();
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
    Value initCondition =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), 1, int1Type);
#else
    Value initCondition =
        rewriter.create<arith::ConstantIntOp>(op->getLoc(), int1Type, 1);
#endif
    rewriter.replaceOpWithNewOp<hivm::Conv3DL1Op>(
        op, resType, input, weight, bias, init, initCondition, ValueRange{},
        stride, padding, dilation, group);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMSortOp
//===----------------------------------------------------------------------===//
struct HFusionToHIVMSortOp : public OpRewritePattern<hfusion::SortOp> {
  using OpRewritePattern<hfusion::SortOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::SortOp op,
                                PatternRewriter &rewriter) const override {
    SmallVector<Value> dsts;
    if (failed(
            tensor::getOrCreateDestinations(rewriter, op.getLoc(), op, dsts)))
      return failure();
    rewriter.replaceOpWithNewOp<hivm::VSortOp>(
        op, op->getResultTypes(), op.getSrc(), ValueRange{dsts},
        op.getDescending(), op.getSortAxis());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMGatherLoadOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMGatherLoadOp
    : public OpRewritePattern<hfusion::GatherLoadOp> {
  using OpRewritePattern<hfusion::GatherLoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::GatherLoadOp op,
                                PatternRewriter &rewriter) const override {
    auto newOp = rewriter.create<hivm::GatherLoadOp>(
        op->getLoc(), op->getResultTypes(), op->getOperands());

    if (auto evict = op.getEvictAttr()) {
      auto attrVal = static_cast<hivm::EvictionPolicy>(evict.getPolicy());
      newOp->setAttr("evict",
                     hivm::EvictionPolicyAttr::get(op->getContext(), attrVal));
    }
    if (auto cache = op.getCacheAttr()) {
      auto attrVal = static_cast<hivm::CacheModifier>(cache.getPolicy());
      newOp->setAttr("cache",
                     hivm::CacheModifierAttr::get(op->getContext(), attrVal));
    }
    if (auto isVolatile = op.getIsVolatileAttr())
      newOp->setAttr("isVolatile", isVolatile);

    rewriter.replaceOp(op, newOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMScatterStoreOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMScatterStoreOp
    : public OpRewritePattern<hfusion::ScatterStoreOp> {
  using OpRewritePattern<hfusion::ScatterStoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ScatterStoreOp op,
                                PatternRewriter &rewriter) const override {
    auto newOp = rewriter.create<hivm::ScatterStoreOp>(
        op->getLoc(), op->getResultTypes(), op->getOperands());

    if (auto evict = op.getEvictAttr()) {
      auto attrVal = static_cast<hivm::EvictionPolicy>(evict.getPolicy());
      newOp->setAttr("evict",
                     hivm::EvictionPolicyAttr::get(op->getContext(), attrVal));
    }
    if (auto cache = op.getCacheAttr()) {
      auto attrVal = static_cast<hivm::CacheModifier>(cache.getPolicy());
      newOp->setAttr("cache",
                     hivm::CacheModifierAttr::get(op->getContext(), attrVal));
    }

    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct HFusionAttrsLowering : public OpRewritePattern<annotation::MarkOp> {
  using OpRewritePattern<annotation::MarkOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(annotation::MarkOp op,
                                PatternRewriter &rewriter) const override {
    auto hfusionMultiBufferAttr = hfusion::MultiBufferAttr::name;
    auto hfusionStrideAlignDimsAttr = hfusion::StrideAlignDimsAttr::name;
    auto hfusionStrideAlignValueInByteAttr =
        hfusion::StrideAlignValueInByteAttr::name;

    bool attrMatchStatus = false;

    for (auto iter : op->getAttrDictionary()) {
      if (iter.getName() == hfusionMultiBufferAttr) {
        auto attrVal = op->getAttr(hfusionMultiBufferAttr);
        op->removeAttr(hfusionMultiBufferAttr);
        auto hivmMultiBufferAttr = hivm::MultiBufferAttr::name;
        op->setAttr(hivmMultiBufferAttr, attrVal);
        attrMatchStatus = true;
      } else if (iter.getName() == hfusionStrideAlignDimsAttr) {
        auto attrVal = op->getAttr(hfusionStrideAlignDimsAttr);
        op->removeAttr(hfusionStrideAlignDimsAttr);
        auto hivmStrideAlignDimsAttr = hivm::StrideAlignDimsAttr::name;
        op->setAttr(hivmStrideAlignDimsAttr, attrVal);
        attrMatchStatus = true;
      } else if (iter.getName() == hfusionStrideAlignValueInByteAttr) {
        auto attrVal = op->getAttr(hfusionStrideAlignValueInByteAttr);
        op->removeAttr(hfusionStrideAlignValueInByteAttr);
        auto hivmStrideAlignValueInByteAttr =
            hivm::StrideAlignValueInByteAttr::name;
        op->setAttr(hivmStrideAlignValueInByteAttr, attrVal);
        attrMatchStatus = true;
      }
    }
    if (!attrMatchStatus) {
      return failure();
    }
    return success();
  }
};

struct HFusionBindSubBlockAttrLowing : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const override {
    if (!forOp->hasAttrOfType<UnitAttr>(hfusion::BindSubBlockAttr::name))
      return failure();

    // The func requires two vectors in order for us to spread
    // the loop across two vec sub-blocks.
    // It make no sense to perform the spread if vec < 2.
    // In this case, raise a warning and fallback.
    auto parentFunc = forOp->getParentOfType<func::FuncOp>();
    auto coreRatio =
        parentFunc ? hivm::getCoreRatioAttr(parentFunc) : TCoreRatioAttr();
    if (coreRatio && coreRatio.getVector() < 2) {
      forOp->emitWarning(
          "[hfusion-bind-sub-block]: hivm.core_ratio<" +
          std::to_string(coreRatio.getCube()) + ", " +
          std::to_string(coreRatio.getVector()) +
          "> gives fewer than two vector sub-blocks per block; sub-block "
          "binding needs two, dropping the bind_sub_block hint");
      rewriter.modifyOpInPlace(
          forOp, [&]() { forOp->removeAttr(hfusion::BindSubBlockAttr::name); });
      return success();
    }

    rewriter.modifyOpInPlace(
        forOp, [&]() { forOp->removeAttr(hfusion::BindSubBlockAttr::name); });
    setSubBlockMapping(rewriter, forOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMEmbeddingGatherOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMEmbeddingGatherOp
    : public OpRewritePattern<hfusion::EmbeddingGatherOp> {
  using OpRewritePattern<hfusion::EmbeddingGatherOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::EmbeddingGatherOp op,
                                PatternRewriter &rewriter) const override {

    auto loc = op.getLoc();
    auto src = op.getSrc();
    auto idx = op.getIndex();
    auto dst = op.getDst();
    auto bound = op.getBound();
    auto offsets = op.getOffsets();
    auto numels = op.getNumels();
    auto ret = op.getResult();
    auto retTy = ret.getType();

    auto gatherOp = rewriter.create<hivm::EmbeddingGatherOp>(
        loc, retTy, src, idx, dst, bound, offsets, numels);

    gatherOp->setAttr(VFModeAttr::name,
                      VFModeAttr::get(op->getContext(), VFMode::SIMT));

    rewriter.replaceOp(op, gatherOp);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMIndirectLoadOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMIndirectLoadOp
    : public OpRewritePattern<hfusion::IndirectLoadOp> {
  using OpRewritePattern<hfusion::IndirectLoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::IndirectLoadOp op,
                                PatternRewriter &rewriter) const override {

    auto loc = op.getLoc();
    auto ret = op.getResult();
    auto retTy = ret.getType();
    auto src = op.getSrc();
    auto offset = op.getOffsets();
    auto dst = op.getDst();
    auto mask = op.getMask();
    auto other = op.getOther();

    auto indirectLoadOp = rewriter.create<hivm::IndirectLoadOp>(
        loc, retTy, src, offset, dst, mask, other);
    indirectLoadOp->setAttr("isVolatile",
                            rewriter.getBoolAttr(op.getIsVolatile()));

    indirectLoadOp->setAttr(VFModeAttr::name,
                            VFModeAttr::get(op->getContext(), VFMode::SIMT));

    rewriter.replaceOp(op, indirectLoadOp);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMStrideLoadOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMStrideLoadOp
    : public OpRewritePattern<hfusion::StrideLoadOp> {
  using OpRewritePattern<hfusion::StrideLoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::StrideLoadOp op,
                                PatternRewriter &rewriter) const override {
    auto strideLoadOp = rewriter.create<hivm::StrideLoadOp>(
        op.getLoc(), op.getResult().getType(), op.getSrc(), op.getDst(),
        op.getOffset(), op.getOther(), op.getStride(), op.getNumel());

    strideLoadOp->setAttr(VFModeAttr::name,
                          VFModeAttr::get(op->getContext(), VFMode::SIMT));

    rewriter.replaceOp(op, strideLoadOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMStrideStoreOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMStrideStoreOp
    : public OpRewritePattern<hfusion::StrideStoreOp> {
  using OpRewritePattern<hfusion::StrideStoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::StrideStoreOp op,
                                PatternRewriter &rewriter) const override {
    auto strideStoreOp = rewriter.create<hivm::StrideStoreOp>(
        op.getLoc(), op.getDst(), op.getSrc(), op.getOffset(), op.getStride(),
        op.getNumel());

    strideStoreOp->setAttr(VFModeAttr::name,
                           VFModeAttr::get(op->getContext(), VFMode::SIMT));

    rewriter.replaceOp(op, strideStoreOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMIndirectStoreOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMIndirectStoreOp
    : public OpRewritePattern<hfusion::IndirectStoreOp> {
  using OpRewritePattern<hfusion::IndirectStoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::IndirectStoreOp op,
                                PatternRewriter &rewriter) const override {

    auto loc = op.getLoc();
    auto src = op.getSrc();
    auto offset = op.getOffsets();
    auto dst = op.getDst();
    auto mask = op.getMask();

    auto indirectStoreOp =
        rewriter.create<hivm::IndirectStoreOp>(loc, dst, offset, src, mask);

    indirectStoreOp->setAttr(VFModeAttr::name,
                             VFModeAttr::get(op->getContext(), VFMode::SIMT));

    rewriter.replaceOp(op, indirectStoreOp);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMGatherTOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMGatherTOp : public OpRewritePattern<hfusion::GatherTOp> {
  using OpRewritePattern<hfusion::GatherTOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::GatherTOp op,
                                PatternRewriter &rewriter) const override {

    auto loc = op.getLoc();
    auto ret = op.getResult();
    auto retTy = ret.getType();
    auto src = op.getSrc();
    auto index = op.getIndex();
    auto dst = op.getDst();
    auto bound = op.getBound();
    auto dim = op.getDim();
    auto src_stride = op.getSrcStride();
    auto index_shape = op.getIndexShape();
    auto offsets = op.getOffsets();

    auto gatherTOp =
        rewriter.create<hivm::GatherTOp>(loc, retTy, src, index, dst, bound,
                                         dim, src_stride, index_shape, offsets);

    gatherTOp->setAttr(VFModeAttr::name,
                       VFModeAttr::get(op->getContext(), VFMode::SIMT));

    rewriter.replaceOp(op, gatherTOp);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMIndexPutOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMIndexPutOp : public OpRewritePattern<hfusion::IndexPutOp> {
  using OpRewritePattern<hfusion::IndexPutOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::IndexPutOp op,
                                PatternRewriter &rewriter) const override {

    auto loc = op.getLoc();
    auto dst = op.getDst();
    auto index = op.getIndex();
    auto value = op.getValue();
    auto scatter_dim = op.getScatterDim();
    auto bound = op.getBound();
    auto end_offset = op.getEndOffset();
    auto start_offset = op.getStartOffset();
    auto dst_stride = op.getDstStride();

    auto indexPutOp = rewriter.create<hivm::IndexPutOp>(
        loc, dst, index, value, scatter_dim, bound, end_offset, start_offset,
        dst_stride);

    indexPutOp->setAttr(VFModeAttr::name,
                        VFModeAttr::get(op->getContext(), VFMode::SIMT));

    rewriter.replaceOp(op, indexPutOp);

    return success();
  }
};

//===----------------------------------------------------------------------===//
// HFusionToHIVMScatterTOp
//===----------------------------------------------------------------------===//

struct HFusionToHIVMScatterTOp : public OpRewritePattern<hfusion::ScatterTOp> {
  using OpRewritePattern<hfusion::ScatterTOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::ScatterTOp op,
                                PatternRewriter &rewriter) const override {

    auto loc = op.getLoc();
    auto dst = op.getDst();
    auto value = op.getValue();
    auto index_tile = op.getIndexTile();
    auto index_boundary = op.getIndexBoundary();
    auto dim = op.getDim();
    auto dst_stride = op.getDstStride();
    auto index_shape = op.getIndexShape();
    auto offsets = op.getOffsets();

    auto scatterTOp = rewriter.create<hivm::ScatterTOp>(
        loc, dst, value, index_tile, index_boundary, dim, dst_stride,
        index_shape, offsets);

    scatterTOp->setAttr(VFModeAttr::name,
                        VFModeAttr::get(op->getContext(), VFMode::SIMT));

    rewriter.replaceOp(op, scatterTOp);

    return success();
  }
};

void populateHIVMOpRewritingRule(RewritePatternSet &patterns) {
  patterns.add<HFusionAttrsLowering, HFusionBindSubBlockAttrLowing>(
      patterns.getContext());
}

void populateLowerHFusionToHIVMPatterns(
    RewritePatternSet &patterns, const HFusionToHIVMLoweringConfig &config) {
  // clang-format off
  patterns.add<
    ExtractScalarForBinaryShiftOp,
    HFusionToHIVMBitcastOp,
    LinalgBrcOpToHIVMBrcOp,
    LinalgFillOpToHIVMBrcOp,
    LinalgToHIVMCopyOp,
    HFusionLoadOpToHIVMLoadOp,
    LinalgToHIVMTransposeOp,
    HFusionToHIVMArangeOp,
    HFusionToHIVMGatherMaskOp,
    HFusionToHIVMGatherLoadOp,
    HFusionPrintOpToHIVMDebugOp,
    HFusionAssertOpToHIVMDebugOp,
    HFusionToHIVMBarrierOp,
    HfusionToHIVMInterleaveOp,
    HFusionToHIVMDeinterleaveOp,
    HFusionToHIVMFlipOp,
    HFusionToHIVMSortOp,
    HFusionToHIVMScatterStoreOp,
    HFusionToHIVMAtomicCasOp,
    HFusionToHIVMAtomicXchgOp,
    HFusionToHIVMConv1DOp,
    HFusionToHIVMConv2DOp,
    HFusionToHIVMConv3DOp
  >(patterns.getContext());
  patterns.add<
    HFusionElemwiseOpConverter<linalg::ElemwiseBinaryOp>,
    HFusionElemwiseOpConverter<linalg::ElemwiseUnaryOp>,
    HFusionElemwiseOpConverter<hfusion::ElemwiseUnaryOp>,
    HFusionElemwiseOpConverter<hfusion::ElemwiseBinaryOp>,
    HFusionElemwiseOpConverter<hfusion::CompareOp>,
    HFusionElemwiseOpConverter<hfusion::SelectOp>,
    HFusionElemwiseOpConverter<hfusion::CastOp>,
    HFusionStoreOpToHIVMStoreOp,
    HFusionToHIVMGatherOp,
    HFusionToHIVMMulExtOp,
    HFusionToHIVMMulExtUiOp,
    HFusionToHIVMCumOp<hfusion::CumsumOp, hivm::VCumsumOp>,
    HFusionToHIVMCumOp<hfusion::CumprodOp, hivm::VCumprodOp>,
    HFusionToHIVMAtomicRMWOp
  >(patterns.getContext(), config);
  // clang-format on
  if (!config.isRegBased)
    return;

  // Additional patterns available on register-based targets.
  // clang-format off
  patterns.add<
    HFusionToHIVMEmbeddingGatherOp,
    HFusionToHIVMIndirectLoadOp,
    HFusionToHIVMStrideLoadOp,
    HFusionToHIVMStrideStoreOp,
    HFusionToHIVMIndirectStoreOp,
    HFusionToHIVMGatherTOp,
    HFusionToHIVMIndexPutOp,
    HFusionToHIVMScatterTOp
  >(patterns.getContext());
  patterns.add<
    HFusionToHIVMCumOp<hfusion::CummaxOp, hivm::VCummaxOp>,
    HFusionToHIVMCumOp<hfusion::CumminOp, hivm::VCumminOp>
  >(patterns.getContext(), config);
  // clang-format on
}

struct ConvertHFusionToHIVMPass
    : public impl::ConvertHFusionToHIVMBase<ConvertHFusionToHIVMPass> {
public:
  using Base::Base;

  void runOnOperation() override {
    ConvertHFusionToHIVMOptions passOptions;
    passOptions.mmMapMode = mmMapMode;
    passOptions.isEnableUbufSaving = isEnableUbufSaving;
    passOptions.isDisableSizeAlignForCast = isDisableSizeAlignForCast;

    Operation *rootOp = getOperation();
    auto mod = dyn_cast<ModuleOp>(rootOp);
    HFusionToHIVMLoweringConfig config{passOptions,
                                       mod && hacc::utils::isRegBasedArch(mod)};

    RewritePatternSet patterns(&getContext());
    ConversionTarget target(getContext());
    target.addLegalDialect<hivm::HIVMDialect, memref::MemRefDialect,
                           bufferization::BufferizationDialect,
                           tensor::TensorDialect, arith::ArithDialect,
                           affine::AffineDialect, scf::SCFDialect,
                           func::FuncDialect>();
    target.addIllegalDialect<linalg::LinalgDialect, hfusion::HFusionDialect>();

    populateLowerHFusionToHIVMPatterns(patterns, config);
    populateReductionPatternsAndLegality(patterns, target, config);
    populateMatmulPatternsAndLegality(patterns, target, passOptions);
    if (failed(applyPartialConversion(rootOp, target, std::move(patterns)))) {
      signalPassFailure();
    }

    Operation *moduleOp = getOperation();
    auto *ctx = &getContext();
    moduleOp->walk([&](func::FuncOp funcOp) {
      if (hacc::utils::isHost(funcOp))
        // avoid convert host op to hivm op
        return;

      // rewrite op within cur funcOp
      RewritePatternSet hivmOpPatterns(ctx);
      populateHIVMOpRewritingRule(hivmOpPatterns);
      (void)applyPatternsGreedily(funcOp, std::move(hivmOpPatterns));
      if (config.passOptions.isEnableUbufSaving) {
        funcOp->setAttr(hivm::EnableSavingUbAttr::name,
                        UnitAttr::get(&getContext()));
      }
      if (config.passOptions.isDisableSizeAlignForCast) {
        funcOp->setAttr(hivm::DisableSizeAlignForCastAttr::name,
                        UnitAttr::get(&getContext()));
      }
    });

    moduleOp->walk([&](hivm::MmadL1Op op) {
      if (op.getNumResults() == 0)
        return;
      std::optional<Operation *> tileCubeMarkOp = utils::getAnnotateOpWithAttr(
          op.getResult(0), hivm::TileMixCubeNumAttr::name);
      if (tileCubeMarkOp.has_value()) {
        IntegerAttr tileCubeAttrVal =
            tileCubeMarkOp.value()->getAttrOfType<IntegerAttr>(
                hivm::TileMixCubeNumAttr::name);
        op->setAttr(hivm::TileMixCubeNumAttr::name, tileCubeAttrVal);
      }
    });

    moduleOp->walk([&](annotation::MarkOp markOp) {
      if (markOp.isAnnotatedBy(hivm::TileMixCubeNumAttr::name))
        markOp.erase();
    });

    moduleOp->walk([&](annotation::MarkOp markOp) {
      if (markOp.isAnnotatedBy(kEnableI4AttrName))
        markOp.erase();
    });
  }
};
} // namespace

std::unique_ptr<Pass> mlir::createHFusionToHIVMConversionPass() {
  return std::make_unique<ConvertHFusionToHIVMPass>();
}

std::unique_ptr<Pass> mlir::createHFusionToHIVMConversionPass(
    const ConvertHFusionToHIVMOptions &option) {
  return std::make_unique<ConvertHFusionToHIVMPass>(option);
}
