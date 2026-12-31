//===- Utils.cpp - Utilities to support the AVE dialect -------------------===//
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
//
// This file implements utilities for the AVE dialect.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVMAVE/Utils/Utils.h"
#include "bishengir/Dialect/HIVMRegbaseIntrins/Utils/RegbaseUtils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include <cassert>
#include <climits>
#include <limits>
#include <numeric>
#include <optional>

#define DEBUG_TYPE "hivmave-utils"

using namespace mlir;
using namespace mlir::hivmave;
using namespace mlir::hivm::util;

Value hivmave::castToDstVectorType(Value src, VectorType dstTy, OpBuilder &b) {
  VectorType srcTy = dyn_cast<VectorType>(src.getType());
  assert(srcTy);
  if (srcTy == dstTy)
    return src;
  if (trimNonScalableUnitDims(srcTy) == trimNonScalableUnitDims(dstTy)) {
    return b.create<vector::ShapeCastOp>(src.getLoc(), dstTy, src);
  }
  return b.create<UnrealizedConversionCastOp>(src.getLoc(), dstTy, src)
      ->getResult(0);
}

ValueRange hivmave::getIndices(mlir::Operation *op) {
  if (auto vectorReadOp = dyn_cast<vector::LoadOp>(op))
    return vectorReadOp.getIndices();
  if (auto vectorStoreOp = dyn_cast<vector::StoreOp>(op))
    return vectorStoreOp.getIndices();
  if (auto vectorMaskStoreOp = dyn_cast<vector::MaskedStoreOp>(op))
    return vectorMaskStoreOp.getIndices();
  if (auto vectorMaskLoadOp = dyn_cast<vector::MaskedLoadOp>(op))
    return vectorMaskLoadOp.getIndices();
  llvm::report_fatal_error("unsupported op type");
}

static bool isIntegerMultipleOf(int64_t value, int64_t factor) {
  return value % factor == 0;
}

static bool isValueKnownMultipleOf(Value value, int64_t factor);

// For an affine expression to be known as a multiple of factor, its result must
// always be a multiple of factor.
static bool isAffineExprKnownMultipleOf(AffineExpr expr, ValueRange operands,
                                        unsigned numDims, int64_t factor) {
  assert(factor > 0 && "factor must be positive");
  if (factor == 1)
    return true;

  if (auto constExpr = dyn_cast<AffineConstantExpr>(expr))
    return isIntegerMultipleOf(constExpr.getValue(), factor);

  if (auto dimExpr = dyn_cast<AffineDimExpr>(expr)) {
    unsigned pos = dimExpr.getPosition();
    if (pos >= operands.size())
      return false;
    return isValueKnownMultipleOf(operands[pos], factor);
  }

  if (auto symbolExpr = dyn_cast<AffineSymbolExpr>(expr)) {
    unsigned pos = numDims + symbolExpr.getPosition();
    if (pos >= operands.size())
      return false;
    return isValueKnownMultipleOf(operands[pos], factor);
  }

  auto binaryExpr = dyn_cast<AffineBinaryOpExpr>(expr);
  if (!binaryExpr)
    return false;

  switch (expr.getKind()) {
  case AffineExprKind::Add:
    // For lhs + rhs to stay a multiple, both lhs and rhs must already be
    // multiples.
    return isAffineExprKnownMultipleOf(binaryExpr.getLHS(), operands, numDims,
                                       factor) &&
           isAffineExprKnownMultipleOf(binaryExpr.getRHS(), operands, numDims,
                                       factor);
  case AffineExprKind::Mul: {
    AffineExpr lhs = binaryExpr.getLHS();
    AffineExpr rhs = binaryExpr.getRHS();
    // For lhs * rhs to be a multiple, a constant factor can satisfy all or part
    // of the requested factor; the other side must satisfy the rest.
    auto proveConstMul = [operands, numDims,
                          factor](AffineExpr maybeConst,
                                  AffineExpr other) -> std::optional<bool> {
      auto constExpr = dyn_cast<AffineConstantExpr>(maybeConst);
      if (!constExpr)
        return std::nullopt;

      int64_t constantFactor = constExpr.getValue();
      if (constantFactor < 0) {
        if (constantFactor == std::numeric_limits<int64_t>::min())
          return false;
        constantFactor = -constantFactor;
      }
      if (constantFactor == 0 || isIntegerMultipleOf(constantFactor, factor))
        return true;
      if (factor % constantFactor != 0)
        return false;
      return isAffineExprKnownMultipleOf(other, operands, numDims,
                                         factor / constantFactor);
    };

    if (std::optional<bool> result = proveConstMul(lhs, rhs))
      return *result;
    if (std::optional<bool> result = proveConstMul(rhs, lhs))
      return *result;

    return isAffineExprKnownMultipleOf(lhs, operands, numDims, factor) ||
           isAffineExprKnownMultipleOf(rhs, operands, numDims, factor);
  }
  case AffineExprKind::FloorDiv:
  case AffineExprKind::CeilDiv: {
    // For lhs floordiv divisor or lhs ceildiv divisor to stay a multiple, lhs
    // must be a multiple of factor * divisor.
    auto rhsConst = dyn_cast<AffineConstantExpr>(binaryExpr.getRHS());
    if (!rhsConst || rhsConst.getValue() <= 0)
      return false;
    int64_t divisor = rhsConst.getValue();
    if (factor > std::numeric_limits<int64_t>::max() / divisor)
      return false;
    return isAffineExprKnownMultipleOf(binaryExpr.getLHS(), operands, numDims,
                                       factor * divisor);
  }
  case AffineExprKind::Mod: {
    // For lhs mod modulus to be a multiple, prove it is zero or prove both lhs
    // and modulus are already multiples.
    auto rhsConst = dyn_cast<AffineConstantExpr>(binaryExpr.getRHS());
    if (!rhsConst || rhsConst.getValue() <= 0)
      return false;
    int64_t modulus = rhsConst.getValue();
    AffineExpr lhs = binaryExpr.getLHS();
    return isAffineExprKnownMultipleOf(lhs, operands, numDims, modulus) ||
           (isIntegerMultipleOf(modulus, factor) &&
            isAffineExprKnownMultipleOf(lhs, operands, numDims, factor));
  }
  default:
    return false;
  }
}

// For a value to be known as a multiple of factor, follow only simple SSA
// producers whose multiple-of property can be proven locally.
static bool isValueKnownMultipleOf(Value value, int64_t factor) {
  assert(factor > 0 && "factor must be positive");
  if (factor == 1)
    return true;

  if (auto blockArg = dyn_cast<BlockArgument>(value)) {
    auto forOp = dyn_cast<scf::ForOp>(blockArg.getOwner()->getParentOp());
    // Only the induction variable follows lowerBound + n * step. Loop-carried
    // iter_args need separate yield analysis, so keep them conservatively
    // unproven.
    if (!forOp || blockArg != forOp.getInductionVar())
      return false;
    // For lowerBound + n * step to stay a multiple, both lowerBound and step
    // must already be multiples.
    Value start = forOp.getLowerBound();
    Value step = forOp.getStep();
    return isValueKnownMultipleOf(start, factor) &&
           isValueKnownMultipleOf(step, factor);
  }

  Operation *defOp = value.getDefiningOp();
  if (!defOp) {
    return false;
  } else if (arith::ConstantOp constOp = dyn_cast<arith::ConstantOp>(defOp)) {
    // For a constant value to be known as a multiple, it must be a multiple of
    // the requested factor.
    auto intVal = getConstantIntValue(constOp.getResult());
    if (intVal)
      return isIntegerMultipleOf(*intVal, factor);
  } else if (auto affineApplyOp = dyn_cast<affine::AffineApplyOp>(defOp)) {
    AffineMap map = affineApplyOp.getAffineMap();
    if (map.getNumResults() == 1)
      return isAffineExprKnownMultipleOf(map.getResult(0),
                                         affineApplyOp.getMapOperands(),
                                         map.getNumDims(), factor);
  }
  // Unknown producers are treated conservatively as unproven multiples.
  return false;
}

// Follow only the outer addi/muli chain. The existing analysis handles
// constants, induction variables and affine expressions at its leaves.
static bool isArithKnownMultipleOf(Value value, int64_t factor,
                                   unsigned depth = 8) {
  if (!depth)
    return false;

  auto proveOperand = [depth](Value operand, int64_t divisor) {
    return isValueKnownMultipleOf(operand, divisor) ||
           isArithKnownMultipleOf(operand, divisor, depth - 1);
  };

  if (auto add = value.getDefiningOp<arith::AddIOp>())
    return proveOperand(add.getLhs(), factor) &&
           proveOperand(add.getRhs(), factor);

  if (auto mul = value.getDefiningOp<arith::MulIOp>()) {
    for (unsigned i = 0; i < 2; ++i) {
      auto scale = getConstantIntValue(mul.getOperand(i));
      if (!scale)
        continue;
      // Reduce first so gcd can also handle INT64_MIN.
      int64_t required = factor / std::gcd(*scale % factor, factor);
      return required == 1 || proveOperand(mul.getOperand(1 - i), required);
    }
  }
  return false;
}

static bool isOffsetKnownMultipleOf(Value offset, int64_t factor,
                                    int64_t elemBits) {
  if (isValueKnownMultipleOf(offset, factor))
    return true;

  // Integer wraparound preserves divisibility by powers of two.
  // TODO: Enable packed i1 after fixing descriptor offsets and unaligned I/O.
  if (elemBits % BITS_PER_BYTE || !llvm::isPowerOf2_64(factor))
    return false;
  return isArithKnownMultipleOf(offset, factor);
}

bool static isOffsetAligned(Value memrefVal,
                            llvm::SmallVector<mlir::OpFoldResult, 4u> indices,
                            int64_t hwAlignBits, int64_t elemBits) {
  auto srcMemRefType = mlir::cast<MemRefType>(memrefVal.getType());
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  auto [srcStrides, srcOffset] = getStridesAndOffset(srcMemRefType);
#else
  auto [srcStrides, srcOffset] = srcMemRefType.getStridesAndOffset();
#endif
  for (size_t i = 0; i < indices.size(); i++) {
    bool isOffsetAlign = false;
    if (auto v = dyn_cast<Value>(indices[i])) {
      int64_t requiredElementOffsetAlignment = hwAlignBits / elemBits;
      isOffsetAlign =
          isOffsetKnownMultipleOf(v, requiredElementOffsetAlignment, elemBits);
    } else if (Attribute attr = dyn_cast<Attribute>(indices[i])) {
      int64_t staticVal = dyn_cast<IntegerAttr>(attr).getValue().getSExtValue();
      isOffsetAlign = (staticVal * elemBits) % hwAlignBits == 0;
    }
    int64_t stride = srcStrides[i];
    bool isStrideAlign = false;
    if (stride != ShapedType::kDynamic)
      isStrideAlign = (stride * elemBits) % hwAlignBits == 0;

    if (!isOffsetAlign && !isStrideAlign) {
      return false;
    }
  }
  return true;
}

// Analyze whether the starting address of the memref object meets the alignment
// requirements.
static bool isMemrefAligned(Value memrefVal, int64_t hwAlignBits,
                            int64_t elemBits) {
  Operation *defOp = nullptr;
  if (auto blockArg = dyn_cast<BlockArgument>(memrefVal)) {
    defOp = blockArg.getOwner()->getParentOp();
  } else {
    defOp = memrefVal.getDefiningOp();
  }
  if (dyn_cast<func::FuncOp>(defOp)) {
    MemRefType memRefTy = cast<MemRefType>(memrefVal.getType());
    SmallVector<int64_t> strides(memRefTy.getRank());
    int64_t offset = 0;
    // If can't get strides and offset -> unaligned
    if (failed(getStridesAndOffset(memRefTy, strides, offset)))
      return false;
    // If offset is dynamic -> unaligned
    if (offset == ShapedType::kDynamic)
      return false;
    // If static offset is unaligned -> unaligned
    if (offset % (hwAlignBits / 8))
      return false;
    // The memref object address in the parameters is aligned.
    return true;
  } else if (auto subViewOp = dyn_cast<memref::SubViewOp>(defOp)) {
    // If the memref object comefrom SubViewOp. Compute the offset as follow:
    // result_offset = src_offset + dot_product(offset_operands, src_strides)
    auto srcValue = subViewOp.getSource();
    if (!isMemrefAligned(srcValue, hwAlignBits, elemBits)) {
      return false;
    }
    auto offsetOperands = subViewOp.getMixedOffsets();
    return isOffsetAligned(srcValue, offsetOperands, hwAlignBits, elemBits);
  } else if (auto viewOp = dyn_cast<memref::ViewOp>(defOp)) {
    auto srcValue = viewOp.getSource();
    if (!isMemrefAligned(srcValue, hwAlignBits, elemBits)) {
      return false;
    }
    bool isByteShiftAlign = false;
    if (auto v = dyn_cast<Value>(viewOp.getByteShift())) {
      // The source memref alignment is checked above; byte_shift is measured in
      // bytes, so prove that the byte displacement preserves HW alignment.
      int64_t requiredByteOffsetAlignment = hwAlignBits / 8;
      isByteShiftAlign =
          isOffsetKnownMultipleOf(v, requiredByteOffsetAlignment, elemBits);
    }
    return isByteShiftAlign;
  } else if (isa<memref::CollapseShapeOp, memref::ExpandShapeOp>(defOp)) {
    Value srcValue = defOp->getOperand(0);
    LLVM_DEBUG(llvm::dbgs() << "Reshape src: " << srcValue << "\n");
    return isMemrefAligned(srcValue, hwAlignBits, elemBits);
  } else if (auto getGlobal = dyn_cast<memref::GetGlobalOp>(defOp)) {
    auto global = SymbolTable::lookupNearestSymbolFrom<memref::GlobalOp>(
        getGlobal, getGlobal.getNameAttr());

    if (!global)
      return false;

    if (auto alignAttr = global.getAlignmentAttr()) {
      int64_t alignBytes = alignAttr.getInt();
      if (hwAlignBits % 8 != 0)
        return false;
      int64_t hwAlignBytes = hwAlignBits / 8;
      return alignBytes >= hwAlignBytes;
    }
  }
  return false;
}

bool hivmave::isLoadStoreIndexAligned(Value memrefVal,
                                      mlir::Operation::operand_range indices) {
  auto srcMemRefType = mlir::cast<MemRefType>(memrefVal.getType());
  return isLoadStoreIndexAligned(
      memrefVal, indices,
      hivm::getHWAlignBytes(srcMemRefType.getMemorySpace()));
}

bool hivmave::isLoadStoreIndexAligned(Value memrefVal,
                                      mlir::Operation::operand_range indices,
                                      uint32_t requiredAlignBytes) {
  auto srcMemRefType = mlir::cast<MemRefType>(memrefVal.getType());
  int64_t elemBits = static_cast<int64_t>(
      getElementTypeOrSelf(srcMemRefType).getIntOrFloatBitWidth());
  int64_t hwAlignBits = static_cast<int64_t>(requiredAlignBytes) * 8;
  if (!isMemrefAligned(memrefVal, hwAlignBits, elemBits)) {
    return false;
  }
  return isOffsetAligned(memrefVal, indices, hwAlignBits, elemBits);
}

uint32_t hivmave::getNumfromPgePattern(VFPgeOp pge) {
  uint32_t res = -1;
  PgePattern pgePattern = pge.getPattern();
  switch (pgePattern) {
  case PgePattern::VL1:
    res = 1;
    break;
  case PgePattern::VL2:
    res = 2;
    break;
  case PgePattern::VL3:
    res = 3;
    break;
  case PgePattern::VL4:
    res = 4;
    break;
  case PgePattern::VL8:
    res = 8;
    break;
  case PgePattern::VL16:
    res = 16;
    break;
  case PgePattern::VL32:
    res = 32;
    break;
  case PgePattern::VL64:
    res = 64;
    break;
  case PgePattern::VL128:
    res = 128;
    break;
  case PgePattern::H: {
    if (auto width = getBitWidthFromAttr(pge); width != -1) {
      res = static_cast<uint32_t>(mlir::hivm::util::VL_BITS / width) / 2;
      break;
    }
    llvm::report_fatal_error(
        "can not get bit width from attr on ave.hir.pge<H>.");
  }
  case PgePattern::ALL: {
    res =
        static_cast<uint32_t>(cast<VectorType>(pge.getType()).getNumElements());
    break;
  }
  case PgePattern::ALLF:
    res = 0;
    break;
  default:
    break;
  }
  return res;
}

FailureOr<PgePatternAttr> hivmave::getPgePatternAttr(PatternRewriter &rewriter,
                                                     int64_t trueShape,
                                                     int64_t resultShape) {
  // TODO: cover the scenarios of pge pattern.
  if (resultShape == trueShape) {
    return PgePatternAttr::get(rewriter.getContext(), PgePattern::ALL);
  }
  PgePattern pat = PgePattern::ALLF;
  switch (trueShape) {
  case 0:
    pat = PgePattern::ALLF;
    break;
  case 1:
    pat = PgePattern::VL1;
    break;
  case 2:
    pat = PgePattern::VL2;
    break;
  case 3:
    pat = PgePattern::VL3;
    break;
  case 4:
    pat = PgePattern::VL4;
    break;
  case 8:
    pat = PgePattern::VL8;
    break;
  case 16:
    pat = PgePattern::VL16;
    break;
  case 32:
    pat = PgePattern::VL32;
    break;
  case 64:
    pat = PgePattern::VL64;
    break;
  case 128:
    pat = PgePattern::VL128;
    break;
  default:
    return failure();
  }

  return PgePatternAttr::get(rewriter.getContext(), pat);
}

Value hivmave::getElemSizeByStoreMask(Value mask, Type dElemType, Location loc,
                                      PatternRewriter &rewriter, bool getCnt) {
  // vstus need an argument element size. Get it from mask.
  Operation *defOp = mask.getDefiningOp();
  Value elemSize;
  uint32_t typeSizeBit = dElemType.getIntOrFloatBitWidth();
  uint32_t typeSizeByte = typeSizeBit / 8;
  while (defOp) {
    if (auto plt = dyn_cast<VFPltOp>(defOp)) {
      auto trueShape = plt.getTrueShape();
      if (auto constantOp =
              dyn_cast<arith::ConstantOp>(trueShape.getDefiningOp())) {
        IntegerAttr attr = dyn_cast<IntegerAttr>(constantOp.getValue());
        uint32_t elemCnt = (uint32_t)(attr.getValue().getZExtValue());
        elemSize =
            getCnt
                ? rewriter.create<arith::ConstantOp>(
                      loc, rewriter.getI32IntegerAttr(elemCnt))
                : rewriter.create<arith::ConstantOp>(
                      loc, rewriter.getI32IntegerAttr(elemCnt * typeSizeByte));
      } else {
        auto typeSizeVal = rewriter.create<arith::ConstantOp>(
            loc, rewriter.getI32IntegerAttr(typeSizeByte));
        Value elemCnt;
        if (trueShape.getType().isIndex()) {
          elemCnt = rewriter
                        .create<arith::IndexCastOp>(loc, rewriter.getI32Type(),
                                                    trueShape)
                        .getResult();
        } else {
          elemCnt = rewriter
                        .create<arith::TruncIOp>(loc, rewriter.getI32Type(),
                                                 trueShape)
                        .getResult();
        }
        elemSize =
            getCnt ? elemCnt
                   : rewriter.create<arith::MulIOp>(loc, rewriter.getI32Type(),
                                                    elemCnt, typeSizeVal);
      }
      break;
    } else if (auto pge = dyn_cast<VFPgeOp>(defOp)) {
      uint32_t elemCnt = getNumfromPgePattern(pge);
      elemSize =
          getCnt ? rewriter.create<arith::ConstantOp>(
                       loc, rewriter.getI32IntegerAttr(elemCnt))
                 : rewriter.create<arith::ConstantOp>(
                       loc, rewriter.getI32IntegerAttr(elemCnt * typeSizeByte));
      break;
    } else if (auto cast = dyn_cast<UnrealizedConversionCastOp>(defOp)) {
      defOp = cast->getOperand(0).getDefiningOp();
    } else if (auto extract = dyn_cast<LLVM::ExtractValueOp>(defOp)) {
      defOp = extract->getOperand(0).getDefiningOp();
    } else {
      llvm::errs() << "not process yet " << *defOp << "\n";
      break;
    }
  };
  if (!elemSize) {
    uint32_t constVal = getCnt ? hivm::util::VL / typeSizeByte : hivm::util::VL;
    elemSize = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI32IntegerAttr(constVal));
  }
  return elemSize;
}

Value hivmave::createMaskByPGE(VectorType vecTy, PatternRewriter &rewriter,
                               Location loc, bool allTrue) {
  Value mask;
  auto maskType = VectorType::get(SmallVector<int64_t>{vecTy.getNumElements()},
                                  rewriter.getI1Type());
  auto pgePattern =
      allTrue ? hivmave::PgePattern::ALL : hivmave::PgePattern::ALLF;
  auto maskOp = rewriter.create<hivmave::VFPgeOp>(
      loc, maskType,
      hivmave::PgePatternAttr::get(rewriter.getContext(), pgePattern));
  mask = maskOp->getResult(0);
  if (vecTy.getElementTypeBitWidth() == 1 && vecTy != maskType)
    mask =
        rewriter
            .create<UnrealizedConversionCastOp>(loc, vecTy, maskOp.getResult())
            ->getResult(0);
  return mask;
}

Value hivmave::findReuseableMask(Operation *maskedOp,
                                 PatternRewriter &rewriter) {
  auto markOpt = utils::getAnnotateOpWithAttr(maskedOp->getResults()[0],
                                              utils::reachedMaskOpsIdx);
  if (!markOpt)
    return {};
  auto mark = dyn_cast<annotation::MarkOp>(markOpt.value());
  // The dynamic reference is written by AnalyzeArithVectorMask on the keep
  // path only, so it stays consistent with the static reached_mask_ops_idx.
  // The isAnnotatedByDynamicAttr guard also protects against the null-keys
  // case inside getDynamicAttrValue.
  if (!mark || !mark.isAnnotatedByDynamicAttr(utils::reachedMaskValue))
    return {};
  Value mask = mark.getDynamicAttrValue(utils::reachedMaskValue);
  if (!mask)
    return {};
  Operation *defOp = mask.getDefiningOp();
  if (!defOp)
    return {};
  DominanceInfo domInfo(maskedOp);
  if (domInfo.dominates(defOp, maskedOp))
    return mask;
  if (defOp->getBlock() == maskedOp->getBlock()) {
    // Cloning keeps the original operands. They must be available before the
    // insertion point even when the mask itself is defined later in the block.
    auto insertionPoint = rewriter.getInsertionPoint();
    if (insertionPoint == rewriter.getInsertionBlock()->end() ||
        !llvm::all_of(defOp->getOperands(), [&](Value operand) {
          return domInfo.properlyDominates(operand, &*insertionPoint);
        }))
      return {};
    return rewriter.clone(*defOp)->getResult(0);
  }
  return {};
}

Value hivmave::findReuseableMaskOrCreateOne(Operation *maskedOp,
                                            VectorType vecTy,
                                            PatternRewriter &rewriter) {
  Value mask = findReuseableMask(maskedOp, rewriter);
  if (!mask)
    mask = hivmave::createMaskByPGE(vecTy, rewriter, maskedOp->getLoc());
  return mask;
}

template <bool DropUnitDimOnly>
static VectorType getLegalizedVectorType(VectorType source) {
  Type elemTy = source.getElementType();
  if constexpr (DropUnitDimOnly) {
    return trimNonScalableUnitDims(source);
  } else {
    // Predicate registers have VL bits; the data-register helper uses bytes.
    if (elemTy.isInteger(1)) {
      if (source.getRank() == 1 && source.getNumElements() == hivm::util::VL)
        return source;
      return VectorType::get({hivm::util::VL}, elemTy);
    }
    return VectorType::get(
        SmallVector<int64_t>{
            hivm_regbaseintrins::getVectorSizeByElementType(elemTy)},
        elemTy);
  }
}

template <bool DropUnitDimOnly>
static Value adjustVectorType(PatternRewriter &rewriter, VectorType resultTy,
                              Value src) {
  if constexpr (DropUnitDimOnly)
    // Use shape cast to drop unit dims to exploit the vector dialect fold
    // patterns
    return rewriter.create<vector::ShapeCastOp>(src.getLoc(), resultTy, src);

  // shape_cast cannot cast something like <1xf32> to <64xf32>
  return rewriter
      .create<UnrealizedConversionCastOp>(src.getLoc(), resultTy, src)
      .getResult(0);
}

template <bool DropUnitDimOnly>
LogicalResult hivmave::ForOpLegalization<DropUnitDimOnly>::matchAndRewrite(
    scf::ForOp op, PatternRewriter &rewriter) const {
  // if the for op has a vector type iter_arg and the shape is not supported
  // by the hardware, we rewrite the shape
  OperandRange iterArgs = op.getInitArgs();
  SmallVector<Value> newIterArgs, newYields;
  SmallVector<unsigned> modified;
  for (unsigned i = 0; i < iterArgs.size(); i++) {
    if (op.getRegionIterArg(i).use_empty())
      continue;
    if (VectorType vecTy = dyn_cast<VectorType>(iterArgs[i].getType())) {
      VectorType adjustedType = getLegalizedVectorType<DropUnitDimOnly>(vecTy);

      if (vecTy.getShape().size() > 1 ||
          adjustedType.getNumElements() != vecTy.getNumElements()) {
        // need to adjust the iter arg
        // do this by making a new iter_arg of the supported type and replace
        // all use of the old iter arg with this new one. Leave the old one
        // for the canonicalizer to clean up.
        modified.push_back(i);

        rewriter.setInsertionPoint(op);
        Value adjustedIterArg = adjustVectorType<DropUnitDimOnly>(
            rewriter, adjustedType, iterArgs[i]);
        newIterArgs.push_back(adjustedIterArg);

        rewriter.setInsertionPoint(op.getBody()->getTerminator());
        Value adjustedYieldedValue = adjustVectorType<DropUnitDimOnly>(
            rewriter, adjustedType, op.getYieldedValues()[i]);
        newYields.push_back(adjustedYieldedValue);
      }
    }
  }

  if (newIterArgs.empty())
    return failure();

  rewriter.setInsertionPointAfter(op);
  NewYieldValuesFn fn =
      [&](OpBuilder &innerBuilder, Location loc,
          ArrayRef<BlockArgument> innerNewBBArgs) -> SmallVector<Value> {
    return newYields;
  };
  scf::ForOp newForOp = cast<scf::ForOp>(
      *op.replaceWithAdditionalYields(rewriter, newIterArgs, false, fn));

  int idx = 0;
  for (unsigned i = 0; i < iterArgs.size(); i++) {
    if (std::find(modified.begin(), modified.end(), i) != modified.end()) {
      rewriter.setInsertionPointAfter(newForOp);
      Value adjustedResult = adjustVectorType<DropUnitDimOnly>(
          rewriter, cast<VectorType>(newForOp.getResult(i).getType()),
          newForOp.getResult(iterArgs.size() + idx));
      rewriter.replaceAllUsesWith(newForOp.getResult(i), adjustedResult);
      rewriter.setInsertionPointToStart(newForOp.getBody());
      Value adjustedArg = adjustVectorType<DropUnitDimOnly>(
          rewriter, cast<VectorType>(newForOp.getRegionIterArg(i).getType()),
          newForOp.getRegionIterArg(iterArgs.size() + idx));
      rewriter.replaceAllUsesWith(newForOp.getRegionIterArg(i), adjustedArg);
      idx++;
    }
  }

  return success();
}

template struct hivmave::ForOpLegalization<true>;
template struct hivmave::ForOpLegalization<false>;

std::optional<int64_t> hivmave::getConstantIntValue(Value val) {
  if (!val)
    return std::nullopt;

  // 1. Handle arith.constant
  if (auto constOp = val.getDefiningOp<arith::ConstantOp>()) {
    if (auto intAttr = mlir::dyn_cast<IntegerAttr>(constOp.getValue()))
      return intAttr.getInt();
  }

  // 2. Handle llvm.constant
  if (auto constOp = val.getDefiningOp<LLVM::ConstantOp>()) {
    if (auto intAttr = mlir::dyn_cast<IntegerAttr>(constOp.getValue()))
      return intAttr.getInt();
  }

  // 3. Recursively handle IndexCast
  if (auto castOp = val.getDefiningOp<arith::IndexCastOp>()) {
    return getConstantIntValue(castOp.getIn());
  }

  // 4. Handle UnrealizedConversionCast
  if (auto castOp = val.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (castOp.getInputs().size() == 1) {
      return getConstantIntValue(castOp.getInputs()[0]);
    }
  }

  // 5. Handle Function Arguments (via "hivm.constant_value" attribute)
  if (auto blockArg = mlir::dyn_cast<BlockArgument>(val)) {
    Block *ownerBlock = blockArg.getOwner();
    Operation *parentOp = ownerBlock->getParentOp();

    if (auto funcOp = mlir::dyn_cast<func::FuncOp>(parentOp)) {
      if (&funcOp.getBody().front() == ownerBlock) {
        unsigned argIdx = blockArg.getArgNumber();
        if (auto attr = funcOp.getArgAttrOfType<IntegerAttr>(
                argIdx, "hivm.constant_value")) {
          return attr.getInt();
        }
      }
    }
  }

  return std::nullopt;
}

void hivmave::tagConstantArguments(ModuleOp module) {
  // Local debug logger helper using the passed tag
  SymbolTable symbolTable(module);
  module.walk([&](func::CallOp callOp) {
    auto calleeFunc = symbolTable.lookup<func::FuncOp>(callOp.getCallee());
    if (!calleeFunc)
      return;

    for (unsigned i = 0; i < callOp.getNumOperands(); ++i) {
      if (i >= calleeFunc.getNumArguments())
        break;

      std::optional<int64_t> constVal =
          getConstantIntValue(callOp.getOperand(i));
      if (constVal.has_value()) {
        OpBuilder builder(calleeFunc.getContext());
        calleeFunc.setArgAttr(i, "hivm.constant_value",
                              builder.getI64IntegerAttr(*constVal));
      }
    }
  });
}

Operation *hivmave::getBroadcastOp(Value scalar, VectorType tileType,
                                   PatternRewriter &rewriter,
                                   const Location &loc) {
  auto maskType = VectorType::get(
      SmallVector<int64_t>{tileType.getNumElements()}, rewriter.getI1Type());
  auto mask = rewriter.create<hivmave::VFPgeOp>(
      loc, maskType,
      hivmave::PgePatternAttr::get(rewriter.getContext(),
                                   hivmave::PgePattern::ALL));
  auto broadcastmaskOp = rewriter.create<hivmave::VFBroadcastScalarMaskOp>(
      loc, tileType, scalar, mask);
  return broadcastmaskOp;
}

Operation *hivmave::createSignedWrapTruncToI8(
    PatternRewriter &rewriter, Location loc, Value src, Value mask,
    VectorType outVecType, BoolAttr sat, VCVT_PartTypeAttr part,
    VCVT_PPTypeAttr pp, hivm::UnsignedModeAttr s2uAttr, Value lowByteSplat,
    Value andMask) {
  auto srcVecTy = cast<VectorType>(src.getType());
  if (!lowByteSplat) {
    Value scalar = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getIntegerAttr(srcVecTy.getElementType(), 0xFF));
    lowByteSplat =
        hivmave::getBroadcastOp(scalar, srcVecTy, rewriter, loc)->getResult(0);
  }
  if (!andMask)
    andMask = hivmave::createMaskByPGE(srcVecTy, rewriter, loc);
  Value masked =
      rewriter
          .create<hivmave::VFAndOp>(loc, srcVecTy, src, lowByteSplat, andMask)
          .getResult();
  return rewriter.create<hivmave::VFTruncIOp>(loc, outVecType, masked, mask,
                                              sat, part, pp, s2uAttr);
}

Value hivmave::sparseByIntlv(Value src, RewriterBase &rewriter,
                             const Location &loc) {
  hivmave::VFInterleaveOp interOp = rewriter.create<hivmave::VFInterleaveOp>(
      loc, ArrayRef<Type>({src.getType(), src.getType()}),
      ValueRange{src, src});
  return interOp.getResult(0);
}

Value hivmave::denseByDIntlv(Value src, RewriterBase &rewriter,
                             const Location &loc) {
  hivmave::VFDeInterleaveOp deionOp =
      rewriter.create<hivmave::VFDeInterleaveOp>(
          loc, ArrayRef<Type>({src.getType(), src.getType()}),
          ValueRange{src, src});
  return deionOp.getResult(0);
}

int hivmave::getBitWidthFromAttr(Operation *Op) {
  auto funcDistAttr = Op->getAttrOfType<FunctionDistTypeAttr>("functionType");
  int elementAlignment = -1;
  if (funcDistAttr) {
    switch (funcDistAttr.getValue()) {
    case FunctionDistType::PB8:
      elementAlignment = 8;
      break;
    case FunctionDistType::PB16:
      elementAlignment = 16;
      break;
    case FunctionDistType::PB32:
      elementAlignment = 32;
      break;
    default:
      break;
    }
  }
  return elementAlignment;
}

Value hivmave::constrainVectorLayout(Value src, VecMemType targetLayout,
                                     OpBuilder &builder) {
  // Verify the input is a VectorType
  auto vecType = dyn_cast<VectorType>(src.getType());
  assert(vecType && "input value must be of VectorType");

  // Create the target layout attribute
  auto layoutAttr = VectorLayoutAttr::get(
      builder.getContext(),
      VecMemTypeAttr::get(builder.getContext(), targetLayout));

  // First cast: None -> targetLayout
  auto castToLayout = builder.create<VectorLayoutCastOp>(
      src.getLoc(), vecType.cloneWith(layoutAttr), src);

  // Second cast: targetLayout -> None
  auto castToNone = builder.create<VectorLayoutCastOp>(
      src.getLoc(), vecType.cloneWith({}), castToLayout.getResult());

  return castToNone.getResult();
}
