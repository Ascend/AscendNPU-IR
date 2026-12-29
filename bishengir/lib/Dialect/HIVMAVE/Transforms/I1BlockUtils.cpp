//===- I1BlockUtils.cpp - Shared predicate-block builders -*- C++ -*-===//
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

#include "I1BlockUtils.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/HIVMAVE/Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/Support/CheckedArithmetic.h"

using namespace mlir;
using namespace mlir::hivm;
using namespace mlir::hivmave;

namespace mlir::hivmave::detail {

/// Returns layout strides, including dynamic sentinels. Falls back to
/// row-major strides if the layout cannot be expressed as strides and offset.
SmallVector<int64_t> getStaticStrides(MemRefType memRefTy) {
  SmallVector<int64_t> strides;
  int64_t offset = 0;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  if (succeeded(getStridesAndOffset(memRefTy, strides, offset)))
#else
  if (succeeded(memRefTy.getStridesAndOffset(strides, offset)))
#endif
    return strides;

  strides.resize(memRefTy.getRank());
  int64_t runningStride = 1;
  for (int64_t i = memRefTy.getRank() - 1; i >= 0; --i) {
    strides[i] = runningStride;
    runningStride *= memRefTy.getDimSize(i);
  }
  return strides;
}

/// Returns whether a memref is a unit-stride rank-1 byte buffer that can
/// legally serve as the base of memref.view.
bool isSupportedByteViewSource(MemRefType memRefTy) {
  if (memRefTy.getRank() != 1 || !memRefTy.getElementType().isInteger(8))
    return false;
  if (memRefTy.getLayout().isIdentity())
    return true;

  SmallVector<int64_t> strides(memRefTy.getRank());
  int64_t offset = 0;
  if (failed(getStridesAndOffset(memRefTy, strides, offset)))
    return false;
  return offset == 0 && strides[0] == 1;
}

OpFoldResult buildStridedStorageSpan(OpBuilder &rewriter, Location loc,
                                     OpFoldResult baseOffset,
                                     ArrayRef<OpFoldResult> sizes,
                                     ArrayRef<OpFoldResult> strides) {
  bool allStatic = true;
  int64_t staticSpan = 1;
  if (auto staticOffset = mlir::getConstantIntValue(baseOffset)) {
    staticSpan += *staticOffset;
  } else {
    allStatic = false;
  }

  for (auto [size, stride] : llvm::zip(sizes, strides)) {
    auto staticSize = mlir::getConstantIntValue(size);
    auto staticStride = mlir::getConstantIntValue(stride);
    if (!staticSize || !staticStride) {
      allStatic = false;
      break;
    }
    staticSpan += (*staticSize - 1) * *staticStride;
  }

  if (allStatic)
    return rewriter.getIndexAttr(staticSpan);

  Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  Value span = rewriter.create<arith::AddIOp>(
      loc, getValueOrCreateConstantIndexOp(rewriter, loc, baseOffset), one);
  for (auto [size, stride] : llvm::zip(sizes, strides)) {
    Value sizeValue = getValueOrCreateConstantIndexOp(rewriter, loc, size);
    Value strideValue = getValueOrCreateConstantIndexOp(rewriter, loc, stride);
    Value dimMinusOne = rewriter.create<arith::SubIOp>(loc, sizeValue, one);
    Value dimSpan =
        rewriter.create<arith::MulIOp>(loc, dimMinusOne, strideValue);
    span = rewriter.create<arith::AddIOp>(loc, span, dimSpan);
  }
  return getAsOpFoldResult(span);
}

OpFoldResult buildByteBufferBitSize(OpBuilder &rewriter, Location loc,
                                    Value byteBuffer, MemRefType byteBufferTy) {
  if (byteBufferTy.hasStaticShape())
    return rewriter.getIndexAttr(byteBufferTy.getDimSize(0) *
                                 util::BITS_PER_BYTE);

  Value byteSize = rewriter.create<memref::DimOp>(loc, byteBuffer, 0);
  Value bitsPerByte =
      rewriter.create<arith::ConstantIndexOp>(loc, util::BITS_PER_BYTE);
  Value bitSize = rewriter.create<arith::MulIOp>(loc, byteSize, bitsPerByte);
  return getAsOpFoldResult(bitSize);
}

/// Returns the strides and offset of `memRefTy`, or failure when any
/// of them is dynamic.
///
/// Unlike getStaticStrides(), the output vector starts empty: the underlying
/// API appends, so a pre-sized vector yields leading zero entries.
FailureOr<std::pair<SmallVector<int64_t>, int64_t>>
getStaticStridesAndOffset(MemRefType memRefTy) {
  SmallVector<int64_t> strides;
  int64_t offset = 0;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  if (failed(getStridesAndOffset(memRefTy, strides, offset)))
#else
  if (failed(memRefTy.getStridesAndOffset(strides, offset)))
#endif
    return failure();
  if (ShapedType::isDynamic(offset) ||
      llvm::any_of(strides, [](int64_t stride) {
        return ShapedType::isDynamic(stride);
      }))
    return failure();
  return std::make_pair(strides, offset);
}

/// Reinterprets the root singleton source as a linear 1D i1 memref so the
/// aligned VL load path can be reused for higher-rank or unaligned accesses.
FailureOr<Value> buildRawLinearI1View(OpBuilder &rewriter, Location loc,
                                      Value rootMemref,
                                      std::optional<OpFoldResult> linearBitSize,
                                      bool useStorageOrigin,
                                      bool suppliedStorageSpan) {
  auto rootTy = dyn_cast<MemRefType>(rootMemref.getType());
  if (!rootTy)
    return failure();

  if (rootTy.getElementType().isInteger(1)) {
    int64_t staticSpan = ShapedType::kDynamic;
    SmallVector<OpFoldResult> linearSizes;

    if (useStorageOrigin) {
      if (!rootTy.hasStaticShape())
        return failure();
      auto layout = getStaticStridesAndOffset(rootTy);
      if (failed(layout))
        return failure();
      staticSpan = 1;
      for (auto [dim, stride] : llvm::zip(rootTy.getShape(), layout->first)) {
        auto extent = llvm::checkedSub(dim, int64_t{1});
        auto span = extent ? llvm::checkedMulAdd(*extent, stride, staticSpan)
                           : std::nullopt;
        if (!span)
          return failure();
        staticSpan = *span;
      }
      // Addresses include the descriptor offset, so expose storage from zero.
      auto storageSpan = llvm::checkedAdd(staticSpan, layout->second);
      if (!storageSpan)
        return failure();
      staticSpan = *storageSpan;
      linearSizes.push_back(rewriter.getIndexAttr(staticSpan));
    } else if (linearBitSize) {
      staticSpan = mlir::getConstantIntValue(*linearBitSize)
                       .value_or(ShapedType::kDynamic);
      linearSizes.push_back(*linearBitSize);
    } else {
      if (!rootTy.hasStaticShape())
        return failure();

      SmallVector<int64_t> strides = getStaticStrides(rootTy);
      bool hasDynamicStride = llvm::any_of(strides, [](int64_t stride) {
        return ShapedType::isDynamic(stride);
      });

      if (!hasDynamicStride) {
        staticSpan = 1;
        for (auto [dim, stride] : llvm::zip(rootTy.getShape(), strides)) {
          auto extent = llvm::checkedSub(dim, int64_t{1});
          auto span = extent ? llvm::checkedMulAdd(*extent, stride, staticSpan)
                             : std::nullopt;
          if (!span)
            return failure();
          staticSpan = *span;
        }
        linearSizes.push_back(rewriter.getIndexAttr(staticSpan));
      }
    }

    auto metadata =
        rewriter.create<memref::ExtractStridedMetadataOp>(loc, rootMemref);
    if (linearSizes.empty()) {
      Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      Value span = one;
      for (auto [size, stride] :
           llvm::zip(metadata.getSizes(), metadata.getStrides())) {
        Value dimMinusOne = rewriter.create<arith::SubIOp>(loc, size, one);
        Value dimSpan =
            rewriter.create<arith::MulIOp>(loc, dimMinusOne, stride);
        span = rewriter.create<arith::AddIOp>(loc, span, dimSpan);
      }
      linearSizes.push_back(span);
    }

    auto linearTy = MemRefType::get(
        {staticSpan}, rootTy.getElementType(),
        StridedLayoutAttr::get(rewriter.getContext(),
                               (useStorageOrigin || suppliedStorageSpan)
                                   ? 0
                                   : ShapedType::kDynamic,
                               {1}),
        rootTy.getMemorySpace());
    auto rawView = rewriter.create<memref::ReinterpretCastOp>(
        loc, linearTy, metadata.getBaseBuffer(),
        (useStorageOrigin || suppliedStorageSpan)
            ? rewriter.getIndexAttr(0)
            : getAsOpFoldResult(metadata.getOffset()),
        linearSizes, SmallVector<OpFoldResult>{rewriter.getIndexAttr(1)});
    return rawView.getResult();
  }

  if (!rootTy.getElementType().isInteger(8) ||
      !isSupportedByteViewSource(rootTy))
    return failure();

  OpFoldResult bitSize =
      linearBitSize ? *linearBitSize
                    : buildByteBufferBitSize(rewriter, loc, rootMemref, rootTy);
  int64_t staticBitSize =
      mlir::getConstantIntValue(bitSize).value_or(ShapedType::kDynamic);
  SmallVector<Value> dynamicSizes;
  if (ShapedType::isDynamic(staticBitSize))
    dynamicSizes.push_back(
        getValueOrCreateConstantIndexOp(rewriter, loc, bitSize));

  auto linearBitTy = MemRefType::get({staticBitSize}, rewriter.getI1Type(),
                                     AffineMap(), rootTy.getMemorySpace());
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  auto rawBitView = rewriter.create<memref::ViewOp>(
      loc, linearBitTy, rootMemref, zero, dynamicSizes);
  return rawBitView.getResult();
}

Value convertI1ToPreg(VectorType orgVectorTy, Value i1Val, Value offsetInVL,
                      OpBuilder &rewriter, Location loc) {
  int64_t vecSize = orgVectorTy.getNumElements();
  VectorType i8VecTy = VectorType::get({util::VL}, rewriter.getI8Type());
  VectorType i8MaskTy = VectorType::get({util::VL}, rewriter.getI1Type());
  if (vecSize != util::VL)
    i1Val = rewriter.create<UnrealizedConversionCastOp>(loc, i8MaskTy, i1Val)
                .getResult(0);
  Value allI8Mask = rewriter.create<hivmave::VFPgeOp>(
      loc, i8MaskTy,
      PgePatternAttr::get(rewriter.getContext(), PgePattern::ALL));
  Value constZeroI8 = rewriter.create<arith::ConstantOp>(
      loc, rewriter.getZeroAttr(rewriter.getI8Type()));
  Value constOneI8 = rewriter.create<arith::ConstantOp>(
      loc, rewriter.getOneAttr(rewriter.getI8Type()));

  // i1 → i8: select 1 for true lanes, 0 for false lanes.
  VFBroadcastScalarOp brcZero =
      rewriter.create<hivmave::VFBroadcastScalarOp>(loc, i8VecTy, constZeroI8);
  VFBroadcastScalarOp brcOne =
      rewriter.create<hivmave::VFBroadcastScalarOp>(loc, i8VecTy, constOneI8);
  Value selI8 = rewriter.create<hivmave::VFSelectOp>(loc, i8VecTy, i1Val,
                                                     brcOne, brcZero);

  // For unaligned loads, shift the active element to position 0 via
  // reduce-xori so that the broadcast propagates the correct value.
  Value shiftResult = selI8;
  if (offsetInVL) {
    Value indexOne =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getIndexAttr(1));
    auto postOffsetInVL =
        rewriter.create<arith::AddIOp>(loc, offsetInVL, indexOne);
    VFPltOp p1 = rewriter.create<hivmave::VFPltOp>(
        loc, i8MaskTy, rewriter.getIndexType(), postOffsetInVL);
    VFPltOp p2 = rewriter.create<hivmave::VFPltOp>(
        loc, i8MaskTy, rewriter.getIndexType(), offsetInVL);
    PregXorOp pXor = rewriter.create<hivmave::PregXorOp>(
        loc, i8MaskTy, MaskWidthAttr::get(rewriter.getContext(), MaskWidth::B8),
        p1.getResults()[0], p2.getResults()[0], allI8Mask);
    shiftResult = rewriter.create<hivmave::ReductionOp>(
        loc, i8VecTy, hivmave::CombiningKind::XORI, selI8, pXor);
  }

  // Broadcast the (possibly shifted) i8 value, then compare NE with zero
  // to produce the final predicate register.
  VFBroadcastVectorOp brcI8 = rewriter.create<hivmave::VFBroadcastVectorOp>(
      loc, i8VecTy, shiftResult, allI8Mask, rewriter.getBoolAttr(true));
  Value newPreg = rewriter.create<hivmave::VFCmpOp>(
      loc, i8MaskTy, hivmave::CmpType::NE, brcI8, brcZero, allI8Mask);

  // Constrain the layout to B8 for VectorLayout analysis.
  newPreg = hivmave::constrainVectorLayout(newPreg, hivmave::VecMemType::B8,
                                           rewriter);
  if (vecSize != util::VL)
    newPreg =
        rewriter.create<UnrealizedConversionCastOp>(loc, orgVectorTy, newPreg)
            .getResult(0);
  return newPreg;
}

/// True when lane zero of `mask` is statically known to be enabled and the
/// promotion contract's single-lane mask restriction is satisfied.
bool isSingletonStoreMask(Value mask) {
  auto pge = mask.getDefiningOp<hivmave::VFPgeOp>();
  return pge && pge.getPattern() == PgePattern::VL1;
}

/// Packs a B16/B32 predicate into the B8 representation used for predicate
/// block updates. Prefer an explicit vector layout; before layout analysis,
/// comparison operand width provides the same information for produced values.
static Value packSingletonPredicateToB8(OpBuilder &rewriter, Location loc,
                                        Value predicate) {
  auto predicateTy = cast<VectorType>(predicate.getType());
  std::optional<VecMemType> layout;
  if (auto vectorLayout =
          dyn_cast_or_null<VectorLayoutAttr>(predicateTy.getLayout()))
    if (auto mem = dyn_cast<VecMemTypeAttr>(vectorLayout.getMem()))
      layout = mem.getValue();

  std::optional<PregCastMode> castMode;
  if (layout == VecMemType::B16) {
    castMode = PregCastMode::PK_B16;
  } else if (layout == VecMemType::B32) {
    castMode = PregCastMode::PK4_B32;
  } else if (!layout) {
    if (auto cmp = predicate.getDefiningOp<hivmave::VFCmpOp>()) {
      unsigned bitWidth =
          cast<VectorType>(cmp.getLhs().getType()).getElementTypeBitWidth();
      if (bitWidth == 16)
        castMode = PregCastMode::PK_B16;
      else if (bitWidth == 32 || bitWidth == 64)
        castMode = PregCastMode::PK4_B32;
    }
  }

  if (!castMode)
    return predicate;
  return rewriter
      .create<hivmave::VFPregTypeCastOp>(loc, predicateTy.cloneWith({}),
                                         predicate, *castMode)
      .getResult();
}

/// Broadcast lane zero of a singleton store's mask or value to a full block.
static Value broadcastSingletonPredicate(OpBuilder &rewriter, Location loc,
                                         Value predicate, Value allMask) {
  auto pregTy = cast<VectorType>(allMask.getType());
  auto predicateTy = cast<VectorType>(predicate.getType());
  // A singleton consumes only lane zero of a known predicate.
  if (auto pge = predicate.getDefiningOp<VFPgeOp>()) {
    if (pge.getPattern() == PgePattern::VL1 ||
        pge.getPattern() == PgePattern::ALL)
      return allMask;
    if (pge.getPattern() == PgePattern::ALLF)
      return rewriter.create<VFPgeOp>(loc, pregTy, PgePattern::ALLF);
  }

  auto arg = dyn_cast<BlockArgument>(predicate);
  // A plain function argument has no AVE producer to materialize a full
  // predicate register. Keep the logical vector intact until lowering.
  if (arg && arg.getOwner()->isEntryBlock() &&
      isa<func::FuncOp>(arg.getOwner()->getParentOp()) &&
      predicateTy.getRank() == 1 && !predicateTy.getLayout())
    return rewriter.create<VFBroadcastVectorOp>(loc, pregTy, predicate, allMask,
                                                /*low=*/true);

  Value packed = packSingletonPredicateToB8(rewriter, loc, predicate);
  Value result = convertI1ToPreg(cast<VectorType>(packed.getType()), packed,
                                 Value(), rewriter, loc);
  if (result.getType() == pregTy)
    return result;
  return rewriter.create<UnrealizedConversionCastOp>(loc, pregTy, result)
      .getResult(0);
}

/// Returns `oldBlock` with the single bit at lane `laneOffset` replaced by
/// `storeVal`. Every other bit of the predicate block is preserved.
///
/// The one-hot lane predicate is built from two PLTs, and the splice itself is
/// a single PSEL. Shared by the per-store expansion and by loop promotion, so
/// both produce identical block updates.
Value buildPredicateBlockUpdate(OpBuilder &rewriter, Location loc,
                                Value oldBlock, Value storeVal,
                                Value laneOffset, Value allMask,
                                Value storeMask) {
  VectorType pregTy = VectorType::get({util::VL}, rewriter.getI1Type());
  Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  Value nextOffset = rewriter.create<arith::AddIOp>(loc, laneOffset, one);
  auto p1 = rewriter.create<hivmave::VFPltOp>(
      loc, pregTy, rewriter.getIndexType(), nextOffset);
  auto p2 = rewriter.create<hivmave::VFPltOp>(
      loc, pregTy, rewriter.getIndexType(), laneOffset);
  auto oneHot = rewriter.create<hivmave::PregXorOp>(
      loc, pregTy, MaskWidthAttr::get(rewriter.getContext(), MaskWidth::B8),
      p1->getResult(0), p2->getResult(0), allMask);

  // A singleton store consumes lane zero of its mask. Broadcast that bit and
  // gate the destination selector so an unknown false mask preserves the old
  // block. Known VL1 masks are omitted by callers because lane zero is true.
  Value selector = oneHot->getResult(0);
  if (storeMask) {
    Value maskAll =
        broadcastSingletonPredicate(rewriter, loc, storeMask, allMask);
    selector = rewriter
                   .create<hivmave::PregAndOp>(
                       loc, pregTy,
                       MaskWidthAttr::get(rewriter.getContext(), MaskWidth::B8),
                       oneHot->getResult(0), maskAll, allMask)
                   ->getResult(0);
  }

  Value valueAll =
      broadcastSingletonPredicate(rewriter, loc, storeVal, allMask);

  return rewriter
      .create<hivmave::PregSelOp>(
          loc, pregTy, MaskWidthAttr::get(rewriter.getContext(), MaskWidth::B8),
          valueAll, oldBlock, selector)
      ->getResult(0);
}

} // namespace mlir::hivmave::detail
