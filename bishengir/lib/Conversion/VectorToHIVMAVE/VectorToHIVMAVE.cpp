//===- VectorToHIVMAVE.cpp - convert vector op to ave op-------------------===//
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

#include "bishengir/Conversion/VectorToHIVMAVE/VectorToHIVMAVE.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVMAVE/Utils/Utils.h"
#include "bishengir/Dialect/HIVMRegbaseIntrins/Utils/RegbaseUtils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <cstddef>
#include <utility>

#define DEBUG_TYPE "convert-vector-to-hivmave"
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")

namespace mlir {
#define GEN_PASS_DEF_CONVERTVECTORTOHIVMAVE
#include "bishengir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace hivm;
using namespace mlir::hivmave;

template <typename SourceOp, typename VFAlignedOp, typename... Args>
static FailureOr<Value> buildHIVMVFLdOrSTOp(SourceOp op,
                                            PatternRewriter &rewriter,
                                            Location loc, Args &&...args) {
  auto moduleOp = op->template getParentOfType<mlir::ModuleOp>();
  bool supportsRegBaseVector =
      hacc::utils::supportsRegBaseVectorLowering(moduleOp);
  if constexpr (std::is_same_v<SourceOp, vector::LoadOp> ||
                std::is_same_v<SourceOp, vector::MaskedLoadOp>) {
    mlir::Type resTy = op.getResult().getType();
    auto loadRes =
        rewriter.create<VFAlignedOp>(loc, resTy, std::forward<Args>(args)...);
    if (supportsRegBaseVector &&
        !isLoadStoreIndexAligned(op.getBase(), op.getIndices())) {
      loadRes->setAttr(UnalignedAttr::name,
                       UnalignedAttr::get(rewriter.getContext()));
    }
    return loadRes.getResult(0);
  } else if constexpr (std::is_same_v<SourceOp, vector::MaskedStoreOp> ||
                       std::is_same_v<SourceOp, vector::StoreOp>) {
    auto storeRes =
        rewriter.create<VFAlignedOp>(loc, std::forward<Args>(args)...);
    if (supportsRegBaseVector &&
        !isLoadStoreIndexAligned(op.getBase(), op.getIndices())) {
      storeRes->setAttr(UnalignedAttr::name,
                        UnalignedAttr::get(rewriter.getContext()));
    }
    return storeRes.getVal();
  }
  llvm::report_fatal_error("unknown SourceOp");
}

// Convert Vector::LoadOp to hivm::VFLoadOp
struct LoadOpRewritePattern : public OpRewritePattern<vector::LoadOp> {
public:
  using OpRewritePattern<vector::LoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::LoadOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto base = op.getBase();
    auto indices = op.getIndices();

    FailureOr<Value> loadRes =
        buildHIVMVFLdOrSTOp<vector::LoadOp, hivmave::VFLoadOp>(
            op, rewriter, loc, base, indices);
    if (failed(loadRes)) {
      return rewriter.notifyMatchFailure(op, "failed to get legalized op");
    }
    rewriter.replaceOp(op, loadRes.value());

    return success();
  }
};

// Convert Vector StoreOp into Hivm dialect
struct MaskedStoreOpPattern : public OpRewritePattern<vector::MaskedStoreOp> {
  using OpRewritePattern<vector::MaskedStoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::MaskedStoreOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto base = op.getBase();
    auto indices = op.getIndices();
    auto mask = op.getMask();
    auto val = op.getValueToStore();

    FailureOr<Value> storeRes =
        buildHIVMVFLdOrSTOp<vector::MaskedStoreOp, hivmave::VFMaskedStoreOp>(
            op, rewriter, loc, base, indices, mask, val);
    if (failed(storeRes)) {
      return rewriter.notifyMatchFailure(op, "failed to get legalized op");
    }
    rewriter.eraseOp(op);

    return success();
  }
};

struct MaskedLoadOpPattern : public OpRewritePattern<vector::MaskedLoadOp> {
  using OpRewritePattern<vector::MaskedLoadOp>::OpRewritePattern;

  // Convert vector MaskedLoad into load + select.
  LogicalResult matchAndRewrite(vector::MaskedLoadOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto base = op.getBase();
    auto indices = op.getIndices();
    auto mask = op.getMask();
    auto passThru = op.getPassThru();
    auto resType = op.getResult().getType();

    FailureOr<Value> loadRes =
        buildHIVMVFLdOrSTOp<vector::MaskedLoadOp, hivmave::VFLoadOp>(
            op, rewriter, loc, base, indices);
    if (failed(loadRes)) {
      return rewriter.notifyMatchFailure(op, "failed to get legalized op");
    }

    // Reachability alone does not prove that every demanded lane is loaded.
    // Identical masks guarantee coverage; otherwise preserve the passthrough
    // select until coverage between different masks can be proved.
    bool maskReuseable = hivmave::findReuseableMask(op, rewriter) == mask;
    if (maskReuseable) {
      // If the mask in MaskedLoadOp could be reused to one masked op or more,
      // then load all data without mask to reduce the select instruction
      rewriter.replaceOp(op, loadRes.value());
    } else {
      auto selectOp = rewriter.create<hivmave::VFSelectOp>(
          loc, resType, mask, loadRes.value(), passThru);
      rewriter.replaceOp(op, selectOp.getResult());
    }

    return success();
  }
};

struct StoreOpPattern : public OpRewritePattern<vector::StoreOp> {
  using OpRewritePattern<vector::StoreOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::StoreOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto base = op.getBase();
    auto indices = op.getIndices();
    auto val = op.getValueToStore();

    if (!mlir::isa<VectorType>(val.getType())) {
      emitError(loc, "value to store must be a vector");
      return failure();
    }

    // assert the mask is a 1-D vector.
    if (val.getType().getShape().size() != 1) {
      emitError(loc, "mask should be a 1-D vector.");
      return failure();
    }

    // TODO: Support more pattern.
    auto shapeSize = mlir::cast<VectorType>(val.getType()).getShape()[0];
    auto pgePatternAttr = getPgePatternAttr(rewriter, shapeSize, shapeSize);
    // TODO: Maybe use PLT?
    if (failed(pgePatternAttr)) {
      return rewriter.notifyMatchFailure(op,
                                         "failed  to legalize vector::StoreOp");
    }

    auto resultMaskType =
        VectorType::get(SmallVector<int64_t>{val.getType().getShape()[0]},
                        rewriter.getI1Type());

    auto pgeOp = rewriter.create<hivmave::VFPgeOp>(loc, resultMaskType,
                                                   pgePatternAttr.value());

    FailureOr<Value> storeRes =
        buildHIVMVFLdOrSTOp<vector::StoreOp, hivmave::VFMaskedStoreOp>(
            op, rewriter, loc, base, indices, pgeOp, val);
    if (failed(storeRes)) {
      return rewriter.notifyMatchFailure(op, "failed to get legalized op");
    }
    rewriter.eraseOp(op);

    return success();
  }
};

// Shape casts preserve the flattened mask bits and may only change shape.
static Value unwrapMaskShapeCasts(Value mask, VectorType maskType) {
  if (!mask || !maskType)
    return {};
  while (auto castOp = mask.getDefiningOp<vector::ShapeCastOp>()) {
    auto srcType = dyn_cast<VectorType>(castOp.getSource().getType());
    if (!srcType || srcType.getNumElements() != maskType.getNumElements())
      return {};
    mask = castOp.getSource();
  }
  return mask;
}

// Return empty bounds when the mask cannot be recovered or mapped.
static SmallVector<int64_t>
restoreSourceMaskBounds(AffineMap permutationMap,
                        ArrayRef<int64_t> maskBounds) {
  SmallVector<bool> usedDims(permutationMap.getNumDims(), false);
  for (AffineExpr result : permutationMap.getResults())
    if (auto dim = dyn_cast<AffineDimExpr>(result))
      usedDims[dim.getPosition()] = true;
  SmallVector<int64_t> bounds(permutationMap.getNumDims(), 1);
  unsigned maskDim = 0;
  for (unsigned sourceDim = 0; sourceDim < usedDims.size(); ++sourceDim) {
    if (!usedDims[sourceDim])
      continue;
    if (maskDim >= maskBounds.size())
      return {};
    bounds[sourceDim] = maskBounds[maskDim++];
  }
  if (maskDim != maskBounds.size())
    return {};
  return bounds;
}

// Recover the rectangle in the producer's own shape.
static SmallVector<int64_t> getMaskBoundsInProducerShape(
    Value mask, llvm::function_ref<std::optional<int64_t>(Value)> getBound) {
  SmallVector<int64_t> bounds;
  if (auto constMask = mask.getDefiningOp<vector::ConstantMaskOp>()) {
    for (Attribute dimSize : constMask.getMaskDimSizes())
      bounds.push_back(cast<IntegerAttr>(dimSize).getInt());
  } else if (auto createMask = mask.getDefiningOp<vector::CreateMaskOp>()) {
    for (auto [operand, size] :
         llvm::zip(createMask.getOperands(), createMask.getType().getShape())) {
      auto bound = getBound(operand);
      if (!bound)
        return {};
      bounds.push_back(std::clamp<int64_t>(*bound, 0, size));
    }
  }
  return bounds;
}

// Preserve the enabled positions when reshaping a rectangular mask. Return
// empty bounds if the result cannot be represented as a rectangle exactly.
static SmallVector<int64_t> reshapeMaskBounds(ArrayRef<int64_t> bounds,
                                              ArrayRef<int64_t> originalShape,
                                              ArrayRef<int64_t> targetShape) {
  // An empty rectangle remains empty under every shape cast.
  if (llvm::is_contained(bounds, 0))
    return SmallVector<int64_t>(targetShape.size(), 0);

  // Once multiple coordinates are enabled, all inner dimensions must be
  // full to form a contiguous prefix. For example, [2, 8] in 4x16 has holes.
  int64_t enabledLanes = 1;
  for (auto [bound, size] : llvm::zip(bounds, originalShape)) {
    if (enabledLanes > 1 && bound != size)
      return {};
    enabledLanes *= bound;
  }

  SmallVector<int64_t> reshapedBounds(targetShape.size(), 0);
  int64_t innerExtent = 1;
  for (int64_t dim = static_cast<int64_t>(targetShape.size()); dim-- > 0;) {
    // A prefix ending within a later row is not a rectangle in this shape.
    if (enabledLanes > innerExtent && enabledLanes % innerExtent != 0)
      return {};
    reshapedBounds[dim] = std::min<int64_t>(
        llvm::divideCeil(enabledLanes, innerExtent), targetShape[dim]);
    innerExtent *= targetShape[dim];
  }
  return reshapedBounds;
}

static SmallVector<int64_t>
getMaskBoundsInSourceShape(Value mask, VectorType maskType,
                           AffineMap permutationMap) {
  if (!mask || !maskType || maskType.isScalable())
    return {};
  mask = unwrapMaskShapeCasts(mask, maskType);
  if (!mask)
    return {};
  auto producerType = dyn_cast<VectorType>(mask.getType());
  if (!producerType || producerType.isScalable() ||
      producerType.getNumElements() != maskType.getNumElements())
    return {};

  auto bounds =
      getMaskBoundsInProducerShape(mask, hivmave::getConstantIntValue);
  if (bounds.empty())
    return {};
  if (producerType != maskType) {
    bounds =
        reshapeMaskBounds(bounds, producerType.getShape(), maskType.getShape());
    if (bounds.empty())
      return {};
  }
  return restoreSourceMaskBounds(permutationMap, bounds);
}

// Check the map order, unit-source expansion and source contiguity before
// selecting a load distribution. Actual broadcasts are allowed here; the
// classifier checks whether a distribution can implement their repetition.
static bool isUnitDimBroadcastPermutation(AffineMap permMap,
                                          ArrayRef<int64_t> vectorShape,
                                          MemRefType srcType,
                                          ArrayRef<int64_t> maskBounds,
                                          bool allowMaskedUnitDimExpansion) {
  ArrayRef<int64_t> srcShape = srcType.getShape();
  if (permMap.getNumSymbols() != 0 ||
      permMap.getNumResults() != vectorShape.size() ||
      permMap.getNumDims() != srcShape.size()) {
    return false;
  }

  int64_t lastSeenDim = -1;
  // (source dim, vector position) of every real source dimension
  SmallVector<std::pair<int64_t, unsigned>> realDims;
  const auto &results = permMap.getResults();
  for (unsigned idx = 0; idx < permMap.getNumResults(); ++idx) {
    const auto &res = results[idx];
    // Check that all real (extent > 1 or dynamic) source dimensions are read
    // in the natural order, that is the map does not rearrange anything.
    // Source dimensions with extent 1 are skipped
    if (auto dimExpr = dyn_cast<AffineDimExpr>(res)) {
      int64_t dim = dimExpr.getPosition();
      if (!ShapedType::isDynamic(srcShape[dim]) && srcShape[dim] == 1) {
        // A unit source dimension is only skippable if the vector does not
        // step over it either, otherwise the read strides through memory
        if (vectorShape[idx] != 1) {
          if (!allowMaskedUnitDimExpansion ||
              dim >= static_cast<int64_t>(maskBounds.size()) ||
              maskBounds[dim] != 1)
            return false;
        }
        continue;
      }
      if (dim <= lastSeenDim) {
        // reordered (or repeated) relative to source order
        return false;
      }
      lastSeenDim = dim;
      realDims.push_back({dim, idx});
      continue;
    }
    // Broadcast dimensions may have any size. The classifier checks whether
    // their repetition matches a supported load distribution.
    auto constExpr = dyn_cast<AffineConstantExpr>(res);
    if (!constExpr) {
      return false;
    }
  }

  // Check that the real source dimensions form one dense row-major block,
  // so that a plain load really reads them.
  SmallVector<int64_t> strides;
  int64_t offset;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  if (failed(getStridesAndOffset(srcType, strides, offset))) {
#else
  if (failed(srcType.getStridesAndOffset(strides, offset))) {
#endif
    return false;
  }
  int64_t expectedStride = 1;
  for (auto [idx, dimAndPos] : llvm::enumerate(llvm::reverse(realDims))) {
    auto [dim, vecPos] = dimAndPos;
    if (strides[dim] != expectedStride) {
      return false;
    }
    // Only the outermost real dimension may be read partially; every inner
    // one must be read in full, or consecutive rows leave gaps
    if (idx + 1 < realDims.size()) {
      if (ShapedType::isDynamic(srcShape[dim]) ||
          vectorShape[vecPos] != srcShape[dim]) {
        return false;
      }
      expectedStride *= srcShape[dim];
    }
  }
  return true;
}

static constexpr llvm::StringLiteral kPermutedReadNotGatheredMsg =
    "non-identity permutation transfer_read must be lowered to a gather, not "
    "a plain load";

static constexpr llvm::StringLiteral kWidePaddingSelectMsg =
    "masked transfer_read with a rank>1 mask needs a padding select, which has "
    "no AVE lowering for element types wider than 32 bits";

/// True when `TransferReadOpPattern` will materialize a padding splat and a
/// select for `readOp`'s mask.
///
/// A mask that `-normalize-vector` flattened and then cast back to the read's
/// shape carries no more information than its rank-1 source, and that source
/// already matches the flattened lane order, so it follows the rank-1 contract
/// instead (the mask is propagated to the consuming ops by
/// arith-vector-mask-analyze).  What is left is a rank>1 mask with no such
/// cast, which in practice means a mask with no defining op at all -- a
/// `vector<...xi1>` block argument.  Every rank>1 mask *produced by an op* is
/// handled earlier: a multi-dim `vector.constant_mask` is rewritten to a
/// rank-1 `ave.hir.pge` (or rejected when its active region is not a prefix),
/// and a multi-dim `vector.create_mask` is rejected outright.  Those rewrites
/// only win the race because the mask op precedes the read in program order --
/// `applyPartialConversion` gives no ordering guarantee -- and a block argument
/// is not an op, so no pattern ever converts it.
static bool transferReadNeedsPaddingSelect(vector::TransferReadOp readOp) {
  Value mask = readOp.getMask();
  if (!mask)
    return false;
  auto maskVecType = dyn_cast<VectorType>(mask.getType());
  if (!maskVecType || maskVecType.getRank() == 1)
    return false;
  // Walk the whole definition chain rather than probing a single level.  The
  // `vector::ShapeCastOp` that flattening leaves behind is itself illegal in
  // this conversion, so `ShapeCastOpPattern` may already have replaced it with
  // an `UnrealizedConversionCastOp` by the time this runs.  Looking only for a
  // `ShapeCastOp` would then miss the rank-1 source and flip the answer, which
  // would also split it from the pass's up-front check -- that one runs before
  // the conversion, while this runs during it.  `annotation.mark` sits on the
  // mask in real input and has to be transparent here too.
  Value unwrapped = mask;
  while (Operation *def = unwrapped.getDefiningOp()) {
    if (auto sc = dyn_cast<vector::ShapeCastOp>(def)) {
      unwrapped = sc.getSource();
      continue;
    }
    if (auto uc = dyn_cast<UnrealizedConversionCastOp>(def);
        uc && uc->getNumOperands() == 1) {
      unwrapped = uc->getOperand(0);
      continue;
    }
    if (def->getName().getStringRef() == "annotation.mark" &&
        def->getNumOperands() == 1) {
      unwrapped = def->getOperand(0);
      continue;
    }
    break;
  }
  if (auto srcVecType = dyn_cast<VectorType>(unwrapped.getType()))
    if (srcVecType.getRank() == 1)
      return false;
  return true;
}

/// Whether the padding splat and select that `transferReadNeedsPaddingSelect`
/// asks for can actually be lowered.
///
/// `HIVMBroadCastScalarOpLowering` only covers 8/16/32-bit elements, and the
/// `vsel` instruction is defined for b16/b32 sources only (i1 goes through
/// predicate logic instead).  A wider element type leaves both ops in the IR
/// un-lowered, which fails much later at LLVM translation -- the exact failure
/// mode that made 122 test_quantile cases fail before the i1 branch existed.
///
/// TODO: an unobservable padding needs no select at all, which would let these
/// reads through instead of rejecting them.  Proving it unobservable means
/// showing every consumer of the result reads only the active lanes (the
/// repro's `maskedstore` with the same mask does), which needs a cross-op
/// analysis rather than the local check here.
static bool canLowerPaddingSelect(vector::TransferReadOp readOp) {
  Type elemType = readOp.getVectorType().getElementType();
  return elemType.getIntOrFloatBitWidth() <= 32;
}

// Non-identity permutations must already be lowered to a gather by
// TransferReadToGatheringLoadPattern, or TransferReadOpPattern silently emits
// a wrong-address plain load.
// Exempt: single-element vectors/sources (nothing to reorder),
// unit-dim-broadcast maps like (d0) -> (0, d0), and actual broadcasts whose
// layout is checked separately by the load-distribution classifier.
static bool isPlainLoadableTransferRead(vector::TransferReadOp readOp) {
  auto srcType = dyn_cast<MemRefType>(readOp.getSource().getType());
  if (!srcType) {
    return true;
  }
  VectorType vecType = readOp.getVectorType();
  AffineMap permMap = readOp.getPermutationMap();
  bool singleElementSource =
      srcType.hasStaticShape() && srcType.getNumElements() == 1;
  if (permMap.isIdentity() || vecType.getNumElements() <= 1 ||
      singleElementSource)
    return true;
  auto maskBounds = getMaskBoundsInSourceShape(readOp.getMask(),
                                               readOp.getMaskType(), permMap);
  Value maskProducer =
      unwrapMaskShapeCasts(readOp.getMask(), readOp.getMaskType());
  // Preserve the existing constant_mask exception, but do not extend it to
  // create_mask: an unmasked load cannot implement masked unit-dimension
  // expansion, including its padding and result layout. Other create_mask
  // reads still use the regular plain-load legality checks.
  bool allowMaskedUnitDimExpansion =
      !maskProducer || !maskProducer.getDefiningOp<vector::CreateMaskOp>();
  return isUnitDimBroadcastPermutation(permMap, vecType.getShape(), srcType,
                                       maskBounds, allowMaskedUnitDimExpansion);
}

static bool isBroadcastRange(ArrayRef<int64_t> shape, ArrayRef<int64_t> strides,
                             int64_t begin, int64_t end) {
  for (int64_t dim = begin; dim < end; ++dim)
    if (shape[dim] > 1 && strides[dim] != 0)
      return false;
  return true;
}

static bool isContiguousRange(ArrayRef<int64_t> shape,
                              ArrayRef<int64_t> strides, int64_t begin,
                              int64_t end) {
  int64_t expectedStride = 1;
  for (int64_t dim = end - 1; dim >= begin; --dim) {
    if (shape[dim] > 1 && strides[dim] != expectedStride)
      return false;
    if (llvm::MulOverflow(expectedStride, shape[dim], expectedStride))
      return false;
  }
  return true;
}

static FailureOr<hivmave::LoadDist>
classifyTransferReadDist(vector::TransferReadOp readOp) {
  auto srcType = cast<MemRefType>(readOp.getSource().getType());
  VectorType vecType = readOp.getVectorType();
  AffineMap map = readOp.getPermutationMap();
  auto fail = [&](StringRef reason) -> FailureOr<hivmave::LoadDist> {
    LLVM_DEBUG(DBGS() << "classifyTransferReadDist failed: " << reason
                      << "; transfer_read: " << readOp << "\n");
    return failure();
  };

  if (vecType.isScalable())
    return fail("scalable vectors are unsupported");

  ArrayRef<int64_t> shape = vecType.getShape();
  int64_t rank = vecType.getRank();
  bool singleton = vecType.getNumElements() == 1 ||
                   (srcType.hasStaticShape() && srcType.getNumElements() == 1);
  SmallVector<int64_t> sourceStrides;
  int64_t sourceOffset;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  if (failed(getStridesAndOffset(srcType, sourceStrides, sourceOffset)))
#else
  if (failed(srcType.getStridesAndOffset(sourceStrides, sourceOffset)))
#endif
    return fail("source memref layout cannot be represented as strided layout");
  (void)sourceOffset;
  SmallVector<int64_t> vectorStrides;
  vectorStrides.reserve(rank);
  for (AffineExpr expr : map.getResults()) {
    if (auto dimExpr = dyn_cast<AffineDimExpr>(expr))
      vectorStrides.push_back(sourceStrides[dimExpr.getPosition()]);
    else
      vectorStrides.push_back(0);
  }

  int64_t dataWidth = srcType.getElementTypeBitWidth();
  if (singleton || isBroadcastRange(shape, vectorStrides, 0, rank)) {
    switch (dataWidth) {
    case 8:
      return hivmave::LoadDist::BRC_B8;
    case 16:
      return hivmave::LoadDist::BRC_B16;
    case 32:
      return hivmave::LoadDist::BRC_B32;
    case 64:
      return hivmave::LoadDist::BRC_B64;
    default:
      if (singleton)
        return hivmave::LoadDist::NORM;
      return fail("unsupported element width for broadcast load");
    }
  }

  if (isContiguousRange(shape, vectorStrides, 0, rank))
    return hivmave::LoadDist::NORM;

  if (dataWidth < 8 || dataWidth % 8 != 0 || (util::BL * 8) % dataWidth != 0)
    return fail("element width cannot be divided into a hardware block");
  int64_t blockElements = util::BL * 8 / dataWidth;
  int64_t totalElements = vecType.getNumElements();
  if (totalElements % blockElements != 0 ||
      totalElements / blockElements >
          static_cast<int64_t>(util::BLOCK_NUM_PER_VL))
    return fail("vector size is not supported by block load distributions");

  int64_t suffixElements = 1;
  for (int64_t cut = rank - 1; cut >= 0; --cut) {
    if (llvm::MulOverflow(suffixElements, shape[cut], suffixElements))
      return fail("vector shape overflows while computing block dimensions");
    if (suffixElements > blockElements)
      break;
    if (suffixElements != blockElements)
      continue;

    if (isContiguousRange(shape, vectorStrides, 0, cut) &&
        isBroadcastRange(shape, vectorStrides, cut, rank)) {
      if (dataWidth == 16)
        return hivmave::LoadDist::E2B_B16;
      if (dataWidth == 32)
        return hivmave::LoadDist::E2B_B32;
    }
    if (isBroadcastRange(shape, vectorStrides, 0, cut) &&
        isContiguousRange(shape, vectorStrides, cut, rank))
      return hivmave::LoadDist::BLK;
  }
  return fail("layout does not match BRC, NORM, E2B, or BLK");
}

static constexpr llvm::StringLiteral kMaskedBlockLoadMsg =
    "E2B/BLK transfer_read does not support a mask";

struct TransferReadOpPattern : public OpRewritePattern<vector::TransferReadOp> {
  using OpRewritePattern<vector::TransferReadOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::TransferReadOp readOp,
                                PatternRewriter &rewriter) const override {
    auto loc = readOp.getLoc();
    auto source = readOp.getSource();
    MemRefType srcType = cast<MemRefType>(source.getType());
    Type elementType = srcType.getElementType();
    VectorType vecType = readOp.getVectorType();
    VectorType resVecType = vecType;
    if (vecType.getShape().size() != 1)
      resVecType = VectorType::get(
          SmallVector<int64_t>{vecType.getNumElements()}, elementType);

    FailureOr<hivmave::LoadDist> dist = classifyTransferReadDist(readOp);
    if (failed(dist))
      return readOp.emitError(
          "unsupported transfer_read: expected BRC/NORM/E2B/BLK layout");
    bool blockLoad = *dist == hivmave::LoadDist::E2B_B16 ||
                     *dist == hivmave::LoadDist::E2B_B32 ||
                     *dist == hivmave::LoadDist::BLK;
    if (blockLoad && readOp.getMask())
      return readOp.emitOpError(kMaskedBlockLoadMsg);

    // Check the alignment required by the selected load distribution.
    bool unaligned = false;
    auto moduleOp = readOp->getParentOfType<mlir::ModuleOp>();
    if (hacc::utils::supportsRegBaseVectorLowering(moduleOp)) {
      uint32_t requiredAlignBytes =
          hivm::getHWAlignBytes(srcType.getMemorySpace());
      if (*dist == hivmave::LoadDist::E2B_B16)
        requiredAlignBytes = util::VL / 16;
      else if (*dist == hivmave::LoadDist::E2B_B32)
        requiredAlignBytes = util::VL / 8;

      if (!isLoadStoreIndexAligned(source, readOp.getIndices(),
                                   requiredAlignBytes)) {
        if (blockLoad)
          return readOp.emitError() << hivmave::stringifyLoadDist(*dist)
                                    << " load source address is not aligned to "
                                    << requiredAlignBytes << " bytes";
        unaligned = true;
      }
    }

    hivmave::VFLoadOp loadOp = rewriter.create<hivmave::VFLoadOp>(
        loc, resVecType, source, readOp.getIndices());
    loadOp.setPattern(*dist);
    if (unaligned)
      loadOp->setAttr(UnalignedAttr::name,
                      UnalignedAttr::get(rewriter.getContext()));
    Value result = loadOp.getResult(0);

    // A multi-dim `vector.transfer_read` mask (new with the Issue #588
    // multi-dim read support) must leave the inactive lanes at the padding
    // value: `ave.hir.vload` has no masking, so select between the loaded
    // data and a padding splat.  Rank-1 masks keep the pre-existing backend
    // contract instead: the mask is propagated to the consuming ops by
    // arith-vector-mask-analyze, so no select is inserted for them.
    //
    // `transferReadNeedsPaddingSelect` documents which masks land here; reads
    // whose element type has no lowering for the splat and the select are
    // rejected up front in the pass, so this point is only reached for types
    // that can be lowered.
    if (Value mask = readOp.getMask()) {
      if (transferReadNeedsPaddingSelect(readOp)) {
        auto maskVecType = cast<VectorType>(mask.getType());
        // Flatten the mask to match `resVecType`.
        VectorType flatMaskType =
            VectorType::get(SmallVector<int64_t>{maskVecType.getNumElements()},
                            rewriter.getI1Type());
        mask = rewriter.create<vector::ShapeCastOp>(loc, flatMaskType, mask);

        Value padding = readOp.getPadding();
        Value paddingVec;
        if (auto constPad = padding.getDefiningOp<arith::ConstantOp>()) {
          paddingVec = rewriter.create<arith::ConstantOp>(
              loc, resVecType,
              DenseElementsAttr::get(resVecType, constPad.getValueAttr()));
        } else {
          paddingVec = rewriter.create<hivmave::VFBroadcastScalarOp>(
              loc, resVecType, padding);
        }

        result = rewriter.create<hivmave::VFSelectOp>(loc, resVecType, mask,
                                                      result, paddingVec);
      }
    }

    if (resVecType != vecType) {
      Operation *op =
          rewriter.create<vector::ShapeCastOp>(loc, vecType, result);
      rewriter.replaceOp(readOp, op);
      return success();
    }
    rewriter.replaceOp(readOp, result);
    return success();
  }
};

// A call-site tag describes only one invocation. A local constant, including
// either nonnegative constant operand of minui, bounds every invocation.
static std::optional<int64_t> getStoreMaskUpperBound(Value count) {
  if (auto min = count.getDefiningOp<arith::MinUIOp>()) {
    std::optional<int64_t> upper;
    for (Value operand : min.getOperands())
      if (auto cst = mlir::getConstantIntValue(operand);
          cst && *cst >= 0 && (!upper || *cst < *upper))
        upper = cst;
    return upper;
  }
  return mlir::getConstantIntValue(count);
}

// The returned end bounds all active flat lanes, including holes in a
// rectangular mask. A shape cast preserves that bound.
static std::optional<int64_t> getStaticStoreMaskEnd(Value mask) {
  if (!mask)
    return std::nullopt;
  while (Operation *def = mask.getDefiningOp()) {
    if (def->getNumOperands() != 1 ||
        !(isa<vector::ShapeCastOp, UnrealizedConversionCastOp>(def) ||
          def->getName().getStringRef() == "annotation.mark"))
      break;
    auto source = dyn_cast<VectorType>(def->getOperand(0).getType());
    if (!source || !source.getElementType().isInteger(1) ||
        source.getNumElements() !=
            cast<VectorType>(mask.getType()).getNumElements())
      break;
    mask = def->getOperand(0);
  }
  if (auto pge = mask.getDefiningOp<VFPgeOp>()) {
    if (pge.getPattern() == PgePattern::H && getBitWidthFromAttr(pge) == -1)
      return std::nullopt;
    return getNumfromPgePattern(pge);
  }
  DenseIntElementsAttr bits;
  if (matchPattern(mask, m_Constant(&bits))) {
    int64_t end = 0;
    for (auto [lane, active] : llvm::enumerate(bits.getValues<bool>()))
      if (active)
        end = lane + 1;
    return end;
  }
  if (auto plt = mask.getDefiningOp<VFPltOp>()) {
    auto bound = getStoreMaskUpperBound(plt.getTrueShape());
    return bound && *bound >= 0 ? bound : std::nullopt;
  }
  auto bounds = getMaskBoundsInProducerShape(mask, getStoreMaskUpperBound);
  if (bounds.empty())
    return std::nullopt;
  int64_t last = 0;
  for (auto [extent, bound] :
       llvm::zip(cast<VectorType>(mask.getType()).getShape(), bounds)) {
    if (bound == 0)
      return 0;
    last = last * extent + bound - 1;
  }
  return last + 1;
}

static void replaceWithBlockStridedStore(vector::TransferWriteOp write,
                                         Value data, Value mask, int64_t stride,
                                         PatternRewriter &rewriter) {
  Value strideValue;
  if (ShapedType::isDynamic(stride)) {
    auto metadata = rewriter.create<memref::ExtractStridedMetadataOp>(
        write.getLoc(), write.getSource());
    strideValue = metadata.getStrides().front();
  } else {
    strideValue =
        rewriter.create<arith::ConstantIndexOp>(write.getLoc(), stride);
  }
  assert(strideValue && "expected a valid stride value");
  auto store = rewriter.replaceOpWithNewOp<hivmave::VFStoreWithStrideOp>(
      write, write.getSource(), write.getIndices(), strideValue, mask, data);
  LLVM_DEBUG(DBGS() << "transfer write ave op: " << store << "\n");
}

// The strides of a transfer are in elements, relative to its original indexed
// base. A packed store only works when consecutive register lanes are also
// consecutive in memory.
static std::optional<LogicalResult>
lowerStridedTransferWrite(vector::TransferWriteOp write, Value flatData,
                          PatternRewriter &rewriter) {
  auto type = write.getVectorType();
  auto memref = cast<MemRefType>(write.getSource().getType());
  unsigned bits = type.getElementTypeBitWidth();
  auto space = memref.getMemorySpace();
  auto numericSpace = dyn_cast_or_null<IntegerAttr>(space);
  bool inUB =
      hivm::getOptionalHIVMAddressSpace(memref) == hivm::AddressSpace::UB ||
      (numericSpace &&
       numericSpace.getInt() == static_cast<int64_t>(hivm::AddressSpace::UB));
  if (!inUB || (bits != 16 && bits != 32) ||
      !memref.getElementType().isIntOrFloat() ||
      (bits == 16 &&
       !hacc::utils::isAscend960(write->getParentOfType<ModuleOp>())) ||
      type.isScalable() ||
      type.getNumElements() != hivm::util::VL_BITS / bits ||
      !write.getPermutationMap().isMinorIdentity() || write.hasOutOfBoundsDim())
    return std::nullopt;

  SmallVector<int64_t> physicalStrides;
  int64_t offset;
  if (failed(utils::getStridesAndOffsetCompat(memref, physicalStrides, offset)))
    return std::nullopt;
  auto shape = type.getShape();
  ArrayRef<int64_t> strides =
      ArrayRef<int64_t>(physicalStrides).take_back(type.getRank());
  for (auto [extent, stride] : llvm::zip(shape, strides))
    if (extent > 1 && ShapedType::isDynamic(stride))
      return std::nullopt;

  int64_t packedLanes = 1;
  for (int64_t dim = type.getRank() - 1; dim >= 0; --dim) {
    if (shape[dim] > 1 && strides[dim] != packedLanes)
      break;
    packedLanes *= shape[dim];
  }
  if (packedLanes == type.getNumElements())
    return std::nullopt;
  // All active lanes before the first physical gap keep their packed addresses.
  if (auto end = getStaticStoreMaskEnd(write.getMask())) {
    if (*end == 0) {
      rewriter.eraseOp(write);
      return success();
    }
    if (*end <= packedLanes)
      return std::nullopt;
  }

  Location loc = write.getLoc();
  auto indicesType =
      VectorType::get({type.getNumElements()}, rewriter.getIntegerType(bits));
  Value mask = write.getMask();
  auto maskType = indicesType.clone(rewriter.getI1Type());
  if (!mask)
    mask = hivmave::createMaskByPGE(indicesType, rewriter, loc);
  else if (mask.getType() != maskType)
    mask = rewriter.create<vector::ShapeCastOp>(loc, maskType, mask);

  // A native block store has a full-register predicate, one bit per element.
  // Its pitch is measured in blocks, independent of the scatter index range.
  const int64_t blockLanes = hivm::util::vectorBlockSizeBit / bits;
  if (shape.back() == blockLanes &&
      isContiguousRange(shape, strides, 1, type.getRank()) &&
      physicalStrides.front() > 0 &&
      physicalStrides.front() % blockLanes == 0 &&
      llvm::isUInt<16>(physicalStrides.front() / blockLanes) &&
      utils::isTransferWriteSuitForStoreWithStride(write)) {
    replaceWithBlockStridedStore(write, flatData, mask, physicalStrides.front(),
                                 rewriter);
    return success();
  }

  // Check the span before narrowing a stride or a gap to the hardware index
  // type. Strides on unit dimensions cannot affect any lane's address.
  const int64_t maxOffset = llvm::maxUIntN(bits);
  int64_t span = 0;
  for (int64_t dim = type.getRank() - 1; dim >= 0; --dim) {
    if (shape[dim] == 1)
      continue;
    if (strides[dim] <= span)
      return write.emitOpError("strided UB store requires positive, "
                               "nonoverlapping row-major strides");
    if (strides[dim] > (maxOffset - span) / (shape[dim] - 1))
      return write.emitOpError(
                 "strided UB store element offset exceeds the unsigned ")
             << bits << "-bit scatter index";
    span += strides[dim] * (shape[dim] - 1);
  }

  auto scalar = [&](int64_t value) -> Value {
    return rewriter.create<arith::ConstantIntOp>(loc, value, bits);
  };
  Value lanes = rewriter.create<hivmave::VFVCIOp>(loc, indicesType, scalar(0),
                                                  hivmave::VCIType::INCREASE);
  Value offsets = lanes;
  int64_t innerLanes = 1, expectedStride = 1;
  for (int64_t dim = type.getRank() - 1; dim >= 0; --dim) {
    if (shape[dim] == 1)
      continue;
    int64_t stride = strides[dim];
    if (innerLanes == 1 && stride != 1) {
      offsets = rewriter.create<hivmave::VFMulsOp>(loc, indicesType, lanes,
                                                   scalar(stride), mask);
    } else if (stride != expectedStride) {
      // A full register has a power-of-two lane count, so each suffix
      // spans a power-of-two number of lanes.
      Value isSigned = rewriter.create<arith::ConstantIntOp>(loc, false, 1);
      Value groups = rewriter.create<hivmave::VFShrsOp>(
          loc, indicesType, lanes, scalar(llvm::Log2_64(innerLanes)), mask,
          isSigned);
      Value adjustment = rewriter.create<hivmave::VFMulsOp>(
          loc, indicesType, groups, scalar(stride - expectedStride), mask);
      offsets = rewriter.create<hivmave::VFAddOp>(loc, indicesType, offsets,
                                                  adjustment, mask);
    }
    innerLanes *= shape[dim];
    expectedStride = stride * shape[dim];
  }
  rewriter.replaceOpWithNewOp<hivmave::VFScatterOp>(
      write, write.getSource(), write.getIndices(), offsets, mask, flatData);
  return success();
}

struct TransferWriteOpPattern
    : public OpRewritePattern<vector::TransferWriteOp> {
  using OpRewritePattern<vector::TransferWriteOp>::OpRewritePattern;

  bool transferWriteWithStride(vector::TransferWriteOp writeOp,
                               PatternRewriter &rewriter, Value mask,
                               Value vector) const {
    if (!utils::isTransferWriteSuitForStoreWithStride(writeOp)) {
      return false;
    }
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
    auto memrefTy = mlir::dyn_cast<MemRefType>(writeOp.getSource().getType());
    auto [strides, offset] = getStridesAndOffset(memrefTy);
#else
    auto memrefTy = mlir::dyn_cast<MemRefType>(writeOp.getBase().getType());
    auto [strides, offset] = memrefTy.getStridesAndOffset();
#endif
    replaceWithBlockStridedStore(writeOp, vector, mask, strides[0], rewriter);
    return true;
  }

  LogicalResult matchAndRewrite(vector::TransferWriteOp writeOp,
                                PatternRewriter &rewriter) const override {
    auto loc = writeOp.getLoc();
    VectorType vecType = writeOp.getVectorType();
    Value source = writeOp.getSource();
    MemRefType srcType = cast<MemRefType>(source.getType());
    Type elementType = vecType.getElementType();
    int64_t dataWidth = vecType.getElementTypeBitWidth();
    Value vector = writeOp.getVector();
    VectorType castVecType = vecType;
    if (vecType.getShape().size() != 1) {
      castVecType = VectorType::get(
          SmallVector<int64_t>{vecType.getNumElements()}, elementType);
      vector = rewriter.create<vector::ShapeCastOp>(loc, castVecType, vector)
                   ->getResult(0);
    }
    if (auto result = lowerStridedTransferWrite(writeOp, vector, rewriter))
      return *result;
    Value mask = writeOp.getMask();
    bool isSingleElementMask = false;
    if (!mask) {
      mask = hivmave::createMaskByPGE(castVecType, rewriter, loc);
    } else {
      Value unwrapped = mask;
      while (true) {
        Operation *def = unwrapped.getDefiningOp();
        if (!def)
          break;
        if (auto sc = dyn_cast<vector::ShapeCastOp>(def)) {
          unwrapped = sc.getSource();
          continue;
        }
        if (def->getName().getStringRef() == "annotation.mark" &&
            def->getNumOperands() == 1) {
          unwrapped = def->getOperand(0);
          continue;
        }
        break;
      }
      if (auto constMaskOp =
              unwrapped.getDefiningOp<vector::ConstantMaskOp>()) {
        auto maskDimSizes = constMaskOp.getMaskDimSizes();
        if (maskDimSizes.size() == 1 &&
            mlir::cast<IntegerAttr>(maskDimSizes[0]).getInt() == 1) {
          isSingleElementMask = true;
        }
      } else if (auto pgeOp = unwrapped.getDefiningOp<hivmave::VFPgeOp>()) {
        auto pattern = pgeOp.getPattern();
        if (pattern == hivmave::PgePattern::VL1) {
          isSingleElementMask = true;
        }
      }
      auto maskVecType = cast<VectorType>(mask.getType());
      if (maskVecType.getShape().size() != 1) {
        int64_t bound = maskVecType.getShape().back();
        VectorType newMaskVecType =
            VectorType::get({bound}, rewriter.getI1Type());
        mask = rewriter
                   .create<vector::ShapeCastOp>(loc, newMaskVecType, unwrapped)
                   ->getResult(0);
      }
    }
    hivmave::StoreDist storePattern = hivmave::StoreDist::NORM_B8;
    if (isSingleElementMask) {
      if (dataWidth == 8)
        storePattern = hivmave::StoreDist::ONEPT_B8;
      else if (dataWidth == 16)
        storePattern = hivmave::StoreDist::ONEPT_B16;
      else if (dataWidth == 32)
        storePattern = hivmave::StoreDist::ONEPT_B32;
      else if (dataWidth == 64)
        storePattern = hivmave::StoreDist::ONEPT_B64;
    } else if (dataWidth == 1) {
      storePattern = hivmave::StoreDist::NORM_B8;
    } else if (vecType.getNumElements() == 1 ||
               (srcType.hasStaticShape() && srcType.getNumElements() == 1)) {
      if (dataWidth == 8)
        storePattern = hivmave::StoreDist::ONEPT_B8;
      else if (dataWidth == 16)
        storePattern = hivmave::StoreDist::ONEPT_B16;
      else if (dataWidth == 32)
        storePattern = hivmave::StoreDist::ONEPT_B32;
      else if (dataWidth == 64)
        storePattern = hivmave::StoreDist::ONEPT_B64;
    } else {
      if (dataWidth == 16)
        storePattern = hivmave::StoreDist::NORM_B16;
      else if (dataWidth == 32)
        storePattern = hivmave::StoreDist::NORM_B32;
      else if (dataWidth == 64)
        storePattern = hivmave::StoreDist::NORM_B64;
    }
    if (transferWriteWithStride(writeOp, rewriter, mask, vector)) {
      return success();
    }
    hivmave::VFMaskedStoreOp storeOp =
        rewriter.create<hivmave::VFMaskedStoreOp>(
            loc, storePattern, source, writeOp.getIndices(), mask, vector);
    auto moduleOp = writeOp->getParentOfType<mlir::ModuleOp>();
    bool supportsRegBaseVector =
        hacc::utils::supportsRegBaseVectorLowering(moduleOp);
    if (supportsRegBaseVector &&
        !isLoadStoreIndexAligned(writeOp.getSource(), writeOp.getIndices())) {
      storeOp->setAttr(UnalignedAttr::name,
                       UnalignedAttr::get(rewriter.getContext()));
    }
    if (supportsRegBaseVector && checkVectorStoreContinuity(writeOp)) {
      storeOp->setAttr("hivm.is_continuous", rewriter.getUnitAttr());
    }
    rewriter.replaceOp(writeOp, storeOp);
    return success();
  }
};

struct BroadcastOpPattern : public OpRewritePattern<vector::BroadcastOp> {
  using OpRewritePattern<vector::BroadcastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::BroadcastOp op,
                                PatternRewriter &rewriter) const override {
    // Only a scalar value can be broadcast to a vector whose length is
    // util::VL_BITS.
    if (!isa<IntegerType, FloatType>(op.getSourceType()))
      return failure();
    VectorType vecType = op.getResultVectorType();

    auto originalShape = vecType.getShape();
    auto dimsGreaterThanOne =
        llvm::count_if(originalShape, [](int64_t dim) { return dim > 1; });
    if (dimsGreaterThanOne > 1) {
      emitError(op.getLoc(), "at most one dimension can greater than 1.");
      return failure();
    }

    // get new reshape type
    VectorType reshapedVecType =
        VectorType::get({vecType.getNumElements()}, vecType.getElementType());
    if (originalShape.empty()) {
      reshapedVecType = vecType;
    }
    Value src = op.getSource();
    if (auto srcExtractOp =
            dyn_cast_or_null<vector::ExtractOp>(src.getDefiningOp())) {
      // BEFORE:
      // ```mlir
      // %0 = vector.extract %src[0] : f32 from vector<64xf32>
      // %1 = vector.broadcast %0 : f32 to vector<64xf32>
      // ```
      // AFTER:
      // ```mlir
      // %mask = ave.hir.pge <ALL> : vector<64xi1>
      // %0 = ave.hir.vector_broadcast %src, %mask, true :
      //      vector<64xf32>, vector<64xi1> -> vector<64xf32>
      // ```
      if (llvm::all_of(srcExtractOp.getStaticPosition(),
                       [](int64_t pos) { return pos == 0; })) {
        Value mask =
            hivmave::createMaskByPGE(reshapedVecType, rewriter, op.getLoc());
        auto vecBrc = rewriter.create<hivmave::VFBroadcastVectorOp>(
            op.getLoc(), reshapedVecType, srcExtractOp.getVector(), mask,
            rewriter.getBoolAttr(true));
        auto shapeCastOp = rewriter.create<vector::ShapeCastOp>(
            op.getLoc(), vecType, vecBrc.getResult());
        rewriter.replaceOp(op, shapeCastOp);
        return success();
      }
    }
    auto broadcastOp = rewriter.create<hivmave::VFBroadcastScalarOp>(
        op.getLoc(), reshapedVecType, src);
    auto shapeCastOp = rewriter.create<vector::ShapeCastOp>(
        op.getLoc(), vecType, broadcastOp.getResult());

    rewriter.replaceOp(op, shapeCastOp);
    return success();
  }
};

struct VecBroadcastOpPattern : public OpRewritePattern<vector::BroadcastOp> {
  using OpRewritePattern<vector::BroadcastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::BroadcastOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<VectorType>(op.getSourceType()))
      return failure();

    VectorType srcType = cast<VectorType>(op.getSourceType());
    VectorType dstType = op.getResultVectorType();
    Value dupSrc = op.getSource();
    // only broadcast vector that contains one element
    if (srcType.getNumElements() != 1) {
      return failure();
    }
    Location loc = op->getLoc();
    VectorType dupDstTy =
        VectorType::get({dstType.getShape().back()}, srcType.getElementType());

    if (srcType.getRank() > 1) {
      VectorType dupSrcTy = VectorType::get({1}, srcType.getElementType());
      dupSrc = rewriter.create<vector::ShapeCastOp>(loc, dupSrcTy, dupSrc);
    }

    if (dupDstTy != dupSrc.getType()) {
      dupSrc = rewriter.create<vector::ShapeCastOp>(loc, dupDstTy, dupSrc);
    }

    Value mask = hivmave::findReuseableMaskOrCreateOne(op, dstType, rewriter);
    // TODO: highest element
    Value vecBrc = rewriter.create<hivmave::VFBroadcastVectorOp>(
        op.getLoc(), dupDstTy, dupSrc, mask, rewriter.getBoolAttr(true));
    auto vecBrcShapeCast =
        rewriter.create<vector::ShapeCastOp>(loc, dstType, vecBrc);

    rewriter.replaceOp(op, vecBrcShapeCast);
    return success();
  }
};

namespace {
// A supported constant mask is either a true prefix or explicit lane bits.
struct ConstantMaskInfo {
  int64_t extent = -1;
  DenseIntElementsAttr bits;
};
} // namespace

struct VecGatherOpPattern : public OpRewritePattern<vector::GatherOp> {
  using OpRewritePattern<vector::GatherOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::GatherOp op,
                                PatternRewriter &rewriter) const override {
    auto base = op.getBase();
    auto indices = op.getIndices();
    Value indexVec = op.getIndexVec();
    Value mask = op.getMask();
    auto loc = op.getLoc();
    VectorType resultType = op.getType();
    Type resultElementType = resultType.getElementType();

    if (!mask) {
      mask = hivmave::createMaskByPGE(resultType, rewriter, loc);
    } else if (!op->hasAttr("secondary_index") &&
               utils::getAnnotateOpWithAttr(mask, utils::maskOpIdx)) {
      Value inferredMask =
          hivmave::findReuseableMaskOrCreateOne(op, resultType, rewriter);
      // An all-true predicate must not widen the gather's explicit reads.
      if (inferredMask != mask && !isAllTrueGatherMask(inferredMask))
        mask = inferredMask;
    }

    // handle passthrough; if it is constant zero, do nothing
    // otherwise, we need a select between gathered value and passthrough
    auto passthrough = op.getPassThru();
    bool isRequireSelect = true;
    if (auto constValue =
            dyn_cast<arith::ConstantOp>(passthrough.getDefiningOp())) {
      auto valueAttr = cast<DenseElementsAttr>(constValue.getValue());
      if (valueAttr.isSplat()) {
        if (isa<FloatType>(resultElementType)) {
          if (valueAttr.getSplatValue<APFloat>().isZero()) {
            isRequireSelect = false;
          }
        } else if (isa<IntegerType>(resultElementType)) {
          if (valueAttr.getSplatValue<APInt>().isZero()) {
            isRequireSelect = false;
          }
        }
      }
    }
    if (isRequireSelect) {
      // TODO
      return failure();
    }
    auto secondaryIndexAttr =
        op->getAttrOfType<DenseElementsAttr>("secondary_index");
    Value result;
    if (secondaryIndexAttr) {
      auto masks = splitDualGatherMask(rewriter, loc, mask);
      if (failed(masks))
        return op.emitError("dual B8 gather requires a constant mask");
      result = createDualGather(rewriter, loc, resultType, base, indices,
                                indexVec, *masks, secondaryIndexAttr);
    } else {
      auto gather = rewriter.create<hivmave::VFGatherOp>(
          loc, resultType, base, indices, indexVec, mask);
      result = gather.getResult();
    }
    // TODO handle passthrough requiring a select
    rewriter.replaceOp(op, result);
    return success();
  }

private:
  static bool isAllTrueGatherMask(Value mask) {
    if (auto pge = mask.getDefiningOp<hivmave::VFPgeOp>())
      return pge.getPattern() == hivmave::PgePattern::ALL;
    if (auto constant = mask.getDefiningOp<vector::ConstantMaskOp>())
      return constant.isAllOnesMask();
    return matchPattern(mask, m_One());
  }

  static FailureOr<ConstantMaskInfo> getPgeMaskInfo(Value mask,
                                                    int64_t numLanes) {
    auto pge = mask.getDefiningOp<hivmave::VFPgeOp>();
    if (!pge)
      return failure();
    // H depends on the predicate width, which must already be known.
    if (pge.getPattern() == hivmave::PgePattern::H &&
        hivmave::getBitWidthFromAttr(pge) == -1)
      return failure();
    int64_t extent = hivmave::getNumfromPgePattern(pge);
    if (extent > numLanes)
      return failure();
    return ConstantMaskInfo{extent, {}};
  }

  static FailureOr<ConstantMaskInfo> getConstantMaskInfo(Value mask) {
    auto maskType = dyn_cast<VectorType>(mask.getType());
    if (!maskType || maskType.getRank() != 1)
      return failure();
    int64_t numLanes = maskType.getNumElements();

    if (auto constantMask = mask.getDefiningOp<vector::ConstantMaskOp>()) {
      int64_t extent =
          cast<IntegerAttr>(constantMask.getMaskDimSizes()[0]).getInt();
      return ConstantMaskInfo{extent, {}};
    }

    if (auto constant = mask.getDefiningOp<arith::ConstantOp>()) {
      auto bits = dyn_cast<DenseIntElementsAttr>(constant.getValue());
      if (!bits)
        return failure();
      return ConstantMaskInfo{-1, bits};
    }

    if (auto plt = mask.getDefiningOp<hivmave::VFPltOp>()) {
      auto bound = plt.getTrueShape().getDefiningOp<arith::ConstantIndexOp>();
      if (!bound)
        return failure();
      return ConstantMaskInfo{std::min<int64_t>(bound.value(), numLanes), {}};
    }

    return getPgeMaskInfo(mask, numLanes);
  }

  static Value createHalfMask(PatternRewriter &rewriter, Location loc,
                              const ConstantMaskInfo &info, unsigned parity) {
    auto halfType = VectorType::get({128}, rewriter.getI1Type());
    DenseIntElementsAttr bits = info.bits;
    if (bits) {
      SmallVector<APInt> halfBits(128, APInt(1, 0));
      auto values = bits.getValues<APInt>();
      for (unsigned j = 0; 2 * j + parity < values.size(); ++j)
        halfBits[j] = values[2 * j + parity];
      return rewriter.create<arith::ConstantOp>(
          loc, halfType, DenseIntElementsAttr::get(halfType, halfBits));
    }
    int64_t halfExtent = (info.extent + 1 - parity) / 2;
    auto pattern = hivmave::getPgePatternAttr(rewriter, halfExtent, 128);
    if (succeeded(pattern))
      return rewriter.create<hivmave::VFPgeOp>(loc, halfType, *pattern);
    auto bound = rewriter.create<arith::ConstantIndexOp>(loc, halfExtent);
    return rewriter
        .create<hivmave::VFPltOp>(loc, halfType, rewriter.getIndexType(), bound)
        .getRes();
  }

  // The result mask addresses logical bytes, whereas each native gather
  // addresses one parity of those bytes in 128 separate 16-bit slots.
  static FailureOr<std::pair<Value, Value>>
  splitDualGatherMask(PatternRewriter &rewriter, Location loc, Value mask) {
    auto maskType = cast<VectorType>(mask.getType());
    if (maskType.getRank() != 1 || maskType.isScalable() ||
        maskType.getNumElements() > 256)
      return failure();

    mask = unwrapMaskShapeCasts(mask, maskType);
    if (!mask)
      return failure();
    maskType = cast<VectorType>(mask.getType());
    if (maskType.getRank() != 1)
      return failure();

    auto info = getConstantMaskInfo(mask);
    if (failed(info))
      return failure();

    return std::make_pair(createHalfMask(rewriter, loc, *info, 0),
                          createHalfMask(rewriter, loc, *info, 1));
  }

  // Extract the low byte of each 16-bit gather lane. Float8 values keep the
  // same bits; only their interpretation changes after packing.
  static Value packGatherBytes(PatternRewriter &rewriter, Location loc,
                               Value gathered, Type elementType) {
    auto byteType = VectorType::get({256}, rewriter.getI8Type());
    constexpr int32_t kVpackPartLower = 0;
    Value packed = rewriter
                       .create<hivmave::VFVpackOp>(
                           loc, byteType, gathered,
                           rewriter.getI32IntegerAttr(kVpackPartLower))
                       .getRes();
    if (isa<Float8E4M3FNType, Float8E5M2Type>(elementType)) {
      auto packedType = VectorType::get({256}, elementType);
      packed = rewriter.create<arith::BitcastOp>(loc, packedType, packed);
    }
    return packed;
  }

  static Value createDualGather(PatternRewriter &rewriter, Location loc,
                                VectorType resultType, Value base,
                                ValueRange indices, Value evenIndices,
                                const std::pair<Value, Value> &masks,
                                DenseElementsAttr oddIndexAttr) {
    Value oddIndices = rewriter.create<arith::ConstantOp>(loc, oddIndexAttr);
    const auto &[evenMask, oddMask] = masks;

    // Each native B8 gather places a byte in the low half of a 16-bit lane.
    auto gatherType = VectorType::get({128}, rewriter.getI16Type());
    Value evenGather = rewriter.create<hivmave::VFGatherOp>(
        loc, gatherType, base, indices, evenIndices, evenMask);
    Value oddGather = rewriter.create<hivmave::VFGatherOp>(
        loc, gatherType, base, indices, oddIndices, oddMask);

    Type elementType = resultType.getElementType();
    Value evenBytes = packGatherBytes(rewriter, loc, evenGather, elementType);
    Value oddBytes = packGatherBytes(rewriter, loc, oddGather, elementType);

    // Restore logical lane order: even[0], odd[0], even[1], odd[1], ... .
    // The first result contains the requested number of elements.
    return rewriter
        .create<hivmave::VFInterleaveOp>(loc, resultType, resultType, evenBytes,
                                         oddBytes)
        .getResult(0);
  }
};

struct VecScatterOpPattern : public OpRewritePattern<vector::ScatterOp> {
  using OpRewritePattern<vector::ScatterOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::ScatterOp op,
                                PatternRewriter &rewriter) const override {
    // TODO
    return failure();
  }
};

template <class HIVMReductionOp, class VectorAccOp>
static Value createReductionArithmeticOpLowering(
    PatternRewriter &rewriter, Location loc, hivmave::CombiningKind kind,
    Value v1, Value accmulator, Value mask, bool enableTritonKernelCompile,
    bool withoutInitMergeOp) {
  Value result = rewriter.create<HIVMReductionOp>(
      loc, v1.getType(),
      hivmave::CombiningKindAttr::get(rewriter.getContext(), kind), v1, mask);
  if (accmulator && withoutInitMergeOp && enableTritonKernelCompile)
    return result;
  if (accmulator)
    result =
        rewriter.create<VectorAccOp>(loc, v1.getType(), accmulator, result);
  return result;
}

static Value makeHivmReduction(PatternRewriter &b, Location loc,
                               vector::CombiningKind kind, Value v1, Value acc,
                               Value mask, Type vecEltType,
                               bool enableTritonKernelCompile,
                               bool withoutInitMergeOp) {
  Value result;
  if (kind == vector::CombiningKind::ADD) {
    if (mlir::isa<FloatType>(vecEltType))
      result = createReductionArithmeticOpLowering<hivmave::ReductionOp,
                                                   arith::AddFOp>(
          b, loc, hivmave::CombiningKind::ADD, v1, acc, mask,
          enableTritonKernelCompile, withoutInitMergeOp);
    else
      result = createReductionArithmeticOpLowering<hivmave::ReductionOp,
                                                   arith::AddIOp>(
          b, loc, hivmave::CombiningKind::ADD, v1, acc, mask,
          enableTritonKernelCompile, withoutInitMergeOp);
  } else if (kind == vector::CombiningKind::MAXSI)
    result = createReductionArithmeticOpLowering<hivmave::ReductionOp,
                                                 arith::MaxSIOp>(
        b, loc, hivmave::CombiningKind::MAX, v1, acc, mask,
        enableTritonKernelCompile, withoutInitMergeOp);
  else if (kind == vector::CombiningKind::MAXUI)
    result = createReductionArithmeticOpLowering<hivmave::ReductionOp,
                                                 arith::MaxUIOp>(
        b, loc, hivmave::CombiningKind::UMAX, v1, acc, mask,
        enableTritonKernelCompile, withoutInitMergeOp);
  else if (kind == vector::CombiningKind::MINSI)
    result = createReductionArithmeticOpLowering<hivmave::ReductionOp,
                                                 arith::MinSIOp>(
        b, loc, hivmave::CombiningKind::MIN, v1, acc, mask,
        enableTritonKernelCompile, withoutInitMergeOp);
  else if (kind == vector::CombiningKind::MINUI)
    result = createReductionArithmeticOpLowering<hivmave::ReductionOp,
                                                 arith::MinUIOp>(
        b, loc, hivmave::CombiningKind::UMIN, v1, acc, mask,
        enableTritonKernelCompile, withoutInitMergeOp);
  else if (kind == vector::CombiningKind::MAXNUMF)
    result = createReductionArithmeticOpLowering<hivmave::ReductionOp,
                                                 arith::MaxNumFOp>(
        b, loc, hivmave::CombiningKind::MAX, v1, acc, mask,
        enableTritonKernelCompile, withoutInitMergeOp);
  else if (kind == vector::CombiningKind::MAXIMUMF)
    result = createReductionArithmeticOpLowering<hivmave::ReductionOp,
                                                 arith::MaximumFOp>(
        b, loc, hivmave::CombiningKind::MAX, v1, acc, mask,
        enableTritonKernelCompile, withoutInitMergeOp);
  else if (kind == vector::CombiningKind::MINNUMF)
    result = createReductionArithmeticOpLowering<hivmave::ReductionOp,
                                                 arith::MinNumFOp>(
        b, loc, hivmave::CombiningKind::MIN, v1, acc, mask,
        enableTritonKernelCompile, withoutInitMergeOp);
  else if (kind == vector::CombiningKind::MINIMUMF)
    result = createReductionArithmeticOpLowering<hivmave::ReductionOp,
                                                 arith::MinimumFOp>(
        b, loc, hivmave::CombiningKind::MIN, v1, acc, mask,
        enableTritonKernelCompile, withoutInitMergeOp);
  else if (kind == vector::CombiningKind::XOR)
    result = createReductionArithmeticOpLowering<hivmave::ReductionOp,
                                                 arith::XOrIOp>(
        b, loc, hivmave::CombiningKind::XORI, v1, acc, mask,
        enableTritonKernelCompile, withoutInitMergeOp);
  else
    (void)emitOptionalError(loc, "Reduction operation type not supported");
  assert(result && "unknown CombiningKind");
  return result;
}

/// Conversion from vector.reduction to ave.reduction + arith.add/max/min
/// clang-format off
/// Before conversion:
/// ```mlir
///   %acc_scalar = builtin.unrealized_conversion_cast %acc : vector<1xf32> to
///   f32 %reduction = vector.mask %mask { vector.reduction <add>, %v,
///   %acc_scalar
///     : vector<64xf32> into f32 } : vector<64xi1> -> f32
///   %cast = builtin.unrealized_conversion_cast %reduction : f32 to
///   vector<1xf32>
/// ```
/// After conversion:
/// ```mlir
///   %acc_scalar = builtin.unrealized_conversion_cast %acc : vector<1xf32> to
///   f32 %acc_0 = builtin.unrealized_conversion_cast %acc_scalar : f32 to
///   vector<1xf32> %acc_1 = builtin.unrealized_conversion_cast %acc_0 :
///   vector<1xf32> to vector<64xf32> %reduction = ave.hir.reduction <add>, %v,
///   %mask : vector<64xf32>, vector<64xi1> -> vector<64xf32> %result =
///   arith.addf %reduction, %acc_1 : vector<64xf32> %cast_0 =
///   builtin.unrealized_conversion_cast %result : vector<64xf32> to
///   vector<1xf32> %cast_1 = builtin.unrealized_conversion_cast %cast_0 :
///   vector<1xf32> to f32 %cast = builtin.unrealized_conversion_cast %reduction
///   : f32 to vector<1xf32>
/// ```
/// clang-format on
struct ReductionOpPattern : public OpRewritePattern<vector::ReductionOp> {
  using OpRewritePattern::OpRewritePattern;

  explicit ReductionOpPattern(mlir::MLIRContext *ctx,
                              bool enableTritonKernelCompile = false)
      : OpRewritePattern<vector::ReductionOp>(ctx),
        enableTritonKernelCompile(enableTritonKernelCompile) {}

  LogicalResult matchAndRewrite(vector::ReductionOp reductionOp,
                                PatternRewriter &rewriter) const override {
    OpBuilder::InsertionGuard guard(rewriter);
    auto maskableOp =
        cast<vector::MaskableOpInterface>(reductionOp.getOperation());
    Operation *rootOp;
    Value mask;
    if (maskableOp.isMasked()) {
      rewriter.setInsertionPoint(maskableOp.getMaskingOp());
      rootOp = maskableOp.getMaskingOp();
      mask = maskableOp.getMaskingOp().getMask();
    } else
      rootOp = reductionOp;
    auto srcVectorType =
        dyn_cast<VectorType>(reductionOp.getSourceVectorType());
    if (!srcVectorType || srcVectorType.getRank() != 1) {
      return rewriter.notifyMatchFailure(reductionOp,
                                         "not a 1-D vector source");
    }
    Location loc = reductionOp.getLoc();
    Value acc = reductionOp.getAcc();
    Value result;
    if (!mask) {
      // gen an all-true constant mask.
      SmallVector<int64_t> maskShape(srcVectorType.getShape());
      auto maskType = VectorType::get(maskShape, rewriter.getI1Type());
      mask = rewriter.create<vector::ConstantMaskOp>(
          loc, maskType, rewriter.getI64ArrayAttr(maskShape));
    }
    auto elementType = acc.getType();
    auto accVecType = VectorType::get({1}, elementType);
    if (acc) {
      auto acc0 =
          rewriter.create<UnrealizedConversionCastOp>(loc, accVecType, acc)
              .getResult(0);
      acc =
          rewriter.create<UnrealizedConversionCastOp>(loc, srcVectorType, acc0)
              .getResult(0);
    }
    result = makeHivmReduction(
        rewriter, loc, reductionOp.getKind(), reductionOp.getVector(), acc,
        mask, srcVectorType.getElementType(), enableTritonKernelCompile,
        reductionOp->hasAttr("withoutInitMergeOp"));
    auto acc0 =
        rewriter.create<UnrealizedConversionCastOp>(loc, accVecType, result)
            .getResult(0);
    result = rewriter.create<UnrealizedConversionCastOp>(loc, elementType, acc0)
                 .getResult(0);
    rewriter.replaceOp(rootOp, result);
    return success();
  }

private:
  bool enableTritonKernelCompile{false};
};

struct ConstantMaskOpConversionPattern
    : public OpRewritePattern<vector::ConstantMaskOp> {
  using OpRewritePattern<vector::ConstantMaskOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::ConstantMaskOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto origMaskType = cast<VectorType>(op.getResult().getType());
    if (origMaskType.isScalable())
      return emitError(loc, "Do not support the mask");
    // we only support 1D vectors, if there is more than one
    // dimension, the leading dimension must be constant 1
    auto maskDimSizes = op.getMaskDimSizes();
    unsigned int rank = maskDimSizes.size();
    for (size_t dim = 0; dim < rank - 1; ++dim) {
      if (mlir::cast<IntegerAttr>(maskDimSizes[dim]).getInt() != 1)
        return emitError(loc, "Do not support the mask");
    }
    int origMaskNumElements = origMaskType.getNumElements();
    VectorType maskType = VectorType::get(
        SmallVector<int64_t>{origMaskNumElements}, rewriter.getI1Type());
    int boundCst = mlir::cast<IntegerAttr>(maskDimSizes[rank - 1]).getInt();
    auto pgePatternAttr =
        getPgePatternAttr(rewriter, boundCst, origMaskNumElements);
    IntegerAttr maskOpIdxAttr = nullptr;
    if (utils::getAnnotateOpWithAttr(op.getResult(), utils::maskOpIdx)) {
      annotation::MarkOp mark = dyn_cast<annotation::MarkOp>(
          utils::getAnnotateOpWithAttr(op.getResult(), utils::maskOpIdx)
              .value());
      maskOpIdxAttr =
          mark->template getAttrOfType<IntegerAttr>(utils::maskOpIdx);
    }
    if (!failed(pgePatternAttr)) {
      VFPgeOp pge = rewriter.create<hivmave::VFPgeOp>(loc, maskType,
                                                      pgePatternAttr.value());
      if (maskOpIdxAttr)
        pge->setAttr(utils::maskOpIdx, maskOpIdxAttr);
      op.replaceAllUsesWith(pge.getResult());
      rewriter.replaceOp(op, pge);
    } else if (boundCst < 256) {
      auto trueShape = rewriter.create<arith::ConstantIndexOp>(loc, boundCst);
      VFPltOp plt = rewriter.create<hivmave::VFPltOp>(
          loc, maskType, rewriter.getIndexType(), trueShape);
      if (maskOpIdxAttr)
        plt->setAttr(utils::maskOpIdx, maskOpIdxAttr);
      rewriter.replaceOp(op, plt.getResults()[0]);
    } else {
      return emitError(loc, "Do not support the mask");
    }

    return success();
  }
};

struct CreateMaskOpConversionPattern
    : public OpRewritePattern<vector::CreateMaskOp> {
  using OpRewritePattern<vector::CreateMaskOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::CreateMaskOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto maskDimSizes = op.getOperands();
    auto origMaskType = op.getResult().getType();

    // assert the mask is a 1-D vector.
    if (maskDimSizes.size() != 1) {
      return emitError(loc, "mask should be a 1-D vector.");
    }

    auto resultMaskType = VectorType::get(
        SmallVector<int64_t>{origMaskType.getShape()[0]}, rewriter.getI1Type());
    VFPltOp newOp = rewriter.create<hivmave::VFPltOp>(
        loc, resultMaskType, rewriter.getIndexType(), maskDimSizes[0]);
    if (utils::getAnnotateOpWithAttr(op.getResult(), utils::maskOpIdx)) {
      annotation::MarkOp mark = dyn_cast<annotation::MarkOp>(
          utils::getAnnotateOpWithAttr(op.getResult(), utils::maskOpIdx)
              .value());
      newOp->setAttr(
          utils::maskOpIdx,
          mark->template getAttrOfType<IntegerAttr>(utils::maskOpIdx));
    }
    rewriter.replaceOp(op, newOp.getResults()[0]);

    return success();
  }
};

/// BEFORE:
///   %3 = vector.interleave %1, %2 : vector<64xf32>, vector<64xf32> ->
///   vector<128xf32>
/// AFTER:
///   %31, %32 = ave.vintlv %1, %2
///   %3 = UCC %31 vector<128xf32> -> vector<64xf32>
struct VecInterleaveOpPattern : public OpRewritePattern<vector::InterleaveOp> {
  using OpRewritePattern<vector::InterleaveOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::InterleaveOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<VectorType>(op.getSourceVectorType()))
      return failure();

    VectorType srcType = cast<VectorType>(op.getSourceVectorType());
    Value lhs = op.getLhs();
    Value rhs = op.getRhs();
    Location loc = op->getLoc();

    // Vector intlv does not change the layout.
    auto aveIntlvOp = rewriter.create<hivmave::VFInterleaveOp>(
        loc, srcType, srcType, lhs, rhs);
    auto aveRes1 = aveIntlvOp.getRes1();

    auto vecRes = op.getResult();
    auto vecResTy = op.getResultVectorType();
    auto ucc =
        rewriter.create<UnrealizedConversionCastOp>(loc, vecResTy, aveRes1);
    aveRes1 = ucc->getResult(0);
    rewriter.replaceAllUsesWith(vecRes, aveRes1);
    rewriter.eraseOp(op);

    return success();
  }
};

// clang-format off
/// BEFORE:
///   %1 = builtin.unrealized_conversion_cast %low, %high : vector<64xf32>, vector<64xf32> to vector<128xf32>
///   %2, %3 = vector.deinterleave %1 : vector<128xf32> -> vector<64xf32>
/// AFTER:
///   %1 = builtin.unrealized_conversion_cast %low, %high : vector<64xf32>, vector<64xf32> to vector<128xf32>
///   %1_low, %1_high = builtin.unrealized_conversion_cast %1 : vector<128xf32> to vector<64xf32>, vector<64xf32>
///   %31, %32 = ave.vdeintlv %1_low, %2_high
// clang-format on
struct VecDeinterleaveOpPattern
    : public OpRewritePattern<vector::DeinterleaveOp> {
  using OpRewritePattern<vector::DeinterleaveOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::DeinterleaveOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto vecResTy = op.getResultVectorType();
    Value src = op.getSource();
    auto ucc = rewriter.create<UnrealizedConversionCastOp>(
        loc, TypeRange{vecResTy, vecResTy}, src);

    Value lhs = ucc->getResult(0);
    Value rhs = ucc->getResult(1);
    // Vector deintlv does not change the layout.
    auto aveDeintlvOp = rewriter.create<hivmave::VFDeInterleaveOp>(
        loc, vecResTy, vecResTy, lhs, rhs);
    auto aveRes1 = aveDeintlvOp.getRes1();
    auto aveRes2 = aveDeintlvOp.getRes2();

    auto vecRes1 = op.getRes1();
    auto vecRes2 = op.getRes2();

    rewriter.replaceAllUsesWith(vecRes1, aveRes1);
    rewriter.replaceAllUsesWith(vecRes2, aveRes2);
    rewriter.eraseOp(op);

    return success();
  }
};

struct ShapeCastOpPattern : public OpRewritePattern<vector::ShapeCastOp> {
  using OpRewritePattern<vector::ShapeCastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::ShapeCastOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Operation *ucc = rewriter.create<UnrealizedConversionCastOp>(
        loc, op->getResult(0).getType(), op->getOperand(0));
    rewriter.replaceOp(op, ucc);
    return success();
  }
};

// Validate the producer and recover constant bounds in its own shape.
// A shape cast preserves the number of enabled lanes; this does not recover
// the positions or rectangular bounds of a partial mask in the new shape.
static FailureOr<SmallVector<int64_t>> getStaticMaskBounds(Value mask) {
  if (!mask)
    return failure();
  auto maskType = dyn_cast<VectorType>(mask.getType());
  if (!maskType || maskType.isScalable())
    return failure();
  while (auto castOp = mask.getDefiningOp<vector::ShapeCastOp>()) {
    auto sourceType = castOp.getSourceVectorType();
    if (sourceType.isScalable() ||
        sourceType.getNumElements() != maskType.getNumElements())
      return failure();
    mask = castOp.getSource();
  }

  SmallVector<int64_t> bounds;
  if (auto constantMask = mask.getDefiningOp<vector::ConstantMaskOp>()) {
    for (Attribute bound : constantMask.getMaskDimSizes())
      bounds.push_back(cast<IntegerAttr>(bound).getInt());
  } else if (auto createMask = mask.getDefiningOp<vector::CreateMaskOp>()) {
    for (Value operand : createMask.getOperands()) {
      auto bound = getConstantIntValue(operand);
      if (!bound)
        return failure();
      bounds.push_back(*bound);
    }
  } else {
    return failure();
  }

  auto producerType = cast<VectorType>(mask.getType());
  if (bounds.size() != producerType.getShape().size())
    return failure();
  for (auto [dim, size] : llvm::enumerate(producerType.getShape()))
    bounds[dim] = std::clamp<int64_t>(bounds[dim], 0, size);
  return bounds;
}

static void eraseUnusedMask(Value mask, RewriterBase &rewriter) {
  while (Operation *def = mask.getDefiningOp()) {
    if (!def->use_empty() ||
        !isa<vector::ShapeCastOp, vector::ConstantMaskOp, vector::CreateMaskOp>(
            def))
      break;
    Value source;
    if (auto castOp = dyn_cast<vector::ShapeCastOp>(def))
      source = castOp.getSource();
    rewriter.eraseOp(def);
    if (!source)
      break;
    mask = source;
  }
}

namespace {
struct VectorToHIVMAVEPass
    : public impl::ConvertVectorToHIVMAVEBase<VectorToHIVMAVEPass> {
  using Base::Base;
  void runOnOperation() override {
    ConversionTarget target(getContext());
    ModuleOp moduleOp = cast<ModuleOp>(getOperation());
    if (moduleOp) {
      tagConstantArguments(moduleOp);
    }
    // Reject reads that TransferReadOpPattern cannot lower correctly up front,
    // so the failure is reported with its actual reason instead of the
    // generic "failed to legalize" from the conversion driver
    SmallVector<vector::TransferReadOp> emptyReads, fullMaskReads;
    WalkResult unloweredRead = moduleOp->walk(
        [&emptyReads, &fullMaskReads](vector::TransferReadOp readOp) {
          auto bounds = getStaticMaskBounds(readOp.getMask());
          bool isFullMask = false;
          if (succeeded(bounds)) {
            if (llvm::is_contained(*bounds, 0)) {
              emptyReads.push_back(readOp);
              return WalkResult::advance();
            }
            // Clamped bounds cover the entire mask if their product equals
            // its element count. This does not infer partial-mask positions.
            int64_t activeLanes = 1;
            for (int64_t bound : *bounds)
              activeLanes *= bound;
            isFullMask =
                activeLanes ==
                cast<VectorType>(readOp.getMask().getType()).getNumElements();
          }
          if (!isPlainLoadableTransferRead(readOp)) {
            readOp.emitOpError(kPermutedReadNotGatheredMsg);
            return WalkResult::interrupt();
          }
          // Clearing this full mask removes the need for a padding select.
          if (isFullMask && !readOp.getPermutationMap().isIdentity()) {
            fullMaskReads.push_back(readOp);
            return WalkResult::advance();
          }
          // Without this the splat and the select are emitted anyway and then
          // survive every later pass un-lowered, with a zero exit code, until
          // LLVM translation rejects them.
          if (transferReadNeedsPaddingSelect(readOp) &&
              !canLowerPaddingSelect(readOp)) {
            readOp.emitOpError(kWidePaddingSelectMsg);
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });
    if (unloweredRead.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    // Fold before mask producers are converted, while their exact bits are
    // still available. In particular, an empty read must not access memory.
    IRRewriter rewriter(&getContext());
    for (auto readOp : emptyReads) {
      Value mask = readOp.getMask();
      rewriter.setInsertionPoint(readOp);
      rewriter.replaceOpWithNewOp<vector::BroadcastOp>(
          readOp, readOp.getVectorType(), readOp.getPadding());
      eraseUnusedMask(mask, rewriter);
    }
    for (auto readOp : fullMaskReads) {
      Value mask = readOp.getMask();
      readOp.getMaskMutable().clear();
      eraseUnusedMask(mask, rewriter);
    }
    target.addLegalDialect<hivmave::AVEDialect, arith::ArithDialect,
                           BuiltinDialect, annotation::AnnotationDialect>();
    target.addIllegalOp<vector::LoadOp, vector::StoreOp, vector::MaskedStoreOp,
                        vector::MaskedLoadOp, vector::CreateMaskOp,
                        vector::ConstantMaskOp, vector::BroadcastOp,
                        vector::TransferReadOp, vector::TransferWriteOp,
                        vector::GatherOp, vector::ScatterOp,
                        vector::ShapeCastOp, vector::ReductionOp>();
    target.addLegalOp<arith::ConstantOp>();
    target.addLegalOp<memref::ExtractStridedMetadataOp>();

    moduleOp->walk([&](func::FuncOp funcOp) {
      {
        RewritePatternSet patterns(&getContext());
        patterns.add<ReductionOpPattern>(patterns.getContext(),
                                         enableTritonCompile);
        if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
          signalPassFailure();
        }
      }
      RewritePatternSet patterns(&getContext());
      hivmave::populateVectorToHIVMAVEConversionPatterns(patterns);
      if (failed(applyPartialConversion(funcOp, target, std::move(patterns)))) {
        signalPassFailure();
      }
    });
  }
};
} // namespace

void mlir::hivmave::populateVectorToHIVMAVEConversionPatterns(
    RewritePatternSet &patterns) {
  patterns.add<MaskedLoadOpPattern, LoadOpRewritePattern, StoreOpPattern,
               MaskedStoreOpPattern, ConstantMaskOpConversionPattern,
               CreateMaskOpConversionPattern, BroadcastOpPattern,
               VecInterleaveOpPattern, VecInterleaveOpPattern,
               VecDeinterleaveOpPattern, TransferReadOpPattern,
               TransferWriteOpPattern, VecGatherOpPattern, VecScatterOpPattern,
               VecBroadcastOpPattern, ShapeCastOpPattern>(
      patterns.getContext());
}

std::unique_ptr<Pass> mlir::createVectorToHIVMAVEConversionPass(
    const ConvertVectorToHIVMAVEOptions &options) {
  return std::make_unique<VectorToHIVMAVEPass>(options);
}
