//===- BufferizationPropagateOp.cpp - Propagate patterns for bubble-up ----===//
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

#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/BubbleUpExtractSlice/BubbleUpUtils.h"
#include "bishengir/Dialect/HIVM/Transforms/BubbleUpExtractSlice/BufferizationBubbleUp.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/TileAndBindSubBlock/Helper.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"

#include "llvm/ADT/TypeSwitch.h"

#define DEBUG_TYPE "bufferization-bubble-up-propagate-op"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "]: " << X << "\n")

namespace mlir::hivm::detail {
namespace {

/// Apply the propagated tile on its axis and preserve all other extents.
FailureOr<std::tuple<SmallVector<OpFoldResult, 4>, SmallVector<OpFoldResult, 4>,
                     SmallVector<OpFoldResult, 4>>>
getSubViewParamsFromPropagatorResult(UnrealizedConversionCastOp propagateOp,
                                     PatternRewriter &rewriter) {
  Value source = propagateOp.getInputs()[0];
  if (!isa<MemRefType>(source.getType()))
    return failure();
  auto [tilingDim, tiledOffset, tiledSize] = getTilingDimInfo(propagateOp);

  SmallVector<OpFoldResult, 4> strides;
  SmallVector<OpFoldResult, 4> offsets;
  SmallVector<OpFoldResult, 4> sizes;
  SmallVector<int64_t, 4> newShape;
  if (failed(findCorrespondingSizesOffsetsStrides(
          rewriter, source, tilingDim, tiledOffset, tiledSize, strides, offsets,
          sizes, newShape)))
    return failure();

  return std::make_tuple(std::move(offsets), std::move(sizes),
                         std::move(strides));
}

// Keep existing users well-typed until each has absorbed the actual layout.
// This link carries no tile coordinates: its input is already sliced.
static Value adaptTileLayoutDown(Value tile, Type expected,
                                 PatternRewriter &rewriter) {
  if (tile.getType() == expected)
    return tile;
  auto link = rewriter.create<UnrealizedConversionCastOp>(tile.getLoc(),
                                                          expected, tile);
  link->setAttr(kBubbleUpPropagateLayoutDown, rewriter.getUnitAttr());
  return link.getResult(0);
}

static LogicalResult
materializeTileSubview(Value source, UnrealizedConversionCastOp propagateOp,
                       PatternRewriter &rewriter) {
  auto maybeParams =
      getSubViewParamsFromPropagatorResult(propagateOp, rewriter);
  if (failed(maybeParams))
    return failure();
  auto &[offsets, sizes, strides] = *maybeParams;

  auto tile = rewriter.create<memref::SubViewOp>(propagateOp.getLoc(), source,
                                                 offsets, sizes, strides);
  markCreatedExtractSliceOp(rewriter, tile,
                            getTilingDimInfo(propagateOp).tilingDim);
  rewriter.replaceOp(
      propagateOp,
      adaptTileLayoutDown(tile, propagateOp.getResult(0).getType(), rewriter));
  return success();
}

// Only the first non-unit axis represents contiguous slabs of the flat buffer.
static FailureOr<int64_t> getViewOuterDim(memref::ViewOp view) {
  auto type = view.getType();
  if (!type.getLayout().isIdentity() || !hasSameStaticBitSize(view))
    return failure();
  for (int64_t dim = 0; dim < type.getRank(); ++dim)
    if (type.getDimSize(dim) != 1)
      return dim;
  return failure();
}

static LogicalResult propagateUpView(memref::ViewOp view,
                                     UnrealizedConversionCastOp up,
                                     PatternRewriter &rewriter) {
  auto outer = getViewOuterDim(view);
  auto tile = getTilingDimInfo(up);
  auto expected = dyn_cast<MemRefType>(up.getResult(0).getType());
  if (failed(outer) || tile.tilingDim != *outer || !expected)
    return failure();
  auto tileType = getSlicedMemRefType(view.getType(), *outer);
  if (failed(tileType) || *tileType != expected)
    return failure();
  if (getConstantIntValue(view.getByteShift()).value_or(-1) != 0)
    return failure();

  // The tile is a contiguous block of rows of the flat byte buffer, so the
  // buffer itself can be tiled along its only dimension.
  Value source = view.getSource();
  auto byteType = getSlicedMemRefType(cast<MemRefType>(source.getType()), 0);
  if (failed(byteType))
    return failure();

  auto loop = findContainingTilingLoop(up);
  if (failed(loop))
    return failure();
  auto byteSize = getSingleTileSize(rewriter, up.getLoc(), source, 0, *loop);
  if (failed(byteSize) || !getConstantIntValue(*byteSize))
    return failure();
  auto byteOffset =
      calculateOffsetAtTilingDim(rewriter, up.getLoc(), *loop, source, 0);
  auto raw = createBubblePropagatorUpLinkBefore(
      up, source, *byteType, byteOffset, *byteSize, 0, rewriter);
  rewriter.replaceOpWithNewOp<memref::ViewOp>(
      up, *tileType, raw.getResult(0), view.getByteShift(), ValueRange{});
  return success();
}

static LogicalResult propagateDownView(memref::ViewOp view,
                                       UnrealizedConversionCastOp down,
                                       PatternRewriter &rewriter) {
  auto tile = getTilingDimInfo(down);
  auto outer = getViewOuterDim(view);
  if (failed(outer) || tile.tilingDim != 0 ||
      view.getSource() != down.getResult(0))
    return failure();
  auto tileType = getSlicedMemRefType(view.getType(), *outer);
  if (failed(tileType))
    return failure();
  // Slicing the outer extent only stays a view when the byte shift is 0;
  // the tiled buffer already starts at the tile boundary.
  if (getConstantIntValue(view.getByteShift()).value_or(-1) != 0)
    return failure();

  auto loop = findContainingTilingLoop(down);
  if (failed(loop))
    return failure();
  auto rowSize = getSingleTileSize(rewriter, down.getLoc(), view.getResult(),
                                   *outer, *loop);
  if (failed(rowSize) || !getConstantIntValue(*rowSize))
    return failure();
  auto rowOffset = calculateOffsetAtTilingDim(rewriter, down.getLoc(), *loop,
                                              view.getResult(), *outer);

  // Build a fresh view of the tiled flat buffer instead of mutating the old
  // one, then reconnect every existing user through down links so they keep
  // reading the full view.
  rewriter.setInsertionPoint(view);
  auto tiledView = rewriter.create<memref::ViewOp>(
      view.getLoc(), *tileType, down.getInputs()[0], view.getByteShift(),
      ValueRange{});
  insertDownPropagators(view, tiledView, rowOffset, *rowSize, *outer, rewriter);
  rewriter.eraseOp(view);
  if (down->use_empty())
    rewriter.eraseOp(down);
  return success();
}

} // namespace

// propagate up MemorySpaceCast Op
LogicalResult BufferizationPropagateUpPattern::propagateUpMemorySpaceCast(
    memref::MemorySpaceCastOp castOp, UnrealizedConversionCastOp propagateOp,
    PatternRewriter &rewriter) const {
  auto propagateResultType =
      dyn_cast<MemRefType>(propagateOp.getResult(0).getType());
  if (!propagateResultType)
    return failure();
  Value castSource = castOp.getSource();
  auto oldSourceType = dyn_cast<MemRefType>(castSource.getType());
  if (!oldSourceType)
    return failure();
  auto slicedSourceType =
      getSlicedMemRefType(oldSourceType, propagateResultType);
  MemRefType slicedCastResultType =
      MemRefType::Builder(slicedSourceType)
          .setMemorySpace(castOp.getType().getMemorySpace());

  auto tilingDimInfo = getTilingDimInfo(propagateOp);
  auto upOnSource = createBubblePropagatorUpLinkBefore(
      propagateOp, castSource, slicedSourceType, tilingDimInfo.offset,
      tilingDimInfo.size, tilingDimInfo.tilingDim, rewriter);
  auto newCastOp = rewriter.create<memref::MemorySpaceCastOp>(
      propagateOp.getLoc(), slicedCastResultType, upOnSource.getResult(0));
  rewriter.replaceOp(propagateOp, newCastOp);

  LDBG("Propagated up through memory_space_cast, new cast op is:\n "
       << newCastOp);
  return success();
}

LogicalResult BufferizationPropagateUpPattern::propagateUpAlloc(
    memref::AllocOp allocOp, UnrealizedConversionCastOp propagateOp,
    PatternRewriter &rewriter) const {

  auto propagateResultType =
      dyn_cast<MemRefType>(propagateOp.getResult(0).getType());
  if (!propagateResultType)
    return failure();

  auto maybeNewAlloc = createSlicedAllocLike(propagateOp, allocOp, rewriter);

  if (failed(maybeNewAlloc)) {
    LDBG("propagateUpAlloc createSlicedAllocLike failed for " << allocOp);
    return failure();
  }
  auto newAllocOp = maybeNewAlloc.value();

  auto [tilingDim, tiledOffset, tiledSize] = getTilingDimInfo(propagateOp);
  markTiledTightlyCoupledAllocIfNeeded(rewriter, allocOp.getResult(),
                                       tilingDim);
  insertDownPropagators(allocOp, newAllocOp, tiledOffset, tiledSize, tilingDim,
                        rewriter);
  LDBG("Propagated up to alloc, the new alloc is:\n " << newAllocOp);
  return success();
}

LogicalResult BufferizationPropagateUpPattern::propagateUpSubView(
    memref::SubViewOp subViewOp, UnrealizedConversionCastOp propagateOp,
    PatternRewriter &rewriter) const {
  auto [tilingDim, tiledOffset, tiledSize] = getTilingDimInfo(propagateOp);
  if (tilingDim == -1)
    return failure();

  auto srcRank = subViewOp.getSourceType().getRank();
  auto droppedDims = subViewOp.getDroppedDims();
  for (int64_t i = 0; i <= tilingDim && i < srcRank; i++) {
    if (droppedDims[i])
      tilingDim++;
  }

  auto loc = subViewOp.getLoc();
  auto offsets = subViewOp.getMixedOffsets();
  auto sizes = subViewOp.getMixedSizes();
  auto strides = subViewOp.getMixedStrides();
  if (getConstantIntValue(sizes[tilingDim]) !=
      subViewOp.getSourceType().getDimSize(tilingDim))
    return failure();

  rewriter.setInsertionPoint(propagateOp);
  handleExtractOfExtract(offsets[tilingDim], sizes[tilingDim], tiledOffset,
                         tiledSize, loc, rewriter);

  auto maybeSlicedType =
      getSlicedMemRefType(subViewOp.getSourceType(), tilingDim);
  if (failed(maybeSlicedType))
    return failure();
  auto slicedType = maybeSlicedType.value();
  // The propagator produces the tile of subViewOp's whole source, so it
  // carries the global tiling offset; the rebased value above only indexes
  // the new subview created on top of srcUp.
  auto srcUp = createBubblePropagatorUpLinkBefore(
      propagateOp, subViewOp.getSource(), slicedType, tiledOffset, tiledSize,
      tilingDim, rewriter);

  auto newSrc = srcUp->getResult(0);
  auto newSrcType = cast<MemRefType>(newSrc.getType());
  auto fullShape = cast<MemRefType>(memref::SubViewOp::inferResultType(
                                        newSrcType, offsets, sizes, strides))
                       .getShape();

  SmallVector<int64_t> reducedShape;
  for (size_t i = 0; i < fullShape.size(); i++) {
    if (!droppedDims[i])
      reducedShape.push_back(fullShape[i]);
  }

  auto newSubViewType = memref::SubViewOp::inferRankReducedResultType(
      reducedShape, newSrcType, offsets, sizes, strides);
  auto newOp = rewriter.create<memref::SubViewOp>(
      loc, cast<MemRefType>(newSubViewType), newSrc, offsets, sizes, strides);
  LDBG("Propagated up through subview " << subViewOp);
  rewriter.replaceOp(propagateOp, newOp);
  // The original subview is often left dead after the UCC is replaced, but
  // other users may still consume it (e.g. shared buffers during bubble-up).
  if (subViewOp->use_empty())
    rewriter.eraseOp(subViewOp);
  return success();
}

LogicalResult BufferizationPropagateUpPattern::propagateUpReinterpretCast(
    memref::ReinterpretCastOp castOp, UnrealizedConversionCastOp propagateOp,
    PatternRewriter &rewriter) const {
  return materializeTileSubview(castOp.getResult(), propagateOp, rewriter);
}

LogicalResult BufferizationPropagateUpPattern::propagateUpSelect(
    arith::SelectOp selectOp, UnrealizedConversionCastOp propagateOp,
    PatternRewriter &rewriter) const {
  auto slicedType = dyn_cast<MemRefType>(propagateOp.getResult(0).getType());
  if (!slicedType)
    return failure();

  auto tilingDimInfo = getTilingDimInfo(propagateOp);

  // Create up links on both select branches so propagation continues
  // up each chain independently.
  auto upTrue = createBubblePropagatorUpLink(
      selectOp.getTrueValue(), slicedType, tilingDimInfo.offset,
      tilingDimInfo.size, tilingDimInfo.tilingDim, rewriter);
  auto upFalse = createBubblePropagatorUpLink(
      selectOp.getFalseValue(), slicedType, tilingDimInfo.offset,
      tilingDimInfo.size, tilingDimInfo.tilingDim, rewriter);

  // Rebuild the select with the sliced branch results.
  rewriter.setInsertionPoint(selectOp);
  auto newSelect = rewriter.create<arith::SelectOp>(
      selectOp.getLoc(), selectOp.getCondition(), upTrue->getResult(0),
      upFalse->getResult(0));

  rewriter.replaceOp(propagateOp, newSelect);
  if (selectOp->use_empty())
    rewriter.eraseOp(selectOp);

  LDBG("Propagated up through arith.select " << selectOp);
  return success();
}

LogicalResult BufferizationPropagateUpPattern::propagateUpIfOp(
    scf::IfOp ifOp, UnrealizedConversionCastOp propagateOp,
    PatternRewriter &rewriter) const {
  auto slicedType = dyn_cast<MemRefType>(propagateOp.getResult(0).getType());
  if (!slicedType)
    return failure();

  // scf.if with results must have an else block.
  if (!ifOp.elseBlock())
    return failure();

  auto tilingDimInfo = getTilingDimInfo(propagateOp);

  // Identify which result the propagate op is on.
  Value input = propagateOp.getInputs()[0];
  auto ifResult = cast<OpResult>(input);
  unsigned resultNum = ifResult.getResultNumber();
  Type oldType = ifResult.getType();

  // Get the corresponding yield values from both branches.
  Value thenYieldVal = ifOp.thenYield()->getOperand(resultNum);
  Value elseYieldVal = ifOp.elseYield()->getOperand(resultNum);

  // Create up links on both yield values so propagation continues
  // up each branch independently.
  auto upThen = createBubblePropagatorUpLink(
      thenYieldVal, slicedType, tilingDimInfo.offset, tilingDimInfo.size,
      tilingDimInfo.tilingDim, rewriter);
  auto upElse = createBubblePropagatorUpLink(
      elseYieldVal, slicedType, tilingDimInfo.offset, tilingDimInfo.size,
      tilingDimInfo.tilingDim, rewriter);

  // Update yield operands and result type in-place.
  rewriter.modifyOpInPlace(ifOp, [&]() {
    ifOp.thenYield()->setOperand(resultNum, upThen->getResult(0));
    ifOp.elseYield()->setOperand(resultNum, upElse->getResult(0));
    ifResult.setType(slicedType);
  });

  // Insert down propagators for other users of this result so they
  // still see the original (full) type.
  SmallVector<OpOperand *> otherUses;
  for (auto &use : ifResult.getUses())
    if (use.getOwner() != propagateOp)
      otherUses.push_back(&use);
  for (auto *use : otherUses) {
    auto *user = use->getOwner();
    auto downProp = createBubblePropagatorDownWithType(
        oldType, ifResult, tilingDimInfo.offset, tilingDimInfo.size,
        tilingDimInfo.tilingDim, rewriter);
    rewriter.modifyOpInPlace(user, [&]() { use->set(downProp->getResult(0)); });
  }

  rewriter.replaceOp(propagateOp, ifResult);

  LDBG("Propagated up through scf.if " << ifOp);
  return success();
}

// PropagateUp pattern should be rewritten here.
LogicalResult BufferizationPropagateUpPattern::matchAndRewrite(
    UnrealizedConversionCastOp propagateOp, PatternRewriter &rewriter) const {
  if (!propagateOp->hasAttr(kBubbleUpPropagateUp))
    return failure();

  Value input = propagateOp.getInputs()[0];
  auto *defOp = input.getDefiningOp();
  if (!defOp)
    return failure();

  return TypeSwitch<Operation *, LogicalResult>(defOp)
      .Case([&](UnrealizedConversionCastOp op) {
        if (!op->hasAttr(kBubbleUpPropagateDown))
          return failure();
        if (getTilingDimInfo(propagateOp).tilingDim !=
            getTilingDimInfo(op).tilingDim)
          return failure();
        rewriter.replaceOp(propagateOp, op.getInputs()[0]);
        return success();
      })
      .Case([&](memref::MemorySpaceCastOp op) {
        return propagateUpMemorySpaceCast(op, propagateOp, rewriter);
      })
      .Case([&](memref::SubViewOp op) {
        return propagateUpSubView(op, propagateOp, rewriter);
      })
      .Case([&](memref::ViewOp op) {
        return propagateUpView(op, propagateOp, rewriter);
      })
      .Case([&](memref::AllocOp op) {
        return propagateUpAlloc(op, propagateOp, rewriter);
      })
      .Case([&](memref::ReinterpretCastOp op) {
        return propagateUpReinterpretCast(op, propagateOp, rewriter);
      })
      .Case([&](arith::SelectOp op) {
        return propagateUpSelect(op, propagateOp, rewriter);
      })
      .Case([&](scf::IfOp op) {
        return propagateUpIfOp(op, propagateOp, rewriter);
      })
      .Default([&](Operation *) { return failure(); });
}

LogicalResult BufferizationPropagateDownPattern::propagateDownMarkOp(
    annotation::MarkOp markOp, UnrealizedConversionCastOp propagateOp,
    PatternRewriter &rewriter) const {
  if (markOp.getSrc() != propagateOp.getResult(0))
    return failure();

  Value newValue = propagateOp.getInputs()[0];
  rewriter.modifyOpInPlace(markOp,
                           [&]() { markOp.getSrcMutable().set(newValue); });
  LDBG("Propagated down through annotation.mark " << markOp);
  if (propagateOp->use_empty())
    rewriter.eraseOp(propagateOp);
  return success();
}

static memref::SubViewOp getBlockAlignedLoadWindow(Value dst) {
  auto view = dst.getDefiningOp<memref::SubViewOp>();
  if (!view || !view.getSource().getDefiningOp<memref::AllocOp>())
    return {};
  auto type = view.getSourceType();
  if (!type.getRank() || !type.getLayout().isIdentity() ||
      view.getType().getRank() != type.getRank() ||
      view.getStaticStrides().back() != 1)
    return {};
  int64_t width = type.getShape().back();
  if (ShapedType::isDynamic(width) || width % mlir::utils::getNumPerBlock(type))
    return {};
  return view;
}

// ALIGN.V2 subtracts left_padding_num from the destination offset. With an
// aligned allocation and row pitch, the inner offset gives its DMA block
// residue.
static void rebaseLeftPadding(hivm::LoadOp load, memref::SubViewOp dst,
                              PatternRewriter &rewriter) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(load);
  Location loc = load.getLoc();
  Value offset = getValueOrCreateConstantIndexOp(rewriter, loc,
                                                 dst.getMixedOffsets().back());
  Value block = rewriter.create<arith::ConstantIndexOp>(
      loc, mlir::utils::getNumPerBlock(dst.getType()));
  Value padding = rewriter.createOrFold<arith::RemUIOp>(loc, offset, block);
  rewriter.modifyOpInPlace(
      load, [&] { load.getLeftPaddingNumMutable().assign(padding); });
}

LogicalResult BufferizationPropagateDownPattern::propagateDownLoadOp(
    hivm::LoadOp loadOp, UnrealizedConversionCastOp propagateOp,
    PatternRewriter &rewriter) const {
  if (loadOp.getDst() != propagateOp.getResult(0))
    return failure();

  // Subview dst slicing is handled by propagateDownSubView; only handle direct
  // alloc (or similar root) down links here.
  if (!traceDefOp<memref::AllocOp>(propagateOp.getInputs()[0]))
    return failure();

  Value newDst = propagateOp.getInputs()[0];
  auto propagateInputType = dyn_cast<MemRefType>(newDst.getType());
  if (!propagateInputType)
    return failure();

  auto tilingDimInfo = getTilingDimInfo(propagateOp);
  if (Value padding = loadOp.getLeftPaddingNum();
      tilingDimInfo.tilingDim == propagateInputType.getRank() - 1 && padding &&
      getConstantIntValue(padding) != 0) {
    auto window = getBlockAlignedLoadWindow(newDst);
    if (!window || loadOp.isSpanPaddedLoad())
      return failure();
    rebaseLeftPadding(loadOp, window, rewriter);
  }

  rewriter.modifyOpInPlace(loadOp,
                           [&]() { loadOp.getDstMutable().set(newDst); });

  auto slicedTensorType = RankedTensorType::get(
      propagateInputType.getShape(), propagateInputType.getElementType());

  Value loadSrc = loadOp.getSrc();
  auto oldSrcType = dyn_cast<MemRefType>(loadSrc.getType());
  auto slicedSrcType = getSlicedMemRefType(oldSrcType, slicedTensorType);

  UnrealizedConversionCastOp srcUp;
  if (auto *defOp = loadSrc.getDefiningOp();
      defOp && defOp->hasAttr(kBubbleUpPropagateUp)) {
    srcUp = cast<UnrealizedConversionCastOp>(defOp);
  } else {
    srcUp = createBubblePropagatorUpLinkBefore(
        loadOp, loadSrc, slicedSrcType, tilingDimInfo.offset,
        tilingDimInfo.size, tilingDimInfo.tilingDim, rewriter);
  }
  rewriter.modifyOpInPlace(
      loadOp, [&]() { loadOp.getSrcMutable().set(srcUp.getResult(0)); });

  LDBG("Propagated down through hivm.load " << loadOp);
  return success();
}

/// handleParallelLoop rewrites the parent scf.for bounds from the tile. That
/// is only valid when the tiled-axis offset is the loop IV itself (typically
/// `subview %alloc[%iv, 0]`). A nested dynamic column subview uses a constant
/// 0 offset on that axis and must take the generic path.
static bool subviewIndexesTilingDimWithLoopIV(memref::SubViewOp subViewOp,
                                              scf::ForOp loop,
                                              int64_t tilingDim) {
  if (tilingDim < 0)
    return false;
  auto offsets = subViewOp.getMixedOffsets();
  if (static_cast<size_t>(tilingDim) >= offsets.size())
    return false;
  Value offsetVal = dyn_cast<Value>(offsets[tilingDim]);
  return offsetVal && offsetVal == loop.getInductionVar();
}

static void sliceLoopBounds(scf::ForOp loop, OpFoldResult tiledOffset,
                            OpFoldResult tiledSize, PatternRewriter &rewriter) {
  rewriter.setInsertionPoint(loop);
  auto &lb = loop.getLowerBoundMutable();
  auto &ub = loop.getUpperBoundMutable();
  auto offsetVal =
      getValueOrCreateConstantIndexOp(rewriter, lb.get().getLoc(), tiledOffset);
  auto sizeVal =
      getValueOrCreateConstantIndexOp(rewriter, ub.get().getLoc(), tiledSize);
  Value newUb =
      rewriter.create<arith::AddIOp>(ub.get().getLoc(), offsetVal, sizeVal);
  newUb = rewriter.create<arith::MinSIOp>(newUb.getLoc(), newUb, ub.get());
  rewriter.modifyOpInPlace(loop, [&lb, &ub, offsetVal, newUb]() {
    lb.set(offsetVal);
    ub.set(newUb);
  });
}

template <typename OpTy>
static LogicalResult propagateTailClearAccess(OpTy op,
                                              UnrealizedConversionCastOp link,
                                              PatternRewriter &rewriter) {
  auto loop = dyn_cast<scf::ForOp>(op->getParentOp());
  auto [dim, tiledOffset, tiledSize] = getTilingDimInfo(link);
  if (!loop || !loop->hasAttr("packed_bool_tail_clear"))
    return failure();

  Value buffer = link.getInputs()[0];
  if (op.getIndices()[dim] != loop.getInductionVar()) {
    rewriter.modifyOpInPlace(
        op, [&op, buffer]() { op.getMemrefMutable().set(buffer); });
    if (link.use_empty())
      rewriter.eraseOp(link);
    return success();
  }

  if constexpr (std::is_same_v<OpTy, memref::StoreOp>)
    sliceLoopBounds(loop, tiledOffset, tiledSize, rewriter);

  rewriter.setInsertionPoint(op);
  Value offset =
      getValueOrCreateConstantIndexOp(rewriter, op.getLoc(), tiledOffset);
  Value localIndex = rewriter.create<arith::SubIOp>(
      op.getLoc(), loop.getInductionVar(), offset);
  rewriter.modifyOpInPlace(op, [&op, buffer, dim = dim, localIndex]() {
    op.getMemrefMutable().set(buffer);
    op.getIndicesMutable()[dim].set(localIndex);
  });
  if (link.use_empty())
    rewriter.eraseOp(link);
  return success();
}

static LogicalResult handleParallelLoop(scf::ForOp parallelLoopOp,
                                        memref::SubViewOp subViewOp,
                                        UnrealizedConversionCastOp propagateOp,
                                        PatternRewriter &rewriter) {
  auto [tilingDim, tiledOffset, tiledSize] = getTilingDimInfo(propagateOp);
  if (tilingDim == -1)
    return failure();
  sliceLoopBounds(parallelLoopOp, tiledOffset, tiledSize, rewriter);

  rewriter.setInsertionPoint(subViewOp);
  auto offsets = subViewOp.getMixedOffsets();
  auto sizes = subViewOp.getMixedSizes();
  handleExtractOfExtract(offsets[tilingDim], sizes[tilingDim], tiledOffset,
                         tiledSize, subViewOp.getLoc(), rewriter);
  rewriter.replaceOpWithNewOp<memref::SubViewOp>(
      subViewOp, propagateOp.getInputs()[0], offsets, sizes,
      subViewOp.getMixedStrides());
  if (propagateOp->use_empty())
    rewriter.eraseOp(propagateOp);
  return success();
}

LogicalResult BufferizationPropagateDownPattern::propagateDownSubView(
    memref::SubViewOp subViewOp, UnrealizedConversionCastOp propagateOp,
    PatternRewriter &rewriter) const {
  if (subViewOp.getSource() != propagateOp.getResult(0))
    return failure();

  auto oldSourceType = dyn_cast<MemRefType>(propagateOp.getResult(0).getType());
  // Sliced memref on the propagate-down input side (e.g. tiled alloc).
  Value slicedSource = propagateOp.getInputs()[0];
  auto slicedSourceType = dyn_cast<MemRefType>(slicedSource.getType());
  if (!oldSourceType || !slicedSourceType)
    return failure();
  if (oldSourceType.getRank() != slicedSourceType.getRank())
    return failure();

  auto [tilingDim, tiledOffset, tiledSize] = getTilingDimInfo(propagateOp);
  if (auto parallelLoopOp = dyn_cast<scf::ForOp>(subViewOp->getParentOp());
      parallelLoopOp && parallelLoopOp->hasAttr(hivm::ParallelLoopAttr::name) &&
      subviewIndexesTilingDimWithLoopIV(subViewOp, parallelLoopOp, tilingDim)) {
    return handleParallelLoop(parallelLoopOp, subViewOp, propagateOp, rewriter);
  }

  if (tilingDim == -1)
    return failure();
  auto newOffsets = subViewOp.getMixedOffsets();
  auto newSizes = subViewOp.getMixedSizes();
  auto newStrides = subViewOp.getMixedStrides();

  auto droppedDims = subViewOp.getDroppedDims();

  rewriter.setInsertionPoint(subViewOp);
  OpFoldResult childOffset = handleExtractOfExtract(
      newOffsets[tilingDim], newSizes[tilingDim], tiledOffset, tiledSize,
      subViewOp.getLoc(), rewriter);
  OpFoldResult childSize = newSizes[tilingDim];

  auto fullShape =
      cast<MemRefType>(memref::SubViewOp::inferResultType(
                           slicedSourceType, newOffsets, newSizes, newStrides))
          .getShape();

  SmallVector<int64_t> reducedShape;
  int64_t tilingDimOffset = 0;
  for (size_t i = 0; i < fullShape.size(); i++) {
    if (!droppedDims[i]) {
      reducedShape.push_back(fullShape[i]);
    } else if (static_cast<int64_t>(i) < tilingDim) {
      tilingDimOffset++;
    }
  }

  tilingDim -= tilingDimOffset;

  auto newSubViewType = memref::SubViewOp::inferRankReducedResultType(
      reducedShape, slicedSourceType, newOffsets, newSizes, newStrides);

  auto newOp = rewriter.create<memref::SubViewOp>(
      subViewOp.getLoc(), cast<MemRefType>(newSubViewType), slicedSource,
      newOffsets, newSizes, newStrides);
  for (auto attr : subViewOp->getAttrs()) {
    if (!newOp->hasAttr(attr.getName()))
      newOp->setAttr(attr.getName(), attr.getValue());
  }
  insertDownPropagators(subViewOp, newOp, childOffset, childSize, tilingDim,
                        rewriter);
  rewriter.eraseOp(subViewOp);
  if (propagateOp->use_empty())
    rewriter.eraseOp(propagateOp);
  LDBG("Propagated down through dynamic subview " << newOp);
  return success();
}

LogicalResult BufferizationPropagateDownPattern::propagateDownMemorySpaceCast(
    memref::MemorySpaceCastOp castOp, UnrealizedConversionCastOp propagateOp,
    PatternRewriter &rewriter) const {
  auto oldResultType = dyn_cast<MemRefType>(castOp.getResult().getType());
  auto newInput = propagateOp.getInputs()[0];
  auto newSourceType = dyn_cast<MemRefType>(newInput.getType());

  if (!oldResultType || !newSourceType)
    return failure();
  MemRefType newResultType =
      MemRefType::Builder(newSourceType)
          .setMemorySpace(oldResultType.getMemorySpace());
  rewriter.setInsertionPoint(castOp);
  auto newCastOp = rewriter.create<memref::MemorySpaceCastOp>(
      castOp.getLoc(), newResultType, newInput);
  auto [tilingDim, tiledOffset, tiledSize] = getTilingDimInfo(propagateOp);
  insertDownPropagators(castOp, newCastOp, tiledOffset, tiledSize, tilingDim,
                        rewriter);
  rewriter.eraseOp(castOp);
  if (propagateOp->use_empty())
    rewriter.eraseOp(propagateOp);
  return success();
}

// PropagateDown pattern should be written here.
LogicalResult BufferizationPropagateDownPattern::matchAndRewrite(
    UnrealizedConversionCastOp propagateOp, PatternRewriter &rewriter) const {
  if (!propagateOp->hasAttr(kBubbleUpPropagateDown))
    return failure();
  if (propagateOp.use_empty())
    return failure();

  // CSE may merge identical one-per-use down links into a multi-use UCC.
  SmallVector<Operation *> users;
  for (Operation *user : propagateOp.getResult(0).getUsers())
    users.push_back(user);

  bool changed = false;
  for (Operation *userOp : users) {
    if (!userOp->getBlock())
      continue;
    if (userOp->hasAttr(kBubbleUpPropagateUp) ||
        userOp->hasAttr(kBubbleUpPropagateDown))
      continue;

    LogicalResult result =
        TypeSwitch<Operation *, LogicalResult>(userOp)
            .Case([&](annotation::MarkOp op) {
              return propagateDownMarkOp(op, propagateOp, rewriter);
            })
            .Case([&](hivm::LoadOp op) {
              return propagateDownLoadOp(op, propagateOp, rewriter);
            })
            .Case<memref::LoadOp, memref::StoreOp>([&](auto op) {
              return propagateTailClearAccess(op, propagateOp, rewriter);
            })
            .Case([&](hivm::VBrcOp op) -> LogicalResult {
              if (getTilingDimInfo(propagateOp).tilingDim < 0 ||
                  op.getDst() != propagateOp.getResult(0) ||
                  !op.getSrc().getType().isIntOrFloat())
                return failure();
              rewriter.modifyOpInPlace(op, [&op, &propagateOp]() {
                op.getDstMutable().set(propagateOp.getInputs()[0]);
              });
              if (propagateOp.use_empty())
                rewriter.eraseOp(propagateOp);
              return success();
            })
            .Case([&](memref::ViewOp op) {
              return propagateDownView(op, propagateOp, rewriter);
            })
            .Case([&](memref::SubViewOp op) {
              if (op->hasAttr(toBeBubbleUpSlice)) {
                rewriter.replaceOp(op, propagateOp.getInputs()[0]);
                if (propagateOp->use_empty())
                  rewriter.eraseOp(propagateOp);
                return success();
              }
              return propagateDownSubView(op, propagateOp, rewriter);
            })
            .Case([&](memref::MemorySpaceCastOp op) {
              return propagateDownMemorySpaceCast(op, propagateOp, rewriter);
            })
            .Default([&](Operation *) { return failure(); });
    if (succeeded(result))
      changed = true;
  }

  return success(changed);
}

static LogicalResult propagateLayoutDown(UnrealizedConversionCastOp link,
                                         PatternRewriter &rewriter) {
  Value tile = link.getInputs()[0];
  auto tileType = cast<MemRefType>(tile.getType());
  bool changed = false;
  for (OpOperand &use : llvm::make_early_inc_range(link->getUses())) {
    Operation *user = use.getOwner();
    rewriter.setInsertionPoint(user);
    MemRefType resultType;
    if (auto view = dyn_cast<memref::SubViewOp>(user)) {
      auto fullType = cast<MemRefType>(memref::SubViewOp::inferResultType(
          tileType, view.getStaticOffsets(), view.getStaticSizes(),
          view.getStaticStrides()));
      auto [strides, offset] = getStridesAndOffset(fullType);
      auto dropped = view.getDroppedDims();
      SmallVector<int64_t> keptStrides;
      for (auto [dim, stride] : llvm::enumerate(strides))
        if (!dropped.test(dim))
          keptStrides.push_back(stride);
      resultType = MemRefType::Builder(view.getType())
                       .setLayout(StridedLayoutAttr::get(view.getContext(),
                                                         offset, keptStrides));
    } else if (auto spaceCast = dyn_cast<memref::MemorySpaceCastOp>(user)) {
      resultType = MemRefType::Builder(tileType).setMemorySpace(
          spaceCast.getType().getMemorySpace());
    } else if (user->hasAttr(kBubbleUpPropagateLayoutDown) ||
               isa<annotation::MarkOp, bufferization::ToTensorOp,
                   bufferization::MaterializeInDestinationOp,
                   hivm::HIVMStructuredOp, hivm::GatherLoadOp,
                   hivm::ScatterStoreOp, hivm::LocalLoadOp, hivm::LocalStoreOp,
                   memref::LoadOp, memref::StoreOp, memref::DimOp,
                   memref::ReinterpretCastOp>(user)) {
      rewriter.modifyOpInPlace(user, [&use, tile]() { use.set(tile); });
      changed = true;
      continue;
    } else {
      continue;
    }
    IRMapping mapping;
    mapping.map(link.getResult(0), tile);
    Operation *rebuilt = rewriter.clone(*user, mapping);
    rebuilt->getResult(0).setType(resultType);
    rewriter.replaceOp(user, adaptTileLayoutDown(rebuilt->getResult(0),
                                                 user->getResult(0).getType(),
                                                 rewriter));
    changed = true;
  }
  if (link.use_empty()) {
    rewriter.eraseOp(link);
    return success();
  }
  return success(changed);
}

LogicalResult BufferizationPropagatePostProcessPattern::matchAndRewrite(
    UnrealizedConversionCastOp propagateOp, PatternRewriter &rewriter) const {
  if (propagateOp->hasAttr(kBubbleUpPropagateLayoutDown))
    return propagateLayoutDown(propagateOp, rewriter);
  if (!propagateOp->hasAttr(kBubbleUpPropagateUp))
    return failure();
  return materializeTileSubview(propagateOp.getInputs()[0], propagateOp,
                                rewriter);
}

} // namespace mlir::hivm::detail
