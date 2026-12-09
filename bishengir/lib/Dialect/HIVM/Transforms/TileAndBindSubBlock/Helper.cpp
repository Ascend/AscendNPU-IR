//===- Helper.cpp --Helper functions for HIVMTileAndBindSubBlock pass -----===//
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
//============================================================================//

#include "bishengir/Dialect/HIVM/Transforms/TileAndBindSubBlock/Helper.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/SCF/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SetOperations.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"
#include <cstddef>
#include <optional>

namespace mlir {
namespace hivm {

namespace {
FailureOr<int64_t> getTilingFactor(scf::ForOp containingLoop) {
  auto upperBound =
      containingLoop.getUpperBound().getDefiningOp<arith::ConstantIndexOp>();
  if (!upperBound)
    return failure();
  if (upperBound.value() <= 0)
    return failure();
  return upperBound.value();
}
// Coordinate of boundary i in a balanced partition: ceil(i * size / count).
AffineExpr getTileBoundary(AffineExpr i, int64_t size, int64_t count) {
  return i * (size / count) + (i * (size % count)).ceilDiv(count);
}
} // namespace

bool hasSameStaticBitSize(memref::ViewOp view) {
  auto source = view.getSource().getType();
  auto result = view.getType();
  if (!source.hasStaticShape() || !result.hasStaticShape())
    return false;

  auto layout = mlir::DataLayout::closest(view);
  auto totalBits = [&layout](MemRefType type) {
    return layout.getTypeSizeInBits(type.getElementType()) *
           static_cast<uint64_t>(type.getNumElements());
  };
  return totalBits(source) == totalBits(result);
}

void markCreatedExtractSliceOp(RewriterBase &rewriter, Operation *op,
                               int64_t tilingDim) {
  rewriter.modifyOpInPlace(op, [&]() {
    op->setAttr(toBeBubbleUpSlice, rewriter.getI64IntegerAttr(tilingDim));
  });
}

void markCreatedInsertSliceOp(RewriterBase &rewriter, Operation *op) {
  rewriter.modifyOpInPlace(op, [&]() {
    op->setAttr(toBeCancelOutInsertSlice, UnitAttr::get(rewriter.getContext()));
  });
}

bool isMarkedExtractSliceOp(Operation *op) {
  return getBubbledTilingDim(op) >= 0;
}

int64_t getBubbledTilingDim(Operation *op) {
  auto slice = dyn_cast_or_null<OffsetSizeAndStrideOpInterface>(op);
  if (!slice)
    return -1;
  auto attr = op->getAttrOfType<IntegerAttr>(toBeBubbleUpSlice);
  if (!attr || !attr.getType().isSignlessInteger(64))
    return -1;
  int64_t axis = attr.getInt();
  if (axis < 0 || axis >= static_cast<int64_t>(slice.getStaticSizes().size()))
    return -1;
  return axis;
}

bool isMarkedInsertSliceOp(Operation *op) {
  return op->hasAttrOfType<UnitAttr>(toBeCancelOutInsertSlice);
}

int64_t calculateBufferSizeInBytes(ShapedType tiledType,
                                   ArrayRef<int64_t> originShape,
                                   int64_t tilingDim) {
  if (tiledType.getRank() != static_cast<int64_t>(originShape.size()))
    llvm::report_fatal_error(
        "odd tiling buffer size calculation requires matching ranks");
  if (tilingDim < 0 || tilingDim >= tiledType.getRank())
    llvm::report_fatal_error(
        "odd tiling buffer size calculation got invalid tiling dimension");

  int64_t numElements = 1;
  ArrayRef<int64_t> tiledShape = tiledType.getShape();
  for (auto [idx, size] : llvm::enumerate(tiledShape)) {
    if (!ShapedType::isDynamic(size)) {
      numElements *= size;
      continue;
    }
    if (static_cast<int64_t>(idx) != tilingDim ||
        ShapedType::isDynamic(originShape[idx]))
      llvm::report_fatal_error(
          "odd tiling buffer size calculation only supports one dynamic "
          "tiled dimension with static original size");

    int64_t originalDimSize = originShape[idx];
    int64_t subBlockDim = static_cast<int64_t>(kSubBlockDim);
    numElements *=
        static_cast<int64_t>(llvm::divideCeil(originalDimSize, subBlockDim));
  }

  int64_t bitWidth =
      static_cast<int64_t>(tiledType.getElementType().getIntOrFloatBitWidth());
  int64_t bitsToByte = static_cast<int64_t>(utils::kBitsToByte);
  return numElements *
         static_cast<int64_t>(llvm::divideCeil(bitWidth, bitsToByte));
}

OpFoldResult calculateOffsetAtTilingDim(RewriterBase &rewriter, Location loc,
                                        scf::ForOp containingLoop,
                                        OpFoldResult singleTileSize) {
  AffineExpr mulExpr =
      rewriter.getAffineSymbolExpr(0) * rewriter.getAffineSymbolExpr(1);
  OpFoldResult offsetAtTileDim = affine::makeComposedFoldedAffineApply(
      rewriter, loc, mulExpr,
      {containingLoop.getInductionVar(), singleTileSize});
  return offsetAtTileDim;
}

OpFoldResult calculateOffsetAtTilingDim(RewriterBase &rewriter, Location loc,
                                        scf::ForOp containingLoop,
                                        Value toBeTiledVal,
                                        int64_t tileDimension) {
  if (!isa<ShapedType>(toBeTiledVal.getType()))
    llvm::report_fatal_error(
        "expected shaped type in calculateOffsetAtTilingDim");
  auto inputType = cast<ShapedType>(toBeTiledVal.getType());
  auto dimSize = inputType.getShape()[tileDimension];
  auto maybeTilingFactor = getTilingFactor(containingLoop);
  if (failed(maybeTilingFactor))
    llvm::report_fatal_error("failed to get tiling factor");
  int64_t tilingFactor = maybeTilingFactor.value();

  if (!ShapedType::isDynamic(dimSize) && tilingFactor > kSubBlockDim &&
      dimSize % tilingFactor != 0) {
    auto boundary =
        getTileBoundary(rewriter.getAffineSymbolExpr(0), dimSize, tilingFactor);
    return affine::makeComposedFoldedAffineApply(
        rewriter, loc, boundary,
        {getAsOpFoldResult(containingLoop.getInductionVar())});
  }

  OpFoldResult tileStride;
  if (ShapedType::isDynamic(dimSize)) {
    Value dimVal;
    if (isa<TensorType>(inputType)) {
      dimVal = rewriter.create<tensor::DimOp>(loc, toBeTiledVal, tileDimension);
    } else {
      dimVal = rewriter.create<memref::DimOp>(loc, toBeTiledVal, tileDimension);
    }
    AffineExpr d0;
    bindDims(rewriter.getContext(), d0);
    auto ceilDivMap = AffineMap::get(/*dimCount=*/1, /*symbolCount=*/0,
                                     d0.ceilDiv(tilingFactor));
    tileStride = affine::makeComposedFoldedAffineApply(rewriter, loc,
                                                       ceilDivMap, {dimVal});
  } else {
    tileStride = getAsIndexOpFoldResult(
        rewriter.getContext(), llvm::divideCeil(dimSize, tilingFactor));
  }

  AffineExpr mulExpr =
      rewriter.getAffineSymbolExpr(0) * rewriter.getAffineSymbolExpr(1);
  return affine::makeComposedFoldedAffineApply(
      rewriter, loc, mulExpr, {containingLoop.getInductionVar(), tileStride});
}

/// This function calculates the tile size by dividing the dimension size
/// by the containing loop's split factor (using ceiling division).
///
/// For static dimensions: tile_size = ceil(dim_size / tiling_factor)
/// For dynamic dimensions: creates affine operations to compute at runtime
///
/// @param input The input tensor to be tiled
/// @return The computed tile size as an OpFoldResult, or failure if the
///         static dimension size is less than the loop split count
FailureOr<OpFoldResult> getSingleTileSize(OpBuilder &builder, Location loc,
                                          Value input, int64_t tileDimension,
                                          scf::ForOp containingLoop) {
  // Extract the dimension size to be tiled
  auto inputType = dyn_cast<ShapedType>(input.getType());
  if (!inputType)
    return failure();
  auto inputShape = inputType.getShape();

  if (tileDimension >= inputType.getRank())
    return failure();

  auto maybeTilingFactor = getTilingFactor(containingLoop);
  if (failed(maybeTilingFactor))
    return failure();

  if (maybeTilingFactor.value() < 0)
    return containingLoop.emitError("UpperBound is less than 0");
  size_t denominator = static_cast<size_t>(maybeTilingFactor.value());

  // Case 1: Static dimension - compute tile size at compile time
  if (!ShapedType::isDynamic(inputShape[tileDimension])) {
    auto dimensionSize = static_cast<size_t>(inputShape[tileDimension]);
    if (dimensionSize < denominator) {
      return emitError(loc)
             << "dimension size (" << dimensionSize
             << ") is less than minimum tile size (" << denominator << ")";
    }
    // can be fully divided
    size_t tileSize = llvm::divideCeil(dimensionSize, denominator);
    if (dimensionSize % denominator == 0) {
      return getAsIndexOpFoldResult(builder.getContext(), tileSize);
    }
    // Tile i spans [ceil(i * size / count), ceil((i + 1) * size / count)).
    AffineExpr iv = builder.getAffineSymbolExpr(0);
    AffineExpr tileSizeExpr =
        getTileBoundary(iv + 1, dimensionSize, denominator) -
        getTileBoundary(iv, dimensionSize, denominator);
    Value inductionVar = containingLoop.getInductionVar();
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(containingLoop.getBody());
    auto finalTileSize = affine::makeComposedAffineApply(
        builder, loc, tileSizeExpr, {getAsOpFoldResult(inductionVar)});
    return getAsOpFoldResult(finalTileSize);
  }

  // Case 2: Dynamic dimension - generate runtime computation
  // Create affine expression: ceil(dim0 / tilingFactor)
  AffineExpr dim0;
  bindDims(builder.getContext(), dim0);
  auto ceilDivMap = AffineMap::get(/*dimCount=*/1, /*symbolCount=*/0,
                                   dim0.ceilDiv(maybeTilingFactor.value()));
  Value dimVal;
  if (isa<TensorType>(inputType)) {
    dimVal = builder.create<tensor::DimOp>(loc, input, tileDimension);
  } else {
    dimVal = builder.create<memref::DimOp>(loc, input, tileDimension);
  }
  auto tileSizeOp = builder.create<affine::AffineApplyOp>(loc, ceilDivMap,
                                                          ValueRange{dimVal});
  return getAsOpFoldResult(tileSizeOp);
}

LogicalResult findCorrespondingSizesOffsetsStrides(
    RewriterBase &rewriter, Value source, int64_t tilingDim,
    OpFoldResult offsetAtTileDim, OpFoldResult tileSize,
    SmallVector<OpFoldResult, 4> &mixedStrides,
    SmallVector<OpFoldResult, 4> &mixedOffsets,
    SmallVector<OpFoldResult, 4> &mixedSize,
    SmallVector<int64_t, 4> &newShape) {
  auto type = cast<ShapedType>(source.getType());
  if (tilingDim < 0 || tilingDim >= type.getRank())
    return failure();
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    bool tiled = dim == tilingDim;
    mixedStrides.push_back(rewriter.getIndexAttr(1));
    mixedOffsets.push_back(tiled ? offsetAtTileDim : rewriter.getIndexAttr(0));
    OpFoldResult size =
        tiled
            ? tileSize
            : linalg::createFoldedDimOp(rewriter, source.getLoc(), source, dim);
    mixedSize.push_back(size);
    newShape.push_back(
        getConstantIntValue(size).value_or(ShapedType::kDynamic));
  }
  return success();
}

static std::optional<ShapedType>
getOriginalType(OffsetSizeAndStrideOpInterface offsetSizeAndStrideOp) {
  if (auto op = dyn_cast<tensor::ExtractSliceOp>(
          offsetSizeAndStrideOp.getOperation()))
    return op.getSourceType();
  if (auto op =
          dyn_cast<tensor::InsertSliceOp>(offsetSizeAndStrideOp.getOperation()))
    return op.getDestType();
  if (auto op =
          dyn_cast<memref::SubViewOp>(offsetSizeAndStrideOp.getOperation()))
    return op.getSourceType();
  llvm::report_fatal_error("There should not be such case");
  return std::nullopt;
}

DenseSet<size_t> getExtractOrInsertDim(OffsetSizeAndStrideOpInterface op) {
  auto originalType = getOriginalType(op);
  if (!originalType.has_value()) {
    return {};
  }
  auto extractSize = op.getStaticSizes();
  DenseSet<size_t> extractDims;
  for (size_t dim = 0; dim < extractSize.size(); dim++) {
    if (ShapedType::isDynamic(extractSize[dim]) ||
        extractSize[dim] != originalType->getDimSize(dim)) {
      extractDims.insert(dim);
    }
  }
  return extractDims;
}

DenseSet<size_t> getIntersectionDims(DenseSet<size_t> dims1,
                                     const DenseSet<size_t> &dims2) {
  llvm::set_intersect(dims1, dims2);
  return dims1;
}

static bool checkStridesCreatedByTiling(llvm::ArrayRef<int64_t> strides) {
  // Check Strides
  // We only support unstrided slice now
  for (auto stride : strides) {
    if (stride != 1)
      return false;
  }
  return true;
}

static FailureOr<std::pair<int64_t, int64_t>>
checkSizesCreatedByTiling(ArrayRef<int64_t> sizes, ArrayRef<int64_t> srcShape,
                          size_t tilingDim, scf::ForOp tilingLoop) {
  // Check Sizes
  // All sizes should match source shape except at tiling dim
  assert(srcShape.size() == sizes.size());
  for (size_t dim = 0; dim < srcShape.size(); dim++) {
    if (dim == tilingDim)
      continue;
    if (srcShape[dim] != sizes[dim])
      return failure();
  }
  // At tiling dim, size should be source shape divided by tileCounts
  // Find tileCount, which should be upper bound of normalized tiling loop.
  if (!scf::utils::isNormalized(tilingLoop))
    return failure();
  auto upperBoundOp =
      tilingLoop.getUpperBound().getDefiningOp<arith::ConstantIndexOp>();
  if (!upperBoundOp)
    return failure();
  int64_t tileCounts = upperBoundOp.value();
  // Can be fully divided.
  if (srcShape[tilingDim] % tileCounts != 0)
    return failure();
  int64_t tileSize = srcShape[tilingDim] / tileCounts;
  // And extractSlize at tiling dim should be tile size.
  if (tileSize != sizes[tilingDim])
    return failure();
  return std::make_pair(tileSize, tileCounts);
}

static FailureOr<int64_t>
calculateMapWithN(OpBuilder &builder, affine::AffineApplyOp offsetAffineMap,
                  int64_t n) {
  // Compute the offset when loop index is 2
  SmallVector<Attribute> tileOffsets2;
  if (failed(offsetAffineMap.getAffineMap().constantFold(
          {builder.getI64IntegerAttr(n)}, tileOffsets2))) {
    return false;
  }
  auto tileOffsetAttr2 = dyn_cast<IntegerAttr>(tileOffsets2[0]);
  if (!tileOffsetAttr2)
    return false;
  return tileOffsetAttr2.getInt();
}

static bool calculateMapAndVerifyResult(OpBuilder &builder,
                                        affine::AffineApplyOp offsetAffineMap,
                                        int64_t n, int64_t expectedResult) {
  // Compute the offset when loop index is 0
  auto calculatedResult = calculateMapWithN(builder, offsetAffineMap, n);
  // Offset at loop 0 should be 0
  return !failed(calculatedResult) && calculatedResult == expectedResult;
}

static bool checkOffsetsCreatedByTiling(ArrayRef<int64_t> staticOffsets,
                                        ArrayRef<OpFoldResult> mixedOffsets,
                                        ArrayRef<int64_t> srcShape,
                                        size_t tilingDim, scf::ForOp tilingLoop,
                                        int64_t tileSize, int64_t tileCounts) {
  OpBuilder builder(tilingLoop->getContext());
  // Check offset
  // Offsets at non-tiling dim should be 0
  for (size_t dim = 0; dim < staticOffsets.size(); dim++) {
    if (dim == tilingDim)
      continue;
    if (staticOffsets[dim] != 0)
      return false;
  }

  // Offset at tiling dim should be tileSize * loop index;
  // First check the affine map is calculating N * tileSize;
  // Use mixed offsets: getOffsets() only lists SSA values for dynamic
  // dimensions, so indexing it by tilingDim is invalid when that offset is
  // folded into static attributes alongside other dynamic operands.
  Value tilingOffsetVal =
      llvm::dyn_cast_if_present<Value>(mixedOffsets[tilingDim]);
  if (!tilingOffsetVal)
    return false;
  auto offsetAffineMap = tilingOffsetVal.getDefiningOp<affine::AffineApplyOp>();
  // If it's created by tiling, then the offset at tiling dim must be
  // calculated by AffineApplyOp.
  if (!offsetAffineMap)
    return false;
  // This map should only take 1 operand
  if (offsetAffineMap.getMapOperands().size() != 1)
    return false;
  // and the operand has to be the loop index
  auto blockArg = dyn_cast<BlockArgument>(offsetAffineMap.getMapOperands()[0]);
  if (!blockArg || blockArg != tilingLoop.getInductionVar())
    return false;

  // Verify offsets at multiple loop index
  if ( // Offset at loop 0 should be 0.
      !calculateMapAndVerifyResult(builder, offsetAffineMap, 0, 0) ||
      // At iteration 1, offset should equals to tile size.
      !calculateMapAndVerifyResult(builder, offsetAffineMap, 1, tileSize) ||
      // The diff of offset between tiling loop 1 and 2 should be tile size too.
      !calculateMapAndVerifyResult(builder, offsetAffineMap, 2,
                                   tileSize + tileSize) ||
      // Offset at last iteration should be shape - tilesize.
      !calculateMapAndVerifyResult(builder, offsetAffineMap, tileCounts - 1,
                                   srcShape[tilingDim] - tileSize)) {
    return false;
  }

  // All checked
  return true;
}

bool createdByTiling(OffsetSizeAndStrideOpInterface offsetSizeAndStrideOp,
                     int64_t tilingDim) {
  // Get tiling loop
  auto tilingLoop = offsetSizeAndStrideOp->getParentOfType<scf::ForOp>();
  if (!tilingLoop)
    return false;

  if (!checkStridesCreatedByTiling(offsetSizeAndStrideOp.getStaticStrides()))
    return false;

  auto originalShape = getOriginalType(offsetSizeAndStrideOp);
  auto maybeTileSizeCountPair = checkSizesCreatedByTiling(
      offsetSizeAndStrideOp.getStaticSizes(), originalShape->getShape(),
      tilingDim, tilingLoop);
  if (failed(maybeTileSizeCountPair))
    return false;
  auto tileSize = maybeTileSizeCountPair.value().first;
  auto tileCount = maybeTileSizeCountPair.value().second;
  if (!checkOffsetsCreatedByTiling(offsetSizeAndStrideOp.getStaticOffsets(),
                                   offsetSizeAndStrideOp.getMixedOffsets(),
                                   originalShape->getShape(), tilingDim,
                                   tilingLoop, tileSize, tileCount)) {
    return false;
  }

  // All checked, we are safe to conclude this insert is from tiling.
  return true;
}

OpFoldResult handleExtractOfExtract(OpFoldResult &offset, OpFoldResult &size,
                                    OpFoldResult tiledOffset,
                                    OpFoldResult tiledSize, Location loc,
                                    OpBuilder &builder) {
  auto lb = getValueOrCreateConstantIndexOp(builder, loc, tiledOffset);
  auto ub = getValueOrCreateConstantIndexOp(builder, loc, tiledSize);
  auto curLB = getValueOrCreateConstantIndexOp(builder, loc, offset);
  auto curUB = getValueOrCreateConstantIndexOp(builder, loc, size);
  if (getConstantIntValue(offset).value_or(ShapedType::kDynamic) == 0) {
    auto sizeInt = getConstantIntValue(size).value_or(ShapedType::kDynamic);
    auto tiledSizeInt =
        getConstantIntValue(tiledSize).value_or(ShapedType::kDynamic);
    if (!ShapedType::isDynamicShape({sizeInt, tiledSizeInt}) &&
        2 * tiledSizeInt == sizeInt) {
      size = tiledSize;
      return tiledOffset;
    }
    lb = builder.createOrFold<arith::MinSIOp>(loc, lb, curUB);
    curUB = builder.createOrFold<arith::SubIOp>(loc, curUB, lb);
    curUB = builder.createOrFold<arith::MinSIOp>(loc, curUB, ub);
    size = curUB;
    return lb;
  }

  // Clip both ends in tile-local coordinates. Clamping the start also
  // keeps an empty window on the right at the tile's one-past-end offset.
  Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value relativeStart = builder.createOrFold<arith::SubIOp>(loc, curLB, lb);
  Value relativeEnd =
      builder.createOrFold<arith::AddIOp>(loc, relativeStart, curUB);
  Value start = builder.createOrFold<arith::MaxSIOp>(loc, relativeStart, zero);
  start = builder.createOrFold<arith::MinSIOp>(loc, start, ub);
  Value end = builder.createOrFold<arith::MinSIOp>(loc, relativeEnd, ub);
  end = builder.createOrFold<arith::MaxSIOp>(loc, start, end);
  offset = getAsOpFoldResult(start);
  size =
      getAsOpFoldResult(builder.createOrFold<arith::SubIOp>(loc, end, start));
  Value sliceStart = builder.createOrFold<arith::SubIOp>(loc, lb, curLB);
  sliceStart = builder.createOrFold<arith::MaxSIOp>(loc, sliceStart, zero);
  return getAsOpFoldResult(
      builder.createOrFold<arith::MinSIOp>(loc, sliceStart, curUB));
}

} // namespace hivm
} // namespace mlir
