//===- Helper.h --Helper functions for HIVMTileAndBindSubBlock pass--------===//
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

#ifndef BISHENGIR_DIALECT_HIVM_TILEANDBINDSUBBLOCKHELPER_H
#define BISHENGIR_DIALECT_HIVM_TILEANDBINDSUBBLOCKHELPER_H

#include "bishengir/Dialect/HFusion/Transforms/AutoSchedule/AutoScheduleBase.h"
#include "bishengir/Transforms/Transforms.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Support/LLVM.h"

#include <cstdint>

namespace mlir {
namespace hivm {

static constexpr llvm::StringLiteral toBeBubbleUpSlice = "to_be_bubbled_slice";
static constexpr llvm::StringLiteral toBeCancelOutInsertSlice =
    "to_be_canceled_out_insert_slice";
inline constexpr llvm::StringLiteral batchMatmulAttr = "batch_matmul";
inline constexpr llvm::StringLiteral tileAndSliceFailure =
    "tile_and_slice_failure";
constexpr llvm::StringLiteral tiledOp = "tiled_op";
// Module-level marker set by TileAndBindSubBlockPass when a tiling attempt is
// reverted via failAndRevert. Subsequent passes (e.g. OutlineScope) can check
// this attribute to fall back to sub-block 0 only behavior.
inline constexpr llvm::StringLiteral kTileAndBindSubBlockRevertedAttrName =
    "hivm.tile_and_bind_subblock_reverted";
static constexpr int kSubBlockDim = 2;
static constexpr int kMaxIterations = 50;

bool hasSameStaticBitSize(memref::ViewOp view);

// Mark this op, so it will be considered as candidate to be bubbled up.
void markCreatedExtractSliceOp(RewriterBase &rewriter, Operation *op,
                               int64_t tilingDim);

/// Return the marked axis, or -1 if the slice has no valid tiling dimension.
int64_t getBubbledTilingDim(Operation *op);

// Return true if this op is intented to be bubbled up.
bool isMarkedExtractSliceOp(Operation *op);

// Mark this op, so it will be considered as must be canceled out insert slice.
void markCreatedInsertSliceOp(RewriterBase &rewriter, Operation *op);

// Return true if this op is intented to be canceled out
bool isMarkedInsertSliceOp(Operation *op);

OpFoldResult calculateOffsetAtTilingDim(RewriterBase &rewriter, Location loc,
                                        scf::ForOp containingLoop,
                                        OpFoldResult singleTileSize);
OpFoldResult calculateOffsetAtTilingDim(RewriterBase &rewriter, Location loc,
                                        scf::ForOp containingLoop, Value input,
                                        int64_t tileDimension);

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
                                          scf::ForOp containingLoop);

LogicalResult findCorrespondingSizesOffsetsStrides(
    RewriterBase &rewriter, Value source, int64_t tilingDim,
    OpFoldResult offsetAtTileDim, OpFoldResult tileSize,
    SmallVector<OpFoldResult, 4> &mixedStrides,
    SmallVector<OpFoldResult, 4> &mixedOffsets,
    SmallVector<OpFoldResult, 4> &mixedSize, SmallVector<int64_t, 4> &newShape);

DenseSet<size_t> getExtractOrInsertDim(OffsetSizeAndStrideOpInterface op);
DenseSet<size_t> getIntersectionDims(DenseSet<size_t> dims1,
                                     const DenseSet<size_t> &dims2);

bool createdByTiling(OffsetSizeAndStrideOpInterface offsetSizeAndStrideOp,
                     int64_t tilingDim);

/// Intersect two intervals. Update the offset and size in the tile, and return
/// the start of the same intersection relative to the original slice.
OpFoldResult handleExtractOfExtract(OpFoldResult &offset, OpFoldResult &size,
                                    OpFoldResult tiledOffset,
                                    OpFoldResult tiledSize, Location loc,
                                    OpBuilder &builder);

int64_t calculateBufferSizeInBytes(ShapedType tiledType,
                                   ArrayRef<int64_t> originShape,
                                   int64_t tilingDim);
} // namespace hivm
} // namespace mlir

#endif // BISHENGIR_DIALECT_HIVM_TILEANDBINDSUBBLOCKHELPER_H
