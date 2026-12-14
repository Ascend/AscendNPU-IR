//===---------------- LowerStridedAlloc.cpp -------------------------------===//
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

#include "bishengir/Dialect/HIVM/Transforms/AlignBuffer/Util.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace {
/// Rewrite an allocation whose result carries a strided layout into a padded
/// dense allocation plus the view that carries that layout.
///
/// Only a view may keep a non-identity layout: the LLVM conversion rejects an
/// allocation with one ("layout maps must have been normalized away"). The
/// padded extent of a dimension is the ratio of the two strides around it,
/// because a dense buffer's stride is the product of its trailing extents, so
/// the rewritten allocation spans exactly the range the strided type addresses.
struct LowerStridedAlloc : public OpRewritePattern<memref::AllocOp> {
  using OpRewritePattern<memref::AllocOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::AllocOp alloc,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<MemRefType>(alloc.getType());
    if (!type || !type.hasStaticShape() || type.getRank() == 0)
      return failure();
    auto layout = dyn_cast<StridedLayoutAttr>(type.getLayout());
    if (!layout || layout.getOffset() != 0 || layout.getStrides().back() != 1)
      return failure();

    ArrayRef<int64_t> shape = type.getShape();
    ArrayRef<int64_t> strides = layout.getStrides();
    SmallVector<int64_t> padded(shape.begin(), shape.end());
    for (int64_t dim = 0; dim + 1 < type.getRank(); ++dim) {
      if (strides[dim + 1] <= 0 || strides[dim] % strides[dim + 1] != 0)
        return failure();
      padded[dim + 1] = strides[dim] / strides[dim + 1];
      if (padded[dim + 1] < shape[dim + 1])
        return failure();
    }
    // A contiguous layout is already dense, so there is nothing to rewrite.
    if (llvm::equal(padded, shape))
      return failure();

    MemRefType paddedType =
        MemRefType::Builder(type).setShape(padded).setLayout(
            MemRefLayoutAttrInterface());
    SmallVector<OpFoldResult> offsets(type.getRank(), rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> sizes;
    sizes.reserve(type.getRank());
    for (int64_t extent : shape)
      sizes.push_back(rewriter.getIndexAttr(extent));
    SmallVector<OpFoldResult> steps(type.getRank(), rewriter.getIndexAttr(1));
    Type viewType = memref::SubViewOp::inferRankReducedResultType(
        shape, paddedType, offsets, sizes, steps);
    if (viewType != type)
      return failure();

    auto paddedAlloc =
        rewriter.create<memref::AllocOp>(alloc.getLoc(), paddedType);
    if (auto alignment = alloc->getAttr("alignment"))
      paddedAlloc->setAttr("alignment", alignment);
    Value view = rewriter.create<memref::SubViewOp>(
        alloc.getLoc(), cast<MemRefType>(viewType), paddedAlloc, offsets, sizes,
        steps);
    rewriter.replaceOp(alloc, view);
    return success();
  }
};
} // namespace

void mlir::hivm::populateLowerStridedAllocPatterns(
    RewritePatternSet &patterns) {
  patterns.add<LowerStridedAlloc>(patterns.getContext());
}
