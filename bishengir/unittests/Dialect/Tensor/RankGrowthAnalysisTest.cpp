//===- RankGrowthAnalysisTest.cpp - Slice rank planning unit tests --------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
// Differential tests for the shape-only slice rank planning helpers. The
// rewriter uses `adjustSubviewExpansion`; `expandSuperview` below is its
// tensor (identity layout) mirror. Rule B accepts a match when the plan below
// cannot be computed, so the two must agree or a drifted mirror silently
// disables the rank-growth guard.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Tensor/Transforms/PropagateReshape/RankGrowthAnalysis.h"

#include "bishengir/Dialect/Tensor/Transforms/PropagateReshape/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "gtest/gtest.h"

#include <string>

using namespace mlir;
using namespace mlir::tensor::reshape_utils;

namespace {

std::string toString(ArrayRef<int64_t> shape) {
  std::string text = "[";
  for (auto [index, dim] : llvm::enumerate(shape)) {
    if (index)
      text += ", ";
    text += std::to_string(dim);
  }
  return text + "]";
}

// Run both implementations on the same input and require identical acceptance
// and identical output. `innermostStride` is 1 for the tensor layouts that
// `expandSuperview` specialises.
void checkSameResult(ArrayRef<int64_t> shape, int64_t extent, int64_t stride) {
  SmallVector<int64_t> referenceShape(shape);
  SmallVector<int64_t> adjustedShape;
  bool adjusted = rank_growth_detail::adjustSubviewExpansion(
      extent, /*innermostStride=*/1, stride, referenceShape, adjustedShape);

  SmallVector<int64_t> expandedShape(shape);
  bool expanded =
      rank_growth_detail::expandSuperview(extent, stride, expandedShape);

  ASSERT_EQ(adjusted, expanded) << "extent=" << extent << " stride=" << stride
                                << " shape=" << toString(shape);
  if (!adjusted)
    return;

  ASSERT_EQ(adjustedShape, expandedShape)
      << "extent=" << extent << " stride=" << stride
      << " shape=" << toString(shape)
      << " adjustSubviewExpansion=" << toString(adjustedShape)
      << " expandSuperview=" << toString(expandedShape);

  int64_t elementCount = 1;
  for (int64_t dim : adjustedShape)
    elementCount *= dim;
  ASSERT_EQ(elementCount, extent) << "extent=" << extent << " stride=" << stride
                                  << " shape=" << toString(shape)
                                  << " adjusted=" << toString(adjustedShape);
}

} // namespace

// Every output of `adjustSubviewExpansion` must be reproduced by
// `expandSuperview`, and both must reject the same inputs.
TEST(RankGrowthAnalysisTest, ExpandSuperviewMirrorsAdjustSubviewExpansion) {
  // All shapes of rank 1..5 with dimensions in {1, 2, 3, 4}, all small slice
  // strides, and extents covering exact and inexact factorizations. This is
  // deterministic and covers the cases the rewriter can produce.
  for (unsigned rank = 1; rank <= 5; ++rank) {
    SmallVector<int64_t> shape(rank, 1);
    while (true) {
      for (int64_t stride = 1; stride <= 4; ++stride) {
        for (int64_t extent = 0; extent <= 64; ++extent) {
          checkSameResult(shape, extent, stride);
          if (::testing::Test::HasFatalFailure())
            return;
        }
      }

      // Advance the shape like an odometer over {1, 2, 3, 4}.
      unsigned index = 0;
      while (index < rank && ++shape[index] > 4) {
        shape[index] = 1;
        ++index;
      }
      if (index == rank)
        break;
    }
  }
}

namespace {

// Compare the complete analysis with the mixed shapes consumed by the rewrite,
// including its failure paths and rank-reduced reassociations.
void checkSlicePlan(StringRef sourceType, StringRef resultType,
                    StringRef offsets, StringRef sizes, StringRef strides,
                    ArrayRef<ReassociationIndices> reassociation,
                    ArrayRef<int64_t> expandedRef, SliceReference reference,
                    std::optional<unsigned> exceededBound = std::nullopt) {
  MLIRContext context;
  context.loadDialect<func::FuncDialect, tensor::TensorDialect>();
  std::string ir = "func.func @slice(%src: " + sourceType.str() +
                   ", %n: index) -> " + sourceType.str() +
                   " {\n %slice = tensor.extract_slice %src" + offsets.str() +
                   " " + sizes.str() + " " + strides.str() + " : " +
                   sourceType.str() + " to " + resultType.str() +
                   "\n %insert = tensor.insert_slice %slice into %src" +
                   offsets.str() + " " + sizes.str() + " " + strides.str() +
                   " : " + resultType.str() + " into " + sourceType.str() +
                   "\n return %insert : " + sourceType.str() + "\n}";
  auto module = parseSourceString<ModuleOp>(ir, &context);
  ASSERT_TRUE(module) << ir;
  PatternRewriter rewriter(&context);
  SmallVector<Operation *> slices;
  module->walk([&](Operation *op) {
    if (isa<tensor::ExtractSliceOp, tensor::InsertSliceOp>(op))
      slices.push_back(op);
  });
  for (Operation *op : slices) {
    SCOPED_TRACE(ir);
    SCOPED_TRACE(op->getName().getStringRef().str());
    auto plan =
        getSliceRankGrowthPlan(op, reassociation, expandedRef, reference);
    SmallVector<OpFoldResult> mixedRef;
    for (int64_t dim : expandedRef)
      mixedRef.push_back(
          ShapedType::isDynamic(dim)
              ? OpFoldResult{cast<func::FuncOp>(op->getParentOp())
                                 .getArgument(1)}
              : OpFoldResult{rewriter.getI64IntegerAttr(dim)});
    SmallVector<OpFoldResult> newOffsets, newSizes, newStrides, subShape,
        superShape;
    SmallVector<ReassociationIndices> newReassociation;
    bool isSubview = reference == SliceReference::Subview;
    LogicalResult result = failure();
    if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op)) {
      result = getExtractSliceModifyingOp(
          rewriter, slice, reassociation, mixedRef, isSubview, newOffsets,
          newSizes, newStrides, superShape, newReassociation);
      subShape = newSizes;
    } else {
      result = getInsertSliceModifyingOp(
          rewriter, cast<tensor::InsertSliceOp>(op), reassociation, mixedRef,
          isSubview, newOffsets, newSizes, newStrides, subShape, superShape,
          newReassociation);
    }
    ASSERT_EQ(plan.has_value(), succeeded(result));
    if (!plan)
      continue;
    EXPECT_EQ(plan->subviewShape, convertToConstantValues(subShape));
    EXPECT_EQ(plan->superviewShape, convertToConstantValues(superShape));
    if (exceededBound) {
      Value superview = isa<tensor::ExtractSliceOp>(op)
                            ? cast<tensor::ExtractSliceOp>(op).getSource()
                            : cast<tensor::InsertSliceOp>(op).getDest();
      EXPECT_TRUE(exceedsEntryRankWithUnitDims(superview, plan->superviewShape,
                                               *exceededBound));
    }
  }
}
} // namespace

TEST(RankGrowthAnalysisTest, SlicePlanMatchesRewriteShapes) {
  // Enumerate offsets, sizes and strides across contiguous and non-rectangular
  // slices. Both extract and insert use the same expanded superview reference.
  for (int64_t offset = 0; offset < 12; ++offset)
    for (int64_t stride = 1; stride <= 3; ++stride)
      for (int64_t size = 1; offset + (size - 1) * stride < 12; ++size)
        checkSlicePlan("tensor<12xf32>",
                       "tensor<" + std::to_string(size) + "xf32>",
                       "[" + std::to_string(offset) + "]",
                       "[" + std::to_string(size) + "]",
                       "[" + std::to_string(stride) + "]", {{0, 1, 2}},
                       {2, 2, 3}, SliceReference::Superview);

  checkSlicePlan("tensor<24xf32>", "tensor<6xf32>", "[1]", "[6]", "[2]",
                 {{0, 1}}, {2, 3}, SliceReference::Subview);
  checkSlicePlan("tensor<1x12xf32>", "tensor<6xf32>", "[0, 0]", "[1, 6]",
                 "[1, 1]", {{0, 1}}, {1, 2, 3}, SliceReference::Subview);
  checkSlicePlan("tensor<1x12xf32>", "tensor<6xf32>", "[0, 0]", "[1, 6]",
                 "[1, 1]", {{0}, {1, 2}}, {1, 2, 6}, SliceReference::Superview);
  checkSlicePlan("tensor<?x12xf32>", "tensor<?x6xf32>", "[0, 0]", "[%n, 6]",
                 "[1, 1]", {{0, 1}, {2}}, {ShapedType::kDynamic, 1, 6},
                 SliceReference::Subview);
  checkSlicePlan("tensor<?x12xf32>", "tensor<?x6xf32>", "[0, 0]", "[%n, 6]",
                 "[1, 1]", {{0}, {1, 2}}, {ShapedType::kDynamic, 2, 6},
                 SliceReference::Superview);
  // The check must reject this candidate when an earlier rewrite has grown
  // beyond the frozen entry rank: 12x8 becomes 1x12x8 using unit axes only.
  checkSlicePlan("tensor<12x8xf32>", "tensor<6x8xf32>", "[0, 0]", "[6, 8]",
                 "[1, 1]", {{0, 1}, {2}}, {1, 6, 8}, SliceReference::Subview,
                 /*exceededBound=*/2);
}
