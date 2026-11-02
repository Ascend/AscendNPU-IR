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
