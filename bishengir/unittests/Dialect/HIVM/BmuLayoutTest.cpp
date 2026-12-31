//===- BmuLayoutTest.cpp - BMU window bounds -----------------------------===//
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

#include "bishengir/Dialect/HIVM/Transforms/BmuLayout.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "gtest/gtest.h"

#include <limits>

using namespace mlir;
using namespace mlir::hivm::detail;

namespace {
TEST(BmuLayoutTest, ExcludeReservedSliceAndAlignmentPadding) {
  EXPECT_EQ(getBmuWindowAlignmentBytes(ModuleOp(), ::Buffer::UB), 32);
  EXPECT_EQ(getBmuAlignedWindowBase(1, 48, 32), 64);
  EXPECT_EQ(getBmuUsableWindowBytes(::Buffer::L1, 1, 4, 48, 32), 128);
  constexpr int64_t slice = 8192;
  EXPECT_EQ(getBmuUsableWindowBytes(::Buffer::UB, 46, 48, slice, 32), slice);
  EXPECT_EQ(getBmuUsableWindowBytes(::Buffer::UB, 47, 48, slice, 32), 0);
}

TEST(BmuLayoutTest, CheckEndWithoutOverflow) {
  constexpr auto limit = std::numeric_limits<int64_t>::max();
  EXPECT_TRUE(fitsBmuByteRange(limit - 1, 1, limit));
  EXPECT_FALSE(fitsBmuByteRange(limit - 1, 2, limit));
  EXPECT_TRUE(fitsBmuByteRange(32, 0, 32));
  EXPECT_FALSE(fitsBmuByteRange(-1, 1, 32));
  EXPECT_FALSE(fitsBmuByteRange(0, -1, 32));
}

TEST(BmuLayoutTest, CountOffsetAndStrideHoles) {
  MLIRContext context;
  auto f32 = Float32Type::get(&context);
  auto layout = StridedLayoutAttr::get(&context, 2, {8, 1});
  auto view = MemRefType::get({2, 3}, f32, layout);
  // The last element is at index 2 + 8 + 2.
  EXPECT_EQ(getBmuViewBytes(view, ValueRange{}), 52);
  EXPECT_EQ(getBmuViewBytes(MemRefType::get({0, 3}, f32), ValueRange{}), 0);
}

TEST(BmuLayoutTest, RejectUnknownAndOverflowingExtents) {
  MLIRContext context;
  auto f32 = Float32Type::get(&context);
  auto dynamic = MemRefType::get({ShapedType::kDynamic}, f32);
  EXPECT_FALSE(getBmuViewBytes(dynamic, ValueRange{}));
  auto huge = MemRefType::get({int64_t{1} << 62}, f32);
  EXPECT_FALSE(getBmuViewBytes(huge, ValueRange{}));
}
} // namespace
