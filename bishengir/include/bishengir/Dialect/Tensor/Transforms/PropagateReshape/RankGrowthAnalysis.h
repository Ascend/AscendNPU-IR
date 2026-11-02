//===- RankGrowthAnalysis.h - Pure slice shape planning ---------*- C++ -*-===//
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

#ifndef BISHENGIR_DIALECT_TENSOR_TRANSFORMS_PROPAGATERESHAPE_RANKGROWTHANALYSIS_H
#define BISHENGIR_DIALECT_TENSOR_TRANSFORMS_PROPAGATERESHAPE_RANKGROWTHANALYSIS_H

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/SmallBitVector.h"
#include <limits>
#include <numeric>
#include <optional>
#include <set>

namespace mlir::tensor::reshape_utils {

/// Both shapes are in the full, non-rank-reduced expanded index space.
/// No builder, shape operation or IR mutation is needed to construct this plan.
struct SliceRankGrowthPlan {
  SmallVector<int64_t> subviewShape, superviewShape;
  SmallVector<ReassociationIndices> fullReassociation, subReassociation;
};

/// Undo rank reduction on an already expanded subview shape. This is the pure
/// counterpart of getUndroppedExpandedSubviewShape in PropagateReshape utils.
inline SmallVector<int64_t>
getUndroppedExpandedShape(ArrayRef<int64_t> shape,
                          ArrayRef<ReassociationIndices> reassociation,
                          const llvm::SmallBitVector &dropped) {
  SmallVector<int64_t> result;
  unsigned group = 0;
  for (unsigned i = 0; i < dropped.size(); ++i) {
    if (dropped.test(i))
      result.push_back(1);
    else {
      for (int64_t dim : reassociation[group++])
        result.push_back(shape[dim]);
    }
  }
  return result;
}

namespace rank_growth_detail {
inline bool multiply(int64_t a, int64_t b, int64_t &result) {
  if (a < 0 || b < 0 || (b && a > std::numeric_limits<int64_t>::max() / b))
    return false;
  result = a * b;
  return true;
}

/// Infer the expanded superview shape (`srcShape`) from the expanded subview
/// shape (`resultShape`) and the subview slice stride. `innermostStride` is
/// the innermost superview stride, which is 1 for tensor (identity) layouts.
/// This is the reference implementation used by the rewriter.
inline bool adjustSubviewExpansion(int64_t totalSrc, int64_t innermostStride,
                                   int64_t operandStride,
                                   SmallVector<int64_t> &resultShape,
                                   SmallVector<int64_t> &srcShape) {
  int64_t k = (int64_t)resultShape.size();
  if (k == 0)
    return false;

  // Step 1: Calculate the number of elements spanned by a unit increment along
  // dimension i
  SmallVector<int64_t> inner(k);
  inner[k - 1] = 1;
  for (int i = k - 2; i >= 0; --i) {
    if (resultShape[i + 1] <= 0)
      return false;
    inner[i] = inner[i + 1] * resultShape[i + 1];
  }

  // Step 2: Calculate subview result strides
  SmallVector<int64_t> resStrides(k);
  for (int i = 0; i < k; ++i) {
    resStrides[i] = operandStride * innermostStride * inner[i];
  }

  // Step 3: Calculate subview operand strides: [1, 1, ..., T]
  SmallVector<int64_t> subStrides(k, 1);
  subStrides[k - 1] = operandStride;

  // Step 4: Calculate srcMemref strides
  SmallVector<int64_t> srcStrides(k);
  for (int i = 0; i < k; ++i) {
    if (resStrides[i] % subStrides[i] != 0)
      return false;
    srcStrides[i] = resStrides[i] / subStrides[i];
  }

  if (srcStrides[k - 1] != innermostStride)
    return false;

  // Step 5: Calculate dimensions from last to first.
  srcShape.resize(k);
  srcShape[k - 1] = -1;
  for (int i = k - 2; i >= 0; --i) {
    if (srcStrides[i + 1] == 0 || srcStrides[i] % srcStrides[i + 1] != 0) {
      return false;
    }
    srcShape[i + 1] = srcStrides[i] / srcStrides[i + 1];
  }
  int64_t runningProduct = 1;
  for (int i = 1; i < k; ++i) {
    if (srcShape[i] <= 0)
      return false;
    runningProduct *= srcShape[i];
  }

  if (runningProduct == 0 || totalSrc % runningProduct != 0) {
    return false;
  }
  srcShape[0] = totalSrc / runningProduct;

  // Verify result
  int64_t total = std::accumulate(srcShape.begin(), srcShape.end(), 1LL,
                                  std::multiplies<int64_t>());
  if (total != totalSrc)
    return false;
  return true;
}

/// Shape-only mirror of adjustSubviewExpansion for tensor (identity) layouts.
/// The last subview stride is cancelled; outer strides retain the slice stride.
/// The two functions must stay behaviorally identical: the differential unit
/// test in bishengir/unittests/Dialect/Tensor/RankGrowthAnalysisTest.cpp locks
/// them together.
inline bool expandSuperview(int64_t extent, int64_t stride,
                            SmallVector<int64_t> &shape) {
  if (shape.empty() || extent < 0 || stride <= 0)
    return false;
  int64_t product = 1;
  for (unsigned i = 1; i < shape.size(); ++i) {
    int64_t factor = shape[i];
    if (i + 1 == shape.size() && !multiply(factor, stride, factor))
      return false;
    if (factor <= 0 || !multiply(product, factor, product))
      return false;
    shape[i] = factor;
  }
  if (extent % product)
    return false;
  shape[0] = extent / product;
  return true;
}

/// Shape-only version of getExtendHyperrectangleFromArray. Only distinct
/// coordinates are stored (not every repeated coordinate as in the rewriter).
inline std::optional<SmallVector<int64_t>>
hyperrectangle(ArrayRef<int64_t> shape, int64_t extent, int64_t offset,
               int64_t size, int64_t stride) {
  if (shape.empty() || extent < 0 || offset < 0 || size <= 0 || stride <= 0)
    return std::nullopt;
  SmallVector<int64_t> rowStrides(shape.size());
  int64_t product = 1;
  for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
    rowStrides[i] = product;
    if (shape[i] <= 0 || !multiply(product, shape[i], product))
      return std::nullopt;
  }
  if (product != extent || offset >= extent ||
      size - 1 > (extent - 1 - offset) / stride)
    return std::nullopt;
  if (offset == 0 && stride == 1 && size == extent)
    return SmallVector<int64_t>(shape.begin(), shape.end());
  if (size == 1)
    return SmallVector<int64_t>(shape.size(), 1);
  for (unsigned i = 0; i < shape.size(); ++i) {
    if (stride % rowStrides[i])
      continue;
    int64_t step = stride / rowStrides[i];
    int64_t coordinate = (offset / rowStrides[i]) % shape[i];
    if (step > 0 && size - 1 <= (shape[i] - 1 - coordinate) / step) {
      SmallVector<int64_t> result(shape.size(), 1);
      result[i] = size;
      return result;
    }
  }
  SmallVector<std::set<int64_t>> coordinates(shape.size());
  for (int64_t k = 0; k < size; ++k) {
    int64_t position = offset + k * stride;
    for (unsigned i = 0; i < shape.size(); ++i) {
      coordinates[i].insert(position / rowStrides[i]);
      position %= rowStrides[i];
    }
  }
  SmallVector<int64_t> result;
  product = 1;
  for (const auto &values : coordinates) {
    int64_t step = 0, previous = *values.begin();
    for (int64_t value : values) {
      if (value == *values.begin())
        continue;
      if (step && value - previous != step)
        return std::nullopt;
      step = value - previous;
      previous = value;
    }
    result.push_back(values.size());
    if (!multiply(product, values.size(), product))
      return std::nullopt;
  }
  if (product != size)
    return std::nullopt;
  return result;
}
} // namespace rank_growth_detail

/// Plan the same subview/superview expansions as getSliceModifyingOp, without
/// creating tensor.dim, arithmetic, attributes or any other IR. expandedRef is
/// already undropped; isSubview says whether it describes the subview. nullopt
/// means unsupported/unknown (NOT "no rank growth"). Only tensor slices apply;
/// callers distinguish not-applicable by testing the operation kind first.
inline std::optional<SliceRankGrowthPlan>
getSliceRankGrowthPlan(Operation *operation,
                       ArrayRef<ReassociationIndices> reassociation,
                       ArrayRef<int64_t> expandedRef, bool isSubview) {
  Value subview, superview;
  SmallVector<OpFoldResult> offsets, sizes, strides;
  llvm::SmallBitVector dropped;
  if (auto op = dyn_cast<ExtractSliceOp>(operation)) {
    subview = op.getResult();
    superview = op.getSource();
    offsets = op.getMixedOffsets();
    sizes = op.getMixedSizes();
    strides = op.getMixedStrides();
    dropped = op.getDroppedDims();
  } else if (auto op = dyn_cast<InsertSliceOp>(operation)) {
    subview = op.getSource();
    superview = op.getDest();
    offsets = op.getMixedOffsets();
    sizes = op.getMixedSizes();
    strides = op.getMixedStrides();
    dropped = op.getDroppedDims();
  } else {
    return std::nullopt;
  }
  auto subType = dyn_cast<RankedTensorType>(subview.getType());
  auto superType = dyn_cast<RankedTensorType>(superview.getType());
  if (!subType || !superType || dropped.size() != superType.getRank())
    return std::nullopt;
  unsigned expectedGroups =
      isSubview ? dropped.size() - dropped.count() : dropped.size();
  if (reassociation.size() != expectedGroups)
    return std::nullopt;
  SliceRankGrowthPlan plan;
  unsigned inputGroup = 0, nextFull = 0, nextSub = 0, subDim = 0;
  for (unsigned i = 0; i < dropped.size(); ++i) {
    unsigned count =
        isSubview && dropped.test(i) ? 1 : reassociation[inputGroup++].size();
    ReassociationIndices full, sub;
    for (unsigned j = 0; j < count; ++j) {
      full.push_back(nextFull++);
      if (!dropped.test(i))
        sub.push_back(nextSub++);
    }
    plan.fullReassociation.push_back(full);
    if (!dropped.test(i))
      plan.subReassociation.push_back(sub);
    int64_t superExtent = superType.getDimSize(i);
    int64_t subExtent = dropped.test(i) ? 1 : subType.getDimSize(subDim++);
    SmallVector<int64_t> superShape, subShape;
    for (int64_t dim : full) {
      if (static_cast<size_t>(dim) >= expandedRef.size())
        return std::nullopt;
      superShape.push_back(expandedRef[dim]);
    }
    subShape = superShape;
    if (superExtent != subExtent || ShapedType::isDynamic(superExtent)) {
      unsigned nonUnits =
          llvm::count_if(superShape, [](int64_t d) { return d != 1; });
      if (nonUnits <= 1) {
        auto it = llvm::find_if(superShape, [](int64_t d) { return d != 1; });
        unsigned dim = it == superShape.end() ? 0 : it - superShape.begin();
        if (superShape.empty())
          return std::nullopt;
        superShape[dim] = superExtent;
        subShape[dim] =
            getConstantIntValue(sizes[i]).value_or(ShapedType::kDynamic);
      } else {
        auto offset = getConstantIntValue(offsets[i]);
        auto size = getConstantIntValue(sizes[i]);
        auto stride = getConstantIntValue(strides[i]);
        if (!offset || !size || !stride ||
            llvm::any_of(superShape, [](int64_t d) { return d <= 0; }))
          return std::nullopt;
        if (isSubview && !rank_growth_detail::expandSuperview(
                             superExtent, *stride, superShape))
          return std::nullopt;
        auto shape = rank_growth_detail::hyperrectangle(
            superShape, superExtent, *offset, *size, *stride);
        if (!shape)
          return std::nullopt;
        subShape = std::move(*shape);
      }
    }
    plan.superviewShape.append(superShape);
    plan.subviewShape.append(subShape);
  }
  return plan;
}
} // namespace mlir::tensor::reshape_utils
#endif
