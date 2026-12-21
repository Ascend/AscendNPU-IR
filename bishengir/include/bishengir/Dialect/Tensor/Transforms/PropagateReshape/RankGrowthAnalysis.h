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

#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "llvm/ADT/SmallBitVector.h"
#include <optional>

namespace mlir::tensor::reshape_utils {

enum class SliceReference { Subview, Superview };

/// Both shapes are in the full, non-rank-reduced expanded index space.
/// No builder, shape operation or IR mutation is needed to construct this plan.
struct SliceRankGrowthPlan {
  SmallVector<int64_t> subviewShape, superviewShape;
  SmallVector<ReassociationIndices> fullReassociation;
};

/// Undo rank reduction on an already expanded subview shape.
SmallVector<int64_t>
getUndroppedExpandedShape(ArrayRef<int64_t> shape,
                          ArrayRef<ReassociationIndices> reassociation,
                          const llvm::SmallBitVector &dropped);

/// Plan slice expansion without mutating IR. expandedRef is already undropped.
/// nullopt means unsupported/unknown, not an absence of rank growth.
std::optional<SliceRankGrowthPlan>
getSliceRankGrowthPlan(Operation *operation,
                       ArrayRef<ReassociationIndices> reassociation,
                       ArrayRef<int64_t> expandedRef, SliceReference reference);

namespace rank_growth_detail {
/// Reference layout calculation used by the slice rewriter, including memrefs.
bool adjustSubviewExpansion(int64_t totalSrc, int64_t innermostStride,
                            int64_t operandStride,
                            SmallVector<int64_t> &resultShape,
                            SmallVector<int64_t> &srcShape);

/// Shape-only tensor-layout counterpart, checked against the reference in
/// tests.
bool expandSuperview(int64_t extent, int64_t stride,
                     SmallVector<int64_t> &shape);
} // namespace rank_growth_detail
} // namespace mlir::tensor::reshape_utils

#endif
