//===- Normalize.cpp --------------------------------------------*- C++ -*-===//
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

#include "bishengir/Dialect/HFusion/Transforms/regbase/NormalizePatterns.h"
#include "bishengir/Dialect/HFusion/Transforms/regbase/NormalizeTraitsBase.h"
#include "bishengir/Dialect/HFusion/Transforms/regbase/RegBaseArchUtils.h"

#define DEBUG_TYPE "hfusion-normalize-ops"

namespace mlir::hfusion {

thread_local bool archisModFma{false};
thread_local bool isRegbasedArch{false};
thread_local bool isMembasedArch{false};
thread_local bool isAscend950{false};

void populateNormalizeHFusionRegBasePatterns(RewritePatternSet &patterns,
                                             bool enableHighPrecision,
                                             bool enableFastDiv,
                                             bool enableDivRemPow2,
                                             bool supportsRegBaseAtomic) {
  populateNormalizeF16ToF32Patterns(patterns);
  populateNormalizeTrigPatterns(patterns, enableHighPrecision);
  populateNormalizeI8I32CmpPatterns(patterns);
  populateNormalizeMulRecPatterns(patterns);
  populateNormalizeModPatterns(patterns);
  populateNormalizeConstDivRemPatterns(patterns, enableDivRemPow2);
  populateNormalizeCmpToCastPatterns(patterns);
  populateNormalizeArithmeticPatterns(patterns, enableFastDiv);
  populateNormalizePrimaryMathPatterns(patterns);
  populateNormalizeCastingPatterns(patterns);
  populateNormalizeGatherIndexPatterns(patterns);
  populateNormalizeF8ToF16Patterns(patterns);
  populateNormalizeComparisonCleanupPatterns(patterns);
  populateNormalizeBitwiseComparisonPatterns(patterns);
  populateNormalizePreReductionPatterns(patterns);
  populateNormalizeShiftI8ToI16(patterns);
  populateNormalizeI8ToTargetPatterns(patterns);
  populateNormalizeLateMathPatterns(patterns);
  populateNormalizeReductionPatterns(patterns);
  populateNormalizePreScalarCastingPatterns(patterns);
  populateNormalizeScalarLikeHFusionPatterns(patterns);
  populateNormalizeI1ToTargetPatterns(patterns);
  populateNormalizePreFinalArithmeticPatterns(patterns);
  populateNormalizeFinalCastingPatterns(patterns);
  populateNormalizeFinalReductionPatterns(patterns);
  populateNormalizeNonDenseScalarLikeBroadcastPatterns(patterns);
  populateNormalizeFinalArithmeticPatterns(patterns);
  populateNormalizeCmpVnePatterns(patterns);
  populateNormalizeAtomicPatterns(patterns, supportsRegBaseAtomic);
  populateNormalizeSortPatterns(patterns);
}

LogicalResult runNormalizeRegBase(Operation *op, bool enableHighPrecision,
                                  bool enableFastDiv, bool enableDivRemPow2,
                                  bool enableFma) {
  ModuleOp moduleOp = op->getParentOfType<ModuleOp>();
  archisModFma = enableFma;
  isRegbasedArch = hacc::utils::isRegBasedArch(moduleOp);
  isMembasedArch = hacc::utils::isMemBasedArch(moduleOp);
  isAscend950 = hacc::utils::isAscend950(moduleOp);

  RewritePatternSet patterns(op->getContext());
  populateNormalizeHFusionRegBasePatterns(
      patterns, enableHighPrecision, enableFastDiv, enableDivRemPow2,
      hacc::utils::supportsRegBaseVectorLowering(moduleOp));
  if (failed(applyPatternsGreedily(op, std::move(patterns))))
    return failure();
  // Software-atomic ops must be fully decomposed here; anything that survives
  // would fall into the late HIVM path and fail far from the root cause.
  if (NormalizeTraitsBase::isAscend950() && failed(checkIsLegalAtomicOp(op)))
    return failure();
  return success();
}

} // namespace mlir::hfusion
