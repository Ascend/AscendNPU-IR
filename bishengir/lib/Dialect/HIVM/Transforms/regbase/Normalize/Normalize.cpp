//===-------- Normalize.cpp -------------------------------------*- C++ -*-===//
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

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/NormalizePatterns.h"
#include "bishengir/Dialect/HIVM/Transforms/NormalizeTraitsBase.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
#define GEN_PASS_DEF_HIVMNORMALIZE
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

namespace mlir::hivm {

thread_local bool isRegbasedArch{false};
thread_local bool isMembasedArch{false};
thread_local bool isAscend950{false};

struct NormalizeHIVMPass
    : public impl::HIVMNormalizeBase<NormalizeHIVMPass> {
  using impl::HIVMNormalizeBase<NormalizeHIVMPass>::HIVMNormalizeBase;
  void runOnOperation() override {
    ModuleOp moduleOp = getOperation()->getParentOfType<ModuleOp>();

    isRegbasedArch = hacc::utils::isRegBasedArch(moduleOp);
    isMembasedArch = hacc::utils::isMemBasedArch(moduleOp);
    isAscend950 = hacc::utils::isAscend950(moduleOp);
    // Reject anything that is not regbased. Testing !isRegbasedArch (instead
    // of isMembasedArch) keeps the invariant the patterns rely on: inside this
    // pass the target is always regbased.
    if (!isRegbasedArch) {
      getOperation()->emitError(
          "hivm-normalize-ops only supports regbased targets");
      signalPassFailure();
      return;
    }

    auto *context = &getContext();
    RewritePatternSet patterns(context);
    populateNormalizeF16ToF32Patterns(patterns);
    populateNormalizeTrigPatterns(patterns, enableHighPrecision);
    populateNormalizeMulRecPatterns(patterns);
    populateNormalizeModPatterns(patterns);
    populateNormalizeArithmeticPatterns(patterns);
    populateNormalizePrimaryMathPatterns(patterns);
    populateNormalizeCastingPatterns(patterns);
    populateNormalizeGatherIndexPatterns(patterns);
    populateNormalizeComparisonCleanupPatterns(patterns);
    populateNormalizePreReductionPatterns(patterns);
    populateNormalizeShiftI8ToI16(patterns);
    populateNormalizeI8ToTargetPatterns(patterns);
    populateNormalizeLateMathPatterns(patterns);
    populateNormalizeReluPatterns(patterns);
    populateNormalizeReductionPatterns(patterns);
    populateNormalizeScalarLikeHIVMPatterns(patterns);
    populateNormalizeI1ToTargetPatterns(patterns);
    populateNormalizePreFinalArithmeticPatterns(patterns);
    populateNormalizeFinalCastingPatterns(patterns);
    populateNormalizeFinalReductionPatterns(patterns);
    // "NonDense" means the broadcast source is a scalar-like shaped value,
    // but not an arith.constant dense tensor. Dense constants are handled by
    // populateNormalizeScalarLikeHIVMPatterns above; this late pass extracts
    // the single runtime value and rebuilds the broadcast.
    populateNormalizeNonDenseScalarLikeBroadcastPatterns(patterns);
    populateNormalizeFinalArithmeticPatterns(patterns);
    populateNormalizeAtomicPatterns(
        patterns, hacc::utils::supportsRegBaseVectorLowering(moduleOp));
    populateNormalizeSortPatterns(patterns);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

std::unique_ptr<Pass> createHIVMNormalizeOpsPass() {
  return std::make_unique<NormalizeHIVMPass>();
}

} // namespace mlir::hivm
