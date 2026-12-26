//===- GuardCVPipelineEligibility.cpp - Check merged CV scopes ------------===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
//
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

#include "Util.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir {
namespace hivm {
#define GEN_PASS_DEF_GUARDCVPIPELINEELIGIBILITY
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"

namespace {

// Nested scopes are part of the merged stage. Any sibling scope can
// participate in pipelining, even when it is not itself merged.
bool hasSingleMergedStage(scf::ForOp loop) {
  auto scopes = loop.getBody()->getOps<ScopeOp>();
  return llvm::hasSingleElement(scopes) &&
         (*scopes.begin())->hasAttr(kCVMergedScopeAttrName);
}

struct GuardCVPipelineEligibilityPass
    : public impl::GuardCVPipelineEligibilityBase<
          GuardCVPipelineEligibilityPass> {
  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (isCVPipelineSnapshot(func) || hasLegacyCVPipelinedLoop(func))
      return;

    SmallVector<scf::ForOp> rejected;
    func.walk([&](scf::ForOp loop) {
      if (loop->hasAttr(CVPipelinedLoopAttr::name) &&
          hasSingleMergedStage(loop))
        rejected.push_back(loop);
    });
    rollbackCVPipeline(func, rejected);
  }
};

} // namespace

std::unique_ptr<Pass> createGuardCVPipelineEligibilityPass() {
  return std::make_unique<GuardCVPipelineEligibilityPass>();
}

} // namespace hivm
} // namespace mlir
