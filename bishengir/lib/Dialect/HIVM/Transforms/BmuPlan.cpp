//===- BmuPlan.cpp - Route BMU planning optimizations --------------------===//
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

#include "BmuPlan/UbRegionPlanner.h"
#include "bishengir/Dialect/BMU/IR/BMU.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir {
#define GEN_PASS_DEF_BMUPLAN
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {

/// Gate planning on a device entry point and a BMU-capable target.
bool isSupportedBmuEntry(func::FuncOp funcOp) {
  return hacc::utils::isDeviceEntry(funcOp) &&
         bmu::isBMUTargetSupported(funcOp->getParentOfType<ModuleOp>());
}

struct BmuPlanPass : public impl::BmuPlanBase<BmuPlanPass> {
  using BmuPlanBase::BmuPlanBase;

  void runOnOperation() override;
};

} // namespace

/// Route enabled BMU optimizations for supported device entries.
void BmuPlanPass::runOnOperation() {
  if (!enabled)
    return;
  func::FuncOp funcOp = getOperation();
  if (!isSupportedBmuEntry(funcOp))
    return;

  bmu_plan::planUbRegion(funcOp);
}

/// Construct the function pass used by the pipeline and pass registration.
std::unique_ptr<Pass> mlir::hivm::createBmuPlanPass() {
  return std::make_unique<BmuPlanPass>();
}
