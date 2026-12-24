//===- UbRegionPlanner.h - Plan UB regions for repeating loops ------------===//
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

#ifndef BISHENGIR_LIB_DIALECT_HIVM_TRANSFORMS_BMUPLAN_UBREGIONPLANNER_H
#define BISHENGIR_LIB_DIALECT_HIVM_TRANSFORMS_BMUPLAN_UBREGIONPLANNER_H

namespace mlir::func {
class FuncOp;
}

namespace mlir::hivm::bmu_plan {

/// Select and rewrite at most one loop to use a rotating UB region.
/// Leave the function unchanged if no candidate fits.
void planUbRegion(func::FuncOp funcOp);

} // namespace mlir::hivm::bmu_plan

#endif // BISHENGIR_LIB_DIALECT_HIVM_TRANSFORMS_BMUPLAN_UBREGIONPLANNER_H
