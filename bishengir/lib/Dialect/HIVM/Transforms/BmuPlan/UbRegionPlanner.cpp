//===- UbRegionPlanner.cpp - Plan UB regions for repeating loops ----------===//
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
//
// Select at most one repeating loop per device entry. Try inner loops first,
// without changing the IR. The selected subset layout supplies both the byte
// offsets and the ring stride. All other UB slots retain their static charge.
//
//===----------------------------------------------------------------------===//

#include "UbRegionPlanner.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::hivm::bmu_plan {

/// Analyze the original function before rewriting the selected loop.
void planUbRegion(func::FuncOp funcOp) {}

} // namespace mlir::hivm::bmu_plan
