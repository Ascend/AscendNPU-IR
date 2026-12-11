//===- AscendAllocation.h ---------------------------------------*- C++ -*-===//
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

#ifndef ASCEND_ANALYSIS_ALLOCATION_H
#define ASCEND_ANALYSIS_ALLOCATION_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"

namespace mlir::triton::ascend {

void AscendAllocationSharedMemCheckFn(Operation *op, int allocatedSharedMemorySize);

unsigned AscendAllocationAnalysisScratchSizeFn(Operation *op);

} // namespace mlir::triton::ascend

#endif // ASCEND_ANALYSIS_ALLOCATION_H
