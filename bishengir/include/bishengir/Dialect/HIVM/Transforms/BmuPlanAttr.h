//===- BmuPlanAttr.h - Identify planned functions and buffers -----------===//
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

#ifndef BISHENGIR_DIALECT_HIVM_TRANSFORMS_BMUPLANATTR_H
#define BISHENGIR_DIALECT_HIVM_TRANSFORMS_BMUPLANATTR_H

#include "mlir/IR/Operation.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::hivm::util {

/// Marks functions whose allocations were claimed by BMU.
constexpr llvm::StringLiteral kBmuPlannedAttr = "bmu.planned";

/// Check whether the BMU planner claimed allocations in this function.
inline bool hasBmuPlanned(Operation *op) {
  return op != nullptr && op->hasAttr(kBmuPlannedAttr);
}

/// True when all sources of the buffer are addressed by a BMU region.
bool isBmuPlannedBuffer(Value buffer);

} // namespace mlir::hivm::util

#endif // BISHENGIR_DIALECT_HIVM_TRANSFORMS_BMUPLANATTR_H
