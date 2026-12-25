//===- LLVMCompat.h - LLVM and MLIR compatibility helpers -------*- C++ -*-===//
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

#ifndef BISHENGIR_DIALECT_UTILS_LLVMCOMPAT_H
#define BISHENGIR_DIALECT_UTILS_LLVMCOMPAT_H

#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#ifdef __LLVM_MAJOR_VERSION_24_COMPATIBLE__
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#endif

namespace mlir::compat {

/// LLVM 24 moved successor inputs from the successor to the branch interface.
inline ValueRange getSuccessorInputs(RegionBranchOpInterface branch,
                                     RegionSuccessor successor) {
#ifdef __LLVM_MAJOR_VERSION_24_COMPATIBLE__
  return branch.getSuccessorInputs(successor);
#else
  return successor.getSuccessorInputs();
#endif
}

/// A parent successor is identified by its operation starting with LLVM 24.
inline RegionSuccessor getParentSuccessor(Operation *parent) {
#ifdef __LLVM_MAJOR_VERSION_24_COMPATIBLE__
  return RegionSuccessor(parent);
#else
  return RegionSuccessor(parent->getResults());
#endif
}

/// LLVM 24 groups the closed upper bound flag with other bound options.
constexpr auto getValueBoundsOptions(bool closedUB) {
#ifdef __LLVM_MAJOR_VERSION_24_COMPATIBLE__
  return ValueBoundsOptions{closedUB};
#else
  return closedUB;
#endif
}

} // namespace mlir::compat

#endif // BISHENGIR_DIALECT_UTILS_LLVMCOMPAT_H
