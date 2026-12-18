//===- VerifyNoImplicitSharedMemory.cpp -----------------------------------===//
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
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Triton/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"

namespace bishengir {
namespace triton {
#define GEN_PASS_DEF_VERIFYNOIMPLICITSHAREDMEMORY
#include "bishengir/Dialect/Triton/Transforms/Passes.h.inc"

namespace {
struct VerifyNoImplicitSharedMemoryPass
    : public impl::VerifyNoImplicitSharedMemoryBase<
          VerifyNoImplicitSharedMemoryPass> {
  void runOnOperation() override {
    auto module = getOperation();
    auto shared = module->getAttrOfType<mlir::IntegerAttr>("ttg.shared");
    if (!shared) {
      module.emitError("affinity SIMT VF requires ttg.shared after "
                       "shared-memory allocation");
      return signalPassFailure();
    }
    if (shared.getInt() != 0) {
      module.emitError(
          "affinity SIMT VF does not support implicit shared memory: ")
          << "ttg.shared = " << shared.getInt() << " bytes";
      signalPassFailure();
    }
  }
};
} // namespace

std::unique_ptr<mlir::Pass> createVerifyNoImplicitSharedMemoryPass() {
  return std::make_unique<VerifyNoImplicitSharedMemoryPass>();
}
} // namespace triton
} // namespace bishengir
