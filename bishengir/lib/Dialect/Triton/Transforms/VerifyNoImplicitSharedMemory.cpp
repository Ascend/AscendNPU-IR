//===- VerifyNoImplicitSharedMemory.cpp -----------------------------------===//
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
