//===- InsertProtonKernelExitDrain.cpp ------------------------------------===//
//
// Copyright 2026 Huawei Technologies Co., Ltd.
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

#include "bishengir/Conversion/HIVMToLLVM/InsertProtonKernelExitDrain.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVMProtonOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
#define GEN_PASS_DEF_INSERTPROTONKERNELEXITDRAIN
#include "bishengir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;

namespace {
struct InsertProtonKernelExitDrain
    : public impl::InsertProtonKernelExitDrainBase<
          InsertProtonKernelExitDrain> {
  using Base::Base;
  void runOnOperation() override;
};
} // namespace

void InsertProtonKernelExitDrain::runOnOperation() {
  ModuleOp module = getOperation();
  if (!module.lookupSymbol<LLVM::LLVMFuncOp>("proton_scope_boundary"))
    return;
  module.walk([&](LLVM::LLVMFuncOp function) {
    if (function.isExternal() || !hacc::utils::isDeviceEntry(function) ||
        function->hasAttr("proton.instrumentation_epilogue"))
      return;
    bool instrumented = false;
    function.walk([&](LLVM::CallOp call) {
      instrumented |= call.getCallee().value_or("") == "proton_scope_boundary";
    });
    if (!instrumented)
      return;
    function.walk([&](LLVM::ReturnOp ret) {
      OpBuilder builder(ret);
      auto flag = builder.create<LLVM::ConstantOp>(
          ret.getLoc(), builder.getI32Type(), hivm::proton::kKernelExitDrain);
      builder.create<LLVM::CallOp>(ret.getLoc(), TypeRange{},
                                   "proton_scope_boundary", ValueRange{flag});
    });
    function->setAttr("proton.instrumentation_epilogue",
                      UnitAttr::get(&getContext()));
  });
}

std::unique_ptr<Pass> mlir::createInsertProtonKernelExitDrainPass() {
  return std::make_unique<InsertProtonKernelExitDrain>();
}
