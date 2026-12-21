//===- ConvertAndVerifyCopy.cpp - Convert and verify copies ---------------===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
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
// Convert post-bufferization memref.copy operations to hivm.hir.copy and
// report copies in AIC and vector functions. Copies in an AIC function fail
// the pass; copies in a vector function only emit a diagnostic.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/RegbaseUtils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
#define GEN_PASS_DEF_CONVERTANDVERIFYCOPY
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

namespace {

struct ConvertAndVerifyCopyPass
    : public mlir::impl::ConvertAndVerifyCopyBase<ConvertAndVerifyCopyPass> {
  void runOnOperation() override;
};

} // namespace

void ConvertAndVerifyCopyPass::runOnOperation() {
  func::FuncOp funcOp = getOperation();
  IRRewriter rewriter(&getContext());
  funcOp.walk([&](memref::CopyOp copyOp) {
    rewriter.setInsertionPoint(copyOp);
    rewriter.replaceOpWithNewOp<hivm::CopyOp>(
        copyOp, TypeRange(), copyOp.getSource(), copyOp.getTarget());
  });

  // Copies in an AIC function always fail compilation, so fail the pass.
  if (hivm::queryFuncCoreType(funcOp) == hivm::TFuncCoreType::AIC) {
    bool hasCopy = false;
    funcOp.walk([&](hivm::CopyOp copyOp) {
      copyOp.emitOpError("is not supported in an AIC function");
      hasCopy = true;
    });
    if (hasCopy)
      signalPassFailure();
  }

  // Copies in a vector function may fail compilation or degrade performance,
  // so only report them without failing the pass.
  if (hivm::isVF(funcOp)) {
    funcOp.walk([&](hivm::CopyOp copyOp) {
      copyOp.emitOpError("may cause compilation errors or performance "
                         "degradation in a vector function");
    });
  }
}

std::unique_ptr<Pass> mlir::hivm::createConvertAndVerifyCopyPass() {
  return std::make_unique<ConvertAndVerifyCopyPass>();
}
