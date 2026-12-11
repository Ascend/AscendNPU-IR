//===- WaitPrevTaskToHIVM.cpp - wait_prev_task call lowering -------------===//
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
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Users request the early-start synchronization at the Triton level by calling
// a well-known device function, for example:
//
//   func.call @hivm_wait_prev_task(%pipe) : (i64) -> ()
//
// This pass recognizes such calls (whatever the concrete CallOpInterface is,
// e.g. func.call / tt.call) and rewrites them into
// `hivm.hir.wait_prev_task`, which is later lowered to the per-pipe
// `llvm.hivm.WAIT.PREV.TASK` intrinsic.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/WaitPrevTaskToHIVM/WaitPrevTaskToHIVM.h"
#include "bishengir/Conversion/Passes.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir {
#define GEN_PASS_DEF_CONVERTWAITPREVTASKCALLTOHIVM
#include "bishengir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;

namespace {

/// Callee name accepted as the wait_prev_task request. The Triton frontend
/// should emit this name.
constexpr llvm::StringLiteral kWaitPrevTaskCallee = "hivm_wait_prev_task";

bool isWaitPrevTaskCallee(mlir::Operation *op) {
  auto call = dyn_cast<CallOpInterface>(op);
  if (!call)
    return false;
  auto sym = dyn_cast<SymbolRefAttr>(call.getCallableForCallee());
  if (!sym)
    return false;
  return sym.getLeafReference().getValue() == kWaitPrevTaskCallee;
}

struct WaitPrevTaskCallLowering : public RewritePattern {
  WaitPrevTaskCallLowering(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/1, ctx) {}

  LogicalResult matchAndRewrite(Operation *op,
                                PatternRewriter &rewriter) const override {
    if (!isWaitPrevTaskCallee(op))
      return failure();
    if (op->getNumResults() != 0)
      return op->emitError("wait_prev_task call must not return a value");

    Value pipe;
    if (op->getNumOperands() == 0) {
      // Default to PIPE_S when no explicit pipe is provided.
      pipe = rewriter.create<arith::ConstantOp>(op->getLoc(),
                                                rewriter.getI64IntegerAttr(0));
    } else if (op->getNumOperands() == 1 &&
               op->getOperand(0).getType().isInteger(64)) {
      pipe = op->getOperand(0);
    } else {
      return op->emitError(
          "wait_prev_task call expects a single i64 pipe operand");
    }

    rewriter.replaceOpWithNewOp<hivm::WaitPrevTaskOp>(op, pipe);
    return success();
  }
};

struct ConvertWaitPrevTaskCallToHIVMPass
    : public impl::ConvertWaitPrevTaskCallToHIVMBase<
          ConvertWaitPrevTaskCallToHIVMPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<WaitPrevTaskCallLowering>(&getContext());
    if (failed(
            applyPatternsAndFoldGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> mlir::createConvertWaitPrevTaskCallToHIVMPass() {
  return std::make_unique<ConvertWaitPrevTaskCallToHIVMPass>();
}
