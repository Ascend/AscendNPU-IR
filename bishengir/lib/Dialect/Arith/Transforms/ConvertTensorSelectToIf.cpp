//===- ConvertTensorSelectToIf.cpp ----------------------------------------===//
//
//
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

#include "bishengir/Dialect/Arith/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::arith {
#define GEN_PASS_DEF_CONVERTTENSORSELECTTOIF
#include "bishengir/Dialect/Arith/Transforms/Passes.h.inc"
} // namespace mlir::arith

using namespace mlir;

namespace {
static bool isSSBufferType(Type type) {
  return hivm::getOptionalHIVMAddressSpace(type) == hivm::AddressSpace::SSBUF;
}

/// Returns true if the function uses SSBuffer (dynamic CV pipelining), either
/// via `#hivm.address_space<ssbuf>` memrefs or `ssbuffer.if` guards.
static bool hasSSBuffer(func::FuncOp func) {
  if (llvm::any_of(func.getArgumentTypes(), isSSBufferType))
    return true;
  bool found = false;
  func.walk([&](Operation *op) {
    if (op->hasAttr("ssbuffer.if") ||
        llvm::any_of(op->getResultTypes(), isSSBufferType)) {
      found = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

/// Expose mutually exclusive tensor aliases to One-Shot Bufferization.
struct TensorSelectToIfPattern : OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SelectOp select,
                                PatternRewriter &rewriter) const override {
    if (!isa<TensorType>(select.getType()) ||
        !select.getCondition().getType().isInteger(1))
      return failure();

    auto ifOp = rewriter.create<scf::IfOp>(
        select.getLoc(), select->getResultTypes(), select.getCondition(),
        /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(ifOp.thenBlock());
    rewriter.create<scf::YieldOp>(select.getLoc(), select.getTrueValue());
    rewriter.setInsertionPointToStart(ifOp.elseBlock());
    rewriter.create<scf::YieldOp>(select.getLoc(), select.getFalseValue());
    rewriter.replaceOp(select, ifOp.getResults());
    return success();
  }
};

struct ConvertTensorSelectToIfPass
    : arith::impl::ConvertTensorSelectToIfBase<ConvertTensorSelectToIfPass> {
  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (hasSSBuffer(func))
      return;
    // Apply once without greedy folding, which could undo the conversion.
    TensorSelectToIfPattern pattern(&getContext());
    PatternRewriter rewriter(&getContext());
    func.walk([&](arith::SelectOp select) {
      rewriter.setInsertionPoint(select);
      (void)pattern.matchAndRewrite(select, rewriter);
    });
  }
};
} // namespace

std::unique_ptr<Pass> mlir::arith::createConvertTensorSelectToIfPass() {
  return std::make_unique<ConvertTensorSelectToIfPass>();
}
