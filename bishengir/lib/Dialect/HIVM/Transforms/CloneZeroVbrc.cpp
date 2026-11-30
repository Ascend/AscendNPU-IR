//===- CloneZeroVbrc.cpp - Clone a scalar-zero vbrc per use ------*- C++
//-*-===//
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

#include "bishengir/Dialect/HIVM/Transforms/InsertLoadStoreForMixCV/Utils.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir {
#define GEN_PASS_DEF_CLONEZEROVBRC
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {

struct CloneZeroVbrcPass : public impl::CloneZeroVbrcBase<CloneZeroVbrcPass> {
  void runOnOperation() override;
};

} // namespace

void CloneZeroVbrcPass::runOnOperation() {
  func::FuncOp funcOp = getOperation();
  SmallVector<VBrcOp> vbrcs;
  funcOp.walk([&](VBrcOp vbrcOp) {
    if (vbrcOp.getNumResults() != 1)
      return;
    Value result = vbrcOp->getResult(0);
    if (result.hasOneUse() || result.use_empty())
      return;
    if (!isCubeAndVectorBroadcast(vbrcOp))
      return;
    vbrcs.push_back(vbrcOp);
  });

  IRRewriter rewriter(funcOp.getContext());
  for (VBrcOp vbrcOp : vbrcs) {
    SmallVector<OpOperand *> uses;
    for (OpOperand &use : vbrcOp->getResult(0).getUses())
      uses.push_back(&use);
    // The original vbrc keeps the first use. Each remaining use gets a copy.
    for (OpOperand *use : llvm::drop_begin(uses)) {
      rewriter.setInsertionPoint(vbrcOp);
      Value dst = vbrcOp.getDst();
      if (auto emptyOp = dst.getDefiningOp<tensor::EmptyOp>())
        dst = rewriter.clone(*emptyOp)->getResult(0);
      auto cloned = cast<VBrcOp>(rewriter.clone(*vbrcOp));
      rewriter.modifyOpInPlace(cloned,
                               [&]() { cloned.getDstMutable().assign(dst); });
      rewriter.modifyOpInPlace(use->getOwner(),
                               [&]() { use->set(cloned->getResult(0)); });
    }
  }
}

std::unique_ptr<Pass> mlir::hivm::createCloneZeroVbrcPass() {
  return std::make_unique<CloneZeroVbrcPass>();
}
