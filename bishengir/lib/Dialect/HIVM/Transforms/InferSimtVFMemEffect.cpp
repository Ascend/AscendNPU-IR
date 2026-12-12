//===- InferSimtVFMemEffect.cpp ---------------------------------*- C++ -*-===//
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
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include <cassert>
#include <iterator>

namespace mlir {
#define GEN_PASS_DEF_INFERSIMTVFMEMEFFECT
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {

struct InferSimtVFMemEffectPass
    : public impl::InferSimtVFMemEffectBase<InferSimtVFMemEffectPass> {
  void runOnOperation() override;

  void inferFuncArgMemEffect(func::FuncOp funcOp);

  void setFuncArgMemEffect(func::FuncOp funcOp, Value blockArg,
                           hivm::MemoryEffect memEffect);
  template <typename OpTy, typename GetMemRefFn>
  void handleMemOp(OpTy op, func::FuncOp funcOp, GetMemRefFn &&getMemRefFn,
                   hivm::MemoryEffect memEffect);

  void markReadOnlyInputToMemrefs(Operation &mod) const;
  void markWritableOutputToTensors(Operation &mod) const;
};

} // namespace

void InferSimtVFMemEffectPass::setFuncArgMemEffect(
    func::FuncOp funcOp, Value blockArg, hivm::MemoryEffect memEffect) {
  auto actualArg = dyn_cast<BlockArgument>(blockArg);
  if (!actualArg) {
    return;
  }
  // Only function entry block arguments should participate in function
  // argument memory-effect inference. Traceback may also stop at local allocs
  // or nested-region block arguments, which must be ignored here.
  if (actualArg.getOwner() != &funcOp.getBody().front()) {
    return;
  }
  auto idx = actualArg.getArgNumber();
  if (auto existMemEffectAttr = funcOp.getArgAttrOfType<hivm::MemoryEffectAttr>(
          idx, hivm::MemoryEffectAttr::name)) {
    if (existMemEffectAttr.getEffect() == memEffect) {
      return;
    }
    auto memEffectAttr = hivm::MemoryEffectAttr::get(
        funcOp->getContext(), hivm::MemoryEffect::READ_WRITE);
    funcOp.setArgAttr(idx, hivm::MemoryEffectAttr::name, memEffectAttr);
  } else {
    auto memEffectAttr =
        hivm::MemoryEffectAttr::get(funcOp->getContext(), memEffect);
    funcOp.setArgAttr(idx, hivm::MemoryEffectAttr::name, memEffectAttr);
  }
}

template <typename OpTy, typename GetMemRefFn>
void InferSimtVFMemEffectPass::handleMemOp(OpTy op, func::FuncOp funcOp,
                                           GetMemRefFn &&getMemRefFn,
                                           hivm::MemoryEffect memEffect) {
  Value memRef = getMemRefFn(op);
  Value blockArg;

  auto blockArgs = utils::tracebackMemRefVecByTargetFn(
      memRef, [](Value val) { return !val.getDefiningOp(); });

  if (blockArgs.empty() && !memRef.getDefiningOp()) {
    blockArg = memRef;
  } else {
    assert((blockArgs.size() == 1) &&
           "tracebackMemRef found multiple sources!");
    blockArg = blockArgs[0];
  }

  setFuncArgMemEffect(funcOp, blockArg, memEffect);
}

void InferSimtVFMemEffectPass::inferFuncArgMemEffect(func::FuncOp funcOp) {
  funcOp->walk([this, &funcOp](Operation *op) {
    if (auto loadOp = llvm::dyn_cast<hivm::LoadOp>(op)) {
      handleMemOp(
          loadOp, funcOp, [](hivm::LoadOp op) { return op.getSrc(); },
          hivm::MemoryEffect::READ);
    } else if (auto toTensorOp =
                   llvm::dyn_cast<bufferization::ToTensorOp>(op)) {
      // `bufferization.to_tensor` becomes a SIMT-side load sequence after
      // HIVM-to-Triton lowering, so its backing memref must participate in
      // read-side sync inference.
      handleMemOp(
          toTensorOp, funcOp,
          [](bufferization::ToTensorOp op) { return op.getMemref(); },
          hivm::MemoryEffect::READ);
    } else if (auto gatherLoadOp = llvm::dyn_cast<hivm::GatherLoadOp>(op)) {
      handleMemOp(
          gatherLoadOp, funcOp,
          [](hivm::GatherLoadOp op) { return op.getBase(); },
          hivm::MemoryEffect::READ);
    } else if (auto storeOp = llvm::dyn_cast<hivm::StoreOp>(op)) {
      handleMemOp(
          storeOp, funcOp, [](hivm::StoreOp op) { return op.getDst(); },
          hivm::MemoryEffect::WRITE);
    } else if (auto scatterStoreOp = llvm::dyn_cast<hivm::ScatterStoreOp>(op)) {
      if (isa<MemRefType>(scatterStoreOp.getBase().getType())) {
        handleMemOp(
            scatterStoreOp, funcOp,
            [](hivm::ScatterStoreOp op) { return op.getBase(); },
            hivm::MemoryEffect::WRITE);
      }
    } else if (auto localLoadOp = llvm::dyn_cast<hivm::LocalLoadOp>(op)) {
      handleMemOp(
          localLoadOp, funcOp,
          [](hivm::LocalLoadOp op) { return op.getAddr(); },
          hivm::MemoryEffect::READ);
    } else if (auto localStoreOp = llvm::dyn_cast<hivm::LocalStoreOp>(op)) {
      handleMemOp(
          localStoreOp, funcOp,
          [](hivm::LocalStoreOp op) { return op.getAddr(); },
          hivm::MemoryEffect::WRITE);
    }
  });
}


void InferSimtVFMemEffectPass::markReadOnlyInputToMemrefs(Operation &mod) const {
  // A `bufferization.to_memref` created to feed a value into a SIMT-VF scope is
  // a load source: it is only read. Once every SIMT-VF callee arg effect has
  // been inferred, mark such a to_memref `read_only` iff EVERY use is a
  // read-only SIMT-VF call operand.
  mod.walk([](bufferization::ToMemrefOp toMemref) {
    if (toMemref.getReadOnly())
      return;
    Value memref = toMemref.getMemref();
    if (memref.use_empty())
      return;
    auto isReadOnlyCallUse = [](OpOperand &use) {
      auto call = dyn_cast<func::CallOp>(use.getOwner());
      if (!call)
        return false;
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (!callee)
        return false;
      auto eff = callee.getArgAttrOfType<hivm::MemoryEffectAttr>(
          use.getOperandNumber(), hivm::MemoryEffectAttr::name);
      return eff && eff.getEffect() == hivm::MemoryEffect::READ;
    };
    if (llvm::all_of(memref.getUses(), isReadOnlyCallUse))
      toMemref.setReadOnly(true);
  });
}

void InferSimtVFMemEffectPass::markWritableOutputToTensors(Operation &mod) const {
  // Dual of markReadOnlyInputToMemrefs: a `bufferization.to_tensor` that reads
  // back a buffer WRITTEN by a SIMT-VF scope can be marked `writable`, so a
  // downstream in-place use need not copy.

  DominanceInfo dom;
  mod.walk([&dom](bufferization::ToTensorOp toTensor) {
    if (toTensor.getWritable())
      return;
    Value memref = toTensor.getMemref();
    Operation *readBack = toTensor.getOperation();
    auto isSimtWriteUse = [](OpOperand &use) {
      auto call = dyn_cast<func::CallOp>(use.getOwner());
      if (!call)
        return false;
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (!callee)
        return false;
      auto eff = callee.getArgAttrOfType<hivm::MemoryEffectAttr>(
          use.getOperandNumber(), hivm::MemoryEffectAttr::name);
      return eff && (eff.getEffect() == hivm::MemoryEffect::WRITE ||
                     eff.getEffect() == hivm::MemoryEffect::READ_WRITE);
    };
    bool hasDominatingWrite = false;
    for (OpOperand &use : memref.getUses()) {
      if (!isSimtWriteUse(use))
        continue;
      // A SIMT-VF write that does not dominate the read-back means the tensor
      // captures the buffer state before that write
      if (!dom.properlyDominates(use.getOwner(), readBack))
        return;
      hasDominatingWrite = true;
    }
    if (hasDominatingWrite)
      toTensor.setWritable(true);
  });
}

void InferSimtVFMemEffectPass::runOnOperation() {
  auto mod = getOperation();
  mod->walk([this](func::FuncOp funcOp) {
    if (!util::isSIMTVF(funcOp)) {
      return;
    }
    inferFuncArgMemEffect(funcOp);
  });
  // All SIMT-VF callee arg effects are now inferred. Propagate them onto the
  // caller-side materializations: read-only inputs and writable outputs.
  markReadOnlyInputToMemrefs(*mod);
  markWritableOutputToTensors(*mod);
}

std::unique_ptr<Pass> mlir::hivm::createInferSimtVFMemEffectPass() {
  return std::make_unique<InferSimtVFMemEffectPass>();
}
