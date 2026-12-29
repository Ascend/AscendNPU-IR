//===------------- SplitSimtModule.cpp ------------------------------------===//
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
// This file implement create module for every simt vf.
//
//===----------------------------------------------------------------------===//
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"

namespace mlir {
#define GEN_PASS_DEF_SPLITSIMTMODULE
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {

struct SplitSimtModulePass
    : public impl::SplitSimtModuleBase<SplitSimtModulePass> {
  void runOnOperation() override;
};

} // namespace

void SplitSimtModulePass::runOnOperation() {
  static constexpr int GridSizeCount = 3;
  [[maybe_unused]] static constexpr int GridSizeWidth = 32;
  auto mod = llvm::cast<ModuleOp>(getOperation());
  auto ctx = &getContext();
  OpBuilder builder(ctx);
  auto modBlock = mod.getBody();
  builder.setInsertionPointToStart(modBlock);
  Type gridSizeType;
  bool hasCallToSIMTVF = false;
  mod->walk([&mod, &gridSizeType, &hasCallToSIMTVF](func::CallOp callOp) {
    auto parentFuncOp = callOp->getParentOfType<func::FuncOp>();
    assert(parentFuncOp && "call op to simt vf should in func body");
    auto funcOp = llvm::cast<func::FuncOp>(
        SymbolTable::lookupNearestSymbolFrom(mod, callOp.getCalleeAttr()));
    if (util::isSIMTVF(funcOp)) {
      hasCallToSIMTVF = true;
      auto gridSizeArgs = parentFuncOp.getArguments().take_back(GridSizeCount);
      for ([[maybe_unused]] auto arg : gridSizeArgs) {
        assert(llvm::isa<IntegerType>(arg.getType()) &&
               llvm::cast<IntegerType>(arg.getType()).getWidth() ==
                   GridSizeWidth &&
               "grid size arg type should be i32");
      }
      gridSizeType = gridSizeArgs[0].getType();
      callOp.getOperandsMutable().append(gridSizeArgs);
    }
  });

  // Collect simt vf
  SmallVector<func::FuncOp> simtVFs;
  mod->walk([&simtVFs](func::FuncOp funcOp) {
    if (util::isSIMTVF(funcOp)) {
      simtVFs.push_back(funcOp);
    }
  });

  // A pure SIMD kernel may still enter this pass in mix compile mode. If there
  // is no call to SIMT VF, skip SIMT VF splitting but keep SIMD module
  // wrapping.
  if (!hasCallToSIMTVF) {
    simtVFs.clear();
  } else if (!gridSizeType) {
    llvm::report_fatal_error("gridSizeType is not initialized for SIMT vf");
  }

  // Create simt modules and then put simt vfs into their respective simt
  // modules.
  for (auto funcOp : simtVFs) {
    auto newMod = builder.create<ModuleOp>(funcOp->getLoc());
    builder.setInsertionPointToStart(newMod.getBody());
    builder.clone(*funcOp);

    // only add grid size args for simt vf declare in simd module
    // because AdaptTritonIRKernel pass will add args for simt vf
    auto emptyAttr = DictionaryAttr::get(funcOp.getContext());
    auto insertPos = funcOp.getNumArguments();
    auto loc = funcOp.getLoc();
    for (int i = 0; i < GridSizeCount; i++) {
      funcOp.insertArgument(insertPos, gridSizeType, emptyAttr, loc);
    }

    funcOp.eraseBody();
    funcOp.setSymVisibility("private");
    builder.setInsertionPointToStart(modBlock);
    newMod->setAttrs(mod->getAttrs());
    newMod->setAttr(hacc::SIMTModuleAttr::name, builder.getUnitAttr());
    if (auto warps = funcOp->getAttrOfType<IntegerAttr>("num-warps"))
      newMod->setAttr("ttg.num-warps",
                      builder.getI32IntegerAttr(warps.getInt()));
    if (auto factor = funcOp->getAttrOfType<IntegerAttr>("super-block-factor"))
      newMod->setAttr("ttg.super-block-factor",
                      builder.getUI32IntegerAttr(factor.getInt()));
  }

  llvm::SmallVector<Operation *> simdFuncs;
  for (auto &op : mod.getBody()->getOperations()) {
    if (!llvm::isa<ModuleOp>(&op)) {
      simdFuncs.emplace_back(&op);
    }
  }
  auto newMod = builder.create<ModuleOp>(mod->getLoc());
  newMod->setAttrs(mod->getAttrs());
  mod->setAttrs(llvm::ArrayRef<NamedAttribute>{});
  builder.setInsertionPointToStart(newMod.getBody());
  for (auto op : simdFuncs) {
    builder.clone(*op);
    op->erase();
  }
}

std::unique_ptr<Pass> mlir::hivm::createSplitSimtModulePass() {
  return std::make_unique<SplitSimtModulePass>();
}
