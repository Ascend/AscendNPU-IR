//===- SetAllowGlobalScratchAttr.cpp ------------------------------*- C++
//-*-===//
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
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass that set the allow global scratch Attr from
// --enable-global-scratch-allocation
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Triton/Transforms/Passes.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

namespace bishengir {
namespace triton {

#define GEN_PASS_DEF_SETALLOWGLOBALSCRATCHATTR
#include "bishengir/Dialect/Triton/Transforms/Passes.h.inc"

namespace {

using namespace mlir;
using namespace mlir::triton;

class SetAllowGlobalScratchAttrPass
    : public impl::SetAllowGlobalScratchAttrBase<SetAllowGlobalScratchAttrPass> {
public:
  explicit SetAllowGlobalScratchAttrPass(
      const SetAllowGlobalScratchAttrOptions &options)
      : impl::SetAllowGlobalScratchAttrBase<SetAllowGlobalScratchAttrPass>(
            options) {}

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    OpBuilder builder(mod.getContext());

    mod->setAttr(AttrEnableGlobalScratchAllocationName,
                 builder.getBoolAttr(enableGlobalScratchAllocation));
  }
};

} // namespace

std::unique_ptr<Pass> createSetAllowGlobalScratchAttrPass(
    const SetAllowGlobalScratchAttrOptions &options) {
  return std::make_unique<SetAllowGlobalScratchAttrPass>(options);
}

} // namespace triton
} // namespace bishengir
