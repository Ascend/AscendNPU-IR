//===- RemoveAnnotationMark.cpp - Erase annotation.mark ops -----*- C++ -*-===//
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
// This pass removes every `annotation.mark` op in the module.  `annotation.mark`
// carries only non-semantic metadata about a value and has no results, so each
// op can simply be erased once its metadata is no longer needed.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/Triton/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace bishengir::triton {
#define GEN_PASS_DEF_REMOVEANNOTATIONMARK
#include "bishengir/Dialect/Triton/Transforms/Passes.h.inc"

namespace {

using namespace mlir;

class RemoveAnnotationMarkPass
    : public impl::RemoveAnnotationMarkBase<RemoveAnnotationMarkPass> {
public:
  using RemoveAnnotationMarkBase::RemoveAnnotationMarkBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    SmallVector<annotation::MarkOp> marks;
    mod.walk([&](annotation::MarkOp markOp) { marks.push_back(markOp); });
    for (annotation::MarkOp markOp : marks)
      markOp.erase();
  }
};

} // namespace

std::unique_ptr<mlir::Pass> createRemoveAnnotationMarkPass() {
  return std::make_unique<RemoveAnnotationMarkPass>();
}

} // namespace bishengir::triton
