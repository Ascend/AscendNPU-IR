//===- AutoVectorizeVerifier.cpp - Verify auto vectorization result -------===//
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

#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/Verify.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "mlir/Dialect/Vector/IR/VectorOps.h"

#include <memory>

namespace mlir {
#define GEN_PASS_DEF_AUTOVECTORIZEVERIFIER
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

namespace {

class AutoVectorizeVerifierPass
    : public impl::AutoVectorizeVerifierBase<AutoVectorizeVerifierPass> {
public:
  using AutoVectorizeVerifierBase::AutoVectorizeVerifierBase;

  void runOnOperation() override {
    hfusion::AutoVectorizeVerifier verifier;
    if (failed(verifier.verifyFreeVectorRegion(verifyFreeVectorRegion)
                   .verifyFreeVectorFunc(verifyFreeVectorFunc)
                   .check(getOperation()))) {
      signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<Pass> mlir::hfusion::createAutoVectorizeVerifierPass() {
  return std::make_unique<AutoVectorizeVerifierPass>();
}
