//===- ArithToHIVMLLVM.h - Arith to HIVM LLVM conversion --------*- C++ -*-===//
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

#ifndef BISHENGIR_CONVERSION_ARITHTOHIVMLLVM_ARITHTOHIVMLLVM_H
#define BISHENGIR_CONVERSION_ARITHTOHIVMLLVM_ARITHTOHIVMLLVM_H

#include <memory>

namespace mlir {
class LLVMTypeConverter;
class RewritePatternSet;
class Pass;

#define GEN_PASS_DECL_ARITHTOHIVMLLVMCONVERSIONPASS
#include "bishengir/Conversion/Passes.h.inc"

namespace arith {
void populateArithToHIVMLLVMConversionPatterns(LLVMTypeConverter &converter,
                                               RewritePatternSet &patterns);
} // namespace arith

/// Creates a pass to convert the Arith dialect into the LLVMIR dialect with
/// HIVM Target enhancements.
std::unique_ptr<Pass> createArithToHIVMLLVMConversionPass();

} // namespace mlir

#endif // BISHENGIR_CONVERSION_ARITHTOHIVMLLVM_ARITHTOHIVMLLVM_H
