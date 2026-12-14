//===- ConvertFuncToLLVM.h - Convert Func to LLVM ---------------*- C++ -*-===//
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
// Provides a set of conversion patterns from the Func dialect to the LLVM IR
// dialect.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_CONVERSION_FUNCTOLLVM_CONVERTFUNCTOLLVM_H
#define BISHENGIR_CONVERSION_FUNCTOLLVM_CONVERTFUNCTOLLVM_H

#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Support/LLVM.h"

namespace mlir {
namespace LLVM {
class LLVMFuncOp;
} // namespace LLVM

class FunctionOpInterface;
class ConversionPatternRewriter;
class DialectRegistry;
class LLVMTypeConverter;
class RewritePatternSet;
class SymbolTable;
} // namespace mlir

namespace bishengir {

/// Convert input FunctionOpInterface operation to LLVMFuncOp by using the
/// provided LLVMTypeConverter. Return failure if failed to so.
mlir::FailureOr<mlir::LLVM::LLVMFuncOp>
convertFuncOpToLLVMFuncOp(mlir::FunctionOpInterface funcOp,
                          mlir::ConversionPatternRewriter &rewriter,
                          const mlir::LLVMTypeConverter &converter);

/// Collect the default pattern to convert a FuncOp to the LLVM dialect. If
/// `emitCWrappers` is set, the pattern will also produce functions
/// that pass memref descriptors by pointer-to-structure in addition to the
/// default unpacked form.
void populateFuncToLLVMFuncOpConversionPattern(
    mlir::LLVMTypeConverter &converter, mlir::RewritePatternSet &patterns);

/// Populate patterns that pass scalar FP8 arguments to internal vector
/// functions as raw i8 payloads.
void populateLegalizeFP8ScalarCallABIPatterns(
    mlir::RewritePatternSet &patterns);

} // namespace bishengir

#endif // BISHENGIR_CONVERSION_FUNCTOLLVM_CONVERTFUNCTOLLVM_H
