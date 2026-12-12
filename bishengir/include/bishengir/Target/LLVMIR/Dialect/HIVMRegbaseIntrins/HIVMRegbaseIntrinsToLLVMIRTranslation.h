//======- HIVMRegbaseToLLVMIRTranslation.h - Regbase to LLVM IR -*- C++ -*-===//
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
// This provides registration calls for HIVMRegbaseIntrins dialect to LLVM IR
// translation.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TARGET_LLVMIR_DIALECT_HIVMREGBASEINTRINS_HIVMREGBASEINTRINSTOLLVMIRTRANSLATION_H
#define MLIR_TARGET_LLVMIR_DIALECT_HIVMREGBASEINTRINS_HIVMREGBASEINTRINSTOLLVMIRTRANSLATION_H

namespace mlir {

class DialectRegistry;
class MLIRContext;
class Operation;

namespace hivm_regbaseintrins {
/// Whether LLVM scatter memory attributes and readback need correction.
bool needsScatterMemoryWorkaround(Operation *op);
} // namespace hivm_regbaseintrins

/// Register the HIMVRegbaseIntrins dialect and the translation from it to the
/// LLVM IR in the given registry;
void registerHIVMRegbaseIntrinsDialectTranslation(DialectRegistry &registry);

/// Register the HIVMRegbaseIntrins dialect and the translation from it in the
/// registry associated with the given context.
void registerHIVMRegbaseIntrinsDialectTranslation(MLIRContext &context);

} // namespace mlir

#endif // MLIR_TARGET_LLVMIR_DIALECT_HIVMREGBASEINTRINS_HIVMREGBASEINTRINSTOLLVMIRTRANSLATION_H
