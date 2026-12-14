//===- All.h - BiShengIR To LLVM IR Translation Registration ----*- C++ -*-===//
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
// This file defines a helper to register the translations of all suitable
// bisheng dialects to LLVM IR.
//
//===----------------------------------------------------------------------===//

#ifndef MLIRBISHENGIR_TARGET_LLVMIR_DIALECT_ALL_H
#define MLIRBISHENGIR_TARGET_LLVMIR_DIALECT_ALL_H

#include "bishengir/Target/LLVMIR/Dialect/BMU/BMUToLLVMIRTranslation.h"
#include "bishengir/Target/LLVMIR/Dialect/HACC/HACCToLLVMIRTranslation.h"
#include "bishengir/Target/LLVMIR/Dialect/HIVM/HIVMToLLVMIRTranslation.h"
#include "bishengir/Target/LLVMIR/Dialect/HIVMRegbaseIntrins/HIVMRegbaseIntrinsToLLVMIRTranslation.h"

namespace mlir {
class DialectRegistry;
} // namespace mlir

namespace bishengir {
/// Registers all hacc-specific dialects that can be translated to LLVM IR
/// and the corresponding translation interfaces.
static inline void
registerAllToLLVMIRTranslations(mlir::DialectRegistry &registry) {
  mlir::registerHACCDialectTranslation(registry);
  mlir::registerHIVMDialectTranslation(registry);
  mlir::registerHIVMRegbaseIntrinsDialectTranslation(registry);
  mlir::registerBMUDialectTranslation(registry);
}

} // namespace bishengir

#endif // MLIRHACC_TARGET_LLVMIR_DIALECT_ALL_H
