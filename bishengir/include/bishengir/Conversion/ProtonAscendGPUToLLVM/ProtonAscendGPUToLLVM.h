//===--ProtonnAscendGPUToLLVM.h - ProtonAscendGPU to LLVM Conversion -----*- C++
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
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef PROTON_CONVERSION_PROTONASCENDGPUTOLLVM_PASSES_H
#define PROTON_CONVERSION_PROTONASCENDGPUTOLLVM_PASSES_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace bishengir::triton::proton::gpu {

std::unique_ptr<mlir::Pass> createConvertProtonAscendGPUToLLVMPass();
std::unique_ptr<mlir::Pass>
createAllocateProtonAscendGlobalScratchBufferPass();

#define GEN_PASS_DECL_CONVERTPROTONASCENDGPUTOLLVM
#define GEN_PASS_DECL_ALLOCATEPROTONASCENDGLOBALSCRATCHBUFFERPASS
#include "bishengir/Conversion/Passes.h.inc"

} // namespace bishengir::triton::proton::gpu

#endif
