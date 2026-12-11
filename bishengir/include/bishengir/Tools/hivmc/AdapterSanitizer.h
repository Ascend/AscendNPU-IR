//===- AdapterSanitizer.h - Mssanitizer enabling ----------------*- C++ -*-===//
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
// This file defines some funcs used to enable mssanitizer
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TOOLS_HIVMC_ADAPTERSANITIZER_H
#define BISHENGIR_TOOLS_HIVMC_ADAPTERSANITIZER_H

#include "mlir/Conversion/Passes.h"

namespace bishengir {
// Enabled when we need sanitizer
// The name of the arg need to be .arg_address_sanitizer_gm_ptr
llvm::LogicalResult
setSanitizerAddrArgName(mlir::ModuleOp module,
                        const std::unique_ptr<llvm::Module> &llvmModule);
} // namespace bishengir

#endif // BISHENGIR_TOOLS_HIVMC_ADAPTERSANITIZER_H
