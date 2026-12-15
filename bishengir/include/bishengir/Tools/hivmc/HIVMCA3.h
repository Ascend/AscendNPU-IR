//===- HIVMCA3.h - HIVMC Tool Support ------------------------------*-
// C++-*-===//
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

#ifndef BISHENGIR_TOOLS_HIVMC_HIVMC_A3_H
#define BISHENGIR_TOOLS_HIVMC_HIVMC_A3_H

#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Tools/hivmc/Utility.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"
#include "llvm/Support/LogicalResult.h"

#include <map>
#include <string>

namespace bishengir {

using OwningModuleRef = mlir::OwningOpRef<mlir::ModuleOp>;
using PipelineModuleResult = llvm::SmallVector<OwningModuleRef>;


mlir::LogicalResult runHIVMCCompileA3(mlir::ModuleOp module,
                                   HIVMCMainConfig config);

llvm::FailureOr<PipelineModuleResult> runBiShengLIRCompileA3(
    mlir::ModuleOp module, HIVMCMainConfig config,
    const std::map<SubCoreTarget, std::string> &bitcodePaths);

} // namespace bishengir

#endif // BISHENGIR_TOOLS_HIVMC_HIVMC_H
