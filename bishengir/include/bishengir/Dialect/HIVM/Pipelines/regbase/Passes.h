//===- Passes.h - HIVM pipeline entry points --------------------*- C++ -*-===//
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
// This header file defines prototypes of all HIVM pipelines.
//
//===----------------------------------------------------------------------===//
#ifndef BISHENGIR_DIALECT_HIVM_PIPELINES_REGBASE_PASSES_H
#define BISHENGIR_DIALECT_HIVM_PIPELINES_REGBASE_PASSES_H

#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Pipelines/HIVMPipelineBase.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "mlir/Pass/PassOptions.h"

namespace mlir {
namespace hivm {
namespace regbase {

//===----------------------------------------------------------------------===//
// Building and Registering.
//===----------------------------------------------------------------------===//

void buildHIVMTensorOptimizations(
    OpPassManager &pm, const HIVMPipelineOptions &hivmPipelineOptions);

/// Adds the "LowerHIVM" pipeline to the `OpPassManager`. This is the
/// standard pipeline for lowering from HIVM dialect to LLVM IR.
/// \note This includes the `ConvertToHIVM` pipeline.
void buildLowerHIVMPipelines(OpPassManager &pm,
                             const HIVMPipelineOptions &hivmPipelineOptions);

/// Register each RegBase HIVM pass for the kernel kinds in its HIVMPass
/// `kernelKinds` list, and the callback that runs InferFuncCoreType after a
/// pass with `classifyKernel` set. Both come from HIVM Passes.td.
/// Idempotent; called by the pipeline builders themselves.
void registerKernelKindPassesForRegbase();

/// Register the "LowerHIVM" pipeline.
void registerLowerHIVMPipelines();

/// Adds sync-block-lock finalize passes (insert infer-sync-block-lock-num/init
/// + lower create_sync_block_lock + mark subblock + insert free_lock_var)
/// before HIVM to Standard conversion.
void addSyncBlockLockFinalizePasses(OpPassManager &pm);

} // namespace regbase
} // namespace hivm
} // namespace mlir

#endif // BISHENGIR_DIALECT_HIVM_PIPELINES_REGBASE_PASSES_H
