//===- PassPipeline.h - BiShengIR HIVMC pass pipeline------------*- C++ -*-===//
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

#ifndef BISHENGIR_TOOLS_HIVMC_PASSPIPELINE_H
#define BISHENGIR_TOOLS_HIVMC_PASSPIPELINE_H

#include "bishengir/Tools/hivmc/Config.h"
#include "mlir/Pass/PassOptions.h"

namespace bishengir {

/// Build the pipelines of lowering HIVM To LLVM from config.
void buildBiShengHIRAVEToLLVMPipeline(mlir::OpPassManager &pm,
                                      const HIVMCMainConfig &config);
void buildLowerToLLVMPipeline(OpPassManager &pm, const HIVMCMainConfig &config);

/// Build SIMT SIMD pipeline
void buildSIMTPipeline(OpPassManager &pm, const HIVMCMainConfig &config);

void buildFinalMixVFCompilePipeline(OpPassManager &pm, const HIVMCMainConfig &config);

/// Register a pass that compiles module into binary.
void registerHIVMCCompilePass();

} // namespace bishengir

#endif // BISHENGIR_TOOLS_HIVMC_PASSPIPELINE_H
