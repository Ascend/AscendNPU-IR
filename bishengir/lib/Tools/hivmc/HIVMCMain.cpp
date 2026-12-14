//===-------- HIVMCMain.cpp - HIVMC Compile Tool Support C++-*--------------==//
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

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Triton/Pipelines/Passes.h"
#include "bishengir/Pass/PassManager.h"
#include "bishengir/Tools/hivmc/AdapterSanitizer.h"
#include "bishengir/Tools/hivmc/Config.h"
#include "bishengir/Tools/hivmc/HIVMC.h"
#include "bishengir/Tools/hivmc/HIVMCA3.h"
#include "bishengir/Tools/hivmc/HIVMCA5.h"

#include "llvm/IR/Module.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/DataExtractor.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"

#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseIntrins.h"

#define DEBUG_TYPE "bishengir-compile"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << X << "\n")

using namespace bishengir;
using namespace llvm;
using namespace mlir;
using namespace object;

LogicalResult bishengir::runHIVMCCompile(mlir::ModuleOp module,
                                         HIVMCMainConfig config) {
  if (failed(checkOptionValidity(config))) {
    return failure();
  }
  CompileTiming timing;

  LogicalResult runPipelineStatus = failure();
  if (config.shouldCompileA3()) {
    runPipelineStatus = runHIVMCCompileA3(module, config);
  } else if (config.shouldCompileA5()) {
    // The pipeline has already reported the failure on stderr; only its
    // success or failure matters here.
    llvm::Error err = runHIVMCCompileA5(module, config);
    runPipelineStatus = success(!err);
    llvm::consumeError(std::move(err));
  }

  return runPipelineStatus;
}
