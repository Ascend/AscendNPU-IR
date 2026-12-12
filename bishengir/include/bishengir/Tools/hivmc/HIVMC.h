//===- HIVMC.h - HIVMC Tool Support ------------------------------*- C++-*-===//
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

#ifndef BISHENGIR_TOOLS_HIVMC_HIVMC_H
#define BISHENGIR_TOOLS_HIVMC_HIVMC_H

#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Tools/hivmc/Utility.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LLVM.h"

#include <map>
#include <string>

/// Overview of the relationships between the binary tools and the effects of
/// some key compile options.
///
/// +bishengir-compile--------------+
/// |                               |
/// |     MLIR+-----------+--+      |
/// |      |  |  HFusion  +--+------+-- enable-hfusion-compile
/// |      |  +-----+-----+  |      |
/// |  bishengir-hivm-compile----+  |
/// |  |   |  +-----v-----+  |   |  |
/// |  |   |  |   HIVM    +--+---+--+----- enable-hivm-compile
/// |  |   |  +-----+-----+  |   |  |
/// |  | hivmc-----------------+ |  |
/// |  | | | +------v------+ | | |  |
/// |  | | | |    HIVM     | | | |  |
/// |  | | | |Minimal OpSet| | | |  |
/// |  | | +-+------+------+-+ | |  |
/// |  | |          +----------+-+--+------ convert-hir-to-lir
/// |  | |   +------v------+   | |  |
/// |  | |   |   LLVM IR   |   | |  |
/// |  | |   +------+------+   | |  |
/// |  | |          +----------+-+--+-----  enable-lir-compile
/// |  | |   +------v------+   | |  |
/// |  | |   |   binary    |   | |  |
/// |  | |   +-------------+   | |  |
/// |  | +---------------------+ |  |
/// |  +-------------------------+  |
/// +-------------------------------+
///
/// NEXT: After open-sourcing HIVM, the `bishengir-hivm-compile` tool
/// will be merged with `bishengir-compile`.

namespace bishengir {

std::string registerAndParseCLIOptions(int argc, char **argv);

/// Main entry point to run BiShengIR pipeline to compile module into
/// binary.
mlir::LogicalResult runHIVMCCompile(mlir::ModuleOp module,
                                   HIVMCMainConfig config);

void registerHIVMCCompilePass();

} // namespace bishengir

#endif // BISHENGIR_TOOLS_HIVMC_HIVMC_H
