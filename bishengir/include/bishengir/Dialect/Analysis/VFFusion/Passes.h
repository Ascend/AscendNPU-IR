//===- Passes.h - Pass Entrypoints --------------------------------*- C++-*-==//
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
// This header file defines prototypes that expose pass constructors.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_ANALYSIS_VFFUSION_PASSES_H
#define BISHENGIR_DIALECT_ANALYSIS_VFFUSION_PASSES_H

#include "bishengir/Dialect/Analysis/VFFusion/VFFusionInterfaces.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
#define GEN_PASS_DECL
#include "bishengir/Dialect/Analysis/VFFusion/Passes.h.inc"
namespace analysis {

/// Creates a pass to fuse vf function.
std::unique_ptr<Pass> createVFFusionPass(const VFFusionOptions &option = {});

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

/// Generate the code for registering passes.
#define GEN_PASS_REGISTRATION
#include "bishengir/Dialect/Analysis/VFFusion/Passes.h.inc"

} // namespace analysis
} // namespace mlir

#endif // BISHENGIR_DIALECT_ANALYSIS_VFFUSION_PASSES_H
