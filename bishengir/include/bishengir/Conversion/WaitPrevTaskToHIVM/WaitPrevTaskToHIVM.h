//===- WaitPrevTaskToHIVM.h - wait_prev_task call lowering ----*- C++ -*-===//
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

#ifndef BISHENGIR_CONVERSION_WAITPREVTASKTOHIVM_WAITPREVTASKTOHIVM_H
#define BISHENGIR_CONVERSION_WAITPREVTASKTOHIVM_WAITPREVTASKTOHIVM_H

#include <memory>

namespace mlir {
class Pass;

#define GEN_PASS_DECL_CONVERTWAITPREVTASKCALLTOHIVM
#include "bishengir/Conversion/Passes.h.inc"

/// Create a pass that rewrites calls to the well-known wait_prev_task
/// function into `hivm.hir.wait_prev_task`.
std::unique_ptr<Pass> createConvertWaitPrevTaskCallToHIVMPass();

} // namespace mlir

#endif // BISHENGIR_CONVERSION_WAITPREVTASKTOHIVM_WAITPREVTASKTOHIVM_H
