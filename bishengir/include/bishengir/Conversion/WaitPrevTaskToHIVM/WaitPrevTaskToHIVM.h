//===- WaitPrevTaskToHIVM.h - wait_prev_task call lowering ----*- C++ -*-===//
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
