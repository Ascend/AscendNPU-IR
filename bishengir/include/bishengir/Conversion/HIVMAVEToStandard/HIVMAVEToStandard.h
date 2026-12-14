//===- HIVMAVEToStandard.h - Convert HIVMAVE dialect to Standard dialect --===//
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

#ifndef BISHENGIR_CONVERSION_HIVMAVETOSTANDARD_HIVMAVETOSTANDARD_H_
#define BISHENGIR_CONVERSION_HIVMAVETOSTANDARD_HIVMAVETOSTANDARD_H_

#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
class ModuleOp;
class Pass;

#define GEN_PASS_DECL_CONVERTHIVMAVETOSTANDARD
#include "bishengir/Conversion/Passes.h.inc"

namespace hivmave {
/// Populate the given list with patterns that convert from HIVM to Standard.
void populateHIVMAVEToStandardConversionPatterns(RewritePatternSet &patterns);
} // namespace hivmave

/// Create a pass to convert HIVMAVE operations to the Standard dialect.
std::unique_ptr<Pass> createConvertHIVMAVEToStandardPass();

} // namespace mlir

#endif // BISHENGIR_CONVERSION_HIVMAVETOSTANDARD_HIVMAVETOSTANDARD_H_
