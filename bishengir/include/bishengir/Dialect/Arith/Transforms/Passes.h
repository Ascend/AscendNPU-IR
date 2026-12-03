//===- Passes.h - Pass Entrypoints ------------------------------*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
//===----------------------------------------------------------------------===//
//
// This header file defines prototypes that expose pass constructors.
//
//===----------------------------------------------------------------------===//
#ifndef BISHENGIR_DIALECT_ARITH_TRANSFORMS_PASSES_H
#define BISHENGIR_DIALECT_ARITH_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"

namespace mlir {
#define GEN_PASS_DECL
#include "bishengir/Dialect/Arith/Transforms/Passes.h.inc"

namespace arith {

/// Convert tensor selects with scalar conditions to scf.if.
std::unique_ptr<Pass> createConvertTensorSelectToIfPass();

/// Pass to normalizes arith ops to meet HIVM requirements.
std::unique_ptr<Pass> createNormalizeArithPass();

/// Pass to lift arith.index_cast to simplify vector instr lowering
std::unique_ptr<Pass> createLiftArithIndexCastPass();

/// Move up arith op to prevent fusable operations from being blocked by arith
/// op.
std::unique_ptr<Pass> createMoveUpArithPass();

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

#define GEN_PASS_REGISTRATION
#include "bishengir/Dialect/Arith/Transforms/Passes.h.inc"
} // namespace arith
} // namespace mlir

#endif // BISHENGIR_DIALECT_ARITH_TRANSFORMS_PASSES_H
