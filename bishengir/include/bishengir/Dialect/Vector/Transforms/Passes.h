//===- Passes.h - Pass Entrypoints ------------------------------*- C++ -*-===//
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
#ifndef BISHENGIR_DIALECT_VECTOR_TRANSFORMS_PASSES_H
#define BISHENGIR_DIALECT_VECTOR_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"

namespace mlir {
#define GEN_PASS_DECL
#include "bishengir/Dialect/Vector/Transforms/Passes.h.inc"

namespace vector {

/// Creates a pass to normalize vector ops to fit HIVM requirements.
std::unique_ptr<Pass> createNormalizeVectorPass();

/// Creates a pass to hoist constant vector masks to the function entry.
std::unique_ptr<Pass> createHoistConstantMasksPass();

/// Creates a pass to peel loops containing vector.transfer_read with
/// transpose permutation.
std::unique_ptr<Pass> createPeelLoopsContainingTransposePass();

/// Creates an operation pass to convert `transfer.read` and `transfer.write`
/// to vector.load and vector.write.
std::unique_ptr<Pass> createVectorTransferLoweringPass();

// Create a pass to materialize transfer_write to destination.
std::unique_ptr<Pass> createMaterializeVectorWriteToDestinationPass();

#define GEN_PASS_REGISTRATION
#include "bishengir/Dialect/Vector/Transforms/Passes.h.inc"
} // namespace vector
} // namespace mlir

#endif // BISHENGIR_DIALECT_VECTOR_TRANSFORMS_PASSES_H
