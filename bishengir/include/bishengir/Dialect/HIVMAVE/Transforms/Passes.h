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

#ifndef BISHENGIR_DIALECT_AVE_TRANSFORMS_PASSES_H
#define BISHENGIR_DIALECT_AVE_TRANSFORMS_PASSES_H

#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
#define GEN_PASS_DECL
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h.inc"

namespace hivmave {

/// Create a pass to normalize AVE-ops to adapt the register bitwidth
std::unique_ptr<Pass> createAVENormalizeOpsPass();

/// Create a pass to normalize arith ops for simd backend
std::unique_ptr<Pass> createReplaceWithVectorScalarPass(
    const ReplaceWithVectorScalarOptions &options = {});

/// Unroll and add deintlv for vextf
std::unique_ptr<Pass> createAveLoopOptimizePass();

/// Unroll and add deintlv for vsstb
std::unique_ptr<Pass> createProcessVsstbPass();

/// Process membar before avetointrin
std::unique_ptr<Pass> createProcessMembarPass();

/// Promote invariant predicate blocks across loop nests.
std::unique_ptr<Pass> createPromoteI1BlocksPass();

/// Implement the i1-op by vector-ave-op combination
std::unique_ptr<Pass> createI1opSoftImplPass();

/// Combine multiple AVE ops into more efficient fused ops.
std::unique_ptr<Pass>
createCombineAVEOPsPass(const CombineAVEOPsOptions &options = {});

/// Convert PLT to PGE op when true_shape is constant
std::unique_ptr<Pass> createPLTToPGEPass();

/// Convert PLT to PLTM op
std::unique_ptr<Pass> createPLTToPLTMPass();

/// Create a pass to legalize and optimize the ave op
std::unique_ptr<Pass> createLegalizeOptHIVMAVEPass();

/// Create a pass to optimize reductionLoop
std::unique_ptr<Pass> createOptimizeReductionLoopHIVMAVEPass(
    const OptimizeReductionLoopHIVMAVEOptions &options = {});

// Create a pass to convert scalar brc to vload
std::unique_ptr<Pass> createScalarBroadcastToVLoadPass();

// Create a pass to hoist vstas
std::unique_ptr<Pass> createHoistVstasPass();

/// Soft implement for reduction <xor>
std::unique_ptr<Pass> createComplexReductionIntermediateLoweringPass();

// Create a pass to duplicate unit-mask (vector<1xi1>) broadcast ops for
// single-user requirement
std::unique_ptr<Pass> createDuplicateUnitMaskBroadcastPass();

// Create a pass to analyze vector layout attribute
std::unique_ptr<Pass> createAnalyzeVectorLayoutPass();

// Create a pass to remove vector layout attribute
std::unique_ptr<Pass> createRemoveVectorLayoutAttrPass();

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

/// Generate the code for registering passes.
#define GEN_PASS_REGISTRATION
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h.inc"

} // namespace hivmave
} // namespace mlir

#endif // BISHENGIR_DIALECT_AVE_TRANSFORMS_PASSES_H
