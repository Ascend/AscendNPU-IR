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
#ifndef BISHENGIR_DIALECT_TRITON_TRANSFORMS_PASSES_H
#define BISHENGIR_DIALECT_TRITON_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace bishengir {
#define GEN_PASS_DECL
#include "bishengir/Dialect/Triton/Transforms/Passes.h.inc"

namespace triton {

/// Creates a pass that runs at the start of the pipeline to check if a kernel
/// is unsupported in a way that will not be resolved by the triton pipeline
std::unique_ptr<mlir::Pass> createCatchUnsupportedKernelsPass();

/// Reject missing or nonzero actual shared-memory size in affinity SIMT VFs.
std::unique_ptr<mlir::Pass> createVerifyNoImplicitSharedMemoryPass();

/// Creates a pass that converts tensors with non power of 2 dimensions
/// into tensors with power of 2 dimensions
std::unique_ptr<mlir::Pass> createConvertNonPowerTwoTensorsPass();

/// Creates a pass that converts 0D tensors into 1D tensors of shape [1]
std::unique_ptr<mlir::Pass> createConvertZeroDimTensorsPass();

/// Creates wrappers and attributes for SIMT functions
std::unique_ptr<mlir::Pass>
createAdaptGPUKernelPass(AdaptGPUKernelOptions options = {});
// Create a pass to insert init and finish for debug for SIMT mode.
std::unique_ptr<mlir::Pass> createSIMTInsertInitAndFinishForDebugPass();
/// Create a pass to convert llvm.frem to sub(mul(trunc(fdiv)))
/// IR.
std::unique_ptr<mlir::Pass> createDecomposeFRemPass();
/// Create a pass to add SIMT opt attribution.
std::unique_ptr<mlir::Pass> createSetBishengirSimtOptAttrPass(
    const SetBishengirSimtOptAttrOptions &options = {});

/// Create a pass to add SIMT opt attribution.
std::unique_ptr<mlir::Pass> createSetAllowGlobalScratchAttrPass(
    const SetAllowGlobalScratchAttrOptions &options = {});

/// Create a pass to adapt Triton IR kernel.
std::unique_ptr<mlir::Pass>
createAdaptTritonIRKernelPass(const AdaptTritonIRKernelOptions &options = {});

/// Create a pass to batch logical Triton programs onto a limited number of
/// physical SIMT cores.
std::unique_ptr<mlir::Pass> createSIMTAutoBlockifyPass(unsigned factor = 1);
std::unique_ptr<mlir::Pass>
createSIMTAutoBlockifyPass(unsigned factor,
                           llvm::StringRef gridRemainderHelper);

std::unique_ptr<mlir::Pass> createEnableAscendDPXMMAPass();

std::unique_ptr<mlir::Pass> createConvertDotInputToLinearLayoutPass();

/// Create a pass to convert f16 operations to f32 operations
std::unique_ptr<mlir::Pass> createLegalizeF16ForTritonPass();

/// Create a pass to convert slice-based concatenation to select based.
std::unique_ptr<mlir::Pass> createFixFusedCatPass();

/// Create a pass to lower restricted forms of tensor.extract_slice and
/// tensor.insert_slice ops into tt.load/tt.store ops
std::unique_ptr<mlir::Pass> createRewriteSliceOpToMemoryOpsPass();

/// Create a pass to rewrite a restricted form of `tensor.extract_slice` and
/// `tensor.insert_slice` (single-axis power-of-two block index along any one
/// axis, with the offset a multiple of the block size) into Triton dialect
/// ops: `tt.trans`, `tt.reshape`, `tt.split`, `tt.join`.
std::unique_ptr<mlir::Pass> createRewriteSliceOpToTritonPass();

/// Create a pass to expand source tensors of triton::GatherOp ops when
/// the source tensor is smaller than the indices tensor at gather axis
/// and when num warps > 1, num elements of indices tensor > 32
std::unique_ptr<mlir::Pass> createExpandGatherOpSourcesPass();

/// Create a pass that erases all `annotation.mark` ops in the module.
std::unique_ptr<mlir::Pass> createRemoveAnnotationMarkPass();

/// Create a pass to decompose reduction.
std::unique_ptr<mlir::Pass> createDecomposeReductionPass();

/// Create a pass to convert remove unnecessary layout conversion to imporve
/// performance
std::unique_ptr<mlir::Pass> createOptimizeLayoutsPass();

/// Create a pass to optimize loads
std::unique_ptr<mlir::Pass> createOptimizeLoadsPass();
std::unique_ptr<mlir::Pass> createOptimizeLoadsPass(bool foldTileBounds);

/// Create a pass to split loops up and tailor arange ranges
std::unique_ptr<mlir::Pass> createLoopRestructureArangeOptimizationPass();

std::unique_ptr<mlir::Pass>
createGetTritonMetadataPass(const GetTritonMetadataOptions &options = {});

/// Create a pass that prints the fractal zN layout mapping for a given offset.
std::unique_ptr<mlir::Pass>
createDumpFractalLayoutPass(const DumpFractalLayoutOptions &options = {});

/// Create a pass to optimize division operations for SIMT execution.
std::unique_ptr<mlir::Pass> createSIMTFastDivPass();

/// Create a pass that converts tt.load/tt.store with ptr<6> to
/// ttg.local_load/ttg.local_store with memdesc types.
std::unique_ptr<mlir::Pass> createLowerDotBuffersAndSharedMemPass();

std::unique_ptr<mlir::Pass> createLowerRemainingTensorDialectPass();

/// Create a pass to flatten memdesc struct args to bare pointers.
std::unique_ptr<mlir::Pass> createFlattenMemDescArgsPass();

/// Create a pass that propagates shared memory offsets from local_alloc to
/// call_scalar and removes ordering-only local_load ops.
std::unique_ptr<mlir::Pass> createPopulateSharedMemoryOffsetToDPXPass();

/// Create a pass that groups dependent dot chains and marks
/// selected groups for fused lowering.  Runs before TileDotLoads so the
/// grouped dots are invisible to K-tiling and SHM staging.
std::unique_ptr<mlir::Pass> createGroupDotChainsForOverlapPass();

/// Create a pass to tile tt.dot load inputs to reduce register spill.

std::unique_ptr<mlir::Pass>
createTileDotLoadsPass(const TileDotLoadsOptions &options = {});

/// Create a pass that performs cheap math rewrites: math.exp -> math.exp2
/// with a log2(e) factor (downstream canonicalize folds it into any
/// adjacent constant-splat scale)
std::unique_ptr<mlir::Pass> createOptimizeMathPass();

/// Optimize shared expressions after SIMT auto blockification.
std::unique_ptr<mlir::Pass> createOptimizeSIMTExpressionsPass();

/// Create a pass that folds the no-op lanes of a select chain feeding a
/// `tt.atomic_rmw` reduction (e.g. `fadd` with `0`) into the atomic's mask so
/// those lanes are skipped. Only applies to atomic reductions with an unused
/// result.
std::unique_ptr<mlir::Pass> createOptimizeAtomicReductionPass();

/// Run two complementary transformations on K-tile chain loops:
///   1. Hoist any tt.trans whose source is loop-invariant out of every
///      scf.for (targeted LICM specialization).
///   2. Fuse adjacent scf.for ops with identical bounds when their
///      chains are independent AND their combined SMEM footprint stays
///      under 70% of the kernel's SMEM budget, so the instruction
///      scheduler sees both chains in one body and can interleave their
///      issue.
std::unique_ptr<mlir::Pass> createHoistAndFuseDotChainsPass(
    const HoistAndFuseDotChainsOptions &options = {});

/// Optimize closed wide 1D `#ttg.blocked` scan+reduction slices in TTGIR into
/// register-resident tile loops when `ttg.num-warps == 1`.
std::unique_ptr<mlir::Pass> createOptimizeSIMTCollectivesPass(
    const OptimizeSIMTCollectivesOptions &options = {});

#define GEN_PASS_REGISTRATION
#include "bishengir/Dialect/Triton/Transforms/Passes.h.inc"

} // namespace triton

} // namespace bishengir

#endif // BISHENGIR_DIALECT_TRITON_TRANSFORMS_PASSES_H
