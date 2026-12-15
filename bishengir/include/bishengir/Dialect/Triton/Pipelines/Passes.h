//===- Passes.h - Triton pipeline entry points ------------------*- C++ -*-===//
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
// This header file defines prototypes of all Triton pipelines.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_TRITON_PIPELINES_PASSES_H
#define BISHENGIR_DIALECT_TRITON_PIPELINES_PASSES_H

#include "bishengir/Tools/bishengir-compile/BiShengIRCompile.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassOptions.h"

#include "proton/Dialect/include/Conversion/ProtonToProtonGPU/Passes.h"

namespace bishengir {
namespace triton {

struct LowerTritonPipelineOptions
    : public mlir::PassPipelineOptions<LowerTritonPipelineOptions> {
  PassOptions::Option<int32_t> numWarps{
      *this, "num-warps", llvm::cl::desc("Number of warps"), llvm::cl::init(4)};
  PassOptions::Option<int32_t> threadsPerWarp{
      *this, "threads-per-warp", llvm::cl::desc("Number of threads per warp"),
      llvm::cl::init(32)};
  PassOptions::Option<int32_t> sharedDynamicSize{
      *this, "shared-memory-size",
      llvm::cl::desc("max size of shared memory available for simt vf"),
      llvm::cl::init(122880)};
  bool requireZeroSharedMemory = false;
  PassOptions::Option<uint32_t> simtOptimizationMode{
      *this, "simt-optimization-mode",
      llvm::cl::desc("set modes for some simt optimization passes"),
      llvm::cl::init(900101)};
  PassOptions::Option<bool> enableCGroupingDotTileLowering{
      *this, "enable-c-grouping-dot-tile-lowering",
      llvm::cl::desc("enable C-grouping dot marking, tiling, and FMA-layout "
                     "lowering"),
      llvm::cl::init(false)};
  PassOptions::Option<bool> disableDecomposeReduction{
      *this, "disable-decompose-reduction",
      llvm::cl::desc("disable decompose reduction"), llvm::cl::init(false)};
  PassOptions::Option<bool> disableReorderInstruction{
      *this, "disable-reorder-instruction",
      llvm::cl::desc("disable reorder instruction"), llvm::cl::init(false)};
  PassOptions::Option<bool> disableSliceOptimizations{
      *this, "disable-slice-optimizations",
      llvm::cl::desc("disable RewriteSliceOpToMemoryOps pass"),
      llvm::cl::init(false)};
  PassOptions::Option<bool> enableSinkDPXLoad{
      *this, "enable-sink-dpx-load",
      llvm::cl::desc("enable post-lowering instruction scheduling that "
                     "reduces register pressure by interleaving "
                     "load-compute-store chains"),
      llvm::cl::init(false)};
  PassOptions::Option<bool> enableOptimizeMath{
      *this, "enable-optimize-math",
      llvm::cl::desc("enable optimize math pass"), llvm::cl::init(false)};
  PassOptions::Option<bool> enableOptimizeAtomicReduction{
      *this, "enable-optimize-atomic-reduction",
      llvm::cl::desc("enable the pass that skips no-op atomic reductions, e.g. "
                     "atomic.rmw.fadd(ptr, 0.f)"),
      llvm::cl::init(true)};
  PassOptions::Option<int> KTileSize{
      *this, "k-tile-size",
      llvm::cl::desc("custom tile size for k tiling (must perfectly divide K)"),
      llvm::cl::init(0)};
  PassOptions::Option<bool> enableGlobalScratchAllocation{
      *this, "enable-global-scratch-allocation",
      llvm::cl::desc("enable the use of global scratch memory"),
      llvm::cl::init(false)};
  PassOptions::Option<bool> enableSIMTFastDiv{
      *this, "enable-simt-fast-div",
      llvm::cl::desc("enable SIMT fast division optimization"),
      llvm::cl::init(true)};
  PassOptions::Option<bool> enableSIMTDeviceDebug{
      *this, "enable-simt-device-debug",
      llvm::cl::desc("enable SIMT device print and assert lowering"),
      llvm::cl::init(true)};
  PassOptions::Option<bool> useDPX{
      *this, "use-dpx",
      llvm::cl::desc("enable SIMT lowering through DPX Dialect"),
      llvm::cl::init(true)};
  PassOptions::Option<std::string> tritonMetadataOutput{
      *this, "triton-metadata-output",
      llvm::cl::desc("File to dump triton metadata. -- means stdout"),
      llvm::cl::init("")};
  PassOptions::Option<bool> enableSIMTAutoBlockify{
      *this, "enable-simt-auto-blockify",
      llvm::cl::desc("Enable auto blockify for SIMT kernel"),
      llvm::cl::init(false)};
  PassOptions::Option<unsigned> superBlockFactor{
      *this, "super-block-factor", llvm::cl::desc("Factor of super blocking"),
      llvm::cl::init(1)};
  PassOptions::Option<bool> superBlockBarrier{
      *this, "super-block-barrier",
      llvm::cl::desc("Enable/disable super-block barrier lowering"),
      llvm::cl::init(false)};
  mlir::triton::proton::ConvertProtonToProtonGPUOptions protonGPUCompileConfig;
};

//===----------------------------------------------------------------------===//
// Building and Registering.
//===----------------------------------------------------------------------===//

/// Adds the pipeline to lower Triton dialect to LLVM Dialect.
void buildLowerTritonPipeline(mlir::OpPassManager &pm,
                              const LowerTritonPipelineOptions &options);
/// Use an outlined X remainder only in a pipeline which installed the helper.
void buildLowerTritonPipeline(mlir::OpPassManager &pm,
                              const LowerTritonPipelineOptions &options,
                              llvm::StringRef gridRemainderHelper);

/// Build the exact prefix used by the full lowering through layout assignment.
void buildTritonLayoutPipeline(mlir::OpPassManager &pm,
                               const LowerTritonPipelineOptions &options,
                               llvm::StringRef gridRemainderHelper);

/// Register a pipeline to lower Triton dialect.
void registerLowerTritonPipeline();

} // namespace triton
} // namespace bishengir

#endif // BISHENGIR_DIALECT_TRITON_PIPELINES_PASSES_H
