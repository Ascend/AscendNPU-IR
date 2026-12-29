//===- Passes.h - AVE pipeline entry points ---------------------*- C++ -*-===//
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
// This header file defines prototypes of all AVE pipelines.
//
//===----------------------------------------------------------------------===//
#ifndef BISHENGIR_DIALECT_AVE_PIPELINES_PASSES_H
#define BISHENGIR_DIALECT_AVE_PIPELINES_PASSES_H

#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h"
#include "mlir/Pass/PassOptions.h"

namespace mlir {
namespace hivmave {

struct HIVMAVEPipelineOptions
    : public mlir::PassPipelineOptions<HIVMAVEPipelineOptions> {
  // -------------------------------------------------------------------------//
  //                       feature control options                            //
  // -------------------------------------------------------------------------//
  PassOptions::Option<bool> enableTritonKernelCompile{
      *this, "enable-triton-kernel-compile",
      llvm::cl::desc("Enable triton kernel compile"), llvm::cl::init(false)};
  PassOptions::Option<bool> enableMixedCV{
      *this, "enable-mixed-cv", llvm::cl::desc("Enable mixed CV compilation"),
      llvm::cl::init(false)};
  PassOptions::Option<bool> enableLayoutOptimization{
      *this, "enable-layout-optimization",
      llvm::cl::desc("Enable Layout Optimization"), llvm::cl::init(true)};
  PassOptions::Option<bool> enableFullSIMTCompile{
      *this, "pure-simt", llvm::cl::desc("Enable full simt compile"),
      llvm::cl::init(false)};

  // -------------------------------------------------------------------------//
  //                  optimization control options                            //
  // -------------------------------------------------------------------------//
  PassOptions::Option<bool> enableAutoMultiBuffer{
      *this, "enable-auto-multi-buffer",
      llvm::cl::desc("Enable automatic multi-buffer optimization"),
      llvm::cl::init(false)};

  PassOptions::Option<bool> limitAutoMultiBufferOnlyForLocalBuffer{
      *this, "limit-auto-multi-buffer-only-for-local-buffer",
      llvm::cl::desc("When enable-auto-multi-buffer = true, limit it only work "
                     "for local buffer"),
      llvm::cl::init(false)};

  PassOptions::Option<MultiBufferStrategy> limitAutoMultiBufferOfLocalBuffer{
      *this, "limit-auto-multi-buffer-of-local-buffer",
      llvm::cl::desc("When enable-auto-multi-buffer = true, limit local buffer "
                     "mode"),
      llvm::cl::values(
          clEnumValN(MultiBufferStrategy::NO_LIMIT, "no-limit", "No limit"),
          clEnumValN(MultiBufferStrategy::CUBE_NO_L0C, "no-l0c",
                     "Disable l0c multi buffer")),
      llvm::cl::init(MultiBufferStrategy::CUBE_NO_L0C)};

  PassOptions::Option<MultiBufferStrategy> limitMixAutoMultiBufferBuffer{
      *this, "limit-mix-auto-multi-buffer-buffer",
      llvm::cl::desc("When enable-auto-multi-buffer = true, limit it only work"
                     "for NO_LIMIT, ONLY_CUBE, ONLY_VECTOR"),
      llvm::cl::values(clEnumValN(MultiBufferStrategy::NO_LIMIT, "no-limit",
                                  "limited to cube and vector"),
                       clEnumValN(MultiBufferStrategy::ONLY_CUBE, "only-cube",
                                  "limited to cube"),
                       clEnumValN(MultiBufferStrategy::ONLY_VECTOR,
                                  "only-vector", "limited to vector")),
      llvm::cl::init(MultiBufferStrategy::ONLY_CUBE)};

  PassOptions::Option<unsigned> workspaceMultiBufferNum{
      *this, "set-workspace-multibuffer",
      llvm::cl::desc("Set multibuffer number of workspace, defaults to 2"),
      llvm::cl::init(2)};

  PassOptions::Option<bool> enableAutoBindSubBlock{
      *this, "enable-auto-bind-sub-block",
      llvm::cl::desc("Enable auto bind sub block"), llvm::cl::init(true)};

  PassOptions::Option<bool> enableAutoCVBalance{
      *this, "enable-auto-cv-balance",
      llvm::cl::desc("Enable balancing when pipelining CV ops"),
      llvm::cl::init(false)};

  PassOptions::Option<bool> enableAutoStorageAlign{
      *this, "enable-auto-storage-align",
      llvm::cl::desc("Enable mark/enable storage align"), llvm::cl::init(true)};

  PassOptions::Option<bool> enableGlobalWorkspaceReuse{
      *this, "enable-global-workspace-reuse",
      llvm::cl::desc("Enable global workspace reuse"), llvm::cl::init(false)};

  PassOptions::Option<bool> enablePrintMemoryAllocatedSize{
      *this, "enable-print-memory-allocated-size",
      llvm::cl::desc("Enable print memory allocated size"),
      llvm::cl::init(false)};

  PassOptions::Option<bool> enableHIVMInjectBarrierAllSync{
      *this, "enable-hivm-inject-barrier-all-sync",
      llvm::cl::desc("Enable barrier all mode for HIVM inject sync"),
      llvm::cl::init(false)};

  PassOptions::Option<bool> enableInjectBlockAllSync{
      *this, "enable-hivm-inject-block-all-sync",
      llvm::cl::desc("Enable inject all block sync for HIVM injectBlockSync"),
      llvm::cl::init(false)};

  PassOptions::Option<bool> disableAutoInjectBlockSync{
      *this, "disable-auto-inject-block-sync",
      llvm::cl::desc("Disable auto generating sync block wait/set by "
                     "InjectBlockSync pass"),
      llvm::cl::init(false)};

  PassOptions::Option<bool> enableHIVMGraphSyncSolver{
      *this, "enable-hivm-graph-sync-solver",
      llvm::cl::desc("Enable HIVM Graph-Sync-Solver Auto-Sync Pass"),
      llvm::cl::init(false)};

  PassOptions::Option<bool> enableUnitFlagSync{
      *this, "enable-hivm-unit-flag-sync",
      llvm::cl::desc("Enable inject sync pass to use unit-flag modes for "
                     "synchronization"),
      llvm::cl::init(false)};

  PassOptions::Option<std::string> target{*this, "target",
                                          llvm::cl::desc("Target device name"),
                                          llvm::cl::init("Ascend910B1")};

  PassOptions::Option<bool> enableCodeMotion{
      *this, "enable-code-motion",
      llvm::cl::desc("Enable code-motion/subset-hoist"), llvm::cl::init(true)};

  PassOptions::Option<int32_t> enableVfMergeLevel{
      *this, "enable-vf-merge-level",
      llvm::cl::desc("Enable merging vector function"), llvm::cl::init(1)};

  PassOptions::Option<bool> enableDirectHIVMLowering{
      *this, "enable-direct-hivm-lowering",
      llvm::cl::desc("enable-direct-hivm-lowering"), llvm::cl::init(false)};

  PassOptions::Option<bool> enableFusedMultiplyAdd{
      *this, "enable-fused-multiply-add",
      llvm::cl::desc("Enable fused multiply add"), llvm::cl::init(false)};

  PassOptions::Option<bool> enableI1BlockPromotion{
      *this, "enable-i1-block-promotion",
      llvm::cl::desc("Promote loop-invariant predicate blocks to registers"),
      llvm::cl::init(true)};

  PassOptions::Option<bool> enableAveLoopOptimize{
      *this, "enable-ave-loop-optimize",
      llvm::cl::desc("Enable AVE small-width loop optimization"),
      llvm::cl::init(true)};

  PassOptions::Option<bool> foldScalarSub{
      *this, "fold-scalar-sub",
      llvm::cl::desc("Fold a vector-vector subtract of a broadcast scalar "
                     "into a vector-scalar add of the negated scalar"),
      llvm::cl::init(false)};

  PassOptions::Option<bool> enableND2NZOnVector{
      *this, "enable-hivm-nd2nz-on-vector",
      llvm::cl::desc("Enable hivm nd2nz on vector"), llvm::cl::init(false)};

  PassOptions::Option<bool> enableAutoBlockifyLoop{
      *this, "enable-auto-blockify-loop",
      llvm::cl::desc("Enable auto loop on blocks when logical blocknum is "
                     "larger than physical one"),
      llvm::cl::init(false)};

  PassOptions::Option<bool> useDPX{
      *this, "use-dpx",
      llvm::cl::desc("Enable SIMT lowering through DPX Dialect."),
      llvm::cl::init(true)};

  PassOptions::Option<int> disableDecomposeReduction{
      *this, "disable-decompose-reduction",
      llvm::cl::desc("Disable decompose reduction"), llvm::cl::init(false)};

  PassOptions::Option<int> disableReorderInstruction{
      *this, "disable-reorder-instruction",
      llvm::cl::desc("Disable reorder instruction"), llvm::cl::init(false)};

  PassOptions::Option<int> simtVFDynamicSize{
      *this, "simt-vf-dynamic-size",
      llvm::cl::desc("Dynamic ub size(KB) for simt VF. Default is 216"),
      llvm::cl::init(216)};

  PassOptions::Option<int> maxReductionSplitNum{
      *this, "max-reduction-split",
      llvm::cl::desc("Max split times for reductionLoop. Default is 1"),
      llvm::cl::init(1)};

  PassOptions::Option<unsigned> superBlockFactor{
      *this, "super-block-factor",
      llvm::cl::desc("The factor of super-blocking (must be a power of 2, "
                     ">= 1). Default is 1, i.e. super-blocking is disabled."),
      llvm::cl::init(1)};
};

struct ConvertToHIVMAVEPipelineOptions
    : public mlir::PassPipelineOptions<ConvertToHIVMAVEPipelineOptions> {
  PassOptions::Option<bool> enableTritonKernelCompile{
      *this, "enable-triton-kernel-compile",
      llvm::cl::desc("Enable Triton kernel compilation"),
      llvm::cl::init(false)};

  PassOptions::Option<bool> enableAutoBlockifyLoop{
      *this, "enable-auto-blockify-loop",
      llvm::cl::desc("Enable auto loop on blocks when logical blocknum is "
                     "larger than physical one"),
      llvm::cl::init(false)};

  PassOptions::Option<bool> enableRegBaseHIVMPipe{
      *this, "enable-regbase-hivmpipe",
      llvm::cl::desc("Enable hivmpipeline on RegBase"), llvm::cl::init(false)};
};

//===----------------------------------------------------------------------===//
// Building and Registering.
//===----------------------------------------------------------------------===//

/// Adds the "LowerAVE" pipeline to the `OpPassManager`. This is the
/// standard pipeline for lowering from AVE dialect to LLVM IR.
void buildLowerAVEPipelines(
    OpPassManager &pm, const HIVMAVEPipelineOptions &hivmAVEPipelineOptions);

/// Register the "LowerHIVM" pipeline.
void registerLowerAVEPipelines();

} // namespace hivmave
} // namespace mlir

#endif // BISHENGIR_DIALECT_AVE_PIPELINES_PASSES_H
