//===- TritonPipelines.cpp - BiShengIR Triton pipelines ------------------===//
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

#include "bishengir/Config/bishengir-config.h"

#if BISHENGIR_ENABLE_TRITON_COMPILE
#include "Conversion/ProtonGPUToLLVM/Passes.h"
#include "Conversion/ProtonToProtonGPU/Passes.h"
#include "NVGPUToLLVM/NVGPUToLLVMPass.h"
#include "NVGPUToLLVM/Passes.h"
#include "TritonNVIDIAGPUToLLVM/Passes.h"
#include "bishengir/Conversion/TritonAscendGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonGPUToLLVM/Passes.h"
#include "triton/Conversion/TritonToTritonGPU/Passes.h"
#include "triton/Dialect/Triton/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/Passes.h"
#endif

#include "bishengir/Conversion/Passes.h"
#include "bishengir/Dialect/Triton/Pipelines/Passes.h"
#include "bishengir/Dialect/Triton/Transforms/Passes.h"
#include "bishengir/Tools/bishengir-compile/BiShengIRCompile.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;

/// This is constructed based on triton/third_party/nvidia/backend/compiler.py

#define ADD_CANONICALIZER_PASS                                                 \
  CanonicalizerOptions options;                                                \
  options.enableExtendedPattern = true;                                        \
  std::vector<std::string> disabledPatterns{};                                 \
  options.disabledPatterns = disabledPatterns;                                 \
  pm.addPass(createCanonicalizerPass(options))

#define ADD_CANONICALIZER_PASS_WITHOUT_OPTION_DEFS                             \
  pm.nest<func::FuncOp>().addPass(createCanonicalizerPass(options))

namespace {
#if BISHENGIR_ENABLE_TRITON_COMPILE

void optimizeThroughLayoutAssignment(
    OpPassManager &pm,
    const bishengir::triton::LowerTritonPipelineOptions &tritonOptions) {
  pm.addPass(bishengir::triton::createOptimizeSIMTCollectivesPass());
  pm.addPass(triton::gpu::createTritonGPUCoalesce());
  pm.addPass(bishengir::triton::createConvertDotInputToLinearLayoutPass());
  pm.addPass(triton::gpu::createTritonGPURemoveLayoutConversions());
  pm.addPass(mlir::triton::gpu::createTritonGPUOptimizeThreadLocality());
  pm.addPass(triton::gpu::createTritonGPURemoveLayoutConversions());
  pm.addPass(mlir::triton::createTritonLoopAwareCSE());
  pm.addPass(mlir::triton::gpu::createTritonGPUFuseNestedLoops());
  ADD_CANONICALIZER_PASS;
  pm.addPass(mlir::triton::createTritonLoopInvariantCodeMotion());
  ADD_CANONICALIZER_PASS_WITHOUT_OPTION_DEFS;
  pm.addPass(mlir::triton::gpu::createTritonGPUCombineTensorSelectAndIf());
  pm.addPass(mlir::triton::gpu::createTritonGPUScheduleLoops());
  ADD_CANONICALIZER_PASS_WITHOUT_OPTION_DEFS;
  pm.addPass(mlir::triton::createTritonLoopAwareCSE());
  pm.addPass(triton::gpu::createTritonGPURemoveLayoutConversions());
  pm.addPass(mlir::triton::gpu::createTritonGPUReduceDataDuplication());
  if (!tritonOptions.disableReorderInstruction) {
#if BSPUB_DAVINCI_BISHENGIR
    pm.addPass(mlir::triton::gpu::createTritonGPUReorderInstructionsPass());
#else
    pm.addPass(mlir::triton::gpu::createTritonGPUReorderInstructionsPass());
#endif
  }
  if (!tritonOptions.disableDecomposeReduction)
    pm.addPass(bishengir::triton::createDecomposeReductionPass());
  pm.addPass(bishengir::triton::createOptimizeLayoutsPass());
}

#endif

} // namespace

namespace bishengir {
namespace triton {

#if BISHENGIR_ENABLE_TRITON_COMPILE
void buildLowerTritonPipeline(OpPassManager &pm,
                              const LowerTritonPipelineOptions &options) {
  buildLowerTritonPipeline(pm, options, {});
}

void buildTritonLayoutPipeline(OpPassManager &pm,
                               const LowerTritonPipelineOptions &options,
                               llvm::StringRef gridRemainderHelper) {
  pm.addNestedPass<mlir::triton::FuncOp>(
      bishengir::triton::createCatchUnsupportedKernelsPass());
  if (!options.enableSIMTDeviceDebug)
    pm.addPass(mlir::triton::ascend::createEraseTritonDebugOps());

  bishengir::SetBishengirSimtOptAttrOptions optionsSimtOpt;
  optionsSimtOpt.simtOptimizationMode =
      static_cast<int32_t>(options.simtOptimizationMode);

  pm.addPass(bishengir::triton::createConvertZeroDimTensorsPass());

  if (!options.disableSliceOptimizations) {
    pm.addPass(bishengir::triton::createRewriteSliceOpToMemoryOpsPass());
  }
  pm.addNestedPass<mlir::triton::FuncOp>(createConvertNonPowerTwoTensorsPass());
  pm.addPass(
      bishengir::triton::createSetBishengirSimtOptAttrPass(optionsSimtOpt));
  bishengir::SetAllowGlobalScratchAttrOptions optionsGlobalScratch;
  optionsGlobalScratch.enableGlobalScratchAllocation =
      options.enableGlobalScratchAllocation;
  pm.addPass(bishengir::triton::createSetAllowGlobalScratchAttrPass(
      optionsGlobalScratch));
  AdaptTritonIRKernelOptions adaptOpt;
  adaptOpt.superBlockBarrier = options.superBlockBarrier;
  pm.addNestedPass<mlir::triton::FuncOp>(
      bishengir::triton::createAdaptTritonIRKernelPass(adaptOpt));
  if (options.enableSIMTAutoBlockify)
    pm.addNestedPass<mlir::triton::FuncOp>(
        bishengir::triton::createSIMTAutoBlockifyPass(options.superBlockFactor,
                                                      gridRemainderHelper));
  pm.addNestedPass<mlir::triton::FuncOp>(
      bishengir::triton::createOptimizeSIMTExpressionsPass());
  pm.addPass(bishengir::triton::createOptimizeLoadsPass(
      /*foldTileBounds=*/!gridRemainderHelper.empty()));
  pm.addPass(bishengir::triton::createLoopRestructureArangeOptimizationPass());
  if (options.enableCGroupingDotTileLowering)
    pm.addNestedPass<mlir::triton::FuncOp>(
        bishengir::triton::createGroupDotChainsForOverlapPass());
  // Thread the launch-time SHM size into TileDotLoads so its cost-model
  // gate (StageNonLoadOperandPattern) can reject staging plans that would
  // overflow the kernel's SHM budget.  Same value `ConvertTritonToTriton-
  // GPU` receives via `shared` below.
  bishengir::TileDotLoadsOptions tileDotLoadsOpts;
  tileDotLoadsOpts.smemBudgetBytes = options.sharedDynamicSize;
  tileDotLoadsOpts.KTileSize = options.KTileSize;
  tileDotLoadsOpts.superBlockFactor =
      static_cast<int>(options.superBlockFactor);
  tileDotLoadsOpts.enableGlobalScratchAllocation =
      options.enableGlobalScratchAllocation;
  pm.addNestedPass<mlir::triton::FuncOp>(
      bishengir::triton::createTileDotLoadsPass(tileDotLoadsOpts));
  pm.addPass(bishengir::triton::createEnableAscendDPXMMAPass());
  // Hoist loop-invariant tt.trans out of K-tile loops, then fuse any
  // adjacent K-tile loops with identical bounds whose chains are
  // independent.
  bishengir::HoistAndFuseDotChainsOptions hoistFuseOpts;
  hoistFuseOpts.smemBudgetBytes = options.sharedDynamicSize;
  pm.addNestedPass<mlir::triton::FuncOp>(
      bishengir::triton::createHoistAndFuseDotChainsPass(hoistFuseOpts));
  if (options.enableOptimizeMath) {
    pm.addNestedPass<mlir::triton::FuncOp>(
        bishengir::triton::createOptimizeMathPass());
  }
  pm.addPass(bishengir::triton::createEnableAscendDPXMMAPass());
  pm.addNestedPass<mlir::triton::FuncOp>(
      bishengir::triton::createLegalizeF16ForTritonPass());
  pm.addPass(createCSEPass());
  pm.addPass(createSCCPPass());
  {
    ADD_CANONICALIZER_PASS;
  }
  pm.addPass(bishengir::triton::createFixFusedCatPass());
  pm.addPass(mlir::triton::createTritonRewriteTensorPointer());
  pm.addPass(mlir::triton::createTritonRewriteTensorDescriptorToPointer());
  pm.addPass(bishengir::triton::createRewriteSliceOpToTritonPass());
  if (options.numWarps > 1) {
    pm.addPass(bishengir::triton::createExpandGatherOpSourcesPass());
  }
  pm.addPass(bishengir::triton::createRemoveAnnotationMarkPass());
  pm.addPass(bishengir::triton::createLowerRemainingTensorDialectPass());
  if (options.enableOptimizeAtomicReduction)
    pm.addNestedPass<mlir::triton::FuncOp>(
        bishengir::triton::createOptimizeAtomicReductionPass());
  // Convert TTIR to TTGIR
  // TODO: Adapt target for NPU
  mlir::triton::ConvertTritonToTritonGPUOptions convertTritonToTritonGPUOpt;
  convertTritonToTritonGPUOpt.target = "cuda:80";
  convertTritonToTritonGPUOpt.numWarps = options.numWarps;
  convertTritonToTritonGPUOpt.threadsPerWarp = options.threadsPerWarp;
#if BSPUB_DAVINCI_BISHENGIR
  // max size of shared memory available for simt vf.
  convertTritonToTritonGPUOpt.shared = options.sharedDynamicSize;
  convertTritonToTritonGPUOpt.superBlockFactor = options.superBlockFactor;
#endif
  pm.addPass(mlir::triton::createConvertTritonToTritonGPU(
      convertTritonToTritonGPUOpt));
  // Optimize TTGIR — runs ConvertDotInputToLinearLayout (CDITL) which assigns
  // FMA-friendly LinearEncoding to each dot's operands.  We deliberately
  // schedule LowerDotBuffersAndSharedMem AFTER this pipeline so the SHM-staging
  // local_load can produce the dot's chosen LinearEncoding directly (no
  // extra `ttg.convert_layout` from blocked → linear), and the SHM swizzle
  // can be picked knowing the load-side target layout.
  optimizeThroughLayoutAssignment(pm, options);
}

void buildLowerTritonPipeline(OpPassManager &pm,
                              const LowerTritonPipelineOptions &options,
                              llvm::StringRef gridRemainderHelper) {
  buildTritonLayoutPipeline(pm, options, gridRemainderHelper);
  pm.addPass(mlir::triton::createTritonLoopAwareCSE());
  pm.addPass(createSymbolDCEPass());
  pm.addPass(createSCCPPass());
  pm.addPass(createCSEPass());
  CanonicalizerOptions canonicalizerOptions;
  canonicalizerOptions.enableExtendedPattern = true;
  pm.nest<func::FuncOp>().addPass(
      createCanonicalizerPass(canonicalizerOptions));
  // Affinity VFs lower explicit UB accesses directly as pointers.
  if (!options.requireZeroSharedMemory)
    pm.addPass(bishengir::triton::createLowerDotBuffersAndSharedMemPass());
  if (options.enableSIMTFastDiv && options.useDPX)
    pm.addNestedPass<mlir::triton::FuncOp>(
        bishengir::triton::createSIMTFastDivPass());
  pm.addPass(createConvertSCFToCFPass());
  if (options.enableSIMTDeviceDebug)
    pm.addPass(mlir::triton::ascend::createConvertDebugOpToAscendDPX());
  pm.addPass(mlir::triton::ascend::createAllocateAscendSharedMemory());
  if (options.enableGlobalScratchAllocation) {
    pm.addPass(mlir::triton::gpu::createTritonGPUGlobalScratchAllocationPass());
  }
  if (options.enableSIMTFastDiv && options.useDPX)
    pm.addNestedPass<mlir::triton::FuncOp>(
        bishengir::triton::createPopulateSharedMemoryOffsetToDPXPass());
  pm.addPass(createConvertIndexToLLVMPass());
  pm.addPass(mlir::triton::proton::createConvertProtonToProtonGPUPass(
      options.protonGPUCompileConfig.metricType,
      options.protonGPUCompileConfig.samplingStrategy,
      options.protonGPUCompileConfig.samplingOptions,
      options.protonGPUCompileConfig.granularity,
      options.protonGPUCompileConfig.bufferStrategy,
      options.protonGPUCompileConfig.bufferType,
      options.protonGPUCompileConfig.bufferSize,
      options.protonGPUCompileConfig.maxSharedMemSize,
      options.protonGPUCompileConfig.profileScratchSize,
      options.protonGPUCompileConfig.profileScratchAlignment,
      options.protonGPUCompileConfig.clockExtension));
  pm.addPass(createCSEPass());
  pm.addPass(mlir::triton::proton::gpu::createAllocateProtonSharedMemoryPass());
  if (options.requireZeroSharedMemory)
    pm.addPass(bishengir::triton::createVerifyNoImplicitSharedMemoryPass());
  mlir::triton::ConvertTritonAscendGPUToLLVMOptions convertOptions;
  convertOptions.enableCGroupingDotTileLowering =
      options.enableCGroupingDotTileLowering;
  pm.addPass(
      mlir::triton::createConvertTritonAscendGPUToLLVMPass(convertOptions));
  if (options.enableSinkDPXLoad) {
    pm.addPass(createCSEPass());
    pm.addPass(mlir::triton::ascend::createSinkDPXLoad());
  }
  pm.addPass(bishengir::triton::createFlattenMemDescArgsPass());
  pm.addPass(createCSEPass());
  pm.addPass(bishengir::triton::proton::gpu::
                 createAllocateProtonAscendGlobalScratchBufferPass());
  pm.addPass(
      bishengir::triton::proton::gpu::createConvertProtonAscendGPUToLLVMPass());
  std::unique_ptr<OperationPass<ModuleOp>> convertTritonGPUToLLVMPass =
      mlir::triton::createConvertTritonGPUToLLVMPass(70, 73);
  pm.addPass(std::unique_ptr<mlir::Pass>(
      dyn_cast<mlir::Pass>(convertTritonGPUToLLVMPass.release())));
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createGetTritonMetadataPass({options.tritonMetadataOutput}));
  pm.addPass(createArithToLLVMConversionPass());
}
#endif

//===----------------------------------------------------------------------===//
// Pipeline registration.
//===----------------------------------------------------------------------===//

void registerLowerTritonPipeline() {
#if BISHENGIR_ENABLE_TRITON_COMPILE
  PassPipelineRegistration<LowerTritonPipelineOptions>(
      "lower-triton-pipeline", "Lower Triton to LLVM",
      [](OpPassManager &pm, const LowerTritonPipelineOptions &options) {
        buildLowerTritonPipeline(pm, options);
      });
#endif
}

} // namespace triton
} // namespace bishengir
