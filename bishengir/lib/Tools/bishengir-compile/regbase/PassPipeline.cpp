//===- PassPipeline.cpp - BiShengIR pass pipeline -------------------------===//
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

#include "bishengir/Tools/bishengir-compile/regbase/PassPipeline.h"
#include "SinkTranspose.h"
#include "bishengir/Tools/bishengir-compile/regbase/PassPipelineV2.h"

#include "bishengir/Config/bishengir-config.h"

#if BISHENGIR_ENABLE_TRITON_COMPILE
#include "SamplerSelection.h"
#endif

#include "bishengir/Conversion/FixCallUnknownLoc/FixCallUnknownLoc.h"
#include "bishengir/Conversion/HIVMAVEToAVEIntrin/HIVMAVEToAVEIntrin.h"
#include "bishengir/Conversion/HIVMAVEToStandard/HIVMAVEToStandard.h"
#include "bishengir/Conversion/HIVMToStandard/HIVMToStandard.h"
#include "bishengir/Conversion/Passes.h"
#include "bishengir/Conversion/ProtonToHIVM/ProtonToHIVM.h"
#include "bishengir/Dialect/Annotation/Transforms/Passes.h"
#include "bishengir/Dialect/AscendDPX/Transforms/Passes.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HACC/Pipelines/Passes.h"
#include "bishengir/Dialect/HACC/Targets/NPUTargetSpecUtils.h"
#include "bishengir/Dialect/HACC/Transforms/Passes.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/Pipelines/Passes.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Pipelines/ConvertToHIVMPipeline.h"
#include "bishengir/Dialect/HIVM/Pipelines/regbase/Passes.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVMAVE/Pipelines/Passes.h"
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h"
#include "bishengir/Dialect/Scope/Transforms/Passes.h"
#include "bishengir/Dialect/Tensor/Transforms/Passes.h"
#include "bishengir/Dialect/Triton/Pipelines/Passes.h"
#include "bishengir/Dialect/Triton/Transforms/Passes.h"
#include "bishengir/ExecutionEngine/Passes.h"
#include "bishengir/Tools/bishengir-compile/BiShengIRCompile.h"
// #include "bishengir/Transforms/InjectIRInstrumentation.h"
#include "bishengir/Transforms/LowerPreciseMath.h"
#include "bishengir/Transforms/Passes.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToEmitC/ArithToEmitCPass.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>
#include <set>

#if BISHENGIR_ENABLE_TORCH_CONVERSIONS
#include "bishengir/Dialect/Torch/Pipelines/Passes.h"
#endif

#include "mlir/CAPI/Utils.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToEmitC/ArithToEmitCPass.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;
using namespace mlir::triton;

namespace bishengir {

#if BISHENGIR_ENABLE_TRITON_COMPILE
/// Defined in BiShengIRCompileConfig.cpp.
const mlir::triton::proton::ConvertProtonToProtonGPUOptions &
getProtonGPUCompileConfig();
#endif

namespace regbase {

// Helper function to set up HFusionPipelineOptions
void setupHFusionPipelineOptions(
    hfusion::HFusionPipelineOptions &hfusionPipelineOptions,
    const BiShengIRCompileMainConfig &config) {
  auto &options = hfusionPipelineOptions;
#define GEN_HFUSION_OPTION_SETUP
#include "bishengir/Tools/bishengir-compile/ConfigUtils.cpp.inc"
  hfusionPipelineOptions.useAscendStyleRA = config.getUseAscendStyleRA();
  // The new TreeReduce lowering can overflow the stack with CANN < 9.2.0.
  // Fall back to TreeReduceV2 before configuring VFFusion and vectorization,
  // including the delayed vectorization pipeline. Preserve the RA/AR mode.
  // Keep the requested settings when the toolkit version is unavailable.
  //
  // The bisheng of those toolkits also has no dynamic machine scheduler, so it
  // cannot interleave the 16 unrolled AR leaf loads and spills all of them:
  // 34 vector slots (8960 B) against the 8 KB VF stack hivmc asks for. Re-roll
  // the leaf set there too. The re-roll preserves the accumulation order, but
  // it costs an extra scratch round-trip, so leave the unrolled form in place
  // on toolkits whose backend schedules the loads itself.
  if (auto version = detectCannVersion();
      version && *version < std::make_tuple(9u, 2u, 0u)) {
    hfusionPipelineOptions.enableTreeReduce = false;
    hfusionPipelineOptions.enableTreeReduceV2 = true;
    hfusionPipelineOptions.rerollARLeaves = true;
  }

  hfusionPipelineOptions.insertFFTS =
      !hfusionPipelineOptions.disableFFTS &&
      hacc::utils::isFFTSSupportedArch(config.getTarget());
  hfusionPipelineOptions.target =
      hacc::stringifyTargetDeviceEnum(config.getTarget()).str();
}

void setupHIVMPipelineOptions(hivm::HIVMPipelineOptions &hivmPipelineOptions,
                              const BiShengIRCompileMainConfig &config) {
  auto &options = hivmPipelineOptions;
#define GEN_HIVM_OPTION_SETUP
#include "bishengir/Tools/bishengir-compile/ConfigUtils.cpp.inc"
  hivmPipelineOptions.target = config.getTarget();
  options.forceLegacyCVPipeline = config.getForceLegacyCVPipeline();

  // UB-aware fusion splits groups to avoid overflow; disable later VF merging
  // so the split is preserved through the HIVM pipeline.
  if (config.isUBAwareVfFusion() && hivmPipelineOptions.enableVfMergeLevel > 0)
    hivmPipelineOptions.enableVfMergeLevel = 0;

  // Arch-dependent default for workspace/CV pipeline depth: RegBase uses 2
  // unless the user explicitly passed --set-workspace-multibuffer.
  // createFromCLOptions applies the same policy to the compile config; keep
  // this mirror so pipeline setup stays correct if config is constructed
  // without going through that helper.
  {
    auto &registeredOptions = llvm::cl::getRegisteredOptions();
    auto wsMbOpt = registeredOptions.find("set-workspace-multibuffer");
    bool hasExplicit = wsMbOpt != registeredOptions.end() &&
                       wsMbOpt->second->getNumOccurrences() != 0;
    if (!hasExplicit && hacc::utils::isRegBasedArch(config.getTarget()))
      options.setWorkspaceMultibuffer = 2;
  }

  // Backward compatibility: --enable-preload=true overrides
  // --enablecv-pipeline-mode to skew
  if (options.enablePreload) {
    if (options.setCVPipelineMode != CVPipelineMode::Skew) {
      llvm::WithColor::warning(llvm::errs())
          << "warning: --enable-preload=true overrides "
             "--enablecv-pipeline-mode; forcing 'Skew'.\n";
      options.setCVPipelineMode = CVPipelineMode::Skew;
    }
  }

  // When cv-pipelining is off, disable workspace multibuffer entirely
  // so downstream passes do not allocate extra buffer slots for CV software
  // pipelining that will not be applied.
  if (options.setCVPipelineMode == CVPipelineMode::Off &&
      options.setWorkspaceMultibuffer != 0) {
    llvm::WithColor::warning(llvm::errs())
        << "warning: --enablecv-pipeline-mode=Off disables "
           "workspace multibuffer; forcing "
           "--set-workspace-multibuffer=0.\n";
    options.setWorkspaceMultibuffer = 0;
  }
}

void buildAffinitySplitPipeline(OpPassManager &pm,
                                const BiShengIRCompileMainConfig &config) {
  // Prepare and normalize the input IR for subsequent affinity passes.
  pm.addPass(
      hacc::createAppendDeviceSpecPass(hacc::AppendTargetDeviceSpecOptions{
          config.getTarget(), config.getCustomAICNumber(),
          config.getCustomAIVNumber(), config.getHIVMCVersion()}));
  pm.addPass(hfusion::createAdaptTritonKernelPass());
  pm.addPass(hivm::createTritonGlobalKernelArgsToHIVMOpPass());
  pm.addPass(createCanonicalizeModulePass());

  if (config.getEnableTlaCvPipelining()) {
    // TODO: Use MarkMultiBuffer after better support for staged preload with
    // memref alloc.
    pm.addPass(hivm::createMarkPreloadBuffersPass());
  }

  // Outline marked VFs before SplitMix so it can classify the calls as
  // VECTOR. The surrounding task scopes retain their preload boundaries.
  OutlineScopeOptions outlineScopeOptions;
  outlineScopeOptions.outlineMarkedScopesOnly = true;
  pm.addPass(scope::createOutlineScopePass(outlineScopeOptions));

  pm.addPass(hivm::createInferSimtVFMemEffectPass());
  pm.addPass(hivm::createInferSimtVFMemScopeHintPass());
  pm.addPass(hivm::createSplitSimtModulePass());
}

void buildAffinityPipeline(OpPassManager &pm,
                           const BiShengIRCompileMainConfig &config) {
  // Resolve scalar ownership before inlining erases the MIX task scopes.
  // Kernel splitting uses these annotations with or without automatic sync.
  MarkRealCoreTypeOptions markOptions;
  markOptions.bypassShapeRegistry = true;
  pm.addPass(hivm::createMarkRealCoreTypePass(markOptions));

  // Inline ordinary scopes while retaining the original CV task boundaries.
  pm.addPass(scope::createInlineScopePass());

  // The input AVE specifies predicates, layouts and instruction modes.
  // Materialize those choices before memory planning without running the
  // shared AVE optimization pipeline or its layout solver.
  pm.nest<func::FuncOp>().addPass(hivmave::createProcessMembarPass());
  pm.nest<func::FuncOp>().addPass(hivmave::createAVENormalizeOpsPass());
  pm.nest<func::FuncOp>().addPass(hivmave::createRemoveVectorLayoutAttrPass());

  // Decompose explicit HIVM operations into their intrinsic form.
  pm.nest<func::FuncOp>().addPass(hivm::createHIVMDecomposeOpPass());

  // Frontend ttadapter codegen does not yet mark kernel memref arguments as GM.
  // TODO: Remove scope inference once the frontend guarantees explicit address
  // spaces for all memref values.
  pm.addPass(hivm::createInferHIVMMemScopePass());

  // Plan the physical L1/L0 allocations after scope inlining and GM inference.
  pm.nest<func::FuncOp>().addPass(hivm::createMaterializeL12L0LayoutPass());

  pm.nest<func::FuncOp>().addPass(hivm::createMarkTightlyCoupledBufferPass());

  PlanMemoryOptions planMemoryOptions;
  planMemoryOptions.enableMemoryDisplay =
      config.getEnablePrintMemoryAllocatedSize() ||
      config.getEnableMemoryDisplay();
  // An explicit block protocol cannot synchronize newly introduced TCB aliases.
  planMemoryOptions.disableTightlyCoupledBufferReuse =
      config.getDisableTightlyCoupledBufferReuse() ||
      config.getDisableAutoInjectBlockSync();
  planMemoryOptions.disableVFReachableCheck =
      config.getDisableVFReachableCheck();
  planMemoryOptions.planMemoryStrategy = config.getPlanMemoryStrategy();
  // TLA mode requires a deterministic local plan: disable the plan-memory
  // retry loop (fallback stages and shuffle-seed retries).
  planMemoryOptions.enableTLAmode = config.getEnableTlaMode();
  planMemoryOptions.planMemoryUBCopyBankMode =
      config.getPlanMemoryUBCopyBankMode();
  planMemoryOptions.simtVFDynamicSize = config.getSimtVFDynamicSize();
  pm.addPass(hivm::createPlanMemoryPass(planMemoryOptions));

  if (!config.getDisableAutoInjectBlockSync()) {
    CrossCoreGSSOptions crossCoreOptions;
    crossCoreOptions.solverVersion = config.getHIVMSyncSolverVersion();
    pm.nest<func::FuncOp>().addPass(
        hivm::createCrossCoreGSSPass(crossCoreOptions));
  }
  pm.addPass(hivm::createV2SplitKernelPass());

  if (config.getEnableTlaCvPipelining()) {
    CreatePreloadOptions preloadOptions;
    preloadOptions.bypassShapeRegistry = true;
    pm.addPass(hivm::createCreatePreloadPass(preloadOptions));
  }

  // Fold addresses and views while preserving input instruction choices.
  pm.nest<func::FuncOp>().addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());

  // Affinity auto-sync is enabled by default and always uses GraphSyncSolver.
  // Algorithm selection and barrier-all options do not select InjectSync.
  if (!config.getDisableHIVMAutoInjectSync()) {
    GraphSyncSolverOptions syncOptions;
    syncOptions.enableUnitFlag = config.getEnableHIVMUnitFlagSync();
    syncOptions.solverVersion = config.getHIVMSyncSolverVersion();
    pm.nest<func::FuncOp>().addPass(
        hivm::createGraphSyncSolverPass(syncOptions));
  }

  // Lower rotating addresses and counters even with explicit synchronization.
  pm.nest<func::FuncOp>().addPass(hivm::createEnableMultiBufferPass());
  pm.nest<func::FuncOp>().addPass(hivm::createLowerMultiBufferCounterPass());
  pm.addPass(createCanonicalizerPass());
  pm.nest<func::FuncOp>().addPass(createCSEPass());

  // Lower the prepared AVE directly, without the shared AVE optimizations.
  buildLowerToLLVMPipeline(pm, config);
}

void setupHIVMAVEPipelineOptions(
    hivmave::HIVMAVEPipelineOptions &hivmAVEPipelineOptions,
    const BiShengIRCompileMainConfig &config) {
  hivmAVEPipelineOptions.enableTritonKernelCompile =
      config.getEnableTritonKernelCompile();
  hivmAVEPipelineOptions.enableMixedCV = config.shouldEnableMixedCV();
  hivmAVEPipelineOptions.enableLayoutOptimization =
      config.shouldEnableLayoutOptimization();
  hivmAVEPipelineOptions.simtVFDynamicSize = config.getSimtVFDynamicSize();
  hivmAVEPipelineOptions.enableAutoBlockifyLoop =
      config.getEnableAutoBlockifyLoop();
  hivmAVEPipelineOptions.enableAutoMultiBuffer =
      config.getEnableAutoMultiBuffer();
  hivmAVEPipelineOptions.limitAutoMultiBufferOnlyForLocalBuffer =
      config.getLimitAutoMultiBufferOnlyForLocalBuffer();
  hivmAVEPipelineOptions.limitAutoMultiBufferOfLocalBuffer =
      config.getLimitAutoMultiBufferOfLocalBuffer();
  hivmAVEPipelineOptions.limitMixAutoMultiBufferBuffer =
      config.getLimitAutoMultiBufferBuffer();
  hivmAVEPipelineOptions.enableAutoBindSubBlock =
      config.getEnableAutoBindSubBlock();
  hivmAVEPipelineOptions.enableAutoStorageAlign =
      config.getEnableHIVMAutoStorageAlign();
  hivmAVEPipelineOptions.enableGlobalWorkspaceReuse =
      config.getEnableHIVMGlobalWorkspaceReuse();
  hivmAVEPipelineOptions.enableHIVMInjectBarrierAllSync =
      config.getEnableHIVMInjectBarrierAllSync();
  {
    unsigned wsMb = config.getSetWorkspaceMultibuffer();
    auto &registeredOptions = llvm::cl::getRegisteredOptions();
    auto wsMbOpt = registeredOptions.find("set-workspace-multibuffer");
    bool hasExplicit = wsMbOpt != registeredOptions.end() &&
                       wsMbOpt->second->getNumOccurrences() != 0;
    if (!hasExplicit && hacc::utils::isRegBasedArch(config.getTarget()))
      wsMb = 2;
    hivmAVEPipelineOptions.workspaceMultiBufferNum = wsMb;
  }
  hivmAVEPipelineOptions.enableAutoCVBalance =
      config.getEnableHIVMAutoCVBalance();
  hivmAVEPipelineOptions.enableInjectBlockAllSync =
      config.getEnableHIVMInjectBlockAllSync();
  hivmAVEPipelineOptions.disableAutoInjectBlockSync =
      config.getDisableAutoInjectBlockSync();
  hivmAVEPipelineOptions.enableHIVMGraphSyncSolver =
      config.getEnableHIVMGraphSyncSolver();
  hivmAVEPipelineOptions.enableUnitFlagSync =
      config.getEnableHIVMUnitFlagSync();
  hivmAVEPipelineOptions.enableCodeMotion = config.getEnableCodeMotion();
  hivmAVEPipelineOptions.target =
      hacc::stringifyTargetDeviceEnum(config.getTarget()).str();
  hivmAVEPipelineOptions.enableVfMergeLevel = config.getEnableVfMergeLevel();
  hivmAVEPipelineOptions.useDPX = config.getUseDPX();
  hivmAVEPipelineOptions.enableND2NZOnVector =
      config.getEnableHivmNd2nzOnVector();
  hivmAVEPipelineOptions.enableFusedMultiplyAdd =
      config.getEnableFusedMultiplyAdd();
  hivmAVEPipelineOptions.enableI1BlockPromotion =
      config.getEnableI1BlockPromotion();
  hivmAVEPipelineOptions.enableAveLoopOptimize =
      config.getEnableAveLoopOptimize();
  hivmAVEPipelineOptions.foldScalarSub = config.getFoldScalarSub();
  hivmAVEPipelineOptions.enablePrintMemoryAllocatedSize =
      config.getEnablePrintMemoryAllocatedSize();
  hivmAVEPipelineOptions.maxReductionSplitNum = config.getMaxReductionSplit();
}

void buildBiShengHIRAVEToLLVMPipeline(
    OpPassManager &pm, const BiShengIRCompileMainConfig &config) {
  if (config.getCompileHost()) {
    hacc::buildLowerHACCToLLVMPipeline(pm, config.getHostOutputFile());
    return;
  }

  if (config.getEnableHIVMCompile()) {
    hivmave::HIVMAVEPipelineOptions hivmAVEPipelineOptions;
    setupHIVMAVEPipelineOptions(hivmAVEPipelineOptions, config);
    hivmave::buildLowerAVEPipelines(pm, hivmAVEPipelineOptions);
  }

  if (config.getLowerToLLVM()) {
    buildLowerToLLVMPipeline(pm, config);
  }
}

/// Build the pipeline to lower BiShengHIR to LLVM Dialect IR
void buildLowerToLLVMPipeline(OpPassManager &pm,
                              const BiShengIRCompileMainConfig &config) {

  const bool ascendDebugPrint =
      StringRef(getenv("ASCEND_DEBUG_PRINT")) == "ALL";
  if (ascendDebugPrint) {
    // TODO(regbase)
    // DebugMemoryOptions debugMemoryOptions;
    // pm.addPass(createDebugMemoryPass(debugMemoryOptions));
  }

  pm.addPass(annotation::createAnnotationLoweringPass());
  pm.addPass(hivm::createAllocToAllocaPass());

  // TODO: How does host/device separation compilation flow for triton
  //       compilation look like?
  // if (config.shouldCompileTriton())
  //   pm.nest<func::FuncOp>().addPass(hivm::createInsertInferVFModeFuncPass());

  pm.nest<func::FuncOp>().addPass(
      hivm::createInsertInitAndFinishForDebugPass());
  ConvertHIVMToStandardOptions hivmToStdOptions;
  hivmToStdOptions.isOpsAligned = config.getEnableHIVMAutoStorageAlign();
  hivmToStdOptions.markLibCallNoInline = config.getEnableLibCallNoInline();
  // mssanitizer/msprof need lib calls inlined; this also overrides the
  // NoInline policy that custom ops carry.
  if (config.getEnableSanitizer() || config.getEnableDebugInfo())
    hivmToStdOptions.forceLibCallInline = true;
  pm.addPass(hivm::createMarkDisableLoadPass());
  // Must run after sync insertion and before legalization: it inserts
  // `hivm.nop_pipe` after MTE2 waits so that a following pre-allocation MTE2
  // DMA is not blocked.
  pm.nest<func::FuncOp>().addPass(
      hivm::createMarkPreAllocationPass(config.getEnablePreAllocation()));
  // Affinity inputs provide lock storage, views and control flow explicitly.
  if (!config.getEnableTlaMode())
    mlir::hivm::regbase::addSyncBlockLockFinalizePasses(pm);
  pm.addPass(hivm::createFinalizeProtonScopesPass());
  pm.addPass(hivm::createVerifyCapabilityPass());
  pm.addPass(createConvertHIVMToStandardPass(hivmToStdOptions));
  pm.addPass(createConvertHIVMAVEToStandardPass());
  // DIScopeForLLVMFuncOpPass attaches a DISubprogram to every function, so
  // calls must carry a location even when the input IR has none at all. Keep
  // this condition in sync with the pass's enabling condition in
  // hivmc/A5/PassPipelineA5.cpp and hivmc/A3/PassPipelineA3.cpp; sanitizer
  // belongs here because it also turns that pass on.
  FixCallUnknownLocOptions fixCallLocOptions;
  fixCallLocOptions.assumeDebugInfo = config.getEnableSanitizer() ||
                                      config.getEnableDebugInfo() ||
                                      config.getEnableDebugVariables();
  pm.addPass(createFixCallUnknownLocPass(fixCallLocOptions));
  pm.addPass(memref::createExpandStridedMetadataPass());
  pm.addPass(createConvertHIVMAVEToAVEIntrinPass());
  // Store hoisting chooses a cross-iteration schedule and loop-carried state.
  if (!config.getEnableTlaMode())
    pm.addPass(hivmave::createHoistVstasPass());
  if (config.getPureSimt() && config.getUseDPX()) {
    auto tritonGridDim = config.getSimtTritonGrid();
    bishengir::AdaptGPUKernelOptions options;
    // Ordinary mixed VFs retain their own coordinate decomposition. TLA
    // preserves logical program-ID queries and decodes them in the wrapper.
    options.passRawProgramId =
        config.getEnableSimdSimtMixCompile() && !config.getEnableTlaMode();
    if (!tritonGridDim.empty()) {
      options.gridDimX = static_cast<int>(tritonGridDim[0]);
      options.useGridFlag = true;
    }
    if (tritonGridDim.size() > 1)
      options.gridDimY = static_cast<int>(tritonGridDim[1]);

    if (tritonGridDim.size() > 2)
      options.gridDimZ = static_cast<int>(tritonGridDim[2]);
    pm.addPass(bishengir::triton::createAdaptGPUKernelPass(options));
    pm.addPass(mlir::ascend_dpx::createHoistCallScalarToCallerPass());
    if (config.getEnableSIMTFastDiv())
      pm.addPass(mlir::ascend_dpx::createDPXDivOptimizationPass());
    if (config.getEnableSIMTDeviceDebug())
      pm.addPass(
          bishengir::triton::createSIMTInsertInitAndFinishForDebugPass());
  }
  pm.addPass(createConvertAscendDPXToHIVMRegbaseIntrinPass());
  pm.addPass(bishengir::triton::createDecomposeFRemPass());
  pm.addPass(createConvertSCFToCFPass());
  pm.addPass(createLowerAffinePass());
  pm.addPass(arith::createArithExpandOpsPass());
}

static void buildDelayedHFusionRegBaseVectorizePipeline(
    mlir::OpPassManager &pm, const BiShengIRCompileMainConfig &config,
    bool shouldInferFuncCoreType = true) {
  if (config.getDisableHfusionVectorize()) {
    return;
  }

  HIVMAggregatedDecomposeOpOptions decomposeOption;
  decomposeOption.decomposePhase = bishengir::DecomposePhase::NO_CONSTRAINT;
  pm.nest<func::FuncOp>().addPass(
      mlir::hivm::createHIVMAggregatedDecomposeOpPass(decomposeOption));
  hfusion::HFusionPipelineOptions hfusionPipelineOptions;
  setupHFusionPipelineOptions(hfusionPipelineOptions, config);
  // Convert the vector side back to HFusion dialects;
  // host/AIC functions and hivm.hir.load ops are preserved.
  pm.addPass(mlir::execution_engine::createConvertHIVMToHFusionPass());
  hfusion::regbase::buildHFusionRegBasePipeline(pm, hfusionPipelineOptions);
  if (shouldInferFuncCoreType) {
    pm.addPass(mlir::hivm::createInferFuncCoreTypePass());
  }

  ConvertHFusionToHIVMOptions hfs2hivmOptions;
  hfs2hivmOptions.mmMapMode = config.getEnableTritonKernelCompile()
                                  ? hfusion::MmMapMode::MacroInstr
                                  : hfusion::MmMapMode::CoreOp;
  pm.addPass(createHFusionToHIVMConversionPass(hfs2hivmOptions));
  pm.addPass(createTensorToHIVMConversionPass());
}

void buildFinalHIVMPipelines(mlir::OpPassManager &pm,
                             const BiShengIRCompileMainConfig &config) {
  if (config.getUsePipelineVersion() == 2) {
    buildV2FinalHIVMPipelines(pm, config);
    return;
  }
  if (config.getEnableHIVMCompile()) {
    auto options = std::make_unique<hivm::HIVMPipelineOptions>();
    setupHIVMPipelineOptions(*options, config);
    if (config.getEnableSimdSimtMixCompile()) {
      buildDelayedHFusionRegBaseVectorizePipeline(
          pm, config, /*shouldInferFuncCoreType=*/true);
    }
    hivm::regbase::buildLowerHIVMPipelines(pm, *options);
#if BISHENGIR_ENABLE_TRITON_COMPILE
    if (hacc::utils::isAscend950(config.getTarget()) &&
        config.getEnableTritonKernelCompile() &&
        !config.getProtonMetadataOutput().empty()) {
      pm.addPass(triton::proton::a5::createGetProtonMetadataPass(
          {config.getProtonMetadataOutput()}));
    }
#endif
  }
}

#if BISHENGIR_ENABLE_TRITON_COMPILE
// Helper function to set up LowerTritonPipelineOptions
void setupLowerTritonPipelineOptions(
    triton::LowerTritonPipelineOptions &options,
    const BiShengIRCompileMainConfig &config) {
  options.numWarps = config.getNumWarps();
  options.threadsPerWarp = config.getThreadsPerWarp();
  options.enableSIMTFastDiv = config.getEnableSIMTFastDiv();
  options.enableSIMTDeviceDebug = config.getEnableSIMTDeviceDebug();
  options.useDPX = config.getUseDPX();
  options.disableDecomposeReduction = config.getDisableDecomposeReduction();
  options.disableReorderInstruction = config.getDisableReorderInstruction();
  options.disableSliceOptimizations = config.getDisableSliceOptimizations();
  options.enableSinkDPXLoad = config.getEnableSinkDPXLoad();
  options.KTileSize = config.getKTileSize();
  options.enableGlobalScratchAllocation =
      config.getEnableGlobalScratchAllocation();
  options.enableOptimizeMath = config.getEnableOptimizeMath();
  options.tritonMetadataOutput = config.getTritonMetadataOutput();
  options.enableSIMTAutoBlockify = config.getEnableAutoBlockifyLoop();
  options.superBlockFactor = config.getSuperBlockFactor();
  if (!llvm::isPowerOf2_32(options.superBlockFactor))
    llvm::report_fatal_error(
        "super-block-factor must be a power of 2 and >= 1, got " +
        Twine(options.superBlockFactor));
  options.superBlockBarrier = config.getSuperBlockBarrier();
#if BSPUB_DAVINCI_BISHENGIR
  auto targetSpec = hacc::lookupTargetSpec(config.getTarget());
  if (!targetSpec) {
    llvm::report_fatal_error("failed to get the target specification");
  }
  // Only SIMT-capable regbase targets reach this point; derive the dynamic
  // shared-memory range from the target UB budget and D-cache limits
  // (A5: 120-216 KiB; A6: 256-344 KiB).
  constexpr int64_t kBitsPerByte = 8;
  const int64_t minSharedBytes =
      ((*targetSpec)->UbSize - (*targetSpec)->MaximumDCacheSize) / kBitsPerByte;
  const int64_t maxSharedBytes =
      ((*targetSpec)->UbSize - (*targetSpec)->MinimalDCacheSize) / kBitsPerByte;
  if (config.getSharedMemDynamicSize() < minSharedBytes ||
      config.getSharedMemDynamicSize() > maxSharedBytes)
    llvm::report_fatal_error(
        Twine("shared-mem-dynamic-size should range from ") +
        Twine(minSharedBytes) + " to " + Twine(maxSharedBytes) + " bytes.");
  // max size of shared memory available for simt vf.
  options.sharedDynamicSize = config.getSharedMemDynamicSize();
  // encode our own compile optimization
  options.simtOptimizationMode = config.getSimtOptimizationMode();
  options.enableCGroupingDotTileLowering =
      config.getEnableCGroupingDotTileLowering();
#endif
#if BISHENGIR_ENABLE_TRITON_COMPILE
  options.protonGPUCompileConfig = getProtonGPUCompileConfig();
#endif

  if (config.getEnableTlaMode()) {
    // Affinity programs already specify their program loops and tile sizes.
    options.enableSIMTAutoBlockify = false;
    options.superBlockBarrier = false;
    options.requireZeroSharedMemory = true;
  }
}

void buildRequestLayoutInputPipeline(OpPassManager &pm,
                                     const BiShengIRCompileMainConfig &config) {
  if (!config.getUseDPX())
    llvm::report_fatal_error(
        "The legacy Triton remap lowering has been removed; enable DPX for "
        "SIMT compilation.");

  if (config.getEnableSimdSimtMixCompile()) {
    if (config.getEnableSimtVFSubTiling()) {
      SIMTVFSubTilingOptions subTilingOptions;
      subTilingOptions.maxTileSize = config.getSimtVFSubTilingMaxTileSize();
      // Run while the split SIMT module is still in HIVM so sub-tiling can
      // reuse tensor/memref tiling helpers before TTIR lowering.
      pm.addPass(hivm::createSIMTVFSubTilingPass(subTilingOptions));
    }
    // Materialize SIMT mem scopes only after split so the main module can stay
    // free of address-spaced memrefs before delayed reg-based vectorization.
    pm.addPass(hivm::createMaterializeSimtVFMemScopePass());
    pm.addPass(createHIVMToTritonGPUConversionPass());
  }

  if (!config.getCompileHost()) {
    pm.addPass(
        hacc::createAppendDeviceSpecPass(hacc::AppendTargetDeviceSpecOptions{
            config.getTarget(), config.getCustomAICNumber(),
            config.getCustomAIVNumber(), config.getHIVMCVersion()}));
  }
  pm.addPass(createCanonicalizeModulePass());
}

void buildBiShengTTIRPipeline(OpPassManager &pm,
                              const BiShengIRCompileMainConfig &config) {
  triton::LowerTritonPipelineOptions options;
  setupLowerTritonPipelineOptions(options, config);
  if (hacc::utils::isAscend950(config.getTarget()) && config.getPureSimt() &&
      !config.getEnableSimdSimtMixCompile() && options.numWarps == 2 &&
      options.threadsPerWarp == 32 && options.superBlockFactor == 8 &&
      options.enableSIMTAutoBlockify && !options.superBlockBarrier) {
    pm.addPass(createRequestWarpLayoutPass(config));
  } else {
    buildRequestLayoutInputPipeline(pm, config);
    bishengir::triton::buildLowerTritonPipeline(pm, options);
  }

  // SIMT modules now always continue through the backend lowering tail
  // immediately after TTIR lowering, so keep the full SIMT path in one
  // builder instead of orchestrating it in two separate runPipeline calls.
  BiShengIRCompileMainConfig simtConfig = config;
  simtConfig.setPureSimt(true);

  pm.addPass(createCSEPass());
  pm.addPass(createSCCPPass());
  CanonicalizerOptions canonicalizerOptions;
  pm.addPass(createCanonicalizerPass(canonicalizerOptions));
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass(canonicalizerOptions));
  pm.addPass(createConvertSCFToCFPass());
  pm.addPass(createConvertControlFlowToLLVMPass());
  pm.addPass(createArithToLLVMConversionPass());

  buildLowerToLLVMPipeline(pm, simtConfig);
}
#endif

void buildBiShengHIRFinishPipeline(mlir::OpPassManager &pm,
                                   const BiShengIRCompileMainConfig &config) {
  pm.addPass(hivm::createWriteBackSharedPass());
}

// Build the complete SIMD/SIMT mixed flow in one place. Pure-SIMT compilation
// uses the TTIR flow and intentionally skips these mixed-boundary passes.
static void buildSimdSimtMixPassPipeline(mlir::OpPassManager &pm) {
  pm.addPass(hivm::createLegalizeBoolForSimtVFPass());
  pm.addPass(hivm::createInsertMemSemanticForSimtVFPass());
  pm.addPass(scope::createTransformOpForSIMTPass());
  // The frontend marks SIMT scopes for outlining; ordinary cube/vector
  // scopes remain in the main module.
  OutlineScopeOptions outlineScopeOptions;
  outlineScopeOptions.outlineMarkedScopesOnly = true;
  pm.addPass(scope::createOutlineScopePass(outlineScopeOptions));
  pm.addPass(scope::createPropagateSIMTModePass());
  pm.addPass(hivm::createInsertAllocBasePlaceholderPass());
  pm.addPass(hivm::createInferSimtVFMemEffectPass());
  // Infer per-argument mem scope hints from the mixed call boundary first;
  // actual address space rewrites are deferred until each SIMT module is
  // split out and lowered independently.
  pm.addPass(hivm::createInferSimtVFMemScopeHintPass());
  pm.addPass(hivm::createSplitSimtModulePass());
}

void buildBiShengHIRPipeline(OpPassManager &pm,
                             const BiShengIRCompileMainConfig &config) {
  // Lower explicit precise div/sqrt before HFusion/HIVM legalization.
  pm.nest<func::FuncOp>().addPass(bishengir::createLowerPreciseMathPass());
  if (config.getForceExplicitLoadTranspose() &&
      config.getEnableTritonKernelCompile() &&
      config.getEnableHfusionCompile() &&
      hacc::utils::isAscend950(config.getTarget()))
    addSinkTransposePass(pm);
  if (config.getUsePipelineVersion() == 2) {
    buildV2HIRPipeline(pm, config);
    return;
  }
  if (!config.getCompileHost()) {
    pm.addPass(
        hacc::createAppendDeviceSpecPass(hacc::AppendTargetDeviceSpecOptions{
            config.getTarget(), config.getCustomAICNumber(),
            config.getCustomAIVNumber(), config.getHIVMCVersion()}));
  }

  pm.addPass(createCanonicalizeModulePass());
#if BISHENGIR_ENABLE_TORCH_CONVERSIONS
  if (config.getEnableTorchCompile()) {
    auto torchOptions = std::make_unique<TorchToNamedOpPipelineOptions>();
    torchOptions->ensureNoImplicitBroadcast =
        config.getEnsureNoImplicitBroadcast();
    createTorchBackendToNamedOpBackendPipeline(pm, *torchOptions);
  }
#endif

  if (config.getEnableHfusionCompile()) {
    auto options = std::make_unique<hfusion::HFusionPipelineOptions>();
    setupHFusionPipelineOptions(*options, config);
    if (config.getEnableSimdSimtMixCompile()) {
      // Delay reg-based vectorization until SIMT code is split out and we can
      // re-run it only on the main module.
      options->disableHfusionVectorize = true;
    }
    hfusion::regbase::buildHFusionPipelines(pm, *options);
  }

  if (config.getEnableHIVMCompile()) {
    // Build convert to HIVM Dialect pipeline.
    auto convertOptions =
        std::make_unique<hivm::ConvertToHIVMPipelineOptions>();
    convertOptions->enableTritonKernelCompile =
        config.getEnableTritonKernelCompile();
    convertOptions->protonEnableCollectionGuards =
        config.getProtonEnableCollectionGuards();
    convertOptions->enableRegBaseHIVMPipe =
        hacc::utils::isRegBasedArch(config.getTarget());
    auto options = std::make_unique<hivm::HIVMPipelineOptions>();
    setupHIVMPipelineOptions(*options, config);
    hivm::buildConvertToHIVMPipeline(pm, *convertOptions);
    hivm::regbase::buildHIVMTensorOptimizations(pm, *options);
    if (config.shouldEnableMixedCV()) {
      HIVMAggregatedDecomposeOpOptions decomposeOption;
      decomposeOption.decomposePhase = bishengir::DecomposePhase::NO_CONSTRAINT;
      pm.nest<func::FuncOp>().addPass(
          mlir::hivm::createHIVMAggregatedDecomposeOpPass(decomposeOption));
      // delay vectorization after split simd/simt
      if (!config.getEnableSimdSimtMixCompile())
        buildDelayedHFusionRegBaseVectorizePipeline(
            pm, config, /*shouldInferFuncCoreType=*/true);
    }
    if (config.getEnableSimdSimtMixCompile()) {
      buildSimdSimtMixPassPipeline(pm);
    }
  }
}

/// We define the BiShengIR Compile Pass here not in a tablegen file because
/// there potentially many options that are controlled by cmake options, and
/// it's more flexible to define in cpp.
struct BiShengIRCompilePass
    : public PassWrapper<BiShengIRCompilePass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BiShengIRCompilePass)
  BiShengIRCompilePass() = default;
  BiShengIRCompilePass &operator=(const BiShengIRCompilePass &pass) = delete;
  BiShengIRCompilePass(const BiShengIRCompilePass &pass)
      : PassWrapper<BiShengIRCompilePass, OperationPass<ModuleOp>>(pass) {}
  StringRef getArgument() const override { return "bishengir-compile-regbase"; }
  StringRef getDescription() const override {
    return "Compile BiShengIR module to binary with the regbase pipeline.";
  }

  void runOnOperation() override {
    ModuleOp moduleOp = getOperation();
    BiShengIRCompileMainConfig config;
    // Use generated metadata from Options.td to map pass options back to the
    // compile config.
#define GEN_PASS_OPTION_TO_CONFIG
#include "bishengir/Tools/bishengir-compile/ConfigUtils.cpp.inc"
    config.setOutputFile(outputFile);
    std::string arg;
    std::vector<std::string> args;
    std::set<std::string> skip = {" ", "{", "}", getArgument().str()};
    auto callback = [&arg, &args, skip](MlirStringRef str, void *data) {
      std::string sData = std::string(str.data, str.data + str.length);
      if (skip.count(sData) != 0) {
        if (!arg.empty() && (arg[0] != 'o' || arg[1] != '=')) {
          args.push_back("-" + arg);
        }
        arg.clear();
      } else {
        arg += sData;
      }
    };

    mlir::detail::CallbackOstream stream(callback, nullptr);
    this->printAsTextualPipeline(stream);
    config.setClArgs(args);
    // TODO now
    BiShengIRCompileMainConfig::collectHIVMCArgs(config);

    if (failed(runRegBasePipeline(moduleOp, config))) {
      signalPassFailure();
    }
  }

protected:
#define GEN_ALL_OPTION_REGISTRATION
#include "bishengir/Tools/bishengir-compile/PassOptions.cpp.inc"

  Pass::Option<std::string> outputFile{
      *this, "o", llvm::cl::desc("Specify output bin name"),
      llvm::cl::init("-")};
};

} // namespace regbase
} // namespace bishengir

void bishengir::regbase::registerBiShengIRCompilePass() {
  registerSinkTransposePass();
  PassRegistration<bishengir::regbase::BiShengIRCompilePass>();
}
