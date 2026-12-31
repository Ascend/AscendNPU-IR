//===- HIVMPipelines.cpp - HIVM pipelines ---------------------------------===//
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

#include "bishengir/Conversion/ArithToAffine/ArithToAffine.h"
#include "bishengir/Conversion/LowerMemRefExt/LowerMemRefExt.h"
#include "bishengir/Conversion/TensorViewToHIVM/TensorViewToHIVM.h"
#include "bishengir/Dialect/Arith/Transforms/Passes.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Pipelines/HIVMBufferizationPipeline.h"
#include "bishengir/Dialect/HIVM/Pipelines/regbase/Passes.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/ShapeRegistry.h"
#include "bishengir/Dialect/MemRef/Transforms/Passes.h"
#include "bishengir/Dialect/SCF/Transforms/Passes.h"
#include "bishengir/Dialect/Scope/Transforms/Passes.h"
#include "bishengir/Dialect/Tensor/Transforms/Passes.h"
#include "bishengir/Dialect/Vector/Transforms/Passes.h"
#include "bishengir/Transforms/Passes.h"

#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

namespace mlir {
namespace hivm {
namespace regbase {

static bool
enableRegisteredPreloadHeuristics(const HIVMPipelineOptions &pipelineOpts) {
  return !pipelineOpts.usePipelinev2 && pipelineOpts.enablePreload &&
         pipelineOpts.setWorkspaceMultibuffer != 0;
}

static ConstantizeBufferSizeOptions
constantizeBufferSizeOpts(const HIVMPipelineOptions &pipelineOpts) {
  ConstantizeBufferSizeOptions opts;
  opts.enablePreload = pipelineOpts.enablePreload;
  opts.workspaceMultiBufferNum = pipelineOpts.setWorkspaceMultibuffer;
  return opts;
}

static MarkRealCoreTypeOptions
markCoreTypeOpts(const HIVMPipelineOptions &pipelineOpts,
                 bool removeCoreTypeAttrs = false) {
  MarkRealCoreTypeOptions opts;
  opts.enablePreload = pipelineOpts.enablePreload;
  opts.workspaceMultiBufferNum = pipelineOpts.setWorkspaceMultibuffer;
  opts.removeCoreTypeAttrs = removeCoreTypeAttrs;
  return opts;
}

static MarkTightlyCoupledBufferOptions
earlySkewMarkTCBOpts(const HIVMPipelineOptions &pipelineOpts) {
  MarkTightlyCoupledBufferOptions opts;
  opts.skipRegisteredKernels = true;
  opts.enablePreload = pipelineOpts.enablePreload;
  opts.workspaceMultiBufferNum = pipelineOpts.setWorkspaceMultibuffer;
  return opts;
}

// Unregistered Skew kernels keep master's early MarkTCB. Registered kernels
// skip that run and take PR 3160's infer / affine / constantize / set /
// MarkTCB immediately before CVPipelining.
struct PrepareRegisteredSkewTCBPass
    : public PassWrapper<PrepareRegisteredSkewTCBPass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PrepareRegisteredSkewTCBPass)

  PrepareRegisteredSkewTCBPass(bool enablePreload, unsigned workspaceMB)
      : enablePreload(enablePreload), workspaceMultiBufferNum(workspaceMB) {}

  PrepareRegisteredSkewTCBPass(const PrepareRegisteredSkewTCBPass &other)
      : PassWrapper(other), enablePreload(other.enablePreload),
        workspaceMultiBufferNum(other.workspaceMultiBufferNum) {}

  StringRef getArgument() const override {
    return "hivm-prepare-registered-skew-tcb";
  }
  StringRef getDescription() const override {
    return "PR 3160 infer/constantize/MarkTCB for registered Skew kernels";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (!allowLoopShapeHeuristics(/*bypassShapeRegistry=*/false, func.getName(),
                                  enablePreload, workspaceMultiBufferNum))
      return;

    OpPassManager nested(func::FuncOp::getOperationName());
    nested.addPass(createAutoInferBufferSizePass());
    nested.addPass(createArithToAffineConversionPass());
    nested.addPass(
        createConstantizeBufferSizePass(constantizeBufferSizeOptsFromFlags(
            enablePreload, workspaceMultiBufferNum)));
    nested.addPass(createSetBufferSizePass());
    nested.addPass(createMarkTightlyCoupledBufferPass());
    if (failed(runPipeline(nested, func)))
      signalPassFailure();
  }

  bool enablePreload;
  unsigned workspaceMultiBufferNum;

private:
  static ConstantizeBufferSizeOptions
  constantizeBufferSizeOptsFromFlags(bool enablePreload, unsigned workspaceMB) {
    ConstantizeBufferSizeOptions opts;
    opts.enablePreload = enablePreload;
    opts.workspaceMultiBufferNum = workspaceMB;
    return opts;
  }
};

#define ADD_CANONICALIZER_PASS                                                 \
  CanonicalizerOptions options;                                                \
  options.enableExtendedPattern = true;                                        \
  pm.addPass(createCanonicalizerPass(options))

#define ADD_CANONICALIZER_PASS_WITHOUT_OPTION_DEFS                             \
  pm.nest<func::FuncOp>().addPass(createCanonicalizerPass(options))

static void hivmCodeMotionPipeline(OpPassManager &pm) {
  pm.addPass(createLoopInvariantCodeMotionPass());
  pm.addPass(createLoopInvariantSubsetHoistingPass());
  canonicalizationHIVMPipeline(pm);
}

static bool
isCVPipeliningDisabled(const HIVMPipelineOptions &hivmPipelineOptions) {
  return hivmPipelineOptions.setWorkspaceMultibuffer == 0 ||
         hivmPipelineOptions.setCVPipelineMode == CVPipelineMode::Off;
}

static void normalizeMatmulPipeline(OpPassManager &pm) {
  pm.nest<func::FuncOp>().addPass(
      mlir::hivm::createFoldTransposeIntoMatmulPass());
  pm.addPass(mlir::hivm::createNormalizeMatmulPass());
}

static void hivmAutoInsertLdStForMixCVPipeline(
    OpPassManager &pm, const HIVMPipelineOptions &hivmPipelineOptions) {
  InsertLoadStoreForMixCVOptions options;
  options.enableLegacy =
      hivmPipelineOptions.enableLegacyInsertLoadStoreForMixCV;
  options.target =
      hacc::stringifyTargetDeviceEnum(hivmPipelineOptions.target.getValue())
          .str();
  options.disableTightCoupledBuffer =
      hivmPipelineOptions.disableTightCoupledBuffer;
  pm.nest<func::FuncOp>().addPass(
      mlir::hivm::createInsertLoadStoreForMixCVPass(options));
}

static void
hivmCVCommunicationPipeline(OpPassManager &pm,
                            const HIVMPipelineOptions &hivmPipelineOptions) {
  // TODO: Implement the transformation that splits a to_tensor on a
  // space-specific memref into a pure to_tensor + memory_space_cast. It is
  // recommended to do this in canonicalization pass

  if (hivmPipelineOptions.enableTritonKernelCompile) {
    hivmAutoInsertLdStForMixCVPipeline(pm, hivmPipelineOptions);
  } else if (hacc::utils::isAscend950(hivmPipelineOptions.target)) {
    // New A5 convert layout pipeline
    // TODO: move the infer&set buffer size passes right before plan-memory
    // after cv-pipelining can handle dynamic shape
    pm.nest<func::FuncOp>().addPass(createInferBufferSizeFromSlicePass());
    pm.nest<func::FuncOp>().addPass(createInsertCVTightCoupledBufferPass());
    pm.nest<func::FuncOp>().addPass(
        mlir::hivm::createInsertLoadStoreForScalarPass());
  } else {
    hivmAutoInsertLdStForMixCVPipeline(pm, hivmPipelineOptions);
    pm.nest<func::FuncOp>().addPass(
        mlir::hivm::createInsertLoadStoreForScalarPass());
  }
}

static void
hivmIntraCoreSyncPipeline(OpPassManager &pm,
                          const HIVMPipelineOptions &hivmPipelineOptions) {
  if (hivmPipelineOptions.disableHIVMAutoInjectSync) {
    return;
  }
  if (hivmPipelineOptions.enableHIVMBufIntraCoreGSS &&
      !hivmPipelineOptions.enableHIVMInjectBarrierAllSync) {
    BufIntraCoreGSSOptions bufOptions;
    bufOptions.bufSolverVersion = hivmPipelineOptions.hivmBufSolverVersion;
    pm.nest<func::FuncOp>().addPass(createBufIntraCoreGSSPass(bufOptions));
  } else if (hivmPipelineOptions.enableHIVMGraphSyncSolver &&
             !hivmPipelineOptions.enableHIVMInjectBarrierAllSync) {
    GraphSyncSolverOptions gssOptions;
    gssOptions.enableUnitFlag = hivmPipelineOptions.enableHIVMUnitFlagSync;
    gssOptions.solverVersion = hivmPipelineOptions.hivmSyncSolverVersion;
    pm.nest<func::FuncOp>().addPass(createGraphSyncSolverPass(gssOptions));
  } else {
    InjectSyncOptions syncOptions;
    syncOptions.enableUnitFlag = hivmPipelineOptions.enableHIVMUnitFlagSync;
    if (hivmPipelineOptions.enableHIVMInjectBarrierAllSync) {
      syncOptions.syncMode = SyncMode::BARRIERALL;
    }
    pm.nest<func::FuncOp>().addPass(createInjectSyncPass(syncOptions));
  }
}

enum class CrossCoreAutoSyncMode {
  // Always run the first-stage cross-core autosync work. In delayed-cross-core
  // mode this prepares anchor/backup state for step 2; otherwise this is the
  // only active stage and runs either cross-core-gss or inject-block-sync.
  CCGSS_STEP_1,
  // Only does work when delayed-cross-core GSS is enabled. Non-delayed modes
  // ignore this stage because their autosync flow completes in step 1.
  CCGSS_STEP_2
};

static void
hivmCrossCoreAutoSyncINJPipeline(OpPassManager &pm,
                                 const HIVMPipelineOptions &hivmPipelineOptions,
                                 CrossCoreAutoSyncMode mode) {
  if (mode == CrossCoreAutoSyncMode::CCGSS_STEP_1) {
    canonicalizationHIVMPipeline(pm);
    pm.addPass(
        createMarkRealCoreTypePass(markCoreTypeOpts(hivmPipelineOptions)));
    InjectBlockSyncOptions blockSyncOption;
    blockSyncOption.blockAllSync =
        hivmPipelineOptions.enableHIVMInjectBlockAllSync;
    pm.nest<func::FuncOp>().addPass(createInjectBlockSyncPass(blockSyncOption));
    pm.addPass(createMarkRealCoreTypePass(
        markCoreTypeOpts(hivmPipelineOptions, /*removeCoreTypeAttrs=*/true)));
  }
}

static void
hivmCrossCoreAutoSyncGSSPipeline(OpPassManager &pm,
                                 const HIVMPipelineOptions &hivmPipelineOptions,
                                 CrossCoreAutoSyncMode mode) {
  if (mode == CrossCoreAutoSyncMode::CCGSS_STEP_1) {
    canonicalizationHIVMPipeline(pm);
    pm.addPass(
        createMarkRealCoreTypePass(markCoreTypeOpts(hivmPipelineOptions)));
    CrossCoreGSSOptions crossCoreGSSOptions;
    crossCoreGSSOptions.solverVersion =
        hivmPipelineOptions.hivmSyncSolverVersion;
    pm.nest<func::FuncOp>().addPass(
        createCrossCoreGSSPass(crossCoreGSSOptions));
    pm.addPass(createMarkRealCoreTypePass(
        markCoreTypeOpts(hivmPipelineOptions, /*removeCoreTypeAttrs=*/true)));
  }
}

static void hivmDelayedCrossCoreAutoSyncGSSPipeline(
    OpPassManager &pm, const HIVMPipelineOptions &hivmPipelineOptions,
    CrossCoreAutoSyncMode mode) {
  if (mode == CrossCoreAutoSyncMode::CCGSS_STEP_1) {
    canonicalizationHIVMPipeline(pm);
    // Temporary workaround: step 1 still injects sync ops so the auto-vectorize
    // pipeline does not merge operations that must stay separated for the
    // delayed cross-core autosync flow. Remove this once auto-vectorize no
    // longer depends on the presence of sync ops to preserve those boundaries.
    pm.addPass(
        createMarkRealCoreTypePass(markCoreTypeOpts(hivmPipelineOptions)));
    CrossCoreGSSOptions crossCoreGSSOptions;
    crossCoreGSSOptions.enableCVPatterns = false;
    crossCoreGSSOptions.solverVersion =
        hivmPipelineOptions.hivmSyncSolverVersion;
    pm.nest<func::FuncOp>().addPass(
        createCrossCoreGSSPass(crossCoreGSSOptions));
    InsertAnchorsAndBackupOptions insertAnchorsAndBackupOptions;
    insertAnchorsAndBackupOptions.insertAnchorOnlyBeforeCubeOps = false;
    insertAnchorsAndBackupOptions.insertAnchorBeforeCubeAndVectorOps = true;
    pm.addPass(createInsertAnchorsAndBackupPass(insertAnchorsAndBackupOptions));
    pm.addPass(createMarkRealCoreTypePass(
        markCoreTypeOpts(hivmPipelineOptions, /*removeCoreTypeAttrs=*/true)));
  } else if (mode == CrossCoreAutoSyncMode::CCGSS_STEP_2) {
    canonicalizationHIVMPipeline(pm);
    pm.addPass(
        createMarkRealCoreTypePass(markCoreTypeOpts(hivmPipelineOptions)));
    DelayedCrossCoreGSSOptions delayedcrossCoreGSSOptions;
    delayedcrossCoreGSSOptions.blockAllSync =
        hivmPipelineOptions.enableHIVMInjectBlockAllSync;
    delayedcrossCoreGSSOptions.solverVersion =
        hivmPipelineOptions.hivmSyncSolverVersion;
    pm.addPass(createDelayedCrossCoreGSSPass(delayedcrossCoreGSSOptions));
    pm.addPass(createMarkRealCoreTypePass(
        markCoreTypeOpts(hivmPipelineOptions, /*removeCoreTypeAttrs=*/true)));
    InsertAnchorsAndBackupOptions insertAnchorsAndBackupOptions;
    insertAnchorsAndBackupOptions.cleanup = true;
    insertAnchorsAndBackupOptions.insertAnchorOnlyBeforeCubeOps = false;
    insertAnchorsAndBackupOptions.insertAnchorBeforeCubeAndVectorOps = true;
    pm.addPass(createInsertAnchorsAndBackupPass(insertAnchorsAndBackupOptions));
  }
}

static void
hivmCrossCoreAutoSyncPipeline(OpPassManager &pm,
                              const HIVMPipelineOptions &hivmPipelineOptions,
                              CrossCoreAutoSyncMode mode) {
  if (hivmPipelineOptions.disableAutoInjectBlockSync) {
    return;
  }
  if (!hivmPipelineOptions.enableHIVMCrossCoreGSS) {
    hivmCrossCoreAutoSyncINJPipeline(pm, hivmPipelineOptions, mode);
  } else if (hivmPipelineOptions.enableHIVMDelayedCrossCoreGSS) {
    hivmDelayedCrossCoreAutoSyncGSSPipeline(pm, hivmPipelineOptions, mode);
  } else {
    hivmCrossCoreAutoSyncGSSPipeline(pm, hivmPipelineOptions, mode);
  }
}

static void addOptimizedConvertLayoutFixpipePipeline(OpPassManager &pm) {
  pm.nest<func::FuncOp>().addPass(createInsertConvertLayoutPass());

  PropagateConvertLayoutOptions options;
  options.allowAgnosticOps = false;
  pm.nest<func::FuncOp>().addPass(createPropagateConvertLayoutPass(options));

  pm.nest<func::FuncOp>().addPass(createCanonicalizerPass());
  pm.nest<func::FuncOp>().addPass(createCSEPass());

  pm.nest<func::FuncOp>().addPass(
      mlir::hivm::createCombineOptimizedConvertLayoutPass());
  pm.nest<func::FuncOp>().addPass(createConvertLayoutToTransposePass());
}

static void
hivmWorkspacePipeline(OpPassManager &pm,
                      const HIVMPipelineOptions &hivmPipelineOptions) {
  // keep this for the debug feature (device print, etc.)
  BindWorkSpaceArgOptions options;
  options.enableSubWorkspace = true;
  pm.nest<func::FuncOp>().addPass(createBindWorkSpaceArgPass(options));
  PlanMemoryOptions planMemoryOption;
  planMemoryOption.memMode = MemPlanMode::GLOBAL_WORKSPACE_PLAN;
  planMemoryOption.enableGlobalReuse =
      hivmPipelineOptions.enableHIVMGlobalWorkspaceReuse;
  planMemoryOption.enableMemoryDisplay =
      hivmPipelineOptions.enableMemoryDisplay ||
      hivmPipelineOptions.enablePrintMemoryAllocatedSize;
  planMemoryOption.simtVFDynamicSize = hivmPipelineOptions.simtVFDynamicSize;
  pm.addPass(createPlanMemoryPass(planMemoryOption));
  if (hivmPipelineOptions.enableTritonKernelCompile)
    // Must place after plan-workspace-memory
    pm.addPass(createInsertInferWorkSpaceSizeFuncPass());
  pm.addPass(mlir::createMemrefExtLoweringPass());
}

static void convertTensorToTightCoupledBuffer(OpPassManager &pm) {
  // TODO: move the infer&set buffer size passes right before plan-memory
  // after cv-pipelining can handle dynamic shape
  pm.nest<func::FuncOp>().addPass(createInferBufferSizeFromSlicePass());
  InsertCVTightCoupledBufferOptions options;
  options.onlyInsertTightlyCoupledBuffer = true;
  pm.nest<func::FuncOp>().addPass(
      createInsertCVTightCoupledBufferPass(options));
}

// This builder operates on a function pass manager so the caller can select
// v1 or v2 independently for each kernel in a module.
static void buildCVPipelineV2(OpPassManager &pm,
                              unsigned maxPipelineMultibuffer,
                              int simtVFDynamicSize) {
  pm.addPass(createNormalizeWorkspaceStorePass());
  pm.addPass(createSaveCVPipelineSnapshotPass());
  pm.addPass(createOutlineCVScopesPass());
  pm.addPass(createMergeCVScopesPass());
  pm.addPass(createGuardCVPipelineEligibilityPass());
  pm.addPass(createIntraStageSchedulingPass());
  PipelineStagingOptions options;
  options.maxPipelineMultibuffer = maxPipelineMultibuffer;
  pm.addPass(createPipelineStagingPass(options));
  pm.addPass(createCVLazyLoadPass());
  GuardCVPipelineUBOptions guardOptions;
  guardOptions.simtVFDynamicSize = simtVFDynamicSize;
  pm.addPass(createGuardCVPipelineUBPass(guardOptions));
  pm.addPass(createWrapCVPreloadScopesPass());
}

struct SelectCVPipelinePass
    : public PassWrapper<SelectCVPipelinePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SelectCVPipelinePass)

  explicit SelectCVPipelinePass(const HIVMPipelineOptions &options)
      : forceLegacyCVPipeline(options.forceLegacyCVPipeline),
        usePipelineV2(options.usePipelinev2),
        enableMixedCV(options.enableMixedCV),
        enablePreload(options.enablePreload),
        enableLazyLoading(options.enableLazyLoading),
        pipelineMode(options.setCVPipelineMode),
        workspaceMultiBufferNum(options.setWorkspaceMultibuffer),
        maxPipelineMultibuffer(options.setMaxPipelineMultibuffer),
        simtVFDynamicSize(options.simtVFDynamicSize),
        schedulerMode(options.enableSchedulerAlg),
        smsFailOnFallback(options.smsFailOnFallback) {}

  StringRef getArgument() const override { return "hivm-select-cv-pipeline"; }
  StringRef getDescription() const override {
    return "Default registered kernels to v1, with an explicit v2 override";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    OpPassManager nested(func::FuncOp::getOperationName());
    nested.addPass(createCVPipeliningPass());
    nested.addPass(createSetBufferSizePass());
    nested.addPass(createMarkTightlyCoupledBufferPass());
    buildCVPipelineV2(nested, maxPipelineMultibuffer, simtVFDynamicSize);
    nested.getDependentDialects(registry);
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    // The snapshot is inserted while this pass walks functions. Leave it
    // untouched so a later module pass can delete it.
    if (func->hasAttr("hivm.cv_pipeline_snapshot"))
      return;
    bool registered = isLoopShapeRegistered(func.getName());
    // The overflow retry must block both direct V2 and the fallback to V2
    // for unregistered kernels, including an explicit --use-pipelinev2.
    bool keepLegacy =
        forceLegacyCVPipeline || shouldKeepLegacyCVPipeline(func.getName());
    bool directV2 = usePipelineV2 ||
                    (enablePreload && shouldUseDirectV2Preload(func.getName()));
    bool useLegacy = !directV2 || keepLegacy;
    if (useLegacy && (!enableMixedCV || pipelineMode == CVPipelineMode::Off))
      return;

    OpPassManager nested(func::FuncOp::getOperationName());
    if (useLegacy) {
      if (pipelineMode == CVPipelineMode::Skew)
        nested.addPass(std::make_unique<PrepareRegisteredSkewTCBPass>(
            enablePreload, workspaceMultiBufferNum));
      CVPipeliningOptions options;
      options.setDepthInUnrollMode = static_cast<int>(workspaceMultiBufferNum);
      options.enableLazyLoading = enableLazyLoading;
      options.pipelineMode = pipelineMode;
      options.enablePreload = enablePreload;
      options.schedulerMode = schedulerMode;
      options.smsFailOnFallback = smsFailOnFallback;
      nested.addPass(createCVPipeliningPass(options));
    }
    // Direct v2 takes precedence over the registry. Otherwise registered
    // kernels keep v1 even when it declines a loop, while unregistered kernels
    // retain the legacy-then-v2 fallback. Kernels that stay on the legacy CV
    // pipeline never take that fallback.
    if (!keepLegacy && (directV2 || (!registered && enablePreload))) {
      if (directV2)
        nested.addPass(createSetBufferSizePass());
      buildCVPipelineV2(nested, maxPipelineMultibuffer, simtVFDynamicSize);
      if (directV2)
        nested.addPass(createMarkTightlyCoupledBufferPass());
    }
    if (failed(runPipeline(nested, func)))
      signalPassFailure();
  }

private:
  bool forceLegacyCVPipeline;
  bool usePipelineV2;
  bool enableMixedCV;
  bool enablePreload;
  bool enableLazyLoading;
  CVPipelineMode pipelineMode;
  unsigned workspaceMultiBufferNum;
  unsigned maxPipelineMultibuffer;
  int simtVFDynamicSize;
  CVSchedulerMode schedulerMode;
  bool smsFailOnFallback;
};

static void hivmPreBufferizationOptimizationPipeline(
    OpPassManager &pm, const HIVMPipelineOptions &hivmPipelineOptions) {
  if (!hacc::utils::isRegBasedArch(hivmPipelineOptions.target)) {
    // HIVM brc/reduce op's operands have the same rank, so after
    // converting from Linalg/HFusion to HIVM, reshape ops will be
    // inserted. Need to propagate them.
    PropagateReshapeOptions propagateOption;
    propagateOption.forHIVM = true;
    pm.nest<func::FuncOp>().addPass(
        tensor::createPropagateReshapePass(propagateOption));
  }

  pm.addPass(mlir::scf::createRemoveRedundantLoopInitPass());
  normalizeMatmulPipeline(pm);
  pm.addPass(mlir::hivm::createNormalizeConvOpsPass());
  pm.addPass(mlir::hivm::createCacheModuleTargetPass());
  pm.addPass(mlir::hivm::createInsertFixpipePass());
  // Sink vtranspose[1,0] onto an nz2nd fixpipe so the next pass can fold it.
  pm.addPass(mlir::hivm::createOptimizeTransposePlacementPass());
  {
    InlineFixpipeOptions inlineFixpipeOpts;
    inlineFixpipeOpts.inlineQuantScale =
        hivmPipelineOptions.inlineQuantScaleInFixpipe;
    pm.addPass(mlir::hivm::createInlineFixpipePass(inlineFixpipeOpts));
  }
  pm.nest<func::FuncOp>().addPass(createPromoteL1GatherPass());
  hivmCVCommunicationPipeline(pm, hivmPipelineOptions);
  convertTensorToTightCoupledBuffer(pm);
  if (hivmPipelineOptions.enableLayoutOptimization) {
    // Combine optimized folds:
    // - load + convert layout
    // - convert layout + fixpipe
    // For regbase convert layout optimization is done early in the pass
    // Inserts convert layout before and after cube operations
    addOptimizedConvertLayoutFixpipePipeline(pm);
  }
  {
    TileBatchMMIntoLoopOptions tileBatchMMOpts;
    tileBatchMMOpts.keepRegBaseBatch =
        hivmPipelineOptions.enableHIVMBatchMatmul;
    pm.nest<func::FuncOp>().addPass(
        createTileBatchMMIntoLoopPass(tileBatchMMOpts));
  }
  normalizeMatmulPipeline(pm);

  if (hacc::utils::isAscend950(hivmPipelineOptions.target)) {
    pm.addPass(createInsertL12UBForDebugPass());
  } else {
    pm.addPass(createInsertNZ2NDForDebugPass());
  }
  pm.addPass(mlir::hivm::createCacheModuleTargetPass());
  pm.addPass(mlir::hivm::createInsertFixpipePass());
  // Sink vtranspose[1,0] onto an nz2nd fixpipe so the next pass can fold it.
  pm.addPass(mlir::hivm::createOptimizeTransposePlacementPass());
  {
    InlineFixpipeOptions inlineFixpipeOpts;
    inlineFixpipeOpts.inlineQuantScale =
        hivmPipelineOptions.inlineQuantScaleInFixpipe;
    pm.addPass(mlir::hivm::createInlineFixpipePass(inlineFixpipeOpts));
  }
  hivmCVCommunicationPipeline(pm, hivmPipelineOptions);
  convertTensorToTightCoupledBuffer(pm);
  // must run CloneTensorEmpty to resotre merged&hoisted tensor.empty caused by
  // CSE
  pm.nest<func::FuncOp>().addPass(createCloneTensorEmptyPass());
  pm.addPass(createInsertWorkSpaceForMixCVPass());
  // keep this for the debug feature (device print, etc.)
  pm.nest<func::FuncOp>().addPass(createBindWorkSpaceArgPass());

  pm.addPass(createInferFuncCoreTypePass());
  // AutoBlockifyParallelLoopPass needs to be after infer core type because
  // num. of physical blocks we loop on is dependent on core type
  if (hivmPipelineOptions.enableTritonKernelCompile &&
      hivmPipelineOptions.enableAutoBlockifyLoop) {
    pm.addPass(createAutoBlockifyParallelLoopPass(
        hivmPipelineOptions.enableContiguousAutoBlockifyLoop));
    pm.nest<func::FuncOp>().addPass(createInitEntryKernelPass());
  }

  MarkMultiBufferOptions multiBufferOptions;
  multiBufferOptions.enableAuto = hivmPipelineOptions.enableAutoMultiBuffer;
  multiBufferOptions.limitAutoMultiBufferOnlyForLocalBuffer =
      hivmPipelineOptions.limitAutoMultiBufferOnlyForLocalBuffer;
  multiBufferOptions.limitAutoMultiBufferOfLocalBuffer =
      hivmPipelineOptions.limitAutoMultiBufferOfLocalBuffer;
  multiBufferOptions.limitMixAutoMultiBufferBuffer =
      hivmPipelineOptions.limitAutoMultiBufferBuffer;
  multiBufferOptions.workspaceMultiBufferNum =
      hivmPipelineOptions.setWorkspaceMultibuffer;
  multiBufferOptions.disableMultiBufferOnUB =
      hivmPipelineOptions.disableMultiBufferOnUB;
  multiBufferOptions.enablePreload = hivmPipelineOptions.enablePreload;
  multiBufferOptions.multiBufferMode = hivmPipelineOptions.multibufferMode;
  if (hivmPipelineOptions.setWorkspaceMultibuffer == 0)
    multiBufferOptions.gmMultiBufferNum = 1;
  // MarkTightlyCoupledBuffer before CVPipelining is only needed in Skew
  // (preload) mode: createNewLoopsForPreloadWithScopes uses TCB marks to
  // decide which local outputs bypass scope.return.  Running it for
  // standard CVPipelining causes migrateOps to clone the TCB-marked allocs
  // into work-item loops; those dead clones retain their marks and force
  // PlanMemory to allocate them as independent buffers, causing UB overflow.
  // Registered kernels skip this early run and take the PR 3160 sequence
  // immediately before CVPipelining.
  if (hivmPipelineOptions.setCVPipelineMode == CVPipelineMode::Skew) {
    pm.nest<func::FuncOp>().addPass(createMarkTightlyCoupledBufferPass(
        earlySkewMarkTCBOpts(hivmPipelineOptions)));
  }
  pm.addNestedPass<func::FuncOp>(createMarkMultiBufferPass(multiBufferOptions));
  // Call canonicalize before inline OTF broadcast to optimize redundant 1-to-1
  // broadcasts.
  canonicalizationHIVMPipeline(pm);
  pm.nest<func::FuncOp>().addPass(createInlineOTFBroadcastPass());
  if (hivmPipelineOptions.usePipelinev2 ||
      (hivmPipelineOptions.enableMixedCV &&
       hivmPipelineOptions.setCVPipelineMode != CVPipelineMode::Off)) {
    pm.nest<func::FuncOp>().addPass(
        std::make_unique<SelectCVPipelinePass>(hivmPipelineOptions));
    pm.addPass(createEraseCVPipelineSnapshotsPass());
    // Operand preparation outside pipeline scopes benefits both routes and
    // does not change the loop placement selected by either scheduler.
    // Preserve the previous behavior when workspace pipelining is disabled,
    // including the SSBuffer route.
    if (hivmPipelineOptions.enablePreload &&
        hivmPipelineOptions.setWorkspaceMultibuffer != 0)
      pm.addPass(createPrefetchMmadInputsPass());
    // Reposition runs on the default v1 route, before buffer-count marking
    // sees the split scopes. Explicit v2 skips this pass. Inside the pass, a
    // function whose loop PipelineV2 already marked is left unchanged.
    if (enableRegisteredPreloadHeuristics(hivmPipelineOptions)) {
      RepositionPreloadWorkOptions repositionOpts;
      repositionOpts.enablePreload = true;
      repositionOpts.workspaceMultiBufferNum =
          hivmPipelineOptions.setWorkspaceMultibuffer;
      pm.addPass(createRepositionPreloadWorkPass(repositionOpts));
    }
    pm.addNestedPass<func::FuncOp>(
        createMarkMultiBufferPass(multiBufferOptions));
  }

  if (hivmPipelineOptions.decoupledMemoryComputeScheduling)
    pm.addPass(createSeparateLoadComputePass());

  pm.addPass(createPartitionAndBindSubBlockPass());
  pm.nest<func::FuncOp>().addPass(createInferVFModePass());

  PlanMemoryOptions planMemoryOption;
  planMemoryOption.memMode = MemPlanMode::GLOBAL_WORKSPACE_PLAN;
  planMemoryOption.enableGlobalReuse =
      hivmPipelineOptions.enableHIVMGlobalWorkspaceReuse;
  planMemoryOption.simtVFDynamicSize = hivmPipelineOptions.simtVFDynamicSize;
  pm.addPass(createPlanMemoryPass(planMemoryOption));

  // Tag L1/UB allocs with tightly-coupled-buffer ids on the single MIX
  // function, then hoist any tightly-coupled alloc that is yielded out of an
  // inner region up to the region the yielded value escapes to. Both run
  // before SplitMixKernel so the AIC/AIV clones share consistent buffer ids and
  // identical alloc placement; this keeps the auto-multi-buffer slot-rotation
  // anchor consistent across cores for CV tightly-coupled buffers.
  // Note: if we ran split-mix-kernel with canonicalize passes before marking
  // tightly-coupled-buffers with memory effect attributes, those buffers might
  // get deleted by memref-dse. So it's important to position these passes
  // before mark-real-core-type.
  pm.nest<func::FuncOp>().addPass(createMarkTightlyCoupledBufferPass());
  pm.nest<func::FuncOp>().addPass(createHoistTightlyCoupledAllocPass());

  // Exclusive dest / copy-chain sinking now runs in
  // RepositionPreloadWork, immediately after CVPipelining. Flattening same
  // preload_num scopes stays after split and skips
  // hivm.independent_preload_prefix.

  // Preserve the legacy pass order when CV pipelining is disabled by SSBuffer
  // or explicitly turned off: run code motion after cross-core sync.
  if (hivmPipelineOptions.enableCodeMotion &&
      !isCVPipeliningDisabled(hivmPipelineOptions))
    hivmCodeMotionPipeline(pm);

  // Cross-Core Auto-Sync passes STEP=1
  hivmCrossCoreAutoSyncPipeline(pm, hivmPipelineOptions,
                                CrossCoreAutoSyncMode::CCGSS_STEP_1);

  if (hivmPipelineOptions.enableTritonKernelCompile) {
    // Must place after plan-workspace-memory
    pm.nest<func::FuncOp>().addPass(createInsertInferWorkSpaceSizeFuncPass());
  }

  // Split mix kernel is done before bufferization because it depends on
  // tensor SSA property.
  pm.addPass(createSplitMixKernelPass());
  if (enableRegisteredPreloadHeuristics(hivmPipelineOptions)) {
    MergeSamePreloadScopesOptions mergeOpts;
    mergeOpts.enablePreload = true;
    mergeOpts.workspaceMultiBufferNum =
        hivmPipelineOptions.setWorkspaceMultibuffer;
    pm.addPass(createMergeSamePreloadScopesPass(mergeOpts));
  }
  // SIMT scopes must stay outlined, so mark them `no_inline` before the
  // inline-scope below runs.
  pm.addPass(createMarkSimtScopeNoInlinePass());
  pm.addPass(scope::createInlineScopePass());
  // TileAndBindSubBlock needs the complete def-use chain across outlined VFs.
  pm.addPass(createInlinerPass());
  // A 1:1 AIC:AIV target has no sub-blocks to tile.
  auto coreRatio = hacc::utils::getDefaultCoreRatio(hivmPipelineOptions.target);
  bool hasSubBlocks = !coreRatio || coreRatio->first != coreRatio->second;
  if (!hivmPipelineOptions.skipHIVMBindSubBlockPass && hasSubBlocks) {
    TileAndBindSubBlockOptions tileOptions;
    tileOptions.enableTile = hivmPipelineOptions.enableAutoBindSubBlock;
    tileOptions.batchMatmul = hivmPipelineOptions.enableHIVMBatchMatmul;
    pm.addPass(createTileAndBindSubBlockPass(tileOptions));
  }
  // Sink row masks and pair compatible AIV row loads after subblock tiling.
  OptimizeRowLoadsOptions rowLoadOptions;
  rowLoadOptions.fallbackLoop =
      hivmPipelineOptions.enableHivmUbRowGatherFallbackLoop;
  pm.nest<func::FuncOp>().addPass(createOptimizeRowLoadsPass(rowLoadOptions));
  canonicalizationHIVMPipeline(pm);
  hivmWorkspacePipeline(pm, hivmPipelineOptions);
  pm.nest<func::FuncOp>().addPass(tensor::createFoldTensorEmptyPass());
  canonicalizationHIVMPipeline(pm);
  if (hivmPipelineOptions.enableCodeMotion &&
      isCVPipeliningDisabled(hivmPipelineOptions))
    hivmCodeMotionPipeline(pm);
  pm.addPass(hfusion::createSimplifyVFArgsPass());
  pm.nest<func::FuncOp>().addPass(createCloneTensorEmptyPass());
  pm.nest<func::FuncOp>().addPass(createHIVMInlineOTFLoadStorePass());
}

static void
alignStoragePipeline(OpPassManager &pm,
                     const HIVMPipelineOptions &hivmPipelineOptions) {
  pm.addPass(createAlignAllocSizePass());
  if (hivmPipelineOptions.enableHIVMAutoStorageAlign) {
    pm.nest<func::FuncOp>().addPass(createPreMarkStrideAlignPass());
    pm.nest<func::FuncOp>().addPass(createMarkStrideAlignPass());
  }
  pm.nest<func::FuncOp>().addPass(memref::createFoldAllocReshapePass());
  pm.addPass(createEnableStrideAlignPass());
}

static void syncBlockLockPipeline(OpPassManager &pm,
                                  SyncBlockLockPipelinePhase phase) {
  if (phase == SyncBlockLockPipelinePhase::Prepare) {
    pm.nest<func::FuncOp>().addPass(createSyncBlockHoistingPass());
    pm.nest<func::FuncOp>().addPass(createBindSyncBlockLockArgPass());
  } else if (phase == SyncBlockLockPipelinePhase::Finalize) {
    pm.nest<func::FuncOp>().addPass(
        createInsertInferSyncBlockLockNumAndInitFuncPass());
    pm.nest<func::FuncOp>().addPass(createSyncBlockLockLoweringPass());
    pm.addPass(createMarkSyncBlockLockWithSubblockPass());
    pm.addPass(createInsertFreeLockVarBeforeReturnPass());
  }
}

void addSyncBlockLockFinalizePasses(OpPassManager &pm) {
  syncBlockLockPipeline(pm, SyncBlockLockPipelinePhase::Finalize);
}

static void hivmPostBufferizationOptimizationPipeline(
    OpPassManager &pm, const HIVMPipelineOptions &hivmPipelineOptions) {
  pm.nest<func::FuncOp>().addPass(createHIVMOptSinglePointPass());
  pm.nest<func::FuncOp>().addPass(createLiftZeroRankPass());
  pm.nest<func::FuncOp>().addPass(scf::createMapForToForallPass());
  pm.nest<func::FuncOp>().addPass(createHIVMMapForallToBlocksPass());
  // Op decompose, need mark buffer size for newly allocated buffer.
  pm.nest<func::FuncOp>().addPass(createHIVMDecomposeOpPass());
  syncBlockLockPipeline(pm, SyncBlockLockPipelinePhase::Prepare);
  if (hacc::utils::isRegBasedArch(hivmPipelineOptions.target)) {
    // make sure no alloc within vf and no value returned by vf,
    // so InferHIVMMemScope can work correctly
    pm.addPass(createOutlineAllocInVFPass());
    // Move VF entry DMA on argument buffers to the caller before VF cleanup.
    pm.addPass(createOutlineCopyInVFPass());
    pm.addPass(bufferization::createDropEquivalentBufferResultsPass());
    // Late pipeline workaround for VFFusion/tree-reduce fusion helpers. This
    // recovery is separate from InlineScope's regular scope-unwrapping role.
    // Such helpers may survive earlier inlining because the affine inliner
    // rejects their top-level affine.apply operations at scf.for call sites.
    // Lower those operations and retry inlining before InferHIVMMemScope
    // encounters the remaining helper memref-result boundaries, avoiding
    // module-wide affine lowering.
    // TODO: Remove this workaround once helper generation or earlier helper
    // elimination fixes the underlying issue.
    InlineScopeOptions inlineOptions;
    inlineOptions.lowerAffineApplyForInlining = true;
    pm.addPass(scope::createInlineScopePass(inlineOptions));
  }
  // Bind buffer should be done after outline alloc in vf because the source
  // allocs might be inside the VF.
  pm.nest<func::FuncOp>().addPass(memref::createBindBufferPass());
  pm.addPass(createInferHIVMMemScopePass());
  // Decompose copy_ub_to_ub after inferHIVMMemScope
  pm.nest<func::FuncOp>().addPass(createHIVMDecomposeOpPass());
  syncBlockLockPipeline(pm, SyncBlockLockPipelinePhase::Prepare);
  HIVMAggregatedDecomposeOpOptions decomposeOption;
  // Plain stores with an unaligned UB source are decomposed in this phase.
  decomposeOption.decomposePhase =
      bishengir::DecomposePhase::BEFORE_HIVM_STRIDE_ALIGNMENT;
  pm.nest<func::FuncOp>().addPass(
      createHIVMAggregatedDecomposeOpPass(decomposeOption));
  if (!hacc::utils::isRegBasedArch(hivmPipelineOptions.target)) {
    // Transform uncontinuous access to deinterleave op
    pm.nest<func::FuncOp>().addPass(createHIVMRecognizeDeinterleaveOpPass());
    decomposeOption.decomposePhase =
        bishengir::DecomposePhase::AFTER_RECOGNIZE_DEINTERLEAVE;
  }

  pm.nest<func::FuncOp>().addPass(
      createHIVMAggregatedDecomposeOpPass(decomposeOption));
  decomposeOption.decomposePhase =
      bishengir::DecomposePhase::AFTER_RECOGNIZE_BROADCAST;
  pm.nest<func::FuncOp>().addPass(
      createHIVMAggregatedDecomposeOpPass(decomposeOption));
  // buffer_size_in_byte is needed in alignStoragePipeline
  pm.nest<func::FuncOp>().addPass(createInferBufferSizeFromSlicePass());
  // align alloc size for special hivm op
  alignStoragePipeline(pm, hivmPipelineOptions);
  // Decompose {vconcat} after stride alignment
  decomposeOption.decomposePhase =
      bishengir::DecomposePhase::AFTER_HIVM_STRIDE_ALIGNMENT;
  pm.nest<func::FuncOp>().addPass(
      createHIVMAggregatedDecomposeOpPass(decomposeOption));
  ADD_CANONICALIZER_PASS;
  // convert copyOp to nd2nzOp
  {
    InferHIVMDataLayoutOptions dataLayoutOpts;
    dataLayoutOpts.batchMatmul = hivmPipelineOptions.enableHIVMBatchMatmul;
    pm.nest<func::FuncOp>().addPass(
        createInferHIVMDataLayoutPass(dataLayoutOpts));
  }
  decomposeOption.decomposePhase =
      bishengir::DecomposePhase::AFTER_INFER_HIVM_DATA_LAYOUT;
  pm.nest<func::FuncOp>().addPass(
      createHIVMAggregatedDecomposeOpPass(decomposeOption));

  // Passes to constantize alloc size.
  // Call canonicalize before constantize so that we make sure
  // that constant dimensions are folded into an alloc. We can simply check for
  // the memref type to find the dynamic allocs.
  ADD_CANONICALIZER_PASS_WITHOUT_OPTION_DEFS;
  pm.nest<func::FuncOp>().addPass(createAutoInferBufferSizePass());
  pm.addPass(createArithToAffineConversionPass());
  pm.nest<func::FuncOp>().addPass(createConstantizeBufferSizePass(
      constantizeBufferSizeOpts(hivmPipelineOptions)));
  pm.nest<func::FuncOp>().addPass(createSetBufferSizePass());
  pm.nest<func::FuncOp>().addPass(createFlattenOpsPass());
  decomposeOption.decomposePhase =
      bishengir::DecomposePhase::AFTER_HIVM_FLATTEN_OPS;
  pm.nest<func::FuncOp>().addPass(
      createHIVMAggregatedDecomposeOpPass(decomposeOption));
  pm.nest<func::FuncOp>().addPass(createReduceRankSubviewPass());
  pm.nest<func::FuncOp>().addPass(createLiftLowestStridePass());
  pm.nest<func::FuncOp>().addPass(createAllocExtraBufferPass());
  if (hacc::utils::isRegBasedArch(hivmPipelineOptions.target)) {
    // make sure no alloc within vf and no value returned by vf,
    // so InferHIVMMemScope can work correctly
    pm.addPass(createOutlineAllocInVFPass());
    pm.addPass(createOutlineCopyInVFPass());
    pm.addPass(bufferization::createDropEquivalentBufferResultsPass());
  }
  // Infer memory scope for newly allocated extra buffer
  pm.addPass(createInferHIVMMemScopePass());
  // Must run before sync passes: rewrites 1-element vector/DMA ops to scalar
  // memref load/store (PIPE_S), which changes their pipe type.
  pm.nest<func::FuncOp>().addPass(createHIVMOptSinglePointPass());
  canonicalizationHIVMPipeline(pm);

  MarkMultiBufferOptions multiBufferOptions;
  multiBufferOptions.enableAuto = hivmPipelineOptions.enableAutoMultiBuffer;
  // Limit auto multi buffer only work for local buffer at this stage
  multiBufferOptions.limitAutoMultiBufferOnlyForLocalBuffer = true;
  multiBufferOptions.limitAutoMultiBufferOfLocalBuffer =
      hivmPipelineOptions.limitAutoMultiBufferOfLocalBuffer;
  multiBufferOptions.limitMixAutoMultiBufferBuffer =
      hivmPipelineOptions.limitAutoMultiBufferBuffer;
  multiBufferOptions.disableMultiBufferOnUB =
      hivmPipelineOptions.disableMultiBufferOnUB;
  multiBufferOptions.enablePreload = hivmPipelineOptions.enablePreload;
  multiBufferOptions.multiBufferMode = hivmPipelineOptions.multibufferMode;
  // Force-disable GM so the local stage does not rematerialize workspace marks.
  multiBufferOptions.gmMultiBufferNum = 1;
  pm.nest<func::FuncOp>().addPass(
      createMarkMultiBufferPass(multiBufferOptions));
  pm.addPass(createMarkBufferPoolPass());
  if (hivmPipelineOptions.enableVFOperandSubstitution) {
    pm.addPass(createVFOperandSubstitutionPass());
  }
  PlanMemoryOptions planMemoryOption;
  planMemoryOption.enableMemoryDisplay =
      hivmPipelineOptions.enableMemoryDisplay ||
      hivmPipelineOptions.enablePrintMemoryAllocatedSize;
  planMemoryOption.simtVFDynamicSize = hivmPipelineOptions.simtVFDynamicSize;
  planMemoryOption.disableTightlyCoupledBufferReuse =
      hivmPipelineOptions.disableTightlyCoupledBufferReuse;
  planMemoryOption.disableVFReachableCheck =
      hivmPipelineOptions.disableVFReachableCheck;
  planMemoryOption.enableTLAmode = hivmPipelineOptions.enableTlaMode;
  planMemoryOption.planMemoryStrategy = hivmPipelineOptions.planMemoryStrategy;
  planMemoryOption.planMemoryUBCopyBankMode =
      hivmPipelineOptions.planMemoryUBCopyBankMode;
  pm.addPass(createPlanMemoryPass(planMemoryOption));
  pm.addPass(createTcbPoolOpInsertionPass());

  // Cross-Core Auto-Sync passes STEP=2
  hivmCrossCoreAutoSyncPipeline(pm, hivmPipelineOptions,
                                CrossCoreAutoSyncMode::CCGSS_STEP_2);

  // Lower hivm ops to loops
  pm.nest<func::FuncOp>().addPass(createHIVMLowerToLoopsPass());
  // TODO: move DecomposeI32ScalarExtOp etc. to interface
  pm.nest<func::FuncOp>().addPass(createHIVMDecomposeOpPass());
  syncBlockLockPipeline(pm, SyncBlockLockPipelinePhase::Prepare);
  pm.addPass(createInferHIVMMemScopePass());
  // Preload code transformation for CV pipelining
  if (hivmPipelineOptions.enablePreload) {
    CreatePreloadOptions preloadOpts;
    preloadOpts.enablePreload = true;
    preloadOpts.workspaceMultiBufferNum =
        hivmPipelineOptions.setWorkspaceMultibuffer;
    pm.addPass(createCreatePreloadPass(preloadOpts));
  }
  pm.addPass(createEnableBufferPoolPass());
  // Intra-Core Auto-Sync passes (Inject-Sync, GSS)
  hivmIntraCoreSyncPipeline(pm, hivmPipelineOptions);
  if (hivmPipelineOptions.enablePreload)
    pm.addPass(createPeelPreloadPass());
  pm.addPass(mlir::createMemrefExtLoweringPass());
  pm.nest<func::FuncOp>().addPass(createEnableMultiBufferPass());
  pm.nest<func::FuncOp>().addPass(createLowerMultiBufferCounterPass());
  pm.nest<func::FuncOp>().addPass(createLiftLowestStridePass());
  canonicalizationHIVMPipeline(pm);
  if (!hivmPipelineOptions.enableDirectHIVMLowering &&
      hacc::utils::isRegBasedArch(hivmPipelineOptions.target)) {
    pm.nest<func::FuncOp>().addPass(arith::createNormalizeArithPass());
    pm.nest<func::FuncOp>().addPass(arith::createLiftArithIndexCastPass());
    pm.nest<func::FuncOp>().addPass(
        vector::createPeelLoopsContainingTransposePass());
    pm.addPass(createCanonicalizerPass());
    pm.nest<func::FuncOp>().addPass(vector::createNormalizeVectorPass());
    pm.nest<func::FuncOp>().addPass(vector::createHoistConstantMasksPass());
    pm.nest<func::FuncOp>().addPass(createCSEPass());
    pm.nest<func::FuncOp>().addPass(createArithVectorMaskAnalysisPass());
  }
}

void buildHIVMTensorOptimizations(
    OpPassManager &pm, const HIVMPipelineOptions &hivmPipelineOptions) {
  registerKernelKindPassesForRegbase();
  if (!(hivmPipelineOptions.enableTritonKernelCompile &&
        hivmPipelineOptions.enableAutoBlockifyLoop))
    pm.nest<func::FuncOp>().addPass(createInitEntryKernelPass());
  pm.nest<func::FuncOp>().addPass(mlir::hivm::createHIVMNormalizeOpsPass());
  hivmPreBufferizationOptimizationPipeline(pm, hivmPipelineOptions);
  // Scalar readback sinking must run before bufferization and GSS so that the
  // sync solver derives V->S flags from the final consumer position.
  pm.nest<func::FuncOp>().addPass(createSinkScalarReadbackPass());
}

void buildLowerHIVMPipelines(OpPassManager &pm,
                             const HIVMPipelineOptions &hivmPipelineOptions) {
  registerKernelKindPassesForRegbase();
  bufferizationPipeline(pm, hivmPipelineOptions);
  pm.addPass(createTensorViewToHIVMConversionPass());
  // Self-gated: only rewrites guards whose get_sub_block_idx carries the
  // partition provenance stamp
  pm.addPass(createSubBlockGuardCleanupPass());
  hivmPostBufferizationOptimizationPipeline(pm, hivmPipelineOptions);
  // Optimizations that relies on scope should be done after this point. Inline
  // all `scope.scope` ops.
  pm.addPass(
      scope::createInlineScopePass(InlineScopeOptions{/*forceInline=*/true}));
  pm.addPass(createInlinerPass());
  pm.addPass(
      bishengir::createInjectIRPass(hivmPipelineOptions.injectIRFromFile));
}

//===----------------------------------------------------------------------===//
// Pipeline registration.
//===----------------------------------------------------------------------===//

void registerLowerHIVMPipelines() {
  PassPipelineRegistration<HIVMPipelineOptions>(
      "lower-hivm-pipeline", "lower hivm pipeline",
      [](OpPassManager &pm, const HIVMPipelineOptions &options) {
        buildHIVMTensorOptimizations(pm, options);
        buildLowerHIVMPipelines(pm, options);
      });
}

} // namespace regbase
} // namespace hivm
} // namespace mlir
