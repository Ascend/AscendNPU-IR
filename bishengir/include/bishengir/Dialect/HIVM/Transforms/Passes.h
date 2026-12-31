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
#ifndef BISHENGIR_DIALECT_HIVM_TRANSFORMS_PASSES_H
#define BISHENGIR_DIALECT_HIVM_TRANSFORMS_PASSES_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"

#include <memory>

/// Defines a scope for reinterpret map pass.
enum class MultiBufferStrategy {
  NO_LIMIT = 0,
  ONLY_CUBE,
  ONLY_VECTOR,
  CUBE_NO_L0C,
};

/// Cube-Vector pipelining mode
enum class CVPipelineMode {
  Off,     // disable CVPipelining
  Unroll,  // standard unroll-mode pipelining
  Skew,    // skew/preload-mode pipelining
  Dynamic, // dynamic mode pipeling (developing)
};

/// CV-pipelining scheduler mode
enum class CVSchedulerMode {
  Default, // default WorklistBuilder-based partitioning
  Sms,     // Swinging Modulo Scheduling stage-level partitioning
};

namespace mlir {

namespace hivm {

enum class SyncMode {
  NORMAL,
  BARRIERALL, // only for debug
};

} // namespace hivm
} // namespace mlir

namespace mlir {
#define GEN_PASS_DECL
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"

namespace hivm {
/// Sink row masks and pair regular and indirect AIV row loads.
std::unique_ptr<Pass>
createOptimizeRowLoadsPass(const OptimizeRowLoadsOptions &options = {});

/// Create a pass to hoist loop-invariant code. Admission is upstream
/// `loop-invariant-code-motion`'s rule, with one restriction: an operation
/// whose result is consumed inside the loop as an `inplace_outs` operand stays
/// in the loop, because that consumer writes the operand's storage.
std::unique_ptr<Pass> createLoopInvariantCodeMotionPass();

/// Create a pass to infer the core type of each function.
std::unique_ptr<Pass>
createInferFuncCoreTypePass(const InferFuncCoreTypeOptions &options = {});

/// Create a pass to convert ops from other dialects to HIVM Ops.
std::unique_ptr<Pass> createConvertToHIVMOpPass();

/// Create a pass to enable HIVMC version-compatible IR print.
std::unique_ptr<Pass> createEnableHIVMCCompatiblePrintPass();

/// Create a pass to normalize hivm ops.
std::unique_ptr<Pass> createHIVMNormalizeOpsPass();

/// Create a pass to fold vtranspose into matmul transpose flags.
std::unique_ptr<Pass> createFoldTransposeIntoMatmulPass();

/// Create a pass to normalize hivm matmul op.
std::unique_ptr<Pass> createNormalizeMatmulPass();

std::unique_ptr<Pass> createMarkMatmulRowCollapsesPass();

/// Create a pass to normalize hivm bitwise select op.
std::unique_ptr<Pass> createNormalizeBitwiseSelectPass();

/// Create a pass to convert args of global kernel function to HIVM Ops.
std::unique_ptr<Pass> createTritonGlobalKernelArgsToHIVMOpPass();

/// Create a pass to infer, propagate, and add memory scope information to
/// HIVM Ops.
std::unique_ptr<Pass> createInferHIVMMemScopePass();

/// Creates an operation pass to convert `memref.AllocOp` with non-global
/// memory space to `memref.AllocaOp`.
std::unique_ptr<Pass> createAllocToAllocaPass();

/// Create a pass to output clones to different empty tensors based on hivmOp.
std::unique_ptr<Pass> createCloneTensorEmptyPass();

/// Create a pass to infer data layout information for HIVM Ops.
std::unique_ptr<Pass>
createInferHIVMDataLayoutPass(const InferHIVMDataLayoutOptions &options = {});

std::unique_ptr<Pass> createMaterializeL12L0LayoutPass();

/// Create a pass to infer vf mode for HIVM Ops.
std::unique_ptr<Pass> createInferVFModePass();

/// Create a pass to mark multi buffer for HIVM Ops.
/// If options is {}, enableAuto is false as default.
/// Workspace marking is disabled when gm count is 1 (legacy:
/// 'limitAutoMultiBufferOnlyForLocalBuffer', or --multibuffer-mode gm=1).
std::unique_ptr<Pass>
createMarkMultiBufferPass(const MarkMultiBufferOptions &options = {});

/// Create a pass to enable multi buffer.
std::unique_ptr<Pass> createEnableMultiBufferPass();

/// Separate Cube GM loads and assign their preload stages.
std::unique_ptr<Pass> createSeparateLoadComputePass();

/// Mark shared local buffer capacity for separated loads.
std::unique_ptr<Pass> createMarkBufferPoolPass();

/// Materialize independent load submission and explicit access slots.
std::unique_ptr<Pass> createEnableBufferPoolPass();

/// Create a pass to add FFTS (arg0) to every SyncBlockSetOp
std::unique_ptr<Pass> createAddFFTSToSyncBlockSetOpPass();

/// Create a pass to lower multi-buffer counter anchors.
std::unique_ptr<Pass> createLowerMultiBufferCounterPass();

/// Create a pass to plan memory.
std::unique_ptr<Pass>
createPlanMemoryPass(const PlanMemoryOptions &planMemoryOption = {});

/// Insert pool operations for a successful TCB memory-planning fallback.
std::unique_ptr<Pass> createTcbPoolOpInsertionPass();

/// Create a pass to inject sync
std::unique_ptr<Pass>
createInjectSyncPass(const InjectSyncOptions &options = {});

/// Create a pass to graph sync solver.
std::unique_ptr<Pass>
createGraphSyncSolverPass(const GraphSyncSolverOptions &options = {});

/// Create a pass to auto-inject GET_BUF/RLS_BUF buffer-sync brackets.
std::unique_ptr<Pass>
createBufIntraCoreGSSPass(const BufIntraCoreGSSOptions &options = {});

/// Create a pass to test the buffer sync solver on generated kernels.
std::unique_ptr<Pass> createBufIntraCoreGSSTesterPass();

/// Create a pass to cross-core graph-sync-solver.
std::unique_ptr<Pass>
createCrossCoreGSSPass(const CrossCoreGSSOptions &options = {});

// Create a pass to run delayed cross-core GSS driven by anchors.
std::unique_ptr<Pass>
createDelayedCrossCoreGSSPass(const DelayedCrossCoreGSSOptions &options = {});

// Create a pass to insert anchor operations and backup mixed kernels.
std::unique_ptr<Pass> createInsertAnchorsAndBackupPass(
    const InsertAnchorsAndBackupOptions &options = {});

/// Create a pass to inject block sync
std::unique_ptr<Pass>
createInjectBlockSyncPass(const InjectBlockSyncOptions &options = {});

/// create a pass to decompose
std::unique_ptr<Pass> createHIVMDecomposeOpPass();

/// create a pass to decompose after alignment pipeline
std::unique_ptr<Pass> createHIVMAggregatedDecomposeOpPass(
    const HIVMAggregatedDecomposeOpOptions &options = {});

/// Guard store alignment copies after flattening and before memory planning.
std::unique_ptr<Pass> createHIVMGuardStoreAlignmentPass();

/// create a pass to lower hivm ops to loops
std::unique_ptr<Pass> createHIVMLowerToLoopsPass();

/// create a pass to opt uncontinuous access to deinterleave
std::unique_ptr<Pass> createHIVMRecognizeDeinterleaveOpPass();

/// create a pass to construct 32B-aligned view for ub->gm store
std::unique_ptr<Pass> createHIVMRecognizeDisContinuousStorePass();

/// create a pass to opt single point operation
std::unique_ptr<Pass> createHIVMOptSinglePointPass();

/// Create a pass to constantize buffers with dynamic sizes.
std::unique_ptr<Pass> createConstantizeBufferSizePass(
    const ConstantizeBufferSizeOptions &options = {});

/// Create a pass to allocate extra buffer
std::unique_ptr<Pass> createAllocExtraBufferPass();

/// Create a pass to outline memref.alloc with static shape in VF
std::unique_ptr<Pass> createOutlineAllocInVFPass();

/// Create a pass to outline hivm.load in VF by rewriting it to hivm.copy.
std::unique_ptr<Pass> createOutlineCopyInVFPass();

/// Create a pass that promotes temporary tensor buffers inside vector
/// functions into enclosing loop iter_args.
std::unique_ptr<Pass> createNormalizeTmpBufferInVfPass();

/// Convert memref.copy to hivm.hir.copy and reject copies in AIC and vector
/// functions.
std::unique_ptr<Pass> createConvertAndVerifyCopyPass();

/// Create a pass to rewrite bufferization.alloc_tensor(copy...) into a
/// bufferization.alloc_tensor + hivm.hir.copy pair.
std::unique_ptr<Pass> createDecomposeAllocTensorCopyPass();

/// Create a pass to remove unnecessary buffer address return
std::unique_ptr<Pass> createHIVMOptFuncOutputPass();

/// Create a pass to infer task type
std::unique_ptr<Pass> createInsertInferTaskTypeFuncPass();

/// Create a pass to insert infer-vf-mode callback func for host.
std::unique_ptr<Pass> createInsertInferVFModeFuncPass();

// Create a pass to split davinci aicore and aivector kernel
std::unique_ptr<Pass> createSplitMixKernelPass();

// Create a pass to merge scopes sharing identical preload_num within parent op
std::unique_ptr<Pass> createMergeSamePreloadScopesPass(
    const MergeSamePreloadScopesOptions &options = {});

// Post-CVPipelining sink of exclusive dest/src clusters, unused-CUBE
// load/VF/copy chains, and mb=1 preload-local allocs. No-op after SplitMix.
std::unique_ptr<Pass> createSinkExclusivePreloadWorkPass(
    const SinkExclusivePreloadWorkOptions &options = {});

// Prefetch MMAD operand preparation outside pipeline scopes before SplitMix.
std::unique_ptr<Pass> createPrefetchMmadInputsPass();

// After CVPipelining and before MarkMultiBuffer: reposition ops between
// preload scopes and inside a scope. Does not sink mb=1 allocs. Registered
// kernels only unless bypassed.
std::unique_ptr<Pass> createRepositionPreloadWorkPass(
    const RepositionPreloadWorkOptions &options = {});

// Create a pass to split mixed-core scf.if ops into per-core if chains
// (Ascend950 / RegBase). Intended to run before SplitMixKernel.
std::unique_ptr<Pass> createSplitMixedIfConditionalsPass();

// Create a pass to mark L1/UB allocs with the tightly-coupled-buffer attribute
// before SplitMixKernel clones the MIX function.
std::unique_ptr<Pass> createMarkTightlyCoupledBufferPass();
std::unique_ptr<Pass> createMarkTightlyCoupledBufferPass(
    const MarkTightlyCoupledBufferOptions &options);

// Create a pass to hoist yielded tightly-coupled allocs out of inner regions so
// the AIC/AIV multi-buffer anchor stays consistent after SplitMixKernel.
std::unique_ptr<Pass> createHoistTightlyCoupledAllocPass();

// Create a pass to mark scalar operations with core-type attribute.
std::unique_ptr<Pass>
createMarkRealCoreTypePass(const MarkRealCoreTypeOptions &options = {});

// Aiv substitute for hivm-mark-real-core-type. The mix path clones the
// module and splits it to learn CUBE vs VECTOR. Pure AIV has no cube side,
// so this stamps VECTOR on the same scalar-pipe ops, or removes those attrs
// when the skipped pass is the cleanup invocation.
LogicalResult substituteMarkRealCoreType(Operation *op, const Pass &pass);

// Create a pass to run the HIVM canonicalization pass pipeline on a function.
std::unique_ptr<Pass> createHIVMCanonicalizationPipelinePass();

// Create a pass to infer buffer size upper bounds from slice chains. Must
// run before createSetBufferSizePass, which consumes the inserted marks.
std::unique_ptr<Pass> createInferBufferSizeFromSlicePass();

std::unique_ptr<Pass> createPromoteL1GatherPass();

// Create a pass to set buffer size
std::unique_ptr<Pass> createSetBufferSizePass();

// Create a pass to map forall to hivm blocks.
std::unique_ptr<Pass> createHIVMMapForallToBlocksPass();

// Create a pass to flatten HIVM ops.
std::unique_ptr<Pass> createFlattenOpsPass();

// Create a pass to align alloc size for some HIVM ops that
// has to access aligned size.
std::unique_ptr<Pass> createAlignAllocSizePass();

// Create a pass to pre-analyze which allocs must skip stride alignment
// (e.g., DMA-loaded buffers that will be vload'd in VFs).
std::unique_ptr<Pass> createPreMarkStrideAlignPass();

// Create a pass to annoate storage_align marks for HIVM ops.
std::unique_ptr<Pass> createPreMarkStrideAlignPass();

std::unique_ptr<Pass> createMarkStrideAlignPass();

// Create a pass to reallocate memrefs according to storage_align marks
std::unique_ptr<Pass> createEnableStrideAlignPass();

// Create a pass to lift the lowest stride of operands
std::unique_ptr<Pass> createLiftLowestStridePass();

// Create a pass to inline OTF broadcast
std::unique_ptr<Pass> createInlineOTFBroadcastPass();

// Create a pass to inline Copied load
std::unique_ptr<Pass> createInlineLoadCopyPass();

// Create a pass to reduce the rank using subview
std::unique_ptr<Pass> createReduceRankSubviewPass();

// Create a pass to init entry kernel
std::unique_ptr<Pass> createInitEntryKernelPass();

// Create a pass to insert fixpipe ops.
std::unique_ptr<Pass> createInsertFixpipePass();

// Create a pass to sink a vtranspose onto an absorbable fixpipe.
std::unique_ptr<Pass> createOptimizeTransposePlacementPass();

// Create a pass to inline ops into fixpipe.
std::unique_ptr<Pass>
createInlineFixpipePass(const InlineFixpipeOptions &options = {});

// Create a pass to tile batch matmul into loop
std::unique_ptr<Pass>
createTileBatchMMIntoLoopPass(const TileBatchMMIntoLoopOptions &options = {});

// Create a pass to lift zero rank
std::unique_ptr<Pass> createLiftZeroRankPass();

// Create a pass to insert load/store op for mix cv function.
std::unique_ptr<Pass> createInsertLoadStoreForMixCVPass(
    const InsertLoadStoreForMixCVOptions &options = {});

// Aiv substitute for hivm-insert-load-store-for-mix-cv. The mix path
// inserts cube/vector boundary copies. Pure AIV still needs the VECTOR
// core type that pass would have written, without those copies.
LogicalResult substituteInsertLoadStoreForMixCV(Operation *op,
                                                const Pass &pass);

std::unique_ptr<Pass> createInsertLoadStoreForScalarPass();

// Create a pass to insert cv tight coupled buffer for mix cv function.
std::unique_ptr<Pass> createInsertCVTightCoupledBufferPass(
    const InsertCVTightCoupledBufferOptions &options = {});

// Create a pass to insert infer-workspace callback func for host
std::unique_ptr<Pass> createInsertInferWorkSpaceSizeFuncPass();

// Create a pass to bind func augument with hacc.workspace to AllocWorkspaceOp
std::unique_ptr<Pass>
createBindWorkSpaceArgPass(const BindWorkSpaceArgOptions &options = {});

// Create a pass to bind func augument with hacc.syncblocklock to
// CreateSyncBlockLockOp.
std::unique_ptr<Pass> createBindSyncBlockLockArgPass();

// Hoist syncblock lock and unlock operation to the parent region if it
// is in the scf.for or scf.while
std::unique_ptr<Pass> createSyncBlockHoistingPass();

// Create a pass to insert infer-sync-block-lock-num and
// infer-sync-block-lock-init callback func for host.
std::unique_ptr<Pass> createInsertInferSyncBlockLockNumAndInitFuncPass();

// Create a pass to lower CreateSyncBlockLockOp.
std::unique_ptr<Pass> createSyncBlockLockLoweringPass();

// Create a pass to insert FreeLockVarOp before return to prevent
// deadlock when control flow skips sync_block_lock/unlock.
std::unique_ptr<Pass> createInsertFreeLockVarBeforeReturnPass();

// Create a pass to auto infer buffer size by inserting Annotation MarkOp
std::unique_ptr<Pass> createAutoInferBufferSizePass();

// Create a pass to insert workspace for mix cv function.
std::unique_ptr<Pass> createInsertWorkSpaceForMixCVPass();

/// Create a pass to Inline Load and Store operation on the fly.
std::unique_ptr<Pass> createHIVMInlineOTFLoadStorePass();

/// Create a pass to reuse a VF input buffer for its output
std::unique_ptr<Pass> createVFOperandSubstitutionPass();

/// Create a pass to analyze arith/vector mask
std::unique_ptr<Pass> createArithVectorMaskAnalysisPass();

// Create a pass to annotate alias info within VF.
std::unique_ptr<Pass> createAnnotateVFAliasPass();

/// Create a pass to tile and bind sub block for mix cv function.
std::unique_ptr<Pass>
createTileAndBindSubBlockPass(const TileAndBindSubBlockOptions &options = {});

/// Create the self-gated operand-parallel sub-block pass.
std::unique_ptr<Pass> createPartitionAndBindSubBlockPass(
    const PartitionAndBindSubBlockOptions &options = {});

/// Create the post-bufferization pass that cleans up operand-parallel sub-block
/// guards.
std::unique_ptr<Pass> createSubBlockGuardCleanupPass();

/// Create a pass to bubble up extract slice for hivm ops.
std::unique_ptr<Pass> createHIVMBubbleUpExtractSlicePass(
    const HIVMBubbleUpExtractSliceOptions &options = {});

/// Create the tensor-level HIVM vectorization pass.
std::unique_ptr<Pass> createHIVMVectorizePass();
std::unique_ptr<Pass> createHIVMVectorizePhasePass(llvm::StringRef phase);

// Create a pass to insert init and finish for debug.
std::unique_ptr<Pass> createInsertInitAndFinishForDebugPass();

// Create a pass to mark scalar and structured loads that need to disable
// dcache.
std::unique_ptr<Pass> createMarkDisableLoadPass();

/// Finalize Proton boundaries on the per-core IR.
std::unique_ptr<Pass> createFinalizeProtonScopesPass();

/// Create a pass to mark sync_block_lock/sync_block_unlock with
/// sync_block_lock_with_subblock tag when not inside limit_sub_block_id0 if in
/// mix module.
std::unique_ptr<Pass> createMarkSyncBlockLockWithSubblockPass();

// Create a pass to insert nz2nd for debug.
std::unique_ptr<Pass> createInsertNZ2NDForDebugPass();

// Create a pass to insert l12ub for debug.
std::unique_ptr<Pass> createInsertL12UBForDebugPass();

/// Create a pass to loop on blocks when logical blocknum is larger than
/// physical one
std::unique_ptr<Pass> createAutoBlockifyParallelLoopPass();
std::unique_ptr<Pass>
createAutoBlockifyParallelLoopPass(bool enableContinuousBinding);

// Create CV pipelining pass
std::unique_ptr<Pass>
createCVPipeliningPass(const CVPipeliningOptions &options = {});

// Create Normalize Workspace Store pass for CV pipelining v2
std::unique_ptr<Pass> createNormalizeWorkspaceStorePass();

// Create Outline CV Scopes pass for CV pipelining v2
std::unique_ptr<Pass> createOutlineCVScopesPass();

// Create Merge CV Scopes pass for CV pipelining v2
std::unique_ptr<Pass> createMergeCVScopesPass();

// Create Intra Stage Scheduling pass for CV pipelining v2
std::unique_ptr<Pass> createIntraStageSchedulingPass();

// Create a CV Pipelining Staging pass
std::unique_ptr<Pass>
createPipelineStagingPass(const PipelineStagingOptions &options = {});

/// Reload GM tensors in their consuming PipelineV2 preload stages.
std::unique_ptr<Pass> createCVLazyLoadPass();

/// Clone functions before OutlineCVScopes so preload can be rolled back.
std::unique_ptr<Pass> createSaveCVPipelineSnapshotPass();

/// Reject a loop whose only top-level scope is a merged CV scope.
std::unique_ptr<Pass> createGuardCVPipelineEligibilityPass();

/// Restore or inline PipelineV2 when the cross-scope UB estimate exceeds
/// budget.
std::unique_ptr<Pass>
createGuardCVPipelineUBPass(const GuardCVPipelineUBOptions &options = {});

/// Delete the private clones created by SaveCVPipelineSnapshot.
std::unique_ptr<Pass> createEraseCVPipelineSnapshotsPass();

/// Wrap scopes belonging to the same PipelineV2 preload stage.
std::unique_ptr<Pass> createWrapCVPreloadScopesPass();

// Create a pass to compose expands and collapses ops
std::unique_ptr<Pass> createComposeCollapseExpandPass();

// Create a pass to infer simt vf func args memory effect.
std::unique_ptr<Pass> createInferSimtVFMemEffectPass();

// Create a pass to infer simt vf func args memory scope hints.
std::unique_ptr<Pass> createInferSimtVFMemScopeHintPass();

// Create a pass to materialize explicit memory scopes inside split simt
// modules.
std::unique_ptr<Pass> createMaterializeSimtVFMemScopePass();

// Create a pass to serially split oversized SIMT VF tiles.
std::unique_ptr<Pass>
createSIMTVFSubTilingPass(const SIMTVFSubTilingOptions &options = {});

// Split simt module for every simt vf
std::unique_ptr<Pass> createSplitSimtModulePass();

// Mark SIMT scopes no_inline so inline-scope keeps them outlined
std::unique_ptr<Pass> createMarkSimtScopeNoInlinePass();

// Inline vf-scope regions nested within preload scopes
std::unique_ptr<Pass> createInlineVFScopePass();

std::unique_ptr<Pass> createInsertAllocBasePlaceholderPass();
std::unique_ptr<Pass> createWriteBackSharedPass();

/// Create a pass to tile cube and vector loop on local buffer.
std::unique_ptr<Pass>
createTileCubeVectorLoopPass(const TileCubeVectorLoopOptions &options = {});

/// Create a pass to generate copy for reassociative reshape that might be
/// non-contiguous.
std::unique_ptr<Pass> createNonContiguousReshapeToCopyPass();

std::unique_ptr<Pass> createSinkOpToConsumerInLoopPass();

/// Create a pass to sink scalar readback chains to their consumers.
std::unique_ptr<Pass> createSinkScalarReadbackPass();

// Create a pass to flatten nested moduleOp
std::unique_ptr<Pass> createFlattenModulePass();

std::unique_ptr<Pass> createPropagateConvertLayoutPass(
    const PropagateConvertLayoutOptions &options = {});

// Legalize bool value used in simt vf
std::unique_ptr<Pass> createLegalizeBoolForSimtVFPass();

// Create a pass to insert memory semantic for simt vf.
std::unique_ptr<Pass> createInsertMemSemanticForSimtVFPass();

/// Create a pass to insert convert layout operations for matmul ops
std::unique_ptr<Pass> createInsertConvertLayoutPass();

std::unique_ptr<Pass> createConvertLayoutToTransposePass();

std::unique_ptr<Pass> createCombineOptimizedConvertLayoutPass();

/// Create a pass to normalize conv1d operation.
std::unique_ptr<Pass> createNormalizeConvOpsPass();

/// Prepare storage versions for iteration-local preload buffers.
std::unique_ptr<Pass> createMarkPreloadBuffersPass();

/// Propagate the function-level pre-allocation policy to MTE2 DMA ops.
std::unique_ptr<Pass> createMarkPreAllocationPass();
std::unique_ptr<Pass> createMarkPreAllocationPass(bool enablePreAllocation);

/// Create a pass to create preload for CV pipelining
std::unique_ptr<Pass>
createCreatePreloadPass(const CreatePreloadOptions &options = {});

/// Peel preload prologue/epilogue after GraphSyncSolver.
std::unique_ptr<Pass> createPeelPreloadPass();

/// Create a pass to remove HIVM data layout annotation.
std::unique_ptr<Pass> createRemoveHIVMDataLayoutAnnotationPass();

/// Create a pass to remove redundant copy ops in VF functions.
std::unique_ptr<Pass> createRemoveCopyOpsPass();

/// Create a pass to fuse linalg.transpose into hivm.hir.load via DMA
/// on-the-fly transpose.
std::unique_ptr<Pass> createFuseTransposeIntoLoadPass();

/// Fuse supported independent operations into A6 loads.
std::unique_ptr<Pass> createFuseOpIntoLoadPass();

//===----------------------------------------------------------------------===//
// V2 pipeline passes (see Passes.td)
//===----------------------------------------------------------------------===//

std::unique_ptr<Pass> createV2SplitKernelPass();
std::unique_ptr<Pass>
createV2VerifyStagePass(const V2VerifyStageOptions &options = {});

/// Build and preserve `ModuleTargetAnalysis` for the current pipeline anchor.
std::unique_ptr<Pass> createCacheModuleTargetPass();

/// Check registered HIVM capability patterns immediately before
/// convert-hivm-to-std. `strict` accepts only native.
std::unique_ptr<Pass> createVerifyCapabilityPass();

// Create a pass that claims UB allocations to the BMU ring allocator
std::unique_ptr<Pass> createBmuPlanPass();

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

/// Generate the code for registering passes.
#define GEN_PASS_REGISTRATION
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"

} // namespace hivm
} // namespace mlir

#endif // BISHENGIR_DIALECT_HIVM_TRANSFORMS_PASSES_H
