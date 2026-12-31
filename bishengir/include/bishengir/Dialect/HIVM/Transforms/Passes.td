//===- Passes.td - HIVM pass definition file ---------------*- tablegen -*-===//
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

#ifndef BISHENGIR_DIALECT_HIVM_TRANSFORMS_PASSES_TD
#define BISHENGIR_DIALECT_HIVM_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"
include "bishengir/Dialect/HIVM/Transforms/HIVMPass.td"

def PromoteL1Gather : HIVMPass<"hivm-promote-l1-gather", "func::FuncOp"> {
  let summary = "Promote explicitly hinted row gathers consumed by matmul to L1";
  let constructor = "mlir::hivm::createPromoteL1GatherPass()";
  let dependentDialects = ["annotation::AnnotationDialect", "arith::ArithDialect",
    "bufferization::BufferizationDialect", "hivm::HIVMDialect",
    "memref::MemRefDialect", "scf::SCFDialect", "tensor::TensorDialect",
    "affine::AffineDialect"];
}

def OptimizeRowLoads : HIVMPass<"hivm-optimize-row-loads", "func::FuncOp",
                                  [MixKernel, PureAivKernel]> {
  let summary = "Sink row masks and pair adjacent scalar row loads";
  let constructor = "mlir::hivm::createOptimizeRowLoadsPass()";
  let options = [
    Option<"enabled", "enabled", "bool", "true",
           "Enable scalar row DMA optimization">,
    Option<"fallbackLoop", "fallback-loop", "bool", "false",
           "Emit the paired-row fallback as a nested two-lane parallel loop">
  ];
  let dependentDialects = ["affine::AffineDialect", "arith::ArithDialect",
                           "hivm::HIVMDialect", "memref::MemRefDialect",
                           "scf::SCFDialect", "tensor::TensorDialect"];
}

def HIVMLoopInvariantCodeMotion
    : HIVMPass<"hivm-loop-invariant-code-motion", "func::FuncOp"> {
  let summary = "MLIR's LICM, holding inplace_outs producers in their loop";
  let description = [{
    This pass uses MLIR's `loop-invariant-code-motion` pass as its base.

    Admission is upstream's rule verbatim -- an operation is hoisted when
    `isMemoryEffectFree(op)` and `isSpeculatable(op)` both hold -- with one
    extra rejection: an operation whose result is consumed inside the loop as
    an `inplace_outs` operand stays in the loop.

    The restriction is needed because upstream decides hoistability from the
    candidate operation alone and never consults its users. A `hivm.hir.custom`
    declaring `inplace_outs` writes the storage behind its bound input operand,
    so it reports a Write and is never hoisted itself; but nothing in its
    effects says anything about whatever produced that operand's value, so the
    producer is still hoisted. One buffer would then serve every iteration and
    iteration N+1 would overwrite the result iteration N still owns, producing a
    wrong numeric result with no diagnostic.

    Because the pass only ever rejects candidates, it is a strict subset of
    `loop-invariant-code-motion`: it hoists strictly fewer operations, never
    more. Anything it hoists was already hoisted upstream, so no extra masking
    or guard is required when the loop body does not execute.
  }];
  let constructor = "mlir::hivm::createLoopInvariantCodeMotionPass()";
  let dependentDialects = ["hivm::HIVMDialect"];
}

def InferFuncCoreType : HIVMPass<"hivm-infer-func-core-type", "ModuleOp"> {
  let summary = "Infer the core type of each function";
  let constructor = "mlir::hivm::createInferFuncCoreTypePass()";
  let options = [
    Option<"resolveOpPlacement", "resolve-op-placement", "bool", "true",
           "Resolve flexible operation placement after classifying functions">
  ];
  let dependentDialects = ["hivm::HIVMDialect", ];
}

def ConvertToHIVMOp
    : HIVMPass<"convert-to-hivm-op", AnyOp, AllKernelKinds, true> {
  // Last step of the HFusion/tensor/triton lowering into HIVM. Re-infer
  // function core types once those HIVM ops exist.
  let summary = "Convert Ops from other dialects to HIVM Ops";
  let constructor = "mlir::hivm::createConvertToHIVMOpPass()";
  let dependentDialects = ["arith::ArithDialect", "hivm::HIVMDialect",
                           "tensor::TensorDialect",
  ];
}

def EnableHIVMCCompatiblePrint : HIVMPass<"enable-hivmc-compatible-print"> {
  let summary = "Enable HIVMC version-compatible IR print";
  let description = [{
    Once HIVMC version-compatible IR print is enabled,
    Operation::print(OpAsmPrinter) function will read the hivmc version attribute from moduleOp.
    The corresponding hivmc version-compatible MLIR will be printed.
  }];
  let constructor = "mlir::hivm::createEnableHIVMCCompatiblePrintPass()";
  let dependentDialects = ["hivm::HIVMDialect"];
}

// Runs as a pair with NormalizeMatmul, which only applies to mix and pure AIC
// kernels: folding vtranspose into the a_transpose/b_transpose flags produces
// the `fractal_vtranspose_folded` / `dot_pad_only_k` hints that NormalizeMatmul
// consumes. Keep the kernel kinds in sync so a pure-AIV kernel does not fold
// transposes that nothing downstream would read.
def FoldTransposeIntoMatmul
    : HIVMPass<"hivm-fold-transpose-into-matmul", "func::FuncOp",
               [MixKernel, PureAicKernel]> {
  let summary = "Fold vtranspose into matmul transpose flags";
  let constructor = "mlir::hivm::createFoldTransposeIntoMatmulPass()";
  let dependentDialects = ["hivm::HIVMDialect"];
}

def NormalizeMatmul
    : HIVMPass<"hivm-normalize-matmul", AnyOp, [MixKernel, PureAicKernel]> {
  let summary = "Normalize hivm matmul op";
  let constructor = "mlir::hivm::createNormalizeMatmulPass()";
  let dependentDialects = ["arith::ArithDialect", "hivm::HIVMDialect",
                           "tensor::TensorDialect",
  ];
}

def MarkMatmulRowCollapses
    : HIVMPass<"hivm-mark-matmul-row-collapses", "func::FuncOp",
               [MixKernel, PureAicKernel]> {
  let summary = "Mark matrix row collapses that must precede NZ conversion";
  let description = [{
    On memory-based targets, annotate static 3D-to-2D row collapses feeding
    MMAD with maybeUnCollapsibleReshape. Run after reshape propagation and
    matmul normalization, before Cube/Vector load-store insertion, so the
    rows are merged in ND before the complete matrix is converted to NZ.
    Dynamic tensor shapes and unit-dimension removal are left unchanged.
  }];
  let constructor = "mlir::hivm::createMarkMatmulRowCollapsesPass()";
  let dependentDialects = ["annotation::AnnotationDialect"];
}

def NormalizeConvOps
    : HIVMPass<"hivm-normalize-convops", AnyOp, [MixKernel, PureAicKernel]> {
  let summary = "Normalize hivm conv op";
  let constructor = "mlir::hivm::createNormalizeConvOpsPass()";
  let dependentDialects = ["arith::ArithDialect", "hivm::HIVMDialect",
                           "tensor::TensorDialect",
                           "annotation::AnnotationDialect",
                           "bufferization::BufferizationDialect",
                           "memref::MemRefDialect",
  ];
}

def NormalizeBitwiseSelect : HIVMPass<"hivm-normalize-bitwise-select"> {
  let summary = "Normalize hivm bitwise select op";
  let constructor = "mlir::hivm::createNormalizeBitwiseSelectPass()";
  let dependentDialects = ["arith::ArithDialect", "hivm::HIVMDialect",
                           "tensor::TensorDialect",
  ];
}

def HIVMNormalize : HIVMPass<"hivm-normalize-ops", "func::FuncOp"> {
  let summary = "Normalize HIVM";
  let constructor = "mlir::hivm::createHIVMNormalizeOpsPass()";
  let dependentDialects = ["annotation::AnnotationDialect",
                           "arith::ArithDialect", "hivm::HIVMDialect",
                           "tensor::TensorDialect",
                           "bufferization::BufferizationDialect",
                           "memref::MemRefDialect", "scope::ScopeDialect",
  ];
  let options = [Option<
      "enableHighPrecision", "enable-high-precision", "bool",
      /*default=*/"true",
      "Enable high precision calculation for sin/cos in HIVM.">];
}

def TritonGlobalKernelArgsToHIVMOp
    : HIVMPass<"triton-global-kernel-args-to-hivm-op", "func::FuncOp"> {
  let summary = "Convert triton global kernel args to hivm op";
  let constructor = "mlir::hivm::createTritonGlobalKernelArgsToHIVMOpPass()";
  let dependentDialects = ["hivm::HIVMDialect", "hacc::HACCDialect",
                           "annotation::AnnotationDialect"];
}

def InferHIVMMemScope : HIVMPass<"hivm-infer-mem-scope"> {
  let summary = "Infer memory scope for HIVM Ops";
  let constructor = "mlir::hivm::createInferHIVMMemScopePass()";
  let dependentDialects = ["hivm::HIVMDialect", "memref::MemRefDialect", ];
}

def MarkMultiBuffer : HIVMPass<"hivm-mark-multi-buffer", "func::FuncOp"> {
  let summary = "Mark multi buffer for HIVM Ops";
  let description = [{
    This pass mark multi buffer for hivm ops if the option enable-auto is true.
    Per-level counts come from --multibuffer-mode or the legacy limit-* flags.
    Count 1 disables that memory space; count 0 is illegal.
    If enable-auto is false, do nothing (preload marks may still run).
  }];

  let constructor = "mlir::hivm::createMarkMultiBufferPass()";
  let dependentDialects = ["hivm::HIVMDialect", "annotation::AnnotationDialect",
  ];
  let options =
      [Option<"enableAuto", "enable-auto", "bool",
              /*default=*/"false", "Mark multi buffer automatically.">,
       Option<"limitAutoMultiBufferOnlyForLocalBuffer",
              "limit-auto-multi-buffer-only-for-local-buffer", "bool",
              /*default=*/"false", "Disable multi-buffer mark on workspace">,
       Option<"limitAutoMultiBufferOfLocalBuffer",
              "limit-auto-multi-buffer-of-local-buffer", "MultiBufferStrategy",
              /*default*/ "MultiBufferStrategy::CUBE_NO_L0C",
              "Limit local buffer auto multi buffer", [{::llvm::cl::values(
               clEnumValN(MultiBufferStrategy::NO_LIMIT, "no-limit",
                          "no limit for local multi buffer"),
               clEnumValN(MultiBufferStrategy::ONLY_CUBE, "only-cube",
                          "only cube for local multi buffer"),
               clEnumValN(MultiBufferStrategy::ONLY_VECTOR, "only-vector",
                          "only vector for local multi buffer"),
               clEnumValN(MultiBufferStrategy::CUBE_NO_L0C, "no-l0c",
                          "Disable l0c multi buffer"))}]>,
       Option<"limitMixAutoMultiBufferBuffer",
              "limit-mix-auto-multi-buffer-buffer", "MultiBufferStrategy",
              /*default=*/"MultiBufferStrategy::ONLY_CUBE",
              "Disable multi-buffer-buffer on cube, vector Or no limit",
              [{::llvm::cl::values(
               clEnumValN(MultiBufferStrategy::NO_LIMIT, "no-limit",
                          "no limit for mix auto multi buffer"),
               clEnumValN(MultiBufferStrategy::ONLY_CUBE, "only-cube",
                          "only cube for mix auto multi buffer"),
               clEnumValN(MultiBufferStrategy::ONLY_VECTOR, "only-vector",
                          "only vector for mix auto multi buffer"),
               clEnumValN(MultiBufferStrategy::CUBE_NO_L0C, "no-l0c",
                          "Disable l0c for mix auto multi buffer"))}]>,
       Option<"workspaceMultiBufferNum", "set-workspace-multibuffer",
              "unsigned",
              /*default=*/"4", "Override for multibuffer number for workspace">,
       Option<"disableMultiBufferOnUB", "disable-multi-buffer-on-ub", "bool",
              /*default=*/"false",
              "Skip multi-buffer mark for UB (Vector Load/Store) buffers">,
       Option<"disableMultiBufferOnL0C", "disable-multi-buffer-on-l0c", "bool",
              /*default=*/"false",
              "Skip multi-buffer mark for L0C (Cube accumulator, Fixpipe) "
              "buffers">,
       Option<"disableMultiBufferOnL1", "disable-multi-buffer-on-l1", "bool",
              /*default=*/"false",
              "Skip multi-buffer mark for L1 (cbuf, ND2NZ) buffers">,
       Option<"enablePreload", "enable-preload", "bool",
              /*default=*/"false", "Mark multi buffer for preload.">,
       Option<"multiBufferMode", "multibuffer-mode", "std::string",
              /*default=*/"\"\"",
              "Per-level counts: [(gm, N), (l1, N), (l0c, N), (ub, N)]. "
              "Overrides the legacy limit-* flags when non-empty.">,
       Option<"gmMultiBufferNum", "gm-multi-buffer-num", "unsigned",
              /*default=*/"0",
              "Override GM workspace multi-buffer count. 0 means unset.">,
       Option<"l1MultiBufferNum", "l1-multi-buffer-num", "unsigned",
              /*default=*/"0",
              "Override L1 multi-buffer count. 0 means unset.">,
       Option<"l0cMultiBufferNum", "l0c-multi-buffer-num", "unsigned",
              /*default=*/"0",
              "Override L0C multi-buffer count. 0 means unset.">,
       Option<"ubMultiBufferNum", "ub-multi-buffer-num", "unsigned",
              /*default=*/"0",
              "Override UB multi-buffer count. 0 means unset.">,
  ];
}

def EnableBufferPool : HIVMPass<"hivm-enable-buffer-pool", "ModuleOp"> {
  let summary = "Materialize independent loads and explicit buffer access slots";
  let constructor = "mlir::hivm::createEnableBufferPoolPass()";
  let dependentDialects = ["mlir::hivm::HIVMDialect", "mlir::scf::SCFDialect",
                          "mlir::arith::ArithDialect", "mlir::scope::ScopeDialect",
                          "mlir::annotation::AnnotationDialect"];
}

def MarkBufferPool : HIVMPass<"hivm-mark-buffer-pool", "ModuleOp"> {
  let summary = "Mark shared local buffer pools for independent loads";
  let constructor = "mlir::hivm::createMarkBufferPoolPass()";
  let dependentDialects = ["mlir::hivm::HIVMDialect",
                          "mlir::annotation::AnnotationDialect"];
}

def SeparateLoadCompute
    : HIVMPass<"hivm-separate-load-compute", "ModuleOp"> {
  let summary = "Separate Cube GM loads and assign their preload stages";
  let constructor = "mlir::hivm::createSeparateLoadComputePass()";
  let dependentDialects = ["hivm::HIVMDialect", "scf::SCFDialect",
                           "mlir::scope::ScopeDialect",
                           "annotation::AnnotationDialect",
                           "arith::ArithDialect", "memref::MemRefDialect"];
}

def EnableMultiBuffer : HIVMPass<"hivm-enable-multi-buffer", "func::FuncOp"> {
  let summary = "Enable multi buffer";
  let description = [{
    This pass enable multi buffer for hivm op if the op is marked "hivm.multi_buffer".
  }];

  let constructor = "mlir::hivm::createEnableMultiBufferPass()";
  let dependentDialects = ["mlir::affine::AffineDialect", ];
}

def AddFFTSToSyncBlockSetOp
    : HIVMPass<"hivm-add-ffts-to-syncblocksetop", "func::FuncOp"> {
  let summary = "Add FFTS (arg0) to SyncBlockSetOp";
  let description = [{
    This pass adds FFTS (arg0) to SyncBlockSetOp.
  }];

  let constructor = "mlir::hivm::createAddFFTSToSyncBlockSetOpPass()";
  let dependentDialects = ["hivm::HIVMDialect", ];
}

def LowerMultiBufferCounter
    : HIVMPass<"hivm-lower-multi-buffer-counter", "func::FuncOp"> {
  let summary = "Lower HIVM multi-buffer counter anchors to memref state.";
  let description = [{
    This pass lowers hivm.hir.multi_buffer_counter to the concrete alloca-based
    counter representation used by multi-buffer slot rotation.
  }];

  let constructor = "mlir::hivm::createLowerMultiBufferCounterPass()";
  let dependentDialects = ["arith::ArithDialect", "hivm::HIVMDialect",
                           "memref::MemRefDialect", "scf::SCFDialect",
  ];
}

def AllocToAlloca : HIVMPass<"hivm-memref-alloc-to-alloca"> {
  let summary = "Convert local AllocOp to AllocaOp";
  let description = [{This pass replace all memref.alloc with non -
                      global memory space to memref.alloca.}];
  let constructor = "mlir::hivm::createAllocToAllocaPass()";
  let dependentDialects = ["memref::MemRefDialect"];
}

def CloneTensorEmpty : HIVMPass<"hivm-clone-tensor-empty", "func::FuncOp"> {
  let summary = "Output clones to different empty tensors based on hivmOp.";
  let description = [{This pass clone different tensor.empty to hivmOp output}];
  let constructor = "mlir::hivm::createCloneTensorEmptyPass()";
  let dependentDialects = ["hivm::HIVMDialect", "tensor::TensorDialect"];
}

def InferHIVMDataLayout : HIVMPass<"hivm-infer-data-layout", "func::FuncOp"> {
  let summary = "Infer data layout for HIVM Ops";
  let constructor = "mlir::hivm::createInferHIVMDataLayoutPass()";
  let dependentDialects = ["affine::AffineDialect", "hivm::HIVMDialect",
                           "annotation::AnnotationDialect",
  ];
  let options = [Option<
      "batchMatmul", "batch-matmul", "bool",
      /*default=*/"false",
      "Fold a rank-3 ND2NZ into one MTE2 descriptor and honour an "
      "l2_cache_mode annotation on a matmul operand">];
}

def MaterializeL12L0Layout : HIVMPass<"hivm-materialize-l12l0-layout", "func::FuncOp"> {
  let summary = "Materialize alloc-backed logical l12l0 views";
  let constructor = "mlir::hivm::createMaterializeL12L0LayoutPass()";
  let dependentDialects = ["affine::AffineDialect", "hivm::HIVMDialect",
                           "memref::MemRefDialect"];
}

def InferVFMode : HIVMPass<"hivm-infer-vf-mode", "func::FuncOp"> {
  let summary = "Infer vf mode for Ops";
  let constructor = "mlir::hivm::createInferVFModePass()";
  let dependentDialects = ["hivm::HIVMDialect"];
}

def VFOperandSubstitution
    : HIVMPass<"hivm-vf-operand-substitution", "ModuleOp"> {
  let summary = "Reuse a VF input buffer for its output via callsite operand "
                "substitution";
  let constructor = "mlir::hivm::createVFOperandSubstitutionPass()";
  let dependentDialects = ["arith::ArithDialect", "func::FuncDialect",
                           "memref::MemRefDialect", "hivm::HIVMDialect"];
}

def PlanMemory : HIVMPass<"hivm-plan-memory", "ModuleOp"> {
  let summary = "Plan memory for HIVM Ops";
  let constructor = "mlir::hivm::createPlanMemoryPass()";
  let dependentDialects = ["hivm::HIVMDialect", ];
  let options =
      [Option<"memMode", "mem-plan-mode", "hivm::MemPlanMode",
              "hivm::MemPlanMode::LOCAL_MEM_PLAN",
              "plan mem mode (default is LOCAL_MEM_PLAN)",
              [{::llvm::cl::values(
               clEnumValN(hivm::MemPlanMode::LOCAL_MEM_PLAN, "local-mem-plan",
                          "plan mem mode is for memref.alloc"),
               clEnumValN(
                   hivm::MemPlanMode::GLOBAL_WORKSPACE_PLAN,
                   "global-work-space-plan",
                   "plan mem mode is for memref_ext.alloc_workspace"))}]>,
       Option<"enableGlobalReuse", "enable-global-workspace-reuse", "bool",
              /*default=*/"false",
              "Enable global workspace reuse ,default : false">,
       Option<"enableMemoryDisplay", "enable-memory-display", "bool",
              /*default=*/"false", "Enable memory display, default : false">,
       Option<"restrictInplaceAsISA", "restrict-inplace-as-isa", "bool",
              /*default=*/"false",
              "restrict memory inplace as isa, default : false">,
       Option<"disableTightlyCoupledBufferReuse",
              "disable-tightly-coupled-buffer-reuse", "bool",
              /*default=*/"false",
              "Disable tightly coupled buffer reuse, default : false">,
       Option<"simtVFDynamicSize", "simt-vf-dynamic-size", "int",
              /*default=*/"216",
              "Dynamic ub size(KB) for simt VF, default : 216">,
       Option<"planMemoryStrategy", "plan-memory-strategy",
              "::mlir::hivm::PlanMemoryStrategy",
              "mlir::hivm::PlanMemoryStrategy::DEFAULT",
              "Plan memory strategy for storage entry reorder",
              [{::llvm::cl::values(
               clEnumValN(mlir::hivm::PlanMemoryStrategy::DEFAULT, "default",
                          "keep original storage entry order without sorting"),
               clEnumValN(mlir::hivm::PlanMemoryStrategy::LARGEST_FIRST, "largest-first",
                          "sort storage entries by const bits descending, allocate larger buffer first"))}]>,
       Option<"planMemoryUBCopyBankMode", "plan-memory-ub-copy-bank-mode",
              "::mlir::hivm::PlanMemoryUBCopyBankMode",
              "mlir::hivm::PlanMemoryUBCopyBankMode::OFF",
              "PlanMemory UB-to-UB copy bank conflict avoidance mode",
              [{::llvm::cl::values(
               clEnumValN(mlir::hivm::PlanMemoryUBCopyBankMode::OFF, "off",
                          "Disable bank conflict avoidance"),
               clEnumValN(mlir::hivm::PlanMemoryUBCopyBankMode::PREFER, "prefer",
                          "Avoid bank conflicts when possible"),
               clEnumValN(mlir::hivm::PlanMemoryUBCopyBankMode::REQUIRE,
                          "require",
                          "Require bank constraints visible during planning"))}]>,
       Option<"disableVFReachableCheck", "disable-vf-reachable-check", "bool",
              /*default=*/"false",
              "Disable VF reachable check, default : false">,
       Option<"enableTLAmode", "enable-tla-mode", "bool",
              /*default=*/"false",
              "Enable TLA mode and plan memory only once, default : false">,
  ];
}

def TcbPoolOpInsertion : HIVMPass<"hivm-tcb-pool-op-insertion", "ModuleOp"> {
  let summary = "Insert TCB pool operations after memory planning";
  let constructor = "mlir::hivm::createTcbPoolOpInsertionPass()";
  let dependentDialects = ["hivm::HIVMDialect", "arith::ArithDialect",
                           "scf::SCFDialect", "memref::MemRefDialect"];
}

def InjectSync : HIVMPass<"hivm-inject-sync", "func::FuncOp"> {
  let summary = "auto inject sync ";
  let constructor = "mlir::hivm::createInjectSyncPass()";
  let dependentDialects = ["affine::AffineDialect", "arith::ArithDialect",
                           "hivm::HIVMDialect", "memref::MemRefDialect"];
  let options = [Option<"syncMode", "sync-mode", "hivm::SyncMode",
                        "hivm::SyncMode::NORMAL",
                        "injetc sync mode (default is inject normal)",
                        [{::llvm::cl::values(
               clEnumValN(
                   hivm::SyncMode::BARRIERALL, "barrier-all",
                   "inject sync mode is inject pipe all, only for debug"),
               clEnumValN(hivm::SyncMode::NORMAL, "normal",
                          "inject sync mode is inject sync"))}]>,
                 Option<"enableUnitFlag", "enable-unit-flag", "bool",
                        /*default=*/"false",
                        "Enable unit-flag modes for synchronization">,
                 Option<"assumeAliveLoops", "assume-alive-loops", "bool",
                        /*default=*/"false",
                        "Assume that all loops (forOp whileOp) will execute at "
                        "least once.">];
}

def InjectBlockSync : HIVMPass<"hivm-inject-block-sync",
                               "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary = "auto inject block sync";
  let constructor = "mlir::hivm::createInjectBlockSyncPass()";
  let dependentDialects = ["hacc::HACCDialect", "hivm::HIVMDialect",
                           "tensor::TensorDialect",
  ];
  let options =
      [Option<"blockAllSync", "block-all-sync", "bool", /*default=*/"false",
              "Enable inject all block sync for HIVM injectBlockSync.">,
       Option<
           "assumeAliveLoops", "assume-alive-loops", "bool",
           /*default=*/"false",
           "Assume that all loops (forOp whileOp) will execute at least once.">,
       Option<"disableAutoInjectBlockSync", "disable-auto-inject-block-sync",
              "bool", /*default=*/"false",
              "Toggle auto set/wait insertion, always keep SetFFTSBaseAddrOp">];
}

def GraphSyncSolver : HIVMPass<"hivm-graph-sync-solver", "func::FuncOp"> {
  let summary = "graph sync solver ";
  let constructor = "mlir::hivm::createGraphSyncSolverPass()";
  let dependentDialects = ["affine::AffineDialect", "hivm::HIVMDialect"];
  let options =
      [Option<"enableUnitFlag", "enable-unit-flag", "bool",
              /*default=*/"false",
              "Enable unit-flag modes for synchronization">,
       Option<"ignoreWorkSpaceFunctionArguments", "ignore-workspace-func-args",
              "bool",
              /*default=*/"false", "Ignore workspace function arguments.">,
       Option<"enableTesterMode", "enable-tester-mode", "bool",
              /*default=*/"false", "Enable sync-tester mode">,
       Option<"enableSiblingIfSync", "enable-sibling-if-sync", "bool",
              /*default=*/"true",
              "Keep same-level if synchronization at conflict operations and "
              "mirror it to opposite branches">,
       Option<"enableNonRecursiveLoopUnrolling",
              "enable-non-recursive-loop-unrolling", "bool",
              /*default=*/"true",
              "Avoid recursively unrolling nested loops in repeated "
              "iterations">,
       Option<"solverVersion", "solver-version", "std::string",
              /*default=*/"\"v2\"", "Select SyncSolver implementation.">,
       ListOption<"syncTesterOptions", "sync-tester-options", "int64_t",
                  "Sync-tester options (num_runs, init_seed, "
                  "num_ops, num_ptrs, enable-multibuffer, "
                  "enable-cross-core[, performance-only=0[, "
                  "preload-mode=0]])">,
  ];
}

def CrossCoreGSS : HIVMPass<"hivm-cross-core-gss",
                            "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary = "cross-core graph-sync-solver ";
  let constructor = "mlir::hivm::createCrossCoreGSSPass()";
  let dependentDialects = ["hacc::HACCDialect", "hivm::HIVMDialect",
                           "tensor::TensorDialect"];
  let options =
      [Option<"blockAllSync", "block-all-sync", "bool", /*default=*/"false",
              "Enable inject all block sync for HIVM injectBlockSync.">,
       Option<"disableAutoInjectBlockSync", "disable-auto-inject-block-sync",
              "bool", /*default=*/"false",
              "Toggle auto set/wait insertion, always keep SetFFTSBaseAddrOp">,
       Option<
           "alwaysUsePipeSAsWaitingPipe", "always-use-pipe-s", "bool",
           /*default=*/"false",
           "Always use scalar pipeline as waiting pipeline for wait_flag ops.">,
       Option<"useDifferentMultiBufferFlagIds",
              "use-different-multibuffer-flag-ids", "bool", /*default=*/"false",
              "Use different flag-ids for multibuffer backward sync pairs.">,
       Option<"enableCVPatterns", "enable-cv-patterns", "bool",
              /*default=*/"true",
              "Enable CV patterns for cross-core synchronization.">,
       Option<"enableNonRecursiveLoopUnrolling",
              "enable-non-recursive-loop-unrolling", "bool",
              /*default=*/"true",
              "Avoid recursively unrolling nested loops in repeated "
              "iterations">,
       Option<"solverVersion", "solver-version", "std::string",
              /*default=*/"\"v2\"", "Select SyncSolver implementation.">,
       Option<"roundRobinEventIds", "round-robin-event-ids", "bool",
              /*default=*/"true",
              "On memory-based architectures, retry EventId allocation in "
              "program order when the default strategy repeatedly assigns "
              "the same IDs.">,
       Option<"forceIsMemBased", "force-is-mem-based", "bool",
              /*default=*/"false",
              "Force memory based ai-core architecture mode.">,
       Option<"forceIsRegBased", "force-is-reg-based", "bool",
              /*default=*/"false",
              "Force register based ai-core architecture mode.">,
  ];
}

defvar BufSyncSolverOptions = [
  Option<"bufSolverVersion", "buf-solver-version", "std::string", "\"v2\"",
         "Select the buffer solver implementation">,
  Option<"allowIdSharing", "allow-id-sharing", "bool", "true",
         "Allow reuse of buffer synchronization IDs">,
  Option<"mergeBufferBrackets", "merge-buffer-brackets", "bool", "false",
         "Merge consecutive compatible generated GET_BUF/RLS_BUF brackets">
];

def BufIntraCoreGSS : HIVMPass<"hivm-buf-intra-core-gss", "func::FuncOp"> {
  let summary = "Intra-core buffer graph-sync-solver (GET_BUF/RLS_BUF).";
  let description = [{
    Inserts synchronization instructions to order conflicting memory accesses
    across asynchronous pipelines within an AI core.
  }];
  let constructor = "mlir::hivm::createBufIntraCoreGSSPass()";
  let dependentDialects = ["affine::AffineDialect", "hivm::HIVMDialect"];
  let options = BufSyncSolverOptions;
}

def BufIntraCoreGSSTester
    : HIVMPass<"hivm-buf-intra-core-gss-tester", "ModuleOp"> {
  let summary = "Test the intra-core buffer graph sync solver";
  let description = [{
    Generates synthetic kernels and checks the solver output with the buffer
    synchronization simulator.
  }];
  let constructor = "mlir::hivm::createBufIntraCoreGSSTesterPass()";
  let options = BufSyncSolverOptions # [
    Option<"numRuns", "num-runs", "int64_t", "1",
           "Number of synthetic kernels to generate">,
    Option<"seed", "seed", "int64_t", "0", "Initial random seed">,
    Option<"numOperations", "num-ops", "int", "30",
           "Number of generated memory operations per kernel">,
    Option<"numPointers", "num-ptrs", "int", "10",
           "Number of memory addresses available to generated operations">,
    Option<"enableMultiBuffer", "enable-multibuffer", "bool", "false",
           "Generate kernels with multibuffering">,
    Option<"enablePreload", "enable-preload", "bool", "false",
           "Generate kernels that contain preload loops">
  ];
}

def DelayedCrossCoreGSS : HIVMPass<"hivm-delayed-cross-core-gss",
                                   "ModuleOp", [MixKernel, PureAicKernel]> {
  let summary = "Delayed cross-core gss auto-sync pass.";
  let description = [{
    Resolves cross-core synchronization for mixed kernels after splitting.

    The pass expects each target kernel group to contain:
    1. A backup mix function whose anchors preserve positional information from
       the pre-split IR.
    2. The corresponding split cube and vector functions.

    For each such triplet, the pass removes existing block-sync operations,
    reconstructs interval-based read/write information from matching anchor
    positions, runs the delayed cross-core synchronization solver, and
    materializes the resulting sync operations back into the mix, cube, and
    vector functions.
  }];
  let constructor = "mlir::hivm::createDelayedCrossCoreGSSPass()";
  let dependentDialects = ["hacc::HACCDialect", "hivm::HIVMDialect",
                           "func::FuncDialect"];
  let options =
      [Option<"blockAllSync", "block-all-sync", "bool", /*default=*/"false",
              "Enable inject all block sync for HIVM injectBlockSync.">,
       Option<
           "alwaysUsePipeSAsWaitingPipe", "always-use-pipe-s", "bool",
           /*default=*/"false",
           "Always use scalar pipeline as waiting pipeline for wait_flag ops.">,
       Option<"useDifferentMultiBufferFlagIds",
              "use-different-multibuffer-flag-ids", "bool", /*default=*/"false",
              "Use different flag-ids for multibuffer backward sync pairs.">,
       Option<"enableCVPatterns", "enable-cv-patterns", "bool",
              /*default=*/"true",
              "Enable CV patterns for cross-core synchronization.">,
       Option<"enableNonRecursiveLoopUnrolling",
              "enable-non-recursive-loop-unrolling", "bool",
              /*default=*/"true",
              "Avoid recursively unrolling nested loops in repeated "
              "iterations">,
       Option<"solverVersion", "solver-version", "std::string",
              /*default=*/"\"v2\"", "Select SyncSolver implementation.">,
       Option<"forceIsMemBased", "force-is-mem-based", "bool",
              /*default=*/"false",
              "Force memory based ai-core architecture mode.">,
       Option<"forceIsRegBased", "force-is-reg-based", "bool",
              /*default=*/"false",
              "Force register based ai-core architecture mode.">,
  ];
}

def InsertAnchorsAndBackup : HIVMPass<"hivm-insert-anchors-and-backup",
                                      "ModuleOp", [MixKernel, PureAicKernel]> {
  let summary = "Insert anchor operations and backup mixed functions.";
  let description = [{
    Preprocessing pass that records positional information in mixed functions:

    1. Recursively walk every block of each mix `func.func` and insert one
       `hivm.anchor` before each original non-terminator and before each block
       terminator. Anchors are assigned monotonically-increasing `id`s within
       each function.
    2. Clone each processed function into a backup function marked with a
       dedicated backup attribute. When `strip-body` is enabled, remove
       non-anchor, non-control-flow work ops from the backup and replace their
       live results with `ub.poison`, preserving a structural skeleton for
       later analysis.

    Other passes are expected to skip functions marked as backups.
  }];
  let constructor = "mlir::hivm::createInsertAnchorsAndBackupPass()";
  let dependentDialects = ["annotation::AnnotationDialect", "hivm::HIVMDialect",
                           "func::FuncDialect", "ub::UBDialect"];
  let options =
      [Option<"cleanup", "cleanup", "bool", /*default=*/"false",
              "Remove anchors and backup functions previously generated by "
              "this pass.">,
       Option<"insertAnchorOpsBeforeAll", "insert-anchor-ops-before-all",
              "bool", /*default=*/"false",
              "Insert Anchor Ops before all operations, if not enabled, will "
              "only insert them before ops that could have cross-core memory">,
       Option<"insertAnchorOpsBeforeMemEffectOps",
              "insert-anchor-ops-before-mem-effect-ops", "bool",
              /*default=*/"false",
              "Insert Anchor Ops before operations that have memory effect">,
       Option<"insertAnchorOnlyBeforeCubeOps",
              "insert-anchor-only-before-cube-ops", "bool", /*default=*/"false",
              "Insert Anchor Ops before cube ops only">,
       Option<"insertAnchorOnlyBeforeVectorOps",
              "insert-anchor-only-before-vector-ops", "bool",
              /*default=*/"false", "Insert Anchor Ops before vector ops only">,
       Option<"insertAnchorBeforeCubeAndVectorOps",
              "insert-anchor-before-cube-and-vector-ops", "bool",
              /*default=*/"true",
              "Insert Anchor Ops before cube and vector ops only">,
  ];
}

def HIVMDecomposeOp : HIVMPass<"hivm-decompose-op", "func::FuncOp"> {
  let summary = "decompose compound hivm op to multiple hivm ops according to "
                "hardware ability.";
  let description = [{
    This pass decomposes compound hivm op to multiple hivm ops according to hardware ability.
    For example, hardware cannot cast f32 to i8 type directly, therefore it needs
    to be composed to the combination of f32 to f16 cast op and f16 to i8 cast op.
    In dynamic cases, create annotation.markOp with attr buffer_size_in_byte for allocated extra
    buffer, the value of buffer_size_in_byte is same as the src or dst operand of original op.
  }];
  let constructor = "mlir::hivm::createHIVMDecomposeOpPass()";
  let dependentDialects = ["hivm::HIVMDialect", "memref::MemRefDialect",
                           "tensor::TensorDialect",
                           "annotation::AnnotationDialect"];
}

def HIVMAggregatedDecomposeOp
    : HIVMPass<"hivm-aggregated-decompose-op", "func::FuncOp"> {
  let summary = "decompose hivm ops that use hivm AggregatedOpInterface";
  let constructor = "mlir::hivm::createHIVMAggregatedDecomposeOpPass()";
  let dependentDialects = ["hivm::HIVMDialect", "memref::MemRefDialect",
                           "tensor::TensorDialect",
                           "annotation::AnnotationDialect"];
  let options =
      [Option<"decomposePhase", "decompose-phase", "bishengir::DecomposePhase",
              /*default=*/"bishengir::DecomposePhase::NO_CONSTRAINT",
              "Specify which decompose phase to apply.", [{::llvm::cl::values(
            clEnumValN(bishengir::DecomposePhase::NO_CONSTRAINT,
                       "no-constraint",
                       "decompose with no constraint specified"),
            clEnumValN(bishengir::DecomposePhase::BEFORE_HIVM_STRIDE_ALIGNMENT,
                       "before-hivm-align",
                       "for ops that get decompose before stride alignment"),
            clEnumValN(bishengir::DecomposePhase::AFTER_RECOGNIZE_DEINTERLEAVE,
                       "after-hivm-recognize-deinterleave",
                       "for ops that get decompose after recognizing deinterleave"),
            clEnumValN(bishengir::DecomposePhase::AFTER_RECOGNIZE_BROADCAST,
                       "after-hivm-recognize-broadcast",
                       "for ops that get decompose after recognizing broadcast"),
            clEnumValN(bishengir::DecomposePhase::AFTER_HIVM_STRIDE_ALIGNMENT,
                       "after-hivm-align",
                       "for ops that get decompose after stride alignment"),
            clEnumValN(bishengir::DecomposePhase::AFTER_INFER_HIVM_DATA_LAYOUT,
                       "after-infer-hivm-data-layout",
                       "for ops that get decompose after infer HIVM data "
                       "layout"),
            clEnumValN(bishengir::DecomposePhase::AFTER_LIFT_LOWEST_STRIDE,
                       "after-hivm-lift-lowest-stride",
                       "for ops that get decompose after infer lift lowest "
                       "stride"),
            clEnumValN(bishengir::DecomposePhase::AFTER_HIVM_FLATTEN_OPS,
                       "after-hivm-flatten-ops",
                       "for ops that get decompose after HIVM flatten ops"))}]>,
  ];
}

def HIVMGuardStoreAlignment
    : HIVMPass<"hivm-guard-store-alignment", "func::FuncOp"> {
  let summary = "Bypass alignment copies for DMA-compatible UB stores";
  let constructor = "mlir::hivm::createHIVMGuardStoreAlignmentPass()";
  let dependentDialects = ["arith::ArithDialect", "hivm::HIVMDialect",
                           "memref::MemRefDialect", "scf::SCFDialect"];
}

def HIVMLowerToLoops : HIVMPass<"hivm-lower-to-loops", "func::FuncOp"> {
  let summary = "lower hivm ops to loops";
  let constructor = "mlir::hivm::createHIVMLowerToLoopsPass()";
  let dependentDialects = ["hivm::HIVMDialect", "memref::MemRefDialect",
                           "tensor::TensorDialect"];
}

def HIVMRecognizeDeinterleaveOp
    : HIVMPass<"hivm-recognize-deinterleave-op", "func::FuncOp"> {
  let summary = "optimize uncontinuous access to deinterleave.";
  let description = [{
    This pass optimize uncontinuous memory access using deinterleave.
  }];
  let constructor = "mlir::hivm::createHIVMRecognizeDeinterleaveOpPass()";
  let dependentDialects = ["hivm::HIVMDialect", "memref::MemRefDialect",
                           "tensor::TensorDialect"];
}

def HIVMRecognizeDisContinuousStore
    : HIVMPass<"hivm-recognize-discontinuous-store", "func::FuncOp"> {
  let summary = "construct 32B-aligned view for ub->gm store.";
  let description = [{
    This pass constructs a 32B-aligned view of ub src(last dim continuous)
    via expand_shape+VBrcOp+subview+collapse so that store writes to gm dst
    (last dim uncontinuous) with hardware-mappable last-dim stride.
  }];
  let constructor = "mlir::hivm::createHIVMRecognizeDisContinuousStorePass()";
  let dependentDialects = ["hivm::HIVMDialect", "memref::MemRefDialect",
                           "tensor::TensorDialect"];
}

def HIVMOptSinglePointOp : HIVMPass<"hivm-opt-single-point", "func::FuncOp"> {
  let summary = "optimize single point hivm op by scalar operation.";
  let description =
      [{This pass optimize the single point hivm op by scalar operation.}];
  let constructor = "mlir::hivm::createHIVMOptSinglePointPass()";
  let dependentDialects = ["hivm::HIVMDialect", "arith::ArithDialect",
                           "math::MathDialect", "memref::MemRefDialect"];
}

def AllocExtraBuffer : HIVMPass<"hivm-alloc-extra-buffer", "func::FuncOp"> {
  let summary = "allocate additional temporary buffer for op needed";
  let constructor = "mlir::hivm::createAllocExtraBufferPass()";
  let dependentDialects = ["hivm::HIVMDialect", ];
}

def OutlineAllocInVF : HIVMPass<"hivm-outline-alloc-in-VF", "ModuleOp"> {
  let summary = "outline memref.alloc with static shape in VF";
  let constructor = "mlir::hivm::createOutlineAllocInVFPass()";
  let dependentDialects = ["func::FuncDialect", "hivm::HIVMDialect",
                           "memref::MemRefDialect"];
}

def OutlineCopyInVF : HIVMPass<"hivm-outline-copy-in-VF", "ModuleOp"> {
  let summary =
      "rewrite hivm.load to hivm.copy in VF when operands are VF args";
  let constructor = "mlir::hivm::createOutlineCopyInVFPass()";
  let dependentDialects = ["arith::ArithDialect", "hivm::HIVMDialect",
                           "memref::MemRefDialect", "vector::VectorDialect"];
}

def NormalizeTmpBufferInVf
    : HIVMPass<"hivm-normalize-tmp-buffer-in-vf", "func::FuncOp",
               [MixKernel, PureAivKernel]> {
  let summary = "Normalize temporary tensor buffers in vector functions.";
  let description = [{
    For `hivm.vector_function` functions, promote a temporary tensor that is
    read-modify-written inside a nested `scf.for` into an iter_arg of the
    enclosing loop. This keeps the buffer in the loop-carried SSA chain so
    one-shot-bufferize can reuse it in place instead of inserting a
    `memref.copy`.
  }];
  let constructor = "mlir::hivm::createNormalizeTmpBufferInVfPass()";
  let dependentDialects = ["func::FuncDialect", "scf::SCFDialect",
                           "tensor::TensorDialect"];
}

def ConvertAndVerifyCopy
    : HIVMPass<"hivm-convert-and-verify-copy", "func::FuncOp"> {
  let summary = "Convert memref.copy and reject copies in AIC and vector functions";
  let description = [{
    After bufferization, convert `memref.copy` operations to `hivm.hir.copy`.
    The pass fails with an error diagnostic if a `hivm.hir.copy` appears in an
    AIC function. If a `hivm.hir.copy` appears in a function marked with
    `hivm.vector_function`, the pass currently only emits an error diagnostic.
  }];
  let constructor = "mlir::hivm::createConvertAndVerifyCopyPass()";
  let dependentDialects = ["hivm::HIVMDialect", "memref::MemRefDialect"];
}

def ConstantizeBufferSize
    : HIVMPass<"hivm-constantize-buffer-size", "func::FuncOp"> {
  let summary = "Constantize dynamic shape buffers from index bounds";
  let description = [{
    This pass tries to constantize dyanmic shape buffers by upper-bounding
    their original shape.
    If successful, a new, static shaped alloc will be created and subviewed to
    the original shape for further use.
  }];

  let constructor = "mlir::hivm::createConstantizeBufferSizePass()";
  let dependentDialects = ["affine::AffineDialect", "arith::ArithDialect",
                           "memref::MemRefDialect"];
  let options =
      [Option<"bypassShapeRegistry", "bypass-shape-registry", "bool",
              /*default=*/"false",
              "Bypass shape registry check for byte-vs-byte buffer "
              "size comparison">,
       Option<"enablePreload", "enable-preload", "bool",
              /*default=*/"false",
              "Enable byte-vs-byte buffer size comparison when the "
              "kernel is registered">,
       Option<
           "workspaceMultiBufferNum", "set-workspace-multibuffer", "unsigned",
           /*default=*/"0",
           "Workspace multibuffer depth; heuristics require a non-zero value">];
}

def HIVMOptFuncOutput : HIVMPass<"hivm-opt-func-output", "ModuleOp"> {
  let summary = "Try to optimize function output after bufferization.";
  let description = [{Try to remove unnecessary address return.}];
  let constructor = "mlir::hivm::createHIVMOptFuncOutputPass()";
  let dependentDialects = ["memref::MemRefDialect"];
}

def InsertInferTaskTypeFunc
    : HIVMPass<"hivm-insert-infer-task-type-func", "ModuleOp"> {
  let summary =
      "Infer the module's task type and emit a host function that returns it.";
  let description = [{
    Detect whether the module is CubeVectorMix, CubeOnly, VectorOnly or Unknown,
    then emit a host‑side function `<original_func>_infer_task_type_function` that
    returns an i8 constant encoding the detected type and is marked with the
    appropriate HACC host‑function attributes.
  }];
  let constructor = "mlir::hivm::createInsertInferTaskTypeFuncPass()";
  let dependentDialects = ["func::FuncDialect", "hacc::HACCDialect"];
}

def InsertInferVFModeFunc
    : HIVMPass<"hivm-insert-vf-mode-func", "func::FuncOp"> {
  let summary = "Insert infer-vf-mode callback func for host";
  let description = "Infer a function's VF mode {SIMD, SIMT, MIX}, "
                    "and then create host callback to return its VF mode";

  let constructor = "mlir::hivm::createInsertInferVFModeFuncPass()";
  let dependentDialects = ["hivm::HIVMDialect"];
}

def MarkTightlyCoupledBuffer
    : HIVMPass<"hivm-mark-tightly-coupled-buffer",
               "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary = "Mark L1/UB allocs with tightly-coupled-buffer attribute.";
  let description = [{
    Before SplitMixKernel clones a MIX function into AIC/AIV copies, every
    L1/UB `memref.alloc` is given a `hivm.tightly_coupled_buffer` id (skipping
    allocs that already carry one and preserving their ids). The ids are
    assigned on the single MIX function, so both clones inherit identical ids
    and PlanMemory can later pair the AIC/AIV buffers at consistent offsets.
    Only runs for Ascend950 (RegBase) targets.
    In Skew mode, the early pipeline run can skip registered kernels so they
    follow the PR 3160 order (infer / constantize / MarkTCB immediately before
    CVPipelining); unregistered kernels keep the master early-MarkTCB order.
  }];
  let constructor = "mlir::hivm::createMarkTightlyCoupledBufferPass()";
  let dependentDialects = ["hivm::HIVMDialect", "annotation::AnnotationDialect",
                           "memref::MemRefDialect"];
  let options =
      [Option<"skipRegisteredKernels", "skip-registered-kernels", "bool",
              /*default=*/"false",
              "Skip kernels that pass the loop-shape registry / preload gate">,
       Option<
           "bypassShapeRegistry", "bypass-shape-registry", "bool",
           /*default=*/"false",
           "Treat every kernel as registered when skip-registered-kernels is "
           "set">,
       Option<
           "enablePreload", "enable-preload", "bool", /*default=*/"false",
           "Enable registered-kernel skip together with workspace multibuffer">,
       Option<
           "workspaceMultiBufferNum", "workspace-multibuffer-num", "unsigned",
           /*default=*/"0",
           "Workspace multibuffer count used by the registered-kernel skip">];
}

def HoistTightlyCoupledAlloc
    : HIVMPass<"hivm-hoist-tightly-coupled-alloc",
               "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary = "Hoist yielded tightly-coupled allocs out of inner regions.";
  let description = [{
    A tightly-coupled `memref.alloc` whose tensor view (through
    `memory_space_cast`/`to_tensor`/`subview`/`extract_slice`/`expand_shape`/
    `collapse_shape`/`cast`) is yielded out of its enclosing `scf.for`/
    `scf.if`/`scf.while` is moved up to the outermost region that the yielded
    value escapes to. This keeps the buffer anchored on the same loop on both
    the AIC and AIV side after SplitMixKernel, so the auto-multi-buffer slot
    rotation does not diverge between the two cores (a CV tightly-coupled
    buffer must not rotate on the inner loop on one core and the outer loop on
    the other).
    Only runs for Ascend950 (RegBase) targets.
  }];
  let constructor = "mlir::hivm::createHoistTightlyCoupledAllocPass()";
  let dependentDialects = ["hivm::HIVMDialect", "scf::SCFDialect",
                           "tensor::TensorDialect", "memref::MemRefDialect",
                           "bufferization::BufferizationDialect"];
}

def SplitMixedIfConditionals
    : HIVMPass<"hivm-split-mixed-if-conditionals", "func::FuncOp"> {
  let summary = "Split mixed-core scf.if ops into per-core if chains.";
  let description = [{
    Splits MIX-function `scf.if` ops whose then/else bodies contain both CUBE
    and VECTOR work into per-core `scf.if` chains (via WorklistBuilder), tagged
    with `hivm.cube_only` / `hivm.vec_only`. Architecture-agnostic standalone
    pass — not added to the default HIVM pipeline; run it explicitly before
    `-hivm-split-mix-kernel` when mixed-core if splitting is required.
  }];
  let constructor = "mlir::hivm::createSplitMixedIfConditionalsPass()";
  let dependentDialects = ["arith::ArithDialect", "hivm::HIVMDialect",
                           "tensor::TensorDialect", "scf::SCFDialect"];
}

def SplitMixKernel : HIVMPass<"hivm-split-mix-kernel",
                              "ModuleOp", [MixKernel, PureAicKernel]> {
  let summary =
      "Split Mix device functions into AICube and AIVector functions.";
  let description = [{
    Split mix kernels into separate AICube and AIVector kernels, and mark the
    parent module as a Mix module.

    Note:
      * If a Mix kernel is called within a Host function, a function
        declaration is generated for the final kernel launch. Currently
        don't support calling Mix kernel within a device function.
      * When MIX kernels contain mixed-core `scf.if`s, run
        `-hivm-split-mixed-if-conditionals` first (standalone; not in the
        default pipeline).
      * On Ascend950, also run `-hivm-mark-tightly-coupled-buffer` and
        `-hivm-hoist-tightly-coupled-alloc` so AIC/AIV clones share consistent
        tightly-coupled buffer ids and anchors.

    Input:

    ```mlir
    func (workspace) attribute {tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>} {
      t = cube_op ins() outs(workspace)
      ... = vector_op ins(t) ...
    }
    ```

    Output :

    ```mlir
    func (workspace) attribute {tcore_type = #hivm.tcore_type<CUBE>} {
      t = cube_op ins() outs(workspace)
      annotation.mark t // mark to avoid dce
    }

    func (workspace) attribute {tcore_type = #hivm.tcore_type<VECTOR>} {
      ... = vector_op ins(workspace) ...
    }
    ```
  }];
  let constructor = "mlir::hivm::createSplitMixKernelPass()";
  let dependentDialects = ["func::FuncDialect", "annotation::AnnotationDialect",
                           "hacc::HACCDialect"];
}

def MergeSamePreloadScopes : HIVMPass<"hivm-merge-same-preload-scopes",
                                      "ModuleOp", [MixKernel, PureAicKernel]> {
  let summary =
      "Merge scopes sharing identical preload_num within the same parent op.";
  let constructor = "mlir::hivm::createMergeSamePreloadScopesPass()";
  let dependentDialects = ["scope::ScopeDialect", "func::FuncDialect",
                           "hivm::HIVMDialect", "scf::SCFDialect"];
  let options =
      [Option<"bypassShapeRegistry", "bypass-shape-registry", "bool",
              /*default=*/"false",
              "Bypass shape registry check for merge-same-preload heuristics">,
       Option<"enablePreload", "enable-preload", "bool",
              /*default=*/"false",
              "Enable merge-same-preload heuristics when the kernel is "
              "registered">,
       Option<
           "workspaceMultiBufferNum", "set-workspace-multibuffer", "unsigned",
           /*default=*/"0",
           "Workspace multibuffer depth; heuristics require a non-zero value">];
}

def PrefetchMmadInputs
    : HIVMPass<"hivm-prefetch-mmad-inputs", "ModuleOp",
               [MixKernel, PureAicKernel]> {
  let summary = "Prefetch MMAD operand preparation outside pipeline scopes";
  let description = [{
    Hoist independent MMAD operand preparation after its producer and any
    intervening fixpipe, before unrelated result processing. Applies outside
    scope.scope operations for both legacy CVPipelining and PipelineV2. Run on
    the unsplit MIX module before buffer-count marking; split modules are left
    unchanged.
  }];
  let constructor = "mlir::hivm::createPrefetchMmadInputsPass()";
  let dependentDialects = ["annotation::AnnotationDialect",
                           "bufferization::BufferizationDialect",
                           "func::FuncDialect", "hivm::HIVMDialect",
                           "memref::MemRefDialect", "scope::ScopeDialect",
                           "tensor::TensorDialect"];
}

def RepositionPreloadWork
    : HIVMPass<"hivm-reposition-preload-work", "ModuleOp",
               [MixKernel, PureAicKernel]> {
  let summary =
      "Reposition ops between and inside preload scopes after CVPipelining.";
  let description = [{
    Runs after CVPipelining and before MarkMultiBuffer, on the unsplit MIX
    function. All transformations require a registered kernel name unless
    bypass-shape-registry is explicitly enabled. It repositions ops both
    between preload scopes and inside a
    scope. A later `mmadL1` that reads the same left matrix as an earlier
    one is moved, with its fixpipe, to just after that earlier matmul when
    every operand it needs is already available there. Inside a VECTOR
    scope, ops that do not use an earlier sibling
    scope move into a new scope placed immediately before the current one,
    but only when a later scope is CUBE. That cube is the first subsequent
    CUBE scope, skipping non-cube scopes in between. An op used only after
    that cube stays put. The new scope keeps the same `hivm.preload_num`
    and is marked `hivm.independent_preload_prefix` so
    MergeSamePreloadScopes leaves it alone. A VECTOR scope with no later
    CUBE scope is left whole. Also sinks exclusive dest/src
    clusters and unused-CUBE load/VF/copy chains. Does not sink
    `multi_buffer = 1` allocs; MarkMultiBuffer does that after it writes
    the marks. Finally, sink pure work outside stage-zero L1-copy dependencies
    to same-stage consumers, keeping old loop-state reads before writeback.
  }];
  let constructor = "mlir::hivm::createRepositionPreloadWorkPass()";
  let dependentDialects = ["scope::ScopeDialect", "func::FuncDialect",
                           "hivm::HIVMDialect", "scf::SCFDialect",
                           "annotation::AnnotationDialect",
                           "memref::MemRefDialect", "affine::AffineDialect",
                           "arith::ArithDialect",
                           "bufferization::BufferizationDialect",
                           "tensor::TensorDialect"];
  let options =
      [Option<"bypassShapeRegistry", "bypass-shape-registry", "bool",
              /*default=*/"false",
              "Bypass shape registry check for preload-work reposition">,
       Option<"enablePreload", "enable-preload", "bool",
              /*default=*/"false",
              "Enable preload-work reposition when the kernel is registered">,
       Option<
           "workspaceMultiBufferNum", "set-workspace-multibuffer", "unsigned",
           /*default=*/"0",
           "Workspace multibuffer depth; heuristics require a non-zero value">];
}

def SinkExclusivePreloadWork
    : HIVMPass<"hivm-sink-exclusive-preload-work",
               "ModuleOp", [MixKernel, PureAicKernel]> {
  let summary = "Sink exclusive dest/src clusters and unused-CUBE load/VF/copy "
                "chains after CVPipelining.";
  let constructor = "mlir::hivm::createSinkExclusivePreloadWorkPass()";
  let dependentDialects = ["scope::ScopeDialect", "func::FuncDialect",
                           "hivm::HIVMDialect", "scf::SCFDialect",
                           "annotation::AnnotationDialect",
                           "memref::MemRefDialect", "affine::AffineDialect",
                           "arith::ArithDialect",
                           "bufferization::BufferizationDialect",
                           "tensor::TensorDialect"];
  let options =
      [Option<"bypassShapeRegistry", "bypass-shape-registry", "bool",
              /*default=*/"false",
              "Bypass shape registry check for exclusive-preload sink">,
       Option<"enablePreload", "enable-preload", "bool",
              /*default=*/"false",
              "Enable exclusive-preload sink when the kernel is registered">,
       Option<
           "workspaceMultiBufferNum", "set-workspace-multibuffer", "unsigned",
           /*default=*/"0",
           "Workspace multibuffer depth; heuristics require a non-zero value">];
}

def MarkRealCoreType : HIVMPass<"hivm-mark-real-core-type",
                                "ModuleOp", [MixKernel, PureAicKernel]> {
  let summary = "Mark scalar operations with core-type attribute.";
  let constructor = "mlir::hivm::createMarkRealCoreTypePass()";
  let dependentDialects = ["func::FuncDialect", "annotation::AnnotationDialect",
                           "hacc::HACCDialect"];
  let options =
      [Option<"removeCoreTypeAttrs", "remove-core-type-attrs", "bool",
              /*default=*/"false",
              "Remove all core type attributes. If set to true, this "
              "pass becomes a cleanup pass.">,
       Option<"bypassShapeRegistry", "bypass-shape-registry", "bool",
              /*default=*/"false",
              "Bypass shape registry check for parent-scope core-type "
              "inheritance">,
       Option<"enablePreload", "enable-preload", "bool",
              /*default=*/"false",
              "Enable parent-scope core-type inheritance when the kernel is "
              "registered">,
       Option<
           "workspaceMultiBufferNum", "set-workspace-multibuffer", "unsigned",
           /*default=*/"0",
           "Workspace multibuffer depth; heuristics require a non-zero value">];
}

def HIVMCanonicalizationPipeline
    : HIVMPass<"hivm-canonicalization-pipeline", "func::FuncOp"> {
  let summary = "Run HIVM canonicalization pass pipeline on one function";
  let constructor = "mlir::hivm::createHIVMCanonicalizationPipelinePass()";
  let dependentDialects = ["hivm::HIVMDialect", "func::FuncDialect",
                           "arith::ArithDialect", "memref::MemRefDialect",
                           "scf::SCFDialect"];
}

def InferBufferSizeFromSlice
    : HIVMPass<"hivm-infer-buffer-size-from-slice", "func::FuncOp"> {
  let summary = "Infer buffer size upper bounds from slice chains";
  let description = [{
    Infer buffer_size_in_byte upper bounds and record them with
    annotation.mark ops: mark the dst of every shape-preserving HIVM
    elementwise op and HIVM copy-like op with the upper bound derived from
    the op's src defining chain
    (through extract_slice/subview up to a statically-shaped ancestor),
    so dynamically shaped dsts (e.g. allocs introduced by the
    alloc_tensor(copy) decomposition or by load insertion) get sized. An
    existing buffer_size_in_byte mark on the src is cloned onto the dst
    instead of recomputing the bound; values that already carry a
    buffer_size_in_byte mark are skipped. Must run before
    hivm-set-buffer-size, which consumes the marks. The coarse
    AutoSchedule fallback heuristic lives in the separate
    hivm-auto-infer-buffer-size pass.
  }];

  let constructor = "mlir::hivm::createInferBufferSizeFromSlicePass()";
  let dependentDialects = ["annotation::AnnotationDialect",
                           "hivm::HIVMDialect"];
}

def SetBufferSize : HIVMPass<"hivm-set-buffer-size", "func::FuncOp"> {
  let summary = "Consume buffer size marks to static-size dynamic allocs";
  let description = [{
    Consume the buffer_size_in_byte annotation marks produced by the
    infer passes (hivm-auto-infer-buffer-size,
    hivm-infer-buffer-size-from-slice): rewrite every marked dynamic
    memref alloc/alloca/alloc_workspace into a static i8 alloc (or
    alloc_workspace) viewed back to the original dynamic shape. Marks on
    statically shaped allocs are dropped; conflicting sizes on the same
    alloc are an error. Must run after hivm-infer-buffer-size-from-slice
    so copy dst marks are present.
  }];

  let constructor = "mlir::hivm::createSetBufferSizePass()";
  let dependentDialects = ["annotation::AnnotationDialect",
                           "arith::ArithDialect", "hivm::HIVMDialect",
                           "memref::MemRefDialect"];
}

def HIVMMapForallToBlocks
    : HIVMPass<"hivm-map-forall-to-blocks", "func::FuncOp"> {
  let summary = "Map forall to hivm blocks.";
  let description = [{
    This pass maps each scf.forall operations to HIVM block ops.
    Mapping is one-to-one and the induction variables of scf.
    forall are rewritten to hivm block idx ops.
  }];
  let constructor = "mlir::hivm::createHIVMMapForallToBlocksPass()";
  let dependentDialects = ["hivm::HIVMDialect", ];
}

def HIVMFlattenOps : HIVMPass<"hivm-flatten-ops", "func::FuncOp"> {
  let summary = "Flatten HIVM ops.";
  let constructor = "mlir::hivm::createFlattenOpsPass()";
  let dependentDialects = ["memref::MemRefDialect", "hivm::HIVMDialect", ];
}

def SinkOpToConsumerInLoop
    : HIVMPass<"hivm-sink-op-to-consumer-in-loop", "func::FuncOp"> {
  let summary = "Sink op to consumer in loop.";
  let constructor = "mlir::hivm::createSinkOpToConsumerInLoopPass()";
  let dependentDialects = ["hivm::HIVMDialect"];
}

def SinkScalarReadback : HIVMPass<"hivm-sink-scalar-readback", "func::FuncOp"> {
  let summary = "Sink scalar readback chains to their consumers.";
  let description = [{
    Move a scalar readback chain (`tensor.extract` of a single element of a
    tensor produced by a vector function call, plus the pure scalar
    computation that depends on it) down to its earliest consumer in the same
    block.

    The chain is memory-effect-free, so no alias analysis is needed.  The pass
    runs in the tensor/SSA stage, before bufferization and before
    graph-sync-solver, so the sync solver derives the V->S flags from the
    consumer position instead of blocking the scalar core right after the
    producer call.
  }];
  let constructor = "mlir::hivm::createSinkScalarReadbackPass()";
  let dependentDialects = ["hivm::HIVMDialect", "tensor::TensorDialect"];
}

def AlignAllocSize : HIVMPass<"hivm-align-alloc-size", "mlir::ModuleOp"> {
  let summary =
      "Automatically align memref.alloc size for special hivm op that "
      "has to access aligned size";
  let description = [{
    For some hivm ops, its access size can only be aligned to hw unit size,
    so this pass need adjust the memref.alloc size for the case to avoid access
    out of bounds.
  }];
  let constructor = "mlir::hivm::createAlignAllocSizePass()";
  let dependentDialects = ["mlir::memref::MemRefDialect", "hivm::HIVMDialect",
                           "annotation::AnnotationDialect"];
}

def PreMarkStrideAlign
    : HIVMPass<"hivm-pre-mark-stride-align", "func::FuncOp"> {
  let summary =
      "Pre-analysis for stride alignment: mark allocs that must skip alignment";
  let description = [{
    Detect DMA-loaded buffers that will be vload'd in vector functions
    where stride alignment would create inter-row gaps, and annotate
    their root allocs for the subsequent MarkStrideAlign pass to skip.
  }];
  let constructor = "mlir::hivm::createPreMarkStrideAlignPass()";
  let dependentDialects = ["mlir::func::FuncDialect",
                           "mlir::memref::MemRefDialect", "hivm::HIVMDialect",
                           "annotation::AnnotationDialect",
  ];
}

def MarkStrideAlign : HIVMPass<"hivm-mark-stride-align", "func::FuncOp"> {
  let summary =
      "Automatically annotate stride_align marks for operands of hivm ops";
  let description = [{
    For all hivm ops, annotate their memref operands with storage_align marks automatically
  }];
  let constructor = "mlir::hivm::createMarkStrideAlignPass()";
  let dependentDialects = ["mlir::memref::MemRefDialect", "hivm::HIVMDialect",
                           "annotation::AnnotationDialect",
  ];
}

def EnableStrideAlign : HIVMPass<"hivm-enable-stride-align", "ModuleOp"> {
  let summary = "Align memref allocations according to stride align marks";
  let description = [{
    Re-allocate memrefs according to anntations of storage_align marks.
    ModuleOp scope is required so FuncOp-parallel nesting cannot race when
    aligned allocs propagate through func.call into VF callees.
  }];
  let constructor = "mlir::hivm::createEnableStrideAlignPass()";
  let dependentDialects = ["mlir::memref::MemRefDialect",
                           "annotation::AnnotationDialect",
                           "arith::ArithDialect",
  ];
}

def LiftLowestStride : HIVMPass<"hivm-lift-lowest-stride", "func::FuncOp"> {
  let summary = "Lift lowest stride of operands of hivm ops";
  let description = [{
    For most hivm structured op, lift the lowest stride of operands,
    if the last dim is not contiguous.

    Exceptions: MacroOp and VArangeOp.

    For example, the type of operand is memref<16xf16, strided<[8]>>,
    after LiftLowestStride, the type would be
    memref<16x1xf32, strided<[8, 1]>> with contiguous last dim.
  }];
  let constructor = "mlir::hivm::createLiftLowestStridePass()";
  let dependentDialects = ["mlir::memref::MemRefDialect", "hivm::HIVMDialect",
  ];
}

def ReduceRankSubview : HIVMPass<"hivm-reduce-rank-subview", "func::FuncOp"> {
  let summary = "Reduce rank using subview";
  let constructor = "mlir::hivm::createReduceRankSubviewPass()";
  let dependentDialects = ["mlir::memref::MemRefDialect", "hivm::HIVMDialect",
  ];
}

def InlineOTFBroadcast : HIVMPass<"hivm-inline-otf-broadcast", "func::FuncOp"> {
  let summary = "Inline OTF broadcast";
  let constructor = "mlir::hivm::createInlineOTFBroadcastPass()";
  let dependentDialects = ["mlir::memref::MemRefDialect", "hivm::HIVMDialect",
  ];
}

def InlineLoadCopy : HIVMPass<"hivm-inline-load-copy", "func::FuncOp"> {
  let summary = "Inline Copied load";
  let constructor = "mlir::hivm::createInlineLoadCopyPass()";
  let dependentDialects = ["mlir::memref::MemRefDialect", "hivm::HIVMDialect",
  ];
}

def InitEntryKernel : HIVMPass<"hivm-init-entry-kernel", "func::FuncOp"> {
  let summary = "Insert set_mask_norm() at the beginning of entry kernel";
  let constructor = "mlir::hivm::createInitEntryKernelPass()";
  let dependentDialects = ["hivm::HIVMDialect", ];
}

def OptimizeTransposePlacement
    : HIVMPass<"hivm-optimize-transpose-placement", AnyOp,
               [MixKernel, PureAicKernel]> {
  let summary = "Sink vtranspose to an absorbable fixpipe (regbase)";
  let constructor = "mlir::hivm::createOptimizeTransposePlacementPass()";
  let dependentDialects = ["hivm::HIVMDialect", "arith::ArithDialect",
                           "tensor::TensorDialect"];
  let options = [Option<
      "dumpDir", "dump-dir", "std::string",
      /*default=*/"\"\"",
      "Write one Mermaid .mmd graph per analyzed candidate into this "
      "directory. Empty disables dumping.">];
}

def InlineFixpipe
    : HIVMPass<"hivm-inline-fixpipe", AnyOp, [MixKernel, PureAicKernel], true> {
  // Inlining can drop vector ops that made an earlier classification MIX.
  let summary = "Convert ops to HIVM Fixpipe op";
  let constructor = "mlir::hivm::createInlineFixpipePass()";
  let dependentDialects = ["hivm::HIVMDialect",
                           "bishengir::memref_ext::MemRefExtDialect",
                           "annotation::AnnotationDialect"];
  let options = [Option<
      "inlineQuantScale", "inline-quant-scale", "bool",
      /*default=*/"false",
      "Inline a scalar vmul quantization scale into fixpipe on "
      "register-based targets.">];
}

def InsertFixpipe
    : HIVMPass<"hivm-insert-fixpipe", AnyOp, [MixKernel, PureAicKernel]> {
  let summary = "Insert HIVM Fixpipe ops";
  let constructor = "mlir::hivm::createInsertFixpipePass()";
  let dependentDialects = ["hivm::HIVMDialect",
                           "bishengir::memref_ext::MemRefExtDialect",
                           "bufferization::BufferizationDialect"];
}

def TileBatchMMIntoLoop : HIVMPass<"hivm-tile-batchmm-into-loop",
                                   "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary = "Tile batch matmul into loop with iteration on batch dimension";
  let constructor = "mlir::hivm::createTileBatchMMIntoLoopPass()";
  let dependentDialects = ["hivm::HIVMDialect"];
  let options = [Option<
      "keepRegBaseBatch", "keep-regbase-batch", "bool",
      /*default=*/"false",
      "Leave a RegBase batch matmul untiled so it can lower to the batched "
      "mmad macro">];
}

def LiftZeroRank : HIVMPass<"hivm-lift-zero-rank", "func::FuncOp"> {
  let constructor = "mlir::hivm::createLiftZeroRankPass()";
  let dependentDialects = ["arith::ArithDialect", "memref::MemRefDialect"];
}

def InsertLoadStoreForMixCV
    : HIVMPass<"hivm-insert-load-store-for-mix-cv",
               "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary = "insert load store op for mix cv";
  let constructor = "mlir::hivm::createInsertLoadStoreForMixCVPass()";
  let dependentDialects = ["hivm::HIVMDialect",
                           "bishengir::memref_ext::MemRefExtDialect",
                           "bufferization::BufferizationDialect",
                           "annotation::AnnotationDialect"];
  let options = [Option<"enableLegacy", "enable-legacy", "bool",
                        /*default=*/"false",
                        "Run legacy logic for insert load store op for mix cv">,
                 Option<"target", "target", "std::string",
                        /*default=*/"\"Ascend910B1\"", "Target device name">,
                 Option<"disableTightCoupledBuffer",
                        "disable-tight-coupled-buffer", "bool",
                        /*default=*/"false",
                        "Disable Tight Coupled Buffer Allocation">,
                 Option<"inferFixpipeDmaMode", "infer-fixpipe-dma-mode", "bool",
                        /*default=*/"false",
                        "Infer fixpipe dma_mode from source/destination shape "
                        "compatibility.">];
}

def InsertCVTightCoupledBuffer
    : HIVMPass<"hivm-insert-cv-tight-coupled-buffer",
               "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary = "insert cv tight coupled buffer for mix cv";
  let constructor = "mlir::hivm::createInsertCVTightCoupledBufferPass()";
  let dependentDialects = ["hivm::HIVMDialect",
                           "bufferization::BufferizationDialect",
                           "annotation::AnnotationDialect"];
  let options = [Option<"onlyInsertTightlyCoupledBuffer",
                        "only-insert-tightly-coupled-buffer", "bool",
                        /*default=*/"false",
                        "only insert tightly coupled buffer">];
}

def InsertLoadStoreForScalar
    : HIVMPass<"hivm-insert-load-store-for-scalar",
               "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary = "Insert explicit load/store boundaries for scalar values "
                "crossing vector and cube cores";
  let constructor = "mlir::hivm::createInsertLoadStoreForScalarPass()";
  let dependentDialects = ["hivm::HIVMDialect",
                           "bishengir::memref_ext::MemRefExtDialect",
                           "bufferization::BufferizationDialect",
                           "annotation::AnnotationDialect"];
}

def InsertInferWorkSpaceSizeFunc
    : HIVMPass<"hivm-insert-infer-workspace-size-func", "ModuleOp"> {
  let summary = "Insert infer-workspace callback func for host";
  let description =
      "Calculate total static workspace size after plan-workspace "
      "pass and then create host callback to return this size";

  let constructor = "mlir::hivm::createInsertInferWorkSpaceSizeFuncPass()";
  let dependentDialects = ["memref::MemRefDialect", "hivm::HIVMDialect",
                           "bishengir::memref_ext::MemRefExtDialect"];
}

def BindWorkSpaceArg : HIVMPass<"hivm-bind-workspace-arg", "func::FuncOp"> {
  let summary = "Bind func augument with hacc.workspace to AllocWorkspaceOp";

  let constructor = "mlir::hivm::createBindWorkSpaceArgPass()";
  let dependentDialects = ["memref::MemRefDialect", "hivm::HIVMDialect",
                           "bishengir::memref_ext::MemRefExtDialect"];

  let options = [Option<
      "enableSubWorkspace", "enable-sub-workspace", "bool",
      /*default=*/"false",
      "Insert sub workspace argument and bind to sub workspace">];
}

def BindSyncBlockLockArg
    : HIVMPass<"hivm-bind-sync-block-lock-arg", "func::FuncOp"> {
  let summary =
      "Bind func augument with hacc.syncblocklock to CreateSyncBlockLockOp";

  let constructor = "mlir::hivm::createBindSyncBlockLockArgPass()";
  let dependentDialects = ["memref::MemRefDialect", "hivm::HIVMDialect"];
}

def SyncBlockHoisting : HIVMPass<"hivm-sync-block-hoisting", "func::FuncOp"> {
  let summary =
      "Hoist syncblock lock and unlock operation to the parent region "
      "if it is in the scf.for or scf.while";

  let constructor = "mlir::hivm::createSyncBlockHoistingPass()";
  let dependentDialects = ["memref::MemRefDialect", "hivm::HIVMDialect"];
}

def InsertInferSyncBlockLockNumAndInitFunc
    : HIVMPass<"hivm-insert-infer-sync-block-lock-num-and-init-func",
               "func::FuncOp"> {
  let summary = "Insert infer-sync-block-lock callback func for host";
  let description = "Calculate total static sync block lock num and init"
                    "and then create host callback to return this size";

  let constructor =
      "mlir::hivm::createInsertInferSyncBlockLockNumAndInitFuncPass()";
  let dependentDialects = ["memref::MemRefDialect", "hivm::HIVMDialect"];
}

def LowerCreateSyncBlockLock
    : HIVMPass<"hivm-lower-create-sync-block-lock", "func::FuncOp"> {
  let summary = "Lower CreateSyncBlockLockOp to ViewOp";

  let constructor = "mlir::hivm::createSyncBlockLockLoweringPass()";
  let dependentDialects = ["memref::MemRefDialect", "hivm::HIVMDialect"];
}

def InsertFreeLockVarBeforeReturn
    : HIVMPass<"hivm-insert-free-lock-var-before-return", "ModuleOp"> {
  let summary = "Insert FreeLockVarOp before return to prevent deadlock "
                "when control flow skips sync_block_lock/unlock";
  let description = [{
    When SyncBlockLock/Unlock are in conditional branches (e.g. else block),
    some blocks may not execute them, causing lock_var count mismatch and
    deadlock. This pass inserts FreeLockVarOp before every return.
    Each FreeLockVarOp lowers to one sync_block_lock / sync_block_unlock pair.
  }];
  let constructor = "mlir::hivm::createInsertFreeLockVarBeforeReturnPass()";
  let dependentDialects = ["func::FuncDialect", "hivm::HIVMDialect"];
}

def AutoInferBufferSize
    : HIVMPass<"hivm-auto-infer-buffer-size", "func::FuncOp"> {
  let summary = "Auto infer buffer size for AutoSchedule kernels";
  let description = [{
    Only active on functions marked with the enable_auto_mark_buffer_size
    attribute (set by the HFusion AutoSchedule). Assumes all tile buffers
    of the scheduled kernel hold the same number of elements: derive that
    count from the first existing buffer_size_in_byte mark, then annotate
    every unmarked dynamic memref.alloc with a buffer_size_in_byte mark
    computed from the count and the alloc's element width. This is a
    coarse fallback heuristic; precise per-value inference is done by
    hivm-infer-buffer-size-from-slice, which skips allocs already marked
    here.
  }];

  let constructor = "mlir::hivm::createAutoInferBufferSizePass()";
  let dependentDialects = ["annotation::AnnotationDialect"];
}

def InsertWorkSpaceForMixCV : HIVMPass<"insert-workspace-for-mix-cv",
                                       AnyOp, [MixKernel, PureAicKernel]> {
  let summary = "insert workspace for mix cv";
  let constructor = "mlir::hivm::createInsertWorkSpaceForMixCVPass()";
  let dependentDialects = ["hivm::HIVMDialect",
                           "bishengir::memref_ext::MemRefExtDialect",
                           "bufferization::BufferizationDialect",
                           "annotation::AnnotationDialect"];
}

def HIVMInlineOTFLoadStore
    : HIVMPass<"hivm-inline-otf-load-store", "func::FuncOp"> {
  let summary = "On the fly Inline Load and Store operations";
  let constructor = "mlir::hivm::createHIVMInlineOTFLoadStorePass()";
  let dependentDialects = ["bufferization::BufferizationDialect",
                           "memref::MemRefDialect", "tensor::TensorDialect",
                           "hivm::HIVMDialect"];
}

def AnalyzeArithVectorMask
    : HIVMPass<"arith-vector-mask-analyze", "func::FuncOp"> {
  let summary = "Analyze arith/vector mask to eliminate select OP";
  let constructor = "mlir::hivm::createArithVectorMaskAnalysisPass()";
  let dependentDialects = ["arith::ArithDialect", "vector::VectorDialect",
                           "annotation::AnnotationDialect"];
}

def AnnotateVFAlias : HIVMPass<"hivm-annotate-vf-alias", "func::FuncOp"> {
  let summary = "Annotate alias info within VF";
  let constructor = "mlir::hivm::createAnnotateVFAliasPass()";
  let dependentDialects = ["func::FuncDialect", "LLVM::LLVMDialect",
                           "memref::MemRefDialect", "vector::VectorDialect"];
}

def TileAndBindSubBlock
    : HIVMPass<"hivm-bind-sub-block", "ModuleOp", [MixKernel, PureAicKernel]> {
  let summary = "tile and bind sub block";
  let constructor = "mlir::hivm::createTileAndBindSubBlockPass()";
  let dependentDialects = ["annotation::AnnotationDialect", "func::FuncDialect",
                           "hivm::HIVMDialect",
                           "bufferization::BufferizationDialect",
                           "scope::ScopeDialect"];
  let options = [Option<
                     // TODO: Please remove the strictMode option,
                     "strictMode", "strict-mode", "bool",
                     /*default=*/"true",
                     "Run on strict mode when bubble up extract slice">,
                 Option<"enableTile", "enable-tile", "bool",
                        /*default=*/"true", "Enable TileAndBindSubBlock pass">,
                 Option<"batchMatmul", "batch-matmul", "bool",
                        /*default=*/"false",
                        "Roll back to CV1:1 when a fixpipe destination is "
                        "tiled on a dim the "
                        "dual-dst split cannot express, which a batched matmul "
                        "draining into UB "
                        "produces">];
}

def PartitionAndBindSubBlock
    : HIVMPass<"hivm-partition-and-bind-sub-block",
               "ModuleOp", [MixKernel, PureAicKernel]> {
  let summary =
      "Lower {sub_block = n} scope.scope regions to operand-parallel guards";
  let constructor = "mlir::hivm::createPartitionAndBindSubBlockPass()";
  let options = [Option<
      "pinFreeNodes", "pin-free-nodes", "bool",
      /*default=*/"false",
      "Testing only: pin every free op to sub-block 0 instead of "
      "load-balancing across both AIV sub-cores">];
  let dependentDialects = ["scope::ScopeDialect", "hivm::HIVMDialect",
                           "scf::SCFDialect", "arith::ArithDialect",
                           "tensor::TensorDialect", "func::FuncDialect"];
}

def SubBlockGuardCleanup : HIVMPass<"hivm-sub-block-guard-cleanup",
                                    "ModuleOp", [MixKernel, PureAicKernel]> {
  let summary = "Clean up value-returning operand-parallel sub-block guards";
  let description = [{
    STAGE 3 of operand-parallel sub-block partition. Runs after bufferization +
    DropEquivalentBufferResults. Cleans up each value-returning
    `scf.if (get_sub_block_idx() == n) -> memref { ...; yield %out } else
    { yield %init }` via three single-concern components: (1) bubble metadata-only
    memref views (expand_shape/collapse_shape/cast) off the then-yields so the
    then-output is a bare alloc (formerly a separate pre-bufferize pass); (2) fold
    the redundant UB->UB copies bufferization left in the then block -- both the
    scope-OUTPUT reconciliation copy and the read-only INPUT staging copy; (3)
    make the guard result-free by hoisting the then-branch's own output alloc
    above the guard and dropping the else. The dead else-init allocs then DCE
    away. Guards are matched structurally by their `get_sub_block_idx() == const`
    predicate (bufferization drops discardable attrs but leaves this index-domain
    condition intact); only partition guards stay result-bearing here.
  }];
  let constructor = "mlir::hivm::createSubBlockGuardCleanupPass()";
  let dependentDialects = ["hivm::HIVMDialect", "scf::SCFDialect",
                           "arith::ArithDialect", "memref::MemRefDialect"];
}

def HIVMBubbleUpExtractSlice
    : HIVMPass<"hivm-bubble-up-extract-slice", "func::FuncOp"> {
  let summary = "tile and bind sub block";
  let constructor = "mlir::hivm::createHIVMBubbleUpExtractSlicePass()";
  let dependentDialects = ["annotation::AnnotationDialect", "func::FuncDialect",
                           "hivm::HIVMDialect"];
  let options = [Option<"strictMode", "strict-mode", "bool",
                        /*default=*/"true",
                        "Run on strict mode when bubble up extract slice">];
}

def HIVMVectorize : HIVMPass<"hivm-vectorize", "ModuleOp"> {
  let summary = "Vectorize tensor-level HIVM computation";
  let description = [{
    Module-level entry point for tensor-level HIVM vectorization.
    Applies the embedded @hivm_vectorize sequence to the module.
  }];
  let options = [Option<"phase", "phase", "std::string", [{"tensor"}],
                        "Vectorizer-owned phase: tensor, buffers, "
                        "prepare-buffers, align, tail, backend">];
  let constructor = "mlir::hivm::createHIVMVectorizePass()";
  let dependentDialects = ["transform::TransformDialect"];
}

def InsertInitAndFinishForDebug
    : HIVMPass<"hivm-insert-init-and-finish-for-debug"> {
  let summary = "insert init and finish for debug";
  let constructor = "mlir::hivm::createInsertInitAndFinishForDebugPass()";
  let dependentDialects = ["hivm::HIVMDialect"];
}

def FinalizeProtonScopes : HIVMPass<"hivm-finalize-proton-scopes", "ModuleOp"> {
  let summary = "Remove empty per-core Proton scopes and materialize outer drains";
  let description = [{
    Run this pass after core splitting and before `-convert-hivm-to-std`.
    It removes empty scope pairs and materializes the drain requested by
    `hivm.proton_outer_drain` on each surviving outer scope end.
  }];
  let constructor = "mlir::hivm::createFinalizeProtonScopesPass()";
  let dependentDialects = ["arith::ArithDialect", "hivm::HIVMDialect"];
}

def MarkDisableLoad : HIVMPass<"hivm-mark-disable-load", "ModuleOp"> {
  let summary = "mark scalar and structured loads that need to disable dcache";
  let constructor = "mlir::hivm::createMarkDisableLoadPass()";
  let dependentDialects = ["hivm::HIVMDialect", "memref::MemRefDialect"];
}

def MarkSyncBlockLockWithSubblock
    : HIVMPass<"hivm-mark-sync-block-lock-with-subblock",
               "ModuleOp", [MixKernel, PureAicKernel]> {
  let summary = "Mark sync_block_lock and sync_block_unlock ops with "
                "sync_block_lock_with_subblock tag when they are not inside "
                "limit_sub_block_id0 if op in mix module";
  let description = [{
    When the module is mix type, this pass marks sync_block_lock and
    sync_block_unlock ops that are NOT inside an scf.if op with
    limit_sub_block_id0 attribute. The marked ops get a sync_block_lock_with_subblock
    attribute to indicate they should use subblockid-based block_idx calculation
    (get_block_idx * get_subblocknum + get_subblockid).
  }];
  let constructor = "mlir::hivm::createMarkSyncBlockLockWithSubblockPass()";
  let dependentDialects = ["hivm::HIVMDialect", "scf::SCFDialect"];
}

def InsertNZ2NDForDebug : HIVMPass<"hivm-insert-nz2nd-for-debug",
                                   AnyOp, [MixKernel, PureAicKernel]> {
  let summary = "insert nz2nd for debug";
  let constructor = "mlir::hivm::createInsertNZ2NDForDebugPass()";
  let dependentDialects = ["hivm::HIVMDialect",
                           "bishengir::memref_ext::MemRefExtDialect",
                           "bufferization::BufferizationDialect"];
}

def InsertL12UBForDebug : HIVMPass<"hivm-insert-l12ub-for-debug",
                                   AnyOp, [MixKernel, PureAicKernel]> {
  let summary = "insert l12ub for debug";
  let constructor = "mlir::hivm::createInsertL12UBForDebugPass()";
  let dependentDialects = ["hivm::HIVMDialect",
                           "bishengir::memref_ext::MemRefExtDialect",
                           "bufferization::BufferizationDialect"];
}

def CVPipelining
    : HIVMPass<"cv-pipelining", "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary =
      "Cube and vector core pipelining for multi-buffer'ed mix-cv ops";
  let constructor = "mlir::hivm::createCVPipeliningPass()";
  let dependentDialects = ["hivm::HIVMDialect", "scf::SCFDialect",
                           "mlir::scope::ScopeDialect",
                           "bishengir::memref_ext::MemRefExtDialect",
                           "annotation::AnnotationDialect"];
  let options =
      [Option<"setDepthInUnrollMode", "set-depth-in-unroll-mode", "int",
              /*default=*/"-1", "Specify pipeline depth for cv-pipelining.">,
       Option<"pipelineMode", "pipeline-mode", "CVPipelineMode",
              "CVPipelineMode::Skew", "Pipeline mode for CV-pipelining.",
              [{::llvm::cl::values(
               clEnumValN(CVPipelineMode::Unroll, "unroll",
                          "Standard unroll-mode pipelining"),
               clEnumValN(CVPipelineMode::Skew, "skew",
                          "Skew/preload-mode pipelining"),
               clEnumValN(CVPipelineMode::Dynamic, "dynamic",
                          "Dyanmic-mode pipelining (developing)"))}]>,
       Option<"enableLazyLoading", "enable-lazy-loading", "bool",
              /*default=*/"false",
              "Allow load ops to be cloned into multiple work items "
              "to reduce intermediate buffer expansion">,
       Option<"bypassShapeRegistry", "bypass-shape-registry", "bool",
              /*default=*/"false",
              "Bypass shape registry check for registered-kernel "
              "CV-pipelining heuristics">,
       Option<"enablePreload", "enable-preload", "bool",
              /*default=*/"false",
              "Enable registered-kernel CV-pipelining heuristics">,
       Option<"schedulerMode", "scheduler", "CVSchedulerMode",
              "CVSchedulerMode::Default",
              "Scheduler mode for CV-pipelining partition.",
              [{::llvm::cl::values(
               clEnumValN(CVSchedulerMode::Default, "default",
                          "Default WorklistBuilder-based partitioning"),
               clEnumValN(CVSchedulerMode::Sms, "sms",
                          "SMS stage-level scheduling partitioning"))}]>,
       Option<"smsFailOnFallback", "sms-fail-on-fallback", "bool",
              /*default=*/"false",
              "When true, treat SMS scheduler failure as a compilation error "
              "instead of silently falling back to the default scheduler. "
              "Useful for batch testing SMS enablement rates.">];
}

def NormalizeWorkspaceStore
    : HIVMPass<"normalize-workspace-store", "func::FuncOp",
               [MixKernel, PureAicKernel]> {
  let summary = "Rewrite workspace tensor stores to memref stores followed by "
                "to_tensor for CV pipelining v2";
  let constructor = "mlir::hivm::createNormalizeWorkspaceStorePass()";
  let dependentDialects = ["annotation::AnnotationDialect",
                           "hivm::HIVMDialect",
                           "bishengir::memref_ext::MemRefExtDialect",
                           "bufferization::BufferizationDialect",
                           "memref::MemRefDialect"];
}

def OutlineCVScopes
    : HIVMPass<"outline-cv-scopes", "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary = "Partition mixed-core loops into scoped work items for CV pipelining v2";
  let constructor = "mlir::hivm::createOutlineCVScopesPass()";
  let dependentDialects = ["hivm::HIVMDialect", "scf::SCFDialect",
                           "mlir::scope::ScopeDialect",
                           "bishengir::memref_ext::MemRefExtDialect",
                           "bufferization::BufferizationDialect",
                           "memref::MemRefDialect"];
}

def MergeCVScopes
    : HIVMPass<"merge-cv-scopes", "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary = "Merge compatible CV scopes according to pipelining v2 rules";
  let constructor = "mlir::hivm::createMergeCVScopesPass()";
  let dependentDialects = ["hivm::HIVMDialect", "scf::SCFDialect",
                           "mlir::scope::ScopeDialect",
                           "bishengir::memref_ext::MemRefExtDialect",
                           "bufferization::BufferizationDialect",
                           "memref::MemRefDialect", "tensor::TensorDialect",
                           "arith::ArithDialect"];
}

def IntraStageScheduling
    : HIVMPass<"intra-stage-scheduling", "func::FuncOp",
               [MixKernel, PureAicKernel]> {
  let summary = "Schedule cross-core producers and consumers within CV scopes";
  let description = [{
    Runs after MergeCVScopes, scheduling inside a stage rather than across
    stages. For every vector scope followed by a cube scope in the same block,
    the operations producing the values that cube scope reads are grouped into
    one new scope placed at the beginning of the vector scope's body, so the
    cube can start as soon as that group retires. The group is closed under
    its dependencies, including the cross-core copy that fills the L1 buffer
    the cube reads, and carries a `vf-scope` attribute. Transitive users of
    the handoff operations within the vector stage join the group with their
    local operand definitions when moving them preserves memory ordering.
    The stage return and other scopes bound the search. Inside the group,
    independent consumer chains can run beside their producers so vector
    fusion can reuse shared values.
    A vector scope is left unchanged when it returns no value,
    when no following cube scope reads its results, or when every one of its
    results feeds that cube scope.

    In both vector and cube scopes, consumers of results from the other core
    are then sunk into a trailing `vf-scope` group, allowing independent work
    to run before waiting for the cross-core dependency. Transitive users,
    including uses captured by nested regions, and memory-dependent operations
    stay with the consumers. Scopes with no consumers to move are unchanged.
  }];
  let constructor = "mlir::hivm::createIntraStageSchedulingPass()";
  let dependentDialects = ["hivm::HIVMDialect", "mlir::scope::ScopeDialect",
                           "memref::MemRefDialect"];
}

def PipelineStaging
    : HIVMPass<"pipeline-staging", "func::FuncOp"> {
  let summary = "Assign preload number to scopes";
  let constructor = "mlir::hivm::createPipelineStagingPass()";
  let dependentDialects = ["hivm::HIVMDialect", "scf::SCFDialect",
                           "mlir::scope::ScopeDialect",
                           "bishengir::memref_ext::MemRefExtDialect",
                           "bufferization::BufferizationDialect",
                           "memref::MemRefDialect"];
  let options = [Option<"maxPipelineMultibuffer", "max-pipeline-multibuffer", "unsigned",
                        /*default=*/"0",
                        "Maximum pipeline multibuffer.">];
}

def CVLazyLoad : HIVMPass<"cv-lazy-load", "func::FuncOp"> {
  let summary = "Reload read-only GM tensors in consuming preload stages";
  let description = [{
    Runs after PipelineStaging and before WrapCVPreloadScopes. Clones a GM
    load and its address, padding, cast and tensor-view operations into a consuming
    VECTOR scope only when its preload number differs from the producer's.
    Retains early loads needed for Cube inputs and removes unused scope results
    to avoid keeping tensor snapshots live across preload stages.

    Distinct GM roots are assumed independent. A write through any view of the
    loaded GM root in the pipelined loop prevents rematerialization, including
    writes in other stages or iterations. Unknown effects also prevent it.
  }];
  let constructor = "mlir::hivm::createCVLazyLoadPass()";
  let dependentDialects = ["hivm::HIVMDialect", "mlir::scope::ScopeDialect",
                           "bufferization::BufferizationDialect",
                           "memref::MemRefDialect", "tensor::TensorDialect"];
}

def SaveCVPipelineSnapshot
    : HIVMPass<"save-cv-pipeline-snapshot", "func::FuncOp"> {
  let summary = "Clone a function before OutlineCVScopes";
  let description = [{
    Runs immediately before OutlineCVScopes. Stores a private clone of each
    function that contains a loop. The eligibility and UB guards can restore
    the clone if either rejects a loop. The clone is marked with
    `hivm.cv_pipeline_snapshot` and is skipped by the PipelineV2 passes.
  }];
  let constructor = "mlir::hivm::createSaveCVPipelineSnapshotPass()";
  let dependentDialects = ["func::FuncDialect"];
}

def EraseCVPipelineSnapshots
    : HIVMPass<"erase-cv-pipeline-snapshots", "ModuleOp"> {
  let summary = "Erase PipelineV2 function snapshots";
  let description = [{
    Deletes the private clones created by SaveCVPipelineSnapshot after
    both PipelineV2 guards have run.
  }];
  let constructor = "mlir::hivm::createEraseCVPipelineSnapshotsPass()";
  let dependentDialects = ["func::FuncDialect"];
}

def GuardCVPipelineEligibility
    : HIVMPass<"guard-cv-pipeline-eligibility", "func::FuncOp"> {
  let summary = "Skip PipelineV2 for a lone merged CV scope";
  let description = [{
    Runs after MergeCVScopes and before IntraStageScheduling. If the only
    direct scope of a pipelined loop is marked cv_merged_scope, restore the
    function saved before OutlineCVScopes. Nested scopes belong to the same
    stage. Without a snapshot, inline the rejected loops' scopes and remove
    preload attributes.
  }];
  let constructor = "mlir::hivm::createGuardCVPipelineEligibilityPass()";
  let dependentDialects = ["hivm::HIVMDialect", "scf::SCFDialect",
                           "mlir::scope::ScopeDialect"];
}

def GuardCVPipelineUB
    : HIVMPass<"guard-cv-pipeline-ub", "func::FuncOp"> {
  let summary = "Drop PipelineV2 preload when cross-scope UB exceeds capacity";
  let description = [{
    Runs after CVLazyLoad. Estimates UB for tensors passed across scopes and
    for UB tightly-coupled buffers. The multibuffer factor of a value is one
    plus the largest preload_num gap between its producer and any consumer.
    Because cube:vector is 1:2, the estimate is compared with twice the UB
    budget. Above that budget the function body is replaced with the clone
    saved before OutlineCVScopes. Without that clone, the pipelined scopes
    are inlined and preload attributes are removed.
  }];
  let constructor = "mlir::hivm::createGuardCVPipelineUBPass()";
  let dependentDialects = ["hivm::HIVMDialect", "scf::SCFDialect",
                           "mlir::scope::ScopeDialect",
                           "annotation::AnnotationDialect",
                           "bufferization::BufferizationDialect",
                           "memref::MemRefDialect"];
  let options = [Option<"simtVFDynamicSize", "simt-vf-dynamic-size", "int",
                        /*default=*/"216",
                        "MIX/SIMT UB budget in KiB. Matches PlanMemory.">];
}

def WrapCVPreloadScopes
    : HIVMPass<"wrap-cv-preload-scopes", "func::FuncOp"> {
  let summary = "Wrap same-stage CV scopes in one preload scope";
  let description = [{
    Runs last in PipelineV2, after PipelineStaging. Preserves inner core
    scopes and intervening operations while moving preload metadata to one
    enclosing scope per stage. Values used outside a group are returned by
    its wrapper. Singleton stages and unrelated loops are left unchanged.
  }];
  let constructor = "mlir::hivm::createWrapCVPreloadScopesPass()";
  let dependentDialects = ["hivm::HIVMDialect", "mlir::scope::ScopeDialect"];
}

def AutoBlockifyParallelLoop
    : HIVMPass<"auto-blockify-parallel-loop", "func::FuncOp"> {
  let summary = "Enable auto loop on blocks when logical blocknum is larger "
                "than physical one";
  let constructor = "mlir::hivm::createAutoBlockifyParallelLoopPass()";
  let dependentDialects = ["hivm::HIVMDialect", "hacc::HACCDialect"];
  let options = [Option<"enableContinuousBinding", "enable-continuous-binding",
                         "bool", /*default=*/"false",
                         "Bind each physical core to a contiguous logical block "
                         "range with unit step instead of the legacy stride">];
}

def ComposeCollapseExpand : HIVMPass<"compose-collapse-expand"> {
  let summary = "compose collapse and expand op";
  let constructor = "mlir::hivm::createComposeCollapseExpandPass()";
}

def InferSimtVFMemEffect : HIVMPass<"infer-simt-vf-memory-effect"> {
  let summary = "Infer simt vf func args memory effect";
  let constructor = "mlir::hivm::createInferSimtVFMemEffectPass()";
}

def InferSimtVFMemScopeHint
    : HIVMPass<"infer-simt-vf-memory-scope-hint", "ModuleOp"> {
  let summary = "Infer memory scope hints for simt vf arguments";
  let constructor = "mlir::hivm::createInferSimtVFMemScopeHintPass()";
  let dependentDialects = ["hivm::HIVMDialect", "memref::MemRefDialect"];
}

def MaterializeSimtVFMemScope
    : HIVMPass<"materialize-simt-vf-memory-scope", "ModuleOp"> {
  let summary = "Materialize explicit memory scopes inside split simt modules";
  let constructor = "mlir::hivm::createMaterializeSimtVFMemScopePass()";
  let dependentDialects = ["hivm::HIVMDialect", "memref::MemRefDialect"];
}

def SIMTVFSubTiling : HIVMPass<"hivm-simt-vf-sub-tiling", "ModuleOp"> {
  let summary = "Split oversized SIMT VF tiles into serial smaller tiles";
  let constructor = "mlir::hivm::createSIMTVFSubTilingPass()";
  let dependentDialects = ["annotation::AnnotationDialect",
                           "arith::ArithDialect",
                           "bufferization::BufferizationDialect",
                           "func::FuncDialect", "hivm::HIVMDialect",
                           "memref::MemRefDialect", "scf::SCFDialect",
                           "tensor::TensorDialect"];
  let options = [Option<
      "maxTileSize", "max-tile-size", "int64_t",
      /*default=*/"64",
      "Maximum per-tile size on the selected SIMT tiling dimension">];
}

def SplitSimtModule : HIVMPass<"split-simt-module"> {
  let summary = "Split simt module for every simt vf";
  let constructor = "mlir::hivm::createSplitSimtModulePass()";
}

def MarkSimtScopeNoInline : HIVMPass<"mark-simt-scope-no-inline", "ModuleOp"> {
  let summary =
      "Mark SIMT scopes no_inline so inline-scope keeps them outlined";
  let description = [{
    SIMT scopes are lowered to independent SIMT vector functions by the mixed
    SIMD/SIMT pipeline and must stay outlined. This pass marks every
    `vector_mode = "simt"` scope `no_inline` so the generic inline-scope pass
    does not merge them back into the caller.
  }];
  let constructor = "mlir::hivm::createMarkSimtScopeNoInlinePass()";
  let dependentDialects = ["scope::ScopeDialect"];
}

def InlineVFScope : HIVMPass<"hivm-inline-vf-scope", "ModuleOp"> {
  let summary = "Inline vf-scope regions nested within preload scopes.";
  let description = [{
    Inlines `scope.scope` ops carrying the `vf-scope` attribute that are nested
    inside a parent preload `scope.scope` with a core-type attribute after
    vector function outlining.
  }];
  let constructor = "mlir::hivm::createInlineVFScopePass()";
  let dependentDialects = ["scope::ScopeDialect", "hivm::HIVMDialect"];
}

def InsertAllocBasePlaceholder
    : HIVMPass<"insert-alloc-base-placeholder", "ModuleOp"> {
  let summary = "Insert placeholder memref.alloc with a dummy size";
  let constructor = "mlir::hivm::createInsertAllocBasePlaceholderPass()";
}

def WriteBackShared : HIVMPass<"write-back-shared", "ModuleOp"> {
  let summary = "Set the actual size of memref.alloc which represent used "
                "shared memory in simt vf";
  let constructor = "mlir::hivm::createWriteBackSharedPass()";
}

def TileCubeVectorLoop : HIVMPass<"tile-cube-vector-loop", "ModuleOp"> {
  let summary = "Tile cube and vector loops on local buffer";
  let description = [{
    This pass will attemp to tile cube and vector ops again on the
    local buffer because:
      1. we can reduce the amount of inter-core synchronizations,
         which is costly.
      2. we can make the tiling size bigger.
  }];
  let constructor = "mlir::hivm::createTileCubeVectorLoopPass()";
  let options =
      [Option<"tiledMixVectorLoopNumber", "tile-mix-vector-loop", "unsigned",
              /*default=*/"1",
              "The trip count of the tiled vector loop for mix kernels">,
       Option<"tiledMixCubeLoopNumber", "tile-mix-cube-loop", "unsigned",
              /*default=*/"1",
              "The trip count of the tiled cube loop for mix kernels">,
       Option<"adaptiveTileMixLoop", "adaptive-tile-mix-loop", "bool",
              /*default=*/"false",
              "Adaptively select the mix loop trip count so that local buffer "
              "usage stays within capacity">,
       Option<"tileMixMaxLoop", "tile-mix-max-loop", "unsigned",
              /*default=*/"16",
              "Upper bound of the adaptive mix loop trip count">,
  ];
  let dependentDialects = ["transform::TransformDialect"];
}

def ConvertNonContiguousReshapeToCopy
    : HIVMPass<"convert-non-contiguous-reshape-to-copy"> {
  let summary =
      "Generate copy for reassociative reshape that might be non-contiguous";
  let constructor = "mlir::hivm::createNonContiguousReshapeToCopyPass()";
  let dependentDialects = ["memref::MemRefDialect", "hivm::HIVMDialect"];
}

def InsertConvertLayout : HIVMPass<"hivm-insert-convert-layout",
                                   "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary = "Insert convert layout for matmul operations";
  let constructor = "mlir::hivm::createInsertConvertLayoutPass()";
  let dependentDialects = ["hivm::HIVMDialect", ];
}

def PropagateConvertLayout
    : HIVMPass<"hivm-propagate-convert-layout",
               "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary = "Propagate convert layout for matmul operations";
  let constructor = "mlir::hivm::createPropagateConvertLayoutPass()";
  let dependentDialects = ["hivm::HIVMDialect", ];

  let options =
      [Option<"allowAgnosticOps", "allow-agnostic-ops", "bool",
              /*default=*/"false",
              "Enable allow agnostic ops propagate reshape."
              "Currently disabled because other passes has not supported"
              "fractal-layout operations.">,
       Option<"enableElementwisePropagate", "enable-elementwise-propagate",
              "bool",
              /*default=*/"false",
              "Enable elementwise convert layout propagation patterns.">];
}

def LegalizeBoolForSimtVF : HIVMPass<"legalize-bool-for-simtvf"> {
  let summary = "Legalize bool value used in simt vf";
  let constructor = "mlir::hivm::createLegalizeBoolForSimtVFPass()";
}

def InsertMemSemanticForSimtVF : HIVMPass<"insert-memory-semantic-for-simtvf"> {
  let summary = "Insert memory semantic for simt vf";
  let constructor = "mlir::hivm::createInsertMemSemanticForSimtVFPass()";
}

def ConvertLayoutToTranspose
    : HIVMPass<"hivm-convert-layout-to-transpose",
               "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary = "Convert layout to transpose decomposition";
  let constructor = "mlir::hivm::createConvertLayoutToTransposePass()";
  let dependentDialects = ["hivm::HIVMDialect", ];
  let options = [Option<
      "use3dTranspose", "use-3d-transpose", "bool",
      /*default=*/"true",
      "Use staged 3D transpose decomposition for ND->Fractal conversions.">];
}

def CombineOptimizedConvertLayout
    : HIVMPass<"hivm-combine-optimized-convert-layout",
               "func::FuncOp", [MixKernel, PureAicKernel]> {
  let summary =
      "Fold some convert layout patterns and change it into optimized form";
  let constructor = "mlir::hivm::createCombineOptimizedConvertLayoutPass()";
  let dependentDialects = ["hivm::HIVMDialect", ];
  let options =
      [Option<"bypassShapeRegistry", "bypass-shape-registry", "bool",
              /*default=*/"false",
              "Bypass shape registry check for duplicate inserted L1 staging">];
}

def MarkPreAllocation : HIVMPass<"hivm-mark-pre-allocation", "func::FuncOp"> {
  let summary =
      "Propagate the function-level pre-allocation policy to MTE2 DMA ops";
  let description = [{
    When the function carries `hivm.pre_allocation = true` (or the pass-level
    `enable` option is set), mark the L1-targeting MTE2 DMA ops that support
    the hardware control bit (load, copy, nd2nz, nchw2nc1hwc0, nchw2c1hwnc0,
    load_scale) with the `pre_alloc` unit attribute. An op may carry an explicit
    per-op instruction, which has higher priority than the function-level
    policy and the global switch: `pre_alloc` (for example
    `hivm.hir.load ... {pre_alloc}`) forces the control bit on, while
    `no_pre_alloc` forces it off (and wins if both are present). An op with
    neither attribute follows the automatic decision.

    ISA restrictions implemented by the pass (they are hardware requirements
    and still apply to explicit per-op attributes):
    * No NOP/BARRIER is inserted: a pre-allocated MTE2 already ignores prior
      BAR/WAIT_FLAG/GET_BUF/BUF_ALLOC and delays the ROB->destination write
      until the barrier is released.
    * If one mix task has both AIC ND2NZ (MOV to L1) and AIV NDDMA (GM->UB),
      pre-allocation is disabled on both interfaces.
    * If the MTE2 source is produced by an earlier instruction (output/inout/
      workspace argument, computed buffer, or any aliasing prior write), the
      control bit stays clear.
  }];
  let constructor = "mlir::hivm::createMarkPreAllocationPass()";
  let dependentDialects = ["hivm::HIVMDialect"];
  let options = [Option<"enablePreAllocation", "enable", "bool",
                        /*default=*/"false",
                        "Treat every function as opted in regardless of the "
                        "hivm.pre_allocation function attribute.">,
  ];
}

def MarkPreloadBuffers : HIVMPass<"hivm-mark-preload-buffers", "ModuleOp"> {
  let summary = "Mark loop-local buffer slots for preload stages";
  let constructor = "mlir::hivm::createMarkPreloadBuffersPass()";
  let dependentDialects = ["annotation::AnnotationDialect"];
}

def CreatePreload
    : HIVMPass<"create-preload", AnyOp, [MixKernel, PureAicKernel]> {
  let summary = "Create preload for CV pipelining";
  let constructor = "mlir::hivm::createCreatePreloadPass()";
  let dependentDialects = ["memref::MemRefDialect", "hivm::HIVMDialect",
                           "mlir::scope::ScopeDialect",
                           "annotation::AnnotationDialect"];
  let options =
      [Option<"bypassShapeRegistry", "bypass-shape-registry", "bool",
              /*default=*/"false",
              "Bypass shape registry check for same-preload_num multi-scope">,
       Option<
           "enablePreload", "enable-preload", "bool",
           /*default=*/"false",
           "Enable same-preload_num multi-scope when the kernel is registered">,
       Option<
           "workspaceMultiBufferNum", "set-workspace-multibuffer", "unsigned",
           /*default=*/"0",
           "Workspace multibuffer depth; heuristics require a non-zero value">];
}

def PeelPreload
    : HIVMPass<"hivm-peel-preload", AnyOp, [MixKernel, PureAicKernel]> {
  let summary = "Peel preload prologue and epilogue after GraphSync";
  let description = [{
    Peels unit-step preload loops marked with hivm.max_preload_num. Must run
    after hivm-graph-sync-solver so pipe set/wait flags are inserted on the
    structured expanded loop before unrolling.
  }];
  let constructor = "mlir::hivm::createPeelPreloadPass()";
  let dependentDialects = ["arith::ArithDialect", "hivm::HIVMDialect",
                           "scf::SCFDialect"];
}

def RemoveHIVMDataLayoutAnnotation
    : HIVMPass<"hivm-remove-layout-annotation", "func::FuncOp"> {
  let summary = "Remove HIVM data layout annotation";
  let constructor = "mlir::hivm::createRemoveHIVMDataLayoutAnnotationPass()";
  let dependentDialects = ["annotation::AnnotationDialect"];
}

def RemoveCopyOps : HIVMPass<"hivm-remove-copy-ops", "func::FuncOp"> {
  let summary = "Remove redundant copy operations in VF functions";
  let constructor = "mlir::hivm::createRemoveCopyOpsPass()";
  let dependentDialects = ["hivm::HIVMDialect", "memref::MemRefDialect"];
}

def FuseTransposeIntoLoad
    : HIVMPass<"hivm-fuse-transpose-into-load", "func::FuncOp"> {
  let summary = "Fuse linalg.transpose into hivm.hir.load by leveraging DMA "
                "on-the-fly transpose";
  let constructor = "mlir::hivm::createFuseTransposeIntoLoadPass()";
  let dependentDialects = ["arith::ArithDialect",
                           "bufferization::BufferizationDialect",
                           "hivm::HIVMDialect", "linalg::LinalgDialect",
                           "memref::MemRefDialect", "scf::SCFDialect",
  ];
}

def FuseOpIntoLoad : HIVMPass<"hivm-fuse-op-into-load", "ModuleOp"> {
  let summary = "Fuse proven same-function operations into A6 loads";
  let description = [{
    Register the supported static broadcast patterns together.
    The MLIR pattern driver applies them within the nearest A6 module,
    without unrelated folding, constant CSE or region simplification. Nested
    modules are not processed by an outer module invocation. Combined
    pad-to-broadcast chains remain unsupported.
  }];
  let constructor = "mlir::hivm::createFuseOpIntoLoadPass()";
  let dependentDialects = ["arith::ArithDialect",
                           "bufferization::BufferizationDialect",
                           "func::FuncDialect", "hivm::HIVMDialect",
                           "linalg::LinalgDialect", "memref::MemRefDialect",
                           "scf::SCFDialect", "tensor::TensorDialect"];
}

def DecomposeAllocTensorCopy
    : HIVMPass<"hivm-decompose-alloc-tensor-copy", "func::FuncOp"> {
  let summary = "Rewrite bufferization.alloc_tensor(copy...) into an "
                "alloc_tensor + hivm.hir.copy pair";
  let description = [{
    `bufferization.alloc_tensor(copy...)` carries no in-place write, so a
    subsequent One-Shot Bufferization analysis cannot see/deal with the write
    it represents, which blocks the conflict analysis. This pass rewrites it
    into a `bufferization.alloc_tensor` + `hivm.hir.copy` pair;
    `hivm.hir.copy` carries an in-place write, keeping the write visible to
    the following conflict analysis.

    On AIC kernels, copies of broadcast results are instead rewritten as a
    fresh allocation plus a clone of the broadcast writing into it, avoiding
    hivm::copyOp in AIC kernel.

    allocTensorCopyOp should be decomposed before RaW conflict analysis pass
    (TensorCopyInsertion and OneShotBufferize)
  }];
  let constructor = "mlir::hivm::createDecomposeAllocTensorCopyPass()";
  let dependentDialects = ["annotation::AnnotationDialect",
                           "bufferization::BufferizationDialect",
                           "hivm::HIVMDialect", "memref::MemRefDialect",
                           "tensor::TensorDialect"];
}

def FlattenModule : HIVMPass<"hivm-flatten-module", "ModuleOp"> {
  let summary = "Flatten nested sub modules in one top mlir module";
  let constructor = "mlir::hivm::createFlattenModulePass()";
  let dependentDialects = ["hivm::HIVMDialect",
                           "hivm_regbaseintrins::HIVMRegbaseIntrinsDialect",
                           "LLVM::LLVMDialect"];
}

//===----------------------------------------------------------------------===//
// MIX pipeline passes
//===----------------------------------------------------------------------===//

def V2SplitKernel : HIVMPass<"hivm-v2-split-kernel", "ModuleOp"> {
  let summary = "Split a MIX kernel on memref IR";
  let constructor = "mlir::hivm::createV2SplitKernelPass()";
  let dependentDialects = ["arith::ArithDialect", "func::FuncDialect",
                           "hivm::HIVMDialect", "scf::SCFDialect",
                           "scope::ScopeDialect"];
}

// Compute ModuleTargetAnalysis and preserve it. Does not rewrite IR.
def CacheModuleTarget : HIVMPass<"hivm-cache-module-target"> {
  let summary = "Cache the resolved #hacc.target for each module";
  let description = [{
    Builds `ModuleTargetAnalysis` for this pass anchor and preserves it.
    An inner module still overrides an outer module. This is not a
    process-wide target. A later pass that changes `#hacc.target` must not
    preserve the analysis.
  }];
  let constructor = "mlir::hivm::createCacheModuleTargetPass()";
  let dependentDialects = ["hacc::HACCDialect"];
}

// Capability check, scheduled immediately before convert-hivm-to-std.
// The pass walks every CapabilityBinding whose Verify bit is true. A new
// bound op is checked without a hand-written checker.
def VerifyCapability : HIVMPass<"hivm-verify-capability"> {
  let summary = "Check HIVM ops against the selected target capability";
  let description = [{
    This is a target dependent verifier.

    Every generated capability binding with Verify=1 is checked. The pass
    builds the request from that binding and queries that binding's profile.
    It then calls `verifyCapability` on that operation. Every HIVM op has
    this method, and the default returns success(). An op replaces the
    default by declaring `LogicalResult verifyCapability(emit)`. The pass
    supplies `emit`: an error when `strict=true`, a remark when
    `strict=false`. The method writes its diagnostic through `emit` and
    returns failure(). Report mode still succeeds.
    A binding that shares an operation with another key, such as batched
    ND2NZ, sets Verify=0 so the operation is not checked twice. A new
    catalogue namespace is one call in the pass. A new op inside an existing
    catalogue needs no C++ checker.

    When a load or store explicitly sets `l2_cache_mode`, including zero,
    the pass directly checks whether the target supports DMA L2 cache control.

    `#hacc.target` is read with `hacc::utils::getTargetDevice` from the nearest
    enclosing module. A nested module overrides an outer module. A missing
    attribute is reported as missing; this pass does not assume Ascend910B.

    `unknown` means a partial profile, or a missing profile, has no confirmed
    native row. It does not mean the hardware rejects the operation.
    `unsupported` means a complete profile has no native row.
    `invalid-request` means the request does not match the schema. A binding
    that cannot read the operation is reported separately and is not a
    hardware result.

    `strict=true` accepts only `native`. `strict=false` prints the same facts
    as remarks and then succeeds. A successful report-mode run does not prove
    that the operation is legal.
  }];
  let constructor = "mlir::hivm::createVerifyCapabilityPass()";
  let dependentDialects = ["hivm::HIVMDialect", "hacc::HACCDialect"];
  let options = [
    Option<"strict", "strict", "bool", /*default=*/"true",
           "Accept only a native capability request">
  ];
}

def V2VerifyStage : HIVMPass<"hivm-v2-verify-stage", "ModuleOp"> {
  let summary = "Verify the MIX pipeline stage invariants";
  let description = [{
    Debug-only stage checker for the v2 pipeline: asserts that the IR is still
    tensor/memref, still unsplit, and so on at the requested stage.

    TODO(v2): remove this pass from the final pipeline. It only exists while
    the v2 stages are being brought up; the stage mechanism is as short-lived
    as decompose.
  }];
  let constructor = "mlir::hivm::createV2VerifyStagePass()";
  let options = [
    Option<"stage", "stage", "std::string", /*default=*/"\"tail\"",
           "Pipeline stage to verify: tensor, bufferized, planned, solved, "
           "split, tail">
  ];
}

def BmuPlan : HIVMPass<"hivm-bmu-plan", "func::FuncOp"> {
  let summary =
      "Claim local buffer allocations to the BMU runtime ring allocator";
  let description = [{
    Plan one repeating UB loop on supported device entries before static
    memory planning. Try deeper loops first and reserve the original slots
    of all unclaimed allocations. Use one byte layout for the region and
    require space for at least two instances. If no candidate fits, leave
    the function unchanged.
  }];
  let options =
      [Option<
           "enabled", "enabled", "bool", /*default=*/"false",
           "Claim local buffer allocations to the BMU ring, default : false">,
  ];
  let constructor = "mlir::hivm::createBmuPlanPass()";
  let dependentDialects = ["bmu::BMUDialect", "hivm::HIVMDialect",
                           "arith::ArithDialect"];
}
#endif // BISHENGIR_DIALECT_HIVM_TRANSFORMS_PASSES_TD
