//===- Passes.td - Pass pass definition file ---------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_TRITON_TRANSFORMS_PASSES_TD
#define BISHENGIR_DIALECT_TRITON_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def DecomposeFRem : Pass<"decompose-frem", "ModuleOp"> {
  let summary = "Decompose llvm.frem to sub(mul(trunc(div)))";
  let constructor = "bishengir::triton::createDecomposeFRemPass()";
  let dependentDialects = ["LLVM::LLVMDialect", "hivm::HIVMDialect", "hivm_regbaseintrins::HIVMRegbaseIntrinsDialect"];
}


#ifdef BISHENGIR_ENABLE_TRITON_COMPILE

def CatchUnsupportedKernels : Pass<"catch-unsupported-kernels", "mlir::triton::FuncOp"> {
  let summary = "Signals a pass failure when unsupported kernels are detected at the start of the pipeline";
  let constructor = "bishengir::triton::createCatchUnsupportedKernelsPass()";
  let dependentDialects = [];
}

def VerifyNoImplicitSharedMemory
    : Pass<"verify-no-implicit-shared-memory", "mlir::ModuleOp"> {
  let summary = "Reject implicit shared memory in affinity SIMT modules";
  let constructor = "bishengir::triton::createVerifyNoImplicitSharedMemoryPass()";
  let description = [{
    Check the actual ttg.shared size after SIMT shared-memory allocation.
    Affinity tile-level SIMT VFs require it to be present and equal to zero.
  }];
}

def ConvertNonPowerTwoTensors
  : Pass<"convert-non-power-two-tensors", "mlir::triton::FuncOp"> {
  let summary = "Converts tensors with dimension sizes that are not powers of 2 into tensors with powers of 2";
  let constructor = "bishengir::triton::createConvertNonPowerTwoTensorsPass()";
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::triton::TritonDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def ConvertZeroDimTensors
  : Pass<"convert-zero-dim-tensors", "mlir::ModuleOp"> {
  let summary = "Converts 0D tensors into either scalars or 1D tensors depending on usage";
  let constructor = "bishengir::triton::createConvertZeroDimTensorsPass()";
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::triton::TritonDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def SetBishengirSimtOptAttr
    : Pass<"set-bishengir-simt-opt-attr", "mlir::ModuleOp"> {
  let summary = "Set BishengIR SIMT optimization module attribute";
  let description = [{
    Sets the module attribute controlling BishengIR SIMT optimization.
  }];
  let constructor = "bishengir::triton::createSetBishengirSimtOptAttrPass()";

  let options = [
    Option<"simtOptimizationMode", "simt-optimization-mode",
           "int32_t", /*default*/"0",
           "enable optimization for simt">,
  ];
}

def SetAllowGlobalScratchAttr
    : Pass<"set-allow-global-scratch-attr", "mlir::ModuleOp"> {
  let summary = "Set allow global scratch attribute";
  let description = [{
    Sets the module attribute controlling whether global scratch is allowed.
  }];
  let constructor = "bishengir::triton::createSetAllowGlobalScratchAttrPass()";

  let options = [
    Option<"enableGlobalScratchAllocation", "enable-global-scratch-allocation",
          "bool", /*default*/"false",
          "enable global scratch allocation">,
  ];
}

def AdaptTritonIRKernel
   : Pass<"adapt-triton-ir-kernel", "mlir::triton::FuncOp"> {
  let constructor = "bishengir::triton::createAdaptTritonIRKernelPass()";
  let dependentDialects = [
    "mlir::gpu::GPUDialect",
  ];
  let options = [
    Option<"superBlockBarrier", "super-block-barrier",
           "bool", /*default*/"false",
           "Enable/disable super-block barrier lowering">,
  ];
}

def SIMTAutoBlockify
   : Pass<"simt-auto-blockify", "mlir::triton::FuncOp"> {
  let summary = "Blockify Triton SIMT kernels when logical grid is larger than the physical core count";
  let description = [{
    This pass wraps the original Triton kernel body with an outer `scf.for`
    loop so one hardware wave of physical cores can process multiple logical
    programs in batches.
  }];
  let constructor = "bishengir::triton::createSIMTAutoBlockifyPass()";
  let dependentDialects = ["mlir::ascend_dpx::AscendDPXDialect",
                           "mlir::arith::ArithDialect", "mlir::gpu::GPUDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::triton::TritonDialect",
  ];
  let options = [Option<"superBlockFactor", "superblock-factor", "unsigned",
                         /*default=*/"1",
                         "The super-blocking factor (must be a power of 2, "
                         ">= 1). 1 means no super-blocking.">];
}

def SIMTInsertInitAndFinishForDebug
    : Pass<"simt-insert-init-and-finish-for-debug", "mlir::ModuleOp"> {
  let summary = "insert init and finish for debug for pure SIMT mode";
  let constructor = "bishengir::triton::createSIMTInsertInitAndFinishForDebugPass()";
  let dependentDialects = [
    "hacc::HACCDialect", "hivm_regbaseintrins::HIVMRegbaseIntrinsDialect", "LLVM::LLVMDialect", "hivm::HIVMDialect"
  ];
}

def EnableAscendDPXMMA
   : Pass<"enable-ascend-dpx-mma", "mlir::triton::FuncOp"> {
  let constructor = "bishengir::triton::createEnableAscendDPXMMAPass()";
  let dependentDialects = [
    "mlir::arith::ArithDialect",
  ];
}

def OptimizeLoads
   : Pass<"optimize-loads", "mlir::ModuleOp"> {
  let constructor = "bishengir::triton::createOptimizeLoadsPass()";
  let dependentDialects = [
    "mlir::gpu::GPUDialect",
  ];
}

def LoopRestructureArangeOptimization
   : Pass<"loop-restructure-arange-optimization", "mlir::ModuleOp"> {
  let constructor = "bishengir::triton::createLoopRestructureArangeOptimizationPass()";
  let dependentDialects = [
    "mlir::gpu::GPUDialect",
  ];
}

def DecomposeReduction
   : Pass<"decompose-reduction", "mlir::ModuleOp"> {
  let constructor = "bishengir::triton::createDecomposeReductionPass()";
  let dependentDialects = [
      "mlir::gpu::GPUDialect",
    ];
}

def LegalizeF16ForTriton
   : Pass<"legalize-f16-for-triton", "mlir::triton::FuncOp"> {
  let constructor = "bishengir::triton::createLegalizeF16ForTritonPass()";
  let dependentDialects = [
    "arith::ArithDialect",
    "math::MathDialect",
  ];
}

def OptimizeLayouts
   : Pass<"optimize-layouts", "mlir::triton::FuncOp"> {
  let constructor = "bishengir::triton::createOptimizeLayoutsPass()";
  let dependentDialects = [
    "mlir::gpu::GPUDialect",
  ];
}

def ConvertDotInputToLinearLayout
   : Pass<"convert-dot-input-to-linear-layout", "mlir::triton::FuncOp"> {
  let constructor = "bishengir::triton::createConvertDotInputToLinearLayoutPass()";
  let dependentDialects = [
    "mlir::gpu::GPUDialect",
  ];
}

def GroupDotChainsForOverlap
   : Pass<"group-dot-chains-for-overlap", "mlir::triton::FuncOp"> {
  let summary = "Direct dot-chain overlap grouping";
  let description = [{
    Walks tt.dot ops in a function and marks direct producer-to-consumer
    chains.  C-chains are marked with `bishengir.dot.c_grouped_for_overlap`;
    direct A/B chains are analyzed but currently not marked.
    Pairing is only by direct dot operands; no layout look-through or DAG
    budgeting is performed.
  }];
  let constructor = "bishengir::triton::createGroupDotChainsForOverlapPass()";
  let dependentDialects = [
    "mlir::triton::TritonDialect",
  ];
}

def TileDotLoads
   : Pass<"tile-dot-loads", "mlir::triton::FuncOp"> {
  let summary = "Tile tt.dot loads to reduce register spill";
  let description = [{
    Finds tt.dot ops whose A and/or B operands come directly from tt.load
    and tiles the load dimension to reduce peak live registers.
    Fires when M*K*N > 32*32*32 = 32768 and tiles so each sub-dot satisfies
    the same bound.  Both block-pointer (!tt.ptr<tensor<...>>) and
    tensor-of-pointers styles are supported.

    The non-load-operand staging path (StageNonLoadOperandPattern) is
    self-gated by `DotTilingCostModel::decideStaging`, but it also
    respects the `smem-budget-bytes` ceiling: dots whose predicted staged
    buffer size exceeds the budget bail without touching IR.  Pass the
    launch-time SHM size (the same value threaded into
    ConvertTritonToTritonGPU's `shared`) to keep the gate honest.
  }];
  let constructor = "bishengir::triton::createTileDotLoadsPass()";
  let options = [
    Option<"smemBudgetBytes", "smem-budget-bytes", "int64_t",
           /*default*/"0",
           "SRAM budget (bytes) the StageNonLoadOperandPattern may spend "
           "per dot.  0 disables the budget check (cost model still gates).">,
    Option<"KTileSize", "k-tile-size", "int",
           /*default*/"0",
           "Custom tile size for k tiling of dot operations.  0 enables "
           "standard calculation for tile size.">,
    Option<"superBlockFactor", "super-block-factor", "int",
           /*default*/"1",
           "Super block factor as defined in compiler flags">,
    Option<"enableGlobalScratchAllocation", "enable-global-scratch-allocation", "bool",
            /*default*/"false",
            "Whether to allow using global scratch memory for staging.">,
  ];
  let dependentDialects = [
    "mlir::scf::SCFDialect",
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect",
    "mlir::triton::TritonDialect",
  ];
}

def OptimizeMath
   : Pass<"optimize-math", "mlir::triton::FuncOp"> {
  let summary = "exp -> exp2 ";
  let description = [{
    Two ISA-agnostic rewrites:
      (1) `math.exp(x)` becomes `math.exp2(mulf(x, splat(log2e)))`; the
          downstream Canonicalizer folds the new splat with any existing
          constant-splat scale.
  }];
  let constructor = "bishengir::triton::createOptimizeMathPass()";
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::math::MathDialect",
  ];
}

def OptimizeSIMTExpressions
    : Pass<"optimize-simt-expressions", "mlir::triton::FuncOp"> {
  let summary = "Optimize shared expressions across small Triton broadcasts";
  let description = [{
    Partition pure elementwise consumers of a small broadcast, including
    two-term additive reductions, and simplify conditional XOR updates.
  }];
  let constructor = "bishengir::triton::createOptimizeSIMTExpressionsPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::triton::TritonDialect",
  ];
}

def OptimizeAtomicReduction
   : Pass<"optimize-atomic-reduction", "mlir::triton::FuncOp"> {
  let summary = "Skip no-op tt.atomic_rmw reduction operations";
  let description = [{
    A `tt.atomic_rmw` reduction whose `$val` is the reduction identity does not
    modify memory. Identities are `0` for `add`/`fadd`/`or`/`xor`/`umax`,
    all-ones for `and`/`umin`, signed minimum for `max` (or -inf for floats),
    and signed maximum for `min` (or +inf for floats). When `$val` is produced
    by a chain of `arith.select` ops whose leaves are exactly an identity
    constant and one other value `X`, the atomic is only meaningful on the
    lanes where the chain evaluates to `X`. This pass folds the select
    conditions into the atomic's mask
    (`mask &= (select_chain != identity)`) so the no-op lanes are skipped, and
    forwards `X` as the new value operand.

    This applies only to atomic reductions, i.e. `tt.atomic_rmw` ops whose
    result is unused (the result of a masked atomic is undefined for masked-off
    lanes, so a used value cannot be safely masked). No memory-order check is
    needed: an atomic update that does not change the memory value cannot act
    as a synchronization primitive.
  }];
  let constructor = "bishengir::triton::createOptimizeAtomicReductionPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::triton::TritonDialect",
  ];
}

def HoistAndFuseDotChains
   : Pass<"hoist-and-fuse-dot-chains", "mlir::triton::FuncOp"> {
  let options = [
    Option<"smemBudgetBytes", "smem-budget-bytes", "int64_t",
           /*default*/"0",
           "Total SMEM budget (bytes) available for staging buffers in "
           "this kernel.  The fuse step skips a fusion when the combined "
           "SMEM footprint of the two loops being fused would exceed 70% "
           "of this budget — fusing two chains forces both chains' "
           "scratch buffers to be live simultaneously inside the merged "
           "body, vs. sequential loops which can reuse the same SMEM "
           "across phases.  0 disables the gate (always fuse, legacy "
           "behavior).">,
  ];
  let summary = "Hoist loop-invariant tt.trans out of K-tile loops, then "
                "fuse independent adjacent scf.for chains";
  let description = [{
    One pass, two complementary transformations on the K-tile chain
    loops produced by TileDotLoads:
    Pattern 1 -- Hoist tt.trans
    Pattern 2 -- Fuse adjacent dot chains
  }];
  let constructor = "bishengir::triton::createHoistAndFuseDotChainsPass()";
  let dependentDialects = [
    "mlir::scf::SCFDialect",
    "mlir::triton::TritonDialect",
  ];
}


def DumpFractalLayout : Pass<"dump-fractal-layout", "mlir::ModuleOp"> {
  let summary = "Print a fractal shared memory layout for a given shape and offset";
  let description = [{
    Computes the fractal linear layout (zN or nZ) for the given tensor shape
    and fractal block sizes, then prints the logical coordinate (dim0, dim1)
    that corresponds to a probed element offset.  Useful for verifying
    fractalSharedToLinearLayout in LIT / FileCheck tests.

    Example:
      bishengir-opt --dump-fractal-layout="shape=64,64 layout-type=zN probe-offset=1536" %s
    Output:
      fractal-layout: offset=1536 -> dim0=32 dim1=16
  }];
  let constructor = "bishengir::triton::createDumpFractalLayoutPass()";
  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "bishengir::triton_ext::TritonExtDialect"
  ];
  let options = [
    Option<"shapeStr", "shape", "std::string", "\"64,64\"",
           "Tensor shape as comma-separated integers, e.g. '64,64'">,
    Option<"fractalM0", "fractal-m0", "int64_t", /*default*/"16",
           "Fractal block height (M dimension)">,
    Option<"fractalN0", "fractal-n0", "int64_t", /*default*/"16",
           "Fractal block width (N dimension)">,
    Option<"layoutTypeStr", "layout-type", "std::string", "\"zN\"",
           "Fractal layout type: 'zN' or 'nZ'">,
    Option<"probeOffset", "probe-offset", "int64_t", /*default*/"0",
           "Element offset to probe (not byte offset)">,
  ];
}

def FixFusedCat: Pass<"fix-fused-cat", "mlir::ModuleOp"> {
  let summary = "fix fused cat kernels";
  let constructor = "bishengir::triton::createFixFusedCatPass()";
  let description = [{
    This pass fixes some fused cat kernels generated by Huawei inductor
    which uses tensor.extract_slice/insert_slice
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                            "mlir::tensor::TensorDialect",
                            "mlir::triton::TritonDialect"];
}

def RewriteSliceOpToMemoryOps
    : Pass<"rewrite-slice-op-to-memory-ops", "mlir::ModuleOp"> {
  let summary = "";
  let constructor = "bishengir::triton::createRewriteSliceOpToMemoryOpsPass()";
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::triton::TritonDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def RewriteSliceOpToTriton
    : Pass<"rewrite-slice-op-to-triton", "mlir::ModuleOp"> {
  let summary = "rewrite tensor.extract_slice/insert_slice into tt.trans/reshape/split/join";
  let constructor = "bishengir::triton::createRewriteSliceOpToTritonPass()";
  let description = [{
    Replace `tensor.extract_slice` and `tensor.insert_slice` with sequences
    of Triton dialect ops (`tt.trans`, `tt.reshape`, `tt.split`, `tt.join`).
    Only the pattern of indexing a single contiguous block along *one*
    axis `a` (any position) of an N-D tensor is handled; every other axis
    must be passed through in full:

      offsets[a] = r       offsets[i!=a] = 0
      sizes[a]   = S       sizes[i!=a]   = D_i
      strides    = [1, 1, ..., 1]
      large : tensor<D0 x ... x D_a (= N) x ... x D_{R-1} x T>
      small : tensor<D0 x ... x        S  x ... x D_{R-1} x T>

    For `extract_slice`, large is the source and small is the result.
    For `insert_slice`, large is the dest and small is the source.

    Constraints:
      * every dim of the large tensor is a power of two,
      * S is a power of two with 1 <= S <= N,
      * r is static, in [0, N - S], and a multiple of S.

    Any slice op that does not match this shape (including multi-axis
    slicing or non-aligned offsets) causes the pass to fail.
  }];

  let dependentDialects = ["mlir::tensor::TensorDialect",
                            "mlir::triton::TritonDialect"];
}

def ExpandGatherOpSources
  : Pass<"expand-gather-op-sources", "mlir::ModuleOp"> {
    let summary = "Expands tt.gather op sources to the indices tensor sizes if smaller when num warps > 1 and num elements in indices tensor > 32";
    let constructor = "bishengir::triton::createExpandGatherOpSourcesPass()";
    let dependentDialects = [
      "mlir::triton::TritonDialect",
    ];
}

def PopulateSharedMemoryOffsetToDPX : Pass<"populate-shared-memory-offset-to-dpx", "mlir::triton::FuncOp"> {
  let summary = "Convert tt.call_scalar to ascend_dpx.call_scalar with allocation offset";
  let constructor = "bishengir::triton::createPopulateSharedMemoryOffsetToDPXPass()";
  let dependentDialects = ["mlir::ascend_dpx::AscendDPXDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::TritonDialect"];
}

def SIMTFastDiv : Pass<"simt-fast-div", "mlir::triton::FuncOp"> {
  let summary = "SIMT fast division optimization";
  let description = [{
    Optimizes division operations for SIMT execution.
  }];
  let constructor = "bishengir::triton::createSIMTFastDivPass()";
  let dependentDialects = ["mlir::ascend_dpx::AscendDPXDialect",
                           "mlir::arith::ArithDialect",
                           "mlir::hivm::HIVMDialect",
                           "mlir::hivm_regbaseintrins::HIVMRegbaseIntrinsDialect",
                           "mlir::LLVM::LLVMDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect"];
}

def LowerDotBuffersAndSharedMem
    : Pass<"lower-dot-buffers-and-shared-mem", "mlir::ModuleOp"> {
  let summary = "Convert tt.load/tt.store with ptr<6> to ttg.local_load/local_store with memdesc";
  let description = [{
    Runs after ConvertTritonToTritonGPU.  Finds tt.load / tt.store operations
    whose pointer tensors use address-space 6 (shared memory / UB) and rewrites
    them to ttg.local_load / ttg.local_store with ttg.memdesc types.  The
    corresponding function arguments are changed from !tt.ptr<T, 6> to
    !ttg.memdesc<...>.
  }];
  let constructor = "bishengir::triton::createLowerDotBuffersAndSharedMemPass()";
  let dependentDialects = [
    "mlir::triton::gpu::TritonGPUDialect",
    "mlir::triton::TritonDialect",
    "bishengir::triton_ext::TritonExtDialect"
  ];
}

def LowerRemainingTensorDialect
    : Pass<"lower-remaining-tensor-dialect", "mlir::ModuleOp"> {
  let summary = "Lower leftover tensor dialect ops";
  let description = [{
    Lowers remaining tensor dialect ops if possible.
    Otherwise signals a pass failure.
  }];
  let constructor = "bishengir::triton::createLowerRemainingTensorDialectPass()";
  let dependentDialects = [
    "mlir::triton::TritonDialect",
    "mlir::tensor::TensorDialect",
    "mlir::arith::ArithDialect",
  ];
}

def FlattenMemDescArgs
    : Pass<"flatten-memdesc-args", "mlir::ModuleOp"> {
  let summary = "Replace memdesc struct function args with bare pointers";
  let description = [{
    After ConvertTritonAscendGPUToLLVM, memdesc function arguments become
    llvm.struct<(ptr<AS>, i32, ...)>.  This pass replaces each such argument
    with the bare pointer, rewriting extractvalue %arg[0] to use the pointer
    directly and erroring on extractvalue %arg[N>0].
  }];
  let constructor = "bishengir::triton::createFlattenMemDescArgsPass()";
  let dependentDialects = [
    "mlir::LLVM::LLVMDialect",
  ];
}

def GetTritonMetadata :
    Pass<"get-triton-metadata", "mlir::ModuleOp"> {
  let summary = "Get triton metadata";

  let description = [{
    Get triton metadata, e.g, ttg.total-num-warps, ttg.shared.
    Print to either stdout or file.
  }];

  let constructor = "bishengir::triton::createGetTritonMetadataPass()";

  let options = [Option<"tritonMetadataOutput",
                        "triton-metadata-output", "std::string", "",
                        "File to dump triton metadata. -- means stdout">];
}

def AdaptGPUKernel : Pass<"adapt-gpu-kernel", "mlir::ModuleOp"> {
  let summary = "Generate HIVM SIMT wrappers and attributes for a GPU/SIMT kernel";
  let constructor = "bishengir::triton::createAdaptGPUKernelPass()";
  let dependentDialects = [
    "mlir::hacc::HACCDialect", "mlir::ascend_dpx::AscendDPXDialect", "mlir::hivm_regbaseintrins::HIVMRegbaseIntrinsDialect", "mlir::LLVM::LLVMDialect", "mlir::hivm::HIVMDialect"
  ];
  let options = [
    Option<"gridDimX", "dim-x", "int", "1", "Grid dimension for x axis">,
    Option<"gridDimY", "dim-y", "int", "1", "Grid dimension for y axis">,
    Option<"gridDimZ", "dim-z", "int", "1", "Grid dimension for z axis">,
    Option<"useGridFlag", "use-grid-flag", "bool", "false", "Override the argument dim x,y,z with the dim given by flag">,
    Option<"passRawProgramId", "pass-raw-program-id", "bool", "false",
           "Pass the raw linear block ID as program ID x and zero as y/z; the VF must decode logical coordinates">
  ];
}

def RemoveAnnotationMark
    : Pass<"remove-annotation-mark", "mlir::ModuleOp"> {
  let summary = "remove all annotation.mark ops in the module";
  let constructor = "bishengir::triton::createRemoveAnnotationMarkPass()";
  let description = [{
    Erase every `annotation.mark` operation in the module.  `annotation.mark`
    only carries non-semantic metadata about a value, so it can be dropped
    once that metadata is no longer needed.  The op has no results, so each
    one is simply erased.
  }];
  let dependentDialects = ["mlir::annotation::AnnotationDialect"];
}

def OptimizeSIMTCollectives
    : Pass<"optimize-simt-collectives", "mlir::ModuleOp"> {
  let summary =
      "Optimize closed 1D TTGIR collective slices for single-warp SIMT";
  let description = [{
    Operates at the TTGIR layer (honoring `ttg.num-warps`, `ttg.threads-per-warp`,
    and `ttg.super-block-factor` without overriding user directives). When
    `ttg.num-warps == 1` (`threadsPerWarp == 32`), strip-mines closed wide 1D
    `#ttg.blocked` `tt.scan` + scalar `tt.reduce` slices into register-resident
    `scf.for` tile loops (`T = 256`, 8 elements/lane), sinks single-arm cold
    fallback reductions into demand-driven `scf.if` branches, fast-skips
    all-`+0.0f` tiles via an IEEE-754 bit-exact `maxui(bitcast(w)) == 0` guard,
    and widens accompanying masked sub-warp 1D collective slices (`2 <= P < 32`)
    to 32 lanes.
  }];
  let constructor = "bishengir::triton::createOptimizeSIMTCollectivesPass()";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::math::MathDialect", "mlir::scf::SCFDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
  ];
  let options =
      [Option<
           "tileSize", "tile-size", "unsigned", /*default*/ "256",
           "Target 1D tile extent for single-warp strip-mining (8 elems/lane)">,
       Option<"minExtent", "min-extent", "unsigned", /*default*/ "1024",
              "Minimum 1D slice extent eligible for single-warp strip-mining">,
  ];
}
#endif

#endif // BISHENGIR_DIALECT_TRITON_TRANSFORMS_PASSES_TD
