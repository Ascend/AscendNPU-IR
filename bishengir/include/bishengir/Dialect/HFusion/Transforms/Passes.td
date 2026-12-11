//===-- Passes.td - HFusion dialect pass definition file ------*-tablegen-*-==//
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

#ifndef BISHENGIR_DIALECT_HFUSION_TRANSFORMS_PASSES
#define BISHENGIR_DIALECT_HFUSION_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def PrepareL1Gather : Pass<"hfusion-prepare-l1-gather", "func::FuncOp"> {
  let summary = "Normalize explicitly hinted row gathers before legalization";
  let constructor = "mlir::hfusion::createPrepareL1GatherPass()";
  let dependentDialects = ["annotation::AnnotationDialect", "arith::ArithDialect",
    "bufferization::BufferizationDialect", "hivm::HIVMDialect",
    "linalg::LinalgDialect", "memref::MemRefDialect", "scf::SCFDialect",
    "tensor::TensorDialect", "affine::AffineDialect"];
}

def HFusionOpFusion : Pass<"hfusion-fuse-ops", "ModuleOp"> {
  let summary = "HFusion Fuse operations on tensors";
  let constructor = "hfusion::createHFusionOpFusionPass()";
  let dependentDialects = ["hfusion::HFusionDialect", ];
  let options =
      [Option<"outputMode", "output-mode", "::mlir::hfusion::OutputMode",
              "hfusion::OutputMode::Multiple",
              "Outlined function output mode (default is multi, can also use "
              "single or single-aggr)",
              [{::llvm::cl::values(
               clEnumValN(hfusion::OutputMode::Multiple, "multi",
                          "Outlined function with multiple outputs"),
               clEnumValN(hfusion::OutputMode::Single, "single",
                          "Outlined function with single output"),
               clEnumValN(hfusion::OutputMode::SingleAggressive, "single-aggr",
                          "Outlined function with single output, fusing "
                          "more aggressively by duplicating operations"))}]>,
       Option<"fusionMode", "fusion-mode", "::mlir::hfusion::FusionKind",
              "hfusion::FusionKind::Unknown",
              "Fusion kind is determined by label">,
       Option<"alwaysInline", "always-inline", "bool", /*default=*/"false",
              "Enable always inline for the outline function.">,
       Option<"moveOutToParam", "move-out-to-param", "bool",
              /*default=*/"true",
              "Whether move the tensor out to params or not">,
       Option<"maxHorizontalFusionSize", "max-horizontal-fusion-size", "int",
              /*default=*/"-1",
              "Maximum horizontal (non-dependent) fusioning allowed, -1 for "
              "unlimited attempt"
              "of horizontal fusion">,
       Option<"enableMultiKernel", "multi-kernel", "bool",
              /*default=*/"false",
              "When disabled, graph must fuse as single kernel; when enabled, "
              "outline multiple kernels.">,
       Option<"enableSymbolAnalysis", "enable-symbol-analysis", "bool",
              /*default=*/"false",
              "Enable symbol dialect analysis.">];
}

def AutoSchedule : Pass<"hfusion-auto-schedule", "ModuleOp"> {
  let summary = "Auto schedule fused kernels.";
  let constructor = "mlir::hfusion::createHFusionAutoSchedulePass()";
  let dependentDialects = ["linalg::LinalgDialect", "hfusion::HFusionDialect",
                           "transform::TransformDialect", "arith::ArithDialect",
                           "hacc::HACCDialect"];
  let options =
      [Option<"blockDim", "block-dim", "unsigned", "1",
              "Number of blocks to use">,
       Option<"enableAutoMultiBuffer", "enable-auto-multi-buffer", "bool",
              "false", "Enable auto multi buffer">,
       Option<"enableDeterministicComputing", "enable-deterministic-computing", "bool",
              "true", "Enable deterministic computing">,
       Option<"maxBufferCntTuning", "max-buffer-count-tuning", "int64_t", "0",
              "allow maxBufferCnt tuning">,
       Option<"enableCountBufferDmaOpt", "enable-count-buffer-dma-opt", "bool",
              "false",
              "If enabled, the buffer used by DMA operations will not be"
              "reused by Vector operations">,
       Option<"enableManageHostResources", "enable-manage-host-resources",
              "bool", "false", "Enable managing resource for Host functions">,
       ListOption<"cubeTilingTuning", "cube-tiling-tuning", "int64_t",
              "allow cube tiling params tuning">,
       Option<"externalTilingFuncPath", "external-tiling-func-path", "std::string",
              "\"-\"", "auto add external tiling func">,
       Option<"enableSymbolAnalysis", "enable-symbol-analysis", "bool",
              "false", "Enable symbol analysis for tiling and fusion">,
  ];
}

def AutoVectorize : Pass<"hfusion-auto-vectorize", "ModuleOp"> {
  let summary = "Auto vectorizer for all linalg named ops.";
  let constructor = "mlir::hfusion::createHFusionAutoVectorizePass()";
  let dependentDialects = ["linalg::LinalgDialect",
                           "transform::TransformDialect",
                           "arith::ArithDialect",
                           "vector::VectorDialect"];
  let options = [
    Option<"vectorLength", "vector-length", "unsigned", "256", "Length of the vector in bytes">,
    Option<"peelLoops", "peel-loops", "bool", "false", "Try to peel the tile loops.">,
    Option<"maxVectorizeAxes", "max-vectorize-axes", "int64_t", "-1",
           "Max number of inner-most axes to vectorize."
           "Default value -1 means no limit on the max vectorize axes">,
    Option<"treeReduce", "tree-reduce", "bool", "false", "use tree reduce">,
    ListOption<"restrictToFuncNames", "restrict-to-func-names", "std::string",
               "If non-empty, only process functions with one of these names "
               "instead of every vectorizable function in the module. Used by "
               "AutoVectorizeV2's legacy fallback to scope it to just the "
               "function(s) it failed on, instead of reprocessing the whole "
               "module.">,
  ];
}

def SelectHIVMVectorize : Pass<"hfusion-select-hivm-vectorize", "ModuleOp"> {
  let summary = "Select work for HIVM vectorization (hivm.defer_vectorize)";
  let constructor = "mlir::hfusion::createSelectHIVMVectorizePass()";
  let dependentDialects = ["linalg::LinalgDialect", "tensor::TensorDialect",
                           "func::FuncDialect", "hivm::HIVMDialect"];
}

def GenericUnroller : Pass<"hfusion-generic-unroller", "func::FuncOp"> {
  let summary = "Provides lowering of non-vectorizeable linalg ops (currently only linalg.reduce)";
  let constructor = "mlir::hfusion::createGenericUnrollerPass()";
  let dependentDialects = ["linalg::LinalgDialect",
                         "transform::TransformDialect",
                         "arith::ArithDialect",
                         "vector::VectorDialect"];
  let options = [Option<
      "onlyScalarizeTagged", "only-scalarize-tagged", "bool",
      /*default=*/"false",
      "Only scalarize linalg.reduce ops explicitly marked for "
      "scalarization">];
}

def AutoVectorizeVerifier
    : Pass<"hfusion-auto-vectorize-verifier", "ModuleOp"> {
  let summary = "Verify vector operations after auto vectorization";
  let constructor = "mlir::hfusion::createAutoVectorizeVerifierPass()";
  let dependentDialects = ["func::FuncDialect", "vector::VectorDialect",
                           "hivm::HIVMDialect"];
  let options = [
    Option<"verifyFreeVectorRegion", "verify-free-vector-region", "bool",
           "false",
           "Verify vector operations are nested in outlined vector regions.">,
    Option<"verifyFreeVectorFunc", "verify-free-vector-func", "bool", "true",
           "Verify vector operations are not left outside vector functions.">,
  ];
}

def PreVectorizationFusion : Pass<"hfusion-pre-vectorization-fusion", "func::FuncOp"> {
  let summary = "Perform elemwise op fusion and generalization before vectorization";
  let constructor = "::mlir::hfusion::createPreVectorizationFusionPass()";
  let dependentDialects = ["linalg::LinalgDialect", "annotation::AnnotationDialect",
                           "hfusion::HFusionDialect"];
  let options = [
    Option<"enableTritonCompile", "enable-triton-compile",
           "bool", "false", "Enable Triton compile.">,
    Option<"maxFusedElementwiseOps", "max-fused-elementwise-ops", "int", "-1",
           "Maximum number of elementwise ops to combine into one fused "
           "linalg.generic (-1 means unlimited).">,
    Option<"enableVFStackLimit", "enable-vf-stack-limit", "bool", "false",
           "Enable conservative vector function stack slot limit.">
  ];
}

def AutoVectorizeV2 : Pass<"hfusion-auto-vectorize-v2", "ModuleOp"> {
  let summary = "Tile, fuse and vectorize all linalg named ops";
  let constructor = "mlir::hfusion::createHFusionAutoVectorizeV2Pass()";
  let dependentDialects = ["linalg::LinalgDialect",
                           "transform::TransformDialect",
                           "arith::ArithDialect",
                           "vector::VectorDialect"];
  let options = [
    Option<"vectorLength", "vector-length", "unsigned", "256", "Length of the vector in bytes">,
    Option<"maxFusedOps", "max-fused-ops", "unsigned", "15",
           "Maximum number of ops allowed in one fused node.">,
    Option<"enableVFStackLimit", "enable-vf-stack-limit", "bool", "false",
           "Enable conservative vector function stack slot limit.">,
    Option<"enableMultipleConsumerFusion", "enable-multiple-consumer-fusion", "bool", "true",
           "Enable multiple consumer fusion in AutoVectorizeV2.">,
    Option<"emitTransformSequence", "emit-transform-sequence", "bool", "false",
           "Emit AutoVectorizeV2 payload tags and transform sequence without applying it.">,
    Option<"treeReduce", "tree-reduce", "bool", "false", "use tree reduce">,
    Option<"enableCrossIfFusion", "enable-cross-if-fusion", "bool", "false",
           "Enable fusion op cross region-bearing op in AutoVectorizeV2">,
    Option<"enableScopeWrapping", "enable-scope-wrapping", "bool", "true",
           "Wrap each fused node's lowered ops in scope.scope so it acts "
           "as precise outline target.">,
  ];
}

def TreeReduceV2 : Pass<"tree-reduce-v2", "ModuleOp"> {
  let summary = "tree-reduce-v2";
  let constructor = "mlir::hfusion::createTreeReduceV2Pass()";
  let dependentDialects = ["linalg::LinalgDialect",
                           "arith::ArithDialect",
                           "vector::VectorDialect"];
  let options = [
    Option<"enableRA", "enable-ra", "bool", "true",
           "Enable RA (reduction along dim 0) in TreeReduceV2.">,
    Option<"enableAR", "enable-ar", "bool", "false",
           "Enable AR (reduction along dim 1) in TreeReduceV2.">,
    Option<"onlyMarked", "only-marked", "bool", "false",
           "Rewrite only loops marked for direct register reduction.">,
    Option<"directRegisterRA", "direct-register-ra", "bool", "false",
           "Use the direct balanced register-tree RA lowering.">,
    Option<"ascendStyleAR", "ascend-style-ar", "bool", "true",
           "Use the AscendC-style multi-pass in-place folding AR lowering.">,
    Option<"ascendStyleRA", "ascend-style-ra", "bool", "false",
           "Use the AscendC-style multi-stage tree-folding RA lowering and "
           "enable generalized staged RA reductions.">,
    Option<"onlyLegacyScope", "only-legacy-scope", "bool", "false",
           "Rewrite only modules selected for the legacy tree strategy.">,
    Option<"rerollARLeaves", "reroll-ar-leaves", "bool", "false",
           "Re-roll the AR fused-initial-stage leaf set into two interleaved "
           "subtrees (even- and odd-indexed leaves) instead of unrolling all "
           "16 leaves. Order preserving; cuts the live vector count so the "
           "vector function fits the 8 KB VF stack on bisheng builds without "
           "dynamic machine scheduling (CANN < 9.2.0).">,
  ];
}

def AddFFTSAddr : Pass<"hfusion-add-ffts-addr", "ModuleOp"> {
  let summary = "Add ffts base address to func param and annotation";
  let constructor = "mlir::hfusion::createAddFFTSAddrPass()";
  let dependentDialects = ["hacc::HACCDialect"];
  let options = [Option<
      "forceAddFFTSAddr", "force-add-ffts-addr", "int",
      /*default=*/"-1",
      "Force adding FFTS base addr to the user specified param "
      "location. Default value -1 means no insertion. 0 means"
      "insert to the first param location.">];
}

def OutlineVectorFunction : Pass<"outline-vector-function", "ModuleOp"> {
  let summary = "Outline vector function.";
  let constructor = "mlir::hfusion::createOutlineVectorFunctionPass()";
  let dependentDialects = ["scf::SCFDialect", "mlir::func::FuncDialect",
                           "transform::TransformDialect"];
}

def ConvertGenericToNamedOp
    : Pass<"hfusion-convert-generic-to-named", "func::FuncOp"> {
  let summary =
      "Convert linalg generic ops to linalg named ops and hfusion named ops.";
  let constructor = "mlir::hfusion::createConvertGenericToNamedOpPass()";
  let dependentDialects = ["linalg::LinalgDialect", "hfusion::HFusionDialect"];
}

def FlattenOps : Pass<"hfusion-flatten-ops", "func::FuncOp"> {
  let constructor = "mlir::hfusion::createFlattenOpsPass()";
  let summary = "Flatten linalg and hfusion ops.";
  let dependentDialects = ["linalg::LinalgDialect", "hfusion::HFusionDialect",
                           "memref::MemRefDialect", "tensor::TensorDialect"];

  let options =
      [Option<
           "flattenMode", "flatten-mode", "hfusion::FlattenMode",
           "hfusion::FlattenMode::Greedy",
           "Flatten mode, tidy mode will do an analysis on the entire function",
           [{::llvm::cl::values(
               clEnumValN(hfusion::FlattenMode::Greedy, "greedy",
                          "Outlined function with greedy elemwise flatten"),
               clEnumValN(hfusion::FlattenMode::Tidy, "tidy",
                          "Outlined function with analysis"))}]>,
       Option<"skipHost", "skip-host", "bool", /*default=*/"false",
              "Whether to skip the host function or not">,
       Option<"multiDynamicShape", "multi-dynamic-shape", "bool", /*default=*/"true",
              "Whether to collapse multiple dynamic shape or not">,
      Option<"registerBased", "register-based", "bool", /*default=*/"false",
             "Whether to use register-based flatten for RegBase targets">,
      Option<"usePreOrderWalkTraversal", "use-preorder-walk-traversal", "bool",
             /*default=*/"true",
             "Use operation walk<PreOrder> traversal instead of BFS in "
             "dimension analyzer">,
      Option<"skipScope", "skip-scope", "bool", /*default=*/"true",
             "Whether to skip the current pass when scope exists">];
}

def FlattenReductionRegions
    : Pass<"hfusion-flatten-reduction-regions", "func::FuncOp"> {
  let constructor = "mlir::hfusion::createFlattenReductionRegionsPass()";
  let summary = "Flatten compatible local tensor reduction regions before V2";
  let description = [{
    Collapse adjacent reduction dimensions in linalg.generic operations and
    their compatible elementwise producers. Keep parallel dimensions, projected
    input maps, and producers with outside users at region boundaries. Run after
    PreVectorizationFusion so broadcast and reduction payload fusion is retained,
    and canonicalize the resulting tensor reshapes before AutoVectorizeV2.
  }];
  let dependentDialects = ["arith::ArithDialect", "linalg::LinalgDialect",
                           "tensor::TensorDialect"];
}

def TensorResToOutParams
    : Pass<"hfusion-tensor-results-to-out-params", "ModuleOp"> {
  let summary = "Move tensor results to function output parameters";
  let constructor = "hfusion::createTensorResToOutParamsPass()";
  let dependentDialects = ["hacc::HACCDialect"];
  let options =
      [ListOption<
           "includeSymbols", "include-symbols", "std::string",
           "Comma separated list of symbols that should apply this "
           "transformation. "
           "If empty, the default behavior is to apply transformation to "
           "all functions.">,
       Option<"enableManageHostResources", "enable-manage-host-resources",
              "bool", "false", "Enable managing resource for Host functions">,
  ];
}

def HFusionInlineBrc : Pass<"hfusion-inline-brc", "func::FuncOp"> {
  let summary = "Inline broadcast-like ops.";
  let constructor = "hfusion::createHFusionInlineBrcPass()";
}

def OutlineSingleOp : Pass<"hfusion-outline-single-op", "func::FuncOp"> {
  let constructor = "mlir::hfusion::createOutlineSingleOpPass()";
  let summary = "Outline single linalg ops into kernels.";
  let dependentDialects = ["hfusion::HFusionDialect"];
  let options = [Option<"moveOutToParam", "move-out-to-param", "bool",
                        /*default=*/"true",
                        "Whether move the tensor out to params or not">,
  ];
}

def SimplifyOps : Pass<"hfusion-simplify-ops", "func::FuncOp"> {
  let summary = "Simplify operations";
  let constructor = "mlir::hfusion::createSimplifyOpsPass()";
  let dependentDialects = ["hfusion::HFusionDialect"];
}

def Normalize : Pass<"hfusion-normalize-ops", "func::FuncOp"> {
  let summary = "Normalize Hfusion";
  let constructor = "mlir::hfusion::createHFusionNormalizeOpsPass()";
  let dependentDialects = ["hfusion::HFusionDialect", "hivm::HIVMDialect",
                           "bufferization::BufferizationDialect",
                           "scope::ScopeDialect"];
  let options =
      [Option<"useRegBase", "use-regbase", "bool", /*default=*/"false",
              "Forcefully use RegBase normalize implementation.">,
       Option<"enableHighPrecision", "enable-high-precision", "bool",
              /*default=*/"true",
              "Enable high precision calculation for sin/cos in HFusion.">,
       Option<"enableFastDiv", "enable-fast-div", "bool",
              /*default=*/"true",
              "Enable conversion of div with constant denominator into mul "
              "excluding cases when reciprocal value is denormal or inf value">,
       Option<"enableDivRemPow2", "enable-div-rem-pow2", "bool",
              /*default=*/"true",
              "Enable strength reduction of integer div/div_unsigned/mod/modui "
              "with "
              "a power-of-two constant divisor into shift/and ops (regbased "
              "Ascend950 only)">,
       Option<"enableFma", "enable-fma", "bool", /*default=*/"false",
              "Enable fused multiply-add for the floating-point mod residual "
              "(requires the vectorization path)">];
}

def NormalizeSliceOps : Pass<"hfusion-normalize-slice-ops", "func::FuncOp"> {
  let summary = "Normalize Slice Ops.";
  let options = [
    Option<"skipAlignedSlice", "skip-aligned-slice", "bool", "false",
           "Skip FoldInsertSliceToConcat pattern for aligned slice.">,
  ];
  let constructor = "mlir::hfusion::createHFusionNormalizeSliceOpsPass()";
  let dependentDialects = ["hfusion::HFusionDialect", "annotation::AnnotationDialect"];
}

def PackTilingData : Pass<"hfusion-pack-tiling-data", "ModuleOp"> {
  let summary = "Pack dynamic tiling information into a struct.";
  let description = [{Pack the tiling information into a struct.}];
  let constructor = "mlir::hfusion::createPackTilingDataPass()";
  let dependentDialects = ["mlir::func::FuncDialect",
                           "mlir::memref::MemRefDialect", "hacc::HACCDialect",
                           "LLVM::LLVMDialect"];
  let options =
      [ListOption<
           "includeSymbols", "include-symbols", "std::string",
           "Comma separated list of symbols that should apply this "
           "transformation. "
           "If empty, the default behavior is to apply transformation to "
           "all functions.">,
       Option<"emitGetTilingStructSizeFunction",
              "emit-get-tiling-struct-size-function", "bool", "false",
              "When enabled, a host function that returns the number of i64 "
              "tiling data is emitted.">,
       Option<
           "packTilingKey", "pack-tiling-key", "bool", "true",
           "When enabled, the tiling key would also be packed into the tiling "
           "struct."
           "Otherwise, the tiling key is directly written to a pointer.">,
  ];
}

def ConstantizeTilingData
    : Pass<"hfusion-constantize-tiling-data", "ModuleOp"> {
  let summary = "Propagate constants between tiling and device function";
  let description = [{
    Propagate constants from calculate tiling to the device function.

    Modifications made:
      * Constant tiling data are inlined into the device function.
      * Constant tiling data are removed from the tiling function.
      * Constant tiling data are removed from the arguments of the device
        function. And the call sites are modifed accordingly.
      * Constant tiling data are removed from the callers of the device function,
        and the callers of the callers, and so on.

    Constraints/Assumptions:
      * For all the device functions sharing the same tiling function, the order
        of tiling data argument is exactly the same.
      * The tiling arguments in device function's input arguments has the exact
        same order as the return values of the tiling function.

    Input

    ```mlir
    func.func @tiling_func(%arg0: tensor<?x?xf16>) -> (i64, i64)
    attributes {hacc.function_kind = #hacc.function_kind<HOST>} {
      %ret0 = "some_calculation"() : () -> i64
      %ret1 = arith.constant 42: i64
      return %ret0, %ret1: i64, i64
    }

    func.func @device_kernel_tiling_0(%arg0: tensor<?x?xf16>,
                                     %arg1: i64 {hacc.tiling_data},
                                     %arg2: i64 {hacc.tiling_data}) -> tensor<?x?xf16>
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hacc.tiling_func = "tiling_func"} {
      "some_use"(%arg1) : (i64) -> ()
      "some_use"(%arg2) : (i64) -> ()
      %ret0 = "some_op"(%arg0) : (tensor<?x?xf16>) -> tensor<?x?xf16>
      return %ret0 : tensor<?x?xf16>
    }

    func.func @device_kernel_tiling_1(%arg0: tensor<?x?xf16>,
                                      %arg1: i64 {hacc.tiling_data},
                                      %arg2: i64 {hacc.tiling_data}) -> tensor<?x?xf16>
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hacc.tiling_func = "tiling_func"} {
      "some_use"(%arg1) : (i64) -> ()
      "some_use"(%arg2) : (i64) -> ()
      %ret0 = "some_op"(%arg0) : (tensor<?x?xf16>) -> tensor<?x?xf16>
      return %ret0 : tensor<?x?xf16>
    }

    func.func @main(%arg0: tensor<?x?xf16>,
                    %arg1: i64 {hacc.tiling_data},
                    %arg2: i64 {hacc.tiling_data}) -> tensor<?x?xf16>
    attributes {hacc.function_kind = #hacc.function_kind<HOST>} {
      %0 = arith.index_castui %arg1 : i64 to index
      %1 = scf.index_switch %0 -> tensor<?x?xf16>
      case 1 {
        %2 = func.call @device_kernel_tiling_1(%arg0, %arg1, %arg2) : (tensor<?x?xf16>, i64, i64) -> tensor<?x?xf16>
        scf.yield %2 : tensor<?x?xf16>
      }
      case 0 {
        %2 = func.call @device_kernel_tiling_0(%arg0, %arg1, %arg2): (tensor<?x?xf16>, i64, i64) -> tensor<?x?xf16>
        scf.yield %2 : tensor<?x?xf16>
      }
      default {
        %false = arith.constant false
        cf.assert %false, "Invalid tiling key"
        %2 = ub.poison : tensor<?x?xf16>
        scf.yield %2 : tensor<?x?xf16>
      }
      return % 1 : tensor < ? x ? xf16 >
    }
    ```

    Output

    ```mlir
    func.func @tiling_func(%arg0: tensor<?x?xf16>) -> (i64)
    attributes {hacc.function_kind = #hacc.function_kind<HOST>} {
      %ret0 = "some_calculation"() : () -> i64
      return %ret0: i64
    }

    func.func @device_kernel_tiling_0(%arg0: tensor<?x?xf16>,
                                      %arg1: i64 {hacc.tiling_data}) -> tensor<?x?xf16>
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hacc.tiling_func = "tiling_func"} {
      "some_use"(%arg1) : (i64) -> ()
      %arg2 = arith.constant 32 : i64
      "some_use"(%arg2) : (i64) -> ()
      %ret0 = "some_op"(%arg0) : (tensor<?x?xf16>) -> tensor<?x?xf16>
      return %ret0 : tensor<?x?xf16>
    }

    func.func @device_kernel_tiling_1(%arg0: tensor<?x?xf16>,
                                      %arg1: i64 {hacc.tiling_data}) -> tensor<?x?xf16>
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hacc.tiling_func = "tiling_func"} {
      "some_use"(%arg1) : (i64) -> ()
      %arg2 = arith.constant 32 : i64
      "some_use"(%arg2) : (i64) -> ()
      %ret0 = "some_op"(%arg0) : (tensor<?x?xf16>) -> tensor<?x?xf16>
      return %ret0 : tensor<?x?xf16>
    }

    func.func @main(%arg0: tensor<?x?xf16>,
                    %arg1: i64 {hacc.tiling_data}) -> tensor<?x?xf16>
    attributes {hacc.function_kind = #hacc.function_kind<HOST>} {
      %0 = arith.index_castui %arg1 : i64 to index
      %1 = scf.index_switch %0 -> tensor<?x?xf16>
      case 1 {
        %2 = func.call @device_kernel_tiling_1(%arg0, %arg1) : (tensor<?x?xf16>, i64) -> tensor<?x?xf16>
        scf.yield %2 : tensor<?x?xf16>
      }
      case 0 {
        %2 = func.call @device_kernel_tiling_0(%arg0, %arg1): (tensor<?x?xf16>, i64) -> tensor<?x?xf16>
        scf.yield %2 : tensor<?x?xf16>
      }
      default {
        %false = arith.constant false
        cf.assert %false, "Invalid tiling key"
        %2 = ub.poison : tensor<?x?xf16>
        scf.yield %2 : tensor <?x?xf16>
      }
      return %1 : tensor<?x?xf16>
    }
   ```
  }];
  let constructor = "mlir::hfusion::createConstantizeTilingDataPass()";
  let dependentDialects = ["mlir::func::FuncDialect", "arith::ArithDialect"];
}

def InferFuncFusionKind
    : Pass<"hfusion-infer-func-fusion-kind", "func::FuncOp"> {
  let constructor = "mlir::hfusion::createInferFuncFusionKind()";
  let summary = "Infer function for fusion kind";
  let dependentDialects = ["hfusion::HFusionDialect"];
}

def AdaptTritonKernel : Pass<"adapt-triton-kernel", "ModuleOp"> {
  let summary = "Adapt the triton kernel";
  let constructor = "mlir::hfusion::createAdaptTritonKernelPass()";
  // TODO: Based on CustomOp and remove bufferization::BufferizationDialect
  let dependentDialects = ["hacc::HACCDialect", "hfusion::HFusionDialect",
                           "bufferization::BufferizationDialect"];
  let options = [Option<"hivmcVersion", "hivmc-version", "std::string", /*default=*/"",
                        "Specify hivmc version to resolve backward compatibility">,
  ];
}

def LegalizeScalarPass : Pass<"hfusion-legalize-scalar", "func::FuncOp"> {
  let summary = "normalize scalar op to tensor.";
  let constructor = "mlir::hfusion::createLegalizeScalarPass()";
  let dependentDialects = ["arith::ArithDialect", "linalg::LinalgDialect", "hfusion::HFusionDialect"];
}

def ScalarPromotion
    : Pass<"hfusion-scalar-promotion", "func::FuncOp"> {
  let summary = "This pass promotes scalar operations to vector in cases where"
                " it is profitable. The target case is when scalar operation"
                " is placed 'between' two vector operations. Such scalar"
                " operations called are 'intermediate', their promotion"
                " increases pipelining and unlocks new optimization"
                " opportunities for VFFusion";
  let constructor = "mlir::hfusion::createScalarPromotionPass()";
  let dependentDialects = ["arith::ArithDialect", "math::MathDialect", "tensor::TensorDialect"];
}

def LegalizeBF16Pass : Pass<"hfusion-legalize-bf16", "func::FuncOp"> {
  let summary = "normalize BF16 to FP32.";
  let constructor = "mlir::hfusion::createLegalizeBF16Pass()";
  let dependentDialects = ["linalg::LinalgDialect", "hfusion::HFusionDialect"];
  let options = [
    Option<"enableBf16", "enable-bf16", "bool", /*default=*/"false",
           "Keep BF16 element types on the native Ascend 950 vector "
           "instructions (add/sub/mul/min/max/cmp/sel) instead of "
           "legalizing them to FP32.">
  ];
}

def LegalizeFP8Pass : Pass<"hfusion-legalize-fp8", "func::FuncOp"> {
  let summary = "normalize FP8 to FP32.";
  let constructor = "mlir::hfusion::createLegalizeFP8Pass()";
  let dependentDialects = ["linalg::LinalgDialect", "hfusion::HFusionDialect"];
}

def LegalizeScalarFP8Pass : Pass<"hfusion-legalize-scalar-fp8", "func::FuncOp"> {
  let summary = "Carry scalar f8 conditional results as i8 bit patterns";
  let constructor = "mlir::hfusion::createLegalizeScalarFP8Pass()";
  let dependentDialects = ["arith::ArithDialect", "scf::SCFDialect"];
}

def LegalizeBoolPass : Pass<"hfusion-legalize-bool", "ModuleOp"> {
  let summary = "cast int8 to int1 for input and int1 to int8 for output.";
  let constructor = "mlir::hfusion::createLegalizeBoolPass()";
  let dependentDialects = ["arith::ArithDialect", "hfusion::HFusionDialect", "annotation::AnnotationDialect"];

  let options = [
    Option<"enableClamp", "enable-clamp", "bool", /*default=*/"false",
           "Enable clamp pseudo boolean arithmetic pattern">
  ];
}

def ReorderOpsByBFS : Pass<"hfusion-reorder-ops", "func::FuncOp"> {
  let summary = "reorder the ops by bfs.";
  let constructor = "mlir::hfusion::createReorderOpsByBFS()";
  let dependentDialects = ["linalg::LinalgDialect", "hfusion::HFusionDialect",
                           "mlir::tensor::TensorDialect"];
}

def DowngradeFP64CstOpPass : Pass<"hfusion-downgrade-fp64", "func::FuncOp"> {
  let summary = "downgrade fp64 constant to fp32";
  let constructor = "mlir::hfusion::createDowngradeFP64CstOpPass()";
  let dependentDialects = ["arith::ArithDialect", "hfusion::HFusionDialect"];
}

def InferOutShapesPass : Pass<"hfusion-infer-out-shapes", "ModuleOp"> {
  let summary = "generate out tensor's shape function for kernel";
  let constructor = "mlir::hfusion::createInferOutShapesPass()";
  let dependentDialects = ["arith::ArithDialect", "shape::ShapeDialect"];
}

def ComposeMultiReduce : Pass<"hfusion-compose-multi-reduce", "func::FuncOp"> {
  let summary = "Compose multi reduce optimization";
  let constructor = "mlir::hfusion::createComposeMultiReduce()";
  let dependentDialects = [];
  let options =
      [Option<"maxCompose", "max-compose", "int", "-1",
              "Maximum reduce composed into single operation, -1 is limitless">,
       Option<"maxDistDiff", "max-dist-diff", "int", "-1",
              "Maximum distance difference from common ancestor">,
       Option<
           "aggressive", "aggressive", "bool", "false",
           "Aggressive mode will try to reshape if shape are loosely matched">,
  ];
}

def DecomposeMulti : Pass<"hfusion-decompose-multi", "func::FuncOp"> {
  let summary = "Decompose multi ops into single ones";
  let constructor = "mlir::hfusion::createDecomposeMulti()";
  let dependentDialects = [];
}

def CacheIO : Pass<"hfusion-cache-io", "func::FuncOp"> {
  let summary = "cache input and output argument";
  let constructor = "::mlir::hfusion::createCacheIO()";
  let dependentDialects = ["linalg::LinalgDialect", "hfusion::HFusionDialect",
                           "mlir::tensor::TensorDialect"];
}

def CacheIOForReturnArg : Pass<"hfusion-cache-io-for-return-arg", "func::FuncOp"> {
  let summary = "cache argument that returns directly";
  let constructor = "::mlir::hfusion::createCacheIOForReturnArg()";
  let dependentDialects = ["linalg::LinalgDialect", "hfusion::HFusionDialect",
                           "mlir::tensor::TensorDialect"];
}

def ReCacheIO
    : Pass<"hfusion-recache-io", "func::FuncOp"> {
  let summary = "recache io";
  let constructor = "::mlir::hfusion::createReCacheIO()";
  let dependentDialects = ["linalg::LinalgDialect", "hfusion::HFusionDialect",
                           "mlir::tensor::TensorDialect"];
}

def HoistTensorEmpty : Pass<"hfusion-hoist-tensor-empty", "ModuleOp"> {
  let summary =
      "Hoist tensor empty to func parameters and merge into one parameter";
  let description = [{This pass merge all tensor.empty to one func parameter}];
  let constructor = "mlir::hfusion::createHoistTensorEmptyPass()";
  let dependentDialects = ["tensor::TensorDialect",
                           "bufferization::BufferizationDialect",
                           "hfusion::HFusionDialect", "memref::MemRefDialect",
                           "hacc::HACCDialect",
  ];
}

def WrapHostFunc : Pass<"hfusion-wrap-host-func", "ModuleOp"> {
  let summary = "Create wrappers for certain host related functions ";
  let description = [{
      This pass creates wrapper functions for host tiling func, infer shape func, etc.
  }];
  let constructor = "mlir::hfusion::createWrapHostFuncPass()";
  let dependentDialects = ["func::FuncDialect", "hfusion::HFusionDialect",
                           "hacc::HACCDialect",
  ];
  let options = [Option<"removeUnusedArguments", "remove-unused-arguments",
                        "bool",
                        /*default=*/"false",
                        "Whether to remove unused arguments in host wrapper "
                        "function or not">,
  ];
}

def FoldSymbolicDim : Pass<"hfusion-fold-symbolic-dim", "func::FuncOp"> {
  let summary = "Replace tensor.dim source operands to hfusion::SymbolicDimOp";
  let constructor = "mlir::hfusion::createFoldSymbolicDimPass()";
}

def UnfoldSymbolicDim : Pass<"hfusion-unfold-symbolic-dim", "func::FuncOp"> {
  let summary = "Replace hfusion::SymbolicDimOp to same symbolic arguments";
  let constructor = "mlir::hfusion::createUnfoldSymbolicDimPass()";
}

def DropSymbols : Pass<"hfusion-drop-symbols", "func::FuncOp"> {
  let summary = "Drop ranked tensor symbols from operations";
  let constructor = "mlir::hfusion::createDropSymbolsPass()";
}

def EliminateDuplicateFuncs : Pass<"hfusion-eliminate-duplicate-funcs", "ModuleOp"> {
  let summary = "Eliminate duplicate functions after fusion";
  let constructor = "mlir::hfusion::createEliminateDuplicateFuncsPass()";
}

def RemoveCacheIO
    : Pass<"hfusion-remove-cache-io", "func::FuncOp"> {
  let summary = "remove cache io";
  let constructor = "::mlir::hfusion::createRemoveCacheIO()";
  let dependentDialects = ["linalg::LinalgDialect", "hfusion::HFusionDialect",
                           "mlir::tensor::TensorDialect"];
}

def Decompose : Pass<"hfusion-decompose", "func::FuncOp">{
  let summary = "Decompose ops that implemented AggregatedOpInterface.";
  let constructor = "mlir::hfusion::createDecomposePass()";
  let options = [Option<"hfusionDecomposePhase",
           "hfusion-decompose-phase", "::bishengir::DecomposePhase",
           /*default=*/"::bishengir::DecomposePhase::NO_CONSTRAINT",
           "Specify which decompose phase to apply.", [{
            ::llvm::cl::values(
        clEnumValN(::bishengir::DecomposePhase::NO_CONSTRAINT, "no-constraint",
                   "decompose with no constraint specified"),
        clEnumValN(::bishengir::DecomposePhase::AFTER_HFUSION_FLATTEN, "after-hfusion-flatten",
                   "for ops that get decompose after tidy flatten"),
        clEnumValN(::bishengir::DecomposePhase::BEFORE_LOWER_TO_LOOPS, "before-lower-to-loops",
                   "decompose before convert linalg to loops")
    )}]>,
  ];
}

def HFusionFoldUnitDims : Pass<"hfusion-fold-unit-dims", "func::FuncOp"> {
  let summary = "Extended version of removing unit-extent dimension in Linalg ops on tensors";
  let constructor = "hfusion::createHFusionFoldUnitDimsPass()";
  let dependentDialects = [
    "bufferization::BufferizationDialect",
    "linalg::LinalgDialect",
    "memref::MemRefDialect",
    "hfusion::HFusionDialect"
  ];
}

def UpliftWhileToFor : Pass<"hfusion-uplift-while-to-for", "func::FuncOp"> {
  let summary = "Uplift scf.while loops to scf.for when possible";
  let constructor = "mlir::hfusion::createUpliftWhileToForPass()";
  let dependentDialects = ["scf::SCFDialect", "arith::ArithDialect"];
  let options =
      [Option<"bypassShapeRegistry", "bypass-shape-registry", "bool",
              /*default=*/"false",
              "Bypass shape registry check for the 3160 "
              "sign-extended while-bound normalize">,
       Option<"enablePreload", "enable-preload", "bool",
              /*default=*/"false",
              "Enable the 3160 sign-extended while-bound normalize "
              "when the kernel is registered">,
       Option<
           "workspaceMultiBufferNum", "set-workspace-multibuffer", "unsigned",
           /*default=*/"0",
           "Workspace multibuffer depth; heuristics require a non-zero value">];
}

def LoopInvariantPromotion
    : Pass<"loop-invariant-promotion", "ModuleOp"> {
  let summary = "promote transfer_read/transfer_write in loop";
  let description = [{
    Promotes loop-invariant transfer_read/transfer_write subsets of a loop
    carried tensor into a loop-carried vector, then forwards constant fills:
    a vector function that only stamps a splat constant into a `tensor.empty`
    is replaced, in its readers, by the constant itself, so the filled tensor
    no longer needs a UB buffer of its own.
  }];
  let constructor = "::mlir::hfusion::createLoopInvariantPromotionPass()";
  let dependentDialects = ["scf::SCFDialect", "vector::VectorDialect",
                           "tensor::TensorDialect", "arith::ArithDialect",
                           "affine::AffineDialect", "func::FuncDialect"];
}

def HFusionGeneralizePass : Pass<"hfusion-generalize", "func::FuncOp"> {
  let summary = "Generalize named ops to generic ops";
  let constructor = "mlir::hfusion::createHFusionGeneralizePass()";
  let dependentDialects = ["linalg::LinalgDialect", "hfusion::HFusionDialect"];
}

def PrepareI1Nx1ForVectorization
    : Pass<"hfusion-prepare-i1-nx1-for-vectorization", "func::FuncOp"> {
  let summary = "Collapse Nx1 linalg.generic with expanded i1 input before vectorization";
  let constructor = "mlir::hfusion::createPrepareI1Nx1ForVectorizationPass()";
  let dependentDialects = ["linalg::LinalgDialect", "tensor::TensorDialect"];
}

def SimplifyVFArgs : Pass<"hfusion-simplify-vf-arg", "ModuleOp"> {
  let summary = "simplify and legalize vf function arguments";
  let constructor = "mlir::hfusion::createSimplifyVFArgsPass()";
  let dependentDialects = ["arith::ArithDialect", "func::FuncDialect"];
}

def MergeVecScope : Pass<"hfusion-merge-vf", "ModuleOp"> {
    let summary = "Merge vf function";
    let constructor = "mlir::hfusion::createMergeVecScopePass()";
    let dependentDialects = ["func::FuncDialect"];
    let options=[
      Option<"mergeLevel", "merge-level",
                        "int", /*default=*/"1",
                        "Merging level. 0: no merge; 1: merge VFs only without dependency;"
                        "2: merge all VFs.">,
      Option<"mergeVFNumLimit", "merge-vf-num-limit", "int", "4",
              "allowed maximum number of merged VFs">,
  ];
}

def PullFillIntoVectorFunction
    : Pass<"hfusion-pull-fill-into-vector-function", "ModuleOp"> {
  let summary = "Pull constant scalar fills into VF callees";
  let description = [{
    Move constant 0-rank tensor fills to the SIMD VF entry when the VF has
    exactly one direct caller.
  }];
  let constructor = "mlir::hfusion::createPullFillIntoVectorFunctionPass()";
  let dependentDialects = ["tensor::TensorDialect", "func::FuncDialect",
                           "hivm::HIVMDialect", "scf::SCFDialect",
                           "arith::ArithDialect", "vector::VectorDialect"];
}

def VectorizeOps : Pass<"hfusion-vectorize-ops", "ModuleOp"> {
  let summary = "vectorize hfusion ops";
  let constructor = "mlir::hfusion::createHFusionVectorizeOpsPass()";
  let dependentDialects = [
    "bufferization::BufferizationDialect", "func::FuncDialect",
    "hfusion::HFusionDialect", "linalg::LinalgDialect",
    "memref::MemRefDialect", "tensor::TensorDialect", "vector::VectorDialect"
  ];
  let options =
      [Option<"forManualScope", "for-manual-scope", "bool", "false",
              "Enable hfusion vectorize only for manual scope function">];
}

def RemoveMaskFromUnalignedReductionLoop
    : Pass<"hfusion-remove-mask-from-unaligned-reduction-loop", "func::FuncOp"> {
  let summary = "Remove mask from unaligned reduction loops";
  let constructor = "mlir::hfusion::createRemoveMaskFromUnalignedReductionLoopPass()";
  let dependentDialects = ["linalg::LinalgDialect", "hfusion::HFusionDialect"];
}

def RemoveRedundantWriteAndReadPair
    : Pass<"remove-redundant-write-and-read-pair", "func::FuncOp"> {
  let summary = "Remove remove redundant write and read pair";
  let constructor = "::mlir::hfusion::createRemoveRedundantWriteAndReadPairPass()";
  let dependentDialects = ["arith::ArithDialect", "vector::VectorDialect"];
}

def UnrollAndForward
    : Pass<"hfusion-unroll-and-forward", "func::FuncOp"> {
  let summary = "Fully unroll small trip-count scf.for in VF and forward "
                "transfer_write -> transfer_read so intermediates stay in "
                "vector registers (no UB round-trip).";
  let description = [{
    Two-step pass:
      (1) fully unroll scf.for with constant lb/ub/step and tripCount in
          [2, max-unroll], inside a hivm.vector_function;
      (2) forward vector.transfer_read through the unrolled
          extract_slice(insert_slice(...transfer_write...)) chain to the
          source vector, eliminating the UB materialization.
    Step (2) is stricter than RemoveRedundantWriteAndReadPair: it walks the
    extract_slice(insert_slice) chain (only straight after unroll) to reach
    the defining transfer_write at the matching constant offset.
  }];
  let constructor = "::mlir::hfusion::createUnrollAndForwardPass()";
  let dependentDialects = ["scf::SCFDialect", "arith::ArithDialect",
                            "vector::VectorDialect", "tensor::TensorDialect"];
  let options = [
    Option<"maxUnroll", "max-unroll", "unsigned", "4",
           "Maximum trip count to fully unroll (caps code growth).">,
    Option<"maxBodyOps", "max-body-ops", "unsigned", "16",
           "Maximum number of operations in a loop body to allow unrolling. "
           "Bodies with more ops are not unrolled even if they match the "
           "chain pattern, to prevent code explosion.">,
  ];
}


#endif // BISHENGIR_DIALECT_HFUSION_TRANSFORMS_PASSES
