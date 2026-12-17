//===-- Passes.td - transforms pass definition file -----------*-tablegen-*-==//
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

#ifndef BISHENGIR_TRANSFORMS_PASSES_H
#define BISHENGIR_TRANSFORMS_PASSES_H

include "mlir/Pass/PassBase.td"
include "mlir/Rewrite/PassUtil.td"

def CanonicalizeModule : Pass<"canonicalize-module", "mlir::ModuleOp"> {
  let summary = "CanonicalizeModule operations";
  let description = [{This pass performs canonicalizations on ModuleOp}];
  let constructor = "bishengir::createCanonicalizeModulePass()";
}

def LowerPreciseMath : Pass<"lower-precise-math", "mlir::func::FuncOp"> {
  let summary = "Lower precise div/sqrt to the correctly rounded regbase ops";
  let description = [{
    Lower arithExt.divfhp / mathExt.sqrtfhp to the high precision
    hfusion elementwise ops (divfhp / sqrtfhp) and the scalar fallbacks.
  }];
  let constructor = "bishengir::createLowerPreciseMathPass()";
}

def LowerToCPUBackend : Pass<"hivm-lower-to-cpu-backend", "mlir::ModuleOp"> {
  let summary = "lower current context to trace the intrinsics in cpu backend, "
                "which helps to verify correctness of intrinsics.";
  let description = [{
    After hivm-to-std in current pass pipeline, most of module contents are
    general operations which belong to standard dialect, while few are still
    carring hivm special trait, like intrinsic and memory space attribute of
    memref type.

    To enable module could be accepted by cpu backend in next compilation, here
    just eliminate these hivm special traits.
  }];

  let constructor = "bishengir::createLowerToCPUBackendPass()";
  let dependentDialects = ["mlir::memref::MemRefDialect",
                           "mlir::hivm::HIVMDialect", "mlir::func::FuncDialect",
                           "mlir::LLVM::LLVMDialect"];

  let options = [Option<"enableTritonKernelCompile",
                        "enable-triton-kernel-compile", "bool", "false",
                        "Help to determine source info of launch block dim">];
}

def DeadFunctionElimination : Pass<"dead-func-elimination", "mlir::ModuleOp"> {
  let summary = "Eliminate functions that are dead.";
  let description = [{
    Remove a function-like op that is known to have no use in the module.

    Note: in comparison to the SymbolDCE pass, this pass:
      1. Only targets function-like ops;
      2. Is more agressive. It will remove function's that are public;
      3. Provids a mechanism to specify which functions to remove.
  }];
  let constructor = "bishengir::createDeadFunctionEliminationPass()";
}

def ExtendedCanonicalizer : Pass<"canonicalize-ext"> {
  let constructor = "bishengir::createExtendedCanonicalizerPass()";
}

def InjectIR : Pass<"inject-ir", "mlir::ModuleOp"> {
  let summary = "Load IR from file and replace matching functions for debug.";
  let description = [{
    When a file path is set via option (e.g. inject-ir{file-path=...} or
    compile option --inject-ir-from-file), this pass loads the module from
    that file and replaces the body of each function in the current module
    that has the same name as a function in the loaded module. Used for
    debugging the pass pipeline by injecting IR from a previously dumped file.
  }];
  let constructor = "bishengir::createInjectIRPass()";
  let options = [Option<"filePath", "file-path", "std::string", "\"\"",
                        "Path to IR file; functions from this file replace "
                        "matching functions in the current module">];
}

def FuseReductionIntoLoop : Pass<"fuse-reduction-into-loop",
                                  "mlir::func::FuncOp"> {
  let summary = "Fuse post-loop reductions into the loop body";
  let description = [{
    This pass identifies linalg.reduce operations that consume scf.for loop
    results and fuses them into the loop body.  When a loop accumulates full
    (e.g. 2-D) tensors via arith.addf and a subsequent linalg.reduce collapses
    the accumulated result to a lower-rank tensor, this pass moves the
    reduction inside the loop so that the loop carries the smaller accumulator
    directly.  This can reduce on-chip buffer pressure and improve data locality.

    The `zero-only` mode (default) requires a known-zero loop initializer.
    The `late` mode also accepts nonzero or unknown initializers: it accumulates
    tile sums from zero, then reduces the original initializer and adds its sum
    after the loop.
    The separate `linalg.reduce outs` value is included once, even when the
    loop runs zero times.

    Enable the pass explicitly:

    ```sh
    bishengir-opt input.mlir --fuse-reduction-into-loop
    bishengir-compile input.mlir --enable-fuse-reduction-into-loop=true

    bishengir-opt input.mlir --fuse-reduction-into-loop="mode=late"
    bishengir-compile input.mlir --enable-fuse-reduction-into-loop=true \
      --fuse-reduction-into-loop-mode=late
    ```

    Compiler fusion is disabled by default and applies only to Triton kernels
    on register-based targets. Setting the compiler mode alone does not enable
    fusion.

    Enabling this pass allows reassociation and ignores the sign of zero.
    Fusion can change rounding, lose small results, overflow or produce NaNs.
    Validate numerical accuracy and benchmark runtime and memory against fusion
    disabled before enabling it; gains are not guaranteed. Late mode keeps the
    full initializer live across the loop and may use more on-chip memory.
  }];
  let constructor = "bishengir::createFuseReductionIntoLoopPass()";
  let options = [
    Option<"mode", "mode", "bishengir::FuseReductionIntoLoopMode",
           "bishengir::FuseReductionIntoLoopMode::ZeroOnly",
           "Loop initializer handling: zero-only or late",
           [{llvm::cl::values(
             clEnumValN(bishengir::FuseReductionIntoLoopMode::ZeroOnly,
                        "zero-only", "Fuse only known-zero initializers"),
             clEnumValN(bishengir::FuseReductionIntoLoopMode::Late,
                        "late", "Reduce the initializer after the loop"))}]>
  ];
  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::linalg::LinalgDialect",
    "mlir::scf::SCFDialect",
    "mlir::tensor::TensorDialect",
  ];
}

def EliminateSingleIterationScfFor
    : Pass<"eliminate-single-iteration-scf-for", "mlir::func::FuncOp"> {
  let summary = "Eliminate scf.for loops that iterate exactly once";
  let description = [{
    Removes each `scf.for` that is proven to run exactly one iteration.

    Proof strategies (see `AffineMinMaxValueBoundsCollector`):
    - Trip count from constant or ValueBounds-collapsed lower/upper/step, or
      a constant induction variable (same as the former standalone pass).
    - Header bounds refined using intervals recorded for `affine.min` /
      `affine.max` results (including discrete enumeration over a constant
      `scf.for` IV when needed).

    The loop body is cloned once with the induction variable and `iter_args`
    mapped to header values; the `scf.for` is replaced by the body's yield.
  }];
  let constructor = "bishengir::createEliminateSingleIterationScfForPass()";
  let dependentDialects = [
    "affine::AffineDialect",
    "arith::ArithDialect",
    "scf::SCFDialect",
  ];
  let options =
      [Option<"dumpAffineMinmaxBounds", "dump-affine-minmax-bounds", "bool",
              "false",
              "If true, dump AffineMinMaxValueBoundsCollector value2bounds to "
              "stderr in a stable format (for lit/FileCheck).">,
       Option<"foldDominatedMins", "fold-dominated-mins", "bool", "true",
              "Replace an affine.min whose candidate is proven no greater "
              "than every other with that candidate.">];
}

//===----------------------------------------------------------------------===//
// DebugMemory
//===----------------------------------------------------------------------===//

def DebugMemory : Pass<"debug-memory", "mlir::ModuleOp"> {
  let summary = "The pass allows developers review in Python intermediate "
    "element-wise ops results from kernel after kernel execution. These ops "
    "can be available only in kernel after Triton operation decomposition.";

  let description = [{
    The pass collects results of element-wise AVE dialect operations and
    returns results to executed Python. Element-wise AVE dialect operations
    can be created during Triton operation decomposition in compiler
    compilation pipeline and not available in Triton kernel code.

    All collected results are returned in one tensor. Python type
    IntermediateTensor which parses returned tensor to human readable
    separated by operation result is placed here:
      bishengir/python/bishengir/debugging_capabilities.py

    To enable the pass you should defined environment variable:
      export ASCEND_DEBUG_PRINT=ALL
  }];
  let constructor = "bishengir::createDebugMemoryPass()";
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];

  let options = [Option<"actionsList",
                        "actions", "std::string", "",
                        "Debug actions list">,
                 Option<"cacheFilePath",
                        "cache-file-path", "std::string", "",
                        "Cache file path">];
}

def DebugLLVM : Pass<"debug-llvm", "mlir::ModuleOp"> {
  let summary = "Debug LLVM dialect";
  let description = [{
    Debug LLVM dialect
  }];
  let constructor = "bishengir::createDebugLLVMPass()";
  let dependentDialects = ["mlir::LLVM::LLVMDialect"];

  let options = [Option<"actionsList",
                        "actions", "std::string", "",
                        "Debug actions list">,
                 Option<"cacheFilePath",
                        "cache-file-path", "std::string", "",
                        "Cache file path">];
}

#endif //BISHENGIR_TRANSFORMS_PASSES_H
