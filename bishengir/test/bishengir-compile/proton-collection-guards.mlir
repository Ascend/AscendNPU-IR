// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-triton-kernel-compile=true --enable-hfusion-compile=false --only-run-hivm-pipeline=true --use-pipeline-version=1 -o - | FileCheck %s --check-prefixes=COMMON,ON
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-triton-kernel-compile=true --enable-hfusion-compile=false --only-run-hivm-pipeline=true --use-pipeline-version=1 --proton-enable-collection-guards=false -o - | FileCheck %s --check-prefixes=COMMON,OFF --implicit-check-not=4095 --implicit-check-not=65536 --implicit-check-not=proton.instrumentation_epilogue
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-triton-kernel-compile=true --enable-hfusion-compile=false --only-run-hivm-pipeline=true --use-pipeline-version=2 --proton-enable-collection-guards=true -o - | FileCheck %s --check-prefixes=COMMON,ON
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-triton-kernel-compile=true --enable-hfusion-compile=false --only-run-hivm-pipeline=true --use-pipeline-version=2 --proton-enable-collection-guards=false -o - | FileCheck %s --check-prefixes=COMMON,OFF --implicit-check-not=4095 --implicit-check-not=65536 --implicit-check-not=proton.instrumentation_epilogue

// The compiler config must reach both lowering stages in V1 and V2. Checking
// the resulting calls also covers the in-process BiShengIR -> HIVMC bridge.
// COMMON-LABEL: llvm.func @kernel(
// ON-SAME: proton.instrumentation_epilogue
// COMMON-DAG: %[[START:.*]] = llvm.mlir.constant(1024 : i32)
// COMMON-DAG: %[[END:.*]] = llvm.mlir.constant(3072 : i32)
// ON-DAG: %[[OUTER:.*]] = llvm.mlir.constant(4095 : i32)
// ON-DAG: %[[EXIT:.*]] = llvm.mlir.constant(65536 : i32)
// COMMON: llvm.call @proton_scope_boundary(%[[START]])
// COMMON-NEXT: llvm.fence seq_cst
// COMMON-NEXT: llvm.call @proton_scope_boundary(%[[END]])
// ON-NEXT: llvm.call @proton_scope_boundary(%[[OUTER]])
// ON: llvm.call @proton_scope_boundary(%[[EXIT]])
// ON-NEXT: llvm.return
// OFF: llvm.return
// OFF-NOT: llvm.call @proton_scope_boundary

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @kernel(%gx: i32, %gy: i32, %gz: i32,
                    %px: i32, %py: i32, %pz: i32)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    proton.record start "outer"
    llvm.fence seq_cst
    proton.record end "outer"
    return
  }
}
