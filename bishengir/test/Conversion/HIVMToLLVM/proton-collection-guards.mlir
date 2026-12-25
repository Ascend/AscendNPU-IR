// RUN: bishengir-opt %s -pass-pipeline='builtin.module(insert-proton-kernel-exit-drain,insert-proton-kernel-exit-drain,canonicalize)' | FileCheck %s --check-prefixes=COMMON,RAW,ON
// RUN: bishengir-opt %s -triton-globalkernelargs-to-llvm -canonicalize | FileCheck %s --check-prefixes=COMMON,ARGS --implicit-check-not=65536 --implicit-check-not=proton.instrumentation_epilogue

// The drain pass preserves signatures and emits one epilogue even when run twice.
// Argument lowering alone must not insert drains.
// COMMON-LABEL: llvm.func @kernel(
// ARGS-SAME: %arg0: !llvm.ptr<1>)
// RAW-SAME: %arg0: !llvm.ptr<1>, %arg1: !llvm.ptr<1>, %arg2: i64, %arg3: i64, %arg4: i64)
// RAW-SAME: func_dyn_memref_args = dense<true>
// ON-SAME: proton.instrumentation_epilogue
// ON-DAG: %[[DRAIN:.*]] = llvm.mlir.constant(65536 : i32)
// COMMON-DAG: %[[ID:.*]] = llvm.mlir.constant(1024 : i32)
// COMMON: llvm.call @proton_scope_boundary(%[[ID]])
// ON-NEXT: llvm.call @proton_scope_boundary(%[[DRAIN]])
// COMMON-NEXT: llvm.return

// COMMON-LABEL: llvm.func @uninstrumented
// COMMON-NOT: proton.instrumentation_epilogue
// COMMON-NEXT: llvm.return
module {
  llvm.func @proton_scope_boundary(i32)
  llvm.func @kernel(%aligned: !llvm.ptr<1>, %allocated: !llvm.ptr<1>,
                    %offset: i64, %size: i64, %stride: i64)
      attributes {func_dyn_memref_args = dense<true> : vector<1xi1>,
                  hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %id = llvm.mlir.constant(1024 : i32) : i32
    llvm.call @proton_scope_boundary(%id) : (i32) -> ()
    llvm.return
  }
  llvm.func @uninstrumented() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    llvm.return
  }
}
