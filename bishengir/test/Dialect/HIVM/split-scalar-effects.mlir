// RUN: split-file %s %t
// RUN: bishengir-opt %t/local.mlir -hivm-v2-split-kernel | FileCheck %s --check-prefix=LOCAL
// RUN: bishengir-opt %t/anchor.mlir -hivm-v2-split-kernel | FileCheck %s --check-prefix=ANCHOR
// RUN: bishengir-opt %t/rmw.mlir -hivm-split-mix-kernel | FileCheck %s --check-prefix=RMW
// RUN: bishengir-opt %t/rmw.mlir -hivm-v2-split-kernel | FileCheck %s --check-prefix=RMW
// RMW-LABEL: func.func @probe_mix_aic
// RMW-NOT: memref.atomic_rmw
// RMW: return
// RMW-LABEL: func.func @probe_mix_aiv
// RMW: memref.atomic_rmw
// RMW-NOT: memref.atomic_rmw
// RMW: return
// LOCAL-LABEL: func.func @local_mix_aic
// LOCAL-NOT: scf.while
// LOCAL-NOT: memref.store
// LOCAL: return
// LOCAL-LABEL: func.func @local_mix_aiv
// LOCAL: scf.while
// LOCAL: memref.store
// LOCAL: return
// ANCHOR-LABEL: func.func @anchor_mix_aic
// ANCHOR: scf.while
// ANCHOR: hivm.hir.anchor
// ANCHOR: return
// ANCHOR-LABEL: func.func @anchor_mix_aiv
// ANCHOR: scf.while
// ANCHOR: hivm.hir.anchor
// ANCHOR: return
//--- local.mlir
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
func.func @local(%sync: memref<?xi8>, %workspace: memref<?xi8>, %p: memref<1xi32>, %out: memref<1xi32>)
attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local",
mix_mode = "mix", parallel_mode = "simd", hivm.func_core_type = #hivm.func_core_type<MIX>,
hivm.core_ratio = #hivm.core_ratio<1, 1>} {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1 : i32
  %limit = arith.constant 4 : i32
  %first = memref.load %p[%c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : memref<1xi32>
  %result = scf.while (%old = %first) : (i32) -> (i32) {
    %retry = arith.cmpi slt, %old, %limit : i32
    scf.condition(%retry) %old : i32
  } do {
  ^bb0(%old: i32):
    %next = arith.addi %old, %one : i32
    memref.store %next, %p[%c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : memref<1xi32>
    scf.yield %next : i32
  }
  memref.store %result, %out[%c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : memref<1xi32>
  return
}
}
//--- anchor.mlir
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
func.func @anchor(%sync: memref<?xi8>, %workspace: memref<?xi8>, %p: memref<1xi32>, %out: memref<1xi32>)
attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local",
mix_mode = "mix", parallel_mode = "simd", hivm.func_core_type = #hivm.func_core_type<MIX>,
hivm.core_ratio = #hivm.core_ratio<1, 1>} {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1 : i32
  %limit = arith.constant 4 : i32
  %first = arith.constant 0 : i32
  %result = scf.while (%old = %first) : (i32) -> (i32) {
    %retry = arith.cmpi slt, %old, %limit : i32
    scf.condition(%retry) %old : i32
  } do {
  ^bb0(%old: i32):
    %next = arith.addi %old, %one : i32
    memref.store %next, %p[%c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : memref<1xi32>
    hivm.hir.anchor {id = 0 : i64}
    scf.yield %next : i32
  }
  memref.store %result, %out[%c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : memref<1xi32>
  return
}
}

//--- rmw.mlir
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
func.func @probe(%sync: memref<?xi8>, %workspace: memref<?xi8>, %counter: memref<?xi32>, %out: memref<?xi32>) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd", hivm.func_core_type = #hivm.func_core_type<MIX>, hivm.core_ratio = #hivm.core_ratio<1, 1>} {
%c0 = arith.constant 0 : index
%one = arith.constant 1 : i32
scope.scope : () -> () {
%old = memref.atomic_rmw addi %one, %counter[%c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : (i32, memref<?xi32>) -> i32
memref.store %old, %out[%c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : memref<?xi32>
scope.return
} {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
return
}}
