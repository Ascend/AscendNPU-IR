// RUN: split-file %s %t
// RUN: bishengir-opt %t/local.mlir -hivm-v2-split-kernel | FileCheck %s
// RUN: not bishengir-opt %t/shared.mlir -hivm-v2-split-kernel 2>&1 | FileCheck %s --check-prefix=SHARED
// SHARED: filtered operation has live results on the other core
// CHECK-LABEL: func.func @vector_retry_mix_aic
// CHECK-NOT: scalar_atomic
// CHECK-NOT: scf.while
// CHECK: return
// CHECK-LABEL: func.func @vector_retry_mix_aiv
// CHECK: scalar_atomic_cas
// CHECK: scf.while
// CHECK: scalar_atomic_cas
// CHECK-NOT: scalar_atomic
// CHECK-NOT: scf.while
// CHECK: return
// CHECK-LABEL: func.func @cube_retry_mix_aic
// CHECK: scalar_atomic_cas
// CHECK: scf.while
// CHECK: scalar_atomic_cas
// CHECK-NOT: scalar_atomic
// CHECK-NOT: scf.while
// CHECK: return
// CHECK-LABEL: func.func @cube_retry_mix_aiv
// CHECK-NOT: scalar_atomic
// CHECK-NOT: scf.while
// CHECK: return
// CHECK-LABEL: func.func @bounded_mix_aic
// CHECK-NOT: scf.for
// CHECK-NOT: scalar_atomic
// CHECK: return
// CHECK-LABEL: func.func @bounded_mix_aiv
// CHECK: scf.for
// CHECK: scalar_atomic_cas
// CHECK: scf.yield
//--- local.mlir
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
func.func @vector_retry(%sync: memref<?xi8>, %workspace: memref<?xi8>, %p: memref<1xi32>, %out: memref<1xi32>) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd", hivm.func_core_type = #hivm.func_core_type<MIX>, hivm.core_ratio = #hivm.core_ratio<1, 1>} {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %first = hivm.hir.scalar_atomic_cas %p[%c0], %zero, %one {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : memref<1xi32>, i32
  %result:2 = scf.while (%expected = %zero, %old = %first) : (i32, i32) -> (i32, i32) {
    %retry = arith.cmpi ne, %old, %expected : i32
    scf.condition(%retry) %expected, %old : i32, i32
  } do {
  ^bb0(%expected: i32, %old: i32):
    %next = arith.addi %old, %one : i32
    %observed = hivm.hir.scalar_atomic_cas %p[%c0], %old, %next {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : memref<1xi32>, i32

    scf.yield %old, %observed : i32, i32
  }
  memref.store %result#1, %out[%c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : memref<1xi32>
  return
}
func.func @cube_retry(%sync: memref<?xi8>, %workspace: memref<?xi8>, %p: memref<1xi32>, %out: memref<1xi32>) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd", hivm.func_core_type = #hivm.func_core_type<MIX>, hivm.core_ratio = #hivm.core_ratio<1, 1>} {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %first = hivm.hir.scalar_atomic_cas %p[%c0], %zero, %one {hivm.tcore_type = #hivm.tcore_type<CUBE>} : memref<1xi32>, i32
  %result:2 = scf.while (%expected = %zero, %old = %first) : (i32, i32) -> (i32, i32) {
    %retry = arith.cmpi ne, %old, %expected : i32
    scf.condition(%retry) %expected, %old : i32, i32
  } do {
  ^bb0(%expected: i32, %old: i32):
    %next = arith.addi %old, %one : i32
    %observed = hivm.hir.scalar_atomic_cas %p[%c0], %old, %next {hivm.tcore_type = #hivm.tcore_type<CUBE>} : memref<1xi32>, i32

    scf.yield %old, %observed : i32, i32
  }
  memref.store %result#1, %out[%c0] {hivm.tcore_type = #hivm.tcore_type<CUBE>} : memref<1xi32>
  return
}
// The CAS inherits the loop's core. Its old value feeds the next iteration.
func.func @bounded(%p: memref<1xi32>, %limit: index) attributes {
    hivm.func_core_type = #hivm.func_core_type<MIX>, hivm.core_ratio = #hivm.core_ratio<1, 1>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0 : i32
  %result = scf.for %i = %c0 to %limit step %c1 iter_args(%old = %zero) -> (i32) {
    %observed = hivm.hir.scalar_atomic_cas %p[%c0], %old, %zero : memref<1xi32>, i32
    scf.yield %observed : i32
  } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
  return
}
}
//--- shared.mlir
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
func.func @shared(%sync: memref<?xi8>, %workspace: memref<?xi8>, %p: memref<1xi32>, %out: memref<1xi32>) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd", hivm.func_core_type = #hivm.func_core_type<MIX>, hivm.core_ratio = #hivm.core_ratio<1, 1>} {
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %first = hivm.hir.scalar_atomic_cas %p[%c0], %zero, %one {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : memref<1xi32>, i32
  %result:2 = scf.while (%expected = %zero, %old = %first) : (i32, i32) -> (i32, i32) {
    %retry = arith.cmpi ne, %old, %expected : i32
    scf.condition(%retry) %expected, %old : i32, i32
  } do {
  ^bb0(%expected: i32, %old: i32):
    %next = arith.addi %old, %one : i32
    %observed = hivm.hir.scalar_atomic_cas %p[%c0], %old, %next {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : memref<1xi32>, i32
    memref.store %one, %out[%c0] {hivm.tcore_type = #hivm.tcore_type<CUBE>} : memref<1xi32>
    scf.yield %old, %observed : i32, i32
  }
  memref.store %result#1, %out[%c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : memref<1xi32>
  return
}
}
