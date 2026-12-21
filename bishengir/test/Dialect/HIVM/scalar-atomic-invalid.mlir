// RUN: bishengir-opt %s -split-input-file -verify-diagnostics
func.func @ub(%p: memref<1xi32, #hivm.address_space<ub>>, %v: i32) {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{requires a GM memref}}
  %old = hivm.hir.scalar_atomic_add %p[%c0], %v : memref<1xi32, #hivm.address_space<ub>>, i32
  return
}
// -----
func.func @rank(%p: memref<1xi32>, %v: i32) {
  // expected-error @+1 {{requires one index per destination dimension}}
  %old = hivm.hir.scalar_atomic_add %p[], %v : memref<1xi32>, i32
  return
}
// -----
func.func @mismatch(%p: memref<1xi64>, %v: i32) {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{destination element and scalar types must match}}
  %old = hivm.hir.scalar_atomic_add %p[%c0], %v : memref<1xi64>, i32
  return
}
// -----
func.func @ambiguous_core(%p: memref<1xi32>, %v: i32) {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{scalar atomic requires one concrete execution core}}
  %old = hivm.hir.scalar_atomic_add %p[%c0], %v {hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>} : memref<1xi32>, i32
  return
}
// -----
func.func @missing_core(%p: memref<1xi32>, %v: i32)
    attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0 = arith.constant 0 : index
  // expected-error @+1 {{scalar atomic requires one concrete execution core}}
  %old = hivm.hir.scalar_atomic_add %p[%c0], %v : memref<1xi32>, i32
  return
}
