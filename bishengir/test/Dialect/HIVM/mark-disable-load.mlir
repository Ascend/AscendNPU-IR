// RUN: bishengir-opt %s --hivm-mark-disable-load -split-input-file | FileCheck %s

// AIV hivm.hir.load of %arg0 writes UB dest only (SAP %arg5 FP) — AIC load
// must not get disableDCache. AIV hir.store to %arg1 still marks. %arg2 load-only.

// CHECK-LABEL: func.func @kernel_mix_aic
// CHECK: memref.load %arg0[%{{.*}}] {markDCacheInvalidatePatternVisited = 0 : i32} :
// CHECK: memref.load %arg1[%{{.*}}] {disableDCache = 0 : i32, markDCacheInvalidatePatternVisited = 0 : i32}
// CHECK: memref.load %arg2[%{{.*}}] {markDCacheInvalidatePatternVisited = 0 : i32} :
func.func @kernel_mix_aic(
    %arg0: memref<1xi32, #hivm.address_space<gm>>,
    %arg1: memref<1xi32, #hivm.address_space<gm>>,
    %arg2: memref<1xi32, #hivm.address_space<gm>>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix} {
  %c0 = arith.constant 0 : index
  %0 = memref.load %arg0[%c0] : memref<1xi32, #hivm.address_space<gm>>
  %1 = memref.load %arg1[%c0] : memref<1xi32, #hivm.address_space<gm>>
  %2 = memref.load %arg2[%c0] : memref<1xi32, #hivm.address_space<gm>>
  return
}

func.func @kernel_mix_aiv(
    %arg0: memref<1xi32, #hivm.address_space<gm>>,
    %arg1: memref<1xi32, #hivm.address_space<gm>>,
    %arg2: memref<1xi32, #hivm.address_space<gm>>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
  %ub = memref.alloc() : memref<1xi32, #hivm.address_space<ub>>
  hivm.hir.load ins(%arg0 : memref<1xi32, #hivm.address_space<gm>>)
      outs(%ub : memref<1xi32, #hivm.address_space<ub>>)
  hivm.hir.store ins(%ub : memref<1xi32, #hivm.address_space<ub>>)
      outs(%arg1 : memref<1xi32, #hivm.address_space<gm>>)
  return
}

// -----

// Same-function memref.store of a GM arg still disables dcache on its load.

// CHECK-LABEL: func.func @same_func_store
// CHECK: memref.load %arg0[%{{.*}}] {disableDCache = 0 : i32, markDCacheInvalidatePatternVisited = 0 : i32}
func.func @same_func_store(%arg0: memref<1xi32, #hivm.address_space<gm>>) {
  %c0 = arith.constant 0 : index
  %v = memref.load %arg0[%c0] : memref<1xi32, #hivm.address_space<gm>>
  memref.store %v, %arg0[%c0] : memref<1xi32, #hivm.address_space<gm>>
  return
}

// -----

// A write through a view of the same argument invalidates scalar fallback
// reads through another view. A load-only argument must stay cached.
// CHECK-LABEL: func.func @structured_alias
// CHECK: hivm.hir.load {{.*}} {disableDCache = 0 : i32, markDCacheInvalidatePatternVisited = 0 : i32}
// CHECK: hivm.hir.load {{.*}} {markDCacheInvalidatePatternVisited = 0 : i32}
func.func @structured_alias(
    %rw: memref<4xi8, #hivm.address_space<gm>>,
    %ro: memref<2xi8, #hivm.address_space<gm>>) {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1 : i8
  %read = memref.subview %rw[0] [2] [1] : memref<4xi8, #hivm.address_space<gm>> to memref<2xi8, strided<[1]>, #hivm.address_space<gm>>
  %write = memref.subview %rw[0] [2] [1] : memref<4xi8, #hivm.address_space<gm>> to memref<2xi8, strided<[1]>, #hivm.address_space<gm>>
  %ub = memref.alloc() : memref<2xi8, strided<[2]>, #hivm.address_space<ub>>
  hivm.hir.load ins(%read : memref<2xi8, strided<[1]>, #hivm.address_space<gm>>) outs(%ub : memref<2xi8, strided<[2]>, #hivm.address_space<ub>>)
  memref.store %one, %write[%c0] : memref<2xi8, strided<[1]>, #hivm.address_space<gm>>
  hivm.hir.load ins(%ro : memref<2xi8, #hivm.address_space<gm>>) outs(%ub : memref<2xi8, strided<[2]>, #hivm.address_space<ub>>)
  return
}

// -----

// The corresponding argument in the paired cube function is written. A
// similarly named unrelated function must not affect the read-only argument.
// CHECK-LABEL: func.func @structured_mix_aiv
// CHECK: hivm.hir.load {{.*}} {disableDCache = 0 : i32, markDCacheInvalidatePatternVisited = 0 : i32}
// CHECK: hivm.hir.load {{.*}} {markDCacheInvalidatePatternVisited = 0 : i32}
func.func @structured_mix_aiv(
    %rw: memref<2xi8, #hivm.address_space<gm>>,
    %ro: memref<2xi8, #hivm.address_space<gm>>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
  %ub = memref.alloc() : memref<2xi8, strided<[2]>, #hivm.address_space<ub>>
  hivm.hir.load ins(%rw : memref<2xi8, #hivm.address_space<gm>>) outs(%ub : memref<2xi8, strided<[2]>, #hivm.address_space<ub>>)
  hivm.hir.load ins(%ro : memref<2xi8, #hivm.address_space<gm>>) outs(%ub : memref<2xi8, strided<[2]>, #hivm.address_space<ub>>)
  return
}
func.func @structured_mix_aic(
    %rw: memref<2xi8, #hivm.address_space<gm>>,
    %ro: memref<2xi8, #hivm.address_space<gm>>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix} {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1 : i8
  memref.store %one, %rw[%c0] : memref<2xi8, #hivm.address_space<gm>>
  return
}
func.func @unrelated(%arg: memref<2xi8, #hivm.address_space<gm>>) {
  %c0 = arith.constant 0 : index
  %one = arith.constant 1 : i8
  memref.store %one, %arg[%c0] : memref<2xi8, #hivm.address_space<gm>>
  return
}

// -----

// CHECK-LABEL: func.func @load_written_ub
// CHECK-NOT: disableDCache
// CHECK: return
func.func @load_written_ub(%arg: memref<1xi32, #hivm.address_space<ub>>, %value: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : index
  %local = memref.alloca() : memref<1xi32, #hivm.address_space<ub>>
  memref.store %value, %arg[%c0] : memref<1xi32, #hivm.address_space<ub>>
  memref.store %value, %local[%c0] : memref<1xi32, #hivm.address_space<ub>>
  %a = memref.load %arg[%c0] : memref<1xi32, #hivm.address_space<ub>>
  %b = memref.load %local[%c0] : memref<1xi32, #hivm.address_space<ub>>
  return %a, %b : i32, i32
}
