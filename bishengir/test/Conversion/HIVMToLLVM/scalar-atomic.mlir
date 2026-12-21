// RUN: split-file %s %t
// RUN: bishengir-opt %t/valid.mlir -convert-hivm-to-llvm | FileCheck %s
// RUN: bishengir-opt %t/valid.mlir -convert-hivm-to-llvm -reconcile-unrealized-casts -canonicalize | bishengir-translate -mlir-to-llvmir | FileCheck %s --check-prefix=LLVM
// RUN: not bishengir-opt %t/old-target.mlir -convert-hivm-to-llvm 2>&1 | FileCheck %s --check-prefix=TARGET
// RUN: not bishengir-opt %t/no-space.mlir -convert-hivm-to-llvm 2>&1 | FileCheck %s --check-prefix=SPACE
// SPACE: requires a GM memref at LLVM lowering
// TARGET: scalar atomic currently requires an Ascend950 target

// RUN: bishengir-opt %t/effects.mlir -canonicalize -cse | FileCheck %s --check-prefix=EFFECTS
// RUN: bishengir-opt %t/effects.mlir -hivm-mark-disable-load -convert-hivm-to-llvm | FileCheck %s --check-prefix=CACHE

//--- valid.mlir
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: llvm.func @cas_s32
  // CHECK: llvm.call_intrinsic "llvm.hivm.atom.CAS.G.u32"
  // LLVM-LABEL: define {{.*}} @cas_s32
  // LLVM: call {{.*}} @llvm.hivm.atom.CAS.G.u32
  func.func @cas_s32(%dst: memref<1xi32, #hivm.address_space<gm>>, %value: i32, %desired: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_cas %dst[%c0], %value, %desired : memref<1xi32, #hivm.address_space<gm>>, i32
    return %old : i32
  }
  // CHECK-LABEL: llvm.func @xchg_s32
  // CHECK: llvm.call_intrinsic "llvm.hivm.atom.EXCH.G.u32"
  // LLVM-LABEL: define {{.*}} @xchg_s32
  // LLVM: call {{.*}} @llvm.hivm.atom.EXCH.G.u32
  func.func @xchg_s32(%dst: memref<1xi32, #hivm.address_space<gm>>, %value: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_xchg %dst[%c0], %value : memref<1xi32, #hivm.address_space<gm>>, i32
    return %old : i32
  }
  // CHECK-LABEL: llvm.func @add_s32
  // CHECK: llvm.call_intrinsic "llvm.hivm.atom.ADD.G.s32"
  // LLVM-LABEL: define {{.*}} @add_s32
  // LLVM: call {{.*}} @llvm.hivm.atom.ADD.G.s32
  func.func @add_s32(%dst: memref<1xi32, #hivm.address_space<gm>>, %value: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_add %dst[%c0], %value : memref<1xi32, #hivm.address_space<gm>>, i32
    return %old : i32
  }
  // CHECK-LABEL: llvm.func @max_u32
  // CHECK: llvm.call_intrinsic "llvm.hivm.atom.MAX.G.u32"
  // LLVM-LABEL: define {{.*}} @max_u32
  // LLVM: call {{.*}} @llvm.hivm.atom.MAX.G.u32
  func.func @max_u32(%dst: memref<1xi32, #hivm.address_space<gm>>, %value: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_max %dst[%c0], %value {is_unsigned = true} : memref<1xi32, #hivm.address_space<gm>>, i32
    return %old : i32
  }
  // CHECK-LABEL: llvm.func @cas_s64
  // CHECK: llvm.call_intrinsic "llvm.hivm.atom.CAS.G.u64"
  // LLVM-LABEL: define {{.*}} @cas_s64
  // LLVM: call {{.*}} @llvm.hivm.atom.CAS.G.u64
  func.func @cas_s64(%dst: memref<1xi64, #hivm.address_space<gm>>, %value: i64, %desired: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_cas %dst[%c0], %value, %desired : memref<1xi64, #hivm.address_space<gm>>, i64
    return %old : i64
  }
  // CHECK-LABEL: llvm.func @xchg_s64
  // CHECK: llvm.call_intrinsic "llvm.hivm.atom.EXCH.G.u64"
  // LLVM-LABEL: define {{.*}} @xchg_s64
  // LLVM: call {{.*}} @llvm.hivm.atom.EXCH.G.u64
  func.func @xchg_s64(%dst: memref<1xi64, #hivm.address_space<gm>>, %value: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_xchg %dst[%c0], %value : memref<1xi64, #hivm.address_space<gm>>, i64
    return %old : i64
  }
  // CHECK-LABEL: llvm.func @max_s64
  // CHECK: llvm.call_intrinsic "llvm.hivm.atom.MAX.G.s64"
  // LLVM-LABEL: define {{.*}} @max_s64
  // LLVM: call {{.*}} @llvm.hivm.atom.MAX.G.s64
  func.func @max_s64(%dst: memref<1xi64, #hivm.address_space<gm>>, %value: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_max %dst[%c0], %value : memref<1xi64, #hivm.address_space<gm>>, i64
    return %old : i64
  }
  // CHECK-LABEL: llvm.func @add_u64
  // CHECK: llvm.call_intrinsic "llvm.hivm.atom.ADD.G.u64"
  // LLVM-LABEL: define {{.*}} @add_u64
  // LLVM: call {{.*}} @llvm.hivm.atom.ADD.G.u64
  func.func @add_u64(%dst: memref<1xi64, #hivm.address_space<gm>>, %value: i64) -> i64 {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_add %dst[%c0], %value {is_unsigned = true} : memref<1xi64, #hivm.address_space<gm>>, i64
    return %old : i64
  }
  // CHECK-LABEL: llvm.func @cas_fp32
  // CHECK: llvm.call_intrinsic "llvm.hivm.atom.CAS.G.u32"
  // LLVM-LABEL: define {{.*}} @cas_fp32
  // LLVM: call {{.*}} @llvm.hivm.atom.CAS.G.u32
  func.func @cas_fp32(%dst: memref<1xf32, #hivm.address_space<gm>>, %value: f32, %desired: f32) -> f32 {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_cas %dst[%c0], %value, %desired : memref<1xf32, #hivm.address_space<gm>>, f32
    return %old : f32
  }
  // CHECK-LABEL: llvm.func @xchg_fp32
  // CHECK: llvm.call_intrinsic "llvm.hivm.atom.EXCH.G.u32"
  // LLVM-LABEL: define {{.*}} @xchg_fp32
  // LLVM: call {{.*}} @llvm.hivm.atom.EXCH.G.u32
  func.func @xchg_fp32(%dst: memref<1xf32, #hivm.address_space<gm>>, %value: f32) -> f32 {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_xchg %dst[%c0], %value : memref<1xf32, #hivm.address_space<gm>>, f32
    return %old : f32
  }
  // CHECK-LABEL: llvm.func @add_fp32
  // CHECK: llvm.call_intrinsic "llvm.hivm.atom.ADD.G.fp32"
  // LLVM-LABEL: define {{.*}} @add_fp32
  // LLVM: call {{.*}} @llvm.hivm.atom.ADD.G.fp32
  func.func @add_fp32(%dst: memref<1xf32, #hivm.address_space<gm>>, %value: f32) -> f32 {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_add %dst[%c0], %value : memref<1xf32, #hivm.address_space<gm>>, f32
    return %old : f32
  }
  // CHECK-LABEL: llvm.func @min_fp32
  // CHECK: llvm.call_intrinsic "llvm.hivm.atom.MIN.G.fp32"
  // LLVM-LABEL: define {{.*}} @min_fp32
  // LLVM: call {{.*}} @llvm.hivm.atom.MIN.G.fp32
  func.func @min_fp32(%dst: memref<1xf32, #hivm.address_space<gm>>, %value: f32) -> f32 {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_min %dst[%c0], %value : memref<1xf32, #hivm.address_space<gm>>, f32
    return %old : f32
  }
}

//--- old-target.mlir
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unsupported(%p: memref<1xi32, #hivm.address_space<gm>>, %v: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_add %p[%c0], %v : memref<1xi32, #hivm.address_space<gm>>, i32
    return %old : i32
  }
}

//--- no-space.mlir
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @no_space(%p: memref<1xi32>, %v: i32) {
    %c0 = arith.constant 0 : index
    %old = hivm.hir.scalar_atomic_add %p[%c0], %v : memref<1xi32>, i32
    return
  }
}

//--- effects.mlir
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CACHE-LABEL: llvm.func @effects
  // CACHE: llvm.call @llvm.hivm.ST.DEV.u32
  // CACHE-COUNT-2: llvm.call_intrinsic "llvm.hivm.atom.ADD.G.s32"
  // CACHE: hivm.hir.load_scalar
  // CACHE: llvm.load
  // EFFECTS-LABEL: func.func @effects
  // EFFECTS-COUNT-2: hivm.hir.scalar_atomic_add
  func.func @effects(%p: memref<1xi32, #hivm.address_space<gm>>,
                     %alias: memref<1xi32, #hivm.address_space<gm>>,
                     %unrelated: memref<1xi32, #hivm.address_space<gm>>) -> i32 {
    %c0 = arith.constant 0 : index
    %one = arith.constant 1 : i32
    memref.store %one, %alias[%c0] {disableDCache = 0 : i32} : memref<1xi32, #hivm.address_space<gm>>
    %a = hivm.hir.scalar_atomic_add %p[%c0], %one : memref<1xi32, #hivm.address_space<gm>>, i32
    %b = hivm.hir.scalar_atomic_add %p[%c0], %one : memref<1xi32, #hivm.address_space<gm>>, i32
    %read = memref.load %alias[%c0] {disableDCache = 0 : i32} : memref<1xi32, #hivm.address_space<gm>>
    %cached = memref.load %unrelated[%c0] : memref<1xi32, #hivm.address_space<gm>>
    %sum = arith.addi %read, %cached : i32
    return %sum : i32
  }
}
