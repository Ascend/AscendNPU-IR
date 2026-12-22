// RUN: bishengir-opt %s -convert-hivm-to-llvm | FileCheck %s --check-prefix=CORE
// CORE: llvm.func @llvm.hivm.ST.DEV.u32
// CORE-SAME: hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>
// RUN: bishengir-opt %s -convert-hivm-to-llvm -reconcile-unrealized-casts -canonicalize | bishengir-translate -mlir-to-llvmir | FileCheck %s
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: define {{.*}} @i32_default
  // CHECK-NOT: @llvm.hivm.LD.DEV
  // CHECK: load
  // CHECK-NOT: @llvm.hivm.ST.DEV
  // CHECK: store
  func.func @i32_default(%src: memref<?xi32, strided<[?], offset: ?>, #hivm.address_space<gm>>, %dst: memref<?xi32, strided<[?], offset: ?>, #hivm.address_space<gm>>, %i: index) {
    %v = memref.load %src[%i] : memref<?xi32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    memref.store %v, %dst[%i] : memref<?xi32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    return
  }
  // CHECK-LABEL: define {{.*}} @i32_bypass
  // CHECK: call {{.*}} @llvm.hivm.LD.DEV
  // CHECK: call {{.*}} @llvm.hivm.ST.DEV
  func.func @i32_bypass(%src: memref<?xi32, strided<[?], offset: ?>, #hivm.address_space<gm>>, %dst: memref<?xi32, strided<[?], offset: ?>, #hivm.address_space<gm>>, %i: index) {
    %v = memref.load %src[%i] {disableDCache = 0 : i32} : memref<?xi32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    memref.store %v, %dst[%i] {disableDCache = 0 : i32} : memref<?xi32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    return
  }
  // CHECK-LABEL: define {{.*}} @i64_default
  // CHECK-NOT: @llvm.hivm.LD.DEV
  // CHECK: load
  // CHECK-NOT: @llvm.hivm.ST.DEV
  // CHECK: store
  func.func @i64_default(%src: memref<?xi64, strided<[?], offset: ?>, #hivm.address_space<gm>>, %dst: memref<?xi64, strided<[?], offset: ?>, #hivm.address_space<gm>>, %i: index) {
    %v = memref.load %src[%i] : memref<?xi64, strided<[?], offset: ?>, #hivm.address_space<gm>>
    memref.store %v, %dst[%i] : memref<?xi64, strided<[?], offset: ?>, #hivm.address_space<gm>>
    return
  }
  // CHECK-LABEL: define {{.*}} @i64_bypass
  // CHECK: call {{.*}} @llvm.hivm.LD.DEV
  // CHECK: call {{.*}} @llvm.hivm.ST.DEV
  func.func @i64_bypass(%src: memref<?xi64, strided<[?], offset: ?>, #hivm.address_space<gm>>, %dst: memref<?xi64, strided<[?], offset: ?>, #hivm.address_space<gm>>, %i: index) {
    %v = memref.load %src[%i] {disableDCache = 0 : i32} : memref<?xi64, strided<[?], offset: ?>, #hivm.address_space<gm>>
    memref.store %v, %dst[%i] {disableDCache = 0 : i32} : memref<?xi64, strided<[?], offset: ?>, #hivm.address_space<gm>>
    return
  }
  // CHECK-LABEL: define {{.*}} @f16_default
  // CHECK-NOT: @llvm.hivm.LD.DEV
  // CHECK: load
  // CHECK-NOT: @llvm.hivm.ST.DEV
  // CHECK: store
  func.func @f16_default(%src: memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, %dst: memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, %i: index) {
    %v = memref.load %src[%i] : memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<gm>>
    memref.store %v, %dst[%i] : memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<gm>>
    return
  }
  // CHECK-LABEL: define {{.*}} @f16_bypass
  // CHECK: call {{.*}} @llvm.hivm.LD.DEV
  // CHECK: call {{.*}} @llvm.hivm.ST.DEV
  func.func @f16_bypass(%src: memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, %dst: memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<gm>>, %i: index) {
    %v = memref.load %src[%i] {disableDCache = 0 : i32} : memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<gm>>
    memref.store %v, %dst[%i] {disableDCache = 0 : i32} : memref<?xf16, strided<[?], offset: ?>, #hivm.address_space<gm>>
    return
  }
  // CHECK-LABEL: define {{.*}} @f32_default
  // CHECK-NOT: @llvm.hivm.LD.DEV
  // CHECK: load
  // CHECK-NOT: @llvm.hivm.ST.DEV
  // CHECK: store
  func.func @f32_default(%src: memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>, %dst: memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>, %i: index) {
    %v = memref.load %src[%i] : memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    memref.store %v, %dst[%i] : memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    return
  }
  // CHECK-LABEL: define {{.*}} @f32_bypass
  // CHECK: call {{.*}} @llvm.hivm.LD.DEV
  // CHECK: call {{.*}} @llvm.hivm.ST.DEV
  func.func @f32_bypass(%src: memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>, %dst: memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>, %i: index) {
    %v = memref.load %src[%i] {disableDCache = 0 : i32} : memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    memref.store %v, %dst[%i] {disableDCache = 0 : i32} : memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    return
  }
}
