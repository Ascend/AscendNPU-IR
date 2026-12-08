// RUN: bishengir-opt %s -convert-hivm-to-llvm | FileCheck %s

module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  // CHECK-LABEL: llvm.func @stores(
  func.func @stores(%p8: memref<?xi8, #hivm.address_space<gm>>,
                    %p16: memref<?xbf16, #hivm.address_space<gm>>,
                    %p32: memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>,
                    %p64: memref<?xi64, #hivm.address_space<gm>>,
                    %ub: memref<?xi32, #hivm.address_space<ub>>,
                    %i: index, %a: i8, %b: bf16, %c: f32, %d: i64, %e: i32) {
    // CHECK: llvm.zext {{.*}} : i8 to i64
    // CHECK: llvm.call @llvm.hivm.ST.DEV.u8
    memref.store %a, %p8[%i] {disableDCache} : memref<?xi8, #hivm.address_space<gm>>
    // CHECK: llvm.bitcast {{.*}} : bf16 to i16
    // CHECK: llvm.zext {{.*}} : i16 to i64
    // CHECK: llvm.call @llvm.hivm.ST.DEV.u16
    memref.store %b, %p16[%i] {disableDCache} : memref<?xbf16, #hivm.address_space<gm>>
    // CHECK: %[[BASE:.*]] = llvm.getelementptr {{.*}} -> !llvm.ptr<1>, f32
    // CHECK: %[[INDEX:.*]] = llvm.mul
    // CHECK: %[[ADDR:.*]] = llvm.getelementptr %[[BASE]][%[[INDEX]]]
    // CHECK: llvm.bitcast {{.*}} : f32 to i32
    // CHECK: llvm.call @llvm.hivm.ST.DEV.u32({{[^,]+}}, %[[ADDR]],
    memref.store %c, %p32[%i] {disableDCache} : memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    // CHECK: llvm.call @llvm.hivm.ST.DEV.u64
    memref.store %d, %p64[%i] {disableDCache} : memref<?xi64, #hivm.address_space<gm>>
    // CHECK: llvm.store {{.*}} : f32, !llvm.ptr<1>
    memref.store %c, %p32[%i] : memref<?xf32, strided<[?], offset: ?>, #hivm.address_space<gm>>
    // CHECK: llvm.store {{.*}} : i32, !llvm.ptr<6>
    memref.store %e, %ub[%i] : memref<?xi32, #hivm.address_space<ub>>
    return
  }
}
