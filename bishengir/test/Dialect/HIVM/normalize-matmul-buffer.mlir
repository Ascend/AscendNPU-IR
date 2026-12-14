// RUN: bishengir-opt %s -hivm-normalize-matmul | FileCheck %s --implicit-check-not=tensor.empty --implicit-check-not=hivm.hir.vadd

// Buffer matmuls still need real M/K/N, but have no tensor result to normalize
// or decompose. Memref function arguments need no local allocation.

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @mmad_buffer(
  // CHECK-DAG: %[[D128:.*]] = arith.constant 128 : index
  // CHECK-DAG: %[[D32:.*]] = arith.constant 32 : index
  // CHECK-DAG: %[[D64:.*]] = arith.constant 64 : index
  // CHECK-DAG: %[[FALSE:.*]] = arith.constant false
  // CHECK: hivm.hir.mmadL1 {already_set_real_mkn, b_transpose} ins({{.*}}, %[[FALSE]], %[[D128]], %[[D32]], %[[D64]] :
  // CHECK-SAME: outs({{.*}} : memref<
  // CHECK-NEXT: return
  func.func @mmad_buffer(
      %a: memref<128x32xf16, #hivm.address_space<cbuf>>,
      %b: memref<64x32xf16, #hivm.address_space<cbuf>>,
      %c: memref<128x64xf32, #hivm.address_space<cc>>) {
    %false = arith.constant false
    %m = arith.constant 128 : index
    %k = arith.constant 32 : index
    %n = arith.constant 64 : index
    hivm.hir.mmadL1 {b_transpose}
      ins(%a, %b, %false, %m, %k, %n :
          memref<128x32xf16, #hivm.address_space<cbuf>>,
          memref<64x32xf16, #hivm.address_space<cbuf>>,
          i1, index, index, index)
      outs(%c : memref<128x64xf32, #hivm.address_space<cc>>)
    return
  }

  // CHECK-LABEL: func.func @batch_mmad_buffer(
  // CHECK-DAG: %[[D16:.*]] = arith.constant 16 : index
  // CHECK-DAG: %[[D32:.*]] = arith.constant 32 : index
  // CHECK-DAG: %[[FALSE:.*]] = arith.constant false
  // CHECK: hivm.hir.batchMmadL1 {already_set_real_mkn} ins({{.*}}, %[[FALSE]], %[[D16]], %[[D32]], %[[D16]] :
  // CHECK-SAME: outs({{.*}} : memref<
  // CHECK-NEXT: return
  func.func @batch_mmad_buffer(
      %a: memref<2x16x32xf16, #hivm.address_space<cbuf>>,
      %b: memref<2x32x16xf16, #hivm.address_space<cbuf>>,
      %c: memref<2x16x16xf32, #hivm.address_space<cc>>) {
    %false = arith.constant false
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    hivm.hir.batchMmadL1
      ins(%a, %b, %false, %c16, %c32, %c16 :
          memref<2x16x32xf16, #hivm.address_space<cbuf>>,
          memref<2x32x16xf16, #hivm.address_space<cbuf>>,
          i1, index, index, index)
      outs(%c : memref<2x16x16xf32, #hivm.address_space<cc>>)
    return
  }

  // CHECK-LABEL: func.func @mmadmx_buffer(
  // CHECK-DAG: %[[D16:.*]] = arith.constant 16 : index
  // CHECK-DAG: %[[D64:.*]] = arith.constant 64 : index
  // CHECK-DAG: %[[FALSE:.*]] = arith.constant false
  // CHECK: hivm.hir.mmadmxL1 {already_set_real_mkn} ins({{.*}}, %[[FALSE]], %[[D16]], %[[D64]], %[[D16]] :
  // CHECK-SAME: outs({{.*}} : memref<
  // CHECK-NEXT: return
  func.func @mmadmx_buffer(
      %a: memref<16x64xf8E5M2, #hivm.address_space<cbuf>>,
      %b: memref<64x16xf8E5M2, #hivm.address_space<cbuf>>,
      %sa: memref<16x2xui8, #hivm.address_space<cbuf>>,
      %sb: memref<16x2xui8, #hivm.address_space<cbuf>>,
      %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %false = arith.constant false
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    hivm.hir.mmadmxL1
      ins(%a, %b, %sa, %sb, %false, %c16, %c64, %c16 :
          memref<16x64xf8E5M2, #hivm.address_space<cbuf>>,
          memref<64x16xf8E5M2, #hivm.address_space<cbuf>>,
          memref<16x2xui8, #hivm.address_space<cbuf>>,
          memref<16x2xui8, #hivm.address_space<cbuf>>,
          i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    return
  }

  // The accumulator is a loop-carried memref, not a yielded matmul result.
  // CHECK-LABEL: func.func @loop_carried_buffer(
  // CHECK: scf.for {{.*}} iter_args(%[[ACC:.*]] = {{.*}}) -> (memref<16x16xf32
  // CHECK: %[[INIT:.*]] = arith.cmpi eq,
  // CHECK: hivm.hir.mmadL1 {already_set_real_mkn} ins({{.*}}, %[[INIT]],
  // CHECK-SAME: outs(%[[ACC]] : memref<16x16xf32, #hivm.address_space<cc>>)
  // CHECK-NEXT: scf.yield %[[ACC]] : memref<16x16xf32, #hivm.address_space<cc>>
  func.func @loop_carried_buffer(
      %a: memref<16x16xf16, #hivm.address_space<cbuf>>,
      %b: memref<16x16xf16, #hivm.address_space<cbuf>>,
      %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c16 = arith.constant 16 : index
    %loop = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %c)
        -> (memref<16x16xf32, #hivm.address_space<cc>>) {
      %init = arith.cmpi eq, %i, %c0 : index
      hivm.hir.mmadL1
        ins(%a, %b, %init, %c16, %c16, %c16 :
            memref<16x16xf16, #hivm.address_space<cbuf>>,
            memref<16x16xf16, #hivm.address_space<cbuf>>,
            i1, index, index, index)
        outs(%acc : memref<16x16xf32, #hivm.address_space<cc>>)
      scf.yield %acc : memref<16x16xf32, #hivm.address_space<cc>>
    }
    return
  }

  // Dynamic memref dimensions must be queried with memref.dim, and a runtime
  // init condition must not cause tensor bias decomposition.
  // CHECK-LABEL: func.func @dynamic_buffer(
  // CHECK-SAME: %[[A:.*]]: memref<?x32xf16,
  // CHECK-SAME: %[[B:.*]]: memref<32x?xf16,
  // CHECK-SAME: %[[C:.*]]: memref<?x?xf32,
  // CHECK-SAME: %[[INIT:.*]]: i1)
  // CHECK-DAG: %[[K:.*]] = arith.constant 32 : index
  // CHECK: %[[M:.*]] = memref.dim %[[A]],
  // CHECK: %[[N:.*]] = memref.dim %[[B]],
  // CHECK: hivm.hir.mmadL1 {already_set_real_mkn} ins(%[[A]], %[[B]], %[[INIT]], %[[M]], %[[K]], %[[N]] :
  // CHECK-SAME: outs(%[[C]] : memref<?x?xf32, #hivm.address_space<cc>>)
  // CHECK-NEXT: return
  func.func @dynamic_buffer(
      %a: memref<?x32xf16, #hivm.address_space<cbuf>>,
      %b: memref<32x?xf16, #hivm.address_space<cbuf>>,
      %c: memref<?x?xf32, #hivm.address_space<cc>>, %init: i1) {
    %c0 = arith.constant 0 : index
    hivm.hir.mmadL1
      ins(%a, %b, %init, %c0, %c0, %c0 :
          memref<?x32xf16, #hivm.address_space<cbuf>>,
          memref<32x?xf16, #hivm.address_space<cbuf>>,
          i1, index, index, index)
      outs(%c : memref<?x?xf32, #hivm.address_space<cc>>)
    return
  }
}
