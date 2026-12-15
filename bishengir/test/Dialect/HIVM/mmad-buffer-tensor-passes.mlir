// RUN: bishengir-opt %s -convert-hfusion-to-hivm | FileCheck %s --implicit-check-not=hivm.hir.convert_layout --implicit-check-not=hivm.hir.fixpipe --implicit-check-not=tensor.empty
// RUN: bishengir-opt %s -hivm-insert-fixpipe | FileCheck %s --implicit-check-not=hivm.hir.convert_layout --implicit-check-not=hivm.hir.fixpipe --implicit-check-not=tensor.empty
// RUN: bishengir-opt %s -hivm-insert-convert-layout | FileCheck %s --implicit-check-not=hivm.hir.convert_layout --implicit-check-not=hivm.hir.fixpipe --implicit-check-not=tensor.empty
// RUN: bishengir-opt %s -hivm-tile-batchmm-into-loop | FileCheck %s --implicit-check-not=scf.for --implicit-check-not=tensor.extract_slice
// RUN: bishengir-opt %s -convert-hfusion-to-hivm -hivm-insert-fixpipe -hivm-insert-convert-layout | FileCheck %s --implicit-check-not=hivm.hir.convert_layout --implicit-check-not=hivm.hir.fixpipe --implicit-check-not=tensor.empty

// These tensor rewrites must preserve buffer operations: their destinations
// already specify storage and there is no SSA result to annotate or replace.
// In particular, the rank-2 operands must not be converted to fractal tensors.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // Regression for issue #911 and the subsequent A5 fixpipe/layout crashes.
  // CHECK-LABEL: func.func @mmad_buffer(
  // CHECK-SAME: %[[A:[^:]+]]: memref<128x32xf16, #hivm.address_space<cbuf>>,
  // CHECK-SAME: %[[B:[^:]+]]: memref<64x32xf16, #hivm.address_space<cbuf>>,
  // CHECK-SAME: %[[C:[^:]+]]: memref<128x64xf32, #hivm.address_space<cc>>)
  // CHECK: hivm.hir.mmadL1 {b_transpose} ins(%[[A]], %[[B]],
  // CHECK-SAME: outs(%[[C]] : memref<128x64xf32, #hivm.address_space<cc>>)
  // CHECK-NEXT: return
  func.func @mmad_buffer(
      %a: memref<128x32xf16, #hivm.address_space<cbuf>>,
      %b: memref<64x32xf16, #hivm.address_space<cbuf>>,
      %c: memref<128x64xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %m = arith.constant 128 : index
    %k = arith.constant 32 : index
    %n = arith.constant 64 : index
    hivm.hir.mmadL1 {b_transpose}
      ins(%a, %b, %true, %m, %k, %n :
          memref<128x32xf16, #hivm.address_space<cbuf>>,
          memref<64x32xf16, #hivm.address_space<cbuf>>,
          i1, index, index, index)
      outs(%c : memref<128x64xf32, #hivm.address_space<cc>>)
    return
  }

  // The fixpipe pattern is shared with batched and MX matmuls.
  // CHECK-LABEL: func.func @batch_mmad_buffer(
  // CHECK-SAME: %[[A:[^:]+]]: memref<2x16x32xf16, #hivm.address_space<cbuf>>,
  // CHECK-SAME: %[[B:[^:]+]]: memref<2x32x16xf16, #hivm.address_space<cbuf>>,
  // CHECK-SAME: %[[C:[^:]+]]: memref<2x16x16xf32, #hivm.address_space<cc>>)
  // CHECK: hivm.hir.batchMmadL1 ins(%[[A]], %[[B]],
  // CHECK-SAME: outs(%[[C]] : memref<2x16x16xf32, #hivm.address_space<cc>>)
  // CHECK-NEXT: return
  func.func @batch_mmad_buffer(
      %a: memref<2x16x32xf16, #hivm.address_space<cbuf>>,
      %b: memref<2x32x16xf16, #hivm.address_space<cbuf>>,
      %c: memref<2x16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    hivm.hir.batchMmadL1
      ins(%a, %b, %true, %c16, %c32, %c16 :
          memref<2x16x32xf16, #hivm.address_space<cbuf>>,
          memref<2x32x16xf16, #hivm.address_space<cbuf>>,
          i1, index, index, index)
      outs(%c : memref<2x16x16xf32, #hivm.address_space<cc>>)
    return
  }

  // CHECK-LABEL: func.func @mmadmx_buffer(
  // CHECK-SAME: %[[A:[^:]+]]: memref<16x64xf8E5M2, #hivm.address_space<cbuf>>,
  // CHECK-SAME: %[[B:[^:]+]]: memref<64x16xf8E5M2, #hivm.address_space<cbuf>>,
  // CHECK-SAME: %[[SA:[^:]+]]: memref<16x2xui8, #hivm.address_space<cbuf>>,
  // CHECK-SAME: %[[SB:[^:]+]]: memref<16x2xui8, #hivm.address_space<cbuf>>,
  // CHECK-SAME: %[[C:[^:]+]]: memref<16x16xf32, #hivm.address_space<cc>>)
  // CHECK: hivm.hir.mmadmxL1 ins(%[[A]], %[[B]], %[[SA]], %[[SB]],
  // CHECK-SAME: outs(%[[C]] : memref<16x16xf32, #hivm.address_space<cc>>)
  // CHECK-NEXT: return
  func.func @mmadmx_buffer(
      %a: memref<16x64xf8E5M2, #hivm.address_space<cbuf>>,
      %b: memref<64x16xf8E5M2, #hivm.address_space<cbuf>>,
      %sa: memref<16x2xui8, #hivm.address_space<cbuf>>,
      %sb: memref<16x2xui8, #hivm.address_space<cbuf>>,
      %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    hivm.hir.mmadmxL1
      ins(%a, %b, %sa, %sb, %true, %c16, %c64, %c16 :
          memref<16x64xf8E5M2, #hivm.address_space<cbuf>>,
          memref<64x16xf8E5M2, #hivm.address_space<cbuf>>,
          memref<16x2xui8, #hivm.address_space<cbuf>>,
          memref<16x2xui8, #hivm.address_space<cbuf>>,
          i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    return
  }
}
