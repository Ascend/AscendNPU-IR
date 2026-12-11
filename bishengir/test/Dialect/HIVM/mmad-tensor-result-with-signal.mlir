// RUN: bishengir-opt %s -hivm-insert-fixpipe | FileCheck %s --check-prefix=FIXPIPE
// RUN: bishengir-opt %s -hivm-insert-convert-layout | FileCheck %s --check-prefix=LAYOUT
// RUN: bishengir-opt %s -hivm-normalize-matmul | FileCheck %s --check-prefix=NORMALIZE

// A memref ping-pong signal does not make the matmul resultless. Keep applying
// tensor rewrites when the matrices and result are tensors.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // FIXPIPE-LABEL: func.func @mmad_tensor_with_signal(
  // FIXPIPE-SAME: %[[SIGNAL:[^:]+]]: memref<i32>,
  // FIXPIPE: %[[MMAD:.*]] = hivm.hir.mmadL1
  // FIXPIPE-SAME: ping_pong_signal(%[[SIGNAL]] : memref<i32>) -> tensor<16x16xf32>
  // FIXPIPE: %[[FIX:.*]] = hivm.hir.fixpipe
  // FIXPIPE-SAME: ins(%[[MMAD]] : tensor<16x16xf32>)
  // FIXPIPE: hivm.hir.store ins(%[[FIX]] : tensor<16x16xf32>)

  // LAYOUT-LABEL: func.func @mmad_tensor_with_signal(
  // LAYOUT-SAME: %[[SIGNAL:[^:]+]]: memref<i32>,
  // LAYOUT: hivm.hir.convert_layout
  // LAYOUT: %[[MMAD:.*]] = hivm.hir.mmadL1
  // LAYOUT-SAME: ping_pong_signal(%[[SIGNAL]] : memref<i32>) -> tensor<1x1x16x16xf32>
  // LAYOUT: %[[ND:.*]] = hivm.hir.convert_layout %[[MMAD]] output_shape [16, 16]
  // LAYOUT: hivm.hir.store ins(%[[ND]] : tensor<16x16xf32>)
  func.func @mmad_tensor_with_signal(
      %a: tensor<16x16xf16>, %b: tensor<16x16xf16>,
      %signal: memref<i32>, %dst: memref<16x16xf32>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %c = tensor.empty() : tensor<16x16xf32>
    %mmad = hivm.hir.mmadL1
      ins(%a, %b, %true, %c16, %c16, %c16 :
          tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
      outs(%c : tensor<16x16xf32>)
      ping_pong_signal(%signal : memref<i32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%mmad : tensor<16x16xf32>)
      outs(%dst : memref<16x16xf32>)
    return
  }

  // Normalization must still decompose a tensor accumulator with a signal.
  // NORMALIZE-LABEL: func.func @mmad_tensor_bias_with_signal(
  // NORMALIZE-SAME: %[[C:[^:]+]]: tensor<16x16xf32>,
  // NORMALIZE-SAME: %[[SIGNAL:[^:]+]]: memref<i32>,
  // NORMALIZE: tensor.empty()
  // NORMALIZE: %[[MMAD:.*]] = hivm.hir.mmadL1
  // NORMALIZE-SAME: ping_pong_signal(%[[SIGNAL]] : memref<i32>) -> tensor<16x16xf32>
  // NORMALIZE: hivm.hir.vadd
  // NORMALIZE: hivm.hir.store
  func.func @mmad_tensor_bias_with_signal(
      %a: tensor<16x16xf16>, %b: tensor<16x16xf16>,
      %c: tensor<16x16xf32>, %signal: memref<i32>,
      %dst: memref<16x16xf32>) {
    %false = arith.constant false
    %c16 = arith.constant 16 : index
    %mmad = hivm.hir.mmadL1
      ins(%a, %b, %false, %c16, %c16, %c16 :
          tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
      outs(%c : tensor<16x16xf32>)
      ping_pong_signal(%signal : memref<i32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%mmad : tensor<16x16xf32>)
      outs(%dst : memref<16x16xf32>)
    return
  }
}
