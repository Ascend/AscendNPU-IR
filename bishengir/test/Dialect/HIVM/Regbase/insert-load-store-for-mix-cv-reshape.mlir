// RUN: bishengir-opt %s -hivm-insert-load-store-for-mix-cv | FileCheck %s

// Transfer the 2-D accumulator out of L0C before changing its rank.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @collapse_shape_after_mmad(
  // CHECK: %[[ACC:.*]] = hivm.hir.mmadL1
  // CHECK: %[[TRANSFER:.*]] = hivm.hir.fixpipe {{.*}} ins(%[[ACC]] : tensor<32x32xf32>)
  // CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[TRANSFER]]
  // CHECK: hivm.hir.vcast {{.*}}ins(%[[FLAT]] :
  func.func @collapse_shape_after_mmad(%lhs: tensor<32x32xf32>, %rhs: tensor<32x32xf32>, %output: memref<1024xi32>)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %true = arith.constant true
    %c32 = arith.constant 32 : index
    %init = tensor.empty() : tensor<32x32xf32>
    %acc = hivm.hir.mmadL1 {already_set_real_mkn, normalized_in_L0C}
        ins(%lhs, %rhs, %true, %c32, %c32, %c32 : tensor<32x32xf32>, tensor<32x32xf32>, i1, index, index, index)
        outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
    %flat = tensor.collapse_shape %acc [[0, 1]] : tensor<32x32xf32> into tensor<1024xf32>
    %empty = tensor.empty() : tensor<1024xi32>
    %cast = hivm.hir.vcast ins(%flat : tensor<1024xf32>) outs(%empty : tensor<1024xi32>) round_mode = <trunc> -> tensor<1024xi32>
    hivm.hir.store ins(%cast : tensor<1024xi32>) outs(%output : memref<1024xi32>)
    return
  }

  // CHECK-LABEL: func.func @reshape_after_mmad(
  // CHECK: %[[ACC:.*]] = hivm.hir.mmadL1
  // CHECK: %[[TRANSFER:.*]] = hivm.hir.fixpipe {{.*}} ins(%[[ACC]] : tensor<32x32xf32>)
  // CHECK: %[[FLAT:.*]] = tensor.reshape %[[TRANSFER]]
  // CHECK: hivm.hir.vcast {{.*}}ins(%[[FLAT]] :
  func.func @reshape_after_mmad(%lhs: tensor<32x32xf32>, %rhs: tensor<32x32xf32>, %shape: tensor<1xi64>, %output: memref<1024xi32>)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %true = arith.constant true
    %c32 = arith.constant 32 : index
    %init = tensor.empty() : tensor<32x32xf32>
    %acc = hivm.hir.mmadL1 {already_set_real_mkn, normalized_in_L0C}
        ins(%lhs, %rhs, %true, %c32, %c32, %c32 : tensor<32x32xf32>, tensor<32x32xf32>, i1, index, index, index)
        outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
    %flat = tensor.reshape %acc(%shape) : (tensor<32x32xf32>, tensor<1xi64>) -> tensor<1024xf32>
    %empty = tensor.empty() : tensor<1024xi32>
    %cast = hivm.hir.vcast ins(%flat : tensor<1024xf32>) outs(%empty : tensor<1024xi32>) round_mode = <trunc> -> tensor<1024xi32>
    hivm.hir.store ins(%cast : tensor<1024xi32>) outs(%output : memref<1024xi32>)
    return
  }
}
