// RUN: bishengir-opt %s -transform-interpreter -test-transform-dialect-erase-schedule | FileCheck %s

// The shared slice keeps the batch axis. Both inner consumers dropped it.
// CHECK-LABEL: func.func @merged_rows
// CHECK: %[[OUTER:[^ ]+]] = tensor.extract_slice %{{[^ ]+}}[%{{[^,]+}}, 0] [1, 8] [1, 1] : tensor<2x8xf32> to tensor<1x8xf32>
// CHECK: tensor.extract_slice %[[OUTER]][0, 0] [1, 4] [1, 1] : tensor<1x8xf32> to tensor<4xf32>
// CHECK: tensor.extract_slice %[[OUTER]][0, 4] [1, 4] [1, 1] : tensor<1x8xf32> to tensor<4xf32>
module attributes {transform.with_named_sequence} {
  func.func @merged_rows(%seed: f32) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %empty = tensor.empty() : tensor<2x8xf32>
    %prod = linalg.fill ins(%seed : f32) outs(%empty : tensor<2x8xf32>) -> tensor<2x8xf32>
    %sum = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %seed) -> (f32) {
      %lo = tensor.extract_slice %prod[%i, 0] [1, 4] [1, 1] : tensor<2x8xf32> to tensor<4xf32>
      %hi = tensor.extract_slice %prod[%i, 4] [1, 4] [1, 1] : tensor<2x8xf32> to tensor<4xf32>
      %x = tensor.extract %lo[%c0] : tensor<4xf32>
      %y = tensor.extract %hi[%c0] : tensor<4xf32>
      %pair = arith.addf %x, %y : f32
      %next = arith.addf %acc, %pair : f32
      scf.yield %next : f32
    }
    return %sum : f32
  }

  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %producer = transform.structured.match ops{["linalg.fill"]} in %root : (!transform.any_op) -> !transform.any_op
    %loop = transform.structured.match ops{["scf.for"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.loop.merge_producer_extract_uses %producer into %loop : !transform.any_op into !transform.any_op
    transform.yield
  }
}
