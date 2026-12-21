// RUN: bishengir-opt %s --split-input-file --transform-interpreter --cse --canonicalize-ext --cse --verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @vadd_partial_tiles(
// CHECK: scf.for
// CHECK: scf.for
// CHECK: affine.min
// CHECK: tensor.extract_slice
// CHECK: hivm.hir.vadd
module {
  func.func @vadd_partial_tiles(%arg0: tensor<5x7xf32>, %arg1: tensor<5x7xf32>) -> tensor<5x7xf32> {
    %0 = tensor.empty() : tensor<5x7xf32>
    %1 = hivm.hir.vadd ins(%arg0, %arg1 : tensor<5x7xf32>, tensor<5x7xf32>) outs(%0 : tensor<5x7xf32>) -> tensor<5x7xf32>
    return %1 : tensor<5x7xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vadd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %tiled, %loops:2 = transform.structured.tile_using_for %0 tile_sizes [2, 4] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

// CHECK-LABEL: func.func @vadd_zero_tile_size(
// CHECK: scf.for
// CHECK-NOT: scf.for
// CHECK: hivm.hir.vadd
module {
  func.func @vadd_zero_tile_size(%arg0: tensor<4x8xf32>, %arg1: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = tensor.empty() : tensor<4x8xf32>
    %1 = hivm.hir.vadd ins(%arg0, %arg1 : tensor<4x8xf32>, tensor<4x8xf32>) outs(%0 : tensor<4x8xf32>) -> tensor<4x8xf32>
    return %1 : tensor<4x8xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vadd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %tiled, %loop = transform.structured.tile_using_for %0 tile_sizes [2, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

// CHECK-LABEL: func.func @vreduce_parallel_only(
// CHECK: scf.for
// CHECK-NOT: scf.for
// CHECK: tensor.extract_slice
// CHECK: hivm.hir.vreduce <sum>
module {
  func.func @vreduce_parallel_only(%arg0: tensor<8x16xf32>) -> tensor<8x1xf32> {
    %0 = tensor.empty() : tensor<8x1xf32>
    %1 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<8x16xf32>) outs(%0 : tensor<8x1xf32>) reduce_dims = [1] -> tensor<8x1xf32>
    return %1 : tensor<8x1xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vreduce"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %tiled, %loop = transform.structured.tile_using_for %0 tile_sizes [2, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

// CHECK-LABEL: func.func @vreduce_sequential_reduction_dim(
// CHECK: scf.for
// CHECK-NOT: scf.for
// CHECK: tensor.extract_slice
// CHECK: hivm.hir.vreduce <sum>
module {
  func.func @vreduce_sequential_reduction_dim(%arg0: tensor<8x16xf32>) -> tensor<8x1xf32> {
    %0 = tensor.empty() : tensor<8x1xf32>
    %1 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<8x16xf32>) outs(%0 : tensor<8x1xf32>) reduce_dims = [1] -> tensor<8x1xf32>
    return %1 : tensor<8x1xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vreduce"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %tiled, %loop = transform.structured.tile_using_for %0 tile_sizes [0, 4] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

module {
  func.func @vtranspose_unsupported(%arg0: tensor<8x16xf32>) -> tensor<16x8xf32> {
    %0 = tensor.empty() : tensor<16x8xf32>
    // expected-note @below {{target op}}
    %1 = hivm.hir.vtranspose ins(%arg0 : tensor<8x16xf32>) outs(%0 : tensor<16x8xf32>) permutation = [1, 0] -> tensor<16x8xf32>
    return %1 : tensor<16x8xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vtranspose"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      // expected-error @below {{too many tiles provided, expected at most 0 found 2}}
      %tiled, %loops:2 = transform.structured.tile_using_for %0 tile_sizes [4, 4] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}
