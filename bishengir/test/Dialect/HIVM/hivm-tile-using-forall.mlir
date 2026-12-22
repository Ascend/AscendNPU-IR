// RUN: bishengir-opt %s --split-input-file --transform-interpreter --cse --canonicalize-ext --cse --verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @vadd_tile_sizes(
// CHECK: scf.forall (%{{.*}}, %{{.*}})
// CHECK: tensor.extract_slice
// CHECK: hivm.hir.vadd
// CHECK: scf.forall.in_parallel
// CHECK: tensor.parallel_insert_slice
module {
  func.func @vadd_tile_sizes(%arg0: tensor<8x16xf32>, %arg1: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %0 = tensor.empty() : tensor<8x16xf32>
    %1 = hivm.hir.vadd ins(%arg0, %arg1 : tensor<8x16xf32>, tensor<8x16xf32>) outs(%0 : tensor<8x16xf32>) -> tensor<8x16xf32>
    return %1 : tensor<8x16xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vadd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %tiled, %loop = transform.structured.tile_using_forall %0 tile_sizes [2, 4] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

// CHECK-LABEL: func.func @vadd_dynamic(
// CHECK: scf.forall
// CHECK: hivm.hir.vadd
// CHECK: tensor.parallel_insert_slice
module {
  func.func @vadd_dynamic(%arg0: tensor<?x?xf32>, %arg1: tensor<?x?xf32>) -> tensor<?x?xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %d0 = tensor.dim %arg0, %c0 : tensor<?x?xf32>
    %d1 = tensor.dim %arg0, %c1 : tensor<?x?xf32>
    %0 = tensor.empty(%d0, %d1) : tensor<?x?xf32>
    %1 = hivm.hir.vadd ins(%arg0, %arg1 : tensor<?x?xf32>, tensor<?x?xf32>) outs(%0 : tensor<?x?xf32>) -> tensor<?x?xf32>
    return %1 : tensor<?x?xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vadd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %tiled, %loop = transform.structured.tile_using_forall %0 tile_sizes [2, 4] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

// CHECK-LABEL: func.func @vadd_num_threads(
// CHECK: scf.forall ({{.*}}) in (2, 4)
// CHECK: hivm.hir.vadd
// CHECK: tensor.parallel_insert_slice
module {
  func.func @vadd_num_threads(%arg0: tensor<8x16xf32>, %arg1: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %0 = tensor.empty() : tensor<8x16xf32>
    %1 = hivm.hir.vadd ins(%arg0, %arg1 : tensor<8x16xf32>, tensor<8x16xf32>) outs(%0 : tensor<8x16xf32>) -> tensor<8x16xf32>
    return %1 : tensor<8x16xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vadd"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %tiled, %loop = transform.structured.tile_using_forall %0 num_threads [2, 4] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

// CHECK-LABEL: func.func @vreduce_parallel_only(
// CHECK: scf.forall (%{{.*}})
// CHECK: hivm.hir.vreduce <sum>
// CHECK: tensor.parallel_insert_slice
module {
  func.func @vreduce_parallel_only(%arg0: tensor<8x16xf32>) -> tensor<8x1xf32> {
    %0 = tensor.empty() : tensor<8x1xf32>
    %1 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<8x16xf32>) outs(%0 : tensor<8x1xf32>) reduce_dims = [1] -> tensor<8x1xf32>
    return %1 : tensor<8x1xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vreduce"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %tiled, %loop = transform.structured.tile_using_forall %0 tile_sizes [2, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

module {
  func.func @vtranspose_unsupported(%arg0: tensor<8x16xf32>) -> tensor<16x8xf32> {
    %0 = tensor.empty() : tensor<16x8xf32>
    // expected-error @below {{unhandled iterator types for tiling}}
    // expected-error @below {{Failed to tile op}}
    // expected-note @below {{when applied to this op}}
    %1 = hivm.hir.vtranspose ins(%arg0 : tensor<8x16xf32>) outs(%0 : tensor<16x8xf32>) permutation = [1, 0] -> tensor<16x8xf32>
    return %1 : tensor<16x8xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vtranspose"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      // expected-error @below {{transform.structured.tile_using_forall failed to apply}}
      %tiled, %loop = transform.structured.tile_using_forall %0 tile_sizes [4, 4] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}
