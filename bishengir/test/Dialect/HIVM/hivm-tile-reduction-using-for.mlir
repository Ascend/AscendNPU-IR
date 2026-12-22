// RUN: bishengir-opt %s --split-input-file --transform-interpreter --cse --canonicalize-ext --cse --verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @vreduce_sum_static(
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<8x4xf32>
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[ZERO]] : f32) outs(%[[EMPTY]] : tensor<8x4xf32>)
// CHECK: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ACC:.*]] = %[[FILL]]) -> (tensor<8x4xf32>)
// CHECK:   tensor.extract_slice
// CHECK:   hivm.hir.vadd
// CHECK:   scf.yield
// CHECK: hivm.hir.vreduce <sum> ins(%[[LOOP]] : tensor<8x4xf32>)
module {
  func.func @vreduce_sum_static(%arg0: tensor<8x16xf32>, %arg1: tensor<8x1xf32>) -> tensor<8x1xf32> {
    %0 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<8x16xf32>) outs(%arg1 : tensor<8x1xf32>) reduce_dims = [1] -> tensor<8x1xf32>
    return %0 : tensor<8x1xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vreduce"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %fill, %split, %combine, %loop = transform.structured.tile_reduction_using_for %0 by tile_sizes = [0, 4] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

// CHECK-LABEL: func.func @vreduce_sum_dynamic(
// CHECK: linalg.fill
// CHECK: scf.for
// CHECK: hivm.hir.vadd
// CHECK: hivm.hir.vreduce <sum>
module {
  func.func @vreduce_sum_dynamic(%arg0: tensor<?x?xf32>, %arg1: tensor<?x1xf32>) -> tensor<?x1xf32> {
    %0 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<?x?xf32>) outs(%arg1 : tensor<?x1xf32>) reduce_dims = [1] -> tensor<?x1xf32>
    return %0 : tensor<?x1xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vreduce"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %fill, %split, %combine, %loop = transform.structured.tile_reduction_using_for %0 by tile_sizes = [0, 5] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

// CHECK-LABEL: func.func @vreduce_sum_dynamic_tile(
// CHECK-SAME: %[[SRC:.*]]: tensor<?x?xf32>, %[[DST:.*]]: tensor<?x1xf32>, %[[TILE:.*]]: index
// CHECK: %[[EMPTY:.*]] = tensor.empty(%{{.*}}, %[[TILE]]) : tensor<?x?xf32>
// CHECK: %[[FILL:.*]] = linalg.fill {{.*}} outs(%[[EMPTY]] : tensor<?x?xf32>)
// CHECK: scf.for {{.*}} step %[[TILE]] iter_args({{.*}} = %[[FILL]])
// CHECK: hivm.hir.vadd
// CHECK: hivm.hir.vreduce <sum>
module {
  func.func @vreduce_sum_dynamic_tile(%arg0: tensor<?x?xf32>, %arg1: tensor<?x1xf32>, %tile: index) -> tensor<?x1xf32> {
    %0 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<?x?xf32>) outs(%arg1 : tensor<?x1xf32>) reduce_dims = [1] -> tensor<?x1xf32>
    return %0 : tensor<?x1xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["func.func"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %tile = transform.func.get_func_argument %0[2] : (!transform.any_op) -> !transform.any_value
      %1 = transform.structured.match ops{["hivm.hir.vreduce"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %fill, %split, %combine, %loop = transform.structured.tile_reduction_using_for %1 by tile_sizes = [0, %tile] : (!transform.any_op, !transform.any_value) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

// CHECK-LABEL: func.func @vreduce_max_static(
// CHECK: linalg.fill
// CHECK: scf.for
// CHECK: hivm.hir.vmax
// CHECK: hivm.hir.vreduce <max>
module {
  func.func @vreduce_max_static(%arg0: tensor<8x16xf32>, %arg1: tensor<8x1xf32>) -> tensor<8x1xf32> {
    %0 = hivm.hir.vreduce <max> ins(%arg0 : tensor<8x16xf32>) outs(%arg1 : tensor<8x1xf32>) reduce_dims = [1] -> tensor<8x1xf32>
    return %0 : tensor<8x1xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vreduce"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      %fill, %split, %combine, %loop = transform.structured.tile_reduction_using_for %0 by tile_sizes = [0, 4] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

module {
  func.func @vreduce_non_last_axis(%arg0: tensor<8x16xf32>, %arg1: tensor<1x16xf32>) -> tensor<1x16xf32> {
    // expected-error @below {{partial reduction requires the reduction dimension to be last}}
    // expected-note @below {{when applied to this op}}
    %0 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<8x16xf32>) outs(%arg1 : tensor<1x16xf32>) reduce_dims = [0] -> tensor<1x16xf32>
    return %0 : tensor<1x16xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vreduce"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      // expected-error @below {{transform.structured.tile_reduction_using_for failed to apply}}
      %fill, %split, %combine, %loop = transform.structured.tile_reduction_using_for %0 by tile_sizes = [4, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

module {
  func.func @vreduce_no_parallel(%arg0: tensor<16xf32>, %arg1: tensor<1xf32>) -> tensor<1xf32> {
    // expected-error @below {{partial reduction requires at least one parallel dimension}}
    // expected-note @below {{when applied to this op}}
    %0 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<16xf32>) outs(%arg1 : tensor<1xf32>) reduce_dims = [0] -> tensor<1xf32>
    return %0 : tensor<1xf32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vreduce"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      // expected-error @below {{transform.structured.tile_reduction_using_for failed to apply}}
      %fill, %split, %combine, %loop = transform.structured.tile_reduction_using_for %0 by tile_sizes = [4] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}

// -----

module {
  func.func @vreduce_two_dests(%arg0: tensor<8x16xf32>, %arg1: tensor<8x1xf32>, %arg2: tensor<8x1xi32>) -> (tensor<8x1xf32>, tensor<8x1xi32>) {
    // expected-error @below {{partial reduction only supports a single destination}}
    // expected-note @below {{when applied to this op}}
    %0:2 = hivm.hir.vreduce <max_with_index_left> ins(%arg0 : tensor<8x16xf32>) outs(%arg1, %arg2 : tensor<8x1xf32>, tensor<8x1xi32>) reduce_dims = [1] -> tensor<8x1xf32>, tensor<8x1xi32>
    return %0#0, %0#1 : tensor<8x1xf32>, tensor<8x1xi32>
  }
  module attributes {transform.with_named_sequence} {
    transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
      %0 = transform.structured.match ops{["hivm.hir.vreduce"]} in %arg0 : (!transform.any_op) -> !transform.any_op
      // expected-error @below {{transform.structured.tile_reduction_using_for failed to apply}}
      %fill, %split, %combine, %loop = transform.structured.tile_reduction_using_for %0 by tile_sizes = [0, 4] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
      transform.yield
    }
  }
}
