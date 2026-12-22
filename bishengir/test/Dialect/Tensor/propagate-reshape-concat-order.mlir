// RUN: bishengir-opt %s -propagate-reshape="for-regbased=true" -split-input-file | FileCheck %s
// RUN: bishengir-opt %s -propagate-reshape="for-regbased=false" -split-input-file | FileCheck %s

// Divisibility alone would select axis 1 and interleave the operand elements.
// CHECK-LABEL: func.func @expand_nonunit_prefix(
// CHECK: %[[C:.*]] = tensor.concat dim(0) %arg0, %arg1
// CHECK-NEXT: %[[E:.*]] = tensor.expand_shape %[[C]] {{.*}} into tensor<2x3xf32>
// CHECK-NEXT: %[[R:.*]] = math.absf %[[E]]
// CHECK-NEXT: return %[[R]]
func.func @expand_nonunit_prefix(%a: tensor<2xf32>, %b: tensor<4xf32>) -> tensor<2x3xf32> {
  %c = tensor.concat dim(0) %a, %b : (tensor<2xf32>, tensor<4xf32>) -> tensor<6xf32>
  %e = tensor.expand_shape %c [[0, 1]] output_shape [2, 3] : tensor<6xf32> into tensor<2x3xf32>
  %r = math.absf %e : tensor<2x3xf32>
  return %r : tensor<2x3xf32>
}

// -----

// Eleven unit dimensions used to hide the same error behind the RegBased
// propagation threshold. The entry-rank bound alone permits this rewrite.
// CHECK-LABEL: func.func @expand_nonunit_prefix_above_old_limit(
// CHECK: %[[C:.*]] = tensor.concat dim(0) %arg0, %arg1
// CHECK-NEXT: %[[E:.*]] = tensor.expand_shape %[[C]] {{.*}} into tensor<2x3x1x1x1x1x1x1x1x1x1x1x1xf32>
// CHECK-NEXT: %[[R:.*]] = math.absf %[[E]]
// CHECK-NEXT: return %[[R]]
func.func @expand_nonunit_prefix_above_old_limit(%a: tensor<2xf32>, %b: tensor<4xf32>) -> tensor<2x3x1x1x1x1x1x1x1x1x1x1x1xf32> {
  %c = tensor.concat dim(0) %a, %b : (tensor<2xf32>, tensor<4xf32>) -> tensor<6xf32>
  %e = tensor.expand_shape %c [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]] output_shape [2, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1] : tensor<6xf32> into tensor<2x3x1x1x1x1x1x1x1x1x1x1x1xf32>
  %r = math.absf %e : tensor<2x3x1x1x1x1x1x1x1x1x1x1x1xf32>
  return %r : tensor<2x3x1x1x1x1x1x1x1x1x1x1x1xf32>
}

// -----

// CHECK-LABEL: func.func @expand_outer_axis(
// CHECK-DAG: %[[A:.*]] = tensor.expand_shape %arg0 {{.*}} into tensor<1x2xf32>
// CHECK-DAG: %[[B:.*]] = tensor.expand_shape %arg1 {{.*}} into tensor<2x2xf32>
// CHECK: %[[C:.*]] = tensor.concat dim(0) %[[A]], %[[B]]
// CHECK-NEXT: %[[R:.*]] = math.absf %[[C]]
// CHECK-NEXT: return %[[R]]
func.func @expand_outer_axis(%a: tensor<2xf32>, %b: tensor<4xf32>) -> tensor<3x2xf32> {
  %c = tensor.concat dim(0) %a, %b : (tensor<2xf32>, tensor<4xf32>) -> tensor<6xf32>
  %e = tensor.expand_shape %c [[0, 1]] output_shape [3, 2] : tensor<6xf32> into tensor<3x2xf32>
  %r = math.absf %e : tensor<3x2xf32>
  return %r : tensor<3x2xf32>
}

// -----

// Only the prefix inside the concat group must be unit: the batch axis is 2.
// CHECK-LABEL: func.func @expand_unit_prefix_with_batch(
// CHECK-DAG: %[[A:.*]] = tensor.expand_shape %arg0 {{.*}} into tensor<2x1x1x2xf32>
// CHECK-DAG: %[[B:.*]] = tensor.expand_shape %arg1 {{.*}} into tensor<2x1x2x2xf32>
// CHECK: %[[C:.*]] = tensor.concat dim(2) %[[A]], %[[B]]
// CHECK-NEXT: %[[R:.*]] = math.absf %[[C]]
// CHECK-NEXT: return %[[R]]
func.func @expand_unit_prefix_with_batch(%a: tensor<2x2xf32>, %b: tensor<2x4xf32>) -> tensor<2x1x3x2xf32> {
  %c = tensor.concat dim(1) %a, %b : (tensor<2x2xf32>, tensor<2x4xf32>) -> tensor<2x6xf32>
  %e = tensor.expand_shape %c [[0], [1, 2, 3]] output_shape [2, 1, 3, 2] : tensor<2x6xf32> into tensor<2x1x3x2xf32>
  %r = math.absf %e : tensor<2x1x3x2xf32>
  return %r : tensor<2x1x3x2xf32>
}

// -----

// Collapse-down must reject the same invalid inner-axis selection.
// CHECK-LABEL: func.func @collapse_nonunit_prefix(
// CHECK: %[[P:.*]] = call @produce(%arg0)
// CHECK-NEXT: %[[A:.*]] = tensor.collapse_shape %[[P]] {{.*}} into tensor<6xf32>
// CHECK-NEXT: %[[C:.*]] = tensor.concat dim(0) %[[A]], %arg1
// CHECK-NEXT: return %[[C]]
func.func @collapse_nonunit_prefix(%a: tensor<2x3xf32>, %b: tensor<4xf32>) -> tensor<10xf32> {
  %p = func.call @produce(%a) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %a_flat = tensor.collapse_shape %p [[0, 1]] : tensor<2x3xf32> into tensor<6xf32>
  %c = tensor.concat dim(0) %a_flat, %b : (tensor<6xf32>, tensor<4xf32>) -> tensor<10xf32>
  return %c : tensor<10xf32>
}
func.func private @produce(tensor<2x3xf32>) -> tensor<2x3xf32>

// -----

// CHECK-LABEL: func.func @collapse_unit_prefix(
// CHECK-DAG: %[[P:.*]] = call @produce(%arg0)
// CHECK-DAG: %[[B:.*]] = tensor.expand_shape %arg1 {{.*}} into tensor<1x1x2xf32>
// CHECK: %[[C:.*]] = tensor.concat dim(1) %[[P]], %[[B]]
// CHECK-NEXT: %[[R:.*]] = tensor.collapse_shape %[[C]] {{.*}} into tensor<6xf32>
// CHECK-NEXT: return %[[R]]
func.func @collapse_unit_prefix(%a: tensor<1x2x2xf32>, %b: tensor<2xf32>) -> tensor<6xf32> {
  %p = func.call @produce(%a) : (tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
  %a_flat = tensor.collapse_shape %p [[0, 1, 2]] : tensor<1x2x2xf32> into tensor<4xf32>
  %c = tensor.concat dim(0) %a_flat, %b : (tensor<4xf32>, tensor<2xf32>) -> tensor<6xf32>
  return %c : tensor<6xf32>
}
func.func private @produce(tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
