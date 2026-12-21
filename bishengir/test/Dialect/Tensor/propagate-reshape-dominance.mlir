// RUN: bishengir-opt %s -propagate-reshape="for-regbased=true" -split-input-file | FileCheck %s
// RUN: bishengir-opt %s -propagate-reshape="for-regbased=false" -split-input-file | FileCheck %s

// The collapse restoring the original transpose type must dominate its earlier
// users, even when the expansion reaches the transpose through a slice.
// CHECK-LABEL: func.func @transpose_earlier_user(
// CHECK: %[[T:.*]] = linalg.transpose
// CHECK: %[[C:.*]] = tensor.collapse_shape %[[T]]
// CHECK: %[[OLD:.*]] = math.absi %[[C]] : tensor<2x4xi32>
// CHECK: %[[S:.*]] = tensor.extract_slice %[[T]]
// CHECK: %[[R:.*]] = math.absi %[[S]] : tensor<2x1x3xi32>
// CHECK: return %[[OLD]], %[[R]]
func.func @transpose_earlier_user(%src: tensor<4x2xi32>, %init: tensor<2x4xi32>) -> (tensor<2x4xi32>, tensor<2x1x3xi32>) {
  %p = linalg.transpose ins(%src : tensor<4x2xi32>) outs(%init : tensor<2x4xi32>) permutation = [1, 0]
  %old = math.absi %p : tensor<2x4xi32>
  %s = tensor.extract_slice %p[0, 0] [2, 3] [1, 1] : tensor<2x4xi32> to tensor<2x3xi32>
  %e = tensor.expand_shape %s [[0, 1], [2]] output_shape [2, 1, 3] : tensor<2x3xi32> into tensor<2x1x3xi32>
  %r = math.absi %e : tensor<2x1x3xi32>
  return %old, %r : tensor<2x4xi32>, tensor<2x1x3xi32>
}

// -----

// A dynamic size derived from the tensor cannot move before to_tensor.
// CHECK-LABEL: func.func @dependent_size(
// CHECK-NOT: memref.expand_shape
// CHECK: %[[T:.*]] = bufferization.to_tensor %arg0
// CHECK: %[[N:.*]] = call @half_extent(%[[T]])
// CHECK: %[[E:.*]] = tensor.expand_shape %[[T]] {{\[\[}}0, 1]] output_shape [%[[N]], 2]
// CHECK: %[[R:.*]] = math.absi %[[E]]
// CHECK: return %[[R]]
func.func @dependent_size(%src: memref<?xi32>) -> tensor<?x2xi32> {
  %t = bufferization.to_tensor %src restrict writable : memref<?xi32>
  %n = func.call @half_extent(%t) : (tensor<?xi32>) -> index
  %e = tensor.expand_shape %t [[0, 1]] output_shape [%n, 2] : tensor<?xi32> into tensor<?x2xi32>
  %r = math.absi %e : tensor<?x2xi32>
  return %r : tensor<?x2xi32>
}
func.func private @half_extent(tensor<?xi32>) -> index

// -----

// An available dynamic size still permits propagation across to_tensor.
// CHECK-LABEL: func.func @dominating_size(
// CHECK: %[[E:.*]] = memref.expand_shape %arg0 {{\[\[}}0, 1]] output_shape [%arg1, 2]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[E]]
// CHECK: %[[R:.*]] = math.absi %[[T]] : tensor<?x2xi32>
// CHECK: return %[[R]]
func.func @dominating_size(%src: memref<?xi32>, %n: index) -> tensor<?x2xi32> {
  %t = bufferization.to_tensor %src restrict writable : memref<?xi32>
  %e = tensor.expand_shape %t [[0, 1]] output_shape [%n, 2] : tensor<?xi32> into tensor<?x2xi32>
  %r = math.absi %e : tensor<?x2xi32>
  return %r : tensor<?x2xi32>
}
