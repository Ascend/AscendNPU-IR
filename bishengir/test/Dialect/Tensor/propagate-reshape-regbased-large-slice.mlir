// RUN: bishengir-opt %s -propagate-reshape="for-regbased=true" -split-input-file | FileCheck %s

// The expanded source rank is already within the entry bound. Checking this
// slice must not enumerate millions of coordinates to rediscover that bound.
// The dynamic source remains unsupported by the extract-slice rewrite.
// CHECK-LABEL: func.func @dynamic_slice(
// CHECK: %[[P:.*]] = call @produce
// CHECK: %[[C:.*]] = tensor.collapse_shape %[[P]] {{\[\[}}0, 1], [2]]
// CHECK: %[[S:.*]] = tensor.extract_slice %[[C]][1, 0] [16777214, %arg1] [1, 1]
// CHECK: return %[[S]]
func.func @dynamic_slice(%src: tensor<4096x4096x?xf32>, %n: index) -> tensor<16777214x?xf32> {
  %p = func.call @produce(%src) : (tensor<4096x4096x?xf32>) -> tensor<4096x4096x?xf32>
  %c = tensor.collapse_shape %p [[0, 1], [2]] : tensor<4096x4096x?xf32> into tensor<16777216x?xf32>
  %s = tensor.extract_slice %c[1, 0] [16777214, %n] [1, 1] : tensor<16777216x?xf32> to tensor<16777214x?xf32>
  return %s : tensor<16777214x?xf32>
}
func.func private @produce(tensor<4096x4096x?xf32>) -> tensor<4096x4096x?xf32>

// -----

// Propagating through the broadcast raises the expanded source rank above the
// entry bound. The unsupported dynamic source must still skip slice planning.
// CHECK-LABEL: func.func @dynamic_slice_after_broadcast(
// CHECK: %[[B:.*]] = linalg.broadcast
// CHECK: %[[C:.*]] = tensor.collapse_shape %[[B]] {{\[\[}}0], [1, 2], [3]]
// CHECK: %[[S:.*]] = tensor.extract_slice %[[C]][0, 1, 0] [2, 16777214, %arg2] [1, 1, 1]
// CHECK: return %[[S]]
func.func @dynamic_slice_after_broadcast(%src: tensor<4096x4096x?xf32>, %init: tensor<2x16777216x?xf32>, %n: index) -> tensor<2x16777214x?xf32> {
  %p = func.call @produce(%src) : (tensor<4096x4096x?xf32>) -> tensor<4096x4096x?xf32>
  %c = tensor.collapse_shape %p [[0, 1], [2]] : tensor<4096x4096x?xf32> into tensor<16777216x?xf32>
  %b = linalg.broadcast ins(%c : tensor<16777216x?xf32>) outs(%init : tensor<2x16777216x?xf32>) dimensions = [0]
  %s = tensor.extract_slice %b[0, 1, 0] [2, 16777214, %n] [1, 1, 1] : tensor<2x16777216x?xf32> to tensor<2x16777214x?xf32>
  return %s : tensor<2x16777214x?xf32>
}
func.func private @produce(tensor<4096x4096x?xf32>) -> tensor<4096x4096x?xf32>
