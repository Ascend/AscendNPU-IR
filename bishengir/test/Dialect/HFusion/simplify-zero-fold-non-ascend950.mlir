// RUN: bishengir-opt %s -hfusion-simplify-ops -split-input-file | FileCheck %s

// On a non-Ascend950 target the historical zero fold is preserved: floating
// +0.0 still folds away on sub.
// CHECK-LABEL: func.func @non_950_float_sub_zero_folds(
// CHECK-NOT: linalg.elemwise_binary
// CHECK: return %arg0
func.func @non_950_float_sub_zero_folds(%x: tensor<4xf32>) -> tensor<4xf32> {
  %z = arith.constant 0.0 : f32
  %out = tensor.empty() : tensor<4xf32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%x, %z : tensor<4xf32>, f32) outs(%out : tensor<4xf32>) -> tensor<4xf32>
  return %sub : tensor<4xf32>
}
