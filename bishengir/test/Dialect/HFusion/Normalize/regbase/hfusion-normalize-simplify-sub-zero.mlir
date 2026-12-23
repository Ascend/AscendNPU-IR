// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 --hfusion-normalize-ops --hfusion-simplify-ops %s -split-input-file -verify-diagnostics | FileCheck %s

// -----
// A floating-point scalar zero minuend must survive both the normalization
// (which keeps `sub` for Ascend950) and the simplification (whose subtrahend is
// a +0.0 fill). Folding it would replace the tensor result with the f32 scalar.
// CHECK-LABEL: func.func @float_scalar_zero_minuend(
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%{{.*}}, %{{.*}} : f32, tensor<1024xf32>) outs(%{{.*}} : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: return %[[SUB]] : tensor<1024xf32>
func.func @float_scalar_zero_minuend(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %c0 = arith.constant 0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1024xf32>
  %z = linalg.fill ins(%c0 : f32) outs(%e0 : tensor<1024xf32>) -> tensor<1024xf32>
  %e1 = tensor.empty() : tensor<1024xf32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%c0, %z : f32, tensor<1024xf32>) outs(%e1 : tensor<1024xf32>) -> tensor<1024xf32>
  return %sub : tensor<1024xf32>
}

// -----
// `-0.0 - -0.0` is `+0.0`, so it is not the identity: the subtraction must stay.
// CHECK-LABEL: func.func @negative_zero_minus_negative_zero(
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
// CHECK: return %[[SUB]]
func.func @negative_zero_minus_negative_zero(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %n0 = arith.constant -0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1024xf32>
  %lhs = linalg.fill ins(%n0 : f32) outs(%e0 : tensor<1024xf32>) -> tensor<1024xf32>
  %e1 = tensor.empty() : tensor<1024xf32>
  %rhs = linalg.fill ins(%n0 : f32) outs(%e1 : tensor<1024xf32>) -> tensor<1024xf32>
  %e2 = tensor.empty() : tensor<1024xf32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%lhs, %rhs : tensor<1024xf32>, tensor<1024xf32>) outs(%e2 : tensor<1024xf32>) -> tensor<1024xf32>
  return %sub : tensor<1024xf32>
}

// -----
// A -0.0 -(-0.0) cannot be folded into a `-0.0` multiplication.
// CHECK-LABEL: func.func @mul_of_negative_zero_sub
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
// CHECK: %[[MUL:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%{{.*}}, %[[SUB]] :
// CHECK: return %[[MUL]]
func.func @mul_of_negative_zero_sub(%x: tensor<1024xf32>, %s: f32) -> tensor<1024xf32> {
  %n0 = arith.constant -0.000000e+00 : f32
  %e0 = tensor.empty() : tensor<1024xf32>
  %lhs = linalg.fill ins(%n0 : f32) outs(%e0 : tensor<1024xf32>) -> tensor<1024xf32>
  %e1 = tensor.empty() : tensor<1024xf32>
  %rhs = linalg.fill ins(%n0 : f32) outs(%e1 : tensor<1024xf32>) -> tensor<1024xf32>
  %e2 = tensor.empty() : tensor<1024xf32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%lhs, %rhs : tensor<1024xf32>, tensor<1024xf32>) outs(%e2 : tensor<1024xf32>) -> tensor<1024xf32>
  %e3 = tensor.empty() : tensor<1024xf32>
  %mul = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%x, %sub : tensor<1024xf32>, tensor<1024xf32>) outs(%e3 : tensor<1024xf32>) -> tensor<1024xf32>
  return %mul : tensor<1024xf32>
}

// -----
// An integer zero implicitly promoted into a floating-point subtraction must not
// be lowered as an integer negate.
// CHECK-LABEL: func.func @integer_zero_float_sub(
// CHECK-NOT: arith.constant -1 : i32
// CHECK: linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%{{.*}}, %{{.*}} : i32, tensor<1024xf32>)
// CHECK: return
func.func @integer_zero_float_sub(%x: tensor<1024xf32>) -> tensor<1024xf32> {
  %zi = arith.constant 0 : i32
  %e0 = tensor.empty() : tensor<1024xf32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zi, %x : i32, tensor<1024xf32>) outs(%e0 : tensor<1024xf32>) -> tensor<1024xf32>
  return %sub : tensor<1024xf32>
}

// -----
// Integer negation is exact only inside one modular domain: negating an i32
// vector into an i64 result must keep the subtraction.
// CHECK-LABEL: func.func @integer_zero_before_width_promotion(
// CHECK-NOT: arith.constant -1
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%{{.*}}, %{{.*}} : i32, tensor<1024xi32>) outs({{.*}} : tensor<1024xi64>) -> tensor<1024xi64>
// CHECK: return %[[SUB]]
func.func @integer_zero_before_width_promotion(%x: tensor<1024xi32>) -> tensor<1024xi64> {
  %zi = arith.constant 0 : i32
  %e0 = tensor.empty() : tensor<1024xi64>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zi, %x : i32, tensor<1024xi32>) outs(%e0 : tensor<1024xi64>) -> tensor<1024xi64>
  return %sub : tensor<1024xi64>
}
