// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 --hfusion-simplify-ops %s -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @add_integer_scalar_tensor_zero
// CHECK: %[[ADD:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
// CHECK: return %[[ADD]]
func.func @add_integer_scalar_tensor_zero(%x: i32) -> tensor<4xi32> {
  %z = arith.constant dense<0> : tensor<4xi32>
  %empty = tensor.empty() : tensor<4xi32>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%x, %z : i32, tensor<4xi32>) outs(%empty : tensor<4xi32>) -> tensor<4xi32>
  return %add : tensor<4xi32>
}

// -----
// Integer negate must not move across a consumer arithmetic-domain change.
// -----
// CHECK-LABEL: func.func @add_integer_tensor_scalar_zero
// CHECK-NOT: linalg.elemwise_binary
// CHECK: return %arg0
func.func @add_integer_tensor_scalar_zero(%x: tensor<4xi32>) -> tensor<4xi32> {
  %z = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<4xi32>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%x, %z : tensor<4xi32>, i32) outs(%empty : tensor<4xi32>) -> tensor<4xi32>
  return %add : tensor<4xi32>
}

// -----
// CHECK-LABEL: func.func @add_integer_zero_scalar_tensor
// CHECK-NOT: linalg.elemwise_binary
// CHECK: return %arg0
func.func @add_integer_zero_scalar_tensor(%x: tensor<4xi32>) -> tensor<4xi32> {
  %z = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<4xi32>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%z, %x : i32, tensor<4xi32>) outs(%empty : tensor<4xi32>) -> tensor<4xi32>
  return %add : tensor<4xi32>
}

// -----
// CHECK-LABEL: func.func @add_float_tensor_zero
// CHECK: %[[ADD:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
// CHECK: return %[[ADD]]
func.func @add_float_tensor_zero(%x: tensor<4xf32>) -> tensor<4xf32> {
  %z = arith.constant 0.000000e+00 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%x, %z : tensor<4xf32>, f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  return %add : tensor<4xf32>
}

// -----
// CHECK-LABEL: func.func @add_float_zero_tensor
// CHECK: %[[ADD:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
// CHECK: return %[[ADD]]
func.func @add_float_zero_tensor(%x: tensor<4xf32>) -> tensor<4xf32> {
  %z = arith.constant 0.000000e+00 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%z, %x : f32, tensor<4xf32>) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  return %add : tensor<4xf32>
}

// -----
// CHECK-LABEL: func.func @add_promoted_integer_tensor
// CHECK: %[[ADD:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
// CHECK: return %[[ADD]]
func.func @add_promoted_integer_tensor(%x: tensor<4xi32>) -> tensor<4xi64> {
  %z = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<4xi64>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%x, %z : tensor<4xi32>, i32) outs(%empty : tensor<4xi64>) -> tensor<4xi64>
  return %add : tensor<4xi64>
}

// -----
// CHECK-LABEL: func.func @no_hoist_integer_negate_to_float
// CHECK: %[[MM1:.*]] = linalg.matmul
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%{{.*}}, %[[MM1]]
// CHECK: %[[MM2:.*]] = linalg.matmul ins(%[[SUB]],
// CHECK-NOT: #linalg.binary_fn<mul>
// CHECK: return %[[MM2]]
func.func @no_hoist_integer_negate_to_float(%a: tensor<4x8xi32>, %b: tensor<8x4xi32>, %c: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %zero = arith.constant 0 : i32
  %empty1 = tensor.empty() : tensor<4x4xi32>
  %init1 = linalg.fill ins(%zero : i32) outs(%empty1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %mm1 = linalg.matmul ins(%a, %b : tensor<4x8xi32>, tensor<8x4xi32>) outs(%init1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %mm1 : i32, tensor<4x4xi32>) outs(%empty1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %consumer_zero = arith.constant 0.000000e+00 : f32
  %empty2 = tensor.empty() : tensor<4x4xf32>
  %init2 = linalg.fill ins(%consumer_zero : f32) outs(%empty2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %mm2 = linalg.matmul ins(%sub, %c : tensor<4x4xi32>, tensor<4x4xf32>) outs(%init2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  return %mm2 : tensor<4x4xf32>
}
// -----

// Integer negate must not move across a consumer arithmetic-domain change.
// CHECK-LABEL: func.func @no_hoist_integer_negate_to_wider_integer
// CHECK: %[[MM1:.*]] = linalg.matmul
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%{{.*}}, %[[MM1]]
// CHECK: %[[MM2:.*]] = linalg.matmul ins(%[[SUB]],
// CHECK-NOT: #linalg.binary_fn<mul>
// CHECK: return %[[MM2]]
func.func @no_hoist_integer_negate_to_wider_integer(%a: tensor<4x8xi32>, %b: tensor<8x4xi32>, %c: tensor<4x4xi32>) -> tensor<4x4xi64> {
  %zero = arith.constant 0 : i32
  %empty1 = tensor.empty() : tensor<4x4xi32>
  %init1 = linalg.fill ins(%zero : i32) outs(%empty1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %mm1 = linalg.matmul ins(%a, %b : tensor<4x8xi32>, tensor<8x4xi32>) outs(%init1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %mm1 : i32, tensor<4x4xi32>) outs(%empty1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %consumer_zero = arith.constant 0 : i64
  %empty2 = tensor.empty() : tensor<4x4xi64>
  %init2 = linalg.fill ins(%consumer_zero : i64) outs(%empty2 : tensor<4x4xi64>) -> tensor<4x4xi64>
  %mm2 = linalg.matmul ins(%sub, %c : tensor<4x4xi32>, tensor<4x4xi32>) outs(%init2 : tensor<4x4xi64>) -> tensor<4x4xi64>
  return %mm2 : tensor<4x4xi64>
}
// -----

// Integer negate must not move across a consumer arithmetic-domain change.
// CHECK-LABEL: func.func @hoist_integer_negate_same_domain
// CHECK: %[[MM1:.*]] = linalg.matmul
// CHECK-NOT: #linalg.binary_fn<sub>
// CHECK: %[[MM2:.*]] = linalg.matmul ins(%[[MM1]],
// CHECK: %[[MUL:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[MM2]],
// CHECK: return %[[MUL]]
func.func @hoist_integer_negate_same_domain(%a: tensor<4x8xi32>, %b: tensor<8x4xi32>, %c: tensor<4x4xi32>) -> tensor<4x4xi32> {
  %zero = arith.constant 0 : i32
  %empty1 = tensor.empty() : tensor<4x4xi32>
  %init1 = linalg.fill ins(%zero : i32) outs(%empty1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %mm1 = linalg.matmul ins(%a, %b : tensor<4x8xi32>, tensor<8x4xi32>) outs(%init1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %mm1 : i32, tensor<4x4xi32>) outs(%empty1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %consumer_zero = arith.constant 0 : i32
  %empty2 = tensor.empty() : tensor<4x4xi32>
  %init2 = linalg.fill ins(%consumer_zero : i32) outs(%empty2 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %mm2 = linalg.matmul ins(%sub, %c : tensor<4x4xi32>, tensor<4x4xi32>) outs(%init2 : tensor<4x4xi32>) -> tensor<4x4xi32>
  return %mm2 : tensor<4x4xi32>
}
// -----

// Integer negate must not move across a consumer arithmetic-domain change.
// CHECK-LABEL: func.func @no_hoist_integer_negate_mixed_producer
// CHECK: %[[MM1:.*]] = linalg.matmul
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%{{.*}}, %[[MM1]]
// CHECK: %[[MM2:.*]] = linalg.matmul ins(%[[SUB]],
// CHECK-NOT: #linalg.binary_fn<mul>
// CHECK: return %[[MM2]]
func.func @no_hoist_integer_negate_mixed_producer(%a: tensor<4x8xi16>, %b: tensor<8x4xi16>, %c: tensor<4x4xi32>) -> tensor<4x4xi32> {
  %zero = arith.constant 0 : i32
  %empty1 = tensor.empty() : tensor<4x4xi32>
  %init1 = linalg.fill ins(%zero : i32) outs(%empty1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %mm1 = linalg.matmul ins(%a, %b : tensor<4x8xi16>, tensor<8x4xi16>) outs(%init1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %mm1 : i32, tensor<4x4xi32>) outs(%empty1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %consumer_zero = arith.constant 0 : i32
  %empty2 = tensor.empty() : tensor<4x4xi32>
  %init2 = linalg.fill ins(%consumer_zero : i32) outs(%empty2 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %mm2 = linalg.matmul ins(%sub, %c : tensor<4x4xi32>, tensor<4x4xi32>) outs(%init2 : tensor<4x4xi32>) -> tensor<4x4xi32>
  return %mm2 : tensor<4x4xi32>
}
// -----

// Integer negate must not move across a consumer arithmetic-domain change.
// CHECK-LABEL: func.func @no_hoist_integer_negate_mixed_consumer
// CHECK: %[[MM1:.*]] = linalg.matmul
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%{{.*}}, %[[MM1]]
// CHECK: %[[MM2:.*]] = linalg.matmul ins(%[[SUB]],
// CHECK-NOT: #linalg.binary_fn<mul>
// CHECK: return %[[MM2]]
func.func @no_hoist_integer_negate_mixed_consumer(%a: tensor<4x8xi32>, %b: tensor<8x4xi32>, %c: tensor<4x4xi16>) -> tensor<4x4xi32> {
  %zero = arith.constant 0 : i32
  %empty1 = tensor.empty() : tensor<4x4xi32>
  %init1 = linalg.fill ins(%zero : i32) outs(%empty1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %mm1 = linalg.matmul ins(%a, %b : tensor<4x8xi32>, tensor<8x4xi32>) outs(%init1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %mm1 : i32, tensor<4x4xi32>) outs(%empty1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %consumer_zero = arith.constant 0 : i32
  %empty2 = tensor.empty() : tensor<4x4xi32>
  %init2 = linalg.fill ins(%consumer_zero : i32) outs(%empty2 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %mm2 = linalg.matmul ins(%sub, %c : tensor<4x4xi32>, tensor<4x4xi16>) outs(%init2 : tensor<4x4xi32>) -> tensor<4x4xi32>
  return %mm2 : tensor<4x4xi32>
}
// -----

// The integer-negate domain guard must not disable nonzero float scales.
// CHECK-LABEL: func.func @hoist_nonzero_float_scale
// CHECK: %[[MM1:.*]] = linalg.matmul
// CHECK-NOT: #linalg.binary_fn<mul>
// CHECK: %[[MM2:.*]] = linalg.matmul ins(%[[MM1]],
// CHECK: %[[MUL:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[MM2]],
// CHECK: return %[[MUL]]
func.func @hoist_nonzero_float_scale(%a: tensor<4x8xf32>, %b: tensor<8x4xf32>, %c: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %zero = arith.constant 0.000000e+00 : f32
  %scale = arith.constant 2.000000e+00 : f32
  %empty1 = tensor.empty() : tensor<4x4xf32>
  %init1 = linalg.fill ins(%zero : f32) outs(%empty1 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %mm1 = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x4xf32>) outs(%init1 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %mul = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%mm1, %scale : tensor<4x4xf32>, f32) outs(%empty1 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %empty2 = tensor.empty() : tensor<4x4xf32>
  %init2 = linalg.fill ins(%zero : f32) outs(%empty2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %mm2 = linalg.matmul ins(%mul, %c : tensor<4x4xf32>, tensor<4x4xf32>) outs(%init2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  return %mm2 : tensor<4x4xf32>
}

// -----
// Original scalar-plus-zero-tensor repro must retain its tensor result.
// CHECK-LABEL: func.func @add_float_scalar_tensor_zero
// CHECK: %[[ADD:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
// CHECK: return %[[ADD]]
func.func @add_float_scalar_tensor_zero(%x: f32) -> tensor<4xf32> {
  %zero = arith.constant dense<0.000000e+00> : tensor<4xf32>
  %empty = tensor.empty() : tensor<4xf32>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%x, %zero : f32, tensor<4xf32>) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  return %add : tensor<4xf32>
}

// -----
// The integer cast loses the sign of -0.0. Promotion in the add produces +0.0,
// so the add must be kept for x = -0.0.
// CHECK-LABEL: func.func @add_negative_zero_via_integer
// CHECK: %[[ADD:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
// CHECK: return %[[ADD]]
func.func @add_negative_zero_via_integer(%x: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant dense<-0.0> : tensor<4xf32>
  %ints = tensor.empty() : tensor<4xi32>
  %cast = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<trunc>} ins(%zero : tensor<4xf32>) outs(%ints : tensor<4xi32>) -> tensor<4xi32>
  %out = tensor.empty() : tensor<4xf32>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%x, %cast : tensor<4xf32>, tensor<4xi32>) outs(%out : tensor<4xf32>) -> tensor<4xf32>
  return %add : tensor<4xf32>
}

// -----
// Direct floating-point -0.0 remains an additive identity.
// CHECK-LABEL: func.func @add_direct_negative_zero
// CHECK-NOT: linalg.elemwise_binary
// CHECK: return %arg0
func.func @add_direct_negative_zero(%x: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant -0.0 : f32
  %out = tensor.empty() : tensor<4xf32>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%x, %zero : tensor<4xf32>, f32) outs(%out : tensor<4xf32>) -> tensor<4xf32>
  return %add : tensor<4xf32>
}
