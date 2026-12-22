// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 --hfusion-simplify-ops %s -split-input-file -verify-diagnostics | FileCheck %s

// Integer negate must not move across a consumer arithmetic-domain change.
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
