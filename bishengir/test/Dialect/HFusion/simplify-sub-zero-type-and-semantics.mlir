// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 --hfusion-simplify-ops %s -split-input-file | FileCheck %s

// A scalar lhs cannot replace a tensor-valued operation, even for all zeros.
// CHECK-LABEL: func.func @scalar_zero_tensor_zero
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
// CHECK: return %[[SUB]] : tensor<2xf32>
func.func @scalar_zero_tensor_zero() -> tensor<2xf32> {
 %p = arith.constant 0.0 : f32
 %e = tensor.empty() : tensor<2xf32>
 %z = linalg.fill ins(%p : f32) outs(%e : tensor<2xf32>) -> tensor<2xf32>
 %o = tensor.empty() : tensor<2xf32>
 %s = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%p, %z : f32, tensor<2xf32>) outs(%o : tensor<2xf32>) -> tensor<2xf32>
 return %s : tensor<2xf32>
}

// -----
// -0 - (-0) is +0, not the -0 lhs. No floating zero identity fold is safe.
// CHECK-LABEL: func.func @negzero_minus_negzero
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
// CHECK: return %[[SUB]] : tensor<2xf32>
func.func @negzero_minus_negzero() -> tensor<2xf32> {
 %n = arith.constant -0.0 : f32
 %e = tensor.empty() : tensor<2xf32>
 %z = linalg.fill ins(%n : f32) outs(%e : tensor<2xf32>) -> tensor<2xf32>
 %o = tensor.empty() : tensor<2xf32>
 %s = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%z, %z : tensor<2xf32>, tensor<2xf32>) outs(%o : tensor<2xf32>) -> tensor<2xf32>
 return %s : tensor<2xf32>
}

// -----
// Integer identities remain available when lhs has the exact result type.
// CHECK-LABEL: func.func @integer_sub_zero
// CHECK-SAME: (%[[X:.*]]: tensor<2xi32>)
// CHECK-NOT: linalg.elemwise_binary
// CHECK: return %[[X]] : tensor<2xi32>
func.func @integer_sub_zero(%x: tensor<2xi32>) -> tensor<2xi32> {
 %z = arith.constant 0 : i32
 %e = tensor.empty() : tensor<2xi32>
 %s = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%x, %z : tensor<2xi32>, i32) outs(%e : tensor<2xi32>) -> tensor<2xi32>
 return %s : tensor<2xi32>
}

// -----
// Integer arithmetic still must not return a scalar for a tensor result.
// CHECK-LABEL: func.func @integer_scalar_tensor_zero
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
// CHECK: return %[[SUB]] : tensor<2xi32>
func.func @integer_scalar_tensor_zero() -> tensor<2xi32> {
 %z = arith.constant 0 : i32
 %e = tensor.empty() : tensor<2xi32>
 %fill = linalg.fill ins(%z : i32) outs(%e : tensor<2xi32>) -> tensor<2xi32>
 %s = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%z, %fill : i32, tensor<2xi32>) outs(%e : tensor<2xi32>) -> tensor<2xi32>
 return %s : tensor<2xi32>
}

// -----
// linalg implicitly casts i32 zero to f32. This is floating subtraction.
// CHECK-LABEL: func.func @implicit_i32zero_float_sub
// CHECK: %[[M1:.*]] = linalg.matmul
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%{{.*}}, %[[M1]]
// CHECK: %[[M2:.*]] = linalg.matmul ins(%[[SUB]],
// CHECK-NOT: linalg.elemwise_binary
// CHECK: return %[[M2]]
func.func @implicit_i32zero_float_sub(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>, %c: tensor<2x2xf32>) -> tensor<2x2xf32> {
 %zi = arith.constant 0 : i32
 %zf = arith.constant 0.0 : f32
 %e = tensor.empty() : tensor<2x2xf32>
 %init = linalg.fill ins(%zf : f32) outs(%e : tensor<2x2xf32>) -> tensor<2x2xf32>
 %m1 = linalg.matmul ins(%a, %b : tensor<2x2xf32>, tensor<2x2xf32>) outs(%init : tensor<2x2xf32>) -> tensor<2x2xf32>
 %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zi, %m1 : i32, tensor<2x2xf32>) outs(%e : tensor<2x2xf32>) -> tensor<2x2xf32>
 %m2 = linalg.matmul ins(%sub, %c : tensor<2x2xf32>, tensor<2x2xf32>) outs(%init : tensor<2x2xf32>) -> tensor<2x2xf32>
 return %m2 : tensor<2x2xf32>
}

// -----
// Genuine integer negate-hoisting must remain available.
// CHECK-LABEL: func.func @hoist_sub_integer_zero_two_matmuls
// CHECK: %[[NEG_ONE:.*]] = arith.constant -1 : i32
// CHECK: %[[MATMUL1:.*]] = linalg.matmul
// CHECK-NOT: linalg.elemwise_binary
// CHECK: %[[MATMUL2:.*]] = linalg.matmul ins(%[[MATMUL1]],
// CHECK: %[[MUL:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[MATMUL2]], %[[NEG_ONE]]
// CHECK: return %[[MUL]]
func.func @hoist_sub_integer_zero_two_matmuls(%a: tensor<4x8xi32>, %b: tensor<8x4xi32>, %c: tensor<4x4xi32>) -> tensor<4x4xi32> {
  %c0 = arith.constant 0 : i32
  %empty1 = tensor.empty() : tensor<4x4xi32>
  %init1 = linalg.fill ins(%c0 : i32) outs(%empty1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %matmul1 = linalg.matmul ins(%a, %b : tensor<4x8xi32>, tensor<8x4xi32>) outs(%init1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %empty_sub = tensor.empty() : tensor<4x4xi32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%c0, %matmul1 : i32, tensor<4x4xi32>) outs(%empty_sub : tensor<4x4xi32>) -> tensor<4x4xi32>
  %empty2 = tensor.empty() : tensor<4x4xi32>
  %init2 = linalg.fill ins(%c0 : i32) outs(%empty2 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %matmul2 = linalg.matmul ins(%sub, %c : tensor<4x4xi32>, tensor<4x4xi32>) outs(%init2 : tensor<4x4xi32>) -> tensor<4x4xi32>
  return %matmul2 : tensor<4x4xi32>
}

// -----
// CHECK-LABEL: func.func @sub_memref(
// CHECK-SAME: %[[X:[^:]+]]: memref<4xf32>, %[[Y:[^:]+]]: memref<4xf32>, %[[DST:[^:]+]]: memref<4xf32>)
// CHECK: linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%[[X]], %[[Y]] : memref<4xf32>, memref<4xf32>) outs(%[[DST]] : memref<4xf32>)
func.func @sub_memref(%x: memref<4xf32>, %y: memref<4xf32>, %dst: memref<4xf32>) {
  linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%x, %y : memref<4xf32>, memref<4xf32>) outs(%dst : memref<4xf32>)
  return
}

// -----
// CHECK-LABEL: func.func @add_memref(
// CHECK-SAME: %[[X:[^:]+]]: memref<4xf32>, %[[Y:[^:]+]]: memref<4xf32>, %[[DST:[^:]+]]: memref<4xf32>)
// CHECK: linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[X]], %[[Y]] : memref<4xf32>, memref<4xf32>) outs(%[[DST]] : memref<4xf32>)
func.func @add_memref(%x: memref<4xf32>, %y: memref<4xf32>, %dst: memref<4xf32>) {
  linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%x, %y : memref<4xf32>, memref<4xf32>) outs(%dst : memref<4xf32>)
  return
}
