// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 %s -canonicalize-ext -split-input-file | FileCheck %s

// CHECK-LABEL: func.func @double_sub_promoted_float
// CHECK: %[[INNER:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
// CHECK: %[[OUTER:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
// CHECK: return %[[OUTER]]
func.func @double_sub_promoted_float(%x: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3 : i32
  %e1 = tensor.empty() : tensor<4xf32>
  %inner = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %x : i32, tensor<4xf32>) outs(%e1 : tensor<4xf32>) -> tensor<4xf32>
  %e2 = tensor.empty() : tensor<4xf32>
  %outer = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %inner : i32, tensor<4xf32>) outs(%e2 : tensor<4xf32>) -> tensor<4xf32>
  return %outer : tensor<4xf32>
}

// -----
// CHECK-LABEL: func.func @inner_sub_promoted_float
// CHECK: %[[INNER:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
// CHECK: %[[OUTER:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
// CHECK: return %[[OUTER]]
func.func @inner_sub_promoted_float(%x: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3 : i32
  %e1 = tensor.empty() : tensor<4xf32>
  %inner = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %x : i32, tensor<4xf32>) outs(%e1 : tensor<4xf32>) -> tensor<4xf32>
  %e2 = tensor.empty() : tensor<4xf32>
  %outer = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%inner, %scale : tensor<4xf32>, i32) outs(%e2 : tensor<4xf32>) -> tensor<4xf32>
  return %outer : tensor<4xf32>
}

// -----
// CHECK-LABEL: func.func @outer_sub_promoted_float
// CHECK: %[[INNER:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
// CHECK: %[[OUTER:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
// CHECK: return %[[OUTER]]
func.func @outer_sub_promoted_float(%x: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3 : i32
  %e1 = tensor.empty() : tensor<4xf32>
  %inner = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%x, %scale : tensor<4xf32>, i32) outs(%e1 : tensor<4xf32>) -> tensor<4xf32>
  %e2 = tensor.empty() : tensor<4xf32>
  %outer = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %inner : i32, tensor<4xf32>) outs(%e2 : tensor<4xf32>) -> tensor<4xf32>
  return %outer : tensor<4xf32>
}

// -----
// CHECK-LABEL: func.func @inner_sub_outer_promotes
// CHECK: %[[INNER:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
// CHECK: %[[OUTER:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
// CHECK: return %[[OUTER]]
func.func @inner_sub_outer_promotes(%x: tensor<4xi32>) -> tensor<4xi64> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3 : i32
  %e1 = tensor.empty() : tensor<4xi32>
  %inner = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %x : i32, tensor<4xi32>) outs(%e1 : tensor<4xi32>) -> tensor<4xi32>
  %e2 = tensor.empty() : tensor<4xi64>
  %outer = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%inner, %scale : tensor<4xi32>, i32) outs(%e2 : tensor<4xi64>) -> tensor<4xi64>
  return %outer : tensor<4xi64>
}

// -----
// CHECK-LABEL: func.func @outer_sub_inner_promotes
// CHECK: %[[INNER:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
// CHECK: %[[OUTER:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
// CHECK: return %[[OUTER]]
func.func @outer_sub_inner_promotes(%x: tensor<4xi32>) -> tensor<4xi64> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3 : i32
  %e1 = tensor.empty() : tensor<4xi64>
  %inner = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%x, %scale : tensor<4xi32>, i32) outs(%e1 : tensor<4xi64>) -> tensor<4xi64>
  %e2 = tensor.empty() : tensor<4xi64>
  %outer = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %inner : i32, tensor<4xi64>) outs(%e2 : tensor<4xi64>) -> tensor<4xi64>
  return %outer : tensor<4xi64>
}

// -----
// CHECK-LABEL: func.func @inner_sub_narrows
// CHECK: %[[INNER:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
// CHECK: %[[OUTER:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
// CHECK: return %[[OUTER]]
func.func @inner_sub_narrows(%x: tensor<4xi64>) -> tensor<4xi32> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3 : i32
  %e1 = tensor.empty() : tensor<4xi32>
  %inner = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %x : i32, tensor<4xi64>) outs(%e1 : tensor<4xi32>) -> tensor<4xi32>
  %e2 = tensor.empty() : tensor<4xi32>
  %outer = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%inner, %scale : tensor<4xi32>, i32) outs(%e2 : tensor<4xi32>) -> tensor<4xi32>
  return %outer : tensor<4xi32>
}

// -----
// CHECK-LABEL: func.func @integer_inner_sub
// CHECK-NOT: #linalg.binary_fn<sub>
// CHECK-NOT: linalg.sub
// CHECK: %[[RESULT:.*]] = linalg.{{(elemwise_binary|mul)}}
// CHECK: return %[[RESULT]]
func.func @integer_inner_sub(%x: tensor<4xi32>) -> tensor<4xi32> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3 : i32
  %e1 = tensor.empty() : tensor<4xi32>
  %inner = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %x : i32, tensor<4xi32>) outs(%e1 : tensor<4xi32>) -> tensor<4xi32>
  %e2 = tensor.empty() : tensor<4xi32>
  %outer = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%inner, %scale : tensor<4xi32>, i32) outs(%e2 : tensor<4xi32>) -> tensor<4xi32>
  return %outer : tensor<4xi32>
}

// -----
// CHECK-LABEL: func.func @integer_outer_sub
// CHECK-NOT: #linalg.binary_fn<sub>
// CHECK-NOT: linalg.sub
// CHECK: %[[RESULT:.*]] = linalg.{{(elemwise_binary|mul)}}
// CHECK: return %[[RESULT]]
func.func @integer_outer_sub(%x: tensor<4xi32>) -> tensor<4xi32> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3 : i32
  %e1 = tensor.empty() : tensor<4xi32>
  %inner = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%x, %scale : tensor<4xi32>, i32) outs(%e1 : tensor<4xi32>) -> tensor<4xi32>
  %e2 = tensor.empty() : tensor<4xi32>
  %outer = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %inner : i32, tensor<4xi32>) outs(%e2 : tensor<4xi32>) -> tensor<4xi32>
  return %outer : tensor<4xi32>
}

// -----
// CHECK-LABEL: func.func @integer_double_sub
// CHECK-NOT: #linalg.binary_fn<sub>
// CHECK-NOT: linalg.sub
// CHECK: %[[RESULT:.*]] = linalg.{{(elemwise_binary|mul)}}
// CHECK: return %[[RESULT]]
func.func @integer_double_sub(%x: tensor<4xi32>) -> tensor<4xi32> {
  %zero = arith.constant 0 : i32
  %scale = arith.constant 3 : i32
  %e1 = tensor.empty() : tensor<4xi32>
  %inner = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %x : i32, tensor<4xi32>) outs(%e1 : tensor<4xi32>) -> tensor<4xi32>
  %e2 = tensor.empty() : tensor<4xi32>
  %outer = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %inner : i32, tensor<4xi32>) outs(%e2 : tensor<4xi32>) -> tensor<4xi32>
  return %outer : tensor<4xi32>
}

// -----
// CHECK-LABEL: func.func @named_integer_inner_sub
// CHECK-NOT: #linalg.binary_fn<sub>
// CHECK-NOT: linalg.sub
// CHECK: %[[RESULT:.*]] = linalg.{{(elemwise_binary|mul)}}
// CHECK: return %[[RESULT]]
func.func @named_integer_inner_sub(%x: tensor<4xi32>) -> tensor<4xi32> {
  %zero = arith.constant dense<0> : tensor<4xi32>
  %scale = arith.constant dense<3> : tensor<4xi32>
  %e1 = tensor.empty() : tensor<4xi32>
  %inner = linalg.sub ins(%zero, %x : tensor<4xi32>, tensor<4xi32>) outs(%e1 : tensor<4xi32>) -> tensor<4xi32>
  %e2 = tensor.empty() : tensor<4xi32>
  %outer = linalg.mul ins(%inner, %scale : tensor<4xi32>, tensor<4xi32>) outs(%e2 : tensor<4xi32>) -> tensor<4xi32>
  return %outer : tensor<4xi32>
}

// -----
// CHECK-LABEL: func.func @named_integer_outer_sub
// CHECK-NOT: #linalg.binary_fn<sub>
// CHECK-NOT: linalg.sub
// CHECK: %[[RESULT:.*]] = linalg.{{(elemwise_binary|mul)}}
// CHECK: return %[[RESULT]]
func.func @named_integer_outer_sub(%x: tensor<4xi32>) -> tensor<4xi32> {
  %zero = arith.constant dense<0> : tensor<4xi32>
  %scale = arith.constant dense<3> : tensor<4xi32>
  %e1 = tensor.empty() : tensor<4xi32>
  %inner = linalg.mul ins(%x, %scale : tensor<4xi32>, tensor<4xi32>) outs(%e1 : tensor<4xi32>) -> tensor<4xi32>
  %e2 = tensor.empty() : tensor<4xi32>
  %outer = linalg.sub ins(%zero, %inner : tensor<4xi32>, tensor<4xi32>) outs(%e2 : tensor<4xi32>) -> tensor<4xi32>
  return %outer : tensor<4xi32>
}

// -----
// CHECK-LABEL: func.func @named_float_inner_sub
// CHECK: %[[INNER:.*]] = linalg.sub
// CHECK: %[[OUTER:.*]] = linalg.mul
// CHECK: return %[[OUTER]]
func.func @named_float_inner_sub(%x: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant dense<0.000000e+00> : tensor<4xf32>
  %scale = arith.constant dense<3.000000e+00> : tensor<4xf32>
  %e1 = tensor.empty() : tensor<4xf32>
  %inner = linalg.sub ins(%zero, %x : tensor<4xf32>, tensor<4xf32>) outs(%e1 : tensor<4xf32>) -> tensor<4xf32>
  %e2 = tensor.empty() : tensor<4xf32>
  %outer = linalg.mul ins(%inner, %scale : tensor<4xf32>, tensor<4xf32>) outs(%e2 : tensor<4xf32>) -> tensor<4xf32>
  return %outer : tensor<4xf32>
}

// -----
// CHECK-LABEL: func.func @named_float_outer_sub
// CHECK: %[[INNER:.*]] = linalg.mul
// CHECK: %[[OUTER:.*]] = linalg.sub
// CHECK: return %[[OUTER]]
func.func @named_float_outer_sub(%x: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant dense<0.000000e+00> : tensor<4xf32>
  %scale = arith.constant dense<3.000000e+00> : tensor<4xf32>
  %e1 = tensor.empty() : tensor<4xf32>
  %inner = linalg.mul ins(%x, %scale : tensor<4xf32>, tensor<4xf32>) outs(%e1 : tensor<4xf32>) -> tensor<4xf32>
  %e2 = tensor.empty() : tensor<4xf32>
  %outer = linalg.sub ins(%zero, %inner : tensor<4xf32>, tensor<4xf32>) outs(%e2 : tensor<4xf32>) -> tensor<4xf32>
  return %outer : tensor<4xf32>
}

// -----
// CHECK-LABEL: func.func @float_mul_chain_unchanged
// CHECK: arith.constant 6.000000e+00 : f32
// CHECK-NOT: #linalg.binary_fn<sub>
// CHECK-NOT: linalg.sub
// CHECK: %[[RESULT:.*]] = linalg.{{(elemwise_binary|mul)}}
// CHECK: return %[[RESULT]]
func.func @float_mul_chain_unchanged(%x: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant 2.000000e+00 : f32
  %scale = arith.constant 3.000000e+00 : f32
  %e1 = tensor.empty() : tensor<4xf32>
  %inner = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%x, %zero : tensor<4xf32>, f32) outs(%e1 : tensor<4xf32>) -> tensor<4xf32>
  %e2 = tensor.empty() : tensor<4xf32>
  %outer = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%inner, %scale : tensor<4xf32>, f32) outs(%e2 : tensor<4xf32>) -> tensor<4xf32>
  return %outer : tensor<4xf32>
}
