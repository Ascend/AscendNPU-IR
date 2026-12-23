// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 -convert-hfusion-to-hivm %s -split-input-file -verify-diagnostics | FileCheck %s
// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 -convert-hfusion-to-hivm --hivm-normalize-ops %s | FileCheck %s

// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 -convert-hfusion-to-hivm %s | FileCheck %s --check-prefix=RAW
// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend910B1 -convert-hfusion-to-hivm %s | FileCheck %s --check-prefix=MEM

// MEM-LABEL: func.func @sub_zero_minuend
// MEM: %[[BRC:.*]] = hivm.hir.vbrc
// MEM: hivm.hir.vsub ins(%[[BRC]],

// A floating-point zero minuend stays a subtraction on Ascend950, so the
// conversion keeps its scalar sign bit and operand order.
// CHECK-LABEL: func.func @sub_zero_minuend
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NOT: linalg.elemwise_binary
// CHECK-NOT: hivm.hir.vbrc
// CHECK: %[[SUB:.*]] = hivm.hir.vsub ins(%[[ZERO]], %arg0 : f32, tensor<64xf32>)
// CHECK: return %[[SUB]]
func.func @sub_zero_minuend(%x: tensor<64xf32>) -> tensor<64xf32> {
  %c0 = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<64xf32>
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%c0, %x : f32, tensor<64xf32>) outs(%e : tensor<64xf32>) -> tensor<64xf32>
  return %0 : tensor<64xf32>
}

// Negative zero must reach the instruction as negative zero as well.
// CHECK-LABEL: func.func @sub_negative_zero_minuend
// CHECK: %[[ZERO:.*]] = arith.constant -0.000000e+00 : f32
// CHECK-NOT: hivm.hir.vbrc
// CHECK: %[[SUB:.*]] = hivm.hir.vsub ins(%[[ZERO]], %arg0 : f32, tensor<64xf32>)
// CHECK: return %[[SUB]]
func.func @sub_negative_zero_minuend(%x: tensor<64xf32>) -> tensor<64xf32> {
  %c0 = arith.constant -0.000000e+00 : f32
  %e = tensor.empty() : tensor<64xf32>
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%c0, %x : f32, tensor<64xf32>) outs(%e : tensor<64xf32>) -> tensor<64xf32>
  return %0 : tensor<64xf32>
}

// A scalar zero subtrahend keeps the scalar form.
// CHECK-LABEL: func.func @sub_zero_rhs
// CHECK: %[[SUB:.*]] = hivm.hir.vsub ins(%arg0, %{{.*}} : tensor<64xf32>, f32)
// CHECK: return %[[SUB]]
func.func @sub_zero_rhs(%x: tensor<64xf32>) -> tensor<64xf32> {
  %c0 = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<64xf32>
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%x, %c0 : tensor<64xf32>, f32) outs(%e : tensor<64xf32>) -> tensor<64xf32>
  return %0 : tensor<64xf32>
}

// RAW-LABEL: func.func @sub_variable_minuend
// RAW: %[[BRC:.*]] = hivm.hir.vbrc ins(%arg0 : f32)
// RAW: hivm.hir.vsub ins(%[[BRC]], %arg1 : tensor<64xf32>, tensor<64xf32>)
func.func @sub_variable_minuend(%s: f32, %x: tensor<64xf32>) -> tensor<64xf32> {
  %e = tensor.empty() : tensor<64xf32>
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%s, %x : f32, tensor<64xf32>) outs(%e : tensor<64xf32>) -> tensor<64xf32>
  return %0 : tensor<64xf32>
}
