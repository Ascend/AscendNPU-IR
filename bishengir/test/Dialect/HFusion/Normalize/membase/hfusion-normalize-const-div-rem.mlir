// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend910B1 %s --hfusion-normalize-ops -canonicalize -cse | FileCheck %s --implicit-check-not=hfusion.mulext

// Membase constant division uses floating-point division and integer correction,
// not the regbase extended-multiply rewrite.
// CHECK-LABEL: func.func @signed_positive_7(
// CHECK-SAME: %[[X:.*]]: tensor<64xi32>
// CHECK-DAG: %[[SEVEN_F:.*]] = arith.constant 7.000000e+00 : f32
// CHECK-DAG: %[[SEVEN_I:.*]] = arith.constant 7 : i32
// CHECK: %[[X_F:.*]] = hfusion.cast {{.*}}round_mode<rint>{{.*}} ins(%[[X]] : tensor<64xi32>) outs(%{{.*}} : tensor<64xf32>) -> tensor<64xf32>
// CHECK: %[[DIV:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%[[X_F]], %[[SEVEN_F]] : tensor<64xf32>, f32) outs(%{{.*}} : tensor<64xf32>) -> tensor<64xf32>
// CHECK: %[[QUOT:.*]] = hfusion.cast {{.*}}round_mode<trunc>{{.*}} ins(%[[DIV]] : tensor<64xf32>) outs(%{{.*}} : tensor<64xi32>) -> tensor<64xi32>
// CHECK: %[[PROD:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[QUOT]], %[[SEVEN_I]] : tensor<64xi32>, i32) outs(%{{.*}} : tensor<64xi32>) -> tensor<64xi32>
// CHECK: linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%[[X]], %[[PROD]] : tensor<64xi32>, tensor<64xi32>)
// CHECK: return %{{.*}} : tensor<64xi32>
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @signed_positive_7(%x: tensor<64xi32>) -> tensor<64xi32> {
    %d = arith.constant 7 : i32
    %init = tensor.empty() : tensor<64xi32>
    %q = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%x, %d : tensor<64xi32>, i32) outs(%init : tensor<64xi32>) -> tensor<64xi32>
    return %q : tensor<64xi32>
  }
}
