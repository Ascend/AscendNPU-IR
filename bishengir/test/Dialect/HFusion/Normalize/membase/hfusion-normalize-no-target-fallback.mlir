// RUN: bishengir-opt --hfusion-normalize-ops %s -split-input-file -verify-diagnostics | FileCheck %s

// No hacc.target: the pass must fall back to the membase implementation.
//
// i8 div discriminates the two implementations:
//   membase: i8 -> f16 -> f32, div in f32, f32 -> i32 -> i8
//   regbase: i8 -> i16,       div in i16 (+ compare/select fixup)
// A silent switch of the implicit default to the regbase path would break
// every check below.

// CHECK-LABEL: func.func @test_divsi_i8_no_target(
// CHECK-NOT: xi16
// CHECK: %[[LHS_F16:.*]] = hfusion.cast {{.*}} ins(%arg0 : tensor<1024xi8>) outs(%{{.*}} : tensor<1024xf16>) -> tensor<1024xf16>
// CHECK: %[[LHS_F32:.*]] = hfusion.cast {{.*}} ins(%[[LHS_F16]] : tensor<1024xf16>) outs(%{{.*}} : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: %[[RHS_F16:.*]] = hfusion.cast {{.*}} ins(%arg1 : tensor<1024xi8>) outs(%{{.*}} : tensor<1024xf16>) -> tensor<1024xf16>
// CHECK: %[[RHS_F32:.*]] = hfusion.cast {{.*}} ins(%[[RHS_F16]] : tensor<1024xf16>) outs(%{{.*}} : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: %[[DIV:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%[[LHS_F32]], %[[RHS_F32]] : tensor<1024xf32>, tensor<1024xf32>) outs(%{{.*}} : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: %[[I32:.*]] = hfusion.cast {{.*}} ins(%[[DIV]] : tensor<1024xf32>) outs(%{{.*}} : tensor<1024xi32>) -> tensor<1024xi32>
// CHECK: %[[RES:.*]] = hfusion.cast {{.*}} ins(%[[I32]] : tensor<1024xi32>) outs(%{{.*}} : tensor<1024xi8>) -> tensor<1024xi8>
// CHECK: return %[[RES]]
func.func @test_divsi_i8_no_target(%arg0: tensor<1024xi8>, %arg1: tensor<1024xi8>) -> tensor<1024xi8> {
  %0 = tensor.empty() : tensor<1024xi8>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%arg0, %arg1 : tensor<1024xi8>, tensor<1024xi8>) outs(%0 : tensor<1024xi8>) -> tensor<1024xi8>
  return %1 : tensor<1024xi8>
}

// -----

// CHECK-LABEL: func.func @test_divui_i8_no_target(
// CHECK-NOT: xi16
// CHECK: %[[LHS_F16:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, {{.*}}} ins(%arg0 : tensor<1024xi8>) outs(%{{.*}} : tensor<1024xf16>) -> tensor<1024xf16>
// CHECK: %[[LHS_F32:.*]] = hfusion.cast {{.*}} ins(%[[LHS_F16]] : tensor<1024xf16>) outs(%{{.*}} : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: %[[RHS_F16:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, {{.*}}} ins(%arg1 : tensor<1024xi8>) outs(%{{.*}} : tensor<1024xf16>) -> tensor<1024xf16>
// CHECK: %[[RHS_F32:.*]] = hfusion.cast {{.*}} ins(%[[RHS_F16]] : tensor<1024xf16>) outs(%{{.*}} : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: %[[DIV:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%[[LHS_F32]], %[[RHS_F32]] : tensor<1024xf32>, tensor<1024xf32>) outs(%{{.*}} : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: %[[I32:.*]] = hfusion.cast {{.*}} ins(%[[DIV]] : tensor<1024xf32>) outs(%{{.*}} : tensor<1024xi32>) -> tensor<1024xi32>
// CHECK: %[[RES:.*]] = hfusion.cast {{.*}} ins(%[[I32]] : tensor<1024xi32>) outs(%{{.*}} : tensor<1024xi8>) -> tensor<1024xi8>
// CHECK: return %[[RES]]
func.func @test_divui_i8_no_target(%arg0: tensor<1024xi8>, %arg1: tensor<1024xi8>) -> tensor<1024xi8> {
  %0 = tensor.empty() : tensor<1024xi8>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<div_unsigned>} ins(%arg0, %arg1 : tensor<1024xi8>, tensor<1024xi8>) outs(%0 : tensor<1024xi8>) -> tensor<1024xi8>
  return %1 : tensor<1024xi8>
}
