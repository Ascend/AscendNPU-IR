// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 --hfusion-normalize-ops %s -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @test_NormalizeNearbyint_hfusion_elemwise_unary_f32(
// CHECK-SAME: %[[ARG0:.*]]: tensor<16xf32>) -> tensor<16xf32> {
// CHECK-NOT: #hfusion.unary_fn<nearbyint>
// CHECK: %[[RINT:.*]] = hfusion.cast {{.*round_mode = #hfusion.round_mode<rint>.*}} ins(%[[ARG0]] : tensor<16xf32>) outs(%{{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[MAG_BITS:.*]] = hfusion.bitcast ins(%[[RINT]] : tensor<16xf32>) outs(%{{.*}} : tensor<16xi32>) -> tensor<16xi32>
// CHECK: %[[SIGN_BITS:.*]] = hfusion.bitcast ins(%[[ARG0]] : tensor<16xf32>) outs(%{{.*}} : tensor<16xi32>) -> tensor<16xi32>
// CHECK: %[[MAG:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%[[MAG_BITS]], %{{.*}} : tensor<16xi32>, i32) outs(%{{.*}} : tensor<16xi32>) -> tensor<16xi32>
// CHECK: %[[SIGN:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%[[SIGN_BITS]], %{{.*}} : tensor<16xi32>, i32) outs(%{{.*}} : tensor<16xi32>) -> tensor<16xi32>
// CHECK: %[[RES_BITS:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vor>} ins(%[[MAG]], %[[SIGN]] : tensor<16xi32>, tensor<16xi32>) outs(%{{.*}} : tensor<16xi32>) -> tensor<16xi32>
// CHECK: %[[RES:.*]] = hfusion.bitcast ins(%[[RES_BITS]] : tensor<16xi32>) outs(%{{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: return %[[RES]] : tensor<16xf32>
// CHECK: }
func.func @test_NormalizeNearbyint_hfusion_elemwise_unary_f32(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  %0 = tensor.empty() : tensor<16xf32>
  %1 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<nearbyint>} ins(%arg0 : tensor<16xf32>) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  return %1 : tensor<16xf32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeNearbyint_hfusion_elemwise_unary_f16(
// CHECK: %[[CST:.*]] = arith.constant -32768 : i16
// CHECK: %[[CST_1:.*]] = arith.constant 32767 : i16
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<8xf16>) outs(%{{.*}} : tensor<8xf16>) -> tensor<8xf16>
// CHECK: %[[BITCAST:.*]] = hfusion.bitcast ins(%[[CAST]] : tensor<8xf16>) outs(%{{.*}} : tensor<8xi16>) -> tensor<8xi16>
// CHECK: %[[BITCAST_1:.*]] = hfusion.bitcast ins(%arg0 : tensor<8xf16>) outs(%{{.*}} : tensor<8xi16>) -> tensor<8xi16>
// CHECK: %[[BIN:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%[[BITCAST]], %[[CST_1]] : tensor<8xi16>, i16) outs(%{{.*}} : tensor<8xi16>) -> tensor<8xi16>
// CHECK: %[[BIN_1:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%[[BITCAST_1]], %[[CST]] : tensor<8xi16>, i16) outs(%{{.*}} : tensor<8xi16>) -> tensor<8xi16>
// CHECK: %[[BIN_2:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vor>} ins(%[[BIN]], %[[BIN_1]] : tensor<8xi16>, tensor<8xi16>) outs(%{{.*}} : tensor<8xi16>) -> tensor<8xi16>
// CHECK: %[[BITCAST_2:.*]] = hfusion.bitcast ins(%[[BIN_2]] : tensor<8xi16>) outs(%{{.*}} : tensor<8xf16>) -> tensor<8xf16>
// CHECK: return %[[BITCAST_2]] : tensor<8xf16>
func.func @test_NormalizeNearbyint_hfusion_elemwise_unary_f16(%arg0: tensor<8xf16>) -> tensor<8xf16> {
  %0 = tensor.empty() : tensor<8xf16>
  %1 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<nearbyint>} ins(%arg0 : tensor<8xf16>) outs(%0 : tensor<8xf16>) -> tensor<8xf16>
  return %1 : tensor<8xf16>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeNearbyint_hfusion_elemwise_unary_bf16(
// CHECK: %[[CST:.*]] = arith.constant -32768 : i16
// CHECK: %[[CST_1:.*]] = arith.constant 32767 : i16
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<8xbf16>) outs(%{{.*}} : tensor<8xbf16>) -> tensor<8xbf16>
// CHECK: %[[BITCAST:.*]] = hfusion.bitcast ins(%[[CAST]] : tensor<8xbf16>) outs(%{{.*}} : tensor<8xi16>) -> tensor<8xi16>
// CHECK: %[[BITCAST_1:.*]] = hfusion.bitcast ins(%arg0 : tensor<8xbf16>) outs(%{{.*}} : tensor<8xi16>) -> tensor<8xi16>
// CHECK: %[[BIN:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%[[BITCAST]], %[[CST_1]] : tensor<8xi16>, i16) outs(%{{.*}} : tensor<8xi16>) -> tensor<8xi16>
// CHECK: %[[BIN_1:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%[[BITCAST_1]], %[[CST]] : tensor<8xi16>, i16) outs(%{{.*}} : tensor<8xi16>) -> tensor<8xi16>
// CHECK: %[[BIN_2:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vor>} ins(%[[BIN]], %[[BIN_1]] : tensor<8xi16>, tensor<8xi16>) outs(%{{.*}} : tensor<8xi16>) -> tensor<8xi16>
// CHECK: %[[BITCAST_2:.*]] = hfusion.bitcast ins(%[[BIN_2]] : tensor<8xi16>) outs(%{{.*}} : tensor<8xbf16>) -> tensor<8xbf16>
// CHECK: return %[[BITCAST_2]] : tensor<8xbf16>
func.func @test_NormalizeNearbyint_hfusion_elemwise_unary_bf16(%arg0: tensor<8xbf16>) -> tensor<8xbf16> {
  %0 = tensor.empty() : tensor<8xbf16>
  %1 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<nearbyint>} ins(%arg0 : tensor<8xbf16>) outs(%0 : tensor<8xbf16>) -> tensor<8xbf16>
  return %1 : tensor<8xbf16>
}
