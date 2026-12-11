// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend910B4 --hfusion-normalize-ops %s -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @test_linalg_ceil_to_hfusion_cast_f32
// CHECK-SAME: (%[[arg0:.*]]: tensor<8xf32>)
// CHECK: %[[DST:.*]] = tensor.empty() : tensor<8xf32>
// CHECK: %[[RES:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<ceil>} ins(%[[arg0]] : tensor<8xf32>) outs(%[[DST]] : tensor<8xf32>) -> tensor<8xf32>
// CHECK-NEXT: return %[[RES]]
func.func @test_linalg_ceil_to_hfusion_cast_f32(%src: tensor<8xf32>) -> tensor<8xf32> {
    %dst = tensor.empty() : tensor<8xf32>
    %res = linalg.elemwise_unary {fun = #linalg.unary_fn<ceil>} ins(%src : tensor<8xf32>) outs(%dst : tensor<8xf32>) -> tensor<8xf32>
   return %res : tensor<8xf32>
}

// -----

// CHECK-LABEL: func.func @test_linalg_ceil_to_hfusion_cast_f16
// CHECK-SAME: (%[[arg0:.*]]: tensor<8xf16>)
// CHECK: %[[DST0:.*]] = tensor.empty() : tensor<8xf16>
// CHECK: %[[DST1:.*]] = tensor.empty() : tensor<8xf32>
// CHECK: %[[RES0:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%[[arg0]] : tensor<8xf16>) outs(%[[DST1]] : tensor<8xf32>) -> tensor<8xf32>
// CHECK: %[[DST2:.*]] = tensor.empty() : tensor<8xf32>
// CHECK: %[[RES1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<ceil>} ins(%[[RES0]] : tensor<8xf32>) outs(%[[DST2]] : tensor<8xf32>) -> tensor<8xf32>
// CHECK: %[[RES2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<ceil>} ins(%[[RES1]] : tensor<8xf32>) outs(%[[DST0]] : tensor<8xf16>) -> tensor<8xf16>
// CHECK-NEXT: return %[[RES2]]
func.func @test_linalg_ceil_to_hfusion_cast_f16(%src: tensor<8xf16>) -> tensor<8xf16> {
    %dst = tensor.empty() : tensor<8xf16>
    %res = linalg.elemwise_unary {fun = #linalg.unary_fn<ceil>} ins(%src : tensor<8xf16>) outs(%dst : tensor<8xf16>) -> tensor<8xf16>
   return %res : tensor<8xf16>
}

// -----

// CHECK-LABEL: func.func @test_linalg_ceil_to_hfusion_cast_bf16
// CHECK-SAME: (%[[arg0:.*]]: tensor<8xbf16>)
// CHECK: %[[DST0:.*]] = tensor.empty() : tensor<8xbf16>
// CHECK: %[[DST1:.*]] = tensor.empty() : tensor<8xf32>
// CHECK: %[[RES0:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%[[arg0]] : tensor<8xbf16>) outs(%[[DST1]] : tensor<8xf32>) -> tensor<8xf32>
// CHECK: %[[DST2:.*]] = tensor.empty() : tensor<8xf32>
// CHECK: %[[RES1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<ceil>} ins(%[[RES0]] : tensor<8xf32>) outs(%[[DST2]] : tensor<8xf32>) -> tensor<8xf32>
// CHECK: %[[RES2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<ceil>} ins(%[[RES1]] : tensor<8xf32>) outs(%[[DST0]] : tensor<8xbf16>) -> tensor<8xbf16>
// CHECK-NEXT: return %[[RES2]]
func.func @test_linalg_ceil_to_hfusion_cast_bf16(%src: tensor<8xbf16>) -> tensor<8xbf16> {
    %dst = tensor.empty() : tensor<8xbf16>
    %res = linalg.elemwise_unary {fun = #linalg.unary_fn<ceil>} ins(%src : tensor<8xbf16>) outs(%dst : tensor<8xbf16>) -> tensor<8xbf16>
   return %res : tensor<8xbf16>
}

// -----

// CHECK-LABEL: func.func @test_linalg_floor_to_hfusion_cast_f32
// CHECK-SAME: (%[[arg0:.*]]: tensor<8xf32>)
// CHECK: %[[DST:.*]] = tensor.empty() : tensor<8xf32>
// CHECK: %[[RES:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<floor>} ins(%[[arg0]] : tensor<8xf32>) outs(%[[DST]] : tensor<8xf32>) -> tensor<8xf32>
// CHECK-NEXT: return %[[RES]]
func.func @test_linalg_floor_to_hfusion_cast_f32(%src: tensor<8xf32>) -> tensor<8xf32> {
    %dst = tensor.empty() : tensor<8xf32>
    %res = linalg.elemwise_unary {fun = #linalg.unary_fn<floor>} ins(%src : tensor<8xf32>) outs(%dst : tensor<8xf32>) -> tensor<8xf32>
   return %res : tensor<8xf32>
}

// -----

// CHECK-LABEL: func.func @test_linalg_floor_to_hfusion_cast_f16
// CHECK-SAME: (%[[arg0:.*]]: tensor<8xf16>)
// CHECK: %[[DST0:.*]] = tensor.empty() : tensor<8xf16>
// CHECK: %[[DST1:.*]] = tensor.empty() : tensor<8xf32>
// CHECK: %[[RES0:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%[[arg0]] : tensor<8xf16>) outs(%[[DST1]] : tensor<8xf32>) -> tensor<8xf32>
// CHECK: %[[DST2:.*]] = tensor.empty() : tensor<8xf32>
// CHECK: %[[RES1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<floor>} ins(%[[RES0]] : tensor<8xf32>) outs(%[[DST2]] : tensor<8xf32>) -> tensor<8xf32>
// CHECK: %[[RES2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<floor>} ins(%[[RES1]] : tensor<8xf32>) outs(%[[DST0]] : tensor<8xf16>) -> tensor<8xf16>
// CHECK-NEXT: return %[[RES2]]
func.func @test_linalg_floor_to_hfusion_cast_f16(%src: tensor<8xf16>) -> tensor<8xf16> {
    %dst = tensor.empty() : tensor<8xf16>
    %res = linalg.elemwise_unary {fun = #linalg.unary_fn<floor>} ins(%src : tensor<8xf16>) outs(%dst : tensor<8xf16>) -> tensor<8xf16>
   return %res : tensor<8xf16>
}

// -----

// CHECK-LABEL: func.func @test_linalg_floor_to_hfusion_cast_bf16
// CHECK-SAME: (%[[arg0:.*]]: tensor<8xbf16>)
// CHECK: %[[DST0:.*]] = tensor.empty() : tensor<8xbf16>
// CHECK: %[[DST1:.*]] = tensor.empty() : tensor<8xf32>
// CHECK: %[[RES0:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%[[arg0]] : tensor<8xbf16>) outs(%[[DST1]] : tensor<8xf32>) -> tensor<8xf32>
// CHECK: %[[DST2:.*]] = tensor.empty() : tensor<8xf32>
// CHECK: %[[RES1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<floor>} ins(%[[RES0]] : tensor<8xf32>) outs(%[[DST2]] : tensor<8xf32>) -> tensor<8xf32>
// CHECK: %[[RES2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<floor>} ins(%[[RES1]] : tensor<8xf32>) outs(%[[DST0]] : tensor<8xbf16>) -> tensor<8xbf16>
// CHECK-NEXT: return %[[RES2]]
func.func @test_linalg_floor_to_hfusion_cast_bf16(%src: tensor<8xbf16>) -> tensor<8xbf16> {
    %dst = tensor.empty() : tensor<8xbf16>
    %res = linalg.elemwise_unary {fun = #linalg.unary_fn<floor>} ins(%src : tensor<8xbf16>) outs(%dst : tensor<8xbf16>) -> tensor<8xbf16>
   return %res : tensor<8xbf16>
}
