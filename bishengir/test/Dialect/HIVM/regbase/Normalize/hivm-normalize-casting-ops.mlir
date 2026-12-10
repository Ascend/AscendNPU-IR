// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 --hivm-normalize-ops %s -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @preserve_saturation_broadcast_true
// CHECK: %[[CAST:.*]] = hivm.hir.vcast {{.*}}enable_saturate = true
// CHECK-SAME: -> tensor<1x16xf16>
// CHECK: hivm.hir.vbrc ins(%[[CAST]] : tensor<1x16xf16>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @preserve_saturation_broadcast_true(%src: tensor<1x16xf32>) -> tensor<16x16xf16> {
    %e = tensor.empty() : tensor<16x16xf32>
    %x = hivm.hir.vbrc ins(%src : tensor<1x16xf32>) outs(%e : tensor<16x16xf32>) broadcast_dims = [0] -> tensor<16x16xf32>
    %init = tensor.empty() : tensor<16x16xf16>
    %r = hivm.hir.vcast {enable_saturate = true} ins(%x : tensor<16x16xf32>) outs(%init : tensor<16x16xf16>) round_mode = <trunc> -> tensor<16x16xf16>
    return %r : tensor<16x16xf16>
  }
}

// -----

// CHECK-LABEL: func.func @preserve_saturation_fill_true
// CHECK: %[[CAST:.*]] = hivm.hir.vcast {{.*}}enable_saturate = true
// CHECK-SAME: -> tensor<1xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @preserve_saturation_fill_true(%src: f32) -> tensor<16xf16> {
    %e = tensor.empty() : tensor<16xf32>
    %x = hivm.hir.vbrc ins(%src : f32) outs(%e : tensor<16xf32>) -> tensor<16xf32>
    %init = tensor.empty() : tensor<16xf16>
    %r = hivm.hir.vcast {enable_saturate = true} ins(%x : tensor<16xf32>) outs(%init : tensor<16xf16>) round_mode = <trunc> -> tensor<16xf16>
    return %r : tensor<16xf16>
  }
}

// -----

// CHECK-LABEL: func.func @preserve_saturation_scalar_default_true
// CHECK: %[[CAST:.*]] = hivm.hir.vcast {{.*}}enable_saturate = true
// CHECK-SAME: -> tensor<1xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @preserve_saturation_scalar_default_true(%src: tensor<f32>) -> tensor<f16> {

    %init = tensor.empty() : tensor<f16>
    %r = hivm.hir.vcast {enable_saturate = true} ins(%src : tensor<f32>) outs(%init : tensor<f16>) round_mode = <rint> -> tensor<f16>
    return %r : tensor<f16>
  }
}

// -----

// CHECK-LABEL: func.func @preserve_saturation_scalar_rtz_true
// CHECK: %[[CAST:.*]] = hivm.hir.vcast {{.*}}enable_saturate = true
// CHECK-SAME: -> tensor<1xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @preserve_saturation_scalar_rtz_true(%src: tensor<f32>) -> tensor<f16> {

    %init = tensor.empty() : tensor<f16>
    %r = hivm.hir.vcast {enable_saturate = true} ins(%src : tensor<f32>) outs(%init : tensor<f16>) round_mode = <trunc> -> tensor<f16>
    return %r : tensor<f16>
  }
}

// -----

// CHECK-LABEL: func.func @preserve_saturation_decompose_true
// CHECK: hivm.hir.vcast
// CHECK-NOT: enable_saturate = true
// CHECK-SAME: -> tensor<16xf32>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast {{.*}}enable_saturate = true
// CHECK-SAME: -> tensor<16xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @preserve_saturation_decompose_true(%src: tensor<16xi64>) -> tensor<16xf16> {

    %init = tensor.empty() : tensor<16xf16>
    %r = hivm.hir.vcast {enable_saturate = true} ins(%src : tensor<16xi64>) outs(%init : tensor<16xf16>) round_mode = <trunc> -> tensor<16xf16>
    return %r : tensor<16xf16>
  }
}

// -----

// CHECK-LABEL: func.func @preserve_saturation_broadcast_false
// CHECK: %[[CAST:.*]] = hivm.hir.vcast
// CHECK-NOT: enable_saturate = true
// CHECK-SAME: -> tensor<1x16xf16>
// CHECK: hivm.hir.vbrc ins(%[[CAST]] : tensor<1x16xf16>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @preserve_saturation_broadcast_false(%src: tensor<1x16xf32>) -> tensor<16x16xf16> {
    %e = tensor.empty() : tensor<16x16xf32>
    %x = hivm.hir.vbrc ins(%src : tensor<1x16xf32>) outs(%e : tensor<16x16xf32>) broadcast_dims = [0] -> tensor<16x16xf32>
    %init = tensor.empty() : tensor<16x16xf16>
    %r = hivm.hir.vcast {enable_saturate = false} ins(%x : tensor<16x16xf32>) outs(%init : tensor<16x16xf16>) round_mode = <trunc> -> tensor<16x16xf16>
    return %r : tensor<16x16xf16>
  }
}

// -----

// CHECK-LABEL: func.func @preserve_saturation_fill_false
// CHECK: %[[CAST:.*]] = hivm.hir.vcast
// CHECK-NOT: enable_saturate = true
// CHECK-SAME: -> tensor<1xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @preserve_saturation_fill_false(%src: f32) -> tensor<16xf16> {
    %e = tensor.empty() : tensor<16xf32>
    %x = hivm.hir.vbrc ins(%src : f32) outs(%e : tensor<16xf32>) -> tensor<16xf32>
    %init = tensor.empty() : tensor<16xf16>
    %r = hivm.hir.vcast {enable_saturate = false} ins(%x : tensor<16xf32>) outs(%init : tensor<16xf16>) round_mode = <trunc> -> tensor<16xf16>
    return %r : tensor<16xf16>
  }
}

// -----

// CHECK-LABEL: func.func @preserve_saturation_scalar_default_false
// CHECK: %[[CAST:.*]] = hivm.hir.vcast
// CHECK-NOT: enable_saturate = true
// CHECK-SAME: -> tensor<1xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @preserve_saturation_scalar_default_false(%src: tensor<f32>) -> tensor<f16> {

    %init = tensor.empty() : tensor<f16>
    %r = hivm.hir.vcast {enable_saturate = false} ins(%src : tensor<f32>) outs(%init : tensor<f16>) round_mode = <rint> -> tensor<f16>
    return %r : tensor<f16>
  }
}

// -----

// CHECK-LABEL: func.func @preserve_saturation_scalar_rtz_false
// CHECK: %[[CAST:.*]] = hivm.hir.vcast
// CHECK-NOT: enable_saturate = true
// CHECK-SAME: -> tensor<1xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @preserve_saturation_scalar_rtz_false(%src: tensor<f32>) -> tensor<f16> {

    %init = tensor.empty() : tensor<f16>
    %r = hivm.hir.vcast {enable_saturate = false} ins(%src : tensor<f32>) outs(%init : tensor<f16>) round_mode = <trunc> -> tensor<f16>
    return %r : tensor<f16>
  }
}

// -----

// CHECK-LABEL: func.func @preserve_saturation_decompose_false
// CHECK: hivm.hir.vcast
// CHECK-NOT: enable_saturate = true
// CHECK-SAME: -> tensor<16xf32>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast
// CHECK-NOT: enable_saturate = true
// CHECK-SAME: -> tensor<16xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @preserve_saturation_decompose_false(%src: tensor<16xi64>) -> tensor<16xf16> {

    %init = tensor.empty() : tensor<16xf16>
    %r = hivm.hir.vcast {enable_saturate = false} ins(%src : tensor<16xi64>) outs(%init : tensor<16xf16>) round_mode = <trunc> -> tensor<16xf16>
    return %r : tensor<16xf16>
  }
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCastLowering_cast_f32_to_i1
// CHECK-SAME: (%[[ARG0:.*]]: tensor<2x256x12x257xf32>) -> tensor<2x256x12x257xi1>
// CHECK-DAG: %[[C0:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<2x256x12x257xf32>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[C0]] : f32) outs(%[[EMPTY1]] : tensor<2x256x12x257xf32>) -> tensor<2x256x12x257xf32>
// CHECK: %[[EMPTY2:.*]] = tensor.empty() : tensor<2x256x12x257xi1>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[ARG0]], %[[BRC]] : tensor<2x256x12x257xf32>, tensor<2x256x12x257xf32>) outs(%[[EMPTY2]] : tensor<2x256x12x257xi1>) compare_mode = <ne> -> tensor<2x256x12x257xi1>
// CHECK: return %[[CMP]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @test_NormalizeCastLowering_cast_f32_to_i1(%arg0: tensor<2x256x12x257xf32>) -> tensor<2x256x12x257xi1> {
    %0 = tensor.empty() : tensor<2x256x12x257xi1>
    %1 = hivm.hir.vcast ins(%arg0 : tensor<2x256x12x257xf32>) outs(%0 : tensor<2x256x12x257xi1>)
        round_mode = <trunc> -> tensor<2x256x12x257xi1>
    return %1 : tensor<2x256x12x257xi1>
  }
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCastLowering_cast_i16_to_i1
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi16>) -> tensor<8xi1>
// CHECK: %[[C0:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[EMPTY0:.*]] = tensor.empty() : tensor<8xf16>
// CHECK: %[[CAST0:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<8xi16>) outs(%[[EMPTY0]] : tensor<8xf16>) -> tensor<8xf16>
// CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<8xf16>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[C0]] : f16) outs(%[[EMPTY1]] : tensor<8xf16>) -> tensor<8xf16>
// CHECK: %[[EMPTY2:.*]] = tensor.empty() : tensor<8xi1>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[CAST0]], %[[BRC]] : tensor<8xf16>, tensor<8xf16>) outs(%[[EMPTY2]] : tensor<8xi1>) compare_mode = <ne> -> tensor<8xi1>
// CHECK: return %[[CMP]]
  func.func @test_NormalizeCastLowering_cast_i16_to_i1(%arg0: tensor<8xi16>) -> tensor<8xi1> {
    %0 = tensor.empty() : tensor<8xi1>
    %1 = hivm.hir.vcast ins(%arg0 : tensor<8xi16>) outs(%0 : tensor<8xi1>)
        round_mode = <rint> -> tensor<8xi1>
    return %1 : tensor<8xi1>
  }

// -----

// CHECK-LABEL: func.func @test_NormalizeCastLowering_cast_f32_to_i16(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<4x4xi32>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<4x4xf32>) outs(%[[EMPTY]] : tensor<4x4xi32>) round_mode = <truncwithoverflow> -> tensor<4x4xi32>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<4x4xi16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%[[CAST]] : tensor<4x4xi32>) outs(%[[EMPTY_1]] : tensor<4x4xi16>) round_mode = <trunc> -> tensor<4x4xi16>
// CHECK: annotation.mark %[[CAST_1]] {overflow_mode = "trunc"} : tensor<4x4xi16>
// CHECK: annotation.mark %[[CAST_1]] : tensor<4x4xi16>
// CHECK: return %[[CAST_1]] : tensor<4x4xi16>
func.func @test_NormalizeCastLowering_cast_f32_to_i16(%arg0: tensor<4x4xf32>) -> tensor<4x4xi16> {
  %0 = tensor.empty() : tensor<4x4xi16>
  %1 = hivm.hir.vcast ins(%arg0 : tensor<4x4xf32>) outs(%0 : tensor<4x4xi16>)
      round_mode = <trunc> -> tensor<4x4xi16>
  annotation.mark %1 {overflow_mode = "trunc"} : tensor<4x4xi16>
  return %1 : tensor<4x4xi16>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCastLowering_cast_i64_to_f16
// CHECK-SAME: (%[[ARG0:.*]]: tensor<23xi64>) -> tensor<23xf16>
// CHECK: %[[EMPTY0:.*]] = tensor.empty() : tensor<23xf32>
// CHECK: %[[CAST0:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<23xi64>) outs(%[[EMPTY0]] : tensor<23xf32>) -> tensor<23xf32>
// CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<23xf16>
// CHECK: %[[CAST1:.*]] = hivm.hir.vcast ins(%[[CAST0]] : tensor<23xf32>) outs(%[[EMPTY1]] : tensor<23xf16>) -> tensor<23xf16>
// CHECK: return %[[CAST1]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @test_NormalizeCastLowering_cast_i64_to_f16(%arg0: tensor<23xi64>) -> tensor<23xf16> {
    %0 = tensor.empty() : tensor<23xf16>
    %1 = hivm.hir.vcast ins(%arg0 : tensor<23xi64>) outs(%0 : tensor<23xf16>)
        round_mode = <trunc> -> tensor<23xf16>
    return %1 : tensor<23xf16>
  }
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCastLowering_cast_i8_to_bf16
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x4xi8>) -> tensor<4x4xbf16>
// CHECK: %[[EMPTY0:.*]] = tensor.empty() : tensor<4x4xf16>
// CHECK: %[[CAST0:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<4x4xi8>) outs(%[[EMPTY0]] : tensor<4x4xf16>) -> tensor<4x4xf16>
// CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<4x4xf32>
// CHECK: %[[CAST1:.*]] = hivm.hir.vcast ins(%[[CAST0]] : tensor<4x4xf16>) outs(%[[EMPTY1]] : tensor<4x4xf32>) -> tensor<4x4xf32>
// CHECK: %[[EMPTY2:.*]] = tensor.empty() : tensor<4x4xbf16>
// CHECK: %[[CAST2:.*]] = hivm.hir.vcast ins(%[[CAST1]] : tensor<4x4xf32>) outs(%[[EMPTY2]] : tensor<4x4xbf16>) -> tensor<4x4xbf16>
// CHECK: return %[[CAST2]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @test_NormalizeCastLowering_cast_i8_to_bf16(%arg0: tensor<4x4xi8>) -> tensor<4x4xbf16> {
    %0 = tensor.empty() : tensor<4x4xbf16>
    %1 = hivm.hir.vcast ins(%arg0 : tensor<4x4xi8>) outs(%0 : tensor<4x4xbf16>)
        round_mode = <rint> -> tensor<4x4xbf16>
    return %1 : tensor<4x4xbf16>
  }
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCastLowering_i1_cast_i64
// CHECK-SAME: (%[[ARG0:.*]]: tensor<200x200xi1>) -> tensor<200x200xi64>
// CHECK: %[[EMPTY0:.*]] = tensor.empty() : tensor<200x200xf32>
// CHECK: %[[CAST0:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<200x200xi1>) outs(%[[EMPTY0]] : tensor<200x200xf32>) -> tensor<200x200xf32>
// CHECK: %[[EMPTY2:.*]] = tensor.empty() : tensor<200x200xi64>
// CHECK: %[[CAST2:.*]] = hivm.hir.vcast ins(%[[CAST0]] : tensor<200x200xf32>) outs(%[[EMPTY2]] : tensor<200x200xi64>) round_mode = <trunc> -> tensor<200x200xi64>
// CHECK: return %[[CAST2]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @test_NormalizeCastLowering_i1_cast_i64(%arg0: tensor<200x200xi1>) -> tensor<200x200xi64> {
    %0 = tensor.empty() : tensor<200x200xi64>
    %1 = hivm.hir.vcast ins(%arg0 : tensor<200x200xi1>) outs(%0 : tensor<200x200xi64>)
        round_mode = <rint> -> tensor<200x200xi64>
    return %1 : tensor<200x200xi64>
  }
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCastLowering_cast_i8_to_f32
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x4xi8>) -> tensor<4x4xf32>
// CHECK: %[[EMPTY0:.*]] = tensor.empty() : tensor<4x4xf16>
// CHECK: %[[CAST0:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<4x4xi8>) outs(%[[EMPTY0]] : tensor<4x4xf16>) -> tensor<4x4xf16>
// CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<4x4xf32>
// CHECK: %[[CAST1:.*]] = hivm.hir.vcast ins(%[[CAST0]] : tensor<4x4xf16>) outs(%[[EMPTY1]] : tensor<4x4xf32>) -> tensor<4x4xf32>
// CHECK: return %[[CAST1]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @test_NormalizeCastLowering_cast_i8_to_f32(%arg0: tensor<4x4xi8>) -> tensor<4x4xf32> {
    %0 = tensor.empty() : tensor<4x4xf32>
    %1 = hivm.hir.vcast ins(%arg0 : tensor<4x4xi8>) outs(%0 : tensor<4x4xf32>)
        round_mode = <trunc> -> tensor<4x4xf32>
    return %1 : tensor<4x4xf32>
  }
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCastLowering_i64_cast_i1
// CHECK-SAME: (%[[ARG0:.*]]: tensor<20x20xi64>) -> tensor<20x20xi1>
// CHECK: %[[C0:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[EMPTY0:.*]] = tensor.empty() : tensor<20x20xf32>
// CHECK: %[[CAST0:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<20x20xi64>) outs(%[[EMPTY0]] : tensor<20x20xf32>) -> tensor<20x20xf32>
// CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<20x20xf32>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[C0]] : f32) outs(%[[EMPTY1]] : tensor<20x20xf32>) -> tensor<20x20xf32>
// CHECK: %[[EMPTY2:.*]] = tensor.empty() : tensor<20x20xi1>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[CAST0]], %[[BRC]] : tensor<20x20xf32>, tensor<20x20xf32>) outs(%[[EMPTY2]] : tensor<20x20xi1>) compare_mode = <ne> -> tensor<20x20xi1>
// CHECK: return %[[CMP]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @test_NormalizeCastLowering_i64_cast_i1(%arg0: tensor<20x20xi64>) -> tensor<20x20xi1> {
    %0 = tensor.empty() : tensor<20x20xi1>
    %1 = hivm.hir.vcast ins(%arg0 : tensor<20x20xi64>) outs(%0 : tensor<20x20xi1>)
        round_mode = <rint> -> tensor<20x20xi1>
    return %1 : tensor<20x20xi1>
  }
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCastLowering_i32_cast_i1
// CHECK-SAME: (%[[ARG0:.*]]: tensor<8xi32>) -> tensor<8xi1>
// CHECK: %[[C0:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[EMPTY0:.*]] = tensor.empty() : tensor<8xf32>
// CHECK: %[[CAST0:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<8xi32>) outs(%[[EMPTY0]] : tensor<8xf32>) -> tensor<8xf32>
// CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<8xf32>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[C0]] : f32) outs(%[[EMPTY1]] : tensor<8xf32>) -> tensor<8xf32>
// CHECK: %[[EMPTY2:.*]] = tensor.empty() : tensor<8xi1>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[CAST0]], %[[BRC]] : tensor<8xf32>, tensor<8xf32>) outs(%[[EMPTY2]] : tensor<8xi1>) compare_mode = <ne> -> tensor<8xi1>
// CHECK: return %[[CMP]]
  func.func @test_NormalizeCastLowering_i32_cast_i1(%arg0: tensor<8xi32>) -> tensor<8xi1> {
    %0 = tensor.empty() : tensor<8xi1>
    %1 = hivm.hir.vcast ins(%arg0 : tensor<8xi32>) outs(%0 : tensor<8xi1>)
        round_mode = <rint> -> tensor<8xi1>
    return %1 : tensor<8xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCastLowering_cast_i64_to_i16_with_overflow_mode
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16xi64>) -> tensor<16xi16>
// CHECK: %[[EMPTY0:.*]] = tensor.empty() : tensor<16xf32>
// CHECK: %[[CAST0:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<16xi64>) outs(%[[EMPTY0]] : tensor<16xf32>) round_mode = <trunc> -> tensor<16xf32>
// CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<16xf16>
// CHECK: %[[CAST1:.*]] = hivm.hir.vcast ins(%[[CAST0]] : tensor<16xf32>) outs(%[[EMPTY1]] : tensor<16xf16>) round_mode = <trunc> -> tensor<16xf16>
// CHECK: %[[EMPTY2:.*]] = tensor.empty() : tensor<16xi16>
// CHECK: %[[CAST2:.*]] = hivm.hir.vcast {enable_saturate = true} ins(%[[CAST1]] : tensor<16xf16>) outs(%[[EMPTY2]] : tensor<16xi16>) round_mode = <trunc> -> tensor<16xi16>
// CHECK: return %[[CAST2]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @test_NormalizeCastLowering_cast_i64_to_i16_with_overflow_mode(%arg0: tensor<16xi64>) -> tensor<16xi16> {
    %0 = tensor.empty() : tensor<16xi16>
    %1 = hivm.hir.vcast ins(%arg0 : tensor<16xi64>) outs(%0 : tensor<16xi16>)
        round_mode = <rint> -> tensor<16xi16>
    annotation.mark %1 {overflow_mode = "saturate"} : tensor<16xi16>
    return %1 : tensor<16xi16>
  }
}

// -----

// CHECK-LABEL: func.func @test_NormalizefillCastToTensorBrc_opt_cast_IToF_fill(
// CHECK: %[[CST:.*]] = arith.constant dense<1> : tensor<1xi32>
// CHECK: %[[EMPTY0:.*]] = tensor.empty() : tensor<1xf32>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%[[CST]] : tensor<1xi32>) outs(%[[EMPTY0]] : tensor<1xf32>) -> tensor<1xf32>
// CHECK: %[[EXTRACT:.*]] = tensor.extract %[[CAST]][%{{.*}}] : tensor<1xf32>
// CHECK: %[[EMPTY2:.*]] = tensor.empty() : tensor<24x32xf32>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[EXTRACT]] : f32) outs(%[[EMPTY2]] : tensor<24x32xf32>) -> tensor<24x32xf32>
// CHECK: return %[[BRC]] : tensor<24x32xf32>
func.func @test_NormalizefillCastToTensorBrc_opt_cast_IToF_fill(%arg0: tensor<24x32xi32>) -> tensor<24x32xf32> {
  %c1_i32 = arith.constant 1 : i32
  %0 = hivm.hir.vbrc ins(%c1_i32 : i32) outs(%arg0 : tensor<24x32xi32>) -> tensor<24x32xi32>
  %1 = tensor.empty() : tensor<24x32xf32>
  %2 = hivm.hir.vcast ins(%0 : tensor<24x32xi32>) outs(%1 : tensor<24x32xf32>) -> tensor<24x32xf32>
  return %2 : tensor<24x32xf32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizefillCastToTensorBrc_opt_cast_FToI_fill_rint(
// CHECK: %[[CST:.*]] = arith.constant 0 : index
// CHECK: %[[CST_1:.*]] = arith.constant 1.500000e+00 : f32
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<f32>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[CST_1]] : f32) outs(%[[EMPTY]] : tensor<f32>) -> tensor<f32>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<i32>
// CHECK: %[[EXTRACTED:.*]] = tensor.extract %[[BRC]][] : tensor<f32>
// CHECK: %[[FROM:.*]] = tensor.from_elements %[[EXTRACTED]] : tensor<1xf32>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<1xi32>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%[[FROM]] : tensor<1xf32>) outs(%[[EMPTY_2]] : tensor<1xi32>) round_mode = <ceil> -> tensor<1xi32>
// CHECK: %[[EXTRACTED_1:.*]] = tensor.extract %[[CAST]][%[[CST]]] : tensor<1xi32>
// CHECK: %[[INSERTED:.*]] = tensor.insert %[[EXTRACTED_1]] into %[[EMPTY_1]][] : tensor<i32>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<24x32xi32>
// CHECK: %[[EXTRACTED_2:.*]] = tensor.extract %[[INSERTED]][] : tensor<i32>
// CHECK: %[[BRC_1:.*]] = hivm.hir.vbrc ins(%[[EXTRACTED_2]] : i32) outs(%[[EMPTY_3]] : tensor<24x32xi32>) -> tensor<24x32xi32>
// CHECK: return %[[BRC_1]] : tensor<24x32xi32>
func.func @test_NormalizefillCastToTensorBrc_opt_cast_FToI_fill_rint(%arg0: tensor<24x32xf32>) -> tensor<24x32xi32> {
  %c1_f32 = arith.constant 1.5 : f32
  %0 = hivm.hir.vbrc ins(%c1_f32 : f32) outs(%arg0 : tensor<24x32xf32>) -> tensor<24x32xf32>
  %1 = tensor.empty() : tensor<24x32xi32>
  %2 = hivm.hir.vcast ins(%0 : tensor<24x32xf32>) outs(%1 : tensor<24x32xi32>) round_mode = <ceil> -> tensor<24x32xi32>
  return %2 : tensor<24x32xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeBrcCast_opt_cast_FToI_brc
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1x32xf32>, %[[ARG1:.*]]: tensor<24x32xf32>)
// CHECK: %[[EMPTY0:.*]] = tensor.empty() : tensor<1x32xi32>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<1x32xf32>) outs(%[[EMPTY0]] : tensor<1x32xi32>) round_mode = <trunc> -> tensor<1x32xi32>
// CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<24x32xi32>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[CAST]] : tensor<1x32xi32>) outs(%[[EMPTY1]] : tensor<24x32xi32>) broadcast_dims = [0] -> tensor<24x32xi32>
// CHECK: return %[[BRC]] : tensor<24x32xi32>
func.func @test_NormalizeBrcCast_opt_cast_FToI_brc(%arg0: tensor<1x32xf32>, %arg1: tensor<24x32xf32>) -> tensor<24x32xi32> {
  %0 = hivm.hir.vbrc ins(%arg0 : tensor<1x32xf32>) outs(%arg1 : tensor<24x32xf32>) broadcast_dims = [0] -> tensor<24x32xf32>
  %1 = tensor.empty() : tensor<24x32xi32>
  %2 = hivm.hir.vcast ins(%0 : tensor<24x32xf32>) outs(%1 : tensor<24x32xi32>) round_mode = <trunc> -> tensor<24x32xi32>
  return %2 : tensor<24x32xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeAnyToF32UnaryRecOp_f16
// CHECK-SAME: (%[[ARG0:.*]]: tensor<5x1xf16>) -> tensor<5x1xf16>
// CHECK: %[[EMPTY0:.*]] = tensor.empty() : tensor<5x1xf32>
// CHECK: %[[CAST0:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<5x1xf16>) outs(%[[EMPTY0]] : tensor<5x1xf32>) -> tensor<5x1xf32>
// CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<5x1xf32>
// CHECK: %[[REC:.*]] = hivm.hir.vrec ins(%[[CAST0]] : tensor<5x1xf32>) outs(%[[EMPTY1]] : tensor<5x1xf32>) -> tensor<5x1xf32>
// CHECK: %[[EMPTY2:.*]] = tensor.empty() : tensor<5x1xf16>
// CHECK: %[[CAST1:.*]] = hivm.hir.vcast ins(%[[REC]] : tensor<5x1xf32>) outs(%[[EMPTY2]] : tensor<5x1xf16>) -> tensor<5x1xf16>
// CHECK: return %[[CAST1]] : tensor<5x1xf16>
func.func @test_NormalizeAnyToF32UnaryRecOp_f16(%arg0: tensor<5x1xf16>) -> tensor<5x1xf16> {
  %0 = tensor.empty() : tensor<5x1xf16>
  %1 = hivm.hir.vrec ins(%arg0 : tensor<5x1xf16>) outs(%0 : tensor<5x1xf16>) -> tensor<5x1xf16>
  return %1 : tensor<5x1xf16>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeScalarExtension_scalar_bf16_to_f32
// CHECK-SAME: (%[[ARG0:.*]]: bf16) -> f32
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[FROM:.*]] = tensor.from_elements %[[ARG0]] : tensor<1xbf16>
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<1xf32>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%[[FROM]] : tensor<1xbf16>) outs(%[[EMPTY]] : tensor<1xf32>) -> tensor<1xf32>
// CHECK: %[[EXTRACT:.*]] = tensor.extract %[[CAST]][%[[C0]]] : tensor<1xf32>
// CHECK: return %[[EXTRACT]] : f32
func.func @test_NormalizeScalarExtension_scalar_bf16_to_f32(%arg0: bf16) -> f32 {
  %0 = arith.extf %arg0 : bf16 to f32
  return %0 : f32
}

// -----

// CHECK-LABEL: func.func @test_NormalizeScalarCast_rank0_f32_to_bf16
// CHECK-SAME: (%[[ARG0:.*]]: tensor<f32>) -> tensor<bf16>
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[EMPTY0:.*]] = tensor.empty() : tensor<bf16>
// CHECK: %[[EXTRACT0:.*]] = tensor.extract %[[ARG0]][] : tensor<f32>
// CHECK: %[[FROM:.*]] = tensor.from_elements %[[EXTRACT0]] : tensor<1xf32>
// CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<1xbf16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%[[FROM]] : tensor<1xf32>) outs(%[[EMPTY1]] : tensor<1xbf16>) -> tensor<1xbf16>
// CHECK: %[[EXTRACT1:.*]] = tensor.extract %[[CAST]][%[[C0]]] : tensor<1xbf16>
// CHECK: %[[INSERT:.*]] = tensor.insert %[[EXTRACT1]] into %[[EMPTY0]][] : tensor<bf16>
// CHECK: return %[[INSERT]] : tensor<bf16>
  func.func @test_NormalizeScalarCast_rank0_f32_to_bf16(%arg0: tensor<f32>) -> tensor<bf16> {
    %0 = tensor.empty() : tensor<bf16>
    %1 = hivm.hir.vcast ins(%arg0 : tensor<f32>) outs(%0 : tensor<bf16>) -> tensor<bf16>
    return %1 : tensor<bf16>
  }
