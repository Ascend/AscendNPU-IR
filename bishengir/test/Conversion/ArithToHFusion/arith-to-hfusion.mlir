// RUN: bishengir-opt -convert-arith-to-hfusion %s -split-input-file -verify-diagnostics | FileCheck %s
// RUN: bishengir-opt -convert-arith-to-hfusion -linalg-generalize-named-ops %s -split-input-file | FileCheck %s --check-prefix=BODY

// CHECK-LABEL: func.func @test_addf
func.func @test_addf(%arg0 : tensor<6x6xf32>, %arg1 : tensor<6x6xf32>) -> tensor<6x6xf32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
  %ret = arith.addf %arg0, %arg1 : tensor<6x6xf32>
  return %ret : tensor<6x6xf32>
}

// -----

// CHECK-LABEL: func.func @test_regbase_truncf_f64_to_f32
// CHECK: %[[EMPTY:.*]] = tensor.empty()
// CHECK: hfusion.cast {{.*}}ins(%{{.*}} : tensor<6xf64>) outs(%[[EMPTY]] : tensor<6xf32>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @test_regbase_truncf_f64_to_f32(%arg0 : tensor<6xf64>) -> tensor<6xf32> {
    %ret = arith.truncf %arg0 : tensor<6xf64> to tensor<6xf32>
    return %ret : tensor<6xf32>
  }
}

// -----

// CHECK-LABEL: func.func @test_addi
func.func @test_addi(%arg0 : tensor<6x6xi32>, %arg1 : tensor<6x6xi32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
  %ret = arith.addi %arg0, %arg1 : tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_subf
func.func @test_subf(%arg0 : tensor<6x6xf32>, %arg1 : tensor<6x6xf32>) -> tensor<6x6xf32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
  %ret = arith.subf %arg0, %arg1 : tensor<6x6xf32>
  return %ret : tensor<6x6xf32>
}

// -----

// CHECK-LABEL: func.func @test_subi
func.func @test_subi(%arg0 : tensor<6x6xi32>, %arg1 : tensor<6x6xi32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
  %ret = arith.subi %arg0, %arg1 : tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_mulf
func.func @test_mulf(%arg0 : tensor<6x6xf32>, %arg1 : tensor<6x6xf32>) -> tensor<6x6xf32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
  %ret = arith.mulf %arg0, %arg1 : tensor<6x6xf32>
  return %ret : tensor<6x6xf32>
}

// -----

// CHECK-LABEL: func.func @test_muli
func.func @test_muli(%arg0 : tensor<6x6xi32>, %arg1 : tensor<6x6xi32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
  %ret = arith.muli %arg0, %arg1 : tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_mulhi
func.func @test_mulhi(%arg0 : tensor<6xi32>, %arg1 : tensor<6xi32>) -> tensor<6xi32> {
  // CHECK:       %[[VAL_2:.*]], %[[VAL_3:.*]] = hfusion.mulext
  %low, %high = arith.mulsi_extended %arg0, %arg1 : tensor<6xi32>
  return %high : tensor<6xi32>
}

// -----

// CHECK-LABEL: func.func @test_umulhi
func.func @test_umulhi(%arg0 : tensor<6xi32>, %arg1 : tensor<6xi32>) -> tensor<6xi32> {
  // CHECK:       %[[VAL_2:.*]], %[[VAL_3:.*]] = hfusion.mulextui
  %low, %high = arith.mului_extended %arg0, %arg1 : tensor<6xi32>
  return %high : tensor<6xi32>
}

// -----

// CHECK-LABEL: func.func @test_regbase_umulhi
// CHECK:       %[[VAL_2:.*]], %[[VAL_3:.*]] = hfusion.mulextui
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func @test_regbase_umulhi(%arg0 : tensor<6xi32>, %arg1 : tensor<6xi32>) -> tensor<6xi32> {
    %low, %high = arith.mului_extended %arg0, %arg1 : tensor<6xi32>
    return %high : tensor<6xi32>
  }
}

// -----

// CHECK-LABEL: func.func @test_divf
func.func @test_divf(%arg0 : tensor<6x6xf32>, %arg1 : tensor<6x6xf32>) -> tensor<6x6xf32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div>}
  %ret = arith.divf %arg0, %arg1 : tensor<6x6xf32>
  return %ret : tensor<6x6xf32>
}

// -----

// CHECK-LABEL: func.func @test_divsi
func.func @test_divsi(%arg0 : tensor<6x6xi32>, %arg1 : tensor<6x6xi32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div>}
  %ret = arith.divsi %arg0, %arg1 : tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// Unsigned division is only converted on targets that support the datatype.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// CHECK-LABEL: func.func @test_divui
func.func @test_divui(%arg0 : tensor<6x6xi32>, %arg1 : tensor<6x6xi32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div_unsigned>}
  %ret = arith.divui %arg0, %arg1 : tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}
}

// -----

// CHECK-LABEL: func.func @test_maxsi
func.func @test_maxsi(%arg0 : tensor<6x6xi32>, %arg1 : tensor<6x6xi32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>}
  %ret = arith.maxsi %arg0, %arg1 : tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_maxui
func.func @test_maxui(%arg0 : tensor<6x6xi32>, %arg1 : tensor<6x6xi32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<max_unsigned>}
  %ret = arith.maxui %arg0, %arg1 : tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_minsi
func.func @test_minsi(%arg0 : tensor<6x6xi32>, %arg1 : tensor<6x6xi32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<min_signed>}
  %ret = arith.minsi %arg0, %arg1 : tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_minui
func.func @test_minui(%arg0 : tensor<6x6xi32>, %arg1 : tensor<6x6xi32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<min_unsigned>}
  %ret = arith.minui %arg0, %arg1 : tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_shli
func.func @test_shli(%arg0 : tensor<6x6xi32>, %arg1 : tensor<6x6xi32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shli>}
  %ret = arith.shli %arg0, %arg1 : tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_shrsi
func.func @test_shrsi(%arg0 : tensor<6x6xi32>, %arg1 : tensor<6x6xi32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrsi>}
  %ret = arith.shrsi %arg0, %arg1 : tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_shrui
func.func @test_shrui(%arg0 : tensor<6xi32>, %arg1 : tensor<6xi32>) -> tensor<6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrui>}
  %ret = arith.shrui %arg0, %arg1 : tensor<6xi32>
  return %ret : tensor<6xi32>
}

// -----

// CHECK-LABEL: func.func @test_andi
func.func @test_andi(%arg0 : tensor<6x6xi1>, %arg1 : tensor<6x6xi1>) -> tensor<6x6xi1> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>}
  %ret = arith.andi %arg0, %arg1 : tensor<6x6xi1>
  return %ret : tensor<6x6xi1>
}

// -----

// CHECK-LABEL: func.func @test_ori
func.func @test_ori(%arg0 : tensor<6x6xi1>, %arg1 : tensor<6x6xi1>) -> tensor<6x6xi1> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vor>}
  %ret = arith.ori %arg0, %arg1 : tensor<6x6xi1>
  return %ret : tensor<6x6xi1>
}

// -----

// CHECK-LABEL: func.func @test_maxf
func.func @test_maxf(%arg0 : tensor<512xf16>, %arg1 : tensor<512xf16>) -> tensor<512xf16> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun =  #hfusion.binary_fn<maxnumf>}
  %ret = arith.maxnumf %arg0, %arg1 : tensor<512xf16>
  return %ret : tensor<512xf16>
}

// -----

// CHECK-LABEL: func.func @test_minf
func.func @test_minf(%arg0 : tensor<512xf16>, %arg1 : tensor<512xf16>) -> tensor<512xf16> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<minnumf>}
  %ret =  arith.minnumf %arg0, %arg1 : tensor<512xf16>
  return %ret : tensor<512xf16>
}

// -----

// CHECK-LABEL: func.func @test_truncf_f32_f16
func.func @test_truncf_f32_f16(%arg0 : tensor<6x6xf32>) -> tensor<6x6xf16> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>}
  %ret = arith.truncf %arg0 : tensor<6x6xf32> to tensor<6x6xf16>
  return %ret : tensor<6x6xf16>
}

// -----

// CHECK-LABEL: func.func @test_truncf_f32_f8
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">} {
  func.func @test_truncf_f32_f8(%arg0 : tensor<6x6xf32>) -> tensor<6x6xf8E4M3FN> {
    // CHECK:       %[[EMPTY:.*]] = tensor.empty()
    // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>}
    %ret = arith.truncf %arg0 {round_mode = #hfusion.round_mode<rint>} : tensor<6x6xf32> to tensor<6x6xf8E4M3FN>
    return %ret : tensor<6x6xf8E4M3FN>
  }

  // CHECK-LABEL: func.func @test_truncf_fp8_saturation
  // BODY-LABEL: func.func @test_truncf_fp8_saturation
  func.func @test_truncf_fp8_saturation(%src : tensor<64xf32>) -> (tensor<64xf8E4M3FN>, tensor<64xf8E5M2>, tensor<64xf8E5M2>) {
    // CHECK: hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_saturate = true, round_mode = #hfusion.round_mode<rint>} {{.*}} -> tensor<64xf8E4M3FN>
    // BODY: arith.truncf %{{[^ ]+}} {enable_saturate = true, round_mode = #hfusion.round_mode<rint>} : f32 to f8E4M3FN
    %e4 = arith.truncf %src {enable_saturate = true, round_mode = #hfusion.round_mode<rint>} : tensor<64xf32> to tensor<64xf8E4M3FN>
    // CHECK: hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_saturate = true, round_mode = #hfusion.round_mode<rint>} {{.*}} -> tensor<64xf8E5M2>
    // BODY: arith.truncf %{{[^ ]+}} {enable_saturate = true, round_mode = #hfusion.round_mode<rint>} : f32 to f8E5M2
    %e5 = arith.truncf %src {enable_saturate = true, round_mode = #hfusion.round_mode<rint>} : tensor<64xf32> to tensor<64xf8E5M2>
    // CHECK: hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_saturate = false, round_mode = #hfusion.round_mode<rint>} {{.*}} -> tensor<64xf8E5M2>
    // BODY: arith.truncf %{{[^ ]+}} {{{(enable_saturate = false, )?}}round_mode = #hfusion.round_mode<rint>} : f32 to f8E5M2
    %e5_nonsat = arith.truncf %src {enable_saturate = false, round_mode = #hfusion.round_mode<rint>} : tensor<64xf32> to tensor<64xf8E5M2>
    return %e4, %e5, %e5_nonsat : tensor<64xf8E4M3FN>, tensor<64xf8E5M2>, tensor<64xf8E5M2>
  }
}

// -----

// On Ascend960 (A6/V121) float narrowing to FP8 defaults to saturating
// conversion: finite overflow and +/-Inf clamp to +/-max-finite instead of
// producing NaN. The semantic attribute is materialized at the arith->hfusion
// boundary when the frontend did not spell it out.
// CHECK-LABEL: func.func @test_truncf_fp8_saturate_ascend960
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @test_truncf_fp8_saturate_ascend960(%src : tensor<64xf32>) -> (tensor<64xf8E4M3FN>, tensor<64xf8E5M2>) {
    // CHECK: hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_saturate = true, round_mode = #hfusion.round_mode<rint>} {{.*}} -> tensor<64xf8E4M3FN>
    %e4 = arith.truncf %src : tensor<64xf32> to tensor<64xf8E4M3FN>
    // CHECK: hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_saturate = true, round_mode = #hfusion.round_mode<rint>} {{.*}} -> tensor<64xf8E5M2>
    %e5 = arith.truncf %src : tensor<64xf32> to tensor<64xf8E5M2>
    return %e4, %e5 : tensor<64xf8E4M3FN>, tensor<64xf8E5M2>
  }
}

// -----

// An explicit enable_saturate from the frontend must win over the Ascend960
// default.
// CHECK-LABEL: func.func @test_truncf_fp8_explicit_nosat_ascend960
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @test_truncf_fp8_explicit_nosat_ascend960(%src : tensor<64xf32>) -> tensor<64xf8E4M3FN> {
    // CHECK: hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_saturate = false, round_mode = #hfusion.round_mode<rint>} {{.*}} -> tensor<64xf8E4M3FN>
    %e4 = arith.truncf %src {enable_saturate = false} : tensor<64xf32> to tensor<64xf8E4M3FN>
    return %e4 : tensor<64xf8E4M3FN>
  }
}

// -----

// The Ascend960 default only applies to FP8 destinations; other narrowing
// casts keep the non-saturating semantics.
// CHECK-LABEL: func.func @test_truncf_f16_no_saturate_ascend960
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @test_truncf_f16_no_saturate_ascend960(%src : tensor<64xf32>) -> tensor<64xf16> {
    // CHECK: hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} {{.*}} -> tensor<64xf16>
    %r = arith.truncf %src : tensor<64xf32> to tensor<64xf16>
    return %r : tensor<64xf16>
  }
}

// -----

// CHECK-LABEL: func.func @test_extf_f8_bf16
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">} {
  func.func @test_extf_f8_bf16(%arg0 : tensor<6x6xf8E5M2>) -> tensor<6x6xbf16> {
    // CHECK:       %[[EMPTY:.*]] = tensor.empty()
    // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>}
    %ret = arith.extf %arg0 {round_mode = #hfusion.round_mode<rint>} : tensor<6x6xf8E5M2> to tensor<6x6xbf16>
    return %ret : tensor<6x6xbf16>
  }
}

// -----

// CHECK-LABEL: func.func @test_truncf_f32_bf16
func.func @test_truncf_f32_bf16(%arg0 : tensor<6x6xf32>) -> tensor<6x6xbf16> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>}
  %ret = arith.truncf %arg0 : tensor<6x6xf32> to tensor<6x6xbf16>
  return %ret : tensor<6x6xbf16>
}

// -----

// CHECK-LABEL: func.func @test_extf_f16_f32
func.func @test_extf_f16_f32(%arg0 : tensor<6x6xf16>) -> tensor<6x6xf32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>}
  %ret = arith.extf %arg0 : tensor<6x6xf16> to tensor<6x6xf32>
  return %ret : tensor<6x6xf32>
}

// -----

// CHECK-LABEL: func.func @test_extf_bf16_f32
func.func @test_extf_bf16_f32(%arg0 : tensor<6x6xbf16>) -> tensor<6x6xf32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>}
  %ret = arith.extf %arg0 : tensor<6x6xbf16> to tensor<6x6xf32>
  return %ret : tensor<6x6xf32>
}

// -----

// Native Arith casts have no unsigned_mode. Check the full generated attribute
// list so signed and unsigned inputs both retain the default mode.
// CHECK-LABEL: func.func @test_extui_i1_i8
func.func @test_extui_i1_i8(%arg0 : tensor<6x6xi1>) -> tensor<6x6xi8> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>}
  %ret = arith.extui %arg0 : tensor<6x6xi1> to tensor<6x6xi8>
  return %ret : tensor<6x6xi8>
}

// -----

// CHECK-LABEL: func.func @test_extui_i8_i64
func.func @test_extui_i8_i64(%arg0 : tensor<6x6xi8>) -> tensor<6x6xi64> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>}
  %ret = arith.extui %arg0 : tensor<6x6xi8> to tensor<6x6xi64>
  return %ret : tensor<6x6xi64>
}

// -----

// CHECK-LABEL: func.func @test_extui_i8_i32
func.func @test_extui_i8_i32(%arg0 : tensor<6x6xi8>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>}
  %ret = arith.extui %arg0 : tensor<6x6xi8> to tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_extui_i8_i16
func.func @test_extui_i8_i16(%arg0 : tensor<6x6xi8>) -> tensor<6x6xi16> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>}
  %ret = arith.extui %arg0 : tensor<6x6xi8> to tensor<6x6xi16>
  return %ret : tensor<6x6xi16>
}

// -----

// CHECK-LABEL: func.func @test_extsi_i8_i32
func.func @test_extsi_i8_i32(%arg0 : tensor<6x6xi8>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>}
  %ret = arith.extsi %arg0 : tensor<6x6xi8> to tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_fptosi_f32_i32
func.func @test_fptosi_f32_i32(%arg0 : tensor<6x6xf32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<trunc>}
  %ret = arith.fptosi %arg0 : tensor<6x6xf32> to tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_fptoui_f32_i32
func.func @test_fptoui_f32_i32(%arg0 : tensor<6x6xf32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<trunc>}
  %ret = arith.fptoui %arg0 : tensor<6x6xf32> to tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_sitofp_i32_f32
func.func @test_sitofp_i32_f32(%arg0 : tensor<6x6xi32>) -> tensor<6x6xf32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>}
  %ret = arith.sitofp %arg0 : tensor<6x6xi32> to tensor<6x6xf32>
  return %ret : tensor<6x6xf32>
}

// -----

// CHECK-LABEL: func.func @test_uitofp_i32_f32
func.func @test_uitofp_i32_f32(%arg0 : tensor<6x6xi32>) -> tensor<6x6xf32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>}
  %ret = arith.uitofp %arg0 : tensor<6x6xi32> to tensor<6x6xf32>
  return %ret : tensor<6x6xf32>
}

// -----

// CHECK-LABEL: func.func @test_mod_i32
func.func @test_mod_i32(%arg0 : tensor<6x6xi32>, %arg1 : tensor<6x6xi32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun =  #hfusion.binary_fn<mod>}
  %ret = arith.remsi %arg0, %arg1 : tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}


// -----

// CHECK-LABEL: func.func @test_maximumf
func.func @test_maximumf(%arg0 : tensor<512xf16>, %arg1 : tensor<512xf16>) -> tensor<512xf16> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<maxf>}
  %ret =  arith.maximumf %arg0, %arg1 : tensor<512xf16>
  return %ret : tensor<512xf16>
}

// -----

// CHECK-LABEL: func.func @test_minimumf
func.func @test_minimumf(%arg0 : tensor<512xf16>, %arg1 : tensor<512xf16>) -> tensor<512xf16> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<minf>}
  %ret =  arith.minimumf %arg0, %arg1 : tensor<512xf16>
  return %ret : tensor<512xf16>
}

// -----

// CHECK-LABEL: func.func @test_trunci_i64_i32
func.func @test_trunci_i64_i32(%arg0 : tensor<6x6xi64>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>}
  %ret = arith.trunci %arg0 : tensor<6x6xi64> to tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}




// -----

// CHECK-LABEL: func.func @test_xori
func.func @test_xori(%arg0 : tensor<512xi16>, %arg1 : tensor<512xi16>) -> tensor<512xi16> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vxor>}
  %ret =  arith.xori %arg0, %arg1 : tensor<512xi16>
  return %ret : tensor<512xi16>
}

// -----

// CHECK-LABEL: func.func @test_constant_to_fill
func.func @test_constant_to_fill() -> (tensor<1024xf32>) {
  // CHECK: %[[ZERO:.*]] = tensor.empty() : tensor<1024xf32>
  // CHECK: %[[CST:.*]] = arith.constant 1.000000e+00 : f32
  // CHECK: %[[ONE:.*]] =  linalg.fill ins(%[[CST:.*]]  : f32) outs(%[[ZERO:.*]] : tensor<1024xf32>) -> tensor<1024xf32>
  %cst = arith.constant dense<1.000000e+00> : tensor<1024xf32>

  // CHECK: %[[CST0:.*]] =  arith.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>
  %cst0 = arith.constant dense<[1.000000e+00, 2.000000e+00]> : tensor<2xf32>

  // CHECK: %[[TWO:.*]] = tensor.empty() : tensor<2xf32>
  // CHECK: %[[CST1:.*]] = arith.constant 1.000000e+00 : f32
  // CHECK: %[[THREE:.*]] =  linalg.fill ins(%[[CST1:.*]]  : f32) outs(%[[TWO:.*]] : tensor<2xf32>) -> tensor<2xf32>
  %cst1 = arith.constant dense<[1.000000e+00, 1.000000e+00]> : tensor<2xf32>

  return %cst : tensor<1024xf32>
}


// -----

// CHECK-LABEL: func.func @test_ceildivsi
func.func @test_ceildivsi(%arg0 : tensor<6x6xi8>, %arg1 : tensor<6x6xi8>) -> tensor<6x6xi8> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<ceildivsi>}
  %ret = arith.ceildivsi %arg0, %arg1 : tensor<6x6xi8>
  return %ret : tensor<6x6xi8>
}


// -----

// CHECK-LABEL: func.func @test_floordivsi
func.func @test_floordivsi(%arg0 : tensor<6x6xi8>, %arg1 : tensor<6x6xi8>) -> tensor<6x6xi8> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<floordivsi>}
  %ret = arith.floordivsi %arg0, %arg1 : tensor<6x6xi8>
  return %ret : tensor<6x6xi8>
}

// -----

// CHECK-LABEL: func.func @test_ceildivsi
func.func @test_ceildivsi(%arg0 : tensor<6x6xi32>, %arg1 : tensor<6x6xi32>) -> tensor<6x6xi32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<ceildivsi>}
  %ret = arith.ceildivsi %arg0, %arg1 : tensor<6x6xi32>
  return %ret : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_negf
func.func @test_negf(%arg0 : tensor<6x6xf32>) -> tensor<6x6xf32> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] = linalg.elemwise_unary {fun = #linalg.unary_fn<negf>}
  %ret = arith.negf %arg0 : tensor<6x6xf32>
  return %ret : tensor<6x6xf32>
}

// -----

// CHECK-LABEL: func.func @test_arith_cmpf
func.func @test_arith_cmpf(%arg1 : tensor<32xf32>, %arg2 : tensor<32xf32>) -> tensor<32xi1> {
  // CHECK:       %[[EMPTY:.*]] = tensor.empty()
  // CHECK:       %[[RET:.*]] =  hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins({{.*}}, {{.*}} : tensor<32xf32>, tensor<32xf32>) outs(%[[EMPTY]] : tensor<32xi1>) -> tensor<32xi1>
  %1 = arith.cmpf une, %arg1, %arg2 : tensor<32xf32>
  return %1 : tensor<32xi1>
}

// -----

// CHECK-LABEL: func.func @test_arith_bitcast
func.func @test_arith_bitcast(%arg : tensor<32xf32>) -> tensor<32xi32> {
  // CHECK: %[[EMPTY:.*]] = tensor.empty()
  // CHECK: %[[RET:.*]] = hfusion.bitcast ins(%[[arg0:.*]] : tensor<32xf32>) outs(%[[EMPTY]] : tensor<32xi32>) -> tensor<32xi32>
  %1 = arith.bitcast %arg : tensor<32xf32> to tensor<32xi32>
  return %1 : tensor<32xi32>
}

// -----

// CHECK-LABEL: func.func @test_arith_remui
func.func @test_arith_remui(%arg0 : tensor<1024xi8>, %arg1 : tensor<1024xi8>) -> tensor<1024xi8> {
  // CHECK: %[[EMPTY:.*]] = tensor.empty()
  // CHECK: %[[RET:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<modui>}
  %ret = arith.remui %arg0, %arg1 : tensor<1024xi8>
  return %ret : tensor<1024xi8>
}

// -----

// CHECK-LABEL: func.func @test_arith_cmpi_i1
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">} {
  func.func @test_arith_cmpi_i1(%arg1 : tensor<32xi1>, %arg2 : tensor<32xi1>) -> (tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>) {
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<veq>} ins({{.*}}, {{.*}} : tensor<32xi1>, tensor<32xi1>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %eq = arith.cmpi eq, %arg1, %arg2 : tensor<32xi1>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins({{.*}}, {{.*}} : tensor<32xi1>, tensor<32xi1>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %ne = arith.cmpi ne, %arg1, %arg2 : tensor<32xi1>
    // CHECK: %[[ULT_ARG1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>} ins({{.*}} : tensor<32xi1>) outs({{.*}} : tensor<32xi8>) -> tensor<32xi8>
    // CHECK: %[[ULT_ARG2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>} ins({{.*}} : tensor<32xi1>) outs({{.*}} : tensor<32xi8>) -> tensor<32xi8>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%[[ULT_ARG1]], %[[ULT_ARG2]] : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %ult = arith.cmpi ult, %arg1, %arg2 : tensor<32xi1>
    // CHECK: %[[UGT_ARG1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>} ins({{.*}} : tensor<32xi1>) outs({{.*}} : tensor<32xi8>) -> tensor<32xi8>
    // CHECK: %[[UGT_ARG2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>} ins({{.*}} : tensor<32xi1>) outs({{.*}} : tensor<32xi8>) -> tensor<32xi8>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vgt>} ins(%[[UGT_ARG1]], %[[UGT_ARG2]] : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %ugt = arith.cmpi ugt, %arg1, %arg2 : tensor<32xi1>
    // CHECK: %[[ULE_ARG1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>} ins({{.*}} : tensor<32xi1>) outs({{.*}} : tensor<32xi8>) -> tensor<32xi8>
    // CHECK: %[[ULE_ARG2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>} ins({{.*}} : tensor<32xi1>) outs({{.*}} : tensor<32xi8>) -> tensor<32xi8>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vle>} ins(%[[ULE_ARG1]], %[[ULE_ARG2]] : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %ule = arith.cmpi ule, %arg1, %arg2 : tensor<32xi1>
    // CHECK: %[[UGE_ARG1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>} ins({{.*}} : tensor<32xi1>) outs({{.*}} : tensor<32xi8>) -> tensor<32xi8>
    // CHECK: %[[UGE_ARG2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>} ins({{.*}} : tensor<32xi1>) outs({{.*}} : tensor<32xi8>) -> tensor<32xi8>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vge>} ins(%[[UGE_ARG1]], %[[UGE_ARG2]] : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %uge = arith.cmpi uge, %arg1, %arg2 : tensor<32xi1>
    return %eq, %ne, %ult, %ugt, %ule, %uge : tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>
  }
}

// -----

// CHECK-LABEL: func.func @test_arith_cmpi_i8
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">} {
  func.func @test_arith_cmpi_i8(%arg1 : tensor<32xi8>, %arg2 : tensor<32xi8>) -> (tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>) {
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<veq>} ins({{.*}}, {{.*}} : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %eq = arith.cmpi eq, %arg1, %arg2 : tensor<32xi8>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins({{.*}}, {{.*}} : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %ne = arith.cmpi ne, %arg1, %arg2 : tensor<32xi8>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins({{.*}}, {{.*}} : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %slt = arith.cmpi slt, %arg1, %arg2 : tensor<32xi8>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vgt>} ins({{.*}}, {{.*}} : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %sgt = arith.cmpi sgt, %arg1, %arg2 : tensor<32xi8>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vle>} ins({{.*}}, {{.*}} : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %sle = arith.cmpi sle, %arg1, %arg2 : tensor<32xi8>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vge>} ins({{.*}}, {{.*}} : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %sge = arith.cmpi sge, %arg1, %arg2 : tensor<32xi8>
    return %eq, %ne, %slt, %sgt, %sle, %sge : tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>
  }
}

// -----

// CHECK-LABEL: func.func @test_arith_cmpi_i16
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">} {
  func.func @test_arith_cmpi_i16(%arg1 : tensor<32xi16>, %arg2 : tensor<32xi16>) -> (tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>) {
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<veq>} ins({{.*}}, {{.*}} : tensor<32xi16>, tensor<32xi16>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %eq = arith.cmpi eq, %arg1, %arg2 : tensor<32xi16>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins({{.*}}, {{.*}} : tensor<32xi16>, tensor<32xi16>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %ne = arith.cmpi ne, %arg1, %arg2 : tensor<32xi16>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins({{.*}}, {{.*}} : tensor<32xi16>, tensor<32xi16>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %slt = arith.cmpi slt, %arg1, %arg2 : tensor<32xi16>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vgt>} ins({{.*}}, {{.*}} : tensor<32xi16>, tensor<32xi16>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %sgt = arith.cmpi sgt, %arg1, %arg2 : tensor<32xi16>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vle>} ins({{.*}}, {{.*}} : tensor<32xi16>, tensor<32xi16>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %sle = arith.cmpi sle, %arg1, %arg2 : tensor<32xi16>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vge>} ins({{.*}}, {{.*}} : tensor<32xi16>, tensor<32xi16>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %sge = arith.cmpi sge, %arg1, %arg2 : tensor<32xi16>
    return %eq, %ne, %slt, %sgt, %sle, %sge : tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>
  }
}

// -----

// CHECK-LABEL: func.func @test_arith_cmpi_i32
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">} {
  func.func @test_arith_cmpi_i32(%arg1 : tensor<32xi32>, %arg2 : tensor<32xi32>) -> (tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>) {
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<veq>} ins({{.*}}, {{.*}} : tensor<32xi32>, tensor<32xi32>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %eq = arith.cmpi eq, %arg1, %arg2 : tensor<32xi32>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins({{.*}}, {{.*}} : tensor<32xi32>, tensor<32xi32>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %ne = arith.cmpi ne, %arg1, %arg2 : tensor<32xi32>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins({{.*}}, {{.*}} : tensor<32xi32>, tensor<32xi32>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %slt = arith.cmpi slt, %arg1, %arg2 : tensor<32xi32>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vgt>} ins({{.*}}, {{.*}} : tensor<32xi32>, tensor<32xi32>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %sgt = arith.cmpi sgt, %arg1, %arg2 : tensor<32xi32>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vle>} ins({{.*}}, {{.*}} : tensor<32xi32>, tensor<32xi32>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %sle = arith.cmpi sle, %arg1, %arg2 : tensor<32xi32>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vge>} ins({{.*}}, {{.*}} : tensor<32xi32>, tensor<32xi32>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %sge = arith.cmpi sge, %arg1, %arg2 : tensor<32xi32>
    return %eq, %ne, %slt, %sgt, %sle, %sge : tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>
  }
}

// -----

// CHECK-LABEL: func.func @test_arith_cmpi_i64
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">} {
  func.func @test_arith_cmpi_i64(%arg1 : tensor<32xi64>, %arg2 : tensor<32xi64>) -> (tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>) {
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<veq>} ins({{.*}}, {{.*}} : tensor<32xi64>, tensor<32xi64>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %eq = arith.cmpi eq, %arg1, %arg2 : tensor<32xi64>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins({{.*}}, {{.*}} : tensor<32xi64>, tensor<32xi64>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %ne = arith.cmpi ne, %arg1, %arg2 : tensor<32xi64>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins({{.*}}, {{.*}} : tensor<32xi64>, tensor<32xi64>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %slt = arith.cmpi slt, %arg1, %arg2 : tensor<32xi64>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vgt>} ins({{.*}}, {{.*}} : tensor<32xi64>, tensor<32xi64>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %sgt = arith.cmpi sgt, %arg1, %arg2 : tensor<32xi64>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vle>} ins({{.*}}, {{.*}} : tensor<32xi64>, tensor<32xi64>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %sle = arith.cmpi sle, %arg1, %arg2 : tensor<32xi64>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vge>} ins({{.*}}, {{.*}} : tensor<32xi64>, tensor<32xi64>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %sge = arith.cmpi sge, %arg1, %arg2 : tensor<32xi64>
    return %eq, %ne, %slt, %sgt, %sle, %sge : tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>
  }
}

// -----

// CHECK-LABEL: func.func @test_arith_cmpi_u8
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">} {
  func.func @test_arith_cmpi_u8(%arg1 : tensor<32xi8>, %arg2 : tensor<32xi8>) -> (tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>) {
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vule>} ins({{.*}}, {{.*}} : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %ule = arith.cmpi ule, %arg1, %arg2 : tensor<32xi8>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vuge>} ins({{.*}}, {{.*}} : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %uge = arith.cmpi uge, %arg1, %arg2 : tensor<32xi8>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vugt>} ins({{.*}}, {{.*}} : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %ugt = arith.cmpi ugt, %arg1, %arg2 : tensor<32xi8>
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vult>} ins({{.*}}, {{.*}} : tensor<32xi8>, tensor<32xi8>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %ult = arith.cmpi ult, %arg1, %arg2 : tensor<32xi8>
    return %ule, %uge, %ugt, %ult : tensor<32xi1>, tensor<32xi1>, tensor<32xi1>, tensor<32xi1>
  }
}

// -----

// CHECK-LABEL: func.func @test_arith_cmpi_u16
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">} {
  func.func @test_arith_cmpi_u16(%arg1 : tensor<32xi16>, %arg2 : tensor<32xi16>) -> (tensor<32xi1>) {
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vule>} ins({{.*}}, {{.*}} : tensor<32xi16>, tensor<32xi16>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %ule = arith.cmpi ule, %arg1, %arg2 : tensor<32xi16>
    return %ule : tensor<32xi1>
  }
}

// -----

// CHECK-LABEL: func.func @test_arith_cmpi_u32
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">} {
  func.func @test_arith_cmpi_u32(%arg1 : tensor<32xi32>, %arg2 : tensor<32xi32>) -> (tensor<32xi1>) {
    // CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vule>} ins({{.*}}, {{.*}} : tensor<32xi32>, tensor<32xi32>) outs({{.*}} : tensor<32xi1>) -> tensor<32xi1>
    %ule = arith.cmpi ule, %arg1, %arg2 : tensor<32xi32>
    return %ule : tensor<32xi1>
  }
}
