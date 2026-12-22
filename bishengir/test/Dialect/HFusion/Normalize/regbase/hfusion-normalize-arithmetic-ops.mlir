// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 --hfusion-normalize-ops %s -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @test_NormalizeRSqrt_hfusion_rsqrt_to_hfusion_sqrt
// CHECK-SAME: (%[[arg0:.*]]: tensor<5x1xf32>)
// CHECK: %[[ONE:.*]]: tensor<5x1xf32>
// CHECK: %[[TWO:.*]] = hfusion.elemwise_unary {fun = #hfusion.unary_fn<sqrt>} ins(%[[arg0:.*]]: tensor<5x1xf32>) outs(%[[ONE:.*]] : tensor<5x1xf32>) -> tensor<5x1xf32>
// CHECK: %[[THREE:.*]] = hfusion.elemwise_unary {fun = #hfusion.unary_fn<rec>} ins(%[[TWO:.*]]: tensor<5x1xf32>) outs(%[[ZERO:.*]] : tensor<5x1xf32>) -> tensor<5x1xf32>
// CHECK: return %[[THREE:.*]]
func.func @test_NormalizeRSqrt_hfusion_rsqrt_to_hfusion_sqrt(%arg0: tensor<5x1xf32>) -> tensor<5x1xf32> {
  %0 = tensor.empty() : tensor<5x1xf32>
  %1 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<rsqrt>} ins(%arg0 : tensor<5x1xf32>) outs(%0 : tensor<5x1xf32>) -> tensor<5x1xf32>
  return %1 : tensor<5x1xf32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeRSqrt_hfusion_rsqrt_f16
// CHECK-SAME: (%[[arg0:.*]]: tensor<16xf16>)
// CHECK: %[[EMPTY0:.*]]: tensor<16xf16>
// CHECK: %[[EMPTY1:.*]]: tensor<16xf32>
// CHECK: %[[CAST0:.*]] = hfusion.cast {{.*}} ins(%[[arg0:.*]] : tensor<16xf16>) outs(%[[EMPTY1:.*]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[EMPTY2:.*]]: tensor<16xf32>
// CHECK: %[[CAST1:.*]] = hfusion.cast {{.*}} ins(%[[EMPTY0:.*]] : tensor<16xf16>) outs(%[[EMPTY2:.*]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[EMPTY3:.*]]: tensor<16xf32>
// CHECK: %[[SQRT0:.*]] = hfusion.elemwise_unary {fun = #hfusion.unary_fn<sqrt>} ins(%[[CAST0:.*]]: tensor<16xf32>) outs(%[[EMPTY3:.*]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[REC0:.*]] = hfusion.elemwise_unary {fun = #hfusion.unary_fn<rec>} ins(%[[SQRT0:.*]]: tensor<16xf32>) outs(%[[CAST1:.*]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[EMPTY4:.*]]: tensor<16xf16>
// CHECK: %[[CAST2:.*]] = hfusion.cast {{.*}} ins(%[[REC0:.*]] : tensor<16xf32>) outs(%[[EMPTY4:.*]] : tensor<16xf16>) -> tensor<16xf16>
// CHECK: return %[[REC0:.*]] : tensor<16xf16>
func.func @test_NormalizeRSqrt_hfusion_rsqrt_f16(%arg0: tensor<16xf16>) -> tensor<16xf16> {
  %0 = tensor.empty() : tensor<16xf16>
  %1 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<rsqrt>} ins(%arg0 : tensor<16xf16>) outs(%0 : tensor<16xf16>) -> tensor<16xf16>
  return %1 : tensor<16xf16>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeRSqrt_hfusion_rsqrt_to_hfusion_sqrt_dynshape
// CHECK: %[[ARG0:.*]]: tensor<5x?xf32>, %[[ARG1:.*]]: index
// CHECK: %[[ONE:.*]]: tensor<5x?xf32>
// CHECK: %[[TWO:.*]] = hfusion.elemwise_unary {fun = #hfusion.unary_fn<sqrt>} ins(%[[arg0:.*]]: tensor<5x?xf32>) outs(%[[ONE:.*]] : tensor<5x?xf32>) -> tensor<5x?xf32>
// CHECK: %[[THREE:.*]] = hfusion.elemwise_unary {fun = #hfusion.unary_fn<rec>} ins(%[[TWO:.*]]: tensor<5x?xf32>) outs(%[[ZERO:.*]] : tensor<5x?xf32>) -> tensor<5x?xf32>
// CHECK: return %[[THREE:.*]]
func.func @test_NormalizeRSqrt_hfusion_rsqrt_to_hfusion_sqrt_dynshape(%s: tensor<5x?xf32>, %d : index) -> tensor<5x?xf32> {
  %0 = tensor.empty(%d) : tensor<5x?xf32>
  %1 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<rsqrt>} ins(%s : tensor<5x?xf32>) outs(%0 : tensor<5x?xf32>) -> tensor<5x?xf32>
  return %1 : tensor<5x?xf32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeDivVSToRec_linalg_div_to_hfusion_rec
// CHECK-SAME: (%[[arg0:.*]]: tensor<5x1xf16>)
// CHECK: %[[cast0:.*]] = hfusion.cast {{.*}} ins(%[[arg0]] : tensor<5x1xf16>)
// CHECK: %[[rec:.*]] = hfusion.elemwise_unary {fun = #hfusion.unary_fn<rec>} ins(%[[cast0:.*]]: tensor<5x1xf32>) outs({{.*}} : tensor<5x1xf32>)
// CHECK: %[[cast1:.*]] = hfusion.cast {{.*}} ins(%[[rec]] : tensor<5x1xf32>) outs({{.*}} : tensor<5x1xf16>)
// CHECK: return %[[cast1]]
func.func @test_NormalizeDivVSToRec_linalg_div_to_hfusion_rec(%src: tensor<5x1xf16>) -> tensor<5x1xf16> {
  %cst = arith.constant 1.000000e+00 : f16
  %0 = tensor.empty() : tensor<5x1xf16>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%cst, %src : f16, tensor<5x1xf16>) outs(%0 : tensor<5x1xf16>) -> tensor<5x1xf16>
  return %1 : tensor<5x1xf16>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeDivVSToRec_linalg_div_f32_no_rec
// CHECK-SAME: (%[[arg0:.*]]: tensor<5x1xf32>)
// CHECK: %[[cst:.*]] = arith.constant 1.000000e+00 : f32
// CHECK-NOT: hfusion.elemwise_unary {fun = #hfusion.unary_fn<rec>}
// CHECK: %[[div:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%[[cst]], %[[arg0]] : f32, tensor<5x1xf32>) outs(%{{.*}} : tensor<5x1xf32>) -> tensor<5x1xf32>
// CHECK: return %[[div]]
func.func @test_NormalizeDivVSToRec_linalg_div_f32_no_rec(%src: tensor<5x1xf32>) -> tensor<5x1xf32> {
  %cst = arith.constant 1.000000e+00 : f32
  %0 = tensor.empty() : tensor<5x1xf32>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%cst, %src : f32, tensor<5x1xf32>) outs(%0 : tensor<5x1xf32>) -> tensor<5x1xf32>
  return %1 : tensor<5x1xf32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeDivVSToRec_dyn_rec_mul
// CHECK: %[[c0:.*]] = arith.constant 0 : index
// CHECK: %[[dim:.*]] = tensor.dim {{.*}}, %[[c0]] : tensor<?x14336xf16>
// CHECK: %[[empty:.*]] = tensor.empty(%[[dim]]) : tensor<?x14336xf16>
// CHECK: linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins({{.*}}, {{.*}} : tensor<?x14336xf16>, tensor<?x14336xf16>)
// CHECK-SAME: outs(%[[empty]] : tensor<?x14336xf16>) -> tensor<?x14336xf16>
func.func @test_NormalizeDivVSToRec_dyn_rec_mul(%arg0: tensor<?x4096xf16>, %arg1: tensor<14336x4096xf16>, %arg2: tensor<?x14336xf16>) -> tensor<?x14336xf16> {
  %cst = arith.constant 1.000000e+00 : f16
  %c0 = arith.constant 0 : index
  %dim = tensor.dim %arg0, %c0 : tensor<?x4096xf16>
  %0 = tensor.empty(%dim) : tensor<?x14336xf16>
  %1 = linalg.matmul_transpose_b ins(%arg0, %arg1 : tensor<?x4096xf16>, tensor<14336x4096xf16>) outs(%0 : tensor<?x14336xf16>) -> tensor<?x14336xf16>
  %2 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<rec>, rec} ins(%arg2 : tensor<?x14336xf16>) outs(%0 : tensor<?x14336xf16>) -> tensor<?x14336xf16>
  %3 = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>, mul} ins(%1, %2 : tensor<?x14336xf16>, tensor<?x14336xf16>) outs(%0 : tensor<?x14336xf16>) -> tensor<?x14336xf16>
  return %3 : tensor<?x14336xf16>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeSubVSToVMulAndVAdd_hfusion
// CHECK: %[[NEG1:.*]] = arith.constant -1.000000e+00 : f32
// CHECK: %[[MUL:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%arg0, %[[NEG1]] : tensor<16xf32>, f32) outs(%{{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[ADD:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%arg1, %[[MUL]] : f32, tensor<16xf32>) outs(%{{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: return %[[ADD]]
func.func @test_NormalizeSubVSToVMulAndVAdd_hfusion(%arg0: tensor<16xf32>, %arg1: f32) -> tensor<16xf32> {
  %0 = tensor.empty() : tensor<16xf32>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%arg1, %arg0 : f32, tensor<16xf32>) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  return %1 : tensor<16xf32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeSubVSToVMulAndVAdd_hfusion_zero_scalar_ascend950
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NOT: #linalg.binary_fn<mul>
// CHECK-NOT: #linalg.binary_fn<add>
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%[[ZERO]], %arg0 : f32, tensor<16xf32>)
// CHECK-NEXT: return %[[SUB]]
func.func @test_NormalizeSubVSToVMulAndVAdd_hfusion_zero_scalar_ascend950(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  %c0 = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%c0, %arg0 : f32, tensor<16xf32>) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  return %1 : tensor<16xf32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeSubVSToVMulAndVAdd_hfusion_negative_zero_scalar_ascend950
// CHECK: %[[NEG_ZERO:.*]] = arith.constant -0.000000e+00 : f32
// CHECK-NOT: #linalg.binary_fn<mul>
// CHECK-NOT: #linalg.binary_fn<add>
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%[[NEG_ZERO]], %arg0 : f32, tensor<16xf32>)
// CHECK-NEXT: return %[[SUB]]
func.func @test_NormalizeSubVSToVMulAndVAdd_hfusion_negative_zero_scalar_ascend950(%arg0: tensor<16xf32>) -> tensor<16xf32> {
  %c0 = arith.constant -0.000000e+00 : f32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%c0, %arg0 : f32, tensor<16xf32>) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  return %1 : tensor<16xf32>
}

// -----

// CHECK-LABEL: func.func @preserve_pos_zero_sub_f16_ascend950
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f16
// CHECK-NOT: #linalg.binary_fn<mul>
// CHECK-NOT: #linalg.binary_fn<add>
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%[[ZERO]], %arg0 : f16, tensor<16xf16>)
// CHECK-NEXT: return %[[SUB]]
func.func @preserve_pos_zero_sub_f16_ascend950(%arg0: tensor<16xf16>) -> tensor<16xf16> {
  %zero = arith.constant 0.0 : f16
  %empty = tensor.empty() : tensor<16xf16>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %arg0 : f16, tensor<16xf16>) outs(%empty : tensor<16xf16>) -> tensor<16xf16>
  return %sub : tensor<16xf16>
}

// -----

// CHECK-LABEL: func.func @preserve_neg_zero_sub_bf16_ascend950
// CHECK: %[[ZERO:.*]] = arith.constant -0.000000e+00 : bf16
// CHECK-NOT: #linalg.binary_fn<mul>
// CHECK-NOT: #linalg.binary_fn<add>
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%[[ZERO]], %arg0 : bf16, tensor<16xbf16>)
// CHECK-NEXT: return %[[SUB]]
func.func @preserve_neg_zero_sub_bf16_ascend950(%arg0: tensor<16xbf16>) -> tensor<16xbf16> {
  %zero = arith.constant -0.0 : bf16
  %empty = tensor.empty() : tensor<16xbf16>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %arg0 : bf16, tensor<16xbf16>) outs(%empty : tensor<16xbf16>) -> tensor<16xbf16>
  return %sub : tensor<16xbf16>
}

// -----

// Integer zero still permits the existing mul-only normalization.
// CHECK-LABEL: func.func @fold_integer_zero_sub_i32_ascend950
// CHECK: %[[NEG_ONE:.*]] = arith.constant -1 : i32
// CHECK-NOT: #linalg.binary_fn<sub>
// CHECK-NOT: #linalg.binary_fn<add>
// CHECK: %[[MUL:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%arg0, %[[NEG_ONE]] : tensor<16xi32>, i32)
// CHECK-NEXT: return %[[MUL]]
func.func @fold_integer_zero_sub_i32_ascend950(%arg0: tensor<16xi32>) -> tensor<16xi32> {
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<16xi32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero, %arg0 : i32, tensor<16xi32>) outs(%empty : tensor<16xi32>) -> tensor<16xi32>
  return %sub : tensor<16xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeDivSI_linalg_divi_to_divf(
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%arg0, %arg1 : tensor<48xi32>, tensor<48xi32>) outs(%{{.*}} : tensor<48xi32>) -> tensor<48xi32>
// CHECK: return %[[BIN]] : tensor<48xi32>
func.func @test_NormalizeDivSI_linalg_divi_to_divf(%arg0: tensor<48xi32>, %arg1: tensor<48xi32>) -> tensor<48xi32> {
  %res = tensor.empty() : tensor<48xi32>
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%arg0, %arg1 : tensor<48xi32>, tensor<48xi32>) outs(%res : tensor<48xi32>) -> tensor<48xi32>
  return %0 : tensor<48xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeDivSI_linalg_divi_to_divf_vs(
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%arg0, %arg1 : tensor<48xi32>, i32) outs(%{{.*}} : tensor<48xi32>) -> tensor<48xi32>
// CHECK: return %[[BIN]] : tensor<48xi32>
func.func @test_NormalizeDivSI_linalg_divi_to_divf_vs(%arg0: tensor<48xi32>, %arg1: i32) -> tensor<48xi32> {
  %res = tensor.empty() : tensor<48xi32>
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%arg0, %arg1 : tensor<48xi32>, i32) outs(%res : tensor<48xi32>) -> tensor<48xi32>
  return %0 : tensor<48xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeDivSI_linalg_divi_to_divf_sv(
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%arg0, %arg1 : i32, tensor<48xi32>) outs(%{{.*}} : tensor<48xi32>) -> tensor<48xi32>
// CHECK: return %[[BIN]] : tensor<48xi32>
func.func @test_NormalizeDivSI_linalg_divi_to_divf_sv(%arg0: i32, %arg1: tensor<48xi32>) -> tensor<48xi32> {
  %res = tensor.empty() : tensor<48xi32>
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%arg0, %arg1 : i32, tensor<48xi32>) outs(%res : tensor<48xi32>) -> tensor<48xi32>
  return %0 : tensor<48xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeDivUI_divui(
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div_unsigned>} ins(%arg0, %arg1 : tensor<6x6xi32>, tensor<6x6xi32>) outs(%{{.*}} : tensor<6x6xi32>) -> tensor<6x6xi32>
// CHECK: return %[[BIN]] : tensor<6x6xi32>
func.func @test_NormalizeDivUI_divui(%arg0: tensor<6x6xi32>, %arg1: tensor<6x6xi32>) -> tensor<6x6xi32> {
  %0 = tensor.empty() : tensor<6x6xi32>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<div_unsigned>} ins(%arg0, %arg1 : tensor<6x6xi32>, tensor<6x6xi32>) outs(%0 : tensor<6x6xi32>) -> tensor<6x6xi32>
  return %1 : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeDivUI_divui_vs(
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div_unsigned>} ins(%arg0, %arg1 : tensor<48xi32>, i32) outs(%{{.*}} : tensor<48xi32>) -> tensor<48xi32>
// CHECK: return %[[BIN]] : tensor<48xi32>
func.func @test_NormalizeDivUI_divui_vs(%arg0: tensor<48xi32>, %arg1: i32) -> tensor<48xi32> {
  %res = tensor.empty() : tensor<48xi32>
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<div_unsigned>} ins(%arg0, %arg1 : tensor<48xi32>, i32) outs(%res : tensor<48xi32>) -> tensor<48xi32>
  return %0 : tensor<48xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeDivUI_divui_sv(
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div_unsigned>} ins(%arg0, %arg1 : i32, tensor<48xi32>) outs(%{{.*}} : tensor<48xi32>) -> tensor<48xi32>
// CHECK: return %[[BIN]] : tensor<48xi32>
func.func @test_NormalizeDivUI_divui_sv(%arg0: i32, %arg1: tensor<48xi32>) -> tensor<48xi32> {
  %res = tensor.empty() : tensor<48xi32>
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<div_unsigned>} ins(%arg0, %arg1 : i32, tensor<48xi32>) outs(%res : tensor<48xi32>) -> tensor<48xi32>
  return %0 : tensor<48xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeDivSI_normalize_div_int
// CHECK: %[[cstMin:.*]] = arith.constant -128 : i16
// CHECK: %[[cstMax:.*]] = arith.constant 128 : i16
// CHECK: %[[lhs:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<1024xi8>) outs(%{{.*}} : tensor<1024xi16>) -> tensor<1024xi16>
// CHECK: %[[rhs:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg1 : tensor<1024xi8>) outs(%{{.*}} : tensor<1024xi16>) -> tensor<1024xi16>
// CHECK: %[[div:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%[[lhs]], %[[rhs]] : tensor<1024xi16>, tensor<1024xi16>) outs(%{{.*}} : tensor<1024xi16>) -> tensor<1024xi16>
// CHECK: %[[mask:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<veq>} ins(%[[div]], %[[cstMax]] : tensor<1024xi16>, i16) outs(%{{.*}} : tensor<1024xi1>) -> tensor<1024xi1>
// CHECK: %[[selected:.*]] = hfusion.select ins(%[[mask]], %[[cstMin]], %[[div]] : tensor<1024xi1>, i16, tensor<1024xi16>) outs(%[[div]] : tensor<1024xi16>) -> tensor<1024xi16>
// CHECK: %[[f16:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = false, enable_saturate = true, round_mode = #hfusion.round_mode<trunc>} ins(%[[selected]] : tensor<1024xi16>) outs(%{{.*}} : tensor<1024xf16>) -> tensor<1024xf16>
// CHECK: %[[result:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = false, enable_saturate = true, round_mode = #hfusion.round_mode<trunc>} ins(%[[f16]] : tensor<1024xf16>) outs(%{{.*}} : tensor<1024xi8>) -> tensor<1024xi8>
// CHECK: return %[[result]] : tensor<1024xi8>
func.func @test_NormalizeDivSI_normalize_div_int(%arg0: tensor<1024xi8>, %arg1: tensor<1024xi8>) -> tensor<1024xi8> {
  %0 = tensor.empty() : tensor<1024xi8>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%arg0, %arg1 : tensor<1024xi8>, tensor<1024xi8>) outs(%0 : tensor<1024xi8>) -> tensor<1024xi8>
  return %1 : tensor<1024xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeDivUI_normalize_div_uint_regbase
// CHECK: %[[lhs:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<1024xi8>) outs(%{{.*}} : tensor<1024xi16>) -> tensor<1024xi16>
// CHECK: %[[rhs:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg1 : tensor<1024xi8>) outs(%{{.*}} : tensor<1024xi16>) -> tensor<1024xi16>
// CHECK: %[[div:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div_unsigned>} ins(%[[lhs]], %[[rhs]] : tensor<1024xi16>, tensor<1024xi16>) outs(%{{.*}} : tensor<1024xi16>) -> tensor<1024xi16>
// CHECK-NOT: hfusion.compare
// CHECK-NOT: hfusion.select
// CHECK: %[[result:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<trunc>} ins(%[[div]] : tensor<1024xi16>) outs(%{{.*}} : tensor<1024xi8>) -> tensor<1024xi8>
// CHECK: return %[[result]] : tensor<1024xi8>
func.func @test_NormalizeDivUI_normalize_div_uint_regbase(%arg0: tensor<1024xi8>, %arg1: tensor<1024xi8>) -> tensor<1024xi8> {
  %0 = tensor.empty() : tensor<1024xi8>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<div_unsigned>} ins(%arg0, %arg1 : tensor<1024xi8>, tensor<1024xi8>) outs(%0 : tensor<1024xi8>) -> tensor<1024xi8>
  return %1 : tensor<1024xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeDivUI_uint
// CHECK: linalg.elemwise_binary {fun = #linalg.binary_fn<div_unsigned>} ins({{.*}}, {{.*}} : tensor<1024xi16>, tensor<1024xi16>) outs({{.*}} : tensor<1024xi16>) -> tensor<1024xi16>
func.func @test_NormalizeDivUI_uint(%arg0: tensor<1024xi16>, %arg1: tensor<1024xi16>) -> tensor<1024xi16> {
  %0 = tensor.empty() : tensor<1024xi16>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<div_unsigned>} ins(%arg0, %arg1 : tensor<1024xi16>, tensor<1024xi16>) outs(%0 : tensor<1024xi16>) -> tensor<1024xi16>
  return %1 : tensor<1024xi16>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCDivandFloorDivInt_floordivsi
// CHECK: %[[VAL_1:.*]] = hfusion.cast {{.*}}
// CHECK: %[[VAL_3:.*]] = hfusion.cast {{.*}}
// CHECK: %[[VAL_5:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div>}
// CHECK: %[[VAL_7:.*]] = hfusion.cast {{.*}}
func.func @test_NormalizeCDivandFloorDivInt_floordivsi(%arg0: tensor<6x6xi32>, %arg1: tensor<6x6xi32>) -> tensor<6x6xi32> {
  %0 = tensor.empty() : tensor<6x6xi32>
  %1 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<floordivsi>} ins(%arg0, %arg1 : tensor<6x6xi32>, tensor<6x6xi32>) outs(%0 : tensor<6x6xi32>) -> tensor<6x6xi32>
  return %1 : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCDivandFloorDivInt_ceildivsi
// CHECK: %[[VAL_1:.*]] = hfusion.cast {{.*}}
// CHECK: %[[VAL_3:.*]] = hfusion.cast {{.*}}
// CHECK: %[[VAL_5:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div>}
// CHECK: %[[VAL_7:.*]] = hfusion.cast {{.*}}
func.func @test_NormalizeCDivandFloorDivInt_ceildivsi(%arg0: tensor<6x6xi32>, %arg1: tensor<6x6xi32>) -> tensor<6x6xi32> {
  %0 = tensor.empty() : tensor<6x6xi32>
  %1 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<ceildivsi>} ins(%arg0, %arg1 : tensor<6x6xi32>, tensor<6x6xi32>) outs(%0 : tensor<6x6xi32>) -> tensor<6x6xi32>
  return %1 : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCDivandFloorDivInt_ceildivui
// CHECK: %[[VAL_1:.*]] = hfusion.cast {{.*}}
// CHECK: %[[VAL_3:.*]] = hfusion.cast {{.*}}
// CHECK: %[[VAL_5:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<div>}
// CHECK: %[[VAL_7:.*]] = hfusion.cast {{.*}}
func.func @test_NormalizeCDivandFloorDivInt_ceildivui(%arg0: tensor<6x6xi32>, %arg1: tensor<6x6xi32>) -> tensor<6x6xi32> {
  %0 = tensor.empty() : tensor<6x6xi32>
  %1 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<ceildivui>} ins(%arg0, %arg1 : tensor<6x6xi32>, tensor<6x6xi32>) outs(%0 : tensor<6x6xi32>) -> tensor<6x6xi32>
  return %1 : tensor<6x6xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeMulExt_mulext_i8_high_bits(
// CHECK: %[[CST:.*]] = arith.constant 8 : i16
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4x2xi8>) outs(%{{.*}} : tensor<4x2xi16>) -> tensor<4x2xi16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg1 : tensor<4x2xi8>) outs(%{{.*}} : tensor<4x2xi16>) -> tensor<4x2xi16>
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[CAST]], %[[CAST_1]] : tensor<4x2xi16>, tensor<4x2xi16>) outs(%{{.*}} : tensor<4x2xi16>) -> tensor<4x2xi16>
// CHECK: %[[BIN_1:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrsi>} ins(%[[BIN]], %[[CST]] : tensor<4x2xi16>, i16) outs(%{{.*}} : tensor<4x2xi16>) -> tensor<4x2xi16>
// CHECK: %[[CAST_2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%[[BIN_1]] : tensor<4x2xi16>) outs(%{{.*}} : tensor<4x2xi8>) -> tensor<4x2xi8>
// CHECK: return %[[CAST_2]] : tensor<4x2xi8>
func.func @test_NormalizeMulExt_mulext_i8_high_bits(%arg0: tensor<4x2xi8>, %arg1: tensor<4x2xi8>) -> tensor<4x2xi8> {
  %low, %high = hfusion.mulext %arg0, %arg1 : tensor<4x2xi8>
  return %high : tensor<4x2xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeMulExt_mulext_i8_low_bits(
// CHECK: %[[CST:.*]] = arith.constant 8 : i16
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4x2xi8>) outs(%{{.*}} : tensor<4x2xi16>) -> tensor<4x2xi16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg1 : tensor<4x2xi8>) outs(%{{.*}} : tensor<4x2xi16>) -> tensor<4x2xi16>
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[CAST]], %[[CAST_1]] : tensor<4x2xi16>, tensor<4x2xi16>) outs(%{{.*}} : tensor<4x2xi16>) -> tensor<4x2xi16>
// CHECK: %[[BIN_1:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shli>} ins(%[[BIN]], %[[CST]] : tensor<4x2xi16>, i16) outs(%{{.*}} : tensor<4x2xi16>) -> tensor<4x2xi16>
// CHECK: %[[BIN_2:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrsi>} ins(%[[BIN_1]], %[[CST]] : tensor<4x2xi16>, i16) outs(%{{.*}} : tensor<4x2xi16>) -> tensor<4x2xi16>
// CHECK: %[[CAST_2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%[[BIN_2]] : tensor<4x2xi16>) outs(%{{.*}} : tensor<4x2xi8>) -> tensor<4x2xi8>
// CHECK: return %[[CAST_2]] : tensor<4x2xi8>
func.func @test_NormalizeMulExt_mulext_i8_low_bits(%arg0: tensor<4x2xi8>, %arg1: tensor<4x2xi8>) -> tensor<4x2xi8> {
  %low, %high = hfusion.mulext %arg0, %arg1 : tensor<4x2xi8>
  return  %low : tensor<4x2xi8>
}

// -----

// CHECK-LABEL: @test_NormalizeMulExtUi_mulextui_i8
// CHECK-NOT: hfusion.mulextui
// CHECK: hfusion.cast {{.*}}cast_unsigned{{.*}} ins(%[[ARG0:.*]] : tensor<4x2xi8>)
// CHECK: hfusion.cast {{.*}}cast_unsigned{{.*}} ins(%[[ARG1:.*]] : tensor<4x2xi8>)
// CHECK: linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
// CHECK: hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrui>}
// CHECK: hfusion.elemwise_binary {fun = #hfusion.binary_fn<shli>}
// CHECK: hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrui>}
func.func @test_NormalizeMulExtUi_mulextui_i8(%arg0: tensor<4x2xi8>, %arg1: tensor<4x2xi8>) -> (tensor<4x2xi8>, tensor<4x2xi8>) {
  %low, %high = hfusion.mulextui %arg0, %arg1 : tensor<4x2xi8>
  return %low, %high : tensor<4x2xi8>, tensor<4x2xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeVPowiToPowf_i16
// CHECK: %[[IN0:.*]] = hfusion.cast {{.*}} ins(%arg0 : tensor<4x2x32xi16>) outs(%{{.*}} : tensor<4x2x32xf32>) -> tensor<4x2x32xf32>
// CHECK: %[[IN1:.*]] = hfusion.cast {{.*}} ins(%arg1 : tensor<4x2x32xi16>) outs(%{{.*}} : tensor<4x2x32xf32>) -> tensor<4x2x32xf32>
// CHECK: %[[RESULT:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%[[I32:.*]] : tensor<4x2x32xi32>) outs(%{{.*}} : tensor<4x2x32xi16>) -> tensor<4x2x32xi16>
// CHECK: return %[[RESULT]] : tensor<4x2x32xi16>
func.func @test_NormalizeVPowiToPowf_i16(%arg0: tensor<4x2x32xi16>, %arg1: tensor<4x2x32xi16>) -> tensor<4x2x32xi16> {
  %0 = tensor.empty() : tensor<4x2x32xi16>
  %1 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<powi>} ins(%arg0, %arg1 : tensor<4x2x32xi16>, tensor<4x2x32xi16>) outs(%0 : tensor<4x2x32xi16>) -> tensor<4x2x32xi16>
  return %1 : tensor<4x2x32xi16>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeVPowiToPowf_i8
// CHECK: %[[IN0_F16:.*]] = hfusion.cast {{.*}} ins(%arg0 : tensor<4x2x32xi8>) outs(%{{.*}} : tensor<4x2x32xf16>) -> tensor<4x2x32xf16>
// CHECK: %[[IN0:.*]] = hfusion.cast {{.*}} ins(%[[IN0_F16]] : tensor<4x2x32xf16>) outs(%{{.*}} : tensor<4x2x32xf32>) -> tensor<4x2x32xf32>
// CHECK: %[[IN1_F16:.*]] = hfusion.cast {{.*}} ins(%arg1 : tensor<4x2x32xi8>) outs(%{{.*}} : tensor<4x2x32xf16>) -> tensor<4x2x32xf16>
// CHECK: %[[IN1:.*]] = hfusion.cast {{.*}} ins(%[[IN1_F16]] : tensor<4x2x32xf16>) outs(%{{.*}} : tensor<4x2x32xf32>) -> tensor<4x2x32xf32>
// CHECK: %[[RESULT:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%[[I32:.*]] : tensor<4x2x32xi32>) outs(%{{.*}} : tensor<4x2x32xi8>) -> tensor<4x2x32xi8>
// CHECK: return %[[RESULT]] : tensor<4x2x32xi8>
func.func @test_NormalizeVPowiToPowf_i8(%arg0: tensor<4x2x32xi8>, %arg1: tensor<4x2x32xi8>) -> tensor<4x2x32xi8> {
  %0 = tensor.empty() : tensor<4x2x32xi8>
  %1 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<powi>} ins(%arg0, %arg1 : tensor<4x2x32xi8>, tensor<4x2x32xi8>) outs(%0 : tensor<4x2x32xi8>) -> tensor<4x2x32xi8>
  return %1 : tensor<4x2x32xi8>
}
