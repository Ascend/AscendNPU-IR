// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 --convert-hfusion-to-hivm --hivm-normalize-ops %s -split-input-file -verify-diagnostics | FileCheck %s
// The CHECK lines in this file are derived from the
// `--hfusion-normalize-ops --convert-hfusion-to-hivm` reference pipeline, but
// only the direct `--convert-hfusion-to-hivm --hivm-normalize-ops` pipeline is
// required to match them.
//
// Excluded source HFusion testcases from
// `bishengir/test/Dialect/HFusion/Normalize/hfusion-normalize-math-ops.mlir`:
// - `test_NormalizeExp2_hfusion_elemwise_unary_exp2`
//   Excluded because `convert-hfusion-to-hivm` does not
//   materialize `hivm.hir.vexp2`.
// - `test_NormalizeExp2_hfusion_elemwise_unary_exp2_f16`
//   Same reason as above.
// - `test_NormalizeLdexp_hfusion_frexp`
// - `test_NormalizeLdexp_hfusion_elemwise_binary_ldexp_f32`
// - `test_NormalizePowf_hfusion_powf_f32`
// - `test_NormalizePowf_hfusion_powf_f16`
// - `test_NormalizePowf_hfusion_powf_half`
// - `test_NormalizePowf_hfusion_powf_const_dense`
// - `test_NormalizePowf_hfusion_powf_cast_fill`
// - `test_NormalizePowf_hfusion_powf_5`
// - `test_NormalizePowf_hfusion_powf_0`
// - `test_NormalizePowf_hfusion_powf_2`
//   Excluded because the current `convert-hfusion-to-hivm` path still does not
//   materialize `hivm.hir.vldexp` or `hivm.hir.vpow`. Pure-HIVM coverage for
//   both migrated normalize rules lives in `hivm-normalize-math-ops.mlir`.
// CHECK-LABEL: func.func @test_NormalizeErf_hfusion_elemwise_erf
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1024xf32>)
// CHECK-DAG: %[[UPPER:.*]] = arith.constant 3.920000
// CHECK-DAG: %[[LOWER:.*]] = arith.constant -3.920000
// CHECK: %[[MIN_EMPTY:.*]] = tensor.empty() : tensor<1024xf32>
// CHECK: %[[MIN:.*]] = hivm.hir.vmin ins(%[[ARG0]], %[[UPPER]] : tensor<1024xf32>, f32) outs(%[[MIN_EMPTY]] : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: %[[MAX:.*]] = hivm.hir.vmax ins(%[[MIN]], %[[LOWER]] : tensor<1024xf32>, f32) outs(%[[MIN_EMPTY]] : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: %[[SQUARE_EMPTY:.*]] = tensor.empty() : tensor<1024xf32>
// CHECK: %[[SQUARE:.*]] = hivm.hir.vmul ins(%[[MAX]], %[[MAX]] : tensor<1024xf32>, tensor<1024xf32>) outs(%[[SQUARE_EMPTY]] : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: %[[DIV:.*]] = hivm.hir.vdiv ins(%{{.*}}, %{{.*}} : tensor<1024xf32>, tensor<1024xf32>) outs(%{{.*}} : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: return %[[DIV]]
func.func @test_NormalizeErf_hfusion_elemwise_erf(%arg0: tensor<1024xf32>) -> tensor<1024xf32> {
    %0 = tensor.empty() : tensor<1024xf32>
    %1 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<erf>} ins(%arg0 : tensor<1024xf32>) outs(%0 : tensor<1024xf32>) -> tensor<1024xf32>
    return %1 : tensor<1024xf32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeErf_hfusion_elemwise_erf_f16
// CHECK-SAME: (%[[ARG0:.*]]: tensor<1024xf16>)
// CHECK-DAG: %[[UPPER:.*]] = arith.constant 3.920000
// CHECK-DAG: %[[LOWER:.*]] = arith.constant -3.920000
// CHECK: %[[EMPTY_F32:.*]] = tensor.empty() : tensor<1024xf32>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<1024xf16>) outs(%[[EMPTY_F32]] : tensor<1024xf32>){{( round_mode = <round>)?}} -> tensor<1024xf32>
// CHECK: %[[MIN_EMPTY:.*]] = tensor.empty() : tensor<1024xf32>
// CHECK: %[[MIN:.*]] = hivm.hir.vmin ins(%[[CAST]], %[[UPPER]] : tensor<1024xf32>, f32) outs(%[[MIN_EMPTY]] : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: %[[MAX:.*]] = hivm.hir.vmax ins(%[[MIN]], %[[LOWER]] : tensor<1024xf32>, f32) outs(%[[MIN_EMPTY]] : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: %[[SQUARE_EMPTY:.*]] = tensor.empty() : tensor<1024xf32>
// CHECK: %[[SQUARE:.*]] = hivm.hir.vmul ins(%[[MAX]], %[[MAX]] : tensor<1024xf32>, tensor<1024xf32>) outs(%[[SQUARE_EMPTY]] : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: %[[DIV:.*]] = hivm.hir.vdiv ins(%{{.*}}, %{{.*}} : tensor<1024xf32>, tensor<1024xf32>) outs(%{{.*}} : tensor<1024xf32>) -> tensor<1024xf32>
// CHECK: %[[CAST_BACK:.*]] = hivm.hir.vcast ins(%[[DIV]] : tensor<1024xf32>) outs(%{{.*}} : tensor<1024xf16>) round_mode = <round> -> tensor<1024xf16>
// CHECK: return %[[CAST_BACK]]
func.func @test_NormalizeErf_hfusion_elemwise_erf_f16(%arg0: tensor<1024xf16>) -> tensor<1024xf16> {
    %0 = tensor.empty() : tensor<1024xf16>
    %1 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<erf>} ins(%arg0 : tensor<1024xf16>) outs(%0 : tensor<1024xf16>) -> tensor<1024xf16>
    return %1 : tensor<1024xf16>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeMod_hfusion_mod_bool(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[CST_1:.*]] = arith.constant 0 : index
// CHECK: %[[CST_2:.*]] = arith.constant dense<false> : tensor<1xi1>
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<2048xi1>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<1xf16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%[[CST_2]] : tensor<1xi1>) outs(%[[EMPTY_1]] : tensor<1xf16>) -> tensor<1xf16>
// CHECK: %[[EXTRACTED:.*]] = tensor.extract %[[CAST]][%[[CST_1]]] : tensor<1xf16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<2048xf16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%[[EMPTY]] : tensor<2048xi1>) outs(%[[EMPTY_2]] : tensor<2048xf16>) -> tensor<2048xf16>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[EXTRACTED]] : f16) outs(%[[CAST_1]] : tensor<2048xf16>) -> tensor<2048xf16>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<2048xf16>
// CHECK: %[[BRC_1:.*]] = hivm.hir.vbrc ins(%[[CST]] : f16) outs(%[[EMPTY_3]] : tensor<2048xf16>) -> tensor<2048xf16>
// CHECK: %[[EMPTY_4:.*]] = tensor.empty() : tensor<2048xi1>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[BRC]], %[[BRC_1]] : tensor<2048xf16>, tensor<2048xf16>) outs(%[[EMPTY_4]] : tensor<2048xi1>) compare_mode = <ne> -> tensor<2048xi1>
// CHECK: return %[[CMP]] : tensor<2048xi1>
func.func @test_NormalizeMod_hfusion_mod_bool(%src0: tensor<2048xi1>, %src1: tensor<2048xi1>) -> tensor<2048xi1> {
    %3 = tensor.empty() : tensor<2048xi1>
    %4 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<mod>} ins(%src0, %src1 : tensor<2048xi1>, tensor<2048xi1>) outs(%3 : tensor<2048xi1>) -> tensor<2048xi1>
    return %4 : tensor<2048xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeMod_hfusion_mod_f16(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[CST_1:.*]] = arith.constant -1 : i16
// CHECK: %[[CST_2:.*]] = arith.constant 1 : i16
// CHECK: %[[CST_3:.*]] = arith.constant -31744 : i16
// CHECK: %[[CST_4:.*]] = arith.constant 32767 : i16
// CHECK: %[[CST_5:.*]] = arith.constant 0x7E00 : f16
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<2048xf32>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<2048xf16>) outs(%[[EMPTY]] : tensor<2048xf32>) -> tensor<2048xf32>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<2048xf32>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%arg1 : tensor<2048xf16>) outs(%[[EMPTY_1]] : tensor<2048xf32>) -> tensor<2048xf32>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<2048xf32>
// CHECK: %[[DIV:.*]] = hivm.hir.vdiv ins(%[[CAST]], %[[CAST_1]] : tensor<2048xf32>, tensor<2048xf32>) outs(%[[EMPTY_2]] : tensor<2048xf32>) -> tensor<2048xf32>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<2048xf16>
// CHECK: %[[CAST_2:.*]] = hivm.hir.vcast ins(%[[DIV]] : tensor<2048xf32>) outs(%[[EMPTY_3]] : tensor<2048xf16>) round_mode = <trunc> -> tensor<2048xf16>
// CHECK: %[[EMPTY_4:.*]] = tensor.empty() : tensor<2048xf16>
// CHECK: %[[MUL:.*]] = hivm.hir.vmul ins(%[[CAST_2]], %arg1 : tensor<2048xf16>, tensor<2048xf16>) outs(%[[EMPTY_4]] : tensor<2048xf16>) -> tensor<2048xf16>
// CHECK: %[[EMPTY_5:.*]] = tensor.empty() : tensor<2048xf16>
// CHECK: %[[SUB:.*]] = hivm.hir.vsub ins(%arg0, %[[MUL]] : tensor<2048xf16>, tensor<2048xf16>) outs(%[[EMPTY_5]] : tensor<2048xf16>) -> tensor<2048xf16>
// CHECK: %[[EMPTY_6:.*]] = tensor.empty() : tensor<2048xi1>
// CHECK: %[[EMPTY_7:.*]] = tensor.empty() : tensor<2048xi16>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[CST_4]] : i16) outs(%[[EMPTY_7]] : tensor<2048xi16>) -> tensor<2048xi16>
// CHECK: %[[BITCAST:.*]] = hivm.hir.bitcast %arg1 : tensor<2048xf16> -> tensor<2048xi16>
// CHECK: %[[EMPTY_8:.*]] = tensor.empty() : tensor<2048xi16>
// CHECK: %[[AND:.*]] = hivm.hir.vand ins(%[[BITCAST]], %[[BRC]] : tensor<2048xi16>, tensor<2048xi16>) outs(%[[EMPTY_8]] : tensor<2048xi16>) -> tensor<2048xi16>
// CHECK: %[[EMPTY_9:.*]] = tensor.empty() : tensor<2048xi16>
// CHECK: %[[ADD:.*]] = hivm.hir.vadd ins(%[[AND]], %[[CST_3]] : tensor<2048xi16>, i16) outs(%[[EMPTY_9]] : tensor<2048xi16>) -> tensor<2048xi16>
// CHECK: %[[BITCAST_1:.*]] = hivm.hir.bitcast %[[ADD]] : tensor<2048xi16> -> tensor<2048xf16>
// CHECK: %[[EMPTY_10:.*]] = tensor.empty() : tensor<2048xf16>
// CHECK: %[[ABS:.*]] = hivm.hir.vabs ins(%[[BITCAST_1]] : tensor<2048xf16>) outs(%[[EMPTY_10]] : tensor<2048xf16>) -> tensor<2048xf16>
// CHECK: %[[BITCAST_2:.*]] = hivm.hir.bitcast %[[ABS]] : tensor<2048xf16> -> tensor<2048xi16>
// CHECK: %[[EMPTY_11:.*]] = tensor.empty() : tensor<2048xi16>
// CHECK: %[[MIN:.*]] = hivm.hir.vmin ins(%[[BITCAST_2]], %[[CST_2]] : tensor<2048xi16>, i16) outs(%[[EMPTY_11]] : tensor<2048xi16>) -> tensor<2048xi16>
// CHECK: %[[MUL_1:.*]] = hivm.hir.vmul ins(%[[MIN]], %[[CST_1]] : tensor<2048xi16>, i16) outs(%[[MIN]] : tensor<2048xi16>) -> tensor<2048xi16>
// CHECK: %[[ADD_1:.*]] = hivm.hir.vadd ins(%[[MUL_1]], %[[CST_2]] : tensor<2048xi16>, i16) outs(%[[MUL_1]] : tensor<2048xi16>) -> tensor<2048xi16>
// CHECK: %[[EMPTY_12:.*]] = tensor.empty() : tensor<2048xf16>
// CHECK: %[[CAST_3:.*]] = hivm.hir.vcast ins(%[[ADD_1]] : tensor<2048xi16>) outs(%[[EMPTY_12]] : tensor<2048xf16>) -> tensor<2048xf16>
// CHECK: %[[EMPTY_13:.*]] = tensor.empty() : tensor<2048xi1>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[CAST_3]], %[[CST]] : tensor<2048xf16>, f16) outs(%[[EMPTY_13]] : tensor<2048xi1>) -> tensor<2048xi1>
// CHECK: %[[NOT:.*]] = hivm.hir.vnot ins(%[[CMP]] : tensor<2048xi1>) outs(%[[EMPTY_6]] : tensor<2048xi1>) -> tensor<2048xi1>
// CHECK: %[[EMPTY_14:.*]] = tensor.empty() : tensor<2048xf16>
// CHECK: %[[SEL:.*]] = hivm.hir.vsel ins(%[[NOT]], %[[CST_5]], %[[SUB]] : tensor<2048xi1>, f16, tensor<2048xf16>) outs(%[[EMPTY_14]] : tensor<2048xf16>) -> tensor<2048xf16>
// CHECK: return %[[SEL]] : tensor<2048xf16>
func.func @test_NormalizeMod_hfusion_mod_f16(%src0: tensor<2048xf16>, %src1: tensor<2048xf16>) -> tensor<2048xf16> {
    %3 = tensor.empty() : tensor<2048xf16>
    %4 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<mod>} ins(%src0, %src1 : tensor<2048xf16>, tensor<2048xf16>) outs(%3 : tensor<2048xf16>) -> tensor<2048xf16>
    return %4 : tensor<2048xf16>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeMod_hfusion_mod_f32(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[CST_1:.*]] = arith.constant -1 : i32
// CHECK: %[[CST_2:.*]] = arith.constant 1 : i32
// CHECK: %[[CST_3:.*]] = arith.constant -2139095040 : i32
// CHECK: %[[CST_4:.*]] = arith.constant 2147483647 : i32
// CHECK: %[[CST_5:.*]] = arith.constant 0x7FC00000 : f32
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<2048xf32>
// CHECK: %[[DIV:.*]] = hivm.hir.vdiv ins(%arg0, %arg1 : tensor<2048xf32>, tensor<2048xf32>) outs(%[[EMPTY]] : tensor<2048xf32>) -> tensor<2048xf32>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<2048xf32>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%[[DIV]] : tensor<2048xf32>) outs(%[[EMPTY_1]] : tensor<2048xf32>) round_mode = <trunc> -> tensor<2048xf32>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<2048xf32>
// CHECK: %[[MUL:.*]] = hivm.hir.vmul ins(%[[CAST]], %arg1 : tensor<2048xf32>, tensor<2048xf32>) outs(%[[EMPTY_2]] : tensor<2048xf32>) -> tensor<2048xf32>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<2048xf32>
// CHECK: %[[SUB:.*]] = hivm.hir.vsub ins(%arg0, %[[MUL]] : tensor<2048xf32>, tensor<2048xf32>) outs(%[[EMPTY_3]] : tensor<2048xf32>) -> tensor<2048xf32>
// CHECK: %[[EMPTY_4:.*]] = tensor.empty() : tensor<2048xi1>
// CHECK: %[[EMPTY_5:.*]] = tensor.empty() : tensor<2048xi32>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[CST_4]] : i32) outs(%[[EMPTY_5]] : tensor<2048xi32>) -> tensor<2048xi32>
// CHECK: %[[BITCAST:.*]] = hivm.hir.bitcast %arg1 : tensor<2048xf32> -> tensor<2048xi32>
// CHECK: %[[EMPTY_6:.*]] = tensor.empty() : tensor<2048xi32>
// CHECK: %[[AND:.*]] = hivm.hir.vand ins(%[[BITCAST]], %[[BRC]] : tensor<2048xi32>, tensor<2048xi32>) outs(%[[EMPTY_6]] : tensor<2048xi32>) -> tensor<2048xi32>
// CHECK: %[[EMPTY_7:.*]] = tensor.empty() : tensor<2048xi32>
// CHECK: %[[ADD:.*]] = hivm.hir.vadd ins(%[[AND]], %[[CST_3]] : tensor<2048xi32>, i32) outs(%[[EMPTY_7]] : tensor<2048xi32>) -> tensor<2048xi32>
// CHECK: %[[BITCAST_1:.*]] = hivm.hir.bitcast %[[ADD]] : tensor<2048xi32> -> tensor<2048xf32>
// CHECK: %[[EMPTY_8:.*]] = tensor.empty() : tensor<2048xf32>
// CHECK: %[[ABS:.*]] = hivm.hir.vabs ins(%[[BITCAST_1]] : tensor<2048xf32>) outs(%[[EMPTY_8]] : tensor<2048xf32>) -> tensor<2048xf32>
// CHECK: %[[BITCAST_2:.*]] = hivm.hir.bitcast %[[ABS]] : tensor<2048xf32> -> tensor<2048xi32>
// CHECK: %[[EMPTY_9:.*]] = tensor.empty() : tensor<2048xi32>
// CHECK: %[[MIN:.*]] = hivm.hir.vmin ins(%[[BITCAST_2]], %[[CST_2]] : tensor<2048xi32>, i32) outs(%[[EMPTY_9]] : tensor<2048xi32>) -> tensor<2048xi32>
// CHECK: %[[MUL_1:.*]] = hivm.hir.vmul ins(%[[MIN]], %[[CST_1]] : tensor<2048xi32>, i32) outs(%[[MIN]] : tensor<2048xi32>) -> tensor<2048xi32>
// CHECK: %[[ADD_1:.*]] = hivm.hir.vadd ins(%[[MUL_1]], %[[CST_2]] : tensor<2048xi32>, i32) outs(%[[MUL_1]] : tensor<2048xi32>) -> tensor<2048xi32>
// CHECK: %[[EMPTY_10:.*]] = tensor.empty() : tensor<2048xf32>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%[[ADD_1]] : tensor<2048xi32>) outs(%[[EMPTY_10]] : tensor<2048xf32>) -> tensor<2048xf32>
// CHECK: %[[EMPTY_11:.*]] = tensor.empty() : tensor<2048xi1>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[CAST_1]], %[[CST]] : tensor<2048xf32>, f32) outs(%[[EMPTY_11]] : tensor<2048xi1>) -> tensor<2048xi1>
// CHECK: %[[NOT:.*]] = hivm.hir.vnot ins(%[[CMP]] : tensor<2048xi1>) outs(%[[EMPTY_4]] : tensor<2048xi1>) -> tensor<2048xi1>
// CHECK: %[[EMPTY_12:.*]] = tensor.empty() : tensor<2048xf32>
// CHECK: %[[SEL:.*]] = hivm.hir.vsel ins(%[[NOT]], %[[CST_5]], %[[SUB]] : tensor<2048xi1>, f32, tensor<2048xf32>) outs(%[[EMPTY_12]] : tensor<2048xf32>) -> tensor<2048xf32>
// CHECK: return %[[SEL]] : tensor<2048xf32>
func.func @test_NormalizeMod_hfusion_mod_f32(%src0: tensor<2048xf32>, %src1: tensor<2048xf32>) -> tensor<2048xf32> {
    %3 = tensor.empty() : tensor<2048xf32>
    %4 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<mod>} ins(%src0, %src1 : tensor<2048xf32>, tensor<2048xf32>) outs(%3 : tensor<2048xf32>) -> tensor<2048xf32>
    return %4 : tensor<2048xf32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeMod_hfusion_mod_i64
// CHECK-SAME: (%arg0: tensor<2048xi64>, %arg1: tensor<2048xi64>)
// CHECK: %[[empty:.*]] = tensor.empty() : tensor<2048xi64>
// CHECK: %[[vmod:.*]] = hivm.hir.vmod ins(%arg0, %arg1 : tensor<2048xi64>, tensor<2048xi64>) outs(%[[empty]] : tensor<2048xi64>) -> tensor<2048xi64>
// CHECK: return %[[vmod]] : tensor<2048xi64>
func.func @test_NormalizeMod_hfusion_mod_i64(%src0: tensor<2048xi64>, %src1: tensor<2048xi64>) -> tensor<2048xi64> {
    %3 = tensor.empty() : tensor<2048xi64>
    %4 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<mod>} ins(%src0, %src1 : tensor<2048xi64>, tensor<2048xi64>) outs(%3 : tensor<2048xi64>) -> tensor<2048xi64>
    return %4 : tensor<2048xi64>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeMod_hfusion_mod_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<2048xi16>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<2048xi16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<2048xi8>) outs(%[[EMPTY_1]] : tensor<2048xi16>) -> tensor<2048xi16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<2048xi16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%arg1 : tensor<2048xi8>) outs(%[[EMPTY_2]] : tensor<2048xi16>) -> tensor<2048xi16>
// CHECK: %[[MOD:.*]] = hivm.hir.vmod ins(%[[CAST]], %[[CAST_1]] : tensor<2048xi16>, tensor<2048xi16>) outs(%[[EMPTY]] : tensor<2048xi16>) -> tensor<2048xi16>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<2048xi8>
// CHECK: %[[CAST_2:.*]] = hivm.hir.vcast ins(%[[MOD]] : tensor<2048xi16>) outs(%[[EMPTY_3]] : tensor<2048xi8>) round_mode = <truncwithoverflow> -> tensor<2048xi8>
// CHECK: return %[[CAST_2]] : tensor<2048xi8>
func.func @test_NormalizeMod_hfusion_mod_i8(%src0: tensor<2048xi8>, %src1: tensor<2048xi8>) -> tensor<2048xi8> {
    %3 = tensor.empty() : tensor<2048xi8>
    %4 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<mod>} ins(%src0, %src1 : tensor<2048xi8>, tensor<2048xi8>) outs(%3 : tensor<2048xi8>) -> tensor<2048xi8>
    return %4 : tensor<2048xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeMod_hfusion_modui_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<2048xi16>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<2048xi16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<2048xi8>) outs(%[[EMPTY_1]] : tensor<2048xi16>) cast = <cast_unsigned> -> tensor<2048xi16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<2048xi16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%arg1 : tensor<2048xi8>) outs(%[[EMPTY_2]] : tensor<2048xi16>) cast = <cast_unsigned> -> tensor<2048xi16>
// CHECK: %[[MODUI:.*]] = hivm.hir.vmodui ins(%[[CAST]], %[[CAST_1]] : tensor<2048xi16>, tensor<2048xi16>) outs(%[[EMPTY]] : tensor<2048xi16>) -> tensor<2048xi16>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<2048xi8>
// CHECK: %[[CAST_2:.*]] = hivm.hir.vcast ins(%[[MODUI]] : tensor<2048xi16>) outs(%[[EMPTY_3]] : tensor<2048xi8>) round_mode = <truncwithoverflow> cast = <cast_unsigned> -> tensor<2048xi8>
// CHECK: return %[[CAST_2]] : tensor<2048xi8>
func.func @test_NormalizeMod_hfusion_modui_i8(%src0: tensor<2048xi8>, %src1: tensor<2048xi8>) -> tensor<2048xi8> {
    %3 = tensor.empty() : tensor<2048xi8>
    %4 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<modui>} ins(%src0, %src1 : tensor<2048xi8>, tensor<2048xi8>) outs(%3 : tensor<2048xi8>) -> tensor<2048xi8>
    return %4 : tensor<2048xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeMod_i8_elemwise_mod(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<64xi16>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<64xi16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<64xi8>) outs(%[[EMPTY_1]] : tensor<64xi16>) -> tensor<64xi16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<64xi16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%arg1 : tensor<64xi8>) outs(%[[EMPTY_2]] : tensor<64xi16>) -> tensor<64xi16>
// CHECK: %[[MOD:.*]] = hivm.hir.vmod ins(%[[CAST]], %[[CAST_1]] : tensor<64xi16>, tensor<64xi16>) outs(%[[EMPTY]] : tensor<64xi16>) -> tensor<64xi16>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<64xi8>
// CHECK: %[[CAST_2:.*]] = hivm.hir.vcast ins(%[[MOD]] : tensor<64xi16>) outs(%[[EMPTY_3]] : tensor<64xi8>) round_mode = <truncwithoverflow> -> tensor<64xi8>
// CHECK: return %[[CAST_2]] : tensor<64xi8>
func.func @test_NormalizeMod_i8_elemwise_mod(%arg0: tensor<64xi8>, %arg1: tensor<64xi8>) -> tensor<64xi8> {
  %0 = tensor.empty() : tensor<64xi8>
  %1 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<mod>}
                                ins(%arg0, %arg1 : tensor<64xi8>, tensor<64xi8>)
                                outs(%0 : tensor<64xi8>) -> tensor<64xi8>
  return %1 : tensor<64xi8>
}
