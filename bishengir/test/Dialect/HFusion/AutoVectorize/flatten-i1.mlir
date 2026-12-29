// RUN: bishengir-opt %s --hfusion-flatten-ops="flatten-mode=tidy register-based=true" 2>&1 | FileCheck %s

// -----


// CHECK-LABEL: func.func private @where_mask_no_collapse(
// CHECK-NOT: into tensor<32xi1>
// CHECK: hfusion.select ins({{.*}} : tensor<8x4xi1>, f16, f16)
func.func private @where_mask_no_collapse(
    %mask: tensor<8x4xi1>, %f0: tensor<8x4xf16>,
    %f1: tensor<8x4x2xf16>, %m1: tensor<8x4x2xi1>,
    %c2: tensor<2xi1>, %f2: tensor<2xf16>,
    %f3: tensor<8x4x2x3xf16>, %m3: tensor<8x4x2x3xi1>,
    %c3: tensor<3xi1>, %f4: tensor<3xf16>,
    %out: tensor<8x4x2x3xi8>) -> tensor<8x4x2x3xi8> {
  %cst = arith.constant -1.000000e+00 : f16
  %cst_0 = arith.constant 0.000000e+00 : f16
  %0 = hfusion.select ins(%mask, %cst, %cst_0 : tensor<8x4xi1>, f16, f16) outs(%f0 : tensor<8x4xf16>) -> tensor<8x4xf16>
  %broadcasted = linalg.broadcast ins(%0 : tensor<8x4xf16>) outs(%f1 : tensor<8x4x2xf16>) dimensions = [2]
  %1 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%broadcasted, %cst_0 : tensor<8x4x2xf16>, f16) outs(%m1 : tensor<8x4x2xi1>) -> tensor<8x4x2xi1>
  %2 = hfusion.select ins(%c2, %cst, %cst_0 : tensor<2xi1>, f16, f16) outs(%f2 : tensor<2xf16>) -> tensor<2xf16>
  %broadcasted_1 = linalg.broadcast ins(%2 : tensor<2xf16>) outs(%f1 : tensor<8x4x2xf16>) dimensions = [0, 1]
  %3 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%broadcasted_1, %cst_0 : tensor<8x4x2xf16>, f16) outs(%m1 : tensor<8x4x2xi1>) -> tensor<8x4x2xi1>
  %4 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%1, %3 : tensor<8x4x2xi1>, tensor<8x4x2xi1>) outs(%m1 : tensor<8x4x2xi1>) -> tensor<8x4x2xi1>
  %5 = hfusion.select ins(%4, %cst, %cst_0 : tensor<8x4x2xi1>, f16, f16) outs(%f1 : tensor<8x4x2xf16>) -> tensor<8x4x2xf16>
  %broadcasted_2 = linalg.broadcast ins(%5 : tensor<8x4x2xf16>) outs(%f3 : tensor<8x4x2x3xf16>) dimensions = [3]
  %6 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%broadcasted_2, %cst_0 : tensor<8x4x2x3xf16>, f16) outs(%m3 : tensor<8x4x2x3xi1>) -> tensor<8x4x2x3xi1>
  %7 = hfusion.select ins(%c3, %cst, %cst_0 : tensor<3xi1>, f16, f16) outs(%f4 : tensor<3xf16>) -> tensor<3xf16>
  %broadcasted_3 = linalg.broadcast ins(%7 : tensor<3xf16>) outs(%f3 : tensor<8x4x2x3xf16>) dimensions = [0, 1, 2]
  %8 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%broadcasted_3, %cst_0 : tensor<8x4x2x3xf16>, f16) outs(%m3 : tensor<8x4x2x3xi1>) -> tensor<8x4x2x3xi1>
  %9 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%6, %8 : tensor<8x4x2x3xi1>, tensor<8x4x2x3xi1>) outs(%m3 : tensor<8x4x2x3xi1>) -> tensor<8x4x2x3xi1>
  %10 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%9 : tensor<8x4x2x3xi1>) outs(%out : tensor<8x4x2x3xi8>) -> tensor<8x4x2x3xi8>
  return %10 : tensor<8x4x2x3xi8>
}


// -----


// CHECK-LABEL: func.func private @returned_subbyte_mask(
// CHECK: hfusion.compare {{.*}} -> tensor<14x9x9xi1>
func.func private @returned_subbyte_mask(%data: tensor<14x9x9xi32>, %zero: i32, %dst: tensor<14x9x9xi1>) -> tensor<14x9x9xi1> {
  %mask = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%data, %zero : tensor<14x9x9xi32>, i32) outs(%dst : tensor<14x9x9xi1>) -> tensor<14x9x9xi1>
  return %mask : tensor<14x9x9xi1>
}

// CHECK-LABEL: func.func private @local_subbyte_mask(
// CHECK: %[[MASK:.*]] = hfusion.compare {{.*}} -> tensor<64x2xi1>
// CHECK: hfusion.select ins(%[[MASK]], {{.*}} : tensor<64x2xi1>, tensor<64x2xi32>, tensor<64x2xi32>)
// CHECK: linalg.reduce {{.*}} dimensions = [1]
func.func private @local_subbyte_mask(%arg0: tensor<2x2x2x2x2x2x2xf32>, %arg1: tensor<2x2x2x2x2x2x2xi32>, %arg2: i32, %arg3: tensor<2x2x2x2x2x2x2xi1>, %arg4: i32, %arg5: i32, %arg6: tensor<2x2x2x2x2x2x2xi64>, %arg7: tensor<2x2x2x2x2x2x2xi32>, %arg8: i64, %arg9: i64, %arg10: i64, %arg11: tensor<2x2x2x2x2x2x2xi64>, %arg12: tensor<2x2x2x2x2x2xi64>, %arg13: tensor<2x2x2x2x2x2x2xi64>, %arg14: tensor<2x2x2x2x2x2xi64>) -> (tensor<2x2x2x2x2x2x2xi64>, tensor<2x2x2x2x2x2xi64>, tensor<2x2x2x2x2x2xi64>) {
  %c0_i32 = arith.constant 0 : i32
  %c-1_i32 = arith.constant -1 : i32
  %c-2147483648_i32 = arith.constant -2147483648 : i32
  %c-1_i64 = arith.constant -1 : i64
  %c4294967295_i64 = arith.constant 4294967295 : i64
  %c32_i64 = arith.constant 32 : i64
  %0 = hfusion.bitcast ins(%arg0 : tensor<2x2x2x2x2x2x2xf32>) outs(%arg1 : tensor<2x2x2x2x2x2x2xi32>) -> tensor<2x2x2x2x2x2x2xi32>
  %1 = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%0, %c0_i32 : tensor<2x2x2x2x2x2x2xi32>, i32) outs(%arg3 : tensor<2x2x2x2x2x2x2xi1>) -> tensor<2x2x2x2x2x2x2xi1>
  %2 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<vnot>} ins(%0 : tensor<2x2x2x2x2x2x2xi32>) outs(%0 : tensor<2x2x2x2x2x2x2xi32>) -> tensor<2x2x2x2x2x2x2xi32>
  %3 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vxor>} ins(%2, %c-2147483648_i32 : tensor<2x2x2x2x2x2x2xi32>, i32) outs(%arg1 : tensor<2x2x2x2x2x2x2xi32>) -> tensor<2x2x2x2x2x2x2xi32>
  %4 = hfusion.select ins(%1, %3, %0 : tensor<2x2x2x2x2x2x2xi1>, tensor<2x2x2x2x2x2x2xi32>, tensor<2x2x2x2x2x2x2xi32>) outs(%arg1 : tensor<2x2x2x2x2x2x2xi32>) -> tensor<2x2x2x2x2x2x2xi32>
  %5 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%4 : tensor<2x2x2x2x2x2x2xi32>) outs(%arg6 : tensor<2x2x2x2x2x2x2xi64>) -> tensor<2x2x2x2x2x2x2xi64>
  %6 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg7 : tensor<2x2x2x2x2x2x2xi32>) outs(%arg6 : tensor<2x2x2x2x2x2x2xi64>) -> tensor<2x2x2x2x2x2x2xi64>
  %7 = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%6, %c-1_i64 : tensor<2x2x2x2x2x2x2xi64>, i64) outs(%arg6 : tensor<2x2x2x2x2x2x2xi64>) -> tensor<2x2x2x2x2x2x2xi64>
  %8 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%c4294967295_i64, %7 : i64, tensor<2x2x2x2x2x2x2xi64>) outs(%arg6 : tensor<2x2x2x2x2x2x2xi64>) -> tensor<2x2x2x2x2x2x2xi64>
  %9 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shli>} ins(%5, %c32_i64 : tensor<2x2x2x2x2x2x2xi64>, i64) outs(%arg6 : tensor<2x2x2x2x2x2x2xi64>) -> tensor<2x2x2x2x2x2x2xi64>
  %10 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vor>} ins(%9, %8 : tensor<2x2x2x2x2x2x2xi64>, tensor<2x2x2x2x2x2x2xi64>) outs(%arg6 : tensor<2x2x2x2x2x2x2xi64>) -> tensor<2x2x2x2x2x2x2xi64>
  %11 = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%10, %arg11 : tensor<2x2x2x2x2x2x2xi64>, tensor<2x2x2x2x2x2x2xi64>) outs(%arg6 : tensor<2x2x2x2x2x2x2xi64>) -> tensor<2x2x2x2x2x2x2xi64>
  %reduced = linalg.reduce ins(%11 : tensor<2x2x2x2x2x2x2xi64>) outs(%arg12 : tensor<2x2x2x2x2x2xi64>) dimensions = [6]
    (%in: i64, %init: i64) {
      %13 = arith.addi %in, %init : i64
      linalg.yield %13 : i64
    }
  %12 = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%10, %arg13 : tensor<2x2x2x2x2x2x2xi64>, tensor<2x2x2x2x2x2x2xi64>) outs(%arg6 : tensor<2x2x2x2x2x2x2xi64>) -> tensor<2x2x2x2x2x2x2xi64>
  %reduced_0 = linalg.reduce ins(%12 : tensor<2x2x2x2x2x2x2xi64>) outs(%arg14 : tensor<2x2x2x2x2x2xi64>) dimensions = [6]
    (%in: i64, %init: i64) {
      %13 = arith.addi %in, %init : i64
      linalg.yield %13 : i64
    }
  return %10, %reduced, %reduced_0 : tensor<2x2x2x2x2x2x2xi64>, tensor<2x2x2x2x2x2xi64>, tensor<2x2x2x2x2x2xi64>
}

// -----

// CHECK-LABEL: func.func private @where_mask_byte_collapse(
// CHECK: hfusion.select ins({{.*}} : tensor<64xi1>, f16, f16)
func.func private @where_mask_byte_collapse(%mask: tensor<8x8xi1>, %a: f16, %b: f16, %dst: tensor<8x8xf16>) -> tensor<8x8xf16> {
  %result = hfusion.select ins(%mask, %a, %b : tensor<8x8xi1>, f16, f16) outs(%dst : tensor<8x8xf16>) -> tensor<8x8xf16>
  return %result : tensor<8x8xf16>
}

// -----

// CHECK-LABEL: func.func private @where_mask_connected_to_subbyte(
// CHECK: tensor.collapse_shape %{{.*}} {{\[\[}}0, 1]] : tensor<8x8xi1> into tensor<64xi1>
// CHECK: hfusion.select ins({{.*}} : tensor<64xi1>, f16, f16)
func.func private @where_mask_connected_to_subbyte(
    %mask: tensor<8x8xi1>, %f0: tensor<8x8xf16>,
    %f1: tensor<8x8x2xf16>, %m1: tensor<8x8x2xi1>,
    %c2: tensor<2xi1>, %f2: tensor<2xf16>,
    %f3: tensor<8x8x2x3xf16>, %m3: tensor<8x8x2x3xi1>,
    %c3: tensor<3xi1>, %f4: tensor<3xf16>,
    %out: tensor<8x8x2x3xi8>) -> tensor<8x8x2x3xi8> {
  %cst = arith.constant -1.000000e+00 : f16
  %cst_0 = arith.constant 0.000000e+00 : f16
  %0 = hfusion.select ins(%mask, %cst, %cst_0 : tensor<8x8xi1>, f16, f16) outs(%f0 : tensor<8x8xf16>) -> tensor<8x8xf16>
  %broadcasted = linalg.broadcast ins(%0 : tensor<8x8xf16>) outs(%f1 : tensor<8x8x2xf16>) dimensions = [2]
  %1 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%broadcasted, %cst_0 : tensor<8x8x2xf16>, f16) outs(%m1 : tensor<8x8x2xi1>) -> tensor<8x8x2xi1>
  %2 = hfusion.select ins(%c2, %cst, %cst_0 : tensor<2xi1>, f16, f16) outs(%f2 : tensor<2xf16>) -> tensor<2xf16>
  %broadcasted_1 = linalg.broadcast ins(%2 : tensor<2xf16>) outs(%f1 : tensor<8x8x2xf16>) dimensions = [0, 1]
  %3 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%broadcasted_1, %cst_0 : tensor<8x8x2xf16>, f16) outs(%m1 : tensor<8x8x2xi1>) -> tensor<8x8x2xi1>
  %4 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%1, %3 : tensor<8x8x2xi1>, tensor<8x8x2xi1>) outs(%m1 : tensor<8x8x2xi1>) -> tensor<8x8x2xi1>
  %5 = hfusion.select ins(%4, %cst, %cst_0 : tensor<8x8x2xi1>, f16, f16) outs(%f1 : tensor<8x8x2xf16>) -> tensor<8x8x2xf16>
  %broadcasted_2 = linalg.broadcast ins(%5 : tensor<8x8x2xf16>) outs(%f3 : tensor<8x8x2x3xf16>) dimensions = [3]
  %6 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%broadcasted_2, %cst_0 : tensor<8x8x2x3xf16>, f16) outs(%m3 : tensor<8x8x2x3xi1>) -> tensor<8x8x2x3xi1>
  %7 = hfusion.select ins(%c3, %cst, %cst_0 : tensor<3xi1>, f16, f16) outs(%f4 : tensor<3xf16>) -> tensor<3xf16>
  %broadcasted_3 = linalg.broadcast ins(%7 : tensor<3xf16>) outs(%f3 : tensor<8x8x2x3xf16>) dimensions = [0, 1, 2]
  %8 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%broadcasted_3, %cst_0 : tensor<8x8x2x3xf16>, f16) outs(%m3 : tensor<8x8x2x3xi1>) -> tensor<8x8x2x3xi1>
  %9 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%6, %8 : tensor<8x8x2x3xi1>, tensor<8x8x2x3xi1>) outs(%m3 : tensor<8x8x2x3xi1>) -> tensor<8x8x2x3xi1>
  %10 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%9 : tensor<8x8x2x3xi1>) outs(%out : tensor<8x8x2x3xi8>) -> tensor<8x8x2x3xi8>
  return %10 : tensor<8x8x2x3xi8>
}

// -----

// A locally produced sub-byte i1 select mask connected to a row-sensitive
// consumer must keep its row boundaries: flattening it would also flatten the
// connected select operands/result and break the cumulative layout.
// CHECK-LABEL: func.func private @local_subbyte_select_mask(
// CHECK: %[[MASK:.*]] = hfusion.compare {{.*}} -> tensor<5x5xi1>
// CHECK: hfusion.select ins(%[[MASK]], {{.*}} : tensor<5x5xi1>, tensor<5x5xi32>, i32) outs({{.*}} : tensor<5x5xi32>) -> tensor<5x5xi32>
// CHECK: hfusion.cumsum {{.*}} : tensor<5x5xi32> cum_dims = [1]
// CHECK-NOT: tensor.collapse_shape
func.func private @local_subbyte_select_mask(%arg0: tensor<5x5xi8>, %arg1: tensor<5x5xi32>, %arg2: tensor<5x5xi1>, %arg3: tensor<5x5xi32>) -> tensor<5x5xi32> {
  %c0_i8 = arith.constant 0 : i8
  %c0_i32 = arith.constant 0 : i32
  %0 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%arg0, %c0_i8 : tensor<5x5xi8>, i8) outs(%arg2 : tensor<5x5xi1>) -> tensor<5x5xi1>
  %1 = hfusion.select ins(%0, %arg1, %c0_i32 : tensor<5x5xi1>, tensor<5x5xi32>, i32) outs(%arg3 : tensor<5x5xi32>) -> tensor<5x5xi32>
  %2 = hfusion.cumsum %1 : tensor<5x5xi32> cum_dims = [1] reverse = false -> tensor<5x5xi32>
  return %2 : tensor<5x5xi32>
}

// -----

// A sub-byte select mask with at most one non-unit dimension has no row
// boundaries to preserve and must still collapse to 1D.
// CHECK-LABEL: func.func private @local_subbyte_select_mask_unit_inner_dim(
// CHECK: tensor.collapse_shape %{{.*}} {{\[\[}}0, 1]] : tensor<64x1xi1> into tensor<64xi1>
// CHECK: %[[MASK:.*]] = hfusion.compare {{.*}} -> tensor<64xi1>
// CHECK: hfusion.select ins(%[[MASK]], {{.*}} : tensor<64xi1>, tensor<64xi32>, i32) outs({{.*}} : tensor<64xi32>) -> tensor<64xi32>
func.func private @local_subbyte_select_mask_unit_inner_dim(%arg0: tensor<64x1xi8>, %arg1: tensor<64x1xi32>, %arg2: tensor<64x1xi1>, %arg3: tensor<64x1xi32>) -> tensor<64x1xi32> {
  %c0_i8 = arith.constant 0 : i8
  %c0_i32 = arith.constant 0 : i32
  %0 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%arg0, %c0_i8 : tensor<64x1xi8>, i8) outs(%arg2 : tensor<64x1xi1>) -> tensor<64x1xi1>
  %1 = hfusion.select ins(%0, %arg1, %c0_i32 : tensor<64x1xi1>, tensor<64x1xi32>, i32) outs(%arg3 : tensor<64x1xi32>) -> tensor<64x1xi32>
  return %1 : tensor<64x1xi32>
}

// -----

// A sub-byte i1 mask passed as an argument to an outlined (private) function
// still has to preserve its row boundary. Merge outer dimensions, but keep the
// innermost non-byte-aligned dimension separate.
// CHECK-LABEL: func.func private @outlined_subbyte_mask_arg(
// CHECK: %[[MASK:.*]] = tensor.collapse_shape %{{.*}} {{\[\[}}0, 1], [2]] : tensor<4x10x2xi1> into tensor<40x2xi1>
// CHECK: hfusion.elemwise_binary {{.*}} tensor<40x2xi1>, tensor<40x2xi1>) outs({{.*}} : tensor<40x2xi1>)
// CHECK: hfusion.cast {{.*}} ins({{.*}} : tensor<40x2xi1>) outs({{.*}} : tensor<40x2xi8>) -> tensor<40x2xi8>
// CHECK-NOT: tensor<4x20xi1>
// CHECK-NOT: tensor<80xi1>
func.func private @outlined_subbyte_mask_arg(
    %mask: tensor<4x10x2xi1>, %other: tensor<4x10x2xi1>,
    %out16: tensor<4x10x2xi1>, %out8: tensor<4x10x2xi8>) -> tensor<4x10x2xi8> {
  %0 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%mask, %other : tensor<4x10x2xi1>, tensor<4x10x2xi1>) outs(%out16 : tensor<4x10x2xi1>) -> tensor<4x10x2xi1>
  %1 = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>} ins(%0 : tensor<4x10x2xi1>) outs(%out8 : tensor<4x10x2xi8>) -> tensor<4x10x2xi8>
  return %1 : tensor<4x10x2xi8>
}

// -----

// A byte-aligned i1 mask argument should still be allowed to collapse fully.
// CHECK-LABEL: func.func private @outlined_byte_aligned_mask_arg(
// CHECK: hfusion.elemwise_binary {{.*}} tensor<64xi1>, tensor<64xi1>) outs({{.*}} : tensor<64xi1>)
func.func private @outlined_byte_aligned_mask_arg(
    %mask: tensor<8x8xi1>, %other: tensor<8x8xi1>,
    %out16: tensor<8x8xi1>, %out8: tensor<8x8xi8>) -> tensor<8x8xi8> {
  %0 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%mask, %other : tensor<8x8xi1>, tensor<8x8xi1>) outs(%out16 : tensor<8x8xi1>) -> tensor<8x8xi1>
  %1 = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>} ins(%0 : tensor<8x8xi1>) outs(%out8 : tensor<8x8xi8>) -> tensor<8x8xi8>
  return %1 : tensor<8x8xi8>
}

// -----

// A local sub-byte select mask whose total bit count is byte aligned and whose
// connected chain is pure elementwise can collapse fully to 1D.
// CHECK-LABEL: func.func @flat_byte_aligned_local_select_mask(
// CHECK: %[[MASK:.*]] = hfusion.compare {{.*}} -> tensor<24xi1>
// CHECK: hfusion.select ins(%[[MASK]], {{.*}} : tensor<24xi1>, tensor<24xi32>, i32) outs({{.*}} : tensor<24xi32>) -> tensor<24xi32>
func.func @flat_byte_aligned_local_select_mask(
    %arg0: tensor<4x6xi8>, %arg1: tensor<4x6xi32>, %arg2: tensor<4x6xi1>,
    %arg3: tensor<4x6xi32>) -> tensor<4x6xi32> {
  %c0_i8 = arith.constant 0 : i8
  %c0_i32 = arith.constant 0 : i32
  %0 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%arg0, %c0_i8 : tensor<4x6xi8>, i8) outs(%arg2 : tensor<4x6xi1>) -> tensor<4x6xi1>
  %1 = hfusion.select ins(%0, %arg1, %c0_i32 : tensor<4x6xi1>, tensor<4x6xi32>, i32) outs(%arg3 : tensor<4x6xi32>) -> tensor<4x6xi32>
  return %1 : tensor<4x6xi32>
}

// -----

// Even with a byte-aligned total bit count, a connected row-sensitive op such
// as cumsum must keep the sub-byte i1 row boundary.
// CHECK-LABEL: func.func private @row_sensitive_byte_aligned_local_select_mask(
// CHECK: %[[MASK:.*]] = hfusion.compare {{.*}} -> tensor<4x6xi1>
// CHECK: hfusion.select ins(%[[MASK]], {{.*}} : tensor<4x6xi1>, tensor<4x6xi32>, i32) outs({{.*}} : tensor<4x6xi32>) -> tensor<4x6xi32>
// CHECK: hfusion.cumsum {{.*}} : tensor<4x6xi32> cum_dims = [1]
func.func private @row_sensitive_byte_aligned_local_select_mask(
    %arg0: tensor<4x6xi8>, %arg1: tensor<4x6xi32>, %arg2: tensor<4x6xi1>,
    %arg3: tensor<4x6xi32>) -> tensor<4x6xi32> {
  %c0_i8 = arith.constant 0 : i8
  %c0_i32 = arith.constant 0 : i32
  %0 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%arg0, %c0_i8 : tensor<4x6xi8>, i8) outs(%arg2 : tensor<4x6xi1>) -> tensor<4x6xi1>
  %1 = hfusion.select ins(%0, %arg1, %c0_i32 : tensor<4x6xi1>, tensor<4x6xi32>, i32) outs(%arg3 : tensor<4x6xi32>) -> tensor<4x6xi32>
  %2 = hfusion.cumsum %1 : tensor<4x6xi32> cum_dims = [1] reverse = false -> tensor<4x6xi32>
  return %2 : tensor<4x6xi32>
}

// -----

// A pure local elementwise chain does not need byte-aligned total bit counts:
// i1 masks stay in predicate registers rather than UB row buffers.
// CHECK-LABEL: func.func @flat_elementwise_subbyte_mask(
// CHECK: %[[MASK:.*]] = hfusion.compare {{.*}} -> tensor<20xi1>
// CHECK: hfusion.select ins(%[[MASK]], {{.*}} : tensor<20xi1>, tensor<20xi32>, i32)
func.func @flat_elementwise_subbyte_mask(
    %arg0: tensor<4x5xi8>, %arg1: tensor<4x5xi32>, %arg2: tensor<4x5xi1>,
    %arg3: tensor<4x5xi32>) -> tensor<4x5xi32> {
  %c0_i8 = arith.constant 0 : i8
  %c0_i32 = arith.constant 0 : i32
  %0 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%arg0, %c0_i8 : tensor<4x5xi8>, i8) outs(%arg2 : tensor<4x5xi1>) -> tensor<4x5xi1>
  %1 = hfusion.select ins(%0, %arg1, %c0_i32 : tensor<4x5xi1>, tensor<4x5xi32>, i32) outs(%arg3 : tensor<4x5xi32>) -> tensor<4x5xi32>
  return %1 : tensor<4x5xi32>
}
