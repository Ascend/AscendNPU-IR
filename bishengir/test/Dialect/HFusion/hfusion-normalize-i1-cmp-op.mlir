// RUN: bishengir-opt --hfusion-normalize-ops %s -split-input-file -verify-diagnostics | FileCheck %s

// i1 operands only hold 0/1, so the unsigned compare predicates are equivalent
// to the signed ones. They must be mapped when the operands are normalized to
// f16, otherwise the rebuilt hfusion.compare has no lowering and aborts the
// process (llvm::report_fatal_error in buildCompareFn).
//
// https://github.com/triton-lang/triton-ascend/issues/2989

// CHECK-LABEL: func.func @test_i1_compare_ugt
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4xi1>, %[[ARG1:.*]]: tensor<4xi1>)
// CHECK: %[[I0:.*]] = tensor.empty() : tensor<4xf16>
// CHECK: %[[CAST0:.*]] = hfusion.cast {{.*}} ins(%[[ARG0]] : tensor<4xi1>) outs(%[[I0]] : tensor<4xf16>) -> tensor<4xf16>
// CHECK: %[[I1:.*]] = tensor.empty() : tensor<4xf16>
// CHECK: %[[CAST1:.*]] = hfusion.cast {{.*}} ins(%[[ARG1]] : tensor<4xi1>) outs(%[[I1]] : tensor<4xf16>) -> tensor<4xf16>
// CHECK: %[[I2:.*]] = tensor.empty() : tensor<4xi1>
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vgt>} ins(%[[CAST0]], %[[CAST1]] : tensor<4xf16>, tensor<4xf16>) outs(%[[I2]] : tensor<4xi1>) -> tensor<4xi1>
// CHECK: return %[[CMP]] : tensor<4xi1>
func.func @test_i1_compare_ugt(%a: tensor<4xi1>, %b: tensor<4xi1>) -> tensor<4xi1> {
  %0 = tensor.empty() : tensor<4xi1>
  %1 = hfusion.compare {compare_fn = #hfusion.compare_fn<vugt>} ins(%a, %b : tensor<4xi1>, tensor<4xi1>) outs(%0 : tensor<4xi1>) -> tensor<4xi1>
  return %1 : tensor<4xi1>
}

// -----

// CHECK-LABEL: func.func @test_i1_compare_ult
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins({{.*}} : tensor<4xf16>, tensor<4xf16>) outs({{.*}} : tensor<4xi1>) -> tensor<4xi1>
func.func @test_i1_compare_ult(%a: tensor<4xi1>, %b: tensor<4xi1>) -> tensor<4xi1> {
  %0 = tensor.empty() : tensor<4xi1>
  %1 = hfusion.compare {compare_fn = #hfusion.compare_fn<vult>} ins(%a, %b : tensor<4xi1>, tensor<4xi1>) outs(%0 : tensor<4xi1>) -> tensor<4xi1>
  return %1 : tensor<4xi1>
}

// -----

// CHECK-LABEL: func.func @test_i1_compare_uge
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vge>} ins({{.*}} : tensor<4xf16>, tensor<4xf16>) outs({{.*}} : tensor<4xi1>) -> tensor<4xi1>
func.func @test_i1_compare_uge(%a: tensor<4xi1>, %b: tensor<4xi1>) -> tensor<4xi1> {
  %0 = tensor.empty() : tensor<4xi1>
  %1 = hfusion.compare {compare_fn = #hfusion.compare_fn<vuge>} ins(%a, %b : tensor<4xi1>, tensor<4xi1>) outs(%0 : tensor<4xi1>) -> tensor<4xi1>
  return %1 : tensor<4xi1>
}

// -----

// CHECK-LABEL: func.func @test_i1_compare_ule
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vle>} ins({{.*}} : tensor<4xf16>, tensor<4xf16>) outs({{.*}} : tensor<4xi1>) -> tensor<4xi1>
func.func @test_i1_compare_ule(%a: tensor<4xi1>, %b: tensor<4xi1>) -> tensor<4xi1> {
  %0 = tensor.empty() : tensor<4xi1>
  %1 = hfusion.compare {compare_fn = #hfusion.compare_fn<vule>} ins(%a, %b : tensor<4xi1>, tensor<4xi1>) outs(%0 : tensor<4xi1>) -> tensor<4xi1>
  return %1 : tensor<4xi1>
}

// -----

// Signed predicates are already floating point friendly, they must be left
// untouched.
// CHECK-LABEL: func.func @test_i1_compare_sgt_unchanged
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vgt>} ins({{.*}} : tensor<4xf16>, tensor<4xf16>) outs({{.*}} : tensor<4xi1>) -> tensor<4xi1>
func.func @test_i1_compare_sgt_unchanged(%a: tensor<4xi1>, %b: tensor<4xi1>) -> tensor<4xi1> {
  %0 = tensor.empty() : tensor<4xi1>
  %1 = hfusion.compare {compare_fn = #hfusion.compare_fn<vgt>} ins(%a, %b : tensor<4xi1>, tensor<4xi1>) outs(%0 : tensor<4xi1>) -> tensor<4xi1>
  return %1 : tensor<4xi1>
}

// -----

// CHECK-LABEL: func.func @test_i1_compare_eq_unchanged
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<veq>} ins({{.*}} : tensor<4xf16>, tensor<4xf16>) outs({{.*}} : tensor<4xi1>) -> tensor<4xi1>
func.func @test_i1_compare_eq_unchanged(%a: tensor<4xi1>, %b: tensor<4xi1>) -> tensor<4xi1> {
  %0 = tensor.empty() : tensor<4xi1>
  %1 = hfusion.compare {compare_fn = #hfusion.compare_fn<veq>} ins(%a, %b : tensor<4xi1>, tensor<4xi1>) outs(%0 : tensor<4xi1>) -> tensor<4xi1>
  return %1 : tensor<4xi1>
}

// -----

// i8/i32 unsigned compares are handled by their own pattern; assert their
// existing result so this fix cannot change them.
// CHECK-LABEL: func.func @test_i8_compare_ugt
// CHECK: %[[CAST0:.*]] = hfusion.cast {{.*cast_unsigned.*}} ins({{.*}} : tensor<4xi8>) outs({{.*}} : tensor<4xf16>) -> tensor<4xf16>
// CHECK: %[[CAST1:.*]] = hfusion.cast {{.*cast_unsigned.*}} ins({{.*}} : tensor<4xi8>) outs({{.*}} : tensor<4xf16>) -> tensor<4xf16>
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vgt>} ins(%[[CAST0]], %[[CAST1]] : tensor<4xf16>, tensor<4xf16>) outs({{.*}} : tensor<4xi1>) -> tensor<4xi1>
func.func @test_i8_compare_ugt(%a: tensor<4xi8>, %b: tensor<4xi8>) -> tensor<4xi1> {
  %0 = tensor.empty() : tensor<4xi1>
  %1 = hfusion.compare {compare_fn = #hfusion.compare_fn<vugt>} ins(%a, %b : tensor<4xi8>, tensor<4xi8>) outs(%0 : tensor<4xi1>) -> tensor<4xi1>
  return %1 : tensor<4xi1>
}

// -----

// CHECK-LABEL: func.func @test_i32_compare_ugt
// CHECK: %[[CAST0:.*]] = hfusion.cast {{.*cast_unsigned.*}} ins({{.*}} : tensor<4xi32>) outs({{.*}} : tensor<4xi64>) -> tensor<4xi64>
// CHECK: %[[CAST1:.*]] = hfusion.cast {{.*cast_unsigned.*}} ins({{.*}} : tensor<4xi32>) outs({{.*}} : tensor<4xi64>) -> tensor<4xi64>
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vgt>} ins(%[[CAST0]], %[[CAST1]] : tensor<4xi64>, tensor<4xi64>) outs({{.*}} : tensor<4xi1>) -> tensor<4xi1>
func.func @test_i32_compare_ugt(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi1> {
  %0 = tensor.empty() : tensor<4xi1>
  %1 = hfusion.compare {compare_fn = #hfusion.compare_fn<vugt>} ins(%a, %b : tensor<4xi32>, tensor<4xi32>) outs(%0 : tensor<4xi1>) -> tensor<4xi1>
  return %1 : tensor<4xi1>
}
