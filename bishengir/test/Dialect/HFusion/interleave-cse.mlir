// RUN: bishengir-opt %s --cse | FileCheck %s

// Interleaving preserves the order of its inputs: interleave(x, y) and
// interleave(y, x) must not be merged. Identical ordered inputs may be merged.
// CHECK-LABEL: func.func @interleave_input_order(
// CHECK-SAME: %[[X:.*]]: tensor<16x32x1xf32>, %[[Y:.*]]: tensor<16x32x1xf32>
// CHECK: %[[XY:.*]] = hfusion.interleave %[[X]], %[[Y]]
// CHECK-NEXT: %[[YX:.*]] = hfusion.interleave %[[Y]], %[[X]]
// CHECK-NEXT: return %[[XY]], %[[YX]], %[[XY]]
func.func @interleave_input_order(%x: tensor<16x32x1xf32>, %y: tensor<16x32x1xf32>) -> (tensor<16x32x2xf32>, tensor<16x32x2xf32>, tensor<16x32x2xf32>) {
  %xy = hfusion.interleave %x, %y : tensor<16x32x1xf32>, tensor<16x32x1xf32> -> tensor<16x32x2xf32>
  %yx = hfusion.interleave %y, %x : tensor<16x32x1xf32>, tensor<16x32x1xf32> -> tensor<16x32x2xf32>
  %xy_duplicate = hfusion.interleave %x, %y : tensor<16x32x1xf32>, tensor<16x32x1xf32> -> tensor<16x32x2xf32>
  return %xy, %yx, %xy_duplicate : tensor<16x32x2xf32>, tensor<16x32x2xf32>, tensor<16x32x2xf32>
}
