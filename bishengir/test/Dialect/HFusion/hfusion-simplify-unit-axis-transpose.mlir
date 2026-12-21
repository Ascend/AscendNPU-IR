// RUN: bishengir-opt %s -hfusion-simplify-ops -split-input-file | FileCheck %s

// CHECK-LABEL: func @unit_axis_row_to_column
// CHECK-SAME: %[[SRC:.*]]: tensor<1x4096xf32>
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[SRC]] {{\[\[}}0, 1{{\]\]}} : tensor<1x4096xf32> into tensor<4096xf32>
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<4096xf32>
// CHECK: %[[COPIED:.*]] = linalg.copy ins(%[[FLAT]] : tensor<4096xf32>) outs(%[[EMPTY]] : tensor<4096xf32>) -> tensor<4096xf32>
// CHECK: %[[OUT:.*]] = tensor.expand_shape %[[COPIED]] {{\[\[}}0, 1{{\]\]}} output_shape [4096, 1] : tensor<4096xf32> into tensor<4096x1xf32>
// CHECK-NOT: linalg.transpose
// CHECK: return %[[OUT]]
func.func @unit_axis_row_to_column(%arg0: tensor<1x4096xf32>) -> tensor<4096x1xf32> {
  %0 = tensor.empty() : tensor<4096x1xf32>
  %1 = linalg.transpose ins(%arg0 : tensor<1x4096xf32>)
                       outs(%0 : tensor<4096x1xf32>) permutation = [1, 0]
  return %1 : tensor<4096x1xf32>
}

// -----

// CHECK-LABEL: func @unit_axis_column_to_row
// CHECK: tensor.collapse_shape %{{.*}} {{\[\[}}0, 1{{\]\]}} : tensor<256x1xi8> into tensor<256xi8>
// CHECK: tensor.empty() : tensor<256xi8>
// CHECK: linalg.copy
// CHECK: tensor.expand_shape {{.*}} output_shape [1, 256]
// CHECK-NOT: linalg.transpose
func.func @unit_axis_column_to_row(%arg0: tensor<256x1xi8>) -> tensor<1x256xi8> {
  %0 = tensor.empty() : tensor<1x256xi8>
  %1 = linalg.transpose ins(%arg0 : tensor<256x1xi8>)
                       outs(%0 : tensor<1x256xi8>) permutation = [1, 0]
  return %1 : tensor<1x256xi8>
}

// -----

// The input is also used by matmul, so it does not have exactly one use.
// CHECK-LABEL: func @unit_axis_transpose_of_matmul_input
// CHECK: linalg.matmul
// CHECK: linalg.transpose
// CHECK-NOT: linalg.copy
func.func @unit_axis_transpose_of_matmul_input(
    %arg0: tensor<1x16xf16>, %arg1: tensor<16x16xf16>)
    -> (tensor<1x16xf32>, tensor<16x1xf16>) {
  %0 = tensor.empty() : tensor<1x16xf32>
  %1 = linalg.matmul ins(%arg0, %arg1 : tensor<1x16xf16>, tensor<16x16xf16>)
                    outs(%0 : tensor<1x16xf32>) -> tensor<1x16xf32>
  %2 = tensor.empty() : tensor<16x1xf16>
  %3 = linalg.transpose ins(%arg0 : tensor<1x16xf16>)
                       outs(%2 : tensor<16x1xf16>) permutation = [1, 0]
  return %1, %3 : tensor<1x16xf32>, tensor<16x1xf16>
}

// -----

// The transposed value is the matmul result. resultUsedByMmadOrMatmul only
// looks at users of the transpose, so this used to match and become a copy.
// CHECK-LABEL: func @unit_axis_transpose_of_matmul_result
// CHECK: linalg.matmul
// CHECK: linalg.transpose
// CHECK-NOT: linalg.copy
func.func @unit_axis_transpose_of_matmul_result(
    %arg0: tensor<1x16xf16>, %arg1: tensor<16x16xf16>) -> tensor<16x1xf32> {
  %0 = tensor.empty() : tensor<1x16xf32>
  %1 = linalg.matmul ins(%arg0, %arg1 : tensor<1x16xf16>, tensor<16x16xf16>)
                    outs(%0 : tensor<1x16xf32>) -> tensor<1x16xf32>
  %2 = tensor.empty() : tensor<16x1xf32>
  %3 = linalg.transpose ins(%1 : tensor<1x16xf32>)
                       outs(%2 : tensor<16x1xf32>) permutation = [1, 0]
  return %3 : tensor<16x1xf32>
}

// -----

// Same case after the cast that `tl.dot` + `.to()` inserts before transpose.
// CHECK-LABEL: func @unit_axis_transpose_of_cast_matmul_result
// CHECK: linalg.matmul
// CHECK: hfusion.cast
// CHECK: linalg.transpose
// CHECK-NOT: linalg.copy
func.func @unit_axis_transpose_of_cast_matmul_result(
    %arg0: tensor<16x1xf16>, %arg1: tensor<1x32xf16>) -> tensor<1x16xf16> {
  %0 = tensor.empty() : tensor<16x32xf32>
  %1 = linalg.matmul ins(%arg0, %arg1 : tensor<16x1xf16>, tensor<1x32xf16>)
                    outs(%0 : tensor<16x32xf32>) -> tensor<16x32xf32>
  %slice = tensor.extract_slice %1[0, 0] [16, 1] [1, 1]
      : tensor<16x32xf32> to tensor<16x1xf32>
  %castEmpty = tensor.empty() : tensor<16x1xf16>
  %cast = hfusion.cast ins(%slice : tensor<16x1xf32>)
                      outs(%castEmpty : tensor<16x1xf16>) -> tensor<16x1xf16>
  %2 = tensor.empty() : tensor<1x16xf16>
  %3 = linalg.transpose ins(%cast : tensor<16x1xf16>)
                       outs(%2 : tensor<1x16xf16>) permutation = [1, 0]
  return %3 : tensor<1x16xf16>
}

// -----

// The transpose result feeds matmul. The input itself has one use.
// CHECK-LABEL: func @unit_axis_transpose_result_used_by_matmul
// CHECK: linalg.transpose
// CHECK-NOT: linalg.copy
// CHECK: linalg.matmul
func.func @unit_axis_transpose_result_used_by_matmul(
    %arg0: tensor<1x16xf16>, %arg1: tensor<1x16xf16>) -> tensor<16x16xf32> {
  %0 = tensor.empty() : tensor<16x1xf16>
  %1 = linalg.transpose ins(%arg0 : tensor<1x16xf16>)
                       outs(%0 : tensor<16x1xf16>) permutation = [1, 0]
  %2 = tensor.empty() : tensor<16x16xf32>
  %3 = linalg.matmul ins(%1, %arg1 : tensor<16x1xf16>, tensor<1x16xf16>)
                    outs(%2 : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %3 : tensor<16x16xf32>
}

// -----

// Both extents are larger than 1, so the elements are not already packed.
// CHECK-LABEL: func @real_2d_transpose
// CHECK: linalg.transpose
// CHECK-NOT: linalg.copy
func.func @real_2d_transpose(%arg0: tensor<4x8xf32>) -> tensor<8x4xf32> {
  %0 = tensor.empty() : tensor<8x4xf32>
  %1 = linalg.transpose ins(%arg0 : tensor<4x8xf32>)
                       outs(%0 : tensor<8x4xf32>) permutation = [1, 0]
  return %1 : tensor<8x4xf32>
}
