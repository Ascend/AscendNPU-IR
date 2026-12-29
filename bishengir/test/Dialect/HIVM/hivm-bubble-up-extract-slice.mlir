// RUN: bishengir-opt %s  --hivm-bubble-up-extract-slice --split-input-file -verify-diagnostics  | FileCheck %s

// CHECK-LABEL:   func.func @bubble_up_hivm_unary_1d_static(
// CHECK-SAME:                              %[[VAL_0:.*]]: tensor<4xf32>) -> tensor<2xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_2:.*]] = tensor.empty() : tensor<2xf32>
// CHECK:           %[[VAL_3:.*]] = hivm.hir.vln ins(%[[VAL_1]] : tensor<2xf32>) outs(%[[VAL_2]] : tensor<2xf32>) -> tensor<2xf32>
// CHECK:           return %[[VAL_3]] : tensor<2xf32>
// CHECK:         }
func.func @bubble_up_hivm_unary_1d_static(%arg0: tensor<4xf32>) -> tensor<2xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() :  tensor<4xf32>
    %29 = hivm.hir.vln ins(%arg0: tensor<4xf32>) outs(%0  : tensor<4xf32>) -> tensor<4xf32>
    %extracted_slice = tensor.extract_slice %29[1] [2] [1] {to_be_bubbled_slice = 0 : i64} : tensor<4xf32> to tensor<2xf32>
    return %extracted_slice : tensor<2xf32>
}

// -----

// CHECK-LABEL: func.func @marked_loop_unsliced_result
// CHECK-DAG: %[[EIGHT:.*]] = arith.constant 8 : index
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : index
// CHECK: scf.for %[[IV:[^ ]+]] = {{.*}} to %[[EIGHT]] step %[[ONE]] iter_args
// CHECK: %[[ROW:[^ ]+]] = affine.apply {{.*}}%[[IV]]
// CHECK: tensor.insert %[[ROW]] into {{.*}}[%[[ROW]]]
func.func @marked_loop_unsliced_result(%init: tensor<128xindex>) -> tensor<128xindex> {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c128 = arith.constant 128 : index
  %result = scf.for %row = %c0 to %c128 step %c16 iter_args(%acc = %init) -> tensor<128xindex> {
    %updated = tensor.insert %row into %acc[%row] : tensor<128xindex>
    scf.yield %updated : tensor<128xindex>
  } {hivm.tile_cube_vector_loop, hivm.tiling_dim = 0 : i64}
  return %result : tensor<128xindex>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_unary_1d_dyn(
// CHECK-SAME:                                  %[[VAL_0:.*]]: tensor<5xf32>, %[[OFFSET:.*]]: index, %[[SIZE:.*]]: index)
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_2:.*]] = tensor.empty(%[[SIZE]]) : tensor<?xf32>
// CHECK:           %[[VAL_3:.*]] = hivm.hir.vln ins(%[[VAL_1]] : tensor<?xf32>) outs(%[[VAL_2]] : tensor<?xf32>) -> tensor<?xf32>
// CHECK:           return %[[VAL_3]] : tensor<?xf32>
// CHECK:         }
func.func @bubble_up_hivm_unary_1d_dyn(%arg0: tensor<5xf32>, %offset: index, %size: index) -> tensor<?xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() :  tensor<5xf32>
  %1 = hivm.hir.vln ins(%arg0: tensor<5xf32>) outs(%0 : tensor<5xf32>) -> tensor<5xf32>
  %extracted_slice = tensor.extract_slice %1[%offset] [%size] [1] {to_be_bubbled_slice = 0 : i64}: tensor<5xf32> to tensor<?xf32>
  return %extracted_slice : tensor<?xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_unary_1d_dyn2(
// CHECK-SAME:                                  %[[VAL_0:.*]]: tensor<?xf32>, %[[VAL_1:.*]]: tensor<?xf32>, %[[OFFSET:.*]]: index, %[[SIZE:.*]]: index)
// CHECK:           %[[VAL_2:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_4:.*]] = hivm.hir.vln ins(%[[VAL_2]] : tensor<?xf32>) outs(%[[VAL_3]] : tensor<?xf32>) -> tensor<?xf32>
// CHECK:           return %[[VAL_4]] : tensor<?xf32>
// CHECK:         }
func.func @bubble_up_hivm_unary_1d_dyn2(%arg0: tensor<?xf32>, %0: tensor<?xf32>, %offset: index, %size: index) -> tensor<?xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %1 = hivm.hir.vln ins(%arg0: tensor<?xf32>) outs(%0 : tensor<?xf32>) -> tensor<?xf32>
  %extracted_slice = tensor.extract_slice %1[%offset] [%size] [1] {to_be_bubbled_slice = 0 : i64}: tensor<?xf32> to tensor<?xf32>
  return %extracted_slice : tensor<?xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_unary_2d_static(
// CHECK-SAME:                              %[[VAL_0:.*]]: tensor<4x8xf32>) -> tensor<2x8xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_2:.*]] = tensor.empty() : tensor<2x8xf32>
// CHECK:           %[[VAL_3:.*]] = hivm.hir.vln ins(%[[VAL_1]] : tensor<2x8xf32>) outs(%[[VAL_2]] : tensor<2x8xf32>) -> tensor<2x8xf32>
// CHECK:           return %[[VAL_3]] : tensor<2x8xf32>
// CHECK:         }
func.func @bubble_up_hivm_unary_2d_static(%arg0: tensor<4x8xf32>) -> tensor<2x8xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() :  tensor<4x8xf32>
    %29 = hivm.hir.vln ins(%arg0: tensor<4x8xf32>) outs(%0  : tensor<4x8xf32>) -> tensor<4x8xf32>
    %extracted_slice = tensor.extract_slice %29[1,0] [2,8] [1,1] {to_be_bubbled_slice = 0 : i64} : tensor<4x8xf32> to tensor<2x8xf32>
    return %extracted_slice : tensor<2x8xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_unary_2d_dyn(
// CHECK-SAME:                                  %[[VAL_0:.*]]: tensor<5x8xf32>, %[[OFFSET:.*]]: index, %[[SIZE:.*]]: index)
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_2:.*]] = tensor.empty(%[[SIZE]]) : tensor<?x8xf32>
// CHECK:           %[[VAL_3:.*]] = hivm.hir.vln ins(%[[VAL_1]] : tensor<?x8xf32>) outs(%[[VAL_2]] : tensor<?x8xf32>) -> tensor<?x8xf32>
// CHECK:           return %[[VAL_3]] : tensor<?x8xf32>
// CHECK:         }
func.func @bubble_up_hivm_unary_2d_dyn(%arg0: tensor<5x8xf32>, %offset: index, %size: index) -> tensor<?x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() :  tensor<5x8xf32>
  %1 = hivm.hir.vln ins(%arg0: tensor<5x8xf32>) outs(%0 : tensor<5x8xf32>) -> tensor<5x8xf32>
  %extracted_slice = tensor.extract_slice %1[%offset,0] [%size,8] [1,1] {to_be_bubbled_slice = 0 : i64}: tensor<5x8xf32> to tensor<?x8xf32>
  return %extracted_slice : tensor<?x8xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_unary_2d_dyn2(
// CHECK-SAME:                                  %[[VAL_0:.*]]: tensor<?x8xf32>, %[[VAL_1:.*]]: tensor<?x8xf32>, %[[OFFSET:.*]]: index, %[[SIZE:.*]]: index)
// CHECK:           %[[VAL_2:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_4:.*]] = hivm.hir.vln ins(%[[VAL_2]] : tensor<?x8xf32>) outs(%[[VAL_3]] : tensor<?x8xf32>) -> tensor<?x8xf32>
// CHECK:           return %[[VAL_4]] : tensor<?x8xf32>
// CHECK:         }
func.func @bubble_up_hivm_unary_2d_dyn2(%arg0: tensor<?x8xf32>, %0: tensor<?x8xf32>, %offset: index, %size: index) -> tensor<?x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %1 = hivm.hir.vln ins(%arg0: tensor<?x8xf32>) outs(%0 : tensor<?x8xf32>) -> tensor<?x8xf32>
  %extracted_slice = tensor.extract_slice %1[%offset,0] [%size,8] [1,1] {to_be_bubbled_slice = 0 : i64}: tensor<?x8xf32> to tensor<?x8xf32>
  return %extracted_slice : tensor<?x8xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_binary_1d_static(
// CHECK-SAME:                              %[[VAL_0:.*]]: tensor<4xf32>, %[[VAL_1:.*]]: tensor<4xf32>) -> tensor<2xf32> {
// CHECK:           %[[VAL_2:.*]] = tensor.extract_slice %[[VAL_0]]
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_1]]
// CHECK:           %[[VAL_4:.*]] = tensor.empty() : tensor<2xf32>
// CHECK:           %[[VAL_5:.*]] = hivm.hir.vadd ins(%[[VAL_2]], %[[VAL_3]] : tensor<2xf32>, tensor<2xf32>) outs(%[[VAL_4]] : tensor<2xf32>) -> tensor<2xf32>
// CHECK:           return %[[VAL_5]] : tensor<2xf32>
// CHECK:         }
func.func @bubble_up_hivm_binary_1d_static(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<2xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<4xf32>
    %29 = hivm.hir.vadd ins(%arg0, %arg1: tensor<4xf32>, tensor<4xf32>) outs(%0: tensor<4xf32>) -> tensor<4xf32>
    %extracted_slice = tensor.extract_slice %29[1] [2] [1] {to_be_bubbled_slice = 0 : i64} : tensor<4xf32> to tensor<2xf32>
    return %extracted_slice : tensor<2xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_binary_1d_dyn(
// CHECK-SAME:                                  %[[VAL_0:.*]]: tensor<5xf32>, %[[VAL_1:.*]]: tensor<5xf32>, %[[OFFSET:.*]]: index, %[[SIZE:.*]]: index)
// CHECK:           %[[VAL_2:.*]] = tensor.extract_slice %[[VAL_0]]
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_1]]
// CHECK:           %[[VAL_4:.*]] = tensor.empty(%[[SIZE]]) : tensor<?xf32>
// CHECK:           %[[VAL_5:.*]] = hivm.hir.vadd ins(%[[VAL_2]], %[[VAL_3]] : tensor<?xf32>, tensor<?xf32>) outs(%[[VAL_4]] : tensor<?xf32>) -> tensor<?xf32>
// CHECK:           return %[[VAL_5]] : tensor<?xf32>
// CHECK:         }
func.func @bubble_up_hivm_binary_1d_dyn(%arg0: tensor<5xf32>, %arg1: tensor<5xf32>, %offset: index, %size: index) -> tensor<?xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() : tensor<5xf32>
  %1 = hivm.hir.vadd ins(%arg0, %arg1: tensor<5xf32>, tensor<5xf32>) outs(%0: tensor<5xf32>) -> tensor<5xf32>
  %extracted_slice = tensor.extract_slice %1[%offset] [%size] [1] {to_be_bubbled_slice = 0 : i64}: tensor<5xf32> to tensor<?xf32>
  return %extracted_slice : tensor<?xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_binary_1d_dyn2(
// CHECK-SAME:                                  %[[VAL_0:.*]]: tensor<?xf32>, %[[VAL_1:.*]]: tensor<?xf32>, %[[VAL_2:.*]]: tensor<?xf32>, %[[OFFSET:.*]]: index, %[[SIZE:.*]]: index)
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_0]]
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_1]]
// CHECK:           %[[VAL_5:.*]] = tensor.extract_slice %[[VAL_2]]
// CHECK:           %[[VAL_6:.*]] = hivm.hir.vadd ins(%[[VAL_3]], %[[VAL_4]] : tensor<?xf32>, tensor<?xf32>) outs(%[[VAL_5]] : tensor<?xf32>) -> tensor<?xf32>
// CHECK:           return %[[VAL_6]] : tensor<?xf32>
// CHECK:         }
func.func @bubble_up_hivm_binary_1d_dyn2(%arg0: tensor<?xf32>, %arg1: tensor<?xf32>, %0: tensor<?xf32>, %offset: index, %size: index) -> tensor<?xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %1 = hivm.hir.vadd ins(%arg0, %arg1: tensor<?xf32>, tensor<?xf32>) outs(%0: tensor<?xf32>) -> tensor<?xf32>
  %extracted_slice = tensor.extract_slice %1[%offset] [%size] [1] {to_be_bubbled_slice = 0 : i64}: tensor<?xf32> to tensor<?xf32>
  return %extracted_slice : tensor<?xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_binary_2d_static(
// CHECK-SAME:                              %[[VAL_0:.*]]: tensor<4x8xf32>, %[[VAL_1:.*]]: tensor<4x8xf32>) -> tensor<2x8xf32> {
// CHECK:           %[[VAL_2:.*]] = tensor.extract_slice %[[VAL_0]]
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_1]]
// CHECK:           %[[VAL_4:.*]] = tensor.empty() : tensor<2x8xf32>
// CHECK:           %[[VAL_5:.*]] = hivm.hir.vadd ins(%[[VAL_2]], %[[VAL_3]] : tensor<2x8xf32>, tensor<2x8xf32>) outs(%[[VAL_4]] : tensor<2x8xf32>) -> tensor<2x8xf32>
// CHECK:           return %[[VAL_5]] : tensor<2x8xf32>
// CHECK:         }
func.func @bubble_up_hivm_binary_2d_static(%arg0: tensor<4x8xf32>, %arg1: tensor<4x8xf32>) -> tensor<2x8xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<4x8xf32>
    %29 = hivm.hir.vadd ins(%arg0, %arg1: tensor<4x8xf32>, tensor<4x8xf32>) outs(%0: tensor<4x8xf32>) -> tensor<4x8xf32>
    %extracted_slice = tensor.extract_slice %29[1,0] [2,8] [1,1] {to_be_bubbled_slice = 0 : i64} : tensor<4x8xf32> to tensor<2x8xf32>
    return %extracted_slice : tensor<2x8xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_binary_2d_dyn(
// CHECK-SAME:                                  %[[VAL_0:.*]]: tensor<5x8xf32>, %[[VAL_1:.*]]: tensor<5x8xf32>, %[[OFFSET:.*]]: index, %[[SIZE:.*]]: index)
// CHECK:           %[[VAL_2:.*]] = tensor.extract_slice %[[VAL_0]]
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_1]]
// CHECK:           %[[VAL_4:.*]] = tensor.empty(%[[SIZE]]) : tensor<?x8xf32>
// CHECK:           %[[VAL_5:.*]] = hivm.hir.vadd ins(%[[VAL_2]], %[[VAL_3]] : tensor<?x8xf32>, tensor<?x8xf32>) outs(%[[VAL_4]] : tensor<?x8xf32>) -> tensor<?x8xf32>
// CHECK:           return %[[VAL_5]] : tensor<?x8xf32>
// CHECK:         }
func.func @bubble_up_hivm_binary_2d_dyn(%arg0: tensor<5x8xf32>, %arg1: tensor<5x8xf32>, %offset: index, %size: index) -> tensor<?x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() : tensor<5x8xf32>
  %1 = hivm.hir.vadd ins(%arg0, %arg1: tensor<5x8xf32>, tensor<5x8xf32>) outs(%0: tensor<5x8xf32>) -> tensor<5x8xf32>
  %extracted_slice = tensor.extract_slice %1[%offset,0] [%size,8] [1,1] {to_be_bubbled_slice = 0 : i64}: tensor<5x8xf32> to tensor<?x8xf32>
  return %extracted_slice : tensor<?x8xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_binary_2d_dyn2(
// CHECK-SAME:                                  %[[VAL_0:.*]]: tensor<?x8xf32>, %[[VAL_1:.*]]: tensor<?x8xf32>, %[[VAL_2:.*]]: tensor<?x8xf32>, %[[OFFSET:.*]]: index, %[[SIZE:.*]]: index)
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_0]]
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_1]]
// CHECK:           %[[VAL_5:.*]] = tensor.extract_slice %[[VAL_2]]
// CHECK:           %[[VAL_6:.*]] = hivm.hir.vadd ins(%[[VAL_3]], %[[VAL_4]] : tensor<?x8xf32>, tensor<?x8xf32>) outs(%[[VAL_5]] : tensor<?x8xf32>) -> tensor<?x8xf32>
// CHECK:           return %[[VAL_6]] : tensor<?x8xf32>
// CHECK:         }
func.func @bubble_up_hivm_binary_2d_dyn2(%arg0: tensor<?x8xf32>, %arg1: tensor<?x8xf32>, %0: tensor<?x8xf32>, %offset: index, %size: index) -> tensor<?x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %1 = hivm.hir.vadd ins(%arg0, %arg1: tensor<?x8xf32>, tensor<?x8xf32>) outs(%0: tensor<?x8xf32>) -> tensor<?x8xf32>
  %extracted_slice = tensor.extract_slice %1[%offset,0] [%size,8] [1,1] {to_be_bubbled_slice = 0 : i64}: tensor<?x8xf32> to tensor<?x8xf32>
  return %extracted_slice : tensor<?x8xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_ternary_1d_static(
// CHECK-SAME:                              %[[VAL_0:.*]]: tensor<4xi1>, %[[VAL_1:.*]]: tensor<4xf32>, %[[VAL_2:.*]]: tensor<4xf32>) -> tensor<2xf32> {
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_0]]
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_1]]
// CHECK:           %[[VAL_5:.*]] = tensor.extract_slice %[[VAL_2]]
// CHECK:           %[[VAL_6:.*]] = tensor.empty() : tensor<2xf32>
// CHECK:           %[[VAL_7:.*]] = hivm.hir.vsel ins(%[[VAL_3]], %[[VAL_4]], %[[VAL_5]] : tensor<2xi1>, tensor<2xf32>, tensor<2xf32>) outs(%[[VAL_6]] : tensor<2xf32>) -> tensor<2xf32>
// CHECK:           return %[[VAL_7]] : tensor<2xf32>
// CHECK:         }
func.func @bubble_up_hivm_ternary_1d_static(%arg0: tensor<4xi1>, %arg1: tensor<4xf32>, %arg2: tensor<4xf32>) -> tensor<2xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<4xf32>
    %29 = hivm.hir.vsel ins(%arg0, %arg1, %arg2: tensor<4xi1>, tensor<4xf32>, tensor<4xf32>) outs(%0: tensor<4xf32>) -> tensor<4xf32>
    %extracted_slice = tensor.extract_slice %29[1] [2] [1] {to_be_bubbled_slice = 0 : i64} : tensor<4xf32> to tensor<2xf32>
    return %extracted_slice : tensor<2xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_ternary_1d_dyn(
// CHECK-SAME:                                  %[[VAL_0:.*]]: tensor<5xi1>, %[[VAL_1:.*]]: tensor<5xf32>, %[[VAL_2:.*]]: tensor<5xf32>, %[[OFFSET:.*]]: index, %[[SIZE:.*]]: index)
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_0]]
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_1]]
// CHECK:           %[[VAL_5:.*]] = tensor.extract_slice %[[VAL_2]]
// CHECK:           %[[VAL_6:.*]] = tensor.empty(%[[SIZE]]) : tensor<?xf32>
// CHECK:           %[[VAL_7:.*]] = hivm.hir.vsel ins(%[[VAL_3]], %[[VAL_4]], %[[VAL_5]] : tensor<?xi1>, tensor<?xf32>, tensor<?xf32>) outs(%[[VAL_6]] : tensor<?xf32>) -> tensor<?xf32>
// CHECK:           return %[[VAL_7]] : tensor<?xf32>
// CHECK:         }
func.func @bubble_up_hivm_ternary_1d_dyn(%arg0: tensor<5xi1>, %arg1: tensor<5xf32>, %arg2: tensor<5xf32>, %offset: index, %size: index) -> tensor<?xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() : tensor<5xf32>
  %1 = hivm.hir.vsel ins(%arg0, %arg1, %arg2: tensor<5xi1>, tensor<5xf32>, tensor<5xf32>) outs(%0: tensor<5xf32>) -> tensor<5xf32>
  %extracted_slice = tensor.extract_slice %1[%offset] [%size] [1] {to_be_bubbled_slice = 0 : i64}: tensor<5xf32> to tensor<?xf32>
  return %extracted_slice : tensor<?xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_ternary_1d_dyn2(
// CHECK-SAME:                                  %[[VAL_0:.*]]: tensor<?xi1>, %[[VAL_1:.*]]: tensor<?xf32>, %[[VAL_2:.*]]: tensor<?xf32>, %[[VAL_3:.*]]: tensor<?xf32>, %[[OFFSET:.*]]: index, %[[SIZE:.*]]: index)
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_0]]
// CHECK:           %[[VAL_5:.*]] = tensor.extract_slice %[[VAL_1]]
// CHECK:           %[[VAL_6:.*]] = tensor.extract_slice %[[VAL_2]]
// CHECK:           %[[VAL_7:.*]] = tensor.extract_slice %[[VAL_3]]
// CHECK:           %[[VAL_8:.*]] = hivm.hir.vsel ins(%[[VAL_4]], %[[VAL_5]], %[[VAL_6]] : tensor<?xi1>, tensor<?xf32>, tensor<?xf32>) outs(%[[VAL_7]] : tensor<?xf32>) -> tensor<?xf32>
// CHECK:           return %[[VAL_8]] : tensor<?xf32>
// CHECK:         }
func.func @bubble_up_hivm_ternary_1d_dyn2(%arg0: tensor<?xi1>, %arg1: tensor<?xf32>, %arg2: tensor<?xf32>, %0: tensor<?xf32>, %offset: index, %size: index) -> tensor<?xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %1 = hivm.hir.vsel ins(%arg0, %arg1, %arg2: tensor<?xi1>, tensor<?xf32>, tensor<?xf32>) outs(%0: tensor<?xf32>) -> tensor<?xf32>
  %extracted_slice = tensor.extract_slice %1[%offset] [%size] [1] {to_be_bubbled_slice = 0 : i64}: tensor<?xf32> to tensor<?xf32>
  return %extracted_slice : tensor<?xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_ternary_2d_static(
// CHECK-SAME:                              %[[VAL_0:.*]]: tensor<4x8xi1>, %[[VAL_1:.*]]: tensor<4x8xf32>, %[[VAL_2:.*]]: tensor<4x8xf32>) -> tensor<2x8xf32> {
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_0]]
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_1]]
// CHECK:           %[[VAL_5:.*]] = tensor.extract_slice %[[VAL_2]]
// CHECK:           %[[VAL_6:.*]] = tensor.empty() : tensor<2x8xf32>
// CHECK:           %[[VAL_7:.*]] = hivm.hir.vsel ins(%[[VAL_3]], %[[VAL_4]], %[[VAL_5]] : tensor<2x8xi1>, tensor<2x8xf32>, tensor<2x8xf32>) outs(%[[VAL_6]] : tensor<2x8xf32>) -> tensor<2x8xf32>
// CHECK:           return %[[VAL_7]] : tensor<2x8xf32>
// CHECK:         }
func.func @bubble_up_hivm_ternary_2d_static(%arg0: tensor<4x8xi1>, %arg1: tensor<4x8xf32>, %arg2: tensor<4x8xf32>) -> tensor<2x8xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<4x8xf32>
    %29 = hivm.hir.vsel ins(%arg0, %arg1, %arg2: tensor<4x8xi1>, tensor<4x8xf32>, tensor<4x8xf32>) outs(%0: tensor<4x8xf32>) -> tensor<4x8xf32>
    %extracted_slice = tensor.extract_slice %29[1,0] [2,8] [1,1] {to_be_bubbled_slice = 0 : i64} : tensor<4x8xf32> to tensor<2x8xf32>
    return %extracted_slice : tensor<2x8xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_ternary_2d_dyn(
// CHECK-SAME:                                  %[[VAL_0:.*]]: tensor<5x8xi1>, %[[VAL_1:.*]]: tensor<5x8xf32>, %[[VAL_2:.*]]: tensor<5x8xf32>, %[[OFFSET:.*]]: index, %[[SIZE:.*]]: index)
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_0]]
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_1]]
// CHECK:           %[[VAL_5:.*]] = tensor.extract_slice %[[VAL_2]]
// CHECK:           %[[VAL_6:.*]] = tensor.empty(%[[SIZE]]) : tensor<?x8xf32>
// CHECK:           %[[VAL_7:.*]] = hivm.hir.vsel ins(%[[VAL_3]], %[[VAL_4]], %[[VAL_5]] : tensor<?x8xi1>, tensor<?x8xf32>, tensor<?x8xf32>) outs(%[[VAL_6]] : tensor<?x8xf32>) -> tensor<?x8xf32>
// CHECK:           return %[[VAL_7]] : tensor<?x8xf32>
// CHECK:         }
func.func @bubble_up_hivm_ternary_2d_dyn(%arg0: tensor<5x8xi1>, %arg1: tensor<5x8xf32>, %arg2: tensor<5x8xf32>, %offset: index, %size: index) -> tensor<?x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() : tensor<5x8xf32>
  %1 = hivm.hir.vsel ins(%arg0, %arg1, %arg2: tensor<5x8xi1>, tensor<5x8xf32>, tensor<5x8xf32>) outs(%0: tensor<5x8xf32>) -> tensor<5x8xf32>
  %extracted_slice = tensor.extract_slice %1[%offset,0] [%size,8] [1,1] {to_be_bubbled_slice = 0 : i64}: tensor<5x8xf32> to tensor<?x8xf32>
  return %extracted_slice : tensor<?x8xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_ternary_2d_dyn2(
// CHECK-SAME:                                  %[[VAL_0:.*]]: tensor<?x8xi1>, %[[VAL_1:.*]]: tensor<?x8xf32>, %[[VAL_2:.*]]: tensor<?x8xf32>, %[[VAL_3:.*]]: tensor<?x8xf32>, %[[OFFSET:.*]]: index, %[[SIZE:.*]]: index)
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_0]]
// CHECK:           %[[VAL_5:.*]] = tensor.extract_slice %[[VAL_1]]
// CHECK:           %[[VAL_6:.*]] = tensor.extract_slice %[[VAL_2]]
// CHECK:           %[[VAL_7:.*]] = tensor.extract_slice %[[VAL_3]]
// CHECK:           %[[VAL_8:.*]] = hivm.hir.vsel ins(%[[VAL_4]], %[[VAL_5]], %[[VAL_6]] : tensor<?x8xi1>, tensor<?x8xf32>, tensor<?x8xf32>) outs(%[[VAL_7]] : tensor<?x8xf32>) -> tensor<?x8xf32>
// CHECK:           return %[[VAL_8]] : tensor<?x8xf32>
// CHECK:         }
func.func @bubble_up_hivm_ternary_2d_dyn2(%arg0: tensor<?x8xi1>, %arg1: tensor<?x8xf32>, %arg2: tensor<?x8xf32>, %0: tensor<?x8xf32>, %offset: index, %size: index) -> tensor<?x8xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %1 = hivm.hir.vsel ins(%arg0, %arg1, %arg2: tensor<?x8xi1>, tensor<?x8xf32>, tensor<?x8xf32>) outs(%0: tensor<?x8xf32>) -> tensor<?x8xf32>
  %extracted_slice = tensor.extract_slice %1[%offset,0] [%size,8] [1,1] {to_be_bubbled_slice = 0 : i64}: tensor<?x8xf32> to tensor<?x8xf32>
  return %extracted_slice : tensor<?x8xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_reduce_1d_static(
// CHECK-SAME:                                            %[[VAL_0:.*]]: tensor<5xf32>) -> tensor<1xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.empty() : tensor<1xf32>
// CHECK:           %[[VAL_2:.*]] = hivm.hir.vreduce <sum> ins(%[[VAL_0]] : tensor<5xf32>) outs(%[[VAL_1]] : tensor<1xf32>) reduce_dims = [0] -> tensor<1xf32>
// CHECK:           return %[[VAL_2]] : tensor<1xf32>
// CHECK:         }
func.func @bubble_up_hivm_reduce_1d_static(%arg0: tensor<5xf32>) -> tensor<1xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<1xf32>
    %51 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<5xf32>) outs(%0 : tensor<1xf32>) reduce_dims = [0] -> tensor<1xf32>
    return %51 : tensor<1xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_reduce_2d_static_dim1_1(
// CHECK-SAME:                                            %[[VAL_0:.*]]: tensor<5x4xf32>) -> tensor<2x1xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice %[[VAL_0]][0, 0] [2, 4] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<5x4xf32> to tensor<2x4xf32>
// CHECK:           %[[VAL_2:.*]] = tensor.empty() : tensor<2x1xf32>
// CHECK:           %[[VAL_3:.*]] = hivm.hir.vreduce <sum> ins(%[[VAL_1]] : tensor<2x4xf32>) outs(%[[VAL_2]] : tensor<2x1xf32>) reduce_dims = [1] -> tensor<2x1xf32>
// CHECK:           return %[[VAL_3]] : tensor<2x1xf32>
// CHECK:         }
func.func @bubble_up_hivm_reduce_2d_static_dim1_1(%arg0: tensor<5x4xf32>) -> tensor<2x1xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<5x1xf32>
    %51 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<5x4xf32>) outs(%0 : tensor<5x1xf32>) reduce_dims = [1] -> tensor<5x1xf32>
    %extracted_slice = tensor.extract_slice %51[0, 0] [2,1] [1,1] {to_be_bubbled_slice = 0 : i64} : tensor<5x1xf32> to tensor<2x1xf32>
    return %extracted_slice : tensor<2x1xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_reduce_2d_static_dim1_2(
// CHECK-SAME:                                      %[[VAL_0:.*]]: tensor<5x4xf32>) -> tensor<2xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_2:.*]] = tensor.empty() : tensor<2x1xf32>
// CHECK:           %[[VAL_3:.*]] = hivm.hir.vreduce <sum> ins(%[[VAL_1]] : tensor<2x4xf32>) outs(%[[VAL_2]] : tensor<2x1xf32>) reduce_dims = [1] -> tensor<2x1xf32>
// CHECK:           %[[VAL_4:.*]] = tensor.collapse_shape %[[VAL_3]] {{\[\[}}0, 1]] : tensor<2x1xf32> into tensor<2xf32>
// CHECK:           return %[[VAL_4]] : tensor<2xf32>
// CHECK:         }
func.func @bubble_up_hivm_reduce_2d_static_dim1_2(%arg0: tensor<5x4xf32>) -> tensor<2xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<5xf32>
    %expanded = tensor.expand_shape %0 [[0, 1]] output_shape [5, 1] : tensor<5xf32> into tensor<5x1xf32>
    %51 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<5x4xf32>) outs(%expanded : tensor<5x1xf32>) reduce_dims = [1] -> tensor<5x1xf32>
    %collapsed = tensor.collapse_shape %51 [[0, 1]] : tensor<5x1xf32> into tensor<5xf32>

    %extracted_slice = tensor.extract_slice %collapsed[0] [2] [1] {to_be_bubbled_slice = 0 : i64} : tensor<5xf32> to tensor<2xf32>
    return %extracted_slice : tensor<2xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_reduce_2d_static_dim0(
// CHECK-SAME:                                            %[[VAL_0:.*]]: tensor<5x4xf32>) -> tensor<1x2xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice %[[VAL_0]][0, 0] [5, 2] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<5x4xf32> to tensor<5x2xf32>
// CHECK:           %[[VAL_2:.*]] = tensor.empty() : tensor<1x2xf32>
// CHECK:           %[[VAL_3:.*]] = hivm.hir.vreduce <sum> ins(%[[VAL_1]] : tensor<5x2xf32>) outs(%[[VAL_2]] : tensor<1x2xf32>) reduce_dims = [0] -> tensor<1x2xf32>
// CHECK:           return %[[VAL_3]] : tensor<1x2xf32>
// CHECK:         }
func.func @bubble_up_hivm_reduce_2d_static_dim0(%arg0: tensor<5x4xf32>) -> tensor<1x2xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<1x4xf32>
    %51 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<5x4xf32>) outs(%0 : tensor<1x4xf32>) reduce_dims = [0] -> tensor<1x4xf32>
    %extracted_slice = tensor.extract_slice %51[0, 0] [1,2] [1,1] {to_be_bubbled_slice = 1 : i64} : tensor<1x4xf32> to tensor<1x2xf32>
    return %extracted_slice : tensor<1x2xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_vbrc_static_1(
// CHECK-SAME:                                      %[[VAL_0:.*]]: tensor<1xf32>) -> tensor<5xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.empty() : tensor<5xf32>
// CHECK:           %[[VAL_2:.*]] = hivm.hir.vbrc ins(%[[VAL_0]] : tensor<1xf32>) outs(%[[VAL_1]] : tensor<5xf32>) broadcast_dims = [0] -> tensor<5xf32>
// CHECK:           return %[[VAL_2]] : tensor<5xf32>
// CHECK:         }
func.func @bubble_up_hivm_vbrc_static_1(%arg0: tensor<1xf32>) -> tensor<5xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<5xf32>
    %35 = hivm.hir.vbrc ins(%arg0 : tensor<1xf32>) outs(%0 : tensor<5xf32>) broadcast_dims = [0] -> tensor<5xf32>
    return %35 : tensor<5xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_vbrc_static_2(
// CHECK-SAME:                                      %[[VAL_0:.*]]: tensor<1x4xf32>) -> tensor<1x2xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice %[[VAL_0]][0, 0] [1, 2] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<1x4xf32> to tensor<1x2xf32>
// CHECK:           return %[[VAL_1]] : tensor<1x2xf32>
// CHECK:         }
func.func @bubble_up_hivm_vbrc_static_2(%arg0: tensor<1x4xf32>) -> tensor<1x2xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<1x4xf32>
    %35 = hivm.hir.vbrc ins(%arg0 : tensor<1x4xf32>) outs(%0 : tensor<1x4xf32>) broadcast_dims = [0] -> tensor<1x4xf32>
    %extracted_slice = tensor.extract_slice %35[0, 0] [1, 2] [1,1] {to_be_bubbled_slice = 1 : i64} : tensor<1x4xf32> to tensor<1x2xf32>
    return %extracted_slice : tensor<1x2xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_vbrc_static_3(
// CHECK-SAME:                                    %arg0: tensor<1x1x1xf32>) -> tensor<1x2x3xf32> {
// CHECK:           %[[EMPTY:.*]] = tensor.empty() : tensor<1x2x3xf32>
// CHECK:           %[[VBRC:.*]] = hivm.hir.vbrc ins(%arg0 : tensor<1x1x1xf32>) outs(%[[EMPTY]] : tensor<1x2x3xf32>) broadcast_dims = [1, 2] -> tensor<1x2x3xf32>
// CHECK:           return %[[VBRC]] : tensor<1x2x3xf32>
// CHECK:         }
func.func @bubble_up_hivm_vbrc_static_3(%arg0: tensor<1x1x1xf32>) -> tensor<1x2x3xf32> {
    %0 = tensor.empty() : tensor<2x3x4xf32>
    %35 = hivm.hir.vbrc ins(%arg0 : tensor<1x1x1xf32>) outs(%0 : tensor<2x3x4xf32>) broadcast_dims = [0, 1, 2] -> tensor<2x3x4xf32>
    %extracted_slice = tensor.extract_slice %35[0,0,0] [1,2,3] [1,1,1] {to_be_bubbled_slice = 0 : i64} : tensor<2x3x4xf32> to tensor<1x2x3xf32>
    return %extracted_slice : tensor<1x2x3xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_vbrc_static_4(
// CHECK-SAME:                                      %[[VAL_0:.*]]: tensor<1x0x3xf32>) -> tensor<4x0x2xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice %[[VAL_0]][0, 0, 0] [1, 0, 2] [1, 1, 1] {to_be_bubbled_slice = 2 : i64} : tensor<1x0x3xf32> to tensor<1x0x2xf32>
// CHECK:           %[[VAL_2:.*]] = tensor.empty() : tensor<4x0x2xf32>
// CHECK:           %[[VAL_3:.*]] = hivm.hir.vbrc ins(%[[VAL_1]] : tensor<1x0x2xf32>) outs(%[[VAL_2]] : tensor<4x0x2xf32>) broadcast_dims = [0] -> tensor<4x0x2xf32>
// CHECK:           return %[[VAL_3]] : tensor<4x0x2xf32>
// CHECK:         }
func.func @bubble_up_hivm_vbrc_static_4(%arg0: tensor<1x0x3xf32>) -> tensor<4x0x2xf32> {
    %0 = tensor.empty() : tensor<4x0x3xf32>
    %35 = hivm.hir.vbrc ins(%arg0 : tensor<1x0x3xf32>) outs(%0 : tensor<4x0x3xf32>) broadcast_dims = [0] -> tensor<4x0x3xf32>
    %extracted_slice = tensor.extract_slice %35[0,0,0] [4,0,2] [1,1,1] {to_be_bubbled_slice = 2 : i64} : tensor<4x0x3xf32> to tensor<4x0x2xf32>
    return %extracted_slice : tensor<4x0x2xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_vbrc_static_5(
// CHECK-SAME:                                   %[[VAL_0:.*]]: tensor<1x4xf32>) -> tensor<5x2xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_2:.*]] = tensor.empty() : tensor<5x2xf32>
// CHECK:           %[[VAL_3:.*]] = hivm.hir.vbrc ins(%[[VAL_1]] : tensor<1x2xf32>) outs(%[[VAL_2]] : tensor<5x2xf32>) broadcast_dims = [0] -> tensor<5x2xf32>
// CHECK:           return %[[VAL_3]] : tensor<5x2xf32>
// CHECK:         }
func.func @bubble_up_hivm_vbrc_static_5(%arg0: tensor<1x4xf32>) -> tensor<5x2xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<5x4xf32>
    %35 = hivm.hir.vbrc ins(%arg0 : tensor<1x4xf32>) outs(%0 : tensor<5x4xf32>) broadcast_dims = [0] -> tensor<5x4xf32>
    %extracted_slice = tensor.extract_slice %35[0, 0] [5, 2] [1,1] {to_be_bubbled_slice = 1 : i64} : tensor<5x4xf32> to tensor<5x2xf32>
    return %extracted_slice : tensor<5x2xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_brcOTF_op_static(
// CHECK-SAME:                                    %[[VAL_0:.*]]: tensor<1x16x1x16xf32>,
// CHECK-SAME:                                    %[[VAL_1:.*]]: tensor<16x16x1x1xf32>,
// CHECK-SAME:                                    %[[VAL_2:.*]]: index) -> tensor<16x8x16x16xf32> {
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_0]][0, %[[VAL_2]], 0, 0] [1, 8, 1, 16] [1, 1, 1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<1x16x1x16xf32> to tensor<1x8x1x16xf32>
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_1]][0, %[[VAL_2]], 0, 0] [16, 8, 1, 1] [1, 1, 1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<16x16x1x1xf32> to tensor<16x8x1x1xf32>
// CHECK:           %[[VAL_5:.*]] = tensor.empty() : tensor<16x8x16x16xf32>
// CHECK:           %[[VAL_6:.*]] = hivm.hir.vmul ins(%[[VAL_3]], %[[VAL_4]] : tensor<1x8x1x16xf32>, tensor<16x8x1x1xf32>) outs(%[[VAL_5]] : tensor<16x8x16x16xf32>) broadcast = [0, 2, 3] -> tensor<16x8x16x16xf32>
// CHECK:           return %[[VAL_6]] : tensor<16x8x16x16xf32>
// CHECK:         }
func.func @bubble_up_brcOTF_op_static(%arg0: tensor<1x16x1x16xf32>, %arg1: tensor<16x16x1x1xf32>, %57: index) ->tensor<16x8x16x16xf32> {
  %0 = tensor.empty() : tensor<16x16x16x16xf32>
  %1 = hivm.hir.vmul ins(%arg0, %arg1 : tensor<1x16x1x16xf32>, tensor<16x16x1x1xf32>) outs(%0 : tensor<16x16x16x16xf32>) broadcast = [0, 2, 3] -> tensor<16x16x16x16xf32>
  %extracted_slice_12 = tensor.extract_slice %1[0, %57, 0, 0] [16, 8, 16, 16] [1, 1, 1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<16x16x16x16xf32> to tensor<16x8x16x16xf32>
  return %extracted_slice_12 : tensor<16x8x16x16xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_reduce_2d_dim0_dyn_1(
// CHECK-SAME:                                                %[[VAL_0:.*]]: tensor<5x5xf32>,
// CHECK-SAME:                                                %[[VAL_1:.*]]: index,
// CHECK-SAME:                                                %[[VAL_2:.*]]: index) -> tensor<1x?xf32> {
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_0]][0, %[[VAL_1]]] [5, %[[VAL_2]]] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<5x5xf32> to tensor<5x?xf32>
// CHECK:           %[[VAL_4:.*]] = tensor.empty(%[[VAL_2]]) : tensor<1x?xf32>
// CHECK:           %[[VAL_5:.*]] = hivm.hir.vreduce <sum> ins(%[[VAL_3]] : tensor<5x?xf32>) outs(%[[VAL_4]] : tensor<1x?xf32>) reduce_dims = [0] -> tensor<1x?xf32>
// CHECK:           return %[[VAL_5]] : tensor<1x?xf32>
// CHECK:         }
func.func @bubble_up_hivm_reduce_2d_dim0_dyn_1(%arg0: tensor<5x5xf32>, %offset: index, %size: index) -> tensor<1x?xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() : tensor<1x5xf32>
  %1 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<5x5xf32>) outs(%0 : tensor<1x5xf32>) reduce_dims = [0] -> tensor<1x5xf32>
  %extracted_slice = tensor.extract_slice %1[0, %offset] [1, %size] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<1x5xf32> to tensor<1x?xf32>
  return %extracted_slice : tensor<1x?xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_reduce_2d_dim0_dyn_2(
// CHECK-SAME:                                                %[[VAL_0:.*]]: tensor<5x?xf32>,
// CHECK-SAME:                                                %[[VAL_1:.*]]: tensor<1x?xf32>,
// CHECK-SAME:                                                %[[VAL_2:.*]]: index,
// CHECK-SAME:                                                %[[VAL_3:.*]]: index) -> tensor<1x?xf32> {
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_0]][0, %[[VAL_2]]] [5, %[[VAL_3]]] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<5x?xf32> to tensor<5x?xf32>
// CHECK:           %[[VAL_5:.*]] = tensor.extract_slice %[[VAL_1]][0, %[[VAL_2]]] [1, %[[VAL_3]]] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<1x?xf32> to tensor<1x?xf32>
// CHECK:           %[[VAL_6:.*]] = hivm.hir.vreduce <sum> ins(%[[VAL_4]] : tensor<5x?xf32>) outs(%[[VAL_5]] : tensor<1x?xf32>) reduce_dims = [0] -> tensor<1x?xf32>
// CHECK:           return %[[VAL_6]] : tensor<1x?xf32>
// CHECK:         }
func.func @bubble_up_hivm_reduce_2d_dim0_dyn_2(%arg0: tensor<5x?xf32>, %0 : tensor<1x?xf32>, %offset: index, %size: index) -> tensor<1x?xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %1 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<5x?xf32>) outs(%0 : tensor<1x?xf32>) reduce_dims = [0] -> tensor<1x?xf32>
  %extracted_slice = tensor.extract_slice %1[0, %offset] [1, %size] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<1x?xf32> to tensor<1x?xf32>
  return %extracted_slice : tensor<1x?xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_reduce_2d_dim1_dyn_1(
// CHECK-SAME:                                                %[[VAL_0:.*]]: tensor<5x4xf32>,
// CHECK-SAME:                                                %[[VAL_1:.*]]: index,
// CHECK-SAME:                                                %[[VAL_2:.*]]: index) -> tensor<?x1xf32> {
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_0]][%[[VAL_1]], 0] [%[[VAL_2]], 4] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<5x4xf32> to tensor<?x4xf32>
// CHECK:           %[[VAL_4:.*]] = tensor.empty(%[[VAL_2]]) : tensor<?x1xf32>
// CHECK:           %[[VAL_5:.*]] = hivm.hir.vreduce <sum> ins(%[[VAL_3]] : tensor<?x4xf32>) outs(%[[VAL_4]] : tensor<?x1xf32>) reduce_dims = [1] -> tensor<?x1xf32>
// CHECK:           return %[[VAL_5]] : tensor<?x1xf32>
// CHECK:         }
func.func @bubble_up_hivm_reduce_2d_dim1_dyn_1(%arg0: tensor<5x4xf32>, %offset: index, %size: index) -> tensor<?x1xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() : tensor<5x1xf32>
  %1 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<5x4xf32>) outs(%0 : tensor<5x1xf32>) reduce_dims = [1] -> tensor<5x1xf32>
  %extracted_slice = tensor.extract_slice %1[%offset, 0] [%size, 1] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<5x1xf32> to tensor<?x1xf32>
  return %extracted_slice : tensor<?x1xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_reduce_2d_dim1_dyn_2(
// CHECK-SAME:                                                %[[VAL_0:.*]]: tensor<?x4xf32>,
// CHECK-SAME:                                                %[[VAL_1:.*]]: tensor<?x1xf32>,
// CHECK-SAME:                                                %[[VAL_2:.*]]: index,
// CHECK-SAME:                                                %[[VAL_3:.*]]: index) -> tensor<?x1xf32> {
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_0]][%[[VAL_2]], 0] [%[[VAL_3]], 4] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<?x4xf32> to tensor<?x4xf32>
// CHECK:           %[[VAL_5:.*]] = tensor.extract_slice %[[VAL_1]][%[[VAL_2]], 0] [%[[VAL_3]], 1] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<?x1xf32> to tensor<?x1xf32>
// CHECK:           %[[VAL_6:.*]] = hivm.hir.vreduce <sum> ins(%[[VAL_4]] : tensor<?x4xf32>) outs(%[[VAL_5]] : tensor<?x1xf32>) reduce_dims = [1] -> tensor<?x1xf32>
// CHECK:           return %[[VAL_6]] : tensor<?x1xf32>
// CHECK:         }
func.func @bubble_up_hivm_reduce_2d_dim1_dyn_2(%arg0: tensor<?x4xf32>, %0 : tensor<?x1xf32>, %offset: index, %size: index) -> tensor<?x1xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %1 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<?x4xf32>) outs(%0 : tensor<?x1xf32>) reduce_dims = [1] -> tensor<?x1xf32>
  %extracted_slice = tensor.extract_slice %1[%offset, 0] [%size, 1] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<?x1xf32> to tensor<?x1xf32>
  return %extracted_slice : tensor<?x1xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_vbrc_dyn_0(
// CHECK-SAME:                                       %[[VAL_0:.*]]: tensor<1x4xf32>,
// CHECK-SAME:                                       %[[OFFSET0:.*]]: index, %[[OFFSET1:.*]]: index, %[[SIZE0:.*]]: index, %[[SIZE1:.*]]: index)
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_2:.*]] = tensor.empty(%[[SIZE0]], %[[SIZE1]]) : tensor<?x?xf32>
// CHECK:           %[[VAL_3:.*]] = hivm.hir.vbrc ins(%[[VAL_1]] : tensor<1x?xf32>) outs(%[[VAL_2]] : tensor<?x?xf32>) broadcast_dims = [0] -> tensor<?x?xf32>
// CHECK:           return %[[VAL_3]] : tensor<?x?xf32>
// CHECK:         }
func.func @bubble_up_hivm_vbrc_dyn_0(%arg0: tensor<1x4xf32>, %offset0: index, %offset1: index, %size0: index, %size1: index) -> tensor<?x?xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() : tensor<5x4xf32>
  %1 = hivm.hir.vbrc ins(%arg0 : tensor<1x4xf32>) outs(%0 : tensor<5x4xf32>) broadcast_dims = [0] -> tensor<5x4xf32>
  %extracted_slice = tensor.extract_slice %1[%offset0, %offset1] [%size0, %size1] [1,1] {to_be_bubbled_slice = 0 : i64} : tensor<5x4xf32> to tensor<?x?xf32>
  return %extracted_slice : tensor<?x?xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_vbrc_dyn_1(
// CHECK-SAME:                                          %arg0: tensor<1x4xf32>, %arg1: tensor<?x4xf32>, %arg2: index, %arg3: index, %arg4: index, %arg5: index) -> tensor<?x?xf32> {
// CHECK:           %[[SLICE_IN:.*]] = tensor.extract_slice %arg0[0, %arg3] [1, %arg5] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<1x4xf32> to tensor<1x?xf32>
// CHECK:           %[[SLICE_OUT:.*]] = tensor.extract_slice %arg1[%arg2, %arg3] [%arg4, %arg5] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<?x4xf32> to tensor<?x?xf32>
// CHECK:           %[[VBRC:.*]] = hivm.hir.vbrc ins(%[[SLICE_IN]] : tensor<1x?xf32>) outs(%[[SLICE_OUT]] : tensor<?x?xf32>) broadcast_dims = [0] -> tensor<?x?xf32>
// CHECK:           return %[[VBRC]] : tensor<?x?xf32>
// CHECK:         }
func.func @bubble_up_hivm_vbrc_dyn_1(%arg0: tensor<1x4xf32>,%0 : tensor<?x4xf32>, %offset0: index, %offset1: index, %size0: index, %size1: index) -> tensor<?x?xf32> {
  %cst = arith.constant 0.000000e+00 : f32

  %1 = hivm.hir.vbrc ins(%arg0 : tensor<1x4xf32>) outs(%0 : tensor<?x4xf32>) broadcast_dims = [0] -> tensor<?x4xf32>
  %extracted_slice = tensor.extract_slice %1[%offset0, %offset1] [%size0, %size1] [1,1] {to_be_bubbled_slice = 1 : i64} : tensor<?x4xf32> to tensor<?x?xf32>
  return %extracted_slice : tensor<?x?xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_vbrc_dyn_2(
// CHECK-SAME:                                          %arg0: tensor<1xf32>, %arg1: index, %arg2: index) -> tensor<?xf32> {
// CHECK:           %[[EMPTY:.*]] = tensor.empty(%arg2) : tensor<?xf32>
// CHECK:           %[[VBRC:.*]] = hivm.hir.vbrc ins(%arg0 : tensor<1xf32>) outs(%[[EMPTY]] : tensor<?xf32>) broadcast_dims = [0] -> tensor<?xf32>
// CHECK:           return %[[VBRC]] : tensor<?xf32>
// CHECK:         }
func.func @bubble_up_hivm_vbrc_dyn_2(%arg0: tensor<1xf32>,%offset0: index, %size0: index) -> tensor<?xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<5xf32>
    %35 = hivm.hir.vbrc ins(%arg0 : tensor<1xf32>) outs(%0 : tensor<5xf32>) broadcast_dims = [0] -> tensor<5xf32>
    %extracted_slice = tensor.extract_slice %35[%offset0] [%size0] [1] {to_be_bubbled_slice = 0 : i64} : tensor<5xf32> to tensor<?xf32>
    return %extracted_slice : tensor<?xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_vbrc_dyn_3(
// CHECK-SAME:                                          %arg0: tensor<1xf32>, %arg1: tensor<?xf32>, %arg2: index, %arg3: index) -> tensor<?xf32> {
// CHECK:           %[[SLICE:.*]] = tensor.extract_slice %arg1[%arg2] [%arg3] [1] {to_be_bubbled_slice = 0 : i64} : tensor<?xf32> to tensor<?xf32>
// CHECK:           %[[VBRC:.*]] = hivm.hir.vbrc ins(%arg0 : tensor<1xf32>) outs(%[[SLICE]] : tensor<?xf32>) broadcast_dims = [0] -> tensor<?xf32>
// CHECK:           return %[[VBRC]] : tensor<?xf32>
// CHECK:         }
func.func @bubble_up_hivm_vbrc_dyn_3(%arg0: tensor<1xf32>,%0 : tensor<?xf32>, %offset0: index, %size0: index) -> tensor<?xf32> {
    %cst = arith.constant 0.000000e+00 : f32

    %35 = hivm.hir.vbrc ins(%arg0 : tensor<1xf32>) outs(%0 : tensor<?xf32>) broadcast_dims = [0] -> tensor<?xf32>
    %extracted_slice = tensor.extract_slice %35[%offset0] [%size0] [1] {to_be_bubbled_slice = 0 : i64} : tensor<?xf32> to tensor<?xf32>
    return %extracted_slice : tensor<?xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_vbrc_dyn_4(
// CHECK-SAME:                                    %arg0: tensor<1x4xf32>, %arg1: index, %arg2: index) -> tensor<1x?xf32> {
// CHECK:           %[[SLICE:.*]] = tensor.extract_slice %arg0[0, %arg1] [1, %arg2] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<1x4xf32> to tensor<1x?xf32>
// CHECK:           return %[[SLICE]] : tensor<1x?xf32>
// CHECK:         }
func.func @bubble_up_hivm_vbrc_dyn_4(%arg0: tensor<1x4xf32>, %offset0: index, %size0: index) -> tensor<1x?xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<1x4xf32>
    %35 = hivm.hir.vbrc ins(%arg0 : tensor<1x4xf32>) outs(%0 : tensor<1x4xf32>) broadcast_dims = [0] -> tensor<1x4xf32>
    %extracted_slice = tensor.extract_slice %35[0, %offset0] [1, %size0] [1,1] {to_be_bubbled_slice = 1 : i64} : tensor<1x4xf32> to tensor<1x?xf32>
    return %extracted_slice : tensor<1x?xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_vbrc_dyn_5(
// CHECK-SAME:                                    %arg0: tensor<1x1x1xf32>, %arg1: index, %arg2: index, %arg3: index, %arg4: index, %arg5: index, %arg6: index) -> tensor<?x?x?xf32> {
// CHECK:           %[[EMPTY:.*]] = tensor.empty(%arg4, %arg5, %arg6) : tensor<?x?x?xf32>
// CHECK:           %[[VBRC:.*]] = hivm.hir.vbrc ins(%arg0 : tensor<1x1x1xf32>) outs(%[[EMPTY]] : tensor<?x?x?xf32>) broadcast_dims = [0, 1, 2] -> tensor<?x?x?xf32>
// CHECK:           return %[[VBRC]] : tensor<?x?x?xf32>
// CHECK:         }
func.func @bubble_up_hivm_vbrc_dyn_5(%arg0: tensor<1x1x1xf32>,%offset0: index, %offset1: index,%offset2: index, %size0: index, %size1: index, %size2: index) -> tensor<?x?x?xf32> {
    %0 = tensor.empty() : tensor<2x3x4xf32>
    %35 = hivm.hir.vbrc ins(%arg0 : tensor<1x1x1xf32>) outs(%0 : tensor<2x3x4xf32>) broadcast_dims = [0, 1, 2] -> tensor<2x3x4xf32>
    %extracted_slice = tensor.extract_slice %35[%offset0,%offset1,%offset2] [%size0,%size1,%size2] [1,1,1] {to_be_bubbled_slice = 0 : i64} : tensor<2x3x4xf32> to tensor<?x?x?xf32>
    return %extracted_slice : tensor<?x?x?xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_vbrc_6(
// CHECK-SAME:                                    %arg0: tensor<1x0x3xf32>, %arg1: index, %arg2: index, %arg3: index, %arg4: index) -> tensor<?x0x?xf32> {
// CHECK:           %[[SLICE:.*]] = tensor.extract_slice %arg0[0, 0, %arg2] [1, 0, %arg4] [1, 1, 1] {to_be_bubbled_slice = 2 : i64} : tensor<1x0x3xf32> to tensor<1x0x?xf32>
// CHECK:           %[[EMPTY:.*]] = tensor.empty(%arg3, %arg4) : tensor<?x0x?xf32>
// CHECK:           %[[VBRC:.*]] = hivm.hir.vbrc ins(%[[SLICE]] : tensor<1x0x?xf32>) outs(%[[EMPTY]] : tensor<?x0x?xf32>) broadcast_dims = [0] -> tensor<?x0x?xf32>
// CHECK:           return %[[VBRC]] : tensor<?x0x?xf32>
// CHECK:         }
func.func @bubble_up_hivm_vbrc_6(%arg0: tensor<1x0x3xf32>, %offset0: index,%offset1: index, %size0: index, %size1: index) -> tensor<?x0x?xf32> {
    %0 = tensor.empty() : tensor<4x0x3xf32>
    %35 = hivm.hir.vbrc ins(%arg0 : tensor<1x0x3xf32>) outs(%0 : tensor<4x0x3xf32>) broadcast_dims = [0] -> tensor<4x0x3xf32>
    %extracted_slice = tensor.extract_slice %35[%offset0,0, %offset1][%size0,0,%size1] [1,1,1] {to_be_bubbled_slice = 2 : i64} : tensor<4x0x3xf32> to tensor<?x0x?xf32>
    return %extracted_slice : tensor<?x0x?xf32>
}

// CHECK-LABEL:   func.func @bubble_up_hivm_vbrc_7(
// CHECK-SAME:                                    %arg0: tensor<1x4xf32>, %arg1: index, %arg2: index, %arg3: index, %arg4: index) -> tensor<?x?xf32> {
// CHECK:           %[[SLICE:.*]] = tensor.extract_slice %arg0[0, %arg2] [1, %arg4] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<1x4xf32> to tensor<1x?xf32>
// CHECK:           %[[EMPTY:.*]] = tensor.empty(%arg3, %arg4) : tensor<?x?xf32>
// CHECK:           %[[VBRC:.*]] = hivm.hir.vbrc ins(%[[SLICE]] : tensor<1x?xf32>) outs(%[[EMPTY]] : tensor<?x?xf32>) broadcast_dims = [0] -> tensor<?x?xf32>
// CHECK:           return %[[VBRC]] : tensor<?x?xf32>
// CHECK:         }
func.func @bubble_up_hivm_vbrc_7(%arg0: tensor<1x4xf32>, %offset0: index,%offset1: index, %size0: index, %size1: index) -> tensor<?x?xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<5x4xf32>
    %35 = hivm.hir.vbrc ins(%arg0 : tensor<1x4xf32>) outs(%0 : tensor<5x4xf32>) broadcast_dims = [0] -> tensor<5x4xf32>
    %extracted_slice = tensor.extract_slice %35[%offset0, %offset1] [%size0,%size1] [1,1] {to_be_bubbled_slice = 1 : i64} : tensor<5x4xf32> to tensor<?x?xf32>
    return %extracted_slice : tensor<?x?xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_brcOTF_op(
// CHECK-SAME:                              %arg0: tensor<1x16x1x16xf32>, %arg1: tensor<16x16x1x1xf32>, %arg2: index, %arg3: index, %arg4: index, %arg5: index, %arg6: index, %arg7: index, %arg8: index, %arg9: index) -> tensor<?x?x?x?xf32> {
// CHECK:           %[[SLICE0:.*]] = tensor.extract_slice %arg0[0, %arg3, 0, %arg5] [1, %arg7, 1, %arg9] [1, 1, 1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<1x16x1x16xf32> to tensor<1x?x1x?xf32>
// CHECK:           %[[SLICE1:.*]] = tensor.extract_slice %arg1[%arg2, %arg3, 0, 0] [%arg6, %arg7, 1, 1] [1, 1, 1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<16x16x1x1xf32> to tensor<?x?x1x1xf32>
// CHECK:           %[[EMPTY:.*]] = tensor.empty(%arg6, %arg7, %arg8, %arg9) : tensor<?x?x?x?xf32>
// CHECK:           %[[VMUL:.*]] = hivm.hir.vmul ins(%[[SLICE0]], %[[SLICE1]] : tensor<1x?x1x?xf32>, tensor<?x?x1x1xf32>) outs(%[[EMPTY]] : tensor<?x?x?x?xf32>) broadcast = [0, 2, 3] -> tensor<?x?x?x?xf32>
// CHECK:           return %[[VMUL]] : tensor<?x?x?x?xf32>
// CHECK:         }
func.func @bubble_up_brcOTF_op(
     %arg0: tensor<1x16x1x16xf32>,%arg1: tensor<16x16x1x1xf32>, %offset0: index,%offset1: index,%offset2: index,%offset3: index, %size0: index, %size1: index, %size2: index, %size3: index) ->tensor<?x?x?x?xf32> {
  %0 = tensor.empty() : tensor<16x16x16x16xf32>
  %1 = hivm.hir.vmul ins(%arg0, %arg1 : tensor<1x16x1x16xf32>, tensor<16x16x1x1xf32>) outs(%0 : tensor<16x16x16x16xf32>) broadcast = [0, 2, 3] -> tensor<16x16x16x16xf32>
  %extracted_slice_12 = tensor.extract_slice %1[%offset0, %offset1,%offset2, %offset3] [%size0,%size1, %size2,%size3] [1, 1, 1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<16x16x16x16xf32> to tensor<?x?x?x?xf32>
  return %extracted_slice_12 : tensor<?x?x?x?xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_collapse_shape(
// CHECK-SAME:                                        %[[VAL_0:.*]]: tensor<64x1xf32>) -> tensor<32xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_2:.*]] = tensor.collapse_shape %[[VAL_1]] {{\[\[}}0, 1]] : tensor<32x1xf32> into tensor<32xf32>
// CHECK:           return %[[VAL_2]] : tensor<32xf32>
// CHECK:         }
func.func @bubble_up_collapse_shape(%arg0: tensor<64x1xf32>) -> tensor<32xf32> {
  %collapsed = tensor.collapse_shape %arg0 [[0, 1]] : tensor<64x1xf32> into tensor<64xf32>
  %extracted_slice_10 = tensor.extract_slice %collapsed[0] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<32xf32>
  return %extracted_slice_10 : tensor<32xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_expand_shape(
// CHECK-SAME:                                      %[[VAL_0:.*]]: tensor<64xf32>) -> tensor<32x1xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_2:.*]] = tensor.expand_shape %[[VAL_1]] {{\[\[}}0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
// CHECK:           return %[[VAL_2]] : tensor<32x1xf32>
// CHECK:         }
func.func @bubble_up_expand_shape(%arg0: tensor<64xf32>) -> tensor<32x1xf32> {
    %expanded = tensor.expand_shape %arg0 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
    %extracted_slice_10 = tensor.extract_slice %expanded[0, 0] [32, 1] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<64x1xf32> to tensor<32x1xf32>
    return %extracted_slice_10 : tensor<32x1xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_vinterleave(
// CHECK-SAME:                                     %[[VAL_0:.*]]: tensor<32x16x1xi32>) -> tensor<16x16x2xi32> {
// CHECK:          %[[VAL_1:.*]] = tensor.extract_slice
// CHECK:          %[[VAL_2:.*]] = tensor.empty() : tensor<16x16x2xi32>
// CHECK:          %[[VAL_3:.*]] = hivm.hir.vinterleave ins(%[[VAL_1:.*]], %[[VAL_1:.*]] : tensor<16x16x1xi32>, tensor<16x16x1xi32>) outs(%[[VAL_2:.*]] : tensor<16x16x2xi32>) interleave_channel_nums = 2 -> tensor<16x16x2xi32>
// CHECK:          return %[[VAL_3:.*]] : tensor<16x16x2xi32>
// CHECK:         }
func.func @bubble_up_vinterleave(%arg0: tensor<32x16x1xi32>) -> tensor<16x16x2xi32> {
  %62 = tensor.empty() : tensor<32x16x2xi32>
  %63 = hivm.hir.vinterleave ins(%arg0, %arg0 : tensor<32x16x1xi32>, tensor<32x16x1xi32>) outs(%62 : tensor<32x16x2xi32>) interleave_channel_nums = 2 -> tensor<32x16x2xi32>
  %extracted_slice = tensor.extract_slice %63[0, 0, 0] [16, 16, 2] [1, 1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<32x16x2xi32> to tensor<16x16x2xi32>
  return %extracted_slice : tensor<16x16x2xi32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_for_loop3(
// CHECK-SAME:                                   %[[VAL_0:.*]]: tensor<64x32xf32>,
// CHECK-SAME:                                   %[[VAL_1:.*]]: tensor<32x16xf32>,
// CHECK-SAME:                                   %[[VAL_2:.*]]: tensor<64x16xf32>) -> (tensor<32x32xf32>, index) {
// CHECK:           %[[VAL_3:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_4:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_5:.*]] = arith.constant 10 : index
// CHECK:           %[[VAL_6:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_7:.*]]:2 = scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_5]] step %[[VAL_4]] iter_args(%[[VAL_9:.*]] = %[[VAL_6]], %[[VAL_10:.*]] = %[[VAL_3]]) -> (tensor<32x32xf32>, index) {
// CHECK-DAG:             %[[VAL_12:.*]] = tensor.empty() : tensor<32x32xf32>
// CHECK-DAG:             %[[VAL_11:.*]] = arith.addi %[[VAL_10]], %[[VAL_4]] : index
// CHECK-DAG:             %[[VAL_13:.*]] = hivm.hir.vln ins(%[[VAL_9]] : tensor<32x32xf32>) outs(%[[VAL_12]] : tensor<32x32xf32>) -> tensor<32x32xf32>
// CHECK:             scf.yield %[[VAL_13]], %[[VAL_11]] : tensor<32x32xf32>, index
// CHECK:           } {to_be_tiled_op}
// CHECK:           return %[[VAL_14:.*]]#0, %[[VAL_14]]#1 : tensor<32x32xf32>, index
// CHECK:         }
func.func @bubble_up_for_loop3(%arg0: tensor<64x32xf32>, %arg1: tensor<32x16xf32>, %arg2: tensor<64x16xf32>) -> (tensor<32x32xf32>, index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c10 = arith.constant 10 : index
  %init_counter = arith.constant 0 : index
  %result:2 = scf.for %i = %c0 to %c10 step %c1
    iter_args(%temp = %arg0, %counter = %init_counter) -> (tensor<64x32xf32>, index) {
        %expanded = tensor.empty() : tensor<64x32xf32>
    %29 = hivm.hir.vln ins(%temp: tensor<64x32xf32>) outs(%expanded : tensor<64x32xf32>) -> tensor<64x32xf32>
    %new_counter = arith.addi %counter, %c1 : index
    scf.yield %29, %new_counter : tensor<64x32xf32>, index
  } {to_be_tiled_op}
  %extracted_slice_10 = tensor.extract_slice %result#0[0, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<64x32xf32> to tensor<32x32xf32>
  return  %extracted_slice_10  , %result#1 : tensor<32x32xf32>, index
}

// -----
// CHECK: #[[$ATTR_0:.+]] = affine_map<()[s0] -> (s0 * 256)>
// CHECK: #[[$ATTR_1:.+]] = affine_map<()[s0] -> (s0 * 32)>
// CHECK-LABEL:   func.func @bubble_up_tiling_loop(
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_3:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_4:.*]] = arith.constant 2 : index
// CHECK-DAG:           %[[VAL_5:.*]] = arith.constant 8 : index
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
// CHECK:             %[[VAL_7:.*]] = affine.apply #[[$ATTR_0]](){{\[}}%[[VAL_6]]]
// CHECK:             %[[VAL_8:.*]] = tensor.extract_slice %{{.*}}{{\[}}%[[VAL_7]]] [256] [1] {to_be_bubbled_slice = 0 : i64} : tensor<512xf32> to tensor<256xf32>
// CHECK:             %[[VAL_9:.*]] = scf.for %[[VAL_10:.*]] = %[[VAL_3]] to %[[VAL_5]] step %[[VAL_2]] iter_args(%[[VAL_11:.*]] = %[[VAL_8]]) -> (tensor<256xf32>) {
// CHECK:               %[[VAL_12:.*]] = affine.apply #[[$ATTR_1]](){{\[}}%[[VAL_10]]]
// CHECK:               %[[VAL_13:.*]] = tensor.extract_slice %[[VAL_11]]{{\[}}%[[VAL_12]]] [32] [1] : tensor<256xf32> to tensor<32xf32>
// CHECK:               %[[VAL_14:.*]] = tensor.empty() : tensor<32xf32>
// CHECK:               %[[VAL_15:.*]] = hivm.hir.vln ins(%[[VAL_13]] : tensor<32xf32>) outs(%[[VAL_14]] : tensor<32xf32>) -> tensor<32xf32>
// CHECK:               %[[VAL_16:.*]] = tensor.insert_slice %[[VAL_15]] into %[[VAL_11]]{{\[}}%[[VAL_12]]] [32] [1] : tensor<32xf32> into tensor<256xf32>
// CHECK:               scf.yield %[[VAL_16]] : tensor<256xf32>
// CHECK:             }
// CHECK:             hivm.hir.store ins(%[[VAL_9]] : tensor<256xf32>) outs(%{{.*}} : memref<256xf32>) {tiled_op}
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK:           return
// CHECK:         }
#map = affine_map<()[s0] -> (s0 * 256)>
#map1 = affine_map<()[s0] -> (s0 * 64)>
module {
  func.func @bubble_up_tiling_loop(%arg0: tensor<512xf32>, %arg1: memref<256xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %0 = tensor.empty() : tensor<64xf32>
    scf.for %arg2 = %c0 to %c2 step %c1 {
      %1 = affine.apply #map()[%arg2]
      %2 = scf.for %arg3 = %c0 to %c8 step %c1 iter_args(%arg4 = %arg0) -> (tensor<512xf32>) {
        %3 = affine.apply #map1()[%arg3]
        %extracted_slice_0 = tensor.extract_slice %arg4[%3] [64] [1] : tensor<512xf32> to tensor<64xf32>
        %4 = hivm.hir.vln ins(%extracted_slice_0 : tensor<64xf32>) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
        %inserted_slice = tensor.insert_slice %4 into %arg4[%3] [64] [1] : tensor<64xf32> into tensor<512xf32>
        scf.yield %inserted_slice : tensor<512xf32>
      }
      %extracted_slice = tensor.extract_slice %2[%1] [256] [1] {to_be_bubbled_slice = 0 : i64} : tensor<512xf32> to tensor<256xf32>
      hivm.hir.store ins(%extracted_slice : tensor<256xf32>) outs(%arg1 : memref<256xf32>) {tiled_op}
    } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
    return
  }
}

// -----
// CHECK-NOT: bubble_up_slice_non_hivm
#map1 = affine_map<()[s0] -> (s0 * 2)>
func.func @bubble_up_slice_non_hivm(%arg0: tensor<4xf32>, %arg3: memref<2xf32>) {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() :  tensor<4xf32>
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    scf.for %arg2 = %c0 to %c2 step %c1 {
      %10 = affine.apply #map1()[%arg2]
      %29 = math.sqrt %arg0: tensor<4xf32>
      %extracted_slice = tensor.extract_slice %29[%10] [2] [1] {to_be_bubbled_slice = 0 : i64} : tensor<4xf32> to   tensor<2xf32>
      hivm.hir.store ins(%extracted_slice : tensor<2xf32>) outs(%arg3 : memref<2xf32>)
      scf.yield
    } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
    return
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_reduce1(
// CHECK-SAME:                                      %[[VAL_0:.*]]: tensor<5x4xf32>) -> tensor<2xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_2:.*]] = tensor.empty() : tensor<2x1xf32>
// CHECK:           %[[VAL_3:.*]] = hivm.hir.vreduce <sum> ins(%[[VAL_1]] : tensor<2x4xf32>) outs(%[[VAL_2]] : tensor<2x1xf32>) reduce_dims = [1] -> tensor<2x1xf32>
// CHECK:           %[[VAL_4:.*]] = tensor.collapse_shape %[[VAL_3]] {{\[\[}}0, 1]] : tensor<2x1xf32> into tensor<2xf32>
// CHECK:           return %[[VAL_4]] : tensor<2xf32>
// CHECK:         }
func.func @bubble_up_hivm_reduce1(%arg0: tensor<5x4xf32>) -> tensor<2xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<5xf32>
    %expanded = tensor.expand_shape %0 [[0, 1]] output_shape [5, 1] : tensor<5xf32> into tensor<5x1xf32>
    %51 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<5x4xf32>) outs(%expanded : tensor<5x1xf32>) reduce_dims = [1] -> tensor<5x1xf32>
    %collapsed = tensor.collapse_shape %51 [[0, 1]] : tensor<5x1xf32> into tensor<5xf32>

    %extracted_slice = tensor.extract_slice %collapsed[0] [2] [1] {to_be_bubbled_slice = 0 : i64} : tensor<5xf32> to tensor<2xf32>
    return %extracted_slice : tensor<2xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_reduce(
// CHECK-SAME:                                     %[[VAL_0:.*]]: tensor<5x4xf32>) -> tensor<2xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice
// CHECK:           %[[VAL_2:.*]] = tensor.empty() : tensor<2x1xf32>
// CHECK:           %[[VAL_3:.*]] = hivm.hir.vreduce <sum> ins(%[[VAL_1]] : tensor<2x4xf32>) outs(%[[VAL_2]] : tensor<2x1xf32>) reduce_dims = [1] -> tensor<2x1xf32>
// CHECK:           %[[VAL_4:.*]] = tensor.collapse_shape %[[VAL_3]] {{\[\[}}0, 1]] : tensor<2x1xf32> into tensor<2xf32>
// CHECK:           return %[[VAL_4]] : tensor<2xf32>
// CHECK:         }
func.func @bubble_up_hivm_reduce(%arg0: tensor<5x4xf32>) -> tensor<2xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<5xf32>
    %expanded = tensor.expand_shape %0 [[0, 1]] output_shape [5, 1] : tensor<5xf32> into tensor<5x1xf32>
    %51 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<5x4xf32>) outs(%expanded : tensor<5x1xf32>) reduce_dims = [1] -> tensor<5x1xf32>
    %collapsed = tensor.collapse_shape %51 [[0, 1]] : tensor<5x1xf32> into tensor<5xf32>

    %extracted_slice = tensor.extract_slice %collapsed[0] [2] [1] {to_be_bubbled_slice = 0 : i64} : tensor<5xf32> to tensor<2xf32>
    return %extracted_slice : tensor<2xf32>
}


// -----
// CHECK-LABEL:   func.func @bubble_up_varange(
// CHECK-SAME:                                 %[[VAL_0:.*]]: tensor<128xi32>) -> tensor<64xi32> {
// CHECK:            %c1 = arith.constant 1 : index
// CHECK:            %c64 = arith.constant 64 : index
// CHECK:            %[[VAL_1:.*]] = tensor.extract_slice %[[VAL_0:.*]][64] [64] [1] {to_be_bubbled_slice = 0 : i64} : tensor<128xi32> to tensor<64xi32>
// CHECK:            %[[VAL_2:.*]] = hivm.hir.varange offset[%c64] strides[%c1] outs(%[[VAL_1:.*]] : tensor<64xi32>) -> tensor<64xi32>
// CHECK:            return %[[VAL_2:.*]] : tensor<64xi32>
// CHECK:        }
func.func @bubble_up_varange(%arg0 : tensor<128xi32>) -> tensor<64xi32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %14 = hivm.hir.varange offset[%c0] strides[%c1] outs(%arg0 : tensor<128xi32>) -> tensor<128xi32>
    %extracted_slice = tensor.extract_slice %14[64] [64] [1] {to_be_bubbled_slice = 0 : i64} : tensor<128xi32> to tensor<64xi32>
    return %extracted_slice : tensor<64xi32>
}


// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_fixpipe(
// CHECK-SAME:                                      %[[VAL_0:.*]]: tensor<128x128xf32>) -> tensor<64x128xf32> {
// CHECK:           %[[VAL_1:.*]] = tensor.empty() : tensor<64x128xf32>
// CHECK:           %[[VAL_2:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%[[VAL_0:.*]] : tensor<128x128xf32>) outs(%[[VAL_1:.*]] : tensor<64x128xf32>) dual_dst_mode = <ROW_SPLIT> -> tensor<64x128xf32>
// CHECK:           return %[[VAL_2:.*]] : tensor<64x128xf32>
// CHECK:         }
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @bubble_up_hivm_fixpipe(%arg0 : tensor<128x128xf32>) -> tensor<64x128xf32> {
    %0 = tensor.empty() : tensor<128x128xf32>
    %2 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%arg0 : tensor<128x128xf32>) outs(%0 : tensor<128x128xf32>) -> tensor<128x128xf32>
    %extracted_slice = tensor.extract_slice %2[0, 0] [64,128] [1,1] {to_be_bubbled_slice = 0 : i64} : tensor<128x128xf32> to tensor<64x128xf32>
    return %extracted_slice : tensor<64x128xf32>
  }
}

// -----
// The sliced retarget must keep the pre-quant scale operand.
// CHECK-LABEL: func.func @bubble_up_hivm_fixpipe_keeps_quant_scale
// CHECK:           %[[VAL_1:.*]] = tensor.empty() : tensor<64x128xf32>
// CHECK:           %[[VAL_2:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F32_PRE>} ins(%{{.*}} : tensor<128x128xf32>) outs(%[[VAL_1:.*]] : tensor<64x128xf32>) quant_scale = %{{.*}} : f32 dual_dst_mode = <ROW_SPLIT> -> tensor<64x128xf32>
// CHECK:           return %[[VAL_2:.*]] : tensor<64x128xf32>
// CHECK:         }
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @bubble_up_hivm_fixpipe_keeps_quant_scale(%arg0 : tensor<128x128xf32>, %scale : f32) -> tensor<64x128xf32> {
    %0 = tensor.empty() : tensor<128x128xf32>
    %1 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F32_PRE>} ins(%arg0 : tensor<128x128xf32>) outs(%0 : tensor<128x128xf32>) quant_scale = %scale : f32 -> tensor<128x128xf32>
    %extracted_slice = tensor.extract_slice %1[0, 0] [64,128] [1,1] {to_be_bubbled_slice = 0 : i64} : tensor<128x128xf32> to tensor<64x128xf32>
    return %extracted_slice : tensor<64x128xf32>
  }
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_bitcast_1d_static(
// CHECK-SAME:                                                %[[VAL_0:.*]]: tensor<64xf32>) -> tensor<32xi32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice %[[VAL_0]][0] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<32xf32>
// CHECK:           %[[VAL_2:.*]] = hivm.hir.bitcast %[[VAL_1]] : tensor<32xf32> -> tensor<32xi32>
// CHECK:           return %[[VAL_2]] : tensor<32xi32>
// CHECK:         }
func.func @bubble_up_hivm_bitcast_1d_static(%arg0: tensor<64xf32>) -> tensor<32xi32> {
    %1 = hivm.hir.bitcast %arg0 : tensor<64xf32> -> tensor<64xi32>
    %extracted_slice = tensor.extract_slice %1[0] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xi32> to tensor<32xi32>
    return %extracted_slice : tensor<32xi32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_bitcast_1d_dyn(
// CHECK-SAME:                                             %[[VAL_0:.*]]: tensor<64xf32>,
// CHECK-SAME:                                             %[[VAL_1:.*]]: index,
// CHECK-SAME:                                             %[[VAL_2:.*]]: index) -> tensor<?xi32> {
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_0]]{{\[}}%[[VAL_1]]] {{\[}}%[[VAL_2]]] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<?xf32>
// CHECK:           %[[VAL_4:.*]] = hivm.hir.bitcast %[[VAL_3]] : tensor<?xf32> -> tensor<?xi32>
// CHECK:           return %[[VAL_4]] : tensor<?xi32>
func.func @bubble_up_hivm_bitcast_1d_dyn(%arg0: tensor<64xf32>, %offset: index, %size: index) -> tensor<?xi32> {
  %1 = hivm.hir.bitcast %arg0 : tensor<64xf32> -> tensor<64xi32>
  %extracted_slice = tensor.extract_slice %1[%offset] [%size] [1] {to_be_bubbled_slice = 0 : i64}: tensor<64xi32> to tensor<?xi32>
  return %extracted_slice : tensor<?xi32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_bitcast_1d_dyn2(
// CHECK-SAME:                                              %[[VAL_0:.*]]: tensor<?xf32>,
// CHECK-SAME:                                              %[[VAL_1:.*]]: index,
// CHECK-SAME:                                              %[[VAL_2:.*]]: index) -> tensor<?xi32> {
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_0]]{{\[}}%[[VAL_1]]] {{\[}}%[[VAL_2]]] [1] {to_be_bubbled_slice = 0 : i64} : tensor<?xf32> to tensor<?xf32>
// CHECK:           %[[VAL_4:.*]] = hivm.hir.bitcast %[[VAL_3]] : tensor<?xf32> -> tensor<?xi32>
// CHECK:           return %[[VAL_4]] : tensor<?xi32>
// CHECK:         }
func.func @bubble_up_hivm_bitcast_1d_dyn2(%arg0: tensor<?xf32>, %offset: index, %size: index) -> tensor<?xi32> {
  %1 = hivm.hir.bitcast %arg0 : tensor<?xf32> -> tensor<?xi32>
  %extracted_slice = tensor.extract_slice %1[%offset] [%size] [1] {to_be_bubbled_slice = 0 : i64}: tensor<?xi32> to tensor<?xi32>
  return %extracted_slice : tensor<?xi32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_bitcast_2d_static(
// CHECK-SAME:                                                %[[VAL_0:.*]]: tensor<32x64xf32>) -> tensor<16x64xi32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice %[[VAL_0]][1, 0] [16, 64] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<32x64xf32> to tensor<16x64xf32>
// CHECK:           %[[VAL_2:.*]] = hivm.hir.bitcast %[[VAL_1]] : tensor<16x64xf32> -> tensor<16x64xi32>
// CHECK:           return %[[VAL_2]] : tensor<16x64xi32>
// CHECK:         }
func.func @bubble_up_hivm_bitcast_2d_static(%arg0: tensor<32x64xf32>) -> tensor<16x64xi32> {
    %1 = hivm.hir.bitcast %arg0 : tensor<32x64xf32> -> tensor<32x64xi32>
    %extracted_slice = tensor.extract_slice %1[1,0] [16,64] [1,1] {to_be_bubbled_slice = 0 : i64} : tensor<32x64xi32> to tensor<16x64xi32>
    return %extracted_slice : tensor<16x64xi32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_bitcast_2d_dyn(
// CHECK-SAME:                                             %[[VAL_0:.*]]: tensor<31x64xf32>,
// CHECK-SAME:                                             %[[VAL_1:.*]]: index,
// CHECK-SAME:                                             %[[VAL_2:.*]]: index) -> tensor<?x64xi32> {
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_0]]{{\[}}%[[VAL_1]], 0] {{\[}}%[[VAL_2]], 64] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<31x64xf32> to tensor<?x64xf32>
// CHECK:           %[[VAL_4:.*]] = hivm.hir.bitcast %[[VAL_3]] : tensor<?x64xf32> -> tensor<?x64xi32>
// CHECK:           return %[[VAL_4]] : tensor<?x64xi32>
// CHECK:         }
func.func @bubble_up_hivm_bitcast_2d_dyn(%arg0: tensor<31x64xf32>, %offset: index, %size: index) -> tensor<?x64xi32> {
  %1 = hivm.hir.bitcast %arg0 : tensor<31x64xf32> -> tensor<31x64xi32>
  %extracted_slice = tensor.extract_slice %1[%offset,0] [%size,64] [1,1] {to_be_bubbled_slice = 0 : i64}: tensor<31x64xi32> to tensor<?x64xi32>
  return %extracted_slice : tensor<?x64xi32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_hivm_bitcast_2d_dyn2(
// CHECK-SAME:                                              %[[VAL_0:.*]]: tensor<?x64xf32>,
// CHECK-SAME:                                              %[[VAL_1:.*]]: index,
// CHECK-SAME:                                              %[[VAL_2:.*]]: index) -> tensor<?x64xi32> {
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_0]]{{\[}}%[[VAL_1]], 0] {{\[}}%[[VAL_2]], 64] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<?x64xf32> to tensor<?x64xf32>
// CHECK:           %[[VAL_4:.*]] = hivm.hir.bitcast %[[VAL_3]] : tensor<?x64xf32> -> tensor<?x64xi32>
// CHECK:           return %[[VAL_4]] : tensor<?x64xi32>
// CHECK:         }
func.func @bubble_up_hivm_bitcast_2d_dyn2(%arg0: tensor<?x64xf32>, %offset: index, %size: index) -> tensor<?x64xi32> {
  %1 = hivm.hir.bitcast %arg0 : tensor<?x64xf32> -> tensor<?x64xi32>
  %extracted_slice = tensor.extract_slice %1[%offset,0] [%size,64] [1,1] {to_be_bubbled_slice = 0 : i64}: tensor<?x64xi32> to tensor<?x64xi32>
  return %extracted_slice : tensor<?x64xi32>
}

// -----
// CHECK-LABEL:   func.func @trivial_collapse(
// CHECK-SAME:                                %[[VAL_0:.*]]: tensor<1x64x1xf32>,
// CHECK-SAME:                                %[[VAL_1:.*]]: memref<64xf32>,
// CHECK-SAME:                                %[[VAL_2:.*]]: index) {
// CHECK:           %[[VAL_3:.*]] = memref.subview %[[VAL_1]]{{\[}}%[[VAL_2]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : memref<64xf32> to memref<32xf32, strided<[1], offset: ?>>
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_0]][0, %[[VAL_2]], 0] [1, 32, 1] [1, 1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<1x64x1xf32> to tensor<1x32x1xf32>
// CHECK:           %[[VAL_5:.*]] = tensor.collapse_shape %[[VAL_4]] {{\[\[}}0, 1, 2]] : tensor<1x32x1xf32> into tensor<32xf32>
// CHECK:           %[[VAL_6:.*]] = tensor.empty() : tensor<32xf32>
// CHECK:           %[[VAL_7:.*]] = hivm.hir.vln ins(%[[VAL_5]] : tensor<32xf32>) outs(%[[VAL_6]] : tensor<32xf32>) -> tensor<32xf32>
// CHECK:           hivm.hir.store ins(%[[VAL_7]] : tensor<32xf32>) outs(%[[VAL_3]] : memref<32xf32, strided<[1], offset: ?>>) {tiled_op}
// CHECK:           return
// CHECK:         }
func.func @trivial_collapse(%arg0: tensor<1x64x1xf32>, %arg1: memref<64xf32>, %offset: index) {
  %subview = memref.subview %arg1[%offset] [32] [1] {to_be_bubbled_slice = 0 : i64} : memref<64xf32> to memref<32xf32, strided<[1], offset: ?>>
  %1 = tensor.empty() : tensor<64xf32>
  %collapsed = tensor.collapse_shape %arg0 [[0, 1, 2]] : tensor<1x64x1xf32> into tensor<64xf32>
  %2 = hivm.hir.vln ins(%collapsed : tensor<64xf32>) outs(%1 : tensor<64xf32>) -> tensor<64xf32>
  %extracted_slice = tensor.extract_slice %2[%offset] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<32xf32>
  hivm.hir.store ins(%extracted_slice : tensor<32xf32>) outs(%subview : memref<32xf32, strided<[1], offset: ?>>) {tiled_op}
  return
}

// -----
// CHECK-LABEL:   func.func @trivial_collapse2(
// CHECK-SAME:                                 %[[VAL_0:.*]]: tensor<1x1x64xf32>,
// CHECK-SAME:                                 %[[VAL_1:.*]]: memref<1x64xf32>,
// CHECK-SAME:                                 %[[VAL_2:.*]]: index) {
// CHECK:           %[[VAL_3:.*]] = memref.subview %[[VAL_1]][0, %[[VAL_2]]] [1, 32] [1, 1] {to_be_bubbled_slice = 1 : i64} : memref<1x64xf32> to memref<1x32xf32, strided<[64, 1], offset: ?>>
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_0]][0, 0, %[[VAL_2]]] [1, 1, 32] [1, 1, 1] {to_be_bubbled_slice = 2 : i64} : tensor<1x1x64xf32> to tensor<1x1x32xf32>
// CHECK:           %[[VAL_5:.*]] = tensor.collapse_shape %[[VAL_4]] {{\[\[}}0, 1], [2]] : tensor<1x1x32xf32> into tensor<1x32xf32>
// CHECK:           %[[VAL_6:.*]] = tensor.empty() : tensor<1x32xf32>
// CHECK:           %[[VAL_7:.*]] = hivm.hir.vln ins(%[[VAL_5]] : tensor<1x32xf32>) outs(%[[VAL_6]] : tensor<1x32xf32>) -> tensor<1x32xf32>
// CHECK:           hivm.hir.store ins(%[[VAL_7]] : tensor<1x32xf32>) outs(%[[VAL_3]] : memref<1x32xf32, strided<[64, 1], offset: ?>>) {tiled_op}
// CHECK:           return
// CHECK:         }
func.func @trivial_collapse2(%arg0: tensor<1x1x64xf32>, %arg1: memref<1x64xf32>, %arg2: index) {
  %subview = memref.subview %arg1[0, %arg2] [1, 32] [1, 1] {to_be_bubbled_slice = 1 : i64} : memref<1x64xf32> to memref<1x32xf32, strided<[64, 1], offset: ?>>
  %0 = tensor.empty() : tensor<1x64xf32>
  %collapsed = tensor.collapse_shape %arg0 [[0, 1], [2]] : tensor<1x1x64xf32> into tensor<1x64xf32>
  %1 = hivm.hir.vln ins(%collapsed : tensor<1x64xf32>) outs(%0 : tensor<1x64xf32>) -> tensor<1x64xf32>
  %extracted_slice = tensor.extract_slice %1[0, %arg2] [1, 32] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<1x64xf32> to tensor<1x32xf32>
  hivm.hir.store ins(%extracted_slice : tensor<1x32xf32>) outs(%subview : memref<1x32xf32, strided<[64, 1], offset: ?>>) {tiled_op}
  return
}

// -----
// CHECK-LABEL:   func.func @extract_slice_attribute(
// CHECK-SAME:                                       %[[VAL_0:.*]]: tensor<4x32x64xi32>) -> tensor<16x64xi32> {
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice %[[VAL_0]][0, 0, 0] [4, 16, 64] [1, 1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<4x32x64xi32> to tensor<4x16x64xi32>
// CHECK:           %[[VAL_2:.*]] = tensor.extract_slice %[[VAL_1]][0, 0, 0] [1, 16, 64] [1, 1, 1] {hivm.preload_workspace} : tensor<4x16x64xi32> to tensor<16x64xi32>
// CHECK:           return %[[VAL_2]] : tensor<16x64xi32>
// CHECK:         }
func.func @extract_slice_attribute(%arg0: tensor<4x32x64xi32>) -> tensor<16x64xi32> {
  %extracted_slice = tensor.extract_slice %arg0[0, 0, 0] [1, 32, 64] [1, 1, 1] {hivm.preload_workspace} : tensor<4x32x64xi32> to tensor<32x64xi32>
  %extracted_slice_0 = tensor.extract_slice %extracted_slice[0, 0] [16, 64] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<32x64xi32> to tensor<16x64xi32>
  return %extracted_slice_0 : tensor<16x64xi32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_vtranspose(
// CHECK-SAME:      %[[A0:.*]]: tensor<4x8xf32>, %[[A1:.*]]: tensor<8x4xf32>) -> tensor<2x4xf32> {
// CHECK-DAG:       %[[EXT0:.*]] = tensor.extract_slice %[[A0]][0, 0] [4, 2] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<4x8xf32> to tensor<4x2xf32>
// CHECK-DAG:       %[[EXT1:.*]] = tensor.extract_slice %[[A1]][0, 0] [2, 4] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<8x4xf32> to tensor<2x4xf32>
// CHECK:           %{{.*}} = hivm.hir.vtranspose ins(%[[EXT0]] : tensor<4x2xf32>) outs(%[[EXT1]] : tensor<2x4xf32>) permutation = [1, 0] -> tensor<2x4xf32>
// CHECK:           return %{{.*}} : tensor<2x4xf32>
// CHECK:         }
func.func @bubble_up_vtranspose(%arg0: tensor<4x8xf32>, %arg1: tensor<8x4xf32>) -> tensor<2x4xf32> {
  %0 = hivm.hir.vtranspose ins(%arg0 : tensor<4x8xf32>) outs(%arg1 : tensor<8x4xf32>) permutation = [1, 0] -> tensor<8x4xf32>
  %1 = tensor.extract_slice %0[0, 0] [2, 4] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<8x4xf32> to tensor<2x4xf32>
  return %1 : tensor<2x4xf32>
}

// -----
// Bubble-up through hivm.hir.vtranspose: slice on result maps to src via
// permutation; dst empty + slice folds to empty of tile shape.
// CHECK-LABEL:   func.func @bubble_up_vtranspose2(
// CHECK-SAME:      %[[A:.*]]: tensor<8x4xf32>) -> tensor<4x4xf32> {
// CHECK:           %[[S:.*]] = tensor.extract_slice %[[A]][0, 0] [4, 4] [1, 1] {to_be_bubbled_slice = 0 : i64}
// CHECK:           %[[D:.*]] = tensor.empty() : tensor<4x4xf32>
// CHECK:           %[[R:.*]] = hivm.hir.vtranspose ins(%[[S]] : tensor<4x4xf32>) outs(%[[D]] : tensor<4x4xf32>) permutation = [1, 0] -> tensor<4x4xf32>
// CHECK:           return %[[R]] : tensor<4x4xf32>
// CHECK:         }
func.func @bubble_up_vtranspose2(%arg0: tensor<8x4xf32>) -> tensor<4x4xf32> {
  %empty = tensor.empty() : tensor<4x8xf32>
  %t = hivm.hir.vtranspose ins(%arg0 : tensor<8x4xf32>) outs(%empty : tensor<4x8xf32>) permutation = [1, 0] -> tensor<4x8xf32>
  %e = tensor.extract_slice %t[0, 0] [4, 4] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<4x8xf32> to tensor<4x4xf32>
  return %e : tensor<4x4xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_vinterleave(
// CHECK-SAME:                                     %[[VAL_0:.*]]: tensor<32x16x1xi32>) -> tensor<16x16x2xi32> {
// CHECK:          %[[VAL_1:.*]] = tensor.extract_slice
// CHECK:          %[[VAL_2:.*]] = tensor.empty() : tensor<16x16x2xi32>
// CHECK:          %[[VAL_3:.*]] = hivm.hir.vinterleave ins(%[[VAL_1:.*]], %[[VAL_1:.*]] : tensor<16x16x1xi32>, tensor<16x16x1xi32>) outs(%[[VAL_2:.*]] : tensor<16x16x2xi32>) interleave_channel_nums = 2 -> tensor<16x16x2xi32>
// CHECK:          return %[[VAL_3:.*]] : tensor<16x16x2xi32>
// CHECK:         }
func.func @bubble_up_vinterleave(%arg0: tensor<32x16x1xi32>) -> tensor<16x16x2xi32> {
  %62 = tensor.empty() : tensor<32x16x2xi32>
  %63 = hivm.hir.vinterleave ins(%arg0, %arg0 : tensor<32x16x1xi32>, tensor<32x16x1xi32>) outs(%62 : tensor<32x16x2xi32>) interleave_channel_nums = 2 -> tensor<32x16x2xi32>
  %extracted_slice = tensor.extract_slice %63[0, 0, 0] [16, 16, 2] [1, 1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<32x16x2xi32> to tensor<16x16x2xi32>
  return %extracted_slice : tensor<16x16x2xi32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_if(
// CHECK-SAME:                            %[[VAL_0:.*]]: i1,
// CHECK-SAME:                            %[[VAL_1:.*]]: tensor<8x8xf32>,
// CHECK-SAME:                            %[[VAL_2:.*]]: tensor<8x8xf32>) -> tensor<4x8xf32> {
// CHECK:           %[[VAL_3:.*]] = scf.if %[[VAL_0]] -> (tensor<4x8xf32>) {
// CHECK:             %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_1]][0, 0] [4, 8] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<8x8xf32> to tensor<4x8xf32>
// CHECK:             scf.yield %[[VAL_4]] : tensor<4x8xf32>
// CHECK:           } else {
// CHECK:             %[[VAL_5:.*]] = tensor.extract_slice %[[VAL_2]][0, 0] [4, 8] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<8x8xf32> to tensor<4x8xf32>
// CHECK:             scf.yield %[[VAL_5]] : tensor<4x8xf32>
// CHECK:           }
// CHECK:           return %[[VAL_3]] : tensor<4x8xf32>
// CHECK:         }
func.func @bubble_up_if(%cond: i1,
                        %arg0: tensor<8x8xf32>,
                        %arg1: tensor<8x8xf32>)
    -> tensor<4x8xf32> {

  %r = scf.if %cond -> tensor<8x8xf32> {
    scf.yield %arg0 : tensor<8x8xf32>
  } else {
    scf.yield %arg1 : tensor<8x8xf32>
  }

  %slice = tensor.extract_slice %r[0, 0] [4, 8] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<8x8xf32> to tensor<4x8xf32>

  return %slice : tensor<4x8xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_select(
// CHECK-SAME:                                %[[VAL_0:.*]]: i1,
// CHECK-SAME:                                %[[VAL_1:.*]]: tensor<64x128xf32>,
// CHECK-SAME:                                %[[VAL_2:.*]]: tensor<64x128xf32>) -> tensor<32x128xf32> {
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_1]][0, 0] [32, 128] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<64x128xf32> to tensor<32x128xf32>
// CHECK:           %[[VAL_4:.*]] = tensor.extract_slice %[[VAL_2]][0, 0] [32, 128] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<64x128xf32> to tensor<32x128xf32>
// CHECK:           %[[VAL_5:.*]] = arith.select %[[VAL_0]], %[[VAL_3]], %[[VAL_4]] : tensor<32x128xf32>
// CHECK:           return %[[VAL_5]] : tensor<32x128xf32>
// CHECK:         }
func.func @bubble_up_select(
    %cond: i1,
    %arg0: tensor<64x128xf32>,
    %arg1: tensor<64x128xf32>)
    -> tensor<32x128xf32> {

  %sel = arith.select %cond, %arg0, %arg1
      : tensor<64x128xf32>

  %slice = tensor.extract_slice %sel[0, 0] [32, 128] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x128xf32> to tensor<32x128xf32>

  return %slice : tensor<32x128xf32>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_empty_odd_buffer_size(
// CHECK:           %[[EMPTY:.*]] = tensor.empty(%arg0) : tensor<?x80xf16>
// CHECK:           annotation.mark %[[EMPTY]] {buffer_size_in_byte = 9280 : i64} : tensor<?x80xf16>
func.func @bubble_up_empty_odd_buffer_size(%arg0: index) -> tensor<?x80xf16> {
  %empty = tensor.empty() : tensor<115x80xf16>
  %slice = tensor.extract_slice %empty[0, 0] [%arg0, 80] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<115x80xf16> to tensor<?x80xf16>
  return %slice : tensor<?x80xf16>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_alloc_odd_buffer_size(
// CHECK-SAME:                                                    %[[SRC:.*]]: memref<?xf16>,
// CHECK-SAME:                                                    %[[SIZE:.*]]: index) -> tensor<?x80xf16> {
// CHECK:           %[[SLICED_ALLOC:.*]] = memref.alloc(%[[SIZE]]) : memref<?x80xf16>
// CHECK:           annotation.mark %[[SLICED_ALLOC]] {buffer_size_in_byte = 9280 : i64} : memref<?x80xf16>
// CHECK:           hivm.hir.load ins({{.*}} : memref<?x80xf16, strided<[80, 1], offset: ?>>) outs(%[[SLICED_ALLOC]] : memref<?x80xf16>)
// CHECK:           %[[TENSOR:.*]] = bufferization.to_tensor %[[SLICED_ALLOC]] restrict writable : memref<?x80xf16>
// CHECK:           return %[[TENSOR]] : tensor<?x80xf16>
// CHECK:         }
func.func @bubble_up_alloc_odd_buffer_size(
    %arg0: memref<?xf16>, %arg1: index) -> tensor<?x80xf16> {
  %alloc = memref.alloc() : memref<115x80xf16>
  %src = memref.reinterpret_cast %arg0 to offset: [0], sizes: [115, 80], strides: [80, 1]
      : memref<?xf16> to memref<115x80xf16, strided<[80, 1], offset: ?>>
  hivm.hir.load ins(%src : memref<115x80xf16, strided<[80, 1], offset: ?>>) outs(%alloc : memref<115x80xf16>)
  %tensor = bufferization.to_tensor %alloc restrict writable : memref<115x80xf16>
  %slice = tensor.extract_slice %tensor[0, 0] [%arg1, 80] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<115x80xf16> to tensor<?x80xf16>
  return %slice : tensor<?x80xf16>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_subview_alloc_odd_buffer_size(
// CHECK-SAME:                                                            %[[SRC:.*]]: memref<?xf16>,
// CHECK-SAME:                                                            %[[SIZE:.*]]: index) -> tensor<?x80xf16> {
// CHECK:           %[[SLICED_ALLOC:.*]] = memref.alloc(%[[SIZE]]) : memref<?x80xf16>
// CHECK:           annotation.mark %[[SLICED_ALLOC]] {buffer_size_in_byte = 9280 : i64} : memref<?x80xf16>
// CHECK:           %[[DST_SUBVIEW:.*]] = memref.subview %[[SLICED_ALLOC]]
// CHECK:           hivm.hir.load ins({{.*}} : memref<?x80xf16, strided<[80, 1], offset: ?>>) outs(%[[DST_SUBVIEW]] : memref<?x80xf16, strided<[80, 1]>>)
// CHECK:           %[[TENSOR:.*]] = bufferization.to_tensor %[[SLICED_ALLOC]] restrict writable : memref<?x80xf16>
// CHECK:           return %[[TENSOR]] : tensor<?x80xf16>
// CHECK:         }
func.func @bubble_up_subview_alloc_odd_buffer_size(
    %arg0: memref<?xf16>, %arg1: index) -> tensor<?x80xf16> {
  %alloc = memref.alloc() : memref<115x80xf16>
  %dst = memref.subview %alloc[0, 0] [115, 80] [1, 1]
      : memref<115x80xf16> to memref<115x80xf16, strided<[80, 1]>>
  %src_base = memref.reinterpret_cast %arg0 to offset: [0], sizes: [115, 80], strides: [80, 1]
      : memref<?xf16> to memref<115x80xf16, strided<[80, 1], offset: ?>>
  %src = memref.subview %src_base[0, 0] [115, 80] [1, 1]
      : memref<115x80xf16, strided<[80, 1], offset: ?>> to memref<115x80xf16, strided<[80, 1], offset: ?>>
  hivm.hir.load ins(%src : memref<115x80xf16, strided<[80, 1], offset: ?>>) outs(%dst : memref<115x80xf16, strided<[80, 1]>>)
  %tensor = bufferization.to_tensor %alloc restrict writable : memref<115x80xf16>
  %slice = tensor.extract_slice %tensor[0, 0] [%arg1, 80] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<115x80xf16> to tensor<?x80xf16>
  return %slice : tensor<?x80xf16>
}

// -----
// CHECK-LABEL:   func.func @bubble_up_extract_of_insert_same_dim_dynamic(
// CHECK:           %[[VAL_0:.*]] = arith.constant 32 : index
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice %arg0[%arg3] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<32xf32>
// CHECK:           %[[VAL_2:.*]] = arith.minsi %arg3, %arg2 : index
// CHECK:           %[[VAL_3:.*]] = arith.subi %arg2, %[[VAL_2]] : index
// CHECK:           %[[VAL_4:.*]] = arith.minsi %[[VAL_3]], %[[VAL_0]] : index
// CHECK:           %[[VAL_5:.*]] = tensor.extract_slice %[[VAL_1]][0] [%[[VAL_4]]] [1] : tensor<32xf32> to tensor<?xf32>
// CHECK:           %[[VAL_6:.*]] = tensor.extract_slice %arg1[%arg3] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<32xf32>
// CHECK:           %[[VAL_7:.*]] = tensor.insert_slice %[[VAL_5]] into %[[VAL_6]][0] [%[[VAL_4]]] [1] : tensor<?xf32> into tensor<32xf32>
// CHECK:           return %[[VAL_7]] : tensor<32xf32>
// CHECK:         }
func.func @bubble_up_extract_of_insert_same_dim_dynamic(
    %arg0: tensor<64xf32>, %arg1: tensor<64xf32>, %arg2: index, %arg3: index)
    -> tensor<32xf32> {
  %0 = tensor.extract_slice %arg0[0] [%arg2] [1]
      : tensor<64xf32> to tensor<?xf32>
  %1 = tensor.insert_slice %0 into %arg1[0] [%arg2] [1]
      : tensor<?xf32> into tensor<64xf32>
  %2 = tensor.extract_slice %1[%arg3] [32] [1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64xf32> to tensor<32xf32>
  return %2 : tensor<32xf32>
}

// -----
// Extract/insert with a non-zero offset must be rewritten into the tiled
// coordinate space. Keeping the original offset on the tiled tensor is OOB.
// CHECK-LABEL:   func.func @bubble_up_extract_of_insert_same_dim_dynamic_offset(
// CHECK-SAME:           %[[SRC:.*]]: tensor<16xf32>, %[[DST:.*]]: tensor<16xf32>, %[[OFF:.*]]: index, %[[SIZE:.*]]: index, %[[TILE:.*]]: index)
// CHECK:           %[[ZERO:.*]] = arith.constant 0 : index
// CHECK:           %[[C8:.*]] = arith.constant 8 : index
// CHECK:           %[[TSRC:.*]] = tensor.extract_slice %[[SRC]]{{\[}}%[[TILE]]] [8] [1] {to_be_bubbled_slice = 0 : i64} : tensor<16xf32> to tensor<8xf32>
// CHECK:           %[[REL:.*]] = arith.subi %[[OFF]], %[[TILE]] : index
// CHECK:           %[[END:.*]] = arith.addi %[[REL]], %[[SIZE]] : index
// CHECK:           %[[LB:.*]] = arith.maxsi %[[REL]], %[[ZERO]] : index
// CHECK:           %[[LOCAL_OFF:.*]] = arith.minsi %[[LB]], %[[C8]] : index
// CHECK:           %[[UB:.*]] = arith.minsi %[[END]], %[[C8]] : index
// CHECK:           %[[CLAMPED:.*]] = arith.maxsi %[[LOCAL_OFF]], %[[UB]] : index
// CHECK:           %[[LOCAL_SIZE:.*]] = arith.subi %[[CLAMPED]], %[[LOCAL_OFF]] : index
// CHECK:           %[[EXT:.*]] = tensor.extract_slice %[[TSRC]]{{\[}}%[[LOCAL_OFF]]] {{\[}}%[[LOCAL_SIZE]]] [1] : tensor<8xf32> to tensor<?xf32>
// CHECK:           %[[TDST:.*]] = tensor.extract_slice %[[DST]]{{\[}}%[[TILE]]] [8] [1] {to_be_bubbled_slice = 0 : i64} : tensor<16xf32> to tensor<8xf32>
// CHECK:           %[[INS:.*]] = tensor.insert_slice %[[EXT]] into %[[TDST]]{{\[}}%[[LOCAL_OFF]]] {{\[}}%[[LOCAL_SIZE]]] [1] : tensor<?xf32> into tensor<8xf32>
// CHECK:           return %[[INS]] : tensor<8xf32>
// CHECK:         }
func.func @bubble_up_extract_of_insert_same_dim_dynamic_offset(
    %arg0: tensor<16xf32>, %arg1: tensor<16xf32>, %off: index, %size: index,
    %tile: index) -> tensor<8xf32> {
  %0 = tensor.extract_slice %arg0[%off] [%size] [1]
      : tensor<16xf32> to tensor<?xf32>
  %1 = tensor.insert_slice %0 into %arg1[%off] [%size] [1]
      : tensor<?xf32> into tensor<16xf32>
  %2 = tensor.extract_slice %1[%tile] [8] [1] {to_be_bubbled_slice = 0 : i64}
      : tensor<16xf32> to tensor<8xf32>
  return %2 : tensor<8xf32>
}

// -----
// ExtractSliceBubbleUpStrategy: Extract→Extract different dim
// Parent extracts on dim0, to_be_bubbled_slice extracts on dim1 (no overlap)
// After bubble-up: swap extraction order, extract dim1 first then dim0
// CHECK-LABEL:   func.func @bubble_up_extract_of_extract_different_dim(
// CHECK:           %[[VAL_0:.*]] = tensor.extract_slice %arg0[0, %arg2] [64, 8] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<64x16xf32> to tensor<64x8xf32>
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice %[[VAL_0]][%arg1, 0] [32, 8] [1, 1] : tensor<64x8xf32> to tensor<32x8xf32>
// CHECK:           return %[[VAL_1]] : tensor<32x8xf32>
// CHECK:         }
func.func @bubble_up_extract_of_extract_different_dim(
    %arg0: tensor<64x16xf32>, %arg1: index, %arg2: index) -> tensor<32x8xf32> {
  %0 = tensor.extract_slice %arg0[%arg1, 0] [32, 16] [1, 1]
      : tensor<64x16xf32> to tensor<32x16xf32>
  %1 = tensor.extract_slice %0[0, %arg2] [32, 8] [1, 1] {to_be_bubbled_slice = 1 : i64}
      : tensor<32x16xf32> to tensor<32x8xf32>
  return %1 : tensor<32x8xf32>
}

// -----
// ExtractSliceBubbleUpStrategy: Extract→Extract different dim, dynamic source dim
// Parent extracts dim1 with a static size from a tensor with dynamic dim1.
// After bubble-up: the new inner slice materializes the dynamic size via
// tensor.dim (instead of baking kDynamic into static_sizes).
// CHECK-LABEL:   func.func @bubble_up_extract_of_extract_different_dim_dyn_src(
// CHECK:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_1:.*]] = tensor.dim %arg0, %[[VAL_0]] : tensor<4x?x16xf32>
// CHECK:           %[[VAL_2:.*]] = tensor.extract_slice %arg0[0, 0, %arg2] [4, %[[VAL_1]], 8] [1, 1, 1] {to_be_bubbled_slice = 2 : i64} : tensor<4x?x16xf32> to tensor<4x?x8xf32>
// CHECK:           %[[VAL_3:.*]] = tensor.extract_slice %[[VAL_2]][0, %arg1, 0] [4, 8, 8] [1, 1, 1] : tensor<4x?x8xf32> to tensor<4x8x8xf32>
// CHECK:           return %[[VAL_3]] : tensor<4x8x8xf32>
// CHECK:         }
func.func @bubble_up_extract_of_extract_different_dim_dyn_src(
    %arg0: tensor<4x?x16xf32>, %arg1: index, %arg2: index) -> tensor<4x8x8xf32> {
  %0 = tensor.extract_slice %arg0[0, %arg1, 0] [4, 8, 16] [1, 1, 1]
      : tensor<4x?x16xf32> to tensor<4x8x16xf32>
  %1 = tensor.extract_slice %0[0, 0, %arg2] [4, 8, 8] [1, 1, 1] {to_be_bubbled_slice = 2 : i64}
      : tensor<4x8x16xf32> to tensor<4x8x8xf32>
  return %1 : tensor<4x8x8xf32>
}

// -----
// CHECK-LABEL: func.func @nested_rows(
// CHECK-SAME: %[[SRC:.*]]: tensor<16x12xf32>
// CHECK: %[[COLS:.*]] = tensor.extract_slice %[[SRC]][0, 6] [16, 6] [1, 1] {to_be_bubbled_slice = 1 : i64}
// CHECK: tensor.extract_slice %[[COLS]][6, 0] [3, 6] [1, 1]
func.func @nested_rows(%src: tensor<16x12xf32>) -> tensor<3x6xf32> {
  %parent = tensor.extract_slice %src[4, 0] [8, 12] [1, 1] : tensor<16x12xf32> to tensor<8x12xf32>
  %child = tensor.extract_slice %parent[2, 6] [3, 6] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<8x12xf32> to tensor<3x6xf32>
  return %child : tensor<3x6xf32>
}

// -----
// ExtractSliceBubbleUpStrategy: Extract→Extract rank-reduced
// Parent does rank-reduce (4x16x16 -> 16x16), to_be_bubbled_slice extracts from result
// After bubble-up: extract from original tensor first, then rank-reduce
// CHECK-LABEL:   func.func @bubble_up_extract_of_extract_rank_reduced(
// CHECK:           %[[VAL_0:.*]] = tensor.extract_slice %arg0[0, %arg2, 0] [4, 8, 8] [1, 1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<4x16x16xf32> to tensor<4x8x8xf32>
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice %[[VAL_0]][0, %arg1, 0] [1, 8, 8] [1, 1, 1] : tensor<4x8x8xf32> to tensor<8x8xf32>
// CHECK:           return %[[VAL_1]] : tensor<8x8xf32>
// CHECK:         }
func.func @bubble_up_extract_of_extract_rank_reduced(
    %arg0: tensor<4x16x16xf32>, %arg1: index, %arg2: index) -> tensor<8x8xf32> {
  %0 = tensor.extract_slice %arg0[0, %arg1, 0] [1, 16, 16] [1, 1, 1]
      : tensor<4x16x16xf32> to tensor<16x16xf32>
  %1 = tensor.extract_slice %0[%arg2, 0] [8, 8] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<16x16xf32> to tensor<8x8xf32>
  return %1 : tensor<8x8xf32>
}

// -----
// ExtractSliceBubbleUpStrategy: Extract→Extract rank-reduced, dynamic parent size
// The parent slice has a dynamic size: no bubble-up.
// CHECK-LABEL:   func.func @no_bubble_up_extract_of_extract_rank_reduced_dyn_size(
// CHECK:           %[[VAL_0:.*]] = tensor.extract_slice %arg0[0, %arg1, 0] [1, %arg3, 16] [1, 1, 1] : tensor<4x16x16xf32> to tensor<?x16xf32>
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice %[[VAL_0]][0, %arg2] [%arg3, 8] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<?x16xf32> to tensor<?x8xf32>
// CHECK:           return %[[VAL_1]] : tensor<?x8xf32>
// CHECK:         }
func.func @no_bubble_up_extract_of_extract_rank_reduced_dyn_size(
    %arg0: tensor<4x16x16xf32>, %arg1: index, %arg2: index, %arg3: index) -> tensor<?x8xf32> {
  %0 = tensor.extract_slice %arg0[0, %arg1, 0] [1, %arg3, 16] [1, 1, 1]
      : tensor<4x16x16xf32> to tensor<?x16xf32>
  %1 = tensor.extract_slice %0[0, %arg2] [%arg3, 8] [1, 1] {to_be_bubbled_slice = 1 : i64}
      : tensor<?x16xf32> to tensor<?x8xf32>
  return %1 : tensor<?x8xf32>
}

// -----
// InsertSliceBubbleUpStrategy: Insert→Extract ranked-reduce (static)
// Insert does rank-expand (8x8 -> 4x8x8), extract on dim1 only (4x8x8 -> 4x4x8)
// After bubble-up: extract from source and dest, then insert
// CHECK-LABEL:   func.func @bubble_up_insert_rank_reduced(
// CHECK:           %[[VAL_0:.*]] = tensor.extract_slice %arg0[0, %arg2] [4, 8] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<8x8xf32> to tensor<4x8xf32>
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice %arg1[0, 0, %arg2] [4, 4, 8] [1, 1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<4x8x8xf32> to tensor<4x4x8xf32>
// CHECK:           %[[VAL_2:.*]] = tensor.insert_slice %[[VAL_0]] into %[[VAL_1]][0, %arg2, 0] [1, 4, 8] [1, 1, 1] : tensor<4x8xf32> into tensor<4x4x8xf32>
// CHECK:           return %[[VAL_2]] : tensor<4x4x8xf32>
// CHECK:         }
func.func @bubble_up_insert_rank_reduced(
    %arg0: tensor<8x8xf32>, %arg1: tensor<4x8x8xf32>, %arg2: index) -> tensor<4x4x8xf32> {
  %0 = tensor.insert_slice %arg0 into %arg1[0, %arg2, 0] [1, 8, 8] [1, 1, 1]
      : tensor<8x8xf32> into tensor<4x8x8xf32>
  %1 = tensor.extract_slice %0[0, 0, %arg2] [4, 4, 8] [1, 1, 1] {to_be_bubbled_slice = 1 : i64}
      : tensor<4x8x8xf32> to tensor<4x4x8xf32>
  return %1 : tensor<4x4x8xf32>
}

// -----
// InsertSliceBubbleUpStrategy: Insert→Extract same dim, non-tiling, source dimSize=1
// Insert scalar (1xf32) into tensor at offset, then extract from result.
// The insert offset must be rewritten into the tiled dest; keeping the
// original offset is OOB on the extracted slice.
// CHECK-LABEL:   func.func @bubble_up_insert_scalar_same_dim(
// CHECK-SAME:           %[[SRC:.*]]: tensor<1xf32>, %[[DST:.*]]: tensor<64xf32>, %[[OFF:.*]]: index)
// CHECK:           %[[TDST:.*]] = tensor.extract_slice %[[DST]]{{\[}}%[[OFF]]] [8] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<8xf32>
// CHECK:           %[[INS:.*]] = tensor.insert_slice %[[SRC]] into %[[TDST]][0] [1] [1] : tensor<1xf32> into tensor<8xf32>
// CHECK:           return %[[INS]] : tensor<8xf32>
// CHECK:         }
func.func @bubble_up_insert_scalar_same_dim(
    %arg0: tensor<1xf32>, %arg1: tensor<64xf32>, %arg2: index) -> tensor<8xf32> {
  %0 = tensor.insert_slice %arg0 into %arg1[%arg2] [1] [1]
      : tensor<1xf32> into tensor<64xf32>
  %1 = tensor.extract_slice %0[%arg2] [8] [1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64xf32> to tensor<8xf32>
  return %1 : tensor<8xf32>
}

// -----
// InsertSliceBubbleUpStrategy: Insert→Extract different dim (static source)
// Insert on dim0 only (8x16 into 16x16), extract on dim1 only (16x16 -> 16x8)
// After bubble-up: extract from dest and source, then insert
// CHECK-LABEL:   func.func @bubble_up_insert_extract_different_dim(
// CHECK:           %[[VAL_0:.*]] = tensor.extract_slice %arg1[0, %arg3] [16, 8] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<16x16xf32> to tensor<16x8xf32>
// CHECK:           %[[VAL_1:.*]] = tensor.extract_slice %arg0[0, %arg3] [8, 8] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<8x16xf32> to tensor<8x8xf32>
// CHECK:           %[[VAL_2:.*]] = tensor.insert_slice %[[VAL_1]] into %[[VAL_0]][%arg2, 0] [8, 8] [1, 1] : tensor<8x8xf32> into tensor<16x8xf32>
// CHECK:           return %[[VAL_2]] : tensor<16x8xf32>
// CHECK:         }
func.func @bubble_up_insert_extract_different_dim(
    %arg0: tensor<8x16xf32>, %arg1: tensor<16x16xf32>, %arg2: index, %arg3: index) -> tensor<16x8xf32> {
  %0 = tensor.insert_slice %arg0 into %arg1[%arg2, 0] [8, 16] [1, 1]
      : tensor<8x16xf32> into tensor<16x16xf32>
  %1 = tensor.extract_slice %0[0, %arg3] [16, 8] [1, 1] {to_be_bubbled_slice = 1 : i64}
      : tensor<16x16xf32> to tensor<16x8xf32>
  return %1 : tensor<16x8xf32>
}

// -----
// CHECK-LABEL: func.func @insert_then_crop_rows(
// CHECK-SAME: %[[SRC:.*]]: tensor<8x12xf32>, %[[DST:.*]]: tensor<16x12xf32>
// CHECK: %[[D:.*]] = tensor.extract_slice %[[DST]][0, 6] [16, 6] [1, 1]
// CHECK: %[[S:.*]] = tensor.extract_slice %[[SRC]][0, 6] [8, 6] [1, 1]
// CHECK: %[[INS:.*]] = tensor.insert_slice %[[S]] into %[[D]][4, 0] [8, 6] [1, 1]
// CHECK: tensor.extract_slice %[[INS]][2, 0] [3, 6] [1, 1]
func.func @insert_then_crop_rows(%src: tensor<8x12xf32>, %dst: tensor<16x12xf32>) -> tensor<3x6xf32> {
  %insert = tensor.insert_slice %src into %dst[4, 0] [8, 12] [1, 1] : tensor<8x12xf32> into tensor<16x12xf32>
  %crop = tensor.extract_slice %insert[2, 6] [3, 6] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<16x12xf32> to tensor<3x6xf32>
  return %crop : tensor<3x6xf32>
}

// -----
// CHECK-LABEL: @indirect_load_example(
// CHECK: extract_slice
// CHECK: extract_slice
// CHECK: extract_slice
// CHECK: hivm.hir.indirect_load
// CHECK: return
func.func @indirect_load_example(%arg0: memref<?xf32>, %arg1: tensor<32x64xi64>, %arg2: tensor<32x64xi8>, %arg3: tensor<32x64xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %0 = tensor.empty() : tensor<32x64xf32>
  scf.for %arg4 = %c0 to %c2 step %c1 {
    %1 = affine.apply affine_map<()[s0] -> (s0 * 16)>()[%arg4]
    %2 = hivm.hir.indirect_load ins(%arg0 : memref<?xf32>, %arg1 : tensor<32x64xi64>, %arg2 : tensor<32x64xi8>, %arg3 : tensor<32x64xf32>) outs(%0 : tensor<32x64xf32>) {hivm.vf_mode = #hivm.vf_mode<SIMT>} -> tensor<32x64xf32>
    %extracted_slice = tensor.extract_slice %2[%1, 0] [16, 64] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<32x64xf32> to tensor<16x64xf32>
    annotation.mark %extracted_slice : tensor<16x64xf32>
  } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
  return
}

// -----
// CHECK-LABEL: @stride_load_bubble_up_example(
// CHECK-DAG: %[[NUMEL:.*]] = arith.constant 16 : i64
// CHECK-DAG: %[[OFFSET:.*]] = arith.constant 52 : i64
// CHECK-DAG: %[[STRIDE:.*]] = arith.constant 3 : i64
// CHECK-DAG: %[[OTHER:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: hivm.hir.stride_load
// CHECK-SAME: outs(%{{.*}} : tensor<16xf32>)
// CHECK-SAME: offset(%[[OFFSET]] : i64)
// CHECK-SAME: other(%[[OTHER]] : f32)
// CHECK-SAME: strides([%[[STRIDE]] : i64])
// CHECK-SAME: numels([%[[NUMEL]] : i64])
// CHECK: return
func.func @stride_load_bubble_up_example(%src: memref<?xf32>) -> tensor<16xf32> {
  %offset = arith.constant 4 : i64
  %other = arith.constant 0.000000e+00 : f32
  %stride = arith.constant 3 : i64
  %numel = arith.constant 32 : i64
  %dst = tensor.empty() : tensor<32xf32>
  %0 = hivm.hir.stride_load
    ins(%src : memref<?xf32>)
    outs(%dst : tensor<32xf32>)
    offset(%offset : i64)
    other(%other : f32)
    strides([%stride : i64])
    numels([%numel : i64]) {hivm.vf_mode = #hivm.vf_mode<SIMT>} -> tensor<32xf32>
  %slice = tensor.extract_slice %0[16] [16] [1] {to_be_bubbled_slice = 0 : i64}
      : tensor<32xf32> to tensor<16xf32>
  return %slice : tensor<16xf32>
}

// -----

// CHECK-LABEL: @stride_load_2d_bubble_up_example(
// CHECK-DAG: %[[NUMEL0:.*]] = arith.constant 2 : i32
// CHECK-DAG: %[[NUMEL1:.*]] = arith.constant 16 : i32
// CHECK-DAG: %[[OFFSET:.*]] = arith.constant 87 : i32
// CHECK-DAG: %[[OTHER:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG: %[[STRIDE0:.*]] = arith.constant 30 : i32
// CHECK-DAG: %[[STRIDE1:.*]] = arith.constant 3 : i32
// CHECK: hivm.hir.stride_load
// CHECK-SAME: outs(%{{.*}} : tensor<2x16xf32>)
// CHECK-SAME: offset(%[[OFFSET]] : i32)
// CHECK-SAME: other(%[[OTHER]] : f32)
// CHECK-SAME: strides([%[[STRIDE0]], %[[STRIDE1]] : i32, i32])
// CHECK-SAME: numels([%[[NUMEL0]], %[[NUMEL1]] : i32, i32])
// CHECK: return
func.func @stride_load_2d_bubble_up_example(%src: memref<?xf32>) -> tensor<2x16xf32> {
  %offset = arith.constant 9 : i32
  %other = arith.constant 0.000000e+00 : f32
  %stride0 = arith.constant 30 : i32
  %stride1 = arith.constant 3 : i32
  %numel0 = arith.constant 8 : i32
  %numel1 = arith.constant 32 : i32
  %dst = tensor.empty() : tensor<4x32xf32>
  %0 = hivm.hir.stride_load
    ins(%src : memref<?xf32>)
    outs(%dst : tensor<4x32xf32>)
    offset(%offset : i32)
    other(%other : f32)
    strides([%stride0, %stride1 : i32, i32])
    numels([%numel0, %numel1 : i32, i32]) {hivm.vf_mode = #hivm.vf_mode<SIMT>} -> tensor<4x32xf32>
  %slice = tensor.extract_slice %0[1, 16] [2, 16] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<4x32xf32> to tensor<2x16xf32>
  return %slice : tensor<2x16xf32>
}

// -----

// CHECK-LABEL: @stride_load_3d_bubble_up_example(
// CHECK-DAG: %[[NUMEL0:.*]] = arith.constant 1 : i32
// CHECK-DAG: %[[NUMEL1:.*]] = arith.constant 2 : i32
// CHECK-DAG: %[[NUMEL2:.*]] = arith.constant 4 : i32
// CHECK-DAG: %[[OFFSET:.*]] = arith.constant 128 : i32
// CHECK-DAG: %[[OTHER:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-DAG: %[[STRIDE0:.*]] = arith.constant 100 : i32
// CHECK-DAG: %[[STRIDE1:.*]] = arith.constant 10 : i32
// CHECK-DAG: %[[STRIDE2:.*]] = arith.constant 6 : i32
// CHECK: hivm.hir.stride_load
// CHECK-SAME: outs(%{{.*}} : tensor<1x2x4xf32>)
// CHECK-SAME: offset(%[[OFFSET]] : i32)
// CHECK-SAME: other(%[[OTHER]] : f32)
// CHECK-SAME: strides([%[[STRIDE0]], %[[STRIDE1]], %[[STRIDE2]] : i32, i32, i32])
// CHECK-SAME: numels([%[[NUMEL0]], %[[NUMEL1]], %[[NUMEL2]] : i32, i32, i32])
// CHECK: return
func.func @stride_load_3d_bubble_up_example(%src: memref<?xf32>) -> tensor<1x2x4xf32> {
  %offset = arith.constant 6 : i32
  %other = arith.constant 0.000000e+00 : f32
  %stride0 = arith.constant 100 : i32
  %stride1 = arith.constant 10 : i32
  %stride2 = arith.constant 6 : i32
  %numel0 = arith.constant 2 : i32
  %numel1 = arith.constant 4 : i32
  %numel2 = arith.constant 8 : i32
  %dst = tensor.empty() : tensor<2x4x8xf32>
  %0 = hivm.hir.stride_load
    ins(%src : memref<?xf32>)
    outs(%dst : tensor<2x4x8xf32>)
    offset(%offset : i32)
    other(%other : f32)
    strides([%stride0, %stride1, %stride2 : i32, i32, i32])
    numels([%numel0, %numel1, %numel2 : i32, i32, i32]) {hivm.vf_mode = #hivm.vf_mode<SIMT>} -> tensor<2x4x8xf32>
  %slice = tensor.extract_slice %0[1, 1, 2] [1, 2, 4] [1, 1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<2x4x8xf32> to tensor<1x2x4xf32>
  return %slice : tensor<1x2x4xf32>
}

// -----

// CHECK-LABEL:   func.func @bubble_up_parallel_dim(
// CHECK:           %[[VAL_2:.*]] = arith.constant 32 : index
// CHECK:           %[[VAL_3:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_4:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_5:.*]] = arith.constant 2 : index
// CHECK:           %[[VAL_6:.*]] = arith.constant 64 : index
// CHECK:           scf.for %[[VAL_7:.*]] = %[[VAL_3]] to %[[VAL_5]] step %[[VAL_4]] {
// CHECK:             %[[VAL_8:.*]] = affine.apply
// CHECK:             %[[VAL_9:.*]] = memref.alloc() : memref<32x32xf32>
// CHECK:             %[[VAL_10:.*]] = arith.addi %[[VAL_8]], %[[VAL_2]] : index
// CHECK:             %[[VAL_11:.*]] = arith.minsi %[[VAL_10]], %[[VAL_6]] : index
// CHECK:             scf.for %[[VAL_12:.*]] = %[[VAL_8]] to %[[VAL_11]] step %[[VAL_4]] {
// CHECK:               hivm.hir.load ins(%[[VAL_13:.*]] : memref<1x32xf32, strided<[32, 1], offset: ?>>) outs(%[[VAL_20:.*]] : memref<?x32xf32, strided<[32, 1], offset: ?>>)
// CHECK:             } {ExtractedLoadOrStore, hivm.parallel_loop}
// CHECK:             %[[VAL_21:.*]] = bufferization.to_tensor %[[VAL_9]] restrict writable : memref<32x32xf32>
// CHECK:             annotation.mark %[[VAL_21]] : tensor<32x32xf32>
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
func.func @bubble_up_parallel_dim(%arg0 : memref<?xf32>, %offset : index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c64 = arith.constant 64 : index
  scf.for %arg1 = %c0 to %c2 step %c1 {
    %0 = affine.apply affine_map<()[s0] -> (s0 * 32)>()[%arg1]
    %alloc = memref.alloc() : memref<64x32xf32>
    scf.for %arg3 = %c0 to %c64 step %c1 {
      %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%offset], sizes: [1, 32], strides: [32, 1] : memref<?xf32> to memref<1x32xf32, strided<[32, 1], offset: ?>>
      %subview = memref.subview %alloc[%arg3, 0] [1, 32] [1, 1] : memref<64x32xf32> to memref<1x32xf32, strided<[32, 1], offset: ?>>
      hivm.hir.load ins(%reinterpret_cast : memref<1x32xf32, strided<[32, 1], offset: ?>>) outs(%subview : memref<1x32xf32, strided<[32, 1], offset: ?>>) left_padding_num = %c0 : index core_type = <VECTOR>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    %1 = bufferization.to_tensor %alloc restrict writable : memref<64x32xf32>
    %extracted_slice = tensor.extract_slice %1[%0, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<64x32xf32> to tensor<32x32xf32>
    annotation.mark %extracted_slice : tensor<32x32xf32>
  } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
  return
}

// -----

// The parallel loop walks rows. The bubbled slice cuts the trailing axis, so
// the row trip count stays 0..16 and the GM row is sliced to the same width
// as the destination. Applying the column offset to the row loop would make
// the second sub-block empty and leave a 1x128 source against a 1x64 dest.
// CHECK-LABEL:   func.func @bubble_up_parallel_loop_column_tile(
// CHECK-DAG:       %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:       %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:       %[[C16:.*]] = arith.constant 16 : index
// CHECK:           scf.for %[[SB:.*]] = %[[C0]] to %[[C2]] step %[[C1]] {
// CHECK:             %[[COL:.*]] = affine.apply {{.*}}[%[[SB]]]
// CHECK:             memref.alloc() : memref<16x64xf32>
// CHECK:             scf.for %[[ROW:.*]] = %[[C0]] to %[[C16]] step %[[C1]] {
// CHECK:               memref.subview %{{[^ ]*}}[0, %[[COL]]] [1, 64]
// CHECK:               hivm.hir.load ins(%{{[^ ]*}} : memref<1x64xf32, strided<[128, 1], offset: ?>>) outs(%{{[^ ]*}} : memref<1x64xf32, strided<[64, 1], offset: ?>>)
// CHECK:             } {ExtractedLoadOrStore, hivm.parallel_loop}
func.func @bubble_up_parallel_loop_column_tile(%arg0 : memref<?xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c16 = arith.constant 16 : index
  scf.for %sb = %c0 to %c2 step %c1 {
    %col = affine.apply affine_map<()[s0] -> (s0 * 64)>()[%sb]
    %alloc = memref.alloc() : memref<16x128xf32>
    scf.for %row = %c0 to %c16 step %c1 {
      %src = memref.reinterpret_cast %arg0 to offset: [%c0], sizes: [1, 128], strides: [128, 1] : memref<?xf32> to memref<1x128xf32, strided<[128, 1], offset: ?>>
      %dst = memref.subview %alloc[%row, 0] [1, 128] [1, 1] : memref<16x128xf32> to memref<1x128xf32, strided<[128, 1], offset: ?>>
      hivm.hir.load ins(%src : memref<1x128xf32, strided<[128, 1], offset: ?>>) outs(%dst : memref<1x128xf32, strided<[128, 1], offset: ?>>) eviction_policy = <EvictFirst> core_type = <VECTOR>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    %tensor = bufferization.to_tensor %alloc restrict writable : memref<16x128xf32>
    %slice = tensor.extract_slice %tensor[0, %col] [16, 64] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<16x128xf32> to tensor<16x64xf32>
    annotation.mark %slice : tensor<16x64xf32>
  } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
  return
}

// -----

// fused_moe-style: the load dest is a nested dynamic column subview of the
// row view. Dim 1 is dynamic so it looks like an extract of the tiled axis,
// but the loop IV still indexes rows. Retiling the row loop from the column
// tile empties sub-block 1 and leaves a full-width GM source.
// CHECK-LABEL:   func.func @bubble_up_parallel_loop_nested_dynamic_column_tile(
// CHECK-DAG:       %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:       %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:       %[[C16:.*]] = arith.constant 16 : index
// CHECK:           scf.for %[[SB:.*]] = %[[C0]] to %[[C2]] step %[[C1]] {
// CHECK:             memref.alloc() : memref<16x64xf32>
// CHECK:             scf.for %[[ROW:.*]] = %[[C0]] to %[[C16]] step %[[C1]] {
// CHECK:               hivm.hir.load ins(%{{[^ ]*}} : memref<1x?xf32, strided<[128, 1], offset: ?>>) outs(%{{[^ ]*}} : memref<1x?xf32, strided<[64, 1], offset: ?>>)
// CHECK:             } {ExtractedLoadOrStore, hivm.parallel_loop}
func.func @bubble_up_parallel_loop_nested_dynamic_column_tile(%arg0 : memref<?xf32>, %len : index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c16 = arith.constant 16 : index
  scf.for %sb = %c0 to %c2 step %c1 {
    %col = affine.apply affine_map<()[s0] -> (s0 * 64)>()[%sb]
    %alloc = memref.alloc() : memref<16x128xf32>
    scf.for %row = %c0 to %c16 step %c1 {
      %src = memref.reinterpret_cast %arg0 to offset: [%c0], sizes: [1, 128], strides: [128, 1] : memref<?xf32> to memref<1x128xf32, strided<[128, 1], offset: ?>>
      %dst_row = memref.subview %alloc[%row, 0] [1, 128] [1, 1] : memref<16x128xf32> to memref<1x128xf32, strided<[128, 1], offset: ?>>
      %src_dyn = memref.subview %src[0, 0] [1, %len] [1, 1] : memref<1x128xf32, strided<[128, 1], offset: ?>> to memref<1x?xf32, strided<[128, 1], offset: ?>>
      %dst_dyn = memref.subview %dst_row[0, 0] [1, %len] [1, 1] : memref<1x128xf32, strided<[128, 1], offset: ?>> to memref<1x?xf32, strided<[128, 1], offset: ?>>
      hivm.hir.load ins(%src_dyn : memref<1x?xf32, strided<[128, 1], offset: ?>>) outs(%dst_dyn : memref<1x?xf32, strided<[128, 1], offset: ?>>) eviction_policy = <EvictFirst> core_type = <VECTOR>
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    %tensor = bufferization.to_tensor %alloc restrict writable : memref<16x128xf32>
    %slice = tensor.extract_slice %tensor[0, %col] [16, 64] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<16x128xf32> to tensor<16x64xf32>
    annotation.mark %slice : tensor<16x64xf32>
  } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
  return
}

// -----

// CHECK-LABEL:   func.func @bubble_up_gather_load(
// CHECK:           %[[NEWGATHER:.*]] = hivm.hir.gather_load
// CHECK-SAME:        outs({{.*}} : tensor<32x16xf16>)
// CHECK-SAME:        -> tensor<32x16xf16>
// CHECK:           return %[[NEWGATHER]] : tensor<32x16xf16>
func.func @bubble_up_gather_load(
    %base: memref<?xf16>, %idx: tensor<64x16xi64>, %dst_init: tensor<64x16xf16>) -> tensor<32x16xf16> {
  %c1_i32 = arith.constant 1 : i32
  %0 = hivm.hir.gather_load ins(%base : memref<?xf16>, %idx : tensor<64x16xi64>, %c1_i32 : i32)
                            outs(%dst_init : tensor<64x16xf16>)
                            -> tensor<64x16xf16>
  %1 = tensor.extract_slice %0[0, 0] [32, 16] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x16xf16> to tensor<32x16xf16>
  return %1 : tensor<32x16xf16>
}

// -----

// CHECK-LABEL:   func.func @bubble_up_collapse_subblock_offset_uses_input_dim(
// CHECK:           scf.for %[[IV:.*]] =
// CHECK:             %[[OFFSET:.*]] = affine.apply {{.*}}()[%[[IV]]]
// CHECK:             %[[SLICE:.*]] = tensor.extract_slice %arg0[0, %[[OFFSET]], 0] [1, 16, 17] [1, 1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<1x32x17xi16> to tensor<1x16x17xi16>
// CHECK:             %[[COLLAPSED:.*]] = tensor.collapse_shape %[[SLICE]] {{\[\[}}0, 1], [2]] : tensor<1x16x17xi16> into tensor<16x17xi16>
// CHECK:             annotation.mark %[[COLLAPSED]] : tensor<16x17xi16>
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
func.func @bubble_up_collapse_subblock_offset_uses_input_dim(%arg0: tensor<1x32x17xi16>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  scf.for %iv = %c0 to %c2 step %c1 {
    %offset = affine.apply affine_map<()[s0] -> (s0 * 16)>()[%iv]
    %collapsed = tensor.collapse_shape %arg0 [[0, 1], [2]]
        : tensor<1x32x17xi16> into tensor<32x17xi16>
    %slice = tensor.extract_slice %collapsed[%offset, 0] [16, 17] [1, 1] {to_be_bubbled_slice = 0 : i64}
        : tensor<32x17xi16> to tensor<16x17xi16>
    annotation.mark %slice : tensor<16x17xi16>
  } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
  return
}

// -----

// Multi-result elementwise ops (e.g. vmulextui) are not supported by the
// elementwise bubble-up strategy and must be left unchanged instead of
// crashing on the multi-result replacement.
// CHECK-LABEL:   func.func @bubble_up_multi_result_not_supported(
// CHECK:           %[[INIT:.*]] = tensor.empty() : tensor<4xi32>
// CHECK:           %[[MULEXTUI:.*]]:2 = hivm.hir.vmulextui ins(%[[ARG0:.*]], %[[ARG1:.*]] : tensor<4xi32>, tensor<4xi32>) outs(%[[INIT]], %[[INIT]] : tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>, tensor<4xi32>
// CHECK:           %[[SLICE:.*]] = tensor.extract_slice %[[MULEXTUI]]#1[1] [2] [1] {to_be_bubbled_slice = 0 : i64} : tensor<4xi32> to tensor<2xi32>
// CHECK:           return %[[SLICE]] : tensor<2xi32>
// CHECK:         }
func.func @bubble_up_multi_result_not_supported(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>) -> tensor<2xi32> {
  %0 = tensor.empty() : tensor<4xi32>
  %1 = tensor.empty() : tensor<4xi32>
  %2:2 = hivm.hir.vmulextui ins(%arg0, %arg1 : tensor<4xi32>, tensor<4xi32>) outs(%0, %1 : tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>, tensor<4xi32>
  %extracted_slice = tensor.extract_slice %2#1[1] [2] [1] {to_be_bubbled_slice = 0 : i64} : tensor<4xi32> to tensor<2xi32>
  return %extracted_slice : tensor<2xi32>
}

// -----
// Sequential size-1 insert_slice along the same dim that the outer extract
// tiles. After LoopBubbleUp the dest is a half-size tile; the insert offset
// must be rewritten from the loop IV into that tile, not kept as the global
// IV (which is OOB for the second half of the iteration space).
// CHECK-LABEL:   func.func @bubble_up_sequential_insert_loop_iv_offset(
// CHECK:           %[[C32:.*]] = arith.constant 32 : index
// CHECK:           scf.for %[[IV:.*]] = {{.*}} iter_args(%[[ACC:.*]] =
// CHECK:             %[[LOCAL_OFF:.*]] = arith.maxsi
// CHECK:             %[[CLAMP_OFF:.*]] = arith.minsi %[[LOCAL_OFF]], %[[C32]]
// CHECK:             %[[LOCAL_SIZE:.*]] = arith.subi %{{.*}}, %[[CLAMP_OFF]]
// CHECK:             %[[TSRC:.*]] = tensor.extract_slice %{{.*}}[0, 0] {{\[}}%[[LOCAL_SIZE]], 4]
// CHECK:             tensor.insert_slice %[[TSRC]] into %[[ACC]]{{\[}}%[[CLAMP_OFF]], 0] {{\[}}%[[LOCAL_SIZE]], 4] [1, 1]
// CHECK:             scf.yield
func.func @bubble_up_sequential_insert_loop_iv_offset(
    %dest: tensor<64x4xi8>, %page: tensor<1x4xi8>, %tile: index)
    -> tensor<32x4xi8> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %result = scf.for %iv = %c0 to %c64 step %c1
      iter_args(%acc = %dest) -> (tensor<64x4xi8>) {
    %ins = tensor.insert_slice %page into %acc[%iv, 0] [1, 4] [1, 1]
        : tensor<1x4xi8> into tensor<64x4xi8>
    scf.yield %ins : tensor<64x4xi8>
  }
  %slice = tensor.extract_slice %result[%tile, 0] [32, 4] [1, 1]
      {to_be_bubbled_slice = 0 : i64} : tensor<64x4xi8> to tensor<32x4xi8>
  return %slice : tensor<32x4xi8>
}

// -----

// The row extent is dynamic and covers every row. Only columns are tiled.
// CHECK-LABEL: func.func @tile_columns_of_dynamic_rows
// CHECK: %[[ROWS:.*]] = memref.dim %arg0,
// CHECK: %[[VIEW:.*]] = memref.subview %arg0[0, %arg1] [%[[ROWS]], 6] [1, 1]
// CHECK: %[[TILE:.*]] = bufferization.to_tensor %[[VIEW]]
// CHECK: return %[[TILE]]
func.func @tile_columns_of_dynamic_rows(%src: memref<?x12xf32>, %col: index) -> tensor<?x6xf32> {
  %c0 = arith.constant 0 : index
  %rows = memref.dim %src, %c0 : memref<?x12xf32>
  %tensor = bufferization.to_tensor %src restrict writable : memref<?x12xf32>
  %tile = tensor.extract_slice %tensor[0, %col] [%rows, 6] [1, 1]
      {to_be_bubbled_slice = 1 : i64} : tensor<?x12xf32> to tensor<?x6xf32>
  return %tile : tensor<?x6xf32>
}

// -----

// CHECK-LABEL: func.func @out_of_range_bubble_axis
// CHECK: %[[EXT:.*]] = hivm.hir.bitcast %arg0
// CHECK: tensor.extract_slice %[[EXT]]
func.func @out_of_range_bubble_axis(%src: tensor<12xf32>) -> tensor<6xi32> {
  %wide = hivm.hir.bitcast %src : tensor<12xf32> -> tensor<12xi32>
  %tile = tensor.extract_slice %wide[0] [6] [1] {to_be_bubbled_slice = 1 : i64}
      : tensor<12xi32> to tensor<6xi32>
  return %tile : tensor<6xi32>
}

// -----

// The reinterpret_cast dominates the loop, but its column tile uses the IV.
// CHECK-LABEL: func.func @reinterpret_with_loop_local_tile
// CHECK: %[[BASE:.*]] = memref.reinterpret_cast
// CHECK: scf.for %[[COL:.*]] =
// CHECK: memref.subview %[[BASE]][0, %[[COL]]]
func.func @reinterpret_with_loop_local_tile(%storage: memref<?xf32>, %rows: index) {
  %c0 = arith.constant 0 : index
  %c6 = arith.constant 6 : index
  %c12 = arith.constant 12 : index
  %base = memref.reinterpret_cast %storage to offset: [0], sizes: [%rows, 12], strides: [12, 1]
      : memref<?xf32> to memref<?x12xf32>
  scf.for %col = %c0 to %c12 step %c6 {
    %input = bufferization.to_tensor %base restrict : memref<?x12xf32>
    %tile = tensor.extract_slice %input[0, %col] [%rows, 6] [1, 1]
        {to_be_bubbled_slice = 1 : i64} : tensor<?x12xf32> to tensor<?x6xf32>
    annotation.mark %tile : tensor<?x6xf32>
  }
  return
}

// -----

// The i1 reader and i8 writer must use the same half of the padded allocation.
// CHECK-LABEL: func.func @packed_view_rows(
// CHECK-SAME: %[[GM:[a-zA-Z0-9_]+]]:
// CHECK: scf.for %[[IV:.*]] =
// CHECK: %[[ROW:.*]] = affine.apply {{.*}}[%[[IV]]]
// CHECK: %[[RAW:.*]] = memref.alloc() {alignment = 32 : i64} : memref<2048xi8>
// CHECK: %[[BYTES:.*]] = memref.view %[[RAW]]{{.*}} to memref<64x32xi8>
// CHECK: %[[DST:.*]] = memref.subview %[[BYTES]][0, 0] [64, 16]
// CHECK: %[[SRC:.*]] = memref.subview %[[GM]][%[[ROW]], 0] [64, 16]
// CHECK: hivm.hir.load ins(%[[SRC]] {{.*}} outs(%[[DST]]
// CHECK: memref.view %[[RAW]]{{.*}} to memref<1x64x256xi1>
func.func @packed_view_rows(%gm: memref<128x16xi8>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  scf.for %iv = %c0 to %c2 step %c1 {
    %row = affine.apply affine_map<(d0) -> (d0 * 64)>(%iv)
    %raw = memref.alloc() {alignment = 32 : i64} : memref<4096xi8>
    %bytes = memref.view %raw[%c0][] : memref<4096xi8> to memref<128x32xi8>
    %payload = memref.subview %bytes[0, 0] [128, 16] [1, 1] : memref<128x32xi8> to memref<128x16xi8, strided<[32, 1]>>
    hivm.hir.load ins(%gm : memref<128x16xi8>) outs(%payload : memref<128x16xi8, strided<[32, 1]>>)
    %bits = memref.view %raw[%c0][] : memref<4096xi8> to memref<1x128x256xi1>
    %local = builtin.unrealized_conversion_cast %bits, %row : memref<1x128x256xi1>, index to memref<1x64x256xi1> {bubble_up_propagate_up, tiling_dim_info = [1 : index, -9223372036854775808 : index, 64 : index]}
    %mask = memref.subview %local[0, 0, 0] [1, 64, 128] [1, 1, 1] : memref<1x64x256xi1> to memref<1x64x128xi1, strided<[16384,256,1]>>
    %t = bufferization.to_tensor %mask restrict : memref<1x64x128xi1, strided<[16384,256,1]>>
    annotation.mark %t : tensor<1x64x128xi1>
  } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
  return
}

// -----

// An inner-axis slice stays on the 2D view inside a tiling loop.
// CHECK-LABEL: func.func @view_inner_tile
// CHECK: %[[RAW:.*]] = memref.alloc() : memref<4096xi8>
// CHECK: %[[VIEW:.*]] = memref.view %[[RAW]]
// CHECK: memref.subview %[[VIEW]][0, %{{.*}}] [128, 16]
func.func @view_inner_tile() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  scf.for %iv = %c0 to %c2 step %c1 {
    %raw = memref.alloc() : memref<4096xi8>
    %rows = memref.view %raw[%c0][] : memref<4096xi8> to memref<128x32xi8>
    %col = affine.apply affine_map<(d0) -> (d0 * 16)>(%iv)
    %tile = builtin.unrealized_conversion_cast %rows, %col : memref<128x32xi8>, index to memref<128x16xi8, strided<[32, 1], offset: ?>> {bubble_up_propagate_up, tiling_dim_info = [1 : index, -9223372036854775808 : index, 16 : index]}
    annotation.mark %tile : memref<128x16xi8, strided<[32, 1], offset: ?>>
  } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
  return
}

// -----

// CHECK-LABEL: func.func @packed_tail_column_tile(
// CHECK-SAME: %[[ROW:[a-zA-Z0-9_]+]]: index, %[[LIMIT:[a-zA-Z0-9_]+]]: index
// CHECK-SAME: %[[TAIL_COL:[a-zA-Z0-9_]+]]: index
// CHECK: %[[COL:.*]] = affine.apply
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<16x64xi8>
// CHECK: hivm.hir.vbrc {{.*}} outs(%[[BUF]] : memref<16x64xi8>)
// CHECK: %[[END:.*]] = arith.addi %[[COL]], %c64
// CHECK: %[[UB:.*]] = arith.minsi %[[END]], %[[LIMIT]]
// CHECK: scf.for %[[IV:.*]] = %[[COL]] to %[[UB]] step
// CHECK: %[[LOCAL:.*]] = arith.subi %[[IV]], %[[COL]]
// CHECK: %[[BYTE:.*]] = memref.load %[[BUF]][%[[ROW]], %[[LOCAL]]]
// CHECK: %[[MASKED:.*]] = arith.andi %[[BYTE]],
// CHECK: memref.store %[[MASKED]], %[[BUF]][%[[ROW]], %[[LOCAL]]]
// CHECK: scf.for %[[R:.*]] = %c0 to %c16 step %c1
// CHECK: %[[TAIL:.*]] = memref.load %[[BUF]][%[[R]], %[[TAIL_COL]]]
// CHECK: %[[CLEARED:.*]] = arith.andi %[[TAIL]],
// CHECK: memref.store %[[CLEARED]], %[[BUF]][%[[R]], %[[TAIL_COL]]]
func.func @packed_tail_column_tile(%row: index, %limit: index, %pad: i8, %mask: i8, %tail: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c16 = arith.constant 16 : index
  scf.for %sb = %c0 to %c2 step %c1 {
    %col = affine.apply affine_map<()[s0] -> (s0 * 64)>()[%sb]
    %buf = memref.alloc() : memref<16x128xi8>
    hivm.hir.vbrc ins(%pad : i8) outs(%buf : memref<16x128xi8>)
    scf.for %i = %c0 to %limit step %c1 {
      %byte = memref.load %buf[%row, %i] : memref<16x128xi8>
      %masked = arith.andi %byte, %mask : i8
      memref.store %masked, %buf[%row, %i] : memref<16x128xi8>
    } {packed_bool_tail_clear}
    scf.for %r = %c0 to %c16 step %c1 {
      %byte = memref.load %buf[%r, %tail] : memref<16x128xi8>
      %masked = arith.andi %byte, %mask : i8
      memref.store %masked, %buf[%r, %tail] : memref<16x128xi8>
    } {packed_bool_tail_clear}
    %tensor = bufferization.to_tensor %buf restrict writable : memref<16x128xi8>
    %slice = tensor.extract_slice %tensor[0, %col] [16, 64] [1, 1] {to_be_bubbled_slice = 1 : i64} : tensor<16x128xi8> to tensor<16x64xi8>
    annotation.mark %slice : tensor<16x64xi8>
  } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
  return
}

// -----

// CHECK-LABEL: func.func @native_packed_rows(
// CHECK-SAME: %[[GM:[a-zA-Z0-9_]+]]: memref<?xi8
// CHECK-SAME: : index, %[[LIMIT:[a-zA-Z0-9_]+]]: index, %[[COL:[a-zA-Z0-9_]+]]: index
// CHECK: scf.for %[[IV:.*]] =
// CHECK: %[[ROW:.*]] = affine.apply {{.*}}[%[[IV]]]
// CHECK: memref.reinterpret_cast %[[GM]] {{.*}} to memref<128x16xi8
// CHECK: %[[RAW:.*]] = memref.alloc() {alignment = 32 : i64} : memref<2048xi8
// CHECK: %[[BYTES:.*]] = memref.view %[[RAW]]{{.*}} to memref<64x32xi8
// CHECK: %[[DST:.*]] = memref.subview %[[BYTES]][0, 0] [64, 16]
// CHECK: hivm.hir.vbrc {{.*}} outs(%[[DST]]
// CHECK: %[[SRC:.*]] = memref.subview %{{.*}}[%[[ROW]], 0] [64, 16]
// CHECK: hivm.hir.load ins(%[[SRC]] {{.*}} outs(%[[DST]]
// CHECK: %[[END:.*]] = arith.addi %[[ROW]], %c64
// CHECK: %[[UB:.*]] = arith.minsi %[[END]], %[[LIMIT]]
// CHECK: scf.for %[[I:.*]] = %[[ROW]] to %[[UB]] step
// CHECK: %[[LOCAL:.*]] = arith.subi %[[I]], %[[ROW]]
// CHECK: %[[BYTE:.*]] = memref.load %[[BYTES]][%[[LOCAL]], %[[COL]]]
// CHECK: %[[MASKED:.*]] = arith.andi %[[BYTE]],
// CHECK: memref.store %[[MASKED]], %[[BYTES]][%[[LOCAL]], %[[COL]]]
// CHECK: } {packed_bool_tail_clear}
// CHECK: %[[BITS:.*]] = memref.view %[[RAW]]{{.*}} to memref<64x256xi1
// CHECK: %[[TILE:.*]] = memref.subview %[[BITS]][0, 0] [64, 128] [1, 1]
// CHECK: %[[TENSOR:.*]] = bufferization.to_tensor %[[TILE]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @native_packed_rows(%gm: memref<?xi8, #hivm.address_space<gm>>, %base: index, %limit: index, %col: index, %mask: i8) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %iv = %c0 to %c2 step %c1 {
      %row = affine.apply affine_map<(d0) -> (d0 * 64)>(%iv)
      %zero = arith.constant 0 : index
      %gm2d = memref.reinterpret_cast %gm to offset: [%base], sizes: [128, 16], strides: [16, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x16xi8, strided<[16, 1]>, #hivm.address_space<gm>>
      %storage = memref.alloc() {alignment = 32 : i64} : memref<4096xi8, #hivm.address_space<ub>>
      %bytes = memref.view %storage[%zero][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x32xi8, #hivm.address_space<ub>>
      %payload = memref.subview %bytes[0, 0] [128, 16] [1, 1] : memref<128x32xi8, #hivm.address_space<ub>> to memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
      %pad = arith.constant 0 : i8
      hivm.hir.vbrc ins(%pad : i8) outs(%payload : memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>)
      hivm.hir.load ins(%gm2d : memref<128x16xi8, strided<[16, 1]>, #hivm.address_space<gm>>) outs(%payload : memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>)
      scf.for %i = %c0 to %limit step %c1 {
        %byte = memref.load %bytes[%i, %col] : memref<128x32xi8, #hivm.address_space<ub>>
        %masked = arith.andi %byte, %mask : i8
        memref.store %masked, %bytes[%i, %col] : memref<128x32xi8, #hivm.address_space<ub>>
      } {packed_bool_tail_clear}
      %bits = memref.view %storage[%zero][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x256xi1, #hivm.address_space<ub>>
      %logical = memref.subview %bits[0, 0] [128, 128] [1, 1] : memref<128x256xi1, #hivm.address_space<ub>> to memref<128x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
      %tensor = bufferization.to_tensor %logical restrict writable : memref<128x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
      %slice = tensor.extract_slice %tensor[%row, 0] [64, 128] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<128x128xi1> to tensor<64x128xi1>
      annotation.mark %slice : tensor<64x128xi1>
    } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
    return
  }
}

// -----

// CHECK-LABEL: func.func @native_packed_rows_256(
// CHECK-SAME: %[[GM:[a-zA-Z0-9_]+]]: memref<?xi8
// CHECK: scf.for %[[IV:.*]] =
// CHECK: %[[ROW:.*]] = affine.apply {{.*}}[%[[IV]]]
// CHECK: memref.reinterpret_cast %[[GM]] {{.*}} to memref<128x32xi8
// CHECK: %[[RAW:.*]] = memref.alloc() {alignment = 32 : i64} : memref<2048xi8
// CHECK: %[[BYTES:.*]] = memref.view %[[RAW]]{{.*}} to memref<64x32xi8
// CHECK: %[[SRC:.*]] = memref.subview %{{.*}}[%[[ROW]], 0] [64, 32]
// CHECK: hivm.hir.load ins(%[[SRC]] {{.*}} outs(%[[BYTES]]
// CHECK: %[[BITS:.*]] = memref.view %[[RAW]]{{.*}} to memref<64x256xi1
// CHECK: %[[TENSOR:.*]] = bufferization.to_tensor {{.*}} : memref<64x256xi1
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @native_packed_rows_256(%gm: memref<?xi8, #hivm.address_space<gm>>, %base: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %iv = %c0 to %c2 step %c1 {
      %row = affine.apply affine_map<(d0) -> (d0 * 64)>(%iv)
      %zero = arith.constant 0 : index
      %gm2d = memref.reinterpret_cast %gm to offset: [%base], sizes: [128, 32], strides: [32, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x32xi8, strided<[32, 1]>, #hivm.address_space<gm>>
      %storage = memref.alloc() {alignment = 32 : i64} : memref<4096xi8, #hivm.address_space<ub>>
      %bytes = memref.view %storage[%zero][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x32xi8, #hivm.address_space<ub>>
      %payload = memref.subview %bytes[0, 0] [128, 32] [1, 1] : memref<128x32xi8, #hivm.address_space<ub>> to memref<128x32xi8, strided<[32, 1]>, #hivm.address_space<ub>>
      hivm.hir.load ins(%gm2d : memref<128x32xi8, strided<[32, 1]>, #hivm.address_space<gm>>) outs(%payload : memref<128x32xi8, strided<[32, 1]>, #hivm.address_space<ub>>)
      %bits = memref.view %storage[%zero][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x256xi1, #hivm.address_space<ub>>
      %logical = memref.subview %bits[0, 0] [128, 256] [1, 1] : memref<128x256xi1, #hivm.address_space<ub>> to memref<128x256xi1, strided<[256, 1]>, #hivm.address_space<ub>>
      %tensor = bufferization.to_tensor %logical restrict writable : memref<128x256xi1, strided<[256, 1]>, #hivm.address_space<ub>>
      %slice = tensor.extract_slice %tensor[%row, 0] [64, 256] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<128x256xi1> to tensor<64x256xi1>
      annotation.mark %slice : tensor<64x256xi1>
    } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
    return
  }
}

// -----

// A dynamic valid-column count keeps the GM row tile and the UB views on the
// same half while carrying the dynamic column extent through unchanged.
// CHECK-LABEL: func.func @native_packed_rows_before_columns(
// CHECK-SAME: %[[GM:[a-zA-Z0-9_]+]]: memref<?xi8
// CHECK-SAME: %[[BASE:[a-zA-Z0-9_]+]]: index
// CHECK-SAME: %[[VALID:[a-zA-Z0-9_]+]]: index
// CHECK: scf.for %[[IV:.*]] =
// CHECK: %[[ROW:.*]] = affine.apply {{.*}}[%[[IV]]]
// CHECK: %[[G2D:.*]] = memref.reinterpret_cast %[[GM]] to offset: [%[[BASE]]], sizes: [128, 16]
// CHECK-DAG: %[[SRC:.*]] = memref.subview %[[G2D]][%[[ROW]], 0] [64, 16]
// CHECK-DAG: %[[RAW:.*]] = memref.alloc() {alignment = 32 : i64} : memref<2048xi8
// CHECK-DAG: %[[BYTES:.*]] = memref.view %[[RAW]]{{.*}} to memref<64x32xi8
// CHECK-DAG: %[[DST:.*]] = memref.subview %[[BYTES]][0, 0] [64, 16]
// CHECK-DAG: %[[S2:.*]] = memref.subview %[[SRC]][0, 0] [64, %[[VALID]]]
// CHECK-DAG: %[[D2:.*]] = memref.subview %[[DST]][0, 0] [64, %[[VALID]]]
// CHECK: hivm.hir.load ins(%[[S2]] {{.*}} outs(%[[D2]]
// CHECK: %[[BITS:.*]] = memref.view %[[RAW]]{{.*}} to memref<64x256xi1
// CHECK: %[[TENSOR:.*]] = bufferization.to_tensor %[[BITS]]
// CHECK: tensor.extract_slice %[[TENSOR]][0, 0] [64, 128]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @native_packed_rows_before_columns(%gm: memref<?xi8, #hivm.address_space<gm>>, %base: index, %valid: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %iv = %c0 to %c2 step %c1 {
      %row = affine.apply affine_map<(d0) -> (d0 * 64)>(%iv)
      %zero = arith.constant 0 : index
      %false_byte = arith.constant 0 : i8
      %gm2d = memref.reinterpret_cast %gm to offset: [%base], sizes: [128, 16], strides: [16, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
      %storage = memref.alloc() {alignment = 32 : i64} : memref<4096xi8, #hivm.address_space<ub>>
      %bytes = memref.view %storage[%zero][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x32xi8, #hivm.address_space<ub>>
      %payload = memref.subview %bytes[0, 0] [128, 16] [1, 1] : memref<128x32xi8, #hivm.address_space<ub>> to memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
      %source = memref.subview %gm2d[0, 0] [128, %valid] [1, 1] : memref<128x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>> to memref<128x?xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
      %dest = memref.subview %payload[0, 0] [128, %valid] [1, 1] : memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>> to memref<128x?xi8, strided<[32, 1]>, #hivm.address_space<ub>>
      hivm.hir.load ins(%source : memref<128x?xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>) outs(%dest : memref<128x?xi8, strided<[32, 1]>, #hivm.address_space<ub>>)
      %bits = memref.view %storage[%zero][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x256xi1, #hivm.address_space<ub>>
      %tensor = bufferization.to_tensor %bits restrict writable : memref<128x256xi1, #hivm.address_space<ub>>
      %rows = tensor.extract_slice %tensor[%row, 0] [64, 256] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<128x256xi1> to tensor<64x256xi1>
      %logical = tensor.extract_slice %rows[0, 0] [64, 128] [1, 1] : tensor<64x256xi1> to tensor<64x128xi1>
      annotation.mark %logical : tensor<64x128xi1>
    } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
    return
  }
}

// -----

// The tile stops at the reinterpret_cast. Both users inherit the dynamic
// descriptor offset, including the rank-reducing view at local row zero.
// CHECK-LABEL: func.func @reinterpret_tile_layout(
// CHECK-SAME: %[[BASE:.*]]: memref<?xf32>, %[[ROW:.*]]: index
// CHECK: %[[MATRIX:.*]] = memref.reinterpret_cast %[[BASE]]
// CHECK: %[[TILE:.*]] = memref.subview %[[MATRIX]][%[[ROW]], 0] [32, 16]
// CHECK: annotation.mark %[[TILE]] : memref<32x16xf32, strided<[16, 1], offset: ?>>
// CHECK: %[[SPACE:.*]] = memref.memory_space_cast %[[TILE]]
// CHECK-SAME: to memref<32x16xf32, strided<[16, 1], offset: ?>, 1>
// CHECK: %[[FIRST:.*]] = memref.subview %[[SPACE]][0, 0] [1, 16] [1, 1]
// CHECK-SAME: to memref<16xf32, strided<[1], offset: ?>, 1>
// CHECK: annotation.mark %[[FIRST]]
func.func @reinterpret_tile_layout(%base: memref<?xf32>, %row: index) {
  %matrix = memref.reinterpret_cast %base to offset: [0], sizes: [64, 16], strides: [16, 1]
      : memref<?xf32> to memref<64x16xf32>
  %tile = builtin.unrealized_conversion_cast %matrix, %row : memref<64x16xf32>, index to memref<32x16xf32>
      {bubble_up_propagate_up, tiling_dim_info = [0 : index, -9223372036854775808 : index, 32 : index]}
  annotation.mark %tile : memref<32x16xf32>
  %space = memref.memory_space_cast %tile : memref<32x16xf32> to memref<32x16xf32, 1>
  %first = memref.subview %space[0, 0] [1, 16] [1, 1]
      : memref<32x16xf32, 1> to memref<16xf32, strided<[1]>, 1>
  annotation.mark %first : memref<16xf32, strided<[1]>, 1>
  return
}

// -----

// Layout repair reaches both copy operands. The source has a static row
// pitch of 16, and the destination inherits its runtime descriptor offset.
// CHECK-LABEL: func.func @copy_tile_layout(
// CHECK: %[[SRC:.*]] = memref.subview %{{.*}}[1, 0] [1, 8] [1, 1]
// CHECK-SAME: to memref<8xf32, strided<[1], offset: 528>, #hivm.address_space<ub>>
// CHECK: %[[UB:.*]] = memref.memory_space_cast
// CHECK-SAME: to memref<32x8xf32, strided<[8, 1], offset: ?>, #hivm.address_space<ub>>
// CHECK: %[[DST:.*]] = memref.subview %[[UB]][1, 0] [1, 8] [1, 1]
// CHECK-SAME: to memref<8xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy ins(%[[SRC]] : memref<8xf32, strided<[1], offset: 528>, #hivm.address_space<ub>>) outs(%[[DST]] : memref<8xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
func.func @copy_tile_layout(%src: memref<64x16xf32, #hivm.address_space<ub>>, %dst: memref<64x8xf32>, %row: index) {
  %payload = memref.subview %src[0, 0] [64, 8] [1, 1] : memref<64x16xf32, #hivm.address_space<ub>> to memref<64x8xf32, strided<[16, 1]>, #hivm.address_space<ub>>
  %s = builtin.unrealized_conversion_cast %payload : memref<64x8xf32, strided<[16, 1]>, #hivm.address_space<ub>> to memref<32x8xf32, strided<[16, 1]>, #hivm.address_space<ub>> {bubble_up_propagate_up, tiling_dim_info = [0 : index, 32 : index, 32 : index]}
  %source = memref.subview %s[1, 0] [1, 8] [1, 1] : memref<32x8xf32, strided<[16, 1]>, #hivm.address_space<ub>> to memref<8xf32, strided<[1], offset: 16>, #hivm.address_space<ub>>
  %ub = memref.memory_space_cast %dst : memref<64x8xf32> to memref<64x8xf32, #hivm.address_space<ub>>
  %d = builtin.unrealized_conversion_cast %ub, %row : memref<64x8xf32, #hivm.address_space<ub>>, index to memref<32x8xf32, #hivm.address_space<ub>> {bubble_up_propagate_up, tiling_dim_info = [0 : index, -9223372036854775808 : index, 32 : index]}
  %dest = memref.subview %d[1, 0] [1, 8] [1, 1] : memref<32x8xf32, #hivm.address_space<ub>> to memref<8xf32, strided<[1], offset: 8>, #hivm.address_space<ub>>
  hivm.hir.copy ins(%source : memref<8xf32, strided<[1], offset: 16>, #hivm.address_space<ub>>) outs(%dest : memref<8xf32, strided<[1], offset: 8>, #hivm.address_space<ub>>)
  return
}
