// RUN: bishengir-opt -hfusion-fold-unit-dims -cse -canonicalize %s | FileCheck %s

// Test case: Reduce with output shape 1xN should NOT be reduced to scalar
// This tests the fix for skipping reduce ops where output is 1xdtype


// -----

// CHECK-LABEL: @reduce_unit_dim_output_1x1_should_skip
// CHECK-NOT: tensor.collapse_shape
// CHECK: linalg.reduce ins(%arg0 : tensor<1x8777xf32>) outs(%arg1 : tensor<1xf32>)
func.func @reduce_unit_dim_output_1x1_should_skip(%arg0: tensor<1x8777xf32>, %arg1: tensor<1xf32>) -> tensor<1xf32> {
  %0 = linalg.reduce ins(%arg0 : tensor<1x8777xf32>) outs(%arg1 : tensor<1xf32>) dimensions = [1]
  (%in: f32, %init: f32) {
    %2 = arith.addf %in, %init : f32
    linalg.yield %2 : f32
  }
  return %0 : tensor<1xf32>
}


// -----

// CHECK-LABEL: @reduce_unit_dim_input_should_be_optimized
// CHECK-DAG: %[[INPUT:.*]] = tensor.extract_slice %arg0[0, 0, 0] [2, 1, 3] [1, 1, 1] : tensor<2x1x3xf32> to tensor<2x3xf32>
// CHECK-DAG: %[[SEED:.*]] = tensor.extract_slice %arg1[0, 0] [2, 1] [1, 1] : tensor<2x1xf32> to tensor<2xf32>
// CHECK: linalg.reduce ins(%[[INPUT]] : tensor<2x3xf32>) outs(%[[SEED]] : tensor<2xf32>) dimensions = [1]
func.func @reduce_unit_dim_input_should_be_optimized(%arg0: tensor<2x1x3xf32>, %arg1: tensor<2x1xf32>) -> tensor<2x1xf32> {
  %0 = linalg.reduce ins(%arg0 : tensor<2x1x3xf32>) outs(%arg1 : tensor<2x1xf32>) dimensions = [2]
  (%in: f32, %init: f32) {
    %2 = arith.addf %in, %init : f32
    linalg.yield %2 : f32
  }
  return %0 : tensor<2x1xf32>
}

// CHECK-LABEL: func.func @seeded_add(
// CHECK: %[[FLAT:.*]] = tensor.extract_slice %arg0[0, 0] [2, 1] [1, 1] : tensor<2x1xi32> to tensor<2xi32>
// CHECK: %[[SUM:.*]] = arith.addi %[[FLAT]], %arg1
// CHECK: return %[[SUM]]
func.func @seeded_add(%x: tensor<2x1xi32>, %seed: tensor<2xi32>) -> tensor<2xi32> {
  %r = linalg.reduce ins(%x : tensor<2x1xi32>) outs(%seed : tensor<2xi32>) dimensions = [1]
    (%a: i32, %b: i32) {
      %s = arith.addi %a, %b : i32
      linalg.yield %s : i32
    }
  return %r : tensor<2xi32>
}

// CHECK-LABEL: func.func @neutral_add(
// CHECK: %[[FLAT:.*]] = tensor.extract_slice %arg0[0, 0] [2, 1] [1, 1] : tensor<2x1xi32> to tensor<2xi32>
// CHECK: return %[[FLAT]]
func.func @neutral_add(%x: tensor<2x1xi32>) -> tensor<2xi32> {
  %seed = arith.constant dense<0> : tensor<2xi32>
  %r = linalg.reduce ins(%x : tensor<2x1xi32>) outs(%seed : tensor<2xi32>) dimensions = [1]
    (%a: i32, %b: i32) {
      %s = arith.addi %b, %a : i32
      linalg.yield %s : i32
    }
  return %r : tensor<2xi32>
}

// CHECK-LABEL: func.func @two_results(
// CHECK: %[[FLAT:.*]] = tensor.extract_slice %arg0[0, 0] [2, 1] [1, 1] : tensor<2x1xi32> to tensor<2xi32>
// CHECK: %[[SUM:.*]] = arith.addi %[[FLAT]], %arg1
// CHECK: %[[PROD:.*]] = arith.muli %[[FLAT]], %arg2
// CHECK: return %[[SUM]], %[[PROD]]
func.func @two_results(%x: tensor<2x1xi32>, %a: tensor<2xi32>, %b: tensor<2xi32>) -> (tensor<2xi32>, tensor<2xi32>) {
  %r:2 = linalg.reduce ins(%x, %x : tensor<2x1xi32>, tensor<2x1xi32>) outs(%a, %b : tensor<2xi32>, tensor<2xi32>) dimensions = [1]
    (%v: i32, %w: i32, %lhs: i32, %rhs: i32) {
      %s = arith.addi %v, %lhs : i32
      %p = arith.muli %w, %rhs : i32
      linalg.yield %s, %p : i32, i32
    }
  return %r#0, %r#1 : tensor<2xi32>, tensor<2xi32>
}

// CHECK-LABEL: func.func @max_with_neg_inf(
// CHECK: %[[INF:.*]] = arith.constant dense<0xFF800000>
// CHECK: %[[FLAT:.*]] = tensor.extract_slice %arg0[0, 0] [2, 1] [1, 1] : tensor<2x1xf32> to tensor<2xf32>
// CHECK: %[[MASK:.*]] = hfusion.isnan %[[FLAT]]
// CHECK: %[[VAL:.*]] = hfusion.select ins(%[[MASK]], %[[INF]], %[[FLAT]]
// CHECK: return %[[VAL]]
func.func @max_with_neg_inf(%x: tensor<2x1xf32>) -> tensor<2xf32> {
  %seed = arith.constant dense<0xFF800000> : tensor<2xf32>
  %r = linalg.reduce ins(%x : tensor<2x1xf32>) outs(%seed : tensor<2xf32>) dimensions = [1]
    (%a: f32, %b: f32) {
      %s = arith.maxnumf %a, %b : f32
      linalg.yield %s : f32
    }
  return %r : tensor<2xf32>
}

// A supplied index can survive even when the reduction axis has extent one.
// CHECK-LABEL: func.func @indexed_unit_max(
// CHECK: %[[PAIR:.*]]:2 = linalg.reduce ins(%arg0, %arg1 {{.*}} outs(%arg2, %arg3 {{.*}} dimensions = [1]
// CHECK: arith.select
// CHECK: return %[[PAIR]]#0, %[[PAIR]]#1
func.func @indexed_unit_max(%values: tensor<2x1xf32>, %indices: tensor<2x1xi32>, %seed: tensor<2xf32>, %seed_indices: tensor<2xi32>) -> (tensor<2xf32>, tensor<2xi32>) {
  %r:2 = linalg.reduce ins(%values, %indices : tensor<2x1xf32>, tensor<2x1xi32>) outs(%seed, %seed_indices : tensor<2xf32>, tensor<2xi32>) dimensions = [1] {reduce_mode = "max_with_index"}
    (%v: f32, %i: i32, %acc: f32, %idx: i32) {
      %take = arith.cmpf ogt, %v, %acc : f32
      %value = arith.select %take, %v, %acc : f32
      %index = arith.select %take, %i, %idx : i32
      linalg.yield %value, %index : f32, i32
    }
  return %r#0, %r#1 : tensor<2xf32>, tensor<2xi32>
}
