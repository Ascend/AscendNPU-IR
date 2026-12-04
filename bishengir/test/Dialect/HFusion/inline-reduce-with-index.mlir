// RUN: bishengir-opt %s --inline | FileCheck %s --implicit-check-not=@fused

func.func private @vf(%input: tensor<16x16xf32>) -> tensor<16x16xf32>
    attributes {hivm.vector_function, no_inline} {
  %0 = arith.negf %input : tensor<16x16xf32>
  return %0 : tensor<16x16xf32>
}

func.func private @fused(%input: tensor<16x16xf32>, %values: tensor<16xf32>,
                         %indices: tensor<16xi32>) -> (tensor<16xf32>, tensor<16xi32>) {
  %0 = func.call @vf(%input) {hivm.vector_function, no_inline} : (tensor<16x16xf32>) -> tensor<16x16xf32>
  %1:2 = hfusion.reduce_with_index {tie_break_left = true, unsigned_src = false} <max>
      ins(%0 : tensor<16x16xf32>) outs(%values, %indices : tensor<16xf32>, tensor<16xi32>)
      dimensions = [1] -> tensor<16xf32>, tensor<16xi32>
  return %1#0, %1#1 : tensor<16xf32>, tensor<16xi32>
}

// CHECK-LABEL: func.func @kernel(
// CHECK: scf.for
// CHECK: %[[VF:.*]] = {{(func\.)?}}call @vf(
// CHECK: %[[RED:.*]]:2 = hfusion.reduce_with_index {{.*}} ins(%[[VF]] :
// CHECK: scf.yield %[[RED]]#0, %[[RED]]#1
func.func @kernel(%n: index, %input: tensor<16x16xf32>, %values: tensor<16xf32>,
                  %indices: tensor<16xi32>) -> (tensor<16xf32>, tensor<16xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %0:2 = scf.for %i = %c0 to %n step %c1 iter_args(%v = %values, %j = %indices)
      -> (tensor<16xf32>, tensor<16xi32>) {
    %1:2 = func.call @fused(%input, %v, %j) : (tensor<16x16xf32>, tensor<16xf32>, tensor<16xi32>) -> (tensor<16xf32>, tensor<16xi32>)
    scf.yield %1#0, %1#1 : tensor<16xf32>, tensor<16xi32>
  }
  return %0#0, %0#1 : tensor<16xf32>, tensor<16xi32>
}
