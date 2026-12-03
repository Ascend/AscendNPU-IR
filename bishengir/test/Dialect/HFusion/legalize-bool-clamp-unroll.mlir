// RUN: bishengir-opt -hfusion-legalize-bool="enable-clamp=true" %s -split-input-file -o %t
// RUN: FileCheck %s < %t
// RUN: bishengir-opt %t -split-input-file -hfusion-generic-unroller | FileCheck %s --check-prefix=UNROLL

// CHECK-LABEL: func.func @dynamic_i1_add(
// CHECK-DAG: %[[FALSE:.*]] = arith.constant false
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK: %[[DIM:.*]] = tensor.dim %arg0, %[[C0]]
// CHECK: %[[EMPTY:.*]] = tensor.empty(%[[DIM]]) : tensor<?xi1>
// CHECK: %[[ZERO:.*]] = linalg.fill ins(%[[FALSE]] : i1) outs(%[[EMPTY]] : tensor<?xi1>)
// CHECK: %[[XOR:.*]] = arith.xori %arg0, %arg1 : tensor<?xi1>
// CHECK: return %[[ZERO]], %[[XOR]]
func.func @dynamic_i1_add(%x: tensor<?xi1>, %y: tensor<?xi1>) -> (tensor<?xi1>, tensor<?xi1>) {
  %self = arith.addi %x, %x : tensor<?xi1>
  %other = arith.addi %x, %y : tensor<?xi1>
  return %self, %other : tensor<?xi1>, tensor<?xi1>
}

// -----

// UNROLL-LABEL: func.func @bool_reduce_min_max(
// UNROLL: %[[MIN:.*]] = linalg.reduce { arith.andi } {{.*}} dimensions = [1]
// UNROLL: %[[MAX:.*]] = linalg.reduce { arith.ori } {{.*}} dimensions = [1]
// UNROLL: return %[[MIN]], %[[MAX]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @bool_reduce_min_max(%x: tensor<16x32x64xi1>) -> (tensor<16x64xi1>, tensor<16x64xi1>) {
    %true = arith.constant true
    %false = arith.constant false
    %empty = tensor.empty() : tensor<16x64xi1>
    %ones = linalg.fill ins(%true : i1) outs(%empty : tensor<16x64xi1>) -> tensor<16x64xi1>
    %zeros = linalg.fill ins(%false : i1) outs(%empty : tensor<16x64xi1>) -> tensor<16x64xi1>
    %min = linalg.reduce { arith.minui } ins(%x : tensor<16x32x64xi1>) outs(%ones : tensor<16x64xi1>) dimensions = [1]
    %max = linalg.reduce { arith.maxui } ins(%x : tensor<16x32x64xi1>) outs(%zeros : tensor<16x64xi1>) dimensions = [1]
    return %min, %max : tensor<16x64xi1>, tensor<16x64xi1>
  }
}
