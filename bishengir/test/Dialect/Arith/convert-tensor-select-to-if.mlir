// RUN: bishengir-opt %s -convert-tensor-select-to-if | FileCheck %s
// RUN: bishengir-opt %s -convert-tensor-select-to-if -tensor-copy-insertion="bufferize-function-boundaries" -tensor-copy-insertion="bufferize-function-boundaries" -symbol-dce -bufferize-module-op | FileCheck %s --check-prefix=BUFFERIZED

// CHECK-LABEL: func.func @tensor_select
// CHECK-SAME: %[[COND:.*]]: i1, %[[A:.*]]: tensor<?xf32>, %[[B:.*]]: tensor<?xf32>
// CHECK: %[[RESULT:.*]] = scf.if %[[COND]] -> (tensor<?xf32>) {
// CHECK-NEXT: scf.yield %[[A]] : tensor<?xf32>
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield %[[B]] : tensor<?xf32>
// CHECK-NEXT: }
// CHECK-NEXT: return %[[RESULT]]
// BUFFERIZED-LABEL: func.func @tensor_select
// BUFFERIZED: scf.if {{.*}} -> (memref<
func.func @tensor_select(%cond: i1, %a: tensor<?xf32>, %b: tensor<?xf32>) -> tensor<?xf32> {
  %result = arith.select %cond, %a, %b : tensor<?xf32>
  return %result : tensor<?xf32>
}

// CHECK-LABEL: func.func @scalar_select
// CHECK: arith.select
// BUFFERIZED-LABEL: func.func @scalar_select
// BUFFERIZED: arith.select
func.func @scalar_select(%cond: i1, %a: f32, %b: f32) -> f32 {
  %result = arith.select %cond, %a, %b : f32
  return %result : f32
}

// A tensor condition selects individual elements and cannot become scf.if.
// CHECK-LABEL: func.func private @elementwise_select
// CHECK: arith.select
func.func private @elementwise_select(%cond: tensor<4xi1>, %a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %result = arith.select %cond, %a, %b : tensor<4xi1>, tensor<4xf32>
  return %result : tensor<4xf32>
}

// Functions using SSBuffer (dynamic CV pipelining) keep arith.select unchanged.
// CHECK-LABEL: func.func @skip_ssbuf_pointer_cast
// CHECK-NOT: scf.if
// CHECK: arith.select
// BUFFERIZED-LABEL: func.func @skip_ssbuf_pointer_cast
// BUFFERIZED-NOT: scf.if
// BUFFERIZED: arith.select
func.func @skip_ssbuf_pointer_cast(%cond: i1, %a: tensor<8x64xf32>, %b: tensor<8x64xf32>) -> tensor<8x64xf32> {
  %c24 = arith.constant 24 : i64
  %ssbuf = hivm.hir.pointer_cast(%c24) : memref<i32, #hivm.address_space<ssbuf>>
  %c0 = arith.constant 0 : i32
  memref.store %c0, %ssbuf[] : memref<i32, #hivm.address_space<ssbuf>>
  %result = arith.select %cond, %a, %b : tensor<8x64xf32>
  return %result : tensor<8x64xf32>
}

// CHECK-LABEL: func.func @skip_ssbuffer_if
// CHECK: scf.if
// CHECK-NEXT: } {ssbuffer.if = 1 : i32}
// CHECK-NEXT: arith.select
// BUFFERIZED-LABEL: func.func @skip_ssbuffer_if
// BUFFERIZED: arith.select
func.func @skip_ssbuffer_if(%cond: i1, %a: tensor<8x64xf32>, %b: tensor<8x64xf32>) -> tensor<8x64xf32> {
  scf.if %cond {
  } {ssbuffer.if = 1 : i32}
  %result = arith.select %cond, %a, %b : tensor<8x64xf32>
  return %result : tensor<8x64xf32>
}
