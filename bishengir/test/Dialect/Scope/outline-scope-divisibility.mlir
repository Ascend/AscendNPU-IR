// RUN: bishengir-opt %s -outline-scope | FileCheck %s

// Captures are ordered by use. The loop induction variable does not inherit
// the divisibility of the enclosing function's argument zero.
// CHECK-LABEL: func.func @capture_divisibility_scope_0(
// CHECK-SAME: %[[N:arg[0-9]+]]: i32 {tt.divisibility = 16 : i32},
// CHECK-SAME: %[[DST:arg[0-9]+]]: memref<?xi32> {tt.divisibility = 32 : i32},
// CHECK-SAME: %[[IV:arg[0-9]+]]: index)
// CHECK: memref.store %[[N]], %[[DST]][%[[IV]]]
// CHECK-LABEL: func.func @capture_divisibility(
// CHECK: call @capture_divisibility_scope_0(%arg2, %arg1, %arg3)
func.func @capture_divisibility(
    %limit: index {tt.divisibility = 64 : i32},
    %dst: memref<?xi32> {tt.divisibility = 32 : i32},
    %n: i32 {tt.divisibility = 16 : i32}) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %iv = %c0 to %limit step %c1 {
    scope.scope : () -> () {
      memref.store %n, %dst[%iv] : memref<?xi32>
      scope.return
    }
  }
  return
}
