// RUN: bishengir-opt %s --hivm-v2-pipeline="target=Ascend960" | FileCheck %s

// CHECK-LABEL: func.func @prefix_min(
// CHECK-NOT: scope.scope
// CHECK: scf.for
// CHECK: arith.minui
// CHECK: memref.store
// CHECK: return
func.func @prefix_min(%row: memref<8xi16, #hivm.address_space<ub>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  scope.scope : () -> () {
    scf.for %i = %c1 to %c8 step %c1 {
      %prev = arith.subi %i, %c1 : index
      %lhs = memref.load %row[%prev] : memref<8xi16, #hivm.address_space<ub>>
      %rhs = memref.load %row[%i] : memref<8xi16, #hivm.address_space<ub>>
      %min = arith.minui %lhs, %rhs : i16
      memref.store %min, %row[%i] : memref<8xi16, #hivm.address_space<ub>>
    }
    scope.return
  } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
  return
}

// CHECK-LABEL: func.func @simt_scope(
// CHECK: scope.scope
// CHECK: memref.store
// CHECK: } {no_inline, vector_mode = "simt"}
func.func @simt_scope(%row: memref<8xi16, #hivm.address_space<ub>>, %value: i16) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0 = arith.constant 0 : index
  scope.scope : () -> () {
    memref.store %value, %row[%c0] : memref<8xi16, #hivm.address_space<ub>>
    scope.return
  } {vector_mode = "simt"}
  return
}
