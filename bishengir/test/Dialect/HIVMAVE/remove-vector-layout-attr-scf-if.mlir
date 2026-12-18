// RUN: bishengir-opt %s -remove-vector-layout-attr | FileCheck %s

#layout = #ave.vector_layout<{mem = #ave.vec_mem_type<b16>}>
!annotated = vector<128xbf16, #layout>

// CHECK-LABEL: func.func @plain_history
// CHECK: %[[PLAIN:.*]] = scf.if %{{.*}} -> (vector<128xbf16>)
// CHECK: arith.constant dense<0.000000e+00> : vector<128xbf16>
// CHECK: scf.yield %{{.*}} : vector<128xbf16>
// CHECK: } else {
// CHECK: scf.yield %{{.*}} : vector<128xbf16>
// CHECK: return %[[PLAIN]] : vector<128xbf16>
func.func @plain_history(%use_zero: i1, %history: vector<128xbf16>) -> vector<128xbf16> {
  %value = scf.if %use_zero -> (vector<128xbf16>) {
    %zero = arith.constant dense<0.0> : vector<128xbf16>
    scf.yield %zero : vector<128xbf16>
  } else {
    scf.yield %history : vector<128xbf16>
  }
  return %value : vector<128xbf16>
}

// CHECK-LABEL: func.func @annotated_history
// CHECK-SAME: %[[ZERO:[a-zA-Z0-9_]+]]: vector<128xbf16>, %[[HISTORY:[a-zA-Z0-9_]+]]: vector<128xbf16>)
// CHECK-NOT: layout_cast
// CHECK: %[[VALUE:.*]] = scf.if %{{.*}} -> (vector<128xbf16>)
// CHECK-NEXT: scf.yield %[[ZERO]] : vector<128xbf16>
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield %[[HISTORY]] : vector<128xbf16>
// CHECK-NEXT: }
// CHECK-NEXT: return %[[VALUE]] : vector<128xbf16>
func.func @annotated_history(%use_zero: i1, %zero: vector<128xbf16>, %history: vector<128xbf16>) -> vector<128xbf16> {
  %value = scf.if %use_zero -> (!annotated) {
    %with_layout = ave.hir.vector.layout_cast %zero : vector<128xbf16> -> !annotated
    scf.yield %with_layout : !annotated
  } else {
    %with_layout = ave.hir.vector.layout_cast %history : vector<128xbf16> -> !annotated
    scf.yield %with_layout : !annotated
  }
  %result = ave.hir.vector.layout_cast %value : !annotated -> vector<128xbf16>
  return %result : vector<128xbf16>
}
