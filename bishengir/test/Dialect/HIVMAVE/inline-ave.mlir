// RUN: bishengir-opt %s -inline | FileCheck %s --implicit-check-not="call @"

func.func private @make_lanes(%base: i32) -> vector<64xi32> {
  %lanes = ave.hir.vci %base, <INCREASE> : i32, vector<64xi32>
  return %lanes : vector<64xi32>
}

func.func private @scoped(%base: i32) -> vector<64xi32> {
  %result = scope.scope : () -> vector<64xi32> {
    %lanes = func.call @make_lanes(%base) : (i32) -> vector<64xi32>
    scope.return %lanes : vector<64xi32>
  } {no_inline, outline, vector_mode = "vec"}
  return %result : vector<64xi32>
}

// CHECK-LABEL: func.func @caller(
// CHECK: %[[RESULT:.*]] = scope.scope : () -> vector<64xi32> {
// CHECK: %[[LANES:.*]] = ave.hir.vci %arg0, <INCREASE>
// CHECK: scope.return %[[LANES]] : vector<64xi32>
// CHECK: } {no_inline, outline, vector_mode = "vec"}
// CHECK: return %[[RESULT]] : vector<64xi32>
func.func @caller(%base: i32) -> vector<64xi32> {
  %result = func.call @scoped(%base) : (i32) -> vector<64xi32>
  return %result : vector<64xi32>
}
