// RUN: bishengir-opt %s -convert-hivm-to-tritongpu -split-input-file | FileCheck %s

// With a static signature the bare data pointer inherits divisibility.
// CHECK-LABEL: tt.func @bare_pointer_divisibility(
// CHECK-SAME: %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg1: i32 {tt.divisibility = 8 : i32})
// CHECK: tt.load %arg0 : !tt.ptr<f32>
func.func @bare_pointer_divisibility(
    %src: memref<8xf32> {tt.divisibility = 16 : i32},
    %n: i32 {tt.divisibility = 8 : i32})
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0 = arith.constant 0 : index
  %value = memref.load %src[%c0] : memref<8xf32>
  return
}

// -----

// A rank-zero descriptor still has an allocated pointer, aligned pointer and
// offset. A following scalar must use its converted position as well.
// CHECK-LABEL: tt.func @rank_zero_divisibility(
// CHECK-SAME: %arg0: !tt.ptr<f32>, %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %arg2: i64,
// CHECK-SAME: %arg3: i32 {tt.divisibility = 4 : i32},
// CHECK-SAME: %arg4: !tt.ptr<i32>, %arg5: !tt.ptr<i32>, %arg6: i64, %arg7: i64, %arg8: i64)
// CHECK: tt.load %arg1 : !tt.ptr<f32>
func.func @rank_zero_divisibility(
    %src: memref<f32> {tt.divisibility = 16 : i32},
    %n: i32 {tt.divisibility = 4 : i32}, %dynamic: memref<?xi32>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %value = memref.load %src[] : memref<f32>
  return
}
