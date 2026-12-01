// Guard and overflow cases for ConstantizeBufferSize: rewrites that cannot be
// proven sound must be skipped, and sizes that cannot be represented are
// rejected.
// RUN: not bishengir-opt --hivm-constantize-buffer-size -allow-unregistered-dialect -split-input-file %s 2>/dev/null | FileCheck %s --check-prefix=CHECK
// RUN: not bishengir-opt --hivm-constantize-buffer-size -allow-unregistered-dialect -split-input-file %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ERROR

// A decreasing affine.apply (coefficient -1) has no constant upper bound even
// though its operand does: the operand may be arbitrarily negative, which makes
// `20 - d0` arbitrarily large.
// CHECK-LABEL: func.func @decreasing_apply_stays_dynamic
func.func @decreasing_apply_stays_dynamic(%x : index) {
  %a = affine.min affine_map<(d0) -> (d0, 10)>(%x)
  %s = affine.apply affine_map<(d0) -> (20 - d0)>(%a)
  // CHECK: memref.alloc(%{{.*}}) : memref<?xi8>
  // CHECK-NOT: memref.view
  %buf = memref.alloc(%s) : memref<?xi8>
  "some_use"(%buf) : (memref<?xi8>) -> ()
}

// -----

// Non-decreasing maps are still constantized.
// CHECK-LABEL: func.func @increasing_apply_constantized
func.func @increasing_apply_constantized(%x : index) {
  %a = affine.min affine_map<(d0) -> (d0, 10)>(%x)
  %s = affine.apply affine_map<(d0) -> (d0 * 4)>(%a)
  // CHECK: memref.alloc() : memref<40xi8>
  // CHECK: memref.view
  %buf = memref.alloc(%s) : memref<?xi8>
  "some_use"(%buf) : (memref<?xi8>) -> ()
}

// -----

// memref.view can only produce identity-layout memrefs, so allocs with a
// non-identity layout must be kept as they are.
// CHECK-LABEL: func.func @non_identity_layout_stays_dynamic
#layout = affine_map<(d0, d1)[s0] -> (32 * d0 + s0, d1)>
func.func @non_identity_layout_stays_dynamic(%n : index, %off : index) {
  %size = affine.min affine_map<(d0) -> (d0, 32)>(%n)
  // CHECK: memref.alloc(%{{.*}})[%{{.*}}] : memref<?x16xi32, #{{.*}}>
  // CHECK-NOT: memref.view
  %alloc = memref.alloc(%size)[%off] : memref<?x16xi32, #layout>
  "some_use"(%alloc) : (memref<?x16xi32, #layout>) -> ()
}

// -----

// Identity layout is still constantized.
// CHECK-LABEL: func.func @identity_layout_constantized
func.func @identity_layout_constantized(%n : index) {
  %size = affine.min affine_map<(d0) -> (d0, 32)>(%n)
  // CHECK: memref.alloc() : memref<2048xi8>
  // CHECK: memref.view
  %alloc = memref.alloc(%size) : memref<?x16xi32>
  "some_use"(%alloc) : (memref<?x16xi32>) -> ()
}

// -----

// An upper bound that does not fit into int64_t is reported instead of being
// constantized.
// ERROR: error: cannot constantize the buffer size: the dynamic size has a constant upper bound that does not fit into int64_t
func.func @overflowing_upper_bound(%x : index) {
  %a = affine.min affine_map<(d0) -> (d0, 4611686018427387904)>(%x)
  %c4 = arith.constant 4 : index
  %m = arith.muli %a, %c4 : index
  %buf = memref.alloc(%m) : memref<?xi8>
  "some_use"(%buf) : (memref<?xi8>) -> ()
}

// -----

// The bound is representable (2^62) but the byte size is not: 2^62 elements of
// i8 need 2^65 bits, which does not fit into int64_t.
// ERROR: error: cannot constantize the buffer size: the buffer size does not fit into int64_t
func.func @overflowing_buffer_size(%x : index) {
  %a = affine.min affine_map<(d0) -> (d0, 4611686018427387904)>(%x)
  %buf = memref.alloc(%a) : memref<?xi8>
  "some_use"(%buf) : (memref<?xi8>) -> ()
}
