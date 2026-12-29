// RUN: bishengir-opt -hivm-enable-stride-align -split-input-file %s | FileCheck %s
// RUN: bishengir-opt -hivm-enable-stride-align -hivm-mark-multi-buffer="enable-auto=false enable-preload=true" -verify-each -split-input-file %s | FileCheck %s --check-prefix=SLOTS

// Test that EnableStrideAlign propagates aligned memref type through scope.scope
// when the annotated alloc is returned via scope.return. The scope result type
// is updated to the aligned strided type and downstream users receive it correctly.

// CHECK-LABEL: func @test_stride_align_through_scope_scope
func.func @test_stride_align_through_scope_scope(%arg0: memref<2x15xf16, #hivm.address_space<gm>>) {
  // CHECK: scope.scope : () -> memref<2x15xf16, strided<[240, 16]>, #hivm.address_space<ub>>
  %result = scope.scope : () -> memref<2x15xf16, #hivm.address_space<ub>> {
    // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x15x16xf16, #hivm.address_space<ub>>
    // CHECK: %[[SUBVIEW:.*]] = memref.subview %[[ALLOC]]
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<2x15xf16, #hivm.address_space<ub>>
    annotation.mark %alloc {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<2x15xf16, #hivm.address_space<ub>>
    // CHECK: scope.return %[[SUBVIEW]] : memref<2x15xf16, strided<[240, 16]>, #hivm.address_space<ub>>
    scope.return %alloc : memref<2x15xf16, #hivm.address_space<ub>>
  }
  // CHECK: hivm.hir.store ins(%{{.*}} : memref<2x15xf16, strided<[240, 16]>, #hivm.address_space<ub>>)
  hivm.hir.store ins(%result : memref<2x15xf16, #hivm.address_space<ub>>) outs(%arg0 : memref<2x15xf16, #hivm.address_space<gm>>)
  return
}

// -----

// Test that EnableStrideAlign propagates through scope.scope with multiple results,
// where each result carries an independently stride-aligned memref.

// CHECK-LABEL: func @test_scope_scope_multi_result_stride_align
func.func @test_scope_scope_multi_result_stride_align(%arg0: memref<2x15xf16, #hivm.address_space<gm>>, %arg1: memref<2x15xf16, #hivm.address_space<gm>>) {
  // CHECK: %{{.*}}:2 = scope.scope : () -> (memref<2x15xf16, strided<[240, 16]>, #hivm.address_space<ub>>, memref<2x15xf16, strided<[240, 16]>, #hivm.address_space<ub>>)
  %result:2 = scope.scope : () -> (memref<2x15xf16, #hivm.address_space<ub>>, memref<2x15xf16, #hivm.address_space<ub>>) {
    // CHECK: %[[ALLOC0:.*]] = memref.alloc() : memref<2x15x16xf16, #hivm.address_space<ub>>
    // CHECK: %[[SUBVIEW0:.*]] = memref.subview %[[ALLOC0]]
    %alloc0 = memref.alloc() {alignment = 64 : i64} : memref<2x15xf16, #hivm.address_space<ub>>
    // CHECK: %[[ALLOC1:.*]] = memref.alloc() : memref<2x15x16xf16, #hivm.address_space<ub>>
    // CHECK: %[[SUBVIEW1:.*]] = memref.subview %[[ALLOC1]]
    %alloc1 = memref.alloc() {alignment = 64 : i64} : memref<2x15xf16, #hivm.address_space<ub>>
    annotation.mark %alloc0 {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<2x15xf16, #hivm.address_space<ub>>
    annotation.mark %alloc1 {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<2x15xf16, #hivm.address_space<ub>>
    // CHECK: hivm.hir.vexp ins(%[[SUBVIEW0]] : memref<2x15xf16, strided<[240, 16]>, #hivm.address_space<ub>>) outs(%[[SUBVIEW1]] : memref<2x15xf16, strided<[240, 16]>, #hivm.address_space<ub>>)
    hivm.hir.vexp ins(%alloc0 : memref<2x15xf16, #hivm.address_space<ub>>) outs(%alloc1 : memref<2x15xf16, #hivm.address_space<ub>>)
    // CHECK: scope.return %[[SUBVIEW0]], %[[SUBVIEW1]]
    scope.return %alloc0, %alloc1 : memref<2x15xf16, #hivm.address_space<ub>>, memref<2x15xf16, #hivm.address_space<ub>>
  }
  // CHECK: hivm.hir.store ins(%{{.*}}#0 : memref<2x15xf16, strided<[240, 16]>, #hivm.address_space<ub>>)
  hivm.hir.store ins(%result#0 : memref<2x15xf16, #hivm.address_space<ub>>) outs(%arg0 : memref<2x15xf16, #hivm.address_space<gm>>)
  // CHECK: hivm.hir.store ins(%{{.*}}#1 : memref<2x15xf16, strided<[240, 16]>, #hivm.address_space<ub>>)
  hivm.hir.store ins(%result#1 : memref<2x15xf16, #hivm.address_space<ub>>) outs(%arg1 : memref<2x15xf16, #hivm.address_space<gm>>)
  return
}

// -----

// The copy is the last use of the padded mask. Stage 4 must keep it alive
// until stage 2, even though the compact allocation is outside both stages.
// CHECK-LABEL: func.func @preload_mask
// CHECK: %[[RESULT:.*]] = scope.scope
// CHECK: hivm.preload_num = 4
// CHECK-NEXT: %[[TMP:.*]] = memref.alloc() : memref<2x4x32xi1,
// CHECK-NEXT: scope.scope
// CHECK-NEXT: hivm.hir.anchor
// CHECK-NEXT: hivm.hir.copy ins(%[[RESULT]] {{.*}}) outs(%[[TMP]]
// CHECK-NEXT: %[[FLAT:.*]] = memref.collapse_shape %[[TMP]]
// CHECK-NEXT: hivm.hir.store ins(%[[FLAT]]
// CHECK-NOT: hivm.hir.copy
// CHECK: hivm.preload_num = 2
// SLOTS-LABEL: func.func @preload_mask
// SLOTS: %[[PAD:.*]] = memref.alloc() : memref<2x4x256x1xi1,
// SLOTS-NEXT: annotation.mark %[[PAD]] {hivm.multi_buffer = 3 : i32, hivm.preload_local_buffer}
!mask = memref<2x4x32xi1, #hivm.address_space<ub>>
!flat = memref<2x128xi1, #hivm.address_space<ub>>
!out = memref<2x128xi1, #hivm.address_space<gm>>
module attributes {hacc.target = #hacc.target<"Ascend960DT_968B7">} {
  func.func @preload_mask(%n: index, %out: !out) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %bit = arith.constant true
    scf.for %i = %c0 to %n step %c1 {
      %result = scope.scope : () -> !mask {
        %mask = memref.alloc() : !mask
        annotation.mark %mask {hivm.stride_align_dims = array<i32: 2>, hivm.stride_align_value_in_byte = array<i32: 32>} : !mask
        memref.store %bit, %mask[%c0, %c0, %c0] : !mask
        scope.return %mask : !mask
      } {hivm.max_preload_num = 5 : i32, hivm.preload_num = 4 : i32, no_inline}
      scope.scope : () -> () {
        hivm.hir.anchor {id = 43 : i64}
        %flat = memref.collapse_shape %result [[0], [1, 2]] : !mask into !flat
        hivm.hir.store ins(%flat : !flat) outs(%out : !out)
        scope.return
      } {hivm.max_preload_num = 5 : i32, hivm.preload_num = 2 : i32, no_inline}
    }
    return
  }
}

// -----

// Two consumer stages need different iterations of the source. In the
// second stage, both views must see the same copy, even across a branch.
// CHECK-LABEL: func.func @sibling_stages
// CHECK: %[[RESULT:.*]] = scope.scope
// CHECK: hivm.preload_num = 4
// CHECK-NEXT: %[[SHARED:.*]] = memref.alloc() : memref<2x3xf32,
// CHECK-NEXT: scope.scope
// CHECK-NEXT: hivm.hir.copy ins(%[[RESULT]] {{.*}}) outs(%[[SHARED]]
// CHECK-NEXT: memref.collapse_shape %[[SHARED]]
// CHECK-NOT: hivm.hir.copy
// CHECK: hivm.preload_num = 2
// CHECK-NEXT: scope.scope
// CHECK-NEXT: hivm.hir.copy ins(%[[RESULT]] {{.*}}) outs(%[[SHARED]]
// CHECK-NEXT: scf.if
// CHECK-NEXT: memref.collapse_shape %[[SHARED]]
// CHECK-NOT: hivm.hir.copy
// CHECK: memref.collapse_shape %[[SHARED]]
// CHECK-NOT: hivm.hir.copy
// CHECK: hivm.preload_num = 1
// SLOTS-LABEL: func.func @sibling_stages
// SLOTS: %[[PAD:.*]] = memref.alloc() : memref<2x8x1xf32,
// SLOTS-NEXT: annotation.mark %[[PAD]] {hivm.multi_buffer = 4 : i32, hivm.preload_local_buffer}
!buf = memref<2x3xf32, #hivm.address_space<ub>>
!flat = memref<6xf32, #hivm.address_space<ub>>
!out = memref<6xf32, #hivm.address_space<gm>>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @sibling_stages(%n: index, %c: i1, %in: memref<2x3xf32, #hivm.address_space<gm>>, %a: !out, %b: !out, %d: !out) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    scf.for %i = %c0 to %n step %c1 {
      %result = scope.scope : () -> !buf {
        %p = memref.alloc() : !buf
        annotation.mark %p {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : !buf
        hivm.hir.load ins(%in : memref<2x3xf32, #hivm.address_space<gm>>) outs(%p : !buf)
        scope.return %p : !buf
      } {hivm.max_preload_num = 5 : i32, hivm.preload_num = 4 : i32, no_inline}
      scope.scope : () -> () {
        %first = memref.collapse_shape %result [[0, 1]] : !buf into !flat
        hivm.hir.store ins(%first : !flat) outs(%a : !out)
        scope.return
      } {hivm.max_preload_num = 5 : i32, hivm.preload_num = 2 : i32, no_inline}
      scope.scope : () -> () {
        scf.if %c {
          %then = memref.collapse_shape %result [[0, 1]] : !buf into !flat
          hivm.hir.store ins(%then : !flat) outs(%b : !out)
        }
        %last = memref.collapse_shape %result [[0, 1]] : !buf into !flat
        hivm.hir.store ins(%last : !flat) outs(%d : !out)
        scope.return
      } {hivm.max_preload_num = 5 : i32, hivm.preload_num = 1 : i32, no_inline}
    }
    return
  }
}

// -----

// A view returned by an ordinary scope still aliases the shared buffer.
// A subsequent write must reach the aligned source before it is read.
// CHECK-LABEL: func.func @scope_yield_write
// CHECK: %[[SRC:.*]] = memref.subview
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<2x3xf32,
// CHECK-NEXT: %[[ALIAS:.*]] = scope.scope
// CHECK-NEXT: hivm.hir.copy ins(%[[SRC]] {{.*}}) outs(%[[TMP]]
// CHECK-NEXT: memref.collapse_shape %[[TMP]]
// CHECK: memref.store {{.*}}, %[[ALIAS]][
// CHECK-NEXT: hivm.hir.copy ins(%[[TMP]] {{.*}}) outs(%[[SRC]]
// CHECK-NEXT: hivm.hir.store ins(%[[SRC]]
!buf = memref<2x3xf32, #hivm.address_space<ub>>
!flat = memref<6xf32, #hivm.address_space<ub>>
!gm = memref<2x3xf32, #hivm.address_space<gm>>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @scope_yield_write(%in: !gm, %out: !gm, %v: f32) {
    %c0 = arith.constant 0 : index
    %p = memref.alloc() : !buf
    annotation.mark %p {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : !buf
    hivm.hir.load ins(%in : !gm) outs(%p : !buf)
    %v0 = scope.scope : () -> !flat {
      %view = memref.collapse_shape %p [[0, 1]] : !buf into !flat
      scope.return %view : !flat
    } {no_inline}
    memref.store %v, %v0[%c0] : !flat
    hivm.hir.store ins(%p : !buf) outs(%out : !gm)
    return
  }
}
