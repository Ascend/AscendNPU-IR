// RUN: bishengir-opt -pass-pipeline="builtin.module(func.func(hivm-aggregated-decompose-op{decompose-phase=before-hivm-align}))" -split-input-file %s | FileCheck %s --implicit-check-not=memref.extract_strided_metadata --implicit-check-not=memref.extract_aligned_pointer_as_index
// RUN: bishengir-opt -pass-pipeline="builtin.module(func.func(hivm-aggregated-decompose-op{decompose-phase=after-hivm-recognize-broadcast}))" -split-input-file %s | FileCheck %s --check-prefix=OFF
// RUN: bishengir-opt -pass-pipeline="builtin.module(func.func(hivm-aggregated-decompose-op{decompose-phase=before-hivm-align},hivm-flatten-ops,hivm-aggregated-decompose-op{decompose-phase=after-hivm-flatten-ops},hivm-guard-store-alignment))" -split-input-file %s | FileCheck %s --check-prefixes=LATE,GUARD --implicit-check-not='hivm.hir.store{{.*}}hivm.store_alignment'
// RUN: bishengir-opt -hivm-guard-store-alignment -split-input-file %s | FileCheck %s --check-prefixes=OFF,GUARD --implicit-check-not='hivm.hir.store{{.*}}hivm.store_alignment'

// Only the early phase creates the alignment copy.
// OFF-LABEL: func.func @other_phase_leaves_misaligned_source
// OFF-NOT: hivm.hir.copy
// OFF: hivm.hir.store ins(%{{.*}} : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs({{.*}})
func.func @other_phase_leaves_misaligned_source(%dst: memref<8xf16, #hivm.address_space<gm>>) {
  %buf = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
  %src = memref.subview %buf[8] [8] [1]
    : memref<16xf16, #hivm.address_space<ub>>
   to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
  hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>)
                 outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
  return
}

// -----

// An f16 sub-block whose column offset steps by 8 starts 16 bytes into a
// 32-byte block on the odd iteration, so the source has to be materialized.
// LATE-LABEL: func.func @f16_subblock_offset_needs_materialization
// The compact temporary has row stride 8 while the original uses 16.
// LATE-NOT: scf.if
// LATE: hivm.hir.copy {{.*}} {unaligned_scalar_copy}
// LATE-NEXT: hivm.hir.store
// LATE-NOT: hivm.hir.store
// LATE: return
// CHECK-LABEL: func.func @f16_subblock_offset_needs_materialization
func.func @f16_subblock_offset_needs_materialization(%dst: memref<16x16xf16, #hivm.address_space<gm>>) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
  scf.for %s = %c0 to %c16 step %c8 {
    %src = memref.subview %buf[0, %s] [16, 8] [1, 1]
      : memref<16x16xf16, #hivm.address_space<ub>>
     to memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    %sub = memref.subview %dst[0, %s] [16, 8] [1, 1]
      : memref<16x16xf16, #hivm.address_space<gm>>
     to memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
    // The copy starts on a 32-byte boundary, which is what the store needs.
    // The temporary stays next to the copy inside the loop.
    // CHECK: memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
    // CHECK: scf.for
    // CHECK: %[[TMP:.*]] = memref.alloc() : memref<16x8xf16, #hivm.address_space<ub>>
    // CHECK: hivm.hir.copy ins(%{{.*}} : memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>) outs(%[[TMP]] : memref<16x8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
    // CHECK: hivm.hir.store ins(%[[TMP]] : memref<16x8xf16, #hivm.address_space<ub>>) outs({{.*}})
    hivm.hir.store ins(%src : memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
                   outs(%sub : memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
  }
  return
}

// -----

// Same shape in f32. The offset is a loop variable stepping by 8 elements, so
// at run time it is a multiple of 32 bytes, but that is not a constant the
// rewrite can see, so the source is materialized.
// CHECK-LABEL: func.func @f32_subblock_runtime_offset_materialized
// CHECK: memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<16x8xf32, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy ins(%{{.*}} : memref<16x8xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>) outs(%[[TMP]] : memref<16x8xf32, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<16x8xf32, #hivm.address_space<ub>>) outs({{.*}})
func.func @f32_subblock_runtime_offset_materialized(%dst: memref<16x16xf32, #hivm.address_space<gm>>) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
  scf.for %s = %c0 to %c16 step %c8 {
    %src = memref.subview %buf[0, %s] [16, 8] [1, 1]
      : memref<16x16xf32, #hivm.address_space<ub>>
     to memref<16x8xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    %sub = memref.subview %dst[0, %s] [16, 8] [1, 1]
      : memref<16x16xf32, #hivm.address_space<gm>>
     to memref<16x8xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.store ins(%src : memref<16x8xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
                   outs(%sub : memref<16x8xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
  }
  return
}

// -----

// A whole allocation starts at offset 0 and needs no materialization.
// CHECK-LABEL: func.func @whole_buffer_is_aligned
// CHECK-NOT: hivm.hir.copy
func.func @whole_buffer_is_aligned(%dst: memref<16x16xf16, #hivm.address_space<gm>>) {
  %buf = memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
  hivm.hir.store ins(%buf : memref<16x16xf16, #hivm.address_space<ub>>)
                 outs(%dst : memref<16x16xf16, #hivm.address_space<gm>>)
  return
}

// -----

// A plain 1D store whose source starts 16 bytes into a block is the case the
// lost writes were reported on: the template would store it element by element
// through the data cache. The source is copied into a compact buffer, which
// starts aligned and has a unit stride, so the store takes the DMA path.
// LATE-LABEL: func.func @plain_1d_misaligned_start_materialized
// LATE: hivm.hir.copy {{.*}} {unaligned_scalar_copy}
// CHECK-LABEL: func.func @plain_1d_misaligned_start_materialized
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy ins(%{{.*}} : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) outs(%{{.*}} : memref<8xf16, #hivm.address_space<gm>>)
// CHECK-NOT: atomic
func.func @plain_1d_misaligned_start_materialized(%dst: memref<8xf16, #hivm.address_space<gm>>) {
  %buf = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
  %src = memref.subview %buf[8] [8] [1]
    : memref<16xf16, #hivm.address_space<ub>>
   to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
  hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>)
                 outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
  return
}

// -----

// Ascend910_93 shares the Ascend910B architecture (dav-c220) and the same
// template, so its misaligned sources are rewritten in the same way.
// CHECK-LABEL: func.func @plain_1d_store_materialized_on_910_93
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy ins(%{{.*}} : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) outs({{.*}} : memref<8xf16, #hivm.address_space<gm>>)
module attributes {hacc.target = #hacc.target<"Ascend910_9362">} {

  func.func @plain_1d_store_materialized_on_910_93(%dst: memref<8xf16, #hivm.address_space<gm>>) {
    %buf = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
    %src = memref.subview %buf[8] [8] [1]
      : memref<16xf16, #hivm.address_space<ub>>
     to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>)
                   outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
    return
  }
}

// -----

// A plain store is only rewritten on the mem-based targets, Ascend910B and
// Ascend910_93. The reg-based targets already write the scalar fallback with
// st_dev, so the same misaligned sources are left alone there.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {

  // CHECK-LABEL: func.func @plain_1d_store_left_alone_on_950
  // CHECK-NOT: hivm.hir.copy
  // CHECK: hivm.hir.store ins(%{{.*}} : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%{{.*}} : memref<8xf16, #hivm.address_space<gm>>)
  func.func @plain_1d_store_left_alone_on_950(%dst: memref<8xf16, #hivm.address_space<gm>>) {
    %buf = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
    %src = memref.subview %buf[8] [8] [1]
      : memref<16xf16, #hivm.address_space<ub>>
     to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>)
                   outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
    return
  }

  // CHECK-LABEL: func.func @plain_2d_store_left_alone_on_950
  // CHECK-NOT: hivm.hir.copy
  // CHECK: hivm.hir.store ins(%{{.*}} : memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>) outs(%{{.*}} : memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
  func.func @plain_2d_store_left_alone_on_950(%dst: memref<16x16xf16, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %buf = memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
    scf.for %s = %c0 to %c16 step %c8 {
      %src = memref.subview %buf[0, %s] [16, 8] [1, 1]
        : memref<16x16xf16, #hivm.address_space<ub>>
       to memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
      %sub = memref.subview %dst[0, %s] [16, 8] [1, 1]
        : memref<16x16xf16, #hivm.address_space<gm>>
       to memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
      hivm.hir.store ins(%src : memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
                     outs(%sub : memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// Ascend310B is reg-based too, so it is left alone as well.
// CHECK-LABEL: func.func @plain_1d_store_left_alone_on_310b
// CHECK-NOT: hivm.hir.copy
// CHECK: hivm.hir.store ins(%{{.*}} : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%{{.*}} : memref<8xf16, #hivm.address_space<gm>>)
module attributes {hacc.target = #hacc.target<"Ascend310B1">} {

  func.func @plain_1d_store_left_alone_on_310b(%dst: memref<8xf16, #hivm.address_space<gm>>) {
    %buf = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
    %src = memref.subview %buf[8] [8] [1]
      : memref<16xf16, #hivm.address_space<ub>>
     to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>)
                   outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
    return
  }
}

// -----

// An offset the pass cannot reason about is materialized conservatively.
// CHECK-LABEL: func.func @opaque_offset_materialized_conservatively
func.func @opaque_offset_materialized_conservatively(%dst: memref<16x16xf32, #hivm.address_space<gm>>, %off: index) {
  %buf = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
  %src = memref.subview %buf[0, %off] [16, 8] [1, 1]
    : memref<16x16xf32, #hivm.address_space<ub>>
   to memref<16x8xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
  %sub = memref.subview %dst[0, %off] [16, 8] [1, 1]
    : memref<16x16xf32, #hivm.address_space<gm>>
   to memref<16x8xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  // CHECK: memref.alloc() : memref<16x8xf32, #hivm.address_space<ub>>
  // CHECK: hivm.hir.copy
  hivm.hir.store ins(%src : memref<16x8xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
                 outs(%sub : memref<16x8xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
  return
}

// -----

// A statically misaligned f16 offset is materialized too.
// CHECK-LABEL: func.func @static_misaligned_offset_materialized
func.func @static_misaligned_offset_materialized(%dst: memref<16x16xf16, #hivm.address_space<gm>>) {
  %buf = memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
  %src = memref.subview %buf[0, 8] [16, 8] [1, 1]
    : memref<16x16xf16, #hivm.address_space<ub>>
   to memref<16x8xf16, strided<[16, 1], offset: 8>, #hivm.address_space<ub>>
  %sub = memref.subview %dst[0, 8] [16, 8] [1, 1]
    : memref<16x16xf16, #hivm.address_space<gm>>
   to memref<16x8xf16, strided<[16, 1], offset: 8>, #hivm.address_space<gm>>
  // CHECK: memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
  // CHECK: %[[TMP:.*]] = memref.alloc() : memref<16x8xf16, #hivm.address_space<ub>>
  // CHECK: hivm.hir.copy ins(%{{.*}} : memref<16x8xf16, strided<[16, 1], offset: 8>, #hivm.address_space<ub>>) outs(%[[TMP]] : memref<16x8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
  // CHECK: hivm.hir.store ins(%[[TMP]] : memref<16x8xf16, #hivm.address_space<ub>>) outs({{.*}})
  hivm.hir.store ins(%src : memref<16x8xf16, strided<[16, 1], offset: 8>, #hivm.address_space<ub>>)
                 outs(%sub : memref<16x8xf16, strided<[16, 1], offset: 8>, #hivm.address_space<gm>>)
  return
}

// -----

// Memory planning requires static allocation shapes, so a dynamically shaped
// source is rewritten onto a clone of its underlying allocation plus a
// zero-offset subview carrying the dynamic extents.
// LATE-LABEL: func.func @dynamic_shape_materialized_via_root_alloc
// LATE: memref.extract_strided_metadata %[[SRC:[a-zA-Z0-9_]+]]
// LATE: memref.extract_aligned_pointer_as_index %[[SRC]]
// LATE: scf.if
// LATE-NEXT: hivm.hir.copy ins(%[[SRC]] : {{.*}}) outs(%[[TMP:[a-zA-Z0-9_]+]] : {{.*}}) {unaligned_scalar_copy}
// LATE-NEXT: hivm.hir.store ins(%[[TMP]] : {{.*}}) outs(%[[DST:[a-zA-Z0-9_]+]] :
// LATE-NEXT: } else {
// LATE-NEXT: hivm.hir.store ins(%[[SRC]] : {{.*}}) outs(%[[DST]] :
// LATE-NEXT: } {hivm.store_alignment}
// CHECK-LABEL: func.func @dynamic_shape_materialized_via_root_alloc
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
// The temporary keeps the root's static shape and stays inside the loop.
// CHECK: %[[SRC:.*]] = memref.subview %[[BUF]][0, %{{.*}}]
// The zero offset is what makes the result aligned.
// The stride multipliers are 1, so the view keeps the root's row stride of
// 16 and stays row-major.
// CHECK: %[[TMPROOT:.*]] = memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
// CHECK: %[[TMP:.*]] = memref.subview %[[TMPROOT]][0, 0] [16, %{{.*}}] [1, 1]
// CHECK: hivm.hir.copy ins(%[[SRC]] : {{.*}}) outs(%[[TMP]] : memref<16x?xf16, strided<[16, 1]>, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<16x?xf16, strided<[16, 1]>, #hivm.address_space<ub>>)
func.func @dynamic_shape_materialized_via_root_alloc(%dst: memref<16x16xf16, #hivm.address_space<gm>>, %n: index) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
  scf.for %s = %c0 to %c16 step %c8 {
    %src = memref.subview %buf[0, %s] [16, %n] [1, 1]
      : memref<16x16xf16, #hivm.address_space<ub>>
     to memref<16x?xf16, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    %sub = memref.subview %dst[0, %s] [16, %n] [1, 1]
      : memref<16x16xf16, #hivm.address_space<gm>>
     to memref<16x?xf16, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.store ins(%src : memref<16x?xf16, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
                   outs(%sub : memref<16x?xf16, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
  }
  return
}

// -----

// The block argument is statically shaped, so it can back a clone even though
// it is not an allocation. Its own alignment is unknown, so the misaligned
// offset is materialized onto the clone, which is aligned.
// CHECK-LABEL: func.func @static_block_arg_backs_the_clone
// CHECK: memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy
func.func @static_block_arg_backs_the_clone(%ub: memref<16x16xf16, #hivm.address_space<ub>>, %dst: memref<16x16xf16, #hivm.address_space<gm>>, %n: index) {
  %src = memref.subview %ub[0, 8] [16, %n] [1, 1]
    : memref<16x16xf16, #hivm.address_space<ub>>
   to memref<16x?xf16, strided<[16, 1], offset: 8>, #hivm.address_space<ub>>
  %sub = memref.subview %dst[0, 8] [16, %n] [1, 1]
    : memref<16x16xf16, #hivm.address_space<gm>>
   to memref<16x?xf16, strided<[16, 1], offset: 8>, #hivm.address_space<gm>>
  hivm.hir.store ins(%src : memref<16x?xf16, strided<[16, 1], offset: 8>, #hivm.address_space<ub>>)
                 outs(%sub : memref<16x?xf16, strided<[16, 1], offset: 8>, #hivm.address_space<gm>>)
  return
}

// -----

// FlattenOps inserts a collapse_shape on every memref operand of a store, so
// this is the common shape of a real store. Collapsing a whole
// allocation keeps the allocation's start, so nothing needs materializing.
// CHECK-LABEL: func.func @collapse_shape_whole_alloc_is_aligned
// CHECK-NOT: hivm.hir.copy
func.func @collapse_shape_whole_alloc_is_aligned(%dst: memref<256xf16, #hivm.address_space<gm>>) {
  %buf = memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
  %flat = memref.collapse_shape %buf [[0, 1]]
    : memref<16x16xf16, #hivm.address_space<ub>>
   into memref<256xf16, #hivm.address_space<ub>>
  hivm.hir.store ins(%flat : memref<256xf16, #hivm.address_space<ub>>)
                 outs(%dst : memref<256xf16, #hivm.address_space<gm>>)
  return
}

// -----

// The buffer-size passes rewrite a dynamically shaped allocation into a byte
// array plus a zero-shift view. The view keeps the allocation's start, so this
// is aligned.
// CHECK-LABEL: func.func @view_zero_shift_is_aligned
// CHECK-NOT: hivm.hir.copy
func.func @view_zero_shift_is_aligned(%dst: memref<64xf32, #hivm.address_space<gm>>) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<256xi8, #hivm.address_space<ub>>
  %v = memref.view %a[%c0][] : memref<256xi8, #hivm.address_space<ub>>
                            to memref<64xf32, #hivm.address_space<ub>>
  hivm.hir.store ins(%v : memref<64xf32, #hivm.address_space<ub>>)
                 outs(%dst : memref<64xf32, #hivm.address_space<gm>>)
  return
}

// -----

// Same byte-array chain, but the subview starts 4 f32 elements in, which is
// 128 bit and not a multiple of 32 bytes. The temporary must be cloned from
// the f32 view, not from the i8 allocation underneath it, or the copy would
// not verify.
// CHECK-LABEL: func.func @view_then_misaligned_subview_clones_f32
func.func @view_then_misaligned_subview_clones_f32(%dst: memref<64xf32, #hivm.address_space<gm>>, %n: index) {
  %c0 = arith.constant 0 : index
  %a = memref.alloc() : memref<256xi8, #hivm.address_space<ub>>
  %v = memref.view %a[%c0][] : memref<256xi8, #hivm.address_space<ub>>
                            to memref<64xf32, #hivm.address_space<ub>>
  %src = memref.subview %v[4] [%n] [1]
    : memref<64xf32, #hivm.address_space<ub>>
   to memref<?xf32, strided<[1], offset: 4>, #hivm.address_space<ub>>
  %sub = memref.subview %dst[4] [%n] [1]
    : memref<64xf32, #hivm.address_space<gm>>
   to memref<?xf32, strided<[1], offset: 4>, #hivm.address_space<gm>>
  // CHECK: %[[TMPROOT:.*]] = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
  // CHECK: %[[TMP:.*]] = memref.subview %[[TMPROOT]][0]
  // CHECK: hivm.hir.copy ins(%{{.*}} : memref<?xf32, strided<[1], offset: 4>, #hivm.address_space<ub>>) outs(%[[TMP]]{{.*}} {unaligned_scalar_copy}
  // CHECK: hivm.hir.store ins(%[[TMP]]
  hivm.hir.store ins(%src : memref<?xf32, strided<[1], offset: 4>, #hivm.address_space<ub>>)
                 outs(%sub : memref<?xf32, strided<[1], offset: 4>, #hivm.address_space<gm>>)
  return
}

// -----

// reinterpret_cast resets descriptor metadata, so an offset relative to the
// allocation cannot be recovered and the source is materialized conservatively.
// CHECK-LABEL: func.func @reinterpret_cast_src_conservative
func.func @reinterpret_cast_src_conservative(%dst: memref<64xf32, #hivm.address_space<gm>>, %off: index) {
  %buf = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
  %rc = memref.reinterpret_cast %buf to offset: [%off], sizes: [32], strides: [1]
    : memref<64xf32, #hivm.address_space<ub>>
   to memref<32xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
  %sub = memref.subview %dst[0] [32] [1]
    : memref<64xf32, #hivm.address_space<gm>>
   to memref<32xf32, strided<[1]>, #hivm.address_space<gm>>
  // CHECK: hivm.hir.copy
  hivm.hir.store ins(%rc : memref<32xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
                 outs(%sub : memref<32xf32, strided<[1]>, #hivm.address_space<gm>>)
  return
}

// -----

// Nothing on this chain has a static shape, so no clone can be sized and the
// store keeps the pre-existing behaviour instead of failing the pass.
// CHECK-LABEL: func.func @fully_dynamic_chain_left_alone
// CHECK-NOT: hivm.hir.copy
func.func @fully_dynamic_chain_left_alone(%ub: memref<?x?xf16, #hivm.address_space<ub>>, %dst: memref<?x?xf16, #hivm.address_space<gm>>, %n: index) {
  %c8 = arith.constant 8 : index
  %src = memref.subview %ub[0, %c8] [16, %n] [1, 1]
    : memref<?x?xf16, #hivm.address_space<ub>>
   to memref<16x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
  %sub = memref.subview %dst[0, %c8] [16, %n] [1, 1]
    : memref<?x?xf16, #hivm.address_space<gm>>
   to memref<16x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.store ins(%src : memref<16x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
                 outs(%sub : memref<16x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>)
  return
}

// -----

// The real embedding backward kernel reaches its store through a
// reinterpret_cast whose type is statically shaped but carries a dynamic
// offset. The temporary must drop that layout, or the allocation would need
// symbol operands it cannot supply:
//   'memref.alloc' op symbol operand count does not equal memref symbol count
// CHECK-LABEL: func.func @static_shape_with_dynamic_offset_layout
func.func @static_shape_with_dynamic_offset_layout(%dst: memref<1x64xf32, #hivm.address_space<gm>>, %off: index, %m: index, %n: index) {
  %buf = memref.alloc() : memref<128xf32, #hivm.address_space<ub>>
  %rc = memref.reinterpret_cast %buf to offset: [%off], sizes: [1, 64], strides: [64, 1]
    : memref<128xf32, #hivm.address_space<ub>>
   to memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
  %src = memref.subview %rc[0, 0] [%m, %n] [1, 1]
    : memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
   to memref<?x?xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
  %sub = memref.subview %dst[0, 0] [%m, %n] [1, 1]
    : memref<1x64xf32, #hivm.address_space<gm>>
   to memref<?x?xf32, strided<[64, 1]>, #hivm.address_space<gm>>
  // The clone is compact: no layout, so no symbol operands are required.
  // CHECK: %[[TMPROOT:.*]] = memref.alloc() : memref<1x64xf32, #hivm.address_space<ub>>
  // CHECK: %[[TMP:.*]] = memref.subview %[[TMPROOT]][0, 0] [%{{.*}}, %{{.*}}] [1, 1]
  // CHECK: hivm.hir.copy ins(%{{.*}} : memref<?x?xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>) outs(%[[TMP]] : memref<?x?xf32, strided<[64, 1]>, #hivm.address_space<ub>>) {unaligned_scalar_copy}
  // CHECK: hivm.hir.store ins(%[[TMP]] : memref<?x?xf32, strided<[64, 1]>, #hivm.address_space<ub>>)
  hivm.hir.store ins(%src : memref<?x?xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
                 outs(%sub : memref<?x?xf32, strided<[64, 1]>, #hivm.address_space<gm>>)
  return
}

// -----

// The offset of a real store can arrive as an affine.apply. At run time it is
// a multiple of 64 f32 elements, i.e. 256 bytes, but that is not a constant
// the rewrite can see, so the source is materialized.
// CHECK-LABEL: func.func @affine_apply_offset_materialized
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<16384xf32, #hivm.address_space<ub>>
// CHECK: scf.for
// CHECK: %[[TMPROOT:.*]] = memref.alloc() : memref<16384xf32, #hivm.address_space<ub>>
// CHECK: %[[TMP:.*]] = memref.subview %[[TMPROOT]][0] [%{{.*}}] [1]
// CHECK: hivm.hir.copy ins(%{{.*}} : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>) outs(%[[TMP]] : memref<?xf32, strided<[1]>, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<?xf32, strided<[1]>, #hivm.address_space<ub>>) outs({{.*}})
func.func @affine_apply_offset_materialized(%gm: memref<?xf32, #hivm.address_space<gm>>, %ub: index, %n: index) {
  %c0 = arith.constant 0 : index
  %c256 = arith.constant 256 : index
  %c1 = arith.constant 1 : index
  %alloc = memref.alloc() : memref<16384xf32, #hivm.address_space<ub>>
  scf.for %i = %c0 to %c256 step %c1 {
    %off = affine.apply affine_map<()[s0] -> (s0 * 64)>()[%i]
    %rc = memref.reinterpret_cast %gm to offset: [%ub], sizes: [64], strides: [1]
      : memref<?xf32, #hivm.address_space<gm>>
     to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %dst = memref.subview %rc[0] [%n] [1]
      : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
     to memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %src = memref.subview %alloc[%off] [%n] [1]
      : memref<16384xf32, #hivm.address_space<ub>>
     to memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
                   outs(%dst : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
  }
  return
}

// -----

// A rank-reducing subview of a 2D allocation: the store is 1D while the
// allocation is 2D, so matching ranks would never find a template. The extents
// the subview keeps are static in the source, so the clone is sized from them.
// The column offset steps by 2 i32 elements, i.e. 8 bytes, so it is unaligned.
// CHECK-LABEL: func.func @rank_reducing_subview_src
func.func @rank_reducing_subview_src(%gm: memref<16x16xi32, #hivm.address_space<gm>>, %row: index, %n: index) {
  %c0_i32 = arith.constant 0 : i32
  %c16_i32 = arith.constant 16 : i32
  %c2_i32 = arith.constant 2 : i32
  %c0 = arith.constant 0 : index
  %alloc = memref.alloc() : memref<16x16xi32, #hivm.address_space<ub>>
  scf.for %s0 = %c0_i32 to %c16_i32 step %c2_i32 : i32 {
    %c = arith.index_cast %s0 : i32 to index
    %col = arith.maxsi %c, %c0 : index
    %src = memref.subview %alloc[%row, %col] [1, %n] [1, 1]
      : memref<16x16xi32, #hivm.address_space<ub>>
     to memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %dst = memref.subview %gm[%row, %col] [1, %n] [1, 1]
      : memref<16x16xi32, #hivm.address_space<gm>>
     to memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>
    // The clone takes the kept dimension's static size, 16, and is 1D.
    // CHECK: %[[TMPROOT:.*]] = memref.alloc() : memref<16xi32, #hivm.address_space<ub>>
    // CHECK: %[[TMP:.*]] = memref.subview %[[TMPROOT]][0]
    // CHECK: hivm.hir.copy ins(%{{.*}} : memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<ub>>) outs(%[[TMP]]{{.*}} {unaligned_scalar_copy}
    // CHECK: hivm.hir.store ins(%[[TMP]]
    hivm.hir.store ins(%src : memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
                   outs(%dst : memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>)
  }
  return
}

// -----

// A stride problem is not this rewrite's concern: the source starts aligned,
// so it is left alone even though its stride is not one the template accepts.
// CHECK-LABEL: func.func @strided_1d_src_left_alone
// CHECK-NOT: hivm.hir.copy
func.func @strided_1d_src_left_alone(%dst: memref<16xf32, #hivm.address_space<gm>>) {
  %buf = memref.alloc() : memref<16xf32, #hivm.address_space<ub>>
  %src = memref.subview %buf[0] [8] [2]
    : memref<16xf32, #hivm.address_space<ub>>
   to memref<8xf32, strided<[2]>, #hivm.address_space<ub>>
  %sub = memref.subview %dst[0] [8] [2]
    : memref<16xf32, #hivm.address_space<gm>>
   to memref<8xf32, strided<[2]>, #hivm.address_space<gm>>
  hivm.hir.store ins(%src : memref<8xf32, strided<[2]>, #hivm.address_space<ub>>)
                 outs(%sub : memref<8xf32, strided<[2]>, #hivm.address_space<gm>>)
  return
}

// -----

// At rank 3 the offset of the innermost dimension is 4 f32 elements, i.e. 16
// bytes, so the source is unaligned and is copied into a compact temporary.
// The collapsed source and temporary have different row strides.
// LATE-LABEL: func.func @subview_3d_misaligned_offset_materialized
// LATE-NOT: scf.if
// LATE: hivm.hir.copy ins({{.*}}memref<16x5xf32
// LATE: hivm.hir.store
// LATE-NOT: hivm.hir.store
// LATE: return
// CHECK-LABEL: func.func @subview_3d_misaligned_offset_materialized
// CHECK: memref.alloc() : memref<4x4x8xf32, #hivm.address_space<ub>>
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<4x4x5xf32, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy ins(%{{.*}} : memref<4x4x5xf32, strided<[32, 8, 1], offset: 4>, #hivm.address_space<ub>>) outs(%[[TMP]] : memref<4x4x5xf32, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<4x4x5xf32, #hivm.address_space<ub>>) outs({{.*}})
func.func @subview_3d_misaligned_offset_materialized(%dst: memref<4x4x8xf32, #hivm.address_space<gm>>) {
  %buf = memref.alloc() : memref<4x4x8xf32, #hivm.address_space<ub>>
  %src = memref.subview %buf[0, 0, 4] [4, 4, 5] [1, 1, 1]
    : memref<4x4x8xf32, #hivm.address_space<ub>>
   to memref<4x4x5xf32, strided<[32, 8, 1], offset: 4>, #hivm.address_space<ub>>
  %sub = memref.subview %dst[0, 0, 4] [4, 4, 5] [1, 1, 1]
    : memref<4x4x8xf32, #hivm.address_space<gm>>
   to memref<4x4x5xf32, strided<[32, 8, 1], offset: 4>, #hivm.address_space<gm>>
  hivm.hir.store ins(%src : memref<4x4x5xf32, strided<[32, 8, 1], offset: 4>, #hivm.address_space<ub>>)
                 outs(%sub : memref<4x4x5xf32, strided<[32, 8, 1], offset: 4>, #hivm.address_space<gm>>)
  return
}

// -----

// A statically shaped source with a pitched destination. The source starts one
// f32 element, i.e. 4 bytes, into its row and is copied into a temporary. The
// temporary is compact: its layout follows the source's shape, not the row
// pitch of the destination.
// CHECK-LABEL: func.func @static_2d_pitched_dst_gets_compact_temp
// CHECK: memref.alloc() : memref<4x8xf32, #hivm.address_space<ub>>
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<4x5xf32, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy ins(%{{.*}} : memref<4x5xf32, strided<[8, 1], offset: 1>, #hivm.address_space<ub>>) outs(%[[TMP]] : memref<4x5xf32, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<4x5xf32, #hivm.address_space<ub>>) outs(%{{.*}} : memref<4x5xf32, strided<[8, 1]>, #hivm.address_space<gm>>)
func.func @static_2d_pitched_dst_gets_compact_temp(%gm: memref<4x8xf32, #hivm.address_space<gm>>) {
  %buf = memref.alloc() : memref<4x8xf32, #hivm.address_space<ub>>
  %src = memref.subview %buf[0, 1] [4, 5] [1, 1]
    : memref<4x8xf32, #hivm.address_space<ub>>
   to memref<4x5xf32, strided<[8, 1], offset: 1>, #hivm.address_space<ub>>
  %sub = memref.subview %gm[0, 0] [4, 5] [1, 1]
    : memref<4x8xf32, #hivm.address_space<gm>>
   to memref<4x5xf32, strided<[8, 1], offset: 0>, #hivm.address_space<gm>>
  hivm.hir.store ins(%src : memref<4x5xf32, strided<[8, 1], offset: 1>, #hivm.address_space<ub>>)
                 outs(%sub : memref<4x5xf32, strided<[8, 1], offset: 0>, #hivm.address_space<gm>>)
  return
}

// -----

// A loop result is one of its initial buffer and every buffer yielded back
// to it. All of them are fresh allocations here, but the result is not a
// constant offset the rewrite can see, so the source is materialized.
// CHECK-LABEL: func.func @loop_result_of_allocs_materialized
// CHECK: %[[INIT:.*]] = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
// CHECK: scf.for
// CHECK: }
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy ins(%{{.*}} : memref<16xf16, #hivm.address_space<ub>>) outs(%[[TMP]] : memref<16xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<16xf16, #hivm.address_space<ub>>) outs({{.*}})
func.func @loop_result_of_allocs_materialized(%dst: memref<16xf16, #hivm.address_space<gm>>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
  %buf = scf.for %i = %c0 to %n step %c1 iter_args(%b = %init) -> (memref<16xf16, #hivm.address_space<ub>>) {
    %fresh = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
    scf.yield %fresh : memref<16xf16, #hivm.address_space<ub>>
  }
  hivm.hir.store ins(%buf : memref<16xf16, #hivm.address_space<ub>>)
                 outs(%dst : memref<16xf16, #hivm.address_space<gm>>)
  return
}

// -----

// One misaligned alternative is enough: 8 f16 elements are 16 bytes, so the
// loop result may start halfway into a 32-byte block.
// CHECK-LABEL: func.func @loop_result_with_misaligned_yield_materialized
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy ins(%{{.*}} : memref<8xf16, strided<[1], offset: ?>, #hivm.address_space<ub>>) outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) outs({{.*}})
func.func @loop_result_with_misaligned_yield_materialized(%dst: memref<8xf16, #hivm.address_space<gm>>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %root = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
  %aligned = memref.subview %root[0] [8] [1]
    : memref<16xf16, #hivm.address_space<ub>>
   to memref<8xf16, strided<[1], offset: 0>, #hivm.address_space<ub>>
  %misaligned = memref.subview %root[8] [8] [1]
    : memref<16xf16, #hivm.address_space<ub>>
   to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
  %alignedCast = memref.cast %aligned : memref<8xf16, strided<[1], offset: 0>, #hivm.address_space<ub>> to memref<8xf16, strided<[1], offset: ?>, #hivm.address_space<ub>>
  %misalignedCast = memref.cast %misaligned : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>> to memref<8xf16, strided<[1], offset: ?>, #hivm.address_space<ub>>
  %buf = scf.for %i = %c0 to %n step %c1 iter_args(%b = %alignedCast) -> (memref<8xf16, strided<[1], offset: ?>, #hivm.address_space<ub>>) {
    scf.yield %misalignedCast : memref<8xf16, strided<[1], offset: ?>, #hivm.address_space<ub>>
  }
  hivm.hir.store ins(%buf : memref<8xf16, strided<[1], offset: ?>, #hivm.address_space<ub>>)
                 outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
  return
}

// -----

// An atomic store is not this pass's concern and is left exactly as it is.
// CHECK-LABEL: func.func @atomic_store_left_alone
// CHECK-NOT: hivm.hir.copy
// CHECK: hivm.hir.store ins(%{{.*}} : memref<8x5xf32, #hivm.address_space<ub>>) outs({{.*}}) atomic = <add>
func.func @atomic_store_left_alone(%dst: memref<8x5xf32, #hivm.address_space<gm>>) {
  %buf = memref.alloc() : memref<8x5xf32, #hivm.address_space<ub>>
  hivm.hir.store ins(%buf : memref<8x5xf32, #hivm.address_space<ub>>)
                 outs(%dst : memref<8x5xf32, #hivm.address_space<gm>>) atomic = <add>
  return
}

// -----

// A5 (Ascend910_95) is reg-based too, so it is left alone as well.
// CHECK-LABEL: func.func @plain_1d_store_left_alone_on_910_95
// CHECK-NOT: hivm.hir.copy
// CHECK: hivm.hir.store ins(%{{.*}} : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%{{.*}} : memref<8xf16, #hivm.address_space<gm>>)
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {

  func.func @plain_1d_store_left_alone_on_910_95(%dst: memref<8xf16, #hivm.address_space<gm>>) {
    %buf = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
    %src = memref.subview %buf[8] [8] [1]
      : memref<16xf16, #hivm.address_space<ub>>
     to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>)
                   outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
    return
  }
}

// -----

// A runtime row offset moves the source by whole rows of 16 f32, 64 bytes
// each, so it starts on a 32-byte boundary whatever the offset is and is left
// alone.
// CHECK-LABEL: func.func @f32_runtime_row_offset_left_alone
// CHECK-NOT: hivm.hir.copy
// CHECK: hivm.hir.store ins(%{{.*}} : memref<4x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>) outs({{.*}})
func.func @f32_runtime_row_offset_left_alone(%dst: memref<16x16xf32, #hivm.address_space<gm>>, %row: index) {
  %buf = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
  %src = memref.subview %buf[%row, 0] [4, 16] [1, 1]
    : memref<16x16xf32, #hivm.address_space<ub>>
   to memref<4x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
  %sub = memref.subview %dst[%row, 0] [4, 16] [1, 1]
    : memref<16x16xf32, #hivm.address_space<gm>>
   to memref<4x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.store ins(%src : memref<4x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
                 outs(%sub : memref<4x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
  return
}

// -----

// The row stride does not help when the constant part of the offset is itself
// misaligned: the one-element column shift is 4 bytes.
// CHECK-LABEL: func.func @f32_runtime_row_offset_with_column_shift_materialized
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<4x15xf32, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy ins(%{{.*}} : memref<4x15xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>) outs(%[[TMP]] : memref<4x15xf32, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<4x15xf32, #hivm.address_space<ub>>) outs({{.*}})
func.func @f32_runtime_row_offset_with_column_shift_materialized(%dst: memref<16x16xf32, #hivm.address_space<gm>>, %row: index) {
  %buf = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
  %src = memref.subview %buf[%row, 1] [4, 15] [1, 1]
    : memref<16x16xf32, #hivm.address_space<ub>>
   to memref<4x15xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
  %sub = memref.subview %dst[%row, 1] [4, 15] [1, 1]
    : memref<16x16xf32, #hivm.address_space<gm>>
   to memref<4x15xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
  hivm.hir.store ins(%src : memref<4x15xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
                 outs(%sub : memref<4x15xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
  return
}

// -----

// A source behind a reinterpret_cast has no static ancestor that is known to
// hold its shape, so it is left alone rather than copied into an overlapping
// temporary.
// CHECK-LABEL: func.func @reinterpret_cast_source_left_alone
// CHECK-NOT: hivm.hir.copy
// CHECK: hivm.hir.store ins(%{{.*}} : memref<?x?xf32, strided<[64, 1], offset: 1>, #hivm.address_space<ub>>) outs({{.*}})
func.func @reinterpret_cast_source_left_alone(%dst: memref<?x?xf32, #hivm.address_space<gm>>) {
  %c2 = arith.constant 2 : index
  %c32 = arith.constant 32 : index
  %buf = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
  %src = memref.reinterpret_cast %buf to offset: [1], sizes: [%c2, %c32], strides: [64, 1]
    : memref<16x16xf32, #hivm.address_space<ub>>
   to memref<?x?xf32, strided<[64, 1], offset: 1>, #hivm.address_space<ub>>
  hivm.hir.store ins(%src : memref<?x?xf32, strided<[64, 1], offset: 1>, #hivm.address_space<ub>>)
                 outs(%dst : memref<?x?xf32, #hivm.address_space<gm>>)
  return
}

// -----

// A reshape with a runtime shape can turn the allocation into any layout, so
// the 16x16 allocation does not bound the shape of this source. The constant
// offset of 1 f32 element is 4 bytes, so the start is not provably aligned.
// CHECK-LABEL: func.func @reshape_source_left_alone
// CHECK-NOT: hivm.hir.copy
// CHECK: hivm.hir.store ins(%{{.*}} : memref<?x?xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>) outs({{.*}})
func.func @reshape_source_left_alone(%dst: memref<?x?xf32, #hivm.address_space<gm>>, %shape: memref<2xindex>, %n: index, %m: index) {
  %buf = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
  %rs = memref.reshape %buf(%shape) : (memref<16x16xf32, #hivm.address_space<ub>>, memref<2xindex>) -> memref<?x?xf32, #hivm.address_space<ub>>
  %src = memref.subview %rs[1, 1] [%n, %m] [1, 1]
    : memref<?x?xf32, #hivm.address_space<ub>>
   to memref<?x?xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
  hivm.hir.store ins(%src : memref<?x?xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
                 outs(%dst : memref<?x?xf32, #hivm.address_space<gm>>)
  return
}

// -----

// Collapsing and re-expanding changes what a dimension means: 16x15 seen as
// rows of 5. The 16x15 allocation is not a safe shape for a clone of the
// source, and the expand_shape stops the search. The offset of 15 f32 elements
// is 60 bytes, so the start is not provably aligned.
// CHECK-LABEL: func.func @collapse_expand_source_left_alone
// CHECK-NOT: hivm.hir.copy
// CHECK: hivm.hir.store ins(%{{.*}} : memref<?x5xf32, strided<[5, 1], offset: 15>, #hivm.address_space<ub>>) outs({{.*}})
func.func @collapse_expand_source_left_alone(%dst: memref<?x5xf32, #hivm.address_space<gm>>, %n: index, %rows5: index) {
  %buf = memref.alloc() : memref<16x15xf32, #hivm.address_space<ub>>
  %sub = memref.subview %buf[1, 0] [%n, 15] [1, 1]
    : memref<16x15xf32, #hivm.address_space<ub>>
   to memref<?x15xf32, strided<[15, 1], offset: 15>, #hivm.address_space<ub>>
  %flat = memref.collapse_shape %sub [[0, 1]]
    : memref<?x15xf32, strided<[15, 1], offset: 15>, #hivm.address_space<ub>>
   into memref<?xf32, strided<[1], offset: 15>, #hivm.address_space<ub>>
  %src = memref.expand_shape %flat [[0, 1]] output_shape [%rows5, 5]
    : memref<?xf32, strided<[1], offset: 15>, #hivm.address_space<ub>>
   into memref<?x5xf32, strided<[5, 1], offset: 15>, #hivm.address_space<ub>>
  hivm.hir.store ins(%src : memref<?x5xf32, strided<[5, 1], offset: 15>, #hivm.address_space<ub>>)
                 outs(%dst : memref<?x5xf32, #hivm.address_space<gm>>)
  return
}

// -----

// The marker identifies corrective copies created by StoreOp decomposition,
// not arbitrary existing UB copies or the resulting store.
// CHECK-LABEL: func.func @ordinary_copy_is_not_marked
// CHECK: hivm.hir.copy ins(%{{.*}}) outs(%{{.*}})
// CHECK-NOT: unaligned_scalar_copy
// CHECK: return
func.func @ordinary_copy_is_not_marked(%src: memref<16xf32, #hivm.address_space<ub>>, %dst: memref<16xf32, #hivm.address_space<ub>>) {
  hivm.hir.copy ins(%src : memref<16xf32, #hivm.address_space<ub>>) outs(%dst : memref<16xf32, #hivm.address_space<ub>>)
  return
}

// -----

// CHECK-LABEL: func.func @temporary_placement_no_loop
// CHECK: %[[ROOT:.*]] = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
// CHECK: memref.subview %[[ROOT]]
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy {{.*}} outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>)
func.func @temporary_placement_no_loop(%dst: memref<8xf16, #hivm.address_space<gm>>, %n: index, %cond: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %root = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
  %src = memref.subview %root[8] [8] [1] : memref<16xf16, #hivm.address_space<ub>> to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
  hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
  return
}

// -----

// CHECK-LABEL: func.func @temporary_placement_inner_for
// CHECK: scf.for
// CHECK: %[[ROOT:.*]] = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
// CHECK: memref.subview %[[ROOT]]
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy {{.*}} outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>)
func.func @temporary_placement_inner_for(%dst: memref<8xf16, #hivm.address_space<gm>>, %n: index, %cond: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %root = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
    %src = memref.subview %root[8] [8] [1] : memref<16xf16, #hivm.address_space<ub>> to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
  }
  return
}

// -----

// CHECK-LABEL: func.func @temporary_placement_nested_for
// CHECK: scf.for
// CHECK: %[[ROOT:.*]] = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
// CHECK: scf.for
// CHECK: memref.subview %[[ROOT]]
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy {{.*}} outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>)
func.func @temporary_placement_nested_for(%dst: memref<8xf16, #hivm.address_space<gm>>, %n: index, %cond: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %root = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
    scf.for %j = %c0 to %n step %c1 {
      %src = memref.subview %root[8] [8] [1] : memref<16xf16, #hivm.address_space<ub>> to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
      hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
    }
  }
  return
}

// -----

// CHECK-LABEL: func.func @temporary_placement_select_fallback
// CHECK: %[[ROOT:.*]] = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
// CHECK: scf.for
// CHECK: %[[CHOSEN:.*]] = arith.select %{{.*}}, %[[ROOT]], %{{.*}}
// CHECK-NEXT: memref.subview %[[CHOSEN]]
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK-NEXT: hivm.hir.copy {{.*}} outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>)
func.func @temporary_placement_select_fallback(%dst: memref<8xf16, #hivm.address_space<gm>>, %n: index, %cond: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %root = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
  %other = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
  scf.for %j = %c0 to %n step %c1 {
    %chosen = arith.select %cond, %root, %other : memref<16xf16, #hivm.address_space<ub>>
    %src = memref.subview %chosen[8] [8] [1] : memref<16xf16, #hivm.address_space<ub>> to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
  }
  return
}

// -----

// CHECK-LABEL: func.func @temporary_placement_argument_fallback
// CHECK: scf.for
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK-NEXT: hivm.hir.copy {{.*}} outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>)
func.func @temporary_placement_argument_fallback(%dst: memref<8xf16, #hivm.address_space<gm>>, %n: index, %cond: i1, %arg: memref<16xf16, #hivm.address_space<ub>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %j = %c0 to %n step %c1 {
    %src = memref.subview %arg[8] [8] [1] : memref<16xf16, #hivm.address_space<ub>> to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
  }
  return
}

// -----

// CHECK-LABEL: func.func @temporary_placement_if
// CHECK: scf.if
// CHECK: %[[ROOT:.*]] = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
// CHECK: memref.subview %[[ROOT]]
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy {{.*}} outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>)
func.func @temporary_placement_if(%dst: memref<8xf16, #hivm.address_space<gm>>, %n: index, %cond: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.if %cond {
    %root = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
    %src = memref.subview %root[8] [8] [1] : memref<16xf16, #hivm.address_space<ub>> to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
  }
  return
}

// -----

// CHECK-LABEL: func.func @temporary_placement_while_before_alloc
// CHECK: scf.while
// CHECK: %[[ROOT:.*]] = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
// CHECK: memref.subview %[[ROOT]]
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy {{.*}} outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK-NEXT: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>)
func.func @temporary_placement_while_before_alloc(%dst: memref<8xf16, #hivm.address_space<gm>>, %input: memref<16xf16, #hivm.address_space<ub>>, %cond: i1) {
  %result = scf.while (%arg = %input) : (memref<16xf16, #hivm.address_space<ub>>) -> memref<16xf16, #hivm.address_space<ub>> {
    %root = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
    %src = memref.subview %root[8] [8] [1] : memref<16xf16, #hivm.address_space<ub>> to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
    scf.condition(%cond) %arg : memref<16xf16, #hivm.address_space<ub>>
  } do {
  ^bb0(%next: memref<16xf16, #hivm.address_space<ub>>):
    scf.yield %next : memref<16xf16, #hivm.address_space<ub>>
  }
  return
}

// -----

// CHECK-LABEL: func.func @temporary_placement_while_before_argument
// CHECK: scf.while
// CHECK: memref.subview
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK-NEXT: hivm.hir.copy {{.*}} outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK-NEXT: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>)
func.func @temporary_placement_while_before_argument(%dst: memref<8xf16, #hivm.address_space<gm>>, %input: memref<16xf16, #hivm.address_space<ub>>, %cond: i1) {
  %result = scf.while (%arg = %input) : (memref<16xf16, #hivm.address_space<ub>>) -> memref<16xf16, #hivm.address_space<ub>> {
    %src = memref.subview %arg[8] [8] [1] : memref<16xf16, #hivm.address_space<ub>> to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
    scf.condition(%cond) %arg : memref<16xf16, #hivm.address_space<ub>>
  } do {
  ^bb0(%next: memref<16xf16, #hivm.address_space<ub>>):
    scf.yield %next : memref<16xf16, #hivm.address_space<ub>>
  }
  return
}

// -----

// CHECK-LABEL: func.func @temporary_placement_while_after_alloc
// CHECK: scf.while
// CHECK: } do {
// CHECK: %[[ROOT:.*]] = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
// CHECK: memref.subview %[[ROOT]]
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK: hivm.hir.copy {{.*}} outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK-NEXT: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>)
func.func @temporary_placement_while_after_alloc(%dst: memref<8xf16, #hivm.address_space<gm>>, %input: memref<16xf16, #hivm.address_space<ub>>, %cond: i1) {
  %result = scf.while (%arg = %input) : (memref<16xf16, #hivm.address_space<ub>>) -> memref<16xf16, #hivm.address_space<ub>> {
    scf.condition(%cond) %arg : memref<16xf16, #hivm.address_space<ub>>
  } do {
  ^bb0(%next: memref<16xf16, #hivm.address_space<ub>>):
    %root = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
    %src = memref.subview %root[8] [8] [1] : memref<16xf16, #hivm.address_space<ub>> to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
    scf.yield %next : memref<16xf16, #hivm.address_space<ub>>
  }
  return
}

// -----

// CHECK-LABEL: func.func @temporary_placement_while_after_argument
// CHECK: scf.while
// CHECK: } do {
// CHECK: memref.subview
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK-NEXT: hivm.hir.copy {{.*}} outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK-NEXT: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>)
func.func @temporary_placement_while_after_argument(%dst: memref<8xf16, #hivm.address_space<gm>>, %input: memref<16xf16, #hivm.address_space<ub>>, %cond: i1) {
  %result = scf.while (%arg = %input) : (memref<16xf16, #hivm.address_space<ub>>) -> memref<16xf16, #hivm.address_space<ub>> {
    scf.condition(%cond) %arg : memref<16xf16, #hivm.address_space<ub>>
  } do {
  ^bb0(%next: memref<16xf16, #hivm.address_space<ub>>):
    %src = memref.subview %next[8] [8] [1] : memref<16xf16, #hivm.address_space<ub>> to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
    scf.yield %next : memref<16xf16, #hivm.address_space<ub>>
  }
  return
}

// -----

// CHECK-LABEL: func.func @temporary_placement_for_iter_arg
// CHECK: scf.for
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
// CHECK-NEXT: hivm.hir.copy {{.*}} outs(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>) {unaligned_scalar_copy}
// CHECK: hivm.hir.store ins(%[[TMP]] : memref<8xf16, #hivm.address_space<ub>>)
func.func @temporary_placement_for_iter_arg(%dst: memref<8xf16, #hivm.address_space<gm>>, %n: index, %cond: i1, %arg: memref<16xf16, #hivm.address_space<ub>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %j = %c0 to %n step %c1 iter_args(%iter = %arg) -> (memref<16xf16, #hivm.address_space<ub>>) {
    %src = memref.subview %iter[8] [8] [1] : memref<16xf16, #hivm.address_space<ub>> to memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>
    hivm.hir.store ins(%src : memref<8xf16, strided<[1], offset: 8>, #hivm.address_space<ub>>) outs(%dst : memref<8xf16, #hivm.address_space<gm>>)
    scf.yield %iter : memref<16xf16, #hivm.address_space<ub>>
  }
  return
}

// -----

// Only the store collapses to 1D. Keep the original copy when its 2D source
// cannot directly replace the flattened store operand.
// LATE-LABEL: func.func @different_copy_and_store_ranks
// LATE-NOT: memref.extract_aligned_pointer_as_index
// LATE-NOT: scf.if
// LATE: hivm.hir.copy ins({{.*}}memref<4x8xf16{{.*}} {unaligned_scalar_copy}
// LATE: hivm.hir.store ins({{.*}}memref<32xf16
// LATE-NOT: hivm.hir.store
// LATE: return
func.func @different_copy_and_store_ranks(%dst: memref<4x8xf16, #hivm.address_space<gm>>) {
  %buf = memref.alloc() : memref<4x16xf16, #hivm.address_space<ub>>
  %src = memref.subview %buf[0, 1] [4, 8] [1, 1]
    : memref<4x16xf16, #hivm.address_space<ub>>
   to memref<4x8xf16, strided<[16, 1], offset: 1>, #hivm.address_space<ub>>
  hivm.hir.store ins(%src : memref<4x8xf16, strided<[16, 1], offset: 1>, #hivm.address_space<ub>>)
                 outs(%dst : memref<4x8xf16, #hivm.address_space<gm>>)
  return
}

// -----

// Equivalent collapses of the temporary allow a direct 1D store.
// LATE-LABEL: func.func @matching_collapsed_layout
// LATE: memref.extract_aligned_pointer_as_index %[[FLAT:[a-zA-Z0-9_]+]] : memref<32xf16
// LATE: scf.if
// LATE-NEXT: hivm.hir.copy ins(%[[FLAT]] : memref<32xf16
// LATE-NEXT: hivm.hir.store
// LATE-NEXT: } else {
// LATE-NEXT: hivm.hir.store ins(%[[FLAT]] : memref<32xf16
func.func @matching_collapsed_layout(%src: memref<4x8xf16, #hivm.address_space<ub>>,
                                     %dst: memref<4x8xf16, #hivm.address_space<gm>>) {
  hivm.hir.store ins(%src : memref<4x8xf16, #hivm.address_space<ub>>)
                 outs(%dst : memref<4x8xf16, #hivm.address_space<gm>>)
  return
}

// -----

// Issue #1422: AutoBlockify and automatic multi-buffering leave a marker
// on the temporary before memory planning. Only the copy and store access its data.
// GUARD-LABEL: func.func @multi_buffer_store_temporary
// GUARD-NOT: memref.alloc
// GUARD: annotation.mark %[[TMP:.*]] {hivm.multi_buffer
// GUARD: memref.extract_aligned_pointer_as_index %[[SRC:[a-zA-Z0-9_]+]]
// GUARD: scf.if
// GUARD-NEXT: hivm.hir.copy ins(%[[SRC]] : {{.*}}) outs(%[[TMP]] :
// GUARD-NEXT: hivm.hir.store ins(%[[TMP]] :
// GUARD-NEXT: } else {
// GUARD-NEXT: hivm.hir.store ins(%[[SRC]] :
// GUARD-NEXT: } {hivm.store_alignment}
func.func @multi_buffer_store_temporary(%src: memref<4096xi32, #hivm.address_space<ub>>,
                                        %dst: memref<4096xi32, #hivm.address_space<gm>>) {
  %a = arith.constant 50944 : i64
  %b = arith.constant 83712 : i64
  %tmp = hivm.hir.pointer_cast(%a, %b) : memref<4096xi32, #hivm.address_space<ub>>
  annotation.mark %tmp {hivm.multi_buffer = 2 : i32} : memref<4096xi32, #hivm.address_space<ub>>
  hivm.hir.copy ins(%src : memref<4096xi32, #hivm.address_space<ub>>)
                outs(%tmp : memref<4096xi32, #hivm.address_space<ub>>) {unaligned_scalar_copy}
  hivm.hir.store ins(%tmp : memref<4096xi32, #hivm.address_space<ub>>)
                 outs(%dst : memref<4096xi32, #hivm.address_space<gm>>) {hivm.store_alignment}
  return
}
