// RUN: bishengir-opt -pass-pipeline="builtin.module(func.func(hivm-align-atomic-store-src))" -split-input-file %s | FileCheck %s

// An f16 sub-block whose column offset steps by 8 starts 16 bytes into a
// 32-byte block on the odd iteration, so the source has to be materialized.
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
    // CHECK: %[[TMP:.*]] = memref.alloc() : memref<16x8xf16, #hivm.address_space<ub>>
    // CHECK: hivm.hir.copy ins(%{{.*}} : memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>) outs(%[[TMP]] : memref<16x8xf16, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.store ins(%[[TMP]] : memref<16x8xf16, #hivm.address_space<ub>>) outs({{.*}}) atomic = <add>
    hivm.hir.store ins(%src : memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
                   outs(%sub : memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>) atomic = <add>
  }
  return
}

// -----

// Same shape in f32: a multiple of 8 elements is a multiple of 32 bytes, so the
// source is already aligned and must be left alone.
// CHECK-LABEL: func.func @f32_subblock_offset_already_aligned
// CHECK-NOT: hivm.hir.copy
func.func @f32_subblock_offset_already_aligned(%dst: memref<16x16xf32, #hivm.address_space<gm>>) {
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
                   outs(%sub : memref<16x8xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>) atomic = <add>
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
                 outs(%dst : memref<16x16xf16, #hivm.address_space<gm>>) atomic = <add>
  return
}

// -----

// The same misaligned f16 source without an atomic kind keeps the plain store
// path, which handles the scalar fallback correctly.
// CHECK-LABEL: func.func @non_atomic_store_untouched
// CHECK-NOT: hivm.hir.copy
func.func @non_atomic_store_untouched(%dst: memref<16x16xf16, #hivm.address_space<gm>>) {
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
                 outs(%sub : memref<16x8xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>) atomic = <add>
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
  // CHECK: memref.alloc() : memref<16x8xf16, #hivm.address_space<ub>>
  // CHECK: hivm.hir.copy
  hivm.hir.store ins(%src : memref<16x8xf16, strided<[16, 1], offset: 8>, #hivm.address_space<ub>>)
                 outs(%sub : memref<16x8xf16, strided<[16, 1], offset: 8>, #hivm.address_space<gm>>) atomic = <add>
  return
}

// -----

// `atomic = <none>` leaves the attribute present but means no atomic, so this
// store must be left alone just like one with no attribute at all.
// CHECK-LABEL: func.func @explicit_atomic_none_untouched
// CHECK-NOT: hivm.hir.copy
func.func @explicit_atomic_none_untouched(%dst: memref<16x16xf16, #hivm.address_space<gm>>) {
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
                   outs(%sub : memref<16x8xf16, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>) atomic = <none>
  }
  return
}

// -----

// Memory planning requires static allocation shapes, so a dynamically shaped
// source is rewritten onto a clone of its underlying allocation plus a
// zero-offset subview carrying the dynamic extents.
// CHECK-LABEL: func.func @dynamic_shape_materialized_via_root_alloc
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
// CHECK: %[[SRC:.*]] = memref.subview %[[BUF]][0, %{{.*}}]
// The clone keeps the root's static shape, so planning can size it, and the
// zero offset is what makes the result aligned.
// CHECK: %[[TMPROOT:.*]] = memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
// CHECK: %[[TMP:.*]] = memref.subview %[[TMPROOT]][0, 0]
// CHECK: hivm.hir.copy ins(%[[SRC]] : {{.*}}) outs(%[[TMP]]
// CHECK: hivm.hir.store ins(%[[TMP]]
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
                   outs(%sub : memref<16x?xf16, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>) atomic = <add>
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
                 outs(%sub : memref<16x?xf16, strided<[16, 1], offset: 8>, #hivm.address_space<gm>>) atomic = <add>
  return
}

// -----

// FlattenOps inserts a collapse_shape on every memref operand of a store, so
// this is the common shape of a real atomic store. Collapsing a whole
// allocation keeps the allocation's start, so nothing needs materializing.
// CHECK-LABEL: func.func @collapse_shape_whole_alloc_is_aligned
// CHECK-NOT: hivm.hir.copy
func.func @collapse_shape_whole_alloc_is_aligned(%dst: memref<256xf16, #hivm.address_space<gm>>) {
  %buf = memref.alloc() : memref<16x16xf16, #hivm.address_space<ub>>
  %flat = memref.collapse_shape %buf [[0, 1]]
    : memref<16x16xf16, #hivm.address_space<ub>>
   into memref<256xf16, #hivm.address_space<ub>>
  hivm.hir.store ins(%flat : memref<256xf16, #hivm.address_space<ub>>)
                 outs(%dst : memref<256xf16, #hivm.address_space<gm>>) atomic = <add>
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
                 outs(%dst : memref<64xf32, #hivm.address_space<gm>>) atomic = <add>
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
  // CHECK: hivm.hir.copy ins(%{{.*}} : memref<?xf32, strided<[1], offset: 4>, #hivm.address_space<ub>>) outs(%[[TMP]]
  // CHECK: hivm.hir.store ins(%[[TMP]]
  hivm.hir.store ins(%src : memref<?xf32, strided<[1], offset: 4>, #hivm.address_space<ub>>)
                 outs(%sub : memref<?xf32, strided<[1], offset: 4>, #hivm.address_space<gm>>) atomic = <add>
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
                 outs(%sub : memref<32xf32, strided<[1]>, #hivm.address_space<gm>>) atomic = <add>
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
                 outs(%sub : memref<16x?xf16, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) atomic = <add>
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
  // CHECK: %[[TMP:.*]] = memref.subview %[[TMPROOT]][0, 0]
  // CHECK: hivm.hir.copy ins(%{{.*}} : memref<?x?xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>) outs(%[[TMP]]
  // CHECK: hivm.hir.store ins(%[[TMP]]
  hivm.hir.store ins(%src : memref<?x?xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
                 outs(%sub : memref<?x?xf32, strided<[64, 1]>, #hivm.address_space<gm>>) atomic = <add>
  return
}

// -----

// ArithToAffineConversion runs just before this pass, so the offset of a real
// store arrives as an affine.apply. This shape is taken from the embedding
// backward kernel: the offset is a multiple of 64 f32 elements, i.e. 256
// bytes, so the source is already aligned and must not be materialized.
// Materializing it would clone the whole 16384-element buffer and overflow UB.
// CHECK-LABEL: func.func @affine_apply_offset_is_aligned
// CHECK-NOT: hivm.hir.copy
func.func @affine_apply_offset_is_aligned(%gm: memref<?xf32, #hivm.address_space<gm>>, %ub: index, %n: index) {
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
                   outs(%dst : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<gm>>) atomic = <add>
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
    // CHECK: hivm.hir.copy ins(%{{.*}} : memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<ub>>) outs(%[[TMP]]
    // CHECK: hivm.hir.store ins(%[[TMP]]
    hivm.hir.store ins(%src : memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
                   outs(%dst : memref<?xi32, strided<[1], offset: ?>, #hivm.address_space<gm>>) atomic = <add>
  }
  return
}
