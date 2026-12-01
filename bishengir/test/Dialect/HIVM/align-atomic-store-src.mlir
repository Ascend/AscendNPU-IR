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

// A dynamically shaped source with no reachable allocation cannot be given a
// statically sized clone, so it keeps the pre-existing behaviour instead of
// failing the compilation.
// CHECK-LABEL: func.func @dynamic_shape_without_root_alloc_left_alone
// CHECK-NOT: hivm.hir.copy
func.func @dynamic_shape_without_root_alloc_left_alone(%ub: memref<16x16xf16, #hivm.address_space<ub>>, %dst: memref<16x16xf16, #hivm.address_space<gm>>, %n: index) {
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
