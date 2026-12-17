// RUN: bishengir-opt -hivm-graph-sync-solver -split-input-file %s | FileCheck %s
// RUN: bishengir-opt -hivm-graph-sync-solver="solver-version=v1" -split-input-file %s | FileCheck %s
// RUN: bishengir-opt -pass-pipeline="builtin.module(func.func(hivm-graph-sync-solver{enable-subview-conflict-refinement=false}))" -split-input-file %s | FileCheck %s --check-prefix=DISABLED

// Sibling subviews that are disjoint in one static dimension must not
// introduce a same-pipe barrier. This also covers a multi-buffer pointer_cast.
// The full-width store still overlaps both subviews and keeps the required
// MTE2-to-MTE3 synchronization.
module {
  // CHECK-LABEL: func.func @disjoint_sibling_subviews
  // DISABLED-LABEL: func.func @disjoint_sibling_subviews
  func.func @disjoint_sibling_subviews(
      %arg0: memref<?x256xf32, #hivm.address_space<gm>>,
      %arg1: memref<?x256xf32, #hivm.address_space<gm>>,
      %arg2: memref<?x512xf32, #hivm.address_space<gm>>,
      %rows: index) {
    %c0_i64 = arith.constant 0 : i64
    %c65536_i64 = arith.constant 65536 : i64
    %ub = hivm.hir.pointer_cast(%c0_i64, %c65536_i64) : memref<32x512xf32, #hivm.address_space<ub>>
    %left = memref.subview %ub[0, 0] [%rows, 256] [1, 1] : memref<32x512xf32, #hivm.address_space<ub>> to memref<?x256xf32, strided<[512, 1]>, #hivm.address_space<ub>>
    %right = memref.subview %ub[0, 256] [%rows, 256] [1, 1] : memref<32x512xf32, #hivm.address_space<ub>> to memref<?x256xf32, strided<[512, 1], offset: 256>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    // DISABLED: hivm.hir.load
    hivm.hir.load ins(%arg0 : memref<?x256xf32, #hivm.address_space<gm>>) outs(%left : memref<?x256xf32, strided<[512, 1]>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // DISABLED: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    // DISABLED: hivm.hir.load
    hivm.hir.load ins(%arg1 : memref<?x256xf32, #hivm.address_space<gm>>) outs(%right : memref<?x256xf32, strided<[512, 1], offset: 256>, #hivm.address_space<ub>>)
    %full = memref.subview %ub[0, 0] [%rows, 512] [1, 1] : memref<32x512xf32, #hivm.address_space<ub>> to memref<?x512xf32, strided<[512, 1]>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
    // CHECK: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID0>]
    // CHECK: hivm.hir.store
    hivm.hir.store ins(%full : memref<?x512xf32, strided<[512, 1]>, #hivm.address_space<ub>>) outs(%arg2 : memref<?x512xf32, #hivm.address_space<gm>>)
    return
  }
}

// -----

// ValueBounds can prove these subviews disjoint within one iteration by
// cancelling %iv. Keep the conflict because a double-buffer slot is reused and
// the relation may not hold between different iterations.
module {
  // CHECK-LABEL: func.func @multibuffer_loop_dependent_offsets
  func.func @multibuffer_loop_dependent_offsets(
      %arg0: memref<1x256xf32, #hivm.address_space<gm>>,
      %arg1: memref<1x256xf32, #hivm.address_space<gm>>) {
    %c0_i64 = arith.constant 0 : i64
    %c65536_i64 = arith.constant 65536 : i64
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %c1 = arith.constant 1 : index
    scf.for %iv = %c0 to %c3 step %c1 {
      %ub = hivm.hir.pointer_cast(%c0_i64, %c65536_i64) : memref<32x512xf32, #hivm.address_space<ub>>
      %row_plus_2 = affine.apply affine_map<(d0) -> (d0 + 2)>(%iv)
      %first = memref.subview %ub[%row_plus_2, 0] [1, 256] [1, 1] : memref<32x512xf32, #hivm.address_space<ub>> to memref<1x256xf32, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      %second = memref.subview %ub[%iv, 0] [1, 256] [1, 1] : memref<32x512xf32, #hivm.address_space<ub>> to memref<1x256xf32, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      // CHECK: hivm.hir.load
      hivm.hir.load ins(%arg0 : memref<1x256xf32, #hivm.address_space<gm>>) outs(%first : memref<1x256xf32, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>)
      // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // CHECK: hivm.hir.load
      hivm.hir.load ins(%arg1 : memref<1x256xf32, #hivm.address_space<gm>>) outs(%second : memref<1x256xf32, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>)
    }
    return
  }
}

// -----

// Overlapping sibling subviews must retain the original conservative barrier.
module {
  // CHECK-LABEL: func.func @overlapping_sibling_subviews
  func.func @overlapping_sibling_subviews(
      %arg0: memref<32x256xf32, #hivm.address_space<gm>>,
      %arg1: memref<32x256xf32, #hivm.address_space<gm>>) {
    %c0_i64 = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%c0_i64) : memref<32x512xf32, #hivm.address_space<ub>>
    %first = memref.subview %ub[0, 0] [32, 256] [1, 1] : memref<32x512xf32, #hivm.address_space<ub>> to memref<32x256xf32, strided<[512, 1]>, #hivm.address_space<ub>>
    %second = memref.subview %ub[0, 128] [32, 256] [1, 1] : memref<32x512xf32, #hivm.address_space<ub>> to memref<32x256xf32, strided<[512, 1], offset: 128>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%arg0 : memref<32x256xf32, #hivm.address_space<gm>>) outs(%first : memref<32x256xf32, strided<[512, 1]>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%arg1 : memref<32x256xf32, #hivm.address_space<gm>>) outs(%second : memref<32x256xf32, strided<[512, 1], offset: 128>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// If the relative offset cannot be bounded, keep treating the accesses as
// conflicting.
module {
  // CHECK-LABEL: func.func @unknown_subview_overlap
  func.func @unknown_subview_overlap(
      %arg0: memref<32x256xf32, #hivm.address_space<gm>>,
      %arg1: memref<32x256xf32, #hivm.address_space<gm>>,
      %offset: index) {
    %c0_i64 = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%c0_i64) : memref<32x1024xf32, #hivm.address_space<ub>>
    %first = memref.subview %ub[0, 0] [32, 256] [1, 1] : memref<32x1024xf32, #hivm.address_space<ub>> to memref<32x256xf32, strided<[1024, 1]>, #hivm.address_space<ub>>
    %second = memref.subview %ub[0, %offset] [32, 256] [1, 1] : memref<32x1024xf32, #hivm.address_space<ub>> to memref<32x256xf32, strided<[1024, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%arg0 : memref<32x256xf32, #hivm.address_space<gm>>) outs(%first : memref<32x256xf32, strided<[1024, 1]>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%arg1 : memref<32x256xf32, #hivm.address_space<gm>>) outs(%second : memref<32x256xf32, strided<[1024, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// A subview whose source is not a pointer_cast remains on the original
// traceback path. All roots of the selected buffer must still be collected.
module {
  // CHECK-LABEL: func.func @subview_of_selected_buffer
  func.func @subview_of_selected_buffer(
      %arg0: memref<32x256xf32, #hivm.address_space<gm>>,
      %arg1: memref<32x256xf32, #hivm.address_space<gm>>,
      %cond: i1) {
    %c0_i64 = arith.constant 0 : i64
    %c65536_i64 = arith.constant 65536 : i64
    %ub0 = hivm.hir.pointer_cast(%c0_i64) : memref<32x512xf32, #hivm.address_space<ub>>
    %ub1 = hivm.hir.pointer_cast(%c65536_i64) : memref<32x512xf32, #hivm.address_space<ub>>
    %selected = arith.select %cond, %ub0, %ub1 : memref<32x512xf32, #hivm.address_space<ub>>
    %direct = memref.subview %ub0[0, 0] [32, 256] [1, 1] : memref<32x512xf32, #hivm.address_space<ub>> to memref<32x256xf32, strided<[512, 1]>, #hivm.address_space<ub>>
    %selected_view = memref.subview %selected[0, 0] [32, 256] [1, 1] : memref<32x512xf32, #hivm.address_space<ub>> to memref<32x256xf32, strided<[512, 1]>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%arg0 : memref<32x256xf32, #hivm.address_space<gm>>) outs(%direct : memref<32x256xf32, strided<[512, 1]>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%arg1 : memref<32x256xf32, #hivm.address_space<gm>>) outs(%selected_view : memref<32x256xf32, strided<[512, 1]>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// The two child views have disjoint columns within a common parent.
module {
  // CHECK-LABEL: func.func @nested_subviews
  // DISABLED-LABEL: func.func @nested_subviews
  func.func @nested_subviews(
      %arg0: memref<32x256xf32, #hivm.address_space<gm>>,
      %arg1: memref<32x256xf32, #hivm.address_space<gm>>) {
    %c0_i64 = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%c0_i64) : memref<32x512xf32, #hivm.address_space<ub>>
    %parent = memref.subview %ub[0, 0] [32, 512] [1, 1] : memref<32x512xf32, #hivm.address_space<ub>> to memref<32x512xf32, strided<[512, 1]>, #hivm.address_space<ub>>
    %left = memref.subview %parent[0, 0] [32, 256] [1, 1] : memref<32x512xf32, strided<[512, 1]>, #hivm.address_space<ub>> to memref<32x256xf32, strided<[512, 1]>, #hivm.address_space<ub>>
    %right = memref.subview %parent[0, 256] [32, 256] [1, 1] : memref<32x512xf32, strided<[512, 1]>, #hivm.address_space<ub>> to memref<32x256xf32, strided<[512, 1], offset: 256>, #hivm.address_space<ub>>
    // DISABLED: hivm.hir.load
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%arg0 : memref<32x256xf32, #hivm.address_space<gm>>) outs(%left : memref<32x256xf32, strided<[512, 1]>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // DISABLED: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // DISABLED: hivm.hir.load
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%arg1 : memref<32x256xf32, #hivm.address_space<gm>>) outs(%right : memref<32x256xf32, strided<[512, 1], offset: 256>, #hivm.address_space<ub>>)
    // Column zero of %half is column 256 of %ub and aliases %right.
    %half = memref.subview %ub[0, 256] [32, 256] [1, 1] : memref<32x512xf32, #hivm.address_space<ub>> to memref<32x256xf32, strided<[512, 1], offset: 256>, #hivm.address_space<ub>>
    %alias = memref.subview %half[0, 0] [32, 256] [1, 1] : memref<32x256xf32, strided<[512, 1], offset: 256>, #hivm.address_space<ub>> to memref<32x256xf32, strided<[512, 1], offset: 256>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%arg0 : memref<32x256xf32, #hivm.address_space<gm>>) outs(%alias : memref<32x256xf32, strided<[512, 1], offset: 256>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// The two loads are disjoint within a tile. The tile slides by one row, so
// the second load aliases the first load of the following iteration.
module {
  // CHECK-LABEL: func.func @sliding_tile
  // DISABLED-LABEL: func.func @sliding_tile
  func.func @sliding_tile(%src: memref<1x512xbf16, #hivm.address_space<gm>>) {
    %addr = arith.constant 119104 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<64x512xbf16, #hivm.address_space<ub>>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    // CHECK: scf.for
    scf.for %iv = %c0 to %c32 step %c1 {
      %tile = memref.subview %ub[%iv, 0] [2, 512] [1, 1] : memref<64x512xbf16, #hivm.address_space<ub>> to memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      %a = memref.subview %tile[0, 0] [1, 512] [1, 1] : memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      // A different parent shares the symbolic start but has a different size.
      %wide = memref.subview %ub[%iv, 0] [3, 512] [1, 1] : memref<64x512xbf16, #hivm.address_space<ub>> to memref<3x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      %b = memref.subview %wide[1, 0] [1, 512] [1, 1] : memref<3x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // CHECK: hivm.hir.load
      // DISABLED: hivm.hir.load
      hivm.hir.load ins(%src : memref<1x512xbf16, #hivm.address_space<gm>>) outs(%a : memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>)
      // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // DISABLED: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // CHECK: hivm.hir.load
      // DISABLED: hivm.hir.load
      hivm.hir.load ins(%src : memref<1x512xbf16, #hivm.address_space<gm>>) outs(%b : memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>)
    }
    return
  }
}

// -----

// Rank reduction fixes the first axis. The child offset is scaled by the
// parent's row stride, so the two nested views cover even and odd rows.
// The direct view at row 3 overlaps the odd rows.
module {
  // CHECK-LABEL: func.func @composed_strides
  func.func @composed_strides(%src: memref<4x512xbf16, #hivm.address_space<gm>>) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<2x16x512xbf16, #hivm.address_space<ub>>
    %slice = memref.subview %ub[1, 0, 0] [1, 16, 512] [1, 1, 1] : memref<2x16x512xbf16, #hivm.address_space<ub>> to memref<16x512xbf16, strided<[512, 1], offset: 8192>, #hivm.address_space<ub>>
    %even = memref.subview %slice[0, 0] [8, 512] [2, 1] : memref<16x512xbf16, strided<[512, 1], offset: 8192>, #hivm.address_space<ub>> to memref<8x512xbf16, strided<[1024, 1], offset: 8192>, #hivm.address_space<ub>>
    %odd = memref.subview %slice[1, 0] [8, 512] [2, 1] : memref<16x512xbf16, strided<[512, 1], offset: 8192>, #hivm.address_space<ub>> to memref<8x512xbf16, strided<[1024, 1], offset: 8704>, #hivm.address_space<ub>>
    %a = memref.subview %even[1, 0] [4, 512] [1, 1] : memref<8x512xbf16, strided<[1024, 1], offset: 8192>, #hivm.address_space<ub>> to memref<4x512xbf16, strided<[1024, 1], offset: 9216>, #hivm.address_space<ub>>
    %b = memref.subview %odd[1, 0] [4, 512] [1, 1] : memref<8x512xbf16, strided<[1024, 1], offset: 8704>, #hivm.address_space<ub>> to memref<4x512xbf16, strided<[1024, 1], offset: 9728>, #hivm.address_space<ub>>
    %c = memref.subview %ub[1, 3, 0] [1, 4, 512] [1, 2, 1] : memref<2x16x512xbf16, #hivm.address_space<ub>> to memref<4x512xbf16, strided<[1024, 1], offset: 9728>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<4x512xbf16, #hivm.address_space<gm>>) outs(%a : memref<4x512xbf16, strided<[1024, 1], offset: 9216>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<4x512xbf16, #hivm.address_space<gm>>) outs(%b : memref<4x512xbf16, strided<[1024, 1], offset: 9728>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<4x512xbf16, #hivm.address_space<gm>>) outs(%c : memref<4x512xbf16, strided<[1024, 1], offset: 9728>, #hivm.address_space<ub>>)
    return
  }
}

// -----

module {
  // The outer IV cancels across inner iterations only.
  // CHECK-LABEL: func.func @outer_offset
  // CHECK: scf.for
  // CHECK: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>
  // CHECK: scf.for
  // CHECK-NOT: _flag
  // CHECK: hivm.hir.store
  // CHECK-NEXT: }
  // CHECK: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>
  func.func @outer_offset(%src: memref<1x512xbf16, #hivm.address_space<gm>>, %dst: memref<1x512xbf16, #hivm.address_space<gm>>) {
    %addr = arith.constant 119104 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<64x512xbf16, #hivm.address_space<ub>>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    scf.for %i = %c0 to %c32 step %c1 {
      %tile = memref.subview %ub[%i, 0] [2, 512] [1, 1] : memref<64x512xbf16, #hivm.address_space<ub>> to memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      scf.for %j = %c0 to %c32 step %c1 {
        %a = memref.subview %tile[0, 0] [1, 512] [1, 1] : memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
        %b = memref.subview %tile[1, 0] [1, 512] [1, 1] : memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
        hivm.hir.load ins(%src : memref<1x512xbf16, #hivm.address_space<gm>>) outs(%a : memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>)
        hivm.hir.store ins(%b : memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>) outs(%dst : memref<1x512xbf16, #hivm.address_space<gm>>)
      }
    }
    return
  }
}

// -----

module {
  // A function argument stays invariant across all iterations.
  // CHECK-LABEL: func.func @invariant
  // CHECK-NOT: _flag
  // CHECK: return
  func.func @invariant(%offset: index, %src: memref<1x512xbf16, #hivm.address_space<gm>>, %dst: memref<1x512xbf16, #hivm.address_space<gm>>) {
    %addr = arith.constant 119104 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<64x512xbf16, #hivm.address_space<ub>>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    scf.for %i = %c0 to %c32 step %c1 {
      %tile = memref.subview %ub[%offset, 0] [2, 512] [1, 1] : memref<64x512xbf16, #hivm.address_space<ub>> to memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      %a = memref.subview %tile[0, 0] [1, 512] [1, 1] : memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      %b = memref.subview %tile[1, 0] [1, 512] [1, 1] : memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<1x512xbf16, #hivm.address_space<gm>>) outs(%a : memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>)
      hivm.hir.store ins(%b : memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>) outs(%dst : memref<1x512xbf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

module {
  // The load writes the row read by the next iteration's store.
  // CHECK-LABEL: func.func @sliding_load_store
  // CHECK: scf.for
  // CHECK: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>
  // CHECK: hivm.hir.load
  // CHECK: hivm.hir.store
  // CHECK: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>
  func.func @sliding_load_store(%src: memref<1x512xbf16, #hivm.address_space<gm>>, %dst: memref<1x512xbf16, #hivm.address_space<gm>>) {
    %addr = arith.constant 119104 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<64x512xbf16, #hivm.address_space<ub>>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    scf.for %i = %c0 to %c32 step %c1 {
      %tile = memref.subview %ub[%i, 0] [2, 512] [1, 1] : memref<64x512xbf16, #hivm.address_space<ub>> to memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      %a = memref.subview %tile[0, 0] [1, 512] [1, 1] : memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      %b = memref.subview %tile[1, 0] [1, 512] [1, 1] : memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<1x512xbf16, #hivm.address_space<gm>>) outs(%b : memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>)
      hivm.hir.store ins(%a : memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>) outs(%dst : memref<1x512xbf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// Rows 0,5,10,15 and 2,9,16,23 first meet at 30, outside both slices.
// The last load reaches row 15, which the first load also writes.
module {
  // CHECK-LABEL: func.func @bounded_strides
  func.func @bounded_strides(%src: memref<4x512xbf16, #hivm.address_space<gm>>) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<32x512xbf16, #hivm.address_space<ub>>
    %a = memref.subview %ub[0, 0] [4, 512] [5, 1] : memref<32x512xbf16, #hivm.address_space<ub>> to memref<4x512xbf16, strided<[2560, 1]>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<4x512xbf16, #hivm.address_space<gm>>) outs(%a : memref<4x512xbf16, strided<[2560, 1]>, #hivm.address_space<ub>>)
    %b = memref.subview %ub[2, 0] [4, 512] [7, 1] : memref<32x512xbf16, #hivm.address_space<ub>> to memref<4x512xbf16, strided<[3584, 1], offset: 1024>, #hivm.address_space<ub>>
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<4x512xbf16, #hivm.address_space<gm>>) outs(%b : memref<4x512xbf16, strided<[3584, 1], offset: 1024>, #hivm.address_space<ub>>)
    %c = memref.subview %ub[1, 0] [4, 512] [7, 1] : memref<32x512xbf16, #hivm.address_space<ub>> to memref<4x512xbf16, strided<[3584, 1], offset: 512>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<4x512xbf16, #hivm.address_space<gm>>) outs(%c : memref<4x512xbf16, strided<[3584, 1], offset: 512>, #hivm.address_space<ub>>)
    return
  }
}
