// RUN: bishengir-opt -hivm-graph-sync-solver -split-input-file %s | FileCheck %s
// RUN: bishengir-opt -hivm-graph-sync-solver="solver-version=v1" -split-input-file %s | FileCheck %s

// The load in iteration i and store in i+2 access the same row and slot.
// Keep the forward set/wait even though the rows differ within one
// iteration. Otherwise a later occurrence needs a backward set/wait
// for operations in forward order.
module {
  // CHECK-LABEL: func.func @sliding_double_buffer
  func.func @sliding_double_buffer(%src: memref<1x64xf32, #hivm.address_space<gm>>, %dst: memref<1x64xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %a = arith.constant 0 : i64
    %b = arith.constant 16384 : i64
    // CHECK: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    // CHECK: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID1>]
    // CHECK: scf.for
    // CHECK: %[[ID:[a-zA-Z0-9_]+]] = arith.select
    scf.for %i = %c0 to %c4 step %c1 {
      %ub = hivm.hir.pointer_cast(%a, %b) : memref<64x64xf32, #hivm.address_space<ub>>
      annotation.mark %ub {hivm.multi_buffer = 2 : i32} : memref<64x64xf32, #hivm.address_space<ub>>
      %tile = memref.subview %ub[%i, 0] [3, 64] [1, 1] : memref<64x64xf32, #hivm.address_space<ub>> to memref<3x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
      %later = memref.subview %tile[2, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
      %now = memref.subview %tile[0, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
      // CHECK: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, %[[ID]]]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : memref<1x64xf32, #hivm.address_space<gm>>) outs(%later : memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID[[EVENT:[0-9]+]]>]
      // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID[[EVENT]]>]
      // CHECK: hivm.hir.store
      hivm.hir.store ins(%now : memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>) outs(%dst : memref<1x64xf32, #hivm.address_space<gm>>)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, %[[ID]]]
    }
    // CHECK-NEXT: }
    // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID1>]
    return
  }
}

// -----

// Sibling subviews that are disjoint in one static dimension must not
// introduce a same-pipe barrier. This also covers a multi-buffer pointer_cast.
// The full-width store still overlaps both subviews and keeps the required
// MTE2-to-MTE3 synchronization.
module {
  // CHECK-LABEL: func.func @disjoint_sibling_subviews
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
    hivm.hir.load ins(%arg0 : memref<?x256xf32, #hivm.address_space<gm>>) outs(%left : memref<?x256xf32, strided<[512, 1]>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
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

// A subview of a selected buffer remains on the original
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
  func.func @nested_subviews(
      %arg0: memref<32x256xf32, #hivm.address_space<gm>>,
      %arg1: memref<32x256xf32, #hivm.address_space<gm>>) {
    %c0_i64 = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%c0_i64) : memref<32x512xf32, #hivm.address_space<ub>>
    %parent = memref.subview %ub[0, 0] [32, 512] [1, 1] : memref<32x512xf32, #hivm.address_space<ub>> to memref<32x512xf32, strided<[512, 1]>, #hivm.address_space<ub>>
    %left = memref.subview %parent[0, 0] [32, 256] [1, 1] : memref<32x512xf32, strided<[512, 1]>, #hivm.address_space<ub>> to memref<32x256xf32, strided<[512, 1]>, #hivm.address_space<ub>>
    %right = memref.subview %parent[0, 256] [32, 256] [1, 1] : memref<32x512xf32, strided<[512, 1]>, #hivm.address_space<ub>> to memref<32x256xf32, strided<[512, 1], offset: 256>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%arg0 : memref<32x256xf32, #hivm.address_space<gm>>) outs(%left : memref<32x256xf32, strided<[512, 1]>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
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

!gm = memref<2x512xbf16, #hivm.address_space<gm>>
!ub = memref<64x512xbf16, #hivm.address_space<ub>>
!tile = memref<32x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
!rows = memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>

// FlashMLA alternates between two tiles. Disjoint row pairs within the
// selected tile can load together, but a partial overwrite must wait.
module {
  // CHECK-LABEL: func.func @flashmla_tile
  func.func @flashmla_tile(%src: !gm, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %addr = arith.constant 119104 : i64
    %buf = hivm.hir.pointer_cast(%addr) : !ub
    // CHECK: scf.for
    scf.for %i = %c0 to %n step %c1 {
      %slot = arith.andi %i, %c1 : index
      %row = arith.muli %slot, %c32 : index
      %tile = memref.subview %buf[%row, 0] [32, 512] [1, 1] : !ub to !tile
      %a = memref.subview %tile[0, 0] [2, 512] [1, 1] : !tile to !rows
      %b = memref.subview %tile[2, 0] [2, 512] [1, 1] : !tile to !rows
      %overlap = memref.subview %tile[1, 0] [2, 512] [1, 1] : !tile to !rows
      // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%a : !rows)
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%b : !rows)
      // CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%overlap : !rows)
    }
    return
  }

  // The macro reads on V and writes on MTE2. Compare the write pipes.
  // CHECK-LABEL: func.func @mixed_pipe_tile
  func.func @mixed_pipe_tile(%src: !gm, %input: !rows) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %addr = arith.constant 119104 : i64
    %buf = hivm.hir.pointer_cast(%addr) : !ub
    // CHECK: scf.for
    scf.for %i = %c0 to %c32 step %c1 {
      %tile = memref.subview %buf[%i, 0] [32, 512] [1, 1] : !ub to !tile
      %a = memref.subview %tile[0, 0] [2, 512] [1, 1] : !tile to !rows
      %b = memref.subview %tile[2, 0] [2, 512] [1, 1] : !tile to !rows
      // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%a : !rows)
      // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // CHECK: hivm.hir.custom_macro
      hivm.hir.custom_macro
          {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
           hivm.pipe_in = #hivm.pipe<PIPE_V>,
           hivm.pipe_out = #hivm.pipe<PIPE_MTE2>,
           symbol = "k_mixed_pipe_tile"}
          "user.mixed_pipe_tile" ins(%input : !rows) outs(%b : !rows)
    }
    return
  }

  // The macro reads and writes the same slice. Keep the event for its V
  // read without adding a barrier for its disjoint MTE2 write.
  // CHECK-LABEL: func.func @in_place_mixed_pipe_tile
  func.func @in_place_mixed_pipe_tile(%src: !gm) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %addr = arith.constant 119104 : i64
    %buf = hivm.hir.pointer_cast(%addr) : !ub
    // CHECK: scf.for
    scf.for %i = %c0 to %c32 step %c1 {
      %tile = memref.subview %buf[%i, 0] [32, 512] [1, 1] : !ub to !tile
      %a = memref.subview %tile[0, 0] [2, 512] [1, 1] : !tile to !rows
      %b = memref.subview %tile[2, 0] [2, 512] [1, 1] : !tile to !rows
      // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%a : !rows)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <[[READ_EVENT:EVENT_ID[0-9]+]]>]
      // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <[[READ_EVENT]]>]
      // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // CHECK: hivm.hir.custom_macro
      hivm.hir.custom_macro
          {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
           hivm.pipe_in = #hivm.pipe<PIPE_V>,
           hivm.pipe_out = #hivm.pipe<PIPE_MTE2>,
           symbol = "k_in_place_mixed_pipe_tile"}
          "user.in_place_mixed_pipe_tile" ins(%b : !rows) outs(%b : !rows)
    }
    return
  }
}

// -----

// The two loads are disjoint within a tile. The tile slides by one row, so
// the second load aliases the first load of the following iteration.
module {
  // CHECK-LABEL: func.func @sliding_tile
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
      hivm.hir.load ins(%src : memref<1x512xbf16, #hivm.address_space<gm>>) outs(%a : memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>)
      // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // CHECK: hivm.hir.load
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
  func.func @sliding_load_store(%src: memref<1x512xbf16, #hivm.address_space<gm>>, %dst: memref<1x512xbf16, #hivm.address_space<gm>>) {
    %addr = arith.constant 119104 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<64x512xbf16, #hivm.address_space<ub>>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    // CHECK: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    // CHECK: scf.for
    scf.for %i = %c0 to %c32 step %c1 {
      %tile = memref.subview %ub[%i, 0] [2, 512] [1, 1] : memref<64x512xbf16, #hivm.address_space<ub>> to memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      %a = memref.subview %tile[0, 0] [1, 512] [1, 1] : memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      %b = memref.subview %tile[1, 0] [1, 512] [1, 1] : memref<2x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>
      // CHECK: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : memref<1x512xbf16, #hivm.address_space<gm>>) outs(%b : memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID[[EVENT:[0-9]+]]>]
      // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID[[EVENT]]>]
      // CHECK-NEXT: hivm.hir.store
      hivm.hir.store ins(%a : memref<1x512xbf16, strided<[512, 1], offset: ?>, #hivm.address_space<ub>>) outs(%dst : memref<1x512xbf16, #hivm.address_space<gm>>)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    }
    // CHECK-NEXT: }
    // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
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

// -----

// The base moves one row per iteration. Row 2 aliases row 0 two iterations later.
module {
  // CHECK-LABEL: func.func @moving_root
  func.func @moving_root(%src: memref<1x64xf32, #hivm.address_space<gm>>, %dst: memref<1x64xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    // CHECK: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    // CHECK: scf.for
    scf.for %i = %c0 to %c4 step %c1 {
      %iv = arith.index_cast %i : index to i64
      %step = arith.constant 256 : i64
      %addr = arith.muli %iv, %step : i64
      %ub = hivm.hir.pointer_cast(%addr) : memref<64x64xf32, #hivm.address_space<ub>>
      %tile = memref.subview %ub[%c0, 0] [3, 64] [1, 1] : memref<64x64xf32, #hivm.address_space<ub>> to memref<3x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
      %later = memref.subview %tile[2, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
      %now = memref.subview %tile[0, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
      // CHECK: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : memref<1x64xf32, #hivm.address_space<gm>>) outs(%later : memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID[[EVENT:[0-9]+]]>]
      // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID[[EVENT]]>]
      // CHECK-NEXT: hivm.hir.store
      hivm.hir.store ins(%now : memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>) outs(%dst : memref<1x64xf32, #hivm.address_space<gm>>)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    }
    // CHECK-NEXT: }
    // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    return
  }
}

// -----

// Slot 1 starts at row 2 of slot 0. Their relative row numbers differ.
module {
  // CHECK-LABEL: func.func @partial_root
  func.func @partial_root(%src: memref<1x64xf32, #hivm.address_space<gm>>, %dst: memref<1x64xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %a = arith.constant 0 : i64
    %b = arith.constant 512 : i64
    // CHECK: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    // CHECK: scf.for
    scf.for %i = %c0 to %c4 step %c1 {
      %ub = hivm.hir.pointer_cast(%a, %b) : memref<64x64xf32, #hivm.address_space<ub>>
      annotation.mark %ub {hivm.multi_buffer = 2 : i32} : memref<64x64xf32, #hivm.address_space<ub>>
      %tile = memref.subview %ub[%c0, 0] [3, 64] [1, 1] : memref<64x64xf32, #hivm.address_space<ub>> to memref<3x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
      %later = memref.subview %tile[2, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
      %now = memref.subview %tile[0, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
      // CHECK: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : memref<1x64xf32, #hivm.address_space<gm>>) outs(%later : memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID[[EVENT:[0-9]+]]>]
      // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID[[EVENT]]>]
      // CHECK-NEXT: hivm.hir.store
      hivm.hir.store ins(%now : memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>) outs(%dst : memref<1x64xf32, #hivm.address_space<gm>>)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    }
    // CHECK-NEXT: }
    // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    return
  }
}

// -----

// The base stays fixed. Row 2 at width 64 aliases row 1 at width 128.
module {
  // CHECK-LABEL: func.func @changing_width
  func.func @changing_width(%src: memref<1x64xf32, #hivm.address_space<gm>>, %dst: memref<1x64xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    // CHECK: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    // CHECK: scf.for
    scf.for %i = %c0 to %c4 step %c1 {
      %addr = arith.constant 0 : i64
      %c64 = arith.constant 64 : index
      %k = arith.addi %i, %c1 : index
      %cols = arith.muli %k, %c64 : index
      %ub = hivm.hir.pointer_cast(%addr)[%cols] : memref<64x?xf32, #hivm.address_space<ub>>
      %tile = memref.subview %ub[%c0, 0] [3, 64] [1, 1] : memref<64x?xf32, #hivm.address_space<ub>> to memref<3x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
      %later = memref.subview %tile[2, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
      %now = memref.subview %tile[1, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
      // CHECK: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : memref<1x64xf32, #hivm.address_space<gm>>) outs(%later : memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID[[EVENT:[0-9]+]]>]
      // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID[[EVENT]]>]
      // CHECK-NEXT: hivm.hir.store
      hivm.hir.store ins(%now : memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>) outs(%dst : memref<1x64xf32, #hivm.address_space<gm>>)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    }
    // CHECK-NEXT: }
    // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    return
  }
}

// -----

// A loop-local cast can still use an invariant base and width.
module {
  // CHECK-LABEL: func.func @invariant_width
  func.func @invariant_width(%addr: i64, %cols: index, %src: memref<1x64xf32, #hivm.address_space<gm>>, %dst: memref<1x64xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      %ub = hivm.hir.pointer_cast(%addr)[%cols] : memref<64x?xf32, #hivm.address_space<ub>>
      %tile = memref.subview %ub[%c0, 0] [3, 64] [1, 1] : memref<64x?xf32, #hivm.address_space<ub>> to memref<3x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
      %later = memref.subview %tile[2, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
      %now = memref.subview %tile[1, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<1x64xf32, #hivm.address_space<gm>>) outs(%later : memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
      hivm.hir.store ins(%now : memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>) outs(%dst : memref<1x64xf32, #hivm.address_space<gm>>)
    }
    // CHECK-NOT: _flag
    // CHECK: return
    return
  }
}

// -----

// Adjacent 16 KiB slots preserve disjointness across iterations.
module {
  // CHECK-LABEL: func.func @adjacent_slots
  func.func @adjacent_slots(%src: memref<1x64xf32, #hivm.address_space<gm>>, %dst: memref<1x64xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %a = arith.constant 0 : i64
    %b = arith.constant 16384 : i64
    scf.for %i = %c0 to %c4 step %c1 {
      %ub = hivm.hir.pointer_cast(%a, %b) : memref<64x64xf32, #hivm.address_space<ub>>
      annotation.mark %ub {hivm.multi_buffer = 2 : i32} : memref<64x64xf32, #hivm.address_space<ub>>
      %tile = memref.subview %ub[%c0, 0] [3, 64] [1, 1] : memref<64x64xf32, #hivm.address_space<ub>> to memref<3x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
      %later = memref.subview %tile[2, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
      %now = memref.subview %tile[0, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<1x64xf32, #hivm.address_space<gm>>) outs(%later : memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
      hivm.hir.store ins(%now : memref<1x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>) outs(%dst : memref<1x64xf32, #hivm.address_space<gm>>)
    }
    // CHECK-NOT: _flag
    // CHECK: return
    return
  }
}

// -----

// Rows 2*x and 4*y + 1 have different parity for every binding.
module {
  // CHECK-LABEL: func.func @independent_parity
  func.func @independent_parity(%a: memref<1x16xf32, #hivm.address_space<gm>>, %b: memref<1x16xf32, #hivm.address_space<gm>>, %x: index, %y: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<24x16xf32, #hivm.address_space<ub>>
    %a0 = memref.subview %ub[%x, 0] [12, 16] [1, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<12x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    %a1 = memref.subview %a0[%x, 0] [8, 16] [1, 1] : memref<12x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>> to memref<8x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    %a2 = memref.subview %a1[0, 0] [1, 16] [1, 1] : memref<8x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%a : memref<1x16xf32, #hivm.address_space<gm>>) outs(%a2 : memref<1x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
    %b0 = memref.subview %ub[1, 0] [6, 16] [4, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<6x16xf32, strided<[64, 1], offset: 16>, #hivm.address_space<ub>>
    %b1 = memref.subview %b0[%y, 0] [1, 16] [1, 1] : memref<6x16xf32, strided<[64, 1], offset: 16>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%b : memref<1x16xf32, #hivm.address_space<gm>>) outs(%b1 : memref<1x16xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// Neither x + 2 nor x + 3 can equal 5*x.
module {
  // CHECK-LABEL: func.func @bounded_residue
  func.func @bounded_residue(%a: memref<2x16xf32, #hivm.address_space<gm>>, %b: memref<1x16xf32, #hivm.address_space<gm>>, %x: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<24x16xf32, #hivm.address_space<ub>>
    %a0 = memref.subview %ub[%x, 0] [12, 16] [1, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<12x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    %a1 = memref.subview %a0[2, 0] [2, 16] [1, 1] : memref<12x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>> to memref<2x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%a : memref<2x16xf32, #hivm.address_space<gm>>) outs(%a1 : memref<2x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
    %b0 = memref.subview %ub[0, 0] [5, 16] [5, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<5x16xf32, strided<[80, 1], offset: 0>, #hivm.address_space<ub>>
    %b1 = memref.subview %b0[%x, 0] [1, 16] [1, 1] : memref<5x16xf32, strided<[80, 1], offset: 0>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[80, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%b : memref<1x16xf32, #hivm.address_space<gm>>) outs(%b1 : memref<1x16xf32, strided<[80, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// At x = 1 the last row x + 4 equals 5*x.
module {
  // CHECK-LABEL: func.func @bounded_residue_endpoint
  func.func @bounded_residue_endpoint(%a: memref<2x16xf32, #hivm.address_space<gm>>, %b: memref<1x16xf32, #hivm.address_space<gm>>, %x: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<24x16xf32, #hivm.address_space<ub>>
    %a0 = memref.subview %ub[%x, 0] [12, 16] [1, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<12x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    %a1 = memref.subview %a0[3, 0] [2, 16] [1, 1] : memref<12x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>> to memref<2x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%a : memref<2x16xf32, #hivm.address_space<gm>>) outs(%a1 : memref<2x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
    %b0 = memref.subview %ub[0, 0] [5, 16] [5, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<5x16xf32, strided<[80, 1], offset: 0>, #hivm.address_space<ub>>
    %b1 = memref.subview %b0[%x, 0] [1, 16] [1, 1] : memref<5x16xf32, strided<[80, 1], offset: 0>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[80, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%b : memref<1x16xf32, #hivm.address_space<gm>>) outs(%b1 : memref<1x16xf32, strided<[80, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// Row 2*x always precedes 3*x + 1 for a valid subview offset.
module {
  // CHECK-LABEL: func.func @unequal_coefficients
  func.func @unequal_coefficients(%a: memref<1x16xf32, #hivm.address_space<gm>>, %b: memref<1x16xf32, #hivm.address_space<gm>>, %x: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<24x16xf32, #hivm.address_space<ub>>
    %a0 = memref.subview %ub[%x, 0] [12, 16] [1, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<12x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    %a1 = memref.subview %a0[%x, 0] [8, 16] [1, 1] : memref<12x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>> to memref<8x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    %a2 = memref.subview %a1[0, 0] [1, 16] [1, 1] : memref<8x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%a : memref<1x16xf32, #hivm.address_space<gm>>) outs(%a2 : memref<1x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
    %b0 = memref.subview %ub[1, 0] [8, 16] [3, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<8x16xf32, strided<[48, 1], offset: 16>, #hivm.address_space<ub>>
    %b1 = memref.subview %b0[%x, 0] [1, 16] [1, 1] : memref<8x16xf32, strided<[48, 1], offset: 16>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[48, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%b : memref<1x16xf32, #hivm.address_space<gm>>) outs(%b1 : memref<1x16xf32, strided<[48, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// A singleton never advances by its dynamic step.
module {
  // CHECK-LABEL: func.func @singleton_step
  func.func @singleton_step(%a: memref<1x16xf32, #hivm.address_space<gm>>, %b: memref<1x16xf32, #hivm.address_space<gm>>, %s: index, %t: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<24x16xf32, #hivm.address_space<ub>>
    %a0 = memref.subview %ub[0, 0] [12, 16] [1, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<12x16xf32, strided<[16, 1], offset: 0>, #hivm.address_space<ub>>
    %a1 = memref.subview %a0[1, 0] [1, 16] [%s, 1] : memref<12x16xf32, strided<[16, 1], offset: 0>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[?, 1], offset: 16>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%a : memref<1x16xf32, #hivm.address_space<gm>>) outs(%a1 : memref<1x16xf32, strided<[?, 1], offset: 16>, #hivm.address_space<ub>>)
    %b0 = memref.subview %ub[0, 0] [12, 16] [1, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<12x16xf32, strided<[16, 1], offset: 0>, #hivm.address_space<ub>>
    %b1 = memref.subview %b0[2, 0] [1, 16] [%t, 1] : memref<12x16xf32, strided<[16, 1], offset: 0>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[?, 1], offset: 32>, #hivm.address_space<ub>>
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%b : memref<1x16xf32, #hivm.address_space<gm>>) outs(%b1 : memref<1x16xf32, strided<[?, 1], offset: 32>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// The two dynamic offsets cannot escape their disjoint parents.
module {
  // CHECK-LABEL: func.func @ancestor_bounds
  func.func @ancestor_bounds(%src: memref<2x64xf32, #hivm.address_space<gm>>, %i: index, %j: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<32x64xf32, #hivm.address_space<ub>>
    %left = memref.subview %ub[0, 0] [8, 64] [1, 1] : memref<32x64xf32, #hivm.address_space<ub>> to memref<8x64xf32, strided<[64, 1]>, #hivm.address_space<ub>>
    %a = memref.subview %left[%i, 0] [2, 64] [1, 1] : memref<8x64xf32, strided<[64, 1]>, #hivm.address_space<ub>> to memref<2x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
    %right = memref.subview %ub[8, 0] [8, 64] [1, 1] : memref<32x64xf32, #hivm.address_space<ub>> to memref<8x64xf32, strided<[64, 1], offset: 512>, #hivm.address_space<ub>>
    %b = memref.subview %right[%j, 0] [2, 64] [1, 1] : memref<8x64xf32, strided<[64, 1], offset: 512>, #hivm.address_space<ub>> to memref<2x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
    %c = memref.subview %right[1, 0] [2, 64] [1, 1] : memref<8x64xf32, strided<[64, 1], offset: 512>, #hivm.address_space<ub>> to memref<2x64xf32, strided<[64, 1], offset: 576>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<2x64xf32, #hivm.address_space<gm>>) outs(%a : memref<2x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<2x64xf32, #hivm.address_space<gm>>) outs(%b : memref<2x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<2x64xf32, #hivm.address_space<gm>>) outs(%c : memref<2x64xf32, strided<[64, 1], offset: 576>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// The direct view is outside the entire parent of the second load.
module {
  // CHECK-LABEL: func.func @direct_and_nested
  func.func @direct_and_nested(%src: memref<2x64xf32, #hivm.address_space<gm>>, %i: index, %j: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<32x64xf32, #hivm.address_space<ub>>
    %a = memref.subview %ub[6, 0] [2, 64] [1, 1] : memref<32x64xf32, #hivm.address_space<ub>> to memref<2x64xf32, strided<[64, 1], offset: 384>, #hivm.address_space<ub>>
    %right = memref.subview %ub[8, 0] [8, 64] [1, 1] : memref<32x64xf32, #hivm.address_space<ub>> to memref<8x64xf32, strided<[64, 1], offset: 512>, #hivm.address_space<ub>>
    %b = memref.subview %right[%j, 0] [2, 64] [1, 1] : memref<8x64xf32, strided<[64, 1], offset: 512>, #hivm.address_space<ub>> to memref<2x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
    %c = memref.subview %right[1, 0] [2, 64] [1, 1] : memref<8x64xf32, strided<[64, 1], offset: 512>, #hivm.address_space<ub>> to memref<2x64xf32, strided<[64, 1], offset: 576>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<2x64xf32, #hivm.address_space<gm>>) outs(%a : memref<2x64xf32, strided<[64, 1], offset: 384>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<2x64xf32, #hivm.address_space<gm>>) outs(%b : memref<2x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<2x64xf32, #hivm.address_space<gm>>) outs(%c : memref<2x64xf32, strided<[64, 1], offset: 576>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// The parent maps distinct rows to distinct addresses at any valid stride.
module {
  // CHECK-LABEL: func.func @common_dynamic_stride
  func.func @common_dynamic_stride(%src: memref<2x64xf32, #hivm.address_space<gm>>, %i: index, %j: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<32x64xf32, #hivm.address_space<ub>>
    %parent = memref.subview %ub[0, 0] [8, 64] [%i, 1] : memref<32x64xf32, #hivm.address_space<ub>> to memref<8x64xf32, strided<[?, 1]>, #hivm.address_space<ub>>
    %a = memref.subview %parent[0, 0] [2, 64] [1, 1] : memref<8x64xf32, strided<[?, 1]>, #hivm.address_space<ub>> to memref<2x64xf32, strided<[?, 1]>, #hivm.address_space<ub>>
    %b = memref.subview %parent[2, 0] [2, 64] [1, 1] : memref<8x64xf32, strided<[?, 1]>, #hivm.address_space<ub>> to memref<2x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
    %c = memref.subview %parent[3, 0] [2, 64] [1, 1] : memref<8x64xf32, strided<[?, 1]>, #hivm.address_space<ub>> to memref<2x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<2x64xf32, #hivm.address_space<gm>>) outs(%a : memref<2x64xf32, strided<[?, 1]>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<2x64xf32, #hivm.address_space<gm>>) outs(%b : memref<2x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<2x64xf32, #hivm.address_space<gm>>) outs(%c : memref<2x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// Two different subview operations define the same coordinate map.
module {
  // CHECK-LABEL: func.func @equivalent_dynamic_stride
  func.func @equivalent_dynamic_stride(%src: memref<2x64xf32, #hivm.address_space<gm>>, %i: index, %j: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<32x64xf32, #hivm.address_space<ub>>
    %parent = memref.subview %ub[0, 0] [8, 64] [%i, 1] : memref<32x64xf32, #hivm.address_space<ub>> to memref<8x64xf32, strided<[?, 1]>, #hivm.address_space<ub>>
    %other = memref.subview %ub[0, 0] [8, 64] [%i, 1] : memref<32x64xf32, #hivm.address_space<ub>> to memref<8x64xf32, strided<[?, 1]>, #hivm.address_space<ub>>
    %a = memref.subview %parent[0, 0] [2, 64] [1, 1] : memref<8x64xf32, strided<[?, 1]>, #hivm.address_space<ub>> to memref<2x64xf32, strided<[?, 1]>, #hivm.address_space<ub>>
    %b = memref.subview %other[2, 0] [2, 64] [1, 1] : memref<8x64xf32, strided<[?, 1]>, #hivm.address_space<ub>> to memref<2x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
    %c = memref.subview %parent[3, 0] [2, 64] [1, 1] : memref<8x64xf32, strided<[?, 1]>, #hivm.address_space<ub>> to memref<2x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<2x64xf32, #hivm.address_space<gm>>) outs(%a : memref<2x64xf32, strided<[?, 1]>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<2x64xf32, #hivm.address_space<gm>>) outs(%b : memref<2x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<2x64xf32, #hivm.address_space<gm>>) outs(%c : memref<2x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// Row 2 at stride 1 aliases row 1 at stride 2 in the next iteration.
module {
  // CHECK-LABEL: func.func @changing_parent_stride
  func.func @changing_parent_stride(%src: memref<1x64xf32, #hivm.address_space<gm>>, %dst: memref<1x64xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    // CHECK: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    // CHECK: scf.for
    scf.for %i = %c0 to %c4 step %c1 {
      %addr = arith.constant 0 : i64
      %k = arith.addi %i, %c1 : index
      %ub = hivm.hir.pointer_cast(%addr) : memref<64x64xf32, #hivm.address_space<ub>>
      %tile = memref.subview %ub[%c0, 0] [3, 64] [%k, 1] : memref<64x64xf32, #hivm.address_space<ub>> to memref<3x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
      %other = memref.subview %ub[%c0, 0] [3, 64] [%k, 1] : memref<64x64xf32, #hivm.address_space<ub>> to memref<3x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
      %later = memref.subview %tile[2, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
      %now = memref.subview %other[1, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
      // CHECK: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : memref<1x64xf32, #hivm.address_space<gm>>) outs(%later : memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID[[EVENT:[0-9]+]]>]
      // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <EVENT_ID[[EVENT]]>]
      // CHECK-NEXT: hivm.hir.store
      hivm.hir.store ins(%now : memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>) outs(%dst : memref<1x64xf32, #hivm.address_space<gm>>)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    }
    // CHECK-NEXT: }
    // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, <EVENT_ID0>]
    return
  }
}

// -----

// Changing the leading dimension leaves the row stride unchanged.
module {
  // CHECK-LABEL: func.func @changing_height
  func.func @changing_height(%addr: i64, %cols: index, %src: memref<1x64xf32, #hivm.address_space<gm>>, %dst: memref<1x64xf32, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      %rows = arith.addi %i, %c4 : index
      %ub = hivm.hir.pointer_cast(%addr)[%rows, %cols] : memref<?x?xf32, #hivm.address_space<ub>>
      %tile = memref.subview %ub[%c0, 0] [3, 64] [1, 1] : memref<?x?xf32, #hivm.address_space<ub>> to memref<3x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
      %later = memref.subview %tile[2, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
      %now = memref.subview %tile[1, 0] [1, 64] [1, 1] : memref<3x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<1x64xf32, #hivm.address_space<gm>>) outs(%later : memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
      hivm.hir.store ins(%now : memref<1x64xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>) outs(%dst : memref<1x64xf32, #hivm.address_space<gm>>)
    }
    // CHECK-NOT: _flag
    // CHECK: return
    return
  }
}

// -----

// Seven rows in 24 force s <= 3, while 2 + 2*t is at least 4.
module {
  // CHECK-LABEL: func.func @limited_parent_step
  func.func @limited_parent_step(%a: memref<1x16xf32, #hivm.address_space<gm>>, %b: memref<1x16xf32, #hivm.address_space<gm>>, %s: index, %t: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<24x16xf32, #hivm.address_space<ub>>
    %a0 = memref.subview %ub[0, 0] [7, 16] [%s, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<7x16xf32, strided<[?, 1], offset: 0>, #hivm.address_space<ub>>
    %a1 = memref.subview %a0[1, 0] [1, 16] [1, 1] : memref<7x16xf32, strided<[?, 1], offset: 0>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%a : memref<1x16xf32, #hivm.address_space<gm>>) outs(%a1 : memref<1x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
    %b0 = memref.subview %ub[2, 0] [7, 16] [%t, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<7x16xf32, strided<[?, 1], offset: 32>, #hivm.address_space<ub>>
    %b1 = memref.subview %b0[2, 0] [1, 16] [1, 1] : memref<7x16xf32, strided<[?, 1], offset: 32>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%b : memref<1x16xf32, #hivm.address_space<gm>>) outs(%b1 : memref<1x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// At s = 3 and t = 1 both loads write row 3.
module {
  // CHECK-LABEL: func.func @limited_parent_endpoint
  func.func @limited_parent_endpoint(%a: memref<1x16xf32, #hivm.address_space<gm>>, %b: memref<1x16xf32, #hivm.address_space<gm>>, %s: index, %t: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<24x16xf32, #hivm.address_space<ub>>
    %a0 = memref.subview %ub[0, 0] [7, 16] [%s, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<7x16xf32, strided<[?, 1], offset: 0>, #hivm.address_space<ub>>
    %a1 = memref.subview %a0[1, 0] [1, 16] [1, 1] : memref<7x16xf32, strided<[?, 1], offset: 0>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%a : memref<1x16xf32, #hivm.address_space<gm>>) outs(%a1 : memref<1x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
    %b0 = memref.subview %ub[1, 0] [7, 16] [%t, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<7x16xf32, strided<[?, 1], offset: 16>, #hivm.address_space<ub>>
    %b1 = memref.subview %b0[2, 0] [1, 16] [1, 1] : memref<7x16xf32, strided<[?, 1], offset: 16>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%b : memref<1x16xf32, #hivm.address_space<gm>>) outs(%b1 : memref<1x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// The six following rows need 18 positions, so x cannot exceed 5.
module {
  // CHECK-LABEL: func.func @limited_parent_start
  func.func @limited_parent_start(%a: memref<1x16xf32, #hivm.address_space<gm>>, %b: memref<1x16xf32, #hivm.address_space<gm>>, %x: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<24x16xf32, #hivm.address_space<ub>>
    %a0 = memref.subview %ub[%x, 0] [7, 16] [3, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<7x16xf32, strided<[48, 1], offset: ?>, #hivm.address_space<ub>>
    %a1 = memref.subview %a0[0, 0] [1, 16] [1, 1] : memref<7x16xf32, strided<[48, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[48, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%a : memref<1x16xf32, #hivm.address_space<gm>>) outs(%a1 : memref<1x16xf32, strided<[48, 1], offset: ?>, #hivm.address_space<ub>>)
    %b0 = memref.subview %ub[6, 0] [1, 16] [1, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<1x16xf32, strided<[16, 1], offset: 96>, #hivm.address_space<ub>>
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%b : memref<1x16xf32, #hivm.address_space<gm>>) outs(%b0 : memref<1x16xf32, strided<[16, 1], offset: 96>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// After subtracting x, the first load starts at 2*x and advances by 3. It skips 1.
module {
  // CHECK-LABEL: func.func @first_displacement
  func.func @first_displacement(%a: memref<3x16xf32, #hivm.address_space<gm>>, %b: memref<1x16xf32, #hivm.address_space<gm>>, %x: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<24x16xf32, #hivm.address_space<ub>>
    %a0 = memref.subview %ub[0, 0] [7, 16] [3, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<7x16xf32, strided<[48, 1], offset: 0>, #hivm.address_space<ub>>
    %a1 = memref.subview %a0[%x, 0] [3, 16] [1, 1] : memref<7x16xf32, strided<[48, 1], offset: 0>, #hivm.address_space<ub>> to memref<3x16xf32, strided<[48, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%a : memref<3x16xf32, #hivm.address_space<gm>>) outs(%a1 : memref<3x16xf32, strided<[48, 1], offset: ?>, #hivm.address_space<ub>>)
    %b0 = memref.subview %ub[1, 0] [7, 16] [1, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<7x16xf32, strided<[16, 1], offset: 16>, #hivm.address_space<ub>>
    %b1 = memref.subview %b0[%x, 0] [1, 16] [1, 1] : memref<7x16xf32, strided<[16, 1], offset: 16>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%b : memref<1x16xf32, #hivm.address_space<gm>>) outs(%b1 : memref<1x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// At x = 2 and s = -1, the second row of the first load and the other load both reach row 3.
module {
  // CHECK-LABEL: func.func @signed_displacement
  func.func @signed_displacement(%a: memref<3x16xf32, #hivm.address_space<gm>>, %b: memref<1x16xf32, #hivm.address_space<gm>>, %x: index, %s: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<24x16xf32, #hivm.address_space<ub>>
    %a0 = memref.subview %ub[0, 0] [7, 16] [3, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<7x16xf32, strided<[48, 1], offset: 0>, #hivm.address_space<ub>>
    %a1 = memref.subview %a0[%x, 0] [3, 16] [%s, 1] : memref<7x16xf32, strided<[48, 1], offset: 0>, #hivm.address_space<ub>> to memref<3x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%a : memref<3x16xf32, #hivm.address_space<gm>>) outs(%a1 : memref<3x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
    %b0 = memref.subview %ub[1, 0] [7, 16] [1, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<7x16xf32, strided<[16, 1], offset: 16>, #hivm.address_space<ub>>
    %b1 = memref.subview %b0[%x, 0] [1, 16] [1, 1] : memref<7x16xf32, strided<[16, 1], offset: 16>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%b : memref<1x16xf32, #hivm.address_space<gm>>) outs(%b1 : memref<1x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// At x = 1 the first row 3*x equals x + 2.
module {
  // CHECK-LABEL: func.func @first_displacement_endpoint
  func.func @first_displacement_endpoint(%a: memref<3x16xf32, #hivm.address_space<gm>>, %b: memref<1x16xf32, #hivm.address_space<gm>>, %x: index, %s: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<24x16xf32, #hivm.address_space<ub>>
    %a0 = memref.subview %ub[0, 0] [7, 16] [3, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<7x16xf32, strided<[48, 1], offset: 0>, #hivm.address_space<ub>>
    %a1 = memref.subview %a0[%x, 0] [3, 16] [%s, 1] : memref<7x16xf32, strided<[48, 1], offset: 0>, #hivm.address_space<ub>> to memref<3x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%a : memref<3x16xf32, #hivm.address_space<gm>>) outs(%a1 : memref<3x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
    %b0 = memref.subview %ub[2, 0] [7, 16] [1, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<7x16xf32, strided<[16, 1], offset: 32>, #hivm.address_space<ub>>
    %b1 = memref.subview %b0[%x, 0] [1, 16] [1, 1] : memref<7x16xf32, strided<[16, 1], offset: 32>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%b : memref<1x16xf32, #hivm.address_space<gm>>) outs(%b1 : memref<1x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// At x = 0 and s = 2 the second row reaches 2.
module {
  // CHECK-LABEL: func.func @dynamic_leaf_overlap
  func.func @dynamic_leaf_overlap(%a: memref<3x16xf32, #hivm.address_space<gm>>, %b: memref<1x16xf32, #hivm.address_space<gm>>, %x: index, %s: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<24x16xf32, #hivm.address_space<ub>>
    %a0 = memref.subview %ub[0, 0] [7, 16] [1, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<7x16xf32, strided<[16, 1], offset: 0>, #hivm.address_space<ub>>
    %a1 = memref.subview %a0[%x, 0] [3, 16] [%s, 1] : memref<7x16xf32, strided<[16, 1], offset: 0>, #hivm.address_space<ub>> to memref<3x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%a : memref<3x16xf32, #hivm.address_space<gm>>) outs(%a1 : memref<3x16xf32, strided<[?, 1], offset: ?>, #hivm.address_space<ub>>)
    %b0 = memref.subview %ub[2, 0] [7, 16] [1, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<7x16xf32, strided<[16, 1], offset: 32>, #hivm.address_space<ub>>
    %b1 = memref.subview %b0[%x, 0] [1, 16] [1, 1] : memref<7x16xf32, strided<[16, 1], offset: 32>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%b : memref<1x16xf32, #hivm.address_space<gm>>) outs(%b1 : memref<1x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// Keep the known parent step so the starts 10 + 3*x and 3*x cancel to a gap of 10.
module {
  // CHECK-LABEL: func.func @singleton_parent_step
  func.func @singleton_parent_step(%a: memref<1x16xf32, #hivm.address_space<gm>>, %b: memref<2x16xf32, #hivm.address_space<gm>>, %x: index) {
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<24x16xf32, #hivm.address_space<ub>>
    %a0 = memref.subview %ub[10, 0] [14, 16] [1, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<14x16xf32, strided<[16, 1], offset: 160>, #hivm.address_space<ub>>
    %a1 = memref.subview %a0[%x, 0] [1, 16] [2, 1] : memref<14x16xf32, strided<[16, 1], offset: 160>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<ub>>
    %a2 = memref.subview %a1[%x, 0] [1, 16] [1, 1] : memref<1x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<ub>> to memref<1x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%a : memref<1x16xf32, #hivm.address_space<gm>>) outs(%a2 : memref<1x16xf32, strided<[32, 1], offset: ?>, #hivm.address_space<ub>>)
    %b0 = memref.subview %ub[0, 0] [5, 16] [3, 1] : memref<24x16xf32, #hivm.address_space<ub>> to memref<5x16xf32, strided<[48, 1], offset: 0>, #hivm.address_space<ub>>
    %b1 = memref.subview %b0[%x, 0] [2, 16] [3, 1] : memref<5x16xf32, strided<[48, 1], offset: 0>, #hivm.address_space<ub>> to memref<2x16xf32, strided<[144, 1], offset: ?>, #hivm.address_space<ub>>
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%b : memref<2x16xf32, #hivm.address_space<gm>>) outs(%b1 : memref<2x16xf32, strided<[144, 1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// The cast forgets the offset. The second nested write and the direct
// write still target the same elements of the root.
module {
  // CHECK-LABEL: func.func @nested_alloc_cast
  func.func @nested_alloc_cast(%src: memref<64xf32, #hivm.address_space<gm>>) {
    %ub = memref.alloc() : memref<256xf32, #hivm.address_space<ub>>
    %tile = memref.subview %ub[64] [128] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<128xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>
    %cast = memref.cast %tile : memref<128xf32, strided<[1], offset: 64>, #hivm.address_space<ub>> to memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %left = memref.subview %cast[0] [64] [1] : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %right = memref.subview %cast[64] [64] [1] : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %direct = memref.subview %ub[128] [64] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: 128>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%left : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%right : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%direct : memref<64xf32, strided<[1], offset: 128>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// The cast forgets the offset. The second nested write and the direct
// write still target the same elements of the root.
module {
  // CHECK-LABEL: func.func @nested_argument_cast
  func.func @nested_argument_cast(%src: memref<64xf32, #hivm.address_space<gm>>, %ub: memref<256xf32, #hivm.address_space<ub>>) {
    %tile = memref.subview %ub[64] [128] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<128xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>
    %cast = memref.cast %tile : memref<128xf32, strided<[1], offset: 64>, #hivm.address_space<ub>> to memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %left = memref.subview %cast[0] [64] [1] : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %right = memref.subview %cast[64] [64] [1] : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %direct = memref.subview %ub[128] [64] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: 128>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%left : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%right : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%direct : memref<64xf32, strided<[1], offset: 128>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// The cast forgets the offset. The second nested write and the direct
// write still target the same elements of the root.
module {
  // CHECK-LABEL: func.func @nested_pointer_cast
  func.func @nested_pointer_cast(%src: memref<64xf32, #hivm.address_space<gm>>) {
    %zero = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%zero) : memref<256xf32, #hivm.address_space<ub>>
    %tile = memref.subview %ub[64] [128] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<128xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>
    %cast = memref.cast %tile : memref<128xf32, strided<[1], offset: 64>, #hivm.address_space<ub>> to memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %left = memref.subview %cast[0] [64] [1] : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %right = memref.subview %cast[64] [64] [1] : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %direct = memref.subview %ub[128] [64] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: 128>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%left : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%right : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%direct : memref<64xf32, strided<[1], offset: 128>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// The callee reads [128, 192), but the call covers its entire argument.
// Keep the dependency on a write to [64, 128).
module {
  func.func private @read_slice(%arg: memref<256xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %slice = memref.subview %arg[128] [64] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: 128>, #hivm.address_space<ub>>
    %v = memref.load %slice[%c0] : memref<64xf32, strided<[1], offset: 128>, #hivm.address_space<ub>>
    return
  }
  // CHECK-LABEL: func.func @nested_callee
  func.func @nested_callee(%src: memref<64xf32, #hivm.address_space<gm>>) {
    %ub = memref.alloc() : memref<256xf32, #hivm.address_space<ub>>
    %direct = memref.subview %ub[64] [64] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%direct : memref<64xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID[[ID:[0-9]+]]>
    // CHECK: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID[[ID]]>
    // CHECK: call @read_slice
    call @read_slice(%ub) : (memref<256xf32, #hivm.address_space<ub>>) -> ()
    return
  }
}

// -----

// The workspace offset is shared by both views.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @nested_workspace
  func.func @nested_workspace(%arg: memref<16xf32, #hivm.address_space<ub>>, %ws: memref<?xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<workspace>}) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c0 = arith.constant 0 : index
    %root = memref_ext.alloc_workspace() from %ws offset = [%c0] : from memref<?xi8, #hivm.address_space<gm>> to memref<64xf32, #hivm.address_space<gm>>
    %tile0 = memref.subview %root[0] [32] [1] : memref<64xf32, #hivm.address_space<gm>> to memref<32xf32, strided<[1]>, #hivm.address_space<gm>>
    %v0 = memref.subview %tile0[0] [16] [1] : memref<32xf32, strided<[1]>, #hivm.address_space<gm>> to memref<16xf32, strided<[1]>, #hivm.address_space<gm>>
    // CHECK: hivm.hir.store
    hivm.hir.store ins(%arg : memref<16xf32, #hivm.address_space<ub>>) outs(%v0 : memref<16xf32, strided<[1]>, #hivm.address_space<gm>>)
    %tile1 = memref.subview %root[32] [32] [1] : memref<64xf32, #hivm.address_space<gm>> to memref<32xf32, strided<[1], offset: 32>, #hivm.address_space<gm>>
    %v1 = memref.subview %tile1[0] [16] [1] : memref<32xf32, strided<[1], offset: 32>, #hivm.address_space<gm>> to memref<16xf32, strided<[1], offset: 32>, #hivm.address_space<gm>>
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE3>]
    // CHECK: hivm.hir.store
    hivm.hir.store ins(%arg : memref<16xf32, #hivm.address_space<ub>>) outs(%v1 : memref<16xf32, strided<[1], offset: 32>, #hivm.address_space<gm>>)
    %tile2 = memref.subview %root[8] [32] [1] : memref<64xf32, #hivm.address_space<gm>> to memref<32xf32, strided<[1], offset: 8>, #hivm.address_space<gm>>
    %v2 = memref.subview %tile2[0] [16] [1] : memref<32xf32, strided<[1], offset: 8>, #hivm.address_space<gm>> to memref<16xf32, strided<[1], offset: 8>, #hivm.address_space<gm>>
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE3>]
    // CHECK: hivm.hir.store
    hivm.hir.store ins(%arg : memref<16xf32, #hivm.address_space<ub>>) outs(%v2 : memref<16xf32, strided<[1], offset: 8>, #hivm.address_space<gm>>)
    return
  }
}

// -----

// A TCB binding retains the full pool range even for disjoint slices.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @nested_pool
  func.func @nested_pool(%arg: memref<16xf32, #hivm.address_space<gm>>, %meta: memref<44xi32, #hivm.address_space<ssbuf>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %zero = arith.constant 0 : i64
    %pool = hivm.hir.pointer_cast(%zero) : memref<4096xi8, #hivm.address_space<ub>>
    %addr, %id = hivm.hir.experimental.tcb_pool_get %meta, %pool {segment = 0 : i32} : memref<44xi32, #hivm.address_space<ssbuf>>, memref<4096xi8, #hivm.address_space<ub>> -> (i64, i32)
    %root = hivm.hir.pointer_cast(%addr) : memref<64xf32, #hivm.address_space<ub>>
    %tile0 = memref.subview %root[0] [32] [1] : memref<64xf32, #hivm.address_space<ub>> to memref<32xf32, strided<[1]>, #hivm.address_space<ub>>
    %v0 = memref.subview %tile0[0] [16] [1] : memref<32xf32, strided<[1]>, #hivm.address_space<ub>> to memref<16xf32, strided<[1]>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%arg : memref<16xf32, #hivm.address_space<gm>>) outs(%v0 : memref<16xf32, strided<[1]>, #hivm.address_space<ub>>)
    %tile1 = memref.subview %root[32] [32] [1] : memref<64xf32, #hivm.address_space<ub>> to memref<32xf32, strided<[1], offset: 32>, #hivm.address_space<ub>>
    %v1 = memref.subview %tile1[0] [16] [1] : memref<32xf32, strided<[1], offset: 32>, #hivm.address_space<ub>> to memref<16xf32, strided<[1], offset: 32>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%arg : memref<16xf32, #hivm.address_space<gm>>) outs(%v1 : memref<16xf32, strided<[1], offset: 32>, #hivm.address_space<ub>>)
    %tile2 = memref.subview %root[8] [32] [1] : memref<64xf32, #hivm.address_space<ub>> to memref<32xf32, strided<[1], offset: 8>, #hivm.address_space<ub>>
    %v2 = memref.subview %tile2[0] [16] [1] : memref<32xf32, strided<[1], offset: 8>, #hivm.address_space<ub>> to memref<16xf32, strided<[1], offset: 8>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%arg : memref<16xf32, #hivm.address_space<gm>>) outs(%v2 : memref<16xf32, strided<[1], offset: 8>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// Explicit slots retain full-table ordering. Ready must follow all writes.
// CHECK-LABEL: func.func @nested_slot
func.func @nested_slot(%src: memref<16x16xf16, #hivm.address_space<gm>>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c16 = arith.constant 16 : index
  %a0 = arith.constant 0 : i64
  %a1 = arith.constant 1024 : i64
  %true = arith.constant true
  %out = hivm.hir.pointer_cast(%a0) : memref<1x1x16x16xf32, #hivm.address_space<cc>>
  scf.for %i = %c0 to %c2 step %c1 {
    %root = hivm.hir.pointer_cast(%a0, %a1) {hivm.experimental_buffer_slots} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
    %w = hivm.hir.experimental.pool_slot %root[%i] : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
    %tile = memref.subview %w[0, 0, 0, 0] [2, 1, 16, 16] [1, 1, 1, 1] : memref<2x1x16x16xf16, #hivm.address_space<cbuf>> to memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
    %v0 = memref.subview %tile[0, 0, 0, 0] [1, 1, 16, 16] [1, 1, 1, 1] : memref<2x1x16x16xf16, #hivm.address_space<cbuf>> to memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
    // CHECK: hivm.hir.nd2nz
    hivm.hir.nd2nz ins(%src : memref<16x16xf16, #hivm.address_space<gm>>) outs(%v0 : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>)
    %v1 = memref.subview %tile[1, 0, 0, 0] [1, 1, 16, 16] [1, 1, 1, 1] : memref<2x1x16x16xf16, #hivm.address_space<cbuf>> to memref<1x1x16x16xf16, strided<[256, 256, 16, 1], offset: 256>, #hivm.address_space<cbuf>>
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.nd2nz
    hivm.hir.nd2nz ins(%src : memref<16x16xf16, #hivm.address_space<gm>>) outs(%v1 : memref<1x1x16x16xf16, strided<[256, 256, 16, 1], offset: 256>, #hivm.address_space<cbuf>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.nd2nz
    hivm.hir.nd2nz ins(%src : memref<16x16xf16, #hivm.address_space<gm>>) outs(%v1 : memref<1x1x16x16xf16, strided<[256, 256, 16, 1], offset: 256>, #hivm.address_space<cbuf>>)
    // CHECK: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>,
    annotation.mark %w {hivm.experimental_pool_ready} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
    %r = hivm.hir.experimental.pool_slot %root[%i] : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
    %read = memref.subview %r[0, 0, 0, 0] [1, 1, 16, 16] [1, 1, 1, 1] : memref<2x1x16x16xf16, #hivm.address_space<cbuf>> to memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
    hivm.hir.mmadL1 ins(%read, %read, %true, %c16, %c16, %c16 : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>, memref<1x1x16x16xf16, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%out : memref<1x1x16x16xf32, #hivm.address_space<cc>>)
    annotation.mark %r {hivm.experimental_pool_release} : memref<2x1x16x16xf16, #hivm.address_space<cbuf>>
  }
  return
}

// -----

// The selected slice is disjoint on both possible allocations.
module {
  // CHECK-LABEL: func.func @selected_sources_disjoint
  func.func @selected_sources_disjoint(%src: memref<64xf32, #hivm.address_space<gm>>, %cond: i1) {
    %ub = memref.alloc() : memref<256xf32, #hivm.address_space<ub>>
    %other = memref.alloc() : memref<256xf32, #hivm.address_space<ub>>
    %startA = arith.constant 0 : index
    %startB = arith.constant 0 : index
    %startD = arith.constant 0 : index
    %a = memref.subview %ub[%startA] [128] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %b = memref.subview %other[%startB] [128] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %selected = arith.select %cond, %a, %b : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %direct = memref.subview %ub[%startD] [64] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%direct : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
    %slice = memref.subview %selected[64] [64] [1] : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%slice : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// Both paths reach the same allocation. Only the second path overlaps.
module {
  // CHECK-LABEL: func.func @selected_second_overlap
  func.func @selected_second_overlap(%src: memref<64xf32, #hivm.address_space<gm>>, %cond: i1) {
    %ub = memref.alloc() : memref<256xf32, #hivm.address_space<ub>>
    %startA = arith.constant 0 : index
    %startB = arith.constant 128 : index
    %startD = arith.constant 192 : index
    %a = memref.subview %ub[%startA] [128] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %b = memref.subview %ub[%startB] [128] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %selected = arith.select %cond, %a, %b : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %direct = memref.subview %ub[%startD] [64] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%direct : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
    %slice = memref.subview %selected[64] [64] [1] : memref<128xf32, strided<[1], offset: ?>, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%slice : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// A step of -1 reaches row 5 from row 6.
module {
  // CHECK-LABEL: func.func @signed_parent_step
  func.func @signed_parent_step(%src: memref<16xf32, #hivm.address_space<gm>>, %src2: memref<16xf32, #hivm.address_space<gm>>, %pred: i1) {
    %minus = arith.constant -1 : index
    %plus = arith.constant 1 : index
    %s = arith.select %pred, %minus, %plus : index
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<16x16xf32, #hivm.address_space<ub>>
    %parent = memref.subview %ub[6, 0] [3, 16] [%s, 1] : memref<16x16xf32, #hivm.address_space<ub>> to memref<3x16xf32, strided<[?, 1], offset: 96>, #hivm.address_space<ub>>
    %a = memref.subview %parent[1, 0] [1, 16] [1, 1] : memref<3x16xf32, strided<[?, 1], offset: 96>, #hivm.address_space<ub>> to memref<16xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    %b = memref.subview %ub[5, 0] [1, 16] [1, 1] : memref<16x16xf32, #hivm.address_space<ub>> to memref<16xf32, strided<[1], offset: 80>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<16xf32, #hivm.address_space<gm>>) outs(%a : memref<16xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK-NEXT: hivm.hir.load
    hivm.hir.load ins(%src2 : memref<16xf32, #hivm.address_space<gm>>) outs(%b : memref<16xf32, strided<[1], offset: 80>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// A step of -1 reaches row 5 from row 6.
module {
  // CHECK-LABEL: func.func @signed_leaf_step
  func.func @signed_leaf_step(%src: memref<3x16xf32, #hivm.address_space<gm>>, %src2: memref<16xf32, #hivm.address_space<gm>>, %pred: i1) {
    %minus = arith.constant -1 : index
    %plus = arith.constant 1 : index
    %s = arith.select %pred, %minus, %plus : index
    %addr = arith.constant 0 : i64
    %ub = hivm.hir.pointer_cast(%addr) : memref<16x16xf32, #hivm.address_space<ub>>
    %parent = memref.subview %ub[6, 0] [3, 16] [%s, 1] : memref<16x16xf32, #hivm.address_space<ub>> to memref<3x16xf32, strided<[?, 1], offset: 96>, #hivm.address_space<ub>>
    %b = memref.subview %ub[5, 0] [1, 16] [1, 1] : memref<16x16xf32, #hivm.address_space<ub>> to memref<16xf32, strided<[1], offset: 80>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<3x16xf32, #hivm.address_space<gm>>) outs(%parent : memref<3x16xf32, strided<[?, 1], offset: 96>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK-NEXT: hivm.hir.load
    hivm.hir.load ins(%src2 : memref<16xf32, #hivm.address_space<gm>>) outs(%b : memref<16xf32, strided<[1], offset: 80>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// The row lies inside [128, 256). Its row index cannot be composed with
// the flat parent offset. Only the parent bounds survive the expansion.
module {
  // CHECK-LABEL: func.func @restart_after_expand
  func.func @restart_after_expand(%src: memref<64xf32, #hivm.address_space<gm>>) {
    %ub = memref.alloc() : memref<256xf32, #hivm.address_space<ub>>
    %parent = memref.subview %ub[128] [128] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<128xf32, strided<[1], offset: 128>, #hivm.address_space<ub>>
    %rows = memref.expand_shape %parent [[0, 1]] output_shape [2, 64] : memref<128xf32, strided<[1], offset: 128>, #hivm.address_space<ub>> into memref<2x64xf32, strided<[64, 1], offset: 128>, #hivm.address_space<ub>>
    %row = memref.subview %rows[1, 0] [1, 64] [1, 1] : memref<2x64xf32, strided<[64, 1], offset: 128>, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: 192>, #hivm.address_space<ub>>
    %before = memref.subview %ub[64] [64] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>
    %same = memref.subview %ub[192] [64] [1] : memref<256xf32, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: 192>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%before : memref<64xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%row : memref<64xf32, strided<[1], offset: 192>, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK-NEXT: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%same : memref<64xf32, strided<[1], offset: 192>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// A transpose and a collapse before the first subview still leave the
// flattened buffer inside the second row.
module {
  // CHECK-LABEL: func.func @restart_before_first_subview
  func.func @restart_before_first_subview(%src: memref<64xf32, #hivm.address_space<gm>>) {
    %ub = memref.alloc() : memref<2x64xf32, #hivm.address_space<ub>>
    %first = memref.subview %ub[0, 0] [1, 64] [1, 1] : memref<2x64xf32, #hivm.address_space<ub>> to memref<64xf32, strided<[1]>, #hivm.address_space<ub>>
    %second = memref.subview %ub[1, 0] [1, 64] [1, 1] : memref<2x64xf32, #hivm.address_space<ub>> to memref<1x64xf32, strided<[64, 1], offset: 64>, #hivm.address_space<ub>>
    %column = memref.transpose %second (i, j) -> (j, i) : memref<1x64xf32, strided<[64, 1], offset: 64>, #hivm.address_space<ub>> to memref<64x1xf32, strided<[1, 64], offset: 64>, #hivm.address_space<ub>>
    %flat = memref.collapse_shape %column [[0, 1]] : memref<64x1xf32, strided<[1, 64], offset: 64>, #hivm.address_space<ub>> into memref<64xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%first : memref<64xf32, strided<[1]>, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%flat : memref<64xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>)
    return
  }
}

// -----

module {
  // CHECK-LABEL: func.func @restart_after_reshape
  func.func @restart_after_reshape(%shape: memref<1xindex>, %src: memref<64xf32, #hivm.address_space<gm>>) {
    %ub = memref.alloc() : memref<2x64xf32, #hivm.address_space<ub>>
    %first = memref.subview %ub[0, 0] [1, 64] [1, 1] : memref<2x64xf32, #hivm.address_space<ub>> to memref<64xf32, strided<[1]>, #hivm.address_space<ub>>
    %second = memref.subview %ub[1, 0] [1, 64] [1, 1] : memref<2x64xf32, #hivm.address_space<ub>> to memref<1x64xf32, strided<[64, 1], offset: 64>, #hivm.address_space<ub>>
    %dense = memref.cast %first : memref<64xf32, strided<[1]>, #hivm.address_space<ub>> to memref<64xf32, #hivm.address_space<ub>>
    %flat = memref.reshape %dense(%shape) : (memref<64xf32, #hivm.address_space<ub>>, memref<1xindex>) -> memref<64xf32, #hivm.address_space<ub>>
    %other = memref.collapse_shape %second [[0, 1]] : memref<1x64xf32, strided<[64, 1], offset: 64>, #hivm.address_space<ub>> into memref<64xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%flat : memref<64xf32, #hivm.address_space<ub>>)
    // CHECK-NOT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%other : memref<64xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>)
    return
  }
}

// -----

// The callee can replace the caller's offset of 128 with 64. Both reads
// and writes through that alias overlap the first slice.
!slice = memref<64xf32, strided<[1], offset: 128>, #hivm.address_space<ub>>
!first = memref<64xf32, strided<[1], offset: 64>, #hivm.address_space<ub>>
!buffer = memref<256xf32, #hivm.address_space<ub>>
!global = memref<64xf32, #hivm.address_space<gm>>
module {
  // The same operand is passed twice. Direct reads before and after the
  // rebased read must not hide the access outside the caller's slice.
  func.func private @read_rebased(%arg: !slice, %other: !slice) attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %before = memref.load %other[%c0] : !slice
    %alias = memref.reinterpret_cast %arg to offset: [64], sizes: [64], strides: [1] : !slice to !first
    %v = memref.load %alias[%c0] : !first
    %after = memref.load %other[%c0] : !slice
    return
  }

  func.func private @write_rebased(%arg: !slice) attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %f = arith.constant 1.0 : f32
    %alias = memref.reinterpret_cast %arg to offset: [64], sizes: [64], strides: [1] : !slice to !first
    memref.store %f, %alias[%c0] : !first
    return
  }

  func.func private @read_direct(%arg: !slice) attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %v = memref.load %arg[%c0] : !slice
    return
  }

  // CHECK-LABEL: func.func @callee_rebased_read
  func.func @callee_rebased_read(%src: !global) {
    %ub = memref.alloc() : !buffer
    %first = memref.subview %ub[64] [64] [1] : !buffer to !first
    %second = memref.subview %ub[128] [64] [1] : !buffer to !slice
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : !global) outs(%first : !first)
    // CHECK: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID[[READ:[0-9]+]]>
    // CHECK: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID[[READ]]>
    // CHECK: call @read_rebased
    call @read_rebased(%second, %second) : (!slice, !slice) -> ()
    return
  }

  // CHECK-LABEL: func.func @callee_rebased_write
  func.func @callee_rebased_write(%dst: !global) {
    %ub = memref.alloc() : !buffer
    %first = memref.subview %ub[64] [64] [1] : !buffer to !first
    %second = memref.subview %ub[128] [64] [1] : !buffer to !slice
    // CHECK: call @write_rebased
    call @write_rebased(%second) : (!slice) -> ()
    // CHECK: hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID[[WRITE:[0-9]+]]>
    // CHECK: hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID[[WRITE]]>
    // CHECK: hivm.hir.store
    hivm.hir.store ins(%first : !first) outs(%dst : !global)
    return
  }

  // A direct read stays within the disjoint second slice.
  // CHECK-LABEL: func.func @callee_bounds
  func.func @callee_bounds(%src: !global) {
    %ub = memref.alloc() : !buffer
    %first = memref.subview %ub[64] [64] [1] : !buffer to !first
    %second = memref.subview %ub[128] [64] [1] : !buffer to !slice
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : !global) outs(%first : !first)
    // CHECK-NOT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>
    // CHECK-NOT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>
    // CHECK: call @read_direct
    call @read_direct(%second) : (!slice) -> ()
    return
  }
}

// -----

!ub = memref<64xf32, #hivm.address_space<ub>>
!gm = memref<64xf32, #hivm.address_space<gm>>
module {
  // Both edges reach the same block. Only the second forwards the loaded buffer.
  func.func private @read_forwarded(%other: !ub, %arg: !ub, %cond: i1) attributes {hivm.vector_function} {
    cf.cond_br %cond, ^next(%other : !ub), ^next(%arg : !ub)
  ^next(%incoming: !ub):
    cf.br ^read(%incoming : !ub)
  ^read(%buffer: !ub):
    %zero = arith.constant 0 : index
    %v = memref.load %buffer[%zero] : !ub
    return
  }

  // CHECK-LABEL: func.func @callee_forwarded_read
  func.func @callee_forwarded_read(%src: !gm, %cond: i1) {
    %other = memref.alloc() : !ub
    %buffer = memref.alloc() : !ub
    // CHECK: hivm.hir.load
    hivm.hir.load ins(%src : !gm) outs(%buffer : !ub)
    // CHECK: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID[[FWD:[0-9]+]]>
    // CHECK: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID[[FWD]]>
    // CHECK: call @read_forwarded
    call @read_forwarded(%other, %buffer, %cond) : (!ub, !ub, i1) -> ()
    return
  }
}
