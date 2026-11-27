// RUN: bishengir-opt "-hivm-graph-sync-solver=solver-version=v1" -split-input-file %s | FileCheck %s
// RUN: bishengir-opt "-hivm-graph-sync-solver=solver-version=v2" -split-input-file %s | FileCheck %s
// clang-format off

// The sync pass is authoritative for slot identity. Two records are written:
// an `annotation.mark` on a multi-buffered cast names the id whose counter the
// uses of that cast in this block and in its nested blocks follow, and the
// counter of that block lists the ids it serves. The mark speaks about the
// uses, not about where the counter lives.
//
// Safety, without reading the flags of the handshake that protects a buffer:
//   A stage is one slice of the loop body, so an entry into it performs one
//   iteration's worth of work on the buffers it holds -> a counter advancing
//   once per entry advances once per rotation of those buffers.
//   A conflict GSS believes crosses stages keeps its sync at the loop body
//   holding both, which is stronger than either stage's own sync, so the
//   per-stage counter cannot weaken a real cross-stage dependence.

// Each sibling guard rotates the slots it uses on its own counter, so the flag
// inside it reads the guard's rotation and not the loop's.
module {
// CHECK-LABEL: func.func @sibling_guards_get_own_ids
// CHECK:         scf.for
// CHECK:           scf.if
// CHECK:             %[[C0:.*]] = hivm.hir.multi_buffer_counter {hivm.multibuffer_ids = array<i64: 0, 1>} -> i64
// CHECK:             %[[R0:.*]] = arith.remui %[[C0]], {{.*}} : i64
// CHECK:             %[[S0:.*]] = arith.select {{.*}} : i64
// CHECK:             annotation.mark {{.*}} {hivm.multibuffer_id = 0 : i64} : memref<1xi1, #hivm.address_space<gm>>
// CHECK:             annotation.mark {{.*}} {hivm.multibuffer_id = 1 : i64} : memref<1xi1, #hivm.address_space<ub>>
// CHECK:             hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, %[[S0]]]
// CHECK:           scf.if
// CHECK:             %[[C1:.*]] = hivm.hir.multi_buffer_counter {hivm.multibuffer_ids = array<i64: 2, 3>} -> i64
// CHECK:             %[[R1:.*]] = arith.remui %[[C1]], {{.*}} : i64
// CHECK:             %[[S1:.*]] = arith.select {{.*}} : i64
// CHECK:             annotation.mark {{.*}} {hivm.multibuffer_id = 2 : i64} : memref<1xi1, #hivm.address_space<ub>>
// CHECK:             annotation.mark {{.*}} {hivm.multibuffer_id = 3 : i64} : memref<1xi1, #hivm.address_space<gm>>
// CHECK:             hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_MTE2>, %[[S1]]]
  func.func @sibling_guards_get_own_ids(%cond: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c8 = arith.constant 8 : index
    scf.for %arg0 = %c0 to %c8 step %c1 {
      scf.if %cond {
        %g0 = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<1xi1, #hivm.address_space<gm>>
        %u0 = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<1xi1, #hivm.address_space<ub>>
        annotation.mark %u0 {hivm.multi_buffer = 2 : i32} : memref<1xi1, #hivm.address_space<ub>>
        hivm.hir.load ins(%g0 : memref<1xi1, #hivm.address_space<gm>>) outs(%u0 : memref<1xi1, #hivm.address_space<ub>>)
      } {ssbuffer.if = 3 : i32}
      scf.if %cond {
        %u1 = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<1xi1, #hivm.address_space<ub>>
        %g1 = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<1xi1, #hivm.address_space<gm>>
        annotation.mark %u1 {hivm.multi_buffer = 2 : i32} : memref<1xi1, #hivm.address_space<ub>>
        hivm.hir.store ins(%u1 : memref<1xi1, #hivm.address_space<ub>>) outs(%g1 : memref<1xi1, #hivm.address_space<gm>>)
      } {ssbuffer.if = 4 : i32}
    }
    return
  }
}

// -----

// A buffer used both at loop-body level and inside a guard is tagged only for
// the guard: the tag speaks about the uses in its own block, so the loop-body
// use stays on the loop counter and the guard's use moves to the guard's.
module {
// CHECK-LABEL: func.func @mark_covers_one_block
// CHECK:         scf.for
// CHECK-NOT:       hivm.hir.multi_buffer_counter
// CHECK:           scf.if
// CHECK:             hivm.hir.multi_buffer_counter {hivm.multibuffer_ids = array<i64: 0>} -> i64
// CHECK:             annotation.mark {{.*}} {hivm.multibuffer_id = 0 : i64} : memref<16xf16, #hivm.address_space<ub>>
// CHECK:             hivm.hir.vadd
  func.func @mark_covers_one_block(%cond: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c8 = arith.constant 8 : index
    scf.for %arg0 = %c0 to %c8 step %c1 {
      %g0 = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<16xf16, #hivm.address_space<gm>>
      %u0 = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<16xf16, #hivm.address_space<ub>>
      annotation.mark %u0 {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%g0 : memref<16xf16, #hivm.address_space<gm>>) outs(%u0 : memref<16xf16, #hivm.address_space<ub>>)
      scf.if %cond {
        hivm.hir.vadd ins(%u0, %u0 : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%u0 : memref<16xf16, #hivm.address_space<ub>>)
      } {ssbuffer.if = 3 : i32}
    }
    return
  }
}
// clang-format on
