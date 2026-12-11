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

// A buffer used both at loop-body level and inside a guard keeps one chain: a
// counter of the guard's own would advance only on the entries the guard takes,
// so the index stays on the loop counter that both uses read.
module {
// CHECK-LABEL: func.func @mark_covers_one_block
// CHECK-NOT:     hivm.hir.multi_buffer_counter
// CHECK-NOT:     hivm.multibuffer_id
// CHECK:         return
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
// -----

// A cast defined inside a loop nested under a stage rotates on that loop, not on
// the stage: the loop runs many times per entry into the stage. Nothing in the
// stage reads the loop counter, so the stage keeps the loop's chain.
module {
// CHECK-LABEL: func.func @cast_nested_under_stage
// CHECK-NOT:     hivm.hir.multi_buffer_counter
// CHECK-NOT:     hivm.multibuffer_id
// CHECK:         return
  func.func @cast_nested_under_stage(%cond: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c8 = arith.constant 8 : index
    scf.for %arg0 = %c0 to %c8 step %c1 {
      %outer = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<16xf16, #hivm.address_space<ub>>
      annotation.mark %outer {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
      scf.if %cond {
        hivm.hir.vadd ins(%outer, %outer : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%outer : memref<16xf16, #hivm.address_space<ub>>)
        scf.for %arg1 = %c0 to %c8 step %c1 {
          %inner = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<16xf16, #hivm.address_space<ub>>
          annotation.mark %inner {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
          hivm.hir.vadd ins(%inner, %inner : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%inner : memref<16xf16, #hivm.address_space<ub>>)
        }
      } {ssbuffer.if = 3 : i32}
    }
    return
  }
}
// -----

// The only cast in this stage is defined in a loop nested under it, so nothing
// in the stage rotates at the stage's cadence: the stage keeps no counter and
// writes no record. The nested loop's cast keeps the loop's own rotation.
module {
// CHECK-LABEL: func.func @stage_holds_no_cast
// CHECK:         scf.for
// CHECK-NOT:       hivm.hir.multi_buffer_counter
// CHECK-NOT:       hivm.multibuffer_id
// CHECK:         return
  func.func @stage_holds_no_cast(%cond: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c8 = arith.constant 8 : index
    scf.for %arg0 = %c0 to %c8 step %c1 {
      scf.if %cond {
        scf.for %arg1 = %c0 to %c8 step %c1 {
          %inner = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<16xf16, #hivm.address_space<ub>>
          annotation.mark %inner {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
          hivm.hir.vadd ins(%inner, %inner : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%inner : memref<16xf16, #hivm.address_space<ub>>)
        }
      } {ssbuffer.if = 3 : i32}
    }
    return
  }
}
// -----

// The buffer is filled in the outer loop body and only used inside a stage of
// the loop nested under it: the outer counter rotates once per fill, the stage
// once per inner iteration, so the stage keeps the outer chain and writes no
// record of its own. A record there would name a rotation the stage does not
// own.
module {
// CHECK-LABEL: func.func @stage_under_outer_loop
// CHECK:         scf.for
// CHECK:           hivm.hir.load
// CHECK:           scf.for
// CHECK:             scf.if
// CHECK-NOT:         hivm.hir.multi_buffer_counter
// CHECK-NOT:         hivm.multibuffer_id
// CHECK:               hivm.hir.vadd
// CHECK-NOT:         hivm.hir.multi_buffer_counter
// CHECK-NOT:         hivm.multibuffer_id
// CHECK:         return
  func.func @stage_under_outer_loop(%cond: i1, %gm: memref<16xf16, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c8 = arith.constant 8 : index
    scf.for %arg0 = %c0 to %c8 step %c1 {
      %b = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<16xf16, #hivm.address_space<ub>>
      annotation.mark %b {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%gm : memref<16xf16, #hivm.address_space<gm>>) outs(%b : memref<16xf16, #hivm.address_space<ub>>)
      scf.for %arg1 = %c0 to %c8 step %c1 {
        scf.if %cond {
          hivm.hir.vadd ins(%b, %b : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%b : memref<16xf16, #hivm.address_space<ub>>)
        } {ssbuffer.if = 3 : i32}
      }
    }
    return
  }
}
// -----

// A cast of the loop body used inside a stage is marked multi-buffered but
// records nothing: the stage reads no counter of the loop's, so its index stays
// on the loop counter and no counter is created for it.
module {
// CHECK-LABEL: func.func @cast_in_stage_loop
// CHECK:         annotation.mark {{.*}} {hivm.multi_buffer = 2 : i32}
// CHECK-NOT:     hivm.hir.multi_buffer_counter
// CHECK-NOT:     hivm.multibuffer_id
// CHECK:         return
  func.func @cast_in_stage_loop(%cond: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c8 = arith.constant 8 : index
    scf.for %arg0 = %c0 to %c8 step %c1 {
      %b = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<16xf16, #hivm.address_space<ub>>
      annotation.mark %b {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
      scf.if %cond {
        hivm.hir.vadd ins(%b, %b : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%b : memref<16xf16, #hivm.address_space<ub>>)
      } {ssbuffer.if = 3 : i32}
    }
    return
  }
}
// -----

// A cast nested under a stage with nothing reading the loop counter inside it
// records nothing either; nesting alone does not give a stage a counter.
module {
// CHECK-LABEL: func.func @cast_in_nested_block
// CHECK-NOT:     hivm.hir.multi_buffer_counter
// CHECK-NOT:     hivm.multibuffer_id
// CHECK:         return
  func.func @cast_in_nested_block(%cond: i1, %c2: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c8 = arith.constant 8 : index
    scf.for %arg0 = %c0 to %c8 step %c1 {
      scf.if %cond {
        scf.if %c2 {
          %b = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<16xf16, #hivm.address_space<ub>>
          annotation.mark %b {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
          hivm.hir.vadd ins(%b, %b : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%b : memref<16xf16, #hivm.address_space<ub>>)
        }
      } {ssbuffer.if = 3 : i32}
    }
    return
  }

}

// -----

// The opposite direction: a stage that does read a rotation of the loop's
// counter keeps its own counter even though a cast used inside it could also be
// recorded. Requiring the cast's uses to lie in the stage would drop the ids
// here, and that is the shape every real kernel relies on.
module {
// CHECK-LABEL: func.func @stage_that_reads_a_rotation_keeps_its_counter
// CHECK:         scf.for
// CHECK:           hivm.hir.multi_buffer_counter -> i64
// CHECK:           annotation.mark {{.*}} {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
// CHECK:           scf.if
// CHECK:             hivm.hir.multi_buffer_counter {hivm.multibuffer_ids = array<i64: 0, 1, 2>} -> i64
// CHECK:             annotation.mark {{.*}} {hivm.multibuffer_id = 0 : i64} : memref<16xf16, #hivm.address_space<ub>>
// CHECK:             hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_MTE2>, %{{.*}}]
// CHECK:             hivm.hir.vadd ins(%{{.*}}, %{{.*}} : memref<16xf16, #hivm.address_space<ub>>
  func.func @stage_that_reads_a_rotation_keeps_its_counter(%cond: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c8 = arith.constant 8 : index
    scf.for %arg0 = %c0 to %c8 step %c1 {
      %b = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<16xf16, #hivm.address_space<ub>>
      annotation.mark %b {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
      scf.if %cond {
        %g0 = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<1xi1, #hivm.address_space<gm>>
        %u0 = hivm.hir.pointer_cast(%c0_i64, %c1_i64) : memref<1xi1, #hivm.address_space<ub>>
        annotation.mark %u0 {hivm.multi_buffer = 2 : i32} : memref<1xi1, #hivm.address_space<ub>>
        hivm.hir.load ins(%g0 : memref<1xi1, #hivm.address_space<gm>>) outs(%u0 : memref<1xi1, #hivm.address_space<ub>>)
        hivm.hir.vadd ins(%b, %b : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%b : memref<16xf16, #hivm.address_space<ub>>)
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
// clang-format on
