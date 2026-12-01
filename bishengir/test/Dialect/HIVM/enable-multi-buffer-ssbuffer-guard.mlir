// RUN: bishengir-opt %s -hivm-enable-multi-buffer -hivm-lower-multi-buffer-counter -split-input-file | FileCheck %s
// clang-format off

// This pass follows the slot identity the sync pass recorded: an
// `annotation.mark` on the buffer names the id whose counter the uses in that
// block read, and the block's counter lists that id. A record is the only way a
// block other than the loop body owns a counter, so a kernel without one keeps
// the loop's rotation unchanged.
module {
// CHECK-LABEL: func.func @record_in_guard
// CHECK:         scf.for
// CHECK-NEXT:      scf.if
// CHECK:             memref.load
// CHECK:             arith.remui
// CHECK:             arith.select
// CHECK:             memref.store
// CHECK:           } {ssbuffer.if
// CHECK-NOT:       memref.store
// CHECK:         return
  func.func @record_in_guard(%arg0: memref<16xf16, #hivm.address_space<gm>>, %cond: i1) {
    %c0_i64 = arith.constant 0 : i64
    %c16_i64 = arith.constant 16 : i64
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    scf.for %iv = %c0 to %c16 step %c4 {
      %0 = hivm.hir.pointer_cast(%c0_i64, %c16_i64) [] : memref<16xf16, #hivm.address_space<ub>>
      annotation.mark %0 {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
      scf.if %cond {
        %guard = hivm.hir.multi_buffer_counter {hivm.multibuffer_ids = array<i64: 0>} -> i64
        annotation.mark %0 {hivm.multibuffer_id = 0 : i64} : memref<16xf16, #hivm.address_space<ub>>
        hivm.hir.load ins(%arg0 : memref<16xf16, #hivm.address_space<gm>>) outs(%0 : memref<16xf16, #hivm.address_space<ub>>)
        hivm.hir.vadd ins(%0, %0 : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%0 : memref<16xf16, #hivm.address_space<ub>>)
      } {ssbuffer.if = 3 : i32}
    }
    return
  }
}

// -----

// Same transfer with no record: the loop body owns the counter and nothing lands
// inside the guard. A kernel the front end never split into recorded blocks
// keeps the loop's rotation.
module {
// CHECK-LABEL: func.func @no_record_keeps_loop
// CHECK:         scf.for
// CHECK:           memref.load
// CHECK:           arith.remui
// CHECK:           scf.if
// CHECK-NOT:       memref.load
// CHECK:           } {hivm.matmul_limited_in_cube
// CHECK:           memref.store
// CHECK:         }
// CHECK:         return
  func.func @no_record_keeps_loop(%arg0: memref<16xf16, #hivm.address_space<gm>>, %cond: i1) {
    %c0_i64 = arith.constant 0 : i64
    %c16_i64 = arith.constant 16 : i64
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    scf.for %iv = %c0 to %c16 step %c4 {
      %0 = hivm.hir.pointer_cast(%c0_i64, %c16_i64) [] : memref<16xf16, #hivm.address_space<ub>>
      annotation.mark %0 {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
      scf.if %cond {
        hivm.hir.load ins(%arg0 : memref<16xf16, #hivm.address_space<gm>>) outs(%0 : memref<16xf16, #hivm.address_space<ub>>)
        hivm.hir.vadd ins(%0, %0 : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%0 : memref<16xf16, #hivm.address_space<ub>>)
      } {hivm.matmul_limited_in_cube}
    }
    return
  }
}

// -----

// Users split over two recorded blocks cannot share one select: the branch
// holding one does not dominate its sibling. Each block reads its own counter,
// and the loop body keeps none.
module {
// CHECK-LABEL: func.func @two_records
// CHECK-COUNT-2: memref.alloca() : memref<1xi64>
// CHECK:         scf.for
// CHECK-NEXT:      scf.if
// CHECK:             memref.load
// CHECK:             arith.select
// CHECK:           } {ssbuffer.if = 3
// CHECK-NEXT:      scf.if
// CHECK:             memref.load
// CHECK:             arith.select
// CHECK:           } {ssbuffer.if = 4
// CHECK-NOT:       arith.select
// CHECK:         return
  func.func @two_records(%arg0: memref<16xf16, #hivm.address_space<gm>>, %c1: i1, %c2: i1) {
    %c0_i64 = arith.constant 0 : i64
    %c16_i64 = arith.constant 16 : i64
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    scf.for %iv = %c0 to %c16 step %c4 {
      %0 = hivm.hir.pointer_cast(%c0_i64, %c16_i64) [] : memref<16xf16, #hivm.address_space<ub>>
      annotation.mark %0 {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
      scf.if %c1 {
        %a = hivm.hir.multi_buffer_counter {hivm.multibuffer_ids = array<i64: 0>} -> i64
        annotation.mark %0 {hivm.multibuffer_id = 0 : i64} : memref<16xf16, #hivm.address_space<ub>>
        hivm.hir.vadd ins(%0, %0 : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%0 : memref<16xf16, #hivm.address_space<ub>>)
      } {ssbuffer.if = 3 : i32}
      scf.if %c2 {
        %b = hivm.hir.multi_buffer_counter {hivm.multibuffer_ids = array<i64: 1>} -> i64
        annotation.mark %0 {hivm.multibuffer_id = 1 : i64} : memref<16xf16, #hivm.address_space<ub>>
        hivm.hir.vadd ins(%0, %0 : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%0 : memref<16xf16, #hivm.address_space<ub>>)
      } {ssbuffer.if = 4 : i32}
    }
    return
  }
}

// -----

// The production shape: one record, its uses split over the marked block and a
// block nested under it. That is still one rotation, so it stays one select and
// one counter -- no copy.
module {
// CHECK-LABEL: func.func @record_covers_nested
// CHECK-COUNT-1: memref.alloca() : memref<1xi64>
// CHECK:         scf.for
// CHECK-NEXT:      scf.if
// CHECK:             memref.load
// CHECK:             arith.select
// CHECK:             hivm.hir.load
// CHECK:             hivm.hir.vadd
// CHECK:             scf.if
// CHECK:               hivm.hir.vadd
// CHECK:           } {ssbuffer.if = 5
// CHECK-NOT:       arith.select
// CHECK:         return
  func.func @record_covers_nested(%arg0: memref<16xf16, #hivm.address_space<gm>>, %c1: i1, %c2: i1) {
    %c0_i64 = arith.constant 0 : i64
    %c16_i64 = arith.constant 16 : i64
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    scf.for %iv = %c0 to %c16 step %c4 {
      %0 = hivm.hir.pointer_cast(%c0_i64, %c16_i64) [] : memref<16xf16, #hivm.address_space<ub>>
      annotation.mark %0 {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
      scf.if %c1 {
        %guard = hivm.hir.multi_buffer_counter {hivm.multibuffer_ids = array<i64: 0>} -> i64
        annotation.mark %0 {hivm.multibuffer_id = 0 : i64} : memref<16xf16, #hivm.address_space<ub>>
        hivm.hir.load ins(%arg0 : memref<16xf16, #hivm.address_space<gm>>) outs(%0 : memref<16xf16, #hivm.address_space<ub>>)
        hivm.hir.vadd ins(%0, %0 : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%0 : memref<16xf16, #hivm.address_space<ub>>)
        scf.if %c2 {
          hivm.hir.vadd ins(%0, %0 : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%0 : memref<16xf16, #hivm.address_space<ub>>)
        }
      } {ssbuffer.if = 5 : i32}
    }
    return
  }
}

// -----

// A record wins over the block heuristics: the guard owns the select even though
// the loop body already has a counter. Both record attributes are retired, since
// a copy would outlive the block they speak about.
module {
// CHECK-LABEL: func.func @record_beats_loop_counter
// CHECK-NOT:       hivm.multibuffer_id
// CHECK-NOT:       hivm.multibuffer_ids
// CHECK:         scf.for
// CHECK:           scf.if
// CHECK:             memref.load
// CHECK:             arith.select
// CHECK:           } {ssbuffer.if = 3
  func.func @record_beats_loop_counter(%arg0: memref<16xf16, #hivm.address_space<gm>>, %cond: i1) {
    %c0_i64 = arith.constant 0 : i64
    %c16_i64 = arith.constant 16 : i64
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    scf.for %iv = %c0 to %c16 step %c4 {
      %loop = hivm.hir.multi_buffer_counter -> i64
      %0 = hivm.hir.pointer_cast(%c0_i64, %c16_i64) [] : memref<16xf16, #hivm.address_space<ub>>
      annotation.mark %0 {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
      scf.if %cond {
        %guard = hivm.hir.multi_buffer_counter {hivm.multibuffer_ids = array<i64: 0>} -> i64
        annotation.mark %0 {hivm.multibuffer_id = 0 : i64} : memref<16xf16, #hivm.address_space<ub>>
        hivm.hir.load ins(%arg0 : memref<16xf16, #hivm.address_space<gm>>) outs(%0 : memref<16xf16, #hivm.address_space<ub>>)
        hivm.hir.vadd ins(%0, %0 : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%0 : memref<16xf16, #hivm.address_space<ub>>)
      } {ssbuffer.if = 3 : i32}
    }
    return
  }
}
// -----

// The record and the counter it names live in different blocks: the mark sits in
// a block nested under the stage, the counter heads the stage. The use rotates on
// the stage, so the select is built under that counter -- reading the id and not
// the mark's own block is what makes the nested use reachable.
module {
// CHECK-LABEL: func.func @mark_in_nested_block
// CHECK:         scf.for
// CHECK-NEXT:      scf.if
// CHECK:             memref.load
// CHECK:             arith.remui
// CHECK:             arith.select
// CHECK-NEXT:        scf.if
// CHECK-NOT:           memref.load
// CHECK-NOT:           arith.select
// CHECK:               hivm.hir.vadd
// CHECK-NOT:       memref.load
// CHECK:         return
  func.func @mark_in_nested_block(%arg0: i1, %c2: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c0_i64 = arith.constant 0 : i64
    %c1_i64 = arith.constant 1 : i64
    %c8 = arith.constant 8 : index
    scf.for %iv = %c0 to %c8 step %c1 {
      scf.if %arg0 {
        %counter = hivm.hir.multi_buffer_counter {hivm.multibuffer_ids = array<i64: 0>} -> i64
        scf.if %c2 {
          %0 = hivm.hir.pointer_cast(%c0_i64, %c1_i64) [] : memref<16xf16, #hivm.address_space<ub>>
          annotation.mark %0 {hivm.multibuffer_id = 0 : i64} : memref<16xf16, #hivm.address_space<ub>>
          annotation.mark %0 {hivm.multi_buffer = 2 : i32} : memref<16xf16, #hivm.address_space<ub>>
          hivm.hir.vadd ins(%0, %0 : memref<16xf16, #hivm.address_space<ub>>, memref<16xf16, #hivm.address_space<ub>>) outs(%0 : memref<16xf16, #hivm.address_space<ub>>)
        }
      } {ssbuffer.if = 3 : i32}
    }
    return
  }
}
// clang-format on
