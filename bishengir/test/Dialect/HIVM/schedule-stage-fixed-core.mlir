// RUN: bishengir-opt %s -split-input-file -verify-diagnostics

!acc = memref<8x1x16x16xf32, #hivm.address_space<cc>>
!ub = memref<8x128xf32, #hivm.address_space<ub>>

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func private @unplaced_callee()
  func.func @handoff(%trip_count: index, %acc: !acc, %tile: !ub, %dst: !ub) {
    sched.pipeline %trip_count {
    ^bb0(%iv: index):
      sched.stage inputs() reads(%acc : !acc) writes(%tile : !ub) attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
      ^bb0(%i: index, %r: !acc, %w: !ub):
        func.call @unplaced_callee() : () -> ()
        hivm.hir.fixpipe {c0_pad_en = true, dma_mode = #hivm.dma_mode<nz2nd>} ins(%r : !acc) outs(%w : !ub) dual_dst_mode = <ROW_SPLIT>
      }
      sched.stage inputs() reads(%tile : !ub) writes(%dst : !ub) attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      ^bb0(%i: index, %r: !ub, %w: !ub):
        hivm.hir.vabs ins(%r : !ub) outs(%w : !ub)
      }
      // A stage with no placement may contain both kinds of work.
      sched.stage inputs() reads(%acc, %tile : !acc, !ub) writes(%tile, %dst : !ub, !ub) {
      ^bb0(%i: index, %a: !acc, %r: !ub, %buf: !ub, %w: !ub):
        hivm.hir.fixpipe {c0_pad_en = true, dma_mode = #hivm.dma_mode<nz2nd>} ins(%a : !acc) outs(%buf : !ub) dual_dst_mode = <ROW_SPLIT>
        hivm.hir.vabs ins(%r : !ub) outs(%w : !ub)
      }
    }
    return
  }
}

// -----

!buf = memref<16xf32>
func.func @nested_vector_op_in_cube(%trip_count: index, %take: i1, %src: !buf, %dst: !buf) {
  sched.pipeline %trip_count {
  ^bb0(%iv: index):
    sched.stage inputs(%take : i1) reads(%src : !buf) writes(%dst : !buf) attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
    ^bb0(%i: index, %enabled: i1, %r: !buf, %w: !buf):
      scf.if %enabled {
        // expected-error @+1 {{requires VECTOR execution in a CUBE sched.stage}}
        hivm.hir.vabs ins(%r : !buf) outs(%w : !buf)
      }
    }
  }
  return
}

// -----

!acc = memref<8x1x16x16xf32, #hivm.address_space<cc>>
!ub = memref<8x128xf32, #hivm.address_space<ub>>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @fixpipe_in_vector(%trip_count: index, %acc: !acc, %tile: !ub) {
    sched.pipeline %trip_count {
    ^bb0(%iv: index):
      sched.stage inputs() reads(%acc : !acc) writes(%tile : !ub) attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      ^bb0(%i: index, %r: !acc, %w: !ub):
        // expected-error @+1 {{requires CUBE execution in a VECTOR sched.stage}}
        hivm.hir.fixpipe {c0_pad_en = true, dma_mode = #hivm.dma_mode<nz2nd>} ins(%r : !acc) outs(%w : !ub) dual_dst_mode = <ROW_SPLIT>
      }
    }
    return
  }
}

// -----

// The same core type value is valid under the legacy key on a loop.
func.func @loop_placement_on_for(%trip_count: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %trip_count step %c1 {
  } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
  return
}

// -----

func.func @loop_placement_on_stage(%trip_count: index) {
  sched.pipeline %trip_count {
  ^bb0(%iv: index):
    // expected-error @+1 {{#hivm.tcore_type must be named hivm.tcore_type, found hivm.loop_core_type}}
    sched.stage inputs() reads() writes() attributes {hivm.loop_core_type = #hivm.tcore_type<VECTOR>} {
    ^bb0(%i: index):
    }
  }
  return
}

// -----

func.func @aliased_core_type(%trip_count: index) {
  sched.pipeline %trip_count {
  ^bb0(%iv: index):
    // expected-error @+1 {{#hivm.tcore_type must be named hivm.tcore_type, found hivm.other}}
    sched.stage inputs() reads() writes() attributes {hivm.other = #hivm.tcore_type<CUBE>} {
    ^bb0(%i: index):
    }
  }
  return
}

// -----

func.func @wrong_core_type_value(%trip_count: index) {
  sched.pipeline %trip_count {
  ^bb0(%iv: index):
    // expected-error @+1 {{hivm.tcore_type requires a #hivm.tcore_type}}
    sched.stage inputs() reads() writes() attributes {hivm.tcore_type = "CUBE"} {
    ^bb0(%i: index):
    }
  }
  return
}
