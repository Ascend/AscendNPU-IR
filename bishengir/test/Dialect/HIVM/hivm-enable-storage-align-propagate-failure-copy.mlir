// RUN: bishengir-opt -hivm-enable-stride-align -split-input-file %s | FileCheck %s

// Test case where unrealized conversion cast propagation fails and CopyOps are inserted.
// This happens when a memref-producing operation (like memref.reinterpret_cast) cannot
// have the conversion cast pushed past it, so the failure handling inserts CopyOps to
// maintain data consistency between original and aligned buffers.

// CHECK-LABEL: func @propagate_failure_reinterpret_cast
func.func @propagate_failure_reinterpret_cast() {
  // Original allocation with non-aligned sizes
  %0 = memref.alloc() : memref<13x13x13xf32, #hivm.address_space<ub>>

  // Annotate for stride alignment on dim 1 (require 32-byte alignment = 8 f32 elements)
  // This forces alloc expansion, and since reinterpret_cast cannot have the conversion
  // cast pushed past it, CopyOps are inserted to sync data.
  // CHECK: memref.alloc() : memref<13x13x16x1xf32, #hivm.address_space<ub>>
  // CHECK: memref.subview %[[EXPANDED:.*]][0, 0, 0, 0] [13, 13, 13, 1] [1, 1, 1, 1]
  // CHECK: memref<13x13x13xf32, strided<[208, 16, 1]>
  annotation.mark %0 {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<13x13x13xf32, #hivm.address_space<ub>>

  // CopyOp is inserted to copy from aligned buffer to flat buffer before reinterpret_cast
  // CHECK: hivm.hir.copy ins(%{{.*}} : memref<13x13x13xf32, strided<[208, 16, 1]>
  // CHECK: memref.reinterpret_cast
  // CHECK: hivm.hir.vexp
  // CHECK: hivm.hir.copy
  // CHECK-NOT: unrealized_conversion_cast

  %c0 = arith.constant 0 : index
  %1 = memref.reinterpret_cast %0 to offset: [%c0], sizes: [169], strides: [13] : memref<13x13x13xf32, #hivm.address_space<ub>> to memref<169xf32, strided<[13], offset: ?>, #hivm.address_space<ub>>

  hivm.hir.vexp ins(%1 : memref<169xf32, strided<[13], offset: ?>, #hivm.address_space<ub>>) outs(%1 : memref<169xf32, strided<[13], offset: ?>, #hivm.address_space<ub>>)
  return
}

// -----

// Test case: write to reinterpret_cast result after CopyOp insertion
// Tests the sync-back path: after the initial CopyOp, a load writes to the new buffer,
// requiring a sync CopyOp back to the original buffer to maintain data consistency.
// hivm.hir.load reads from GM and writes to the reinterpret_cast result (newDst).

// CHECK-LABEL: func @propagate_failure_write_after_copy
func.func @propagate_failure_write_after_copy(%arg0: memref<169xf32, #hivm.address_space<gm>>) {
  %0 = memref.alloc() : memref<13x13x13xf32, #hivm.address_space<ub>>

  // Force alignment expansion and trigger propagate failure
  // CHECK-DAG: memref.alloc() : memref<13x13x16x1xf32, #hivm.address_space<ub>>
  // CHECK-DAG: memref.subview
  // CHECK-DAG: memref<13x13x13xf32, strided<[208, 16, 1]>
  annotation.mark %0 {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<13x13x13xf32, #hivm.address_space<ub>>

  %c0 = arith.constant 0 : index

  // Initial CopyOp from aligned subview to flat alloc_0, then memref.reinterpret_cast
  // CHECK: hivm.hir.copy ins(%{{.*}} : memref<13x13x13xf32, strided<[208, 16, 1]>
  // CHECK: memref.reinterpret_cast

  %1 = memref.reinterpret_cast %0 to offset: [%c0], sizes: [169], strides: [13] : memref<13x13x13xf32, #hivm.address_space<ub>> to memref<169xf32, strided<[13], offset: ?>, #hivm.address_space<ub>>

  // Load writes to reinterpret_cast result (new buffer)
  // This triggers a sync CopyOp back to original buffer after the load
  // CHECK: hivm.hir.load
  // CHECK: hivm.hir.copy

  hivm.hir.load ins(%arg0 : memref<169xf32, #hivm.address_space<gm>>) outs(%1 : memref<169xf32, strided<[13], offset: ?>, #hivm.address_space<ub>>)
  return
}

// -----

// Test case: multiple writes with vexp (reads AND writes to buffer)
// Tests sync-back for operations that both read and write to the new buffer.

// CHECK-LABEL: func @propagate_failure_vexp_write
func.func @propagate_failure_vexp_write() {
  %0 = memref.alloc() : memref<13x13x13xf32, #hivm.address_space<ub>>

  // Force alignment expansion
  // CHECK: memref.alloc() : memref<13x13x16x1xf32, #hivm.address_space<ub>>
  // CHECK: memref.subview
  annotation.mark %0 {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<13x13x13xf32, #hivm.address_space<ub>>

  %c0 = arith.constant 0 : index
  %1 = memref.reinterpret_cast %0 to offset: [%c0], sizes: [169], strides: [13] : memref<13x13x13xf32, #hivm.address_space<ub>> to memref<169xf32, strided<[13], offset: ?>, #hivm.address_space<ub>>

  // vexp reads AND writes to reinterpret_cast (new buffer), so one sync CopyOp
  // has to follow it to carry the write back to src. The op is reached once per
  // use of the value and `ins`/`outs` name the same value here, so it used to
  // be recorded twice and emit two identical copies; it is recorded once now.
  // CHECK: hivm.hir.copy
  // CHECK: memref.reinterpret_cast
  // CHECK: hivm.hir.vexp
  // CHECK: hivm.hir.copy
  // CHECK-NOT: hivm.hir.copy
  // CHECK: return

  hivm.hir.vexp ins(%1 : memref<169xf32, strided<[13], offset: ?>, #hivm.address_space<ub>>) outs(%1 : memref<169xf32, strided<[13], offset: ?>, #hivm.address_space<ub>>)
  return
}

// -----

// Test case: simple stride alignment scenario that succeeds without CopyOps
// CHECK-LABEL: func @stride_align_success_no_copy
func.func @stride_align_success_no_copy() {
  // CHECK: memref.alloc() : memref<16x16x8xf32, #hivm.address_space<ub>>
  // CHECK: memref.subview
  %0 = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
  annotation.mark %0 {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<16x16xf32, #hivm.address_space<ub>>

  // CHECK-NOT: hivm.hir.copy
  // CHECK: hivm.hir.vexp
  hivm.hir.vexp ins(%0 : memref<16x16xf32, #hivm.address_space<ub>>) outs(%0 : memref<16x16xf32, #hivm.address_space<ub>>)
  return
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @producer_fixpipe() attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %cc = memref.alloc() : memref<4x4xf32, #hivm.address_space<cc>>
    %ub = memref.alloc() : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<4x4xf32, #hivm.address_space<ub>>
    hivm.hir.fixpipe ins(%cc : memref<4x4xf32, #hivm.address_space<cc>>) outs(%ub : memref<4x4xf32, #hivm.address_space<ub>>)
    hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 7
    return
  }

  // CHECK-LABEL: func.func @consumer_materialized_copy
  // CHECK: %[[ALIGNED_A:.*]] = memref.alloc() : memref<4x8x1xf32, #hivm.address_space<ub>>
  // CHECK: %[[SUBVIEW_A:.*]] = memref.subview %[[ALIGNED_A]]
  // CHECK: %[[CONTIG_A:.*]] = memref.alloc() : memref<4x4xf32, #hivm.address_space<ub>>
  // CHECK: hivm.hir.copy ins(%[[SUBVIEW_A]] : memref<4x4xf32, strided<[8, 1]>, #hivm.address_space<ub>>) outs(%[[CONTIG_A]] : memref<4x4xf32, #hivm.address_space<ub>>)
  // CHECK: %[[COLLAPSED_A:.*]] = memref.collapse_shape %[[CONTIG_A]]
  // CHECK: hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 7
  // CHECK: hivm.hir.copy ins(%[[SUBVIEW_A]] : memref<4x4xf32, strided<[8, 1]>, #hivm.address_space<ub>>) outs(%[[CONTIG_A]] : memref<4x4xf32, #hivm.address_space<ub>>)
  // CHECK: hivm.hir.copy ins(%[[COLLAPSED_A]] : memref<16xf32, #hivm.address_space<ub>>)
  func.func @consumer_materialized_copy() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %ub = memref.alloc() : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<4x4xf32, #hivm.address_space<ub>>
    %collapsed = memref.collapse_shape %ub [[0, 1]] : memref<4x4xf32, #hivm.address_space<ub>> into memref<16xf32, #hivm.address_space<ub>>
    %dst = memref.alloc() : memref<16xf32, #hivm.address_space<ub>>
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 7
    hivm.hir.copy ins(%collapsed : memref<16xf32, #hivm.address_space<ub>>) outs(%dst : memref<16xf32, #hivm.address_space<ub>>)
    return
  }
}

// -----

// Regression test for a write hidden behind an outlined vector-function call.
// The collapse_shape cannot represent the aligned layout, so the pass creates
// a dense mirror. The fill writes the aligned source directly, while the
// following partial load writes only 17 of the mirror's 32 elements. The
// aligned source must be copied to the mirror after the fill, otherwise the
// partial load's copy-back overwrites the +inf padding with uninitialized data.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func private @read_only(%arg0: memref<2x2x2x2x2xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.000000e+00 : f32
    %mask = vector.constant_mask [1, 1, 1, 1, 2] : vector<1x1x1x1x64xi1>
    %unused = vector.transfer_read %arg0[%c0, %c0, %c0, %c0, %c0], %zero, %mask {in_bounds = [true, true, true, true, true]} : memref<2x2x2x2x2xf32, #hivm.address_space<ub>>, vector<1x1x1x1x64xf32>
    return
  }

  func.func private @fill_inf(%arg0: memref<2x2x2x2x2xf32, #hivm.address_space<ub>>) attributes {hfusion.has_fill, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
    %c0 = arith.constant 0 : index
    %cst = arith.constant dense<0x7F800000> : vector<1x1x1x1x64xf32>
    %mask = vector.constant_mask [1, 1, 1, 1, 2] : vector<1x1x1x1x64xi1>
    %subview = memref.subview %arg0[0, 0, 0, 0, 0] [1, 1, 1, 1, 2] [1, 1, 1, 1, 1] : memref<2x2x2x2x2xf32, #hivm.address_space<ub>> to memref<1x1x1x1x2xf32, strided<[16, 8, 4, 2, 1]>, #hivm.address_space<ub>>
    vector.transfer_write %cst, %subview[%c0, %c0, %c0, %c0, %c0], %mask {in_bounds = [true, true, true, true, true]} : vector<1x1x1x1x64xf32>, memref<1x1x1x1x2xf32, strided<[16, 8, 4, 2, 1]>, #hivm.address_space<ub>>
    return
  }

  // CHECK-LABEL: func.func @fill_then_partial_load
  // CHECK: %[[ALIGNED_ALLOC:.*]] = memref.alloc() : memref<2x2x2x2x8x1xf32, #hivm.address_space<ub>>
  // CHECK: %[[ALIGNED:.*]] = memref.subview %[[ALIGNED_ALLOC]]
  // CHECK-SAME: memref<2x2x2x2x2xf32, strided<[64, 32, 16, 8, 1]>, #hivm.address_space<ub>>
  // CHECK: %[[DENSE:.*]] = memref.alloc() : memref<2x2x2x2x2xf32, #hivm.address_space<ub>>
  // CHECK: hivm.hir.copy ins(%[[ALIGNED]]{{.*}}) outs(%[[DENSE]]
  // CHECK: %[[FLAT:.*]] = memref.collapse_shape %[[DENSE]]
  // CHECK: call @read_only(%[[ALIGNED]])
  // CHECK-NEXT: call @fill_inf(%[[ALIGNED]])
  // CHECK-NEXT: hivm.hir.copy ins(%[[ALIGNED]]{{.*}}) outs(%[[DENSE]]
  // CHECK: %[[TAIL:.*]] = memref.subview %[[FLAT]][0] [17] [1]
  // CHECK: hivm.hir.load {{.*}} outs(%[[TAIL]]
  // CHECK-NEXT: hivm.hir.copy ins(%[[DENSE]]{{.*}}) outs(%[[ALIGNED]]
  func.func @fill_then_partial_load(%arg0: memref<17xf32, #hivm.address_space<gm>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %inf = arith.constant 0x7F800000 : f32
    %alloc = memref.alloc() : memref<2x2x2x2x2xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {hivm.stride_align_dims = array<i32: 4>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<2x2x2x2x2xf32, #hivm.address_space<ub>>
    %flat = memref.collapse_shape %alloc [[0, 1, 2, 3, 4]] : memref<2x2x2x2x2xf32, #hivm.address_space<ub>> into memref<32xf32, #hivm.address_space<ub>>
    func.call @read_only(%alloc) {hivm.vector_function, no_inline} : (memref<2x2x2x2x2xf32, #hivm.address_space<ub>>) -> ()
    func.call @fill_inf(%alloc) {hivm.vector_function, no_inline} : (memref<2x2x2x2x2xf32, #hivm.address_space<ub>>) -> ()
    %tail = memref.subview %flat[0] [17] [1] : memref<32xf32, #hivm.address_space<ub>> to memref<17xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%arg0 : memref<17xf32, #hivm.address_space<gm>>) outs(%tail : memref<17xf32, #hivm.address_space<ub>>) pad_mode = <PadValue> pad_value = %inf : f32
    return
  }
}

// -----

// CHECK-LABEL: func @propagate_scf_for_yield_with_plain_init
func.func @propagate_scf_for_yield_with_plain_init() -> memref<1x7xf32, #hivm.address_space<ub>> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = memref.alloc() : memref<1x7xf32, #hivm.address_space<ub>>
  // CHECK: %[[INIT:.*]] = memref.alloc() : memref<1x7xf32, #hivm.address_space<ub>>
  // CHECK: %[[FOR:.*]] = scf.for
  // CHECK-SAME: iter_args(%{{.*}} = %[[INIT]]) -> (memref<1x7xf32, #hivm.address_space<ub>>)
  %0 = scf.for %i = %c0 to %c1 step %c1 iter_args(%iter = %init) -> (memref<1x7xf32, #hivm.address_space<ub>>) {
    %alloc = memref.alloc() : memref<1x7xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<1x7xf32, #hivm.address_space<ub>>
    // CHECK: %[[ALIGNED:.*]] = memref.alloc() : memref<1x7x8xf32, #hivm.address_space<ub>>
    // CHECK: %[[SUBVIEW:.*]] = memref.subview %[[ALIGNED]]
    // CHECK-SAME: memref<1x7xf32, strided<[56, 8]>, #hivm.address_space<ub>>
    // CHECK: %[[COPY_DST:.*]] = memref.alloc() : memref<1x7xf32, #hivm.address_space<ub>>
    // CHECK: hivm.hir.copy ins(%[[SUBVIEW]] : memref<1x7xf32, strided<[56, 8]>, #hivm.address_space<ub>>) outs(%[[COPY_DST]] : memref<1x7xf32, #hivm.address_space<ub>>)
    // CHECK: scf.yield %[[COPY_DST]]
    scf.yield %alloc : memref<1x7xf32, #hivm.address_space<ub>>
  }
  // CHECK: return %[[FOR]]
  return %0 : memref<1x7xf32, #hivm.address_space<ub>>
}

// -----

// CHECK-LABEL: func @do_not_propagate_scf_for_yield_when_iter_arg_is_used
func.func @do_not_propagate_scf_for_yield_when_iter_arg_is_used() -> memref<1x7xf32, #hivm.address_space<ub>> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init_storage = memref.alloc() : memref<1x7x8xf32, #hivm.address_space<ub>>
  %init_subview = memref.subview %init_storage[0, 0, 0] [1, 7, 1] [1, 1, 1] : memref<1x7x8xf32, #hivm.address_space<ub>> to memref<1x7xf32, strided<[56, 8]>, #hivm.address_space<ub>>
  %init = builtin.unrealized_conversion_cast %init_subview : memref<1x7xf32, strided<[56, 8]>, #hivm.address_space<ub>> to memref<1x7xf32, #hivm.address_space<ub>>
  // The init cast is materialized: remaining-cast materialization runs on
  // membase as well, so no layout cast survives to PlanMemory.
  // CHECK: %[[INIT_COPY:.*]] = memref.alloc() : memref<1x7xf32, #hivm.address_space<ub>>
  // CHECK: hivm.hir.copy ins(%{{.*}} : memref<1x7xf32, strided<[56, 8]>, #hivm.address_space<ub>>) outs(%[[INIT_COPY]] : memref<1x7xf32, #hivm.address_space<ub>>)
  // CHECK: %[[FOR:.*]] = scf.for
  // CHECK-SAME: iter_args(%{{.*}} = %[[INIT_COPY]]) -> (memref<1x7xf32, #hivm.address_space<ub>>)
  %0 = scf.for %i = %c0 to %c1 step %c1 iter_args(%iter = %init) -> (memref<1x7xf32, #hivm.address_space<ub>>) {
    %iter_slice = memref.subview %iter[0, 0] [1, 7] [1, 1] : memref<1x7xf32, #hivm.address_space<ub>> to memref<1x7xf32, strided<[7, 1]>, #hivm.address_space<ub>>
    %tmp = memref.alloc() : memref<1x7xf32, #hivm.address_space<ub>>
    memref.copy %iter_slice, %tmp : memref<1x7xf32, strided<[7, 1]>, #hivm.address_space<ub>> to memref<1x7xf32, #hivm.address_space<ub>>
    %alloc = memref.alloc() : memref<1x7xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<1x7xf32, #hivm.address_space<ub>>
    // CHECK: %[[ALIGNED:.*]] = memref.alloc() : memref<1x7x8xf32, #hivm.address_space<ub>>
    // CHECK: %[[YIELD_SUBVIEW:.*]] = memref.subview %[[ALIGNED]]
    // CHECK-SAME: memref<1x7xf32, strided<[56, 8]>, #hivm.address_space<ub>>
    // CHECK: %[[COPY_DST:.*]] = memref.alloc() : memref<1x7xf32, #hivm.address_space<ub>>
    // CHECK: hivm.hir.copy ins(%[[YIELD_SUBVIEW]] : memref<1x7xf32, strided<[56, 8]>, #hivm.address_space<ub>>) outs(%[[COPY_DST]] : memref<1x7xf32, #hivm.address_space<ub>>)
    // CHECK: scf.yield %[[COPY_DST]]
    scf.yield %alloc : memref<1x7xf32, #hivm.address_space<ub>>
  }
  // CHECK: return %[[FOR]]
  return %0 : memref<1x7xf32, #hivm.address_space<ub>>
}

module attributes {
  hacc.target = #hacc.target<"Ascend950PR_9579">,
  hivm.module_core_type = #hivm.module_core_type<AIV>
} {
  // CHECK-LABEL: func.func @scf_if_one_sided_stride_align
  func.func @scf_if_one_sided_stride_align(%cond: i1)
      attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %tcb = memref.alloc()
      : memref<1x16xf32, #hivm.address_space<ub>>

    annotation.mark %tcb {
      hivm.stride_align_dims = array<i32: 0>,
      hivm.stride_align_value_in_byte = array<i32: 128>
    } : memref<1x16xf32, #hivm.address_space<ub>>

    // CHECK: %[[PHYSICAL:.*]] = memref.alloc()
    // CHECK-SAME: memref<1x32x1xf32, #hivm.address_space<ub>>
    // CHECK: %[[ALIGNED:.*]] = memref.subview %[[PHYSICAL]]
    // CHECK-SAME: to memref<1x16xf32, strided<[32, 1]>, #hivm.address_space<ub>>

    // One buffer serves every failing use, so it and its seed copy sit above
    // the branch that used to hold them. The copy therefore runs
    // unconditionally now; it has to, because a buffer created inside one
    // region cannot serve a failing use in another.
    // CHECK: %[[SHARED:.*]] = memref.alloc() : memref<1x16xf32, #hivm.address_space<ub>>
    // CHECK: hivm.hir.copy ins(%[[ALIGNED]]{{.*}}) outs(%[[SHARED]]

    // CHECK: %[[RET:.*]] = scf.if %{{.*}} ->
    // CHECK-SAME: memref<1x16xf32, #hivm.address_space<ub>>
    %ret = scf.if %cond
        -> (memref<1x16xf32, #hivm.address_space<ub>>) {
      // The buffer and its seed copy now live above the branch, so this region
      // only yields them.
      // CHECK-NEXT: scf.yield %[[SHARED]]
      scf.yield %tcb
        : memref<1x16xf32, #hivm.address_space<ub>>
    } else {
      // CHECK: %[[FALLBACK:.*]] = memref.alloc()
      // CHECK-SAME: memref<1x16xf32, #hivm.address_space<ub>>
      // CHECK: scf.yield %[[FALLBACK]]
      %fallback = memref.alloc()
        : memref<1x16xf32, #hivm.address_space<ub>>
      scf.yield %fallback
        : memref<1x16xf32, #hivm.address_space<ub>>
    }

    %dst = memref.alloc()
      : memref<1x16xf32, #hivm.address_space<ub>>
    hivm.hir.copy
      ins(%ret : memref<1x16xf32, #hivm.address_space<ub>>)
      outs(%dst : memref<1x16xf32, #hivm.address_space<ub>>)
    return
  }
}

// -----

// A tightly-coupled buffer is written by the other core, so this walk sees no
// write to it and the refresh copy depends on matching the completion
// handshake - which findWriteOp scans for linearly within one block. Here the
// producer completes inside the work loop, out of reach of that scan, so the
// seed copy has to stay at the consumption point: one copy per iteration,
// after the wait, rather than one snapshot of the uninitialized buffer before
// the loop.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @producer_loop_tcb(%n: index) attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cc = memref.alloc() : memref<4x4xf32, #hivm.address_space<cc>>
    %ub = memref.alloc() : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<25>} : memref<4x4xf32, #hivm.address_space<ub>>
    scf.for %i = %c0 to %n step %c1 {
      hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 3
      hivm.hir.fixpipe ins(%cc : memref<4x4xf32, #hivm.address_space<cc>>) outs(%ub : memref<4x4xf32, #hivm.address_space<ub>>)
      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 3
    }
    return
  }

  // CHECK-LABEL: func.func @consumer_loop_tcb
  // CHECK: %[[PHYSICAL:.*]] = memref.alloc() : memref<4x8x1xf32, #hivm.address_space<ub>>
  // CHECK: %[[ALIGNED:.*]] = memref.subview %[[PHYSICAL]]
  // The buffer is allocated where it dominates the use; the copy is not.
  // CHECK: %[[SHARED:.*]] = memref.alloc() : memref<4x4xf32, #hivm.address_space<ub>>
  // CHECK-NOT: hivm.hir.copy
  // CHECK: scf.for
  // CHECK: hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 3
  // CHECK-NEXT: hivm.hir.copy ins(%[[ALIGNED]]{{.*}}) outs(%[[SHARED]]
  // CHECK-NEXT: arith.select %{{.*}}, %[[SHARED]], %{{.*}}
  func.func @consumer_loop_tcb(%n: index, %has_blocks: i1, %zero: memref<4x4xf32, #hivm.address_space<ub>>, %out: memref<4x4xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %ub = memref.alloc() : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<25>} : memref<4x4xf32, #hivm.address_space<ub>>
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
    scf.for %i = %c0 to %n step %c1 {
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 3
      %selected = arith.select %has_blocks, %ub, %zero : memref<4x4xf32, #hivm.address_space<ub>>
      hivm.hir.copy ins(%selected : memref<4x4xf32, #hivm.address_space<ub>>) outs(%out : memref<4x4xf32, #hivm.address_space<ub>>)
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
    }
    return
  }
}

// -----

// Same cross-core buffer, other control flow: the producer writes in a nested
// branch and signals completion outside it, where the scan that starts at the
// `hivm.hir.fixpipe` stops at the region terminator. The seed copy stays at
// the yield that consumes the result.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @producer_nested_if_tcb(%flag: i1, %flag1: i1) attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %cc = memref.alloc() : memref<4x4xf32, #hivm.address_space<cc>>
    %ub = memref.alloc() : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<26>} : memref<4x4xf32, #hivm.address_space<ub>>
    scf.if %flag {
      scf.if %flag1 {
        hivm.hir.fixpipe ins(%cc : memref<4x4xf32, #hivm.address_space<cc>>) outs(%ub : memref<4x4xf32, #hivm.address_space<ub>>)
      }
    }
    hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_MTE3>] flag = 2
    return
  }

  // CHECK-LABEL: func.func @consumer_nested_if_tcb
  // CHECK: %[[PHYSICAL:.*]] = memref.alloc() : memref<4x8x1xf32, #hivm.address_space<ub>>
  // CHECK: %[[ALIGNED:.*]] = memref.subview %[[PHYSICAL]]
  // CHECK: %[[SHARED:.*]] = memref.alloc() : memref<4x4xf32, #hivm.address_space<ub>>
  // CHECK-NOT: hivm.hir.copy
  // CHECK: scf.if
  // CHECK: scf.if
  // CHECK: hivm.hir.copy ins(%[[ALIGNED]]{{.*}}) outs(%[[SHARED]]
  // CHECK-NEXT: scf.yield %[[SHARED]]
  func.func @consumer_nested_if_tcb(%flag: i1, %flag1: i1, %zero: memref<4x4xf32, #hivm.address_space<ub>>, %out: memref<4x4xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %ub = memref.alloc() : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<26>} : memref<4x4xf32, #hivm.address_space<ub>>
    %res = scf.if %flag -> (memref<4x4xf32, #hivm.address_space<ub>>) {
      %inner = scf.if %flag1 -> (memref<4x4xf32, #hivm.address_space<ub>>) {
        scf.yield %ub : memref<4x4xf32, #hivm.address_space<ub>>
      } else {
        scf.yield %zero : memref<4x4xf32, #hivm.address_space<ub>>
      }
      scf.yield %inner : memref<4x4xf32, #hivm.address_space<ub>>
    } else {
      scf.yield %zero : memref<4x4xf32, #hivm.address_space<ub>>
    }
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE3>] flag = 2
    hivm.hir.copy ins(%res : memref<4x4xf32, #hivm.address_space<ub>>) outs(%out : memref<4x4xf32, #hivm.address_space<ub>>)
    return
  }
}

// -----

// Two failing uses of one cross-core buffer. They share a single compact
// buffer - a buffer per use would cut the data flow through it - and each
// consumption point carries its own seed copy.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  // CHECK-LABEL: func.func @consumer_two_failing_uses_tcb
  // CHECK: %[[PHYSICAL:.*]] = memref.alloc() : memref<4x8x1xf32, #hivm.address_space<ub>>
  // CHECK: %[[ALIGNED:.*]] = memref.subview %[[PHYSICAL]]
  // CHECK-NOT: memref.alloc
  // CHECK-NOT: hivm.hir.copy
  // CHECK: hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 4
  // CHECK-NEXT: %[[SHARED:.*]] = memref.alloc() : memref<4x4xf32, #hivm.address_space<ub>>
  // CHECK-NEXT: hivm.hir.copy ins(%[[ALIGNED]]{{.*}}) outs(%[[SHARED]]
  // CHECK-NEXT: arith.select %{{.*}}, %[[SHARED]], %{{.*}}
  // CHECK: scf.if
  // CHECK-NEXT: hivm.hir.copy ins(%[[ALIGNED]]{{.*}}) outs(%[[SHARED]]
  // CHECK-NEXT: scf.yield %[[SHARED]]
  func.func @consumer_two_failing_uses_tcb(%c: i1, %zero: memref<4x4xf32, #hivm.address_space<ub>>, %out0: memref<4x4xf32, #hivm.address_space<ub>>, %out1: memref<4x4xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %ub = memref.alloc() : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<4x4xf32, #hivm.address_space<ub>>
    annotation.mark %ub {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<27>} : memref<4x4xf32, #hivm.address_space<ub>>
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 4
    %selected = arith.select %c, %ub, %zero : memref<4x4xf32, #hivm.address_space<ub>>
    hivm.hir.copy ins(%selected : memref<4x4xf32, #hivm.address_space<ub>>) outs(%out0 : memref<4x4xf32, #hivm.address_space<ub>>)
    %res = scf.if %c -> (memref<4x4xf32, #hivm.address_space<ub>>) {
      scf.yield %ub : memref<4x4xf32, #hivm.address_space<ub>>
    } else {
      scf.yield %zero : memref<4x4xf32, #hivm.address_space<ub>>
    }
    hivm.hir.copy ins(%res : memref<4x4xf32, #hivm.address_space<ub>>) outs(%out1 : memref<4x4xf32, #hivm.address_space<ub>>)
    return
  }
}

// -----

// A single failing collapse needs its compact buffer only after both source
// writes. Seeding at the cast would keep an unused compact buffer live across
// the fill and load, and require two redundant refreshes. In a kernel with
// hundreds of such inputs, that lifetime overlap makes memory planning costly.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @fill_for_single_collapse(%dst: memref<8x2x8xf16, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %zero = arith.constant dense<0.0> : vector<1x1x8xf16>
    scf.for %i = %c0 to %c8 step %c1 {
      scf.for %j = %c0 to %c2 step %c1 {
        %row = memref.subview %dst[%i, %j, 0] [1, 1, 8] [1, 1, 1] : memref<8x2x8xf16, #hivm.address_space<ub>> to memref<1x1x8xf16, strided<[16, 8, 1], offset: ?>, #hivm.address_space<ub>>
        vector.transfer_write %zero, %row[%c0, %c0, %c0] {in_bounds = [true, true, true]} : vector<1x1x8xf16>, memref<1x1x8xf16, strided<[16, 8, 1], offset: ?>, #hivm.address_space<ub>>
      }
    }
    return
  }
  // CHECK-LABEL: func.func @single_collapse_after_source_writes
  // CHECK: %[[PHYSICAL:.*]] = memref.alloc() : memref<8x2x16x1xf16, #hivm.address_space<ub>>
  // CHECK: %[[ALIGNED:.*]] = memref.subview %[[PHYSICAL]]
  // CHECK-NOT: memref.alloc
  // CHECK-NOT: hivm.hir.copy
  // CHECK: scf.if
  // CHECK-NEXT: func.call @fill_for_single_collapse(%[[ALIGNED]])
  // CHECK-NEXT: {{^ *}}}
  // CHECK-NOT: memref.alloc
  // CHECK-NOT: hivm.hir.copy
  // CHECK: hivm.hir.load
  // CHECK-NEXT: %[[DENSE:.*]] = memref.alloc() : memref<8x2x8xf16, #hivm.address_space<ub>>
  // CHECK-NEXT: hivm.hir.copy ins(%[[ALIGNED]]{{.*}}) outs(%[[DENSE]]
  // CHECK-NEXT: %[[FLAT:.*]] = memref.collapse_shape %[[DENSE]]
  // CHECK-NEXT: hivm.hir.store ins(%[[FLAT]]
  // CHECK-NEXT: return
  func.func @single_collapse_after_source_writes(%gm: memref<8x2x8xf16, #hivm.address_space<gm>>, %out: memref<128xf16, #hivm.address_space<gm>>, %tail: i1, %n0: index, %n1: index, %n2: index) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %zero = arith.constant 0.0 : f16
    %p = memref.alloc() : memref<8x2x8xf16, #hivm.address_space<ub>>
    annotation.mark %p {hivm.stride_align_dims = array<i32: 2>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<8x2x8xf16, #hivm.address_space<ub>>
    scf.if %tail {
      func.call @fill_for_single_collapse(%p) {hivm.vector_function, no_inline} : (memref<8x2x8xf16, #hivm.address_space<ub>>) -> ()
    }
    %src = memref.subview %gm[0, 0, 0] [%n0, %n1, %n2] [1, 1, 1] : memref<8x2x8xf16, #hivm.address_space<gm>> to memref<?x?x?xf16, strided<[16, 8, 1]>, #hivm.address_space<gm>>
    %dst = memref.subview %p[0, 0, 0] [%n0, %n1, %n2] [1, 1, 1] : memref<8x2x8xf16, #hivm.address_space<ub>> to memref<?x?x?xf16, strided<[16, 8, 1]>, #hivm.address_space<ub>>
    hivm.hir.load ins(%src : memref<?x?x?xf16, strided<[16, 8, 1]>, #hivm.address_space<gm>>) outs(%dst : memref<?x?x?xf16, strided<[16, 8, 1]>, #hivm.address_space<ub>>) pad_mode = <PadValue> pad_value = %zero : f16
    %flat = memref.collapse_shape %p [[0, 1, 2]] : memref<8x2x8xf16, #hivm.address_space<ub>> into memref<128xf16, #hivm.address_space<ub>>
    hivm.hir.store ins(%flat : memref<128xf16, #hivm.address_space<ub>>) outs(%out : memref<128xf16, #hivm.address_space<gm>>)
    return
  }

  // Delaying the seed must not drop synchronization after consumption begins:
  // a later conditional fill refreshes the compact buffer, and a partial load
  // through the flat view copies back without losing the filled tail.
  // CHECK-LABEL: func.func @single_collapse_later_writes
  // CHECK: %[[PHYSICAL:.*]] = memref.alloc() : memref<8x2x16x1xf16, #hivm.address_space<ub>>
  // CHECK: %[[ALIGNED:.*]] = memref.subview %[[PHYSICAL]]
  // CHECK-NOT: memref.alloc
  // CHECK-NOT: hivm.hir.copy
  // CHECK: hivm.hir.load {{.*}} outs(%[[ALIGNED]]
  // CHECK-NEXT: %[[DENSE:.*]] = memref.alloc() : memref<8x2x8xf16, #hivm.address_space<ub>>
  // CHECK-NEXT: hivm.hir.copy ins(%[[ALIGNED]]{{.*}}) outs(%[[DENSE]]
  // CHECK-NEXT: %[[FLAT:.*]] = memref.collapse_shape %[[DENSE]]
  // CHECK-NEXT: scf.if
  // CHECK-NEXT: func.call @fill_for_single_collapse(%[[ALIGNED]])
  // CHECK-NEXT: hivm.hir.copy ins(%[[ALIGNED]]{{.*}}) outs(%[[DENSE]]
  // CHECK-NEXT: {{^ *}}}
  // CHECK-NEXT: %[[TAIL:.*]] = memref.subview %[[FLAT]][0] [17] [1]
  // CHECK-NEXT: hivm.hir.load {{.*}} outs(%[[TAIL]]
  // CHECK-NEXT: hivm.hir.copy ins(%[[DENSE]]{{.*}}) outs(%[[ALIGNED]]
  // CHECK-NEXT: hivm.hir.store ins(%[[FLAT]]
  // CHECK-NEXT: return
  func.func @single_collapse_later_writes(%gm: memref<8x2x8xf16, #hivm.address_space<gm>>, %partial: memref<17xf16, #hivm.address_space<gm>>, %out: memref<128xf16, #hivm.address_space<gm>>, %refill: i1) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %p = memref.alloc() : memref<8x2x8xf16, #hivm.address_space<ub>>
    annotation.mark %p {hivm.stride_align_dims = array<i32: 2>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<8x2x8xf16, #hivm.address_space<ub>>
    hivm.hir.load ins(%gm : memref<8x2x8xf16, #hivm.address_space<gm>>) outs(%p : memref<8x2x8xf16, #hivm.address_space<ub>>)
    %flat = memref.collapse_shape %p [[0, 1, 2]] : memref<8x2x8xf16, #hivm.address_space<ub>> into memref<128xf16, #hivm.address_space<ub>>
    scf.if %refill {
      func.call @fill_for_single_collapse(%p) {hivm.vector_function, no_inline} : (memref<8x2x8xf16, #hivm.address_space<ub>>) -> ()
    }
    %tail = memref.subview %flat[0] [17] [1] : memref<128xf16, #hivm.address_space<ub>> to memref<17xf16, #hivm.address_space<ub>>
    hivm.hir.load ins(%partial : memref<17xf16, #hivm.address_space<gm>>) outs(%tail : memref<17xf16, #hivm.address_space<ub>>)
    hivm.hir.store ins(%flat : memref<128xf16, #hivm.address_space<ub>>) outs(%out : memref<128xf16, #hivm.address_space<gm>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // Both views share one allocation after the first source load; the second
  // source load must still refresh it before the later view is read.
  // CHECK-LABEL: func.func @two_flat_users
  // CHECK: %[[P:.*]] = memref.alloc() : memref<2x8x1xf32
  // CHECK: %[[V:.*]] = memref.subview %[[P]]
  // CHECK-NOT: memref.alloc
  // CHECK-NOT: hivm.hir.copy
  // CHECK: hivm.hir.load {{.*}} outs(%[[V]]
  // CHECK-NEXT: %[[S:.*]] = memref.alloc() : memref<2x3xf32
  // CHECK-NEXT: hivm.hir.copy ins(%[[V]]{{.*}}) outs(%[[S]]
  // CHECK-NEXT: %[[FLAT0:.*]] = memref.collapse_shape %[[S]]
  // CHECK-NEXT: hivm.hir.store ins(%[[FLAT0]]
  // CHECK-NEXT: hivm.hir.load {{.*}} outs(%[[V]]
  // CHECK-NEXT: hivm.hir.copy ins(%[[V]]{{.*}}) outs(%[[S]]
  // CHECK-NEXT: %[[FLAT1:.*]] = memref.collapse_shape %[[S]]
  // CHECK-NEXT: hivm.hir.store ins(%[[FLAT1]]
  // CHECK-NEXT: return
  func.func @two_flat_users(%gm: memref<2x3xf32, #hivm.address_space<gm>>, %out: memref<6xf32, #hivm.address_space<gm>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %p = memref.alloc() : memref<2x3xf32, #hivm.address_space<ub>>
    annotation.mark %p {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<2x3xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%gm : memref<2x3xf32, #hivm.address_space<gm>>) outs(%p : memref<2x3xf32, #hivm.address_space<ub>>)
    %flat0 = memref.collapse_shape %p [[0, 1]] : memref<2x3xf32, #hivm.address_space<ub>> into memref<6xf32, #hivm.address_space<ub>>
    hivm.hir.store ins(%flat0 : memref<6xf32, #hivm.address_space<ub>>) outs(%out : memref<6xf32, #hivm.address_space<gm>>)
    hivm.hir.load ins(%gm : memref<2x3xf32, #hivm.address_space<gm>>) outs(%p : memref<2x3xf32, #hivm.address_space<ub>>)
    %flat1 = memref.collapse_shape %p [[0, 1]] : memref<2x3xf32, #hivm.address_space<ub>> into memref<6xf32, #hivm.address_space<ub>>
    hivm.hir.store ins(%flat1 : memref<6xf32, #hivm.address_space<ub>>) outs(%out : memref<6xf32, #hivm.address_space<gm>>)
    return
  }
  // Uses in separate branches map to the same enclosing if. Keep their
  // shared allocation outside the branches, but after the earlier load.
  // CHECK-LABEL: func.func @two_branch_users
  // CHECK: %[[P:.*]] = memref.alloc() : memref<2x8x1xf32
  // CHECK: %[[V:.*]] = memref.subview %[[P]]
  // CHECK-NOT: memref.alloc
  // CHECK-NOT: hivm.hir.copy
  // CHECK: hivm.hir.load {{.*}} outs(%[[V]]
  // CHECK-NEXT: %[[S:.*]] = memref.alloc() : memref<2x3xf32
  // CHECK-NEXT: hivm.hir.copy ins(%[[V]]{{.*}}) outs(%[[S]]
  // CHECK-NEXT: scf.if
  // CHECK-NEXT: %[[THEN:.*]] = memref.collapse_shape %[[S]]
  // CHECK-NEXT: hivm.hir.store ins(%[[THEN]]
  // CHECK-NEXT: {{^ *}}} else {
  // CHECK-NEXT: %[[ELSE:.*]] = memref.collapse_shape %[[S]]
  // CHECK-NEXT: hivm.hir.store ins(%[[ELSE]]
  // CHECK-NEXT: {{^ *}}}
  // CHECK-NEXT: return
  func.func @two_branch_users(%cond: i1, %gm: memref<2x3xf32, #hivm.address_space<gm>>, %out: memref<6xf32, #hivm.address_space<gm>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %p = memref.alloc() : memref<2x3xf32, #hivm.address_space<ub>>
    annotation.mark %p {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<2x3xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%gm : memref<2x3xf32, #hivm.address_space<gm>>) outs(%p : memref<2x3xf32, #hivm.address_space<ub>>)
    scf.if %cond {
      %flat0 = memref.collapse_shape %p [[0, 1]] : memref<2x3xf32, #hivm.address_space<ub>> into memref<6xf32, #hivm.address_space<ub>>
      hivm.hir.store ins(%flat0 : memref<6xf32, #hivm.address_space<ub>>) outs(%out : memref<6xf32, #hivm.address_space<gm>>)
    } else {
      %flat1 = memref.collapse_shape %p [[0, 1]] : memref<2x3xf32, #hivm.address_space<ub>> into memref<6xf32, #hivm.address_space<ub>>
      hivm.hir.store ins(%flat1 : memref<6xf32, #hivm.address_space<ub>>) outs(%out : memref<6xf32, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // A failing yield forwards the compact buffer outside the if. Keeping
  // its allocation and seed in the cast's block preserves the later copy-back.
  // CHECK-LABEL: func.func @yield_then_write
  // CHECK: %[[P:.*]] = memref.alloc() : memref<2x8x1xf32
  // CHECK: %[[V:.*]] = memref.subview %[[P]]
  // CHECK-NOT: memref.alloc
  // CHECK-NOT: hivm.hir.copy
  // CHECK: hivm.hir.load {{.*}} outs(%[[V]]
  // CHECK-NEXT: %[[S:.*]] = memref.alloc() : memref<2x3xf32
  // CHECK-NEXT: hivm.hir.copy ins(%[[V]]{{.*}}) outs(%[[S]]
  // CHECK-NEXT: %[[R:.*]] = scf.if
  // CHECK-NEXT: scf.yield %[[S]]
  // CHECK: hivm.hir.load {{.*}} outs(%[[R]]
  // CHECK-NEXT: hivm.hir.copy ins(%[[S]]{{.*}}) outs(%[[V]]
  // CHECK-NEXT: hivm.hir.store ins(%[[V]]
  // CHECK-NEXT: return
  func.func @yield_then_write(%cond: i1, %input: memref<2x3xf32, #hivm.address_space<gm>>, %update: memref<2x3xf32, #hivm.address_space<gm>>, %out: memref<2x3xf32, #hivm.address_space<gm>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %p = memref.alloc() : memref<2x3xf32, #hivm.address_space<ub>>
    annotation.mark %p {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<2x3xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%input : memref<2x3xf32, #hivm.address_space<gm>>) outs(%p : memref<2x3xf32, #hivm.address_space<ub>>)
    %r = scf.if %cond -> (memref<2x3xf32, #hivm.address_space<ub>>) {
      scf.yield %p : memref<2x3xf32, #hivm.address_space<ub>>
    } else {
      %other = memref.alloc() : memref<2x3xf32, #hivm.address_space<ub>>
      scf.yield %other : memref<2x3xf32, #hivm.address_space<ub>>
    }
    hivm.hir.load ins(%update : memref<2x3xf32, #hivm.address_space<gm>>) outs(%r : memref<2x3xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%p : memref<2x3xf32, #hivm.address_space<ub>>) outs(%out : memref<2x3xf32, #hivm.address_space<gm>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // A use nested in a loop anchors the allocation before the loop, not in
  // its body. Each write through the flat view must still reach the source.
  // CHECK-LABEL: func.func @nested_loop_flat_write
  // CHECK: %[[P:.*]] = memref.alloc() : memref<2x8x1xf32
  // CHECK: %[[V:.*]] = memref.subview %[[P]]
  // CHECK-NOT: memref.alloc
  // CHECK-NOT: hivm.hir.copy
  // CHECK: hivm.hir.load {{.*}} outs(%[[V]]
  // CHECK-NEXT: %[[S:.*]] = memref.alloc() : memref<2x3xf32
  // CHECK-NEXT: hivm.hir.copy ins(%[[V]]{{.*}}) outs(%[[S]]
  // CHECK-NEXT: scf.for
  // CHECK-NEXT: %[[FLAT:.*]] = memref.collapse_shape %[[S]]
  // CHECK-NEXT: hivm.hir.load {{.*}} outs(%[[FLAT]]
  // CHECK-NEXT: hivm.hir.copy ins(%[[S]]{{.*}}) outs(%[[V]]
  // CHECK-NEXT: {{^ *}}}
  // CHECK-NEXT: hivm.hir.store ins(%[[V]]
  // CHECK-NEXT: return
  func.func @nested_loop_flat_write(%n: index, %initial: memref<2x3xf32, #hivm.address_space<gm>>, %update: memref<6xf32, #hivm.address_space<gm>>, %out: memref<2x3xf32, #hivm.address_space<gm>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %p = memref.alloc() : memref<2x3xf32, #hivm.address_space<ub>>
    annotation.mark %p {hivm.stride_align_dims = array<i32: 1>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<2x3xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%initial : memref<2x3xf32, #hivm.address_space<gm>>) outs(%p : memref<2x3xf32, #hivm.address_space<ub>>)
    scf.for %i = %c0 to %n step %c1 {
      %flat = memref.collapse_shape %p [[0, 1]] : memref<2x3xf32, #hivm.address_space<ub>> into memref<6xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%update : memref<6xf32, #hivm.address_space<gm>>) outs(%flat : memref<6xf32, #hivm.address_space<ub>>)
    }
    hivm.hir.store ins(%p : memref<2x3xf32, #hivm.address_space<ub>>) outs(%out : memref<2x3xf32, #hivm.address_space<gm>>)
    return
  }
}
