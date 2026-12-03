// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_950z -hivm-graph-sync-solver=solver-version=v2 | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_950z -hivm-graph-sync-solver=solver-version=v1 | FileCheck %s

// Two sequential inner schedules use separate five-slot pools. Their
// Free lifetimes allow reuse of the eight-ID bank. Reserving both groups
// for the entire outer loop would require ten IDs and fail allocation.

!gm = memref<16x16xf16, #hivm.address_space<gm>>
!l1 = memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
!cc = memref<1x1x16x16xf32, #hivm.address_space<cc>>

module attributes {hivm.load_buffer_pool = true} {
  // CHECK-LABEL: func.func @sequential_free_banks
  func.func @sequential_free_banks(%src: !gm, %outer_bound: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c5 = arith.constant 5 : index
    %c16 = arith.constant 16 : index
    %a0 = arith.constant 0 : i64
    %a1 = arith.constant 512 : i64
    %a2 = arith.constant 1024 : i64
    %a3 = arith.constant 1536 : i64
    %a4 = arith.constant 2048 : i64
    %a5 = arith.constant 2560 : i64
    %a6 = arith.constant 3072 : i64
    %a7 = arith.constant 3584 : i64
    %a8 = arith.constant 4096 : i64
    %a9 = arith.constant 4608 : i64
    %init = arith.constant true
    %out_a = hivm.hir.pointer_cast(%a0) : !cc
    %out_b = hivm.hir.pointer_cast(%a3) : !cc
    // A merged seed/drain is legal if the independent loops reuse IDs.
    // CHECK-COUNT-5: hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID
    scf.for %outer = %c0 to %outer_bound step %c1 {
      scf.for %i = %c0 to %c5 step %c1 {
        %root = hivm.hir.pointer_cast(%a0, %a1, %a2, %a3, %a4) {hivm.experimental_buffer_slots} : !l1
        %w = hivm.hir.experimental.pool_slot %root[%i] : !l1
        // CHECK: hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, %
        // CHECK: hivm.hir.nd2nz
        // CHECK: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, %
        hivm.hir.nd2nz ins(%src : !gm) outs(%w : !l1)
        annotation.mark %w {hivm.experimental_pool_ready} : !l1
        %r = hivm.hir.experimental.pool_slot %root[%i] : !l1
        hivm.hir.mmadL1 ins(%r, %r, %init, %c16, %c16, %c16 : !l1, !l1, i1, index, index, index) outs(%out_a : !cc)
        annotation.mark %r {hivm.experimental_pool_release} : !l1
      } {hivm.cv_pipelined_loop}
      scf.for %j = %c0 to %c5 step %c1 {
        %root = hivm.hir.pointer_cast(%a5, %a6, %a7, %a8, %a9) {hivm.experimental_buffer_slots} : !l1
        %w = hivm.hir.experimental.pool_slot %root[%j] : !l1
        // CHECK: hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, %
        // CHECK: hivm.hir.nd2nz
        // CHECK: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, %
        hivm.hir.nd2nz ins(%src : !gm) outs(%w : !l1)
        annotation.mark %w {hivm.experimental_pool_ready} : !l1
        %r = hivm.hir.experimental.pool_slot %root[%j] : !l1
        hivm.hir.mmadL1 ins(%r, %r, %init, %c16, %c16, %c16 : !l1, !l1, i1, index, index, index) outs(%out_b : !cc)
        annotation.mark %r {hivm.experimental_pool_release} : !l1
      } {hivm.cv_pipelined_loop}
      // CHECK-COUNT-5: hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID
    }
    // CHECK: return
    return
  }
}
