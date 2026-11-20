// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_950z -hivm-graph-sync-solver=solver-version=v2 > %t.out
// RUN: FileCheck %s --check-prefixes=CHECK,LOW-BANK < %t.out || FileCheck %s --check-prefixes=CHECK,HIGH-BANK < %t.out
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_950z -hivm-graph-sync-solver=solver-version=v1 > %t.out
// RUN: FileCheck %s --check-prefixes=CHECK,LOW-BANK < %t.out || FileCheck %s --check-prefixes=CHECK,HIGH-BANK < %t.out

// The pool producer issues one iteration ahead of its consumer. During
// warmup, the first Ready event is still pending when the ordinary DMA
// runs. Its handshake must use the ID outside the seven pool Ready IDs.

!gm = memref<16x16xf16, #hivm.address_space<gm>>
!l1 = memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
!cc = memref<1x1x16x16xf32, #hivm.address_space<cc>>

module attributes {hivm.load_buffer_pool = true} {
  // CHECK-LABEL: func.func @ready_survives_skipped_consumer
  func.func @ready_survives_skipped_consumer(%pool_src: !gm, %ordinary_src: !gm) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7 : index
    %c8 = arith.constant 8 : index
    %c16 = arith.constant 16 : index
    %a0 = arith.constant 0 : i64
    %a1 = arith.constant 512 : i64
    %a2 = arith.constant 1024 : i64
    %a3 = arith.constant 1536 : i64
    %a4 = arith.constant 2048 : i64
    %a5 = arith.constant 2560 : i64
    %a6 = arith.constant 3072 : i64
    %a7 = arith.constant 3584 : i64
    %init = arith.constant true
    %pool_out = hivm.hir.pointer_cast(%a0) : !cc
    %ordinary_out = hivm.hir.pointer_cast(%a3) : !cc
    %ordinary = hivm.hir.pointer_cast(%a7) : !l1
    // Two contiguous allocations are possible: pool IDs 0–6 with ordinary
    // ID 7, or pool IDs 1–7 with ordinary ID 0.
    // CHECK: scf.for %[[IV:[a-zA-Z0-9_]+]] =
    // LOW-BANK: %[[ISSUE:[a-zA-Z0-9_]+]] = arith.index_cast %[[IV]] : index to i64
    // HIGH-BANK: %[[BASE:[a-zA-Z0-9_]+]] = arith.constant 1 : index
    // HIGH-BANK: %[[OFFSET:[a-zA-Z0-9_]+]] = arith.addi %[[IV]], %[[BASE]]
    // HIGH-BANK: %[[ISSUE:[a-zA-Z0-9_]+]] = arith.index_cast %[[OFFSET]] : index to i64
    scf.for %i = %c0 to %c8 step %c1 {
      %root = hivm.hir.pointer_cast(%a0, %a1, %a2, %a3, %a4, %a5, %a6) {hivm.experimental_buffer_slots} : !l1
      %issue = arith.cmpi ult, %i, %c7 : index
      scf.if %issue {
        %w = hivm.hir.experimental.pool_slot %root[%i] : !l1
        // The Ready set for iteration 0 must survive until iteration 1.
        // CHECK: hivm.hir.nd2nz
        // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, %[[ISSUE]]]
        hivm.hir.nd2nz ins(%pool_src : !gm) outs(%w : !l1)
        annotation.mark %w {hivm.experimental_pool_ready} : !l1
      }
      %consume = arith.cmpi ugt, %i, %c0 : index
      scf.if %consume {
        %slot = arith.subi %i, %c1 : index
        %r = hivm.hir.experimental.pool_slot %root[%slot] : !l1
        hivm.hir.mmadL1 ins(%r, %r, %init, %c16, %c16, %c16 : !l1, !l1, i1, index, index, index) outs(%pool_out : !cc)
        annotation.mark %r {hivm.experimental_pool_release} : !l1
      }
      // An ordinary Ready edge executes even during warmup and needs the
      // only ID outside the seven live pool IDs.
      // CHECK: hivm.hir.nd2nz
      // LOW-BANK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID7>]
      // HIGH-BANK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
      hivm.hir.nd2nz ins(%ordinary_src : !gm) outs(%ordinary : !l1)
      hivm.hir.mmadL1 ins(%ordinary, %ordinary, %init, %c16, %c16, %c16 : !l1, !l1, i1, index, index, index) outs(%ordinary_out : !cc)
    } {hivm.cv_pipelined_loop}
    return
  }
}
