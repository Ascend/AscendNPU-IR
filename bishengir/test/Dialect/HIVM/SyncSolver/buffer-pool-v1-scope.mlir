// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_950z -hivm-graph-sync-solver=solver-version=v1 | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_950z -hivm-graph-sync-solver=solver-version=v2 | FileCheck %s

// An unused pool_slot must leave ordinary dynamic events alone in both
// solvers. An unused slot cannot reserve any event IDs.

!l1 = memref<1x1x16x16xf16, #hivm.address_space<cbuf>>

module {
  // CHECK-LABEL: func.func @unused_pool_leaves_existing_events_alone
  func.func @unused_pool_leaves_existing_events_alone(%event: i64) {
    %a0 = arith.constant 0 : i64
    %a1 = arith.constant 512 : i64
    %i = arith.constant 0 : index
    %root = hivm.hir.pointer_cast(%a0, %a1) : !l1
    %unused = hivm.hir.experimental.pool_slot %root[%i] : !l1
    // CHECK: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, %[[EVENT:[a-zA-Z0-9_]+]]]
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, %event]
    // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE1>, %[[EVENT]]]
    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE1>, %event]
    return
  }
}
