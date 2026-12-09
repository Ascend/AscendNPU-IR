// RUN: bishengir-opt "-hivm-graph-sync-solver=solver-version=v1" -split-input-file %s | FileCheck %s
// RUN: bishengir-opt "-hivm-graph-sync-solver=solver-version=v2" -split-input-file %s | FileCheck %s

// An MmadL1 without any recorded L0/L1 edge still has to carry the back-pipe
// event ids of the function-scoped M->MTE1 seed/drain pair. Without them the
// lowering falls back to -1 and the template seeds/drains the same events a
// second time, which lets MTE1 overwrite L0 while a previous MMAD still reads.
module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
  // CHECK-LABEL: func.func @test_mmad_l1_no_conflict_back_pipe_args
  func.func @test_mmad_l1_no_conflict_back_pipe_args()
      attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %c0_i64 = arith.constant 0 : i64
    %c16384_i64 = arith.constant 16384 : i64
    %true = arith.constant true
    %c32 = arith.constant 32 : index
    %c256 = arith.constant 256 : index

    // pointer_cast only: no DMA producer, so the solver records no L0/L1 edge
    // for this MMAD and it has no entry in the per-MMAD sync args map.
    %bufA = hivm.hir.pointer_cast(%c0_i64) : memref<16x2x16x16xf16, #hivm.address_space<cbuf>>
    %bufB = hivm.hir.pointer_cast(%c16384_i64) : memref<16x16x16x16xf16, #hivm.address_space<cbuf>>
    %bufC = hivm.hir.pointer_cast(%c0_i64) : memref<16x2x16x16xf32, #hivm.address_space<cc>>

    // Function-scoped seed of the L0 ping-pong events, plus the -1 default the
    // other sync args keep.
    // CHECK-DAG: hivm.hir.set_flag[<PIPE_M>, <PIPE_MTE1>, <EVENT_ID0>]
    // CHECK-DAG: hivm.hir.set_flag[<PIPE_M>, <PIPE_MTE1>, <EVENT_ID1>]
    // CHECK-DAG: arith.constant -1 : i64
    // The first five args stay -1; the two back-pipe events are the ids of the
    // pair above.
    // CHECK: hivm.hir.mmadL1
    // CHECK-SAME: sync_related_args(%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %c0_i64{{(_[0-9]+)?}}, %c1_i64{{(_[0-9]+)?}} : i64, i64, i64, i64, i64, i64, i64)
    hivm.hir.mmadL1
        ins(%bufA, %bufB, %true, %c32, %c256, %c256 :
            memref<16x2x16x16xf16, #hivm.address_space<cbuf>>,
            memref<16x16x16x16xf16, #hivm.address_space<cbuf>>,
            i1, index, index, index)
        outs(%bufC : memref<16x2x16x16xf32, #hivm.address_space<cc>>)

    // Function-scoped drain of the same events.
    // CHECK: hivm.hir.wait_flag[<PIPE_M>, <PIPE_MTE1>, <EVENT_ID0>]
    // CHECK: hivm.hir.wait_flag[<PIPE_M>, <PIPE_MTE1>, <EVENT_ID1>]
    return
  }
}
