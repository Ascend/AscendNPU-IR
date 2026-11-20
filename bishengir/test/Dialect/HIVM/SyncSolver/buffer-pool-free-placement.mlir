// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_950z -hivm-graph-sync-solver=solver-version=v2 | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_950z -hivm-graph-sync-solver=solver-version=v1 | FileCheck %s

// Either of two optional padding branches can write the slot before the
// DMA. The slot-indexed Free wait must execute before the first branch
// so both writes are protected, including when one guard is false. The
// separate padding wait must still receive its own release from MTE1.

!gm = memref<16x16xf16, #hivm.address_space<gm>>
!l1 = memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
!cc = memref<1x1x16x16xf32, #hivm.address_space<cc>>

module {
  // CHECK-LABEL: func.func @free_precedes_both_padding_branches
  // CHECK-SAME: %[[FIRST:arg[0-9]+]]: i1, %[[SECOND:arg[0-9]+]]: i1
  func.func @free_precedes_both_padding_branches(%src: !gm, %first: i1, %second: i1) {
    %zero = arith.constant 0.0 : f16
    %one = arith.constant 1.0 : f16
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c16 = arith.constant 16 : index
    %a0 = arith.constant 0 : i64
    %a1 = arith.constant 512 : i64
    %init = arith.constant true
    %out = hivm.hir.pointer_cast(%a0) : !cc
    // CHECK: scf.for %[[IV:[a-zA-Z0-9_]+]] =
    // CHECK: %[[FREE:[a-zA-Z0-9_]+]] = arith.index_cast %[[IV]] : index to i64
    scf.for %i = %c0 to %c2 step %c1 {
      %root = hivm.hir.pointer_cast(%a0, %a1) : !l1
      %w = hivm.hir.experimental.pool_slot %root[%i] : !l1
      // Wait once before the earliest write, even when either guard is false.
      // CHECK-DAG: hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, %[[FREE]]]
      // CHECK-DAG: hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, %[[PADDING_FREE:[a-zA-Z0-9_]+]]]
      // CHECK: scf.if %[[FIRST]]
      scf.if %first {
        hivm.hir.vbrc ins(%zero : f16) outs(%w : !l1)
      }
      // CHECK-NOT: hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, %[[FREE]]]
      // CHECK: scf.if %[[SECOND]]
      scf.if %second {
        hivm.hir.vbrc ins(%one : f16) outs(%w : !l1)
      }
      // CHECK-NOT: hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, %[[FREE]]]
      // CHECK: hivm.hir.nd2nz
      hivm.hir.nd2nz ins(%src : !gm) outs(%w : !l1)
      %r = hivm.hir.experimental.pool_slot %root[%i] : !l1
      // CHECK: hivm.hir.mmadL1
      // CHECK-SAME: sync_related_args({{[^,]+}}, {{[^,]+}}, {{[^,]+}}, %[[FREE]],
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE1>, <PIPE_MTE2>, %[[PADDING_FREE]]]
      hivm.hir.mmadL1 ins(%r, %r, %init, %c16, %c16, %c16 : !l1, !l1, i1, index, index, index) outs(%out : !cc)
    } {hivm.cv_pipelined_loop}
    return
  }
}
