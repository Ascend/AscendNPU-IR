// RUN: bishengir-opt %s "-hivm-buf-intra-core-gss=buf-solver-version=v2" | FileCheck %s

!gm = memref<16xf16, #hivm.address_space<gm>>
!ub = memref<16xf16, #hivm.address_space<ub>>

// The skipped iteration mirrors the loop-carried wait at the start of the
// first else block and the signal at the end of the second else block.
// CHECK-LABEL: func.func @sibling_if_backward
func.func @sibling_if_backward(%src: !gm, %dst: !gm, %n: index, %skip: index) {
  %zero = arith.constant 0 : i64
  %slot = hivm.hir.pointer_cast(%zero) : !ub
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK: scf.for
  scf.for %i = %c0 to %n step %c1 {
    %enabled = arith.cmpi ne, %i, %skip : index
    // CHECK: scf.if
    scf.if %enabled {
      // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, [[BUF:[0-9]+]], false]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[BUF]], false]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%slot : !ub)
    }
    // CHECK-NEXT: } else {
    // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, [[BUF]], false]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[BUF]], false]
    // CHECK: scf.if
    scf.if %enabled {
      // CHECK-NEXT: hivm.hir.store
      hivm.hir.store ins(%slot : !ub) outs(%dst : !gm)
      // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[BUF]], true]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[BUF]], true]
    }
    // CHECK-NEXT: } else {
    // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[BUF]], true]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[BUF]], true]
  }
  return
}
