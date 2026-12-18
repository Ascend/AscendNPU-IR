// RUN: bishengir-opt %s -hivm-buf-intra-core-gss=buf-solver-version=v2 | FileCheck %s --check-prefixes=CHECK,SHARE
// RUN: bishengir-opt %s '-hivm-buf-intra-core-gss=buf-solver-version=v2 allow-id-sharing=false' | FileCheck %s --check-prefixes=CHECK,PRIVATE

!gm = memref<16xf16, #hivm.address_space<gm>>
!ub = memref<16xf16, #hivm.address_space<ub>>

// Put load and store on different paths so both directed loop-carried
// dependencies remain after graph coverage is checked.
func.func @sequential_loops(%src: !gm, %dst: !gm, %n: index, %pick: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0 : i64
  %a = hivm.hir.pointer_cast(%zero) : !ub
  // CHECK: scf.for
  scf.for %i = %c0 to %n step %c1 {
    %selected = arith.cmpi eq, %i, %pick : index
    scf.if %selected {
      // CHECK: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%a : !ub)
      // SHARE: hivm.hir.rls_buf[<PIPE_MTE2>, 0, true]
      // SHARE-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, 0, false]
      // PRIVATE: hivm.hir.rls_buf[<PIPE_MTE2>, 6, true]
      // PRIVATE-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, 6, false]
    } else {
      // CHECK: hivm.hir.store
      hivm.hir.store ins(%a : !ub) outs(%dst : !gm)
      // SHARE: hivm.hir.rls_buf[<PIPE_MTE3>, 2, true]
      // SHARE-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, 2, false]
      // PRIVATE: hivm.hir.rls_buf[<PIPE_MTE3>, 7, true]
      // PRIVATE-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, 7, false]
    }
  }

  %stride = arith.constant 32 : i64
  %b = hivm.hir.pointer_cast(%stride) : !ub
  // CHECK: scf.for
  scf.for %i = %c0 to %n step %c1 {
    %selected = arith.cmpi eq, %i, %pick : index
    scf.if %selected {
      // CHECK: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%b : !ub)
      // SHARE: hivm.hir.rls_buf[<PIPE_MTE2>, 0, true]
      // SHARE-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, 0, false]
      // PRIVATE: hivm.hir.rls_buf[<PIPE_MTE2>, 4, true]
      // PRIVATE-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, 4, false]
    } else {
      // CHECK: hivm.hir.store
      hivm.hir.store ins(%b : !ub) outs(%dst : !gm)
      // SHARE: hivm.hir.rls_buf[<PIPE_MTE3>, 2, true]
      // SHARE-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, 2, false]
      // PRIVATE: hivm.hir.rls_buf[<PIPE_MTE3>, 5, true]
      // PRIVATE-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, 5, false]
    }
  }

  // The two-slot pairs take IDs 0 and 1 for MTE2 to MTE3 and 2 and 3
  // for the reverse direction. Only the same direction can reuse a slot.
  // CHECK: scf.for
  scf.for %i = %c0 to %n step %c1 {
    // CHECK: [[ZERO:%.*]] = arith.constant 0 : i64
    // CHECK-NEXT: [[ONE:%.*]] = arith.constant 1 : i64
    // CHECK-NEXT: [[FWD:%.*]] = arith.select {{.*}}, [[ZERO]], [[ONE]]
    // CHECK: [[TWO:%.*]] = arith.constant 2 : i64
    // CHECK-NEXT: [[THREE:%.*]] = arith.constant 3 : i64
    // CHECK-NEXT: [[BACK:%.*]] = arith.select {{.*}}, [[TWO]], [[THREE]]
    %slot = hivm.hir.pointer_cast(%zero, %stride) : !ub
    annotation.mark %slot {hivm.multi_buffer = 2 : i32} : !ub
    %selected = arith.cmpi eq, %i, %pick : index
    // CHECK: hivm.hir.get_buf[<PIPE_MTE2>, [[BACK]], false]
    // CHECK: hivm.hir.get_buf[<PIPE_MTE3>, [[FWD]], false]
    // CHECK: scf.if
    scf.if %selected {
      hivm.hir.load ins(%src : !gm) outs(%slot : !ub)
    } else {
      hivm.hir.store ins(%slot : !ub) outs(%dst : !gm)
    }
    // CHECK: hivm.hir.rls_buf[<PIPE_MTE3>, [[BACK]], true]
    // CHECK: hivm.hir.rls_buf[<PIPE_MTE2>, [[FWD]], true]
  }
  return
}
