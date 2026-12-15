// RUN: bishengir-opt %s "-hivm-buf-intra-core-gss=buf-solver-version=v2" | FileCheck %s --implicit-check-not=set_flag --implicit-check-not=wait_flag --implicit-check-not=get_buf --implicit-check-not=rls_buf

!gm = memref<16xf16, #hivm.address_space<gm>>
!ub = memref<16xf16, #hivm.address_space<ub>>

// CHECK-LABEL: func.func @forward
func.func @forward(%src: !gm, %dst: !gm) {
  %zero = arith.constant 0 : i64
  %slot = hivm.hir.pointer_cast(%zero) : !ub
  // CHECK: hivm.hir.load
  hivm.hir.load ins(%src : !gm) outs(%slot : !ub)
  // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <[[EVENT:EVENT_ID[0-9]+]]>]
  // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <[[EVENT]]>]
  // CHECK-NEXT: hivm.hir.store
  hivm.hir.store ins(%slot : !ub) outs(%dst : !gm)
  return
}

// The store must finish reading the slot before the next load overwrites it.
// The authored bracket stays in place and does not reserve ID 0 for the
// solver. The forward flag and backward buffer pair use separate ID pools.
// CHECK-LABEL: func.func @reuse_slot
func.func @reuse_slot(%src: !gm, %dst: !gm, %n: index) {
  %zero = arith.constant 0 : i64
  %slot = hivm.hir.pointer_cast(%zero) : !ub
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK: hivm.hir.get_buf[<PIPE_V>, 0, true]
  // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_V>, 0, true]
  hivm.hir.get_buf[<PIPE_V>, 0, true]
  hivm.hir.rls_buf[<PIPE_V>, 0, true]
  // CHECK: scf.for
  scf.for %i = %c0 to %n step %c1 {
    // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, [[BUF:0]], false]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[BUF]], false]
    // CHECK-NEXT: hivm.hir.load
    hivm.hir.load ins(%src : !gm) outs(%slot : !ub)
    // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <[[FWD:EVENT_ID[0-9]+]]>]
    // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <[[FWD]]>]
    // CHECK-NEXT: hivm.hir.store
    hivm.hir.store ins(%slot : !ub) outs(%dst : !gm)
    // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[BUF]], true]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[BUF]], true]
    // CHECK-NEXT: }
  }
  // CHECK: return
  return
}

// A dynamic authored ID also leaves the buffer pool available. The loop
// must still get its own backward pair without an all-pipe barrier.
// CHECK-LABEL: func.func @dynamic_id
func.func @dynamic_id(%src: !gm, %dst: !gm, %n: index, %id: i64) {
  %zero = arith.constant 0 : i64
  %slot = hivm.hir.pointer_cast(%zero) : !ub
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK: hivm.hir.get_buf[<PIPE_V>, %[[ID:[[:alnum:]]+]], true]
  // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_V>, %[[ID]], true]
  hivm.hir.get_buf[<PIPE_V>, %id, true]
  hivm.hir.rls_buf[<PIPE_V>, %id, true]
  // CHECK: scf.for
  scf.for %i = %c0 to %n step %c1 {
    // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, [[BUF:0]], false]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[BUF]], false]
    // CHECK-NEXT: hivm.hir.load
    hivm.hir.load ins(%src : !gm) outs(%slot : !ub)
    // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <[[FWD:EVENT_ID[0-9]+]]>]
    // CHECK-NEXT: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <[[FWD]]>]
    // CHECK-NEXT: hivm.hir.store
    hivm.hir.store ins(%slot : !ub) outs(%dst : !gm)
    // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[BUF]], true]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[BUF]], true]
    // CHECK-NEXT: }
  }
  // CHECK: return
  return
}

// CHECK-LABEL: func.func @same_pipe_writes
func.func @same_pipe_writes(%src: !gm, %other: !gm) {
  %zero = arith.constant 0 : i64
  %slot = hivm.hir.pointer_cast(%zero) : !ub
  // CHECK: hivm.hir.load
  hivm.hir.load ins(%src : !gm) outs(%slot : !ub)
  // CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
  // CHECK-NEXT: hivm.hir.load
  hivm.hir.load ins(%other : !gm) outs(%slot : !ub)
  return
}

// The arms cannot conflict within one iteration. Across iterations either arm
// can consume the other arm's release, including a load followed by a store.
// CHECK-LABEL: func.func @alternate
func.func @alternate(%src: !gm, %dst: !gm, %n: index, %split: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %zero = arith.constant 0 : i64
  %slot = hivm.hir.pointer_cast(%zero) : !ub
  // CHECK: scf.for
  scf.for %i = %c0 to %n step %c1 {
    %cond = arith.cmpi ne, %i, %split : index
    // CHECK: scf.if
    scf.if %cond {
      // CHECK: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%slot : !ub)
      // CHECK: hivm.hir.get_buf[<PIPE_MTE2>, [[READY:[0-9]+]], true]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[READY]], true]
      // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[READY]], false]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[READY]], false]
    } else {
      // CHECK: } else {
      // CHECK: hivm.hir.store
      hivm.hir.store ins(%slot : !ub) outs(%dst : !gm)
      // CHECK: hivm.hir.get_buf[<PIPE_MTE3>, [[REUSE:[0-9]+]], true]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[REUSE]], true]
      // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, [[REUSE]], false]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[REUSE]], false]
    }
  }
  // CHECK: return
  return
}

// The final while-condition load executes even when the body is skipped.
// Reentering the while must reuse the same release from the actual body.
// CHECK-LABEL: func.func @nested_while_phases
func.func @nested_while_phases(%src: !gm, %dst: !gm, %n: index) {
  %zero = arith.constant 0 : i64
  %slot = hivm.hir.pointer_cast(%zero) : !ub
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK: scf.for
  scf.for %outer = %c0 to %n step %c1 {
    // CHECK: scf.while
    %result = scf.while (%i = %c0) : (index) -> index {
      // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%slot : !ub)
      // CHECK-NEXT: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE3>, <[[EVENT:EVENT_ID[0-9]+]]>]
      %cont = arith.cmpi ult, %i, %n : index
      // CHECK: hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_MTE3>, <[[EVENT]]>]
      // CHECK: scf.condition
      scf.condition(%cont) %i : index
    } do {
    ^bb0(%j: index):
      // CHECK: hivm.hir.store
      hivm.hir.store ins(%slot : !ub) outs(%dst : !gm)
      // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[BACK:[0-9]+]], true]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[BACK]], true]
      %next = arith.addi %j, %c1 : index
      // CHECK: hivm.hir.get_buf[<PIPE_MTE2>, [[BACK]], false]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[BACK]], false]
      // CHECK-NEXT: scf.yield
      scf.yield %next : index
    }
  }
  // CHECK: return
  return
}
