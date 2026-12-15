// RUN: bishengir-opt %s -hivm-buf-intra-core-gss=buf-solver-version=v2 | FileCheck %s
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss=buf-solver-version=v2 -hivm-lower-multi-buffer-counter -o /dev/null

!gm = memref<16xf16, #hivm.address_space<gm>>
!ub = memref<16xf16, #hivm.address_space<ub>>

// CHECK-LABEL: func.func @double_buffer
func.func @double_buffer(%src: !gm, %dst: !gm, %n: index) {
  %zero = arith.constant 0 : i64
  %stride = arith.constant 32 : i64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %slot = hivm.hir.pointer_cast(%zero, %stride) : !ub
    annotation.mark %slot {hivm.multi_buffer = 2 : i32} : !ub
    // CHECK: [[COUNTER:%[0-9]+]] = hivm.hir.multi_buffer_counter
    // CHECK: [[PERIOD:%[a-zA-Z0-9_]+]] = arith.constant 2 : i64
    // CHECK: arith.remui [[COUNTER]], [[PERIOD]] : i64
    // CHECK: hivm.hir.get_buf[<PIPE_MTE2>, [[SLOT:%[a-zA-Z0-9_]+]], false]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[SLOT]], false]
    // CHECK-NEXT: hivm.hir.load
    hivm.hir.load ins(%src : !gm) outs(%slot : !ub)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE3>]
    // CHECK-NEXT: hivm.hir.store
    hivm.hir.store ins(%slot : !ub) outs(%dst : !gm)
    // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[SLOT]], true]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[SLOT]], true]
  }
  return
}

// CHECK-LABEL: func.func @triple_buffer
func.func @triple_buffer(%src: !gm, %dst: !gm, %n: index) {
  %zero = arith.constant 0 : i64
  %stride = arith.constant 32 : i64
  %last = arith.constant 64 : i64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %slot = hivm.hir.pointer_cast(%zero, %stride, %last) : !ub
    annotation.mark %slot {hivm.multi_buffer = 3 : i32} : !ub
    // CHECK: [[COUNTER:%[0-9]+]] = hivm.hir.multi_buffer_counter
    // CHECK: [[PERIOD:%[a-zA-Z0-9_]+]] = arith.constant 3 : i64
    // CHECK: arith.remui [[COUNTER]], [[PERIOD]] : i64
    // CHECK: hivm.hir.get_buf[<PIPE_MTE2>, [[SLOT:%[a-zA-Z0-9_]+]], false]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[SLOT]], false]
    // CHECK-NEXT: hivm.hir.load
    hivm.hir.load ins(%src : !gm) outs(%slot : !ub)
    // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE3>]
    // CHECK-NEXT: hivm.hir.store
    hivm.hir.store ins(%slot : !ub) outs(%dst : !gm)
    // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[SLOT]], true]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[SLOT]], true]
  }
  return
}

// Both 32-byte ranges overlap, so even different iterations can conflict.
// CHECK-LABEL: func.func @overlapping_slots
func.func @overlapping_slots(%src: !gm, %dst: !gm, %n: index) {
  %zero = arith.constant 0 : i64
  %overlap = arith.constant 16 : i64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %slot = hivm.hir.pointer_cast(%zero, %overlap) : !ub
    annotation.mark %slot {hivm.multi_buffer = 2 : i32} : !ub
    // CHECK: hivm.hir.get_buf[<PIPE_MTE2>, [[SLOT:[0-9]+]], false]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[SLOT]], false]
    // CHECK-NEXT: hivm.hir.load
    hivm.hir.load ins(%src : !gm) outs(%slot : !ub)
    // CHECK: hivm.hir.store
    hivm.hir.store ins(%slot : !ub) outs(%dst : !gm)
    // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[SLOT]], true]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[SLOT]], true]
  }
  return
}

// The store reads the opposite slot, so iteration i can conflict with i+1.
// Selecting the same ID list by each iteration's counter would miss that edge.
// CHECK-LABEL: func.func @opposite_phases
func.func @opposite_phases(%src: !gm, %dst: !gm, %n: index) {
  %zero = arith.constant 0 : i64
  %stride = arith.constant 32 : i64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    %write = hivm.hir.pointer_cast(%zero, %stride) : !ub
    annotation.mark %write {hivm.multi_buffer = 2 : i32} : !ub
    %read = hivm.hir.pointer_cast(%stride, %zero) : !ub
    annotation.mark %read {hivm.multi_buffer = 2 : i32} : !ub
    // CHECK: hivm.hir.get_buf[<PIPE_MTE2>, [[ID:[0-9]+]], false]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[ID]], false]
    // CHECK-NEXT: hivm.hir.load
    hivm.hir.load ins(%src : !gm) outs(%write : !ub)
    // CHECK: hivm.hir.store
    hivm.hir.store ins(%read : !ub) outs(%dst : !gm)
    // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[ID]], true]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[ID]], true]
  }
  return
}

// Iterations 0 and 3 reuse the same triple-buffered address but different
// double-buffered addresses. No bracket executes in iterations 1 and 2.
// CHECK-LABEL: func.func @conditional_rotations
func.func @conditional_rotations(%src: !gm, %dst1: !gm, %dst2: !gm, %n: index) {
  %z = arith.constant 0 : i64
  %s = arith.constant 32 : i64
  %t = arith.constant 64 : i64
  %u = arith.constant 96 : i64
  %v = arith.constant 128 : i64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  scf.for %i = %c0 to %n step %c1 {
    // CHECK: [[COUNTER:%[0-9]+]] = hivm.hir.multi_buffer_counter
    // CHECK: [[THREE:%[a-zA-Z0-9_]+]] = arith.constant 3 : i64
    // CHECK: arith.remui [[COUNTER]], [[THREE]] : i64
    // CHECK: arith.select
    // CHECK: [[Y:%[0-9]+]] = arith.select
    // CHECK: [[TWO:%[a-zA-Z0-9_]+]] = arith.constant 2 : i64
    // CHECK: arith.remui [[COUNTER]], [[TWO]] : i64
    // CHECK: [[X:%[0-9]+]] = arith.select
    %x = hivm.hir.pointer_cast(%z, %s) : !ub
    annotation.mark %x {hivm.multi_buffer = 2 : i32} : !ub
    %y = hivm.hir.pointer_cast(%t, %u, %v) : !ub
    annotation.mark %y {hivm.multi_buffer = 3 : i32} : !ub
    %phase = arith.remui %i, %c3 : index
    %active = arith.cmpi eq, %phase, %c0 : index
    scf.if %active {
      // CHECK: hivm.hir.get_buf[<PIPE_MTE2>, [[X]], false]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[X]], false]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%x : !ub)
      // CHECK: hivm.hir.get_buf[<PIPE_MTE2>, [[Y]], false]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[Y]], false]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%y : !ub)
      // CHECK: hivm.hir.store
      // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[Y]], true]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[Y]], true]
      hivm.hir.store ins(%y : !ub) outs(%dst1 : !gm)
      // CHECK: hivm.hir.store
      // CHECK-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[X]], true]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[X]], true]
      hivm.hir.store ins(%x : !ub) outs(%dst2 : !gm)
    }
  }
  return
}
