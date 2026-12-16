// RUN: bishengir-opt %s "-hivm-buf-intra-core-gss=buf-solver-version=v1" | FileCheck %s --check-prefixes=CHECK,V1,V1OFF --implicit-check-not=get_buf --implicit-check-not=rls_buf
// RUN: bishengir-opt %s "-hivm-buf-intra-core-gss=buf-solver-version=v1 merge-buffer-brackets=true" | FileCheck %s --check-prefixes=CHECK,V1 --implicit-check-not=get_buf --implicit-check-not=rls_buf
// RUN: bishengir-opt %s "-hivm-buf-intra-core-gss=buf-solver-version=v1 allow-id-sharing=false" | FileCheck %s --check-prefix=PRIVATE
// RUN: bishengir-opt %s "-hivm-buf-intra-core-gss=buf-solver-version=v2" | FileCheck %s --check-prefixes=CHECK,V2 --implicit-check-not=get_buf --implicit-check-not=rls_buf
// RUN: bishengir-opt %s "-hivm-buf-intra-core-gss=buf-solver-version=v2 merge-buffer-brackets=true" | FileCheck %s --check-prefixes=CHECK,V2 --implicit-check-not=get_buf --implicit-check-not=rls_buf

!gm = memref<16xf16, #hivm.address_space<gm>>
!ub = memref<16xf16, #hivm.address_space<ub>>
// CHECK-LABEL: func.func @two_slots
// PRIVATE-LABEL: func.func @two_slots
func.func @two_slots(%src: !gm, %dst: !gm, %n: index, %split: index) {
  %z = arith.constant 0 : i64
  %s = arith.constant 32 : i64
  %s2 = arith.constant 64 : i64
  %s3 = arith.constant 96 : i64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %n step %c1 {
    // With sharing disabled, V1 allocates a separate ID list per component.
    // PRIVATE: arith.remui
    // PRIVATE: [[P0:%[^ ]+]] = arith.constant 0 : i64
    // PRIVATE-NEXT: [[P1:%[^ ]+]] = arith.constant 1 : i64
    // PRIVATE-NEXT: [[FIRST:%[^ ]+]] = arith.select {{.*}}, [[P0]], [[P1]]
    // PRIVATE: [[P2:%[^ ]+]] = arith.constant 2 : i64
    // PRIVATE-NEXT: [[P3:%[^ ]+]] = arith.constant 3 : i64
    // PRIVATE-NEXT: [[SECOND:%[^ ]+]] = arith.select {{.*}}, [[P2]], [[P3]]
    // V2 synchronizes both loads and stores at the branch boundaries.
    // Each pipe direction has its own pair of rotating IDs.
    // V2: arith.remui
    // V2: [[ZERO:%[^ ]+]] = arith.constant 0 : i64
    // V2-NEXT: [[ONE:%[^ ]+]] = arith.constant 1 : i64
    // V2-NEXT: [[FWD:%[^ ]+]] = arith.select {{.*}}, [[ZERO]], [[ONE]]
    // V2: [[TWO:%[^ ]+]] = arith.constant 2 : i64
    // V2-NEXT: [[THREE:%[^ ]+]] = arith.constant 3 : i64
    // V2-NEXT: [[BACK:%[^ ]+]] = arith.select {{.*}}, [[TWO]], [[THREE]]
    %a = hivm.hir.pointer_cast(%z, %s) : !ub
    annotation.mark %a {hivm.multi_buffer = 2 : i32} : !ub
    %b = hivm.hir.pointer_cast(%s2, %s3) : !ub
    annotation.mark %b {hivm.multi_buffer = 2 : i32} : !ub
    %pick = arith.cmpi eq, %i, %split : index
    // V2: hivm.hir.get_buf[<PIPE_MTE2>, [[BACK]], false]
    // V2-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[BACK]], false]
    // V2-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[FWD]], false]
    // V2-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[FWD]], false]
    // V2-NEXT: scf.if
    scf.if %pick {
      // V1 reuses one selector. The intervening mode 1 pair prevents
      // merging the two mode 0 pairs on that same stream.
      // PRIVATE: hivm.hir.get_buf[<PIPE_MTE2>, [[FIRST]], false]
      // V1: hivm.hir.get_buf[<PIPE_MTE2>, [[A:%[^,]+]], false]
      // V1-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[A]], false]
      // V2-NEXT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%a : !ub)
      // V1-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, [[A]], true]
      // V1-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[A]], true]
      // V1-NEXT: hivm.hir.pipe_barrier[<PIPE_MTE2>]
      // PRIVATE: hivm.hir.get_buf[<PIPE_MTE2>, [[SECOND]], false]
      // V1-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, [[A]], false]
      // V1-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[A]], false]
      // CHECK-NEXT: hivm.hir.load
      hivm.hir.load ins(%src : !gm) outs(%b : !ub)
      // V1-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, [[A]], true]
      // V1-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[A]], true]
    } else {
      // CHECK: } else {
      // CHECK: hivm.hir.pipe_barrier[<PIPE_MTE3>]
      // V1-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[A]], false]
      // V1-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[A]], false]
      // CHECK-NEXT: hivm.hir.store
      // PRIVATE: hivm.hir.get_buf[<PIPE_MTE3>, [[FIRST]], false]
      hivm.hir.store ins(%a : !ub) outs(%dst : !gm)
      // V1-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[A]], true]
      // V1-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[A]], true]
      // The authored instructions are absent from Sync IR. V1 keeps both store
      // brackets when their anchors are separated by this gap in MLIR.
      // CHECK-NEXT: hivm.hir.get_buf[<PIPE_V>, 7, false]
      hivm.hir.get_buf[<PIPE_V>, 7, false]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_V>, 7, false]
      hivm.hir.rls_buf[<PIPE_V>, 7, false]
      // CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_MTE3>]
      // V1-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[A]], false]
      // V1-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[A]], false]
      // CHECK-NEXT: hivm.hir.store
      // PRIVATE: hivm.hir.get_buf[<PIPE_MTE3>, [[SECOND]], false]
      hivm.hir.store ins(%b : !ub) outs(%dst : !gm)
      // V1-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[A]], true]
      // V1-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[A]], true]
    }
    // V2-NEXT: }
    // V2-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[BACK]], true]
    // V2-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[BACK]], true]
    // V2-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, [[FWD]], true]
    // V2-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[FWD]], true]
  }
  // CHECK: return
  return
}

// Both stores depend on one load, so V1 groups both edges even when
// sharing between components is disabled. The two signals can merge.
// CHECK-LABEL: func.func @fanout
// PRIVATE-LABEL: func.func @fanout
func.func @fanout(%src: !gm, %dst0: !gm, %dst1: !gm) {
  %zero = arith.constant 0 : i64
  %slot = hivm.hir.pointer_cast(%zero) : !ub
  // V1: hivm.hir.load
  hivm.hir.load ins(%src : !gm) outs(%slot : !ub)
  // V1-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, [[ID:[0-9]+]], true]
  // V1-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[ID]], true]
  // V1OFF-NEXT: hivm.hir.get_buf[<PIPE_MTE2>, [[ID]], true]
  // V1OFF-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[ID]], true]
  // PRIVATE: hivm.hir.get_buf[<PIPE_MTE2>, 0, true]
  // PRIVATE: hivm.hir.get_buf[<PIPE_MTE2>, 0, true]
  // V1-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[ID]], false]
  // V1OFF-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[ID]], false]
  // PRIVATE: hivm.hir.get_buf[<PIPE_MTE3>, 0, false]
  // V1-NEXT: hivm.hir.store
  hivm.hir.store ins(%slot : !ub) outs(%dst0 : !gm)
  // V1OFF-NEXT: hivm.hir.get_buf[<PIPE_MTE3>, [[ID]], false]
  // V1-NEXT: hivm.hir.rls_buf[<PIPE_MTE3>, [[ID]], false]
  // PRIVATE: hivm.hir.get_buf[<PIPE_MTE3>, 0, false]
  // V1-NEXT: hivm.hir.store
  hivm.hir.store ins(%slot : !ub) outs(%dst1 : !gm)
  return
}
