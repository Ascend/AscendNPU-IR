// RUN: bishengir-opt %s -hivm-delayed-cross-core-gss | FileCheck %s --check-prefixes=CHECK,DISTINCT
// RUN: sed 's/} {autoblockify.subloop}/}/g' %s | bishengir-opt -hivm-delayed-cross-core-gss | FileCheck %s --check-prefixes=CHECK,REPEAT --implicit-check-not='flag = %'
// RUN: sed 's/} {hivm.cv_pipelined_loop}/}/g' %s | bishengir-opt -hivm-delayed-cross-core-gss | FileCheck %s --check-prefixes=CHECK,REPEAT --implicit-check-not='flag = %'
// A third CV loop without anchors still counts even though the mix IR skips it.
// RUN: sed 's/} {autoblockify.subloop}/scf.for %extra = %c0 to %c2 step %c1 { scf.yield } {hivm.cv_pipelined_loop} &/' %s | bishengir-opt -hivm-delayed-cross-core-gss | FileCheck %s --check-prefixes=CHECK,REPEAT --implicit-check-not='flag = %'

// The two sibling CV pipeline loops share their two four-buffer flags under
// the auto-blockify loop. Keep separate slot flags only for the first group.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @kernel_backup() attributes {hivm.backup_function, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    hivm.hir.anchor {id = 0 : i64}
    scf.for %outer = %c0 to %c2 step %c1 {
      hivm.hir.anchor {id = 1 : i64}
      scf.for %iv0 = %c0 to %c8 step %c1 {
        hivm.hir.anchor {id = 2 : i64}
        scope.scope : () -> () {
          hivm.hir.anchor {id = 3 : i64}
          hivm.hir.anchor {id = 4 : i64}
          hivm.hir.anchor {id = 5 : i64}
          scope.return
        } {hivm.max_preload_num = 4 : i32, hivm.preload_num = 3 : i32, no_inline}
        hivm.hir.anchor {id = 6 : i64}
        scope.scope : () -> () {
          hivm.hir.anchor {id = 7 : i64}
          hivm.hir.anchor {id = 8 : i64}
          hivm.hir.anchor {id = 9 : i64}
          scope.return
        } {hivm.max_preload_num = 4 : i32, hivm.preload_num = 0 : i32, no_inline}
        hivm.hir.anchor {id = 10 : i64}
      } {hivm.cv_pipelined_loop}
      hivm.hir.anchor {id = 11 : i64}
      scf.for %iv1 = %c0 to %c8 step %c1 {
        hivm.hir.anchor {id = 12 : i64}
        scope.scope : () -> () {
          hivm.hir.anchor {id = 13 : i64}
          hivm.hir.anchor {id = 14 : i64}
          hivm.hir.anchor {id = 15 : i64}
          scope.return
        } {hivm.max_preload_num = 4 : i32, hivm.preload_num = 3 : i32, no_inline}
        hivm.hir.anchor {id = 16 : i64}
        scope.scope : () -> () {
          hivm.hir.anchor {id = 17 : i64}
          hivm.hir.anchor {id = 18 : i64}
          hivm.hir.anchor {id = 19 : i64}
          scope.return
        } {hivm.max_preload_num = 4 : i32, hivm.preload_num = 0 : i32, no_inline}
        hivm.hir.anchor {id = 20 : i64}
      } {hivm.cv_pipelined_loop}
      hivm.hir.anchor {id = 21 : i64}
    } {autoblockify.subloop}
    hivm.hir.anchor {id = 22 : i64}
    return
  }
  // CHECK-LABEL: func.func @kernel_mix_aic(
  // DISTINCT: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = %{{[0-9]+}}
  // DISTINCT: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 3{{ *$}}
  // DISTINCT-NEXT: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 4{{ *$}}
  // DISTINCT-NEXT: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 5{{ *$}}
  // DISTINCT-NEXT: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 6{{ *$}}
  // DISTINCT-COUNT-4: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 7{{ *$}}
  // REPEAT-COUNT-4: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 3{{ *$}}
  // REPEAT-COUNT-4: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 4{{ *$}}
  // DISTINCT: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = %{{[0-9]+}}
  // DISTINCT: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 3{{ *$}}
  // DISTINCT-NEXT: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 4{{ *$}}
  // DISTINCT-NEXT: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 5{{ *$}}
  // DISTINCT-NEXT: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 6{{ *$}}
  // DISTINCT-COUNT-4: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 7{{ *$}}
  // REPEAT-COUNT-4: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 3{{ *$}}
  // REPEAT-COUNT-4: hivm.hir.sync_block_wait[<CUBE>, <PIPE_V>, <PIPE_FIX>] flag = 4{{ *$}}
  func.func @kernel_mix_aic() attributes {hivm.part_of_mix, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %ccaddr = arith.constant 0 : i64
    %cc = hivm.hir.pointer_cast(%ccaddr) : memref<2x4x16x16xf32, #hivm.address_space<cc>>
    %b0_0 = arith.constant 0 : i64
    %b0_1 = arith.constant 8192 : i64
    %b0_2 = arith.constant 16384 : i64
    %b0_3 = arith.constant 24576 : i64
    %b1_0 = arith.constant 32768 : i64
    %b1_1 = arith.constant 40960 : i64
    %b1_2 = arith.constant 49152 : i64
    %b1_3 = arith.constant 57344 : i64
    hivm.hir.anchor {id = 0 : i64}
    scf.for %outer = %c0 to %c2 step %c1 {
      hivm.hir.anchor {id = 1 : i64}
      scf.for %iv0 = %c0 to %c8 step %c1 {
        %ub0 = hivm.hir.pointer_cast(%b0_0, %b0_1, %b0_2, %b0_3) : memref<32x32xf32, #hivm.address_space<ub>>
        annotation.mark %ub0 {hivm.multi_buffer = 4 : i32, hivm.preload_local_buffer} : memref<32x32xf32, #hivm.address_space<ub>>
        %ub1 = hivm.hir.pointer_cast(%b1_0, %b1_1, %b1_2, %b1_3) : memref<32x32xf32, #hivm.address_space<ub>>
        annotation.mark %ub1 {hivm.multi_buffer = 4 : i32, hivm.preload_local_buffer} : memref<32x32xf32, #hivm.address_space<ub>>
        hivm.hir.anchor {id = 2 : i64}
        scope.scope : () -> () {
          hivm.hir.anchor {id = 3 : i64}
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cc : memref<2x4x16x16xf32, #hivm.address_space<cc>>) outs(%ub0 : memref<32x32xf32, #hivm.address_space<ub>>)
          hivm.hir.anchor {id = 4 : i64}
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cc : memref<2x4x16x16xf32, #hivm.address_space<cc>>) outs(%ub1 : memref<32x32xf32, #hivm.address_space<ub>>)
          hivm.hir.anchor {id = 5 : i64}
          scope.return
        } {hivm.max_preload_num = 4 : i32, hivm.preload_num = 3 : i32, no_inline}
        hivm.hir.anchor {id = 6 : i64}
        scope.scope : () -> () {
          hivm.hir.anchor {id = 7 : i64}
          hivm.hir.anchor {id = 8 : i64}
          hivm.hir.anchor {id = 9 : i64}
          scope.return
        } {hivm.max_preload_num = 4 : i32, hivm.preload_num = 0 : i32, no_inline}
        hivm.hir.anchor {id = 10 : i64}
      } {hivm.cv_pipelined_loop}
      hivm.hir.anchor {id = 11 : i64}
      scf.for %iv1 = %c0 to %c8 step %c1 {
        %ub0 = hivm.hir.pointer_cast(%b0_0, %b0_1, %b0_2, %b0_3) : memref<32x32xf32, #hivm.address_space<ub>>
        annotation.mark %ub0 {hivm.multi_buffer = 4 : i32, hivm.preload_local_buffer} : memref<32x32xf32, #hivm.address_space<ub>>
        %ub1 = hivm.hir.pointer_cast(%b1_0, %b1_1, %b1_2, %b1_3) : memref<32x32xf32, #hivm.address_space<ub>>
        annotation.mark %ub1 {hivm.multi_buffer = 4 : i32, hivm.preload_local_buffer} : memref<32x32xf32, #hivm.address_space<ub>>
        hivm.hir.anchor {id = 12 : i64}
        scope.scope : () -> () {
          hivm.hir.anchor {id = 13 : i64}
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cc : memref<2x4x16x16xf32, #hivm.address_space<cc>>) outs(%ub0 : memref<32x32xf32, #hivm.address_space<ub>>)
          hivm.hir.anchor {id = 14 : i64}
          hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%cc : memref<2x4x16x16xf32, #hivm.address_space<cc>>) outs(%ub1 : memref<32x32xf32, #hivm.address_space<ub>>)
          hivm.hir.anchor {id = 15 : i64}
          scope.return
        } {hivm.max_preload_num = 4 : i32, hivm.preload_num = 3 : i32, no_inline}
        hivm.hir.anchor {id = 16 : i64}
        scope.scope : () -> () {
          hivm.hir.anchor {id = 17 : i64}
          hivm.hir.anchor {id = 18 : i64}
          hivm.hir.anchor {id = 19 : i64}
          scope.return
        } {hivm.max_preload_num = 4 : i32, hivm.preload_num = 0 : i32, no_inline}
        hivm.hir.anchor {id = 20 : i64}
      } {hivm.cv_pipelined_loop}
      hivm.hir.anchor {id = 21 : i64}
    } {autoblockify.subloop}
    hivm.hir.anchor {id = 22 : i64}
    return
  }
  // CHECK-LABEL: func.func @kernel_mix_aiv(
  // DISTINCT-COUNT-2: hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = %{{[0-9]+}}
  // REPEAT-COUNT-4: hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3{{ *$}}
  // REPEAT-COUNT-4: hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 4{{ *$}}
  // REPEAT-COUNT-4: hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3{{ *$}}
  // REPEAT-COUNT-4: hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 4{{ *$}}
  func.func @kernel_mix_aiv() attributes {hivm.part_of_mix, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %b0_0 = arith.constant 0 : i64
    %b0_1 = arith.constant 8192 : i64
    %b0_2 = arith.constant 16384 : i64
    %b0_3 = arith.constant 24576 : i64
    %dstaddr0 = arith.constant 98304 : i64
    %dst0 = hivm.hir.pointer_cast(%dstaddr0) : memref<32x32xf32, #hivm.address_space<ub>>
    %b1_0 = arith.constant 32768 : i64
    %b1_1 = arith.constant 40960 : i64
    %b1_2 = arith.constant 49152 : i64
    %b1_3 = arith.constant 57344 : i64
    %dstaddr1 = arith.constant 106496 : i64
    %dst1 = hivm.hir.pointer_cast(%dstaddr1) : memref<32x32xf32, #hivm.address_space<ub>>
    hivm.hir.anchor {id = 0 : i64}
    scf.for %outer = %c0 to %c2 step %c1 {
      hivm.hir.anchor {id = 1 : i64}
      scf.for %iv0 = %c0 to %c8 step %c1 {
        %ub0 = hivm.hir.pointer_cast(%b0_0, %b0_1, %b0_2, %b0_3) : memref<32x32xf32, #hivm.address_space<ub>>
        annotation.mark %ub0 {hivm.multi_buffer = 4 : i32, hivm.preload_local_buffer} : memref<32x32xf32, #hivm.address_space<ub>>
        %ub1 = hivm.hir.pointer_cast(%b1_0, %b1_1, %b1_2, %b1_3) : memref<32x32xf32, #hivm.address_space<ub>>
        annotation.mark %ub1 {hivm.multi_buffer = 4 : i32, hivm.preload_local_buffer} : memref<32x32xf32, #hivm.address_space<ub>>
        hivm.hir.anchor {id = 2 : i64}
        scope.scope : () -> () {
          hivm.hir.anchor {id = 3 : i64}
          hivm.hir.anchor {id = 4 : i64}
          hivm.hir.anchor {id = 5 : i64}
          scope.return
        } {hivm.max_preload_num = 4 : i32, hivm.preload_num = 3 : i32, no_inline}
        hivm.hir.anchor {id = 6 : i64}
        scope.scope : () -> () {
          hivm.hir.anchor {id = 7 : i64}
          hivm.hir.copy ins(%ub0 : memref<32x32xf32, #hivm.address_space<ub>>) outs(%dst0 : memref<32x32xf32, #hivm.address_space<ub>>) {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
          hivm.hir.anchor {id = 8 : i64}
          hivm.hir.copy ins(%ub1 : memref<32x32xf32, #hivm.address_space<ub>>) outs(%dst1 : memref<32x32xf32, #hivm.address_space<ub>>) {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
          hivm.hir.anchor {id = 9 : i64}
          scope.return
        } {hivm.max_preload_num = 4 : i32, hivm.preload_num = 0 : i32, no_inline}
        hivm.hir.anchor {id = 10 : i64}
      } {hivm.cv_pipelined_loop}
      hivm.hir.anchor {id = 11 : i64}
      scf.for %iv1 = %c0 to %c8 step %c1 {
        %ub0 = hivm.hir.pointer_cast(%b0_0, %b0_1, %b0_2, %b0_3) : memref<32x32xf32, #hivm.address_space<ub>>
        annotation.mark %ub0 {hivm.multi_buffer = 4 : i32, hivm.preload_local_buffer} : memref<32x32xf32, #hivm.address_space<ub>>
        %ub1 = hivm.hir.pointer_cast(%b1_0, %b1_1, %b1_2, %b1_3) : memref<32x32xf32, #hivm.address_space<ub>>
        annotation.mark %ub1 {hivm.multi_buffer = 4 : i32, hivm.preload_local_buffer} : memref<32x32xf32, #hivm.address_space<ub>>
        hivm.hir.anchor {id = 12 : i64}
        scope.scope : () -> () {
          hivm.hir.anchor {id = 13 : i64}
          hivm.hir.anchor {id = 14 : i64}
          hivm.hir.anchor {id = 15 : i64}
          scope.return
        } {hivm.max_preload_num = 4 : i32, hivm.preload_num = 3 : i32, no_inline}
        hivm.hir.anchor {id = 16 : i64}
        scope.scope : () -> () {
          hivm.hir.anchor {id = 17 : i64}
          hivm.hir.copy ins(%ub0 : memref<32x32xf32, #hivm.address_space<ub>>) outs(%dst0 : memref<32x32xf32, #hivm.address_space<ub>>) {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
          hivm.hir.anchor {id = 18 : i64}
          hivm.hir.copy ins(%ub1 : memref<32x32xf32, #hivm.address_space<ub>>) outs(%dst1 : memref<32x32xf32, #hivm.address_space<ub>>) {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
          hivm.hir.anchor {id = 19 : i64}
          scope.return
        } {hivm.max_preload_num = 4 : i32, hivm.preload_num = 0 : i32, no_inline}
        hivm.hir.anchor {id = 20 : i64}
      } {hivm.cv_pipelined_loop}
      hivm.hir.anchor {id = 21 : i64}
    } {autoblockify.subloop}
    hivm.hir.anchor {id = 22 : i64}
    return
  }
}
