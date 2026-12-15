// RUN: bishengir-opt %s -hivm-buf-intra-core-gss=buf-solver-version=v2 | FileCheck %s --implicit-check-not='[<PIPE_FIX>, <PIPE_M>,'

module attributes {hacc.target = #hacc.target<"Ascend950PR_950z">} {
  // CHECK-LABEL: func.func @mmad_reuse
  func.func @mmad_reuse(%src: memref<32x256xf16, #hivm.address_space<gm>>, %dst: memref<32x256xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    // The internal L0 load takes the MTE2 wait and MTE1 set as event operands.
    // CHECK: %[[SET:.*]] = arith.constant 0 : i64
    // CHECK: %[[WAIT:.*]] = arith.constant 0 : i64
    %lb = arith.constant 0 : index
    %step = arith.constant 1 : index
    %zero = arith.constant 0 : i64
    %offset = arith.constant 16384 : i64
    %init = arith.constant true
    %m = arith.constant 32 : index
    %k = arith.constant 256 : index
    %a = hivm.hir.pointer_cast(%zero) : memref<16x2x16x16xf16, #hivm.address_space<cbuf>>
    %b = hivm.hir.pointer_cast(%offset) : memref<16x16x16x16xf16, #hivm.address_space<cbuf>>
    %c = hivm.hir.pointer_cast(%zero) : memref<16x2x16x16xf32, #hivm.address_space<cc>>
    // CHECK: scf.for
    scf.for %i = %lb to %m step %step {
      // CHECK: hivm.hir.wait_flag[<PIPE_MTE1>, <PIPE_MTE2>, <EVENT_ID0>]
      // CHECK: hivm.hir.nd2nz
      // CHECK: hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_MTE1>, <EVENT_ID0>]
      hivm.hir.nd2nz {dst_continuous} ins(%src : memref<32x256xf16, #hivm.address_space<gm>>) outs(%a : memref<16x2x16x16xf16, #hivm.address_space<cbuf>>)

      // The next MMAD must wait for FIX to finish reading the previous result.
      // CHECK: hivm.hir.get_buf[<PIPE_M>, [[ID:[0-9]+]], false]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_M>, [[ID]], false]
      // CHECK-NEXT: hivm.hir.mmadL1
      // CHECK-SAME: sync_related_args(%[[WAIT]], {{[^,]+}}, %[[SET]],
      hivm.hir.mmadL1
          ins(%a, %b, %init, %m, %k, %k :
              memref<16x2x16x16xf16, #hivm.address_space<cbuf>>,
              memref<16x16x16x16xf16, #hivm.address_space<cbuf>>,
              i1, index, index, index)
          outs(%c : memref<16x2x16x16xf32, #hivm.address_space<cc>>)

      // CHECK: hivm.hir.fixpipe
      // CHECK-NEXT: hivm.hir.get_buf[<PIPE_FIX>, [[ID]], true]
      // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_FIX>, [[ID]], true]
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%c : memref<16x2x16x16xf32, #hivm.address_space<cc>>) outs(%dst : memref<32x256xf32, #hivm.address_space<gm>>)
    }
    return
  }
}
