// RUN: bishengir-opt %s -hivm-infer-data-layout | FileCheck %s

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  // CHECK-LABEL: func.func @while_l0c_layout
  func.func @while_l0c_layout(%run: i1, %update: i1, %token: i32,
      %dst: memref<64x64xf32, #hivm.address_space<ub>>)
      attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %c64 = arith.constant 64 : index
    %true = arith.constant true
    %a = memref.alloc() : memref<64x64xf16, #hivm.address_space<cbuf>>
    %b = memref.alloc() : memref<64x64xf16, #hivm.address_space<cbuf>>
    %init = memref.alloc() : memref<64x64xf32, #hivm.address_space<cc>>
    hivm.hir.mmadL1 ins(%a, %b, %true, %c64, %c64, %c64 : memref<64x64xf16, #hivm.address_space<cbuf>>, memref<64x64xf16, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%init : memref<64x64xf32, #hivm.address_space<cc>>)
    // The condition forwards the accumulator in a different slot from the init.
    // CHECK: %[[LOOP:[^ :]+]]:2 = scf.while
    // CHECK-SAME: : (memref<?x?x?x?xf32, #hivm.address_space<cc>>, i32) -> (i32, memref<?x?x?x?xf32, #hivm.address_space<cc>>)
    // CHECK: scf.condition({{.*}}) {{.*}} : i32, memref<?x?x?x?xf32, #hivm.address_space<cc>>
    // CHECK: scf.yield {{.*}} : memref<?x?x?x?xf32, #hivm.address_space<cc>>, i32
    // CHECK: hivm.hir.fixpipe {{.*}}ins(%[[LOOP]]#1
    %result:2 = scf.while (%acc = %init, %iter = %token) : (memref<64x64xf32, #hivm.address_space<cc>>, i32) -> (i32, memref<64x64xf32, #hivm.address_space<cc>>) {
      scf.condition(%run) %iter, %acc : i32, memref<64x64xf32, #hivm.address_space<cc>>
    } do {
    ^bb0(%iter: i32, %acc: memref<64x64xf32, #hivm.address_space<cc>>):
      %next = scf.if %update -> (memref<64x64xf32, #hivm.address_space<cc>>) {
        %tmp = memref.alloc() : memref<64x64xf32, #hivm.address_space<cc>>
        hivm.hir.mmadL1 ins(%a, %b, %true, %c64, %c64, %c64 : memref<64x64xf16, #hivm.address_space<cbuf>>, memref<64x64xf16, #hivm.address_space<cbuf>>, i1, index, index, index) outs(%tmp : memref<64x64xf32, #hivm.address_space<cc>>)
        scf.yield %tmp : memref<64x64xf32, #hivm.address_space<cc>>
      } else {
        scf.yield %acc : memref<64x64xf32, #hivm.address_space<cc>>
      }
      scf.yield %next, %iter : memref<64x64xf32, #hivm.address_space<cc>>, i32
    }
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%result#1 : memref<64x64xf32, #hivm.address_space<cc>>) outs(%dst : memref<64x64xf32, #hivm.address_space<ub>>)
    return
  }
}
