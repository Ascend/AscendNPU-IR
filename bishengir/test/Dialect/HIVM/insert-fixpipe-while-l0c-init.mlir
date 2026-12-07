// RUN: bishengir-opt %s -hivm-insert-fixpipe | FileCheck %s

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  // CHECK-LABEL: func.func @preserve_while_init
  func.func @preserve_while_init(%a: tensor<64x64xf16>, %b: tensor<64x64xf16>,
      %seed: tensor<64x64xf32>, %run: i1, %update: i1,
      %dst: memref<64x64xf32, #hivm.address_space<ub>>) {
    %c64 = arith.constant 64 : index
    %true = arith.constant true
    // CHECK: %[[INIT:[^ ]+]] = hivm.hir.mmadL1
    // CHECK-NOT: hivm.hir.fixpipe
    // CHECK: scf.while ({{[^=]+}} = %[[INIT]])
    %init = hivm.hir.mmadL1 {normalized_in_L0C}
      ins(%a, %b, %true, %c64, %c64, %c64 : tensor<64x64xf16>, tensor<64x64xf16>, i1, index, index, index)
      outs(%seed : tensor<64x64xf32>) -> tensor<64x64xf32>
    %result = scf.while (%acc = %init) : (tensor<64x64xf32>) -> tensor<64x64xf32> {
      scf.condition(%run) %acc : tensor<64x64xf32>
    } do {
    ^bb0(%acc: tensor<64x64xf32>):
      // CHECK: hivm.hir.fixpipe
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%acc : tensor<64x64xf32>) outs(%dst : memref<64x64xf32, #hivm.address_space<ub>>)
      %next = scf.if %update -> (tensor<64x64xf32>) {
        %mmad = hivm.hir.mmadL1 {normalized_in_L0C}
          ins(%a, %b, %true, %c64, %c64, %c64 : tensor<64x64xf16>, tensor<64x64xf16>, i1, index, index, index)
          outs(%acc : tensor<64x64xf32>) -> tensor<64x64xf32>
        scf.yield %mmad : tensor<64x64xf32>
      } else {
        scf.yield %acc : tensor<64x64xf32>
      }
      scf.yield %next : tensor<64x64xf32>
    }
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%result : tensor<64x64xf32>) outs(%dst : memref<64x64xf32, #hivm.address_space<ub>>)
    return
  }
}
