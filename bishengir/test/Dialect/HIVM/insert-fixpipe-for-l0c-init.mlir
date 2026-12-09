// RUN: bishengir-opt %s -hivm-insert-fixpipe | FileCheck %s

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  // CHECK-LABEL: func.func @preserve_for_init
  func.func @preserve_for_init(%a: tensor<64x64xf16>, %b: tensor<64x64xf16>,
      %seed: tensor<64x64xf32>, %limit: index,
      %dst: memref<64x64xf32, #hivm.address_space<ub>>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c64 = arith.constant 64 : index
    %true = arith.constant true
    // CHECK: %[[INIT:[^ ]+]] = hivm.hir.mmadL1
    // CHECK-NOT: hivm.hir.fixpipe
    // CHECK: scf.for {{.*}} iter_args({{[^=]+}} = %[[INIT]])
    %init = hivm.hir.mmadL1 {normalized_in_L0C}
      ins(%a, %b, %true, %c64, %c64, %c64 : tensor<64x64xf16>, tensor<64x64xf16>, i1, index, index, index)
      outs(%seed : tensor<64x64xf32>) -> tensor<64x64xf32>
    %result = scf.for %i = %c0 to %limit step %c1 iter_args(%acc = %init) -> (tensor<64x64xf32>) {
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%acc : tensor<64x64xf32>) outs(%dst : memref<64x64xf32, #hivm.address_space<ub>>)
      %mmad = hivm.hir.mmadL1 {normalized_in_L0C, hivm.remain_in_l0c}
        ins(%a, %b, %true, %c64, %c64, %c64 : tensor<64x64xf16>, tensor<64x64xf16>, i1, index, index, index)
        outs(%acc : tensor<64x64xf32>) -> tensor<64x64xf32>
      scf.yield %mmad : tensor<64x64xf32>
    } {hivm.remain_in_l0c = [0 : i32], normalized_in_L0C = [0 : i32]}
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%result : tensor<64x64xf32>) outs(%dst : memref<64x64xf32, #hivm.address_space<ub>>)
    return
  }
}
