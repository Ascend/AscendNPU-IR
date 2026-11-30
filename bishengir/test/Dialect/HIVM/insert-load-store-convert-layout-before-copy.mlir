// RUN: bishengir-opt -hivm-insert-load-store-for-mix-cv="enable-convert-layout-insertion=true" %s | FileCheck %s

// An inserted cbuf copy already feeds mmadL1. ND-to-NZ stays on the copy
// source, and the copy remains the UB-to-L1 operand.
// CHECK-LABEL: func.func @convert_layout_before_inserted_cbuf_copy
// CHECK: %[[EXP:.*]] = hivm.hir.vexp
// CHECK: %[[CBUF:.*]] = tensor.empty() {hivm.address_space = #hivm.address_space<cbuf>, "hivm.inserted-tensor"} : tensor<2x1x16x8xf32>
// CHECK: %[[COL:.*]] = tensor.expand_shape %[[EXP]]
// CHECK: %[[TR:.*]] = hivm.hir.vtranspose ins(%[[COL]]
// CHECK: %[[NZ:.*]] = tensor.expand_shape %[[TR]]
// CHECK: %[[COPIED:.*]] = hivm.hir.copy ins(%[[NZ]] : tensor<2x1x16x8xf32>) outs(%[[CBUF]] : tensor<2x1x16x8xf32>) {arg_attrs = [{hivm.address_space = #hivm.address_space<ub>}, {hivm.address_space = #hivm.address_space<cbuf>}], "hivm.inserted-copy"}
// CHECK: hivm.hir.mmadL1 {{.*}} ins(%[[COPIED]],

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @convert_layout_before_inserted_cbuf_copy(
      %in: tensor<16x16xf32>, %rhs: tensor<16x16xf32>, %out: memref<16x16xf32>)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<MIX>,
                  mix_mode = "mix"} {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %buf = tensor.empty() : tensor<16x16xf32>
    %exp = hivm.hir.vexp ins(%in : tensor<16x16xf32>)
        outs(%buf : tensor<16x16xf32>) -> tensor<16x16xf32>
    %cbuf = tensor.empty() {hivm.address_space = #hivm.address_space<cbuf>,
                            "hivm.inserted-tensor"} : tensor<16x16xf32>
    %copied = hivm.hir.copy ins(%exp : tensor<16x16xf32>)
        outs(%cbuf : tensor<16x16xf32>) {"hivm.inserted-copy"} -> tensor<16x16xf32>
    %acc = tensor.empty() : tensor<16x16xf32>
    %mmad = hivm.hir.mmadL1 {already_set_real_mkn, normalized_in_L0C}
        ins(%copied, %rhs, %true, %c16, %c16, %c16
            : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
    return
  }
}
