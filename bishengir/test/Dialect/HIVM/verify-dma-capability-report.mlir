// RUN: bishengir-opt --hivm-verify-capability=strict=false --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @l12ub_sub_block_in_target_ratio
// CHECK: hivm.hir.l12ub
// CHECK-LABEL: func.func @l12ub_sub_block_past_target_ratio
// CHECK: hivm.hir.l12ub
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  // An explicit zero requests cache control. An absent mode does not.
  func.func @dma_cache(%gm: memref<128xf16, #hivm.address_space<gm>>,
                       %ub: memref<128xf16, #hivm.address_space<ub>>) {
    // expected-remark @below {{target Ascend960 does not support DMA L2 cache control}}
    hivm.hir.load ins(%gm : memref<128xf16, #hivm.address_space<gm>>) outs(%ub : memref<128xf16, #hivm.address_space<ub>>) {l2_cache_mode = 0 : i32}
    // expected-remark @below {{target Ascend960 does not support DMA L2 cache control}}
    hivm.hir.store ins(%ub : memref<128xf16, #hivm.address_space<ub>>) outs(%gm : memref<128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 0 : i32}
    hivm.hir.load ins(%gm : memref<128xf16, #hivm.address_space<gm>>) outs(%ub : memref<128xf16, #hivm.address_space<ub>>)
    hivm.hir.store ins(%ub : memref<128xf16, #hivm.address_space<ub>>) outs(%gm : memref<128xf16, #hivm.address_space<gm>>)
    return
  }

  func.func @l12ub_sub_block_in_target_ratio(
      %src: memref<16x16xf32, #hivm.address_space<cbuf>>,
      %dst: memref<16x16xf32, #hivm.address_space<ub>>) {
    // expected-remark @below {{result is native; target is Ascend960 (dav-920r1); coverage is partial}}
    hivm.hir.l12ub {sub_block_idx = 1 : i64}
      ins(%src : memref<16x16xf32, #hivm.address_space<cbuf>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<ub>>)
    return
  }

  func.func @l12ub_sub_block_past_target_ratio(
      %src: memref<16x16xf32, #hivm.address_space<cbuf>>,
      %dst: memref<16x16xf32, #hivm.address_space<ub>>) {
    // expected-remark @below {{result is native; target is Ascend960 (dav-920r1); coverage is partial}}
    // expected-remark @below {{sub_block_idx must be in [0, 2) for this function's CV ratio, got 2}}
    hivm.hir.l12ub {sub_block_idx = 2 : i64}
      ins(%src : memref<16x16xf32, #hivm.address_space<cbuf>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<ub>>)
    return
  }
}
