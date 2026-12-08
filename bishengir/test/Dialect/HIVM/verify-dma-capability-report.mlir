// RUN: bishengir-opt --hivm-verify-capability=strict=false --verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @l12ub_sub_block_in_target_ratio
// CHECK: hivm.hir.l12ub
// CHECK-LABEL: func.func @l12ub_sub_block_past_target_ratio
// CHECK: hivm.hir.l12ub
module attributes {hacc.target = #hacc.target<"Ascend960">} {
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
