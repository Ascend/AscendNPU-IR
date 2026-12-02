// RUN: bishengir-opt --hivm-verify-capability --split-input-file --verify-diagnostics %s

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @missing_scope(%src: tensor<16x16xf32>, %dst: tensor<16x16xf32>) -> tensor<16x16xf32> {
    // expected-error @below {{result is unknown; src or dst memory scope is not on this operation and was not set for this query}}
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%src : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %0 : tensor<16x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @native_c220_gm(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                            %dst: memref<16x16xf32, #hivm.address_space<gm>>) {
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<gm>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_c220_l1(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                             %dst: memref<16x16xf32, #hivm.address_space<cbuf>>) {
    // expected-error @below {{result is unknown; target is Ascend910B1 (dav-c220); coverage is partial}}
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<cbuf>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @native_c310_ub(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                            %dst: memref<16x16xf16, #hivm.address_space<ub>>) {
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>,
                      pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf16, #hivm.address_space<ub>>)
    return
  }
}

// -----

// ROW_SPLIT is native on C310 when the copy is L0C→UB.
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @native_c310_ub_row_split(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                                      %dst: memref<16x16xf16, #hivm.address_space<ub>>) {
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>,
                      pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf16, #hivm.address_space<ub>>)
      dual_dst_mode = #hivm.fixpipe_dual_dst_mode<ROW_SPLIT>
    return
  }
}

// -----

// A C310 split into GM misses the L0C→UB dual rows.
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @unknown_c310_dual_dst_gm(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                                      %dst: memref<16x16xf16, #hivm.address_space<gm>>) {
    // expected-error @below {{result is unknown; target is Ascend950 (dav-c310); coverage is partial}}
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>,
                      pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf16, #hivm.address_space<gm>>)
      dual_dst_mode = #hivm.fixpipe_dual_dst_mode<ROW_SPLIT>
    return
  }
}

// -----

// Ascend910B (dav-c220) only has NO_DUAL. The same L0C→UB split is native on C310.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_c220_dual_dst(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                                   %dst: memref<16x16xf16, #hivm.address_space<ub>>) {
    // expected-error @below {{result is unknown; target is Ascend910B1 (dav-c220); coverage is partial}}
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>,
                      pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf16, #hivm.address_space<ub>>)
      dual_dst_mode = #hivm.fixpipe_dual_dst_mode<ROW_SPLIT>
    return
  }
}

// -----

// channel_split is not a C220 row. The same f32 L0C→GM copy is native without it.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_c220_channel_split(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                                        %dst: memref<16x16xf32, #hivm.address_space<gm>>) {
    // expected-error @below {{result is unknown; target is Ascend910B1 (dav-c220); coverage is partial}}
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, channel_split = true}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<gm>>)
    return
  }
}

// -----

// channel_split=true is native only for f32→f32, L0C→L1, on C310.
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @native_c310_channel_split(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                                       %dst: memref<16x16xf32, #hivm.address_space<cbuf>>) {
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, channel_split = true}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<cbuf>>)
    return
  }
}

// -----

// The C310 channel_split rows are L0C→L1 only. GM stays unknown.
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @unknown_c310_channel_split_gm(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                                           %dst: memref<16x16xf32, #hivm.address_space<gm>>) {
    // expected-error @below {{result is unknown; target is Ascend950 (dav-c310); coverage is partial}}
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, channel_split = true}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<gm>>)
    return
  }
}

// -----

// C220 f32→f32 is nz2nd only. nz2dn is a C310 mode.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_c220_nz2dn(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                                %dst: memref<16x16xf32, #hivm.address_space<gm>>) {
    // expected-error @below {{result is unknown; target is Ascend910B1 (dav-c220); coverage is partial}}
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<gm>>)
    return
  }
}

// -----

// C220 rows require quant_scale to be absent. The same copy is native without it.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_c220_quant_scale(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                                      %dst: memref<16x16xf32, #hivm.address_space<gm>>,
                                      %scale: f32) {
    // expected-error @below {{result is unknown; target is Ascend910B1 (dav-c220); coverage is partial}}
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<gm>>)
      quant_scale = %scale : f32
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend310B1">} {
  func.func @no_profile(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                        %dst: memref<16x16xf32, #hivm.address_space<gm>>) {
    // expected-error @below {{result is unknown; target is Ascend310B1 (dav-m300); coverage is none}}
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<gm>>)
    return
  }
}

// -----

module {
  func.func @missing_target(%src: tensor<16x16xf32>, %dst: tensor<16x16xf32>) -> tensor<16x16xf32> {
    // expected-error @below {{no #hacc.target on this operation or an enclosing module; this check does not assume Ascend910B}}
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%src : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %0 : tensor<16x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"not-a-device">} {
  func.func @unrecognized(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                          %dst: memref<16x16xf32, #hivm.address_space<gm>>) {
    // expected-error @below {{result is unknown; target is Unknown (unknown); coverage is none}}
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<gm>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @outer_unknown(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                           %dst: memref<16x16xf32, #hivm.address_space<cbuf>>) {
    // expected-error @below {{result is unknown; target is Ascend910B1 (dav-c220); coverage is partial}}
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<cbuf>>)
    return
  }
  module attributes {hacc.target = #hacc.target<"Ascend950">} {
    func.func @inner_native(%src: memref<16x16xf32, #hivm.address_space<cc>>,
                            %dst: memref<16x16xf16, #hivm.address_space<ub>>) {
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>,
                        pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
        ins(%src : memref<16x16xf32, #hivm.address_space<cc>>)
        outs(%dst : memref<16x16xf16, #hivm.address_space<ub>>)
      return
    }
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @native_c310_scaled_bf16_gm(%src: memref<2x1x16x16xf32, #hivm.address_space<cc>>,
      %dst: memref<16x32xbf16, #hivm.address_space<gm>>, %scale: f32) {
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<QF322BF16_PRE>}
      ins(%src : memref<2x1x16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x32xbf16, #hivm.address_space<gm>>) quant_scale = %scale : f32
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @unknown_920r1_scaled_bf16_gm(%src: memref<2x1x16x16xf32, #hivm.address_space<cc>>,
      %dst: memref<16x32xbf16, #hivm.address_space<gm>>, %scale: f32) {
    // expected-error @below {{result is unknown; target is Ascend960 (dav-920r1); coverage is partial}}
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<QF322BF16_PRE>}
      ins(%src : memref<2x1x16x16xf32, #hivm.address_space<cc>>)
      outs(%dst : memref<16x32xbf16, #hivm.address_space<gm>>) quant_scale = %scale : f32
    return
  }
}
