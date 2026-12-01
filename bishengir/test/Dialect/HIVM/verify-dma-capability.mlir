// RUN: bishengir-opt --hivm-verify-capability --split-input-file --verify-diagnostics %s

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @native_nd2nz(%src: memref<16x16xf32, #hivm.address_space<gm>>,
                          %dst: memref<2x2x16x16xf32, #hivm.address_space<cbuf>>) {
    hivm.hir.nd2nz ins(%src : memref<16x16xf32, #hivm.address_space<gm>>)
      outs(%dst : memref<2x2x16x16xf32, #hivm.address_space<cbuf>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_l12ub(%src: memref<16x16xf32, #hivm.address_space<cbuf>>,
                           %dst: memref<16x16xf32, #hivm.address_space<ub>>) {
    // expected-error @below {{result is unknown; target is Ascend910B1 (dav-c220); coverage is none}}
    hivm.hir.l12ub ins(%src : memref<16x16xf32, #hivm.address_space<cbuf>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<ub>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @missing_scope(%src: tensor<16x16xf32>, %dst: tensor<2x2x16x16xf32>) {
    // expected-error @below {{result is unknown; src or dst memory scope is not on this operation and was not set for this query}}
    %0 = hivm.hir.nd2nz ins(%src : tensor<16x16xf32>) outs(%dst : tensor<2x2x16x16xf32>) -> tensor<2x2x16x16xf32>
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @native_nz2nd(%src: memref<256x128xf16, #hivm.address_space<cbuf>>,
                          %dst: memref<256x128xf16, #hivm.address_space<gm>>) {
    hivm.hir.nz2nd ins(%src : memref<256x128xf16, #hivm.address_space<cbuf>>)
      outs(%dst : memref<256x128xf16, #hivm.address_space<gm>>)
    return
  }
}

// -----

// C310 does not register nz2nd.
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @unknown_nz2nd_c310(%src: memref<256x128xf16, #hivm.address_space<cbuf>>,
                                %dst: memref<256x128xf16, #hivm.address_space<gm>>) {
    // expected-error @below {{result is unknown; target is Ascend950 (dav-c310); coverage is none}}
    hivm.hir.nz2nd ins(%src : memref<256x128xf16, #hivm.address_space<cbuf>>)
      outs(%dst : memref<256x128xf16, #hivm.address_space<gm>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @native_l12ub(%src: memref<16x16xf32, #hivm.address_space<cbuf>>,
                          %dst: memref<16x16xf32, #hivm.address_space<ub>>) {
    hivm.hir.l12ub ins(%src : memref<16x16xf32, #hivm.address_space<cbuf>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<ub>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @native_nchw2nc1hwc0(%src: memref<2x30x3x4xf16, #hivm.address_space<gm>>,
                                 %dst: memref<2x2x3x4x16xf16, #hivm.address_space<cbuf>>) {
    hivm.hir.nchw2nc1hwc0 {groups = 2 : i64}
      ins(%src : memref<2x30x3x4xf16, #hivm.address_space<gm>>)
      outs(%dst : memref<2x2x3x4x16xf16, #hivm.address_space<cbuf>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_nchw2nc1hwc0(%src: memref<2x30x3x4xf16, #hivm.address_space<gm>>,
                                  %dst: memref<2x2x3x4x16xf16, #hivm.address_space<cbuf>>) {
    // expected-error @below {{result is unknown; target is Ascend910B1 (dav-c220); coverage is none}}
    hivm.hir.nchw2nc1hwc0 {groups = 2 : i64}
      ins(%src : memref<2x30x3x4xf16, #hivm.address_space<gm>>)
      outs(%dst : memref<2x2x3x4x16xf16, #hivm.address_space<cbuf>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @native_nchw2c1hwnc0(%src: memref<30x15x3x3xf16, #hivm.address_space<gm>>,
                                 %dst: memref<1x3x3x32x16xf16, #hivm.address_space<cbuf>>) {
    hivm.hir.nchw2c1hwnc0 {groups = 2 : i64}
      ins(%src : memref<30x15x3x3xf16, #hivm.address_space<gm>>)
      outs(%dst : memref<1x3x3x32x16xf16, #hivm.address_space<cbuf>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_nchw2c1hwnc0(%src: memref<30x15x3x3xf16, #hivm.address_space<gm>>,
                                  %dst: memref<1x3x3x32x16xf16, #hivm.address_space<cbuf>>) {
    // expected-error @below {{result is unknown; target is Ascend910B1 (dav-c220); coverage is none}}
    hivm.hir.nchw2c1hwnc0 {groups = 2 : i64}
      ins(%src : memref<30x15x3x3xf16, #hivm.address_space<gm>>)
      outs(%dst : memref<1x3x3x32x16xf16, #hivm.address_space<cbuf>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @native_load_scale(%src: memref<16x4xi8, #hivm.address_space<gm>>,
                               %dst: memref<16x4xi8, #hivm.address_space<cbuf>>) {
    hivm.hir.load_scale ins(%src : memref<16x4xi8, #hivm.address_space<gm>>)
      outs(%dst : memref<16x4xi8, #hivm.address_space<cbuf>>)
    return
  }
}

// -----

// The C310 row is is_transposed=false. C220 has no load_scale profile.
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @unknown_load_scale_transposed(%src: memref<16x4xi8, #hivm.address_space<gm>>,
                                           %dst: memref<16x4xi8, #hivm.address_space<cbuf>>) {
    // expected-error @below {{result is unknown; target is Ascend950 (dav-c310); coverage is partial}}
    hivm.hir.load_scale ins(%src : memref<16x4xi8, #hivm.address_space<gm>>)
      outs(%dst : memref<16x4xi8, #hivm.address_space<cbuf>>)
      is_transposed = true
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_load_scale_c220(%src: memref<16x4xi8, #hivm.address_space<gm>>,
                                     %dst: memref<16x4xi8, #hivm.address_space<cbuf>>) {
    // expected-error @below {{result is unknown; target is Ascend910B1 (dav-c220); coverage is none}}
    hivm.hir.load_scale ins(%src : memref<16x4xi8, #hivm.address_space<gm>>)
      outs(%dst : memref<16x4xi8, #hivm.address_space<cbuf>>)
    return
  }
}

// -----

// nd2nz is GM→L1. UB is not a C220 destination.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_nd2nz_ub(%src: memref<16x16xf32, #hivm.address_space<gm>>,
                              %dst: memref<2x2x16x16xf32, #hivm.address_space<ub>>) {
    // expected-error @below {{result is unknown; target is Ascend910B1 (dav-c220); coverage is partial}}
    hivm.hir.nd2nz ins(%src : memref<16x16xf32, #hivm.address_space<gm>>)
      outs(%dst : memref<2x2x16x16xf32, #hivm.address_space<ub>>)
    return
  }
}

// -----

// FP8 nd2nz is a C310 row. C220 stops at the nine common types.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_nd2nz_fp8(%src: memref<16x16xf8E5M2, #hivm.address_space<gm>>,
                               %dst: memref<2x2x16x16xf8E5M2, #hivm.address_space<cbuf>>) {
    // expected-error @below {{result is unknown; target is Ascend910B1 (dav-c220); coverage is partial}}
    hivm.hir.nd2nz ins(%src : memref<16x16xf8E5M2, #hivm.address_space<gm>>)
      outs(%dst : memref<2x2x16x16xf8E5M2, #hivm.address_space<cbuf>>)
    return
  }
}

// -----

// nz2nd is L1→GM. A UB source misses the C220 row.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_nz2nd_ub_src(%src: memref<256x128xf16, #hivm.address_space<ub>>,
                                  %dst: memref<256x128xf16, #hivm.address_space<gm>>) {
    // expected-error @below {{result is unknown; target is Ascend910B1 (dav-c220); coverage is partial}}
    hivm.hir.nz2nd ins(%src : memref<256x128xf16, #hivm.address_space<ub>>)
      outs(%dst : memref<256x128xf16, #hivm.address_space<gm>>)
    return
  }
}

// -----

// C310 l12ub registers the wide types. FP8 is not one of them.
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @unknown_l12ub_fp8(%src: memref<16x16xf8E5M2, #hivm.address_space<cbuf>>,
                               %dst: memref<16x16xf8E5M2, #hivm.address_space<ub>>) {
    // expected-error @below {{result is unknown; target is Ascend950 (dav-c310); coverage is partial}}
    hivm.hir.l12ub ins(%src : memref<16x16xf8E5M2, #hivm.address_space<cbuf>>)
      outs(%dst : memref<16x16xf8E5M2, #hivm.address_space<ub>>)
    return
  }
}

// -----

// load_scale is i8, GM→L1. f16 misses that row.
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @unknown_load_scale_f16(%src: memref<16x4xf16, #hivm.address_space<gm>>,
                                    %dst: memref<16x4xf16, #hivm.address_space<cbuf>>) {
    // expected-error @below {{result is unknown; target is Ascend950 (dav-c310); coverage is partial}}
    hivm.hir.load_scale ins(%src : memref<16x4xf16, #hivm.address_space<gm>>)
      outs(%dst : memref<16x4xf16, #hivm.address_space<cbuf>>)
    return
  }
}

// -----

// Ascend960 is 1:2, so sub-block 1 is in range and the copy is native.
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @l12ub_sub_block_in_target_ratio(
      %src: memref<16x16xf32, #hivm.address_space<cbuf>>,
      %dst: memref<16x16xf32, #hivm.address_space<ub>>) {
    hivm.hir.l12ub {sub_block_idx = 1 : i64}
      ins(%src : memref<16x16xf32, #hivm.address_space<cbuf>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<ub>>)
    return
  }
}

// -----

// The same target rejects sub-block 2. The profile row matches, so the only
// diagnostic is the CV-ratio bound from verifyCapability().
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @l12ub_sub_block_past_target_ratio(
      %src: memref<16x16xf32, #hivm.address_space<cbuf>>,
      %dst: memref<16x16xf32, #hivm.address_space<ub>>) {
    // expected-error @below {{sub_block_idx must be in [0, 2) for this function's CV ratio, got 2}}
    hivm.hir.l12ub {sub_block_idx = 2 : i64}
      ins(%src : memref<16x16xf32, #hivm.address_space<cbuf>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<ub>>)
    return
  }
}

// -----

// A declared ratio wins over the target default. 1:1 leaves only sub-block 0.
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @l12ub_sub_block_past_declared_ratio(
      %src: memref<16x16xf32, #hivm.address_space<cbuf>>,
      %dst: memref<16x16xf32, #hivm.address_space<ub>>)
      attributes {hivm.core_ratio = #hivm.core_ratio<1, 1>} {
    // expected-error @below {{sub_block_idx must be in [0, 1) for this function's CV ratio, got 1}}
    hivm.hir.l12ub {sub_block_idx = 1 : i64}
      ins(%src : memref<16x16xf32, #hivm.address_space<cbuf>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<ub>>)
    return
  }
}

// -----

// 1:0 reserves no vector core. sub-block 0 stays legal.
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @l12ub_sub_block_zero_on_cube_only(
      %src: memref<16x16xf32, #hivm.address_space<cbuf>>,
      %dst: memref<16x16xf32, #hivm.address_space<ub>>)
      attributes {hivm.core_ratio = #hivm.core_ratio<1, 0>} {
    hivm.hir.l12ub {sub_block_idx = 0 : i64}
      ins(%src : memref<16x16xf32, #hivm.address_space<cbuf>>)
      outs(%dst : memref<16x16xf32, #hivm.address_space<ub>>)
    return
  }
}
