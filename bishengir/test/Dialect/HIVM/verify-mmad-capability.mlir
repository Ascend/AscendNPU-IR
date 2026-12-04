// RUN: bishengir-opt --hivm-verify-capability --split-input-file --verify-diagnostics %s

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @native_mmadl1_c220(%a: memref<16x16xf16, #hivm.address_space<cbuf>>,
                                %b: memref<16x16xf16, #hivm.address_space<cbuf>>,
                                %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    hivm.hir.mmadL1 ins(%a, %b, %true, %c16, %c16, %c16
        : memref<16x16xf16, #hivm.address_space<cbuf>>,
          memref<16x16xf16, #hivm.address_space<cbuf>>, i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----

// FP8 is a C310 row. C220's complete catalogue has no f8 row.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_mmadl1_fp8_c220(%a: memref<16x16xf8E5M2, #hivm.address_space<cbuf>>,
                                     %b: memref<16x16xf8E5M2, #hivm.address_space<cbuf>>,
                                     %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    // expected-error @below {{result is unsupported; target is Ascend910B1 (dav-c220); coverage is complete}}
    hivm.hir.mmadL1 ins(%a, %b, %true, %c16, %c16, %c16
        : memref<16x16xf8E5M2, #hivm.address_space<cbuf>>,
          memref<16x16xf8E5M2, #hivm.address_space<cbuf>>, i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @native_mmadl1_fp8_c310(%a: memref<16x16xf8E5M2, #hivm.address_space<cbuf>>,
                                    %b: memref<16x16xf8E5M2, #hivm.address_space<cbuf>>,
                                    %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    hivm.hir.mmadL1 ins(%a, %b, %true, %c16, %c16, %c16
        : memref<16x16xf8E5M2, #hivm.address_space<cbuf>>,
          memref<16x16xf8E5M2, #hivm.address_space<cbuf>>, i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @native_batch_mmadl1(%a: memref<2x16x16xf16, #hivm.address_space<cbuf>>,
                                 %b: memref<2x16x16xf16, #hivm.address_space<cbuf>>,
                                 %c: memref<2x16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    hivm.hir.batchMmadL1 ins(%a, %b, %true, %c16, %c16, %c16
        : memref<2x16x16xf16, #hivm.address_space<cbuf>>,
          memref<2x16x16xf16, #hivm.address_space<cbuf>>, i1, index, index, index)
      outs(%c : memref<2x16x16xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----

// C220's complete batch coverage is empty. The same f16 shape is native for mmadL1.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_batch_mmadl1(%a: memref<2x16x16xf16, #hivm.address_space<cbuf>>,
                                  %b: memref<2x16x16xf16, #hivm.address_space<cbuf>>,
                                  %c: memref<2x16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    // expected-error @below {{result is unsupported; target is Ascend910B1 (dav-c220); coverage is complete}}
    hivm.hir.batchMmadL1 ins(%a, %b, %true, %c16, %c16, %c16
        : memref<2x16x16xf16, #hivm.address_space<cbuf>>,
          memref<2x16x16xf16, #hivm.address_space<cbuf>>, i1, index, index, index)
      outs(%c : memref<2x16x16xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----

// Format 1 is FP8E5M2. Every C310 MMADMX row requires real_k to be a multiple of 64.
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @native_mmadmx_k64(%a: memref<16x64xf8E5M2, #hivm.address_space<cbuf>>,
                               %b: memref<64x16xf8E5M2, #hivm.address_space<cbuf>>,
                               %sa: memref<16x1xi8, #hivm.address_space<cbuf>>,
                               %sb: memref<16x1xi8, #hivm.address_space<cbuf>>,
                               %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    hivm.hir.mmadmxL1 {lhsFormat = 1 : i32, rhsFormat = 1 : i32}
      ins(%a, %b, %sa, %sb, %true, %c16, %c64, %c16
          : memref<16x64xf8E5M2, #hivm.address_space<cbuf>>,
            memref<64x16xf8E5M2, #hivm.address_space<cbuf>>,
            memref<16x1xi8, #hivm.address_space<cbuf>>,
            memref<16x1xi8, #hivm.address_space<cbuf>>,
            i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @unknown_mmadmx_k32(%a: memref<16x32xf8E5M2, #hivm.address_space<cbuf>>,
                                %b: memref<32x16xf8E5M2, #hivm.address_space<cbuf>>,
                                %sa: memref<16x1xi8, #hivm.address_space<cbuf>>,
                                %sb: memref<16x1xi8, #hivm.address_space<cbuf>>,
                                %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    // expected-error @below {{result is unsupported; target is Ascend950 (dav-c310); coverage is complete}}
    hivm.hir.mmadmxL1 {lhsFormat = 1 : i32, rhsFormat = 1 : i32}
      ins(%a, %b, %sa, %sb, %true, %c16, %c32, %c16
          : memref<16x32xf8E5M2, #hivm.address_space<cbuf>>,
            memref<32x16xf8E5M2, #hivm.address_space<cbuf>>,
            memref<16x1xi8, #hivm.address_space<cbuf>>,
            memref<16x1xi8, #hivm.address_space<cbuf>>,
            i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----

// HF32 rows are f32→f32. The same f16 L1/L0C shape is native without the flag.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_mmadl1_hf32(%a: memref<16x16xf16, #hivm.address_space<cbuf>>,
                                 %b: memref<16x16xf16, #hivm.address_space<cbuf>>,
                                 %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    // expected-error @below {{result is unsupported; target is Ascend910B1 (dav-c220); coverage is complete}}
    hivm.hir.mmadL1 {enable_HF32} ins(%a, %b, %true, %c16, %c16, %c16
        : memref<16x16xf16, #hivm.address_space<cbuf>>,
          memref<16x16xf16, #hivm.address_space<cbuf>>, i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----

// A and B are L1 and C is L0C. A GM accumulator misses the row.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_mmadl1_gm_c(%a: memref<16x16xf16, #hivm.address_space<cbuf>>,
                                 %b: memref<16x16xf16, #hivm.address_space<cbuf>>,
                                 %c: memref<16x16xf32, #hivm.address_space<gm>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    // expected-error @below {{result is unsupported; target is Ascend910B1 (dav-c220); coverage is complete}}
    hivm.hir.mmadL1 ins(%a, %b, %true, %c16, %c16, %c16
        : memref<16x16xf16, #hivm.address_space<cbuf>>,
          memref<16x16xf16, #hivm.address_space<cbuf>>, i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<gm>>)
    return
  }
}

// -----

// Batch rows are f16, bf16, and f32. FP8 stays on mmadL1.
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @unknown_batch_fp8(%a: memref<2x16x16xf8E5M2, #hivm.address_space<cbuf>>,
                               %b: memref<2x16x16xf8E5M2, #hivm.address_space<cbuf>>,
                               %c: memref<2x16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    // expected-error @below {{result is unsupported; target is Ascend950 (dav-c310); coverage is complete}}
    hivm.hir.batchMmadL1 ins(%a, %b, %true, %c16, %c16, %c16
        : memref<2x16x16xf8E5M2, #hivm.address_space<cbuf>>,
          memref<2x16x16xf8E5M2, #hivm.address_space<cbuf>>, i1, index, index, index)
      outs(%c : memref<2x16x16xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----

// C220's complete mmadmx coverage is empty.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unknown_mmadmx_c220(%a: memref<16x64xf8E5M2, #hivm.address_space<cbuf>>,
                                 %b: memref<64x16xf8E5M2, #hivm.address_space<cbuf>>,
                                 %sa: memref<16x1xi8, #hivm.address_space<cbuf>>,
                                 %sb: memref<16x1xi8, #hivm.address_space<cbuf>>,
                                 %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    // expected-error @below {{result is unsupported; target is Ascend910B1 (dav-c220); coverage is complete}}
    hivm.hir.mmadmxL1 {lhsFormat = 1 : i32, rhsFormat = 1 : i32}
      ins(%a, %b, %sa, %sb, %true, %c16, %c64, %c16
          : memref<16x64xf8E5M2, #hivm.address_space<cbuf>>,
            memref<64x16xf8E5M2, #hivm.address_space<cbuf>>,
            memref<16x1xi8, #hivm.address_space<cbuf>>,
            memref<16x1xi8, #hivm.address_space<cbuf>>,
            i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    return
  }
}
