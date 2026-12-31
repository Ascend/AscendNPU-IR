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

// Format 1 is FP8E5M2. C310 MMADMX requires a multiple of 64 logical K elements.
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @native_mmadmx_k64(%a: memref<16x64xf8E5M2, #hivm.address_space<cbuf>>,
                               %b: memref<64x16xf8E5M2, #hivm.address_space<cbuf>>,
                               %sa: memref<16x2xi8, #hivm.address_space<cbuf>>,
                               %sb: memref<16x2xi8, #hivm.address_space<cbuf>>,
                               %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    hivm.hir.mmadmxL1 {lhsFormat = 1 : i32, rhsFormat = 1 : i32}
      ins(%a, %b, %sa, %sb, %true, %c16, %c64, %c16
          : memref<16x64xf8E5M2, #hivm.address_space<cbuf>>,
            memref<64x16xf8E5M2, #hivm.address_space<cbuf>>,
            memref<16x2xi8, #hivm.address_space<cbuf>>,
            memref<16x2xi8, #hivm.address_space<cbuf>>,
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

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @packed_fp4_storage_k32(%a: memref<16x32xi8, #hivm.address_space<cbuf>>,
                               %b: memref<32x16xi8, #hivm.address_space<cbuf>>,
                               %sa: memref<16x2xi8, #hivm.address_space<cbuf>>,
                               %sb: memref<16x2xi8, #hivm.address_space<cbuf>>,
                               %short: memref<16x1xi8, #hivm.address_space<cbuf>>,
                               %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %k = arith.constant 32 : index
    hivm.hir.mmadmxL1 {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
      ins(%a, %b, %sa, %sb, %true, %c16, %k, %c16
          : memref<16x32xi8, #hivm.address_space<cbuf>>,
            memref<32x16xi8, #hivm.address_space<cbuf>>,
            memref<16x2xi8, #hivm.address_space<cbuf>>,
            memref<16x2xi8, #hivm.address_space<cbuf>>,
            i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    // expected-error @below {{scaleA needs at least 2 groups per row}}
    hivm.hir.mmadmxL1 {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
      ins(%a, %b, %short, %sb, %true, %c16, %k, %c16
          : memref<16x32xi8, #hivm.address_space<cbuf>>,
            memref<32x16xi8, #hivm.address_space<cbuf>>,
            memref<16x1xi8, #hivm.address_space<cbuf>>,
            memref<16x2xi8, #hivm.address_space<cbuf>>,
            i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @a6_packed_fp4_storage_k32(%a: memref<16x32xi8, #hivm.address_space<cbuf>>,
                               %b: memref<32x16xi8, #hivm.address_space<cbuf>>,
                               %sa: memref<16x2xi8, #hivm.address_space<cbuf>>,
                               %sb: memref<16x2xi8, #hivm.address_space<cbuf>>,
                               %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %k = arith.constant 32 : index
    hivm.hir.mmadmxL1 {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
      ins(%a, %b, %sa, %sb, %true, %c16, %k, %c16
          : memref<16x32xi8, #hivm.address_space<cbuf>>,
            memref<32x16xi8, #hivm.address_space<cbuf>>,
            memref<16x2xi8, #hivm.address_space<cbuf>>,
            memref<16x2xi8, #hivm.address_space<cbuf>>,
            i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @packed_fp4_storage_k16(%a: memref<16x16xi8, #hivm.address_space<cbuf>>,
                               %b: memref<16x16xi8, #hivm.address_space<cbuf>>,
                               %sa: memref<16x1xi8, #hivm.address_space<cbuf>>,
                               %sb: memref<16x1xi8, #hivm.address_space<cbuf>>,
                               %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %k = arith.constant 16 : index
    // expected-error @below {{result is unsupported}}
    hivm.hir.mmadmxL1 {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
      ins(%a, %b, %sa, %sb, %true, %c16, %k, %c16
          : memref<16x16xi8, #hivm.address_space<cbuf>>,
            memref<16x16xi8, #hivm.address_space<cbuf>>,
            memref<16x1xi8, #hivm.address_space<cbuf>>,
            memref<16x1xi8, #hivm.address_space<cbuf>>,
            i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @unformatted_fp8_k64(%a: memref<16x64xf8E5M2, #hivm.address_space<cbuf>>,
                               %b: memref<64x16xf8E5M2, #hivm.address_space<cbuf>>,
                               %sa: memref<16x2xi8, #hivm.address_space<cbuf>>,
                               %sb: memref<16x2xi8, #hivm.address_space<cbuf>>,
                               %c: memref<16x16xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    hivm.hir.mmadmxL1
      ins(%a, %b, %sa, %sb, %true, %c16, %c64, %c16
          : memref<16x64xf8E5M2, #hivm.address_space<cbuf>>,
            memref<64x16xf8E5M2, #hivm.address_space<cbuf>>,
            memref<16x2xi8, #hivm.address_space<cbuf>>,
            memref<16x2xi8, #hivm.address_space<cbuf>>,
            i1, index, index, index)
      outs(%c : memref<16x16xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----

// Both scale buffers are tiled along rows and groups. The 15 rows of A can
// use a padded tile. Checking B requires N, independently of M.
!a = memref<15x128xf8E5M2, #hivm.address_space<cbuf>>
!b = memref<128x32xf8E5M2, #hivm.address_space<cbuf>>
!c = memref<15x32xf32, #hivm.address_space<cc>>
!scaleA = memref<1x2x16x2xi8, #hivm.address_space<cbuf>>
!scaleB = memref<2x2x16x2xi8, #hivm.address_space<cbuf>>
!dynamicRows = memref<?x2x16x2xi8, #hivm.address_space<cbuf>>
!shortGroups = memref<?x1x16x2xi8, #hivm.address_space<cbuf>>
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @tiled_mmadmx_scales(%a: !a, %b: !b, %sa: !scaleA, %sb: !scaleB,
                                 %dynamic: !dynamicRows, %short: !shortGroups,
                                 %c: !c) {
    %true = arith.constant true
    %m = arith.constant 15 : index
    %k = arith.constant 128 : index
    %n = arith.constant 32 : index
    hivm.hir.mmadmxL1 ins(%a, %b, %sa, %sb, %true, %m, %k, %n
        : !a, !b, !scaleA, !scaleB, i1, index, index, index)
      outs(%c : !c)
    hivm.hir.mmadmxL1 ins(%a, %b, %sa, %dynamic, %true, %m, %k, %n
        : !a, !b, !scaleA, !dynamicRows, i1, index, index, index)
      outs(%c : !c)
    // expected-error @below {{scaleB needs at least 32 rows}}
    hivm.hir.mmadmxL1 ins(%a, %b, %sa, %sa, %true, %m, %k, %n
        : !a, !b, !scaleA, !scaleA, i1, index, index, index)
      outs(%c : !c)
    // expected-error @below {{scaleB needs at least 4 groups per row}}
    hivm.hir.mmadmxL1 ins(%a, %b, %sa, %short, %true, %m, %k, %n
        : !a, !b, !scaleA, !shortGroups, i1, index, index, index)
      outs(%c : !c)
    return
  }
}
