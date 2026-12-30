// RUN: bishengir-opt -hivm-insert-fixpipe -hivm-inline-fixpipe='inline-quant-scale=true' %s -split-input-file -verify-diagnostics | FileCheck %s --check-prefix=PRE-OPTION
// RUN: bishengir-opt -hivm-insert-fixpipe -hivm-inline-fixpipe %s -split-input-file -verify-diagnostics | FileCheck %s

// Fractal mmadL1: all-4D inputs/output, check fixpipe insertion doesn't crash
// CHECK-LABEL: func.func @test_fractal_mmadL1_fixpipe
// CHECK: hivm.hir.mmadL1
module attributes {hacc.target = #hacc.target<"Ascend950PR_9599">} {
  func.func @test_fractal_mmadL1_fixpipe(%a: tensor<20x10x16x16xf16>, %b: tensor<5x20x16x16xf16>) -> tensor<160x80xf32> {
    %c160 = arith.constant 160 : index
    %c320 = arith.constant 320 : index
    %c80 = arith.constant 80 : index
    %false = arith.constant false
    %empty = tensor.empty() : tensor<160x80xf32>
    %mmad = hivm.hir.mmadL1 ins(%a, %b, %false, %c160, %c320, %c80 : tensor<20x10x16x16xf16>, tensor<5x20x16x16xf16>, i1, index, index, index) outs(%empty : tensor<160x80xf32>) -> tensor<160x80xf32>
    return %mmad : tensor<160x80xf32>
  }
}

// -----

// Keep a static fixpipe before a dynamic slice when the slice is immediately
// inserted back into a static tensor. Moving the slice before fixpipe would
// make its result dynamic and prevent downstream CV 1:2 tiling.
// CHECK-LABEL: func.func @keep_fixpipe_before_dynamic_slice
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe
// CHECK-SAME: ins(%arg0 : tensor<16x32xf32>) outs(%arg1 : tensor<16x32xf32>)
// CHECK-SAME: -> tensor<16x32xf32>
// CHECK-NEXT: %[[SLICE:.*]] = tensor.extract_slice %[[FIX]][0, 0] [16, %arg3] [1, 1]
// CHECK-SAME: tensor<16x32xf32> to tensor<16x?xf32>
// CHECK-NEXT: %[[INSERT:.*]] = tensor.insert_slice %[[SLICE]] into %arg2
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @keep_fixpipe_before_dynamic_slice(
      %arg0: tensor<16x32xf32>, %arg1: tensor<16x32xf32>,
      %arg2: tensor<16x32xf32>, %arg3: index) -> tensor<16x32xf32> {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<16x32xf32>) outs(%arg1 : tensor<16x32xf32>)
        -> tensor<16x32xf32>
    %1 = tensor.extract_slice %0[0, 0] [16, %arg3] [1, 1]
        : tensor<16x32xf32> to tensor<16x?xf32>
    %2 = tensor.insert_slice %1 into %arg2[0, 0] [16, %arg3] [1, 1]
        : tensor<16x?xf32> into tensor<16x32xf32>
    return %2 : tensor<16x32xf32>
  }
}

// -----

// Fractal C output: mmadL1 result feeds convert_layout{ND->Fractal} -> inline fixpipe as NZ2NZ
// CHECK-LABEL: func.func @test_fractal_c_nz2nz_fixpipe
// CHECK-NOT: hivm.hir.convert_layout
// CHECK: hivm.hir.fixpipe
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @test_fractal_c_nz2nz_fixpipe(%arg0: tensor<16x16xf16>, %arg1: tensor<16x16xf16>, %arg2: memref<1x1x16x16xf32>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %empty = tensor.empty() : tensor<16x16xf32>
    %mmad = hivm.hir.mmadL1 ins(%arg0, %arg1, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    %fractal = hivm.hir.convert_layout %mmad output_shape [1, 1, 16, 16] {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>, srcLayout = #hivm.data_layout<ND>} : (tensor<16x16xf32>) -> tensor<1x1x16x16xf32>
    hivm.hir.store ins(%fractal : tensor<1x1x16x16xf32>) outs(%arg2 : memref<1x1x16x16xf32>)
    return
  }
}
// -----

// Batch fractal C output: batchMmadL1 result feeds convert_layout{ND->Fractal} -> inline fixpipe as NZ2NZ
// CHECK-LABEL: func.func @test_batch_fractal_c_nz2nz_fixpipe
// CHECK-NOT: hivm.hir.convert_layout
// CHECK: hivm.hir.fixpipe
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @test_batch_fractal_c_nz2nz_fixpipe(%arg0: tensor<2x32x64xf16>, %arg1: tensor<2x64x32xf16>, %arg2: memref<2x2x2x16x16xf32>) {
    %true = arith.constant true
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %empty = tensor.empty() : tensor<2x32x32xf32>
    %mmad = hivm.hir.batchMmadL1 ins(%arg0, %arg1, %true, %c32, %c64, %c32 : tensor<2x32x64xf16>, tensor<2x64x32xf16>, i1, index, index, index) outs(%empty : tensor<2x32x32xf32>) -> tensor<2x32x32xf32>
    %fractal = hivm.hir.convert_layout %mmad output_shape [2, 2, 2, 16, 16] {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>, srcLayout = #hivm.data_layout<ND>} : (tensor<2x32x32xf32>) -> tensor<2x2x2x16x16xf32>
    hivm.hir.store ins(%fractal : tensor<2x2x2x16x16xf32>) outs(%arg2 : memref<2x2x2x16x16xf32>)
    return
  }
}
// -----

// When NO convert_layout{ND->Fractal} follows mmadL1, fall back to NZ2ND
// CHECK-LABEL: func.func @test_nd_c_nz2nd_fixpipe_fallback
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @test_nd_c_nz2nd_fixpipe_fallback(%arg0: tensor<16x16xi8>, %arg1: tensor<16x16xi8>, %arg2: memref<16x16xf32>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %empty = tensor.empty() : tensor<16x16xi32>
    %mmad = hivm.hir.mmadL1 ins(%arg0, %arg1, %true, %c16, %c16, %c16 : tensor<16x16xi8>, tensor<16x16xi8>, i1, index, index, index) outs(%empty : tensor<16x16xi32>) -> tensor<16x16xi32>
    %cast_empty = tensor.empty() : tensor<16x16xf32>
    %casted = hivm.hir.vcast ins(%mmad : tensor<16x16xi32>) outs(%cast_empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%casted : tensor<16x16xf32>) outs(%arg2 : memref<16x16xf32>)
    return
  }
}
// -----

// CV scenario: mmadL1 result goes to vector ops (vadd, vcast) -> should NOT get NZ2NZ fixpipe, stays NZ2ND
// CHECK-LABEL: func.func @test_cv_mmad_vector_consumer_no_nz2nz
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
// CHECK: hivm.hir.vadd
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @test_cv_mmad_vector_consumer_no_nz2nz(%arg0: tensor<16x16xf16>, %arg1: tensor<16x16xf16>, %arg2: memref<16x16xf16>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %cst = arith.constant 1.000000e+00 : f32
    %empty = tensor.empty() : tensor<16x16xf32>
    %mmad = hivm.hir.mmadL1 ins(%arg0, %arg1, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    %add_empty = tensor.empty() : tensor<16x16xf32>
    %added = hivm.hir.vadd ins(%mmad, %cst : tensor<16x16xf32>, f32) outs(%add_empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    %cast_empty = tensor.empty() : tensor<16x16xf16>
    %casted = hivm.hir.vcast ins(%added : tensor<16x16xf32>) outs(%cast_empty : tensor<16x16xf16>) round_mode = <rint> -> tensor<16x16xf16>
    hivm.hir.store ins(%casted : tensor<16x16xf16>) outs(%arg2 : memref<16x16xf16>)
    return
  }
}
// -----
// s_C_int8: int8 fractal C fixpipe with [16,32] block sizes.
// CHECK-LABEL: func.func @test_int8_fractal_c_nz2nz_fixpipe
// CHECK: hivm.hir.fixpipe
module attributes {hacc.target = #hacc.target<"Ascend950PR_9599">} {
  func.func @test_int8_fractal_c_nz2nz_fixpipe(%gm: memref<2x10x16x32xi8, #hivm.address_space<gm>>) {
    %c0 = arith.constant 0 : index
    %false = arith.constant false
    %a = arith.constant dense<0> : tensor<10x10x16x32xi8>
    %b = arith.constant dense<0> : tensor<2x10x32x32xi8>
    %c = tensor.empty() : tensor<160x64xi32>
    %mmad = hivm.hir.mmadL1 ins(%a, %b, %false, %c0, %c0, %c0 : tensor<10x10x16x32xi8>, tensor<2x10x32x32xi8>, i1, index, index, index) outs(%c : tensor<160x64xi32>) -> tensor<160x64xi32>
    %fractal = hivm.hir.convert_layout %mmad output_shape [2, 10, 16, 32] {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 32]>, srcLayout = #hivm.data_layout<ND>} : (tensor<160x64xi32>) -> tensor<2x10x16x32xi32>
    %strided = memref.cast %gm : memref<2x10x16x32xi8, #hivm.address_space<gm>> to memref<2x10x16x32xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>} ins(%fractal : tensor<2x10x16x32xi32>) outs(%strided : memref<2x10x16x32xi8, strided<[?, ?, ?, ?], offset: ?>, #hivm.address_space<gm>>)
    return
  }
}

// -----

// CHECK-LABEL: func.func @dotdot
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @dotdot(%4: tensor<16x16xf32>, %e4: tensor<16x16xf32>, %e5: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %7 = tensor.empty() : tensor<16x16xf32>
    %8 = hivm.hir.mmadL1 ins(%4, %e4, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%7 : tensor<16x16xf32>) -> tensor<16x16xf32>
    // Intermediate f32 fixpipe uses channel_split + fractal L1 dest.
    // CHECK: %[[ARG0:.*]] = hivm.hir.fixpipe {channel_split = true} ins(%[[input:.*]] : tensor<16x16xf32>) outs(%[[out0:.*]] : tensor<2x1x16x8xf32>) -> tensor<2x1x16x8xf32>
    %9 = tensor.empty() : tensor<16x16xf32>
    // CHECK: %[[ARG1:.*]] = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true} ins(%[[ARG0]]
    %10 = hivm.hir.mmadL1 ins(%8, %e5, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%9 : tensor<16x16xf32>) -> tensor<16x16xf32>
    // Final fixpipe keeps NZ2ND.
    // CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%[[ARG1]] : tensor<16x16xf32>) outs(%[[out1:.*]] : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %10 : tensor<16x16xf32>
  }
}

// -----

// Inserted i32 L1 fixpipe between i8-input mmads: no channel split/merge on
// the i32 dst, so dma_mode is switched to NZ2NZ in place (default, omitted).
// CHECK-LABEL: func.func @dotdot_i8
// CHECK: %[[ARG0:.*]] = hivm.hir.fixpipe ins(%[[input:.*]] : tensor<32x32xi32>) outs(%[[out0:.*]] : tensor<32x32xi32>) -> tensor<32x32xi32>
// CHECK-NOT: channel_split
// CHECK: %[[ARG1:.*]] = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true} ins(%[[ARG0]]
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%[[ARG1]] : tensor<32x32xi32>) outs(%[[out1:.*]] : tensor<32x32xi32>) -> tensor<32x32xi32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @dotdot_i8(%4: tensor<32x32xi8>, %e4: tensor<32x32xi8>, %e5: tensor<32x32xi32>) -> tensor<32x32xi32> {
    %true = arith.constant true
    %c32 = arith.constant 32 : index
    %7 = tensor.empty() : tensor<32x32xi32>
    %8 = hivm.hir.mmadL1 ins(%4, %e4, %true, %c32, %c32, %c32 : tensor<32x32xi8>, tensor<32x32xi8>, i1, index, index, index) outs(%7 : tensor<32x32xi32>) -> tensor<32x32xi32>
    %9 = tensor.empty() : tensor<32x32xi32>
    %10 = hivm.hir.mmadL1 ins(%8, %e5, %true, %c32, %c32, %c32 : tensor<32x32xi32>, tensor<32x32xi32>, i1, index, index, index) outs(%9 : tensor<32x32xi32>) -> tensor<32x32xi32>
    return %10 : tensor<32x32xi32>
  }
}

// -----

// Pre-inserted NZ2ND fixpipe (no channel split/merge on the f16 dst).
// InlineFixpipe must switch dma_mode to NZ2NZ in place (default, omitted).
// CHECK-LABEL: func.func @dotdot_preinserted_nz2nd_to_nz2nz
// CHECK: %[[MMAD0:.*]] = hivm.hir.mmadL1
// CHECK: %[[FP:.*]] = hivm.hir.fixpipe {{.*pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>.*}} ins(%[[MMAD0]] : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf16>) -> tensor<16x16xf16>
// CHECK-NOT: dma_mode = #hivm.dma_mode<nz2nd>
// CHECK: hivm.hir.mmadL1 {{.*}}ins(%[[FP]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @dotdot_preinserted_nz2nd_to_nz2nz(%4: tensor<16x16xf16>, %e4: tensor<16x16xf16>, %e5: tensor<16x16xf16>) -> tensor<16x16xf32> {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %7 = tensor.empty() : tensor<16x16xf32>
    %8 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%4, %e4, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%7 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %fp_dst = tensor.empty() : tensor<16x16xf16>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
        ins(%8 : tensor<16x16xf32>) outs(%fp_dst : tensor<16x16xf16>)
        -> tensor<16x16xf16>
    %9 = tensor.empty() : tensor<16x16xf32>
    %10 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%fp, %e5, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%9 : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %10 : tensor<16x16xf32>
  }
}

// -----

// Pre-inserted NZ2ND f32 fixpipe: channel split retargets dest to fractal 16x8.
// CHECK-LABEL: func.func @dotdot_preinserted_nz2nd_channel_split
// CHECK: %[[MMAD0:.*]] = hivm.hir.mmadL1
// CHECK: %[[FP:.*]] = hivm.hir.fixpipe {channel_split = true} ins(%[[MMAD0]] : tensor<16x16xf32>) outs(%{{.*}} : tensor<2x1x16x8xf32>) -> tensor<2x1x16x8xf32>
// CHECK: hivm.hir.mmadL1 {{.*}}ins(%[[FP]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @dotdot_preinserted_nz2nd_channel_split(%4: tensor<16x16xf32>, %e4: tensor<16x16xf32>, %e5: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %7 = tensor.empty() : tensor<16x16xf32>
    %8 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%4, %e4, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%7 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %fp_dst = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%8 : tensor<16x16xf32>) outs(%fp_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    %9 = tensor.empty() : tensor<16x16xf32>
    %10 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%fp, %e5, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%9 : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %10 : tensor<16x16xf32>
  }
}

// -----

// Pre-inserted NZ2ND i8 fixpipe: channel merge retargets dest to fractal 16x32.
// CHECK-LABEL: func.func @dotdot_preinserted_nz2nd_channel_merge
// CHECK: %[[MMAD0:.*]] = hivm.hir.mmadL1
// CHECK: %[[FP:.*]] = hivm.hir.fixpipe {{.*pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>.*}} ins(%[[MMAD0]] : tensor<32x32xi32>) outs(%{{.*}} : tensor<1x2x16x32xi8>) -> tensor<1x2x16x32xi8>
// CHECK: hivm.hir.mmadL1 {{.*}}ins(%[[FP]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @dotdot_preinserted_nz2nd_channel_merge(%a: tensor<32x32xi8>, %b: tensor<32x32xi8>, %b2: tensor<32x32xi8>) -> tensor<32x32xi32> {
    %true = arith.constant true
    %c32 = arith.constant 32 : index
    %out0 = tensor.empty() : tensor<32x32xi32>
    %mmad0 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%a, %b, %true, %c32, %c32, %c32 : tensor<32x32xi8>, tensor<32x32xi8>, i1, index, index, index)
        outs(%out0 : tensor<32x32xi32>) -> tensor<32x32xi32>
    %fp_dst = tensor.empty() : tensor<32x32xi8>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>}
        ins(%mmad0 : tensor<32x32xi32>) outs(%fp_dst : tensor<32x32xi8>)
        -> tensor<32x32xi8>
    %out1 = tensor.empty() : tensor<32x32xi32>
    %mmad1 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%fp, %b2, %true, %c32, %c32, %c32 : tensor<32x32xi8>, tensor<32x32xi8>, i1, index, index, index)
        outs(%out1 : tensor<32x32xi32>) -> tensor<32x32xi32>
    return %mmad1 : tensor<32x32xi32>
  }
}

// -----

// CHECK-LABEL: func.func @inline_fixpipe_fuse_i32_to_i8_with_saturate
// CHECK-NOT: hivm.hir.vcast
// CHECK: hivm.hir.fixpipe {{.*pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>}}
// CHECK-NOT: hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_fuse_i32_to_i8_with_saturate(
      %mmad_res: tensor<16x16xi32>,
      %fixpipe_dst: tensor<16x16xi32>,
      %cast_dst: tensor<16x16xi8>,
      %store_dst: memref<16x16xi8, strided<[16, 1]>>) {
    %fixpipe = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad_res : tensor<16x16xi32>) outs(%fixpipe_dst : tensor<16x16xi32>)
        -> tensor<16x16xi32>
    %cast = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = true,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%fixpipe : tensor<16x16xi32>) outs(%cast_dst : tensor<16x16xi8>)
        round_mode = <trunc> -> tensor<16x16xi8>
    hivm.hir.store ins(%cast : tensor<16x16xi8>)
        outs(%store_dst : memref<16x16xi8, strided<[16, 1]>>)
    return
  }
}

// -----

// Decomposed i32->i8 cast chain (i32->i16->i8) must still fuse as S322I8.
// CHECK-LABEL: func.func @inline_fixpipe_fuse_i32_to_i8_cast_chain
// CHECK-NOT: hivm.hir.vcast
// CHECK: hivm.hir.fixpipe {{.*pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>.*}} outs(%{{.*}} : memref
// CHECK-NOT: hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_fuse_i32_to_i8_cast_chain(
      %mmad_res: tensor<16x16xi32>,
      %fixpipe_dst: tensor<16x16xi32>,
      %cast_i16_dst: tensor<16x16xi16>,
      %cast_i8_dst: tensor<16x16xi8>,
      %store_dst: memref<16x16xi8, strided<[16, 1]>>) {
    %fixpipe = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad_res : tensor<16x16xi32>) outs(%fixpipe_dst : tensor<16x16xi32>)
        -> tensor<16x16xi32>
    %cast_i16 = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = true,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%fixpipe : tensor<16x16xi32>) outs(%cast_i16_dst : tensor<16x16xi16>)
        round_mode = <trunc> -> tensor<16x16xi16>
    %cast_i8 = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = true,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%cast_i16 : tensor<16x16xi16>) outs(%cast_i8_dst : tensor<16x16xi8>)
        round_mode = <trunc> -> tensor<16x16xi8>
    hivm.hir.store ins(%cast_i8 : tensor<16x16xi8>)
        outs(%store_dst : memref<16x16xi8, strided<[16, 1]>>)
    return
  }
}

// -----

// Decomposed i32->i8 via float (i32->f32->f16->i8). Float steps may set
// enable_saturate=false; fusion still uses overall i32->i8 as S322I8 when the
// final cast allows saturation.
// CHECK-LABEL: func.func @inline_fixpipe_fuse_i32_to_i8_via_float_cast_chain
// CHECK-NOT: hivm.hir.vcast
// CHECK: hivm.hir.fixpipe {{.*pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>.*}} outs(%{{.*}} : memref
// CHECK-NOT: hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_fuse_i32_to_i8_via_float_cast_chain(
      %mmad_res: tensor<32x32xi32>,
      %fixpipe_dst: tensor<32x32xi32>,
      %cast_f32_dst: tensor<32x32xf32>,
      %cast_f16_dst: tensor<32x32xf16>,
      %cast_i8_dst: tensor<32x32xi8>,
      %store_dst: memref<32x32xi8, strided<[32, 1]>>) {
    %fixpipe = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad_res : tensor<32x32xi32>) outs(%fixpipe_dst : tensor<32x32xi32>)
        -> tensor<32x32xi32>
    %cast_f32 = hivm.hir.vcast {
        enable_overflow = false, enable_saturate = false,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%fixpipe : tensor<32x32xi32>) outs(%cast_f32_dst : tensor<32x32xf32>)
        round_mode = <trunc> -> tensor<32x32xf32>
    %cast_f16 = hivm.hir.vcast {
        enable_overflow = false, enable_saturate = false,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%cast_f32 : tensor<32x32xf32>) outs(%cast_f16_dst : tensor<32x32xf16>)
        round_mode = <trunc> -> tensor<32x32xf16>
    %cast_i8 = hivm.hir.vcast {
        enable_overflow = false, enable_saturate = true,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%cast_f16 : tensor<32x32xf16>) outs(%cast_i8_dst : tensor<32x32xi8>)
        round_mode = <trunc> -> tensor<32x32xi8>
    hivm.hir.store ins(%cast_i8 : tensor<32x32xi8>)
        outs(%store_dst : memref<32x32xi8, strided<[32, 1]>>)
    return
  }
}

// -----

// CHECK-LABEL: func.func @inline_fixpipe_no_fuse_i32_to_i8_cast_chain_without_saturate
// CHECK: hivm.hir.fixpipe
// CHECK-NOT: pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>
// CHECK: hivm.hir.vcast
// CHECK: hivm.hir.vcast
// CHECK: hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_no_fuse_i32_to_i8_cast_chain_without_saturate(
      %mmad_res: tensor<16x16xi32>,
      %fixpipe_dst: tensor<16x16xi32>,
      %cast_i16_dst: tensor<16x16xi16>,
      %cast_i8_dst: tensor<16x16xi8>,
      %store_dst: memref<16x16xi8, strided<[16, 1]>>) {
    %fixpipe = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad_res : tensor<16x16xi32>) outs(%fixpipe_dst : tensor<16x16xi32>)
        -> tensor<16x16xi32>
    %cast_i16 = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = true,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%fixpipe : tensor<16x16xi32>) outs(%cast_i16_dst : tensor<16x16xi16>)
        round_mode = <trunc> -> tensor<16x16xi16>
    %cast_i8 = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = false,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%cast_i16 : tensor<16x16xi16>) outs(%cast_i8_dst : tensor<16x16xi8>)
        round_mode = <truncwithoverflow> -> tensor<16x16xi8>
    hivm.hir.store ins(%cast_i8 : tensor<16x16xi8>)
        outs(%store_dst : memref<16x16xi8, strided<[16, 1]>>)
    return
  }
}

// -----

// CHECK-LABEL: func.func @inline_fixpipe_no_fuse_i32_to_i8_without_saturate
// CHECK: hivm.hir.fixpipe
// CHECK-NOT: pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>
// CHECK: hivm.hir.vcast {enable_overflow = true, enable_saturate = false
// CHECK: hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_no_fuse_i32_to_i8_without_saturate(
      %mmad_res: tensor<16x16xi32>,
      %fixpipe_dst: tensor<16x16xi32>,
      %cast_dst: tensor<16x16xi8>,
      %store_dst: memref<16x16xi8, strided<[16, 1]>>) {
    %fixpipe = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad_res : tensor<16x16xi32>) outs(%fixpipe_dst : tensor<16x16xi32>)
        -> tensor<16x16xi32>
    %cast = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = false,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%fixpipe : tensor<16x16xi32>) outs(%cast_dst : tensor<16x16xi8>)
        round_mode = <truncwithoverflow> -> tensor<16x16xi8>
    hivm.hir.store ins(%cast : tensor<16x16xi8>)
        outs(%store_dst : memref<16x16xi8, strided<[16, 1]>>)
    return
  }
}

// -----

// Chained mmad with f32->f16 vcast between them and before store:
//   intermediate fixpipe+vcast -> NZ2NZ fractal f16 feeding next mmad
//   final fixpipe+vcast+store -> NZ2ND fixpipe with F322F16 into memref
// CHECK-LABEL: func.func @chain_matmul_with_vcast
// CHECK-NOT: hivm.hir.vcast
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @chain_matmul_with_vcast(
      %a: tensor<16x16xf16>,
      %b: tensor<16x16xf16>,
      %c: tensor<16x16xf16>,
      %dst: memref<16x16xf16, strided<[16, 1]>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %empty0 = tensor.empty() : tensor<16x16xf32>
    %mmad0 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%a, %b, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%empty0 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %fp0_dst = tensor.empty() : tensor<16x16xf32>
    %fp0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad0 : tensor<16x16xf32>) outs(%fp0_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    %cast_dst = tensor.empty() : tensor<16x16xf16>
    %cast0 = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = false,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%fp0 : tensor<16x16xf32>) outs(%cast_dst : tensor<16x16xf16>)
        -> tensor<16x16xf16>
    // Intermediate: fused F322F16 fixpipe keeps ND f16 dest (no channel split/merge).
    // CHECK: %[[FP0:.*]] = hivm.hir.fixpipe {{.*pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>.*}} ins(%{{.*}} : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf16>) -> tensor<16x16xf16>
    // CHECK: %[[MMAD1:.*]] = hivm.hir.mmadL1 {{.*}}ins(%[[FP0]]
    %empty1 = tensor.empty() : tensor<16x16xf32>
    %mmad1 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%cast0, %c, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%empty1 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %fp1_dst = tensor.empty() : tensor<16x16xf32>
    %fp1 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad1 : tensor<16x16xf32>) outs(%fp1_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    %cast1 = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = false,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%fp1 : tensor<16x16xf32>) outs(%cast_dst : tensor<16x16xf16>)
        -> tensor<16x16xf16>
    // Final: fuse vcast+store into NZ2ND fixpipe with F322F16.
    // CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%[[MMAD1]] : tensor<16x16xf32>) outs(%{{.*}} : memref<16x16xf16, strided<[16, 1]>>)
    // CHECK-NOT: hivm.hir.store
    hivm.hir.store ins(%cast1 : tensor<16x16xf16>)
        outs(%dst : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// Chained mmad with i32->i8 vcast between them:
//   intermediate fixpipe+vcast -> NZ2NZ fractal i8 (channel merge, C0=32)
//   final fixpipe+vcast+store -> NZ2ND fixpipe with S322I8 into memref
// CHECK-LABEL: func.func @chain_matmul_with_vcast_i8
// CHECK-NOT: hivm.hir.vcast
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @chain_matmul_with_vcast_i8(
      %a: tensor<32x32xi8>,
      %b: tensor<32x32xi8>,
      %c: tensor<32x32xi8>,
      %dst: memref<32x32xi8, strided<[32, 1]>>) {
    %true = arith.constant true
    %c32 = arith.constant 32 : index
    %empty0 = tensor.empty() : tensor<32x32xi32>
    %mmad0 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%a, %b, %true, %c32, %c32, %c32 : tensor<32x32xi8>, tensor<32x32xi8>, i1, index, index, index)
        outs(%empty0 : tensor<32x32xi32>) -> tensor<32x32xi32>
    %fp0_dst = tensor.empty() : tensor<32x32xi32>
    %fp0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad0 : tensor<32x32xi32>) outs(%fp0_dst : tensor<32x32xi32>)
        -> tensor<32x32xi32>
    %cast_dst = tensor.empty() : tensor<32x32xi8>
    %cast0 = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = true,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%fp0 : tensor<32x32xi32>) outs(%cast_dst : tensor<32x32xi8>)
        round_mode = <trunc> -> tensor<32x32xi8>
    // Intermediate: fused S322I8 dest is i8, so channel merge retargets to fractal.
    // CHECK: %[[FP0:.*]] = hivm.hir.fixpipe {{.*pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>.*}} ins(%{{.*}} : tensor<32x32xi32>) outs(%{{.*}} : tensor<1x2x16x32xi8>) -> tensor<1x2x16x32xi8>
    // CHECK: %[[MMAD1:.*]] = hivm.hir.mmadL1 {{.*}}ins(%[[FP0]]
    %empty1 = tensor.empty() : tensor<32x32xi32>
    %mmad1 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%cast0, %c, %true, %c32, %c32, %c32 : tensor<32x32xi8>, tensor<32x32xi8>, i1, index, index, index)
        outs(%empty1 : tensor<32x32xi32>) -> tensor<32x32xi32>
    %fp1_dst = tensor.empty() : tensor<32x32xi32>
    %fp1 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad1 : tensor<32x32xi32>) outs(%fp1_dst : tensor<32x32xi32>)
        -> tensor<32x32xi32>
    %cast1 = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = true,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%fp1 : tensor<32x32xi32>) outs(%cast_dst : tensor<32x32xi8>)
        round_mode = <trunc> -> tensor<32x32xi8>
    // Final: fuse vcast+store into NZ2ND fixpipe with S322I8 (GM dest, no merge).
    // CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>} ins(%[[MMAD1]] : tensor<32x32xi32>) outs(%{{.*}} : memref<32x32xi8, strided<[32, 1]>>)
    // CHECK-NOT: hivm.hir.store
    hivm.hir.store ins(%cast1 : tensor<32x32xi8>)
        outs(%dst : memref<32x32xi8, strided<[32, 1]>>)
    return
  }
}

// -----

// Two-layer i8 mmad (1x1 x 1x1024, then 1x1024 x 1024x1) with an i32->f32->f16->i8
// vcast chain between them. Intermediate fusion uses overall i32->i8 as S322I8
// and channel-merges to fractal 32x1x16x32 (M=1 padded). Final store of i32 is
// fused into NZ2ND fixpipe. annotation.mark on the i8 result is preserved.
// CHECK-LABEL: func.func @chain_matmul_i32_to_i8_via_float_1x1024
// CHECK-NOT: hivm.hir.vcast
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @chain_matmul_i32_to_i8_via_float_1x1024(
      %a: tensor<1x1xi8>,
      %b: tensor<1x1024xi8>,
      %c: tensor<1024x1xi8>,
      %dst: memref<1x1xi32, strided<[1, 1]>>) {
    %true = arith.constant true
    %c1 = arith.constant 1 : index
    %c1024 = arith.constant 1024 : index
    %empty0 = tensor.empty() : tensor<1x1024xi32>
    %mmad0 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%a, %b, %true, %c1, %c1, %c1024
            : tensor<1x1xi8>, tensor<1x1024xi8>, i1, index, index, index)
        outs(%empty0 : tensor<1x1024xi32>) -> tensor<1x1024xi32>
    %fp0_dst = tensor.empty() : tensor<1x1024xi32>
    %fp0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad0 : tensor<1x1024xi32>) outs(%fp0_dst : tensor<1x1024xi32>)
        -> tensor<1x1024xi32>
    %f32_dst = tensor.empty() : tensor<1x1024xf32>
    %cast_f32 = hivm.hir.vcast {
        enable_overflow = false, enable_saturate = false,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%fp0 : tensor<1x1024xi32>) outs(%f32_dst : tensor<1x1024xf32>)
        round_mode = <trunc> -> tensor<1x1024xf32>
    %f16_dst = tensor.empty() : tensor<1x1024xf16>
    %cast_f16 = hivm.hir.vcast {
        enable_overflow = false, enable_saturate = false,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%cast_f32 : tensor<1x1024xf32>) outs(%f16_dst : tensor<1x1024xf16>)
        round_mode = <trunc> -> tensor<1x1024xf16>
    %i8_dst = tensor.empty() : tensor<1x1024xi8>
    %cast_i8 = hivm.hir.vcast {
        enable_overflow = false, enable_saturate = true,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%cast_f16 : tensor<1x1024xf16>) outs(%i8_dst : tensor<1x1024xi8>)
        round_mode = <trunc> -> tensor<1x1024xi8>
    annotation.mark %cast_i8 : tensor<1x1024xi8>
    // Intermediate: fused S322I8 dest is i8, so channel merge retargets to fractal.
    // CHECK: %[[FP0:.*]] = hivm.hir.fixpipe {{.*pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>.*}} ins(%{{.*}} : tensor<1x1024xi32>) outs(%{{.*}} : tensor<32x1x16x32xi8>) -> tensor<32x1x16x32xi8>
    // CHECK: annotation.mark %[[FP0]]
    // CHECK: %[[MMAD1:.*]] = hivm.hir.mmadL1 {{.*}}ins(%[[FP0]]
    %empty1 = tensor.empty() : tensor<1x1xi32>
    %mmad1 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%cast_i8, %c, %true, %c1, %c1024, %c1
            : tensor<1x1024xi8>, tensor<1024x1xi8>, i1, index, index, index)
        outs(%empty1 : tensor<1x1xi32>) -> tensor<1x1xi32>
    %fp1_dst = tensor.empty() : tensor<1x1xi32>
    %fp1 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad1 : tensor<1x1xi32>) outs(%fp1_dst : tensor<1x1xi32>)
        -> tensor<1x1xi32>
    // Final: fuse store into NZ2ND fixpipe (no extra quant).
    // CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%[[MMAD1]] : tensor<1x1xi32>) outs(%{{.*}} : memref<1x1xi32, strided<[1, 1]>>)
    // CHECK-NOT: hivm.hir.store
    hivm.hir.store ins(%fp1 : tensor<1x1xi32>)
        outs(%dst : memref<1x1xi32, strided<[1, 1]>>)
    return
  }
}

// -----

// When mmad0's result feeds mmad1 as the A-matrix input while mmad1's outs
// (accumulator init) comes from a different mmad, insertFixpipe must replace
// only the ins use with the fixpipe result and leave the outs init on the
// prior mmad's raw L0C result.
//
// CHECK-LABEL: func.func @chained_mmad_ins_with_separate_l0c_init
// CHECK: %[[MMADPREV:.*]] = hivm.hir.mmadL1 ins(%{{.*}} : tensor<16x16xf16>
// CHECK: %[[MMAD0:.*]] = hivm.hir.mmadL1 {{.*}}ins(%{{.*}} : tensor<16x16xf16>
// CHECK: %[[FIX0:.*]] = hivm.hir.fixpipe {{.*}}ins(%[[MMAD0]]
// CHECK: %[[MMAD1:.*]] = hivm.hir.mmadL1 {{.*}}ins(%[[FIX0]]
// CHECK-SAME: outs(%[[MMADPREV]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @chained_mmad_ins_with_separate_l0c_init(
      %a: tensor<16x16xf16>,
      %b: tensor<16x16xf16>,
      %a2: tensor<16x16xf16>,
      %b2: tensor<16x16xf16>,
      %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %empty0 = tensor.empty() : tensor<16x16xf32>
    %mmad_prev = hivm.hir.mmadL1
        ins(%a, %b, %true, %c16, %c16, %c16
            : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%empty0 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %empty1 = tensor.empty() : tensor<16x16xf32>
    %mmad0 = hivm.hir.mmadL1
        ins(%a2, %b2, %true, %c16, %c16, %c16
            : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%empty1 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %mmad1 = hivm.hir.mmadL1
        ins(%mmad0, %c, %true, %c16, %c16, %c16
            : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%mmad_prev : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %mmad1 : tensor<16x16xf32>
  }
}

// -----

// Sink store into fallback_not_exec if, then let greedy fold Cube-side
// vcast / vtranspose / store into fixpipe (L0C -> GM, nz2dn + pre_quant).
// CHECK-LABEL: func.func @inline_fixpipe_fallback_not_exec_cast_transpose_store
// CHECK: scf.if %{{.*}} {
// CHECK:   hivm.hir.vbrc
// CHECK:   hivm.hir.vcast
// CHECK:   hivm.hir.vtranspose
// CHECK:   hivm.hir.store
// CHECK: } else {
// CHECK:   hivm.hir.fixpipe
// CHECK-SAME: dma_mode = #hivm.dma_mode<nz2dn>
// CHECK-SAME: outs(%{{.*}} : memref<16x16xf16
// CHECK-NOT: hivm.hir.store
// CHECK: } {fallback_not_exec

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_fallback_not_exec_cast_transpose_store(
      %cond: i1,
      %l0c: tensor<16x16xf32>,
      %gm: memref<16x16xf16, strided<[16, 1]>>) {
    %cst = arith.constant 0.000000e+00 : f32
    %brc_init = tensor.empty() : tensor<16x16xf32>
    %res = scf.if %cond -> (tensor<16x16xf32>) {
      %brc = hivm.hir.vbrc ins(%cst : f32) outs(%brc_init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %brc : tensor<16x16xf32>
    } else {
      %ub = tensor.empty() : tensor<16x16xf32>
      %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%l0c : tensor<16x16xf32>) outs(%ub : tensor<16x16xf32>)
          -> tensor<16x16xf32>
      scf.yield %fix : tensor<16x16xf32>
    } {fallback_not_exec}
    %cast_init = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast ins(%res : tensor<16x16xf32>) outs(%cast_init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %tr_init = tensor.empty() : tensor<16x16xf16>
    %tr = hivm.hir.vtranspose ins(%cast : tensor<16x16xf16>) outs(%tr_init : tensor<16x16xf16>) permutation = [1, 0] -> tensor<16x16xf16>
    hivm.hir.store ins(%tr : tensor<16x16xf16>) outs(%gm : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// CHECK-LABEL: func.func @used_at_input_and_init
// CHECK: %[[MMAD0:.*]] = hivm.hir.mmadL1
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {channel_split = true} ins(%[[MMAD0]] : tensor<16x16xf32>)
// CHECK: %[[MMAD1:.*]] = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true} ins(%[[FIX]], %[[_:.*]] : tensor<2x1x16x8xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%[[MMAD0]] : tensor<16x16xf32>) -> tensor<16x16xf32>
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%[[MMAD1]] : tensor<16x16xf32>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @used_at_input_and_init(%arg0: tensor<16x16xf16>, %arg1: tensor<16x16xf16>, %arg2: tensor<16x16xf16>, %arg3: tensor<16x16xf16>, %arg4: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %0 = tensor.empty() : tensor<16x16xf32>
    %1 = tensor.empty() : tensor<16x16xf32>
    %2 = hivm.hir.mmadL1 ins(%arg2, %arg3, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%1 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %3 = hivm.hir.mmadL1 ins(%2, %arg4, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%2 : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %3 : tensor<16x16xf32>
  }
}

// -----

  // Sink cast + transpose + extract_slice + store; greedy swaps extract_slice
  // onto L0C then folds store into fixpipe (nz2dn + pre_quant -> GM subview).
  // CHECK-LABEL: func.func @inline_fixpipe_fallback_not_exec_cast_transpose_slice_store
  // CHECK: scf.if %{{.*}} {
  // CHECK:   hivm.hir.vbrc
  // CHECK:   hivm.hir.vcast
  // CHECK:   hivm.hir.vtranspose
  // CHECK:   tensor.extract_slice
  // CHECK:   hivm.hir.store
  // CHECK: } else {
  // CHECK:   %[[SLICE:.*]] = tensor.extract_slice
  // CHECK-SAME: : tensor<16x16xf32> to tensor<8x8xf32>
  // CHECK:   hivm.hir.fixpipe
  // CHECK-SAME: dma_mode = #hivm.dma_mode<nz2dn>
  // CHECK-SAME: ins(%[[SLICE]] : tensor<8x8xf32>)
  // CHECK-SAME: outs(%{{.*}} : memref<8x8xf16
  // CHECK-NOT: hivm.hir.store
  // CHECK: } {fallback_not_exec
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_fallback_not_exec_cast_transpose_slice_store(
      %cond: i1,
      %l0c: tensor<16x16xf32>,
      %gm: memref<16x16xf16, strided<[16, 1]>>) {
    %cst = arith.constant 0.000000e+00 : f32
    %brc_init = tensor.empty() : tensor<16x16xf32>
    %res = scf.if %cond -> (tensor<16x16xf32>) {
      %brc = hivm.hir.vbrc ins(%cst : f32) outs(%brc_init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %brc : tensor<16x16xf32>
    } else {
      %ub = tensor.empty() : tensor<16x16xf32>
      %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%l0c : tensor<16x16xf32>) outs(%ub : tensor<16x16xf32>)
          -> tensor<16x16xf32>
      scf.yield %fix : tensor<16x16xf32>
    } {fallback_not_exec}
    %cast_init = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast ins(%res : tensor<16x16xf32>) outs(%cast_init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %tr_init = tensor.empty() : tensor<16x16xf16>
    %tr = hivm.hir.vtranspose ins(%cast : tensor<16x16xf16>) outs(%tr_init : tensor<16x16xf16>) permutation = [1, 0] -> tensor<16x16xf16>
    %slice = tensor.extract_slice %tr[0, 0] [8, 8] [1, 1]
        : tensor<16x16xf16> to tensor<8x8xf16>
    %gm_subview = memref.subview %gm[0, 0] [8, 8] [1, 1]
        : memref<16x16xf16, strided<[16, 1]>> to memref<8x8xf16, strided<[16, 1]>>
    hivm.hir.store ins(%slice : tensor<8x8xf16>) outs(%gm_subview : memref<8x8xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// Basic fallback_not_exec sink: store only (no cast / transpose / slice).
// CHECK-LABEL: func.func @inline_fixpipe_fallback_not_exec_store
// CHECK: scf.if %{{.*}} {
// CHECK:   %[[BRC:.*]] = hivm.hir.vbrc
// CHECK:   hivm.hir.store ins(%[[BRC]]
// CHECK: } else {
// CHECK:   hivm.hir.fixpipe
// CHECK-SAME: outs(%{{.*}} : memref<16x16xf32
// CHECK-NOT: hivm.hir.store
// CHECK: } {fallback_not_exec
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_fallback_not_exec_store(
      %cond: i1,
      %l0c: tensor<16x16xf32>,
      %gm: memref<16x16xf32, strided<[16, 1]>>) {
    %cst = arith.constant 0.000000e+00 : f32
    %brc_init = tensor.empty() : tensor<16x16xf32>
    %res = scf.if %cond -> (tensor<16x16xf32>) {
      %brc = hivm.hir.vbrc ins(%cst : f32) outs(%brc_init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %brc : tensor<16x16xf32>
    } else {
      %ub = tensor.empty() : tensor<16x16xf32>
      %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%l0c : tensor<16x16xf32>) outs(%ub : tensor<16x16xf32>)
          -> tensor<16x16xf32>
      scf.yield %fix : tensor<16x16xf32>
    } {fallback_not_exec}
    hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%gm : memref<16x16xf32, strided<[16, 1]>>)
    return
  }
}

// -----

// An unscaled i32 -> f32 -> f16 cast chain cannot fuse as DEQF16.
// Keep the casts and store outside the fallback branches.
// CHECK-LABEL: func.func @inline_fixpipe_fallback_unscaled_i32_to_f16
// CHECK: %[[RES:.*]] = scf.if %{{.*}} -> (tensor<16x16xi32>) {
// CHECK:   hivm.hir.fixpipe
// CHECK: } {fallback_not_exec}
// CHECK: %[[F32:.*]] = hivm.hir.vcast ins(%[[RES]]
// CHECK: %[[F16:.*]] = hivm.hir.vcast ins(%[[F32]]
// CHECK: hivm.hir.store ins(%[[F16]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_fallback_unscaled_i32_to_f16(
      %cond: i1, %fallback: tensor<16x16xi32>,
      %l0c: tensor<16x16xi32>, %gm: memref<16x16xf16>) {
    %res = scf.if %cond -> (tensor<16x16xi32>) {
      scf.yield %fallback : tensor<16x16xi32>
    } else {
      %ub = tensor.empty() : tensor<16x16xi32>
      %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%l0c : tensor<16x16xi32>) outs(%ub : tensor<16x16xi32>)
          -> tensor<16x16xi32>
      scf.yield %fix : tensor<16x16xi32>
    } {fallback_not_exec}
    %f32_init = tensor.empty() : tensor<16x16xf32>
    %f32 = hivm.hir.vcast ins(%res : tensor<16x16xi32>) outs(%f32_init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %f16_init = tensor.empty() : tensor<16x16xf16>
    %f16 = hivm.hir.vcast ins(%f32 : tensor<16x16xf32>) outs(%f16_init : tensor<16x16xf16>) -> tensor<16x16xf16>
    hivm.hir.store ins(%f16 : tensor<16x16xf16>) outs(%gm : memref<16x16xf16>)
    return
  }
}

// -----

// Without fallback_not_exec the sink must not apply: store stays outside the if.
// CHECK-LABEL: func.func @inline_fixpipe_no_fallback_not_exec_no_sink
// CHECK: %[[RES:.*]] = scf.if %{{.*}} -> (tensor<16x16xf32>) {
// CHECK:   hivm.hir.vbrc
// CHECK:   scf.yield
// CHECK: } else {
// CHECK:   hivm.hir.fixpipe
// CHECK:   scf.yield
// CHECK: }
// CHECK-NOT: fallback_not_exec
// CHECK: hivm.hir.store ins(%[[RES]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_no_fallback_not_exec_no_sink(
      %cond: i1,
      %l0c: tensor<16x16xf32>,
      %gm: memref<16x16xf32, strided<[16, 1]>>) {
    %cst = arith.constant 0.000000e+00 : f32
    %brc_init = tensor.empty() : tensor<16x16xf32>
    %res = scf.if %cond -> (tensor<16x16xf32>) {
      %brc = hivm.hir.vbrc ins(%cst : f32) outs(%brc_init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %brc : tensor<16x16xf32>
    } else {
      %ub = tensor.empty() : tensor<16x16xf32>
      %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%l0c : tensor<16x16xf32>) outs(%ub : tensor<16x16xf32>)
          -> tensor<16x16xf32>
      scf.yield %fix : tensor<16x16xf32>
    }
    hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%gm : memref<16x16xf32, strided<[16, 1]>>)
    return
  }
}

// -----

// fallback_not_exec if + store nested inside scf.for.
// CHECK-LABEL: func.func @inline_fixpipe_fallback_not_exec_inside_for
// CHECK: scf.for
// CHECK:   scf.if %{{.*}} {
// CHECK:     %[[BRC:.*]] = hivm.hir.vbrc
// CHECK:     hivm.hir.store ins(%[[BRC]]
// CHECK:   } else {
// CHECK:     hivm.hir.fixpipe
// CHECK-SAME: outs(%{{.*}} : memref<16x16xf32
// CHECK-NOT: hivm.hir.store
// CHECK:   } {fallback_not_exec
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_fallback_not_exec_inside_for(
      %lb: index, %ub: index, %step: index,
      %cond: i1,
      %l0c: tensor<16x16xf32>,
      %gm: memref<16x16xf32, strided<[16, 1]>>) {
    %cst = arith.constant 0.000000e+00 : f32
    %brc_init = tensor.empty() : tensor<16x16xf32>
    scf.for %i = %lb to %ub step %step {
      %res = scf.if %cond -> (tensor<16x16xf32>) {
        %brc = hivm.hir.vbrc ins(%cst : f32) outs(%brc_init : tensor<16x16xf32>) -> tensor<16x16xf32>
        scf.yield %brc : tensor<16x16xf32>
      } else {
        %empty = tensor.empty() : tensor<16x16xf32>
        %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
            ins(%l0c : tensor<16x16xf32>) outs(%empty : tensor<16x16xf32>)
            -> tensor<16x16xf32>
        scf.yield %fix : tensor<16x16xf32>
      } {fallback_not_exec}
      hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%gm : memref<16x16xf32, strided<[16, 1]>>)
    }
    return
  }
}

// -----

// Debug users of the fallback_not_exec result must be cloned into both
// branches. The Cube branch keeps a debug-only f32 fixpipe while the original
// fixpipe still absorbs cast + store.
// CHECK-LABEL: func.func @inline_fixpipe_fallback_not_exec_debug
// CHECK: scf.if %{{.*}} {
// CHECK:   %[[BRC:.*]] = hivm.hir.vbrc
// CHECK:   hivm.hir.debug
// CHECK-SAME: %[[BRC]] : tensor<16x16xf32>
// CHECK:   hivm.hir.vcast
// CHECK:   hivm.hir.store
// CHECK: } else {
// CHECK:   %[[DEBUG_FIX:.*]] = hivm.hir.fixpipe
// CHECK-SAME: used_for_debug_op = true
// CHECK:   hivm.hir.debug
// CHECK-SAME: %[[DEBUG_FIX]] : tensor<16x16xf32>
// CHECK:   hivm.hir.fixpipe
// CHECK-SAME: pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>
// CHECK-SAME: outs(%{{.*}} : memref<16x16xf16
// CHECK: } {fallback_not_exec
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_fallback_not_exec_debug(
      %cond: i1,
      %l0c: tensor<16x16xf32>,
      %gm: memref<16x16xf16, strided<[16, 1]>>) {
    %cst = arith.constant 0.000000e+00 : f32
    %brc_init = tensor.empty() : tensor<16x16xf32>
    %res = scf.if %cond -> (tensor<16x16xf32>) {
      %brc = hivm.hir.vbrc ins(%cst : f32) outs(%brc_init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %brc : tensor<16x16xf32>
    } else {
      %ub = tensor.empty() : tensor<16x16xf32>
      %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%l0c : tensor<16x16xf32>) outs(%ub : tensor<16x16xf32>)
          -> tensor<16x16xf32>
      scf.yield %fix : tensor<16x16xf32>
    } {fallback_not_exec}
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " accumulator: "} %res : tensor<16x16xf32>
    %cast_init = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast ins(%res : tensor<16x16xf32>) outs(%cast_init : tensor<16x16xf16>) -> tensor<16x16xf16>
    hivm.hir.store ins(%cast : tensor<16x16xf16>) outs(%gm : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// annotation.mark on the fallback_not_exec if-result is ignored when walking
// the store chain (same as hivm.debug / tensor.dim): it does not count as a
// second user, so the sink still applies. Unlike debug, a mark cannot be
// usefully replayed in both branches; the mark on the old if-result is erased.
// Marks on values that still exist (e.g. the L0C source) are left in place.
// CHECK-LABEL: func.func @inline_fixpipe_fallback_not_exec_markop
// CHECK: annotation.mark %{{.*}} : tensor<16x16xf32>
// CHECK: scf.if %{{.*}} {
// CHECK:   %[[BRC:.*]] = hivm.hir.vbrc
// CHECK:   hivm.hir.store ins(%[[BRC]]
// CHECK: } else {
// CHECK:   hivm.hir.fixpipe
// CHECK-SAME: outs(%{{.*}} : memref<16x16xf32
// CHECK-NOT: hivm.hir.store
// CHECK: } {fallback_not_exec
// CHECK-NOT: annotation.mark %{{.*}} : tensor<16x16xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_fallback_not_exec_markop(
      %cond: i1,
      %l0c: tensor<16x16xf32>,
      %gm: memref<16x16xf32, strided<[16, 1]>>) {
    %cst = arith.constant 0.000000e+00 : f32
    %brc_init = tensor.empty() : tensor<16x16xf32>
    annotation.mark %l0c : tensor<16x16xf32>
    %res = scf.if %cond -> (tensor<16x16xf32>) {
      %brc = hivm.hir.vbrc ins(%cst : f32) outs(%brc_init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %brc : tensor<16x16xf32>
    } else {
      %ub = tensor.empty() : tensor<16x16xf32>
      %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%l0c : tensor<16x16xf32>) outs(%ub : tensor<16x16xf32>)
          -> tensor<16x16xf32>
      scf.yield %fix : tensor<16x16xf32>
    } {fallback_not_exec}
    // expected-warning @below {{dropping annotation.mark on fallback_not_exec if result; the tensor no longer exists after InlineFixpipe sink}}
    annotation.mark %res : tensor<16x16xf32>
    hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%gm : memref<16x16xf32, strided<[16, 1]>>)
    return
  }
}

// -----

// Dynamic extract_slice offsets/sizes (and the matching GM subview) sit after
// the if; the sink hoists those effect-free defs so they dominate uses inside
// both branches.
// CHECK-LABEL: func.func @inline_fixpipe_fallback_not_exec_dynamic_slice_store
// CHECK: scf.if %{{.*}} {
// CHECK:   hivm.hir.vbrc
// CHECK:   tensor.extract_slice
// CHECK:   hivm.hir.store
// CHECK: } else {
// CHECK:   tensor.extract_slice
// CHECK: } {fallback_not_exec
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_fallback_not_exec_dynamic_slice_store(
      %cond: i1,
      %l0c: tensor<16x16xf32>,
      %gm: memref<16x16xf16, strided<[16, 1]>>,
      %off: index,
      %sz: index) {
    %cst = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %brc_init = tensor.empty() : tensor<16x16xf32>
    %res = scf.if %cond -> (tensor<16x16xf32>) {
      %brc = hivm.hir.vbrc ins(%cst : f32) outs(%brc_init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %brc : tensor<16x16xf32>
    } else {
      %ub = tensor.empty() : tensor<16x16xf32>
      %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%l0c : tensor<16x16xf32>) outs(%ub : tensor<16x16xf32>)
          -> tensor<16x16xf32>
      scf.yield %fix : tensor<16x16xf32>
    } {fallback_not_exec}
    %cast_init = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast ins(%res : tensor<16x16xf32>) outs(%cast_init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %tr_init = tensor.empty() : tensor<16x16xf16>
    %tr = hivm.hir.vtranspose ins(%cast : tensor<16x16xf16>) outs(%tr_init : tensor<16x16xf16>) permutation = [1, 0] -> tensor<16x16xf16>
    %off0 = arith.addi %off, %c0 : index
    %slice = tensor.extract_slice %tr[%off0, %off0] [%sz, %sz] [1, 1]
        : tensor<16x16xf16> to tensor<?x?xf16>
    %gm_subview = memref.subview %gm[%off0, %off0] [%sz, %sz] [1, 1]
        : memref<16x16xf16, strided<[16, 1]>> to memref<?x?xf16, strided<[16, 1], offset: ?>>
    hivm.hir.store ins(%slice : tensor<?x?xf16>) outs(%gm_subview : memref<?x?xf16, strided<[16, 1], offset: ?>>)
    return
  }
}

// -----

// The fallback_not_exec consumer chain is nested inside a second scf.if, so
// its dynamic slice indices / store dst are defined in that inner region and
// cannot dominate a sunk if (and sinking would drop the inner guard). The
// sink must not apply and must not crash: the fallback if keeps its result
// and the store stays nested.
// CHECK-LABEL: func.func @inline_fixpipe_fallback_not_exec_nested_if_no_sink
// CHECK: %[[RES:.*]] = scf.if %{{.*}} -> (tensor<16x16xf32>) {
// CHECK:   hivm.hir.vbrc
// CHECK:   scf.yield
// CHECK: } else {
// CHECK:   hivm.hir.fixpipe
// CHECK:   scf.yield
// CHECK: } {fallback_not_exec}
// CHECK: scf.if %{{.*}} {
// CHECK:   tensor.extract_slice
// CHECK:   hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_fixpipe_fallback_not_exec_nested_if_no_sink(
      %cond: i1,
      %cond2: i1,
      %l0c: tensor<16x16xf32>,
      %gm: memref<16x16xf16, strided<[16, 1]>>,
      %off: index,
      %sz: index) {
    %cst = arith.constant 0.000000e+00 : f32
    %brc_init = tensor.empty() : tensor<16x16xf32>
    %res = scf.if %cond -> (tensor<16x16xf32>) {
      %brc = hivm.hir.vbrc ins(%cst : f32) outs(%brc_init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %brc : tensor<16x16xf32>
    } else {
      %ub = tensor.empty() : tensor<16x16xf32>
      %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%l0c : tensor<16x16xf32>) outs(%ub : tensor<16x16xf32>)
          -> tensor<16x16xf32>
      scf.yield %fix : tensor<16x16xf32>
    } {fallback_not_exec}
    scf.if %cond2 {
      %cast_init = tensor.empty() : tensor<16x16xf16>
      %cast = hivm.hir.vcast ins(%res : tensor<16x16xf32>) outs(%cast_init : tensor<16x16xf16>) -> tensor<16x16xf16>
      %o = arith.addi %off, %off : index
      %slice = tensor.extract_slice %cast[%o, %o] [%sz, %sz] [1, 1]
          : tensor<16x16xf16> to tensor<?x?xf16>
      %sub = memref.subview %gm[%o, %o] [%sz, %sz] [1, 1]
          : memref<16x16xf16, strided<[16, 1]>> to memref<?x?xf16, strided<[16, 1], offset: ?>>
      hivm.hir.store ins(%slice : tensor<?x?xf16>) outs(%sub : memref<?x?xf16, strided<[16, 1], offset: ?>>)
    }
    return
  }
}

// -----

// Ping-pong: mmad0 result is both stored (non-MacroOp user, so InsertFixpipe
// takes NZ2ND not L0C->L1) and used as mmad1's L0C accumulator init.
// isNz2NzSupported must still skip rewriting that outs use, otherwise mmad1
// would accumulate into the fixpipe tensor instead of L0C.
// CHECK-LABEL: func.func @remain_in_l0c_store_and_accumulate
// CHECK: %[[MMAD0:.*]] = hivm.hir.mmadL1
// CHECK: %[[SLICE0:.*]] = tensor.extract_slice %[[MMAD0]]
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%[[SLICE0]]
// CHECK: hivm.hir.mmadL1 {{.*}}outs(%[[MMAD0]] : tensor<16x16xf32>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @remain_in_l0c_store_and_accumulate(
      %a: tensor<16x16xf32>,
      %b: tensor<16x16xf32>,
      %dst0: memref<16x16xf32, strided<[16, 1]>>,
      %dst1: memref<16x16xf32, strided<[16, 1]>>,
      %off: index,
      %sz: index) {
    %true = arith.constant true
    %false = arith.constant false
    %c16 = arith.constant 16 : index
    %empty = tensor.empty() : tensor<16x16xf32>
    %mmad0 = hivm.hir.mmadL1 {already_set_real_mkn, hivm.remain_in_l0c, normalized_in_L0C}
        ins(%a, %b, %true, %c16, %c16, %c16
            : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    %slice0 = tensor.extract_slice %mmad0[%off, 0] [%sz, 16] [1, 1]
        : tensor<16x16xf32> to tensor<?x16xf32>
    %sub0 = memref.subview %dst0[0, 0] [%sz, 16] [1, 1]
        : memref<16x16xf32, strided<[16, 1]>> to memref<?x16xf32, strided<[16, 1]>>
    hivm.hir.store ins(%slice0 : tensor<?x16xf32>)
        outs(%sub0 : memref<?x16xf32, strided<[16, 1]>>)
    %mmad1 = hivm.hir.mmadL1 {already_set_real_mkn, normalized_in_L0C}
        ins(%a, %b, %false, %c16, %c16, %c16
            : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%mmad0 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %slice1 = tensor.extract_slice %mmad1[%off, 0] [%sz, 16] [1, 1]
        : tensor<16x16xf32> to tensor<?x16xf32>
    %sub1 = memref.subview %dst1[0, 0] [%sz, 16] [1, 1]
        : memref<16x16xf32, strided<[16, 1]>> to memref<?x16xf32, strided<[16, 1]>>
    hivm.hir.store ins(%slice1 : tensor<?x16xf32>)
        outs(%sub1 : memref<?x16xf32, strided<[16, 1]>>)
    return
  }
}

// -----

// Cube consumer on a reg-based arch: the intermediate fixpipe dest is L1
// (printed as cbuf). The returned mmad result still goes to UB.
// CHECK-LABEL: func.func @mmad_cube_consumer_marks_l1_empty
// CHECK: %[[MMAD0:.*]] = hivm.hir.mmadL1
// CHECK: %[[L1_DST:.*]] = tensor.empty() {hivm.address_space = #hivm.address_space<cbuf>, "hivm.inserted-tensor"} : tensor<2x1x16x8xf32>
// CHECK: %[[FIX0:.*]] = hivm.hir.fixpipe {channel_split = true} ins(%[[MMAD0]] : tensor<16x16xf32>) outs(%[[L1_DST]] : tensor<2x1x16x8xf32>) -> tensor<2x1x16x8xf32>
// CHECK: %[[MMAD1:.*]] = hivm.hir.mmadL1
// CHECK-SAME: ins(%[[FIX0]]
// CHECK: %[[UB_DST:.*]] = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
// CHECK: %[[FIX1:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%[[MMAD1]] : tensor<16x16xf32>) outs(%[[UB_DST]] : tensor<16x16xf32>) -> tensor<16x16xf32>
// CHECK: return %[[FIX1]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @mmad_cube_consumer_marks_l1_empty(
      %a: tensor<16x16xf32>, %b: tensor<16x16xf32>,
      %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %init0 = tensor.empty() : tensor<16x16xf32>
    %mmad0 = hivm.hir.mmadL1 {already_set_real_mkn}
        ins(%a, %b, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%init0 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %init1 = tensor.empty() : tensor<16x16xf32>
    %mmad1 = hivm.hir.mmadL1 {already_set_real_mkn}
        ins(%mmad0, %c, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%init1 : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %mmad1 : tensor<16x16xf32>
  }
}

// -----

// A fixpipe whose single user is the scf.yield of an scf.for and whose source
// is a batchMmadL1 result must stay inside the loop: hoisting it out leaves
// the batch op's use chain crossing the loop boundary, which breaks
// TileBatchMMIntoLoop (it requires the BatchMmadL1 -> Fixpipe chain to stay in
// the same block).
//
// CHECK-LABEL: func.func @keep_batchmmadl1_fixpipe_inside_scf_for
// CHECK: scf.for
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
// CHECK: scf.yield %{{.*}} : tensor<2x16x16xf32>
// CHECK-NOT: hivm.hir.fixpipe
func.func @keep_batchmmadl1_fixpipe_inside_scf_for(
    %a: tensor<2x16x16xf16>,
    %b: tensor<2x16x16xf16>,
    %dst: memref<2x16x16xf32, strided<[256, 16, 1]>>) {
  %true = arith.constant true
  %c16 = arith.constant 16 : index
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %init = tensor.empty() : tensor<2x16x16xf32>
  %for_res = scf.for %iv = %c0_i32 to %c2_i32 step %c1_i32
      iter_args(%acc = %init) -> (tensor<2x16x16xf32>) : i32 {
    %bmm = hivm.hir.batchMmadL1
        ins(%a, %b, %true, %c16, %c16, %c16
            : tensor<2x16x16xf16>, tensor<2x16x16xf16>, i1, index, index, index)
        outs(%init : tensor<2x16x16xf32>) -> tensor<2x16x16xf32>
    %fp_init = tensor.empty() : tensor<2x16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%bmm : tensor<2x16x16xf32>) outs(%fp_init : tensor<2x16x16xf32>)
        -> tensor<2x16x16xf32>
    scf.yield %fp : tensor<2x16x16xf32>
  }
  hivm.hir.store ins(%for_res : tensor<2x16x16xf32>)
      outs(%dst : memref<2x16x16xf32, strided<[256, 16, 1]>>)
  return
}

// -----

// f32 cube consumer uses channel_split and a fractal L1 dest; that dest
// must still be marked L1 + inserted-tensor.
// CHECK-LABEL: func.func @mmad_cube_consumer_channel_split_marks_l1_empty
// CHECK: %[[MMAD0:.*]] = hivm.hir.mmadL1
// CHECK: %[[L1_DST:.*]] = tensor.empty() {hivm.address_space = #hivm.address_space<cbuf>, "hivm.inserted-tensor"} : tensor<2x1x16x8xf32>
// CHECK: %[[FIX0:.*]] = hivm.hir.fixpipe {channel_split = true} ins(%[[MMAD0]] : tensor<16x16xf32>) outs(%[[L1_DST]] : tensor<2x1x16x8xf32>) -> tensor<2x1x16x8xf32>
// CHECK: hivm.hir.mmadL1
// CHECK-SAME: ins(%[[FIX0]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @mmad_cube_consumer_channel_split_marks_l1_empty(
      %a: tensor<16x16xf32>, %b: tensor<16x16xf32>,
      %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %init0 = tensor.empty() : tensor<16x16xf32>
    %mmad0 = hivm.hir.mmadL1 {already_set_real_mkn}
        ins(%a, %b, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%init0 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %init1 = tensor.empty() : tensor<16x16xf32>
    %mmad1 = hivm.hir.mmadL1 {already_set_real_mkn}
        ins(%mmad0, %c, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%init1 : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %mmad1 : tensor<16x16xf32>
  }
}

// -----

// Nested scf.if from a mix kernel (triton_dot_2): the then-branch mmad is
// consumed by vabs, so fixpipe is inserted before the vector op. The
// else-branch nested if yields either mmad or a vector tensor (vbrc);
// fixpipe is inserted on the mmad side so both sides yield UB.
// CHECK-LABEL: func.func @mmad_in_nested_scf_if_inserts_fixpipe
// CHECK: %[[RES:.*]] = scf.if %{{.*}} -> (tensor<16x16xf32>) {
// CHECK:   %[[MMAD0:.*]] = hivm.hir.mmadL1
// CHECK:   %[[UB0:.*]] = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
// CHECK:   %[[FIX0:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%[[MMAD0]] : tensor<16x16xf32>) outs(%[[UB0]] : tensor<16x16xf32>) -> tensor<16x16xf32>
// CHECK:   %[[ABS:.*]] = hivm.hir.vabs ins(%[[FIX0]]
// CHECK:   scf.yield %[[ABS]]
// CHECK: } else {
// CHECK:   %[[INNER:.*]] = scf.if %{{.*}} -> (tensor<16x16xf32>) {
// CHECK:     %[[MMAD1:.*]] = hivm.hir.mmadL1
// CHECK:     %[[UB1:.*]] = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
// CHECK:     %[[FIX1:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%[[MMAD1]] : tensor<16x16xf32>) outs(%[[UB1]] : tensor<16x16xf32>) -> tensor<16x16xf32>
// CHECK:     scf.yield %[[FIX1]]
// CHECK:   } else {
// CHECK:     scf.yield
// CHECK:   } {may_not_exec
// CHECK:   scf.yield %[[INNER]]
// CHECK: }
// CHECK: hivm.hir.store ins(%[[RES]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @mmad_in_nested_scf_if_inserts_fixpipe(
      %cond0: i1, %cond1: i1,
      %a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %c: tensor<16x16xf32>,
      %dst: memref<16x16xf32, strided<[16, 1]>>) {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %cst = arith.constant 0.000000e+00 : f32
    %empty = tensor.empty() : tensor<16x16xf32>
    %zero = hivm.hir.vbrc ins(%cst : f32) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    %res = scf.if %cond0 -> (tensor<16x16xf32>) {
      %init = tensor.empty() : tensor<16x16xf32>
      %mmad = hivm.hir.mmadL1 {already_set_real_mkn, normalized_in_L0C}
          ins(%a, %b, %true, %c16, %c16, %c16
              : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
          outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
      %abs = hivm.hir.vabs ins(%mmad : tensor<16x16xf32>)
          outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %abs : tensor<16x16xf32>
    } else {
      %init = tensor.empty() : tensor<16x16xf32>
      %inner = scf.if %cond1 -> (tensor<16x16xf32>) {
        %add = hivm.hir.vadd ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>)
            outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
        %mmad = hivm.hir.mmadL1 {already_set_real_mkn, normalized_in_L0C}
            ins(%add, %c, %true, %c16, %c16, %c16
                : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
            outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
        scf.yield %mmad : tensor<16x16xf32>
      } else {
        scf.yield %zero : tensor<16x16xf32>
      } {may_not_exec, normalized_in_L0C = [0 : i32]}
      scf.yield %inner : tensor<16x16xf32>
    }
    hivm.hir.store ins(%res : tensor<16x16xf32>)
        outs(%dst : memref<16x16xf32, strided<[16, 1]>>)
    return
  }
}

// -----

// 3D f32: 3x16x16 -> leading 3, M=16, N=16, C0=8
// N1 = ceil(16/8) = 2, M1 = ceil(16/16) = 1  =>  3x2x1x16x8xf32
// CHECK-LABEL: func.func @batch_dotdot_f32_keeps_leading_dim
// CHECK: %[[FP:.*]] = hivm.hir.fixpipe {channel_split = true} ins(%{{.*}} : tensor<3x16x16xf32>) outs(%{{.*}} : tensor<3x2x1x16x8xf32>) -> tensor<3x2x1x16x8xf32>
// CHECK: hivm.hir.batchMmadL1 {fixpipe_for_result_already_inserted = true} ins(%[[FP]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @batch_dotdot_f32_keeps_leading_dim(
      %a: tensor<3x16x16xf32>, %b: tensor<3x16x16xf32>,
      %c: tensor<3x16x16xf32>) -> tensor<3x16x16xf32> {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %empty0 = tensor.empty() : tensor<3x16x16xf32>
    %mmad0 = hivm.hir.batchMmadL1
        ins(%a, %b, %true, %c16, %c16, %c16
            : tensor<3x16x16xf32>, tensor<3x16x16xf32>, i1, index, index, index)
        outs(%empty0 : tensor<3x16x16xf32>) -> tensor<3x16x16xf32>
    %empty1 = tensor.empty() : tensor<3x16x16xf32>
    %mmad1 = hivm.hir.batchMmadL1
        ins(%mmad0, %c, %true, %c16, %c16, %c16
            : tensor<3x16x16xf32>, tensor<3x16x16xf32>, i1, index, index, index)
        outs(%empty1 : tensor<3x16x16xf32>) -> tensor<3x16x16xf32>
    return %mmad1 : tensor<3x16x16xf32>
  }
}

// -----

// 3D i8: an i8-input MMAD produces i32, then an S322I8 Fixpipe feeds the
// next i8-input MMAD. Converting that Fixpipe to NZ2NZ must preserve the
// leading batch dimension while applying channel merge.
// 2x32x32 -> leading 2, M=32, N=32, C0=32 (channel merge)
// N1 = ceil(32/32) = 1, M1 = ceil(32/16) = 2  =>  2x1x2x16x32xi8
// CHECK-LABEL: func.func @batch_dotdot_i8_keeps_leading_dim
// CHECK: %[[FP:.*]] = hivm.hir.fixpipe {{.*pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>.*}} ins(%{{.*}} : tensor<2x32x32xi32>) outs(%{{.*}} : tensor<2x1x2x16x32xi8>) -> tensor<2x1x2x16x32xi8>
// CHECK-NOT: channel_split
// CHECK: hivm.hir.batchMmadL1 {fixpipe_for_result_already_inserted = true} ins(%[[FP]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @batch_dotdot_i8_keeps_leading_dim(
      %a: tensor<2x32x32xi8>, %b: tensor<2x32x32xi8>,
      %c: tensor<2x32x32xi8>) -> tensor<2x32x32xi32> {
    %true = arith.constant true
    %c32 = arith.constant 32 : index
    %empty0 = tensor.empty() : tensor<2x32x32xi32>
    %mmad0 = hivm.hir.batchMmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%a, %b, %true, %c32, %c32, %c32
            : tensor<2x32x32xi8>, tensor<2x32x32xi8>, i1, index, index, index)
        outs(%empty0 : tensor<2x32x32xi32>) -> tensor<2x32x32xi32>
    %fixpipe_dst = tensor.empty() : tensor<2x32x32xi8>
    %fixpipe = hivm.hir.fixpipe {
        dma_mode = #hivm.dma_mode<nz2nd>,
        pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>}
        ins(%mmad0 : tensor<2x32x32xi32>)
        outs(%fixpipe_dst : tensor<2x32x32xi8>) -> tensor<2x32x32xi8>
    %empty1 = tensor.empty() : tensor<2x32x32xi32>
    %mmad1 = hivm.hir.batchMmadL1
        ins(%fixpipe, %c, %true, %c32, %c32, %c32
            : tensor<2x32x32xi8>, tensor<2x32x32xi8>, i1, index, index, index)
        outs(%empty1 : tensor<2x32x32xi32>) -> tensor<2x32x32xi32>
    return %mmad1 : tensor<2x32x32xi32>
  }
}

// -----

// Mix-kernel scf.if: then/else write different C dests, so isMixKernel is
// true, but both yields stay in L0C and the if carries remain_in_l0c.
// getInsertPointOutOfIf hoists past that if, so one fixpipe after the
// merged result serves the store.
// Distilled from a mix AIC/AIV kernel where an outer mmadL1 is yielded
// through a may_not_exec scf.if whose then-branch writes a different L0C.
// CHECK-LABEL: func.func @mmad_l0c_mix_if_single_fixpipe
// CHECK: %[[MMAD0:.*]] = hivm.hir.mmadL1
// CHECK: %[[IF:.*]] = scf.if
// CHECK: %[[MMAD1:.*]] = hivm.hir.mmadL1
// CHECK-NOT: hivm.hir.fixpipe
// CHECK: scf.yield %[[MMAD1]]
// CHECK: } else {
// CHECK: scf.yield %[[MMAD0]]
// CHECK: }
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: ins(%[[IF]]
// CHECK-SAME: outs(%{{.*}} : memref<64x64xf32
// CHECK-NOT: hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @mmad_l0c_mix_if_single_fixpipe(
      %cond: i1,
      %a: tensor<64x32xbf16>,
      %b: tensor<32x64xbf16>,
      %c: tensor<64x64xbf16>,
      %d: tensor<64x64xbf16>,
      %dst: memref<64x64xf32, strided<[64, 1]>>) {
    %true = arith.constant true
    %false = arith.constant false
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %empty0 = tensor.empty() : tensor<64x64xf32>
    %mmad0 = hivm.hir.mmadL1 {already_set_real_mkn, hivm.remain_in_l0c = [0 : i32]}
        ins(%a, %b, %true, %c64, %c32, %c64
            : tensor<64x32xbf16>, tensor<32x64xbf16>, i1, index, index, index)
        outs(%empty0 : tensor<64x64xf32>) -> tensor<64x64xf32>
    %empty1 = tensor.empty() : tensor<64x64xf32>
    %if_res = scf.if %cond -> (tensor<64x64xf32>) {
      %mmad1 = hivm.hir.mmadL1 {a_transpose, already_set_real_mkn, hivm.remain_in_l0c = [0 : i32]}
          ins(%c, %d, %false, %c64, %c64, %c64
              : tensor<64x64xbf16>, tensor<64x64xbf16>, i1, index, index, index)
          outs(%empty1 : tensor<64x64xf32>) -> tensor<64x64xf32>
      scf.yield %mmad1 : tensor<64x64xf32>
    } else {
      scf.yield %mmad0 : tensor<64x64xf32>
    } {hivm.remain_in_l0c = [0 : i32], may_not_exec, normalized_in_L0C = [0 : i32]}
    hivm.hir.store ins(%if_res : tensor<64x64xf32>)
        outs(%dst : memref<64x64xf32, strided<[64, 1]>>)
    return
  }
}

// -----

// A type-converting fixpipe (f32 -> f16) whose single user is the scf.yield
// of an scf.for must stay inside the loop. Hoisting it would replace the
// loop yield with the f32 mmadL1 result and leave an f16 iter_arg with an
// f32 yield.
//
// CHECK-LABEL: func.func @keep_type_converting_fixpipe_inside_scf_for
// CHECK: scf.for
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
// CHECK: scf.yield %{{.*}} : tensor<16x16xf16>
// CHECK-NOT: hivm.hir.fixpipe
func.func @keep_type_converting_fixpipe_inside_scf_for(
    %b: tensor<16x16xf16>, %dst: memref<16x16xf16, strided<[16, 1]>>) {
  %true = arith.constant true
  %c16 = arith.constant 16 : index
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %init = tensor.empty() : tensor<16x16xf16>
  %for_res = scf.for %iv = %c0_i32 to %c2_i32 step %c1_i32
      iter_args(%acc = %init) -> (tensor<16x16xf16>) : i32 {
    %mmad_init = tensor.empty() : tensor<16x16xf32>
    %mmad = hivm.hir.mmadL1 {already_set_real_mkn,
        fixpipe_for_result_already_inserted = true, normalized_in_L0C}
        ins(%acc, %b, %true, %c16, %c16, %c16
            : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%mmad_init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %fp_init = tensor.empty() : tensor<16x16xf16>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>,
        pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
        ins(%mmad : tensor<16x16xf32>) outs(%fp_init : tensor<16x16xf16>)
        -> tensor<16x16xf16>
    scf.yield %fp : tensor<16x16xf16>
  }
  hivm.hir.store ins(%for_res : tensor<16x16xf16>)
      outs(%dst : memref<16x16xf16, strided<[16, 1]>>)
  return
}

// -----

// A type-preserving fixpipe (f32 -> f32) yielded from an scf.for is still
// hoisted out of the loop. Requires #hacc.target so the NZ2ND hoist
// candidate can be confirmed Native.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// CHECK-LABEL: func.func @hoist_type_preserving_fixpipe_out_of_scf_for
// CHECK: %[[FOR:.*]] = scf.for
// CHECK-NOT: hivm.hir.fixpipe
// CHECK: scf.yield %{{.*}} : tensor<16x16xf32>
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%[[FOR]] : tensor<16x16xf32>)
// CHECK-NOT: hivm.hir.fixpipe
func.func @hoist_type_preserving_fixpipe_out_of_scf_for(
    %b: tensor<16x16xf32>, %dst: memref<16x16xf32, strided<[16, 1]>>) {
  %true = arith.constant true
  %c16 = arith.constant 16 : index
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %init = tensor.empty() : tensor<16x16xf32>
  %for_res = scf.for %iv = %c0_i32 to %c2_i32 step %c1_i32
      iter_args(%acc = %init) -> (tensor<16x16xf32>) : i32 {
    %mmad_init = tensor.empty() : tensor<16x16xf32>
    %mmad = hivm.hir.mmadL1 {already_set_real_mkn,
        fixpipe_for_result_already_inserted = true, normalized_in_L0C}
        ins(%acc, %b, %true, %c16, %c16, %c16
            : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%mmad_init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %fp_init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad : tensor<16x16xf32>) outs(%fp_init : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %fp : tensor<16x16xf32>
  }
  hivm.hir.store ins(%for_res : tensor<16x16xf32>)
      outs(%dst : memref<16x16xf32, strided<[16, 1]>>)
  return
}
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {

// Cube init mmad is loop-carried and already fixpiped to a UB memref inside
// the loop (Cube→Vector TCB). The in-loop fixpipe must stay live (memref dest)
// so DCE cannot drop it before hivm-insert-fixpipe sees the L0C use.
// Do not insert another fixpipe that would replace the L0C iter_arg with a UB
// value and later crash hivm-infer-mem-scope.

// CHECK-LABEL: func.func @mmad_loop_init_already_fixpiped_keep_l0c
// CHECK: %[[MMAD:.*]] = hivm.hir.mmadL1
// CHECK-NOT: fixpipe_for_result_already_inserted
// CHECK: scf.for
// CHECK-SAME: iter_args(%[[ACC:.*]] = %[[MMAD]])
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: ins(%[[ACC]] : tensor<16x16xf32>)
  func.func @mmad_loop_init_already_fixpiped_keep_l0c(
      %a: tensor<16x16xf16>, %b: tensor<16x16xf16>,
      %ub: memref<16x16xf32>) -> tensor<16x16xf32> {
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    %init = tensor.empty() : tensor<16x16xf32>
    %mmad = hivm.hir.mmadL1 {already_set_real_mkn, normalized_in_L0C}
        ins(%a, %b, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %res = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %mmad) -> (tensor<16x16xf32>) {
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%acc : tensor<16x16xf32>) outs(%ub : memref<16x16xf32>)
      %acc2 = tensor.empty() : tensor<16x16xf32>
      %mmad2 = hivm.hir.mmadL1 {already_set_real_mkn, normalized_in_L0C}
          ins(%a, %b, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
          outs(%acc2 : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %mmad2 : tensor<16x16xf32>
    }
    return %res : tensor<16x16xf32>
  }
}

// -----

// The fixpipe CO12 DMA has no column-stride field: it only programs the
// destination row stride (dst_D) and drains each row contiguously. Folding a
// store whose GM dst has a dynamic last-dim stride (e.g. a Triton
// StrideStore with stride_out != 1) would silently drop the column stride.
// The store must stay unfolded so it lowers to the vector-side strided
// store.
// CHECK-LABEL: func.func @no_fold_store_dynamic_column_stride
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%{{.*}} : tensor<16x32xf32>) outs(%{{.*}} : tensor<16x32xf32>) -> tensor<16x32xf32>
// CHECK: hivm.hir.store ins(%{{.*}} : tensor<16x32xf32>) outs(%{{.*}} : memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @no_fold_store_dynamic_column_stride(
      %mmad_res: tensor<16x32xf32>,
      %fixpipe_dst: tensor<16x32xf32>,
      %store_dst: memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>) {
    %fixpipe = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad_res : tensor<16x32xf32>) outs(%fixpipe_dst : tensor<16x32xf32>)
        -> tensor<16x32xf32>
    hivm.hir.store ins(%fixpipe : tensor<16x32xf32>)
        outs(%store_dst : memref<?x?xf32, strided<[?, ?], offset: ?>, #hivm.address_space<gm>>)
    return
  }
}

// -----

// Statically known non-unit column stride must also stay unfolded.
// CHECK-LABEL: func.func @no_fold_store_static_column_stride
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%{{.*}} : tensor<16x32xf32>) outs(%{{.*}} : tensor<16x32xf32>) -> tensor<16x32xf32>
// CHECK: hivm.hir.store ins(%{{.*}} : tensor<16x32xf32>) outs(%{{.*}} : memref<16x32xf32, strided<[96, 3]>>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @no_fold_store_static_column_stride(
      %mmad_res: tensor<16x32xf32>,
      %fixpipe_dst: tensor<16x32xf32>,
      %store_dst: memref<16x32xf32, strided<[96, 3]>>) {
    %fixpipe = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad_res : tensor<16x32xf32>) outs(%fixpipe_dst : tensor<16x32xf32>)
        -> tensor<16x32xf32>
    hivm.hir.store ins(%fixpipe : tensor<16x32xf32>)
        outs(%store_dst : memref<16x32xf32, strided<[96, 3]>>)
    return
  }
}

// -----

// Positive control: a dynamic row stride with a statically unit column
// stride (the common contiguous output case) still folds.
// CHECK-LABEL: func.func @fold_store_unit_column_stride
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%{{.*}} : tensor<16x32xf32>) outs(%{{.*}} : memref<?x?xf32, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>)
// CHECK-NOT: hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @fold_store_unit_column_stride(
      %mmad_res: tensor<16x32xf32>,
      %fixpipe_dst: tensor<16x32xf32>,
      %store_dst: memref<?x?xf32, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>) {
    %fixpipe = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad_res : tensor<16x32xf32>) outs(%fixpipe_dst : tensor<16x32xf32>)
        -> tensor<16x32xf32>
    hivm.hir.store ins(%fixpipe : tensor<16x32xf32>)
        outs(%store_dst : memref<?x?xf32, strided<[?, 1], offset: ?>, #hivm.address_space<gm>>)
    return
  }
}

// -----

// A memref.cast may erase stride information. A cast-erased unit
// column stride is recovered through the chain, so the fold is still legal.
// CHECK-LABEL: func.func @fold_store_cast_recovers_unit_column_stride
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%{{.*}} : tensor<16x32xf32>) outs(%{{.*}} : memref
// CHECK-NOT: hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @fold_store_cast_recovers_unit_column_stride(
      %mmad_res: tensor<16x32xf32>,
      %fixpipe_dst: tensor<16x32xf32>,
      %gm: memref<16x32xf32, strided<[?, 1], offset: ?>>) {
    %cast = memref.cast %gm : memref<16x32xf32, strided<[?, 1], offset: ?>> to memref<16x32xf32, strided<[?, ?], offset: ?>>
    %fixpipe = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad_res : tensor<16x32xf32>) outs(%fixpipe_dst : tensor<16x32xf32>)
        -> tensor<16x32xf32>
    hivm.hir.store ins(%fixpipe : tensor<16x32xf32>)
        outs(%cast : memref<16x32xf32, strided<[?, ?], offset: ?>>)
    return
  }
}

// -----

// StoreOp folding can remove a stride-refining cast before the fixpipe
// pattern runs. Once that proof is lost, retain the strided store.
// CHECK-LABEL: func.func @no_fold_store_after_stride_refinement_is_erased
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {{.*}} -> tensor<16x32xf32>
// CHECK: hivm.hir.store ins(%[[FIX]] : tensor<16x32xf32>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @no_fold_store_after_stride_refinement_is_erased(
      %src: tensor<16x32xf32>, %init: tensor<16x32xf32>,
      %gm: memref<16x32xf32, strided<[?, ?], offset: ?>>) {
    %cast = memref.cast %gm : memref<16x32xf32, strided<[?, ?], offset: ?>> to memref<16x32xf32, strided<[?, 1], offset: ?>>
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x32xf32>) outs(%init : tensor<16x32xf32>) -> tensor<16x32xf32>
    hivm.hir.store ins(%fix : tensor<16x32xf32>) outs(%cast : memref<16x32xf32, strided<[?, 1], offset: ?>>)
    return
  }
}

// -----

// Check the column stride of each matrix, not the row or batch stride.
// CHECK-LABEL: func.func @no_fold_batched_column_stride
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {{.*}} -> tensor<2x16x32xf32>
// CHECK: hivm.hir.store ins(%[[FIX]] : tensor<2x16x32xf32>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @no_fold_batched_column_stride(
      %src: tensor<2x16x32xf32>, %init: tensor<2x16x32xf32>,
      %gm: memref<2x16x32xf32, strided<[1536, 96, 3]>>) {
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<2x16x32xf32>) outs(%init : tensor<2x16x32xf32>) -> tensor<2x16x32xf32>
    hivm.hir.store ins(%fix : tensor<2x16x32xf32>) outs(%gm : memref<2x16x32xf32, strided<[1536, 96, 3]>>)
    return
  }
}

// -----

// CHECK-LABEL: func.func @fold_batched_unit_column_stride
// CHECK: hivm.hir.fixpipe {{.*}}outs(%{{.*}} : memref<2x16x32xf32, strided<[?, ?, 1], offset: ?>>)
// CHECK-NOT: hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @fold_batched_unit_column_stride(
      %src: tensor<2x16x32xf32>, %init: tensor<2x16x32xf32>,
      %gm: memref<2x16x32xf32, strided<[?, ?, 1], offset: ?>>) {
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<2x16x32xf32>) outs(%init : tensor<2x16x32xf32>) -> tensor<2x16x32xf32>
    hivm.hir.store ins(%fix : tensor<2x16x32xf32>) outs(%gm : memref<2x16x32xf32, strided<[?, ?, 1], offset: ?>>)
    return
  }
}

// -----

// Transposed fixpipe output also has no independent column-stride field.
// CHECK-LABEL: func.func @no_fold_transposed_column_stride
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>}
// CHECK: hivm.hir.store ins(%[[FIX]] : tensor<16x16xf32>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @no_fold_transposed_column_stride(
      %src: tensor<16x16xf32>, %init: tensor<16x16xf32>,
      %gm: memref<16x16xf32, strided<[48, 3]>>) {
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%fix : tensor<16x16xf32>) outs(%gm : memref<16x16xf32, strided<[48, 3]>>)
    return
  }
}

// -----

// NZ2ND positive control: a non-unit row stride with a unit column stride is
// the supported row-padded layout.
// CHECK-LABEL: func.func @fold_nz2nd_strided_row_stride_unit_column
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%{{.*}} : tensor<16x32xf32>) outs(%{{.*}} : memref<16x32xf32, strided<[96, 1]>>)
// CHECK-NOT: hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @fold_nz2nd_strided_row_stride_unit_column(
      %src: tensor<16x32xf32>, %init: tensor<16x32xf32>,
      %gm: memref<16x32xf32, strided<[96, 1]>>) {
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x32xf32>) outs(%init : tensor<16x32xf32>) -> tensor<16x32xf32>
    hivm.hir.store ins(%fix : tensor<16x32xf32>) outs(%gm : memref<16x32xf32, strided<[96, 1]>>)
    return
  }
}

// -----

// NZ2DN only programs the row stride; the innermost dimension must be
// contiguous. This discriminates the dimension checked by the predicate from
// the row stride used by the fixpipe template.
// CHECK-LABEL: func.func @fold_nz2dn_strided_row_stride_unit_column
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>} ins(%{{.*}} : tensor<16x16xf32>) outs(%{{.*}} : memref<16x16xf32, strided<[3, 1]>>)
// CHECK-NOT: hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @fold_nz2dn_strided_row_stride_unit_column(
      %src: tensor<16x16xf32>, %init: tensor<16x16xf32>,
      %gm: memref<16x16xf32, strided<[3, 1]>>) {
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%fix : tensor<16x16xf32>) outs(%gm : memref<16x16xf32, strided<[3, 1]>>)
    return
  }
}

// -----

// CHECK-LABEL: func.func @no_fold_nz2dn_nonunit_column
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>}
// CHECK: hivm.hir.store ins(%[[FIX]] : tensor<16x16xf32>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @no_fold_nz2dn_nonunit_column(
      %src: tensor<16x16xf32>, %init: tensor<16x16xf32>,
      %gm: memref<16x16xf32, strided<[1, 3]>>) {
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%fix : tensor<16x16xf32>) outs(%gm : memref<16x16xf32, strided<[1, 3]>>)
    return
  }
}

// -----

// CHECK-LABEL: func.func @no_fold_nz2dn_dynamic_column
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>}
// CHECK: hivm.hir.store ins(%[[FIX]] : tensor<16x16xf32>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @no_fold_nz2dn_dynamic_column(
      %src: tensor<16x16xf32>, %init: tensor<16x16xf32>,
      %gm: memref<16x16xf32, strided<[?, ?], offset: ?>>) {
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%fix : tensor<16x16xf32>) outs(%gm : memref<16x16xf32, strided<[?, ?], offset: ?>>)
    return
  }
}

// -----

// NZ2NZ preserves the fractal layout, whose innermost dimension is also
// consumed contiguously. A non-unit column stride must stay unfolded.
// CHECK-LABEL: func.func @no_fold_nz2nz_nonunit_column
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe
// CHECK: hivm.hir.store ins(%[[FIX]] : tensor<1x1x16x16xf32>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @no_fold_nz2nz_nonunit_column(
      %src: tensor<1x1x16x16xf32>, %init: tensor<1x1x16x16xf32>,
      %gm: memref<1x1x16x16xf32, strided<[512, 32, 16, 2]>>) {
    %fix = hivm.hir.fixpipe ins(%src : tensor<1x1x16x16xf32>)
        outs(%init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
    hivm.hir.store ins(%fix : tensor<1x1x16x16xf32>)
        outs(%gm : memref<1x1x16x16xf32, strided<[512, 32, 16, 2]>>)
    return
  }
}

// -----

// An unproven dynamic column stride must also stay unfolded.
// CHECK-LABEL: func.func @no_fold_nz2nz_dynamic_column
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe
// CHECK: hivm.hir.store ins(%[[FIX]] : tensor<1x1x16x16xf32>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @no_fold_nz2nz_dynamic_column(
      %src: tensor<1x1x16x16xf32>, %init: tensor<1x1x16x16xf32>,
      %gm: memref<1x1x16x16xf32, strided<[?, ?, ?, ?], offset: ?>>) {
    %fix = hivm.hir.fixpipe ins(%src : tensor<1x1x16x16xf32>)
        outs(%init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
    hivm.hir.store ins(%fix : tensor<1x1x16x16xf32>)
        outs(%gm : memref<1x1x16x16xf32, strided<[?, ?, ?, ?], offset: ?>>)
    return
  }
}

// -----

// A compact NZ2NZ destination with a unit column stride still folds.
// CHECK-LABEL: func.func @fold_nz2nz_unit_column
// CHECK: hivm.hir.fixpipe {{.*}}outs(%{{.*}} : memref<1x1x16x16xf32, strided<[256, 256, 16, 1]>>)
// CHECK-NOT: hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @fold_nz2nz_unit_column(
      %src: tensor<1x1x16x16xf32>, %init: tensor<1x1x16x16xf32>,
      %gm: memref<1x1x16x16xf32, strided<[256, 256, 16, 1]>>) {
    %fix = hivm.hir.fixpipe ins(%src : tensor<1x1x16x16xf32>)
        outs(%init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
    hivm.hir.store ins(%fix : tensor<1x1x16x16xf32>)
        outs(%gm : memref<1x1x16x16xf32, strided<[256, 256, 16, 1]>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// A memref destination makes the transpose result-less. The fixpipe absorbs
// it and writes the buffer directly.
// CHECK-LABEL: func.func @transpose_buffer_dst
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>} ins({{.*}} : tensor<16x16xf32>) outs({{.*}} : memref<16x16xf32>)
// CHECK-NOT: hivm.hir.vtranspose
func.func @transpose_buffer_dst(%src: tensor<16x16xf32>,
                                %dst: memref<16x16xf32>) {
  %init = tensor.empty() : tensor<16x16xf32>
  %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>)
      -> tensor<16x16xf32>
  hivm.hir.vtranspose ins(%fp : tensor<16x16xf32>)
      outs(%dst : memref<16x16xf32>) permutation = [1, 0]
  return
}
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// The fixpipe is rebuilt by the transpose inlining; the clone keeps every
// field, quant_scale included.
// CHECK-LABEL: func.func @transpose_keeps_quant_scale
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>, pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F32_PRE>} ins({{.*}} : tensor<16x16xf32>) outs({{.*}} : memref<16x16xf32>) quant_scale = {{.*}} : f32
// CHECK-NOT: hivm.hir.vtranspose
func.func @transpose_keeps_quant_scale(%src: tensor<16x16xf32>,
                                       %dst: memref<16x16xf32>, %scale: f32) {
  %init = tensor.empty() : tensor<16x16xf32>
  %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F32_PRE>}
      ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>)
      quant_scale = %scale : f32
      -> tensor<16x16xf32>
  hivm.hir.vtranspose ins(%fp : tensor<16x16xf32>)
      outs(%dst : memref<16x16xf32>) permutation = [1, 0]
  return
}
}

// -----

// Slice before pre-quantization while retaining its destination type and scale.
// CHECK-LABEL: func.func @slice_qf322f16_pre
// CHECK-SAME: %[[SRC:.*]]: tensor<32x32xf32>, %[[SCALE:.*]]: f32
// CHECK: %[[SLICE:.*]] = tensor.extract_slice %[[SRC]][16, 0] [16, 32] [1, 1]
// CHECK-SAME: tensor<32x32xf32> to tensor<16x32xf32>
// CHECK: %[[INIT:.*]] = tensor.empty() : tensor<16x32xf16>
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>}
// CHECK-SAME: ins(%[[SLICE]] : tensor<16x32xf32>) outs(%[[INIT]] : tensor<16x32xf16>)
// CHECK-SAME: quant_scale = %[[SCALE]] : f32 -> tensor<16x32xf16>
// CHECK: return %[[FIX]] : tensor<16x32xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @slice_qf322f16_pre(%src: tensor<32x32xf32>, %scale: f32)
      -> tensor<16x32xf16> {
    %dst = tensor.empty() : tensor<32x32xf16>
    %fp = hivm.hir.fixpipe {
        dma_mode = #hivm.dma_mode<nz2nd>,
        pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>}
        ins(%src : tensor<32x32xf32>) outs(%dst : tensor<32x32xf16>)
        quant_scale = %scale : f32 -> tensor<32x32xf16>
    %slice = tensor.extract_slice %fp[16, 0] [16, 32] [1, 1]
        : tensor<32x32xf16> to tensor<16x32xf16>
    return %slice : tensor<16x32xf16>
  }
}

// -----

// A separate multiply must not infer DEQF16 or add a scale to NO_QUANT.
// CHECK-LABEL: func.func @inline_deqf16(
// CHECK: hivm.hir.fixpipe
// CHECK-NOT: DEQF16
// CHECK: hivm.hir.vmul
// PRE-OPTION-LABEL: func.func @inline_deqf16(
// PRE-OPTION: hivm.hir.fixpipe
// PRE-OPTION-NOT: DEQF16
// PRE-OPTION-NOT: quant_scale
// PRE-OPTION: hivm.hir.vmul
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_deqf16(%src: tensor<1x1x16x16xi32>, %scale: f16, %out: memref<16x16xf16, #hivm.address_space<gm>>) {
    %init = tensor.empty() : tensor<16x16xf16>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<1x1x16x16xi32>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %mul = hivm.hir.vmul ins(%fp, %scale : tensor<16x16xf16>, f16)
        outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    hivm.hir.store ins(%mul : tensor<16x16xf16>) outs(%out : memref<16x16xf16, #hivm.address_space<gm>>)
    return
  }

  // PRE-OPTION-LABEL: func.func @keep_deqf16_relu_separate(
  // PRE-OPTION: hivm.hir.fixpipe
  // PRE-OPTION-NOT: DEQF16
  // PRE-OPTION-SAME: pre_relu = #hivm.fixpipe_pre_relu_mode<NORMAL_RELU>
  // PRE-OPTION: hivm.hir.vmul
  func.func @keep_deqf16_relu_separate(%src: tensor<1x1x16x16xi32>, %scale: f16, %out: memref<16x16xf16>) {
    %init = tensor.empty() : tensor<16x16xf16>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_relu = #hivm.fixpipe_pre_relu_mode<NORMAL_RELU>}
        ins(%src : tensor<1x1x16x16xi32>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %mul = hivm.hir.vmul ins(%fp, %scale : tensor<16x16xf16>, f16)
        outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    hivm.hir.store ins(%mul : tensor<16x16xf16>) outs(%out : memref<16x16xf16>)
    return
  }

  // PRE-OPTION-LABEL: func.func @keep_2d_scale_separate(
  // PRE-OPTION: hivm.hir.fixpipe
  // PRE-OPTION-NOT: DEQF16
  // PRE-OPTION: hivm.hir.vmul
  func.func @keep_2d_scale_separate(%src: tensor<16x16xi32>, %scale: f16, %out: memref<16x16xf16>) {
    %init = tensor.empty() : tensor<16x16xf16>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xi32>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %mul = hivm.hir.vmul ins(%fp, %scale : tensor<16x16xf16>, f16)
        outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    hivm.hir.store ins(%mul : tensor<16x16xf16>) outs(%out : memref<16x16xf16>)
    return
  }
}

// -----

// A TF32 hint authorizes the existing scale fusion before FP16 conversion.
// CHECK-LABEL: func.func @inline_marked_scale_f16(
// CHECK-SAME: %[[MARK_SRC:[^:]+]]: tensor<16x16xf32>, %[[MARK_SCALE:[^:]+]]: f32) -> tensor<16x16xf16>
// CHECK-NOT: hivm.hir.vmul
// CHECK-NOT: hivm.hir.vcast
// CHECK: %[[MARK_FP:.*]] = hivm.hir.fixpipe
// CHECK-SAME: pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>
// CHECK-SAME: ins(%[[MARK_SRC]] : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf16>)
// CHECK-SAME: quant_scale = %[[MARK_SCALE]] : f32
// CHECK-NEXT: return %[[MARK_FP]] : tensor<16x16xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_marked_scale_f16(%src: tensor<16x16xf32>, %scale: f32) -> tensor<16x16xf16> {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %mul_init = tensor.empty() : tensor<16x16xf32>
    %mul = hivm.hir.vmul ins(%fp, %scale : tensor<16x16xf32>, f32)
        outs(%mul_init : tensor<16x16xf32>) -> tensor<16x16xf32>
    annotation.mark %mul {enable_fast_tf32_mul} : tensor<16x16xf32>
    %cast_init = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast {enable_overflow = true, enable_saturate = false}
        ins(%mul : tensor<16x16xf32>) outs(%cast_init : tensor<16x16xf16>)
        round_mode = <rint> -> tensor<16x16xf16>
    return %cast : tensor<16x16xf16>
  }
}

// -----

// Without a hint, only the existing explicit option permits scale fusion.
// CHECK-LABEL: func.func @inline_option_scale_f16(
// CHECK-SAME: %[[OPT_SRC:[^:]+]]: tensor<16x16xf32>, %[[OPT_SCALE:[^:]+]]: f32, %[[OPT_OUT:[^:]+]]: memref<16x16xf16>
// CHECK: %[[OPT_FP:.*]] = hivm.hir.fixpipe
// CHECK-SAME: ins(%[[OPT_SRC]] : tensor<16x16xf32>)
// CHECK-NOT: quant_scale
// CHECK: %[[OPT_MUL:.*]] = hivm.hir.vmul ins(%[[OPT_FP]], %[[OPT_SCALE]] : tensor<16x16xf32>, f32)
// CHECK: %[[OPT_CAST:.*]] = hivm.hir.vcast
// CHECK-SAME: ins(%[[OPT_MUL]] : tensor<16x16xf32>)
// CHECK: hivm.hir.store ins(%[[OPT_CAST]] : tensor<16x16xf16>) outs(%[[OPT_OUT]] : memref<16x16xf16>)
// CHECK-NEXT: return
// PRE-OPTION-LABEL: func.func @inline_option_scale_f16(
// PRE-OPTION-SAME: %[[SRC:[^:]+]]: tensor<16x16xf32>, %[[SCALE:[^:]+]]: f32, %[[OUT:[^:]+]]: memref<16x16xf16>
// PRE-OPTION-NOT: hivm.hir.vmul
// PRE-OPTION-NOT: hivm.hir.vcast
// PRE-OPTION: hivm.hir.fixpipe
// PRE-OPTION-SAME: pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>
// PRE-OPTION-SAME: ins(%[[SRC]] : tensor<16x16xf32>) outs(%[[OUT]] : memref<16x16xf16>)
// PRE-OPTION-SAME: quant_scale = %[[SCALE]] : f32
// PRE-OPTION-NEXT: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_option_scale_f16(%src: tensor<16x16xf32>, %scale: f32, %out: memref<16x16xf16>) {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %mul_init = tensor.empty() : tensor<16x16xf32>
    %mul = hivm.hir.vmul ins(%fp, %scale : tensor<16x16xf32>, f32)
        outs(%mul_init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %cast_init = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast {enable_overflow = true, enable_saturate = false}
        ins(%mul : tensor<16x16xf32>) outs(%cast_init : tensor<16x16xf16>)
        round_mode = <rint> -> tensor<16x16xf16>
    hivm.hir.store ins(%cast : tensor<16x16xf16>) outs(%out : memref<16x16xf16>)
    return
  }
}

// -----

// Composing an existing scaled fixpipe must retain both its mode and scale.
// CHECK-LABEL: func.func @inline_existing_pre32_to_f16(
// CHECK-SAME: %[[PRE_SRC:[^:]+]]: tensor<16x16xf32>, %[[PRE_SCALE:[^:]+]]: f32, %[[PRE_OUT:[^:]+]]: memref<16x16xf16>
// CHECK-NOT: hivm.hir.vcast
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>
// CHECK-SAME: ins(%[[PRE_SRC]] : tensor<16x16xf32>) outs(%[[PRE_OUT]] : memref<16x16xf16>)
// CHECK-SAME: quant_scale = %[[PRE_SCALE]] : f32
// CHECK-NEXT: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_existing_pre32_to_f16(%src: tensor<16x16xf32>, %scale: f32, %out: memref<16x16xf16>) {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F32_PRE>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>)
        quant_scale = %scale : f32 -> tensor<16x16xf32>
    %cast_init = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast {enable_overflow = true, enable_saturate = false}
        ins(%fp : tensor<16x16xf32>) outs(%cast_init : tensor<16x16xf16>)
        round_mode = <rint> -> tensor<16x16xf16>
    hivm.hir.store ins(%cast : tensor<16x16xf16>) outs(%out : memref<16x16xf16>)
    return
  }
}

// -----

// PRE16 cannot replace an explicit round toward positive infinity.
// CHECK-LABEL: func.func @keep_pre32_f16_ceil(
// CHECK-SAME: %[[CEIL_SRC:[^:]+]]: tensor<16x16xf32>, %[[CEIL_SCALE:[^:]+]]: f32, %[[CEIL_OUT:[^:]+]]: memref<16x16xf16>
// CHECK: %[[CEIL_FP:.*]] = hivm.hir.fixpipe
// CHECK-SAME: pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F32_PRE>
// CHECK-SAME: ins(%[[CEIL_SRC]] : tensor<16x16xf32>)
// CHECK-SAME: quant_scale = %[[CEIL_SCALE]] : f32 -> tensor<16x16xf32>
// CHECK: %[[CEIL_CAST:.*]] = hivm.hir.vcast
// CHECK-SAME: ins(%[[CEIL_FP]] : tensor<16x16xf32>)
// CHECK-SAME: round_mode = <ceil>
// CHECK: hivm.hir.store ins(%[[CEIL_CAST]] : tensor<16x16xf16>) outs(%[[CEIL_OUT]] : memref<16x16xf16>)
// CHECK-NEXT: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @keep_pre32_f16_ceil(%src: tensor<16x16xf32>, %scale: f32, %out: memref<16x16xf16>) {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F32_PRE>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>)
        quant_scale = %scale : f32 -> tensor<16x16xf32>
    %cast_init = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast {enable_overflow = true, enable_saturate = false}
        ins(%fp : tensor<16x16xf32>) outs(%cast_init : tensor<16x16xf16>)
        round_mode = <ceil> -> tensor<16x16xf16>
    hivm.hir.store ins(%cast : tensor<16x16xf16>) outs(%out : memref<16x16xf16>)
    return
  }
}

// -----

// PRE16 cannot drop the cast's saturation request.
// CHECK-LABEL: func.func @keep_pre32_f16_saturate(
// CHECK-SAME: %[[SAT_SRC:[^:]+]]: tensor<16x16xf32>, %[[SAT_SCALE:[^:]+]]: f32, %[[SAT_OUT:[^:]+]]: memref<16x16xf16>
// CHECK: %[[SAT_FP:.*]] = hivm.hir.fixpipe
// CHECK-SAME: pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F32_PRE>
// CHECK-SAME: ins(%[[SAT_SRC]] : tensor<16x16xf32>)
// CHECK-SAME: quant_scale = %[[SAT_SCALE]] : f32 -> tensor<16x16xf32>
// CHECK: %[[SAT_CAST:.*]] = hivm.hir.vcast
// CHECK-SAME: enable_saturate = true
// CHECK-SAME: ins(%[[SAT_FP]] : tensor<16x16xf32>)
// CHECK: hivm.hir.store ins(%[[SAT_CAST]] : tensor<16x16xf16>) outs(%[[SAT_OUT]] : memref<16x16xf16>)
// CHECK-NEXT: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @keep_pre32_f16_saturate(%src: tensor<16x16xf32>, %scale: f32, %out: memref<16x16xf16>) {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F32_PRE>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>)
        quant_scale = %scale : f32 -> tensor<16x16xf32>
    %cast_init = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast {enable_overflow = true, enable_saturate = true}
        ins(%fp : tensor<16x16xf32>) outs(%cast_init : tensor<16x16xf16>)
        round_mode = <rint> -> tensor<16x16xf16>
    hivm.hir.store ins(%cast : tensor<16x16xf16>) outs(%out : memref<16x16xf16>)
    return
  }
}

// -----

// PRE scaling retains the existing ReLU coefficients, including negative scale.
// CHECK-LABEL: func.func @inline_relu_scale_f16(
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>
// CHECK-SAME: pre_relu = #hivm.fixpipe_pre_relu_mode<NORMAL_RELU>
// CHECK-SAME: quant_scale = %{{.*}} : f32
// CHECK-NOT: hivm.hir.vmul
// CHECK-NOT: hivm.hir.vcast
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_relu_scale_f16(%src: tensor<16x16xf32>, %out: memref<16x16xf16>) {
    %negative = arith.constant -1.0 : f32
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_relu = #hivm.fixpipe_pre_relu_mode<NORMAL_RELU>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %mul_init = tensor.empty() : tensor<16x16xf32>
    %mul = hivm.hir.vmul ins(%fp, %negative : tensor<16x16xf32>, f32)
        outs(%mul_init : tensor<16x16xf32>) -> tensor<16x16xf32>
    annotation.mark %mul {enable_fast_tf32_mul} : tensor<16x16xf32>
    %cast_init = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast {enable_saturate = false}
        ins(%mul : tensor<16x16xf32>) outs(%cast_init : tensor<16x16xf16>) -> tensor<16x16xf16>
    hivm.hir.store ins(%cast : tensor<16x16xf16>) outs(%out : memref<16x16xf16>)
    return
  }
}

// -----

// A mark on the fixpipe result survives the store fusion. The fused fixpipe
// writes the store destination and has no tensor result, so the mark follows
// that destination rather than the fixpipe source.
// CHECK-LABEL: func.func @store_fusion_retargets_mark
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
// CHECK-SAME: ins(%{{.*}} : tensor<16x16xf32>) outs(%[[DST:.*]] : memref<16x16xf32>)
// CHECK: annotation.mark %[[DST]] : memref<16x16xf32>
// CHECK-NOT: hivm.hir.store
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @store_fusion_retargets_mark(%src: tensor<16x16xf32>,
                                         %dst: memref<16x16xf32>) {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    annotation.mark %fp : tensor<16x16xf32>
    hivm.hir.store ins(%fp : tensor<16x16xf32>) outs(%dst : memref<16x16xf32>)
    return
  }
}

// -----

// tensor.dim does not consume the fixpipe result. Store fusion writes the
// destination memref, and the static size folds to a constant.
// CHECK-LABEL: func.func @store_fusion_retargets_dim
// CHECK: %[[C16:.*]] = arith.constant 16 : index
// CHECK: hivm.hir.fixpipe {{.*}} outs(%arg1 : memref<16x16xf32>)
// CHECK-NOT: tensor.dim
// CHECK-NOT: hivm.hir.store
// CHECK: return %[[C16]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @store_fusion_retargets_dim(%src: tensor<16x16xf32>,
                                        %dst: memref<16x16xf32>) -> index {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    %c0 = arith.constant 0 : index
    %dim = tensor.dim %fp, %c0 : tensor<16x16xf32>
    hivm.hir.store ins(%fp : tensor<16x16xf32>) outs(%dst : memref<16x16xf32>)
    return %dim : index
  }
}

// -----

// The mark sits on the fixpipe, before the vcast. Fusion rebuilds the fixpipe
// after the cast, so the mark has to move with it. Leaving it in place would
// use the new result before it is defined.
// CHECK-LABEL: func.func @quant_fusion_moves_mark
// CHECK-NOT: annotation.mark
// CHECK: %[[FP:.*]] = hivm.hir.fixpipe {{.*pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}}
// CHECK: annotation.mark %[[FP]]
// CHECK-NOT: hivm.hir.vcast
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @quant_fusion_moves_mark(%src: tensor<16x16xf32>,
                                     %init: tensor<16x16xf32>) -> tensor<16x16xf16> {
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    annotation.mark %fp : tensor<16x16xf32>
    %cast_init = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = false,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%fp : tensor<16x16xf32>) outs(%cast_init : tensor<16x16xf16>)
        -> tensor<16x16xf16>
    return %cast : tensor<16x16xf16>
  }
}

// -----

// The mark is on the fixpipe, before the transpose. It follows the NZ2DN
// fixpipe instead of keeping a use of the erased result.
// CHECK-LABEL: func.func @transpose_fusion_moves_mark
// CHECK-NOT: annotation.mark
// CHECK: %[[FP:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>}
// CHECK: annotation.mark %[[FP]]
// CHECK-NOT: hivm.hir.vtranspose
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @transpose_fusion_moves_mark(%src: tensor<16x16xf32>,
                                         %init: tensor<16x16xf32>,
                                         %dst: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    annotation.mark %fp : tensor<16x16xf32>
    %transposed = hivm.hir.vtranspose ins(%fp : tensor<16x16xf32>)
        outs(%dst : tensor<16x16xf32>) permutation = [1, 0]
        -> tensor<16x16xf32>
    return %transposed : tensor<16x16xf32>
  }
}

// -----

// Hoisting the branch fixpipes must keep a `bind_buffer` mark on the merged
// scf.if result: after the hoist that result carries the fixpipe source (the
// L0C value), while the hoisted fixpipe result is a fresh UB tensor. Moving
// the mark onto the fixpipe result (and, through the store fusion, onto the
// store destination) makes BindBuffer fail with "Failed to bind all allocs".
// CHECK-LABEL: func.func @hoist_keeps_bind_buffer_mark_on_if_result
// CHECK: %[[IF:.*]] = scf.if
// CHECK: hivm.hir.fixpipe {{.*}}ins(%[[IF]]
// CHECK: annotation.mark %[[IF]] keys = ["bind_buffer"]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @hoist_keeps_bind_buffer_mark_on_if_result(
      %cond: i1,
      %l0c0: tensor<16x16xf32>,
      %l0c1: tensor<16x16xf32>,
      %gm: memref<16x16xf32, strided<[16, 1]>>) {
    %alloc = memref.alloc() : memref<16x16xf32, #hivm.address_space<cc>>
    %empty0 = tensor.empty() : tensor<16x16xf32>
    %empty1 = tensor.empty() : tensor<16x16xf32>
    %res = scf.if %cond -> (tensor<16x16xf32>) {
      %fix0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%l0c0 : tensor<16x16xf32>) outs(%empty0 : tensor<16x16xf32>)
          -> tensor<16x16xf32>
      scf.yield %fix0 : tensor<16x16xf32>
    } else {
      %fix1 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%l0c1 : tensor<16x16xf32>) outs(%empty1 : tensor<16x16xf32>)
          -> tensor<16x16xf32>
      scf.yield %fix1 : tensor<16x16xf32>
    }
    hivm.hir.store ins(%res : tensor<16x16xf32>)
        outs(%gm : memref<16x16xf32, strided<[16, 1]>>) atomic = <add>
    annotation.mark %res keys = ["bind_buffer"]
        values = [%alloc : memref<16x16xf32, #hivm.address_space<cc>>]
        : tensor<16x16xf32>
    return
  }
}

// -----

// CHECK-LABEL: func.func @move_outside_fixpipe_into_fallback_else
// CHECK: %[[FOR:.*]] = scf.for
// CHECK-NOT: hivm.hir.fixpipe
// CHECK: scf.if %{{.*}} {
// CHECK:   %[[BRC:.*]] = hivm.hir.vbrc
// CHECK:   tensor.extract_slice %[[BRC]]
// CHECK:   hivm.hir.store
// CHECK: } else {
// CHECK:   %[[SLICE:.*]] = tensor.extract_slice %[[FOR]]
// CHECK:   hivm.hir.fixpipe {{.*}} ins(%[[SLICE]] : tensor<?x?xf32>)
// CHECK-SAME: outs(%{{.*}} : memref<?x?xf32
// CHECK-NOT: hivm.hir.store
// CHECK: } {fallback_not_exec
module attributes {hacc.target = #hacc.target<"Ascend950DT_9582">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @move_outside_fixpipe_into_fallback_else(
      %a: tensor<16x16xf16>, %b: tensor<16x16xf16>,
      %gm: memref<16x16xf32, strided<[16, 1]>>,
      %rows: index, %cols: index)
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    %cst = arith.constant 0.000000e+00 : f32
    %init = tensor.empty() : tensor<16x16xf32>
    %alloca = memref.alloca() : memref<i32>
    memref.store %c0_i32, %alloca[] : memref<i32>
    %for_res = scf.for %iv = %c0_i32 to %c4_i32 step %c1_i32
        iter_args(%acc = %init) -> (tensor<16x16xf32>) : i32 {
      %mmad = hivm.hir.mmadL1 {already_set_real_mkn, hivm.remain_in_l0c, normalized_in_L0C}
          ins(%a, %b, %true, %c16, %c16, %c16
              : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
          outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %mmad : tensor<16x16xf32>
    } {may_not_exec, normalized_in_L0C = [0 : i32]}
    %ub = tensor.empty() {hivm.address_space = #hivm.address_space<ub>} : tensor<16x16xf32>
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%for_res : tensor<16x16xf32>) outs(%ub : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    %counter = memref.load %alloca[] : memref<i32>
    %not_exec = arith.cmpi eq, %counter, %c0_i32 : i32
    %merged = scf.if %not_exec -> (tensor<16x16xf32>) {
      %brc_init = tensor.empty() : tensor<16x16xf32>
      %brc = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
          ins(%cst : f32) outs(%brc_init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %brc : tensor<16x16xf32>
    } else {
      scf.yield %fix : tensor<16x16xf32>
    } {fallback_not_exec}
    %slice = tensor.extract_slice %merged[0, 0] [%rows, %cols] [1, 1]
        : tensor<16x16xf32> to tensor<?x?xf32>
    %gm_subview = memref.subview %gm[0, 0] [%rows, %cols] [1, 1]
        : memref<16x16xf32, strided<[16, 1]>> to memref<?x?xf32, strided<[16, 1]>>
    hivm.hir.store ins(%slice : tensor<?x?xf32>)
        outs(%gm_subview : memref<?x?xf32, strided<[16, 1]>>)
    return
  }
}

// -----

// CHECK-LABEL: func.func @move_fixpipe_into_then
// CHECK: %[[MMAD:.*]] = hivm.hir.mmadL1
// CHECK: scf.if
// CHECK-NEXT: %[[FIX:.*]] = hivm.hir.fixpipe {{.*}}ins(%[[MMAD]] :
// CHECK-NEXT: scf.yield %[[FIX]]
module attributes {hacc.target = #hacc.target<"Ascend950DT_9582">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @move_fixpipe_into_then(
      %cond: i1, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %dst: tensor<16x16xf32>)
      -> tensor<16x16xf32> attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    %init = tensor.empty() : tensor<16x16xf32>
    %mmad = hivm.hir.mmadL1 {already_set_real_mkn, hivm.remain_in_l0c, normalized_in_L0C}
        ins(%a, %b, %true, %c16, %c16, %c16
            : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) -> tensor<16x16xf32>
    %merged = scf.if %cond -> (tensor<16x16xf32>) {
      scf.yield %fix : tensor<16x16xf32>
    } else {
      scf.yield %dst : tensor<16x16xf32>
    }
    return %merged : tensor<16x16xf32>
  }
}

// -----

// CHECK-LABEL: func.func @keep_fixpipe_used_after_if
// CHECK: %[[MMAD:.*]] = hivm.hir.mmadL1
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {{.*}}ins(%[[MMAD]] :
// CHECK: %[[IF:.*]] = scf.if
// CHECK-NEXT: scf.yield %[[FIX]]
// CHECK: return %[[IF]], %[[FIX]]
module attributes {hacc.target = #hacc.target<"Ascend950DT_9582">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @keep_fixpipe_used_after_if(
      %cond: i1, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %dst: tensor<16x16xf32>)
      -> (tensor<16x16xf32>, tensor<16x16xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    %init = tensor.empty() : tensor<16x16xf32>
    %mmad = hivm.hir.mmadL1 {already_set_real_mkn, hivm.remain_in_l0c, normalized_in_L0C}
        ins(%a, %b, %true, %c16, %c16, %c16
            : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) -> tensor<16x16xf32>
    %merged = scf.if %cond -> (tensor<16x16xf32>) {
      scf.yield %fix : tensor<16x16xf32>
    } else {
      scf.yield %dst : tensor<16x16xf32>
    }
    return %merged, %fix : tensor<16x16xf32>, tensor<16x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950DT_9582">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func private @consume(tensor<16x16xf32>)

  // CHECK-LABEL: func.func @keep_fixpipe_before_while
  // CHECK: %[[MMAD:.*]] = hivm.hir.mmadL1
  // CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {{.*}}ins(%[[MMAD]] :
  // CHECK: %[[LOOP:.*]] = scf.while
  // CHECK:   call @consume
  // CHECK-NEXT: scf.yield %[[FIX]]
  // CHECK: return %[[LOOP]]
  func.func @keep_fixpipe_before_while(
      %cond: i1, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %dst: tensor<16x16xf32>)
      -> tensor<16x16xf32> attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    %init = tensor.empty() : tensor<16x16xf32>
    %mmad = hivm.hir.mmadL1 {already_set_real_mkn, hivm.remain_in_l0c, normalized_in_L0C}
        ins(%a, %b, %true, %c16, %c16, %c16
            : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) -> tensor<16x16xf32>
    %result = scf.while (%arg = %dst) : (tensor<16x16xf32>) -> tensor<16x16xf32> {
      scf.condition(%cond) %arg : tensor<16x16xf32>
    } do {
    ^bb0(%acc: tensor<16x16xf32>):
      func.call @consume(%acc) : (tensor<16x16xf32>) -> ()
      scf.yield %fix : tensor<16x16xf32>
    }
    return %result : tensor<16x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950DT_9582">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func private @consume(tensor<16x16xf32>)

  // CHECK-LABEL: func.func @keep_fixpipe_before_non_yield_use
  // CHECK: %[[MMAD:.*]] = hivm.hir.mmadL1
  // CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {{.*}}ins(%[[MMAD]] :
  // CHECK: scf.if
  // CHECK-NEXT: call @consume(%[[FIX]])
  func.func @keep_fixpipe_before_non_yield_use(
      %cond: i1, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %dst: tensor<16x16xf32>)
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    %init = tensor.empty() : tensor<16x16xf32>
    %mmad = hivm.hir.mmadL1 {already_set_real_mkn, hivm.remain_in_l0c, normalized_in_L0C}
        ins(%a, %b, %true, %c16, %c16, %c16
            : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) -> tensor<16x16xf32>
    scf.if %cond {
      func.call @consume(%fix) : (tensor<16x16xf32>) -> ()
    }
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950DT_9582">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func private @consume(tensor<16x16xf32>)

  // CHECK-LABEL: func.func @keep_fixpipe_in_same_region
  // CHECK: %[[MMAD:.*]] = hivm.hir.mmadL1
  // CHECK: scf.if
  // CHECK-NEXT: %[[FIX:.*]] = hivm.hir.fixpipe {{.*}}ins(%[[MMAD]] :
  // CHECK-NEXT: call @consume
  // CHECK-NEXT: scf.yield %[[FIX]]
  func.func @keep_fixpipe_in_same_region(
      %cond: i1, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>, %dst: tensor<16x16xf32>)
      -> tensor<16x16xf32> attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    %init = tensor.empty() : tensor<16x16xf32>
    %mmad = hivm.hir.mmadL1 {already_set_real_mkn, hivm.remain_in_l0c, normalized_in_L0C}
        ins(%a, %b, %true, %c16, %c16, %c16
            : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
        outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %result = scf.if %cond -> (tensor<16x16xf32>) {
      %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%mmad : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) -> tensor<16x16xf32>
      func.call @consume(%dst) : (tensor<16x16xf32>) -> ()
      scf.yield %fix : tensor<16x16xf32>
    } else {
      scf.yield %dst : tensor<16x16xf32>
    }
    return %result : tensor<16x16xf32>
  }
}
