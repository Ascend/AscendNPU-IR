// RUN: bishengir-opt -hivm-insert-fixpipe -hivm-inline-fixpipe %s -split-input-file -verify-diagnostics | FileCheck %s

// On reg-based A5 targets, mmadL1->mmadL1 inserts fixpipe directly to L1
// (fractal NZ shape) instead of the local NZ2ND path.

// -----

// CHECK-LABEL: func.func @dotdot_f32
// CHECK: %[[ARG0:.*]] = hivm.hir.fixpipe {channel_split = true} ins(%{{.*}} : tensor<16x16xf32>) outs(%{{.*}} : tensor<2x1x16x8xf32>) -> tensor<2x1x16x8xf32>
// CHECK: %[[ARG1:.*]] = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true} ins(%[[ARG0]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @dotdot_f32(%4: tensor<16x16xf32>, %e4: tensor<16x16xf32>, %e5: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %7 = tensor.empty() : tensor<16x16xf32>
    %8 = hivm.hir.mmadL1 ins(%4, %e4, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%7 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %9 = tensor.empty() : tensor<16x16xf32>
    %10 = hivm.hir.mmadL1 ins(%8, %e5, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%9 : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %10 : tensor<16x16xf32>
  }
}

// -----

// CHECK-LABEL: func.func @dotdot_f16f32
// CHECK: %[[ARG0:.*]] = hivm.hir.fixpipe {channel_split = true} ins(%{{.*}} : tensor<16x16xf32>) outs(%{{.*}} : tensor<2x1x16x8xf32>) -> tensor<2x1x16x8xf32>
// CHECK: %[[ARG1:.*]] = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true} ins(%[[ARG0]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @dotdot_f16f32(%4: tensor<16x16xf16>, %e4: tensor<16x16xf16>, %e5: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %7 = tensor.empty() : tensor<16x16xf32>
    %8 = hivm.hir.mmadL1 ins(%4, %e4, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%7 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %9 = tensor.empty() : tensor<16x16xf32>
    %10 = hivm.hir.mmadL1 ins(%8, %e5, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%9 : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %10 : tensor<16x16xf32>
  }
}

// -----

// CHECK-LABEL: func.func @dotdot_f16f16
// CHECK: %[[ARG0:.*]] = hivm.hir.fixpipe {channel_split = true} ins(%{{.*}} : tensor<16x16xf32>) outs(%{{.*}} : tensor<2x1x16x8xf32>) -> tensor<2x1x16x8xf32>
// CHECK: %[[ARG1:.*]] = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true} ins(%[[ARG0]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @dotdot_f16f16(%4: tensor<16x16xf16>, %e4: tensor<16x16xf16>, %e5: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %7 = tensor.empty() : tensor<16x16xf32>
    %8 = hivm.hir.mmadL1 ins(%4, %e4, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%7 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %9 = tensor.empty() : tensor<16x16xf32>
    %10 = hivm.hir.mmadL1 ins(%8, %e5, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%9 : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %10 : tensor<16x16xf32>
  }
}

// -----

// Vector consumer stays on the local NZ2ND path even on A5.
// CHECK-LABEL: func.func @dot_abs
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%{{.*}} : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf32>) -> tensor<16x16xf32>
// CHECK: hivm.hir.vabs
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @dot_abs(%4: tensor<16x16xf16>, %e4: tensor<16x16xf16>) -> tensor<16x16xf32> {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %7 = tensor.empty() : tensor<16x16xf32>
    %8 = hivm.hir.mmadL1 ins(%4, %e4, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%7 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %9 = tensor.empty() : tensor<16x16xf32>
    %10 = hivm.hir.vabs ins(%8 : tensor<16x16xf32>) outs(%9 : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %10 : tensor<16x16xf32>
  }
}

// -----

// M < 16 must pad M1 via ceilDiv (not truncating M/16 == 0).
// CHECK-LABEL: func.func @dotdot_f32_m1
// CHECK: %[[ARG0:.*]] = hivm.hir.fixpipe {channel_split = true} ins(%{{.*}} : tensor<1x256xf32>) outs(%{{.*}} : tensor<32x1x16x8xf32>) -> tensor<32x1x16x8xf32>
// CHECK: %[[ARG1:.*]] = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true} ins(%[[ARG0]]
// CHECK-NOT: tensor<{{.*}}x0x{{.*}}>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @dotdot_f32_m1(%4: tensor<1x256xf32>, %e4: tensor<1x256xf32>, %e5: tensor<256x16xf32>) -> tensor<1x16xf32> {
    %true = arith.constant true
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    %c16 = arith.constant 16 : index
    %7 = tensor.empty() : tensor<1x256xf32>
    %8 = hivm.hir.mmadL1 ins(%4, %e4, %true, %c1, %c256, %c256 : tensor<1x256xf32>, tensor<1x256xf32>, i1, index, index, index) outs(%7 : tensor<1x256xf32>) -> tensor<1x256xf32>
    %9 = tensor.empty() : tensor<1x16xf32>
    %10 = hivm.hir.mmadL1 ins(%8, %e5, %true, %c1, %c16, %c256 : tensor<1x256xf32>, tensor<256x16xf32>, i1, index, index, index) outs(%9 : tensor<1x16xf32>) -> tensor<1x16xf32>
    return %10 : tensor<1x16xf32>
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

// N not a multiple of 16 must pad to 16 before C0=8 channel split.
// 37x70xf32: M1=ceil(37/16)=3, N1=ceil(ceil(70/16)*16 / 8)=10
// (not ceil(70/8)=9). From mmad 37x48xf16 * 48x70xf16 -> 37x70xf32,
// then 37x70xf32 * 70x96xf32.
// CHECK-LABEL: func.func @dotdot_f32_m37n70
// CHECK: %[[ARG0:.*]] = hivm.hir.fixpipe {channel_split = true} ins(%{{.*}} : tensor<37x70xf32>) outs(%{{.*}} : tensor<10x3x16x8xf32>) -> tensor<10x3x16x8xf32>
// CHECK: %[[ARG1:.*]] = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true} ins(%[[ARG0]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @dotdot_f32_m37n70(%a: tensor<37x48xf16>, %b: tensor<48x70xf16>, %c: tensor<70x96xf32>) -> tensor<37x96xf32> {
    %true = arith.constant true
    %c37 = arith.constant 37 : index
    %c48 = arith.constant 48 : index
    %c70 = arith.constant 70 : index
    %c96 = arith.constant 96 : index
    %7 = tensor.empty() : tensor<37x70xf32>
    %8 = hivm.hir.mmadL1 ins(%a, %b, %true, %c37, %c48, %c70 : tensor<37x48xf16>, tensor<48x70xf16>, i1, index, index, index) outs(%7 : tensor<37x70xf32>) -> tensor<37x70xf32>
    %9 = tensor.empty() : tensor<37x96xf32>
    %10 = hivm.hir.mmadL1 ins(%8, %c, %true, %c37, %c70, %c96 : tensor<37x70xf32>, tensor<70x96xf32>, i1, index, index, index) outs(%9 : tensor<37x96xf32>) -> tensor<37x96xf32>
    return %10 : tensor<37x96xf32>
  }
}

// -----

// The pre-quant scale must survive the NZ2NZ retarget with its mode.
// CHECK-LABEL: func.func @dotdot_preinserted_nz2nd_channel_split_keeps_scale
// CHECK: %[[MMAD0:.*]] = hivm.hir.mmadL1
// CHECK: %[[FP:.*]] = hivm.hir.fixpipe {channel_split = true, pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F32_PRE>} ins(%[[MMAD0]] : tensor<16x16xf32>) outs(%{{.*}} : tensor<2x1x16x8xf32>) quant_scale = %{{.*}} : f32 -> tensor<2x1x16x8xf32>
// CHECK: hivm.hir.mmadL1 {{.*}}ins(%[[FP]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @dotdot_preinserted_nz2nd_channel_split_keeps_scale(%4: tensor<16x16xf32>, %e4: tensor<16x16xf32>, %e5: tensor<16x16xf32>, %scale: f32) -> tensor<16x16xf32> {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %7 = tensor.empty() : tensor<16x16xf32>
    %8 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%4, %e4, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%7 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %fp_dst = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F32_PRE>}
        ins(%8 : tensor<16x16xf32>) outs(%fp_dst : tensor<16x16xf32>) quant_scale = %scale : f32
        -> tensor<16x16xf32>
    %9 = tensor.empty() : tensor<16x16xf32>
    %10 = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true}
        ins(%fp, %e5, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%9 : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %10 : tensor<16x16xf32>
  }
}

// -----

// Pre-inserted NZ2ND fixpipe on fractal L0C with an mmadL1 macro consumer:
// inline retargets to NZ2NZ L1 (channel split on M=2).
// CHECK-LABEL: func.func @fixpipe_macro_consumer_sets_nz2nz
// CHECK: %[[MMAD0:.*]] = hivm.hir.mmadL1
// CHECK: %[[FP:.*]] = hivm.hir.fixpipe {channel_split = true} ins(%[[MMAD0]] : tensor<2x1x16x8xf32>) outs(%{{.*}} : tensor<2x1x2x1x16x8xf32>) -> tensor<2x1x2x1x16x8xf32>
// CHECK-NOT: dma_mode = #hivm.dma_mode<nz2nd>
// CHECK: hivm.hir.mmadL1 {{.*}}ins(%{{.*}}, %[[FP]]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @fixpipe_macro_consumer_sets_nz2nz(
      %a: tensor<2x1x16x8xf16>, %b: tensor<2x1x16x8xf16>,
      %lhs: tensor<2x1x16x8xf32>) -> tensor<1x1x16x16xf32> {
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    %src_init = tensor.empty() : tensor<2x1x16x8xf32>
    %src = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C}
        ins(%a, %b, %true, %c16, %c16, %c16
            : tensor<2x1x16x8xf16>, tensor<2x1x16x8xf16>, i1, index, index, index)
        outs(%src_init : tensor<2x1x16x8xf32>) -> tensor<2x1x16x8xf32>
    %dst = tensor.empty()
        {hivm.address_space = #hivm.address_space<cbuf>}
        : tensor<2x1x16x8xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<2x1x16x8xf32>) outs(%dst : tensor<2x1x16x8xf32>)
        -> tensor<2x1x16x8xf32>
    %out = tensor.empty() : tensor<1x1x16x16xf32>
    %mmad = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C}
        ins(%lhs, %fp, %true, %c16, %c16, %c16
            : tensor<2x1x16x8xf32>, tensor<2x1x16x8xf32>, i1, index, index, index)
        outs(%out : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
    return %mmad : tensor<1x1x16x16xf32>
  }
}
