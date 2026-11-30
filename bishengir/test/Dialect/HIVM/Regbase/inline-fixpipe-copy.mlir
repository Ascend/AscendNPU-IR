// RUN: bishengir-opt -hivm-inline-fixpipe %s | FileCheck %s

// A tensor-result fixpipe with a single tensor copy user is inlined when the
// copy destination address space is a native fixpipe target. An L1 (cbuf)
// destination whose fixpipe is NZ2ND is rewritten to NZ2NZ, which is the
// default dma mode and is therefore omitted from the printed op.

// CHECK-LABEL: func.func @inline_nz2nd_copy_to_l1
// CHECK-NOT: hivm.hir.copy
// CHECK: hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%arg0 : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf16>) -> tensor<16x16xf16>
// CHECK-NOT: hivm.hir.copy
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inline_nz2nd_copy_to_l1(%src: tensor<16x16xf32>) -> tensor<16x16xf16> {
    %fix_dst = tensor.empty() : tensor<16x16xf16>
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
        ins(%src : tensor<16x16xf32>) outs(%fix_dst : tensor<16x16xf16>)
        -> tensor<16x16xf16>
    %copy_dst = tensor.empty() {hivm.address_space = #hivm.address_space<cbuf>} : tensor<16x16xf16>
    %copied = hivm.hir.copy ins(%fix : tensor<16x16xf16>) outs(%copy_dst : tensor<16x16xf16>) -> tensor<16x16xf16>
    return %copied : tensor<16x16xf16>
  }

  // Already NZ2NZ: the copy is still dropped, and the dma mode stays the
  // default (unprinted) NZ2NZ.
  // CHECK-LABEL: func.func @inline_nz2nz_copy_to_l1
  // CHECK-NOT: hivm.hir.copy
  // CHECK: hivm.hir.fixpipe ins(%arg0 : tensor<2x1x16x8xf32>) outs(%{{.*}} : tensor<2x1x16x8xf32>) -> tensor<2x1x16x8xf32>
  // CHECK-NOT: hivm.hir.copy
  // CHECK: return
  func.func @inline_nz2nz_copy_to_l1(%src: tensor<2x1x16x8xf32>) -> tensor<2x1x16x8xf32> {
    %fix_dst = tensor.empty() : tensor<2x1x16x8xf32>
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<normal>}
        ins(%src : tensor<2x1x16x8xf32>) outs(%fix_dst : tensor<2x1x16x8xf32>)
        -> tensor<2x1x16x8xf32>
    %copy_dst = tensor.empty() {hivm.address_space = #hivm.address_space<cbuf>} : tensor<2x1x16x8xf32>
    %copied = hivm.hir.copy ins(%fix : tensor<2x1x16x8xf32>) outs(%copy_dst : tensor<2x1x16x8xf32>) -> tensor<2x1x16x8xf32>
    return %copied : tensor<2x1x16x8xf32>
  }

  // UB is a native target, so the copy is dropped, but only L1 rewrites
  // NZ2ND to NZ2NZ.
  // CHECK-LABEL: func.func @inline_nz2nd_copy_to_ub
  // CHECK-NOT: hivm.hir.copy
  // CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%arg0 : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf16>) -> tensor<16x16xf16>
  // CHECK-NOT: hivm.hir.copy
  // CHECK: return
  func.func @inline_nz2nd_copy_to_ub(%src: tensor<16x16xf32>) -> tensor<16x16xf16> {
    %fix_dst = tensor.empty() : tensor<16x16xf16>
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
        ins(%src : tensor<16x16xf32>) outs(%fix_dst : tensor<16x16xf16>)
        -> tensor<16x16xf16>
    %copy_dst = tensor.empty() {hivm.address_space = #hivm.address_space<ub>} : tensor<16x16xf16>
    %copied = hivm.hir.copy ins(%fix : tensor<16x16xf16>) outs(%copy_dst : tensor<16x16xf16>) -> tensor<16x16xf16>
    return %copied : tensor<16x16xf16>
  }

  // No destination address space is not a native fixpipe target.
  // CHECK-LABEL: func.func @keep_copy_without_address_space
  // CHECK: hivm.hir.fixpipe
  // CHECK: hivm.hir.copy
  // CHECK: return
  func.func @keep_copy_without_address_space(%src: tensor<2x1x16x8xf32>) -> tensor<2x1x16x8xf32> {
    %fix_dst = tensor.empty() : tensor<2x1x16x8xf32>
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<normal>}
        ins(%src : tensor<2x1x16x8xf32>) outs(%fix_dst : tensor<2x1x16x8xf32>)
        -> tensor<2x1x16x8xf32>
    %copy_dst = tensor.empty() : tensor<2x1x16x8xf32>
    %copied = hivm.hir.copy ins(%fix : tensor<2x1x16x8xf32>) outs(%copy_dst : tensor<2x1x16x8xf32>) -> tensor<2x1x16x8xf32>
    return %copied : tensor<2x1x16x8xf32>
  }
}
