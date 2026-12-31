// RUN: bishengir-opt -hivm-inline-fixpipe %s -split-input-file | FileCheck %s
// RUN: bishengir-opt -hivm-inline-fixpipe='inline-quant-scale=true' %s -split-input-file | FileCheck %s --check-prefix=QUANT

// Small, self-contained coverage for the core InlineFixpipe rewrites shared
// by memory-based and register-based targets.

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @fuse_vcast_and_store(
  // CHECK-NOT: hivm.hir.vcast
  // CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
  // CHECK-SAME: ins(%arg0 : tensor<16x16xf32>) outs(%arg3 : memref<16x16xf16>)
  // CHECK-NEXT: return
  func.func @fuse_vcast_and_store(
      %arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>,
      %arg2: tensor<16x16xf16>, %arg3: memref<16x16xf16>) {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<16x16xf32>) outs(%arg1 : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    %1 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false}
        ins(%0 : tensor<16x16xf32>) outs(%arg2 : tensor<16x16xf16>)
        -> tensor<16x16xf16>
    hivm.hir.store ins(%1 : tensor<16x16xf16>)
        outs(%arg3 : memref<16x16xf16>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @inline_nz2dn_fixpipe_vtranspose_return
  // CHECK-NOT: nz2nd
  // CHECK: %[[RESULT:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>}
  // CHECK: return %[[RESULT]]
  func.func @inline_nz2dn_fixpipe_vtranspose_return(
      %arg0: tensor<128x64xf32>, %arg1: tensor<128x64xf32>,
      %arg2: tensor<64x128xf32>) -> tensor<64x128xf32> {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<128x64xf32>) outs(%arg1 : tensor<128x64xf32>)
        -> tensor<128x64xf32>
    %1 = hivm.hir.vtranspose ins(%0 : tensor<128x64xf32>)
        outs(%arg2 : tensor<64x128xf32>) permutation = [1, 0]
        -> tensor<64x128xf32>
    return %1 : tensor<64x128xf32>
  }
}

// -----

// C220 has no NZ2DN Native row: keep fixpipe + transpose.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  // CHECK-LABEL: func.func @no_inline_nz2dn_transpose_on_c220
  // CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
  // CHECK: hivm.hir.vtranspose
  func.func @no_inline_nz2dn_transpose_on_c220(
      %arg0: tensor<128x64xf32>, %arg1: tensor<128x64xf32>,
      %arg2: tensor<64x128xf32>) -> tensor<64x128xf32> {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<128x64xf32>) outs(%arg1 : tensor<128x64xf32>)
        -> tensor<128x64xf32>
    %1 = hivm.hir.vtranspose ins(%0 : tensor<128x64xf32>)
        outs(%arg2 : tensor<64x128xf32>) permutation = [1, 0]
        -> tensor<64x128xf32>
    return %1 : tensor<64x128xf32>
  }
}

// -----

// M300 has no Fixpipe profile: keep fixpipe + transpose.
module attributes {hacc.target = #hacc.target<"Ascend310B1">} {
  // CHECK-LABEL: func.func @no_inline_nz2dn_transpose_on_m300
  // CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
  // CHECK: hivm.hir.vtranspose
  func.func @no_inline_nz2dn_transpose_on_m300(
      %arg0: tensor<128x64xf32>, %arg1: tensor<128x64xf32>,
      %arg2: tensor<64x128xf32>) -> tensor<64x128xf32> {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<128x64xf32>) outs(%arg1 : tensor<128x64xf32>)
        -> tensor<128x64xf32>
    %1 = hivm.hir.vtranspose ins(%0 : tensor<128x64xf32>)
        outs(%arg2 : tensor<64x128xf32>) permutation = [1, 0]
        -> tensor<64x128xf32>
    return %1 : tensor<64x128xf32>
  }
}

// -----

// dual_dst is outside the execution schema; refuse NZ2DN fusion even on C310.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @no_inline_nz2dn_transpose_with_dual_dst
  // CHECK: hivm.hir.fixpipe
  // CHECK-SAME: dual_dst_mode
  // CHECK: hivm.hir.vtranspose
  func.func @no_inline_nz2dn_transpose_with_dual_dst(
      %arg0: tensor<128x64xf32>, %arg1: tensor<128x64xf32>,
      %arg2: tensor<64x128xf32>) -> tensor<64x128xf32> {
    %0 = hivm.hir.fixpipe {
        dma_mode = #hivm.dma_mode<nz2nd>,
        dual_dst_mode = #hivm.fixpipe_dual_dst_mode<ROW_SPLIT>}
        ins(%arg0 : tensor<128x64xf32>) outs(%arg1 : tensor<128x64xf32>)
        -> tensor<128x64xf32>
    %1 = hivm.hir.vtranspose ins(%0 : tensor<128x64xf32>)
        outs(%arg2 : tensor<64x128xf32>) permutation = [1, 0]
        -> tensor<64x128xf32>
    return %1 : tensor<64x128xf32>
  }
}

// -----

// Original NZ2ND f32->f32 is Native on C220, but the NZ2DN candidate is not:
// prove the check uses the candidate, not the original op.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  // CHECK-LABEL: func.func @no_inline_nz2dn_when_original_is_native
  // CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
  // CHECK: hivm.hir.vtranspose
  func.func @no_inline_nz2dn_when_original_is_native(
      %arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>,
      %arg2: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<16x16xf32>) outs(%arg1 : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    %1 = hivm.hir.vtranspose ins(%0 : tensor<16x16xf32>)
        outs(%arg2 : tensor<16x16xf32>) permutation = [1, 0]
        -> tensor<16x16xf32>
    return %1 : tensor<16x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @inline_quant_scale_fixpipe_vmul_store
  // CHECK: hivm.hir.fixpipe
  // CHECK-NOT: quant_scale
  // CHECK: hivm.hir.vmul
  // QUANT-LABEL: func.func @inline_quant_scale_fixpipe_vmul_store
  // QUANT-NOT: hivm.hir.vmul
  // QUANT: hivm.hir.fixpipe
  // QUANT-SAME: pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F32_PRE>
  // QUANT-SAME: quant_scale = %arg2 : f32
  // QUANT: %[[TAG:.*]] = arith.addi
  // QUANT: annotation.mark %arg4 keys = ["tag"] values = [%[[TAG]] : index]
  func.func @inline_quant_scale_fixpipe_vmul_store(
      %arg0: tensor<?x64xf32>, %arg1: tensor<?x64xf32>,
      %arg2: f32, %arg3: tensor<?x64xf32>,
      %arg4: memref<?x64xf32, strided<[256, 1], offset: ?>>, %a: index, %b: index) {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<?x64xf32>) outs(%arg1 : tensor<?x64xf32>)
        -> tensor<?x64xf32>
    %1 = hivm.hir.vmul ins(%0, %arg2 : tensor<?x64xf32>, f32)
        outs(%arg3 : tensor<?x64xf32>) -> tensor<?x64xf32>
    hivm.hir.store ins(%1 : tensor<?x64xf32>)
        outs(%arg4 : memref<?x64xf32, strided<[256, 1], offset: ?>>)
    %tag = arith.addi %a, %b : index
    annotation.mark %1 keys = ["tag"] values = [%tag : index] : tensor<?x64xf32>
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @no_fuse_i32_to_i8_without_saturate
  // CHECK: hivm.hir.fixpipe
  // CHECK-NOT: pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>
  // CHECK: hivm.hir.vcast {enable_overflow = true, enable_saturate = false
  func.func @no_fuse_i32_to_i8_without_saturate(
      %arg0: tensor<16x16xi32>, %arg1: tensor<16x16xi32>,
      %arg2: tensor<16x16xi8>, %arg3: memref<16x16xi8>) {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<16x16xi32>) outs(%arg1 : tensor<16x16xi32>)
        -> tensor<16x16xi32>
    %1 = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = false}
        ins(%0 : tensor<16x16xi32>) outs(%arg2 : tensor<16x16xi8>)
        round_mode = <truncwithoverflow> -> tensor<16x16xi8>
    hivm.hir.store ins(%1 : tensor<16x16xi8>)
        outs(%arg3 : memref<16x16xi8>)
    return
  }
}

// -----

// Absent enable_saturate is not a yes for S322I8 on any architecture.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @no_fuse_i32_to_i8_absent_saturate
  // CHECK: hivm.hir.fixpipe
  // CHECK-NOT: pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>
  // CHECK: hivm.hir.vcast
  func.func @no_fuse_i32_to_i8_absent_saturate(
      %arg0: tensor<16x16xi32>, %arg1: tensor<16x16xi32>,
      %arg2: tensor<16x16xi8>, %arg3: memref<16x16xi8>) {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<16x16xi32>) outs(%arg1 : tensor<16x16xi32>)
        -> tensor<16x16xi32>
    %1 = hivm.hir.vcast {enable_overflow = true}
        ins(%0 : tensor<16x16xi32>) outs(%arg2 : tensor<16x16xi8>)
        round_mode = <truncwithoverflow> -> tensor<16x16xi8>
    hivm.hir.store ins(%1 : tensor<16x16xi8>)
        outs(%arg3 : memref<16x16xi8>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  // CHECK-LABEL: func.func @no_fuse_i32_to_i8_absent_saturate_c220
  // CHECK: hivm.hir.fixpipe
  // CHECK-NOT: pre_quant = #hivm.fixpipe_pre_quant_mode<S322I8>
  // CHECK: hivm.hir.vcast
  func.func @no_fuse_i32_to_i8_absent_saturate_c220(
      %arg0: tensor<16x16xi32>, %arg1: tensor<16x16xi32>,
      %arg2: tensor<16x16xi8>, %arg3: memref<16x16xi8>) {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<16x16xi32>) outs(%arg1 : tensor<16x16xi32>)
        -> tensor<16x16xi32>
    %1 = hivm.hir.vcast {enable_overflow = true}
        ins(%0 : tensor<16x16xi32>) outs(%arg2 : tensor<16x16xi8>)
        round_mode = <truncwithoverflow> -> tensor<16x16xi8>
    hivm.hir.store ins(%1 : tensor<16x16xi8>)
        outs(%arg3 : memref<16x16xi8>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @fuse_relu_and_store(
  // CHECK-NOT: hivm.hir.vrelu
  // CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_relu = #hivm.fixpipe_pre_relu_mode<NORMAL_RELU>}
  // CHECK-SAME: ins(%arg0 : tensor<16x16xf32>) outs(%arg2 : memref<16x16xf32>)
  // CHECK-NEXT: return
  func.func @fuse_relu_and_store(
      %arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>,
      %arg2: memref<16x16xf32>) {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<16x16xf32>) outs(%arg1 : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    %1 = hivm.hir.vrelu ins(%0 : tensor<16x16xf32>)
        outs(%arg1 : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%1 : tensor<16x16xf32>)
        outs(%arg2 : memref<16x16xf32>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @fuse_atomic_add_store(
  // The atomic kind is kept on the fused fixpipe; convert-hivm-to-std turns it
  // into the atomic control registers later.
  // CHECK: hivm.hir.fixpipe {atomic_kind = #hivm.atomic_kind<add>, dma_mode = #hivm.dma_mode<nz2nd>}
  // CHECK-SAME: ins(%arg0 : tensor<16x16xf32>) outs(%arg2 : memref<16x16xf32>)
  // CHECK-NEXT: return
  func.func @fuse_atomic_add_store(
      %arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>,
      %arg2: memref<16x16xf32>) {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<16x16xf32>) outs(%arg1 : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    hivm.hir.store ins(%0 : tensor<16x16xf32>)
        outs(%arg2 : memref<16x16xf32>) atomic = <add>
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @swap_extract_slice_before_fixpipe(
  // CHECK: %[[SLICE:.*]] = tensor.extract_slice %arg0[%arg3, 0] [%arg4, 16] [1, 1]
  // CHECK-NEXT: %[[EMPTY:.*]] = tensor.empty(%arg4)
  // CHECK-NEXT: %[[FIXPIPE:.*]] = hivm.hir.fixpipe
  // CHECK-SAME: ins(%[[SLICE]] : tensor<?x16xf32>) outs(%[[EMPTY]] : tensor<?x16xf32>)
  // CHECK-NEXT: return %[[FIXPIPE]]
  func.func @swap_extract_slice_before_fixpipe(
      %arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>,
      %arg2: tensor<?x16xf32>, %arg3: index,
      %arg4: index) -> tensor<?x16xf32> {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<16x16xf32>) outs(%arg1 : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    %1 = tensor.extract_slice %0[%arg3, 0] [%arg4, 16] [1, 1]
        : tensor<16x16xf32> to tensor<?x16xf32>
    return %1 : tensor<?x16xf32>
  }
}

// -----

// Both prints must stay in the loop even when the store is fused. The
// transfer from L0C to the debug tensor stays at the original fixpipe site.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @debug_users_inside_loop(
  // CHECK: hivm.hir.fixpipe {{.*}}used_for_debug_op = true
  // CHECK-SAME: ins(%arg0 : tensor<7x9xf32>) outs(%arg1 : tensor<7x9xf32>)
  // CHECK: scf.for
  // CHECK-NEXT: hivm.hir.debug {{.*}}hex = false{{.*}} : tensor<7x9xf32>
  // CHECK-NEXT: hivm.hir.debug {{.*}}hex = true{{.*}} : tensor<7x9xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: hivm.hir.fixpipe {{.*}}ins(%arg0 : tensor<7x9xf32>) outs(%arg2 : memref<7x9xf32>)
  // CHECK-NEXT: return
  func.func @debug_users_inside_loop(
      %l0c: tensor<7x9xf32>, %ub: tensor<7x9xf32>, %gm: memref<7x9xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c10 = arith.constant 10 : index
    %result = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%l0c : tensor<7x9xf32>) outs(%ub : tensor<7x9xf32>) -> tensor<7x9xf32>
    scf.for %i = %c0 to %c10 step %c1 {
      hivm.hir.debug {debugtype = "print", hex = false, prefix = "ret"} %result : tensor<7x9xf32>
      hivm.hir.debug {debugtype = "print", hex = true, prefix = "ret (hex)"} %result : tensor<7x9xf32>
    }
    hivm.hir.store ins(%result : tensor<7x9xf32>) outs(%gm : memref<7x9xf32>)
    return
  }
}

// -----

// When the debug user is visited first, redirecting it must not skip the store.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @debug_after_store(
  // CHECK: %[[DBG:.*]] = hivm.hir.fixpipe {{.*}}used_for_debug_op = true
  // CHECK-SAME: ins(%arg0 : tensor<16x16xf32>) outs(%arg1 : tensor<16x16xf32>)
  // CHECK-NEXT: hivm.hir.fixpipe {{.*}}ins(%arg0 : tensor<16x16xf32>) outs(%arg2 : memref<16x16xf32>)
  // CHECK-NEXT: hivm.hir.debug {{.*}} %[[DBG]] : tensor<16x16xf32>
  // CHECK-NEXT: return
  func.func @debug_after_store(
      %l0c: tensor<16x16xf32>, %ub: tensor<16x16xf32>, %gm: memref<16x16xf32>) {
    %result = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%l0c : tensor<16x16xf32>) outs(%ub : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%result : tensor<16x16xf32>) outs(%gm : memref<16x16xf32>)
    hivm.hir.debug {debugtype = "print", hex = false, prefix = "ret"} %result : tensor<16x16xf32>
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // Multiple non-debug users must prevent all inlining.
  // CHECK-LABEL: func.func @keep_fixpipe_with_multiple_users(
  // CHECK: %[[FIXPIPE:.*]] = hivm.hir.fixpipe
  // CHECK: hivm.hir.store ins(%[[FIXPIPE]]
  // CHECK: return %[[FIXPIPE]]
  func.func @keep_fixpipe_with_multiple_users(
      %arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>,
      %arg2: memref<16x16xf32>) -> tensor<16x16xf32> {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<16x16xf32>) outs(%arg1 : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    hivm.hir.store ins(%0 : tensor<16x16xf32>)
        outs(%arg2 : memref<16x16xf32>)
    return %0 : tensor<16x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // TODO: Use the original register-based negative case after the A3 and A5
  // VTransposeOp verifier/assembly behavior is unified. A3 rejects its
  // identity permutation, so this uses an A3-valid non-foldable equivalent.
  // A transpose after a non-NZ2ND fixpipe cannot be folded.
  // CHECK-LABEL: func.func @keep_unsupported_transpose(
  // CHECK: %[[FIXPIPE:.*]] = hivm.hir.fixpipe ins(%arg0
  // CHECK: %[[TRANSPOSE:.*]] = hivm.hir.vtranspose ins(%[[FIXPIPE]]
  // CHECK-SAME: permutation = [1, 0]
  // CHECK: return %[[TRANSPOSE]]
  func.func @keep_unsupported_transpose(
      %arg0: tensor<16x32xf32>, %arg1: tensor<16x32xf32>,
      %arg2: tensor<32x16xf32>) -> tensor<32x16xf32> {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<normal>}
        ins(%arg0 : tensor<16x32xf32>) outs(%arg1 : tensor<16x32xf32>)
        -> tensor<16x32xf32>
    %1 = hivm.hir.vtranspose ins(%0 : tensor<16x32xf32>)
        outs(%arg2 : tensor<32x16xf32>) permutation = [1, 0]
        -> tensor<32x16xf32>
    return %1 : tensor<32x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @no_inline_fixpipe_with_store_in_vector_scope
  // CHECK: %[[FIXPIPE:.*]] = hivm.hir.fixpipe {{.*}} -> tensor
  // CHECK: scope.scope
  // CHECK: hivm.hir.store ins(%[[FIXPIPE]]
  func.func @no_inline_fixpipe_with_store_in_vector_scope(
      %mmad_res: tensor<4x4xi32>,
      %fixpipe_dst: tensor<4x4xi32>,
      %gm: memref<4x4xi32, strided<[4, 1]>>) {
    %fixpipe = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad_res : tensor<4x4xi32>) outs(%fixpipe_dst : tensor<4x4xi32>)
        -> tensor<4x4xi32>
    scope.scope : () -> () {
      hivm.hir.store ins(%fixpipe : tensor<4x4xi32>)
          outs(%gm : memref<4x4xi32, strided<[4, 1]>>)
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
    return
  }
}

// -----

// Splitting the column dimension preserves the row stride and dynamic offset.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @expand_cast_store(
  // CHECK: %[[DST:.*]] = memref.collapse_shape %arg1 {{.*}} into memref<64x64xf16, strided<[128, 1], offset: ?>>
  // CHECK-NEXT: hivm.hir.fixpipe {{.*}}pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>
  // CHECK-SAME: ins(%arg0 : tensor<64x64xf32>) outs(%[[DST]] : memref<64x64xf16
  // CHECK-NEXT: return
  func.func @expand_cast_store(%src: tensor<64x64xf32>,
      %dst: memref<64x8x8xf16, strided<[128, 8, 1], offset: ?>>) {
    %init = tensor.empty() : tensor<64x64xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<64x64xf32>) outs(%init : tensor<64x64xf32>) -> tensor<64x64xf32>
    %view = tensor.expand_shape %fp [[0], [1, 2]] output_shape [64, 8, 8]
        : tensor<64x64xf32> into tensor<64x8x8xf32>
    %out = tensor.empty() : tensor<64x8x8xf16>
    %cast = hivm.hir.vcast {enable_overflow = true, enable_saturate = false}
        ins(%view : tensor<64x8x8xf32>) outs(%out : tensor<64x8x8xf16>) -> tensor<64x8x8xf16>
    hivm.hir.store ins(%cast : tensor<64x8x8xf16>)
        outs(%dst : memref<64x8x8xf16, strided<[128, 8, 1], offset: ?>>)
    return
  }
}

// -----

// Only the trailing unit dimension was introduced by the reshape.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @expand_single_row_cast_store(
  // CHECK: %[[DST:.*]] = memref.collapse_shape %arg1 {{.*}} into memref<1x64xf16>
  // CHECK-NEXT: hivm.hir.fixpipe {{.*}}pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>
  // CHECK-SAME: ins(%arg0 : tensor<1x64xf32>) outs(%[[DST]] : memref<1x64xf16>)
  // CHECK-NEXT: return
  func.func @expand_single_row_cast_store(%src: tensor<1x64xf32>, %dst: memref<1x64x1xf16>) {
    %init = tensor.empty() : tensor<1x64xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<1x64xf32>) outs(%init : tensor<1x64xf32>) -> tensor<1x64xf32>
    %view = tensor.expand_shape %fp [[0], [1, 2]] output_shape [1, 64, 1]
        : tensor<1x64xf32> into tensor<1x64x1xf32>
    %out = tensor.empty() : tensor<1x64x1xf16>
    %cast = hivm.hir.vcast ins(%view : tensor<1x64x1xf32>) outs(%out : tensor<1x64x1xf16>) -> tensor<1x64x1xf16>
    hivm.hir.store ins(%cast : tensor<1x64x1xf16>) outs(%dst : memref<1x64x1xf16>)
    return
  }
}

// -----

// Preserve the clipped FP8 dot output, including a possibly empty row range.
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  // CHECK-LABEL: func.func @collapse_clipped_store(
  // CHECK: %[[SLICE:.*]] = tensor.extract_slice %arg0[0, 0] [%arg2, 1]
  // CHECK: %[[DST:.*]] = memref.subview %arg1[0, 0] [%arg2, 1]
  // CHECK: hivm.hir.fixpipe {{.*}}ins(%[[SLICE]] : tensor<?x1xf32>) outs(%[[DST]] : memref<?x1xf32
  // CHECK-NEXT: return
  func.func @collapse_clipped_store(%src: tensor<16x16xf32>,
      %gm: memref<16x16xf32, strided<[1, 1], offset: ?>>, %rows: index) {
    %tile = tensor.extract_slice %src[0, 0] [%rows, 1] [1, 1]
        : tensor<16x16xf32> to tensor<?x1xf32>
    %init = tensor.empty(%rows) : tensor<?x1xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%tile : tensor<?x1xf32>) outs(%init : tensor<?x1xf32>) -> tensor<?x1xf32>
    %dst = memref.subview %gm[0, 0] [%rows, 1] [1, 1]
        : memref<16x16xf32, strided<[1, 1], offset: ?>> to memref<?x1xf32, strided<[1, 1], offset: ?>>
    %flat = tensor.collapse_shape %fp [[0, 1]] : tensor<?x1xf32> into tensor<?xf32>
    %out = memref.collapse_shape %dst [[0, 1]]
        : memref<?x1xf32, strided<[1, 1], offset: ?>> into memref<?xf32, strided<[1], offset: ?>>
    hivm.hir.store ins(%flat : tensor<?xf32>) outs(%out : memref<?xf32, strided<[1], offset: ?>>)
    return
  }
}

// -----

// A debug user of the cast observes the expanded FP16 tensor.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @expand_cast_debug(
  // CHECK: %[[FP:.*]] = hivm.hir.fixpipe {{.*}}pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>
  // CHECK-SAME: -> tensor<64x64xf16>
  // CHECK-NEXT: %[[VIEW:.*]] = tensor.expand_shape %[[FP]] {{.*}} into tensor<64x64x1xf16>
  // CHECK-NEXT: hivm.hir.debug {{.*}} %[[VIEW]] : tensor<64x64x1xf16>
  // CHECK-NEXT: return
  func.func @expand_cast_debug(%src: tensor<64x64xf32>) {
    %init = tensor.empty() : tensor<64x64xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<64x64xf32>) outs(%init : tensor<64x64xf32>) -> tensor<64x64xf32>
    %view = tensor.expand_shape %fp [[0], [1, 2]] output_shape [64, 64, 1]
        : tensor<64x64xf32> into tensor<64x64x1xf32>
    %out = tensor.empty() : tensor<64x64x1xf16>
    %cast = hivm.hir.vcast ins(%view : tensor<64x64x1xf32>)
        outs(%out : tensor<64x64x1xf16>) -> tensor<64x64x1xf16>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = "cast"} %cast : tensor<64x64x1xf16>
    return
  }
}

// -----

// Returning the data still requires the original views and dynamic size.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @reshape_cast_return(
  // CHECK: %[[FP:.*]] = hivm.hir.fixpipe {{.*}}pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>
  // CHECK-SAME: -> tensor<?x16xf16>
  // CHECK-NEXT: %[[FLAT:.*]] = tensor.collapse_shape %[[FP]]
  // CHECK-NEXT: %[[VIEW:.*]] = tensor.expand_shape %[[FLAT]] {{.*}}output_shape [%arg2, 32]
  // CHECK-NEXT: return %[[VIEW]] : tensor<?x32xf16>
  func.func @reshape_cast_return(%src: tensor<?x16xf32>, %rows: index, %newRows: index) -> tensor<?x32xf16> {
    %init = tensor.empty(%rows) : tensor<?x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<?x16xf32>) outs(%init : tensor<?x16xf32>) -> tensor<?x16xf32>
    %flat = tensor.collapse_shape %fp [[0, 1]] : tensor<?x16xf32> into tensor<?xf32>
    %view = tensor.expand_shape %flat [[0, 1]] output_shape [%newRows, 32]
        : tensor<?xf32> into tensor<?x32xf32>
    %out = tensor.empty(%newRows) : tensor<?x32xf16>
    %cast = hivm.hir.vcast ins(%view : tensor<?x32xf32>) outs(%out : tensor<?x32xf16>) -> tensor<?x32xf16>
    return %cast : tensor<?x32xf16>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @collapse_relu_store(
  // CHECK: %[[DST:.*]] = memref.expand_shape %arg1
  // CHECK: hivm.hir.fixpipe {{.*}}pre_relu = #hivm.fixpipe_pre_relu_mode<NORMAL_RELU>
  // CHECK-SAME: outs(%[[DST]] : memref<16x16xf32>)
  // CHECK-NEXT: return
  func.func @collapse_relu_store(%src: tensor<16x16xf32>, %gm: memref<256xf32>) {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %flat = tensor.collapse_shape %fp [[0, 1]] : tensor<16x16xf32> into tensor<256xf32>
    %relu = hivm.hir.vrelu ins(%flat : tensor<256xf32>) outs(%flat : tensor<256xf32>) -> tensor<256xf32>
    hivm.hir.store ins(%relu : tensor<256xf32>) outs(%gm : memref<256xf32>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @expand_scale_cast_store(
  // CHECK: hivm.hir.vmul
  // CHECK: hivm.hir.store
  // QUANT-LABEL: func.func @expand_scale_cast_store(
  // QUANT: hivm.hir.fixpipe {{.*}}pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>
  // QUANT-SAME: outs({{.*}} : memref<16x16xf16>) quant_scale = %arg2 : f32
  // QUANT-NEXT: return
  func.func @expand_scale_cast_store(%src: tensor<16x16xf32>, %gm: memref<16x4x4xf16>, %scale: f32) {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %view = tensor.expand_shape %fp [[0], [1, 2]] output_shape [16, 4, 4]
        : tensor<16x16xf32> into tensor<16x4x4xf32>
    %out = tensor.empty() : tensor<16x4x4xf32>
    %mul = hivm.hir.vmul ins(%view, %scale : tensor<16x4x4xf32>, f32)
        outs(%out : tensor<16x4x4xf32>) -> tensor<16x4x4xf32>
    %half = tensor.empty() : tensor<16x4x4xf16>
    %cast = hivm.hir.vcast ins(%mul : tensor<16x4x4xf32>) outs(%half : tensor<16x4x4xf16>) -> tensor<16x4x4xf16>
    hivm.hir.store ins(%cast : tensor<16x4x4xf16>) outs(%gm : memref<16x4x4xf16>)
    return
  }
}

// -----

// The last axis is contiguous, but the two axes inside a matrix row are not.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @keep_gaps_in_row(
  // CHECK: %[[FP:.*]] = hivm.hir.fixpipe
  // CHECK: %[[VIEW:.*]] = tensor.expand_shape %[[FP]]
  // CHECK: hivm.hir.store ins(%[[VIEW]]
  func.func @keep_gaps_in_row(%src: tensor<16x16xf32>,
      %dst: memref<16x4x4xf32, strided<[32, 8, 1]>>) {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %view = tensor.expand_shape %fp [[0], [1, 2]] output_shape [16, 4, 4]
        : tensor<16x16xf32> into tensor<16x4x4xf32>
    hivm.hir.store ins(%view : tensor<16x4x4xf32>) outs(%dst : memref<16x4x4xf32, strided<[32, 8, 1]>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @keep_shared_view(
  // CHECK: %[[VIEW:.*]] = tensor.collapse_shape
  // CHECK: hivm.hir.store ins(%[[VIEW]]
  // CHECK: return %[[VIEW]]
  func.func @keep_shared_view(%src: tensor<16x16xf32>, %dst: memref<256xf32>) -> tensor<256xf32> {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %flat = tensor.collapse_shape %fp [[0, 1]] : tensor<16x16xf32> into tensor<256xf32>
    hivm.hir.store ins(%flat : tensor<256xf32>) outs(%dst : memref<256xf32>)
    return %flat : tensor<256xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @keep_nondefault_rounding(
  // CHECK: %[[VIEW:.*]] = tensor.collapse_shape
  // CHECK: hivm.hir.vcast ins(%[[VIEW]]
  // CHECK-SAME: round_mode = <ceil>
  func.func @keep_nondefault_rounding(%src: tensor<16x16xf32>) -> tensor<256xf16> {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %flat = tensor.collapse_shape %fp [[0, 1]] : tensor<16x16xf32> into tensor<256xf32>
    %out = tensor.empty() : tensor<256xf16>
    %cast = hivm.hir.vcast ins(%flat : tensor<256xf32>) outs(%out : tensor<256xf16>)
        round_mode = <ceil> -> tensor<256xf16>
    return %cast : tensor<256xf16>
  }
}

// -----

// A collapsed length cannot recover two independently dynamic extents.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @keep_ambiguous_matrix(
  // CHECK: %[[VIEW:.*]] = tensor.collapse_shape
  // CHECK: hivm.hir.store ins(%[[VIEW]]
  func.func @keep_ambiguous_matrix(%src: tensor<?x?xf32>, %init: tensor<?x?xf32>, %dst: memref<?xf32>) {
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<?x?xf32>) outs(%init : tensor<?x?xf32>) -> tensor<?x?xf32>
    %flat = tensor.collapse_shape %fp [[0, 1]] : tensor<?x?xf32> into tensor<?xf32>
    hivm.hir.store ins(%flat : tensor<?xf32>) outs(%dst : memref<?xf32>)
    return
  }
}

// -----

// The axes can collapse, but the resulting matrix has column stride two.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @keep_strided_columns(
  // CHECK: %[[VIEW:.*]] = tensor.expand_shape
  // CHECK: hivm.hir.store ins(%[[VIEW]]
  func.func @keep_strided_columns(%src: tensor<16x16xf32>,
      %dst: memref<16x16x1xf32, strided<[32, 2, 2]>>) {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %view = tensor.expand_shape %fp [[0], [1, 2]] output_shape [16, 16, 1]
        : tensor<16x16xf32> into tensor<16x16x1xf32>
    hivm.hir.store ins(%view : tensor<16x16x1xf32>) outs(%dst : memref<16x16x1xf32, strided<[32, 2, 2]>>)
    return
  }
}

// -----

// The row stride exceeds the uint32_t field in the NZ2ND transfer.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @keep_wide_row_stride(
  // CHECK: %[[VIEW:.*]] = tensor.expand_shape
  // CHECK: hivm.hir.store ins(%[[VIEW]]
  func.func @keep_wide_row_stride(%src: tensor<2x16xf32>,
      %dst: memref<2x4x4xf32, strided<[4294967312, 4, 1]>>) {
    %init = tensor.empty() : tensor<2x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<2x16xf32>) outs(%init : tensor<2x16xf32>) -> tensor<2x16xf32>
    %view = tensor.expand_shape %fp [[0], [1, 2]] output_shape [2, 4, 4]
        : tensor<2x16xf32> into tensor<2x4x4xf32>
    hivm.hir.store ins(%view : tensor<2x4x4xf32>) outs(%dst : memref<2x4x4xf32, strided<[4294967312, 4, 1]>>)
    return
  }
}

// -----

// The transposed GM transfer also encodes the row stride in 32 bits.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @keep_wide_transposed_store(
  // CHECK: %[[FP:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>}
  // CHECK-SAME: -> tensor<32x16xf32>
  // CHECK-NEXT: hivm.hir.store ins(%[[FP]]
  func.func @keep_wide_transposed_store(%src: tensor<16x32xf32>,
      %dst: memref<32x16xf32, strided<[4294967312, 1]>>) {
    %init = tensor.empty() : tensor<16x32xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x32xf32>) outs(%init : tensor<16x32xf32>) -> tensor<16x32xf32>
    %out = tensor.empty() : tensor<32x16xf32>
    %tr = hivm.hir.vtranspose ins(%fp : tensor<16x32xf32>) outs(%out : tensor<32x16xf32>)
        permutation = [1, 0] -> tensor<32x16xf32>
    hivm.hir.store ins(%tr : tensor<32x16xf32>) outs(%dst : memref<32x16xf32, strided<[4294967312, 1]>>)
    return
  }
}

// -----

// The Fixpipe reads the original value before the source is overwritten.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @keep_mutable_source(
  // CHECK: %[[FP:.*]] = hivm.hir.fixpipe
  // CHECK: memref.store
  // CHECK: %[[VIEW:.*]] = tensor.collapse_shape %[[FP]]
  // CHECK: hivm.hir.store ins(%[[VIEW]]
  func.func @keep_mutable_source(%src: memref<16x16xf32>, %dst: memref<256xf32>) {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.0 : f32
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : memref<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    memref.store %zero, %src[%c0, %c0] : memref<16x16xf32>
    %flat = tensor.collapse_shape %fp [[0, 1]] : tensor<16x16xf32> into tensor<256xf32>
    hivm.hir.store ins(%flat : tensor<256xf32>) outs(%dst : memref<256xf32>)
    return
  }
}

// -----

// The observed extent belongs to the unsliced tensor.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @slice_dim(
  // CHECK: %[[ROWS:.*]] = tensor.dim %arg1
  // CHECK: %[[TILE:.*]] = tensor.extract_slice %arg0
  // CHECK: %[[FP:.*]] = hivm.hir.fixpipe {{.*}}ins(%[[TILE]]
  // CHECK: return %[[ROWS]], %[[FP]]
  func.func @slice_dim(%src: tensor<?x16xf32>, %init: tensor<?x16xf32>) -> (index, tensor<8x16xf32>) {
    %c0 = arith.constant 0 : index
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<?x16xf32>) outs(%init : tensor<?x16xf32>) -> tensor<?x16xf32>
    %rows = tensor.dim %fp, %c0 : tensor<?x16xf32>
    %tile = tensor.extract_slice %fp[0, 0] [8, 16] [1, 1] : tensor<?x16xf32> to tensor<8x16xf32>
    return %rows, %tile : index, tensor<8x16xf32>
  }
}

// -----

// The dynamic init outside the loop must use the loop result.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @yield_rows(
  // CHECK: %[[LOOP:.*]]:2 = scf.for
  // CHECK: %[[ROWS:.*]] = tensor.dim %[[LOOP]]#0
  // CHECK: %[[INIT:.*]] = tensor.empty(%[[ROWS]])
  // CHECK: hivm.hir.fixpipe {{.*}}ins(%[[LOOP]]#0 : tensor<?x16xf32>) outs(%[[INIT]]
  func.func @yield_rows(%src: tensor<?x16xf32>, %init: tensor<?x16xf32>, %n: index)
      -> (tensor<?x16xf32>, index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%t = %src, %prev = %c0)
        -> (tensor<?x16xf32>, index) {
      %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%t : tensor<?x16xf32>) outs(%init : tensor<?x16xf32>) -> tensor<?x16xf32>
      %rows = tensor.dim %fp, %c0 : tensor<?x16xf32>
      scf.yield %fp, %rows : tensor<?x16xf32>, index
    }
    return %res#0, %res#1 : tensor<?x16xf32>, index
  }
}

// -----

// The intermediate cast has a live user even though only one op reads its data.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @keep_marked_cast(
  // CHECK: %[[MID:.*]] = hivm.hir.vcast
  // CHECK: annotation.mark %[[MID]]
  // CHECK: hivm.hir.vcast {{.*}}ins(%[[MID]]
  func.func @keep_marked_cast(%src: tensor<16x16xi32>, %init: tensor<16x16xi32>,
      %mid: tensor<16x16xi16>, %out: tensor<16x16xi8>) -> tensor<16x16xi8> {
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xi32>) outs(%init : tensor<16x16xi32>) -> tensor<16x16xi32>
    %x = hivm.hir.vcast {enable_saturate = true}
        ins(%fp : tensor<16x16xi32>) outs(%mid : tensor<16x16xi16>) round_mode = <trunc> -> tensor<16x16xi16>
    annotation.mark %x {keep} : tensor<16x16xi16>
    %y = hivm.hir.vcast {enable_saturate = true}
        ins(%x : tensor<16x16xi16>) outs(%out : tensor<16x16xi8>) round_mode = <trunc> -> tensor<16x16xi8>
    return %y : tensor<16x16xi8>
  }
}

// -----

// Greedy folding can cancel inverse views and expose another direct consumer.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @keep_inplace_transpose(
  // CHECK: %[[FP:.*]] = hivm.hir.fixpipe {{.*}}pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>
  // CHECK: hivm.hir.vtranspose ins(%[[FP]] : tensor<16x16xf16>) outs(%[[FP]]
  func.func @keep_inplace_transpose(%src: tensor<16x16xf32>, %init: tensor<16x16xf32>,
      %half: tensor<256xf16>) -> tensor<16x16xf16> {
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %flat = tensor.collapse_shape %fp [[0, 1]] : tensor<16x16xf32> into tensor<256xf32>
    %cast = hivm.hir.vcast ins(%flat : tensor<256xf32>) outs(%half : tensor<256xf16>) -> tensor<256xf16>
    %m = tensor.expand_shape %cast [[0, 1]] output_shape [16, 16] : tensor<256xf16> into tensor<16x16xf16>
    %tr = hivm.hir.vtranspose ins(%m : tensor<16x16xf16>) outs(%m : tensor<16x16xf16>)
        permutation = [1, 0] -> tensor<16x16xf16>
    return %tr : tensor<16x16xf16>
  }

  // CHECK-LABEL: func.func @keep_relu_in_recurrence(
  // CHECK: scf.for
  // CHECK: %[[FP:.*]] = hivm.hir.fixpipe {{.*}}pre_relu = #hivm.fixpipe_pre_relu_mode<NORMAL_RELU>
  // CHECK: scf.yield %[[FP]]
  func.func @keep_relu_in_recurrence(%src: tensor<16x16xf32>, %init: tensor<16x16xf32>,
      %n: index) -> tensor<16x16xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%t = %src) -> tensor<16x16xf32> {
      %neg = arith.negf %t : tensor<16x16xf32>
      %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%neg : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
      %v = tensor.collapse_shape %fp [[0, 1]] : tensor<16x16xf32> into tensor<256xf32>
      %r = hivm.hir.vrelu ins(%v : tensor<256xf32>) outs(%v : tensor<256xf32>) -> tensor<256xf32>
      %back = tensor.expand_shape %r [[0, 1]] output_shape [16, 16] : tensor<256xf32> into tensor<16x16xf32>
      scf.yield %back : tensor<16x16xf32>
    }
    return %res : tensor<16x16xf32>
  }

  // A negative scale makes the order observable. ReLU(-2) = 0, -ReLU(2) = -2.
  // QUANT-LABEL: func.func @keep_relu_after_scale(
  // QUANT: hivm.hir.fixpipe {{.*}}pre_quant = #hivm.fixpipe_pre_quant_mode<QF322F16_PRE>
  // QUANT-NOT: pre_relu
  // QUANT: hivm.hir.vrelu
  func.func @keep_relu_after_scale(%src: tensor<16x16xf32>, %init: tensor<16x16xf32>,
      %half: tensor<256xf16>) -> tensor<256xf16> {
    %negative = arith.constant -1.0 : f32
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %flat = tensor.collapse_shape %fp [[0, 1]] : tensor<16x16xf32> into tensor<256xf32>
    %scaled = hivm.hir.vmul ins(%flat, %negative : tensor<256xf32>, f32)
        outs(%flat : tensor<256xf32>) -> tensor<256xf32>
    %cast = hivm.hir.vcast ins(%scaled : tensor<256xf32>) outs(%half : tensor<256xf16>) -> tensor<256xf16>
    %r = hivm.hir.vrelu ins(%cast : tensor<256xf16>) outs(%cast : tensor<256xf16>) -> tensor<256xf16>
    return %r : tensor<256xf16>
  }

  // QUANT-LABEL: func.func @keep_bound_output(
  // QUANT: %[[FP:.*]] = hivm.hir.fixpipe
  // QUANT: annotation.mark %[[FP]] keys = ["bind_buffer"]
  // QUANT: hivm.hir.store ins(%[[FP]] : tensor<16x16xf32>) outs(%arg2
  func.func @keep_bound_output(%src: tensor<16x16xf32>, %init: tensor<16x16xf32>,
      %dst: memref<16x16xf32>, %scale: f32) {
    %local = memref.alloc() : memref<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %y = hivm.hir.vmul ins(%fp, %scale : tensor<16x16xf32>, f32)
        outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    annotation.mark %y keys = ["bind_buffer"] values = [%local : memref<16x16xf32>] : tensor<16x16xf32>
    hivm.hir.store ins(%y : tensor<16x16xf32>) outs(%dst : memref<16x16xf32>)
    return
  }
}

// -----

// A trailing unit axis does not change the matrix permutation.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @expand_transpose_cast(
  // CHECK: %[[FP:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
  // CHECK-SAME: ins(%arg0 : tensor<128x64xf32>)
  // CHECK-SAME: -> tensor<64x128xf16>
  // CHECK-NEXT: %[[VIEW:.*]] = tensor.expand_shape %[[FP]] {{.*}} into tensor<64x128x1xf16>
  // CHECK-NEXT: return %[[VIEW]]
  func.func @expand_transpose_cast(%src: tensor<128x64xf32>) -> tensor<64x128x1xf16> {
    %init = tensor.empty() : tensor<128x64xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<128x64xf32>) outs(%init : tensor<128x64xf32>) -> tensor<128x64xf32>
    %view = tensor.expand_shape %fp [[0], [1, 2]] output_shape [128, 64, 1]
        : tensor<128x64xf32> into tensor<128x64x1xf32>
    %out = tensor.empty() : tensor<64x128x1xf32>
    %tr = hivm.hir.vtranspose ins(%view : tensor<128x64x1xf32>) outs(%out : tensor<64x128x1xf32>)
        permutation = [1, 0, 2] -> tensor<64x128x1xf32>
    %half = tensor.empty() : tensor<64x128x1xf16>
    %cast = hivm.hir.vcast ins(%tr : tensor<64x128x1xf32>)
        outs(%half : tensor<64x128x1xf16>) -> tensor<64x128x1xf16>
    return %cast : tensor<64x128x1xf16>
  }
}

// -----

// Both split axes have extent 8. Swapping their order changes the data.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @keep_reordered_columns(
  // CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
  // CHECK: %[[VIEW:.*]] = tensor.expand_shape
  // CHECK: hivm.hir.vtranspose ins(%[[VIEW]]
  func.func @keep_reordered_columns(%src: tensor<16x64xf32>) -> tensor<8x8x16xf32> {
    %init = tensor.empty() : tensor<16x64xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x64xf32>) outs(%init : tensor<16x64xf32>) -> tensor<16x64xf32>
    %view = tensor.expand_shape %fp [[0], [1, 2]] output_shape [16, 8, 8]
        : tensor<16x64xf32> into tensor<16x8x8xf32>
    %out = tensor.empty() : tensor<8x8x16xf32>
    %tr = hivm.hir.vtranspose ins(%view : tensor<16x8x8xf32>) outs(%out : tensor<8x8x16xf32>)
        permutation = [2, 1, 0] -> tensor<8x8x16xf32>
    return %tr : tensor<8x8x16xf32>
  }
}

// -----

// Cancelling the two views after the cast exposes a transpose. The L0C
// slice uses the inverse permutation even when the matrix is square.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @reshape_cast_transpose_slice(
  // CHECK: %[[SLICE:.*]] = tensor.extract_slice %arg0[8, 0] [8, 8] [1, 1]
  // CHECK: hivm.hir.fixpipe {{.*}}dma_mode = #hivm.dma_mode<nz2dn>
  // CHECK-SAME: pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>
  // CHECK-SAME: ins(%[[SLICE]] : tensor<8x8xf32>)
  // CHECK-SAME: -> tensor<8x8xf16>
  func.func @reshape_cast_transpose_slice(%src: tensor<16x16xf32>) -> tensor<8x8xf16> {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %flat = tensor.collapse_shape %fp [[0, 1]] : tensor<16x16xf32> into tensor<256xf32>
    %out = tensor.empty() : tensor<256xf16>
    %cast = hivm.hir.vcast ins(%flat : tensor<256xf32>) outs(%out : tensor<256xf16>) -> tensor<256xf16>
    %view = tensor.expand_shape %cast [[0, 1]] output_shape [16, 16] : tensor<256xf16> into tensor<16x16xf16>
    %dst = tensor.empty() : tensor<16x16xf16>
    %tr = hivm.hir.vtranspose ins(%view : tensor<16x16xf16>) outs(%dst : tensor<16x16xf16>)
        permutation = [1, 0] -> tensor<16x16xf16>
    %slice = tensor.extract_slice %tr[0, 8] [8, 8] [1, 1] : tensor<16x16xf16> to tensor<8x8xf16>
    return %slice : tensor<8x8xf16>
  }
}

// -----

// Dynamic slice sizes remain in destination order on the Fixpipe init.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @nz2dn_rectangular_slice(
  // CHECK: %[[SLICE:.*]] = tensor.extract_slice %arg0[%arg1, 0] [16, %arg2] [1, 1]
  // CHECK-SAME: to tensor<16x?xf32>
  // CHECK-NEXT: %[[INIT:.*]] = tensor.empty(%arg2) : tensor<?x16xf32>
  // CHECK-NEXT: %[[FP:.*]] = hivm.hir.fixpipe {{.*}}dma_mode = #hivm.dma_mode<nz2dn>
  // CHECK-SAME: ins(%[[SLICE]] : tensor<16x?xf32>) outs(%[[INIT]] : tensor<?x16xf32>)
  // CHECK-NEXT: return %[[FP]]
  func.func @nz2dn_rectangular_slice(%src: tensor<64x32xf32>, %offset: index, %rows: index)
      -> tensor<?x16xf32> {
    %init = tensor.empty() : tensor<32x64xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>}
        ins(%src : tensor<64x32xf32>) outs(%init : tensor<32x64xf32>) -> tensor<32x64xf32>
    %slice = tensor.extract_slice %fp[0, %offset] [%rows, 16] [1, 1]
        : tensor<32x64xf32> to tensor<?x16xf32>
    return %slice : tensor<?x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @keep_strided_nz2dn_slice(
  // CHECK: %[[FP:.*]] = hivm.hir.fixpipe {{.*}}dma_mode = #hivm.dma_mode<nz2dn>
  // CHECK-NEXT: %[[SLICE:.*]] = tensor.extract_slice %[[FP]][0, 0] [8, 8] [2, 1]
  // CHECK-NEXT: return %[[SLICE]]
  func.func @keep_strided_nz2dn_slice(%src: tensor<16x16xf32>) -> tensor<8x8xf32> {
    %init = tensor.empty() : tensor<16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>}
        ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    %slice = tensor.extract_slice %fp[0, 0] [8, 8] [2, 1]
        : tensor<16x16xf32> to tensor<8x8xf32>
    return %slice : tensor<8x8xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // The cast's debug use must outlive the store rewrite.
  // CHECK-LABEL: func.func @fallback_cast_print(
  // CHECK: %[[RES:.*]] = scf.if
  // CHECK: } {fallback_not_exec}
  // CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%[[RES]]
  // CHECK-NEXT: hivm.hir.debug {{.*}} %[[CAST]] : tensor<16x16xf16>
  // CHECK-NEXT: hivm.hir.store ins(%[[CAST]]
  func.func @fallback_cast_print(%cond: i1, %src: tensor<16x16xf32>, %other: tensor<16x16xf32>,
      %gm: memref<16x16xf16>) {
    %v = scf.if %cond -> (tensor<16x16xf32>) {
      scf.yield %other : tensor<16x16xf32>
    } else {
      %init = tensor.empty() : tensor<16x16xf32>
      %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %fp : tensor<16x16xf32>
    } {fallback_not_exec}
    %out = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast ins(%v : tensor<16x16xf32>)
        outs(%out : tensor<16x16xf16>) -> tensor<16x16xf16>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = "cast"} %cast : tensor<16x16xf16>
    hivm.hir.store ins(%cast : tensor<16x16xf16>) outs(%gm : memref<16x16xf16>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // The replayed cast and transpose use dynamic inits that dominate the if.
  // CHECK-LABEL: func.func @fallback_cast_dynamic_transpose(
  // CHECK-DAG: %[[CAST_INIT:.*]] = tensor.empty(%arg4) : tensor<?x16xf16>
  // CHECK-DAG: %[[TRANSPOSE_INIT:.*]] = tensor.empty(%arg4) : tensor<16x?xf16>
  // CHECK: scf.if %arg0 {
  // CHECK: hivm.hir.vcast {{.*}}outs(%[[CAST_INIT]]
  // CHECK: hivm.hir.vtranspose {{.*}}outs(%[[TRANSPOSE_INIT]]
  // CHECK: hivm.hir.store
  // CHECK: } else {
  // CHECK: hivm.hir.fixpipe {{.*}}pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>
  // CHECK: } {fallback_not_exec}
  func.func @fallback_cast_dynamic_transpose(%cond: i1, %src: tensor<?x16xf32>, %other: tensor<?x16xf32>,
      %gm: memref<16x?xf16>, %rows: index) {
    %v = scf.if %cond -> (tensor<?x16xf32>) {
      scf.yield %other : tensor<?x16xf32>
    } else {
      %init = tensor.empty(%rows) : tensor<?x16xf32>
      %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%src : tensor<?x16xf32>) outs(%init : tensor<?x16xf32>) -> tensor<?x16xf32>
      scf.yield %fp : tensor<?x16xf32>
    } {fallback_not_exec}
    %out = tensor.empty(%rows) : tensor<?x16xf16>
    %cast = hivm.hir.vcast ins(%v : tensor<?x16xf32>)
        outs(%out : tensor<?x16xf16>) -> tensor<?x16xf16>
    %tdst = tensor.empty(%rows) : tensor<16x?xf16>
    %transposed = hivm.hir.vtranspose ins(%cast : tensor<?x16xf16>) outs(%tdst : tensor<16x?xf16>) permutation = [1, 0] -> tensor<16x?xf16>
    hivm.hir.store ins(%transposed : tensor<16x?xf16>) outs(%gm : memref<16x?xf16>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // A live shape query requires the original if result.
  // CHECK-LABEL: func.func @fallback_ifdim(
  // CHECK: %[[RES:.*]] = scf.if
  // CHECK: } {fallback_not_exec}
  // CHECK: %[[SIZE:.*]] = tensor.dim %[[RES]]
  // CHECK: return %[[SIZE]] : index
  func.func @fallback_ifdim(%cond: i1, %src: tensor<?x16xf32>, %other: tensor<?x16xf32>,
      %gm: memref<?x16xf16>, %rows: index) -> index {
    %v = scf.if %cond -> (tensor<?x16xf32>) {
      scf.yield %other : tensor<?x16xf32>
    } else {
      %init = tensor.empty(%rows) : tensor<?x16xf32>
      %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%src : tensor<?x16xf32>) outs(%init : tensor<?x16xf32>) -> tensor<?x16xf32>
      scf.yield %fp : tensor<?x16xf32>
    } {fallback_not_exec}
    %c0 = arith.constant 0 : index
    %size = tensor.dim %v, %c0 : tensor<?x16xf32>
    %out = tensor.empty(%rows) : tensor<?x16xf16>
    %cast = hivm.hir.vcast ins(%v : tensor<?x16xf32>)
        outs(%out : tensor<?x16xf16>) -> tensor<?x16xf16>
    hivm.hir.store ins(%cast : tensor<?x16xf16>) outs(%gm : memref<?x16xf16>)
    return %size : index
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // The print must remain conditional.
  // CHECK-LABEL: func.func @fallback_nested(
  // CHECK: %[[RES:.*]] = scf.if
  // CHECK: } {fallback_not_exec}
  // CHECK: scf.if %arg0 {
  // CHECK-NEXT: hivm.hir.debug {{.*}} %[[RES]] : tensor<16x16xf32>
  func.func @fallback_nested(%cond: i1, %src: tensor<16x16xf32>, %other: tensor<16x16xf32>,
      %gm: memref<16x16xf16>) {
    %v = scf.if %cond -> (tensor<16x16xf32>) {
      scf.yield %other : tensor<16x16xf32>
    } else {
      %init = tensor.empty() : tensor<16x16xf32>
      %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %fp : tensor<16x16xf32>
    } {fallback_not_exec}
    %out = tensor.empty() : tensor<16x16xf16>
    %cast = hivm.hir.vcast ins(%v : tensor<16x16xf32>)
        outs(%out : tensor<16x16xf16>) -> tensor<16x16xf16>
    scf.if %cond {
      hivm.hir.debug {debugtype = "print", hex = false, prefix = "merged"} %v : tensor<16x16xf32>
    }
    hivm.hir.store ins(%cast : tensor<16x16xf16>) outs(%gm : memref<16x16xf16>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @fallback_store_order(
  // CHECK: %[[RES:.*]] = scf.if
  // CHECK: } {fallback_not_exec}
  // CHECK-NEXT: hivm.hir.store ins(%arg2 : tensor<16x16xf32>) outs(%arg3
  // CHECK-NEXT: hivm.hir.store ins(%[[RES]] : tensor<16x16xf32>) outs(%arg3
  func.func @fallback_store_order(%cond: i1, %src: tensor<16x16xf32>,
      %other: tensor<16x16xf32>, %gm: memref<16x16xf32>) {
    %v = scf.if %cond -> (tensor<16x16xf32>) {
      scf.yield %other : tensor<16x16xf32>
    } else {
      %init = tensor.empty() : tensor<16x16xf32>
      %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %fp : tensor<16x16xf32>
    } {fallback_not_exec}
    hivm.hir.store ins(%other : tensor<16x16xf32>) outs(%gm : memref<16x16xf32>)
    hivm.hir.store ins(%v : tensor<16x16xf32>) outs(%gm : memref<16x16xf32>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @fallback_load_order(
  // CHECK: %[[RES:.*]] = scf.if
  // CHECK: } {fallback_not_exec}
  // CHECK: %[[OLD:.*]] = memref.load %arg3
  // CHECK-NEXT: hivm.hir.store ins(%[[RES]] : tensor<16x16xf32>) outs(%arg3
  // CHECK: return %[[OLD]] : f32
  func.func @fallback_load_order(%cond: i1, %src: tensor<16x16xf32>,
      %other: tensor<16x16xf32>, %gm: memref<16x16xf32>) -> f32 {
    %v = scf.if %cond -> (tensor<16x16xf32>) {
      scf.yield %other : tensor<16x16xf32>
    } else {
      %init = tensor.empty() : tensor<16x16xf32>
      %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %fp : tensor<16x16xf32>
    } {fallback_not_exec}
    %c0 = arith.constant 0 : index
    %old = memref.load %gm[%c0, %c0] : memref<16x16xf32>
    hivm.hir.store ins(%v : tensor<16x16xf32>) outs(%gm : memref<16x16xf32>)
    return %old : f32
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @fallback_print_order(
  // CHECK: scf.if %arg0 {
  // CHECK: hivm.hir.debug {{.*}}prefix = "first"
  // CHECK-NEXT: hivm.hir.debug {{.*}}prefix = "second"
  // CHECK-NEXT: hivm.hir.store
  // CHECK: } else {
  // CHECK: hivm.hir.debug {{.*}}prefix = "first"
  // CHECK-NEXT: hivm.hir.debug {{.*}}prefix = "second"
  // CHECK-NEXT: hivm.hir.fixpipe {{.*}}outs(%arg3
  func.func @fallback_print_order(%cond: i1, %src: tensor<16x16xf32>,
      %other: tensor<16x16xf32>, %gm: memref<16x16xf32>) {
    %v = scf.if %cond -> (tensor<16x16xf32>) {
      scf.yield %other : tensor<16x16xf32>
    } else {
      %init = tensor.empty() : tensor<16x16xf32>
      %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %fp : tensor<16x16xf32>
    } {fallback_not_exec}
    hivm.hir.debug {debugtype = "print", hex = false, prefix = "first"} %v : tensor<16x16xf32>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = "second"} %v : tensor<16x16xf32>
    hivm.hir.store ins(%v : tensor<16x16xf32>) outs(%gm : memref<16x16xf32>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @fallback_late_print(
  // CHECK: %[[RES:.*]] = scf.if
  // CHECK: } {fallback_not_exec}
  // CHECK-NEXT: hivm.hir.store ins(%[[RES]] : tensor<16x16xf32>) outs(%arg3
  // CHECK-NEXT: hivm.hir.debug {{.*}} %[[RES]] : tensor<16x16xf32>
  func.func @fallback_late_print(%cond: i1, %src: tensor<16x16xf32>,
      %other: tensor<16x16xf32>, %gm: memref<16x16xf32>) {
    %v = scf.if %cond -> (tensor<16x16xf32>) {
      scf.yield %other : tensor<16x16xf32>
    } else {
      %init = tensor.empty() : tensor<16x16xf32>
      %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %fp : tensor<16x16xf32>
    } {fallback_not_exec}
    hivm.hir.store ins(%v : tensor<16x16xf32>) outs(%gm : memref<16x16xf32>)
    hivm.hir.debug {debugtype = "print", hex = false, prefix = "after"} %v : tensor<16x16xf32>
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @fallback_captured_dst(
  // CHECK: %[[RES:.*]] = scf.if
  // CHECK: } {fallback_not_exec}
  // CHECK: %[[SUB:.*]] = memref.subview
  // CHECK: %[[DST:.*]] = scf.if
  // CHECK: scf.yield %[[SUB]]
  // CHECK: hivm.hir.store ins(%[[RES]] {{.*}}outs(%[[DST]]
  func.func @fallback_captured_dst(%cond: i1, %src: tensor<16x16xf32>,
      %other: tensor<16x16xf32>, %buf: memref<32x16xf32>, %row: index,
      %pick: i1, %alt: memref<16x16xf32, strided<[16, 1], offset: ?>>) {
    %v = scf.if %cond -> (tensor<16x16xf32>) {
      scf.yield %other : tensor<16x16xf32>
    } else {
      %init = tensor.empty() : tensor<16x16xf32>
      %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%src : tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %fp : tensor<16x16xf32>
    } {fallback_not_exec}
    %sub = memref.subview %buf[%row, 0] [16, 16] [1, 1]
        : memref<32x16xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
    %dst = scf.if %pick -> (memref<16x16xf32, strided<[16, 1], offset: ?>>) {
      scf.yield %sub : memref<16x16xf32, strided<[16, 1], offset: ?>>
    } else {
      scf.yield %alt : memref<16x16xf32, strided<[16, 1], offset: ?>>
    }
    hivm.hir.store ins(%v : tensor<16x16xf32>) outs(%dst : memref<16x16xf32, strided<[16, 1], offset: ?>>)
    return
  }
}

// -----

// A pre-quant mode cannot implement a transpose on the second cast.
// CHECK-LABEL: func.func @keep_transpose_in_cast_chain
// CHECK: hivm.hir.fixpipe
// CHECK: hivm.hir.vcast
// CHECK: hivm.hir.vcast {{.*}} transpose = [1, 0]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @keep_transpose_in_cast_chain(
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
        round_mode = <trunc> transpose = [1, 0] -> tensor<16x16xi8>
    hivm.hir.store ins(%cast_i8 : tensor<16x16xi8>)
        outs(%store_dst : memref<16x16xi8, strided<[16, 1]>>)
    return
  }
}

// -----

// A pre-quant mode cannot implement a broadcast on the second cast.
// CHECK-LABEL: func.func @keep_broadcast_in_cast_chain
// CHECK: hivm.hir.fixpipe
// CHECK: hivm.hir.vcast
// CHECK: hivm.hir.vcast {{.*}} broadcast = [1]
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @keep_broadcast_in_cast_chain(
      %mmad_res: tensor<16x1xi32>,
      %fixpipe_dst: tensor<16x1xi32>,
      %cast_i16_dst: tensor<16x1xi16>,
      %cast_i8_dst: tensor<16x16xi8>,
      %store_dst: memref<16x16xi8, strided<[16, 1]>>) {
    %fixpipe = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%mmad_res : tensor<16x1xi32>) outs(%fixpipe_dst : tensor<16x1xi32>)
        -> tensor<16x1xi32>
    %cast_i16 = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = true,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%fixpipe : tensor<16x1xi32>) outs(%cast_i16_dst : tensor<16x1xi16>)
        round_mode = <trunc> -> tensor<16x1xi16>
    %cast_i8 = hivm.hir.vcast {
        enable_overflow = true, enable_saturate = true,
        hivm.unsigned_mode = #hivm.unsigned_mode<si2si>}
        ins(%cast_i16 : tensor<16x1xi16>) outs(%cast_i8_dst : tensor<16x16xi8>)
        round_mode = <trunc> broadcast = [1] -> tensor<16x16xi8>
    hivm.hir.store ins(%cast_i8 : tensor<16x16xi8>)
        outs(%store_dst : memref<16x16xi8, strided<[16, 1]>>)
    return
  }
}
