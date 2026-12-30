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
  func.func @inline_quant_scale_fixpipe_vmul_store(
      %arg0: tensor<?x64xf32>, %arg1: tensor<?x64xf32>,
      %arg2: f32, %arg3: tensor<?x64xf32>,
      %arg4: memref<?x64xf32, strided<[256, 1], offset: ?>>) {
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%arg0 : tensor<?x64xf32>) outs(%arg1 : tensor<?x64xf32>)
        -> tensor<?x64xf32>
    %1 = hivm.hir.vmul ins(%0, %arg2 : tensor<?x64xf32>, f32)
        outs(%arg3 : tensor<?x64xf32>) -> tensor<?x64xf32>
    hivm.hir.store ins(%1 : tensor<?x64xf32>)
        outs(%arg4 : memref<?x64xf32, strided<[256, 1], offset: ?>>)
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
