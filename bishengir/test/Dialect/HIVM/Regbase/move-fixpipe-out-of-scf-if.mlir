// RUN: bishengir-opt -hivm-inline-fixpipe %s -split-input-file | FileCheck %s

// Hoist matching fixpipes in both branches into one fixpipe after the scf.if.
// The different branch sources become the scf.if result. The destination is
// recreated outside the branches to avoid capturing a branch-local value.
//
// CHECK-LABEL: func.func @move_fixpipe_out_of_scf_if
// CHECK: %[[IF:.*]] = scf.if %arg0
// CHECK-NOT: hivm.hir.fixpipe
// CHECK: scf.yield %arg1 : tensor<16x16xf32>
// CHECK: } else {
// CHECK-NOT: hivm.hir.fixpipe
// CHECK: scf.yield %arg2 : tensor<16x16xf32>
// CHECK: }
// CHECK: %[[DST:.*]] = tensor.empty() {address_space = #hivm.address_space<ub>}
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%[[IF]] : tensor<16x16xf32>) outs(%[[DST]] : tensor<16x16xf32>) -> tensor<16x16xf32>
// CHECK: return %[[FIX]]
func.func @move_fixpipe_out_of_scf_if(%cond: i1, %then_src: tensor<16x16xf32>, %else_src: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %res = scf.if %cond -> (tensor<16x16xf32>) {
    %then_dst = tensor.empty() {address_space = #hivm.address_space<ub>} : tensor<16x16xf32>
    %then_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%then_src : tensor<16x16xf32>) outs(%then_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %then_fix : tensor<16x16xf32>
  } else {
    %else_dst = tensor.empty() {address_space = #hivm.address_space<ub>} : tensor<16x16xf32>
    %else_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%else_src : tensor<16x16xf32>) outs(%else_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %else_fix : tensor<16x16xf32>
  }
  return %res : tensor<16x16xf32>
}

// -----

// Hoist only the matching result of a multi-result scf.if.
//
// CHECK-LABEL: func.func @move_fixpipe_out_of_multi_result_scf_if
// CHECK: %[[IF:.*]]:2 = scf.if %arg0
// CHECK: scf.yield %arg1, %arg3
// CHECK: } else {
// CHECK: scf.yield %arg2, %arg3
// CHECK-NOT: hivm.hir.fixpipe
// CHECK: %[[DST:.*]] = tensor.empty()
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%[[IF]]#0
// CHECK: return %[[FIX]], %[[IF]]#1
func.func @move_fixpipe_out_of_multi_result_scf_if(%cond: i1, %then_src: tensor<16x16xf32>, %else_src: tensor<16x16xf32>, %other: tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>) {
  %res, %other_res = scf.if %cond -> (tensor<16x16xf32>, tensor<16x16xf32>) {
    %then_dst = tensor.empty() : tensor<16x16xf32>
    %then_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%then_src : tensor<16x16xf32>) outs(%then_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %then_fix, %other : tensor<16x16xf32>, tensor<16x16xf32>
  } else {
    %else_dst = tensor.empty() : tensor<16x16xf32>
    %else_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%else_src : tensor<16x16xf32>) outs(%else_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %else_fix, %other : tensor<16x16xf32>, tensor<16x16xf32>
  }
  return %res, %other_res : tensor<16x16xf32>, tensor<16x16xf32>
}

// -----

// Matching type-converting fixpipes can be hoisted: the scf.if result adopts
// the common source type and the hoisted fixpipe performs the conversion.
//
// CHECK-LABEL: func.func @move_type_converting_fixpipes
// CHECK: %[[IF:.*]] = scf.if %arg0
// CHECK-NOT: hivm.hir.fixpipe
// CHECK: scf.yield %arg1 : tensor<16x16xi32>
// CHECK: } else {
// CHECK-NOT: hivm.hir.fixpipe
// CHECK: scf.yield %arg2 : tensor<16x16xi32>
// CHECK: }
// CHECK: %[[DST:.*]] = tensor.empty() : tensor<16x16xf16>
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%[[IF]] : tensor<16x16xi32>) outs(%[[DST]] : tensor<16x16xf16>) -> tensor<16x16xf16>
// CHECK: return %[[FIX]]
func.func @move_type_converting_fixpipes(%cond: i1, %src0: tensor<16x16xi32>, %src1: tensor<16x16xi32>) -> tensor<16x16xf16> {
  %res = scf.if %cond -> (tensor<16x16xf16>) {
    %then_dst = tensor.empty() : tensor<16x16xf16>
    %then_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src0 : tensor<16x16xi32>) outs(%then_dst : tensor<16x16xf16>)
        -> tensor<16x16xf16>
    scf.yield %then_fix : tensor<16x16xf16>
  } else {
    %else_dst = tensor.empty() : tensor<16x16xf16>
    %else_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src1 : tensor<16x16xi32>) outs(%else_dst : tensor<16x16xf16>)
        -> tensor<16x16xf16>
    scf.yield %else_fix : tensor<16x16xf16>
  }
  return %res : tensor<16x16xf16>
}

// -----

// Different quant scales must not be merged.
//
// CHECK-LABEL: func.func @keep_fixpipes_with_different_quant_scales
// CHECK: scf.if
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: quant_scale = %arg3 : f32
// CHECK: scf.yield
// CHECK: } else {
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: quant_scale = %arg4 : f32
// CHECK: scf.yield
// CHECK-NOT: hivm.hir.fixpipe
func.func @keep_fixpipes_with_different_quant_scales(%cond: i1, %src0: tensor<16x16xf32>, %src1: tensor<16x16xf32>, %then_scale: f32, %else_scale: f32) -> tensor<16x16xf32> {
  %res = scf.if %cond -> (tensor<16x16xf32>) {
    %then_dst = tensor.empty() : tensor<16x16xf32>
    %then_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src0 : tensor<16x16xf32>) outs(%then_dst : tensor<16x16xf32>)
        quant_scale = %then_scale : f32 -> tensor<16x16xf32>
    scf.yield %then_fix : tensor<16x16xf32>
  } else {
    %else_dst = tensor.empty() : tensor<16x16xf32>
    %else_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src1 : tensor<16x16xf32>) outs(%else_dst : tensor<16x16xf32>)
        quant_scale = %else_scale : f32 -> tensor<16x16xf32>
    scf.yield %else_fix : tensor<16x16xf32>
  }
  return %res : tensor<16x16xf32>
}

// -----

// Different unit-flag conditions must not be merged.
//
// CHECK-LABEL: func.func @keep_fixpipes_with_different_unit_conditions
// CHECK: scf.if
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: unit_flag_cond(%arg3)
// CHECK: scf.yield
// CHECK: } else {
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: unit_flag_cond(%arg4)
// CHECK: scf.yield
// CHECK-NOT: hivm.hir.fixpipe
func.func @keep_fixpipes_with_different_unit_conditions(%cond: i1, %src0: tensor<16x16xf32>, %src1: tensor<16x16xf32>, %then_cond: i1, %else_cond: i1) -> tensor<16x16xf32> {
  %res = scf.if %cond -> (tensor<16x16xf32>) {
    %then_dst = tensor.empty() : tensor<16x16xf32>
    %then_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src0 : tensor<16x16xf32>) outs(%then_dst : tensor<16x16xf32>)
        unit_flag_mode([#hivm.unit_flag<ENABLED_WITH_UPDATE>])
        unit_flag_cond(%then_cond) -> tensor<16x16xf32>
    scf.yield %then_fix : tensor<16x16xf32>
  } else {
    %else_dst = tensor.empty() : tensor<16x16xf32>
    %else_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src1 : tensor<16x16xf32>) outs(%else_dst : tensor<16x16xf32>)
        unit_flag_mode([#hivm.unit_flag<ENABLED_WITH_UPDATE>])
        unit_flag_cond(%else_cond) -> tensor<16x16xf32>
    scf.yield %else_fix : tensor<16x16xf32>
  }
  return %res : tensor<16x16xf32>
}

// -----

// The branches write different incoming buffers. Hoisting would keep only the
// then buffer, so the fixpipes stay.
//
// CHECK-LABEL: func.func @keep_fixpipe_with_buffer_destination
// CHECK: scf.if
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: outs(%arg3
// CHECK: scf.yield
// CHECK: } else {
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: outs(%arg4
// CHECK: scf.yield
// CHECK-NOT: hivm.hir.fixpipe
func.func @keep_fixpipe_with_buffer_destination(%cond: i1, %src0: tensor<16x16xf32>, %src1: tensor<16x16xf32>, %then_dst: tensor<16x16xf32>, %else_dst: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %res = scf.if %cond -> (tensor<16x16xf32>) {
    %then_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src0 : tensor<16x16xf32>) outs(%then_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %then_fix : tensor<16x16xf32>
  } else {
    %else_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src1 : tensor<16x16xf32>) outs(%else_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %else_fix : tensor<16x16xf32>
  }
  return %res : tensor<16x16xf32>
}

// -----

// Different sources may be merged, but differing fixpipe modes must not.
//
// CHECK-LABEL: func.func @keep_fixpipes_with_different_modes
// CHECK: scf.if
// CHECK: hivm.hir.fixpipe
// CHECK: scf.yield
// CHECK: } else {
// CHECK: hivm.hir.fixpipe
// CHECK: scf.yield
// CHECK-NOT: hivm.hir.fixpipe
func.func @keep_fixpipes_with_different_modes(%cond: i1, %src0: tensor<16x16xf32>, %src1: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %res = scf.if %cond -> (tensor<16x16xf32>) {
    %then_dst = tensor.empty() : tensor<16x16xf32>
    %then_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src0 : tensor<16x16xf32>) outs(%then_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %then_fix : tensor<16x16xf32>
  } else {
    %else_dst = tensor.empty() : tensor<16x16xf32>
    %else_fix = hivm.hir.fixpipe {channel_split = true, dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src1 : tensor<16x16xf32>) outs(%else_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %else_fix : tensor<16x16xf32>
  }
  return %res : tensor<16x16xf32>
}

// -----

// A destination defined before the scf.if already dominates the hoisted
// fixpipe. Moving it would place the definition after tensor.dim.
//
// CHECK-LABEL: func.func @keep_dst_defined_before_if
// CHECK: %[[DST:.*]] = tensor.empty()
// CHECK: scf.if
// CHECK-NOT: tensor.empty
// CHECK: scf.yield
// CHECK: } else {
// CHECK: scf.yield
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: outs(%[[DST]]
func.func @keep_dst_defined_before_if(%cond: i1, %src0: tensor<16x16xf32>, %src1: tensor<16x16xf32>) -> (tensor<16x16xf32>, index) {
  %dst = tensor.empty() : tensor<16x16xf32>
  %c0 = arith.constant 0 : index
  %dim = tensor.dim %dst, %c0 : tensor<16x16xf32>
  %res = scf.if %cond -> (tensor<16x16xf32>) {
    %then_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src0 : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %then_fix : tensor<16x16xf32>
  } else {
    %else_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src1 : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %else_fix : tensor<16x16xf32>
  }
  return %res, %dim : tensor<16x16xf32>, index
}

// -----

// Two fixpipes in the then branch share one scratch buffer. Moving that
// buffer out would leave the other fixpipe using a value defined after it.
//
// CHECK-LABEL: func.func @keep_shared_branch_destination
// CHECK: scf.if
// CHECK: %[[DST:.*]] = tensor.empty()
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: outs(%[[DST]]
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: outs(%[[DST]]
// CHECK: scf.yield
// CHECK: } else {
// CHECK: hivm.hir.fixpipe
// CHECK: scf.yield
// CHECK-NOT: hivm.hir.fixpipe
func.func @keep_shared_branch_destination(%cond: i1, %src0: tensor<16x16xf32>, %src1: tensor<16x16xf32>, %src2: tensor<16x16xf32>, %src3: tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<16x16xf32>) {
  %res, %extra = scf.if %cond -> (tensor<16x16xf32>, tensor<16x16xf32>) {
    %shared = tensor.empty() : tensor<16x16xf32>
    %then_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src0 : tensor<16x16xf32>) outs(%shared : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    %then_extra = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src2 : tensor<16x16xf32>) outs(%shared : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %then_fix, %then_extra : tensor<16x16xf32>, tensor<16x16xf32>
  } else {
    %else_dst = tensor.empty() : tensor<16x16xf32>
    %else_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src1 : tensor<16x16xf32>) outs(%else_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    %else_extra_dst = tensor.empty() : tensor<16x16xf32>
    %else_extra = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src3 : tensor<16x16xf32>) outs(%else_extra_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %else_fix, %else_extra : tensor<16x16xf32>, tensor<16x16xf32>
  }
  return %res, %extra : tensor<16x16xf32>, tensor<16x16xf32>
}

// -----

// The dynamic sizes are defined in the branch, so the destination cannot be
// moved out from under them. memref.load is not hoisted by region simplification.
//
// CHECK-LABEL: func.func @keep_branch_local_dynamic_dst
// CHECK: scf.if
// CHECK: memref.load
// CHECK: tensor.empty
// CHECK: hivm.hir.fixpipe
// CHECK: scf.yield
// CHECK: } else {
// CHECK: hivm.hir.fixpipe
// CHECK: scf.yield
// CHECK-NOT: hivm.hir.fixpipe
func.func @keep_branch_local_dynamic_dst(%cond: i1, %src0: tensor<?x16xf32>, %src1: tensor<?x16xf32>, %sizes: memref<index>) -> tensor<?x16xf32> {
  %res = scf.if %cond -> (tensor<?x16xf32>) {
    %d = memref.load %sizes[] : memref<index>
    %then_dst = tensor.empty(%d) : tensor<?x16xf32>
    %then_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src0 : tensor<?x16xf32>) outs(%then_dst : tensor<?x16xf32>)
        -> tensor<?x16xf32>
    scf.yield %then_fix : tensor<?x16xf32>
  } else {
    %d = memref.load %sizes[] : memref<index>
    %else_dst = tensor.empty(%d) : tensor<?x16xf32>
    %else_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src1 : tensor<?x16xf32>) outs(%else_dst : tensor<?x16xf32>)
        -> tensor<?x16xf32>
    scf.yield %else_fix : tensor<?x16xf32>
  }
  return %res : tensor<?x16xf32>
}

// -----

// Dynamic sizes that already dominate the if travel with the branch-local
// tensor.empty. The destination op is not required to be a static empty.
//
// CHECK-LABEL: func.func @move_dynamic_dst_whose_sizes_dominate
// CHECK: %[[D0:.*]] = tensor.dim
// CHECK: %[[D1:.*]] = tensor.dim
// CHECK: scf.if
// CHECK-NOT: tensor.empty
// CHECK: scf.yield
// CHECK: } else {
// CHECK: scf.yield
// CHECK: %[[DST:.*]] = tensor.empty(%[[D0]], %[[D1]])
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: outs(%[[DST]]
func.func @move_dynamic_dst_whose_sizes_dominate(%cond: i1, %src0: tensor<?x?xf32>, %src1: tensor<?x?xf32>) -> tensor<?x?xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d0 = tensor.dim %src0, %c0 : tensor<?x?xf32>
  %d1 = tensor.dim %src0, %c1 : tensor<?x?xf32>
  %res = scf.if %cond -> (tensor<?x?xf32>) {
    %then_dst = tensor.empty(%d0, %d1) : tensor<?x?xf32>
    %then_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src0 : tensor<?x?xf32>) outs(%then_dst : tensor<?x?xf32>)
        -> tensor<?x?xf32>
    scf.yield %then_fix : tensor<?x?xf32>
  } else {
    %else_dst = tensor.empty(%d0, %d1) : tensor<?x?xf32>
    %else_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src1 : tensor<?x?xf32>) outs(%else_dst : tensor<?x?xf32>)
        -> tensor<?x?xf32>
    scf.yield %else_fix : tensor<?x?xf32>
  }
  return %res : tensor<?x?xf32>
}

// -----

// Same tensor type, different dynamic sizes. Hoisting would keep the then
// empty and the else path would write an extent taken from the other branch.
//
// CHECK-LABEL: func.func @keep_fixpipe_with_different_dynamic_sizes
// CHECK: scf.if
// CHECK: tensor.empty(%arg3)
// CHECK: hivm.hir.fixpipe
// CHECK: scf.yield
// CHECK: } else {
// CHECK: tensor.empty(%arg4)
// CHECK: hivm.hir.fixpipe
// CHECK: scf.yield
// CHECK-NOT: hivm.hir.fixpipe
func.func @keep_fixpipe_with_different_dynamic_sizes(%cond: i1, %src0: tensor<?x16xf32>, %src1: tensor<?x16xf32>, %d0: index, %d1: index) -> tensor<?x16xf32> {
  %res = scf.if %cond -> (tensor<?x16xf32>) {
    %then_dst = tensor.empty(%d0) : tensor<?x16xf32>
    %then_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src0 : tensor<?x16xf32>) outs(%then_dst : tensor<?x16xf32>)
        -> tensor<?x16xf32>
    scf.yield %then_fix : tensor<?x16xf32>
  } else {
    %else_dst = tensor.empty(%d1) : tensor<?x16xf32>
    %else_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src1 : tensor<?x16xf32>) outs(%else_dst : tensor<?x16xf32>)
        -> tensor<?x16xf32>
    scf.yield %else_fix : tensor<?x16xf32>
  }
  return %res : tensor<?x16xf32>
}

// -----

// Same shape, different address spaces. The hoisted fixpipe would keep the
// then buffer and drop the else space.
//
// CHECK-LABEL: func.func @keep_fixpipe_with_different_empty_attrs
// CHECK: tensor.empty() {address_space = #hivm.address_space<ub>}
// CHECK: hivm.hir.fixpipe
// CHECK: scf.yield
// CHECK: } else {
// CHECK: tensor.empty() {address_space = #hivm.address_space<cbuf>}
// CHECK: hivm.hir.fixpipe
// CHECK: scf.yield
// CHECK-NOT: hivm.hir.fixpipe
func.func @keep_fixpipe_with_different_empty_attrs(%cond: i1, %src0: tensor<16x16xf32>, %src1: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %res = scf.if %cond -> (tensor<16x16xf32>) {
    %then_dst = tensor.empty() {address_space = #hivm.address_space<ub>} : tensor<16x16xf32>
    %then_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src0 : tensor<16x16xf32>) outs(%then_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %then_fix : tensor<16x16xf32>
  } else {
    %else_dst = tensor.empty() {address_space = #hivm.address_space<cbuf>} : tensor<16x16xf32>
    %else_fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%src1 : tensor<16x16xf32>) outs(%else_dst : tensor<16x16xf32>)
        -> tensor<16x16xf32>
    scf.yield %else_fix : tensor<16x16xf32>
  }
  return %res : tensor<16x16xf32>
}
