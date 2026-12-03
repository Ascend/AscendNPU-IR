// RUN: bishengir-opt %s -split-input-file -hivm-prefetch-mmad-inputs | FileCheck %s
// RUN: bishengir-opt %s -split-input-file -hivm-prefetch-mmad-inputs -hivm-prefetch-mmad-inputs | FileCheck %s

// The non-transpose preparation chain moves ahead of independent postprocessing.
// CHECK-LABEL: func.func @independent(
// CHECK: hivm.hir.mmadL1
// CHECK: hivm.hir.fixpipe
// CHECK: hivm.hir.copy
// CHECK: hivm.hir.vadd
// CHECK: hivm.hir.mmadL1
!mat = tensor<16x16xf16>
!nz = tensor<1x1x16x16xf16>
!acc = tensor<1x1x16x16xf32>
!l1 = memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
!ub = memref<16x16xf16, #hivm.address_space<ub>>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @independent(%src: !mat, %a: !nz) -> !acc {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %empty = tensor.empty() : !mat
    %acc = tensor.empty() : !acc
    %input = hivm.hir.vadd ins(%src, %src : !mat, !mat) outs(%empty : !mat) -> !mat
    %first = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%a, %a, %true, %c16, %c16, %c16 : !nz, !nz, i1, index, index, index) outs(%acc : !acc) -> !acc
    %out = memref.alloc() : !ub
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>, dma_mode = #hivm.dma_mode<nz2nd>} ins(%first : !acc) outs(%out : !ub)
    %result = bufferization.to_tensor %out restrict writable : !ub
    %post = hivm.hir.vadd ins(%result, %src : !mat, !mat) outs(%empty : !mat) -> !mat
    %expanded = tensor.expand_shape %input [[0, 1, 2], [3]] output_shape [1, 1, 16, 16] : !mat into !nz
    %buf = memref.alloc() : !l1
    annotation.mark %buf {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : !l1
    hivm.hir.copy ins(%expanded : !nz) outs(%buf : !l1) {"hivm.inserted-copy"}
    %operand = bufferization.to_tensor %buf restrict writable : !l1
    %second = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%operand, %operand, %true, %c16, %c16, %c16 : !nz, !nz, i1, index, index, index) outs(%acc : !acc) -> !acc
    return %second : !acc
  }
}

// -----

// A preparation chain consuming the first result must remain after its producer.
// CHECK-LABEL: func.func @dependent(
// CHECK: hivm.hir.mmadL1
// CHECK: hivm.hir.fixpipe
// CHECK: %[[POST:.*]] = hivm.hir.vadd
// CHECK: tensor.expand_shape %[[POST]]
// CHECK: hivm.hir.copy
// CHECK: hivm.hir.mmadL1
!mat = tensor<16x16xf16>
!nz = tensor<1x1x16x16xf16>
!acc = tensor<1x1x16x16xf32>
!l1 = memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
!ub = memref<16x16xf16, #hivm.address_space<ub>>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @dependent(%src: !mat, %a: !nz) -> !acc {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %empty = tensor.empty() : !mat
    %acc = tensor.empty() : !acc
    %input = hivm.hir.vadd ins(%src, %src : !mat, !mat) outs(%empty : !mat) -> !mat
    %first = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%a, %a, %true, %c16, %c16, %c16 : !nz, !nz, i1, index, index, index) outs(%acc : !acc) -> !acc
    %out = memref.alloc() : !ub
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>, dma_mode = #hivm.dma_mode<nz2nd>} ins(%first : !acc) outs(%out : !ub)
    %result = bufferization.to_tensor %out restrict writable : !ub
    %post = hivm.hir.vadd ins(%result, %src : !mat, !mat) outs(%empty : !mat) -> !mat
    %expanded = tensor.expand_shape %post [[0, 1, 2], [3]] output_shape [1, 1, 16, 16] : !mat into !nz
    %buf = memref.alloc() : !l1
    annotation.mark %buf {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : !l1
    hivm.hir.copy ins(%expanded : !nz) outs(%buf : !l1) {"hivm.inserted-copy"}
    %operand = bufferization.to_tensor %buf restrict writable : !l1
    %second = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%operand, %operand, %true, %c16, %c16, %c16 : !nz, !nz, i1, index, index, index) outs(%acc : !acc) -> !acc
    return %second : !acc
  }
}

// -----

// Pipeline scopes retain their internal scheduling.
// CHECK-LABEL: func.func @inside_scope(
// CHECK: scope.scope
// CHECK: hivm.hir.mmadL1
// CHECK: hivm.hir.fixpipe
// CHECK: %[[POST:.*]] = hivm.hir.vadd
// CHECK: hivm.hir.copy
// CHECK: hivm.hir.mmadL1
!mat = tensor<16x16xf16>
!nz = tensor<1x1x16x16xf16>
!acc = tensor<1x1x16x16xf32>
!l1 = memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
!ub = memref<16x16xf16, #hivm.address_space<ub>>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @inside_scope(%src: !mat, %a: !nz) -> !acc {
    %scoped = scope.scope : () -> !acc {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %empty = tensor.empty() : !mat
    %acc = tensor.empty() : !acc
    %input = hivm.hir.vadd ins(%src, %src : !mat, !mat) outs(%empty : !mat) -> !mat
    %first = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%a, %a, %true, %c16, %c16, %c16 : !nz, !nz, i1, index, index, index) outs(%acc : !acc) -> !acc
    %out = memref.alloc() : !ub
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>, dma_mode = #hivm.dma_mode<nz2nd>} ins(%first : !acc) outs(%out : !ub)
    %result = bufferization.to_tensor %out restrict writable : !ub
    %post = hivm.hir.vadd ins(%result, %src : !mat, !mat) outs(%empty : !mat) -> !mat
    %expanded = tensor.expand_shape %input [[0, 1, 2], [3]] output_shape [1, 1, 16, 16] : !mat into !nz
    %buf = memref.alloc() : !l1
    annotation.mark %buf {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : !l1
    hivm.hir.copy ins(%expanded : !nz) outs(%buf : !l1) {"hivm.inserted-copy"}
    %operand = bufferization.to_tensor %buf restrict writable : !l1
    %second = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%operand, %operand, %true, %c16, %c16, %c16 : !nz, !nz, i1, index, index, index) outs(%acc : !acc) -> !acc
      scope.return %second : !acc
    }
    return %scoped : !acc
  }
}

// -----

// Do not change placement after SplitMixKernel.
// CHECK-LABEL: func.func @split_mix_aic(
// CHECK: hivm.hir.mmadL1
// CHECK: hivm.hir.fixpipe
// CHECK: %[[POST:.*]] = hivm.hir.vadd
// CHECK: hivm.hir.copy
// CHECK: hivm.hir.mmadL1
!mat = tensor<16x16xf16>
!nz = tensor<1x1x16x16xf16>
!acc = tensor<1x1x16x16xf32>
!l1 = memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
!ub = memref<16x16xf16, #hivm.address_space<ub>>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @split_mix_aic(%src: !mat, %a: !nz) -> !acc {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %empty = tensor.empty() : !mat
    %acc = tensor.empty() : !acc
    %input = hivm.hir.vadd ins(%src, %src : !mat, !mat) outs(%empty : !mat) -> !mat
    %first = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%a, %a, %true, %c16, %c16, %c16 : !nz, !nz, i1, index, index, index) outs(%acc : !acc) -> !acc
    %out = memref.alloc() : !ub
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>, dma_mode = #hivm.dma_mode<nz2nd>} ins(%first : !acc) outs(%out : !ub)
    %result = bufferization.to_tensor %out restrict writable : !ub
    %post = hivm.hir.vadd ins(%result, %src : !mat, !mat) outs(%empty : !mat) -> !mat
    %expanded = tensor.expand_shape %input [[0, 1, 2], [3]] output_shape [1, 1, 16, 16] : !mat into !nz
    %buf = memref.alloc() : !l1
    annotation.mark %buf {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : !l1
    hivm.hir.copy ins(%expanded : !nz) outs(%buf : !l1) {"hivm.inserted-copy"}
    %operand = bufferization.to_tensor %buf restrict writable : !l1
    %second = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%operand, %operand, %true, %c16, %c16, %c16 : !nz, !nz, i1, index, index, index) outs(%acc : !acc) -> !acc
    return %second : !acc
  }
}
