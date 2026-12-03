// RUN: bishengir-opt --hivm-loop-invariant-code-motion %s | FileCheck %s

// `hivm-loop-invariant-code-motion` is upstream `loop-invariant-code-motion`
// with one restriction. Admission is upstream's rule verbatim --
// `isMemoryEffectFree(op) && isSpeculatable(op)` -- plus the rejection of an
// operation whose result is consumed inside the loop as an `inplace_outs`
// operand.
//
// The restriction is needed because upstream decides hoistability from the
// candidate op alone and never consults its users. A CustomOp reporting a Write
// on its inplace operand makes the CustomOp itself non-hoistable, but says
// nothing about whatever produced that operand's value, so the producer would
// still be hoisted and every iteration would then share one buffer.

// ---------------------------------------------------------------------------
// Baseline: upstream behavior is preserved. A vadd is speculatable and
// effect-free, so it hoists exactly as it does upstream.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @vadd_invariant
// CHECK:       hivm.hir.vadd
// CHECK:       scf.for
// CHECK-NOT:   hivm.hir.vadd
func.func @vadd_invariant(%n: index, %a: tensor<64xf32>, %c: tensor<64xf32>) -> tensor<64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = tensor.empty() : tensor<64xf32>
  %res = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<64xf32>) {
    %r = hivm.hir.vadd ins(%a, %c : tensor<64xf32>, tensor<64xf32>) outs(%init : tensor<64xf32>) -> tensor<64xf32>
    scf.yield %r : tensor<64xf32>
  }
  return %res : tensor<64xf32>
}

// ---------------------------------------------------------------------------
// Baseline: a matmul is not speculatable (MatmulOp does not implement
// ConditionallySpeculatable), so upstream never hoists it and neither do we.
// This pass adds no admission of its own.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @matmul_stays
// CHECK:       scf.for
// CHECK:         hivm.hir.matmul
func.func @matmul_stays(%n: index, %a: tensor<128x128xf16>, %b: tensor<128x128xf16>) -> tensor<128x128xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = tensor.empty() : tensor<128x128xf32>
  %res = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<128x128xf32>) {
    %r = hivm.hir.matmul ins(%a, %b : tensor<128x128xf16>, tensor<128x128xf16>) outs(%init : tensor<128x128xf32>) -> tensor<128x128xf32>
    scf.yield %r : tensor<128x128xf32>
  }
  return %res : tensor<128x128xf32>
}

// ---------------------------------------------------------------------------
// Baseline: an annotation.mark is a marker on a buffer, never hoisted.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @mark_stays
// CHECK:       scf.for
// CHECK:         annotation.mark
func.func @mark_stays(%n: index, %buf: memref<64xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %iv = %c0 to %n step %c1 {
    annotation.mark %buf {annotation.multi_buffer} : memref<64xf32>
  }
  return
}

// ---------------------------------------------------------------------------
// Baseline: a custom kernel stays in place. Its symbol may reach memory the
// declared effects do not model.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @custom_stays
// CHECK:       scf.for
// CHECK:         hivm.hir.custom
func.func @custom_stays(%n: index, %in: tensor<64xf32>, %out: tensor<64xf32>) -> tensor<64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %res = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %out) -> (tensor<64xf32>) {
    %r = hivm.hir.custom {hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "k_proton"}
        "proton.scope_boundary"
        ins(%in : tensor<64xf32>) outs(%arg : tensor<64xf32>) -> tensor<64xf32>
    scf.yield %r : tensor<64xf32>
  }
  return %res : tensor<64xf32>
}

// ---------------------------------------------------------------------------
// The restriction. The buffer feeding an inplace_outs operand is produced in
// the loop and must stay there: the CustomOp writes that storage, so hoisting
// the producer would leave one buffer shared by every iteration and each
// iteration would overwrite the previous one's result.
//
// The producer is a plain `arith.addf`, which upstream would hoist happily --
// it is speculatable and effect-free, and neither its operands nor its result
// mention the CustomOp. Only the user-side check keeps it in place.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @inplace_producer_stays
// CHECK:       scf.for
// CHECK:         %[[IN:.*]] = arith.addf
// CHECK:         hivm.hir.custom
// CHECK-SAME:      ins(%[[IN]] : tensor<64xf32> {inplace_outs = 0 : i32})
// CHECK-SAME:      outs(%[[IN]] : tensor<64xf32>)
func.func @inplace_producer_stays(%n: index, %a: tensor<64xf32>, %b: tensor<64xf32>) -> tensor<64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = tensor.empty() : tensor<64xf32>
  %res = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<64xf32>) {
    %in = arith.addf %a, %b : tensor<64xf32>
    %r = hivm.hir.custom {hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "k_exp2", arg_attrs = [{inplace_outs = 0 : i32}]}
        "k_exp2"
        ins(%in : tensor<64xf32> {inplace_outs = 0 : i32})
        outs(%in : tensor<64xf32>) -> tensor<64xf32>
    scf.yield %r : tensor<64xf32>
  }
  return %res : tensor<64xf32>
}

// ---------------------------------------------------------------------------
// The restriction, through a view. A kernel normally reaches its inplace
// operand through a reshape, never straight from the producer, so the check has
// to follow view-like ops. `tensor.collapse_shape` here is the shape the real
// kernel takes and the reason a direct-operand-only check is not enough.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @inplace_producer_through_view_stays
// CHECK:       scf.for
// CHECK:         %[[IN:.*]] = arith.addf
// CHECK:         %[[VIEW:.*]] = tensor.collapse_shape %[[IN]]
// CHECK:         hivm.hir.custom
// CHECK-SAME:      ins(%[[VIEW]] : tensor<64xf32> {inplace_outs = 0 : i32})
func.func @inplace_producer_through_view_stays(%n: index, %a: tensor<64x1xf32>, %b: tensor<64x1xf32>) -> tensor<64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = tensor.empty() : tensor<64xf32>
  %res = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<64xf32>) {
    %in = arith.addf %a, %b : tensor<64x1xf32>
    %view = tensor.collapse_shape %in [[0, 1]] : tensor<64x1xf32> into tensor<64xf32>
    %r = hivm.hir.custom {hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "k_exp2", arg_attrs = [{inplace_outs = 0 : i32}]}
        "k_exp2"
        ins(%view : tensor<64xf32> {inplace_outs = 0 : i32})
        outs(%view : tensor<64xf32>) -> tensor<64xf32>
    scf.yield %r : tensor<64xf32>
  }
  return %res : tensor<64xf32>
}

// ---------------------------------------------------------------------------
// Same producer, but the CustomOp is not inplace. Nothing writes the producer's
// storage, so the restriction does not apply and it hoists as upstream would.
// This guards against the restriction being widened to every CustomOp user.
// ---------------------------------------------------------------------------
// CHECK-LABEL: func.func @non_inplace_producer_hoists
// CHECK:       %[[IN:.*]] = arith.addf
// CHECK:       scf.for
// CHECK-NOT:     arith.addf
// CHECK:         hivm.hir.custom
// CHECK-SAME:      ins(%[[IN]] : tensor<64xf32>)
func.func @non_inplace_producer_hoists(%n: index, %a: tensor<64xf32>, %b: tensor<64xf32>) -> tensor<64xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init = tensor.empty() : tensor<64xf32>
  %out = tensor.empty() : tensor<64xf32>
  %res = scf.for %iv = %c0 to %n step %c1 iter_args(%arg = %init) -> (tensor<64xf32>) {
    %in = arith.addf %a, %b : tensor<64xf32>
    %r = hivm.hir.custom {hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "k_plain"}
        "k_plain"
        ins(%in : tensor<64xf32>)
        outs(%out : tensor<64xf32>) -> tensor<64xf32>
    scf.yield %r : tensor<64xf32>
  }
  return %res : tensor<64xf32>
}
