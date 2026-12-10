// RUN: bishengir-opt %s -hivm-bind-sub-block -split-input-file | FileCheck %s

// Same fixpipe read view as trace_def_ops_fixpipe_readview_mix_aic in
// tile-and-bind-sub-block.mlir, but the view leaves the producer through a
// scope.scope result instead of an scf.if. That is what preload actually
// emits. The def tracer walks scf.for / scf.if results but not scope.scope
// ones, so DetachFixpipeDstReadView used to miss the mark: the view stayed
// live, the fixpipe dst slice had nowhere to propagate down to, AIC tiling
// failed, and the pass rolled the AIV tiling back as well -- leaving both
// sides on the untiled 64-row buffer, which is what overflowed UB.

// CHECK-LABEL:   func.func @scope_result_fixpipe_readview_mix_aic(
// CHECK:           memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
// Only the dead tensor result is dropped; the live i32 still comes out.
// CHECK:           scope.scope : () -> i32
// CHECK:             hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins({{.*}} : tensor<8x4x16x16xf32>) outs({{.*}} : memref<32x128xf32, #hivm.address_space<ub>>) dual_dst_mode = <ROW_SPLIT>
// CHECK-NOT:       memref.memory_space_cast
// CHECK:           %[[EMPTY:.*]] = tensor.empty() : tensor<64x128xf32>
// CHECK:           annotation.mark %[[EMPTY]] {matmul_at_least_once} : tensor<64x128xf32>
// CHECK-LABEL:   func.func @scope_result_fixpipe_readview_mix_aiv(
// CHECK:           hivm.hir.store ins({{.*}} : tensor<32x128xf32>) outs({{.*}} : memref<32x128xf32, strided<[128, 1], offset: ?>>) {tiled_op}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @scope_result_fixpipe_readview_mix_aic() -> i32 attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, mix_mode = "mix"} {
    %c0_i32 = arith.constant 0 : i32
    %src = tensor.empty() : tensor<8x4x16x16xf32>
    %alloc = memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<64x128xf32, #hivm.address_space<ub>>
    %scope:2 = scope.scope : () -> (tensor<64x128xf32>, i32) {
      %cast = memref.memory_space_cast %alloc : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
      %tensor = bufferization.to_tensor %cast restrict writable : memref<64x128xf32>
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%src : tensor<8x4x16x16xf32>) outs(%alloc : memref<64x128xf32, #hivm.address_space<ub>>)
      scope.return %tensor, %c0_i32 : tensor<64x128xf32>, i32
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>, hivm.preload_num = 0 : i32, no_inline}
    annotation.mark %scope#0 {matmul_at_least_once} : tensor<64x128xf32>
    return %scope#1 : i32
  }

  func.func @scope_result_fixpipe_readview_mix_aiv(%arg0: memref<64x128xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %alloc = memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<64x128xf32, #hivm.address_space<ub>>
    %cast = memref.memory_space_cast %alloc : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
    %tensor = bufferization.to_tensor %cast restrict writable : memref<64x128xf32>
    %empty = tensor.empty() : tensor<64x128xf32>
    %result = hivm.hir.vadd ins(%tensor, %tensor : tensor<64x128xf32>, tensor<64x128xf32>) outs(%empty : tensor<64x128xf32>) -> tensor<64x128xf32>
    hivm.hir.store ins(%result : tensor<64x128xf32>) outs(%arg0 : memref<64x128xf32>)
    return
  }
}
