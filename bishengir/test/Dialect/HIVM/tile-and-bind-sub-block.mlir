// RUN: bishengir-opt %s -hivm-bind-sub-block -split-input-file -verify-diagnostics | FileCheck %s
// RUN: %if asserts %{ bishengir-opt %s -hivm-bind-sub-block -split-input-file -verify-diagnostics --mlir-disable-threading --debug-only=hivm-bind-sub-block -o /dev/null 2>&1 | FileCheck %s --check-prefix=PRE %}

// CHECK-LABEL:   func.func @mm_01_mix_aiv(
// CHECK:           %[[VAL_11:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_12:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_13:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_14:.*]] = %[[VAL_11]] to %[[VAL_13]] step %[[VAL_12]] {
// CHECK:             %[[VAL_43:.*]] = tensor.extract_slice %[[VAL_37:.*]][0, 0] {{\[}}%[[VAL_42:.*]], 16] [1, 1] : tensor<8x16xf16> to tensor<?x16xf16>
// CHECK:             %[[VAL_44:.*]] = memref.subview %[[VAL_26:.*]][0, 0] {{\[}}%[[VAL_42]], 16] [1, 1] : memref<8x16xf16, strided<[16, 1], offset: ?>> to memref<?x16xf16, strided<[16, 1], offset: ?>>
// CHECK:             hivm.hir.store ins(%[[VAL_43]] : tensor<?x16xf16>) outs(%[[VAL_44]] : memref<?x16xf16, strided<[16, 1], offset: ?>>) {tiled_op}
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
func.func @mm_01_mix_aiv(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32}, %arg5: memref<?xf16> {tt.divisibility = 16 : i32}, %arg6: i32, %arg7: i32, %arg8: i32) attributes {WorkspaceArgIdx = 0 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, false, false, false]> : vector<9xi1>, global_kernel = "local", hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  hivm.hir.set_ffts_base_addr %arg0
  %c0 = arith.constant 0 : index
  %true = arith.constant true
  %c16_i32 = arith.constant 16 : i32
  %c32 = arith.constant 32 : index
  %c16 = arith.constant 16 : index
  %0 = hivm.hir.get_block_idx -> i64
  %1 = arith.trunci %0 : i64 to i32
  %2 = arith.muli %arg8, %arg7 : i32
  %3 = arith.divsi %1, %2 : i32
  %4 = arith.remsi %3, %arg6 : i32
  hivm.hir.set_mask_norm
  %5 = arith.muli %4, %c16_i32 : i32
  %6 = arith.index_cast %5 : i32 to index
  %7 = arith.muli %6, %c32 : index
  %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%7], sizes: [16, 32], strides: [32, 1] : memref<?xf16> to memref<16x32xf16, strided<[32, 1], offset: ?>>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [32, 16], strides: [16, 1] : memref<?xf16> to memref<32x16xf16, strided<[16, 1]>>
  %8 = arith.muli %6, %c16 : index
  %reinterpret_cast_1 = memref.reinterpret_cast %arg5 to offset: [%8], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1], offset: ?>>
  %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [%8], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1], offset: ?>>
  %alloc = memref.alloc() : memref<16x32xf16>
  %9 = bufferization.to_tensor %alloc restrict writable : memref<16x32xf16>
  %alloc_3 = memref.alloc() : memref<32x16xf16>
  %10 = bufferization.to_tensor %alloc_3 restrict writable : memref<32x16xf16>
  %alloc_4 = memref.alloc() : memref<16x16xf16>
  hivm.hir.load ins(%reinterpret_cast_1 : memref<16x16xf16, strided<[16, 1], offset: ?>>) outs(%alloc_4 : memref<16x16xf16>)
  %11 = bufferization.to_tensor %alloc_4 restrict writable : memref<16x16xf16>
  %12 = tensor.empty() : tensor<16x16xf32>
  %13 = tensor.empty() : tensor<16x16xf16>
  %view = memref.view %arg1[%c0][] : memref<?xi8> to memref<48x16x16xf16>
  %14 = hivm.hir.get_block_idx -> i64
  %15 = arith.index_cast %14 : i64 to index
  %subview = memref.subview %view[%15, 0, 0] [1, 16, 16] [1, 1, 1] : memref<48x16x16xf16> to memref<16x16xf16, strided<[16, 1], offset: ?>>
  %16 = bufferization.to_tensor %subview restrict writable : memref<16x16xf16, strided<[16, 1], offset: ?>>
  %17 = tensor.empty() : tensor<16x16xf16>
  %18 = hivm.hir.load ins(%16 : tensor<16x16xf16>) outs(%17 : tensor<16x16xf16>) -> tensor<16x16xf16>
  %19 = hivm.hir.vadd ins(%18, %11 : tensor<16x16xf16>, tensor<16x16xf16>) outs(%13 : tensor<16x16xf16>) -> tensor<16x16xf16>
  %20 = arith.addi %6, %c16 : index
  %21 = arith.maxsi %6, %c16 : index
  %22 = arith.minsi %20, %21 : index
  %23 = arith.subi %22, %6 : index
  %24 = arith.minsi %23, %c16 : index
  %extracted_slice = tensor.extract_slice %19[0, 0] [%24, 16] [1, 1] : tensor<16x16xf16> to tensor<?x16xf16>
  %subview_5 = memref.subview %reinterpret_cast_2[0, 0] [%24, 16] [1, 1] : memref<16x16xf16, strided<[16, 1], offset: ?>> to memref<?x16xf16, strided<[16, 1], offset: ?>>
  hivm.hir.store ins(%extracted_slice : tensor<?x16xf16>) outs(%subview_5 : memref<?x16xf16, strided<[16, 1], offset: ?>>)
  return
}

// -----

// CHECK-LABEL:   func.func @_attn_fwd_mix_aiv(
// CHECK:           %[[VAL_24:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_25:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_26:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_27:.*]] = %[[VAL_24]] to %[[VAL_26]] step %[[VAL_25]] {
// CHECK:               %[[VAL_68:.*]] = hivm.hir.load ins(%[[VAL_66:.*]] : tensor<32x64xf32>)
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
#map = affine_map<(d0)[s0] -> (d0 * 28672 + s0)>
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 24 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 24 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 48 : i32>>>, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @_attn_fwd_infer_workspace_shape_function() -> index attributes {hacc.function_kind = #hacc.function_kind<HOST>, hacc.host_func_type = #hacc.host_func_type<infer_workspace_shape_function>} {
    %c28672 = arith.constant 28672 : index
    return %c28672 : index
  }
  func.func @_attn_fwd_mix_aiv(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32}, %arg5: memref<?xf32> {tt.divisibility = 16 : i32}, %arg6: memref<?xf16> {tt.divisibility = 16 : i32}, %arg7: f32, %arg8: i32, %arg9: i32, %arg10: i32) attributes {WorkspaceArgIdx = 0 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, false, false, false, false]> : vector<11xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %true = arith.constant true
    %cst = arith.constant 1.44269502 : f32
    %c0 = arith.constant 0 : index
    %cst_0 = arith.constant 1.000000e+00 : f32
    %cst_1 = arith.constant 0xFF800000 : f32
    %c32_i32 = arith.constant 32 : i32
    %cst_2 = arith.constant 0.000000e+00 : f32
    %cst_3 = arith.constant 0.72134751 : f32
    %c1024_i32 = arith.constant 1024 : i32
    %c0_i32 = arith.constant 0 : i32
    %c64_i32 = arith.constant 64 : i32
    %c65536_i64 = arith.constant 65536 : i64
    %c131072_i64 = arith.constant 131072 : i64
    %c2_i32 = arith.constant 2 : i32
    %c64 = arith.constant 64 : index
    %c2048 = arith.constant 2048 : index
    %cst_4 = arith.constant 0.693147182 : f32
    %cst_5 = arith.constant 2.000000e+00 : f32
    %c32 = arith.constant 32 : index
    %c8192 = arith.constant 8192 : index
    %c12288 = arith.constant 12288 : index
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %0 = arith.muli %arg8, %arg9 : i32
    %1 = arith.muli %0, %arg10 : i32
    annotation.mark %1 {logical_block_num} : i32
    %2 = hivm.hir.get_block_idx -> i64
    %3 = arith.trunci %2 : i64 to i32
    %4 = arith.divsi %3, %arg10 : i32
    %5 = arith.remsi %4, %arg9 : i32
    %6 = arith.muli %arg10, %arg9 : i32
    %7 = arith.divsi %3, %6 : i32
    %8 = arith.remsi %7, %arg8 : i32
    %9 = tensor.empty() : tensor<1xf32>
    %10 = tensor.empty() : tensor<64xf32>
    %11 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
    %12 = hivm.hir.vbrc ins(%cst_1 : f32) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
    %13 = tensor.empty() : tensor<64x32xf32>
    %14 = tensor.empty() : tensor<64x64xf32>
    %15 = hivm.hir.vbrc ins(%cst_2 : f32) outs(%14 : tensor<64x64xf32>) -> tensor<64x64xf32>
    %16 = arith.divsi %5, %c2_i32 : i32
    %17 = arith.remsi %5, %c2_i32 : i32
    %18 = arith.extsi %16 : i32 to i64
    %19 = arith.muli %18, %c131072_i64 : i64
    %20 = arith.extsi %17 : i32 to i64
    %21 = arith.muli %20, %c65536_i64 : i64
    %22 = arith.addi %19, %21 : i64
    %23 = arith.index_cast %22 : i64 to index
    %24 = arith.muli %8, %c64_i32 : i32
    %25 = arith.index_cast %24 : i32 to index
    %26 = arith.muli %25, %c64 : index
    %27 = arith.addi %26, %23 : index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%27], sizes: [64, 64], strides: [64, 1] : memref<?xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
    %reinterpret_cast_6 = memref.reinterpret_cast %arg6 to offset: [%27], sizes: [64, 64], strides: [64, 1] : memref<?xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
    %28 = tensor.empty() : tensor<1xf32>
    %29 = hivm.hir.vbrc ins(%arg7 : f32) outs(%28 : tensor<1xf32>) -> tensor<1xf32>
    %30 = hivm.hir.vmul ins(%29, %cst : tensor<1xf32>, f32) outs(%9 : tensor<1xf32>) -> tensor<1xf32>
    %extracted = tensor.extract %30[%c0] : tensor<1xf32>
    %alloc = memref.alloc() : memref<64x64xf16>
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = 0
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = 3
    %31 = bufferization.to_tensor %alloc restrict writable : memref<64x64xf16>
    %reinterpret_cast_7 = memref.reinterpret_cast %arg4 to offset: [%23], sizes: [32, 64], strides: [64, 1] : memref<?xf16> to memref<32x64xf16, strided<[64, 1], offset: ?>>
    %cast = memref.cast %reinterpret_cast_7 : memref<32x64xf16, strided<[64, 1], offset: ?>> to memref<32x64xf16, strided<[?, ?], offset: ?>>
    %reinterpret_cast_8 = memref.reinterpret_cast %arg3 to offset: [%23], sizes: [32, 64], strides: [64, 1] : memref<?xf16> to memref<32x64xf16, strided<[64, 1], offset: ?>>
    %cast_9 = memref.cast %reinterpret_cast_8 : memref<32x64xf16, strided<[64, 1], offset: ?>> to memref<32x64xf16, strided<[?, ?], offset: ?>>
    %32:9 = scf.for %arg11 = %c0_i32 to %c1024_i32 step %c32_i32 iter_args(%arg12 = %11, %arg13 = %15, %arg14 = %12, %arg15 = %cast, %arg16 = %cast_9, %arg17 = %23, %arg18 = %c0, %arg19 = %23, %arg20 = %c0) -> (tensor<64xf32>, tensor<64x64xf32>, tensor<64xf32>, memref<32x64xf16, strided<[?, ?], offset: ?>>, memref<32x64xf16, strided<[?, ?], offset: ?>>, index, index, index, index)  : i32 {
      %alloc_11 = memref.alloc() : memref<32x64xf16>
      %46 = bufferization.to_tensor %alloc_11 restrict writable : memref<32x64xf16>
      %47 = tensor.empty() : tensor<64x32xf16>
      %48 = tensor.empty() : tensor<64x32xf32>
      %49 = hivm.hir.get_block_idx -> i64
      %50 = arith.index_cast %49 : i64 to index
      %51 = affine.apply #map(%50)[%c0]
      %view = memref.view %arg1[%51][] : memref<?xi8> to memref<64x32xf32>
      %52 = bufferization.to_tensor %view restrict writable : memref<64x32xf32>
      %53 = tensor.empty() : tensor<64x32xf32>
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = 1
      %54 = hivm.hir.load ins(%52 : tensor<64x32xf32>) outs(%53 : tensor<64x32xf32>) -> tensor<64x32xf32>
      %55 = tensor.empty() : tensor<64x32xf32>
      %56 = hivm.hir.load ins(%52 : tensor<64x32xf32>) outs(%55 : tensor<64x32xf32>) -> tensor<64x32xf32>
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = 0
      %expanded_12 = tensor.expand_shape %12 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
      %57 = hivm.hir.vreduce <max> ins(%54 : tensor<64x32xf32>) outs(%expanded_12 : tensor<64x1xf32>) reduce_dims = [1] -> tensor<64x1xf32>
      %collapsed = tensor.collapse_shape %57 [[0, 1]] : tensor<64x1xf32> into tensor<64xf32>
      %58 = hivm.hir.vmul ins(%collapsed, %extracted : tensor<64xf32>, f32) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
      %59 = hivm.hir.vmax ins(%arg14, %58 : tensor<64xf32>, tensor<64xf32>) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
      %60 = hivm.hir.vmul ins(%56, %extracted : tensor<64x32xf32>, f32) outs(%13 : tensor<64x32xf32>) -> tensor<64x32xf32>
      %expanded_13 = tensor.expand_shape %59 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
      %61 = hivm.hir.vbrc ins(%expanded_13 : tensor<64x1xf32>) outs(%13 : tensor<64x32xf32>) broadcast_dims = [1] -> tensor<64x32xf32>
      %62 = hivm.hir.vsub ins(%60, %61 : tensor<64x32xf32>, tensor<64x32xf32>) outs(%13 : tensor<64x32xf32>) -> tensor<64x32xf32>
      %63 = hivm.hir.vmul ins(%62, %cst_4 : tensor<64x32xf32>, f32) outs(%13 : tensor<64x32xf32>) -> tensor<64x32xf32>
      %64 = hivm.hir.vexp ins(%63 : tensor<64x32xf32>) outs(%13 : tensor<64x32xf32>) -> tensor<64x32xf32>
      %65 = hivm.hir.vbrc ins(%cst_2 : f32) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
      %expanded_14 = tensor.expand_shape %65 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
      %66 = hivm.hir.vreduce <sum> ins(%64 : tensor<64x32xf32>) outs(%expanded_14 : tensor<64x1xf32>) reduce_dims = [1] -> tensor<64x1xf32>
      %collapsed_15 = tensor.collapse_shape %66 [[0, 1]] : tensor<64x1xf32> into tensor<64xf32>
      %67 = hivm.hir.vsub ins(%arg14, %59 : tensor<64xf32>, tensor<64xf32>) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
      %68 = hivm.hir.vmul ins(%67, %cst_4 : tensor<64xf32>, f32) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
      %69 = hivm.hir.vexp ins(%68 : tensor<64xf32>) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
      %70 = hivm.hir.vmul ins(%arg12, %69 : tensor<64xf32>, tensor<64xf32>) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
      %71 = hivm.hir.vadd ins(%70, %collapsed_15 : tensor<64xf32>, tensor<64xf32>) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
      %expanded_16 = tensor.expand_shape %69 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
      %72 = hivm.hir.vbrc ins(%expanded_16 : tensor<64x1xf32>) outs(%14 : tensor<64x64xf32>) broadcast_dims = [1] -> tensor<64x64xf32>
      %73 = hivm.hir.vmul ins(%arg13, %72 : tensor<64x64xf32>, tensor<64x64xf32>) outs(%14 : tensor<64x64xf32>) -> tensor<64x64xf32>
      %alloc_17 = memref.alloc() : memref<32x64xf16>
      %74 = bufferization.to_tensor %alloc_17 restrict writable : memref<32x64xf16>
      %75 = hivm.hir.vcast ins(%64 : tensor<64x32xf32>) outs(%47 : tensor<64x32xf16>) -> tensor<64x32xf16>
      %76 = hivm.hir.get_block_idx -> i64
      %77 = arith.index_cast %76 : i64 to index
      %78 = affine.apply #map(%77)[%c8192]
      %view_18 = memref.view %arg1[%78][] : memref<?xi8> to memref<64x32xf16>
      %79 = bufferization.to_tensor %view_18 restrict writable : memref<64x32xf16>
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_MTE3>] flag = 2
      %80 = hivm.hir.store ins(%75 : tensor<64x32xf16>) outs(%79 : tensor<64x32xf16>) -> tensor<64x32xf16>
      annotation.mark %80 : tensor<64x32xf16>
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE2>] flag = 1
      %81 = tensor.empty() : tensor<64x32xf16>
      %82 = tensor.empty() : tensor<64x64xf32>
      %83 = hivm.hir.get_block_idx -> i64
      %84 = arith.index_cast %83 : i64 to index
      %85 = affine.apply #map(%84)[%c12288]
      %view_19 = memref.view %arg1[%85][] : memref<?xi8> to memref<64x64xf32>
      %86 = bufferization.to_tensor %view_19 restrict writable : memref<64x64xf32>
      %87 = tensor.empty() : tensor<64x64xf32>
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = 1
      %88 = hivm.hir.load ins(%86 : tensor<64x64xf32>) outs(%87 : tensor<64x64xf32>) -> tensor<64x64xf32>
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = 3
      %89 = tensor.empty() : tensor<64x64xf32>
      %90 = hivm.hir.vadd ins(%88, %73 : tensor<64x64xf32>, tensor<64x64xf32>) outs(%89 : tensor<64x64xf32>) -> tensor<64x64xf32>
      %91 = hivm.hir.vmul ins(%59, %extracted : tensor<64xf32>, f32) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
      %92 = hivm.hir.vdiv ins(%91, %cst_3 : tensor<64xf32>, f32) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
      %93 = arith.addi %arg17, %c2048 : index
      %94 = arith.addi %93, %arg18 : index
      %reinterpret_cast_20 = memref.reinterpret_cast %arg4 to offset: [%94], sizes: [32, 64], strides: [64, 1] : memref<?xf16> to memref<32x64xf16, strided<[64, 1], offset: ?>>
      %cast_21 = memref.cast %reinterpret_cast_20 : memref<32x64xf16, strided<[64, 1], offset: ?>> to memref<32x64xf16, strided<[?, ?], offset: ?>>
      %95 = arith.addi %arg19, %c2048 : index
      %96 = arith.addi %95, %arg20 : index
      %reinterpret_cast_22 = memref.reinterpret_cast %arg3 to offset: [%96], sizes: [32, 64], strides: [64, 1] : memref<?xf16> to memref<32x64xf16, strided<[64, 1], offset: ?>>
      %cast_23 = memref.cast %reinterpret_cast_22 : memref<32x64xf16, strided<[64, 1], offset: ?>> to memref<32x64xf16, strided<[?, ?], offset: ?>>
      scf.yield %71, %90, %92, %cast_21, %cast_23, %94, %c0, %96, %c0 : tensor<64xf32>, tensor<64x64xf32>, tensor<64xf32>, memref<32x64xf16, strided<[?, ?], offset: ?>>, memref<32x64xf16, strided<[?, ?], offset: ?>>, index, index, index, index
    }
    %33 = hivm.hir.vln ins(%32#0 : tensor<64xf32>) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
    %34 = tensor.empty() : tensor<64xf32>
    %35 = hivm.hir.vbrc ins(%cst_5 : f32) outs(%34 : tensor<64xf32>) -> tensor<64xf32>
    %36 = hivm.hir.vln ins(%35 : tensor<64xf32>) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
    %37 = hivm.hir.vdiv ins(%33, %36 : tensor<64xf32>, tensor<64xf32>) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
    %38 = hivm.hir.vadd ins(%32#2, %37 : tensor<64xf32>, tensor<64xf32>) outs(%10 : tensor<64xf32>) -> tensor<64xf32>
    %expanded = tensor.expand_shape %32#0 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
    %39 = hivm.hir.vbrc ins(%expanded : tensor<64x1xf32>) outs(%14 : tensor<64x64xf32>) broadcast_dims = [1] -> tensor<64x64xf32>
    %40 = hivm.hir.vdiv ins(%32#1, %39 : tensor<64x64xf32>, tensor<64x64xf32>) outs(%14 : tensor<64x64xf32>) -> tensor<64x64xf32>
    %41 = arith.muli %5, %c1024_i32 : i32
    %42 = arith.index_cast %41 : i32 to index
    %43 = arith.addi %42, %25 : index
    %reinterpret_cast_10 = memref.reinterpret_cast %arg5 to offset: [%43], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32, strided<[1], offset: ?>>
    hivm.hir.store ins(%38 : tensor<64xf32>) outs(%reinterpret_cast_10 : memref<64xf32, strided<[1], offset: ?>>)
    %44 = tensor.empty() : tensor<64x64xf16>
    %45 = hivm.hir.vcast ins(%40 : tensor<64x64xf32>) outs(%44 : tensor<64x64xf16>) -> tensor<64x64xf16>
    hivm.hir.store ins(%45 : tensor<64x64xf16>) outs(%reinterpret_cast_6 : memref<64x64xf16, strided<[64, 1], offset: ?>>)
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_MTE3>] flag = 2
    return
  }
}


// -----

// CHECK-LABEL:   func.func @_attn_fwd_mix_aiv_plain(
// CHECK:           %[[VAL_23:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_24:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_25:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_26:.*]] = %[[VAL_23]] to %[[VAL_25]] step %[[VAL_24]] {
// CHECK:             %[[VAL_61:.*]] = hivm.hir.load ins(%[[VAL_59:.*]] : tensor<32x64xf32>) outs(%[[VAL_60:.*]] : tensor<32x64xf32>) -> tensor<32x64xf32>
// CHECK:             %[[VAL_103:.*]] = hivm.hir.load ins(%[[VAL_102:.*]] : tensor<32x64xf32>) outs(%[[VAL_60:.*]] : tensor<32x64xf32>) -> tensor<32x64xf32>
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
func.func @_attn_fwd_mix_aiv_plain(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32}, %arg5: memref<?xf32> {tt.divisibility = 16 : i32}, %arg6: memref<?xf16> {tt.divisibility = 16 : i32}, %arg7: f32, %arg8: i32, %arg9: i32, %arg10: i32) attributes {WorkspaceArgIdx = 0 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, false, false, false, false]> : vector<11xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %true = arith.constant true
  %cst = arith.constant 1.44269502 : f32
  %c0 = arith.constant 0 : index
  %cst_0 = arith.constant 0.000000e+00 : f32
  %cst_1 = arith.constant 0xFF800000 : f32
  %cst_2 = arith.constant 0.72134751 : f32
  %c64_i32 = arith.constant 64 : i32
  %c4096_i64 = arith.constant 4096 : i64
  %c131072_i64 = arith.constant 131072 : i64
  %c32_i32 = arith.constant 32 : i32
  %c64 = arith.constant 64 : index
  %cst_3 = arith.constant 0.693147182 : f32
  %cst_4 = arith.constant 2.000000e+00 : f32
  %cst_5 = arith.constant -1.000000e+00 : f32
  %c16384 = arith.constant 16384 : index
  %c24576 = arith.constant 24576 : index
  hivm.hir.set_ffts_base_addr %arg0
  hivm.hir.set_mask_norm
  %0 = hivm.hir.get_block_idx -> i64
  %1 = arith.trunci %0 : i64 to i32
  %2 = arith.divsi %1, %arg10 : i32
  %3 = arith.remsi %2, %arg9 : i32
  %4 = arith.muli %arg10, %arg9 : i32
  %5 = arith.divsi %1, %4 : i32
  %6 = arith.remsi %5, %arg8 : i32
  %7 = tensor.empty() : tensor<1xf32>
  %8 = tensor.empty() : tensor<64x1xf32>
  %9 = tensor.empty() : tensor<64xf32>
  %expanded = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_6 = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_7 = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_8 = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_9 = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_10 = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_11 = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_12 = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_13 = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_14 = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_15 = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_16 = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_17 = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_18 = tensor.expand_shape %9 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %10 = hivm.hir.vbrc ins(%cst_1 : f32) outs(%expanded : tensor<64x1xf32>) -> tensor<64x1xf32>
  %11 = tensor.empty() : tensor<64x64xf32>
  %12 = arith.divsi %3, %c32_i32 : i32
  %13 = arith.remsi %3, %c32_i32 : i32
  %14 = arith.extsi %12 : i32 to i64
  %15 = arith.muli %14, %c131072_i64 : i64
  %16 = arith.extsi %13 : i32 to i64
  %17 = arith.muli %16, %c4096_i64 : i64
  %18 = arith.addi %15, %17 : i64
  %19 = arith.index_cast %18 : i64 to index
  %20 = arith.muli %6, %c64_i32 : i32
  %21 = arith.index_cast %20 : i32 to index
  %22 = arith.muli %21, %c64 : index
  %23 = arith.addi %22, %19 : index
  %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%23], sizes: [64, 64], strides: [64, 1] : memref<?xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
  %reinterpret_cast_19 = memref.reinterpret_cast %arg4 to offset: [%19], sizes: [64, 64], strides: [64, 1] : memref<?xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
  %reinterpret_cast_20 = memref.reinterpret_cast %arg3 to offset: [%19], sizes: [64, 64], strides: [64, 1] : memref<?xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
  %reinterpret_cast_21 = memref.reinterpret_cast %arg6 to offset: [%23], sizes: [64, 64], strides: [64, 1] : memref<?xf16> to memref<64x64xf16, strided<[64, 1], offset: ?>>
  %24 = tensor.empty() : tensor<1xf32>
  %25 = hivm.hir.vbrc ins(%arg7 : f32) outs(%24 : tensor<1xf32>) -> tensor<1xf32>
  %26 = hivm.hir.vmul ins(%25, %cst : tensor<1xf32>, f32) outs(%7 : tensor<1xf32>) -> tensor<1xf32>
  %extracted = tensor.extract %26[%c0] : tensor<1xf32>
  %alloc = memref.alloc() : memref<64x64xf16>
  %27 = bufferization.to_tensor %alloc restrict writable : memref<64x64xf16>
  %alloc_22 = memref.alloc() : memref<64x64xf16>
  %28 = bufferization.to_tensor %alloc_22 restrict writable : memref<64x64xf16>
  %29 = tensor.empty() : tensor<64x64xf16>
  %30 = tensor.empty() : tensor<64x64xf32>
  %31 = hivm.hir.get_block_idx -> i64
  %32 = arith.index_cast %31 : i64 to index
  %33 = affine.apply affine_map<(d0)[s0] -> (d0 * 40960 + s0)>(%32)[%c0]
  %view = memref.view %arg1[%33][] : memref<?xi8> to memref<64x64xf32>
  %34 = bufferization.to_tensor %view restrict writable : memref<64x64xf32>
  %35 = tensor.empty() : tensor<64x64xf32>
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = 0
  %36 = hivm.hir.load ins(%34 : tensor<64x64xf32>) outs(%35 : tensor<64x64xf32>) -> tensor<64x64xf32>
  %37 = tensor.empty() : tensor<64x64xf32>
  %38 = hivm.hir.load ins(%34 : tensor<64x64xf32>) outs(%37 : tensor<64x64xf32>) -> tensor<64x64xf32>
  %39 = hivm.hir.vreduce <max> ins(%36 : tensor<64x64xf32>) outs(%10 : tensor<64x1xf32>) reduce_dims = [1] -> tensor<64x1xf32>
  %40 = hivm.hir.vmul ins(%39, %extracted : tensor<64x1xf32>, f32) outs(%expanded_12 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %41 = hivm.hir.vmul ins(%38, %extracted : tensor<64x64xf32>, f32) outs(%11 : tensor<64x64xf32>) -> tensor<64x64xf32>
  %42 = hivm.hir.vbrc ins(%40 : tensor<64x1xf32>) outs(%11 : tensor<64x64xf32>) broadcast_dims = [1] -> tensor<64x64xf32>
  %43 = hivm.hir.vsub ins(%41, %42 : tensor<64x64xf32>, tensor<64x64xf32>) outs(%11 : tensor<64x64xf32>) -> tensor<64x64xf32>
  %44 = hivm.hir.vmul ins(%43, %cst_3 : tensor<64x64xf32>, f32) outs(%11 : tensor<64x64xf32>) -> tensor<64x64xf32>
  %45 = hivm.hir.vexp ins(%44 : tensor<64x64xf32>) outs(%11 : tensor<64x64xf32>) -> tensor<64x64xf32>
  %46 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%expanded_6 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %47 = hivm.hir.vreduce <sum> ins(%45 : tensor<64x64xf32>) outs(%46 : tensor<64x1xf32>) reduce_dims = [1] -> tensor<64x1xf32>
  %48 = hivm.hir.vmul ins(%40, %cst_5 : tensor<64x1xf32>, f32) outs(%expanded_11 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %49 = hivm.hir.vadd ins(%48, %cst_1 : tensor<64x1xf32>, f32) outs(%expanded_10 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %50 = hivm.hir.vmul ins(%49, %cst_3 : tensor<64x1xf32>, f32) outs(%expanded_9 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %51 = hivm.hir.vexp ins(%50 : tensor<64x1xf32>) outs(%expanded_8 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %52 = hivm.hir.vadd ins(%51, %47 : tensor<64x1xf32>, tensor<64x1xf32>) outs(%expanded_18 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %53 = hivm.hir.vmul ins(%51, %cst_0 : tensor<64x1xf32>, f32) outs(%8 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %54 = hivm.hir.vbrc ins(%53 : tensor<64x1xf32>) outs(%11 : tensor<64x64xf32>) broadcast_dims = [1] -> tensor<64x64xf32>
  %alloc_23 = memref.alloc() : memref<64x64xf16>
  %55 = bufferization.to_tensor %alloc_23 restrict writable : memref<64x64xf16>
  %56 = hivm.hir.vcast ins(%45 : tensor<64x64xf32>) outs(%29 : tensor<64x64xf16>) -> tensor<64x64xf16>
  %57 = hivm.hir.get_block_idx -> i64
  %58 = arith.index_cast %57 : i64 to index
  %59 = affine.apply affine_map<(d0)[s0] -> (d0 * 40960 + s0)>(%58)[%c16384]
  %view_24 = memref.view %arg1[%59][] : memref<?xi8> to memref<64x64xf16>
  %60 = bufferization.to_tensor %view_24 restrict writable : memref<64x64xf16>
  %61 = hivm.hir.store ins(%56 : tensor<64x64xf16>) outs(%60 : tensor<64x64xf16>) -> tensor<64x64xf16>
  annotation.mark %61 : tensor<64x64xf16>
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE2>] flag = 0
  %62 = tensor.empty() : tensor<64x64xf16>
  %63 = tensor.empty() : tensor<64x64xf32>
  %64 = hivm.hir.get_block_idx -> i64
  %65 = arith.index_cast %64 : i64 to index
  %66 = affine.apply affine_map<(d0)[s0] -> (d0 * 40960 + s0)>(%65)[%c24576]
  %view_25 = memref.view %arg1[%66][] : memref<?xi8> to memref<64x64xf32>
  %67 = bufferization.to_tensor %view_25 restrict writable : memref<64x64xf32>
  %68 = tensor.empty() : tensor<64x64xf32>
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = 0
  %69 = hivm.hir.load ins(%67 : tensor<64x64xf32>) outs(%68 : tensor<64x64xf32>) -> tensor<64x64xf32>
  %70 = tensor.empty() : tensor<64x64xf32>
  %71 = hivm.hir.vadd ins(%69, %54 : tensor<64x64xf32>, tensor<64x64xf32>) outs(%70 : tensor<64x64xf32>) -> tensor<64x64xf32>
  %72 = hivm.hir.vmul ins(%40, %extracted : tensor<64x1xf32>, f32) outs(%expanded_13 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %73 = hivm.hir.vdiv ins(%72, %cst_2 : tensor<64x1xf32>, f32) outs(%expanded_14 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %74 = hivm.hir.vln ins(%52 : tensor<64x1xf32>) outs(%expanded_17 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %75 = tensor.empty() : tensor<64xf32>
  %expanded_26 = tensor.expand_shape %75 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %76 = hivm.hir.vbrc ins(%cst_4 : f32) outs(%expanded_26 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %77 = hivm.hir.vln ins(%76 : tensor<64x1xf32>) outs(%expanded_7 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %78 = hivm.hir.vdiv ins(%74, %77 : tensor<64x1xf32>, tensor<64x1xf32>) outs(%expanded_16 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %79 = hivm.hir.vadd ins(%73, %78 : tensor<64x1xf32>, tensor<64x1xf32>) outs(%expanded_15 : tensor<64x1xf32>) -> tensor<64x1xf32>
  %80 = hivm.hir.vbrc ins(%52 : tensor<64x1xf32>) outs(%11 : tensor<64x64xf32>) broadcast_dims = [1] -> tensor<64x64xf32>
  %81 = hivm.hir.vdiv ins(%71, %80 : tensor<64x64xf32>, tensor<64x64xf32>) outs(%11 : tensor<64x64xf32>) -> tensor<64x64xf32>
  %82 = arith.muli %3, %c64_i32 : i32
  %83 = arith.index_cast %82 : i32 to index
  %84 = arith.addi %83, %21 : index
  %reinterpret_cast_27 = memref.reinterpret_cast %arg5 to offset: [%84], sizes: [64, 1], strides: [1, 1] : memref<?xf32> to memref<64x1xf32, strided<[1, 1], offset: ?>>
  hivm.hir.store ins(%79 : tensor<64x1xf32>) outs(%reinterpret_cast_27 : memref<64x1xf32, strided<[1, 1], offset: ?>>)
  %85 = hivm.hir.vcast ins(%81 : tensor<64x64xf32>) outs(%29 : tensor<64x64xf16>) -> tensor<64x64xf16>
  hivm.hir.store ins(%85 : tensor<64x64xf16>) outs(%reinterpret_cast_21 : memref<64x64xf16, strided<[64, 1], offset: ?>>)
  return
}

// -----

// CHECK-LABEL:   func.func @matmul_x_w_bias_down_up_fused_layer_1_kernel_mix_aiv(
#map = affine_map<(d0)[s0] -> (d0 * 3072 + s0)>
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 24 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 24 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 48 : i32>>>, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @matmul_x_w_bias_down_up_fused_layer_1_kernel_mix_aiv(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32}, %arg5: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: memref<?xf16> {tt.divisibility = 16 : i32}, %arg7: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg8: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg9: i32 {tt.divisibility = 16 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}, %arg12: i32 {tt.divisibility = 16 : i32}, %arg13: i32 {tt.divisibility = 16 : i32}, %arg14: i32 {tt.divisibility = 16 : i32}, %arg15: i32 {tt.divisibility = 16 : i32}, %arg16: i32 {tt.divisibility = 16 : i32}, %arg17: i32, %arg18: i32, %arg19: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, true, false, false, false, false, false, false, false, false, false, false, false]> : vector<20xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c0_i32 = arith.constant 0 : i32
    %c15_i32 = arith.constant 15 : i32
    %c16_i32 = arith.constant 16 : i32
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c1_i32 = arith.constant 1 : i32
    %true = arith.constant true
    %c32 = arith.constant 32 : index
    %c1024 = arith.constant 1024 : index
    %c2048 = arith.constant 2048 : index
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %0 = hivm.hir.get_block_idx -> i64
    %1 = arith.trunci %0 : i64 to i32
    %2 = arith.divsi %1, %arg19 : i32
    %3 = arith.remsi %2, %arg18 : i32
    %4 = arith.muli %arg19, %arg18 : i32
    %5 = arith.divsi %1, %4 : i32
    %6 = arith.remsi %5, %arg17 : i32
    %7 = tensor.empty() : tensor<16x16xf32>
    %8 = arith.muli %6, %c16_i32 : i32
    %9 = arith.muli %3, %c16_i32 : i32
    %10 = arith.index_cast %8 : i32 to index
    %11 = arith.index_cast %arg12 : i32 to index
    %12 = arith.muli %10, %11 : index
    %13 = arith.index_cast %arg13 : i32 to index
    %14 = arith.index_cast %9 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [%14], sizes: [16], strides: [1] : memref<?xf16> to memref<16xf16, strided<[1], offset: ?>>
    %15 = arith.index_cast %arg14 : i32 to index
    %16 = arith.index_cast %arg15 : i32 to index
    %reinterpret_cast_0 = memref.reinterpret_cast %arg7 to offset: [%14], sizes: [32, 16], strides: [%16, 1] : memref<?xf16> to memref<32x16xf16, strided<[?, 1], offset: ?>>
    %17 = arith.index_cast %arg16 : i32 to index
    %18 = arith.muli %10, %17 : index
    %19 = arith.addi %18, %14 : index
    %reinterpret_cast_1 = memref.reinterpret_cast %arg8 to offset: [%19], sizes: [16, 16], strides: [%17, 1] : memref<?xf32> to memref<16x16xf32, strided<[?, 1], offset: ?>>
    %20 = arith.addi %arg11, %c15_i32 : i32
    %21 = arith.divsi %20, %c16_i32 : i32
    %22 = arith.muli %arg13, %c16_i32 : i32
    %23 = arith.muli %arg14, %c16_i32 : i32
    %reinterpret_cast_2 = memref.reinterpret_cast %arg3 to offset: [%12], sizes: [16, 16], strides: [%11, 1] : memref<?xf16> to memref<16x16xf16, strided<[?, 1], offset: ?>>
    %cast = memref.cast %reinterpret_cast_2 : memref<16x16xf16, strided<[?, 1], offset: ?>> to memref<16x16xf16, strided<[?, ?], offset: ?>>
    %reinterpret_cast_3 = memref.reinterpret_cast %arg4 to offset: [%14], sizes: [16, 16], strides: [%13, 1] : memref<?xf16> to memref<16x16xf16, strided<[?, 1], offset: ?>>
    %cast_4 = memref.cast %reinterpret_cast_3 : memref<16x16xf16, strided<[?, 1], offset: ?>> to memref<16x16xf16, strided<[?, ?], offset: ?>>
    %reinterpret_cast_5 = memref.reinterpret_cast %arg6 to offset: [0], sizes: [16, 32], strides: [%15, 1] : memref<?xf16> to memref<16x32xf16, strided<[?, 1]>>
    %cast_6 = memref.cast %reinterpret_cast_5 : memref<16x32xf16, strided<[?, 1]>> to memref<16x32xf16, strided<[?, ?], offset: ?>>
    %24 = tensor.empty() : tensor<16x16xf32>
    %25 = tensor.empty() : tensor<16x32xf32>
    %26:11 = scf.for %arg20 = %c0_i32 to %21 step %c1_i32 iter_args(%arg21 = %24, %arg22 = %25, %arg23 = %cast, %arg24 = %cast_4, %arg25 = %cast_6, %arg26 = %12, %arg27 = %c0, %arg28 = %14, %arg29 = %c0, %arg30 = %c0, %arg31 = %c0) -> (tensor<16x16xf32>, tensor<16x32xf32>, memref<16x16xf16, strided<[?, ?], offset: ?>>, memref<16x16xf16, strided<[?, ?], offset: ?>>, memref<16x32xf16, strided<[?, ?], offset: ?>>, index, index, index, index, index, index)  : i32 {
      %alloc_10 = memref.alloc() : memref<16x16xf16>
      %53 = bufferization.to_tensor %alloc_10 restrict writable : memref<16x16xf16>
      %alloc_11 = memref.alloc() : memref<16x16xf16>
      %54 = bufferization.to_tensor %alloc_11 restrict writable : memref<16x16xf16>
      %alloc_12 = memref.alloc() : memref<16x32xf16>
      %55 = bufferization.to_tensor %alloc_12 restrict writable : memref<16x32xf16>
      %56 = arith.cmpi eq, %arg20, %c0_i32 : i32
      %57 = arith.cmpi eq, %arg20, %c0_i32 : i32
      %58 = arith.addi %arg26, %c16 : index
      %59 = arith.addi %58, %arg27 : index
      %reinterpret_cast_13 = memref.reinterpret_cast %arg3 to offset: [%59], sizes: [16, 16], strides: [%11, 1] : memref<?xf16> to memref<16x16xf16, strided<[?, 1], offset: ?>>
      %cast_14 = memref.cast %reinterpret_cast_13 : memref<16x16xf16, strided<[?, 1], offset: ?>> to memref<16x16xf16, strided<[?, ?], offset: ?>>
      %60 = arith.index_cast %22 : i32 to index
      %61 = arith.addi %arg28, %60 : index
      %62 = arith.addi %61, %arg29 : index
      %reinterpret_cast_15 = memref.reinterpret_cast %arg4 to offset: [%62], sizes: [16, 16], strides: [%13, 1] : memref<?xf16> to memref<16x16xf16, strided<[?, 1], offset: ?>>
      %cast_16 = memref.cast %reinterpret_cast_15 : memref<16x16xf16, strided<[?, 1], offset: ?>> to memref<16x16xf16, strided<[?, ?], offset: ?>>
      %63 = arith.index_cast %23 : i32 to index
      %64 = arith.addi %arg30, %63 : index
      %65 = arith.addi %64, %arg31 : index
      %reinterpret_cast_17 = memref.reinterpret_cast %arg6 to offset: [%65], sizes: [16, 32], strides: [%15, 1] : memref<?xf16> to memref<16x32xf16, strided<[?, 1], offset: ?>>
      %cast_18 = memref.cast %reinterpret_cast_17 : memref<16x32xf16, strided<[?, 1], offset: ?>> to memref<16x32xf16, strided<[?, ?], offset: ?>>
      scf.yield %arg21, %arg22, %cast_14, %cast_16, %cast_18, %59, %c0, %62, %c0, %65, %c0 : tensor<16x16xf32>, tensor<16x32xf32>, memref<16x16xf16, strided<[?, ?], offset: ?>>, memref<16x16xf16, strided<[?, ?], offset: ?>>, memref<16x32xf16, strided<[?, ?], offset: ?>>, index, index, index, index, index, index
    }
    %27 = hivm.hir.get_block_idx -> i64
    %28 = arith.index_cast %27 : i64 to index
    %29 = affine.apply #map(%28)[%c0]
    %view = memref.view %arg2[%29][] : memref<?xi8> to memref<16x16xf32>
    %30 = bufferization.to_tensor %view restrict writable : memref<16x16xf32>
    %31 = tensor.empty() : tensor<16x16xf32>
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = 0
    %32 = hivm.hir.load ins(%30 : tensor<16x16xf32>) outs(%31 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %alloc = memref.alloc() : memref<16xf16>
    hivm.hir.load ins(%reinterpret_cast : memref<16xf16, strided<[1], offset: ?>>) outs(%alloc : memref<16xf16>)
    // CHECK:           %[[VAL_23:.*]] = bufferization.to_tensor %alloc
    // CHECK-NOT:       %[[VAL_24:.*]] = tensor.extract_slice %[[VAL_23]]
    %33 = bufferization.to_tensor %alloc restrict writable : memref<16xf16>
    %34 = tensor.empty() : tensor<16xf32>
    %35 = hivm.hir.vcast ins(%33 : tensor<16xf16>) outs(%34 : tensor<16xf32>) -> tensor<16xf32>
    %expanded = tensor.expand_shape %35 [[0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
    %36 = hivm.hir.vbrc ins(%expanded : tensor<1x16xf32>) outs(%7 : tensor<16x16xf32>) broadcast_dims = [0] -> tensor<16x16xf32>
    %37 = hivm.hir.vadd ins(%32, %36 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%7 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %alloc_7 = memref.alloc() : memref<32x16xf16>
    %38 = bufferization.to_tensor %alloc_7 restrict writable : memref<32x16xf16>
    %39 = hivm.hir.get_block_idx -> i64
    %40 = arith.index_cast %39 : i64 to index
    %41 = affine.apply #map(%40)[%c1024]
    %view_8 = memref.view %arg2[%41][] : memref<?xi8> to memref<16x32xf16>
    %42 = bufferization.to_tensor %view_8 restrict writable : memref<16x32xf16>
    %43 = tensor.empty() : tensor<16x32xf16>
    %44 = tensor.empty() : tensor<16x16xf32>
    %45 = hivm.hir.get_block_idx -> i64
    %46 = arith.index_cast %45 : i64 to index
    %47 = affine.apply #map(%46)[%c2048]
    %view_9 = memref.view %arg2[%47][] : memref<?xi8> to memref<16x16xf32>
    %48 = bufferization.to_tensor %view_9 restrict writable : memref<16x16xf32>
    %49 = tensor.empty() : tensor<16x16xf32>
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = 0
    %50 = hivm.hir.load ins(%48 : tensor<16x16xf32>) outs(%49 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %51 = tensor.empty() : tensor<16x16xf32>
    %52 = hivm.hir.vadd ins(%50, %37 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%51 : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%52 : tensor<16x16xf32>) outs(%reinterpret_cast_1 : memref<16x16xf32, strided<[?, 1], offset: ?>>)
    return
  }
}

// -----

// CHECK-LABEL:   func.func @fa_with_cvPipeline
// CHECK:           %[[VAL_23:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_24:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_25:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_26:.*]] = %[[VAL_23]] to %[[VAL_25]] step %[[VAL_24]] {
// CHECK:             %[[VAL_61:.*]] = hivm.hir.load ins(%[[VAL_59:.*]] : tensor<64x256xf32>) outs(%[[VAL_60:.*]] : tensor<64x256xf32>) -> tensor<64x256xf32>
// CHECK:             %[[VAL_103:.*]] = hivm.hir.load ins(%[[VAL_102:.*]] : tensor<64x64xf32>) outs(%[[VAL_60:.*]] : tensor<64x64xf32>) -> tensor<64x64xf32>
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
#map = affine_map<(d0)[s0] -> (d0 * 458752 + s0)>
#map1 = affine_map<(d0, d1, d2) -> (d0 + d1, 4096)>
#map2 = affine_map<(d0, d1)[s0] -> ((d0 - d1) floordiv s0)>
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 24 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 24 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 48 : i32>>>, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @fa_with_cvPipeline(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32}, %arg5: memref<?xf16> {tt.divisibility = 16 : i32}, %arg6: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg7: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg8: f32, %arg9: i32, %arg10: i32, %arg11: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, false, false, false, false]> : vector<12xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c6 = arith.constant 6 : index
    %c4 = arith.constant 4 : index
    %c2 = arith.constant 2 : index
    %true = arith.constant true
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c4096_i32 = arith.constant 4096 : i32
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c262144_i64 = arith.constant 262144 : i64
    %c8388608_i64 = arith.constant 8388608 : i64
    %c32_i32 = arith.constant 32 : i32
    %c64 = arith.constant 64 : index
    %c0 = arith.constant 0 : index
    %c16384 = arith.constant 16384 : index
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    %c1 = arith.constant 1 : index
    %c512 = arith.constant 512 : index
    %c512_i32 = arith.constant 512 : i32
    %c196608 = arith.constant 196608 : index
    %c131072 = arith.constant 131072 : index
    %c4096 = arith.constant 4096 : index
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %0 = arith.muli %arg9, %arg10 : i32
    %1 = arith.muli %0, %arg11 : i32
    annotation.mark %1 {logical_block_num} : i32
    %2 = hivm.hir.get_block_idx -> i64
    %3 = arith.trunci %2 : i64 to i32
    %4 = arith.divsi %3, %arg11 : i32
    %5 = arith.remsi %4, %arg10 : i32
    %6 = arith.muli %arg11, %arg10 : i32
    %7 = arith.divsi %3, %6 : i32
    %8 = arith.remsi %7, %arg9 : i32
    %9 = tensor.empty() : tensor<128xf32>
    %10 = hivm.hir.vbrc ins(%cst : f32) outs(%9 : tensor<128xf32>) -> tensor<128xf32>
    %11 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%9 : tensor<128xf32>) -> tensor<128xf32>
    %12 = tensor.empty() : tensor<128x256xf32>
    %13 = tensor.empty() : tensor<128x64xf32>
    %14 = hivm.hir.vbrc ins(%cst_1 : f32) outs(%13 : tensor<128x64xf32>) -> tensor<128x64xf32>
    %15 = arith.divsi %5, %c32_i32 : i32
    %16 = arith.remsi %5, %c32_i32 : i32
    %17 = arith.extsi %15 : i32 to i64
    %18 = arith.muli %17, %c8388608_i64 : i64
    %19 = arith.extsi %16 : i32 to i64
    %20 = arith.muli %19, %c262144_i64 : i64
    %21 = arith.addi %18, %20 : i64
    %22 = arith.index_cast %21 : i64 to index
    %23 = arith.muli %8, %c128_i32 : i32
    %24 = arith.index_cast %23 : i32 to index
    %25 = arith.muli %24, %c64 : index
    %26 = arith.addi %25, %22 : index
    %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [%26], sizes: [128, 64], strides: [64, 1] : memref<?xf16> to memref<128x64xf16, strided<[64, 1], offset: ?>>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg7 to offset: [%26], sizes: [128, 64], strides: [64, 1] : memref<?xf16> to memref<128x64xf16, strided<[64, 1], offset: ?>>
    %alloc = memref.alloc() : memref<128x64xf16>
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = 0
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = 1
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = 6
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = 7
    %27 = bufferization.to_tensor %alloc restrict writable : memref<128x64xf16>
    %reinterpret_cast_3 = memref.reinterpret_cast %arg5 to offset: [%22], sizes: [256, 64], strides: [64, 1] : memref<?xf16> to memref<256x64xf16, strided<[64, 1], offset: ?>>
    %cast = memref.cast %reinterpret_cast_3 : memref<256x64xf16, strided<[64, 1], offset: ?>> to memref<256x64xf16, strided<[?, ?], offset: ?>>
    %reinterpret_cast_4 = memref.reinterpret_cast %arg4 to offset: [%22], sizes: [256, 64], strides: [64, 1] : memref<?xf16> to memref<256x64xf16, strided<[64, 1], offset: ?>>
    %cast_5 = memref.cast %reinterpret_cast_4 : memref<256x64xf16, strided<[64, 1], offset: ?>> to memref<256x64xf16, strided<[?, ?], offset: ?>>
    %28:9 = scf.for %arg12 = %c0_i32 to %c4096_i32 step %c512_i32 iter_args(%arg13 = %10, %arg14 = %14, %arg15 = %11, %arg16 = %cast, %arg17 = %cast_5, %arg18 = %22, %arg19 = %c0, %arg20 = %22, %arg21 = %c0) -> (tensor<128xf32>, tensor<128x64xf32>, tensor<128xf32>, memref<256x64xf16, strided<[?, ?], offset: ?>>, memref<256x64xf16, strided<[?, ?], offset: ?>>, index, index, index, index)  : i32 {
      %38 = hivm.hir.get_block_idx -> i64
      %39 = arith.index_cast %38 : i64 to index
      %40 = affine.apply #map(%39)[%c196608]
      %view = memref.view %arg2[%40][] : memref<?xi8> to memref<2x128x256xf32>
      %41 = hivm.hir.get_block_idx -> i64
      %42 = arith.index_cast %41 : i64 to index
      %43 = affine.apply #map(%42)[%c131072]
      %view_7 = memref.view %arg2[%43][] : memref<?xi8> to memref<2x128x64xf32>
      %44 = hivm.hir.get_block_idx -> i64
      %45 = arith.index_cast %44 : i64 to index
      %46 = affine.apply #map(%45)[%c0]
      %view_8 = memref.view %arg2[%46][] : memref<?xi8> to memref<2x128x256xf16>
      %47 = arith.index_cast %arg12 : i32 to index
      %48 = affine.min #map1(%47, %c512, %c4096)
      %49 = affine.apply #map2(%48, %47)[%c256]
      annotation.mark %view : memref<2x128x256xf32>
      annotation.mark %view_8 : memref<2x128x256xf16>
      annotation.mark %view_7 : memref<2x128x64xf32>
      %50:2 = scf.for %arg22 = %c0 to %c0 step %c1 iter_args(%arg23 = %arg17, %arg24 = %arg20) -> (memref<256x64xf16, strided<[?, ?], offset: ?>>, index) {
        %alloc_9 = memref.alloc() : memref<256x64xf16>
        %58 = bufferization.to_tensor %alloc_9 restrict writable : memref<256x64xf16>
        %59 = tensor.empty() : tensor<128x256xf32>
        %subview = memref.subview %view[%arg22, 0, 0] [1, 128, 256] [1, 1, 1] : memref<2x128x256xf32> to memref<1x128x256xf32, strided<[32768, 256, 1], offset: ?>>
        %collapse_shape = memref.collapse_shape %subview [[0, 1], [2]] : memref<1x128x256xf32, strided<[32768, 256, 1], offset: ?>> into memref<128x256xf32, strided<[256, 1], offset: ?>>
        %60 = arith.index_cast %arg22 : index to i64
        %61 = arith.addi %arg22, %c2 : index
        %62 = arith.index_cast %61 : index to i64
        %63 = arith.addi %arg24, %c16384 : index
        %64 = arith.addi %63, %arg21 : index
        %reinterpret_cast_10 = memref.reinterpret_cast %arg4 to offset: [%64], sizes: [256, 64], strides: [64, 1] : memref<?xf16> to memref<256x64xf16, strided<[64, 1], offset: ?>>
        %cast_11 = memref.cast %reinterpret_cast_10 : memref<256x64xf16, strided<[64, 1], offset: ?>> to memref<256x64xf16, strided<[?, ?], offset: ?>>
        scf.yield %cast_11, %64 : memref<256x64xf16, strided<[?, ?], offset: ?>>, index
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>, multibuffer_unroll_factor = 2 : i32}
      %51 = bufferization.to_tensor %view restrict : memref<2x128x256xf32>
      %52 = tensor.empty() : tensor<2x128x64xf32>
      %53:3 = scf.for %arg22 = %c0 to %49 step %c1 iter_args(%arg23 = %arg15, %arg24 = %arg13, %arg25 = %52) -> (tensor<128xf32>, tensor<128xf32>, tensor<2x128x64xf32>) {
        %58 = tensor.empty() : tensor<128x256xf32>
        %extracted_slice = tensor.extract_slice %51[%arg22, 0, 0] [1, 128, 256] [1, 1, 1] : tensor<2x128x256xf32> to tensor<128x256xf32>
        %59 = arith.addi %arg22, %c2 : index
        %60 = arith.index_cast %59 : index to i64
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %60
        %61 = hivm.hir.load ins(%extracted_slice : tensor<128x256xf32>) outs(%58 : tensor<128x256xf32>) -> tensor<128x256xf32>
        %62 = tensor.empty() : tensor<128x256xf32>
        %extracted_slice_9 = tensor.extract_slice %51[%arg22, 0, 0] [1, 128, 256] [1, 1, 1] : tensor<2x128x256xf32> to tensor<128x256xf32>
        %63 = arith.index_cast %arg22 : index to i64
        %64 = hivm.hir.load ins(%extracted_slice_9 : tensor<128x256xf32>) outs(%62 : tensor<128x256xf32>) -> tensor<128x256xf32>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = %63
        %expanded_10 = tensor.expand_shape %11 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
        %65 = hivm.hir.vreduce <max> ins(%61 : tensor<128x256xf32>) outs(%expanded_10 : tensor<128x1xf32>) reduce_dims = [1] -> tensor<128x1xf32>
        %collapsed = tensor.collapse_shape %65 [[0, 1]] : tensor<128x1xf32> into tensor<128xf32>
        %66 = hivm.hir.vmul ins(%collapsed, %arg8 : tensor<128xf32>, f32) outs(%9 : tensor<128xf32>) -> tensor<128xf32>
        %67 = hivm.hir.vmax ins(%arg23, %66 : tensor<128xf32>, tensor<128xf32>) outs(%9 : tensor<128xf32>) -> tensor<128xf32>
        %68 = hivm.hir.vmul ins(%64, %arg8 : tensor<128x256xf32>, f32) outs(%12 : tensor<128x256xf32>) -> tensor<128x256xf32>
        %expanded_11 = tensor.expand_shape %67 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
        %69 = hivm.hir.vbrc ins(%expanded_11 : tensor<128x1xf32>) outs(%12 : tensor<128x256xf32>) broadcast_dims = [1] -> tensor<128x256xf32>
        %70 = hivm.hir.vsub ins(%68, %69 : tensor<128x256xf32>, tensor<128x256xf32>) outs(%12 : tensor<128x256xf32>) -> tensor<128x256xf32>
        %71 = hivm.hir.vexp ins(%70 : tensor<128x256xf32>) outs(%12 : tensor<128x256xf32>) -> tensor<128x256xf32>
        %72 = tensor.empty() : tensor<128x256xf16>
        %73 = hivm.hir.vcast ins(%71 : tensor<128x256xf32>) outs(%72 : tensor<128x256xf16>) -> tensor<128x256xf16>
        %subview = memref.subview %view_8[%arg22, 0, 0] [1, 128, 256] [1, 1, 1] : memref<2x128x256xf16> to memref<1x128x256xf16, strided<[32768, 256, 1], offset: ?>>
        %collapse_shape = memref.collapse_shape %subview [[0, 1], [2]] : memref<1x128x256xf16, strided<[32768, 256, 1], offset: ?>> into memref<128x256xf16, strided<[256, 1], offset: ?>>
        %74 = arith.addi %arg22, %c4 : index
        %75 = arith.index_cast %74 : index to i64
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_MTE3>] flag = %75
        %76 = arith.addi %arg22, %c2 : index
        %77 = arith.index_cast %76 : index to i64
        hivm.hir.store ins(%73 : tensor<128x256xf16>) outs(%collapse_shape : memref<128x256xf16, strided<[256, 1], offset: ?>>)
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %77
        %78 = hivm.hir.vbrc ins(%cst_1 : f32) outs(%9 : tensor<128xf32>) -> tensor<128xf32>
        %expanded_12 = tensor.expand_shape %78 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
        %79 = hivm.hir.vreduce <sum> ins(%71 : tensor<128x256xf32>) outs(%expanded_12 : tensor<128x1xf32>) reduce_dims = [1] -> tensor<128x1xf32>
        %collapsed_13 = tensor.collapse_shape %79 [[0, 1]] : tensor<128x1xf32> into tensor<128xf32>
        %80 = hivm.hir.vsub ins(%arg23, %67 : tensor<128xf32>, tensor<128xf32>) outs(%9 : tensor<128xf32>) -> tensor<128xf32>
        %81 = hivm.hir.vexp ins(%80 : tensor<128xf32>) outs(%9 : tensor<128xf32>) -> tensor<128xf32>
        %82 = hivm.hir.vmul ins(%arg24, %81 : tensor<128xf32>, tensor<128xf32>) outs(%9 : tensor<128xf32>) -> tensor<128xf32>
        %83 = hivm.hir.vadd ins(%82, %collapsed_13 : tensor<128xf32>, tensor<128xf32>) outs(%9 : tensor<128xf32>) -> tensor<128xf32>
        %expanded_14 = tensor.expand_shape %81 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
        %extracted_slice_15 = tensor.extract_slice %arg25[%arg22, 0, 0] [1, 128, 64] [1, 1, 1] : tensor<2x128x64xf32> to tensor<128x64xf32>
        %84 = hivm.hir.vbrc ins(%expanded_14 : tensor<128x1xf32>) outs(%extracted_slice_15 : tensor<128x64xf32>) broadcast_dims = [1] -> tensor<128x64xf32>
        %inserted_slice = tensor.insert_slice %84 into %arg25[%arg22, 0, 0] [1, 128, 64] [1, 1, 1] : tensor<128x64xf32> into tensor<2x128x64xf32>
        scf.yield %67, %83, %inserted_slice : tensor<128xf32>, tensor<128xf32>, tensor<2x128x64xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, multibuffer_unroll_factor = 2 : i32}
      %54 = bufferization.to_tensor %view_8 restrict : memref<2x128x256xf16>
      %55:2 = scf.for %arg22 = %c0 to %c0 step %c1 iter_args(%arg23 = %arg16, %arg24 = %arg18) -> (memref<256x64xf16, strided<[?, ?], offset: ?>>, index) {
        %58 = tensor.empty() : tensor<128x256xf16>
        %extracted_slice = tensor.extract_slice %54[%arg22, 0, 0] [1, 128, 256] [1, 1, 1] : tensor<2x128x256xf16> to tensor<128x256xf16>
        %59 = arith.addi %arg22, %c2 : index
        %60 = arith.index_cast %59 : index to i64
        %61 = arith.addi %arg22, %c4 : index
        %62 = arith.index_cast %61 : index to i64
        %alloc_9 = memref.alloc() : memref<256x64xf16>
        %63 = bufferization.to_tensor %alloc_9 restrict writable : memref<256x64xf16>
        %64 = tensor.empty() : tensor<128x64xf32>
        %subview = memref.subview %view_7[%arg22, 0, 0] [1, 128, 64] [1, 1, 1] : memref<2x128x64xf32> to memref<1x128x64xf32, strided<[8192, 64, 1], offset: ?>>
        %collapse_shape = memref.collapse_shape %subview [[0, 1], [2]] : memref<1x128x64xf32, strided<[8192, 64, 1], offset: ?>> into memref<128x64xf32, strided<[64, 1], offset: ?>>
        %65 = arith.addi %arg22, %c6 : index
        %66 = arith.index_cast %65 : index to i64
        %67 = arith.addi %arg22, %c2 : index
        %68 = arith.index_cast %67 : index to i64
        %69 = arith.addi %arg24, %c16384 : index
        %70 = arith.addi %69, %arg19 : index
        %reinterpret_cast_10 = memref.reinterpret_cast %arg5 to offset: [%70], sizes: [256, 64], strides: [64, 1] : memref<?xf16> to memref<256x64xf16, strided<[64, 1], offset: ?>>
        %cast_11 = memref.cast %reinterpret_cast_10 : memref<256x64xf16, strided<[64, 1], offset: ?>> to memref<256x64xf16, strided<[?, ?], offset: ?>>
        scf.yield %cast_11, %70 : memref<256x64xf16, strided<[?, ?], offset: ?>>, index
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>, multibuffer_unroll_factor = 2 : i32}
      %56 = bufferization.to_tensor %view_7 restrict : memref<2x128x64xf32>
      %57 = scf.for %arg22 = %c0 to %49 step %c1 iter_args(%arg23 = %arg14) -> (tensor<128x64xf32>) {
        %extracted_slice = tensor.extract_slice %53#2[%arg22, 0, 0] [1, 128, 64] [1, 1, 1] : tensor<2x128x64xf32> to tensor<128x64xf32>
        %58 = hivm.hir.vmul ins(%arg23, %extracted_slice : tensor<128x64xf32>, tensor<128x64xf32>) outs(%13 : tensor<128x64xf32>) -> tensor<128x64xf32>
        %59 = tensor.empty() : tensor<128x64xf32>
        %extracted_slice_9 = tensor.extract_slice %56[%arg22, 0, 0] [1, 128, 64] [1, 1, 1] : tensor<2x128x64xf32> to tensor<128x64xf32>
        %60 = arith.addi %arg22, %c2 : index
        %61 = arith.index_cast %60 : index to i64
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %61
        %62 = arith.addi %arg22, %c6 : index
        %63 = arith.index_cast %62 : index to i64
        %64 = hivm.hir.load ins(%extracted_slice_9 : tensor<128x64xf32>) outs(%59 : tensor<128x64xf32>) -> tensor<128x64xf32>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = %63
        %65 = tensor.empty() : tensor<128x64xf32>
        %66 = hivm.hir.vadd ins(%64, %58 : tensor<128x64xf32>, tensor<128x64xf32>) outs(%65 : tensor<128x64xf32>) -> tensor<128x64xf32>
        scf.yield %66 : tensor<128x64xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, multibuffer_unroll_factor = 2 : i32}
      scf.yield %53#1, %57, %53#0, %55#0, %50#0, %55#1, %c0, %50#1, %c0 : tensor<128xf32>, tensor<128x64xf32>, tensor<128xf32>, memref<256x64xf16, strided<[?, ?], offset: ?>>, memref<256x64xf16, strided<[?, ?], offset: ?>>, index, index, index, index
    }
    %29 = hivm.hir.vln ins(%28#0 : tensor<128xf32>) outs(%9 : tensor<128xf32>) -> tensor<128xf32>
    %30 = hivm.hir.vadd ins(%28#2, %29 : tensor<128xf32>, tensor<128xf32>) outs(%9 : tensor<128xf32>) -> tensor<128xf32>
    %expanded = tensor.expand_shape %28#0 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
    %31 = hivm.hir.vbrc ins(%expanded : tensor<128x1xf32>) outs(%13 : tensor<128x64xf32>) broadcast_dims = [1] -> tensor<128x64xf32>
    %32 = hivm.hir.vdiv ins(%28#1, %31 : tensor<128x64xf32>, tensor<128x64xf32>) outs(%13 : tensor<128x64xf32>) -> tensor<128x64xf32>
    %33 = arith.muli %5, %c4096_i32 : i32
    %34 = arith.index_cast %33 : i32 to index
    %35 = arith.addi %34, %24 : index
    %reinterpret_cast_6 = memref.reinterpret_cast %arg6 to offset: [%35], sizes: [128], strides: [1] : memref<?xf32> to memref<128xf32, strided<[1], offset: ?>>
    hivm.hir.store ins(%30 : tensor<128xf32>) outs(%reinterpret_cast_6 : memref<128xf32, strided<[1], offset: ?>>)
    %36 = tensor.empty() : tensor<128x64xf16>
    %37 = hivm.hir.vcast ins(%32 : tensor<128x64xf32>) outs(%36 : tensor<128x64xf16>) -> tensor<128x64xf16>
    hivm.hir.store ins(%37 : tensor<128x64xf16>) outs(%reinterpret_cast_2 : memref<128x64xf16, strided<[64, 1], offset: ?>>)
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_MTE3>] flag = 5
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_MTE3>] flag = 4
    return
  }
}

// -----

// CHECK-LABEL:   func.func @_hstu_attn_fwd_mix_aiv_ub2ub
// CHECK-DAG:           %[[VAL_23:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_24:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_25:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_26:.*]] = %[[VAL_23]] to %[[VAL_25]] step %[[VAL_24]] {
// CHECK:           hivm.hir.debug {debugtype = "print", hex = false, prefix = " qk: ", tcoretype = #hivm.tcore_type<VECTOR>, tiled_op} %[[VAL_29:.*]] : tensor<8x16xf32>
// CHECK:           %[[VAL_alloc_4:.*]] = memref.alloc() : memref<1x1x8x16xf16, #hivm.address_space<ub>>
// CHECK:           annotation.mark %[[VAL_alloc_4:.*]] {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>, hivm.tiling_dim = 2 : index, tiledAlloc} : memref<1x1x8x16xf16, #hivm.address_space<ub>>
// CHECK:           %[[VAL_memspacecast_5:.*]] = memref.memory_space_cast %[[VAL_alloc_4:.*]] : memref<1x1x8x16xf16, #hivm.address_space<ub>> to memref<1x1x8x16xf16>
// CHECK:           %[[VAL_40:.*]] = bufferization.to_tensor %[[VAL_memspacecast_5:.*]] restrict writable : memref<1x1x8x16xf16>
// CHECK:           hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_S>] flag = 2
// CHECK:           %[[VAL_41:.*]] = hivm.hir.copy ins(%38 : tensor<1x1x8x16xf16>) outs(%[[VAL_40:.*]] : tensor<1x1x8x16xf16>) {tiled_op} -> tensor<1x1x8x16xf16>
// CHECK:           annotation.mark %[[VAL_41:.*]] : tensor<1x1x8x16xf16>
func.func @_hstu_attn_fwd_mix_aiv_ub2ub(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xi64> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: memref<?xi64> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg8: i32 {tt.divisibility = 16 : i32}, %arg9: i32 {tt.divisibility = 16 : i32}, %arg10: i32 {tt.divisibility = 16 : i32}, %arg11: i32 {tt.divisibility = 16 : i32}, %arg12: i32 {tt.divisibility = 16 : i32}, %arg13: i32 {tt.divisibility = 16 : i32}, %arg14: i32 {tt.divisibility = 16 : i32}, %arg15: i32 {tt.divisibility = 16 : i32}, %arg16: f32, %arg17: i32 {tt.divisibility = 16 : i32}, %arg18: i32 {tt.divisibility = 16 : i32}, %arg19: i32, %arg20: i32, %arg21: i32 {tt.divisibility = 16 : i32}, %arg22: i32 {tt.divisibility = 16 : i32}, %arg23: i32 {tt.divisibility = 16 : i32}, %arg24: i32 {tt.divisibility = 16 : i32}, %arg25: i32 {tt.divisibility = 16 : i32}, %arg26: i32 {tt.divisibility = 16 : i32}, %arg27: i32 {tt.divisibility = 16 : i32}, %arg28: i32, %arg29: i32, %arg30: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[true, true, true, true, true, true, true, true, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false]> : vector<31xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, parallel_mode = "simd"} {
  %cst = arith.constant -1.000000e+00 : f32
  %c1 = arith.constant 1 : index
  %c0_i32 = arith.constant 0 : i32
  %c16_i32 = arith.constant 16 : i32
  %c0 = arith.constant 0 : index
  %cst_0 = arith.constant 1.000000e+00 : f32
  hivm.hir.set_ctrl false at ctrl[60]
  hivm.hir.set_ctrl true at ctrl[48]
  %0 = arith.muli %arg28, %arg29 : i32
  %1 = arith.muli %0, %arg30 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.divsi %3, %arg30 : i32
  %5 = arith.remsi %4, %arg29 : i32
  %6 = arith.muli %arg30, %arg29 : i32
  %7 = arith.divsi %3, %6 : i32
  %8 = arith.remsi %7, %arg28 : i32
  %9 = tensor.empty() : tensor<1xf32>
  %10 = tensor.empty() : tensor<16x16xf32>
  %11 = arith.divsi %5, %arg20 : i32
  %12 = arith.index_cast %11 : i32 to index
  %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [%12], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_S>] flag = 0
  %13 = memref.load %reinterpret_cast[%c0] : memref<1xi64, strided<[1], offset: ?>>
  %14 = arith.addi %12, %c1 : index
  %reinterpret_cast_1 = memref.reinterpret_cast %arg5 to offset: [%14], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
  %15 = memref.load %reinterpret_cast_1[%c0] : memref<1xi64, strided<[1], offset: ?>>
  %16 = arith.subi %15, %13 : i64
  %17 = arith.trunci %16 : i64 to i32
  %reinterpret_cast_2 = memref.reinterpret_cast %arg6 to offset: [%12], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
  %18 = memref.load %reinterpret_cast_2[%c0] : memref<1xi64, strided<[1], offset: ?>>
  %reinterpret_cast_3 = memref.reinterpret_cast %arg6 to offset: [%14], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
  %19 = memref.load %reinterpret_cast_3[%c0] : memref<1xi64, strided<[1], offset: ?>>
  %20 = arith.subi %19, %18 : i64
  %21 = arith.trunci %20 : i64 to i32
  %22 = arith.muli %8, %c16_i32 : i32
  %23 = arith.cmpi slt, %22, %17 : i32
  scf.if %23 {
    %24 = arith.sitofp %arg21 : i32 to f32
    %inserted = tensor.insert %24 into %9[%c0] : tensor<1xf32>
    %25 = tensor.empty() : tensor<1xf32>
    %26 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%25 : tensor<1xf32>) -> tensor<1xf32>
    %27 = hivm.hir.vdiv ins(%26, %inserted : tensor<1xf32>, tensor<1xf32>) outs(%9 : tensor<1xf32>) -> tensor<1xf32>
    %extracted = tensor.extract %27[%c0] : tensor<1xf32>
    %28:3 = scf.for %arg31 = %c0_i32 to %21 step %c16_i32 iter_args(%arg32 = %c0_i32, %arg33 = %c0_i32, %arg34 = %c0_i32) -> (i32, i32, i32)  : i32 {
      %alloc = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
      annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16x16xf32, #hivm.address_space<ub>>
      %memspacecast = memref.memory_space_cast %alloc : memref<16x16xf32, #hivm.address_space<ub>> to memref<16x16xf32>
      %29 = bufferization.to_tensor %memspacecast restrict writable : memref<16x16xf32>
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = 1
      %30 = hivm.hir.vmul ins(%29, %arg16 : tensor<16x16xf32>, f32) outs(%10 : tensor<16x16xf32>) -> tensor<16x16xf32>
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_S>] flag = 0
      hivm.hir.debug {debugtype = "print", hex = false, prefix = " qk: ", tcoretype = #hivm.tcore_type<VECTOR>} %30 : tensor<16x16xf32>
      %31 = hivm.hir.vmul ins(%30, %cst : tensor<16x16xf32>, f32) outs(%10 : tensor<16x16xf32>) -> tensor<16x16xf32>
      %32 = hivm.hir.vexp ins(%31 : tensor<16x16xf32>) outs(%10 : tensor<16x16xf32>) -> tensor<16x16xf32>
      %33 = hivm.hir.vadd ins(%32, %cst_0 : tensor<16x16xf32>, f32) outs(%10 : tensor<16x16xf32>) -> tensor<16x16xf32>
      %34 = hivm.hir.vdiv ins(%30, %33 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%10 : tensor<16x16xf32>) -> tensor<16x16xf32>
      %35 = hivm.hir.vmul ins(%34, %extracted : tensor<16x16xf32>, f32) outs(%10 : tensor<16x16xf32>) -> tensor<16x16xf32>
      %36 = tensor.empty() : tensor<16x16xf16>
      %37 = hivm.hir.vcast ins(%35 : tensor<16x16xf32>) outs(%36 : tensor<16x16xf16>) -> tensor<16x16xf16>
      %expanded = tensor.expand_shape %37 [[0, 1], [2, 3]] output_shape [1, 16, 1, 16] : tensor<16x16xf16> into tensor<1x16x1x16xf16>
      %38 = tensor.empty() : tensor<1x1x16x16xf16>
      %39 = hivm.hir.vtranspose ins(%expanded : tensor<1x16x1x16xf16>) outs(%38 : tensor<1x1x16x16xf16>) permutation = [2, 0, 1, 3] -> tensor<1x1x16x16xf16>
      %alloc_4 = memref.alloc() : memref<1x1x16x16xf16, #hivm.address_space<ub>>
      annotation.mark %alloc_4 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<1x1x16x16xf16, #hivm.address_space<ub>>
      %memspacecast_5 = memref.memory_space_cast %alloc_4 : memref<1x1x16x16xf16, #hivm.address_space<ub>> to memref<1x1x16x16xf16>
      %40 = bufferization.to_tensor %memspacecast_5 restrict writable : memref<1x1x16x16xf16>
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_S>] flag = 2
      %41 = hivm.hir.copy ins(%39 : tensor<1x1x16x16xf16>) outs(%40 : tensor<1x1x16x16xf16>) -> tensor<1x1x16x16xf16>
      annotation.mark %41 : tensor<1x1x16x16xf16>
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_S>] flag = 1
      %42 = arith.addi %arg32, %c16_i32 : i32
      %43 = arith.addi %arg33, %c16_i32 : i32
      %44 = arith.addi %arg34, %c16_i32 : i32
      scf.yield %42, %43, %44 : i32, i32, i32
    }
  }
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_S>] flag = 2
  return
}

// -----

// CHECK-LABEL: func.func @_hstu_attn_fwd_mix_aiv
// CHECK: %[[VAL_37:.*]] = memref.alloc() : memref<72x64xf32>
// CHECK: %[[VAL_38:.*]] = memref.subview %[[VAL_37:.*]][0, 0] [{{.*}}, 64] [1, 1] : memref<72x64xf32> to memref<?x64xf32, strided<[64, 1]>>
// CHECK: hivm.hir.load ins({{.*}} : memref<?x64xf32, strided<[256, 1], offset: ?>>) outs(%[[VAL_38:.*]] : memref<?x64xf32, strided<[64, 1]>>)
// CHECK: %[[VAL_39:.*]] = bufferization.to_tensor %[[VAL_37:.*]] restrict writable : memref<72x64xf32>
// CHECK: %[[VAL_45:.*]] = tensor.empty() : tensor<72x64xf16>
// CHECK: %[[VAL_46:.*]] = hivm.hir.vcast ins(%[[VAL_39:.*]] : tensor<72x64xf32>) outs(%[[VAL_45:.*]] : tensor<72x64xf16>) -> tensor<72x64xf16>
// CHECK-NOT: scf.if
// CHECK: hivm.hir.store
// CHECK-NOT: limit_sub_block_id0
func.func @_hstu_attn_fwd_mix_aiv(%arg0: memref<?xf32>, %arg1: memref<?xf16>, %arg2: i32, %arg3: i32, %arg4: i32) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, parallel_mode = "simd"} {
  %c144 = arith.constant 144 : index
  %0 = arith.muli %arg2, %arg3 : i32
  %1 = arith.muli %0, %arg4 : i32
  %2 = arith.index_cast %1 : i32 to index
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%2], sizes: [144, 64], strides: [256, 1] : memref<?xf32> to memref<144x64xf32, strided<[256, 1], offset: ?>>
  %alloc = memref.alloc() : memref<144x64xf32>
  %3 = arith.addi %2, %c144 : index
  %4 = arith.minsi %3, %2 : index
  %5 = arith.subi %4, %2 : index
  %subview = memref.subview %reinterpret_cast[0, 0] [%5, 64] [1, 1] : memref<144x64xf32, strided<[256, 1], offset: ?>> to memref<?x64xf32, strided<[256, 1], offset: ?>>
  %subview_0 = memref.subview %alloc[0, 0] [%5, 64] [1, 1] : memref<144x64xf32> to memref<?x64xf32, strided<[64, 1]>>
  hivm.hir.load ins(%subview : memref<?x64xf32, strided<[256, 1], offset: ?>>) outs(%subview_0 : memref<?x64xf32, strided<[64, 1]>>)
  %6 = bufferization.to_tensor %alloc restrict writable : memref<144x64xf32>
  %7 = tensor.empty() : tensor<144x64xf16>
  %8 = hivm.hir.vcast ins(%6 : tensor<144x64xf32>) outs(%7 : tensor<144x64xf16>) -> tensor<144x64xf16>
  %reinterpret_cast_1 = memref.reinterpret_cast %arg1 to offset: [%2], sizes: [144, 64], strides: [256, 1] : memref<?xf16> to memref<144x64xf16, strided<[256, 1], offset: ?>>
  %extracted_slice = tensor.extract_slice %8[0, 0] [%5, 64] [1, 1] : tensor<144x64xf16> to tensor<?x64xf16>
  %subview_2 = memref.subview %reinterpret_cast_1[0, 0] [%5, 64] [1, 1] : memref<144x64xf16, strided<[256, 1], offset: ?>> to memref<?x64xf16, strided<[256, 1], offset: ?>>
  hivm.hir.store ins(%extracted_slice : tensor<?x64xf16>) outs(%subview_2 : memref<?x64xf16, strided<[256, 1], offset: ?>>)
  return
}

// -----

// CHECK-LABEL: func.func @check_while
// CHECK: scf.for
// CHECK: scf.while
// CHECK: hivm.hir.store{{.*}} {tiled_op}
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
module {
  func.func @check_while(%arg0: memref<?xi32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg1: memref<?xf32>, %arg2: i32, %arg3: i32, %arg4: i32) attributes {func_dyn_memref_args = dense<true> : vector<11xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c4_i32 = arith.constant 4 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %0 = hivm.hir.get_block_idx -> i64
    %1 = arith.trunci %0 : i64 to i32
    %2 = arith.divsi %1, %arg4 : i32
    %3 = arith.remsi %2, %arg3 : i32
    %4 = tensor.empty() : tensor<32x32xf32>
    %5 = hivm.hir.vbrc ins(%cst : f32) outs(%4 : tensor<32x32xf32>) -> tensor<32x32xf32>
    %6 = arith.divsi %3, %c4_i32 : i32
    %7 = arith.index_cast %6 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%7], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
    %8 = memref.load %reinterpret_cast[%c0] : memref<1xi32, strided<[1], offset: ?>>
    %9 = arith.addi %7, %c1 : index
    %reinterpret_cast_0 = memref.reinterpret_cast %arg0 to offset: [%9], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
    %10 = memref.load %reinterpret_cast_0[%c0] : memref<1xi32, strided<[1], offset: ?>>
    %11 = arith.subi %10, %8 : i32
    %12 = arith.minsi %11, %c32_i32 : i32
    %reinterpret_cast_1 = memref.reinterpret_cast %arg1 to offset: [%c0], sizes: [32, 32], strides: [%c0, 1] : memref<?xf32> to memref<32x32xf32, strided<[?, 1], offset: ?>>
    %13:2 = scf.while (%arg5 = %5, %arg6 = %c0_i32) : (tensor<32x32xf32>, i32) -> (tensor<32x32xf32>, i32) {
      %14 = arith.cmpi slt, %arg6, %12 : i32
      scf.condition(%14) %arg5, %arg6 : tensor<32x32xf32>, i32
    } do {
    ^bb0(%arg5: tensor<32x32xf32>, %arg6: i32):
      %alloc = memref.alloc() : memref<32x32xf32>
      %14 = bufferization.to_tensor %alloc restrict writable : memref<32x32xf32>
      %15 = tensor.empty() : tensor<32x32xf32>
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = 1
      %16 = hivm.hir.vadd ins(%14, %arg5 : tensor<32x32xf32>, tensor<32x32xf32>) outs(%15 : tensor<32x32xf32>) -> tensor<32x32xf32>
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_S>] flag = 8
      %17 = arith.addi %arg6, %c32_i32 : i32
      scf.yield %16, %17 : tensor<32x32xf32>, i32
    }
    %extracted_slice = tensor.extract_slice %13#0[0, 0] [1, 32] [1, 1] : tensor<32x32xf32> to tensor<1x32xf32>
    %subview = memref.subview %reinterpret_cast_1[0, 0] [1, 32] [1, 1] : memref<32x32xf32, strided<[?, 1], offset: ?>> to memref<1x32xf32, strided<[?, 1], offset: ?>>
    hivm.hir.store ins(%extracted_slice : tensor<1x32xf32>) outs(%subview : memref<1x32xf32, strided<[?, 1], offset: ?>>)
    return
  }
}


// -----

// CHECK-LABEL: func.func @check_column_split_aic(
// CHECK: tensor.empty() : tensor<16x16xi32>
// CHECK: hivm.hir.fixpipe
// CHECK-LABEL: func.func @check_column_split_aiv(
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK: limit_sub_block_id0
module attributes {hacc.target = #hacc.target<"Ascend910_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @check_column_split_aic(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8>, %arg2: memref<?xi32>, %arg3: memref<?xi8>, %arg4: memref<?xi8>, %arg5: i32, %arg6: i32, %arg7: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %0 = tensor.empty() : tensor<16x16xi32>
    %alloc = memref.alloc() : memref<16x16xi32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16x16xi32, #hivm.address_space<ub>>
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%0 : tensor<16x16xi32>) outs(%alloc : memref<16x16xi32, #hivm.address_space<ub>>)
    return
  }
  func.func @check_column_split_aiv(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi32>, %arg3: memref<?xi8>, %arg4: memref<?xi8>, %arg5: i32, %arg6: i32, %arg7: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %c-2147483648_i32 = arith.constant -2147483648 : i32
    %alloc = memref.alloc() : memref<16x16xi32>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16x16xi32>
    %0 = bufferization.to_tensor %alloc restrict writable : memref<16x16xi32>
    %1 = tensor.empty() : tensor<16xi32>
    %2 = hivm.hir.vbrc ins(%c-2147483648_i32 : i32) outs(%1 : tensor<16xi32>) -> tensor<16xi32>
    %expanded = tensor.expand_shape %2 [[0, 1]] output_shape [1, 16] : tensor<16xi32> into tensor<1x16xi32>
    %3 = hivm.hir.vreduce <max> ins(%0 : tensor<16x16xi32>) outs(%expanded : tensor<1x16xi32>) unsigned_src = false reduce_dims = [0] -> tensor<1x16xi32>
    %collapsed = tensor.collapse_shape %3 [[0, 1]] : tensor<1x16xi32> into tensor<16xi32>
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16], strides: [1] : memref<?xi32> to memref<16xi32, strided<[1]>>
    hivm.hir.store ins(%collapsed : tensor<16xi32>) outs(%reinterpret_cast : memref<16xi32, strided<[1]>>)
    return
  }
}


// -----

// CHECK-LABEL: func.func @check_split_nz2dn
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>} ins(%{{.*}} : tensor<32x128xf32>) outs(%{{.*}} : memref<64x32xf32, #hivm.address_space<ub>>) dual_dst_mode = <COLUMN_SPLIT>
// CHECK: hivm.hir.store
// CHECK: map_for_to_forall
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @check_split_nz2dn_aic() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %alloc = memref.alloc() : memref<128x32xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<128x32xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"]} : memref<128x32xf32, #hivm.address_space<ub>>
    %0 = tensor.empty() : tensor<32x128xf32>
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2dn>} ins(%0 : tensor<32x128xf32>) outs(%alloc : memref<128x32xf32, #hivm.address_space<ub>>)
    return
  }
  func.func @check_split_nz2dn_aiv(%arg0: memref<?xf32>, %arg1: i32, %arg2: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %c128 = arith.constant 128 : index
    %c32 = arith.constant 32 : index
    %0 = hivm.hir.get_block_idx -> i64
    %1 = arith.trunci %0 : i64 to i32
    %2 = arith.muli %arg2, %arg1 : i32
    %3 = arith.divsi %1, %2 : i32
    %alloc = memref.alloc() : memref<128x32xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<128x32xf32, #hivm.address_space<ub>>
    %memspacecast = memref.memory_space_cast %alloc : memref<128x32xf32, #hivm.address_space<ub>> to memref<128x32xf32>
    %4 = bufferization.to_tensor %memspacecast restrict writable : memref<128x32xf32>
    %5 = arith.index_cast %2 : i32 to index
    %6 = arith.muli %5, %c128 : index
    %7 = arith.index_cast %3 : i32 to index
    %8 = arith.addi %6, %7 : index
    %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%8], sizes: [128, 32], strides: [256, 1] : memref<?xf32> to memref<128x32xf32, strided<[256, 1], offset: ?>>
    %9 = arith.minsi %5, %c128 : index
    %10 = arith.minsi %5, %c32 : index
    %extracted_slice = tensor.extract_slice %4[0, 0] [%9, %10] [1, 1] : tensor<128x32xf32> to tensor<?x?xf32>
    %subview = memref.subview %reinterpret_cast[0, 0] [%9, %10] [1, 1] : memref<128x32xf32, strided<[256, 1], offset: ?>> to memref<?x?xf32, strided<[256, 1], offset: ?>>
    hivm.hir.store ins(%extracted_slice : tensor<?x?xf32>) outs(%subview : memref<?x?xf32, strided<[256, 1], offset: ?>>)
    return
  }
}

// -----

// CHECK-LABEL:   func.func @fa_after_cv_tile_nested_loop
// CHECK-DAG:           %[[VAL_23:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_24:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_25:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_26:.*]] = %[[VAL_23]] to %[[VAL_25]] step %[[VAL_24]] {
// CHECK:                     %[[VAL_102:.*]] = hivm.hir.load ins(%[[VAL_100:.*]] : tensor<16x256xf32>) outs(%[[VAL_101:.*]] : tensor<16x256xf32>
// CHECK:                   %[[VAL_144:.*]] = hivm.hir.load ins(%[[VAL_143:.*]] : tensor<64x64xf32>) outs(%[[VAL_43:.*]] : tensor<64x64xf32>) -> tensor<64x64xf32>
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
#map = affine_map<(d0)[s0] -> (d0 * 458752 + s0)>
#map1 = affine_map<(d0) -> (2048, d0 + 512)>
#map2 = affine_map<(d0, d1) -> ((d0 - d1) ceildiv 256)>
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 24 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 24 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 48 : i32>>>, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @fa_after_cv_tile_nested_loop(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32}, %arg5: memref<?xf16> {tt.divisibility = 16 : i32}, %arg6: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg7: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, false, false, false]> : vector<11xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c6 = arith.constant 6 : index
    %c4 = arith.constant 4 : index
    %c2 = arith.constant 2 : index
    %true = arith.constant true
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant 5.000000e-01 : f32
    %c20_i32 = arith.constant 20 : i32
    %c131072_i64 = arith.constant 131072 : i64
    %c4194304_i64 = arith.constant 4194304 : i64
    %c32_i32 = arith.constant 32 : i32
    %c16_i32 = arith.constant 16 : i32
    %c2048_i32 = arith.constant 2048 : i32
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c64 = arith.constant 64 : index
    %c0 = arith.constant 0 : index
    %c16384 = arith.constant 16384 : index
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    %c1 = arith.constant 1 : index
    %c512_i32 = arith.constant 512 : i32
    %c32 = arith.constant 32 : index
    %c196608 = arith.constant 196608 : index
    %c65536 = arith.constant 65536 : index
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %0 = arith.muli %arg8, %arg9 : i32
    %1 = arith.muli %0, %arg10 : i32
    annotation.mark %1 {logical_block_num} : i32
    %2 = hivm.hir.get_block_idx -> i64
    %3 = arith.trunci %2 : i64 to i32
    %4 = arith.muli %arg10, %arg9 : i32
    %5 = arith.divsi %3, %4 : i32
    %6 = arith.remsi %5, %arg8 : i32
    %7 = tensor.empty() : tensor<128xf32>
    %8 = hivm.hir.vbrc ins(%cst : f32) outs(%7 : tensor<128xf32>) -> tensor<128xf32>
    %9 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%7 : tensor<128xf32>) -> tensor<128xf32>
    %10 = tensor.empty() : tensor<128x256xf32>
    %11 = tensor.empty() : tensor<128x64xf32>
    %12 = hivm.hir.vbrc ins(%cst_1 : f32) outs(%11 : tensor<128x64xf32>) -> tensor<128x64xf32>
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = 0
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = 1
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = 6
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = 7
    scf.for %arg11 = %6 to %c2048_i32 step %c20_i32  : i32 {
      %13 = arith.divsi %arg11, %c16_i32 : i32
      %14 = arith.remsi %arg11, %c16_i32 : i32
      %15 = arith.divsi %13, %c32_i32 : i32
      %16 = arith.remsi %13, %c32_i32 : i32
      %17 = arith.extsi %15 : i32 to i64
      %18 = arith.muli %17, %c4194304_i64 : i64
      %19 = arith.extsi %16 : i32 to i64
      %20 = arith.muli %19, %c131072_i64 : i64
      %21 = arith.addi %18, %20 : i64
      %22 = arith.index_cast %21 : i64 to index
      %23 = arith.muli %14, %c128_i32 : i32
      %24 = arith.index_cast %23 : i32 to index
      %25 = arith.muli %24, %c64 : index
      %26 = arith.addi %25, %22 : index
      %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [%26], sizes: [128, 64], strides: [64, 1] : memref<?xf16> to memref<128x64xf16, strided<[64, 1], offset: ?>>
      %reinterpret_cast_3 = memref.reinterpret_cast %arg7 to offset: [%26], sizes: [128, 64], strides: [64, 1] : memref<?xf16> to memref<128x64xf16, strided<[64, 1], offset: ?>>
      %alloc = memref.alloc() : memref<128x64xf16>
      %27 = bufferization.to_tensor %reinterpret_cast restrict writable : memref<128x64xf16, strided<[64, 1], offset: ?>>
      %28 = bufferization.to_tensor %alloc restrict writable : memref<128x64xf16>
      %reinterpret_cast_4 = memref.reinterpret_cast %arg5 to offset: [%22], sizes: [256, 64], strides: [64, 1] : memref<?xf16> to memref<256x64xf16, strided<[64, 1], offset: ?>>
      %cast = memref.cast %reinterpret_cast_4 : memref<256x64xf16, strided<[64, 1], offset: ?>> to memref<256x64xf16, strided<[?, ?], offset: ?>>
      %reinterpret_cast_5 = memref.reinterpret_cast %arg4 to offset: [%22], sizes: [256, 64], strides: [64, 1] : memref<?xf16> to memref<256x64xf16, strided<[64, 1], offset: ?>>
      %cast_6 = memref.cast %reinterpret_cast_5 : memref<256x64xf16, strided<[64, 1], offset: ?>> to memref<256x64xf16, strided<[?, ?], offset: ?>>
      %29:9 = scf.for %arg12 = %c0_i32 to %c2048_i32 step %c512_i32 iter_args(%arg13 = %8, %arg14 = %12, %arg15 = %9, %arg16 = %cast, %arg17 = %cast_6, %arg18 = %22, %arg19 = %c0, %arg20 = %22, %arg21 = %c0) -> (tensor<128xf32>, tensor<128x64xf32>, tensor<128xf32>, memref<256x64xf16, strided<[?, ?], offset: ?>>, memref<256x64xf16, strided<[?, ?], offset: ?>>, index, index, index, index)  : i32 {
        %38 = hivm.hir.get_block_idx -> i64
        %39 = arith.index_cast %38 : i64 to index
        %40 = affine.apply #map(%39)[%c0]
        %view = memref.view %arg2[%40][] : memref<?xi8> to memref<2x128x64xf32>
        %41 = hivm.hir.get_block_idx -> i64
        %42 = arith.index_cast %41 : i64 to index
        %43 = affine.apply #map(%42)[%c196608]
        %view_8 = memref.view %arg2[%43][] : memref<?xi8> to memref<2x128x256xf32>
        %44 = hivm.hir.get_block_idx -> i64
        %45 = arith.index_cast %44 : i64 to index
        %46 = affine.apply #map(%45)[%c65536]
        %view_9 = memref.view %arg2[%46][] : memref<?xi8> to memref<2x128x256xf16>
        %47 = arith.index_cast %arg12 : i32 to index
        %48 = affine.min #map1(%47)
        %49 = affine.apply #map2(%48, %47)
        annotation.mark %view_8 : memref<2x128x256xf32>
        annotation.mark %view_9 : memref<2x128x256xf16>
        annotation.mark %view : memref<2x128x64xf32>
        %50:2 = scf.for %arg22 = %c0 to %c0 step %c1 iter_args(%arg23 = %arg17, %arg24 = %arg20) -> (memref<256x64xf16, strided<[?, ?], offset: ?>>, index) {
          %alloc_10 = memref.alloc() : memref<256x64xf16>
          %58 = bufferization.to_tensor %arg23 restrict writable : memref<256x64xf16, strided<[?, ?], offset: ?>>
          %59 = bufferization.to_tensor %alloc_10 restrict writable : memref<256x64xf16>
          %subview = memref.subview %view_8[%arg22, 0, 0] [1, 128, 256] [1, 1, 1] : memref<2x128x256xf32> to memref<1x128x256xf32, strided<[32768, 256, 1], offset: ?>>
          %collapse_shape = memref.collapse_shape %subview [[0, 1], [2]] : memref<1x128x256xf32, strided<[32768, 256, 1], offset: ?>> into memref<128x256xf32, strided<[256, 1], offset: ?>>
          %60 = arith.index_cast %arg22 : index to i64
          %61 = arith.addi %arg22, %c2 : index
          %62 = arith.index_cast %61 : index to i64
          %63 = arith.addi %arg24, %c16384 : index
          %64 = arith.addi %63, %arg21 : index
          %reinterpret_cast_11 = memref.reinterpret_cast %arg4 to offset: [%64], sizes: [256, 64], strides: [64, 1] : memref<?xf16> to memref<256x64xf16, strided<[64, 1], offset: ?>>
          %cast_12 = memref.cast %reinterpret_cast_11 : memref<256x64xf16, strided<[64, 1], offset: ?>> to memref<256x64xf16, strided<[?, ?], offset: ?>>
          scf.yield %cast_12, %64 : memref<256x64xf16, strided<[?, ?], offset: ?>>, index
        } {hivm.loop_core_type = #hivm.tcore_type<CUBE>, multibuffer_unroll_factor = 2 : i32}
        %51 = bufferization.to_tensor %view_8 restrict : memref<2x128x256xf32>
        %52 = tensor.empty() : tensor<2x128xf32>
        %53:3 = scf.for %arg22 = %c0 to %49 step %c1 iter_args(%arg23 = %arg15, %arg24 = %arg13, %arg25 = %52) -> (tensor<128xf32>, tensor<128xf32>, tensor<2x128xf32>) {
          %extracted_slice = tensor.extract_slice %51[%arg22, 0, 0] [1, 128, 256] [1, 1, 1] : tensor<2x128x256xf32> to tensor<128x256xf32>
          %58 = tensor.empty() : tensor<128x1xf32>
          %59 = tensor.empty() : tensor<128x256xf16>
          %subview = memref.subview %view_9[%arg22, 0, 0] [1, 128, 256] [1, 1, 1] : memref<2x128x256xf16> to memref<1x128x256xf16, strided<[32768, 256, 1], offset: ?>>
          %collapse_shape = memref.collapse_shape %subview [[0, 1], [2]] : memref<1x128x256xf16, strided<[32768, 256, 1], offset: ?>> into memref<128x256xf16, strided<[256, 1], offset: ?>>
          %extracted_slice_10 = tensor.extract_slice %arg25[%arg22, 0] [1, 128] [1, 1] : tensor<2x128xf32> to tensor<128xf32>
          %60 = arith.addi %arg22, %c2 : index
          %61 = arith.index_cast %60 : index to i64
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %61
          %62 = arith.addi %arg22, %c4 : index
          %63 = arith.index_cast %62 : index to i64
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_MTE3>] flag = %63
          %64 = arith.index_cast %arg22 : index to i64
          %65 = arith.addi %arg22, %c2 : index
          %66 = arith.index_cast %65 : index to i64
          %67:3 = scf.for %arg26 = %c0 to %c128 step %c32 iter_args(%arg27 = %7, %arg28 = %7, %arg29 = %extracted_slice_10) -> (tensor<128xf32>, tensor<128xf32>, tensor<128xf32>) {
            %extracted_slice_11 = tensor.extract_slice %arg23[%arg26] [32] [1] : tensor<128xf32> to tensor<32xf32>
            %extracted_slice_12 = tensor.extract_slice %extracted_slice[%arg26, 0] [32, 256] [1, 1] : tensor<128x256xf32> to tensor<32x256xf32>
            %extracted_slice_13 = tensor.extract_slice %10[%arg26, 0] [32, 256] [1, 1] : tensor<128x256xf32> to tensor<32x256xf32>
            %68 = hivm.hir.load ins(%extracted_slice_12 : tensor<32x256xf32>) outs(%extracted_slice_13 : tensor<32x256xf32>) {vector_producer_to_fuse_0} -> tensor<32x256xf32>
            %extracted_slice_14 = tensor.extract_slice %10[%arg26, 0] [32, 256] [1, 1] : tensor<128x256xf32> to tensor<32x256xf32>
            %69 = hivm.hir.vmul {vector_producer_to_fuse_0} ins(%68, %cst_2 : tensor<32x256xf32>, f32) outs(%extracted_slice_14 : tensor<32x256xf32>) -> tensor<32x256xf32>
            %extracted_slice_15 = tensor.extract_slice %58[%arg26, 0] [32, 1] [1, 1] : tensor<128x1xf32> to tensor<32x1xf32>
            %70 = hivm.hir.vreduce {vector_producer_to_fuse_0} <max> ins(%69 : tensor<32x256xf32>) outs(%extracted_slice_15 : tensor<32x1xf32>) reduce_dims = [1] -> tensor<32x1xf32>
            %collapsed = tensor.collapse_shape %70 [[0, 1]] {vector_producer_to_fuse_0} : tensor<32x1xf32> into tensor<32xf32>
            %extracted_slice_16 = tensor.extract_slice %7[%arg26] [32] [1] : tensor<128xf32> to tensor<32xf32>
            %71 = hivm.hir.vmax {vector_producer_to_fuse_0} ins(%extracted_slice_11, %collapsed : tensor<32xf32>, tensor<32xf32>) outs(%extracted_slice_16 : tensor<32xf32>) -> tensor<32xf32>
            %inserted_slice_17 = tensor.insert_slice %71 into %arg27[%arg26] [32] [1] : tensor<32xf32> into tensor<128xf32>
            %extracted_slice_18 = tensor.extract_slice %arg24[%arg26] [32] [1] : tensor<128xf32> to tensor<32xf32>
            %72 = hivm.hir.vsub {vector_producer_to_fuse_0} ins(%extracted_slice_11, %71 : tensor<32xf32>, tensor<32xf32>) outs(%extracted_slice_16 : tensor<32xf32>) -> tensor<32xf32>
            %extracted_slice_19 = tensor.extract_slice %extracted_slice_10[%arg26] [32] [1] : tensor<128xf32> to tensor<32xf32>
            %73 = hivm.hir.vexp {vector_producer_to_fuse_0} ins(%72 : tensor<32xf32>) outs(%extracted_slice_19 : tensor<32xf32>) -> tensor<32xf32>
            %74 = hivm.hir.vmul {vector_producer_to_fuse_0} ins(%extracted_slice_18, %73 : tensor<32xf32>, tensor<32xf32>) outs(%extracted_slice_16 : tensor<32xf32>) -> tensor<32xf32>
            %expanded_20 = tensor.expand_shape %71 [[0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
            %75 = hivm.hir.vsub {vector_producer_to_fuse_0} ins(%69, %expanded_20 : tensor<32x256xf32>, tensor<32x1xf32>) outs(%extracted_slice_14 : tensor<32x256xf32>) broadcast = [1] -> tensor<32x256xf32>
            %76 = hivm.hir.vexp {vector_producer_to_fuse_0} ins(%75 : tensor<32x256xf32>) outs(%extracted_slice_14 : tensor<32x256xf32>) -> tensor<32x256xf32>
            %77 = hivm.hir.vreduce {vector_producer_to_fuse_0} <sum> ins(%76 : tensor<32x256xf32>) outs(%extracted_slice_15 : tensor<32x1xf32>) reduce_dims = [1] -> tensor<32x1xf32>
            %collapsed_21 = tensor.collapse_shape %77 [[0, 1]] {vector_producer_to_fuse_0} : tensor<32x1xf32> into tensor<32xf32>
            %78 = hivm.hir.vadd {vector_producer_to_fuse_0} ins(%74, %collapsed_21 : tensor<32xf32>, tensor<32xf32>) outs(%extracted_slice_16 : tensor<32xf32>) -> tensor<32xf32>
            %inserted_slice_22 = tensor.insert_slice %78 into %arg28[%arg26] [32] [1] : tensor<32xf32> into tensor<128xf32>
            %inserted_slice_23 = tensor.insert_slice %73 into %arg29[%arg26] [32] [1] : tensor<32xf32> into tensor<128xf32>
            %extracted_slice_24 = tensor.extract_slice %59[%arg26, 0] [32, 256] [1, 1] : tensor<128x256xf16> to tensor<32x256xf16>
            %79 = hivm.hir.vcast {vector_producer_to_fuse_0} ins(%76 : tensor<32x256xf32>) outs(%extracted_slice_24 : tensor<32x256xf16>) -> tensor<32x256xf16>
            %subview_25 = memref.subview %collapse_shape[%arg26, 0] [32, 256] [1, 1] : memref<128x256xf16, strided<[256, 1], offset: ?>> to memref<32x256xf16, strided<[256, 1], offset: ?>>
            hivm.hir.store ins(%79 : tensor<32x256xf16>) outs(%subview_25 : memref<32x256xf16, strided<[256, 1], offset: ?>>) {op_to_tile_0_0}
            scf.yield %inserted_slice_17, %inserted_slice_22, %inserted_slice_23 : tensor<128xf32>, tensor<128xf32>, tensor<128xf32>
          }
          hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %66
          hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = %64
          %inserted_slice = tensor.insert_slice %67#2 into %arg25[%arg22, 0] [1, 128] [1, 1] : tensor<128xf32> into tensor<2x128xf32>
          scf.yield %67#0, %67#1, %inserted_slice : tensor<128xf32>, tensor<128xf32>, tensor<2x128xf32>
        } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, multibuffer_unroll_factor = 2 : i32}
        %54 = bufferization.to_tensor %view_9 restrict : memref<2x128x256xf16>
        %55:2 = scf.for %arg22 = %c0 to %c0 step %c1 iter_args(%arg23 = %arg16, %arg24 = %arg18) -> (memref<256x64xf16, strided<[?, ?], offset: ?>>, index) {
          %58 = tensor.empty() : tensor<128x256xf16>
          %extracted_slice = tensor.extract_slice %54[%arg22, 0, 0] [1, 128, 256] [1, 1, 1] : tensor<2x128x256xf16> to tensor<128x256xf16>
          %59 = arith.addi %arg22, %c2 : index
          %60 = arith.index_cast %59 : index to i64
          %61 = arith.addi %arg22, %c4 : index
          %62 = arith.index_cast %61 : index to i64
          %alloc_10 = memref.alloc() : memref<256x64xf16>
          %63 = bufferization.to_tensor %arg23 restrict writable : memref<256x64xf16, strided<[?, ?], offset: ?>>
          %64 = bufferization.to_tensor %alloc_10 restrict writable : memref<256x64xf16>
          %subview = memref.subview %view[%arg22, 0, 0] [1, 128, 64] [1, 1, 1] : memref<2x128x64xf32> to memref<1x128x64xf32, strided<[8192, 64, 1], offset: ?>>
          %collapse_shape = memref.collapse_shape %subview [[0, 1], [2]] : memref<1x128x64xf32, strided<[8192, 64, 1], offset: ?>> into memref<128x64xf32, strided<[64, 1], offset: ?>>
          %65 = arith.addi %arg22, %c6 : index
          %66 = arith.index_cast %65 : index to i64
          %67 = arith.addi %arg22, %c2 : index
          %68 = arith.index_cast %67 : index to i64
          %69 = arith.addi %arg24, %c16384 : index
          %70 = arith.addi %69, %arg19 : index
          %reinterpret_cast_11 = memref.reinterpret_cast %arg5 to offset: [%70], sizes: [256, 64], strides: [64, 1] : memref<?xf16> to memref<256x64xf16, strided<[64, 1], offset: ?>>
          %cast_12 = memref.cast %reinterpret_cast_11 : memref<256x64xf16, strided<[64, 1], offset: ?>> to memref<256x64xf16, strided<[?, ?], offset: ?>>
          scf.yield %cast_12, %70 : memref<256x64xf16, strided<[?, ?], offset: ?>>, index
        } {hivm.loop_core_type = #hivm.tcore_type<CUBE>, multibuffer_unroll_factor = 2 : i32}
        %56 = bufferization.to_tensor %view restrict : memref<2x128x64xf32>
        %57 = scf.for %arg22 = %c0 to %49 step %c1 iter_args(%arg23 = %arg14) -> (tensor<128x64xf32>) {
          %extracted_slice = tensor.extract_slice %53#2[%arg22, 0] [1, 128] [1, 1] : tensor<2x128xf32> to tensor<128xf32>
          %expanded_10 = tensor.expand_shape %extracted_slice [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
          %58 = hivm.hir.vmul ins(%arg23, %expanded_10 : tensor<128x64xf32>, tensor<128x1xf32>) outs(%11 : tensor<128x64xf32>) broadcast = [1] -> tensor<128x64xf32>
          %extracted_slice_11 = tensor.extract_slice %56[%arg22, 0, 0] [1, 128, 64] [1, 1, 1] : tensor<2x128x64xf32> to tensor<128x64xf32>
          %59 = arith.addi %arg22, %c2 : index
          %60 = arith.index_cast %59 : index to i64
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_MTE2>] flag = %60
          %61 = arith.addi %arg22, %c6 : index
          %62 = arith.index_cast %61 : index to i64
          %63 = hivm.hir.load ins(%extracted_slice_11 : tensor<128x64xf32>) outs(%11 : tensor<128x64xf32>) -> tensor<128x64xf32>
          hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE2>, <PIPE_FIX>] flag = %62
          %64 = hivm.hir.vadd ins(%63, %58 : tensor<128x64xf32>, tensor<128x64xf32>) outs(%11 : tensor<128x64xf32>) -> tensor<128x64xf32>
          scf.yield %64 : tensor<128x64xf32>
        } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, multibuffer_unroll_factor = 2 : i32}
        scf.yield %53#1, %57, %53#0, %55#0, %50#0, %55#1, %c0, %50#1, %c0 : tensor<128xf32>, tensor<128x64xf32>, tensor<128xf32>, memref<256x64xf16, strided<[?, ?], offset: ?>>, memref<256x64xf16, strided<[?, ?], offset: ?>>, index, index, index, index
      }
      %30 = hivm.hir.vln ins(%29#0 : tensor<128xf32>) outs(%7 : tensor<128xf32>) -> tensor<128xf32>
      %31 = hivm.hir.vadd ins(%29#2, %30 : tensor<128xf32>, tensor<128xf32>) outs(%7 : tensor<128xf32>) -> tensor<128xf32>
      %expanded = tensor.expand_shape %29#0 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
      %32 = hivm.hir.vdiv ins(%29#1, %expanded : tensor<128x64xf32>, tensor<128x1xf32>) outs(%11 : tensor<128x64xf32>) broadcast = [1] -> tensor<128x64xf32>
      %33 = arith.muli %13, %c2048_i32 : i32
      %34 = arith.index_cast %33 : i32 to index
      %35 = arith.addi %34, %24 : index
      %reinterpret_cast_7 = memref.reinterpret_cast %arg6 to offset: [%35], sizes: [128], strides: [1] : memref<?xf32> to memref<128xf32, strided<[1], offset: ?>>
      hivm.hir.store ins(%31 : tensor<128xf32>) outs(%reinterpret_cast_7 : memref<128xf32, strided<[1], offset: ?>>)
      %36 = tensor.empty() : tensor<128x64xf16>
      %37 = hivm.hir.vcast ins(%32 : tensor<128x64xf32>) outs(%36 : tensor<128x64xf16>) -> tensor<128x64xf16>
      hivm.hir.store ins(%37 : tensor<128x64xf16>) outs(%reinterpret_cast_3 : memref<128x64xf16, strided<[64, 1], offset: ?>>)
    }
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_MTE3>] flag = 5
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE2>, <PIPE_MTE3>] flag = 4
    return
  }
}

// -----

// CHECK: #[[$ATTR_0:.+]] = affine_map<()[s0] -> (s0 * 256)>
// CHECK: #[[$ATTR_1:.+]] = affine_map<()[s0] -> (s0 * 32)>
// CHECK-LABEL:   func.func @simple_testcase_after_tiling(
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 8 : index
// CHECK-DAG:           %[[VAL_3:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_4:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_5:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_3]] to %[[VAL_5]] step %[[VAL_4]] {
// CHECK:             %[[VAL_7:.*]] = affine.apply #[[$ATTR_0]](){{\[}}%[[VAL_6]]]
// CHECK:             %[[VAL_8:.*]] = affine.apply #[[$ATTR_0]](){{\[}}%[[VAL_6]]]
// CHECK:             %[[VAL_9:.*]] = scf.for %[[VAL_10:.*]] = %[[VAL_3]] to %[[VAL_2]] step %[[VAL_4]] iter_args(%[[VAL_11:.*]] = %{{.*}}) -> (tensor<256xf32>) {
// CHECK:               %[[VAL_12:.*]] = affine.apply #[[$ATTR_1]](){{\[}}%[[VAL_10]]]
// CHECK:               %[[VAL_13:.*]] = affine.apply #[[$ATTR_1]](){{\[}}%[[VAL_10]]]
// CHECK:               %[[VAL_14:.*]] = tensor.extract_slice %[[VAL_11]]{{\[}}%[[VAL_13]]] [32] [1] : tensor<256xf32> to tensor<32xf32>
// CHECK:               hivm.hir.store ins(%{{.*}} : tensor<32xf32>) outs(%{{.*}} : memref<32xf32, strided<[1], offset: ?>>) {tiled_op}
// CHECK:               scf.yield %{{.*}} : tensor<256xf32>
// CHECK:             }
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK:           return
// CHECK:         }
#map = affine_map<()[s0] -> (s0 * 64)>
module {
  func.func @simple_testcase_after_tiling(%arg0: tensor<512xf32>, %arg1: memref<512xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %0 = tensor.empty() : tensor<64xf32>
    %1 = scf.for %arg2 = %c0 to %c8 step %c1 iter_args(%arg3 = %arg0) -> (tensor<512xf32>) {
      %2 = affine.apply #map()[%arg2]
      %extracted_slice = tensor.extract_slice %arg3[%2] [64] [1] : tensor<512xf32> to tensor<64xf32>
      %3 = hivm.hir.vln ins(%extracted_slice : tensor<64xf32>) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
      %subview = memref.subview %arg1[%2] [64] [1] : memref<512xf32> to memref<64xf32, strided<[1], offset: ?>>
      hivm.hir.store ins(%3 : tensor<64xf32>) outs(%subview : memref<64xf32, strided<[1], offset: ?>>)
      scf.yield %arg0 : tensor<512xf32>
    }
    return
  }
}

// -----
// CHECK-LABEL:   func.func @simple_testcase_unaligned(
// CHECK:           %[[VAL_2:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_3:.*]] = tensor.empty() : tensor<63xf32>
// CHECK:           %[[VAL_4:.*]] = hivm.hir.vln ins(%[[SRC:.*]] : tensor<63xf32>) outs(%[[VAL_3]] : tensor<63xf32>) -> tensor<63xf32>
// CHECK:           %[[VAL_5:.*]] = hivm.hir.get_sub_block_idx -> i64
// CHECK:           %[[VAL_6:.*]] = arith.index_cast %[[VAL_5]] : i64 to index
// CHECK:           %[[VAL_7:.*]] = arith.cmpi eq, %[[VAL_6]], %[[VAL_2]] : index
// CHECK:           scf.if %[[VAL_7]] {
// CHECK:             hivm.hir.store ins(%[[VAL_4]] : tensor<63xf32>) outs(%[[DST:.*]] : memref<63xf32>)
// CHECK:           } {limit_sub_block_id0}
// CHECK:           return
// CHECK:         }
module {
  func.func @simple_testcase_unaligned(%arg0: tensor<63xf32>, %arg1: memref<63xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %0 = tensor.empty() : tensor<63xf32>
    %3 = hivm.hir.vln ins(%arg0 : tensor<63xf32>) outs(%0 : tensor<63xf32>) -> tensor<63xf32>
    hivm.hir.store ins(%3 : tensor<63xf32>) outs(%arg1 : memref<63xf32>)
    return
  }
}

// -----
// CHECK: #[[$ATTR_0:.+]] = affine_map<()[s0] -> (s0 * 32)>
// CHECK-LABEL:   func.func @simple_testcase_slicingUB(
// CHECK:           %[[VAL_2:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_3:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_4:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_5:.*]] = %[[VAL_2]] to %[[VAL_4]] step %[[VAL_3]] {
// CHECK:             %[[VAL_6:.*]] = affine.apply #[[$ATTR_0]]()[%[[VAL_5]]]
// CHECK:             %[[VAL_8:.*]] = tensor.empty() : tensor<32xf32>
// CHECK:             %[[VAL_9:.*]] = hivm.hir.vln ins(%[[VAL_8]] : tensor<32xf32>) outs(%[[VAL_8]] : tensor<32xf32>) -> tensor<32xf32>
// CHECK:             %[[VAL_7:.*]] = memref.subview %{{.*}}[%[[VAL_6]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : memref<64xf32> to memref<32xf32, strided<[1], offset: ?>>
// CHECK:             hivm.hir.store ins(%[[VAL_9]] : tensor<32xf32>) outs(%[[VAL_7]] : memref<32xf32, strided<[1], offset: ?>>)
// CHECK:           }
// CHECK:           return
// CHECK:         }
module {
  func.func @simple_testcase_slicingUB(%arg0: tensor<64xf32>, %arg1: memref<64xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
        %alloc_4 = memref.alloc() : memref<64xf32>
    %11 = bufferization.to_tensor %alloc_4 restrict writable : memref<64xf32>
    %0 = tensor.empty() : tensor<64xf32>
    %3 = hivm.hir.vln ins(%11 : tensor<64xf32>) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
    hivm.hir.store ins(%3 : tensor<64xf32>) outs(%arg1 : memref<64xf32>)
    return
  }
}

// -----
// CHECK-LABEL:   func.func @simple_testcase_dynamic(
// CHECK:           %[[VAL_3:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_4:.*]] = hivm.hir.vln ins(%[[random1:.*]] : tensor<?xf32>) outs(%[[random2:.*]] : tensor<?xf32>) -> tensor<?xf32>
// CHECK:           %[[VAL_5:.*]] = hivm.hir.get_sub_block_idx -> i64
// CHECK:           %[[VAL_6:.*]] = arith.index_cast %[[VAL_5]] : i64 to index
// CHECK:           %[[VAL_7:.*]] = arith.cmpi eq, %[[VAL_6]], %[[VAL_3]] : index
// CHECK:           scf.if %[[VAL_7]] {
// CHECK:             hivm.hir.store ins(%[[VAL_4]] : tensor<?xf32>) outs(%[[random3:.*]] : memref<?xf32>)
// CHECK:           } {limit_sub_block_id0}
// CHECK:           return
// CHECK:         }
module {
  func.func @simple_testcase_dynamic(%arg0: tensor<?xf32>, %arg1: memref<?xf32>, %arg2: tensor<?xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %3 = hivm.hir.vln ins(%arg0 : tensor<?xf32>) outs(%arg2 : tensor<?xf32>) -> tensor<?xf32>
    hivm.hir.store ins(%3 : tensor<?xf32>) outs(%arg1 : memref<?xf32>)
    return
  }
}

// -----
// CHECK-LABEL:   func.func @simple_testcase_safely_revert(
// CHECK:           %[[VAL_3:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_4:.*]] = tensor.empty() : tensor<1xf32>
// CHECK:           %[[VAL_5:.*]] = hivm.hir.vreduce <sum> ins(%[[random1:.*]] : tensor<6xf32>) outs(%[[random2:.*]] : tensor<1xf32>) reduce_dims = [0] -> tensor<1xf32>
// CHECK:           %[[VAL_6:.*]] = hivm.hir.get_sub_block_idx -> i64
// CHECK:           %[[VAL_7:.*]] = arith.index_cast %[[VAL_6]] : i64 to index
// CHECK:           %[[VAL_8:.*]] = arith.cmpi eq, %[[VAL_7]], %[[VAL_3]] : index
// CHECK:           scf.if %[[VAL_8]] {
// CHECK:             hivm.hir.store ins(%[[VAL_5]] : tensor<1xf32>) outs(%[[VAL_4:.*]] : memref<1xf32>)
// CHECK:           } {limit_sub_block_id0}
// CHECK:           return
// CHECK:         }
module {
  func.func @simple_testcase_safely_revert(%arg0: tensor<6xf32>, %arg1: memref<1xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %0 = tensor.empty() : tensor<1xf32>
    %1 = hivm.hir.vreduce <sum> ins(%arg0 : tensor<6xf32>) outs(%0 : tensor<1xf32>) reduce_dims = [0] -> tensor<1xf32>
    hivm.hir.store ins(%1 : tensor<1xf32>) outs(%arg1 : memref<1xf32>)
    return
  }
}

// -----
// CHECK: #[[$ATTR_0:.+]] = affine_map<()[s0] -> (s0 * 32)>
// CHECK-LABEL:   func.func @simple_testcase_store_with_result(
// CHECK-SAME:                                                 %[[VAL_0:.*]]: tensor<64xf32>,
// CHECK-SAME:                                                 %[[VAL_1:.*]]: tensor<64xf32>)
// CHECK:           %[[VAL_2:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_3:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_4:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_5:.*]] = %[[VAL_2]] to %[[VAL_4]] step %[[VAL_3]] {
// CHECK:             %[[VAL_6:.*]] = affine.apply #[[$ATTR_0]](){{\[}}%[[VAL_5]]]
// CHECK:             %[[VAL_7:.*]] = tensor.extract_slice %[[VAL_0]]{{\[}}%[[VAL_6]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<32xf32>
// CHECK:             %[[VAL_8:.*]] = scf.for %[[VAL_9:.*]] = %[[VAL_2]] to %[[VAL_4]] step %[[VAL_3]] iter_args(%[[VAL_10:.*]] = %[[VAL_7]]) -> (tensor<32xf32>) {
// CHECK:               %[[VAL_11:.*]] = tensor.empty() : tensor<32xf32>
// CHECK:               %[[VAL_12:.*]] = hivm.hir.vln ins(%[[VAL_7]] : tensor<32xf32>) outs(%[[VAL_11]] : tensor<32xf32>) -> tensor<32xf32>
// CHECK:               %[[VAL_13:.*]] = hivm.hir.store ins(%[[VAL_12]] : tensor<32xf32>) outs(%[[VAL_10]] : tensor<32xf32>) {tiled_op} -> tensor<32xf32>
// CHECK:               annotation.mark %[[VAL_13]] : tensor<32xf32>
// CHECK:               %[[VAL_14:.*]] = tensor.extract_slice %[[VAL_13]]{{\[}}%[[VAL_6]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<32xf32> to tensor<32xf32>
// CHECK:               scf.yield %[[VAL_14]] : tensor<32xf32>
// CHECK:             }
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK:           return
// CHECK:         }
#map1 = affine_map<()[s0] -> (s0 * 32)>
module {
  func.func @simple_testcase_store_with_result(%arg0: tensor<64xf32>, %arg1: tensor<64xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %0 = tensor.empty() : tensor<64xf32>
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %10 = scf.for %arg2 = %c0 to %c2 step %c1 iter_args(%arg01 = %arg0) -> tensor<64xf32> {
      %1 = affine.apply #map1()[%arg2]
      hivm.hir.load ins(%arg01 : tensor<64xf32>) outs(%arg0 : tensor<64xf32>) -> tensor<64xf32>
      %3 = hivm.hir.vln ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
      %4 = hivm.hir.store ins(%3 : tensor<64xf32>) outs(%arg01 :  tensor<64xf32>) -> tensor<64xf32>
      annotation.mark %4 : tensor<64xf32>
      scf.yield %4 : tensor<64xf32>
    }
    return
  }
}

// -----
// CHECK: #[[$ATTR_0:.+]] = affine_map<()[s0] -> (s0 * 32)>
// CHECK-LABEL:   func.func @store_with_nonzero_offset(
// CHECK-SAME:                                         %[[VAL_0:.*]]: tensor<64xf32>,
// CHECK-SAME:                                         %[[VAL_1:.*]]: memref<64xf32>,
// CHECK-SAME:                                         %[[VAL_2:.*]]: index,
// CHECK-SAME:                                         %[[VAL_3:.*]]: index)
// CHECK:           %[[VAL_4:.*]] = arith.constant 32 : index
// CHECK:           %[[VAL_5:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_7:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_8:.*]] = %[[VAL_5]] to %[[VAL_7]] step %[[VAL_6]] {
// CHECK:             %[[VAL_9:.*]] = affine.apply #[[$ATTR_0]](){{\[}}%[[VAL_8]]]
// CHECK:             %[[VAL_11:.*]] = tensor.extract_slice %[[VAL_0]]{{\[}}%[[VAL_9]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<32xf32>
// CHECK:             %[[VAL_12:.*]] = tensor.empty() : tensor<32xf32>
// CHECK:             %[[VAL_13:.*]] = hivm.hir.vln ins(%[[VAL_11]] : tensor<32xf32>) outs(%[[VAL_12]] : tensor<32xf32>) -> tensor<32xf32>
// CHECK:             %[[REL:.*]] = arith.subi %[[VAL_2]], %[[VAL_9]] : index
// CHECK:             %[[END:.*]] = arith.addi %[[REL]], %[[VAL_3]] : index
// CHECK:             %[[LB:.*]] = arith.maxsi %[[REL]], %[[VAL_5]] : index
// CHECK:             %[[VAL_20:.*]] = arith.minsi %[[LB]], %[[VAL_4]] : index
// CHECK:             %[[UB:.*]] = arith.minsi %[[END]], %[[VAL_4]] : index
// CHECK:             %[[CLAMPED:.*]] = arith.maxsi %[[VAL_20]], %[[UB]] : index
// CHECK:             %[[VAL_19:.*]] = arith.subi %[[CLAMPED]], %[[VAL_20]] : index
// CHECK:             %[[VAL_21:.*]] = tensor.extract_slice %[[VAL_13]]{{\[}}%[[VAL_20]]] {{\[}}%[[VAL_19]]] [1] : tensor<32xf32> to tensor<?xf32>
// CHECK:             %[[VAL_10:.*]] = memref.subview %[[VAL_1]]{{\[}}%[[VAL_9]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : memref<64xf32> to memref<32xf32, strided<[1], offset: ?>>
// CHECK:             %[[VAL_22:.*]] = memref.subview %[[VAL_10]]{{\[}}%[[VAL_20]]] {{\[}}%[[VAL_19]]] [1] : memref<32xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
// CHECK:             hivm.hir.store ins(%[[VAL_21]] : tensor<?xf32>) outs(%[[VAL_22]] : memref<?xf32, strided<[1], offset: ?>>) {tiled_op}
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK:           return
// CHECK:         }
func.func @store_with_nonzero_offset(%arg0: tensor<64xf32>, %arg1: memref<64xf32>, %arg2: index, %arg3: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %0 = tensor.empty() : tensor<64xf32>
  %1 = hivm.hir.vln ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
  %extracted_slice = tensor.extract_slice %1[%arg2] [%arg3] [1] : tensor<64xf32> to tensor<?xf32>
  %subview = memref.subview %arg1[%arg2] [%arg3] [1] : memref<64xf32> to memref<?xf32, strided<[1], offset: ?>>
  hivm.hir.store ins(%extracted_slice : tensor<?xf32>) outs(%subview : memref<?xf32, strided<[1], offset: ?>>)
  return
}

// -----
// CHECK: #[[$ATTR_0:.+]] = affine_map<()[s0] -> (s0 * 32)>
// CHECK-LABEL:   func.func @broadcast_two_different_dims(
// CHECK-SAME:                                            %[[VAL_0:.*]]: tensor<64xf32>,
// CHECK-SAME:                                            %[[VAL_1:.*]]: memref<64x64xf32>)
// CHECK:           %[[VAL_2:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_3:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_4:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_5:.*]] = %[[VAL_2]] to %[[VAL_4]] step %[[VAL_3]] {
// CHECK:             %[[VAL_6:.*]] = affine.apply #[[$ATTR_0]](){{\[}}%[[VAL_5]]]
// CHECK:             %[[VAL_8:.*]] = tensor.empty() : tensor<64xf32>
// CHECK:             %[[VAL_9:.*]] = hivm.hir.vln ins(%[[VAL_0]] : tensor<64xf32>) outs(%[[VAL_8]] : tensor<64xf32>) -> tensor<64xf32>
// CHECK:             %[[VAL_10:.*]] = tensor.expand_shape %[[VAL_9]] {{\[\[}}0, 1]] output_shape [1, 64] : tensor<64xf32> into tensor<1x64xf32>
// CHECK:             %[[VAL_11:.*]] = tensor.extract_slice %[[VAL_9]]{{\[}}%[[VAL_6]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<32xf32>
// CHECK:             %[[VAL_12:.*]] = tensor.expand_shape %[[VAL_11]] {{\[\[}}0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
// CHECK:             %[[VAL_13:.*]] = tensor.empty() : tensor<32x64xf32>
// CHECK:             %[[VAL_14:.*]] = hivm.hir.vadd ins(%[[VAL_12]], %[[VAL_10]] : tensor<32x1xf32>, tensor<1x64xf32>) outs(%[[VAL_13]] : tensor<32x64xf32>) broadcast = [0, 1] -> tensor<32x64xf32>
// CHECK:             %[[VAL_7:.*]] = memref.subview %[[VAL_1]]{{\[}}%[[VAL_6]], 0] [32, 64] [1, 1] {to_be_bubbled_slice = 0 : i64} : memref<64x64xf32> to memref<32x64xf32, strided<[64, 1], offset: ?>>
// CHECK:             hivm.hir.store ins(%[[VAL_14]] : tensor<32x64xf32>) outs(%[[VAL_7]] : memref<32x64xf32, strided<[64, 1], offset: ?>>) {tiled_op}
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK:           return
// CHECK:         }
// expected-remark @+1{{Selected tiling dim might have broadcast two different axis. Automatically disables strict mode.}}
func.func @broadcast_two_different_dims(%arg0: tensor<64xf32>, %arg1: memref<64x64xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %0 = tensor.empty() : tensor<64xf32>
  %1 = tensor.empty() : tensor<64x64xf32>
  %2 = hivm.hir.vln ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
// expected-warning @+1{{Extract slice is not fully bubbled up}}
  %expanded = tensor.expand_shape %2 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %expanded_0 = tensor.expand_shape %2 [[0, 1]] output_shape [1, 64] : tensor<64xf32> into tensor<1x64xf32>
  %3 = hivm.hir.vadd ins(%expanded, %expanded_0 : tensor<64x1xf32>, tensor<1x64xf32>) outs(%1 : tensor<64x64xf32>) broadcast = [0, 1] -> tensor<64x64xf32>
  hivm.hir.store ins(%3 : tensor<64x64xf32>) outs(%arg1 : memref<64x64xf32>)
  return
}

// -----

// The DMA burst starts at destination offset minus left padding. Derive both
// from the same tile-local landing point in the fresh allocation.
// CHECK-LABEL: func.func @padded_tail_load(
// CHECK: %[[BLOCK:.*]] = arith.constant 8 : index
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<32xf32>
// CHECK: %[[DST:.*]] = memref.subview %[[BUF]][%[[OFFSET:[0-9]+]]]
// CHECK: %[[PAD:.*]] = arith.remui %[[OFFSET]], %[[BLOCK]] : index
// CHECK: hivm.hir.load ins({{.*}}) outs(%[[DST]] : {{.*}}) {{.*}}left_padding_num = %[[PAD]] : index
// CHECK: mapping = [#hivm.sub_block<x>]
func.func @padded_tail_load(%src: memref<?xf32>, %out: memref<64xf32>, %start: index, %len: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %c8 = arith.constant 8 : index
  %zero = arith.constant 0.0 : f32
  %buffer = memref.alloc() : memref<64xf32>
  %source = memref.reinterpret_cast %src to offset: [0], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32>
  %src_tail = memref.subview %source[%start] [%len] [1] : memref<64xf32> to memref<?xf32, strided<[1], offset: ?>>
  %dst_tail = memref.subview %buffer[%start] [%len] [1] : memref<64xf32> to memref<?xf32, strided<[1], offset: ?>>
  %pad = arith.remui %start, %c8 : index
  hivm.hir.load ins(%src_tail : memref<?xf32, strided<[1], offset: ?>>) outs(%dst_tail : memref<?xf32, strided<[1], offset: ?>>) pad_mode = <PadValue> pad_value = %zero : f32 left_padding_num = %pad : index init_out_buffer = true
  %t = bufferization.to_tensor %buffer restrict writable : memref<64xf32>
  hivm.hir.store ins(%t : tensor<64xf32>) outs(%out : memref<64xf32>)
  return
}

// -----

// The MesaNet beta load tiles dimension 0 of a rank-2 destination.
// CHECK-LABEL: func.func @padded_column_vector(
// CHECK-SAME: %[[START:[a-zA-Z0-9_]+]]: index,
// CHECK: %[[BLOCK:.*]] = arith.constant 16 : index
// CHECK: %[[PAD:.*]] = arith.remui %[[START]], %[[BLOCK]] : index
// CHECK: hivm.hir.load ins({{.*}}) outs({{.*}} : memref<?x1xf16, {{.*}}>) {{.*}}left_padding_num = %[[PAD]] : index
// CHECK: mapping = [#hivm.sub_block<x>]
func.func @padded_column_vector(%src: memref<?xf16>, %out: memref<32x1xf16>, %start: index, %len: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %c16 = arith.constant 16 : index
  %zero = arith.constant 0.0 : f16
  %buffer = memref.alloc() : memref<32x1xf16>
  %source = memref.reinterpret_cast %src to offset: [0], sizes: [32, 1], strides: [8, 1] : memref<?xf16> to memref<32x1xf16, strided<[8, 1]>>
  %src_tail = memref.subview %source[%start, 0] [%len, 1] [1, 1] : memref<32x1xf16, strided<[8, 1]>> to memref<?x1xf16, strided<[8, 1], offset: ?>>
  %dst_tail = memref.subview %buffer[%start, 0] [%len, 1] [1, 1] : memref<32x1xf16> to memref<?x1xf16, strided<[1, 1], offset: ?>>
  %pad = arith.remui %start, %c16 : index
  hivm.hir.load ins(%src_tail : memref<?x1xf16, strided<[8, 1], offset: ?>>) outs(%dst_tail : memref<?x1xf16, strided<[1, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %zero : f16 left_padding_num = %pad : index init_out_buffer = true
  %t = bufferization.to_tensor %buffer restrict writable : memref<32x1xf16>
  hivm.hir.store ins(%t : tensor<32x1xf16>) outs(%out : memref<32x1xf16>)
  return
}

// -----

// A 20-element f32 tile is not a whole number of DMA blocks.
// CHECK-LABEL: func.func @padded_tail_unaligned_tile(
// CHECK: limit_sub_block_id0
func.func @padded_tail_unaligned_tile(%src: memref<?xf32>, %out: memref<40xf32>, %start: index, %len: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %c8 = arith.constant 8 : index
  %zero = arith.constant 0.0 : f32
  %buffer = memref.alloc() : memref<40xf32>
  %source = memref.reinterpret_cast %src to offset: [0], sizes: [40], strides: [1] : memref<?xf32> to memref<40xf32>
  %src_tail = memref.subview %source[%start] [%len] [1] : memref<40xf32> to memref<?xf32, strided<[1], offset: ?>>
  %dst_tail = memref.subview %buffer[%start] [%len] [1] : memref<40xf32> to memref<?xf32, strided<[1], offset: ?>>
  %pad = arith.remui %start, %c8 : index
  hivm.hir.load ins(%src_tail : memref<?xf32, strided<[1], offset: ?>>) outs(%dst_tail : memref<?xf32, strided<[1], offset: ?>>) pad_mode = <PadValue> pad_value = %zero : f32 left_padding_num = %pad : index init_out_buffer = true
  %t = bufferization.to_tensor %buffer restrict writable : memref<40xf32>
  hivm.hir.store ins(%t : tensor<40xf32>) outs(%out : memref<40xf32>)
  return
}

// -----

// Tiling rows preserves the innermost landing offset and padding operand.
// CHECK-LABEL: func.func @outer_tile_left_padding(
// CHECK-SAME: %[[PAD:[a-zA-Z0-9_]+]]: index)
// CHECK: hivm.hir.load ins({{.*}}) outs({{.*}} : memref<32x?xf32, {{.*}}>) {{.*}}left_padding_num = %[[PAD]] : index
// CHECK: mapping = [#hivm.sub_block<x>]
func.func @outer_tile_left_padding(%src: memref<?xf32>, %out: memref<64x16xf32>, %start: index, %len: index, %pad: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %zero = arith.constant 0.0 : f32
  %buffer = memref.alloc() : memref<64x16xf32>
  %source = memref.reinterpret_cast %src to offset: [0], sizes: [64, 16], strides: [16, 1] : memref<?xf32> to memref<64x16xf32>
  %src_tail = memref.subview %source[0, %start] [64, %len] [1, 1] : memref<64x16xf32> to memref<64x?xf32, strided<[16, 1], offset: ?>>
  %dst_tail = memref.subview %buffer[0, %start] [64, %len] [1, 1] : memref<64x16xf32> to memref<64x?xf32, strided<[16, 1], offset: ?>>
  hivm.hir.load ins(%src_tail : memref<64x?xf32, strided<[16, 1], offset: ?>>) outs(%dst_tail : memref<64x?xf32, strided<[16, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %zero : f32 left_padding_num = %pad : index init_out_buffer = true
  %t = bufferization.to_tensor %buffer restrict writable : memref<64x16xf32>
  hivm.hir.store ins(%t : tensor<64x16xf32>) outs(%out : memref<64x16xf32>)
  return
}

// -----
// CHECK-LABEL:   func.func @load_and_store_same_GM(
// CHECK:           limit_sub_block_id0
func.func @load_and_store_same_GM(%arg0: tensor<64xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %c64 = arith.constant 64 : index
  %alloc = memref.alloc() : memref<64xf32>
  %reinterpret_cast = memref.reinterpret_cast %arg1 to offset: [0], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32>
  %0 = arith.minsi %arg5, %c64 : index
  %subview = memref.subview %reinterpret_cast[0] [%0] [1] : memref<64xf32> to memref<?xf32>
  %subview_0 = memref.subview %alloc[0] [%0] [1] : memref<64xf32> to memref<?xf32>
  hivm.hir.load ins(%subview : memref<?xf32>) outs(%subview_0 : memref<?xf32>)
  %1 = bufferization.to_tensor %alloc restrict writable : memref<64xf32>
  %2 = tensor.empty() : tensor<64xf32>
  %3 = hivm.hir.vadd ins(%arg0, %1 : tensor<64xf32>, tensor<64xf32>) outs(%2 : tensor<64xf32>) -> tensor<64xf32>
  %extracted_slice = tensor.extract_slice %3[0] [%0] [1] : tensor<64xf32> to tensor<?xf32>
  hivm.hir.store ins(%extracted_slice : tensor<?xf32>) outs(%subview : memref<?xf32>)
  %reinterpret_cast_1 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32>
  %subview_1 = memref.subview %reinterpret_cast_1[0] [%0] [1] : memref<64xf32> to memref<?xf32>
  hivm.hir.store ins(%extracted_slice : tensor<?xf32>) outs(%subview_1 : memref<?xf32>)
  %reinterpret_cast_2 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32>
  %subview_2 = memref.subview %reinterpret_cast_2[0] [%0] [1] : memref<64xf32> to memref<?xf32>
  hivm.hir.store ins(%extracted_slice : tensor<?xf32>) outs(%subview : memref<?xf32>)
  %reinterpret_cast_3 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32>
  %subview_3 = memref.subview %reinterpret_cast_3[0] [%0] [1] : memref<64xf32> to memref<?xf32>
  hivm.hir.store ins(%extracted_slice : tensor<?xf32>) outs(%subview : memref<?xf32>)
  return
}

// -----
// Regbase guards differently shaped or strided views
// sharing the same source and offset, without rejecting every shared root.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// CHECK-LABEL: func.func @regbase_different_sizes
// CHECK: hivm.hir.store
// CHECK-SAME: tiled_op
// CHECK-NEXT: hivm.hir.sync_block[<ALL_SUB_VECTOR>, 14 : i64] tvector_pipe = <PIPE_MTE3> vector_pipe = <PIPE_MTE2>
// CHECK: hivm.hir.load
// CHECK: return
func.func @regbase_different_sizes(%value: tensor<64x64xf32>, %scratch: memref<?xf32>, %out: memref<?xf32>, %offset: index, %other_offset: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %store_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32, strided<[64, 1], offset: ?>>
  %load_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [16, 16], strides: [64, 1] : memref<?xf32> to memref<16x16xf32, strided<[64, 1], offset: ?>>
  %ub = memref.alloc() : memref<16x16xf32>
  hivm.hir.store ins(%value : tensor<64x64xf32>) outs(%store_view : memref<64x64xf32, strided<[64, 1], offset: ?>>)
  hivm.hir.load ins(%load_view : memref<16x16xf32, strided<[64, 1], offset: ?>>) outs(%ub : memref<16x16xf32>)
  %result = bufferization.to_tensor %ub restrict writable : memref<16x16xf32>
  %dst = memref.reinterpret_cast %out to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32>
  hivm.hir.store ins(%result : tensor<16x16xf32>) outs(%dst : memref<16x16xf32>)
  return
}
}
// -----
// Regbase guards differently shaped or strided views
// sharing the same source and offset, without rejecting every shared root.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// CHECK-LABEL: func.func @regbase_different_strides
// CHECK: hivm.hir.store
// CHECK-SAME: tiled_op
// CHECK-NEXT: hivm.hir.sync_block[<ALL_SUB_VECTOR>, 14 : i64] tvector_pipe = <PIPE_MTE3> vector_pipe = <PIPE_MTE2>
// CHECK: hivm.hir.load
// CHECK: return
func.func @regbase_different_strides(%value: tensor<64x64xf32>, %scratch: memref<?xf32>, %out: memref<?xf32>, %offset: index, %other_offset: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %store_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32, strided<[64, 1], offset: ?>>
  %load_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [64, 64], strides: [1, 64] : memref<?xf32> to memref<64x64xf32, strided<[1, 64], offset: ?>>
  %ub = memref.alloc() : memref<64x64xf32>
  hivm.hir.store ins(%value : tensor<64x64xf32>) outs(%store_view : memref<64x64xf32, strided<[64, 1], offset: ?>>)
  hivm.hir.load ins(%load_view : memref<64x64xf32, strided<[1, 64], offset: ?>>) outs(%ub : memref<64x64xf32>)
  %result = bufferization.to_tensor %ub restrict writable : memref<64x64xf32>
  %dst = memref.reinterpret_cast %out to offset: [0], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32>
  hivm.hir.store ins(%result : tensor<64x64xf32>) outs(%dst : memref<64x64xf32>)
  return
}
}
// -----
// Regbase guards differently shaped or strided views
// sharing the same source and offset, without rejecting every shared root.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// CHECK-LABEL: func.func @regbase_identical_views
// CHECK: scf.for
// CHECK: hivm.hir.store
// CHECK-SAME: tiled_op
// CHECK-NOT: hivm.hir.sync_block
// CHECK: return
func.func @regbase_identical_views(%value: tensor<64x64xf32>, %scratch: memref<?xf32>, %out: memref<?xf32>, %offset: index, %other_offset: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %store_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32, strided<[64, 1], offset: ?>>
  %load_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32, strided<[64, 1], offset: ?>>
  %ub = memref.alloc() : memref<64x64xf32>
  hivm.hir.store ins(%value : tensor<64x64xf32>) outs(%store_view : memref<64x64xf32, strided<[64, 1], offset: ?>>)
  hivm.hir.load ins(%load_view : memref<64x64xf32, strided<[64, 1], offset: ?>>) outs(%ub : memref<64x64xf32>)
  %result = bufferization.to_tensor %ub restrict writable : memref<64x64xf32>
  %dst = memref.reinterpret_cast %out to offset: [0], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32>
  hivm.hir.store ins(%result : tensor<64x64xf32>) outs(%dst : memref<64x64xf32>)
  return
}
}
// -----
// The dynamic column offset selects either the stored tile or its neighbor.
// Both tiles fit in each row and use the same row partition.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// CHECK-LABEL: func.func @regbase_column_tiles
// CHECK: hivm.hir.store
// CHECK-SAME: tiled_op
// CHECK-NOT: hivm.hir.sync_block[<ALL_SUB_VECTOR>, 14 : i64]
// CHECK: hivm.hir.load
func.func @regbase_column_tiles(%value: tensor<64x64xf32>, %scratch: memref<?xf32>, %out: memref<?xf32>, %offset: index, %next_tile: i1) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %store_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [64, 64], strides: [128, 1] : memref<?xf32> to memref<64x64xf32, strided<[128, 1], offset: ?>>
  %width = arith.constant 64 : index
  %neighbor = arith.addi %offset, %width : index
  %shifted = arith.select %next_tile, %neighbor, %offset : index
  %load_view = memref.reinterpret_cast %scratch to offset: [%shifted], sizes: [64, 64], strides: [128, 1] : memref<?xf32> to memref<64x64xf32, strided<[128, 1], offset: ?>>
  %ub = memref.alloc() : memref<64x64xf32>
  hivm.hir.store ins(%value : tensor<64x64xf32>) outs(%store_view : memref<64x64xf32, strided<[128, 1], offset: ?>>)
  hivm.hir.load ins(%load_view : memref<64x64xf32, strided<[128, 1], offset: ?>>) outs(%ub : memref<64x64xf32>)
  %result = bufferization.to_tensor %ub restrict writable : memref<64x64xf32>
  %dst = memref.reinterpret_cast %out to offset: [0], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32>
  hivm.hir.store ins(%result : tensor<64x64xf32>) outs(%dst : memref<64x64xf32>)
  return
}
}
// -----
// Regbase guards differently shaped or strided views
// sharing the same source and offset, without rejecting every shared root.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// CHECK-LABEL: func.func @regbase_read_before_write
// CHECK: hivm.hir.load
// CHECK: hivm.hir.store
// CHECK-SAME: tiled_op
// CHECK-NEXT: hivm.hir.sync_block[<ALL_SUB_VECTOR>, 14 : i64] tvector_pipe = <PIPE_MTE3> vector_pipe = <PIPE_MTE2>
// CHECK: hivm.hir.store
// CHECK-NOT: hivm.hir.sync_block
// CHECK: return
func.func @regbase_read_before_write(%value: tensor<64x64xf32>, %scratch: memref<?xf32>, %out: memref<?xf32>, %offset: index, %other_offset: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %store_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32, strided<[64, 1], offset: ?>>
  %load_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [16, 16], strides: [64, 1] : memref<?xf32> to memref<16x16xf32, strided<[64, 1], offset: ?>>
  %ub = memref.alloc() : memref<16x16xf32>
  hivm.hir.load ins(%load_view : memref<16x16xf32, strided<[64, 1], offset: ?>>) outs(%ub : memref<16x16xf32>)
  hivm.hir.store ins(%value : tensor<64x64xf32>) outs(%store_view : memref<64x64xf32, strided<[64, 1], offset: ?>>)
  %result = bufferization.to_tensor %ub restrict writable : memref<16x16xf32>
  %dst = memref.reinterpret_cast %out to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32>
  hivm.hir.store ins(%result : tensor<16x16xf32>) outs(%dst : memref<16x16xf32>)
  return
}
}
// -----
// A dynamic offset can point into the tile written through the larger view.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// CHECK-LABEL: func.func @regbase_unknown_overlap
// CHECK: hivm.hir.store
// CHECK-SAME: tiled_op
// CHECK-NEXT: hivm.hir.sync_block[<ALL_SUB_VECTOR>, 14 : i64] tvector_pipe = <PIPE_MTE3> vector_pipe = <PIPE_MTE2>
// CHECK: hivm.hir.load
// CHECK: return
func.func @regbase_unknown_overlap(%value: tensor<64x64xf32>, %scratch: memref<?xf32>, %out: memref<?xf32>, %offset: index, %other_offset: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %store_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32, strided<[64, 1], offset: ?>>
  %load_view = memref.reinterpret_cast %scratch to offset: [%other_offset], sizes: [16, 16], strides: [64, 1] : memref<?xf32> to memref<16x16xf32, strided<[64, 1], offset: ?>>
  %ub = memref.alloc() : memref<16x16xf32>
  hivm.hir.store ins(%value : tensor<64x64xf32>) outs(%store_view : memref<64x64xf32, strided<[64, 1], offset: ?>>)
  hivm.hir.load ins(%load_view : memref<16x16xf32, strided<[64, 1], offset: ?>>) outs(%ub : memref<16x16xf32>)
  %result = bufferization.to_tensor %ub restrict writable : memref<16x16xf32>
  %dst = memref.reinterpret_cast %out to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32>
  hivm.hir.store ins(%result : tensor<16x16xf32>) outs(%dst : memref<16x16xf32>)
  return
}
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// CHECK-LABEL: func.func @regbase_disjoint_views
// CHECK: scf.for
// CHECK: hivm.hir.store
// CHECK-SAME: tiled_op
// CHECK-NOT: hivm.hir.sync_block
// CHECK: return
func.func @regbase_disjoint_views(%value: tensor<64x64xf32>, %scratch: memref<?xf32>, %out: memref<?xf32>, %offset: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %tile_size = arith.constant 4096 : index
  %other_offset = arith.addi %offset, %tile_size : index
  %store_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32, strided<[64, 1], offset: ?>>
  %load_view = memref.reinterpret_cast %scratch to offset: [%other_offset], sizes: [16, 16], strides: [64, 1] : memref<?xf32> to memref<16x16xf32, strided<[64, 1], offset: ?>>
  %ub = memref.alloc() : memref<16x16xf32>
  hivm.hir.store ins(%value : tensor<64x64xf32>) outs(%store_view : memref<64x64xf32, strided<[64, 1], offset: ?>>)
  hivm.hir.load ins(%load_view : memref<16x16xf32, strided<[64, 1], offset: ?>>) outs(%ub : memref<16x16xf32>)
  %result = bufferization.to_tensor %ub restrict writable : memref<16x16xf32>
  %dst = memref.reinterpret_cast %out to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32>
  hivm.hir.store ins(%result : tensor<16x16xf32>) outs(%dst : memref<16x16xf32>)
  return
}
}

// -----
// A marked hazard store that the slice patterns cannot split keeps 1:2
// sub-blocks, but the store itself is restricted to sub-block 0. Since the
// aliasing load still runs on every sub-block, the limit path must emit the
// cross-sub-block barrier after the guard, otherwise the load races the store.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// CHECK-LABEL: func.func @regbase_unsliceable_hazard_store
// CHECK: } {limit_sub_block_id0}
// CHECK-NEXT: hivm.hir.sync_block[<ALL_SUB_VECTOR>, 14 : i64] tvector_pipe = <PIPE_MTE3> vector_pipe = <PIPE_MTE2>
// The tiled load view is sliced per row before the load consumes it.
// CHECK: memref.subview
// CHECK: hivm.hir.load
// CHECK-NOT: hivm.sync_after_tiled_gm_store
func.func @regbase_unsliceable_hazard_store(%value: tensor<1x1xf32>, %scratch: memref<?xf32>, %out: memref<?xf32>, %offset: index, %n: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // Same offset, different view geometry: the layouts differ and the alias
  // query cannot prove them disjoint, so the store is marked for a barrier.
  %store_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [1, 1], strides: [64, 1] : memref<?xf32> to memref<1x1xf32, strided<[64, 1], offset: ?>>
  %load_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [16, 16], strides: [64, 1] : memref<?xf32> to memref<16x16xf32, strided<[64, 1], offset: ?>>
  %ub = memref.alloc() : memref<16x16xf32>
  // A single element cannot be split across two sub-blocks.
  hivm.hir.store ins(%value : tensor<1x1xf32>) outs(%store_view : memref<1x1xf32, strided<[64, 1], offset: ?>>)
  hivm.hir.load ins(%load_view : memref<16x16xf32, strided<[64, 1], offset: ?>>) outs(%ub : memref<16x16xf32>)
  // An unrelated tillable store so "no store was tiled" is not the reason.
  scf.for %i = %c0 to %n step %c1 {
    %result = bufferization.to_tensor %ub restrict writable : memref<16x16xf32>
    %dst = memref.reinterpret_cast %out to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32>
    hivm.hir.store ins(%result : tensor<16x16xf32>) outs(%dst : memref<16x16xf32>)
  }
  return
}
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// CHECK-LABEL: func.func @regbase_post_store_sync
// CHECK: hivm.hir.store
// CHECK-SAME: tiled_op
// CHECK-NEXT: hivm.hir.sync_block[<ALL_SUB_VECTOR>, 14 : i64] tvector_pipe = <PIPE_MTE3> vector_pipe = <PIPE_MTE2>
// CHECK: scf.for
// CHECK: hivm.hir.load
// CHECK-NOT: hivm.hir.sync_block
// CHECK: return
func.func @regbase_post_store_sync(%value: tensor<64x64xf32>, %scratch: memref<?xf32>, %out: memref<?xf32>, %offset: index, %other_offset: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %store_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32, strided<[64, 1], offset: ?>>
  %load_view = memref.reinterpret_cast %scratch to offset: [%other_offset], sizes: [16, 16], strides: [64, 1] : memref<?xf32> to memref<16x16xf32, strided<[64, 1], offset: ?>>
  %ub = memref.alloc() : memref<16x16xf32>
  hivm.hir.store ins(%value : tensor<64x64xf32>) outs(%store_view : memref<64x64xf32, strided<[64, 1], offset: ?>>)
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %other_offset step %c1 {
    hivm.hir.load ins(%load_view : memref<16x16xf32, strided<[64, 1], offset: ?>>) outs(%ub : memref<16x16xf32>)
    %result = bufferization.to_tensor %ub restrict writable : memref<16x16xf32>
    %dst = memref.reinterpret_cast %out to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32>
    hivm.hir.store ins(%result : tensor<16x16xf32>) outs(%dst : memref<16x16xf32>)
  }
  return
}
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
// CHECK-LABEL: func.func @regbase_same_loop_overlap
// CHECK: scf.for
// CHECK: scf.for
// CHECK: hivm.hir.store
// CHECK-SAME: tiled_op
// CHECK-NEXT: hivm.hir.sync_block[<ALL_SUB_VECTOR>, 14 : i64] tvector_pipe = <PIPE_MTE3> vector_pipe = <PIPE_MTE2>
// CHECK: hivm.hir.load
// CHECK: hivm.hir.store
// CHECK-NOT: hivm.hir.sync_block
// CHECK: return
func.func @regbase_same_loop_overlap(%value: tensor<64x64xf32>, %scratch: memref<?xf32>, %out: memref<?xf32>, %offset: index, %other_offset: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %store_view = memref.reinterpret_cast %scratch to offset: [%offset], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32, strided<[64, 1], offset: ?>>
  %load_view = memref.reinterpret_cast %scratch to offset: [%other_offset], sizes: [16, 16], strides: [64, 1] : memref<?xf32> to memref<16x16xf32, strided<[64, 1], offset: ?>>
  %ub = memref.alloc() : memref<16x16xf32>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %other_offset step %c1 {
    hivm.hir.store ins(%value : tensor<64x64xf32>) outs(%store_view : memref<64x64xf32, strided<[64, 1], offset: ?>>)
    hivm.hir.load ins(%load_view : memref<16x16xf32, strided<[64, 1], offset: ?>>) outs(%ub : memref<16x16xf32>)
    %result = bufferization.to_tensor %ub restrict writable : memref<16x16xf32>
    %dst = memref.reinterpret_cast %out to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32>
    hivm.hir.store ins(%result : tensor<16x16xf32>) outs(%dst : memref<16x16xf32>)
  }
  return
}
}

// -----
// CHECK-LABEL:   func.func @unstructure_store(
// CHECK:           scf.if %[[VAL_14:.*]] {
// CHECK:             hivm.hir.store ins(%[[VAL_10:.*]] : tensor<1xf32>) outs(%[[VAL_11:.*]] : memref<1xf32, strided<[1], offset: ?>>)
// CHECK:           } {limit_sub_block_id0}
// CHECK:           scf.if %[[VAL_17:.*]] {
// CHECK:             hivm.hir.store ins(%[[VAL_2:.*]] : tensor<64xf32>) outs(%[[VAL_3:.*]] : memref<64xf32>)
// CHECK:           } {limit_sub_block_id0}
func.func @unstructure_store(%arg0: tensor<64xf32>, %arg1: memref<64xf32>, %arg2: tensor<64xf32>, %arg3: memref<64xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %0 = tensor.empty() : tensor<64xf32>
  %1 = hivm.hir.vln ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
  scf.for %arg4 = %c0 to %c64 step %c1 {
    %extracted_slice = tensor.extract_slice %1[%arg4] [1] [1] : tensor<64xf32> to tensor<1xf32>
    %subview = memref.subview %arg1[%arg4] [1] [1] : memref<64xf32> to memref<1xf32, strided<[1], offset: ?>>
    hivm.hir.store ins(%extracted_slice : tensor<1xf32>) outs(%subview : memref<1xf32, strided<[1], offset: ?>>)
  } {ExtractedLoadOrStore}
  hivm.hir.store ins(%arg2 : tensor<64xf32>) outs(%arg3 : memref<64xf32>)
  return
}

// -----
// CHECK-LABEL:   func.func @store_with_static_mask(
// CHECK-SAME:                                      %[[VAL_0:.*]]: tensor<64xf32>,
// CHECK-SAME:                                      %[[VAL_1:.*]]: memref<64xf32>)
// CHECK:           %[[VAL_2:.*]] = arith.constant 32 : index
// CHECK:           %[[VAL_3:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_4:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_5:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_3]] to %[[VAL_5]] step %[[VAL_4]] {
// CHECK:             %[[VAL_7:.*]] = affine.apply #[[$ATTR_0]](){{\[}}%[[VAL_6]]]
// CHECK:             %[[VAL_9:.*]] = tensor.extract_slice %[[VAL_0]]{{\[}}%[[VAL_7]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<32xf32>
// CHECK:             %[[VAL_10:.*]] = tensor.empty() : tensor<32xf32>
// CHECK:             %[[VAL_11:.*]] = hivm.hir.vln ins(%[[VAL_9]] : tensor<32xf32>) outs(%[[VAL_10]] : tensor<32xf32>) -> tensor<32xf32>
// CHECK:             %[[VAL_12:.*]] = arith.minsi %[[VAL_7]], %[[VAL_4]] : index
// CHECK:             %[[VAL_13:.*]] = arith.subi %[[VAL_4]], %[[VAL_12]] : index
// CHECK:             %[[VAL_14:.*]] = arith.minsi %[[VAL_13]], %[[VAL_2]] : index
// CHECK:             %[[VAL_15:.*]] = tensor.extract_slice %[[VAL_11]][0] {{\[}}%[[VAL_14]]] [1] : tensor<32xf32> to tensor<?xf32>
// CHECK:             %[[VAL_8:.*]] = memref.subview %[[VAL_1]]{{\[}}%[[VAL_7]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : memref<64xf32> to memref<32xf32, strided<[1], offset: ?>>
// CHECK:             %[[VAL_16:.*]] = memref.subview %[[VAL_8]][0] {{\[}}%[[VAL_14]]] [1] : memref<32xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
// CHECK:             hivm.hir.store ins(%[[VAL_15]] : tensor<?xf32>) outs(%[[VAL_16]] : memref<?xf32, strided<[1], offset: ?>>) {tiled_op}
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK:           return
// CHECK:         }
func.func @store_with_static_mask(%arg0: tensor<64xf32>, %arg1: memref<64xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %0 = tensor.empty() : tensor<64xf32>
  %1 = hivm.hir.vln ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
  %extracted_slice = tensor.extract_slice %1[0] [1] [1] : tensor<64xf32> to tensor<1xf32>
  %subview = memref.subview %arg1[0] [1] [1] : memref<64xf32> to memref<1xf32>
  hivm.hir.store ins(%extracted_slice : tensor<1xf32>) outs(%subview : memref<1xf32>)
  return
}

// -----
// CHECK: #[[$ATTR_0:.+]] = affine_map<()[s0] -> (s0 * 32)>
// CHECK-LABEL:   func.func @tile_and_bind_while(
// CHECK-SAME:                                   %[[VAL_0:.*]]: tensor<64xf32>,
// CHECK-SAME:                                   %[[VAL_1:.*]]: memref<64xf32>)
// CHECK:           %[[VAL_2:.*]] = arith.constant 1 : i32
// CHECK:           %[[VAL_3:.*]] = arith.constant 0 : i32
// CHECK:           %[[VAL_4:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_5:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_6:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_7:.*]] = %[[VAL_4]] to %[[VAL_6]] step %[[VAL_5]] {
// CHECK:             %[[VAL_8:.*]] = affine.apply #[[$ATTR_0]](){{\[}}%[[VAL_7]]]
// CHECK:             %[[VAL_10:.*]] = tensor.extract_slice %[[VAL_0]]{{\[}}%[[VAL_8]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<32xf32>
// CHECK:             %[[VAL_11:.*]]:2 = scf.while (%[[VAL_12:.*]] = %[[VAL_10]], %[[VAL_13:.*]] = %[[VAL_3]]) : (tensor<32xf32>, i32) -> (tensor<32xf32>, i32) {
// CHECK:               %[[VAL_14:.*]] = arith.cmpi slt, %[[VAL_13]], %[[VAL_2]] : i32
// CHECK:               scf.condition(%[[VAL_14]]) %[[VAL_12]], %[[VAL_13]] : tensor<32xf32>, i32
// CHECK:             } do {
// CHECK:             ^bb0(%[[VAL_15:.*]]: tensor<32xf32>, %[[VAL_16:.*]]: i32):
// CHECK:               %[[VAL_17:.*]] = tensor.empty() : tensor<32xf32>
// CHECK:               %[[VAL_18:.*]] = hivm.hir.vln ins(%[[VAL_15]] : tensor<32xf32>) outs(%[[VAL_17]] : tensor<32xf32>) -> tensor<32xf32>
// CHECK:               %[[VAL_19:.*]] = arith.addi %[[VAL_16]], %[[VAL_2]] : i32
// CHECK:               scf.yield %[[VAL_18]], %[[VAL_19]] : tensor<32xf32>, i32
// CHECK:             }
// CHECK:             %[[VAL_9:.*]] = memref.subview %[[VAL_1]]{{\[}}%[[VAL_8]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : memref<64xf32> to memref<32xf32, strided<[1], offset: ?>>
// CHECK:             hivm.hir.store ins(%[[VAL_11]]#0 : tensor<32xf32>) outs(%[[VAL_9]] : memref<32xf32, strided<[1], offset: ?>>) {tiled_op}
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK:           return
// CHECK:         }
func.func @tile_and_bind_while(%arg0: tensor<64xf32>, %arg1: memref<64xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %0 = tensor.empty() : tensor<64xf32>
  %1:2 = scf.while (%arg2 = %arg0, %arg3 = %c0_i32) : (tensor<64xf32>, i32) -> (tensor<64xf32>, i32) {
    %2 = arith.cmpi slt, %arg3, %c1_i32 : i32
    scf.condition(%2) %arg2, %arg3 : tensor<64xf32>, i32
  } do {
  ^bb0(%arg2: tensor<64xf32>, %arg3: i32):
    %2 = hivm.hir.vln ins(%arg2 : tensor<64xf32>) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
    %3 = arith.addi %arg3, %c1_i32 : i32
    scf.yield %2, %3 : tensor<64xf32>, i32
  }
  hivm.hir.store ins(%1#0 : tensor<64xf32>) outs(%arg1 : memref<64xf32>)
  return
}

// -----
// CHECK-LABEL:   func.func @dynamic_shape_insert_slice
// CHECK:         %[[SRC:.*]] = tensor.extract_slice %arg0[%[[ROW:.*]], 0] [32, %arg2] [1, 1]
// CHECK:         %[[INS:.*]] = tensor.insert_slice %[[SRC]] into %{{.*}}[0, 0] [32, %arg2] [1, 1]
// CHECK:         hivm.hir.store ins(%[[INS]] : tensor<32x64xf32>)
// CHECK:         mapping = [#hivm.sub_block<x>]
func.func @dynamic_shape_insert_slice(%arg0: tensor<64x?xf32>, %arg1: memref<64x64xf32>, %arg2: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %0 = tensor.empty() : tensor<64x64xf32>
  %inserted_slice = tensor.insert_slice %arg0 into %0[0, 0] [64, %arg2] [1, 1] : tensor<64x?xf32> into tensor<64x64xf32>
  hivm.hir.store ins(%inserted_slice : tensor<64x64xf32>) outs(%arg1 : memref<64x64xf32>)
  return
}


// -----
// CHECK: #[[$ATTR_0:.+]] = affine_map<()[s0] -> (s0 * 16)>
// CHECK: #[[$ATTR_1:.+]] = affine_map<()[s0] -> (s0 * 32)>
// CHECK-LABEL:   func.func @tile_and_bind_scope(
// CHECK-SAME:                                   %[[VAL_0:.*]]: memref<?xf32>,
// CHECK-SAME:                                   %[[VAL_1:.*]]: tensor<64xf32>,
// CHECK-SAME:                                   %[[VAL_2:.*]]: tensor<64xf32>)
// CHECK:           %[[VAL_3:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_4:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_5:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_3]] to %[[VAL_5]] step %[[VAL_4]] {
// CHECK:             %[[VAL_7:.*]] = affine.apply #[[$ATTR_0]](){{\[}}%[[VAL_6]]]
// CHECK:             %[[VAL_8:.*]] = affine.apply #[[$ATTR_1]](){{\[}}%[[VAL_6]]]
// CHECK:             %[[VAL_9:.*]] = tensor.extract_slice %[[VAL_1]]{{\[}}%[[VAL_8]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<32xf32>
// CHECK:             %[[VAL_10:.*]] = tensor.extract_slice %[[VAL_2]]{{\[}}%[[VAL_8]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<32xf32>
// CHECK:             %[[VAL_11:.*]] = scope.scope : () -> tensor<32xf32> {
// CHECK:               %[[VAL_12:.*]] = tensor.empty() : tensor<32xf32>
// CHECK:               %[[VAL_13:.*]] = scf.for %[[VAL_14:.*]] = %[[VAL_3]] to %[[VAL_5]] step %[[VAL_4]] iter_args(%[[VAL_15:.*]] = %[[VAL_12]]) -> (tensor<32xf32>) {
// CHECK:                 %[[VAL_16:.*]] = affine.apply #[[$ATTR_0]](){{\[}}%[[VAL_14]]]
// CHECK:                 %[[VAL_17:.*]] = affine.apply #[[$ATTR_1]](){{\[}}%[[VAL_14]]]
// CHECK:                 %[[VAL_18:.*]] = memref.reinterpret_cast %[[VAL_0]] to offset: {{\[}}%[[VAL_17]]], sizes: [32], strides: [1] : memref<?xf32> to memref<32xf32, strided<[1], offset: ?>>
// CHECK-DAG:             %[[VAL_20:.*]] = memref.subview %[[VAL_18]]{{\[}}%[[VAL_7]]] [16] [1] {to_be_bubbled_slice = 0 : i64} : memref<32xf32, strided<[1], offset: ?>> to memref<16xf32, strided<[1], offset: ?>>
// CHECK-DAG:             %[[VAL_19:.*]] = memref.alloc() : memref<16xf32>
// CHECK:                 hivm.hir.load ins(%[[VAL_20]] : memref<16xf32, strided<[1], offset: ?>>) outs(%[[VAL_19]] : memref<16xf32>)
// CHECK:                 %[[VAL_21:.*]] = bufferization.to_tensor %[[VAL_19]] restrict writable : memref<16xf32>
// CHECK:                 %[[VAL_22:.*]] = tensor.empty() : tensor<16xf32>
// CHECK:                 %[[VAL_23:.*]] = hivm.hir.vln ins(%[[VAL_21]] : tensor<16xf32>) outs(%[[VAL_22]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK:                 %[[VAL_24:.*]] = tensor.insert_slice %[[VAL_23]] into %[[VAL_15]]{{\[}}%[[VAL_16]]] [16] [1] : tensor<16xf32> into tensor<32xf32>
// CHECK:                 scf.yield %[[VAL_24]] : tensor<32xf32>
// CHECK:               }
// CHECK:               %[[VAL_25:.*]] = hivm.hir.store ins(%[[VAL_13]] : tensor<32xf32>) outs(%[[VAL_9]] : tensor<32xf32>) {tiled_op} -> tensor<32xf32>
// CHECK:               annotation.mark %[[VAL_25]] : tensor<32xf32>
// CHECK:               scope.return %[[VAL_13]] : tensor<32xf32>
// CHECK:             }
// CHECK:             %[[VAL_26:.*]] = hivm.hir.store ins(%[[VAL_11]] : tensor<32xf32>) outs(%[[VAL_10]] : tensor<32xf32>) {tiled_op} -> tensor<32xf32>
// CHECK:             annotation.mark %[[VAL_26]] : tensor<32xf32>
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK:           return
// CHECK:         }
#map = affine_map<()[s0] -> (s0 * 32)>
module {
  func.func @tile_and_bind_scope(%arg0: memref<?xf32>, %arg1: tensor<64xf32>, %arg2: tensor<64xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %0 = tensor.empty() : tensor<64xf32>
    %1 = tensor.empty() : tensor<32xf32>
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    %c8 = arith.constant 8 : index
    %cst = arith.constant 0.000000e+00 : f32
    %2 = scope.scope : () -> tensor<64xf32> {
      %4 = scf.for %arg3 = %c0 to %c2 step %c1 iter_args(%arg4 = %0) -> (tensor<64xf32>) {
        %6 = affine.apply #map()[%arg3]
        %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%6], sizes: [32], strides: [1] : memref<?xf32> to memref<32xf32, strided<[1], offset: ?>>
        %alloc = memref.alloc() : memref<32xf32>
        hivm.hir.load ins(%reinterpret_cast : memref<32xf32, strided<[1], offset: ?>>) outs(%alloc : memref<32xf32>)
        %7 = bufferization.to_tensor %alloc restrict writable : memref<32xf32>
        %8 = hivm.hir.vln ins(%7 : tensor<32xf32>) outs(%1 : tensor<32xf32>) -> tensor<32xf32>
        %inserted_slice = tensor.insert_slice %8 into %arg4[%6] [32] [1] : tensor<32xf32> into tensor<64xf32>
        scf.yield %inserted_slice : tensor<64xf32>
      }
      %5 = hivm.hir.store ins(%4 : tensor<64xf32>) outs(%arg1 : tensor<64xf32>) -> tensor<64xf32>
      annotation.mark %5 : tensor<64xf32>
      scope.return %4 : tensor<64xf32>
    }
    %3 = hivm.hir.store ins(%2 : tensor<64xf32>) outs(%arg2 : tensor<64xf32>) -> tensor<64xf32>
    annotation.mark %3 : tensor<64xf32>
    return
  }
}

// -----
// CHECK: #[[$ATTR_0:.+]] = affine_map<()[s0] -> (s0 * 32)>
// CHECK-LABEL:   func.func @store_with_nonzero_offset_dynamic_mask(
// CHECK-SAME:                                                      %[[VAL_0:.*]]: tensor<64xf32>,
// CHECK-SAME:                                                      %[[VAL_1:.*]]: memref<64xf32>,
// CHECK-SAME:                                                      %[[VAL_2:.*]]: index,
// CHECK-SAME:                                                      %[[VAL_3:.*]]: index)
// CHECK:           %[[VAL_4:.*]] = arith.constant 32 : index
// CHECK:           %[[VAL_5:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK:           %[[VAL_7:.*]] = arith.constant 2 : index
// CHECK:           scf.for %[[VAL_8:.*]] = %[[VAL_5]] to %[[VAL_7]] step %[[VAL_6]] {
// CHECK:             %[[VAL_9:.*]] = affine.apply #[[$ATTR_0]](){{\[}}%[[VAL_8]]]
// CHECK:             %[[VAL_11:.*]] = tensor.extract_slice %[[VAL_0]]{{\[}}%[[VAL_9]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : tensor<64xf32> to tensor<32xf32>
// CHECK:             %[[VAL_12:.*]] = tensor.empty() : tensor<32xf32>
// CHECK:             %[[VAL_13:.*]] = hivm.hir.vln ins(%[[VAL_11]] : tensor<32xf32>) outs(%[[VAL_12]] : tensor<32xf32>) -> tensor<32xf32>
// CHECK:             %[[REL:.*]] = arith.subi %[[VAL_2]], %[[VAL_9]] : index
// CHECK:             %[[END:.*]] = arith.addi %[[REL]], %[[VAL_3]] : index
// CHECK:             %[[LB:.*]] = arith.maxsi %[[REL]], %[[VAL_5]] : index
// CHECK:             %[[VAL_20:.*]] = arith.minsi %[[LB]], %[[VAL_4]] : index
// CHECK:             %[[UB:.*]] = arith.minsi %[[END]], %[[VAL_4]] : index
// CHECK:             %[[CLAMPED:.*]] = arith.maxsi %[[VAL_20]], %[[UB]] : index
// CHECK:             %[[VAL_19:.*]] = arith.subi %[[CLAMPED]], %[[VAL_20]] : index
// CHECK:             %[[VAL_21:.*]] = tensor.extract_slice %[[VAL_13]]{{\[}}%[[VAL_20]]] {{\[}}%[[VAL_19]]] [1] : tensor<32xf32> to tensor<?xf32>
// CHECK:             %[[VAL_10:.*]] = memref.subview %[[VAL_1]]{{\[}}%[[VAL_9]]] [32] [1] {to_be_bubbled_slice = 0 : i64} : memref<64xf32> to memref<32xf32, strided<[1], offset: ?>>
// CHECK:             %[[VAL_22:.*]] = arith.minsi %[[VAL_9]], %[[VAL_3]] : index
// CHECK:             %[[VAL_23:.*]] = arith.subi %[[VAL_3]], %[[VAL_22]] : index
// CHECK:             %[[VAL_24:.*]] = arith.minsi %[[VAL_23]], %[[VAL_4]] : index
// CHECK:             %[[VAL_25:.*]] = memref.subview %[[VAL_10]][0] {{\[}}%[[VAL_24]]] [1] : memref<32xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
// CHECK:             hivm.hir.store ins(%[[VAL_21]] : tensor<?xf32>) outs(%[[VAL_25]] : memref<?xf32, strided<[1], offset: ?>>) {tiled_op}
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK:           return
// CHECK:         }
func.func @store_with_nonzero_offset_dynamic_mask(%arg0: tensor<64xf32>, %arg1: memref<64xf32>, %offset: index, %size: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %0 = tensor.empty() : tensor<64xf32>
  %1 = hivm.hir.vln ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
  %extracted_slice = tensor.extract_slice %1[%offset] [%size] [1] : tensor<64xf32> to tensor<?xf32>
  %subview = memref.subview %arg1[0] [%size] [1] : memref<64xf32> to memref<?xf32>
  hivm.hir.store ins(%extracted_slice : tensor<?xf32>) outs(%subview : memref<?xf32>)
  return
}

// -----

// CHECK-LABEL: func.func @check_split_indirect_store
// CHECK: scf.for
// CHECK: hivm.hir.indirect_store ins(%{{.*}} : tensor<8x64xf16>, %{{.*}} : tensor<8x64xi64>, %{{.*}} : tensor<8x64xi1>) outs(%arg0 : memref<?xf16>)
// CHECK-NOT: limit_sub_block_id0
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @check_split_indirect_store(%arg0: memref<?xf16>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
    %c0_i64 = arith.constant 0 : i64
    %true = arith.constant true
    %cst = arith.constant 0.000000e+00 : f16
    %0 = tensor.empty() : tensor<16x64xf16>
    %1 = hivm.hir.vbrc ins(%cst : f16) outs(%0 : tensor<16x64xf16>) -> tensor<16x64xf16>
    %2 = tensor.empty() : tensor<16x64xi64>
    %3 = hivm.hir.vbrc ins(%c0_i64 : i64) outs(%2 : tensor<16x64xi64>) -> tensor<16x64xi64>
    %4 = tensor.empty() : tensor<16x64xi1>
    %5 = hivm.hir.vbrc ins(%true : i1) outs(%4 : tensor<16x64xi1>) -> tensor<16x64xi1>
    hivm.hir.indirect_store ins(%1 : tensor<16x64xf16>, %3 : tensor<16x64xi64>, %5 : tensor<16x64xi1>) outs(%arg0 : memref<?xf16>)
    return
  }
}

// -----

// CHECK-LABEL:   func.func @brc_two_dim_with_reduction_dim
// CHECK-NOT: scf.if
// CHECK: hivm.hir.vreduce <sum> ins(%[[VAL_24:.*]] : tensor<16x8xf32>) outs(%[[VAL_26:.*]] : tensor<1x8xf32>) reduce_dims = [0] -> tensor<1x8xf32>
// CHECK: hivm.hir.store
// CHECK-NOT: limit_sub_block_id0
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  // expected-remark @+1{{Selected tiling dim might have broadcast two different axis. Automatically disables strict mode.}}
  func.func @brc_two_dim_with_reduction_dim(%arg0: tensor<16xf32>, %arg1: memref<?xf32>, %arg2: index) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<16x16xf32>
    %1 = tensor.empty() : tensor<16xf32>
    %2 = tensor.empty() : tensor<16xi32>
    %3 = hivm.hir.varange offset[%c0] strides[%c1] outs(%2 : tensor<16xi32>) -> tensor<16xi32>
    %4 = tensor.empty() : tensor<16x16xi32>
    %expanded = tensor.expand_shape %3 [[0, 1]] output_shape [16, 1] : tensor<16xi32> into tensor<16x1xi32>
    %5 = hivm.hir.vbrc ins(%expanded : tensor<16x1xi32>) outs(%4 : tensor<16x16xi32>) broadcast_dims = [1] -> tensor<16x16xi32>
    // expected-warning @+1{{Extract slice is not fully bubbled up}}
    %expanded_0 = tensor.expand_shape %3 [[0, 1]] output_shape [1, 16] : tensor<16xi32> into tensor<1x16xi32>
    %6 = hivm.hir.vbrc ins(%expanded_0 : tensor<1x16xi32>) outs(%4 : tensor<16x16xi32>) broadcast_dims = [0] -> tensor<16x16xi32>
    %7 = tensor.empty() : tensor<16x16xi1>
    %8 = hivm.hir.vcmp ins(%5, %6 : tensor<16x16xi32>, tensor<16x16xi32>) outs(%7 : tensor<16x16xi1>) -> tensor<16x16xi1>
    %9 = hivm.hir.vcast ins(%8 : tensor<16x16xi1>) outs(%0 : tensor<16x16xf32>) cast = <cast_unsigned> -> tensor<16x16xf32>
    %expanded_1 = tensor.expand_shape %arg0 [[0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
    %10 = hivm.hir.vreduce <sum> ins(%9 : tensor<16x16xf32>) outs(%expanded_1 : tensor<1x16xf32>) reduce_dims = [0] -> tensor<1x16xf32>
    %collapsed = tensor.collapse_shape %10 [[0, 1]] : tensor<1x16xf32> into tensor<16xf32>
    %11 = hivm.hir.vadd ins(%collapsed, %cst : tensor<16xf32>, f32) outs(%1 : tensor<16xf32>) -> tensor<16xf32>
    %expanded_2 = tensor.expand_shape %11 [[0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
    %12 = hivm.hir.vbrc ins(%expanded_2 : tensor<1x16xf32>) outs(%0 : tensor<16x16xf32>) broadcast_dims = [0] -> tensor<16x16xf32>
    %extracted_slice = tensor.extract_slice %12[0, 0] [%arg2, 16] [1, 1] : tensor<16x16xf32> to tensor<?x16xf32>
    %13 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %14 = hivm.hir.vadd ins(%9, %13 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%0 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %inserted_slice = tensor.insert_slice %extracted_slice into %14[0, 0] [%arg2, 16] [1, 1] : tensor<?x16xf32> into tensor<16x16xf32>
    %reinterpret_cast = memref.reinterpret_cast %arg1 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32>
    hivm.hir.store ins(%inserted_slice : tensor<16x16xf32>) outs(%reinterpret_cast : memref<16x16xf32>)
    return
  }
}

// -----

// CHECK-LABEL: func.func @triton_dot_2_mix_aiv_workspace
// CHECK: scf.if %{{.*}} -> (tensor<8x16xf32>) {
// CHECK: scf.yield %{{.*}} : tensor<8x16xf32>
// CHECK: } else {
// CHECK: %[[WS_STORE:.*]] = hivm.hir.store ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : tensor<8x16xf32>) {tiled_op} -> tensor<8x16xf32>
// CHECK: %[[WS_SLICE:.*]] = tensor.extract_slice %[[WS_STORE]]{{\[}}%{{.*}}, 0] [8, 16] [1, 1] {to_be_bubbled_slice = 0 : i64} : tensor<8x16xf32> to tensor<8x16xf32>
// CHECK: scf.yield %[[WS_SLICE]] : tensor<8x16xf32>
// CHECK: }
// CHECK: hivm.hir.store ins(%{{.*}} : tensor<8x16xf32>) outs(%{{.*}} : memref<8x16xf32, strided<[16, 1], offset: ?>>) {tiled_op}
// CHECK-NOT: limit_sub_block_id0
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @triton_dot_2_mix_aiv_workspace(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: i8, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, false, false, false, false]> : vector<11xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix", parallel_mode = "simd"} {
    %c0 = arith.constant 0 : index
    %c1024 = arith.constant 1024 : index
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %0 = arith.muli %arg8, %arg9 : i32
    %1 = arith.muli %0, %arg10 : i32
    annotation.mark %1 {logical_block_num} : i32
    %2 = arith.trunci %arg7 : i8 to i1
    %3 = tensor.empty() : tensor<16x16xf32>
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<16x16xf32>
    hivm.hir.load ins(%reinterpret_cast : memref<16x16xf32, strided<[16, 1]>>) outs(%alloc : memref<16x16xf32>) may_implicit_transpose_with_last_axis = false
    %4 = bufferization.to_tensor %alloc restrict writable : memref<16x16xf32>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1]>>
    %alloc_1 = memref.alloc() : memref<16x16xf32>
    hivm.hir.load ins(%reinterpret_cast_0 : memref<16x16xf32, strided<[16, 1]>>) outs(%alloc_1 : memref<16x16xf32>) may_implicit_transpose_with_last_axis = false
    %5 = bufferization.to_tensor %alloc_1 restrict writable : memref<16x16xf32>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg6 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1]>>
    %alloc_3 = memref.alloc() : memref<16x16xf32>
    hivm.hir.load ins(%reinterpret_cast_2 : memref<16x16xf32, strided<[16, 1]>>) outs(%alloc_3 : memref<16x16xf32>) may_implicit_transpose_with_last_axis = false
    %6 = bufferization.to_tensor %alloc_3 restrict writable : memref<16x16xf32>
    %7 = scf.if %2 -> (tensor<16x16xf32>) {
      %10 = memref_ext.alloc_workspace() from %arg2 offset = [%c0] : from memref<?xi8> to memref<16x16xf32>
      %11 = bufferization.to_tensor %10 restrict writable : memref<16x16xf32>
      scf.yield %11 : tensor<16x16xf32>
    } else {
      %10 = hivm.hir.vadd ins(%4, %5 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%3 : tensor<16x16xf32>) -> tensor<16x16xf32>
      %11 = memref_ext.alloc_workspace() from %arg2 offset = [%c1024] : from memref<?xi8> to memref<16x16xf32>
      %12 = bufferization.to_tensor %11 restrict writable : memref<16x16xf32>
      %13 = hivm.hir.store ins(%10 : tensor<16x16xf32>) outs(%12 : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %13 : tensor<16x16xf32>
    }
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = 0
    %8 = hivm.hir.load ins(%7 : tensor<16x16xf32>) outs(%3 : tensor<16x16xf32>) may_implicit_transpose_with_last_axis = false -> tensor<16x16xf32>
    annotation.mark %7 {"InsertLoadStoreForMixCV::markToAvoidDCE" = 1 : i32} : tensor<16x16xf32>
    %9 = hivm.hir.vadd ins(%8, %6 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%3 : tensor<16x16xf32>) -> tensor<16x16xf32>
    %reinterpret_cast_4 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1]>>
    hivm.hir.store ins(%9 : tensor<16x16xf32>) outs(%reinterpret_cast_4 : memref<16x16xf32, strided<[16, 1]>>)
    return
  }
}

// -----

// Empty iterator_types and indexing_map do not prove elementwise semantics.
// Keep the CustomOp at full extent; only the Store requires a sub-block guard.
// CHECK-LABEL: func.func @custom_no_iter_static
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: %[[FALLBACK_RESULT:.*]] = hivm.hir.custom
// CHECK-SAME: "user.op"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: -> tensor<16x16xf16>
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[FALLBACK_RESULT]] : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<16x16xf16{{.*}}>)
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: return
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_no_iter_static(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %0 = tensor.empty() : tensor<16x16xf16>
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%reinterpret_cast : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %1 = bufferization.to_tensor %alloc restrict writable : memref<16x16xf16>
    %2 = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "user_op"} "user.op" ins(%1 : tensor<16x16xf16>) outs(%0 : tensor<16x16xf16>) -> tensor<16x16xf16>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%2 : tensor<16x16xf16>) outs(%reinterpret_cast_0 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// Explicit parallel iterator types and identity indexing maps must
// rebuild CustomOp for the 8x16 sub-block extent rather than retain a full
// 16x16 CustomOp.
// CHECK: #[[$IDENTITY_MAP:[A-Za-z0-9_]+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-LABEL: func.func @custom_explicit_identity
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: %[[CUSTOM:.*]] = hivm.hir.custom
// CHECK-SAME: indexing_map = [#[[$IDENTITY_MAP]], #[[$IDENTITY_MAP]]]
// CHECK-SAME: iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>]
// CHECK-SAME: "user.explicit_identity"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: -> tensor<8x16xf16>
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[CUSTOM]] : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8x16xf16{{.*}}>)
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: return
#map_explicit_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_explicit_identity(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %0 = tensor.empty() : tensor<16x16xf16>
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%reinterpret_cast : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %1 = bufferization.to_tensor %alloc restrict writable : memref<16x16xf16>
    %2 = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_explicit_identity, #map_explicit_identity], symbol = "user_explicit_identity"} "user.explicit_identity" ins(%1 : tensor<16x16xf16>) outs(%0 : tensor<16x16xf16>) -> tensor<16x16xf16>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%2 : tensor<16x16xf16>) outs(%reinterpret_cast_0 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// The parallel dimension is tiled from 16 to 8, while the reduction
// dimension keeps its full extent of 16. The rank-1 result is tiled to 8.
// CHECK-DAG: #[[$REDUCTION_INPUT_MAP:[A-Za-z0-9_]+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[$REDUCTION_OUTPUT_MAP:[A-Za-z0-9_]+]] = affine_map<(d0, d1) -> (d0)>
// CHECK-LABEL: func.func @custom_reduction
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<{{[0-9?]+}}x{{(1|2|4|8)}}xf16>
// CHECK: %[[CUSTOM:.*]] = hivm.hir.custom
// CHECK-SAME: indexing_map = [#[[$REDUCTION_INPUT_MAP]], #[[$REDUCTION_OUTPUT_MAP]]]
// CHECK-SAME: iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<reduction>]
// CHECK-SAME: "user.red"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<8xf16>)
// CHECK-SAME: -> tensor<8xf16>
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<{{[0-9?]+}}x{{(1|2|4|8)}}xf16>
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[CUSTOM]] : tensor<8xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8xf16{{.*}}>)
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: return
#map_reduction_input = affine_map<(d0, d1) -> (d0, d1)>
#map_reduction_output = affine_map<(d0, d1) -> (d0)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_reduction(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %0 = tensor.empty() : tensor<16xf16>
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%reinterpret_cast : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %1 = bufferization.to_tensor %alloc restrict writable : memref<16x16xf16>
    %2 = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<reduction>], indexing_map = [#map_reduction_input, #map_reduction_output], symbol = "user_red"} "user.red" ins(%1 : tensor<16x16xf16>) outs(%0 : tensor<16xf16>) -> tensor<16xf16>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16], strides: [1] : memref<?xf16> to memref<16xf16, strided<[1]>>
    hivm.hir.store ins(%2 : tensor<16xf16>) outs(%reinterpret_cast_0 : memref<16xf16, strided<[1]>>)
    return
  }
}

// -----

// A same-rank result may retain a reduction dimension, as Softmax does. The
// first dimension is reduction and must remain 16, while the second parallel
// dimension is tiled from 16 to 8.
// CHECK-DAG: #[[$REDUCTION_FIRST_IDENTITY:[A-Za-z0-9_]+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-LABEL: func.func @custom_reduction_first_same_rank
// CHECK-NOT: hivm.tile_and_bind_subblock_reverted
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK: %[[CUSTOM:.*]] = hivm.hir.custom
// CHECK-SAME: indexing_map = [#[[$REDUCTION_FIRST_IDENTITY]], #[[$REDUCTION_FIRST_IDENTITY]]]
// CHECK-SAME: iterator_types = [#hivm.iterator_type<reduction>, #hivm.iterator_type<parallel>]
// CHECK-SAME: "user.reduction_first_same_rank"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<16x8xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<16x8xf16>)
// CHECK-SAME: -> tensor<16x8xf16>
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[CUSTOM]] : tensor<16x8xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<16x8xf16{{.*}}>)
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: limit_sub_block_id0
// CHECK: return
#map_reduction_first_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_reduction_first_same_rank(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init = tensor.empty() : tensor<16x16xf16>
    %input_view = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %input_buffer = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%input_view : memref<16x16xf16, strided<[16, 1]>>) outs(%input_buffer : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %input = bufferization.to_tensor %input_buffer restrict writable : memref<16x16xf16>
    %result = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<reduction>, #hivm.iterator_type<parallel>], indexing_map = [#map_reduction_first_identity, #map_reduction_first_identity], symbol = "user_reduction_first_same_rank"} "user.reduction_first_same_rank" ins(%input : tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %output_view = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%result : tensor<16x16xf16>) outs(%output_view : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// Two independent CustomOps sharing one input are both tiled to 8x16,
// and each tiled result is consumed by its own Store.
// CHECK-LABEL: func.func @custom_two_independent
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: %[[CUSTOM_ONE:.*]] = hivm.hir.custom
// CHECK-SAME: "user.one"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: -> tensor<8x16xf16>
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: %[[CUSTOM_TWO:.*]] = hivm.hir.custom
// CHECK-SAME: "user.two"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: -> tensor<8x16xf16>
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[CUSTOM_ONE]] : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8x16xf16{{.*}}>)
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[CUSTOM_TWO]] : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8x16xf16{{.*}}>)
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: return
#map_two_independent_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_two_independent(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init0 = tensor.empty() : tensor<16x16xf16>
    %init1 = tensor.empty() : tensor<16x16xf16>
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%reinterpret_cast : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %x = bufferization.to_tensor %alloc restrict writable : memref<16x16xf16>
    %r0 = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_two_independent_identity, #map_two_independent_identity], symbol = "user_one"} "user.one" ins(%x : tensor<16x16xf16>) outs(%init0 : tensor<16x16xf16>) -> tensor<16x16xf16>
    %r1 = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_two_independent_identity, #map_two_independent_identity], symbol = "user_two"} "user.two" ins(%x : tensor<16x16xf16>) outs(%init1 : tensor<16x16xf16>) -> tensor<16x16xf16>
    %rc1 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %rc2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%r0 : tensor<16x16xf16>) outs(%rc1 : memref<16x16xf16, strided<[16, 1]>>)
    hivm.hir.store ins(%r1 : tensor<16x16xf16>) outs(%rc2 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// A Store-driven slice bubbles through VAdd and then CustomOp. Both
// VAdd inputs and the entire CustomOp-to-Store chain use the 8x16 tile extent.
// CHECK-LABEL: func.func @custom_in_chain
// CHECK-NOT: hivm.hir.{{(custom|vadd).*}}tensor<16x16xf16>
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK-NOT: hivm.hir.{{(custom|vadd).*}}tensor<16x16xf16>
// CHECK: %[[CUSTOM:.*]] = hivm.hir.custom
// CHECK-SAME: "user.mid"
// CHECK-SAME: ins(%[[TILED_A:[A-Za-z0-9_]+]] : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: -> tensor<8x16xf16>
// CHECK-NOT: hivm.hir.{{(custom|vadd).*}}tensor<16x16xf16>
// CHECK: %[[VADD:.*]] = hivm.hir.vadd
// CHECK-SAME: ins(%[[CUSTOM]], %[[TILED_B:[A-Za-z0-9_]+]] : tensor<8x16xf16>, tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: -> tensor<8x16xf16>
// CHECK-NOT: hivm.hir.{{(custom|vadd).*}}tensor<16x16xf16>
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[VADD]] : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8x16xf16{{.*}}>)
// CHECK-NOT: hivm.hir.{{(custom|vadd).*}}tensor<16x16xf16>
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: hivm.hir.{{(custom|vadd).*}}tensor<16x16xf16>
// CHECK: return
#map_chain_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_in_chain(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %custom_init = tensor.empty() : tensor<16x16xf16>
    %sum_init = tensor.empty() : tensor<16x16xf16>
    %rc0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc0 = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%rc0 : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc0 : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %a = bufferization.to_tensor %alloc0 restrict writable : memref<16x16xf16>
    %rc1 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc1 = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%rc1 : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc1 : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %b = bufferization.to_tensor %alloc1 restrict writable : memref<16x16xf16>
    %c = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_chain_identity, #map_chain_identity], symbol = "user_mid"} "user.mid" ins(%a : tensor<16x16xf16>) outs(%custom_init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %sum = hivm.hir.vadd ins(%c, %b : tensor<16x16xf16>, tensor<16x16xf16>) outs(%sum_init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %rc2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%sum : tensor<16x16xf16>) outs(%rc2 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// A memref CustomOp input is not supported by the tensor slice bubble-up
// path. Keep the CustomOp at full extent; only the Store requires a guard.
// CHECK-LABEL: func.func @custom_memref_input
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: %[[FALLBACK_RESULT:.*]] = hivm.hir.custom
// CHECK-SAME: "user.mem"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : memref<16x16xf16{{[^)]*}})
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: -> tensor<16x16xf16>
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[FALLBACK_RESULT]] : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<16x16xf16{{.*}})
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: return
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_memref_input(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init = tensor.empty() : tensor<16x16xf16>
    %rc0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %c = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "user_mem"} "user.mem" ins(%rc0 : memref<16x16xf16, strided<[16, 1]>>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %rc1 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%c : tensor<16x16xf16>) outs(%rc1 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// Mixed tensor/memref CustomOp outputs are valid in mixed bufferization mode,
// but are not supported by the tensor-only slice rebuild path. Keep the op at
// full extent; only its Store consumer requires a sub-block guard.
// CHECK-LABEL: func.func @custom_mixed_tensor_memref_outputs
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: %[[FALLBACK_RESULT:.*]] = hivm.hir.custom
// CHECK-SAME: "user.mixed.output"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}}, %{{[A-Za-z0-9_]+}} : tensor<16x16xf16>, memref<16x16xf16{{.*}}>)
// CHECK-SAME: -> tensor<16x16xf16>
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[FALLBACK_RESULT]] : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<16x16xf16{{.*}}>)
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: return
#map_mixed_output_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_mixed_tensor_memref_outputs(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init = tensor.empty() : tensor<16x16xf16>
    %src = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%src : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %input = bufferization.to_tensor %alloc restrict writable : memref<16x16xf16>
    %aux = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %result = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_mixed_output_identity, #map_mixed_output_identity, #map_mixed_output_identity], symbol = "user_mixed_output"} "user.mixed.output" ins(%input : tensor<16x16xf16>) outs(%init, %aux : tensor<16x16xf16>, memref<16x16xf16, strided<[16, 1]>>) -> tensor<16x16xf16>
    %dst = memref.reinterpret_cast %arg4 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%result : tensor<16x16xf16>) outs(%dst : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// A plain Tensor-to-Store path and a CustomOp-to-Store path coexist in
// one function. Both paths must use the same sub-block loop and 8x16 tile
// extent, while the second Store must consume the tiled CustomOp result.
// CHECK-LABEL: func.func @mix_store_and_custom
// CHECK-NOT: hivm.hir.{{(custom|store).*}}tensor<16x16xf16>
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK-NOT: hivm.hir.{{(custom|store).*}}tensor<16x16xf16>
// CHECK: %[[CUSTOM:.*]] = hivm.hir.custom
// CHECK-SAME: "user.mixed_store"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: -> tensor<8x16xf16>
// CHECK-NOT: hivm.hir.{{(custom|store).*}}tensor<16x16xf16>
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8x16xf16{{.*}}>)
// CHECK-NOT: hivm.hir.{{(custom|store).*}}tensor<16x16xf16>
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[CUSTOM]] : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8x16xf16{{.*}}>)
// CHECK-NOT: hivm.hir.{{(custom|store).*}}tensor<16x16xf16>
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: hivm.hir.{{(custom|store).*}}tensor<16x16xf16>
// CHECK: return
#map_mixed_store_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @mix_store_and_custom(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init = tensor.empty() : tensor<16x16xf16>
    %rc0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc0 = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%rc0 : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc0 : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %a = bufferization.to_tensor %alloc0 restrict writable : memref<16x16xf16>
    %c = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_mixed_store_identity, #map_mixed_store_identity], symbol = "user_mixed_store"} "user.mixed_store" ins(%a : tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %rc1 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %rc2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%a : tensor<16x16xf16>) outs(%rc1 : memref<16x16xf16, strided<[16, 1]>>)
    hivm.hir.store ins(%c : tensor<16x16xf16>) outs(%rc2 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// A tileable Store and an independent side-effecting CustomOp share the same
// input. The extra input user prevents strict slice bubbling, so the attempted
// tiling must be rolled back. The CustomOp remains unguarded because it has no
// GM address operands; the Store is restricted to sub-block 0.
// CHECK: hivm.tile_and_bind_subblock_reverted
// CHECK-LABEL: func.func @mix_store_and_independent_side_effect
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: scf.for
// CHECK: %[[INPUT:.*]] = bufferization.to_tensor
// CHECK: %[[CUSTOM_RESULT:.*]] = hivm.hir.custom
// CHECK-SAME: "user.independent.side.effect"
// CHECK-SAME: ins(%[[INPUT]] : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: -> tensor<16x16xf16>
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[INPUT]] : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<16x16xf16{{.*}}>)
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: tensor<8x16xf16>
// CHECK: return
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @mix_store_and_independent_side_effect(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init = tensor.empty() : tensor<16x16xf16>
    %src = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%src : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %input = bufferization.to_tensor %alloc restrict writable : memref<16x16xf16>
    %unused = hivm.hir.custom {hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "user_independent_side_effect"} "user.independent.side.effect" ins(%input : tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %dst = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%input : tensor<16x16xf16>) outs(%dst : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// A registered builtin CustomOp is not covered by the current tiling
// contract. It stays at full extent; only its Store requires a guard.
// CHECK-LABEL: func.func @custom_builtin_name
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: %[[FALLBACK_RESULT:.*]] = hivm.hir.custom
// CHECK-SAME: "__builtin_index_select"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: -> tensor<16x16xf16>
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[FALLBACK_RESULT]] : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<16x16xf16{{.*}}>)
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: return
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_builtin_name(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init = tensor.empty() : tensor<16x16xf16>
    %rc0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc0 = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%rc0 : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc0 : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %a = bufferization.to_tensor %alloc0 restrict writable : memref<16x16xf16>
    %c = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMT>} "__builtin_index_select" ins(%a : tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %rc1 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%c : tensor<16x16xf16>) outs(%rc1 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// Every dimension has size 1, so DimensionAnalyzer finds no legal
// tiling dimension. The attempt rolls back; only the Store requires a guard.
// CHECK-LABEL: func.func @custom_too_small
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: %[[FALLBACK_RESULT:.*]] = hivm.hir.custom
// CHECK-SAME: "user.too_small"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<1x1xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<1x1xf16>)
// CHECK-SAME: -> tensor<1x1xf16>
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[FALLBACK_RESULT]] : tensor<1x1xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<1x1xf16{{.*}}>)
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK: return
#map_too_small_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_too_small(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init = tensor.empty() : tensor<1x1xf16>
    %rc0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [1, 1], strides: [16, 1] : memref<?xf16> to memref<1x1xf16, strided<[16, 1]>>
    %alloc0 = memref.alloc() : memref<1x1xf16>
    hivm.hir.load ins(%rc0 : memref<1x1xf16, strided<[16, 1]>>) outs(%alloc0 : memref<1x1xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %a = bufferization.to_tensor %alloc0 restrict writable : memref<1x1xf16>
    %c = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_too_small_identity, #map_too_small_identity], symbol = "user_too_small"} "user.too_small" ins(%a : tensor<1x1xf16>) outs(%init : tensor<1x1xf16>) -> tensor<1x1xf16>
    %rc1 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [1, 1], strides: [16, 1] : memref<?xf16> to memref<1x1xf16, strided<[16, 1]>>
    hivm.hir.store ins(%c : tensor<1x1xf16>) outs(%rc1 : memref<1x1xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// Extra-buffer metadata requests scratch allocation, whose per-sub-block
// ownership is not defined yet. Preserve the metadata at full extent.
// CHECK-LABEL: func.func @custom_extra_buffer_metadata
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: %[[FALLBACK_RESULT:.*]] = hivm.hir.custom
// CHECK-DAG: extra_buffers_types = [f16]
// CHECK-DAG: extra_buffers_sizes = [256]
// CHECK-SAME: "user.extra_buffer"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: -> tensor<16x16xf16>
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[FALLBACK_RESULT]] : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<16x16xf16{{.*}}>)
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK: return
#map_extra_buffer_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_extra_buffer_metadata(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init = tensor.empty() : tensor<16x16xf16>
    %rc0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc0 = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%rc0 : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc0 : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %a = bufferization.to_tensor %alloc0 restrict writable : memref<16x16xf16>
    %c = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_extra_buffer_identity, #map_extra_buffer_identity], extra_buffers_types = [f16], extra_buffers_sizes = [256 : i64], symbol = "user_extra_buffer"} "user.extra_buffer" ins(%a : tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %rc1 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%c : tensor<16x16xf16>) outs(%rc1 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// An already materialized temp-buffer operand has the same unsupported
// ownership boundary. Preserve the tmps operand at full extent.
// CHECK-LABEL: func.func @custom_temp_buffer_operand
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<256xf16>
// CHECK: %[[FALLBACK_RESULT:.*]] = hivm.hir.custom
// CHECK-SAME: "user.temp_buffer"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: tmps(%[[TMP]] : memref<256xf16>)
// CHECK-SAME: -> tensor<16x16xf16>
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[FALLBACK_RESULT]] : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<16x16xf16{{.*}}>)
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK: return
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_temp_buffer_operand(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init = tensor.empty() : tensor<16x16xf16>
    %rc0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc0 = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%rc0 : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc0 : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %a = bufferization.to_tensor %alloc0 restrict writable : memref<16x16xf16>
    %tmp = memref.alloc() : memref<256xf16>
    %c = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "user_temp_buffer"} "user.temp_buffer" ins(%a : tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) tmps(%tmp : memref<256xf16>) -> tensor<16x16xf16>
    %rc1 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%c : tensor<16x16xf16>) outs(%rc1 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// The first input broadcasts along d0. Its constant-zero dimension must
// remain independent and keep extent 1, while the identity input, output init,
// result, and Store are tiled from 16x16 to 8x16 in one sub-block loop.
// CHECK-DAG: #[[$BROADCAST_INPUT_MAP:[A-Za-z0-9_]+]] = affine_map<(d0, d1) -> (0, d1)>
// CHECK-DAG: #[[$BROADCAST_IDENTITY_MAP:[A-Za-z0-9_]+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-LABEL: func.func @custom_broadcast
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: %[[CUSTOM:.*]] = hivm.hir.custom
// CHECK-SAME: indexing_map = [#[[$BROADCAST_INPUT_MAP]], #[[$BROADCAST_IDENTITY_MAP]], #[[$BROADCAST_IDENTITY_MAP]]]
// CHECK-SAME: iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>]
// CHECK-SAME: "user.broadcast"
// CHECK-SAME: ins(%[[BROADCAST_INPUT:[A-Za-z0-9_]+]], %[[TILED_INPUT:[A-Za-z0-9_]+]] : tensor<1x16xf16>, tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: -> tensor<8x16xf16>
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[CUSTOM]] : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8x16xf16{{.*}}>)
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: return
#map_broadcast_input = affine_map<(d0, d1) -> (0, d1)>
#map_broadcast_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_broadcast(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init = tensor.empty() : tensor<16x16xf16>
    %rcB = memref.reinterpret_cast %arg2 to offset: [0], sizes: [1, 16], strides: [16, 1] : memref<?xf16> to memref<1x16xf16, strided<[16, 1]>>
    %allocB = memref.alloc() : memref<1x16xf16>
    hivm.hir.load ins(%rcB : memref<1x16xf16, strided<[16, 1]>>) outs(%allocB : memref<1x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %b = bufferization.to_tensor %allocB restrict writable : memref<1x16xf16>
    %rcA = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %allocA = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%rcA : memref<16x16xf16, strided<[16, 1]>>) outs(%allocA : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %a = bufferization.to_tensor %allocA restrict writable : memref<16x16xf16>
    %c = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_broadcast_input, #map_broadcast_identity, #map_broadcast_identity], symbol = "user_broadcast"} "user.broadcast" ins(%b, %a : tensor<1x16xf16>, tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %rcOut = memref.reinterpret_cast %arg4 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%c : tensor<16x16xf16>) outs(%rcOut : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// A pure leaf CustomOp whose result is consumed only by annotation.mark
// has no supported tiling root yet. Keep it at full extent and reconnect the
// annotation to its unchanged result.
// CHECK-LABEL: func.func @custom_leaf
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: %[[FALLBACK_RESULT:.*]] = hivm.hir.custom
// CHECK-SAME: "user.leaf"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: -> tensor<16x16xf16>
// CHECK: annotation.mark %[[FALLBACK_RESULT]] : tensor<16x16xf16>
// CHECK-NOT: hivm.hir.store
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK: return
#map_leaf_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_leaf(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init = tensor.empty() : tensor<16x16xf16>
    %rc0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc0 = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%rc0 : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc0 : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %a = bufferization.to_tensor %alloc0 restrict writable : memref<16x16xf16>
    %c = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_leaf_identity, #map_leaf_identity], symbol = "user_leaf"} "user.leaf" ins(%a : tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    // The result has no Store-like consumer that could provide a tiling root.
    annotation.mark %c : tensor<16x16xf16>
    return
  }
}

// -----

// A transposed input uses the same logical row window as its result.
// The input slices columns while the output slices rows; the other parallel
// dimension remains full.
// CHECK-DAG: #[[$TRANSPOSE_IDENTITY_MAP:[A-Za-z0-9_]+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[$TRANSPOSE_INPUT_MAP:[A-Za-z0-9_]+]] = affine_map<(d0, d1) -> (d1, d0)>
// CHECK-LABEL: func.func @custom_transpose_tiling
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK: memref.subview %{{[A-Za-z0-9_]+}}[0, %[[TRANSPOSE_OFFSET:[A-Za-z0-9_]+]]] [16, 8] [1, 1]
// CHECK: %[[TRANSPOSE_RESULT:.*]] = hivm.hir.custom
// CHECK-SAME: indexing_map = [#[[$TRANSPOSE_INPUT_MAP]], #[[$TRANSPOSE_IDENTITY_MAP]]]
// CHECK-SAME: iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>]
// CHECK-SAME: "user.transpose"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<16x8xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: -> tensor<8x16xf16>
// CHECK: memref.subview %{{[A-Za-z0-9_]+}}[%[[TRANSPOSE_OFFSET]], 0] [8, 16] [1, 1]
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[TRANSPOSE_RESULT]] : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8x16xf16{{.*}}>)
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK: return
#map_transpose_identity = affine_map<(d0, d1) -> (d0, d1)>
#map_transpose_input = affine_map<(d0, d1) -> (d1, d0)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_transpose_tiling(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init = tensor.empty() : tensor<16x16xf16>
    %rc0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc0 = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%rc0 : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc0 : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %a = bufferization.to_tensor %alloc0 restrict writable : memref<16x16xf16>
    %c = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_transpose_input, #map_transpose_identity], symbol = "user_transpose"} "user.transpose" ins(%a : tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %rc1 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%c : tensor<16x16xf16>) outs(%rc1 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// A multi-result CustomOp. All results share the same iteration space
// and have identical shape/indexing_map, so they are tiled together. Both
// outputs are sliced and both result types shrink to the tile shape.
//
// Regression guard: this used to create a DPS mismatch because execute() only
// updated the consumed result's type while slicing every output.
// CHECK: #[[$MULTI_RESULT_IDENTITY_MAP:[A-Za-z0-9_]+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-LABEL: func.func @custom_multi_result
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: %[[CUSTOM:.*]]:2 = hivm.hir.custom
// CHECK-SAME: indexing_map = [#[[$MULTI_RESULT_IDENTITY_MAP]], #[[$MULTI_RESULT_IDENTITY_MAP]], #[[$MULTI_RESULT_IDENTITY_MAP]], #[[$MULTI_RESULT_IDENTITY_MAP]]]
// CHECK-SAME: iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>]
// CHECK-SAME: "user.multi_result"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}}, %{{[A-Za-z0-9_]+}} : tensor<8x16xf16>, tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}}, %{{[A-Za-z0-9_]+}} : tensor<8x16xf16>, tensor<8x16xf16>)
// CHECK-SAME: -> (tensor<8x16xf16>, tensor<8x16xf16>)
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[CUSTOM]]#0 : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8x16xf16{{.*}}>)
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[CUSTOM]]#1 : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8x16xf16{{.*}}>)
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: return
#map_multi_result_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_multi_result(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32}, %arg5: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init0 = tensor.empty() : tensor<16x16xf16>
    %init1 = tensor.empty() : tensor<16x16xf16>
    %rc0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc0 = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%rc0 : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc0 : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %a = bufferization.to_tensor %alloc0 restrict writable : memref<16x16xf16>
    %rc_second = memref.reinterpret_cast %arg5 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc_second = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%rc_second : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc_second : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %b = bufferization.to_tensor %alloc_second restrict writable : memref<16x16xf16>
    %sum, %diff = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_multi_result_identity, #map_multi_result_identity, #map_multi_result_identity, #map_multi_result_identity], symbol = "user_multi_result"} "user.multi_result" ins(%a, %b : tensor<16x16xf16>, tensor<16x16xf16>) outs(%init0, %init1 : tensor<16x16xf16>, tensor<16x16xf16>) -> (tensor<16x16xf16>, tensor<16x16xf16>)
    %rc1 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %rc2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%sum : tensor<16x16xf16>) outs(%rc1 : memref<16x16xf16, strided<[16, 1]>>)
    hivm.hir.store ins(%diff : tensor<16x16xf16>) outs(%rc2 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// Scalar passthrough does not make empty indexing semantics safe. Without
// iterator_types and indexing_map, keep the CustomOp at full extent and guard
// only the Store.
// CHECK-LABEL: func.func @custom_scalar_implicit
// CHECK: %[[SCALE:.*]] = arith.constant 2.000000e+00 : f32
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: %[[FALLBACK_RESULT:.*]] = hivm.hir.custom
// CHECK-SAME: "user.scalar.implicit"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}}, %[[SCALE]] : tensor<16x16xf16>, f32)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: -> tensor<16x16xf16>
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[FALLBACK_RESULT]] : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<16x16xf16{{.*}}>)
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: return
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_scalar_implicit(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %scale = arith.constant 2.000000e+00 : f32
    %init = tensor.empty() : tensor<16x16xf16>
    %src = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%src : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %input = bufferization.to_tensor %alloc restrict writable : memref<16x16xf16>
    %result = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "user_scalar_implicit"} "user.scalar.implicit" ins(%input, %scale : tensor<16x16xf16>, f32) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %dst = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%result : tensor<16x16xf16>) outs(%dst : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// With explicit parallel identity semantics, an empty-result map means
// that the scalar is not mapped to any iteration dimension. The rebuilt tiled
// CustomOp must still receive the original scalar SSA value unchanged.
// CHECK-DAG: #[[$SCALAR_IDENTITY_MAP:[A-Za-z0-9_]+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[$SCALAR_PASSTHROUGH_MAP:[A-Za-z0-9_]+]] = affine_map<(d0, d1) -> ()>
// CHECK-LABEL: func.func @custom_scalar_explicit
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: %[[SCALE:.*]] = arith.constant 3.000000e+00 : f32
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: %[[CUSTOM:.*]] = hivm.hir.custom
// CHECK-SAME: indexing_map = [#[[$SCALAR_IDENTITY_MAP]], #[[$SCALAR_PASSTHROUGH_MAP]], #[[$SCALAR_IDENTITY_MAP]]]
// CHECK-SAME: iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>]
// CHECK-SAME: "user.scalar.explicit"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}}, %[[SCALE]] : tensor<8x16xf16>, f32)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<8x16xf16>)
// CHECK-SAME: -> tensor<8x16xf16>
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[CUSTOM]] : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8x16xf16{{.*}}>)
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: hivm.hir.custom{{.*}}tensor<16x16xf16>
// CHECK: return
#map_scalar_identity = affine_map<(d0, d1) -> (d0, d1)>
#map_scalar_passthrough = affine_map<(d0, d1) -> ()>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_scalar_explicit(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %scale = arith.constant 3.000000e+00 : f32
    %init = tensor.empty() : tensor<16x16xf16>
    %src = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%src : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %input = bufferization.to_tensor %alloc restrict writable : memref<16x16xf16>
    %result = hivm.hir.custom {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_scalar_identity, #map_scalar_passthrough, #map_scalar_identity], symbol = "user_scalar_explicit"} "user.scalar.explicit" ins(%input, %scale : tensor<16x16xf16>, f32) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %dst = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%result : tensor<16x16xf16>) outs(%dst : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// A CustomOp without no_side_effect is not safe to duplicate across
// sub-blocks. The transformation rolls back to full extent. With no GM address
// operands, the CustomOp remains unguarded and only the Store is restricted.
// CHECK-LABEL: func.func @custom_side_effect_fallback
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: scf.for
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: scf.for
// CHECK-NOT: no_side_effect
// CHECK: %[[FALLBACK_RESULT:.*]] = hivm.hir.custom
// CHECK-SAME: "user.side.effect"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: -> tensor<16x16xf16>
// CHECK-NOT: tensor<8x16xf16>
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: scf.for
// CHECK: %[[STORE_SUB_BLOCK:.*]] = hivm.hir.get_sub_block_idx -> i64
// CHECK: %[[STORE_SUB_BLOCK_INDEX:.*]] = arith.index_cast %[[STORE_SUB_BLOCK]] : i64 to index
// CHECK: %[[IS_STORE_SUB_BLOCK_ZERO:.*]] = arith.cmpi eq, %[[STORE_SUB_BLOCK_INDEX]], %{{.*}} : index
// CHECK: scf.if %[[IS_STORE_SUB_BLOCK_ZERO]] {
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[FALLBACK_RESULT]] : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<16x16xf16{{.*}}>)
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: scf.for
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: return
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_side_effect_fallback(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init = tensor.empty() : tensor<16x16xf16>
    %src = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%src : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %input = bufferization.to_tensor %alloc restrict writable : memref<16x16xf16>
    %result = hivm.hir.custom {hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "user_side_effect"} "user.side.effect" ins(%input : tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %dst = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%result : tensor<16x16xf16>) outs(%dst : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// Cover non-DPS results, unranked inputs, and non-strict fallback.
// CHECK-LABEL: func.func @custom_edge_case_fallback
// CHECK: "dist.non_dps_result"
// CHECK-NOT: mapping = [#hivm.sub_block<x>]
// CHECK: %[[EDGE_RESULT:.*]] = hivm.hir.custom
// CHECK-SAME: "user.unranked_input"
// CHECK-SAME: memref<*xf16>
// CHECK-SAME: tensor<64x64xf16>
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[EDGE_RESULT]] : tensor<64x64xf16>)
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: mapping = [#hivm.sub_block<x>]
#map_custom_edge_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_edge_case_fallback(%input: tensor<64xf16>, %unranked: memref<*xf16>, %dst: memref<64x64xf16>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %seed = tensor.empty() : tensor<64x64xf16>
    %token = hivm.hir.custom {hivm.is_distributed, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<reduction>], indexing_map = [#map_custom_edge_identity], symbol = "non_dps_result"} "dist.non_dps_result" ins(%seed : tensor<64x64xf16>) -> i32
    %vectorInit = tensor.empty() : tensor<64xf16>
    %vector = hivm.hir.vln ins(%input : tensor<64xf16>) outs(%vectorInit : tensor<64xf16>) -> tensor<64xf16>
    %column = tensor.expand_shape %vector [[0, 1]] output_shape [64, 1] : tensor<64xf16> into tensor<64x1xf16>
    %row = tensor.expand_shape %vector [[0, 1]] output_shape [1, 64] : tensor<64xf16> into tensor<1x64xf16>
    %sumInit = tensor.empty() : tensor<64x64xf16>
    %sum = hivm.hir.vadd ins(%column, %row : tensor<64x1xf16>, tensor<1x64xf16>) outs(%sumInit : tensor<64x64xf16>) broadcast = [0, 1] -> tensor<64x64xf16>
    %customInit = tensor.empty() : tensor<64x64xf16>
    %result = hivm.hir.custom {no_side_effect, hivm.pipe = #hivm.pipe<PIPE_V>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_custom_edge_identity, #map_custom_edge_identity, #map_custom_edge_identity], symbol = "unranked_input"} "user.unranked_input" ins(%sum, %unranked : tensor<64x64xf16>, memref<*xf16>) outs(%customInit : tensor<64x64xf16>) -> tensor<64x64xf16>
    hivm.hir.store ins(%result : tensor<64x64xf16>) outs(%dst : memref<64x64xf16>)
    return
  }
}

// -----


// =============================================================================
// CustomMacroOp (hivm.hir.custom_macro) sub-block tiling. Shares the
// HIVM_CustomOp base / HIVMStructuredOpInterface with CustomOp, so it reuses the
// same analysis and bubble-up implementation. The focused cases below cover
// basic reconstruction, macro-only sync restrictions, and multi-result operand
// segment rebuilding.
// =============================================================================

// Empty iterator_types and indexing_map are also rejected for CustomMacroOp.
// Keep the macro at full extent and guard only the Store.
// CHECK-LABEL: func.func @custom_macro_no_iter_static
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: %[[FALLBACK_RESULT:.*]] = hivm.hir.custom_macro
// CHECK-SAME: "user.macro"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: -> tensor<16x16xf16>
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[FALLBACK_RESULT]] : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<16x16xf16{{.*}}>)
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: return
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_macro_no_iter_static(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %0 = tensor.empty() : tensor<16x16xf16>
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%reinterpret_cast : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %1 = bufferization.to_tensor %alloc restrict writable : memref<16x16xf16>
    %2 = hivm.hir.custom_macro {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe_in = #hivm.pipe<PIPE_V>, hivm.pipe_out = #hivm.pipe<PIPE_V>, symbol = "user_macro"} "user.macro" ins(%1 : tensor<16x16xf16>) outs(%0 : tensor<16x16xf16>) -> tensor<16x16xf16>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%2 : tensor<16x16xf16>) outs(%reinterpret_cast_0 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// `sync_event_slots` have no per-sub-block event ownership contract yet,
// so the macro stays at full extent and only the Store is guarded.
// CHECK-LABEL: func.func @custom_macro_sync_slots
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK: %[[FALLBACK_RESULT:.*]] = hivm.hir.custom_macro
// CHECK-SAME: sync_event_slots
// CHECK-SAME: "user.macro.sync"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : tensor<16x16xf16>)
// CHECK-SAME: -> tensor<16x16xf16>
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[FALLBACK_RESULT]] : tensor<16x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<16x16xf16{{.*}}>)
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: memref.subview
// CHECK-NOT: {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK: return
#map_macro_sync_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_macro_sync_slots(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %0 = tensor.empty() : tensor<16x16xf16>
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%reinterpret_cast : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %1 = bufferization.to_tensor %alloc restrict writable : memref<16x16xf16>
    %2 = hivm.hir.custom_macro {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe_in = #hivm.pipe<PIPE_MTE2>, hivm.pipe_out = #hivm.pipe<PIPE_V>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_macro_sync_identity, #map_macro_sync_identity], sync_event_slots = [#hivm.sync_event_slot<#hivm.pipe<PIPE_MTE2>, #hivm.pipe<PIPE_MTE1>>], symbol = "user_macro_sync"} "user.macro.sync" ins(%1 : tensor<16x16xf16>) outs(%0 : tensor<16x16xf16>) -> tensor<16x16xf16>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%2 : tensor<16x16xf16>) outs(%reinterpret_cast_0 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// A multi-result macro; both results tile together and shrink to the tile shape.
// CHECK-LABEL: func.func @custom_macro_multi_result
// CHECK-NOT: hivm.hir.custom_macro{{.*}}tensor<16x16xf16>
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK-NOT: hivm.hir.custom_macro{{.*}}tensor<16x16xf16>
// CHECK: %[[MACRO:.*]]:2 = hivm.hir.custom_macro
// CHECK-SAME: "user.macro.multi_result"
// CHECK-SAME: ins(%{{[A-Za-z0-9_]+}}, %{{[A-Za-z0-9_]+}} : tensor<8x16xf16>, tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}}, %{{[A-Za-z0-9_]+}} : tensor<8x16xf16>, tensor<8x16xf16>)
// CHECK-SAME: -> (tensor<8x16xf16>, tensor<8x16xf16>)
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[MACRO]]#0 : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8x16xf16{{.*}}>)
// CHECK: hivm.hir.store
// CHECK-SAME: ins(%[[MACRO]]#1 : tensor<8x16xf16>)
// CHECK-SAME: outs(%{{[A-Za-z0-9_]+}} : memref<8x16xf16{{.*}}>)
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// CHECK-NOT: hivm.hir.custom_macro{{.*}}tensor<16x16xf16>
// CHECK: return
#map_macro_multi_result_identity = affine_map<(d0, d1) -> (d0, d1)>
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_macro_multi_result(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32}) attributes {WorkspaceArgIdx = 0 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.set_ffts_base_addr %arg0
    hivm.hir.set_mask_norm
    %init0 = tensor.empty() : tensor<16x16xf16>
    %init1 = tensor.empty() : tensor<16x16xf16>
    %rc0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc0 = memref.alloc() : memref<16x16xf16>
    hivm.hir.load ins(%rc0 : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc0 : memref<16x16xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
    %a = bufferization.to_tensor %alloc0 restrict writable : memref<16x16xf16>
    %sum, %diff = hivm.hir.custom_macro {no_side_effect, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.pipe_in = #hivm.pipe<PIPE_V>, hivm.pipe_out = #hivm.pipe<PIPE_V>, iterator_types = [#hivm.iterator_type<parallel>, #hivm.iterator_type<parallel>], indexing_map = [#map_macro_multi_result_identity, #map_macro_multi_result_identity, #map_macro_multi_result_identity, #map_macro_multi_result_identity], symbol = "user_macro_multi_result"} "user.macro.multi_result" ins(%a, %a : tensor<16x16xf16>, tensor<16x16xf16>) outs(%init0, %init1 : tensor<16x16xf16>, tensor<16x16xf16>) -> (tensor<16x16xf16>, tensor<16x16xf16>)
    %rc1 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %rc2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    hivm.hir.store ins(%sum : tensor<16x16xf16>) outs(%rc1 : memref<16x16xf16, strided<[16, 1]>>)
    hivm.hir.store ins(%diff : tensor<16x16xf16>) outs(%rc2 : memref<16x16xf16, strided<[16, 1]>>)
    return
  }
}

// -----

// CHECK-LABEL:   func.func @prepare_wy_repr_fwd_kernel_chunk64_mix_aiv(

#map = affine_map<()[s0, s1] -> (s0 + s1 * 1024)>
#map1 = affine_map<()[s0, s1] -> (s0 - s1)>
#map2 = affine_map<()[s0, s1] -> (s0 + s1 * 1024 + 32)>
#map3 = affine_map<()[s0] -> (s0 + 1)>
// expected-remark@+1 {{Selected tiling dim might have broadcast two different axis. Automatically disables strict mode.}}
func.func @prepare_wy_repr_fwd_kernel_chunk64_mix_aiv(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix", parallel_mode = "simd"} {
  %c1_i32 = arith.constant 1 : i32
  %cst = arith.constant 1.000000e+00 : f32
  %c-32_i32 = arith.constant -32 : i32
  %c0_i32 = arith.constant 0 : i32
  %c32 = arith.constant 32 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16_i32 = arith.constant 16 : i32
  %c64_i32 = arith.constant 64 : i32
  %c32_i32 = arith.constant 32 : i32
  %cst_0 = arith.constant 0.000000e+00 : f32
  hivm.hir.set_ctrl false at ctrl[60]
  hivm.hir.set_ctrl true at ctrl[48]
  %0 = arith.muli %arg5, %arg6 : i32
  %1 = arith.muli %0, %arg7 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.remsi %3, %arg5 : i32
  %5 = arith.divsi %3, %arg5 : i32
  %6 = arith.remsi %5, %arg6 : i32
  %7 = tensor.empty() : tensor<32x32xf32>
  %8 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%7 : tensor<32x32xf32>) -> tensor<32x32xf32>
  %9 = arith.divsi %6, %c16_i32 : i32
  %10 = arith.remsi %6, %c16_i32 : i32
  %11 = arith.muli %9, %arg4 : i32
  %12 = arith.muli %11, %c16_i32 : i32
  %13 = arith.addi %12, %10 : i32
  %14 = arith.muli %13, %c64_i32 : i32
  %15 = arith.index_cast %14 : i32 to index
  %16 = arith.muli %4, %c64_i32 : i32
  %17 = arith.maxsi %16, %c0_i32 : i32
  %18 = arith.index_cast %17 : i32 to index
  %19 = affine.apply #map()[%15, %18]
  %20 = arith.index_cast %arg4 : i32 to index
  %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%19], sizes: [32, 32], strides: [1024, 1] : memref<?xf32> to memref<32x32xf32, strided<[1024, 1], offset: ?>>
  %21 = arith.addi %16, %c32_i32 : i32
  %22 = arith.maxsi %21, %c0_i32 : i32
  %23 = arith.index_cast %22 : i32 to index
  %24 = affine.apply #map2()[%15, %23]
  %reinterpret_cast_1 = memref.reinterpret_cast %arg2 to offset: [%24], sizes: [32, 32], strides: [1024, 1] : memref<?xf32> to memref<32x32xf32, strided<[1024, 1], offset: ?>>
  %reinterpret_cast_2 = memref.reinterpret_cast %arg3 to offset: [%19], sizes: [32, 32], strides: [1024, 1] : memref<?xf32> to memref<32x32xf32, strided<[1024, 1], offset: ?>>
  %reinterpret_cast_3 = memref.reinterpret_cast %arg3 to offset: [%24], sizes: [32, 32], strides: [1024, 1] : memref<?xf32> to memref<32x32xf32, strided<[1024, 1], offset: ?>>
  %25 = affine.apply #map2()[%15, %18]
  %reinterpret_cast_4 = memref.reinterpret_cast %arg3 to offset: [%25], sizes: [32, 32], strides: [1024, 1] : memref<?xf32> to memref<32x32xf32, strided<[1024, 1], offset: ?>>
  %alloc = memref.alloc() : memref<32x32xf32>
  %26 = affine.apply #map1()[%20, %18]
  %27 = arith.maxsi %26, %c0 : index
  %28 = arith.minsi %27, %c32 : index
  %29 = arith.subi %c0_i32, %16 : i32
  %30 = arith.maxsi %29, %c0_i32 : i32
  %31 = arith.index_cast %30 : i32 to index
  %32 = arith.minsi %31, %28 : index
  %33 = affine.apply #map1()[%28, %32]
  %34 = arith.cmpi slt, %33, %c32 : index
  %subview = memref.subview %reinterpret_cast[0, 0] [%33, 32] [1, 1] : memref<32x32xf32, strided<[1024, 1], offset: ?>> to memref<?x32xf32, strided<[1024, 1], offset: ?>>
  %subview_5 = memref.subview %alloc[%32, 0] [%33, 32] [1, 1] : memref<32x32xf32> to memref<?x32xf32, strided<[32, 1], offset: ?>>
  hivm.hir.load ins(%subview : memref<?x32xf32, strided<[1024, 1], offset: ?>>) outs(%subview_5 : memref<?x32xf32, strided<[32, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst_0 : f32 left_padding_num = %c0 : index init_out_buffer = true init_condition = %34 : i1 eviction_policy = <EvictFirst>
  %35 = bufferization.to_tensor %alloc restrict writable : memref<32x32xf32>
  %alloc_6 = memref.alloc() : memref<32x32xf32>
  %36 = affine.apply #map1()[%20, %23]
  %37 = arith.maxsi %36, %c0 : index
  %38 = arith.minsi %37, %c32 : index
  %39 = arith.subi %c-32_i32, %16 : i32
  %40 = arith.maxsi %39, %c0_i32 : i32
  %41 = arith.index_cast %40 : i32 to index
  %42 = arith.minsi %41, %38 : index
  %43 = affine.apply #map1()[%38, %42]
  %44 = arith.cmpi slt, %43, %c32 : index
  %subview_7 = memref.subview %reinterpret_cast_1[0, 0] [%43, 32] [1, 1] : memref<32x32xf32, strided<[1024, 1], offset: ?>> to memref<?x32xf32, strided<[1024, 1], offset: ?>>
  %subview_8 = memref.subview %alloc_6[%42, 0] [%43, 32] [1, 1] : memref<32x32xf32> to memref<?x32xf32, strided<[32, 1], offset: ?>>
  hivm.hir.load ins(%subview_7 : memref<?x32xf32, strided<[1024, 1], offset: ?>>) outs(%subview_8 : memref<?x32xf32, strided<[32, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst_0 : f32 left_padding_num = %c0 : index init_out_buffer = true init_condition = %44 : i1 eviction_policy = <EvictFirst>
  %45 = bufferization.to_tensor %alloc_6 restrict writable : memref<32x32xf32>
  %46 = tensor.empty() : tensor<32xi32>
  %47 = hivm.hir.varange offset[%c0] strides[%c1] outs(%46 : tensor<32xi32>) -> tensor<32xi32>
  %48 = tensor.empty() : tensor<32x32xi32>
  %expanded = tensor.expand_shape %47 [[0, 1]] output_shape [32, 1] : tensor<32xi32> into tensor<32x1xi32>
  %49 = hivm.hir.vbrc ins(%expanded : tensor<32x1xi32>) outs(%48 : tensor<32x32xi32>) broadcast_dims = [1] -> tensor<32x32xi32>
  // expected-warning@+1 {{Extract slice is not fully bubbled up}}
  %expanded_9 = tensor.expand_shape %47 [[0, 1]] output_shape [1, 32] : tensor<32xi32> into tensor<1x32xi32>
  %50 = hivm.hir.vbrc ins(%expanded_9 : tensor<1x32xi32>) outs(%48 : tensor<32x32xi32>) broadcast_dims = [0] -> tensor<32x32xi32>
  %51 = tensor.empty() : tensor<32x32xi1>
  %52 = hivm.hir.vcmp ins(%49, %50 : tensor<32x32xi32>, tensor<32x32xi32>) outs(%51 : tensor<32x32xi1>) compare_mode = <gt> -> tensor<32x32xi1>
  %53 = hivm.hir.vsel ins(%52, %35, %cst_0 : tensor<32x32xi1>, tensor<32x32xf32>, f32) outs(%7 : tensor<32x32xf32>) -> tensor<32x32xf32>
  %54 = hivm.hir.vsel ins(%52, %45, %cst_0 : tensor<32x32xi1>, tensor<32x32xf32>, f32) outs(%7 : tensor<32x32xf32>) -> tensor<32x32xf32>
  %55:2 = scf.for %arg8 = %c1_i32 to %c32_i32 step %c1_i32 iter_args(%arg9 = %53, %arg10 = %54) -> (tensor<32x32xf32>, tensor<32x32xf32>)  : i32 {
    %65 = arith.trunci %arg8 : i32 to i16
    %66 = tensor.empty() : tensor<1x32xf32>
    %67 = scf.for %arg11 = %c0 to %c32 step %c1 iter_args(%arg12 = %66) -> (tensor<1x32xf32>) {
      %91 = arith.index_cast %65 : i16 to index
      %extracted = tensor.extract %arg9[%91, %arg11] {"DuplicateTensorExtractForCube::visitedLabel" = 1 : i32} : tensor<32x32xf32>
      %inserted = tensor.insert %extracted into %arg12[%c0, %arg11] : tensor<1x32xf32>
      scf.yield %inserted : tensor<1x32xf32>
    }
    %68 = tensor.empty() : tensor<32xf32>
    %69 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%68 : tensor<32xf32>) -> tensor<32xf32>
    %collapsed = tensor.collapse_shape %67 [[0, 1]] : tensor<1x32xf32> into tensor<32xf32>
    %70 = scf.for %arg11 = %c0 to %c32 step %c1 iter_args(%arg12 = %66) -> (tensor<1x32xf32>) {
      %91 = arith.index_cast %65 : i16 to index
      %extracted = tensor.extract %arg10[%91, %arg11] {"DuplicateTensorExtractForCube::visitedLabel" = 1 : i32} : tensor<32x32xf32>
      %inserted = tensor.insert %extracted into %arg12[%c0, %arg11] : tensor<1x32xf32>
      scf.yield %inserted : tensor<1x32xf32>
    }
    %collapsed_28 = tensor.collapse_shape %70 [[0, 1]] : tensor<1x32xf32> into tensor<32xf32>
    %expanded_29 = tensor.expand_shape %collapsed [[0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
    %71 = hivm.hir.vmul ins(%expanded_29, %arg9 : tensor<32x1xf32>, tensor<32x32xf32>) outs(%7 : tensor<32x32xf32>) broadcast = [1] -> tensor<32x32xf32>
    %expanded_30 = tensor.expand_shape %69 [[0, 1]] output_shape [1, 32] : tensor<32xf32> into tensor<1x32xf32>
    %72 = hivm.hir.vreduce <sum> ins(%71 : tensor<32x32xf32>) outs(%expanded_30 : tensor<1x32xf32>) unsigned_src = false reduce_dims = [0] -> tensor<1x32xf32>
    %collapsed_31 = tensor.collapse_shape %72 [[0, 1]] : tensor<1x32xf32> into tensor<32xf32>
    %73 = tensor.empty() : tensor<32xi1>
    %74 = hivm.hir.vcmp ins(%47, %arg8 : tensor<32xi32>, i32) outs(%73 : tensor<32xi1>) compare_mode = <lt> -> tensor<32xi1>
    %75 = hivm.hir.vsel ins(%74, %cst, %cst_0 : tensor<32xi1>, f32, f32) outs(%68 : tensor<32xf32>) -> tensor<32xf32>
    %76 = hivm.hir.vmul ins(%collapsed_31, %75 : tensor<32xf32>, tensor<32xf32>) outs(%68 : tensor<32xf32>) -> tensor<32xf32>
    %77 = hivm.hir.vadd ins(%collapsed, %76 : tensor<32xf32>, tensor<32xf32>) outs(%68 : tensor<32xf32>) -> tensor<32xf32>
    %expanded_32 = tensor.expand_shape %collapsed_28 [[0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
    %78 = hivm.hir.vmul ins(%expanded_32, %arg10 : tensor<32x1xf32>, tensor<32x32xf32>) outs(%7 : tensor<32x32xf32>) broadcast = [1] -> tensor<32x32xf32>
    %79 = hivm.hir.vreduce <sum> ins(%78 : tensor<32x32xf32>) outs(%expanded_30 : tensor<1x32xf32>) unsigned_src = false reduce_dims = [0] -> tensor<1x32xf32>
    %collapsed_33 = tensor.collapse_shape %79 [[0, 1]] : tensor<1x32xf32> into tensor<32xf32>
    %80 = hivm.hir.vmul ins(%collapsed_33, %75 : tensor<32xf32>, tensor<32xf32>) outs(%68 : tensor<32xf32>) -> tensor<32xf32>
    %81 = hivm.hir.vadd ins(%collapsed_28, %80 : tensor<32xf32>, tensor<32xf32>) outs(%68 : tensor<32xf32>) -> tensor<32xf32>
    %expanded_34 = tensor.expand_shape %77 [[0, 1]] output_shape [1, 32] : tensor<32xf32> into tensor<1x32xf32>
    %82 = hivm.hir.vbrc ins(%expanded_34 : tensor<1x32xf32>) outs(%7 : tensor<32x32xf32>) broadcast_dims = [0] -> tensor<32x32xf32>
    scf.yield %82, %78 : tensor<32x32xf32>, tensor<32x32xf32>
  }
  %subview_23 = memref.subview %reinterpret_cast_2[0, 0] [32, 32] [1, 1] : memref<32x32xf32, strided<[1024, 1], offset: ?>> to memref<32x32xf32, strided<[1024, 1], offset: ?>>
  // CHECK:           } {limit_sub_block_id0}
  hivm.hir.store ins(%55#0 : tensor<32x32xf32>) outs(%subview_23 : memref<32x32xf32, strided<[1024, 1], offset: ?>>)
  %subview_27 = memref.subview %reinterpret_cast_4[0, 0] [32, 32] [1, 1] : memref<32x32xf32, strided<[1024, 1], offset: ?>> to memref<32x32xf32, strided<[1024, 1], offset: ?>>
  hivm.hir.store ins(%55#0 : tensor<32x32xf32>) outs(%subview_27 : memref<32x32xf32, strided<[1024, 1], offset: ?>>)
  return
}

// -----

// CHECK-LABEL: func.func @ub_alloc_vreduce_dim0_aic(
// CHECK: memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
// CHECK: annotation.mark %{{.*}} {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
// CHECK-LABEL: func.func @ub_alloc_vreduce_dim0_aiv(
// CHECK-NOT: hivm.hir.vreduce {tiled_op}
// CHECK: hivm.hir.vreduce <sum> ins(%{{.*}} : tensor<16x16xf32>) outs(%{{.*}} : tensor<1x16xf32>) reduce_dims = [0]
// CHECK: scf.if
// CHECK: hivm.hir.store
// CHECK: } {limit_sub_block_id0}
// CHECK-NOT: map_for_to_forall
module attributes {hacc.target = #hacc.target<"Ascend910_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @ub_alloc_vreduce_dim0_aic() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, mix_mode = "mix"} {
    %0 = tensor.empty() : tensor<16x16xf32>
    %alloc = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16x16xf32, #hivm.address_space<ub>>
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%0 : tensor<16x16xf32>) outs(%alloc : memref<16x16xf32, #hivm.address_space<ub>>)
    hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 0
    return
  }
  func.func @ub_alloc_vreduce_dim0_aiv(%arg0: memref<?xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %cst = arith.constant 0.000000e+00 : f32
    %alloc = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16x16xf32, #hivm.address_space<ub>>
    %memspacecast = memref.memory_space_cast %alloc : memref<16x16xf32, #hivm.address_space<ub>> to memref<16x16xf32>
    %0 = bufferization.to_tensor %memspacecast restrict writable : memref<16x16xf32>
    %1 = tensor.empty() : tensor<16xf32>
    %2 = hivm.hir.vbrc ins(%cst : f32) outs(%1 : tensor<16xf32>) -> tensor<16xf32>
    %expanded = tensor.expand_shape %2 [[0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 0
    %3 = hivm.hir.vreduce <sum> ins(%0 : tensor<16x16xf32>) outs(%expanded : tensor<1x16xf32>) unsigned_src = false reduce_dims = [0] -> tensor<1x16xf32>
    %collapsed = tensor.collapse_shape %3 [[0, 1]] : tensor<1x16xf32> into tensor<16xf32>
    %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [16], strides: [1] : memref<?xf32> to memref<16xf32, strided<[1]>>
    hivm.hir.store ins(%collapsed : tensor<16xf32>) outs(%reinterpret_cast : memref<16xf32, strided<[1]>>)
    return
  }
}

// -----

module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 32 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 32 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 64 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950PR_9589">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  // CHECK-LABEL: func.func @calc_cube_vector_mix_aiv(
  // CHECK:       scf.for
  // CHECK:       annotation.mark %{{.*}} {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, hivm.tiling_dim = 0 : index, tiledAlloc} : memref<67x8xf32, #hivm.address_space<ub>>
  // CHECK:       hivm.hir.store ins(%{{.*}} : tensor<67x8xf32>) outs(%{{.*}} : memref<67x8xf32, strided<[8, 1], offset: ?>>) {tiled_op}
  // CHECK-NOT:   limit_sub_block_id0
  // CHECK:       scf.if
  // CHECK:         hivm.hir.store ins(%{{.*}} : tensor<1x1x1x1x1x1x1xi64>) outs(%{{.*}} : memref<1x1x1x1x1x1x1xi64, strided<[1, 1, 1, 1, 1, 1, 1]>>)
  // CHECK:       } {limit_sub_block_id0}
  // CHECK:       } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
  func.func @calc_cube_vector_mix_aiv(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg5: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: memref<?xi64> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: memref<?xi64> {tt.divisibility = 16 : i32, tt.tensor_kind = 2 : i32}, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[true, true, true, true, true, true, true, true, false, false, false]> : vector<11xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    hivm.hir.set_ctrl false at ctrl[60]
    hivm.hir.set_ctrl true at ctrl[48]
    %0 = arith.muli %arg8, %arg9 : i32
    %1 = arith.muli %0, %arg10 : i32
    annotation.mark %1 {logical_block_num} : i32
    %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [0], sizes: [134, 8], strides: [8, 1] : memref<?xf32> to memref<134x8xf32, strided<[8, 1]>>
    %alloc = memref.alloc() : memref<134x8xf32>
    hivm.hir.load ins(%reinterpret_cast : memref<134x8xf32, strided<[8, 1]>>) outs(%alloc : memref<134x8xf32>) eviction_policy = <EvictFirst> core_type = <VECTOR>
    %2 = bufferization.to_tensor %alloc restrict writable : memref<134x8xf32>
    %alloc_0 = memref.alloc() : memref<134x8xf32, #hivm.address_space<ub>>
    annotation.mark %alloc_0 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<134x8xf32, #hivm.address_space<ub>>
    %memspacecast = memref.memory_space_cast %alloc_0 : memref<134x8xf32, #hivm.address_space<ub>> to memref<134x8xf32>
    %3 = bufferization.to_tensor %memspacecast restrict writable : memref<134x8xf32>
    %4 = tensor.empty() : tensor<134x8xf32>
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 0
    %5 = hivm.hir.vadd ins(%3, %2 : tensor<134x8xf32>, tensor<134x8xf32>) outs(%4 : tensor<134x8xf32>) -> tensor<134x8xf32>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [134, 8], strides: [8, 1] : memref<?xf32> to memref<134x8xf32, strided<[8, 1]>>
    hivm.hir.store ins(%5 : tensor<134x8xf32>) outs(%reinterpret_cast_1 : memref<134x8xf32, strided<[8, 1]>>)
    %reinterpret_cast_2 = memref.reinterpret_cast %arg6 to offset: [0], sizes: [1, 1, 1, 1, 1, 1, 1], strides: [1, 1, 1, 1, 1, 1, 1] : memref<?xi64> to memref<1x1x1x1x1x1x1xi64, strided<[1, 1, 1, 1, 1, 1, 1]>>
    %reinterpret_cast_3 = memref.reinterpret_cast %arg7 to offset: [0], sizes: [1, 1, 1, 1, 1, 1, 1], strides: [1, 1, 1, 1, 1, 1, 1] : memref<?xi64> to memref<1x1x1x1x1x1x1xi64, strided<[1, 1, 1, 1, 1, 1, 1]>>
    %alloc_4 = memref.alloc() : memref<1x1x1x1x1x1x1xi64>
    hivm.hir.load ins(%reinterpret_cast_2 : memref<1x1x1x1x1x1x1xi64, strided<[1, 1, 1, 1, 1, 1, 1]>>) outs(%alloc_4 : memref<1x1x1x1x1x1x1xi64>) eviction_policy = <EvictFirst> core_type = <VECTOR>
    %6 = bufferization.to_tensor %alloc_4 restrict writable : memref<1x1x1x1x1x1x1xi64>
    %alloc_5 = memref.alloc() : memref<1x1x1x1x1x1x1xi64>
    %7 = hivm.hir.create_sync_block_lock : memref<1xi64>
    hivm.hir.sync_block_lock lock_var(%7 : memref<1xi64>)
    hivm.hir.load ins(%reinterpret_cast_3 : memref<1x1x1x1x1x1x1xi64, strided<[1, 1, 1, 1, 1, 1, 1]>>) outs(%alloc_5 : memref<1x1x1x1x1x1x1xi64>) eviction_policy = <EvictFirst> core_type = <VECTOR>
    %8 = bufferization.to_tensor %alloc_5 restrict writable : memref<1x1x1x1x1x1x1xi64>
    %9 = hivm.hir.vadd ins(%8, %6 : tensor<1x1x1x1x1x1x1xi64>, tensor<1x1x1x1x1x1x1xi64>) outs(%8 : tensor<1x1x1x1x1x1x1xi64>) -> tensor<1x1x1x1x1x1x1xi64>
    hivm.hir.store ins(%9 : tensor<1x1x1x1x1x1x1xi64>) outs(%reinterpret_cast_3 : memref<1x1x1x1x1x1x1xi64, strided<[1, 1, 1, 1, 1, 1, 1]>>)
    hivm.hir.sync_block_unlock lock_var(%7 : memref<1xi64>)
    hivm.hir.set_ctrl true at ctrl[60]
    return
  }
}

// -----

// CHECK-LABEL:   func.func @fixpipe_subview_layout_recompute_mix_aic(
// CHECK:           %[[ALLOC:.*]] = memref.alloc() : memref<2x32x128xf32, #hivm.address_space<ub>>
// CHECK:           memref.subview %[[ALLOC]]
// CHECK-SAME:        memref<2x32x128xf32, #hivm.address_space<ub>> to memref<32x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<ub>>
// CHECK:           hivm.hir.fixpipe
// CHECK-SAME:        outs({{.*}} : memref<32x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<ub>>) dual_dst_mode = <ROW_SPLIT>
module attributes {hacc.target = #hacc.target<"Ascend910_9589">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @fixpipe_subview_layout_recompute_mix_aic(%arg0: i32, %arg1: i32, %arg2: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %true = arith.constant true
    %0 = arith.muli %arg0, %arg1 : i32
    %1 = arith.muli %0, %arg2 : i32
    annotation.mark %1 {logical_block_num} : i32
    scf.for %i = %c0 to %c2 step %c1 {
      %alloc = memref.alloc() : memref<2x64x128xf32, #hivm.address_space<ub>>
      annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<2x64x128xf32, #hivm.address_space<ub>>
      %subview = memref.subview %alloc[%i, 0, 0] [1, 64, 128] [1, 1, 1] : memref<2x64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<ub>>
      %empty = tensor.empty() : tensor<8x4x16x16xf32>
      %mmad = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%empty, %empty, %true, %c64, %c128, %c128 : tensor<8x4x16x16xf32>, tensor<8x4x16x16xf32>, i1, index, index, index) outs(%empty : tensor<8x4x16x16xf32>) -> tensor<8x4x16x16xf32>
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%mmad : tensor<8x4x16x16xf32>) outs(%subview : memref<64x128xf32, strided<[128, 1], offset: ?>, #hivm.address_space<ub>>)
    }
    return
  }

  func.func @fixpipe_subview_layout_recompute_mix_aiv(%arg0: memref<64x128xf32>, %arg1: i32, %arg2: i32, %arg3: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %0 = arith.muli %arg1, %arg2 : i32
    %1 = arith.muli %0, %arg3 : i32
    annotation.mark %1 {logical_block_num} : i32
    %alloc = memref.alloc() : memref<2x64x128xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<2x64x128xf32, #hivm.address_space<ub>>
    %memspacecast = memref.memory_space_cast %alloc : memref<2x64x128xf32, #hivm.address_space<ub>> to memref<2x64x128xf32>
    %tensor = bufferization.to_tensor %memspacecast restrict writable : memref<2x64x128xf32>
    scf.for %i = %c0 to %c2 step %c1 {
      %slice = tensor.extract_slice %tensor[%i, 0, 0] [1, 64, 128] [1, 1, 1] : tensor<2x64x128xf32> to tensor<64x128xf32>
      hivm.hir.store ins(%slice : tensor<64x128xf32>) outs(%arg0 : memref<64x128xf32>)
    }
    return
  }
}

// -----

// Column split (tiling last dim of NZ2ND): after bubble-up the compact alloc is
// 2x64x32 and the rank-reduced subview must use strided<[32,1]>, not the
// pre-tile [64,1]. AIV mirrors the store-after-reduce pattern so analyzer picks
// tiling_dim = 2.
// CHECK-LABEL:   func.func @fixpipe_subview_column_split_layout_mix_aic(
// CHECK:           %[[ALLOC:.*]] = memref.alloc() : memref<2x64x32xf32, #hivm.address_space<ub>>
// CHECK:           memref.subview %[[ALLOC]]
// CHECK-SAME:        memref<2x64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32, strided<[32, 1], offset: ?>, #hivm.address_space<ub>>
// CHECK:           hivm.hir.fixpipe
// CHECK-SAME:        outs({{.*}} : memref<64x32xf32, strided<[32, 1], offset: ?>, #hivm.address_space<ub>>) dual_dst_mode = <COLUMN_SPLIT>
module attributes {hacc.target = #hacc.target<"Ascend910_9589">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @fixpipe_subview_column_split_layout_mix_aic(%arg0: i32, %arg1: i32, %arg2: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c64 = arith.constant 64 : index
    %true = arith.constant true
    %0 = arith.muli %arg0, %arg1 : i32
    %1 = arith.muli %0, %arg2 : i32
    annotation.mark %1 {logical_block_num} : i32
    scf.for %i = %c0 to %c2 step %c1 {
      %alloc = memref.alloc() : memref<2x64x64xf32, #hivm.address_space<ub>>
      annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<2x64x64xf32, #hivm.address_space<ub>>
      %subview = memref.subview %alloc[%i, 0, 0] [1, 64, 64] [1, 1, 1] : memref<2x64x64xf32, #hivm.address_space<ub>> to memref<64x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>
      %empty = tensor.empty() : tensor<4x4x16x16xf32>
      %mmad = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%empty, %empty, %true, %c64, %c64, %c64 : tensor<4x4x16x16xf32>, tensor<4x4x16x16xf32>, i1, index, index, index) outs(%empty : tensor<4x4x16x16xf32>) -> tensor<4x4x16x16xf32>
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%mmad : tensor<4x4x16x16xf32>) outs(%subview : memref<64x64xf32, strided<[64, 1], offset: ?>, #hivm.address_space<ub>>)
    }
    return
  }

  func.func @fixpipe_subview_column_split_layout_mix_aiv(%arg0: memref<64xf32>, %arg1: i32, %arg2: i32, %arg3: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = arith.muli %arg1, %arg2 : i32
    %1 = arith.muli %0, %arg3 : i32
    annotation.mark %1 {logical_block_num} : i32
    %alloc = memref.alloc() : memref<2x64x64xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<2x64x64xf32, #hivm.address_space<ub>>
    %memspacecast = memref.memory_space_cast %alloc : memref<2x64x64xf32, #hivm.address_space<ub>> to memref<2x64x64xf32>
    %tensor = bufferization.to_tensor %memspacecast restrict writable : memref<2x64x64xf32>
    scf.for %i = %c0 to %c2 step %c1 {
      %slice = tensor.extract_slice %tensor[%i, 0, 0] [1, 64, 64] [1, 1, 1] : tensor<2x64x64xf32> to tensor<64x64xf32>
      %empty_out = tensor.empty() : tensor<1x64xf32>
      %reduced = hivm.hir.vreduce <sum> ins(%slice : tensor<64x64xf32>) outs(%empty_out : tensor<1x64xf32>) unsigned_src = false reduce_dims = [0] -> tensor<1x64xf32>
      %collapsed = tensor.collapse_shape %reduced [[0, 1]] : tensor<1x64xf32> into tensor<64xf32>
      hivm.hir.store ins(%collapsed : tensor<64xf32>) outs(%arg0 : memref<64xf32>)
    }
    return
  }
}

// -----

// CHECK-LABEL:   func.func @copy_last_dim_width_unaligned_aiv(
// CHECK:           hivm.hir.copy
// CHECK-NOT:       tiled_op
// CHECK:           scf.if
// CHECK:             hivm.hir.store
// CHECK:           } {limit_sub_block_id0}
// CHECK-NOT:       map_for_to_forall
module attributes {hacc.target = #hacc.target<"Ascend910_9589">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @copy_last_dim_width_unaligned_aiv(%arg0: tensor<1x1x1x8xf32>, %arg1: memref<1x1x1x8xf32>, %arg2: memref<1x1x1x8xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.copy ins(%arg0 : tensor<1x1x1x8xf32>) outs(%arg1 : memref<1x1x1x8xf32>) {"inserted-copy"}
    hivm.hir.store ins(%arg0 : tensor<1x1x1x8xf32>) outs(%arg2 : memref<1x1x1x8xf32>)
    return
  }
}

// -----

// CHECK-LABEL: func.func @reduce_dim_subblock_aiv(
// CHECK: hivm.hir.vreduce {tiled_op} <sum> ins(%{{.*}} : tensor<2048xf32>)
// CHECK: memref_ext.alloc_workspace() : memref<2xf32>
// CHECK: hivm.hir.sync_block[<ALL_SUB_VECTOR>, 15 : i64] tvector_pipe = <PIPE_MTE2> vector_pipe = <PIPE_MTE3>
// CHECK: hivm.hir.store
// CHECK: hivm.hir.sync_block[<ALL_SUB_VECTOR>, 14 : i64] tvector_pipe = <PIPE_MTE3> vector_pipe = <PIPE_MTE2>
// CHECK: hivm.hir.load
// CHECK: %[[FINAL:.*]] = hivm.hir.vreduce <sum> ins(%{{.*}} : tensor<2xf32>)
// CHECK: annotation.mark %[[FINAL]]
module attributes {
  hacc.target = #hacc.target<"Ascend950PR_9589">,
  hivm.module_core_type = #hivm.module_core_type<MIX>
} {
  func.func @reduce_dim_subblock_aiv(
      %arg0: tensor<4096xf32>,
      %arg1: memref<4096xf32>)
      attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hivm.func_core_type = #hivm.func_core_type<AIV>,
        hivm.part_of_mix,
        mix_mode = "mix"
      } {
    hivm.hir.store ins(%arg0 : tensor<4096xf32>)
        outs(%arg1 : memref<4096xf32>)
    %empty = tensor.empty() : tensor<1xf32>
    %reduced = hivm.hir.vreduce <sum>
        ins(%arg0 : tensor<4096xf32>)
        outs(%empty : tensor<1xf32>)
        reduce_dims = [0] -> tensor<1xf32>
    annotation.mark %reduced : tensor<1xf32>
    return
  }
}

// -----
// Test that 1:2 tiling succeeds when cbuf tightly-coupled buffers are present
// alongside UB buffers. Cbuf marks must not leak into
// tightlyCoupledBufferToTilingDim and cause a false "UB not tiled" failure.
// CHECK-LABEL:   func.func @cbuf_filter_in_prune_mix_aiv(
// CHECK:         scf.for
// CHECK:         map_for_to_forall
// CHECK:         mapping = [#hivm.sub_block<x>]
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 32 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 32 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 64 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @cbuf_filter_in_prune_mix_aic(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg5: i32, %arg6: i32, %arg7: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[true, true, true, true, true, false, false, false]> : vector<8xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    hivm.hir.set_ctrl false at ctrl[60]
    hivm.hir.set_ctrl true at ctrl[48]
    %0 = arith.muli %arg5, %arg6 : i32
    %1 = arith.muli %0, %arg7 : i32
    annotation.mark %1 {logical_block_num} : i32
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<1x1x16x16xf16>
    hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc : memref<1x1x16x16xf16>)
    %2 = bufferization.to_tensor %alloc restrict writable : memref<1x1x16x16xf16>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc_1 = memref.alloc() : memref<1x1x16x16xf16>
    hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast_0 : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc_1 : memref<1x1x16x16xf16>)
    %3 = bufferization.to_tensor %alloc_1 restrict writable : memref<1x1x16x16xf16>
    %4 = tensor.empty() : tensor<1x1x16x16xf32>
    %5 = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_already_inserted = true} ins(%2, %3, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%4 : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1]>>
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%5 : tensor<1x1x16x16xf32>) outs(%reinterpret_cast_2 : memref<16x16xf32, strided<[16, 1]>>)
    return
  }
  func.func @cbuf_filter_in_prune_mix_aiv(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg5: memref<?xf32> {tt.divisibility = 16 : i32}, %arg6: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[true, true, true, true, true, true, true, true, false, false, false]> : vector<11xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %c16 = arith.constant 16 : index
    hivm.hir.set_ctrl false at ctrl[60]
    hivm.hir.set_ctrl true at ctrl[48]
    %0 = arith.muli %arg8, %arg9 : i32
    %1 = arith.muli %0, %arg10 : i32
    annotation.mark %1 {logical_block_num} : i32
    %reinterpret_cast = memref.reinterpret_cast %arg6 to offset: [0], sizes: [32, 16], strides: [16, 1] : memref<?xf32> to memref<32x16xf32, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<32x16xf32>
    hivm.hir.load ins(%reinterpret_cast : memref<32x16xf32, strided<[16, 1]>>) outs(%alloc : memref<32x16xf32>) eviction_policy = <EvictFirst> core_type = <VECTOR>
    %2 = bufferization.to_tensor %alloc restrict writable : memref<32x16xf32>
    %alloc_1 = memref.alloc() : memref<32x16xf32, #hivm.address_space<ub>>
    annotation.mark %alloc_1 {effects = ["write", "read"], hivm.multi_buffer = 2 : i32, hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<32x16xf32, #hivm.address_space<ub>>
    %memspacecast = memref.memory_space_cast %alloc_1 : memref<32x16xf32, #hivm.address_space<ub>> to memref<32x16xf32>
    %3 = bufferization.to_tensor %memspacecast restrict writable : memref<32x16xf32>
    %4 = tensor.empty() : tensor<32x16xf32>
    %5 = hivm.hir.vadd ins(%3, %2 : tensor<32x16xf32>, tensor<32x16xf32>) outs(%4 : tensor<32x16xf32>) -> tensor<32x16xf32>
    %alloc_2 = memref.alloc() : memref<32x16xf32, #hivm.address_space<cbuf>>
    annotation.mark %alloc_2 {effects = ["write", "read"], hivm.multi_buffer = 2 : i32, hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<32x16xf32, #hivm.address_space<cbuf>>
    %memspacecast_0 = memref.memory_space_cast %alloc_2 : memref<32x16xf32, #hivm.address_space<cbuf>> to memref<32x16xf32>
    hivm.hir.copy ins(%5 : tensor<32x16xf32>) outs(%memspacecast_0 : memref<32x16xf32>) {"inserted-copy"}
    %reinterpret_cast_0 = memref.reinterpret_cast %arg7 to offset: [0], sizes: [32, 16], strides: [16, 1] : memref<?xf32> to memref<32x16xf32, strided<[16, 1]>>
    hivm.hir.store ins(%5 : tensor<32x16xf32>) outs(%reinterpret_cast_0 : memref<32x16xf32, strided<[16, 1]>>)
    return
  }
}

// -----

// CHECK-LABEL:   func.func @copy_last_dim_width_unaligned_aiv(
// CHECK:           hivm.hir.copy
// CHECK-NOT:       tiled_op
// CHECK:           scf.if
// CHECK:             hivm.hir.store
// CHECK:           } {limit_sub_block_id0}
// CHECK-NOT:       map_for_to_forall
module attributes {hacc.target = #hacc.target<"Ascend910_9589">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @copy_last_dim_width_unaligned_aiv(%arg0: tensor<1x1x1x8xf32>, %arg1: memref<1x1x1x8xf32>, %arg2: memref<1x1x1x8xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    hivm.hir.copy ins(%arg0 : tensor<1x1x1x8xf32>) outs(%arg1 : memref<1x1x1x8xf32>) {"inserted-copy"}
    hivm.hir.store ins(%arg0 : tensor<1x1x1x8xf32>) outs(%arg2 : memref<1x1x1x8xf32>)
    return
  }
}

// -----

// CHECK-LABEL:   func.func @trace_def_ops_fixpipe_readview_mix_aic(
// CHECK:           memref.alloc() : memref<32x128xf32, #hivm.address_space<ub>>
// CHECK:           hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins({{.*}} : tensor<8x4x16x16xf32>) outs({{.*}} : memref<32x128xf32, #hivm.address_space<ub>>) dual_dst_mode = <ROW_SPLIT>
// CHECK-NOT:       memref.memory_space_cast
// CHECK:           %[[EMPTY:.*]] = tensor.empty() : tensor<64x128xf32>
// CHECK:           annotation.mark %[[EMPTY]] {matmul_at_least_once} : tensor<64x128xf32>
// CHECK-LABEL:   func.func @trace_def_ops_fixpipe_readview_mix_aiv(
// CHECK:           hivm.hir.store ins({{.*}} : tensor<32x128xf32>) outs({{.*}} : memref<32x128xf32, strided<[128, 1], offset: ?>>) {tiled_op}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @trace_def_ops_fixpipe_readview_mix_aic(%cond: i1) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, mix_mode = "mix"} {
    %src = tensor.empty() : tensor<8x4x16x16xf32>
    %alloc = memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<64x128xf32, #hivm.address_space<ub>>
    %cast = memref.memory_space_cast %alloc : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
    %tensor = bufferization.to_tensor %cast restrict writable : memref<64x128xf32>
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%src : tensor<8x4x16x16xf32>) outs(%alloc : memref<64x128xf32, #hivm.address_space<ub>>)
    %selected = scf.if %cond -> (tensor<64x128xf32>) {
      %empty = tensor.empty() : tensor<64x128xf32>
      scf.yield %empty : tensor<64x128xf32>
    } else {
      scf.yield %tensor : tensor<64x128xf32>
    }
    annotation.mark %selected {matmul_at_least_once} : tensor<64x128xf32>
    return
  }

  func.func @trace_def_ops_fixpipe_readview_mix_aiv(%arg0: memref<64x128xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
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

// -----

// CHECK-LABEL: func.func @for_two_iter_args_shared_yield_aiv(
// CHECK: hivm.hir.load
// CHECK: scf.for
// CHECK: hivm.hir.store{{.*}} {tiled_op}
// CHECK: hivm.hir.store{{.*}} {tiled_op}
// CHECK-NOT: limit_sub_block_id0
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
module attributes {hacc.target = #hacc.target<"Ascend910_9589">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @for_two_iter_args_shared_yield_aiv(%arg0: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg1: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg2: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg3: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix", parallel_mode = "simd"} {
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %c4_i32 = arith.constant 4 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %reinterpret_cast0 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [32, 32], strides: [32, 1] : memref<?xf32> to memref<32x32xf32, strided<[32, 1]>>
    %reinterpret_cast1 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [32, 32], strides: [32, 1] : memref<?xf32> to memref<32x32xf32, strided<[32, 1]>>
    %reinterpret_cast2 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [32, 32], strides: [32, 1] : memref<?xf32> to memref<32x32xf32, strided<[32, 1]>>
    %reinterpret_cast3 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [32, 32], strides: [32, 1] : memref<?xf32> to memref<32x32xf32, strided<[32, 1]>>
    %alloc0 = memref.alloc() : memref<32x32xf32>
    hivm.hir.load ins(%reinterpret_cast0 : memref<32x32xf32, strided<[32, 1]>>) outs(%alloc0 : memref<32x32xf32>) eviction_policy = <EvictFirst>
    %t0 = bufferization.to_tensor %alloc0 restrict writable : memref<32x32xf32>
    %alloc1 = memref.alloc() : memref<32x32xf32>
    hivm.hir.load ins(%reinterpret_cast1 : memref<32x32xf32, strided<[32, 1]>>) outs(%alloc1 : memref<32x32xf32>) eviction_policy = <EvictFirst>
    %t1 = bufferization.to_tensor %alloc1 restrict writable : memref<32x32xf32>
    %results:2 = scf.for %iv = %c1_i32 to %c4_i32 step %c1_i32 iter_args(%a = %t0, %b = %t1) -> (tensor<32x32xf32>, tensor<32x32xf32>) : i32 {
      hivm.hir.store ins(%a : tensor<32x32xf32>) outs(%reinterpret_cast2 : memref<32x32xf32, strided<[32, 1]>>)
      hivm.hir.store ins(%b : tensor<32x32xf32>) outs(%reinterpret_cast3 : memref<32x32xf32, strided<[32, 1]>>)
      scf.yield %a, %a : tensor<32x32xf32>, tensor<32x32xf32>
    }
    return
  }
}

// -----

// CHECK-LABEL:   func.func @chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64_mix_aiv
// CHECK:           tiled_op
// CHECK:           map_for_to_forall
// CHECK-NOT:       limit_sub_block_id0
#map = affine_map<(d0, d1) -> ((d0 - d1) ceildiv 28)>
#map1 = affine_map<(d0)[s0] -> (d0 * 28 + s0)>
#map2 = affine_map<()[s0, s1] -> (s0 - s1)>
#map3 = affine_map<()[s0, s1] -> (s0 + s1 * 1024 + 64)>
#map4 = affine_map<()[s0, s1, s2] -> (s0 * 8 + s1 + s2)>
#map5 = affine_map<()[s0, s1] -> (s0 + s1 * 1024)>
#map6 = affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 1024)>
#map7 = affine_map<()[s0, s1, s2] -> (s0 - s2 - s1 floordiv 1024)>
#map8 = affine_map<()[s0] -> (-s0 + (s0 floordiv 1024) * 1024 + 128)>
#map9 = affine_map<()[s0, s1] -> (s0 + s1)>
#map10 = affine_map<()[s0] -> (s0 + 64)>
#map11 = affine_map<()[s0] -> (-(s0 floordiv 128) + 128)>
#map12 = affine_map<()[s0] -> (-s0 + (s0 floordiv 128) * 128 + 128)>
#map13 = affine_map<()[s0, s1] -> (s0 + s1 + 8192)>
#map14 = affine_map<()[s0] -> (-(s0 floordiv 128) + 64)>
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950PR_957c">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64_mix_aiv(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg8: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg9: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg10: f32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[true, true, true, true, true, true, true, true, true, true, false, false, false, false, false]> : vector<15xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant -1.000000e+00 : f32
    %cst_0 = arith.constant 0.693147182 : f32
    %c7_i32 = arith.constant 7 : i32
    %c2_i32 = arith.constant 2 : i32
    %c6_i32 = arith.constant 6 : i32
    %c36_i64 = arith.constant 36 : i64
    %c12_i64 = arith.constant 12 : i64
    %c28_i64 = arith.constant 28 : i64
    %c8_i64 = arith.constant 8 : i64
    %c16_i64 = arith.constant 16 : i64
    %c32_i64 = arith.constant 32 : i64
    %c44_i64 = arith.constant 44 : i64
    %c4_i64 = arith.constant 4 : i64
    %c20_i64 = arith.constant 20 : i64
    %c40_i64 = arith.constant 40 : i64
    %c24_i64 = arith.constant 24 : i64
    %c1024_i64 = arith.constant 1024 : i64
    %c64_i32 = arith.constant 64 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c63_i32 = arith.constant 63 : i32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c8_i32 = arith.constant 8 : i32
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %c16384_i64 = arith.constant 16384 : i64
    %c131072_i64 = arith.constant 131072 : i64
    %c32 = arith.constant 32 : index
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %c128_i64 = arith.constant 128 : i64
    %c8 = arith.constant 8 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c56_i32 = arith.constant 56 : i32
    hivm.hir.anchor {id = 0 : i64}
    %0 = arith.muli %arg12, %arg13 : i32
    %1 = arith.muli %0, %arg14 : i32
    annotation.mark %1 {logical_block_num} : i32
    %2 = hivm.hir.get_block_idx -> i64
    %3 = arith.trunci %2 : i64 to i32
    hivm.hir.anchor {id = 1 : i64}
    scf.for %arg15 = %3 to %1 step %c56_i32  : i32 {
      hivm.hir.anchor {id = 2 : i64}
      %4 = arith.index_cast %1 : i32 to index
      %5 = arith.index_cast %arg15 : i32 to index
      %6 = affine.apply #map(%4, %5)
      %7 = arith.minui %6, %c2 : index
      hivm.hir.anchor {id = 3 : i64}
      scf.for %arg16 = %c0 to %7 step %c1 {
        hivm.hir.anchor {id = 4 : i64}
        %8 = affine.apply #map1(%arg16)[%5]
        %9 = arith.index_cast %8 : index to i32
        %10 = arith.remsi %9, %arg12 : i32
        %11 = arith.divsi %9, %arg12 : i32
        %12 = arith.remsi %11, %arg13 : i32
        hivm.hir.anchor {id = 5 : i64}
        %13 = hivm.hir.get_sub_block_idx -> i64
        %14 = arith.muli %13, %c1024_i64 : i64
        %15 = llvm.inttoptr %14 : i64 to !llvm.ptr<11>
        %16 = arith.addi %14, %c24_i64 : i64
        %17 = llvm.inttoptr %16 : i64 to !llvm.ptr<11>
        %18 = arith.addi %14, %c40_i64 : i64
        %19 = llvm.inttoptr %18 : i64 to !llvm.ptr<11>
        %20 = arith.addi %14, %c20_i64 : i64
        %21 = llvm.inttoptr %20 : i64 to !llvm.ptr<11>
        %22 = arith.addi %14, %c4_i64 : i64
        %23 = llvm.inttoptr %22 : i64 to !llvm.ptr<11>
        %24 = arith.addi %14, %c44_i64 : i64
        %25 = llvm.inttoptr %24 : i64 to !llvm.ptr<11>
        %26 = arith.addi %14, %c32_i64 : i64
        %27 = llvm.inttoptr %26 : i64 to !llvm.ptr<11>
        %28 = arith.addi %14, %c16_i64 : i64
        %29 = llvm.inttoptr %28 : i64 to !llvm.ptr<11>
        %30 = arith.addi %14, %c8_i64 : i64
        %31 = llvm.inttoptr %30 : i64 to !llvm.ptr<11>
        %32 = arith.addi %14, %c28_i64 : i64
        %33 = llvm.inttoptr %32 : i64 to !llvm.ptr<11>
        %34 = arith.addi %14, %c12_i64 : i64
        %35 = llvm.inttoptr %34 : i64 to !llvm.ptr<11>
        %36 = arith.addi %14, %c36_i64 : i64
        %37 = llvm.inttoptr %36 : i64 to !llvm.ptr<11>
        %38 = arith.addi %arg11, %c63_i32 : i32
        %39 = arith.divsi %38, %c64_i32 : i32
        %40 = arith.subi %39, %c1_i32 : i32
        %41 = tensor.empty() : tensor<64x32xf32>
        %42 = hivm.hir.vbrc ins(%cst_1 : f32) outs(%41 : tensor<64x32xf32>) -> tensor<64x32xf32>
        %43 = arith.divsi %12, %c8_i32 : i32
        %44 = arith.remsi %12, %c8_i32 : i32
        %45 = arith.muli %43, %39 : i32
        %46 = arith.muli %45, %c8_i32 : i32
        %47 = arith.addi %46, %44 : i32
        %48 = arith.extsi %47 : i32 to i64
        %49 = arith.muli %48, %c16384_i64 : i64
        %50 = tensor.empty() : tensor<64xf32>
        %51 = hivm.hir.vbrc ins(%cst_1 : f32) outs(%50 : tensor<64xf32>) -> tensor<64xf32>
        %52 = arith.index_cast %44 : i32 to index
        %53 = arith.muli %43, %arg11 : i32
        %54 = arith.muli %53, %c8_i32 : i32
        %55 = arith.addi %54, %44 : i32
        %56 = arith.extsi %55 : i32 to i64
        %57 = arith.muli %56, %c128_i64 : i64
        %58 = arith.index_cast %57 : i64 to index
        %59 = arith.muli %10, %c32_i32 : i32
        %60 = arith.index_cast %54 : i32 to index
        %alloc = memref.alloc() : memref<4x4x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<4x4x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_2 = memref.alloc() : memref<4x4x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_2 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<4x4x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_3 = memref.alloc() : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_3 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_4 = memref.alloc() : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_4 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_5 = memref.alloc() : memref<4x4x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_5 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<4x4x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_6 = memref.alloc() : memref<4x4x16x8xf32, #hivm.address_space<cbuf>>
        annotation.mark %alloc_6 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<5>} : memref<4x4x16x8xf32, #hivm.address_space<cbuf>>
        %alloc_7 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_7 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>} : memref<64x32xf32, #hivm.address_space<ub>>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 7
        %alloc_8 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_8 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<7>} : memref<64x32xf32, #hivm.address_space<ub>>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 8
        %alloc_9 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_9 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>} : memref<64x32xf32, #hivm.address_space<ub>>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 9
        %alloc_10 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_10 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<9>} : memref<64x32xf32, #hivm.address_space<ub>>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 10
        %alloc_11 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_11 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<10>} : memref<64x32xf32, #hivm.address_space<ub>>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 11
        %alloc_12 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_12 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<11>} : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast = memref.memory_space_cast %alloc_12 {ssbuffer.intraDeps = [0 : i32, 1 : i32]} : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_13 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_13 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<12>} : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_14 = memref.memory_space_cast %alloc_13 {ssbuffer.intraDeps = [0 : i32, 1 : i32]} : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_15 = memref.alloc() : memref<64x64xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_15 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<13>} : memref<64x64xf32, #hivm.address_space<ub>>
        %memspacecast_16 = memref.memory_space_cast %alloc_15 {ssbuffer.intraDeps = [1 : i32, 1 : i32]} : memref<64x64xf32, #hivm.address_space<ub>> to memref<64x64xf32>
        %alloc_17 = memref.alloc() : memref<64x64xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_17 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<14>} : memref<64x64xf32, #hivm.address_space<ub>>
        %memspacecast_18 = memref.memory_space_cast %alloc_17 {ssbuffer.intraDeps = [1 : i32, 1 : i32]} : memref<64x64xf32, #hivm.address_space<ub>> to memref<64x64xf32>
        %alloc_19 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_19 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<15>} : memref<64x32xf32, #hivm.address_space<ub>>
        %memspacecast_20 = memref.memory_space_cast %alloc_19 {ssbuffer.intraDeps = [2 : i32, 1 : i32]} : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
        %alloc_21 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_21 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<16>} : memref<64x32xf32, #hivm.address_space<ub>>
        %memspacecast_22 = memref.memory_space_cast %alloc_21 {ssbuffer.intraDeps = [2 : i32, 1 : i32]} : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15
        %61 = arith.muli %39, %c6_i32 : i32
        %62 = arith.addi %61, %c7_i32 : i32
        %63:14 = scf.for %arg17 = %c-1_i32 to %62 step %c1_i32 iter_args(%arg18 = %42, %arg19 = %42, %arg20 = %c-1_i32, %arg21 = %c-1_i32, %arg22 = %c-1_i32, %arg23 = %c-1_i32, %arg24 = %c-1_i32, %arg25 = %c-1_i32, %arg26 = %c-1_i32, %arg27 = %c0_i32, %arg28 = %c0_i32, %arg29 = %c0_i32, %arg30 = %c1_i32, %arg31 = %c1_i32) -> (tensor<64x32xf32>, tensor<64x32xf32>, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)  : i32 {
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15
          %64 = arith.cmpi slt, %arg20, %40 : i32
          %65 = scf.if %64 -> (i32) {
            %134 = arith.addi %arg20, %c1_i32 : i32
            scf.yield %134 : i32
          } else {
            scf.yield %arg20 : i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 25 : i32}
          %66 = llvm.load volatile %37 : !llvm.ptr<11> -> i32
          %67 = arith.cmpi slt, %66, %c1_i32 : i32
          %68 = arith.cmpi eq, %arg31, %c1_i32 : i32
          %69 = arith.cmpi slt, %arg21, %40 : i32
          %70 = arith.andi %67, %68 : i1
          %71 = arith.andi %70, %69 : i1
          %72:2 = scf.if %71 -> (i32, i32) {
            %expanded = tensor.expand_shape %arg19 [[0], [1, 2]] output_shape [64, 4, 8] : tensor<64x32xf32> into tensor<64x4x8xf32>
            %134 = tensor.empty() : tensor<4x64x8xf32>
            %135 = hivm.hir.vtranspose ins(%expanded : tensor<64x4x8xf32>) outs(%134 : tensor<4x64x8xf32>) permutation = [1, 0, 2] -> tensor<4x64x8xf32>
            %expanded_23 = tensor.expand_shape %135 [[0], [1, 2], [3]] output_shape [4, 4, 16, 8] : tensor<4x64x8xf32> into tensor<4x4x16x8xf32>
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_M>, <PIPE_MTE3>] flag = 2
            hivm.hir.copy ins(%expanded_23 : tensor<4x4x16x8xf32>) outs(%alloc_2 : memref<4x4x16x8xf32, #hivm.address_space<cbuf>>)
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 2
            %136 = llvm.load volatile %37 : !llvm.ptr<11> -> i32
            %137 = arith.addi %136, %c1_i32 : i32
            llvm.store volatile %137, %37 : i32, !llvm.ptr<11>
            %138 = arith.subi %arg31, %c1_i32 : i32
            %139 = arith.addi %arg21, %c1_i32 : i32
            scf.yield %138, %139 : i32, i32
          } else {
            scf.yield %arg31, %arg21 : i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 36 : i32}
          %73 = llvm.load volatile %33 : !llvm.ptr<11> -> i32
          %74 = arith.cmpi slt, %73, %c1_i32 : i32
          %75 = llvm.load volatile %35 : !llvm.ptr<11> -> i32
          %76 = arith.cmpi slt, %75, %c1_i32 : i32
          %77 = arith.andi %74, %76 : i1
          %78 = arith.cmpi eq, %arg30, %c1_i32 : i32
          %79 = arith.cmpi slt, %arg22, %40 : i32
          %80 = arith.andi %77, %78 : i1
          %81 = arith.andi %80, %79 : i1
          %82:2 = scf.if %81 -> (i32, i32) {
            %expanded = tensor.expand_shape %arg18 [[0], [1, 2]] output_shape [64, 4, 8] : tensor<64x32xf32> into tensor<64x4x8xf32>
            %134 = tensor.empty() : tensor<4x64x8xf32>
            %135 = hivm.hir.vtranspose ins(%expanded : tensor<64x4x8xf32>) outs(%134 : tensor<4x64x8xf32>) permutation = [1, 0, 2] -> tensor<4x64x8xf32>
            %expanded_23 = tensor.expand_shape %135 [[0], [1, 2], [3]] output_shape [4, 4, 16, 8] : tensor<4x64x8xf32> into tensor<4x4x16x8xf32>
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_M>, <PIPE_MTE3>] flag = 1
            hivm.hir.copy ins(%expanded_23 : tensor<4x4x16x8xf32>) outs(%alloc : memref<4x4x16x8xf32, #hivm.address_space<cbuf>>)
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 1
            %136 = llvm.load volatile %33 : !llvm.ptr<11> -> i32
            %137 = arith.addi %136, %c1_i32 : i32
            llvm.store volatile %137, %33 : i32, !llvm.ptr<11>
            %138 = llvm.load volatile %35 : !llvm.ptr<11> -> i32
            %139 = arith.addi %138, %c1_i32 : i32
            llvm.store volatile %139, %35 : i32, !llvm.ptr<11>
            %140 = arith.subi %arg30, %c1_i32 : i32
            %141 = arith.addi %arg22, %c1_i32 : i32
            scf.yield %140, %141 : i32, i32
          } else {
            scf.yield %arg30, %arg22 : i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 35 : i32}
          %83 = llvm.load volatile %31 : !llvm.ptr<11> -> i32
          %84 = arith.cmpi slt, %83, %c1_i32 : i32
          %85 = arith.cmpi slt, %arg27, %c2_i32 : i32
          %86 = arith.cmpi slt, %arg28, %c2_i32 : i32
          %87 = arith.andi %85, %86 : i1
          %88 = arith.cmpi slt, %arg23, %40 : i32
          %89 = arith.andi %84, %87 : i1
          %90 = arith.andi %89, %88 : i1
          %91:3 = scf.if %90 -> (i32, i32, i32) {
            %134 = arith.subi %40, %arg23 {ssbuffer.dep_mark = [1 : i32]} : i32
            %135 = arith.addi %134, %c-1_i32 {ssbuffer.dep_mark = [22 : i32]} : i32
            %136 = arith.muli %135, %c64_i32 {ssbuffer.dep_mark = [3 : i32]} : i32
            %137 = arith.maxsi %136, %c0_i32 : i32
            %138 = arith.index_cast %137 : i32 to index
            %139 = arith.index_cast %arg11 : i32 to index
            %140 = affine.apply #map2()[%139, %138]
            %141 = arith.maxsi %140, %c0 : index
            %142 = arith.minsi %141, %c64 : index
            %143 = arith.subi %c0_i32, %136 : i32
            %144 = arith.maxsi %143, %c0_i32 : i32
            %145 = arith.index_cast %144 : i32 to index
            %146 = arith.minsi %145, %142 {ssbuffer.dep_mark = [10 : i32]} : index
            %147 = affine.apply #map2()[%142, %146]
            %148 = arith.cmpi slt, %147, %c64 : index
            %149 = affine.apply #map3()[%58, %138]
            %150 = arith.minsi %145, %142 {ssbuffer.dep_mark = [14 : i32]} : index
            %151 = affine.apply #map2()[%142, %150]
            %152 = arith.cmpi slt, %151, %c64 : index
            %alloc_23 = memref.alloc() : memref<64xf32>
            %alloc_24 = memref.alloc() : memref<64x64xf32>
            %153 = affine.apply #map4()[%138, %60, %52]
            %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [%153], sizes: [64], strides: [8] : memref<?xf32> to memref<64xf32, strided<[8], offset: ?>>
            %subview = memref.subview %reinterpret_cast[0] [%147] [1] {ssbuffer.dep_mark = [9 : i32]} : memref<64xf32, strided<[8], offset: ?>> to memref<?xf32, strided<[8], offset: ?>>
            %subview_25 = memref.subview %alloc_23[%146] [%147] [1] {ssbuffer.dep_mark = [9 : i32, 10 : i32]} : memref<64xf32> to memref<?xf32, strided<[1], offset: ?>>
            %154 = arith.remui %146, %c8 : index
            hivm.hir.load ins(%subview : memref<?xf32, strided<[8], offset: ?>>) outs(%subview_25 : memref<?xf32, strided<[1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst_1 : f32 left_padding_num = %154 : index init_out_buffer = true init_condition = %148 : i1 eviction_policy = <EvictFirst> core_type = <VECTOR>
            %155 = bufferization.to_tensor %alloc_23 restrict writable : memref<64xf32>
            %156 = arith.subi %arg23, %c-1_i32 : i32
            %157 = arith.remsi %156, %c2_i32 : i32
            %158 = arith.cmpi eq, %157, %c0_i32 : i32
            scf.if %158 {
              hivm.hir.copy ins(%155 : tensor<64xf32>) outs(%memspacecast : memref<64xf32>)
            } else {
              hivm.hir.copy ins(%155 : tensor<64xf32>) outs(%memspacecast_14 : memref<64xf32>)
            }
            %159 = hivm.hir.vmul ins(%155, %cst_0 : tensor<64xf32>, f32) outs(%50 : tensor<64xf32>) -> tensor<64xf32>
            %160 = hivm.hir.vexp ins(%159 : tensor<64xf32>) outs(%50 : tensor<64xf32>) -> tensor<64xf32>
            %expanded = tensor.expand_shape %160 [[0, 1]] output_shape [1, 64] : tensor<64xf32> into tensor<1x64xf32>
            %161 = tensor.empty() {ssbuffer.dep_mark = [21 : i32]} : tensor<64x64xf32>
            %162 = hivm.hir.vbrc ins(%expanded : tensor<1x64xf32>) outs(%161 : tensor<64x64xf32>) broadcast_dims = [0] -> tensor<64x64xf32>
            scf.if %158 {
              hivm.hir.copy ins(%162 : tensor<64x64xf32>) outs(%memspacecast_16 : memref<64x64xf32>)
            } else {
              hivm.hir.copy ins(%162 : tensor<64x64xf32>) outs(%memspacecast_18 : memref<64x64xf32>)
            }
            %reinterpret_cast_26 = memref.reinterpret_cast %arg2 to offset: [%149], sizes: [64, 64], strides: [1024, 1] {ssbuffer.dep_mark = [11 : i32]} : memref<?xf32> to memref<64x64xf32, strided<[1024, 1], offset: ?>>
            %subview_27 = memref.subview %reinterpret_cast_26[0, 0] [%151, 64] [1, 1] : memref<64x64xf32, strided<[1024, 1], offset: ?>> to memref<?x64xf32, strided<[1024, 1], offset: ?>>
            %subview_28 = memref.subview %alloc_24[%150, 0] [%151, 64] [1, 1] : memref<64x64xf32> to memref<?x64xf32, strided<[64, 1], offset: ?>>
            hivm.hir.load ins(%subview_27 : memref<?x64xf32, strided<[1024, 1], offset: ?>>) outs(%subview_28 : memref<?x64xf32, strided<[64, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst_1 : f32 left_padding_num = %c0 : index init_out_buffer = true init_condition = %152 : i1 eviction_policy = <EvictFirst> core_type = <VECTOR>
            %163 = bufferization.to_tensor %alloc_24 restrict writable : memref<64x64xf32>
            %164 = hivm.hir.vtranspose ins(%163 : tensor<64x64xf32>) outs(%161 : tensor<64x64xf32>) permutation = [1, 0] -> tensor<64x64xf32>
            %165 = tensor.empty() : tensor<64x64xf32>
            %166 = hivm.hir.vmul ins(%164, %expanded : tensor<64x64xf32>, tensor<1x64xf32>) outs(%165 : tensor<64x64xf32>) broadcast = [0] -> tensor<64x64xf32>
            %expanded_29 = tensor.expand_shape %166 [[0], [1, 2]] output_shape [64, 8, 8] : tensor<64x64xf32> into tensor<64x8x8xf32>
            %167 = tensor.empty() : tensor<8x64x8xf32>
            %168 = hivm.hir.vtranspose ins(%expanded_29 : tensor<64x8x8xf32>) outs(%167 : tensor<8x64x8xf32>) permutation = [1, 0, 2] -> tensor<8x64x8xf32>
            %expanded_30 = tensor.expand_shape %168 [[0], [1, 2], [3]] output_shape [8, 4, 16, 8] : tensor<8x64x8xf32> into tensor<8x4x16x8xf32>
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_M>, <PIPE_MTE3>] flag = 4
            hivm.hir.copy ins(%expanded_30 : tensor<8x4x16x8xf32>) outs(%alloc_4 : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>)
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 4
            %169 = llvm.load volatile %31 : !llvm.ptr<11> -> i32
            %170 = arith.addi %169, %c1_i32 : i32
            llvm.store volatile %170, %31 : i32, !llvm.ptr<11>
            %171 = arith.addi %arg28, %c1_i32 : i32
            %172 = arith.addi %arg27, %c1_i32 : i32
            %173 = arith.addi %arg23, %c1_i32 : i32
            scf.yield %171, %172, %173 : i32, i32, i32
          } else {
            scf.yield %arg28, %arg27, %arg23 : i32, i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 26 : i32}
          %92 = llvm.load volatile %29 : !llvm.ptr<11> -> i32
          %93 = arith.cmpi slt, %92, %c1_i32 : i32
          %94 = arith.cmpi sgt, %91#0, %c0_i32 : i32
          %95 = arith.cmpi slt, %arg24, %40 : i32
          %96 = arith.andi %93, %94 : i1
          %97 = arith.andi %96, %95 : i1
          %98:2 = scf.if %97 -> (i32, i32) {
            %134 = arith.subi %40, %arg24 {ssbuffer.dep_mark = [1 : i32]} : i32
            %135 = arith.addi %134, %c-1_i32 {ssbuffer.dep_mark = [22 : i32]} : i32
            %136 = arith.muli %135, %c64_i32 {ssbuffer.dep_mark = [3 : i32]} : i32
            %137 = arith.maxsi %136, %c0_i32 : i32
            %138 = arith.index_cast %137 : i32 to index
            %139 = arith.index_cast %arg11 : i32 to index
            %140 = arith.subi %c0_i32, %136 : i32
            %141 = arith.maxsi %140, %c0_i32 : i32
            %142 = arith.index_cast %141 : i32 to index
            %143 = affine.apply #map5()[%58, %138]
            %144 = affine.apply #map2()[%139, %138]
            %145 = arith.maxsi %144, %c0 : index
            %146 = arith.minsi %145, %c64 : index
            %147 = arith.minsi %142, %146 {ssbuffer.dep_mark = [19 : i32]} : index
            %148 = affine.apply #map2()[%146, %147]
            %149 = arith.cmpi slt, %148, %c64 : index
            %alloc_23 = memref.alloc() : memref<64x64xf32>
            %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%143], sizes: [64, 64], strides: [1024, 1] {ssbuffer.dep_mark = [16 : i32]} : memref<?xf32> to memref<64x64xf32, strided<[1024, 1], offset: ?>>
            %subview = memref.subview %reinterpret_cast[0, 0] [%148, 64] [1, 1] : memref<64x64xf32, strided<[1024, 1], offset: ?>> to memref<?x64xf32, strided<[1024, 1], offset: ?>>
            %subview_24 = memref.subview %alloc_23[%147, 0] [%148, 64] [1, 1] : memref<64x64xf32> to memref<?x64xf32, strided<[64, 1], offset: ?>>
            hivm.hir.load ins(%subview : memref<?x64xf32, strided<[1024, 1], offset: ?>>) outs(%subview_24 : memref<?x64xf32, strided<[64, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst_1 : f32 left_padding_num = %c0 : index init_out_buffer = true init_condition = %149 : i1 eviction_policy = <EvictFirst> core_type = <VECTOR>
            %150 = bufferization.to_tensor %alloc_23 restrict writable : memref<64x64xf32>
            %151 = tensor.empty() {ssbuffer.dep_mark = [21 : i32]} : tensor<64x64xf32>
            %152 = hivm.hir.vtranspose ins(%150 : tensor<64x64xf32>) outs(%151 : tensor<64x64xf32>) permutation = [1, 0] -> tensor<64x64xf32>
            %153 = arith.subi %arg24, %c-1_i32 : i32
            %154 = arith.remsi %153, %c2_i32 : i32
            %155 = arith.cmpi eq, %154, %c0_i32 : i32
            %156 = scf.if %155 -> (tensor<64x64xf32>) {
              %165 = bufferization.to_tensor %memspacecast_16 restrict writable : memref<64x64xf32>
              scf.yield %165 : tensor<64x64xf32>
            } else {
              %165 = bufferization.to_tensor %memspacecast_18 restrict writable : memref<64x64xf32>
              scf.yield %165 : tensor<64x64xf32>
            } {ssbuffer.intraDeps = [1 : i32, 0 : i32]}
            %157 = tensor.empty() : tensor<64x64xf32>
            %158 = hivm.hir.vmul ins(%152, %156 : tensor<64x64xf32>, tensor<64x64xf32>) outs(%157 : tensor<64x64xf32>) -> tensor<64x64xf32>
            %expanded = tensor.expand_shape %158 [[0], [1, 2]] output_shape [64, 8, 8] : tensor<64x64xf32> into tensor<64x8x8xf32>
            %159 = tensor.empty() : tensor<8x64x8xf32>
            %160 = hivm.hir.vtranspose ins(%expanded : tensor<64x8x8xf32>) outs(%159 : tensor<8x64x8xf32>) permutation = [1, 0, 2] -> tensor<8x64x8xf32>
            %expanded_25 = tensor.expand_shape %160 [[0], [1, 2], [3]] output_shape [8, 4, 16, 8] : tensor<8x64x8xf32> into tensor<8x4x16x8xf32>
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_M>, <PIPE_MTE3>] flag = 3
            hivm.hir.copy ins(%expanded_25 : tensor<8x4x16x8xf32>) outs(%alloc_3 : memref<8x4x16x8xf32, #hivm.address_space<cbuf>>)
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 3
            %161 = llvm.load volatile %29 : !llvm.ptr<11> -> i32
            %162 = arith.addi %161, %c1_i32 : i32
            llvm.store volatile %162, %29 : i32, !llvm.ptr<11>
            %163 = arith.subi %91#0, %c1_i32 : i32
            %164 = arith.addi %arg24, %c1_i32 : i32
            scf.yield %163, %164 : i32, i32
          } else {
            scf.yield %91#0, %arg24 : i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 27 : i32}
          %99 = llvm.load volatile %23 : !llvm.ptr<11> -> i32
          %100 = arith.cmpi sgt, %99, %c0_i32 : i32
          %101 = llvm.load volatile %25 : !llvm.ptr<11> -> i32
          %102 = arith.cmpi slt, %101, %c1_i32 : i32
          %103 = arith.andi %100, %102 : i1
          %104 = llvm.load volatile %27 : !llvm.ptr<11> -> i32
          %105 = arith.cmpi slt, %104, %c1_i32 : i32
          %106 = arith.andi %103, %105 : i1
          %107 = arith.cmpi sgt, %91#1, %c0_i32 : i32
          %108 = arith.cmpi slt, %arg29, %c2_i32 : i32
          %109 = arith.andi %107, %108 : i1
          %110 = arith.cmpi slt, %arg25, %40 : i32
          %111 = arith.andi %106, %109 : i1
          %112 = arith.andi %111, %110 : i1
          %113:3 = scf.if %112 -> (i32, i32, i32) {
            %134 = arith.subi %40, %arg25 {ssbuffer.dep_mark = [1 : i32]} : i32
            %135 = arith.addi %134, %c-1_i32 {ssbuffer.dep_mark = [22 : i32]} : i32
            %136 = arith.maxsi %59, %c0_i32 : i32
            %137 = arith.index_cast %136 {ssbuffer.dep_mark = [23 : i32]} : i32 to index
            %138 = arith.subi %c0_i32, %59 : i32
            %139 = arith.maxsi %138, %c0_i32 : i32
            %140 = arith.index_cast %139 {ssbuffer.dep_mark = [24 : i32]} : i32 to index
            %141 = arith.muli %135, %c64_i32 {ssbuffer.dep_mark = [3 : i32]} : i32
            %142 = arith.maxsi %141, %c0_i32 : i32
            %143 = arith.index_cast %142 : i32 to index
            %144 = arith.index_cast %arg11 : i32 to index
            %145 = arith.subi %c0_i32, %141 : i32
            %146 = arith.maxsi %145, %c0_i32 : i32
            %147 = arith.index_cast %146 : i32 to index
            %148 = affine.apply #map6()[%137, %58, %143]
            %149 = affine.apply #map7()[%144, %137, %143]
            %150 = arith.maxsi %149, %c0 : index
            %151 = arith.minsi %150, %c64 : index
            %152 = affine.apply #map8()[%137]
            %153 = arith.maxsi %152, %c0 : index
            %154 = arith.minsi %153, %c32 : index
            %155 = arith.minsi %147, %151 {ssbuffer.dep_mark = [6 : i32, 27 : i32]} : index
            %156 = affine.apply #map2()[%151, %155]
            %157 = arith.minsi %140, %154 {ssbuffer.dep_mark = [7 : i32, 28 : i32]} : index
            %158 = affine.apply #map2()[%154, %157]
            %159 = arith.cmpi slt, %156, %c64 : index
            %160 = arith.cmpi slt, %158, %c32 : index
            %161 = arith.ori %159, %160 : i1
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 7
            %memspacecast_23 = memref.memory_space_cast %alloc_7 : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
            %162 = bufferization.to_tensor %memspacecast_23 restrict writable : memref<64x32xf32>
            %alloc_24 = memref.alloc() : memref<64x32xf32>
            %163 = arith.muli %134, %c64_i32 {ssbuffer.dep_mark = [1 : i32]} : i32
            %164 = arith.minsi %163, %arg11 : i32
            %165 = arith.subi %164, %c1_i32 : i32
            %166 = arith.addi %53, %165 : i32
            %167 = arith.muli %166, %c8_i32 : i32
            %168 = arith.index_cast %167 : i32 to index
            %169 = affine.apply #map9()[%168, %52]
            %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [%169], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
            %170 = memref.load %reinterpret_cast[%c0] {ssbuffer.dep_mark = [25 : i32]} : memref<1xf32, strided<[1], offset: ?>>
            %reinterpret_cast_25 = memref.reinterpret_cast %arg8 to offset: [%148], sizes: [64, 32], strides: [1024, 1] {ssbuffer.dep_mark = [2 : i32, 26 : i32]} : memref<?xf32> to memref<64x32xf32, strided<[1024, 1], offset: ?>>
            %171 = arith.subi %arg25, %c-1_i32 : i32
            %172 = arith.remsi %171, %c2_i32 : i32
            %173 = arith.cmpi eq, %172, %c0_i32 : i32
            %174 = scf.if %173 -> (tensor<64xf32>) {
              %199 = bufferization.to_tensor %memspacecast restrict writable : memref<64xf32>
              scf.yield %199 : tensor<64xf32>
            } else {
              %199 = bufferization.to_tensor %memspacecast_14 restrict writable : memref<64xf32>
              scf.yield %199 : tensor<64xf32>
            } {ssbuffer.intraDeps = [0 : i32, 0 : i32]}
            %175 = hivm.hir.vmul ins(%174, %cst : tensor<64xf32>, f32) outs(%50 : tensor<64xf32>) -> tensor<64xf32>
            %176 = hivm.hir.vadd ins(%175, %170 : tensor<64xf32>, f32) outs(%50 : tensor<64xf32>) -> tensor<64xf32>
            %177 = hivm.hir.vmul ins(%176, %cst_0 : tensor<64xf32>, f32) outs(%50 : tensor<64xf32>) -> tensor<64xf32>
            %178 = hivm.hir.vexp ins(%177 : tensor<64xf32>) outs(%50 : tensor<64xf32>) -> tensor<64xf32>
            %179 = arith.index_cast %141 {ssbuffer.dep_mark = [3 : i32]} : i32 to index
            %180 = affine.apply #map10()[%179]
            %181 = arith.maxsi %179, %144 : index
            %182 = arith.minsi %180, %181 : index
            %183 = affine.apply #map2()[%182, %179]
            %extracted_slice = tensor.extract_slice %178[0] [%183] [1] : tensor<64xf32> to tensor<?xf32>
            %inserted_slice = tensor.insert_slice %extracted_slice into %51[0] [%183] [1] : tensor<?xf32> into tensor<64xf32>
            %expanded = tensor.expand_shape %inserted_slice [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
            %184 = hivm.hir.vmul ins(%162, %expanded : tensor<64x32xf32>, tensor<64x1xf32>) outs(%41 : tensor<64x32xf32>) broadcast = [1] -> tensor<64x32xf32>
            %subview = memref.subview %reinterpret_cast_25[0, 0] [%156, %158] [1, 1] {ssbuffer.dep_mark = [4 : i32, 5 : i32, 29 : i32, 30 : i32]} : memref<64x32xf32, strided<[1024, 1], offset: ?>> to memref<?x?xf32, strided<[1024, 1], offset: ?>>
            %subview_26 = memref.subview %alloc_24[%155, %157] [%156, %158] [1, 1] {ssbuffer.dep_mark = [4 : i32, 5 : i32, 6 : i32, 7 : i32, 27 : i32, 28 : i32, 29 : i32, 30 : i32]} : memref<64x32xf32> to memref<?x?xf32, strided<[32, 1], offset: ?>>
            %185 = arith.remui %157, %c8 : index
            hivm.hir.load ins(%subview : memref<?x?xf32, strided<[1024, 1], offset: ?>>) outs(%subview_26 : memref<?x?xf32, strided<[32, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst_1 : f32 left_padding_num = %185 : index init_out_buffer = true init_condition = %161 : i1 eviction_policy = <EvictFirst> core_type = <VECTOR>
            %186 = bufferization.to_tensor %alloc_24 restrict writable : memref<64x32xf32>
            %187 = hivm.hir.vadd ins(%184, %186 : tensor<64x32xf32>, tensor<64x32xf32>) outs(%41 : tensor<64x32xf32>) -> tensor<64x32xf32>
            scf.if %173 {
              hivm.hir.copy ins(%187 : tensor<64x32xf32>) outs(%memspacecast_20 : memref<64x32xf32>)
            } else {
              hivm.hir.copy ins(%187 : tensor<64x32xf32>) outs(%memspacecast_22 : memref<64x32xf32>)
            }
            %expanded_27 = tensor.expand_shape %187 [[0], [1, 2]] output_shape [64, 4, 8] : tensor<64x32xf32> into tensor<64x4x8xf32>
            %188 = tensor.empty() : tensor<4x64x8xf32>
            %189 = hivm.hir.vtranspose ins(%expanded_27 : tensor<64x4x8xf32>) outs(%188 : tensor<4x64x8xf32>) permutation = [1, 0, 2] -> tensor<4x64x8xf32>
            %expanded_28 = tensor.expand_shape %189 [[0], [1, 2], [3]] output_shape [4, 4, 16, 8] : tensor<4x64x8xf32> into tensor<4x4x16x8xf32>
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_M>, <PIPE_MTE3>] flag = 5
            hivm.hir.copy ins(%expanded_28 : tensor<4x4x16x8xf32>) outs(%alloc_5 : memref<4x4x16x8xf32, #hivm.address_space<cbuf>>)
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 5
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_M>, <PIPE_MTE3>] flag = 6
            hivm.hir.copy ins(%expanded_28 : tensor<4x4x16x8xf32>) outs(%alloc_6 : memref<4x4x16x8xf32, #hivm.address_space<cbuf>>)
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 6
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 7
            %190 = llvm.load volatile %23 : !llvm.ptr<11> -> i32
            %191 = arith.subi %190, %c1_i32 : i32
            llvm.store volatile %191, %23 : i32, !llvm.ptr<11>
            %192 = llvm.load volatile %25 : !llvm.ptr<11> -> i32
            %193 = arith.addi %192, %c1_i32 : i32
            llvm.store volatile %193, %25 : i32, !llvm.ptr<11>
            %194 = llvm.load volatile %27 : !llvm.ptr<11> -> i32
            %195 = arith.addi %194, %c1_i32 : i32
            llvm.store volatile %195, %27 : i32, !llvm.ptr<11>
            %196 = arith.subi %91#1, %c1_i32 : i32
            %197 = arith.addi %arg29, %c1_i32 : i32
            %198 = arith.addi %arg25, %c1_i32 : i32
            scf.yield %196, %197, %198 : i32, i32, i32
          } else {
            scf.yield %91#1, %arg29, %arg25 : i32, i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 28 : i32}
          %114 = llvm.load volatile %15 : !llvm.ptr<11> -> i32
          %115 = arith.cmpi sgt, %114, %c0_i32 : i32
          %116 = llvm.load volatile %17 : !llvm.ptr<11> -> i32
          %117 = arith.cmpi sgt, %116, %c0_i32 : i32
          %118 = arith.andi %115, %117 : i1
          %119 = llvm.load volatile %19 : !llvm.ptr<11> -> i32
          %120 = arith.cmpi sgt, %119, %c0_i32 : i32
          %121 = arith.andi %118, %120 : i1
          %122 = llvm.load volatile %21 : !llvm.ptr<11> -> i32
          %123 = arith.cmpi sgt, %122, %c0_i32 : i32
          %124 = arith.andi %121, %123 : i1
          %125 = arith.cmpi sgt, %113#1, %c0_i32 : i32
          %126 = arith.cmpi eq, %72#0, %c0_i32 : i32
          %127 = arith.cmpi eq, %82#0, %c0_i32 : i32
          %128 = arith.andi %125, %126 : i1
          %129 = arith.andi %128, %127 : i1
          %130 = arith.cmpi slt, %arg26, %40 : i32
          %131 = arith.andi %124, %129 : i1
          %132 = arith.andi %131, %130 : i1
          %133:6 = scf.if %132 -> (tensor<64x32xf32>, tensor<64x32xf32>, i32, i32, i32, i32) {
            %134 = arith.subi %40, %arg26 {ssbuffer.dep_mark = [1 : i32]} : i32
            %135 = arith.addi %134, %c-1_i32 {ssbuffer.dep_mark = [22 : i32]} : i32
            %136 = arith.maxsi %59, %c0_i32 : i32
            %137 = arith.index_cast %136 {ssbuffer.dep_mark = [23 : i32]} : i32 to index
            %138 = arith.subi %c0_i32, %59 : i32
            %139 = arith.maxsi %138, %c0_i32 : i32
            %140 = arith.index_cast %139 {ssbuffer.dep_mark = [24 : i32]} : i32 to index
            %141 = arith.muli %135, %c64_i32 {ssbuffer.dep_mark = [3 : i32]} : i32
            %142 = arith.maxsi %141, %c0_i32 : i32
            %143 = arith.index_cast %142 : i32 to index
            %144 = arith.index_cast %arg11 : i32 to index
            %145 = arith.subi %c0_i32, %141 : i32
            %146 = arith.maxsi %145, %c0_i32 : i32
            %147 = arith.index_cast %146 : i32 to index
            %148 = affine.apply #map6()[%137, %58, %143]
            %149 = affine.apply #map7()[%144, %137, %143]
            %150 = arith.maxsi %149, %c0 : index
            %151 = arith.minsi %150, %c64 : index
            %152 = affine.apply #map8()[%137]
            %153 = arith.maxsi %152, %c0 : index
            %154 = arith.minsi %153, %c32 : index
            %155 = arith.minsi %147, %151 {ssbuffer.dep_mark = [6 : i32, 27 : i32]} : index
            %156 = affine.apply #map2()[%151, %155]
            %157 = arith.minsi %140, %154 {ssbuffer.dep_mark = [7 : i32, 28 : i32]} : index
            %158 = affine.apply #map2()[%154, %157]
            %159 = arith.muli %134, %c64_i32 {ssbuffer.dep_mark = [1 : i32]} : i32
            %160 = arith.minsi %159, %arg11 : i32
            %161 = arith.subi %160, %c1_i32 : i32
            %162 = arith.addi %53, %161 : i32
            %163 = arith.muli %162, %c8_i32 : i32
            %164 = arith.index_cast %163 : i32 to index
            %165 = affine.apply #map9()[%164, %52]
            %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [%165], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
            %166 = memref.load %reinterpret_cast[%c0] {ssbuffer.dep_mark = [25 : i32]} : memref<1xf32, strided<[1], offset: ?>>
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 11
            %memspacecast_23 = memref.memory_space_cast %alloc_11 : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
            %167 = bufferization.to_tensor %memspacecast_23 restrict writable : memref<64x32xf32>
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 10
            %memspacecast_24 = memref.memory_space_cast %alloc_10 : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
            %168 = bufferization.to_tensor %memspacecast_24 restrict writable : memref<64x32xf32>
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 9
            %memspacecast_25 = memref.memory_space_cast %alloc_9 : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
            %169 = bufferization.to_tensor %memspacecast_25 restrict writable : memref<64x32xf32>
            hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 8
            %memspacecast_26 = memref.memory_space_cast %alloc_8 : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
            %170 = bufferization.to_tensor %memspacecast_26 restrict writable : memref<64x32xf32>
            %171 = arith.extsi %135 {ssbuffer.dep_mark = [22 : i32]} : i32 to i64
            %172 = arith.muli %171, %c131072_i64 : i64
            %173 = arith.addi %49, %172 : i64
            %174 = arith.index_cast %173 : i64 to index
            %175 = affine.apply #map9()[%174, %137]
            %reinterpret_cast_27 = memref.reinterpret_cast %arg7 to offset: [%175], sizes: [64, 32], strides: [128, 1] : memref<?xf32> to memref<64x32xf32, strided<[128, 1], offset: ?>>
            %176 = affine.apply #map11()[%137]
            %177 = arith.maxsi %176, %c0 : index
            %178 = arith.minsi %177, %c64 : index
            %179 = affine.apply #map12()[%137]
            %180 = arith.maxsi %179, %c0 : index
            %181 = arith.minsi %180, %c32 : index
            %182 = arith.minsi %178, %c0 : index
            %183 = affine.apply #map2()[%178, %182]
            %184 = arith.minsi %140, %181 {ssbuffer.dep_mark = [24 : i32]} : index
            %185 = affine.apply #map2()[%181, %184]
            %extracted_slice = tensor.extract_slice %arg18[%182, %184] [%183, %185] [1, 1] : tensor<64x32xf32> to tensor<?x?xf32>
            %subview = memref.subview %reinterpret_cast_27[0, 0] [%183, %185] [1, 1] : memref<64x32xf32, strided<[128, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1], offset: ?>>
            hivm.hir.store ins(%extracted_slice : tensor<?x?xf32>) outs(%subview : memref<?x?xf32, strided<[128, 1], offset: ?>>)
            %186 = affine.apply #map13()[%137, %174]
            %reinterpret_cast_28 = memref.reinterpret_cast %arg7 to offset: [%186], sizes: [64, 32], strides: [128, 1] : memref<?xf32> to memref<64x32xf32, strided<[128, 1], offset: ?>>
            %187 = affine.apply #map14()[%137]
            %188 = arith.maxsi %187, %c0 : index
            %189 = arith.minsi %188, %c64 : index
            %190 = arith.minsi %189, %c0 : index
            %191 = affine.apply #map2()[%189, %190]
            %extracted_slice_29 = tensor.extract_slice %arg19[%190, %184] [%191, %185] [1, 1] : tensor<64x32xf32> to tensor<?x?xf32>
            %subview_30 = memref.subview %reinterpret_cast_28[0, 0] [%191, %185] [1, 1] : memref<64x32xf32, strided<[128, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1], offset: ?>>
            hivm.hir.store ins(%extracted_slice_29 : tensor<?x?xf32>) outs(%subview_30 : memref<?x?xf32, strided<[128, 1], offset: ?>>)
            %192 = tensor.empty() : tensor<1xf32>
            %inserted = tensor.insert %166 into %192[%c0] {ssbuffer.dep_mark = [25 : i32]} : tensor<1xf32>
            %193 = hivm.hir.vmul ins(%inserted, %cst_0 : tensor<1xf32>, f32) outs(%192 : tensor<1xf32>) -> tensor<1xf32>
            %194 = hivm.hir.vexp ins(%193 : tensor<1xf32>) outs(%192 : tensor<1xf32>) -> tensor<1xf32>
            %extracted = tensor.extract %194[%c0] {"DuplicateTensorExtractForCube::visitedLabel" = 1 : i32} : tensor<1xf32>
            %reinterpret_cast_31 = memref.reinterpret_cast %arg9 to offset: [%148], sizes: [64, 32], strides: [1024, 1] {ssbuffer.dep_mark = [2 : i32, 26 : i32]} : memref<?xf32> to memref<64x32xf32, strided<[1024, 1], offset: ?>>
            %195 = arith.subi %arg26, %c-1_i32 : i32
            %196 = arith.remsi %195, %c2_i32 : i32
            %197 = arith.cmpi eq, %196, %c0_i32 : i32
            %198 = scf.if %197 -> (tensor<64x32xf32>) {
              %219 = bufferization.to_tensor %memspacecast_20 restrict writable : memref<64x32xf32>
              scf.yield %219 : tensor<64x32xf32>
            } else {
              %219 = bufferization.to_tensor %memspacecast_22 restrict writable : memref<64x32xf32>
              scf.yield %219 : tensor<64x32xf32>
            } {ssbuffer.intraDeps = [2 : i32, 0 : i32]}
            %extracted_slice_32 = tensor.extract_slice %198[%155, %157] [%156, %158] [1, 1] {ssbuffer.dep_mark = [4 : i32, 5 : i32, 6 : i32, 7 : i32, 27 : i32, 28 : i32, 29 : i32, 30 : i32]} : tensor<64x32xf32> to tensor<?x?xf32>
            %subview_33 = memref.subview %reinterpret_cast_31[0, 0] [%156, %158] [1, 1] {ssbuffer.dep_mark = [4 : i32, 5 : i32, 29 : i32, 30 : i32]} : memref<64x32xf32, strided<[1024, 1], offset: ?>> to memref<?x?xf32, strided<[1024, 1], offset: ?>>
            hivm.hir.store ins(%extracted_slice_32 : tensor<?x?xf32>) outs(%subview_33 : memref<?x?xf32, strided<[1024, 1], offset: ?>>)
            %199 = hivm.hir.vmul ins(%arg18, %extracted : tensor<64x32xf32>, f32) outs(%41 : tensor<64x32xf32>) -> tensor<64x32xf32>
            %200 = hivm.hir.vmul ins(%170, %arg10 : tensor<64x32xf32>, f32) outs(%41 : tensor<64x32xf32>) -> tensor<64x32xf32>
            %201 = hivm.hir.vsub ins(%200, %169 : tensor<64x32xf32>, tensor<64x32xf32>) outs(%41 : tensor<64x32xf32>) -> tensor<64x32xf32>
            %202 = hivm.hir.vadd ins(%199, %201 : tensor<64x32xf32>, tensor<64x32xf32>) outs(%41 : tensor<64x32xf32>) -> tensor<64x32xf32>
            %203 = hivm.hir.vmul ins(%arg19, %extracted : tensor<64x32xf32>, f32) outs(%41 : tensor<64x32xf32>) -> tensor<64x32xf32>
            %204 = hivm.hir.vmul ins(%168, %arg10 : tensor<64x32xf32>, f32) outs(%41 : tensor<64x32xf32>) -> tensor<64x32xf32>
            %205 = hivm.hir.vsub ins(%204, %167 : tensor<64x32xf32>, tensor<64x32xf32>) outs(%41 : tensor<64x32xf32>) -> tensor<64x32xf32>
            %206 = hivm.hir.vadd ins(%203, %205 : tensor<64x32xf32>, tensor<64x32xf32>) outs(%41 : tensor<64x32xf32>) -> tensor<64x32xf32>
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 8
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 9
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 10
            hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 11
            %207 = llvm.load volatile %15 : !llvm.ptr<11> -> i32
            %208 = arith.subi %207, %c1_i32 : i32
            llvm.store volatile %208, %15 : i32, !llvm.ptr<11>
            %209 = llvm.load volatile %17 : !llvm.ptr<11> -> i32
            %210 = arith.subi %209, %c1_i32 : i32
            llvm.store volatile %210, %17 : i32, !llvm.ptr<11>
            %211 = llvm.load volatile %19 : !llvm.ptr<11> -> i32
            %212 = arith.subi %211, %c1_i32 : i32
            llvm.store volatile %212, %19 : i32, !llvm.ptr<11>
            %213 = llvm.load volatile %21 : !llvm.ptr<11> -> i32
            %214 = arith.subi %213, %c1_i32 : i32
            llvm.store volatile %214, %21 : i32, !llvm.ptr<11>
            %215 = arith.addi %72#0, %c1_i32 : i32
            %216 = arith.addi %82#0, %c1_i32 : i32
            %217 = arith.subi %113#1, %c1_i32 : i32
            %218 = arith.addi %arg26, %c1_i32 : i32
            scf.yield %202, %206, %215, %216, %217, %218 : tensor<64x32xf32>, tensor<64x32xf32>, i32, i32, i32, i32
          } else {
            scf.yield %arg18, %arg19, %72#0, %82#0, %113#1, %arg26 : tensor<64x32xf32>, tensor<64x32xf32>, i32, i32, i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 29 : i32}
          hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15
          scf.yield %133#0, %133#1, %65, %72#1, %82#1, %91#2, %98#1, %113#2, %133#5, %113#0, %98#0, %133#4, %133#3, %133#2 : tensor<64x32xf32>, tensor<64x32xf32>, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32
        }
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_M>, <PIPE_MTE3>] flag = 6
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_M>, <PIPE_MTE3>] flag = 5
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_M>, <PIPE_MTE3>] flag = 4
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_M>, <PIPE_MTE3>] flag = 3
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_M>, <PIPE_MTE3>] flag = 2
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_M>, <PIPE_MTE3>] flag = 1
        hivm.hir.anchor {id = 6 : i64}
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, multibuffer_unroll_factor = 2 : i32}
      hivm.hir.anchor {id = 7 : i64}
      scf.for %arg16 = %c0 to %7 step %c1 {
        hivm.hir.anchor {id = 8 : i64}
        hivm.hir.anchor {id = 9 : i64}
        hivm.hir.anchor {id = 10 : i64}
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>, multibuffer_unroll_factor = 2 : i32}
      hivm.hir.anchor {id = 11 : i64}
    } {cv_unrolled_loop}
    hivm.hir.anchor {id = 12 : i64}
    return
  }
}

// -----

// Test that 1:2 tiling succeeds when cbuf tightly-coupled buffers are present
// alongside UB buffers. Cbuf marks must not leak into
// tightlyCoupledBufferToTilingDim and cause a false "UB not tiled" failure.
// CHECK-LABEL:   func.func @cbuf_filter_in_prune_mix_aiv(
// CHECK:         scf.for
// CHECK:         map_for_to_forall
// CHECK:         mapping = [#hivm.sub_block<x>]
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 32 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 32 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 64 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @cbuf_filter_in_prune_mix_aic(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg5: i32, %arg6: i32, %arg7: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[true, true, true, true, true, false, false, false]> : vector<8xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    hivm.hir.set_ctrl false at ctrl[60]
    hivm.hir.set_ctrl true at ctrl[48]
    %0 = arith.muli %arg5, %arg6 : i32
    %1 = arith.muli %0, %arg7 : i32
    annotation.mark %1 {logical_block_num} : i32
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<1x1x16x16xf16>
    hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc : memref<1x1x16x16xf16>)
    %2 = bufferization.to_tensor %alloc restrict writable : memref<1x1x16x16xf16>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1]>>
    %alloc_1 = memref.alloc() : memref<1x1x16x16xf16>
    hivm.hir.nd2nz {dst_continuous} ins(%reinterpret_cast_0 : memref<16x16xf16, strided<[16, 1]>>) outs(%alloc_1 : memref<1x1x16x16xf16>)
    %3 = bufferization.to_tensor %alloc_1 restrict writable : memref<1x1x16x16xf16>
    %4 = tensor.empty() : tensor<1x1x16x16xf32>
    %5 = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_already_inserted = true} ins(%2, %3, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%4 : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1]>>
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%5 : tensor<1x1x16x16xf32>) outs(%reinterpret_cast_2 : memref<16x16xf32, strided<[16, 1]>>)
    return
  }
  func.func @cbuf_filter_in_prune_mix_aiv(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg5: memref<?xf32> {tt.divisibility = 16 : i32}, %arg6: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[true, true, true, true, true, true, true, true, false, false, false]> : vector<11xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %c16 = arith.constant 16 : index
    hivm.hir.set_ctrl false at ctrl[60]
    hivm.hir.set_ctrl true at ctrl[48]
    %0 = arith.muli %arg8, %arg9 : i32
    %1 = arith.muli %0, %arg10 : i32
    annotation.mark %1 {logical_block_num} : i32
    %reinterpret_cast = memref.reinterpret_cast %arg6 to offset: [0], sizes: [32, 16], strides: [16, 1] : memref<?xf32> to memref<32x16xf32, strided<[16, 1]>>
    %alloc = memref.alloc() : memref<32x16xf32>
    hivm.hir.load ins(%reinterpret_cast : memref<32x16xf32, strided<[16, 1]>>) outs(%alloc : memref<32x16xf32>) eviction_policy = <EvictFirst> core_type = <VECTOR>
    %2 = bufferization.to_tensor %alloc restrict writable : memref<32x16xf32>
    %alloc_1 = memref.alloc() : memref<32x16xf32, #hivm.address_space<ub>>
    annotation.mark %alloc_1 {effects = ["write", "read"], hivm.multi_buffer = 2 : i32, hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<32x16xf32, #hivm.address_space<ub>>
    %memspacecast = memref.memory_space_cast %alloc_1 : memref<32x16xf32, #hivm.address_space<ub>> to memref<32x16xf32>
    %3 = bufferization.to_tensor %memspacecast restrict writable : memref<32x16xf32>
    %4 = tensor.empty() : tensor<32x16xf32>
    %5 = hivm.hir.vadd ins(%3, %2 : tensor<32x16xf32>, tensor<32x16xf32>) outs(%4 : tensor<32x16xf32>) -> tensor<32x16xf32>
    %alloc_2 = memref.alloc() : memref<32x16xf32, #hivm.address_space<cbuf>>
    annotation.mark %alloc_2 {effects = ["write", "read"], hivm.multi_buffer = 2 : i32, hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<32x16xf32, #hivm.address_space<cbuf>>
    %memspacecast_0 = memref.memory_space_cast %alloc_2 : memref<32x16xf32, #hivm.address_space<cbuf>> to memref<32x16xf32>
    hivm.hir.copy ins(%5 : tensor<32x16xf32>) outs(%memspacecast_0 : memref<32x16xf32>) {"inserted-copy"}
    %reinterpret_cast_0 = memref.reinterpret_cast %arg7 to offset: [0], sizes: [32, 16], strides: [16, 1] : memref<?xf32> to memref<32x16xf32, strided<[16, 1]>>
    hivm.hir.store ins(%5 : tensor<32x16xf32>) outs(%reinterpret_cast_0 : memref<32x16xf32, strided<[16, 1]>>)
    return
  }
}

// -----

// CHECK-LABEL:   func.func @indirect_load_dual_store_mix_aiv(
// CHECK:           scf.for
// CHECK:             hivm.hir.indirect_load ins(%{{.*}} : memref<?xf32>, %{{.*}} : tensor<8xi64>, %{{.*}} : tensor<8xi8>, %{{.*}} : tensor<8xf32>) outs(%{{.*}} : tensor<8xf32>) {hivm.vf_mode = #hivm.vf_mode<SIMT>}
// CHECK:             hivm.hir.indirect_load ins(%{{.*}} : memref<?xf32>, %{{.*}} : tensor<8xi64>, %{{.*}} : tensor<8xi8>, %{{.*}} : tensor<8xf32>) outs(%{{.*}} : tensor<8xf32>) {hivm.vf_mode = #hivm.vf_mode<SIMT>}
// CHECK:             hivm.hir.store ins(%{{.*}} : tensor<8xf32>) outs(%{{.*}} : memref<8xf32, strided<[1], offset: ?>>) {tiled_op}
// CHECK:             hivm.hir.store ins(%{{.*}} : tensor<8xf32>) outs(%{{.*}} : memref<8xf32, strided<[1], offset: ?>>) {tiled_op}
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
func.func @indirect_load_dual_store_mix_aiv(%arg0: memref<?xf32> {tt.divisibility = 16 : i32}, %arg1: memref<?xi64> {tt.divisibility = 16 : i32}, %arg2: memref<?xf32> {tt.divisibility = 16 : i32}, %arg3: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg5: i32, %arg6: i32, %arg7: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMT>, mix_mode = "mix", parallel_mode = "simd"} {
  %cst = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16_i64 = arith.constant 16 : i64
  %c16_i32 = arith.constant 16 : i32
  hivm.hir.set_ctrl false at ctrl[60]
  hivm.hir.set_ctrl true at ctrl[48]
  %0 = arith.muli %arg5, %arg6 : i32
  %1 = arith.muli %0, %arg7 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.remsi %3, %arg5 : i32
  %5 = arith.muli %4, %c16_i32 : i32
  %6 = arith.index_cast %5 : i32 to index
  %reinterpret_cast = memref.reinterpret_cast %arg1 to offset: [%6], sizes: [16], strides: [1] : memref<?xi64> to memref<16xi64, strided<[1], offset: ?>>
  %alloc = memref.alloc() : memref<16xi64>
  hivm.hir.load ins(%reinterpret_cast : memref<16xi64, strided<[1], offset: ?>>) outs(%alloc : memref<16xi64>)
  %7 = bufferization.to_tensor %alloc restrict writable : memref<16xi64>
  %8 = tensor.empty() : tensor<16xi1>
  %9 = hivm.hir.vcmp ins(%7, %c16_i64 : tensor<16xi64>, i64) outs(%8 : tensor<16xi1>) compare_mode = <lt> -> tensor<16xi1>
  %10 = tensor.empty() : tensor<16xi8>
  %11 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%9 : tensor<16xi1>) outs(%10 : tensor<16xi8>) -> tensor<16xi8>
  %12 = tensor.empty() : tensor<16xf32>
  %13 = hivm.hir.vbrc ins(%cst : f32) outs(%12 : tensor<16xf32>) -> tensor<16xf32>
  %14 = tensor.empty() : tensor<16xf32>
  %15 = hivm.hir.indirect_load ins(%arg0 : memref<?xf32>, %7 : tensor<16xi64>, %11 : tensor<16xi8>, %13 : tensor<16xf32>) outs(%14 : tensor<16xf32>) {hivm.vf_mode = #hivm.vf_mode<SIMT>} -> tensor<16xf32>
  %16 = tensor.empty() : tensor<16xf32>
  %17 = hivm.hir.indirect_load ins(%arg2 : memref<?xf32>, %7 : tensor<16xi64>, %11 : tensor<16xi8>, %13 : tensor<16xf32>) outs(%16 : tensor<16xf32>) {hivm.vf_mode = #hivm.vf_mode<SIMT>} -> tensor<16xf32>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [%6], sizes: [16], strides: [1] : memref<?xf32> to memref<16xf32, strided<[1], offset: ?>>
  %reinterpret_cast_1 = memref.reinterpret_cast %arg4 to offset: [%6], sizes: [16], strides: [1] : memref<?xf32> to memref<16xf32, strided<[1], offset: ?>>
  hivm.hir.store ins(%15 : tensor<16xf32>) outs(%reinterpret_cast_0 : memref<16xf32, strided<[1], offset: ?>>)
  hivm.hir.store ins(%17 : tensor<16xf32>) outs(%reinterpret_cast_1 : memref<16xf32, strided<[1], offset: ?>>)
  return
}

// -----

// Make sure store is guarded when CV Ratio is 0:1
// CHECK-LABEL:   func.func @store_with_static_mask_ratio_0_1(
// CHECK:           hivm.hir.vln ins(%{{.*}} : tensor<64xf32>)
// CHECK:           scf.if
// CHECK:             hivm.hir.store
// CHECK:           } {limit_sub_block_id0}
// CHECK-NOT:       map_for_to_forall
func.func @store_with_static_mask_ratio_0_1(%arg0: tensor<64xf32>, %arg1: memref<64xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.core_ratio = #hivm.core_ratio<0, 1>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %0 = tensor.empty() : tensor<64xf32>
  %1 = hivm.hir.vln ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
  %extracted_slice = tensor.extract_slice %1[0] [1] [1] : tensor<64xf32> to tensor<1xf32>
  %subview = memref.subview %arg1[0] [1] [1] : memref<64xf32> to memref<1xf32>
  hivm.hir.store ins(%extracted_slice : tensor<1xf32>) outs(%subview : memref<1xf32>)
  return
}

// -----

// CHECK-LABEL: func.func @diamond_broadcast_operand_order(
// CHECK:         scf.for
// CHECK:           hivm.hir.vmul ins(%{{.*}}, %{{.*}} : tensor<64x32xf32>, tensor<1x32xf32>)
// CHECK-SAME:        broadcast = [0] -> tensor<64x32xf32>
// CHECK:           memref.subview %{{.*}}[0, %{{.*}}] [64, 32] [1, 1]
// CHECK:           hivm.hir.store{{.*}} {tiled_op}
// CHECK:           hivm.hir.store{{.*}} {tiled_op}
// CHECK:           hivm.hir.store{{.*}} {tiled_op}
// CHECK:         } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  // expected-remark @+1{{Selected tiling dim might have broadcast two different axis. Automatically disables strict mode.}}
  func.func @diamond_broadcast_operand_order(
      %arg0: tensor<64x64xf32>,
      %arg1: tensor<64xf32>,
      %arg2: tensor<64xi32>,
      %arg3: memref<64x64xf32>,
      %arg4: memref<64xf32>,
      %arg5: memref<64x64xi32>)
      attributes {
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hivm.func_core_type = #hivm.func_core_type<AIV>,
        hivm.part_of_mix,
        mix_mode = "mix"
      } {
    %zero = arith.constant 0.000000e+00 : f32
    %int_empty = tensor.empty() : tensor<64x64xi32>
    %mask_empty = tensor.empty() : tensor<64x64xi1>
    %result_empty = tensor.empty() : tensor<64x64xf32>
    %column = tensor.expand_shape %arg2 [[0, 1]] output_shape [64, 1]
      : tensor<64xi32> into tensor<64x1xi32>
    %column_broadcast = hivm.hir.vbrc
      ins(%column : tensor<64x1xi32>)
      outs(%int_empty : tensor<64x64xi32>) broadcast_dims = [1]
      -> tensor<64x64xi32>
    %row = tensor.expand_shape %arg2 [[0, 1]] output_shape [1, 64]
      : tensor<64xi32> into tensor<1x64xi32>
    %row_broadcast = hivm.hir.vbrc
      ins(%row : tensor<1x64xi32>)
      outs(%int_empty : tensor<64x64xi32>) broadcast_dims = [0]
      -> tensor<64x64xi32>
    %mask = hivm.hir.vcmp
      ins(%column_broadcast, %row_broadcast
        : tensor<64x64xi32>, tensor<64x64xi32>)
      outs(%mask_empty : tensor<64x64xi1>) compare_mode = <gt>
      -> tensor<64x64xi1>
    %expanded = tensor.expand_shape %arg1 [[0, 1]] output_shape [1, 64]
      : tensor<64xf32> into tensor<1x64xf32>
    %product = hivm.hir.vmul
      ins(%arg0, %expanded : tensor<64x64xf32>, tensor<1x64xf32>)
      outs(%result_empty : tensor<64x64xf32>) broadcast = [0]
      -> tensor<64x64xf32>
    %result = hivm.hir.vsel
      ins(%mask, %product, %zero
        : tensor<64x64xi1>, tensor<64x64xf32>, f32)
      outs(%result_empty : tensor<64x64xf32>)
      -> tensor<64x64xf32>
    hivm.hir.store ins(%result : tensor<64x64xf32>)
      outs(%arg3 : memref<64x64xf32>)
    hivm.hir.store ins(%arg1 : tensor<64xf32>)
      outs(%arg4 : memref<64xf32>)
    hivm.hir.store ins(%row_broadcast : tensor<64x64xi32>)
      outs(%arg5 : memref<64x64xi32>)
    return
  }
}

// -----

// Candidate dimensions from both stores collapse into one group. Preserve all
// group members when selecting the tiling dimension despite the two-axis
// broadcast constraint.
// CHECK-LABEL: func.func @broadcast_merged_candidate_groups(
// CHECK:       scf.for
// CHECK:         hivm.hir.vsub {{.*}} broadcast = [0, 1] -> tensor<32x64xf32>
// CHECK:         hivm.hir.store {{.*}} {tiled_op}
// CHECK:         hivm.hir.store {{.*}} {tiled_op}
// CHECK:       } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
// expected-remark @+1{{Selected tiling dim might have broadcast two different axis. Automatically disables strict mode.}}
func.func @broadcast_merged_candidate_groups(
    %arg0: tensor<1x64xf32>,
    %arg1: tensor<64x128xf32>,
    %arg2: memref<64x64xf32>,
    %arg3: memref<64x128xf32>) attributes {
      hacc.function_kind = #hacc.function_kind<DEVICE>,
      hivm.func_core_type = #hivm.func_core_type<AIV>,
      hivm.part_of_mix,
      mix_mode = "mix"
    } {
  %0 = tensor.collapse_shape %arg0 [[0, 1]] : tensor<1x64xf32> into tensor<64xf32>
  %expanded = tensor.expand_shape %0 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
  %1 = tensor.empty() : tensor<64x128xf32>
  %2 = hivm.hir.vmul ins(%arg1, %expanded : tensor<64x128xf32>, tensor<64x1xf32>) outs(%1 : tensor<64x128xf32>) broadcast = [1] -> tensor<64x128xf32>
  %expanded_0 = tensor.expand_shape %arg0 [[0], [1, 2]] output_shape [1, 64, 1] : tensor<1x64xf32> into tensor<1x64x1xf32>
  %collapsed = tensor.collapse_shape %expanded_0 [[0, 1], [2]] : tensor<1x64x1xf32> into tensor<64x1xf32>
  %3 = tensor.empty() : tensor<64x64xf32>
  %4 = hivm.hir.vsub ins(%collapsed, %arg0 : tensor<64x1xf32>, tensor<1x64xf32>) outs(%3 : tensor<64x64xf32>) broadcast = [0, 1] -> tensor<64x64xf32>
  hivm.hir.store ins(%4 : tensor<64x64xf32>) outs(%arg2 : memref<64x64xf32>)
  hivm.hir.store ins(%2 : tensor<64x128xf32>) outs(%arg3 : memref<64x128xf32>)
  return
}

// -----

// Reproducer for stale DimensionAnalyzer entries when TileAndSliceReduceOp
// rewrites vreduce ops during greedy pattern application.
//
// CHECK-LABEL: func.func @reduce_retile_mix_aiv
// CHECK: hivm.hir.vreduce {tiled_op}
// CHECK: map_for_to_forall

#map = affine_map<()[s0, s1] -> (s0 + s1 * 32)>
#map1 = affine_map<()[s0, s1] -> (s0 - s1)>
#map2 = affine_map<()[s0, s1] -> (s0 + s1 * 2048)>
#map3 = affine_map<()[s0, s1] -> ((s0 - s1) ceildiv 16)>
#map4 = affine_map<()[s0] -> (s0 floordiv 16)>
#map5 = affine_map<()[s0] -> (s0 mod 16)>
#map6 = affine_map<()[s0, s1] -> (s0 + s1 * 4096)>
#map7 = affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 4096)>
#map8 = affine_map<()[s0, s1, s2] -> (s0 - s2 - s1 floordiv 4096)>
#map9 = affine_map<()[s0] -> (-s0 + (s0 floordiv 4096) * 4096 + 128)>
#map10 = affine_map<()[s0, s1] -> (s0 + s1)>
#map11 = affine_map<()[s0] -> (s0 + 16)>
#map12 = affine_map<(d0) -> (d0 floordiv 16)>
#map13 = affine_map<(d0) -> (d0 mod 16)>
#map14 = affine_map<()[s0, s1] -> (s0 + s1 * 128)>
#map15 = affine_map<()[s0] -> (-s0 + 128)>
#map16 = affine_map<()[s0] -> (s0 + 64)>
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 32 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 32 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 64 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950DT_9582">, hivm.module_core_type = #hivm.module_core_type<MIX>, ssbuffer.insertionOptimization} {
  // expected-remark @+1{{Selected tiling dim might have broadcast two different axis. Automatically disables strict mode.}}
  func.func @reduce_retile_mix_aiv(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg8: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg9: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg10: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg11: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg12: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg13: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg14: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg15: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg16: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg17: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg18: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg19: f32, %arg20: i32, %arg21: i32, %arg22: i32, %arg23: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, false, false, false, false, false]> : vector<24xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %c32_i32 = arith.constant 32 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant -1.000000e+00 : f32
    %cst_0 = arith.constant -1.000000e+00 : f16
    %cst_1 = arith.constant 0.693147182 : f32
    %c1 = arith.constant 1 : index
    %cst_2 = arith.constant 1.000000e+00 : f32
    %c16 = arith.constant 16 : index
    %c128 = arith.constant 128 : index
    %c0 = arith.constant 0 : index
    %c8_i32 = arith.constant 8 : i32
    %c63_i32 = arith.constant 63 : i32
    %c16384_i64 = arith.constant 16384 : i64
    %cst_3 = arith.constant 0.000000e+00 : f16
    %cst_4 = arith.constant 0.000000e+00 : f32
    %c4096_i64 = arith.constant 4096 : i64
    %c16_i32 = arith.constant 16 : i32
    %c0_i32 = arith.constant 0 : i32
    %c64_i64 = arith.constant 64 : i64
    %c128_i64 = arith.constant 128 : i64
    %c32_i64 = arith.constant 32 : i64
    %c64 = arith.constant 64 : index
    %c64_i32 = arith.constant 64 : i32
    %c8 = arith.constant 8 : index
    hivm.hir.anchor {id = 0 : i64}
    %0 = arith.muli %arg21, %arg22 : i32
    %1 = arith.muli %0, %arg23 : i32
    annotation.mark %1 {logical_block_num} : i32
    %2 = hivm.hir.get_block_idx -> i64
    %3 = arith.trunci %2 : i64 to i32
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 1
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 2
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 4
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 5
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 6
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 7
    hivm.hir.anchor {id = 1 : i64}
    scf.for %arg24 = %3 to %1 step %c32_i32  : i32 {
      hivm.hir.anchor {id = 2 : i64}
      hivm.hir.set_ctrl false at ctrl[60]
      hivm.hir.set_ctrl true at ctrl[48]
      %4 = arith.remsi %arg24, %arg21 : i32
      %5 = arith.divsi %arg24, %arg21 : i32
      %6 = arith.remsi %5, %arg22 : i32
      %7 = tensor.empty() : tensor<64x16xf32>
      hivm.hir.anchor {id = 3 : i64}
      %8 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_4 : f32) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
      hivm.hir.anchor {id = 4 : i64}
      %9 = tensor.empty() : tensor<64x64xf32>
      %10 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_4 : f32) outs(%9 : tensor<64x64xf32>) -> tensor<64x64xf32>
      hivm.hir.anchor {id = 5 : i64}
      %11 = tensor.empty() : tensor<16xf32>
      %12 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_4 : f32) outs(%11 : tensor<16xf32>) -> tensor<16xf32>
      hivm.hir.anchor {id = 6 : i64}
      %13 = tensor.empty() : tensor<64xf32>
      %14 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_4 : f32) outs(%13 : tensor<64xf32>) -> tensor<64xf32>
      hivm.hir.anchor {id = 7 : i64}
      %15 = arith.divsi %6, %c32_i32 : i32
      %16 = arith.remsi %6, %c32_i32 : i32
      %17 = arith.addi %arg20, %c63_i32 : i32
      %18 = arith.divsi %17, %c64_i32 : i32
      %19 = arith.muli %15, %18 : i32
      %20 = arith.addi %19, %4 : i32
      %21 = arith.extsi %20 : i32 to i64
      %22 = arith.muli %15, %arg20 : i32
      %23 = arith.extsi %22 : i32 to i64
      %24 = arith.muli %4, %c64_i32 : i32
      %25 = tensor.empty() : tensor<64xi32>
      %26 = hivm.hir.varange offset[%c0] strides[%c1] outs(%25 : tensor<64xi32>) -> tensor<64xi32>
      hivm.hir.anchor {id = 8 : i64}
      %27 = hivm.hir.vadd ins(%26, %24 : tensor<64xi32>, i32) outs(%25 : tensor<64xi32>) -> tensor<64xi32>
      hivm.hir.anchor {id = 9 : i64}
      %28 = tensor.empty() : tensor<64xi1>
      %29 = hivm.hir.vcmp ins(%27, %arg20 : tensor<64xi32>, i32) outs(%28 : tensor<64xi1>) compare_mode = <lt> -> tensor<64xi1>
      hivm.hir.anchor {id = 10 : i64}
      %30 = arith.addi %24, %c64_i32 : i32
      %31 = arith.minsi %arg20, %30 : i32
      %32 = arith.subi %31, %c1_i32 : i32
      %33 = hivm.hir.vcmp ins(%27, %32 : tensor<64xi32>, i32) outs(%28 : tensor<64xi1>) -> tensor<64xi1>
      hivm.hir.anchor {id = 11 : i64}
      %34 = arith.muli %23, %c32_i64 : i64
      %35 = arith.extsi %16 : i32 to i64
      %36 = arith.addi %34, %35 : i64
      %37 = arith.muli %36, %c128_i64 : i64
      %38 = arith.index_cast %37 : i64 to index
      %39 = arith.index_cast %36 : i64 to index
      %40 = arith.muli %36, %c64_i64 : i64
      %41 = arith.index_cast %40 : i64 to index
      %42 = arith.muli %21, %c32_i64 : i64
      %43 = arith.addi %42, %35 : i64
      %44 = arith.muli %43, %c16384_i64 : i64
      %45 = arith.index_cast %44 : i64 to index
      %46 = arith.maxsi %24, %c0_i32 : i32
      %47 = arith.index_cast %46 : i32 to index
      %48 = affine.apply #map()[%39, %47]
      %49 = arith.index_cast %arg20 : i32 to index
      %reinterpret_cast = memref.reinterpret_cast %arg7 to offset: [%48], sizes: [64], strides: [32] : memref<?xf32> to memref<64xf32, strided<[32], offset: ?>>
      %alloc = memref.alloc() : memref<64xf32>
      %50 = affine.apply #map1()[%49, %47]
      %51 = arith.maxsi %50, %c0 : index
      %52 = arith.minsi %51, %c64 : index
      %53 = arith.subi %c0_i32, %24 : i32
      %54 = arith.maxsi %53, %c0_i32 : i32
      %55 = arith.index_cast %54 : i32 to index
      %56 = arith.minsi %55, %52 : index
      %57 = affine.apply #map1()[%52, %56]
      %58 = arith.cmpi slt, %57, %c64 : index
      %subview = memref.subview %reinterpret_cast[0] [%57] [1] : memref<64xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[32], offset: ?>>
      %subview_5 = memref.subview %alloc[%56] [%57] [1] : memref<64xf32> to memref<?xf32, strided<[1], offset: ?>>
      %59 = arith.remui %56, %c8 : index
      hivm.hir.anchor {id = 12 : i64}
      hivm.hir.load ins(%subview : memref<?xf32, strided<[32], offset: ?>>) outs(%subview_5 : memref<?xf32, strided<[1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst_4 : f32 left_padding_num = %59 : index init_out_buffer = true init_condition = %58 : i1 eviction_policy = <EvictFirst> core_type = <VECTOR>
      hivm.hir.anchor {id = 13 : i64}
      %60 = bufferization.to_tensor %alloc restrict writable : memref<64xf32>
      %61 = affine.apply #map2()[%41, %47]
      hivm.hir.anchor {id = 14 : i64}
      hivm.hir.anchor {id = 15 : i64}
      %62 = arith.extsi %32 : i32 to i64
      %63 = arith.muli %62, %c4096_i64 : i64
      %64 = arith.addi %37, %63 : i64
      %65 = affine.apply #map6()[%38, %47]
      %expanded = tensor.expand_shape %60 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
      %expanded_6 = tensor.expand_shape %33 [[0, 1]] output_shape [64, 1] : tensor<64xi1> into tensor<64x1xi1>
      %66 = tensor.empty() : tensor<64x1xf32>
      hivm.hir.anchor {id = 16 : i64}
      %67 = hivm.hir.vsel ins(%expanded_6, %cst_2, %cst_4 : tensor<64x1xi1>, f32, f32) outs(%66 : tensor<64x1xf32>) -> tensor<64x1xf32>
      hivm.hir.anchor {id = 17 : i64}
      %68:2 = scf.for %arg25 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg26 = %10, %arg27 = %14) -> (tensor<64x64xf32>, tensor<64xf32>)  : i32 {
        hivm.hir.anchor {id = 18 : i64}
        %alloc_28 = memref.alloc() : memref<64x64xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_28 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<64x64xf32, #hivm.address_space<ub>>
        %93 = arith.muli %arg25, %c16_i32 : i32
        %94 = arith.maxsi %93, %c0_i32 : i32
        %95 = arith.index_cast %94 : i32 to index
        %96 = affine.apply #map7()[%95, %38, %47]
        %reinterpret_cast_29 = memref.reinterpret_cast %arg3 to offset: [%96], sizes: [64, 16], strides: [4096, 1] : memref<?xf16> to memref<64x16xf16, strided<[4096, 1], offset: ?>>
        %reinterpret_cast_30 = memref.reinterpret_cast %arg6 to offset: [%96], sizes: [64, 16], strides: [4096, 1] : memref<?xf32> to memref<64x16xf32, strided<[4096, 1], offset: ?>>
        %alloc_31 = memref.alloc() : memref<64x16xf16>
        %97 = affine.apply #map8()[%49, %95, %47]
        %98 = arith.maxsi %97, %c0 : index
        %99 = arith.minsi %98, %c64 : index
        %100 = affine.apply #map9()[%95]
        %101 = arith.maxsi %100, %c0 : index
        %102 = arith.minsi %101, %c16 : index
        %103 = arith.minsi %55, %99 : index
        %104 = affine.apply #map1()[%99, %103]
        %105 = arith.subi %c0_i32, %93 : i32
        %106 = arith.maxsi %105, %c0_i32 : i32
        %107 = arith.index_cast %106 : i32 to index
        %108 = arith.minsi %107, %102 : index
        %109 = affine.apply #map1()[%102, %108]
        %110 = arith.cmpi slt, %104, %c64 : index
        %111 = arith.cmpi slt, %109, %c16 : index
        %112 = arith.ori %110, %111 : i1
        %subview_32 = memref.subview %reinterpret_cast_29[0, 0] [%104, %109] [1, 1] : memref<64x16xf16, strided<[4096, 1], offset: ?>> to memref<?x?xf16, strided<[4096, 1], offset: ?>>
        %subview_33 = memref.subview %alloc_31[%103, %108] [%104, %109] [1, 1] : memref<64x16xf16> to memref<?x?xf16, strided<[16, 1], offset: ?>>
        %113 = arith.remui %108, %c16 : index
        hivm.hir.anchor {id = 19 : i64}
        hivm.hir.load ins(%subview_32 : memref<?x?xf16, strided<[4096, 1], offset: ?>>) outs(%subview_33 : memref<?x?xf16, strided<[16, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst_3 : f16 left_padding_num = %113 : index init_out_buffer = true init_condition = %112 : i1 eviction_policy = <EvictFirst> core_type = <VECTOR>
        hivm.hir.anchor {id = 20 : i64}
        %114 = bufferization.to_tensor %alloc_31 restrict writable : memref<64x16xf16>
        %alloc_34 = memref.alloc() : memref<64x16xf32>
        %subview_35 = memref.subview %reinterpret_cast_30[0, 0] [%104, %109] [1, 1] : memref<64x16xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        %subview_36 = memref.subview %alloc_34[%103, %108] [%104, %109] [1, 1] : memref<64x16xf32> to memref<?x?xf32, strided<[16, 1], offset: ?>>
        %115 = arith.remui %108, %c8 : index
        hivm.hir.anchor {id = 21 : i64}
        hivm.hir.load ins(%subview_35 : memref<?x?xf32, strided<[4096, 1], offset: ?>>) outs(%subview_36 : memref<?x?xf32, strided<[16, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst_4 : f32 left_padding_num = %115 : index init_out_buffer = true init_condition = %112 : i1 eviction_policy = <EvictFirst> core_type = <VECTOR>
        hivm.hir.anchor {id = 22 : i64}
        %116 = bufferization.to_tensor %alloc_34 restrict writable : memref<64x16xf32>
        %117 = arith.index_cast %64 : i64 to index
        %118 = arith.index_cast %93 : i32 to index
        %119 = affine.apply #map10()[%117, %118]
        %reinterpret_cast_37 = memref.reinterpret_cast %arg6 to offset: [%119], sizes: [16], strides: [1] : memref<?xf32> to memref<16xf32, strided<[1], offset: ?>>
        %alloc_38 = memref.alloc() : memref<16xf32>
        %120 = affine.apply #map11()[%118]
        %121 = arith.maxsi %118, %c128 : index
        %122 = arith.minsi %120, %121 : index
        %123 = affine.apply #map1()[%122, %118]
        %124 = arith.cmpi slt, %123, %c16 : index
        %subview_39 = memref.subview %reinterpret_cast_37[0] [%123] [1] : memref<16xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
        %subview_40 = memref.subview %alloc_38[0] [%123] [1] : memref<16xf32> to memref<?xf32, strided<[1]>>
        hivm.hir.anchor {id = 23 : i64}
        hivm.hir.load ins(%subview_39 : memref<?xf32, strided<[1], offset: ?>>) outs(%subview_40 : memref<?xf32, strided<[1]>>) pad_mode = <PadValue> pad_value = %cst_4 : f32 init_out_buffer = true init_condition = %124 : i1 eviction_policy = <EvictFirst> core_type = <VECTOR>
        hivm.hir.anchor {id = 24 : i64}
        %125 = bufferization.to_tensor %alloc_38 restrict writable : memref<16xf32>
        hivm.hir.anchor {id = 25 : i64}
        hivm.hir.anchor {id = 26 : i64}
        hivm.hir.anchor {id = 27 : i64}
        hivm.hir.anchor {id = 28 : i64}
        %126 = affine.apply #map14()[%45, %95]
        %reinterpret_cast_41 = memref.reinterpret_cast %arg9 to offset: [%126], sizes: [16, 128], strides: [128, 1] : memref<?xf16> to memref<16x128xf16, strided<[128, 1], offset: ?>>
        %alloc_42 = memref.alloc() : memref<16x128xf16>
        %127 = affine.apply #map15()[%95]
        %128 = arith.maxsi %127, %c0 : index
        %129 = arith.minsi %128, %c16 : index
        %130 = arith.minsi %107, %129 : index
        %131 = affine.apply #map1()[%129, %130]
        %132 = arith.cmpi slt, %131, %c16 : index
        %subview_43 = memref.subview %reinterpret_cast_41[0, 0] [%131, 128] [1, 1] : memref<16x128xf16, strided<[128, 1], offset: ?>> to memref<?x128xf16, strided<[128, 1], offset: ?>>
        %subview_44 = memref.subview %alloc_42[%130, 0] [%131, 128] [1, 1] : memref<16x128xf16> to memref<?x128xf16, strided<[128, 1], offset: ?>>
        hivm.hir.anchor {id = 29 : i64}
        hivm.hir.anchor {id = 30 : i64}
        hivm.hir.anchor {id = 31 : i64}
        hivm.hir.load ins(%subview_43 : memref<?x128xf16, strided<[128, 1], offset: ?>>) outs(%subview_44 : memref<?x128xf16, strided<[128, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst_3 : f16 init_out_buffer = true init_condition = %132 : i1 eviction_policy = <EvictFirst> core_type = <VECTOR>
        hivm.hir.anchor {id = 32 : i64}
        %133 = bufferization.to_tensor %alloc_42 restrict writable : memref<16x128xf16>
        %134 = tensor.empty() : tensor<128x16xf16>
        hivm.hir.anchor {id = 33 : i64}
        %135 = hivm.hir.vtranspose ins(%133 : tensor<16x128xf16>) outs(%134 : tensor<128x16xf16>) permutation = [1, 0] -> tensor<128x16xf16>
        hivm.hir.anchor {id = 34 : i64}
        %reinterpret_cast_45 = memref.reinterpret_cast %arg11 to offset: [%126], sizes: [16, 128], strides: [128, 1] : memref<?xf16> to memref<16x128xf16, strided<[128, 1], offset: ?>>
        %alloc_46 = memref.alloc() : memref<16x128xf16>
        %subview_47 = memref.subview %reinterpret_cast_45[0, 0] [%131, 128] [1, 1] : memref<16x128xf16, strided<[128, 1], offset: ?>> to memref<?x128xf16, strided<[128, 1], offset: ?>>
        %subview_48 = memref.subview %alloc_46[%130, 0] [%131, 128] [1, 1] : memref<16x128xf16> to memref<?x128xf16, strided<[128, 1], offset: ?>>
        hivm.hir.anchor {id = 35 : i64}
        hivm.hir.anchor {id = 36 : i64}
        hivm.hir.anchor {id = 37 : i64}
        hivm.hir.load ins(%subview_47 : memref<?x128xf16, strided<[128, 1], offset: ?>>) outs(%subview_48 : memref<?x128xf16, strided<[128, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst_3 : f16 init_out_buffer = true init_condition = %132 : i1 eviction_policy = <EvictFirst> core_type = <VECTOR>
        hivm.hir.anchor {id = 38 : i64}
        %136 = bufferization.to_tensor %alloc_46 restrict writable : memref<16x128xf16>
        hivm.hir.anchor {id = 39 : i64}
        %137 = hivm.hir.vtranspose ins(%136 : tensor<16x128xf16>) outs(%134 : tensor<128x16xf16>) permutation = [1, 0] -> tensor<128x16xf16>
        hivm.hir.anchor {id = 40 : i64}
        hivm.hir.anchor {id = 41 : i64}
        hivm.hir.anchor {id = 42 : i64}
        hivm.hir.anchor {id = 43 : i64}
        %138 = hivm.hir.vmul ins(%135, %137 : tensor<128x16xf16>, tensor<128x16xf16>) outs(%134 : tensor<128x16xf16>) -> tensor<128x16xf16>
        hivm.hir.anchor {id = 44 : i64}
        %139 = tensor.empty() : tensor<128x16xf32>
        %140 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%138 : tensor<128x16xf16>) outs(%139 : tensor<128x16xf32>) -> tensor<128x16xf32>
        hivm.hir.anchor {id = 45 : i64}
        %expanded_49 = tensor.expand_shape %12 [[0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
        %141 = hivm.hir.vreduce <sum> ins(%140 : tensor<128x16xf32>) outs(%expanded_49 : tensor<1x16xf32>) reduce_dims = [0] -> tensor<1x16xf32>
        hivm.hir.anchor {id = 46 : i64}
        %collapsed = tensor.collapse_shape %141 [[0, 1]] : tensor<1x16xf32> into tensor<16xf32>
        %142 = tensor.empty() : tensor<16xf16>
        %143 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%collapsed : tensor<16xf32>) outs(%142 : tensor<16xf16>) -> tensor<16xf16>
        hivm.hir.anchor {id = 47 : i64}
        %144 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%143 : tensor<16xf16>) outs(%11 : tensor<16xf32>) -> tensor<16xf32>
        hivm.hir.anchor {id = 48 : i64}
        hivm.hir.anchor {id = 49 : i64}
        %alloc_50 = memref.alloc() : memref<64x16xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_50 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<64x16xf32, #hivm.address_space<ub>>
        %memspacecast_51 = memref.memory_space_cast %alloc_50 : memref<64x16xf32, #hivm.address_space<ub>> to memref<64x16xf32>
        %145 = bufferization.to_tensor %memspacecast_51 restrict writable : memref<64x16xf32>
        hivm.hir.anchor {id = 50 : i64}
        hivm.hir.anchor {id = 51 : i64}
        hivm.hir.anchor {id = 52 : i64}
        %alloc_52 = memref.alloc() : memref<64x16xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_52 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<64x16xf32, #hivm.address_space<ub>>
        %memspacecast_53 = memref.memory_space_cast %alloc_52 : memref<64x16xf32, #hivm.address_space<ub>> to memref<64x16xf32>
        %146 = bufferization.to_tensor %memspacecast_53 restrict writable : memref<64x16xf32>
        hivm.hir.anchor {id = 53 : i64}
        hivm.hir.anchor {id = 54 : i64}
        hivm.hir.anchor {id = 55 : i64}
        %147 = arith.cmpi eq, %arg25, %c0_i32 : i32
        %alloca = memref.alloca() {normalize_matmul_counter = 0 : i32} : memref<i32>
        hivm.hir.anchor {id = 56 : i64}
        memref.store %c0_i32, %alloca[] : memref<i32>
        hivm.hir.anchor {id = 57 : i64}
        %148:2 = scf.if %147 -> (tensor<64x64xf32>, tensor<64xf32>) {
          hivm.hir.anchor {id = 58 : i64}
          %reinterpret_cast_89 = memref.reinterpret_cast %arg4 to offset: [%65], sizes: [64, 128], strides: [4096, 1] : memref<?xf16> to memref<64x128xf16, strided<[4096, 1], offset: ?>>
          %reinterpret_cast_90 = memref.reinterpret_cast %arg15 to offset: [%65], sizes: [64, 128], strides: [4096, 1] : memref<?xf16> to memref<64x128xf16, strided<[4096, 1], offset: ?>>
          %alloc_91 = memref.alloc() : memref<64x128xf16>
          %subview_92 = memref.subview %reinterpret_cast_89[0, 0] [%57, 128] [1, 1] : memref<64x128xf16, strided<[4096, 1], offset: ?>> to memref<?x128xf16, strided<[4096, 1], offset: ?>>
          %subview_93 = memref.subview %alloc_91[%56, 0] [%57, 128] [1, 1] : memref<64x128xf16> to memref<?x128xf16, strided<[128, 1], offset: ?>>
          hivm.hir.anchor {id = 59 : i64}
          hivm.hir.anchor {id = 60 : i64}
          hivm.hir.anchor {id = 61 : i64}
          hivm.hir.load ins(%subview_92 : memref<?x128xf16, strided<[4096, 1], offset: ?>>) outs(%subview_93 : memref<?x128xf16, strided<[128, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst_3 : f16 init_out_buffer = true init_condition = %58 : i1 eviction_policy = <EvictFirst> core_type = <VECTOR>
          hivm.hir.anchor {id = 62 : i64}
          %198 = bufferization.to_tensor %alloc_91 restrict writable : memref<64x128xf16>
          hivm.hir.anchor {id = 63 : i64}
          %199 = memref.load %alloca[] : memref<i32>
          hivm.hir.anchor {id = 64 : i64}
          hivm.hir.anchor {id = 65 : i64}
          %memspacecast_94 = memref.memory_space_cast %alloc_28 : memref<64x64xf32, #hivm.address_space<ub>> to memref<64x64xf32>
          %200 = bufferization.to_tensor %memspacecast_94 restrict writable : memref<64x64xf32>
          hivm.hir.anchor {id = 66 : i64}
          hivm.hir.anchor {id = 67 : i64}
          %201 = arith.addi %199, %c1_i32 : i32
          memref.store %201, %alloca[] : memref<i32>
          hivm.hir.anchor {id = 68 : i64}
          hivm.hir.anchor {id = 69 : i64}
          %alloc_95 = memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
          annotation.mark %alloc_95 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<64x128xf32, #hivm.address_space<ub>>
          %memspacecast_96 = memref.memory_space_cast %alloc_95 : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
          %202 = bufferization.to_tensor %memspacecast_96 restrict writable : memref<64x128xf32>
          hivm.hir.anchor {id = 70 : i64}
          hivm.hir.anchor {id = 71 : i64}
          %203 = tensor.empty() : tensor<64x128xf32>
          hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 3
          %204 = hivm.hir.vmul ins(%202, %expanded : tensor<64x128xf32>, tensor<64x1xf32>) outs(%203 : tensor<64x128xf32>) broadcast = [1] -> tensor<64x128xf32>
          hivm.hir.anchor {id = 72 : i64}
          %205 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%198 : tensor<64x128xf16>) outs(%203 : tensor<64x128xf32>) -> tensor<64x128xf32>
          hivm.hir.anchor {id = 73 : i64}
          %206 = hivm.hir.vmul ins(%202, %205 : tensor<64x128xf32>, tensor<64x128xf32>) outs(%203 : tensor<64x128xf32>) -> tensor<64x128xf32>
          hivm.hir.anchor {id = 74 : i64}
          %expanded_97 = tensor.expand_shape %14 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
          %207 = hivm.hir.vreduce <sum> ins(%206 : tensor<64x128xf32>) outs(%expanded_97 : tensor<64x1xf32>) reduce_dims = [1] -> tensor<64x1xf32>
          hivm.hir.anchor {id = 75 : i64}
          %collapsed_98 = tensor.collapse_shape %207 [[0, 1]] : tensor<64x1xf32> into tensor<64xf32>
          %208 = tensor.empty() : tensor<64x128xf16>
          %209 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%204 : tensor<64x128xf32>) outs(%208 : tensor<64x128xf16>) -> tensor<64x128xf16>
          hivm.hir.anchor {id = 76 : i64}
          %extracted_slice_99 = tensor.extract_slice %209[%56, 0] [%57, 128] [1, 1] : tensor<64x128xf16> to tensor<?x128xf16>
          hivm.hir.anchor {id = 77 : i64}
          %subview_100 = memref.subview %reinterpret_cast_90[0, 0] [%57, 128] [1, 1] : memref<64x128xf16, strided<[4096, 1], offset: ?>> to memref<?x128xf16, strided<[4096, 1], offset: ?>>
          hivm.hir.store ins(%extracted_slice_99 : tensor<?x128xf16>) outs(%subview_100 : memref<?x128xf16, strided<[4096, 1], offset: ?>>)
          hivm.hir.anchor {id = 78 : i64}
          scf.yield %200, %collapsed_98 : tensor<64x64xf32>, tensor<64xf32>
        } else {
          hivm.hir.anchor {id = 79 : i64}
          scf.yield %arg26, %14 : tensor<64x64xf32>, tensor<64xf32>
        } {may_not_exec, normalized_in_L0C = [0 : i32]}
        hivm.hir.anchor {id = 80 : i64}
        %149 = memref.load %alloca[] : memref<i32>
        hivm.hir.anchor {id = 81 : i64}
        %150 = arith.cmpi eq, %149, %c0_i32 : i32
        %151 = scf.if %150 -> (tensor<64x64xf32>) {
          hivm.hir.anchor {id = 82 : i64}
          scf.yield %arg26 : tensor<64x64xf32>
        } else {
          hivm.hir.anchor {id = 83 : i64}
          %198 = hivm.hir.vadd ins(%arg26, %148#0 : tensor<64x64xf32>, tensor<64x64xf32>) outs(%9 : tensor<64x64xf32>) -> tensor<64x64xf32>
          hivm.hir.anchor {id = 84 : i64}
          scf.yield %198 : tensor<64x64xf32>
        }
        hivm.hir.anchor {id = 85 : i64}
        %152 = hivm.hir.vadd ins(%arg27, %148#1 : tensor<64xf32>, tensor<64xf32>) outs(%13 : tensor<64xf32>) -> tensor<64xf32>
        hivm.hir.anchor {id = 86 : i64}
        %153 = hivm.hir.vmul ins(%116, %cst_1 : tensor<64x16xf32>, f32) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 87 : i64}
        %154 = hivm.hir.vexp ins(%153 : tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 88 : i64}
        %155 = hivm.hir.vmul ins(%154, %expanded : tensor<64x16xf32>, tensor<64x1xf32>) outs(%7 : tensor<64x16xf32>) broadcast = [1] -> tensor<64x16xf32>
        hivm.hir.anchor {id = 89 : i64}
        %156 = hivm.hir.vmul ins(%125, %cst_1 : tensor<16xf32>, f32) outs(%11 : tensor<16xf32>) -> tensor<16xf32>
        hivm.hir.anchor {id = 90 : i64}
        %157 = hivm.hir.vexp ins(%156 : tensor<16xf32>) outs(%11 : tensor<16xf32>) -> tensor<16xf32>
        hivm.hir.anchor {id = 91 : i64}
        %158 = hivm.hir.vmul ins(%144, %157 : tensor<16xf32>, tensor<16xf32>) outs(%11 : tensor<16xf32>) -> tensor<16xf32>
        hivm.hir.anchor {id = 92 : i64}
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %159 = hivm.hir.vmul ins(%145, %154 : tensor<64x16xf32>, tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 93 : i64}
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 5
        %160 = hivm.hir.vmul ins(%159, %arg19 : tensor<64x16xf32>, f32) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 94 : i64}
        %expanded_54 = tensor.expand_shape %125 [[0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
        %161 = hivm.hir.vsub ins(%expanded_54, %116 : tensor<1x16xf32>, tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) broadcast = [0] -> tensor<64x16xf32>
        hivm.hir.anchor {id = 95 : i64}
        %162 = hivm.hir.vmul ins(%161, %cst_1 : tensor<64x16xf32>, f32) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 96 : i64}
        %163 = hivm.hir.vexp ins(%162 : tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 97 : i64}
        %164 = arith.index_cast %24 : i32 to index
        %165 = affine.apply #map16()[%164]
        %166 = arith.maxsi %164, %49 : index
        %167 = arith.minsi %165, %166 : index
        %168 = affine.apply #map1()[%167, %164]
        %extracted_slice_55 = tensor.extract_slice %163[0, 0] [%168, 16] [1, 1] : tensor<64x16xf32> to tensor<?x16xf32>
        hivm.hir.anchor {id = 98 : i64}
        %inserted_slice = tensor.insert_slice %extracted_slice_55 into %8[0, 0] [%168, 16] [1, 1] : tensor<?x16xf32> into tensor<64x16xf32>
        hivm.hir.anchor {id = 99 : i64}
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %169 = hivm.hir.vmul ins(%146, %inserted_slice : tensor<64x16xf32>, tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 100 : i64}
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 4
        %170 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%114 : tensor<64x16xf16>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 101 : i64}
        %171 = hivm.hir.vmul ins(%170, %154 : tensor<64x16xf32>, tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 102 : i64}
        %alloc_56 = memref.alloc() : memref<64x16xf16, #hivm.address_space<ub>>
        annotation.mark %alloc_56 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<64x16xf16, #hivm.address_space<ub>>
        %memspacecast_57 = memref.memory_space_cast %alloc_56 : memref<64x16xf16, #hivm.address_space<ub>> to memref<64x16xf16>
        %172 = bufferization.to_tensor %memspacecast_57 restrict writable : memref<64x16xf16>
        hivm.hir.anchor {id = 103 : i64}
        hivm.hir.anchor {id = 104 : i64}
        %173 = tensor.empty() : tensor<64x16xf16>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %174 = hivm.hir.vmul ins(%172, %cst_0 : tensor<64x16xf16>, f16) outs(%173 : tensor<64x16xf16>) -> tensor<64x16xf16>
        hivm.hir.anchor {id = 105 : i64}
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 3
        %175 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%171 : tensor<64x16xf32>) outs(%173 : tensor<64x16xf16>) -> tensor<64x16xf16>
        hivm.hir.anchor {id = 106 : i64}
        %expanded_58 = tensor.expand_shape %175 [[0], [1, 2]] output_shape [64, 1, 16] : tensor<64x16xf16> into tensor<64x1x16xf16>
        %176 = tensor.empty() : tensor<1x64x16xf16>
        %177 = hivm.hir.vtranspose ins(%expanded_58 : tensor<64x1x16xf16>) outs(%176 : tensor<1x64x16xf16>) permutation = [1, 0, 2] -> tensor<1x64x16xf16>
        hivm.hir.anchor {id = 107 : i64}
        %expanded_59 = tensor.expand_shape %177 [[0], [1, 2], [3]] output_shape [1, 4, 16, 16] : tensor<1x64x16xf16> into tensor<1x4x16x16xf16>
        %alloc_60 = memref.alloc() : memref<1x4x16x16xf16, #hivm.address_space<cbuf>>
        annotation.mark %alloc_60 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<5>} : memref<1x4x16x16xf16, #hivm.address_space<cbuf>>
        %memspacecast_61 = memref.memory_space_cast %alloc_60 : memref<1x4x16x16xf16, #hivm.address_space<cbuf>> to memref<1x4x16x16xf16>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
        hivm.hir.anchor {id = 108 : i64}
        hivm.hir.copy ins(%expanded_59 : tensor<1x4x16x16xf16>) outs(%memspacecast_61 : memref<1x4x16x16xf16>) {"hivm.inserted-copy"}
        hivm.hir.anchor {id = 109 : i64}
        %expanded_62 = tensor.expand_shape %174 [[0], [1, 2]] output_shape [64, 1, 16] : tensor<64x16xf16> into tensor<64x1x16xf16>
        %178 = hivm.hir.vtranspose ins(%expanded_62 : tensor<64x1x16xf16>) outs(%176 : tensor<1x64x16xf16>) permutation = [1, 0, 2] -> tensor<1x64x16xf16>
        hivm.hir.anchor {id = 110 : i64}
        %expanded_63 = tensor.expand_shape %178 [[0], [1, 2], [3]] output_shape [1, 4, 16, 16] : tensor<1x64x16xf16> into tensor<1x4x16x16xf16>
        %alloc_64 = memref.alloc() : memref<1x4x16x16xf16, #hivm.address_space<cbuf>>
        annotation.mark %alloc_64 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>} : memref<1x4x16x16xf16, #hivm.address_space<cbuf>>
        %memspacecast_65 = memref.memory_space_cast %alloc_64 : memref<1x4x16x16xf16, #hivm.address_space<cbuf>> to memref<1x4x16x16xf16>
        hivm.hir.anchor {id = 111 : i64}
        hivm.hir.copy ins(%expanded_63 : tensor<1x4x16x16xf16>) outs(%memspacecast_65 : memref<1x4x16x16xf16>) {"hivm.inserted-copy"}
        hivm.hir.anchor {id = 112 : i64}
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
        hivm.hir.anchor {id = 113 : i64}
        %alloc_66 = memref.alloc() : memref<64x64xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_66 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<7>} : memref<64x64xf32, #hivm.address_space<ub>>
        %memspacecast_67 = memref.memory_space_cast %alloc_66 : memref<64x64xf32, #hivm.address_space<ub>> to memref<64x64xf32>
        %179 = bufferization.to_tensor %memspacecast_67 restrict writable : memref<64x64xf32>
        hivm.hir.anchor {id = 114 : i64}
        hivm.hir.anchor {id = 115 : i64}
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %180 = hivm.hir.vadd ins(%179, %151 : tensor<64x64xf32>, tensor<64x64xf32>) outs(%9 : tensor<64x64xf32>) -> tensor<64x64xf32>
        hivm.hir.anchor {id = 116 : i64}
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 2
        %alloc_68 = memref.alloc() : memref<1x4x16x16xf16, #hivm.address_space<cbuf>>
        annotation.mark %alloc_68 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>} : memref<1x4x16x16xf16, #hivm.address_space<cbuf>>
        %memspacecast_69 = memref.memory_space_cast %alloc_68 : memref<1x4x16x16xf16, #hivm.address_space<cbuf>> to memref<1x4x16x16xf16>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
        hivm.hir.anchor {id = 117 : i64}
        hivm.hir.copy ins(%expanded_63 : tensor<1x4x16x16xf16>) outs(%memspacecast_69 : memref<1x4x16x16xf16>) {"hivm.inserted-copy"}
        hivm.hir.anchor {id = 118 : i64}
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
        hivm.hir.anchor {id = 119 : i64}
        %alloc_70 = memref.alloc() : memref<64x16xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_70 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<9>} : memref<64x16xf32, #hivm.address_space<ub>>
        %memspacecast_71 = memref.memory_space_cast %alloc_70 : memref<64x16xf32, #hivm.address_space<ub>> to memref<64x16xf32>
        %181 = bufferization.to_tensor %memspacecast_71 restrict writable : memref<64x16xf32>
        hivm.hir.anchor {id = 120 : i64}
        hivm.hir.anchor {id = 121 : i64}
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %182 = hivm.hir.vmul ins(%181, %171 : tensor<64x16xf32>, tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 122 : i64}
        %expanded_72 = tensor.expand_shape %14 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
        %183 = hivm.hir.vreduce <sum> ins(%182 : tensor<64x16xf32>) outs(%expanded_72 : tensor<64x1xf32>) reduce_dims = [1] -> tensor<64x1xf32>
        hivm.hir.anchor {id = 123 : i64}
        %collapsed_73 = tensor.collapse_shape %183 [[0, 1]] : tensor<64x1xf32> into tensor<64xf32>
        %184 = hivm.hir.vadd ins(%152, %collapsed_73 : tensor<64xf32>, tensor<64xf32>) outs(%13 : tensor<64xf32>) -> tensor<64xf32>
        hivm.hir.anchor {id = 124 : i64}
        %reinterpret_cast_74 = memref.reinterpret_cast %arg2 to offset: [%96], sizes: [64, 16], strides: [4096, 1] : memref<?xf16> to memref<64x16xf16, strided<[4096, 1], offset: ?>>
        %alloc_75 = memref.alloc() : memref<64x16xf16>
        %subview_76 = memref.subview %reinterpret_cast_74[0, 0] [%104, %109] [1, 1] : memref<64x16xf16, strided<[4096, 1], offset: ?>> to memref<?x?xf16, strided<[4096, 1], offset: ?>>
        %subview_77 = memref.subview %alloc_75[%103, %108] [%104, %109] [1, 1] : memref<64x16xf16> to memref<?x?xf16, strided<[16, 1], offset: ?>>
        hivm.hir.anchor {id = 125 : i64}
        hivm.hir.load ins(%subview_76 : memref<?x?xf16, strided<[4096, 1], offset: ?>>) outs(%subview_77 : memref<?x?xf16, strided<[16, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst_3 : f16 left_padding_num = %113 : index init_out_buffer = true init_condition = %112 : i1 eviction_policy = <EvictFirst> core_type = <VECTOR>
        hivm.hir.anchor {id = 126 : i64}
        %185 = bufferization.to_tensor %alloc_75 restrict writable : memref<64x16xf16>
        hivm.hir.anchor {id = 127 : i64}
        %186 = hivm.hir.vmul ins(%170, %169 : tensor<64x16xf32>, tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 128 : i64}
        %187 = hivm.hir.vreduce <sum> ins(%186 : tensor<64x16xf32>) outs(%expanded_49 : tensor<1x16xf32>) reduce_dims = [0] -> tensor<1x16xf32>
        hivm.hir.anchor {id = 129 : i64}
        %collapsed_78 = tensor.collapse_shape %187 [[0, 1]] : tensor<1x16xf32> into tensor<16xf32>
        %188 = hivm.hir.vadd ins(%158, %collapsed_78 : tensor<16xf32>, tensor<16xf32>) outs(%11 : tensor<16xf32>) -> tensor<16xf32>
        hivm.hir.anchor {id = 130 : i64}
        %189 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%185 : tensor<64x16xf16>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 131 : i64}
        %190 = hivm.hir.vmul ins(%189, %160 : tensor<64x16xf32>, tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 132 : i64}
        %191 = hivm.hir.vsub ins(%190, %186 : tensor<64x16xf32>, tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 133 : i64}
        %expanded_79 = tensor.expand_shape %188 [[0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
        %192 = hivm.hir.vmul ins(%67, %expanded_79 : tensor<64x1xf32>, tensor<1x16xf32>) outs(%7 : tensor<64x16xf32>) broadcast = [0, 1] -> tensor<64x16xf32>
        hivm.hir.anchor {id = 134 : i64}
        %193 = hivm.hir.vadd ins(%191, %192 : tensor<64x16xf32>, tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 135 : i64}
        %194 = hivm.hir.vmul ins(%182, %expanded : tensor<64x16xf32>, tensor<64x1xf32>) outs(%7 : tensor<64x16xf32>) broadcast = [1] -> tensor<64x16xf32>
        hivm.hir.anchor {id = 136 : i64}
        %195 = hivm.hir.vadd ins(%193, %194 : tensor<64x16xf32>, tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 137 : i64}
        %196 = hivm.hir.vmul ins(%181, %155 : tensor<64x16xf32>, tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 138 : i64}
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 1
        %197 = hivm.hir.vadd ins(%169, %196 : tensor<64x16xf32>, tensor<64x16xf32>) outs(%7 : tensor<64x16xf32>) -> tensor<64x16xf32>
        hivm.hir.anchor {id = 139 : i64}
        %reinterpret_cast_80 = memref.reinterpret_cast %arg12 to offset: [%96], sizes: [64, 16], strides: [4096, 1] : memref<?xf32> to memref<64x16xf32, strided<[4096, 1], offset: ?>>
        %reinterpret_cast_81 = memref.reinterpret_cast %arg13 to offset: [%96], sizes: [64, 16], strides: [4096, 1] : memref<?xf32> to memref<64x16xf32, strided<[4096, 1], offset: ?>>
        %reinterpret_cast_82 = memref.reinterpret_cast %arg16 to offset: [%96], sizes: [64, 16], strides: [4096, 1] : memref<?xf32> to memref<64x16xf32, strided<[4096, 1], offset: ?>>
        %extracted_slice_83 = tensor.extract_slice %160[%103, %108] [%104, %109] [1, 1] : tensor<64x16xf32> to tensor<?x?xf32>
        hivm.hir.anchor {id = 140 : i64}
        %subview_84 = memref.subview %reinterpret_cast_80[0, 0] [%104, %109] [1, 1] : memref<64x16xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        hivm.hir.store ins(%extracted_slice_83 : tensor<?x?xf32>) outs(%subview_84 : memref<?x?xf32, strided<[4096, 1], offset: ?>>)
        hivm.hir.anchor {id = 141 : i64}
        %extracted_slice_85 = tensor.extract_slice %197[%103, %108] [%104, %109] [1, 1] : tensor<64x16xf32> to tensor<?x?xf32>
        hivm.hir.anchor {id = 142 : i64}
        %subview_86 = memref.subview %reinterpret_cast_81[0, 0] [%104, %109] [1, 1] : memref<64x16xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        hivm.hir.store ins(%extracted_slice_85 : tensor<?x?xf32>) outs(%subview_86 : memref<?x?xf32, strided<[4096, 1], offset: ?>>)
        hivm.hir.anchor {id = 143 : i64}
        %extracted_slice_87 = tensor.extract_slice %195[%103, %108] [%104, %109] [1, 1] : tensor<64x16xf32> to tensor<?x?xf32>
        hivm.hir.anchor {id = 144 : i64}
        %subview_88 = memref.subview %reinterpret_cast_82[0, 0] [%104, %109] [1, 1] : memref<64x16xf32, strided<[4096, 1], offset: ?>> to memref<?x?xf32, strided<[4096, 1], offset: ?>>
        hivm.hir.store ins(%extracted_slice_87 : tensor<?x?xf32>) outs(%subview_88 : memref<?x?xf32, strided<[4096, 1], offset: ?>>)
        hivm.hir.anchor {id = 145 : i64}
        scf.yield %180, %184 : tensor<64x64xf32>, tensor<64xf32>
      } {fixpipe_for_mmad_result_already_inserted = true}
      %expanded_7 = tensor.expand_shape %27 [[0, 1]] output_shape [64, 1] : tensor<64xi32> into tensor<64x1xi32>
      %69 = tensor.empty() : tensor<64x64xi32>
      hivm.hir.anchor {id = 146 : i64}
      %70 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%expanded_7 : tensor<64x1xi32>) outs(%69 : tensor<64x64xi32>) broadcast_dims = [1] -> tensor<64x64xi32>
      hivm.hir.anchor {id = 147 : i64}
      // expected-warning @+1{{Extract slice is not fully bubbled up}}
      %expanded_8 = tensor.expand_shape %27 [[0, 1]] output_shape [1, 64] : tensor<64xi32> into tensor<1x64xi32>
      %71 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%expanded_8 : tensor<1x64xi32>) outs(%69 : tensor<64x64xi32>) broadcast_dims = [0] -> tensor<64x64xi32>
      hivm.hir.anchor {id = 148 : i64}
      %72 = tensor.empty() : tensor<64x64xi1>
      %73 = hivm.hir.vcmp ins(%70, %71 : tensor<64x64xi32>, tensor<64x64xi32>) outs(%72 : tensor<64x64xi1>) compare_mode = <gt> -> tensor<64x64xi1>
      hivm.hir.anchor {id = 149 : i64}
      %74 = tensor.empty() : tensor<64xf16>
      %75 = hivm.hir.vsel ins(%29, %cst_0, %cst_3 : tensor<64xi1>, f16, f16) outs(%74 : tensor<64xf16>) -> tensor<64xf16>
      hivm.hir.anchor {id = 150 : i64}
      %expanded_9 = tensor.expand_shape %75 [[0, 1]] output_shape [64, 1] : tensor<64xf16> into tensor<64x1xf16>
      %76 = tensor.empty() : tensor<64x64xf16>
      %77 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%expanded_9 : tensor<64x1xf16>) outs(%76 : tensor<64x64xf16>) broadcast_dims = [1] -> tensor<64x64xf16>
      hivm.hir.anchor {id = 151 : i64}
      %78 = hivm.hir.vcmp ins(%77, %cst_3 : tensor<64x64xf16>, f16) outs(%72 : tensor<64x64xi1>) compare_mode = <ne> -> tensor<64x64xi1>
      hivm.hir.anchor {id = 152 : i64}
      // expected-warning @+1{{Extract slice is not fully bubbled up}}
      %expanded_10 = tensor.expand_shape %75 [[0, 1]] output_shape [1, 64] : tensor<64xf16> into tensor<1x64xf16>
      %79 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%expanded_10 : tensor<1x64xf16>) outs(%76 : tensor<64x64xf16>) broadcast_dims = [0] -> tensor<64x64xf16>
      hivm.hir.anchor {id = 153 : i64}
      %80 = hivm.hir.vcmp ins(%79, %cst_3 : tensor<64x64xf16>, f16) outs(%72 : tensor<64x64xi1>) compare_mode = <ne> -> tensor<64x64xi1>
      hivm.hir.anchor {id = 154 : i64}
      %81 = hivm.hir.vand ins(%78, %80 : tensor<64x64xi1>, tensor<64x64xi1>) outs(%72 : tensor<64x64xi1>) -> tensor<64x64xi1>
      hivm.hir.anchor {id = 155 : i64}
      %82 = hivm.hir.vand ins(%73, %81 : tensor<64x64xi1>, tensor<64x64xi1>) outs(%72 : tensor<64x64xi1>) -> tensor<64x64xi1>
      hivm.hir.anchor {id = 156 : i64}
      %expanded_11 = tensor.expand_shape %60 [[0, 1]] output_shape [1, 64] : tensor<64xf32> into tensor<1x64xf32>
      %83 = hivm.hir.vmul ins(%68#0, %expanded_11 : tensor<64x64xf32>, tensor<1x64xf32>) outs(%9 : tensor<64x64xf32>) broadcast = [0] -> tensor<64x64xf32>
      hivm.hir.anchor {id = 157 : i64}
      %84 = hivm.hir.vsel ins(%82, %83, %cst_4 : tensor<64x64xi1>, tensor<64x64xf32>, f32) outs(%9 : tensor<64x64xf32>) -> tensor<64x64xf32>
      hivm.hir.anchor {id = 158 : i64}
      %85 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%84 : tensor<64x64xf32>) outs(%76 : tensor<64x64xf16>) -> tensor<64x64xf16>
      hivm.hir.anchor {id = 159 : i64}
      %expanded_12 = tensor.expand_shape %85 [[0], [1, 2]] output_shape [64, 4, 16] : tensor<64x64xf16> into tensor<64x4x16xf16>
      %86 = tensor.empty() : tensor<4x64x16xf16>
      %87 = hivm.hir.vtranspose ins(%expanded_12 : tensor<64x4x16xf16>) outs(%86 : tensor<4x64x16xf16>) permutation = [1, 0, 2] -> tensor<4x64x16xf16>
      hivm.hir.anchor {id = 160 : i64}
      %expanded_13 = tensor.expand_shape %87 [[0], [1, 2], [3]] output_shape [4, 4, 16, 16] : tensor<4x64x16xf16> into tensor<4x4x16x16xf16>
      %alloc_14 = memref.alloc() : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
      annotation.mark %alloc_14 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<10>} : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
      %memspacecast = memref.memory_space_cast %alloc_14 : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<4x4x16x16xf16>
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 6
      hivm.hir.anchor {id = 161 : i64}
      hivm.hir.copy ins(%expanded_13 : tensor<4x4x16x16xf16>) outs(%memspacecast : memref<4x4x16x16xf16>) {"hivm.inserted-copy"}
      hivm.hir.anchor {id = 162 : i64}
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
      hivm.hir.anchor {id = 163 : i64}
      %alloc_15 = memref.alloc() : memref<64x64xf16, #hivm.address_space<ub>>
      annotation.mark %alloc_15 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<11>} : memref<64x64xf16, #hivm.address_space<ub>>
      %memspacecast_16 = memref.memory_space_cast %alloc_15 : memref<64x64xf16, #hivm.address_space<ub>> to memref<64x64xf16>
      %88 = bufferization.to_tensor %memspacecast_16 restrict writable : memref<64x64xf16>
      hivm.hir.anchor {id = 164 : i64}
      hivm.hir.anchor {id = 165 : i64}
      %expanded_17 = tensor.expand_shape %88 [[0], [1, 2]] output_shape [64, 4, 16] : tensor<64x64xf16> into tensor<64x4x16xf16>
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
      %89 = hivm.hir.vtranspose ins(%expanded_17 : tensor<64x4x16xf16>) outs(%86 : tensor<4x64x16xf16>) permutation = [1, 0, 2] -> tensor<4x64x16xf16>
      hivm.hir.anchor {id = 166 : i64}
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 6
      %expanded_18 = tensor.expand_shape %89 [[0], [1, 2], [3]] output_shape [4, 4, 16, 16] : tensor<4x64x16xf16> into tensor<4x4x16x16xf16>
      %alloc_19 = memref.alloc() : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
      annotation.mark %alloc_19 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<12>} : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
      %memspacecast_20 = memref.memory_space_cast %alloc_19 : memref<4x4x16x16xf16, #hivm.address_space<cbuf>> to memref<4x4x16x16xf16>
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 7
      hivm.hir.anchor {id = 167 : i64}
      hivm.hir.copy ins(%expanded_18 : tensor<4x4x16x16xf16>) outs(%memspacecast_20 : memref<4x4x16x16xf16>) {"hivm.inserted-copy"}
      hivm.hir.anchor {id = 168 : i64}
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 0
      hivm.hir.anchor {id = 169 : i64}
      %alloc_21 = memref.alloc() : memref<64x64xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_21 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<13>} : memref<64x64xf32, #hivm.address_space<ub>>
      %memspacecast_22 = memref.memory_space_cast %alloc_21 : memref<64x64xf32, #hivm.address_space<ub>> to memref<64x64xf32>
      %90 = bufferization.to_tensor %memspacecast_22 restrict writable : memref<64x64xf32>
      hivm.hir.anchor {id = 170 : i64}
      hivm.hir.anchor {id = 171 : i64}
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
      %91 = hivm.hir.vmul ins(%90, %cst : tensor<64x64xf32>, f32) outs(%9 : tensor<64x64xf32>) -> tensor<64x64xf32>
      hivm.hir.anchor {id = 172 : i64}
      hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 7
      %92 = hivm.hir.vsel ins(%82, %91, %cst_4 : tensor<64x64xi1>, tensor<64x64xf32>, f32) outs(%9 : tensor<64x64xf32>) -> tensor<64x64xf32>
      hivm.hir.anchor {id = 173 : i64}
      %reinterpret_cast_23 = memref.reinterpret_cast %arg18 to offset: [%61], sizes: [64, 64], strides: [2048, 1] : memref<?xf32> to memref<64x64xf32, strided<[2048, 1], offset: ?>>
      %reinterpret_cast_24 = memref.reinterpret_cast %arg17 to offset: [%48], sizes: [64], strides: [32] : memref<?xf32> to memref<64xf32, strided<[32], offset: ?>>
      %extracted_slice = tensor.extract_slice %92[%56, 0] [%57, 64] [1, 1] : tensor<64x64xf32> to tensor<?x64xf32>
      hivm.hir.anchor {id = 174 : i64}
      %subview_25 = memref.subview %reinterpret_cast_23[0, 0] [%57, 64] [1, 1] : memref<64x64xf32, strided<[2048, 1], offset: ?>> to memref<?x64xf32, strided<[2048, 1], offset: ?>>
      hivm.hir.store ins(%extracted_slice : tensor<?x64xf32>) outs(%subview_25 : memref<?x64xf32, strided<[2048, 1], offset: ?>>)
      hivm.hir.anchor {id = 175 : i64}
      %extracted_slice_26 = tensor.extract_slice %68#1[%56] [%57] [1] : tensor<64xf32> to tensor<?xf32>
      hivm.hir.anchor {id = 176 : i64}
      %subview_27 = memref.subview %reinterpret_cast_24[0] [%57] [1] : memref<64xf32, strided<[32], offset: ?>> to memref<?xf32, strided<[32], offset: ?>>
      hivm.hir.store ins(%extracted_slice_26 : tensor<?xf32>) outs(%subview_27 : memref<?xf32, strided<[32], offset: ?>>)
      hivm.hir.anchor {id = 177 : i64}
      hivm.hir.set_ctrl true at ctrl[60]
    } {autoblockify.subloop}
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 0
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 6
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 7
    hivm.hir.anchor {id = 178 : i64}
    return
  }
}

// -----

// Rank-reduced memref.subview (2x64x64 -> 64x64) combined with dual
// memref.reinterpret_cast views (64x64 matrix + 64-vector) on the same
// underlying buffer must not unify the pipeline axis with the tileable
// length-64 axis. Otherwise the dimension analyzer marks the column dim
// RankReduced and hivm-bind-sub-block reverts because the tightly-coupled
// UB buffer gets hivm.tiling_dim = -1.
//
// CHECK-LABEL:   func.func @rank_reduced_subview_dual_reinterpret_mix_aiv(
// CHECK-DAG:       %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG:       %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG:       %[[C2:.*]] = arith.constant 2 : index
// CHECK:           scf.for %{{.*}} = %[[C0]] to %[[C2]] step %[[C1]] {
// CHECK:           %[[UB:.*]] = memref.alloc() : memref<2x64x32xf32, #hivm.address_space<ub>>
// CHECK:           annotation.mark %[[UB]] {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, hivm.tiling_dim = 2 : index, tiledAlloc} : memref<2x64x32xf32, #hivm.address_space<ub>>
// CHECK:           scf.for %[[IV:.*]] = %[[C0]] to %[[C2]] step %[[C1]] {
// CHECK:             memref.subview %{{.*}}[%[[IV]], 0, 0] [1, 64, 32] [1, 1, 1] : memref<2x64x32xf32> to memref<64x32xf32, strided<[32, 1], offset: ?>>
// CHECK:             hivm.hir.store ins(%{{.*}} : tensor<32xf32>) outs(%{{.*}} : memref<32xf32, strided<[1], offset: ?>>) {tiled_op}
// CHECK:           }
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
module attributes {hacc.target = #hacc.target<"Ascend910_9589">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @rank_reduced_subview_dual_reinterpret_mix_aiv(
      %arg0: memref<?xf32>,
      %arg1: memref<64xf32>,
      %arg2: i32, %arg3: i32, %arg4: i32)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %0 = arith.muli %arg2, %arg3 : i32
    %1 = arith.muli %0, %arg4 : i32
    annotation.mark %1 {logical_block_num} : i32
    %alloc_ub = memref.alloc() : memref<2x64x64xf32, #hivm.address_space<ub>>
    annotation.mark %alloc_ub {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<2x64x64xf32, #hivm.address_space<ub>>
    annotation.mark %alloc_ub {hivm.cv_pipelined_multi_buffer} : memref<2x64x64xf32, #hivm.address_space<ub>>
    %memspacecast_ub = memref.memory_space_cast %alloc_ub : memref<2x64x64xf32, #hivm.address_space<ub>> to memref<2x64x64xf32>
    %tensor_ub = bufferization.to_tensor %memspacecast_ub restrict writable : memref<2x64x64xf32>
    %alloc_4 = memref.alloc() : memref<2x64x64xf32>
    annotation.mark %alloc_4 {hivm.cv_pipelined_multi_buffer} : memref<2x64x64xf32>
    scf.for %i = %c0 to %c2 step %c1 {
      %subview_11 = memref.subview %alloc_4[%i, 0, 0] [1, 64, 64] [1, 1, 1] : memref<2x64x64xf32> to memref<64x64xf32, strided<[64, 1], offset: ?>>
      %reinterpret_cast_20 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [64, 64], strides: [256, 1] : memref<?xf32> to memref<64x64xf32, strided<[256, 1]>>
      %reinterpret_cast_21 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32, strided<[1]>>
      %alloc_24 = memref.alloc() : memref<64xf32>
      hivm.hir.load ins(%reinterpret_cast_21 : memref<64xf32, strided<[1]>>) outs(%alloc_24 : memref<64xf32>) core_type = <VECTOR>
      %102 = bufferization.to_tensor %alloc_24 restrict writable : memref<64xf32>
      %alloc_27 = memref.alloc() : memref<64x64xf32>
      %subview_28 = memref.subview %reinterpret_cast_20[0, 0] [64, 64] [1, 1] : memref<64x64xf32, strided<[256, 1]>> to memref<64x64xf32, strided<[256, 1]>>
      %subview_29 = memref.subview %alloc_27[0, 0] [64, 64] [1, 1] : memref<64x64xf32> to memref<64x64xf32, strided<[64, 1]>>
      hivm.hir.load ins(%subview_28 : memref<64x64xf32, strided<[256, 1]>>) outs(%subview_29 : memref<64x64xf32, strided<[64, 1]>>) core_type = <VECTOR>
      %105 = bufferization.to_tensor %alloc_27 restrict writable : memref<64x64xf32>
      %expanded_30 = tensor.expand_shape %102 [[0, 1]] output_shape [1, 64] : tensor<64xf32> into tensor<1x64xf32>
      %78 = tensor.empty() : tensor<64x64xf32>
      %106 = hivm.hir.vsub ins(%expanded_30, %105 : tensor<1x64xf32>, tensor<64x64xf32>) outs(%78 : tensor<64x64xf32>) broadcast = [0] -> tensor<64x64xf32>
      %107 = hivm.hir.vexp ins(%106 : tensor<64x64xf32>) outs(%78 : tensor<64x64xf32>) -> tensor<64x64xf32>
      %67 = tensor.empty() : tensor<64x64xf32>
      %104 = bufferization.to_tensor %subview_11 restrict writable : memref<64x64xf32, strided<[64, 1], offset: ?>>
      %81 = hivm.hir.vmul ins(%107, %104 : tensor<64x64xf32>, tensor<64x64xf32>) outs(%67 : tensor<64x64xf32>) -> tensor<64x64xf32>
      %extracted_slice = tensor.extract_slice %tensor_ub[%i, 0, 0] [1, 64, 64] [1, 1, 1] : tensor<2x64x64xf32> to tensor<64x64xf32>
      %82 = hivm.hir.vmul ins(%81, %extracted_slice : tensor<64x64xf32>, tensor<64x64xf32>) outs(%67 : tensor<64x64xf32>) -> tensor<64x64xf32>
      %expanded = tensor.empty() : tensor<1x64xf32>
      %83 = hivm.hir.vreduce <sum> ins(%82 : tensor<64x64xf32>) outs(%expanded : tensor<1x64xf32>) reduce_dims = [0] -> tensor<1x64xf32>
      %collapsed = tensor.collapse_shape %83 [[0, 1]] : tensor<1x64xf32> into tensor<64xf32>
      hivm.hir.store ins(%collapsed : tensor<64xf32>) outs(%arg1 : memref<64xf32>)
    }
    return
  }
}

// -----

// Rank-2 true transposes mixed with rank-3 layout-conversion transposes must
// not confuse DimensionAnalyzer transposed-dim marking during bind-sub-block.
//
// CHECK-LABEL: func.func @layout_conversion_transpose_mix_aiv
// CHECK: hivm.tiling_dim = {{[01]}} : index, tiledAlloc
// CHECK: hivm.hir.vtranspose{{.*}}permutation = [1, 0, 2]
// CHECK: map_for_to_forall

module attributes {hacc.target = #hacc.target<"Ascend910_9589">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @layout_conversion_transpose_mix_aiv(
      %arg0: memref<?xf32>, %arg1: memref<32x128xf32>,
      %arg2: i32, %arg3: i32, %arg4: i32)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %cst = arith.constant 0.000000e+00 : f32
    %0 = arith.muli %arg2, %arg3 : i32
    %1 = arith.muli %0, %arg4 : i32
    annotation.mark %1 {logical_block_num} : i32
    %7 = tensor.empty() : tensor<32x128xf32>
    %8 = hivm.hir.vbrc ins(%cst : f32) outs(%7 : tensor<32x128xf32>) -> tensor<32x128xf32>
    %alloc_ub = memref.alloc() : memref<2x32x128xf32, #hivm.address_space<ub>>
    annotation.mark %alloc_ub {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<2x32x128xf32, #hivm.address_space<ub>>
    %memspacecast_ub = memref.memory_space_cast %alloc_ub : memref<2x32x128xf32, #hivm.address_space<ub>> to memref<2x32x128xf32>
    %tensor_ub = bufferization.to_tensor %memspacecast_ub restrict writable : memref<2x32x128xf32>
    %alloc32 = memref.alloc() : memref<32x32xf32>
    scf.for %i = %c0 to %c2 step %c1 {
      %subview32 = memref.subview %alloc32[0, 0] [32, 32] [1, 1] : memref<32x32xf32> to memref<32x32xf32, strided<[32, 1]>>
      %reinterpret = memref.reinterpret_cast %arg0 to offset: [0], sizes: [32, 32], strides: [32, 1] : memref<?xf32> to memref<32x32xf32, strided<[32, 1]>>
      hivm.hir.load ins(%reinterpret : memref<32x32xf32, strided<[32, 1]>>) outs(%subview32 : memref<32x32xf32, strided<[32, 1]>>) core_type = <VECTOR>
      %loaded32 = bufferization.to_tensor %alloc32 restrict writable : memref<32x32xf32>
      %empty2 = tensor.empty() : tensor<32x32xf32>
      %t2 = hivm.hir.vtranspose ins(%loaded32 : tensor<32x32xf32>) outs(%empty2 : tensor<32x32xf32>) permutation = [1, 0] -> tensor<32x32xf32>
      %expanded128 = tensor.expand_shape %8 [[0], [1, 2]] output_shape [32, 16, 8] : tensor<32x128xf32> into tensor<32x16x8xf32>
      %empty3 = tensor.empty() : tensor<16x32x8xf32>
      %t3 = hivm.hir.vtranspose ins(%expanded128 : tensor<32x16x8xf32>) outs(%empty3 : tensor<16x32x8xf32>) permutation = [1, 0, 2] -> tensor<16x32x8xf32>
      %expanded4 = tensor.expand_shape %t3 [[0], [1, 2], [3]] output_shape [16, 2, 16, 8] : tensor<16x32x8xf32> into tensor<16x2x16x8xf32>
      %alloc_cbuf = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
      annotation.mark %alloc_cbuf {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
      %cast_cbuf = memref.memory_space_cast %alloc_cbuf : memref<16x2x16x8xf32, #hivm.address_space<cbuf>> to memref<16x2x16x8xf32>
      hivm.hir.copy ins(%expanded4 : tensor<16x2x16x8xf32>) outs(%cast_cbuf : memref<16x2x16x8xf32>)
      %mul = hivm.hir.vmul ins(%t2, %loaded32 : tensor<32x32xf32>, tensor<32x32xf32>) outs(%empty2 : tensor<32x32xf32>) -> tensor<32x32xf32>
      %expanded32 = tensor.expand_shape %mul [[0], [1, 2]] output_shape [32, 4, 8] : tensor<32x32xf32> into tensor<32x4x8xf32>
      %empty3b = tensor.empty() : tensor<4x32x8xf32>
      %t3b = hivm.hir.vtranspose ins(%expanded32 : tensor<32x4x8xf32>) outs(%empty3b : tensor<4x32x8xf32>) permutation = [1, 0, 2] -> tensor<4x32x8xf32>
      %slice_ub = tensor.extract_slice %tensor_ub[%i, 0, 0] [1, 32, 128] [1, 1, 1] : tensor<2x32x128xf32> to tensor<32x128xf32>
      %out = hivm.hir.vmul ins(%8, %slice_ub : tensor<32x128xf32>, tensor<32x128xf32>) outs(%7 : tensor<32x128xf32>) -> tensor<32x128xf32>
      hivm.hir.store ins(%out : tensor<32x128xf32>) outs(%arg1 : memref<32x128xf32>)
    }
    return
  }
}
// -----

// A fixpipe whose dst is a memory_space_cast of the tightly-coupled UB alloc
// (as inserted by InsertLoadStoreForMixCV) must still get the dual-dst
// ROW_SPLIT treatment when the AIV consumer is sub-block-tiled. Regression
// test: the dst-space check used to read the cast result type (no address
// space) and silently bailed, leaving the fixpipe single-dst while the AIV
// read was tiled -- both sub-blocks then read the same first-half tile.
// CHECK-LABEL:   func.func @check_memspacecast_row_split_aic(
// CHECK:           hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%{{.*}} : tensor<1x4x16x16xf32>) outs(%{{.*}} : memref<32x16xf32>) dual_dst_mode = <ROW_SPLIT>
// CHECK-LABEL:   func.func @check_memspacecast_row_split_aiv(
// CHECK:           scf.for {{.*}} {
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @check_memspacecast_row_split_aic() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %alloc = memref.alloc() : memref<64x16xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<64x16xf32, #hivm.address_space<ub>>
    %memspacecast = memref.memory_space_cast %alloc : memref<64x16xf32, #hivm.address_space<ub>> to memref<64x16xf32>
    %0 = tensor.empty() : tensor<1x4x16x16xf32>
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%0 : tensor<1x4x16x16xf32>) outs(%memspacecast : memref<64x16xf32>)
    return
  }
  func.func @check_memspacecast_row_split_aiv(%arg0: memref<?xf32>, %arg1: i32, %arg2: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    %0 = hivm.hir.get_block_idx -> i64
    %1 = arith.trunci %0 : i64 to i32
    %2 = arith.muli %arg2, %arg1 : i32
    %3 = arith.divsi %1, %2 : i32
    %alloc = memref.alloc() : memref<64x16xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<64x16xf32, #hivm.address_space<ub>>
    %memspacecast = memref.memory_space_cast %alloc : memref<64x16xf32, #hivm.address_space<ub>> to memref<64x16xf32>
    %4 = bufferization.to_tensor %memspacecast restrict writable : memref<64x16xf32>
    %5 = arith.index_cast %2 : i32 to index
    %6 = arith.muli %5, %c64 : index
    %7 = arith.index_cast %3 : i32 to index
    %8 = arith.addi %6, %7 : index
    %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%8], sizes: [64, 16], strides: [16, 1] : memref<?xf32> to memref<64x16xf32, strided<[16, 1], offset: ?>>
    %9 = arith.minsi %5, %c64 : index
    %extracted_slice = tensor.extract_slice %4[0, 0] [%9, %c16] [1, 1] : tensor<64x16xf32> to tensor<?x?xf32>
    %subview = memref.subview %reinterpret_cast[0, 0] [%9, %c16] [1, 1] : memref<64x16xf32, strided<[16, 1], offset: ?>> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    hivm.hir.store ins(%extracted_slice : tensor<?x?xf32>) outs(%subview : memref<?x?xf32, strided<[16, 1], offset: ?>>)
    return
  }
}

// -----
// Square 128x128 tightly-coupled UB (QK scores) is halved along the Q rows.
// AIC fixpipe must ROW_SPLIT; otherwise both AIV sub-blocks read the same
// first 64 rows.
// CHECK-LABEL:   func.func @square_qk_tcb_row_split_aic(
// CHECK:           memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
// CHECK:           hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%{{.*}} : tensor<8x8x16x16xf32>) outs(%{{.*}} : memref<64x128xf32, #hivm.address_space<ub>>) dual_dst_mode = <ROW_SPLIT>
// CHECK-LABEL:   func.func @square_qk_tcb_row_split_aiv(
// CHECK:           annotation.mark %{{.*}} {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, hivm.tiling_dim = 0 : index, tiledAlloc} : memref<64x128xf32, #hivm.address_space<ub>>
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @square_qk_tcb_row_split_aic() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %true = arith.constant true
    %c128 = arith.constant 128 : index
    %alloc = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<128x128xf32, #hivm.address_space<ub>>
    %empty = tensor.empty() : tensor<8x8x16x16xf32>
    %mmad = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%empty, %empty, %true, %c128, %c128, %c128 : tensor<8x8x16x16xf32>, tensor<8x8x16x16xf32>, i1, index, index, index) outs(%empty : tensor<8x8x16x16xf32>) -> tensor<8x8x16x16xf32>
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%mmad : tensor<8x8x16x16xf32>) outs(%alloc : memref<128x128xf32, #hivm.address_space<ub>>)
    return
  }
  func.func @square_qk_tcb_row_split_aiv(%arg0: memref<?xf32>, %arg1: i32, %arg2: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %c16 = arith.constant 16 : index
    %c128 = arith.constant 128 : index
    %0 = hivm.hir.get_block_idx -> i64
    %1 = arith.trunci %0 : i64 to i32
    %2 = arith.muli %arg2, %arg1 : i32
    %3 = arith.divsi %1, %2 : i32
    %alloc = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<128x128xf32, #hivm.address_space<ub>>
    %memspacecast = memref.memory_space_cast %alloc : memref<128x128xf32, #hivm.address_space<ub>> to memref<128x128xf32>
    %4 = bufferization.to_tensor %memspacecast restrict writable : memref<128x128xf32>
    %empty = tensor.empty() : tensor<128x128xf32>
    %5 = hivm.hir.vexp ins(%4 : tensor<128x128xf32>) outs(%empty : tensor<128x128xf32>) -> tensor<128x128xf32>
    %extracted_qk = tensor.extract_slice %5[0, 0] [128, 16] [1, 1] : tensor<128x128xf32> to tensor<128x16xf32>
    %6 = arith.index_cast %2 : i32 to index
    %7 = arith.muli %6, %c128 : index
    %8 = arith.index_cast %3 : i32 to index
    %9 = arith.addi %7, %8 : index
    %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%9], sizes: [128, 16], strides: [16, 1] : memref<?xf32> to memref<128x16xf32, strided<[16, 1], offset: ?>>
    %10 = arith.minsi %6, %c128 : index
    %extracted_slice = tensor.extract_slice %extracted_qk[0, 0] [%10, %c16] [1, 1] : tensor<128x16xf32> to tensor<?x?xf32>
    %subview = memref.subview %reinterpret_cast[0, 0] [%10, %c16] [1, 1] : memref<128x16xf32, strided<[16, 1], offset: ?>> to memref<?x?xf32, strided<[16, 1], offset: ?>>
    hivm.hir.store ins(%extracted_slice : tensor<?x?xf32>) outs(%subview : memref<?x?xf32, strided<[16, 1], offset: ?>>)
    return
  }
}

// -----
// Shrunk flex-attention AIV from before-1by2.mlir: softmax on 128x128 QK TCB
// plus a 128x16 GM store. Analyzer leaves hivm.tiling_dim = -1 on the QK
// alloc; bubble-up still halves dim 0 and overwrites it.
// CHECK-LABEL:   func.func @flex_qk_tcb_inconsistent_aic(
// CHECK:           memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
// CHECK:           hivm.hir.fixpipe {{.*}} dual_dst_mode = <ROW_SPLIT>
// CHECK-LABEL:   func.func @flex_qk_tcb_inconsistent_aiv(
// CHECK:           annotation.mark %{{.*}} {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, hivm.tiling_dim = 0 : index, tiledAlloc} : memref<64x128xf32, #hivm.address_space<ub>>
#map = affine_map<()[s0, s1] -> (s0 + s1 * 16)>
#map1 = affine_map<()[s0] -> (s0 + 128)>
#map2 = affine_map<()[s0, s1] -> (s0 - s1)>
#map3 = affine_map<()[s0, s1] -> ((s0 - s1) ceildiv 16)>
#map4 = affine_map<()[s0, s1] -> (s0 + s1)>
#map5 = affine_map<()[s0, s1] -> (s0 + s1 + 1)>
#map6 = affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 16)>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @flex_qk_tcb_inconsistent_aic() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %true = arith.constant true
    %c128 = arith.constant 128 : index
    %alloc = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<128x128xf32, #hivm.address_space<ub>>
    %empty = tensor.empty() : tensor<8x8x16x16xf32>
    %mmad = hivm.hir.mmadL1 {fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%empty, %empty, %true, %c128, %c128, %c128 : tensor<8x8x16x16xf32>, tensor<8x8x16x16xf32>, i1, index, index, index) outs(%empty : tensor<8x8x16x16xf32>) -> tensor<8x8x16x16xf32>
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%mmad : tensor<8x8x16x16xf32>) outs(%alloc : memref<128x128xf32, #hivm.address_space<ub>>)
    return
  }
  // expected-remark @+1{{Selected tiling dim might have broadcast two different axis. Automatically disables strict mode.}}
  func.func @flex_qk_tcb_inconsistent_aiv(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg6: memref<?xf32>, %arg7: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg8: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg9: memref<?xf32>, %arg10: memref<?xf32>, %arg11: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg12: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg13: memref<?xf16> {tt.tensor_kind = 1 : i32}, %arg14: i32, %arg15: i32, %arg16: i32) attributes {DirectlyUsedGMArgIdxList = [12, 11], SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[true, true, true, true, true, true, true, true, true, true, true, true, true, true, false, false, false]> : vector<17xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<MIX>, mix_mode = "mix", parallel_mode = "mix_simd_simt"} {
    %c28_i32 = arith.constant 28 : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i16 = arith.constant 0 : i16
    %cst = arith.constant -1.000000e+00 : f16
    %cst_0 = arith.constant 2.000000e+00 : f32
    %cst_1 = arith.constant 0.693147182 : f32
    %c-2139095040_i32 = arith.constant -2139095040 : i32
    %c2147483647_i32 = arith.constant 2147483647 : i32
    %cst_2 = arith.constant dense<0> : tensor<1x128xi16>
    %cst_3 = arith.constant 0.000000e+00 : f32
    %c1_i8 = arith.constant 1 : i8
    %cst_4 = arith.constant 0.000000e+00 : f16
    %c1 = arith.constant 1 : index
    %c3_i32 = arith.constant 3 : i32
    %c0_i32 = arith.constant 0 : i32
    %false = arith.constant false
    %cst_5 = arith.constant 1.44269502 : f32
    %cst_6 = arith.constant 0xFF800000 : f32
    %cst_7 = arith.constant 2.500000e-01 : f32
    %c1073741696_i32 = arith.constant 1073741696 : i32
    %true = arith.constant true
    %cst_8 = arith.constant 1.000000e+00 : f32
    %c1073741824_i32 = arith.constant 1073741824 : i32
    %c8388608_i32 = arith.constant 8388608 : i32
    %c277 = arith.constant 277 : index
    %c128 = arith.constant 128 : index
    %c277_i32 = arith.constant 277 : i32
    %c4_i32 = arith.constant 4 : i32
    %c4432_i32 = arith.constant 4432 : i32
    %c17728_i32 = arith.constant 17728 : i32
    %c128_i32 = arith.constant 128 : i32
    %cst_9 = arith.constant dense<1> : tensor<1x128xi16>
    %c0 = arith.constant 0 : index
    %0 = arith.muli %arg14, %arg15 : i32
    %1 = arith.muli %0, %arg16 : i32
    annotation.mark %1 {logical_block_num} : i32
    %2 = hivm.hir.get_block_idx -> i64
    %3 = arith.trunci %2 : i64 to i32
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 0
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 1
    scf.for %arg17 = %3 to %1 step %c28_i32  : i32 {
      hivm.hir.set_ctrl false at ctrl[60]
      hivm.hir.set_ctrl true at ctrl[48]
      %4 = arith.remsi %arg17, %arg14 : i32
      %5 = arith.divsi %arg17, %arg14 : i32
      %6 = arith.remsi %5, %arg15 : i32
      %7 = arith.divsi %arg17, %0 : i32
      %8 = arith.remsi %7, %arg16 : i32
      %9 = tensor.empty() : tensor<1x128xf32>
      %10 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_3 : f32) outs(%9 : tensor<1x128xf32>) -> tensor<1x128xf32>
      %11 = tensor.empty() : tensor<1x128xi8>
      %12 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%c1_i8 : i8) outs(%11 : tensor<1x128xi8>) -> tensor<1x128xi8>
      %13 = tensor.empty() : tensor<128x1xf16>
      %14 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_4 : f16) outs(%13 : tensor<128x1xf16>) -> tensor<128x1xf16>
      %15 = tensor.empty() : tensor<128x1xi8>
      %16 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%c1_i8 : i8) outs(%15 : tensor<128x1xi8>) -> tensor<128x1xi8>
      %17 = tensor.empty() : tensor<128xf32>
      %18 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_3 : f32) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
      %19 = tensor.empty() : tensor<128x16xf32>
      %20 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_3 : f32) outs(%19 : tensor<128x16xf32>) -> tensor<128x16xf32>
      %21 = tensor.empty() : tensor<128x128xf32>
      %22 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_6 : f32) outs(%21 : tensor<128x128xf32>) -> tensor<128x128xf32>
      %23 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_6 : f32) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
      %24 = arith.muli %6, %c17728_i32 : i32
      %25 = arith.muli %8, %c4432_i32 : i32
      %26 = arith.muli %4, %c128_i32 : i32
      %27 = tensor.empty() : tensor<128xi32>
      %28 = hivm.hir.varange offset[%c0] strides[%c1] outs(%27 : tensor<128xi32>) -> tensor<128xi32>
      %29 = arith.divsi %4, %c8388608_i32 : i32
      // expected-warning @+1 {{Extract slice is not fully bubbled up}}
      %30 = hivm.hir.vadd ins(%28, %26 : tensor<128xi32>, i32) outs(%27 : tensor<128xi32>) -> tensor<128xi32>
      %expanded = tensor.expand_shape %30 [[0, 1]] output_shape [128, 1] : tensor<128xi32> into tensor<128x1xi32>
      %31 = arith.index_cast %26 : i32 to index
      %32 = affine.apply #map1()[%31]
      %33 = arith.maxsi %31, %c277 : index
      %34 = arith.minsi %32, %33 : index
      %35 = affine.apply #map2()[%34, %31]
      %36 = arith.index_cast %29 : i32 to index
      %reinterpret_cast = memref.reinterpret_cast %arg8 to offset: [%36], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
      %37 = memref.load %reinterpret_cast[%c0] : memref<1xi32, strided<[1], offset: ?>>
      %38 = arith.muli %37, %c1073741824_i32 : i32
      %reinterpret_cast_10 = memref.reinterpret_cast %arg7 to offset: [%36], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
      %39 = memref.load %reinterpret_cast_10[%c0] : memref<1xi32, strided<[1], offset: ?>>
      %40 = arith.muli %39, %c8388608_i32 : i32
      %41 = arith.minsi %40, %c3_i32 : i32
      %42 = hivm.hir.vadd ins(%28, %38 : tensor<128xi32>, i32) outs(%27 : tensor<128xi32>) -> tensor<128xi32>
      %expanded_11 = tensor.expand_shape %42 [[0, 1]] output_shape [1, 128] : tensor<128xi32> into tensor<1x128xi32>
      %43 = tensor.empty() : tensor<128x1xi32>
      %44 = hivm.hir.vmod ins(%expanded, %c277_i32 : tensor<128x1xi32>, i32) outs(%43 : tensor<128x1xi32>) -> tensor<128x1xi32>
      %45 = tensor.empty() : tensor<128x1xi64>
      %46 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%44 : tensor<128x1xi32>) outs(%45 : tensor<128x1xi64>) -> tensor<128x1xi64>
      // expected-error @+1 {{dimension size (1) is less than minimum tile size (2)}}
      %47:5 = scf.for %arg18 = %c0_i32 to %41 step %c1_i32 iter_args(%arg19 = %20, %arg20 = %18, %arg21 = %23, %arg22 = %expanded_11, %arg23 = %c0_i32) -> (tensor<128x16xf32>, tensor<128xf32>, tensor<128xf32>, tensor<1x128xi32>, i32)  : i32 {
        %alloc = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>>
        // expected-warning @+1 {{[hivm-bind-sub-block] AIC tightly coupled buffer tiling dim is inconsistent with vector and is overwritten}}
        annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<128x128xf32, #hivm.address_space<ub>>
        %memspacecast = memref.memory_space_cast %alloc : memref<128x128xf32, #hivm.address_space<ub>> to memref<128x128xf32>
        %69 = bufferization.to_tensor %memspacecast restrict writable : memref<128x128xf32>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %70 = hivm.hir.vmul ins(%69, %cst_7 : tensor<128x128xf32>, f32) outs(%21 : tensor<128x128xf32>) -> tensor<128x128xf32>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 1
        %71 = tensor.empty() : tensor<1x128xi32>
        %72 = hivm.hir.vmod ins(%arg22, %c277_i32 : tensor<1x128xi32>, i32) outs(%71 : tensor<1x128xi32>) -> tensor<1x128xi32>
        %73 = hivm.hir.indirect_load ins(%arg11 : memref<?xf16>, %46 : tensor<128x1xi64>, %16 : tensor<128x1xi8>, %14 : tensor<128x1xf16>) outs(%13 : tensor<128x1xf16>) {hivm.vf_mode = #hivm.vf_mode<SIMT>, isVolatile = false} -> tensor<128x1xf16>
        %74 = tensor.empty() : tensor<128x1xf32>
        %75 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%73 : tensor<128x1xf16>) outs(%74 : tensor<128x1xf32>) -> tensor<128x1xf32>
        %76 = hivm.hir.vadd ins(%70, %75 : tensor<128x128xf32>, tensor<128x1xf32>) outs(%21 : tensor<128x128xf32>) broadcast = [1] -> tensor<128x128xf32>
        %77 = tensor.empty() : tensor<1x128xi64>
        %78 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%72 : tensor<1x128xi32>) outs(%77 : tensor<1x128xi64>) -> tensor<1x128xi64>
        %79 = hivm.hir.indirect_load ins(%arg12 : memref<?xf32>, %78 : tensor<1x128xi64>, %12 : tensor<1x128xi8>, %10 : tensor<1x128xf32>) outs(%9 : tensor<1x128xf32>) {hivm.vf_mode = #hivm.vf_mode<SIMT>, isVolatile = false} -> tensor<1x128xf32>
        %80 = hivm.hir.vadd ins(%76, %79 : tensor<128x128xf32>, tensor<1x128xf32>) outs(%21 : tensor<128x128xf32>) broadcast = [0] -> tensor<128x128xf32>
        %81 = tensor.empty() : tensor<1x128xi1>
        %82 = hivm.hir.vcmp ins(%arg22, %c277_i32 : tensor<1x128xi32>, i32) outs(%81 : tensor<1x128xi1>) compare_mode = <lt> -> tensor<1x128xi1>
        %83 = arith.index_cast %38 : i32 to index
        %84 = affine.apply #map1()[%83]
        %85 = arith.maxsi %83, %c277 : index
        %86 = arith.minsi %84, %85 : index
        %87 = affine.apply #map2()[%86, %83]
        %extracted_slice_17 = tensor.extract_slice %80[0, 0] [128, %87] [1, 1] : tensor<128x128xf32> to tensor<128x?xf32>
        %inserted_slice = tensor.insert_slice %extracted_slice_17 into %22[0, 0] [128, %87] [1, 1] : tensor<128x?xf32> into tensor<128x128xf32>
        %88 = tensor.empty() : tensor<1x128xi16>
        %89 = hivm.hir.vsel ins(%true, %cst_9, %cst_2 : i1, tensor<1x128xi16>, tensor<1x128xi16>) outs(%88 : tensor<1x128xi16>) -> tensor<1x128xi16>
        %90 = hivm.hir.vsel ins(%false, %cst_9, %cst_2 : i1, tensor<1x128xi16>, tensor<1x128xi16>) outs(%88 : tensor<1x128xi16>) -> tensor<1x128xi16>
        %91 = hivm.hir.vsel ins(%82, %89, %90 : tensor<1x128xi1>, tensor<1x128xi16>, tensor<1x128xi16>) outs(%88 : tensor<1x128xi16>) -> tensor<1x128xi16>
        %92 = hivm.hir.vcmp ins(%91, %c0_i16 : tensor<1x128xi16>, i16) outs(%81 : tensor<1x128xi1>) compare_mode = <ne> -> tensor<1x128xi1>
        %collapsed = tensor.collapse_shape %92 [[0, 1]] : tensor<1x128xi1> into tensor<128xi1>
        %93 = tensor.empty() : tensor<128xf16>
        %94 = hivm.hir.vsel ins(%collapsed, %cst, %cst_4 : tensor<128xi1>, f16, f16) outs(%93 : tensor<128xf16>) -> tensor<128xf16>
        %expanded_18 = tensor.expand_shape %94 [[0, 1]] output_shape [1, 128] : tensor<128xf16> into tensor<1x128xf16>
        %95 = tensor.empty() : tensor<128x128xf16>
        %96 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%expanded_18 : tensor<1x128xf16>) outs(%95 : tensor<128x128xf16>) broadcast_dims = [0] -> tensor<128x128xf16>
        %97 = tensor.empty() : tensor<128x128xi1>
        %98 = hivm.hir.vcmp ins(%96, %cst_4 : tensor<128x128xf16>, f16) outs(%97 : tensor<128x128xi1>) compare_mode = <ne> -> tensor<128x128xi1>
        %99 = hivm.hir.vsel ins(%98, %inserted_slice, %cst_6 : tensor<128x128xi1>, tensor<128x128xf32>, f32) outs(%21 : tensor<128x128xf32>) -> tensor<128x128xf32>
        %100 = hivm.hir.vmul ins(%99, %cst_5 : tensor<128x128xf32>, f32) outs(%21 : tensor<128x128xf32>) -> tensor<128x128xf32>
        %101 = hivm.hir.bitcast %100 : tensor<128x128xf32> -> tensor<128x128xi32>
        %102 = tensor.empty() : tensor<128x128xi32>
        %103 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%c2147483647_i32 : i32) outs(%102 : tensor<128x128xi32>) -> tensor<128x128xi32>
        %104 = hivm.hir.vand ins(%101, %103 : tensor<128x128xi32>, tensor<128x128xi32>) outs(%102 : tensor<128x128xi32>) -> tensor<128x128xi32>
        %105 = hivm.hir.vadd ins(%104, %c-2139095040_i32 : tensor<128x128xi32>, i32) outs(%102 : tensor<128x128xi32>) -> tensor<128x128xi32>
        %106 = hivm.hir.vmin ins(%105, %c1_i32 : tensor<128x128xi32>, i32) outs(%105 : tensor<128x128xi32>) -> tensor<128x128xi32>
        %107 = hivm.hir.vrelu ins(%106 : tensor<128x128xi32>) outs(%106 : tensor<128x128xi32>) -> tensor<128x128xi32>
        %108 = hivm.hir.vcast {enable_overflow = false, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%107 : tensor<128x128xi32>) outs(%21 : tensor<128x128xf32>) -> tensor<128x128xf32>
        %109 = hivm.hir.vcmp ins(%108, %cst_3 : tensor<128x128xf32>, f32) outs(%97 : tensor<128x128xi1>) compare_mode = <ne> -> tensor<128x128xi1>
        %110 = hivm.hir.vsel ins(%109, %cst_6, %100 : tensor<128x128xi1>, f32, tensor<128x128xf32>) outs(%21 : tensor<128x128xf32>) -> tensor<128x128xf32>
        %expanded_19 = tensor.expand_shape %23 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
        %111 = hivm.hir.vreduce <max> ins(%110 : tensor<128x128xf32>) outs(%expanded_19 : tensor<128x1xf32>) reduce_dims = [1] -> tensor<128x1xf32>
        %collapsed_20 = tensor.collapse_shape %111 [[0, 1]] : tensor<128x1xf32> into tensor<128xf32>
        %112 = hivm.hir.bitcast %arg21 : tensor<128xf32> -> tensor<128xi32>
        %113 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%c2147483647_i32 : i32) outs(%27 : tensor<128xi32>) -> tensor<128xi32>
        %114 = hivm.hir.vand ins(%112, %113 : tensor<128xi32>, tensor<128xi32>) outs(%27 : tensor<128xi32>) -> tensor<128xi32>
        %115 = hivm.hir.vadd ins(%114, %c-2139095040_i32 : tensor<128xi32>, i32) outs(%27 : tensor<128xi32>) -> tensor<128xi32>
        %116 = hivm.hir.vmin ins(%115, %c1_i32 : tensor<128xi32>, i32) outs(%115 : tensor<128xi32>) -> tensor<128xi32>
        %117 = hivm.hir.vmax ins(%116, %c0_i32 : tensor<128xi32>, i32) outs(%116 : tensor<128xi32>) -> tensor<128xi32>
        %118 = hivm.hir.vcast {enable_overflow = false, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%117 : tensor<128xi32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
        %119 = tensor.empty() : tensor<128xi1>
        %120 = hivm.hir.vcmp ins(%118, %cst_3 : tensor<128xf32>, f32) outs(%119 : tensor<128xi1>) compare_mode = <ne> -> tensor<128xi1>
        %121 = hivm.hir.vsel ins(%120, %cst_6, %arg21 : tensor<128xi1>, f32, tensor<128xf32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
        %122 = hivm.hir.bitcast %collapsed_20 : tensor<128xf32> -> tensor<128xi32>
        %123 = hivm.hir.vand ins(%122, %113 : tensor<128xi32>, tensor<128xi32>) outs(%27 : tensor<128xi32>) -> tensor<128xi32>
        %124 = hivm.hir.vadd ins(%123, %c-2139095040_i32 : tensor<128xi32>, i32) outs(%27 : tensor<128xi32>) -> tensor<128xi32>
        %125 = hivm.hir.vmin ins(%124, %c1_i32 : tensor<128xi32>, i32) outs(%124 : tensor<128xi32>) -> tensor<128xi32>
        %126 = hivm.hir.vrelu ins(%125 : tensor<128xi32>) outs(%125 : tensor<128xi32>) -> tensor<128xi32>
        %127 = hivm.hir.vcast {enable_overflow = false, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%126 : tensor<128xi32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
        %128 = hivm.hir.vcmp ins(%127, %cst_3 : tensor<128xf32>, f32) outs(%119 : tensor<128xi1>) compare_mode = <ne> -> tensor<128xi1>
        %129 = hivm.hir.vsel ins(%128, %cst_6, %collapsed_20 : tensor<128xi1>, f32, tensor<128xf32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
        %130 = hivm.hir.vmax ins(%121, %129 : tensor<128xf32>, tensor<128xf32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
        %131 = hivm.hir.vcmp ins(%130, %cst_6 : tensor<128xf32>, f32) outs(%119 : tensor<128xi1>) -> tensor<128xi1>
        %132 = hivm.hir.vsel ins(%131, %cst_3, %130 : tensor<128xi1>, f32, tensor<128xf32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
        %133 = hivm.hir.vsub ins(%arg21, %132 : tensor<128xf32>, tensor<128xf32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
        %134 = hivm.hir.vmul ins(%133, %cst_1 : tensor<128xf32>, f32) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
        %135 = hivm.hir.vexp ins(%134 : tensor<128xf32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
        %expanded_21 = tensor.expand_shape %132 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
        %136 = hivm.hir.vsub ins(%100, %expanded_21 : tensor<128x128xf32>, tensor<128x1xf32>) outs(%21 : tensor<128x128xf32>) broadcast = [1] -> tensor<128x128xf32>
        %137 = hivm.hir.vmul ins(%136, %cst_1 : tensor<128x128xf32>, f32) outs(%21 : tensor<128x128xf32>) -> tensor<128x128xf32>
        %138 = hivm.hir.vexp ins(%137 : tensor<128x128xf32>) outs(%21 : tensor<128x128xf32>) -> tensor<128x128xf32>
        %139 = hivm.hir.vmul ins(%arg20, %135 : tensor<128xf32>, tensor<128xf32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
        %expanded_22 = tensor.expand_shape %18 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
        %140 = hivm.hir.vreduce <sum> ins(%138 : tensor<128x128xf32>) outs(%expanded_22 : tensor<128x1xf32>) reduce_dims = [1] -> tensor<128x1xf32>
        %collapsed_23 = tensor.collapse_shape %140 [[0, 1]] : tensor<128x1xf32> into tensor<128xf32>
        %141 = hivm.hir.vadd ins(%139, %collapsed_23 : tensor<128xf32>, tensor<128xf32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
        %expanded_24 = tensor.expand_shape %135 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
        %142 = hivm.hir.vmul ins(%arg19, %expanded_24 : tensor<128x16xf32>, tensor<128x1xf32>) outs(%19 : tensor<128x16xf32>) broadcast = [1] -> tensor<128x16xf32>
        %143 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%138 : tensor<128x128xf32>) outs(%95 : tensor<128x128xf16>) -> tensor<128x128xf16>
        %expanded_25 = tensor.expand_shape %143 [[0], [1, 2]] output_shape [128, 8, 16] : tensor<128x128xf16> into tensor<128x8x16xf16>
        %144 = tensor.empty() : tensor<8x128x16xf16>
        %145 = hivm.hir.vtranspose ins(%expanded_25 : tensor<128x8x16xf16>) outs(%144 : tensor<8x128x16xf16>) permutation = [1, 0, 2] -> tensor<8x128x16xf16>
        %expanded_26 = tensor.expand_shape %145 [[0], [1, 2], [3]] output_shape [8, 8, 16, 16] : tensor<8x128x16xf16> into tensor<8x8x16x16xf16>
        %alloc_27 = memref.alloc() : memref<8x8x16x16xf16, #hivm.address_space<cbuf>>
        annotation.mark %alloc_27 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<8x8x16x16xf16, #hivm.address_space<cbuf>>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
        hivm.hir.copy ins(%expanded_26 : tensor<8x8x16x16xf16>) outs(%alloc_27 : memref<8x8x16x16xf16, #hivm.address_space<cbuf>>) {"hivm.inserted-copy"}
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE1>] flag = 3
        %alloc_28 = memref.alloc() : memref<128x16xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_28 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<128x16xf32, #hivm.address_space<ub>>
        %memspacecast_29 = memref.memory_space_cast %alloc_28 : memref<128x16xf32, #hivm.address_space<ub>> to memref<128x16xf32>
        %146 = bufferization.to_tensor %memspacecast_29 restrict writable : memref<128x16xf32>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 2
        %147 = hivm.hir.vadd ins(%146, %142 : tensor<128x16xf32>, tensor<128x16xf32>) outs(%19 : tensor<128x16xf32>) -> tensor<128x16xf32>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_V>, <PIPE_FIX>] flag = 0
        %148 = arith.divsi %arg18, %c8388608_i32 : i32
        %149 = arith.index_cast %148 : i32 to index
        %150 = affine.apply #map4()[%36, %149]
        %reinterpret_cast_30 = memref.reinterpret_cast %arg8 to offset: [%150], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
        %151 = memref.load %reinterpret_cast_30[%c0] : memref<1xi32, strided<[1], offset: ?>>
        %152 = arith.addi %148, %c1_i32 : i32
        %153 = arith.cmpi slt, %152, %39 : i32
        %154 = affine.apply #map5()[%36, %149]
        %reinterpret_cast_31 = memref.reinterpret_cast %arg8 to offset: [%154], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
        %155 = memref.load %reinterpret_cast_31[%c0] : memref<1xi32, strided<[1], offset: ?>>
        %156 = tensor.empty() : tensor<1xi1>
        %inserted = tensor.insert %153 into %156[%c0] : tensor<1xi1>
        %157 = tensor.empty() : tensor<1xi32>
        %inserted_32 = tensor.insert %155 into %157[%c0] : tensor<1xi32>
        %158 = hivm.hir.vsel ins(%inserted, %inserted_32, %c0_i32 : tensor<1xi1>, tensor<1xi32>, i32) outs(%157 : tensor<1xi32>) -> tensor<1xi32>
        %extracted = tensor.extract %158[%c0] {"DuplicateTensorExtractForCube::visitedLabel" = 1 : i32} : tensor<1xi32>
        %159 = memref_ext.alloc_workspace() from %arg1 offset = [%c0] : from memref<?xi8> to memref<1xi32>
        %160 = bufferization.to_tensor %159 restrict writable : memref<1xi32>
        hivm.hir.sync_block_wait[<VECTOR>, <PIPE_S>, <PIPE_MTE3>] flag = 0
        %161 = hivm.hir.store ins(%158 : tensor<1xi32>) outs(%160 : tensor<1xi32>) {"hivm.inserted-store"} -> tensor<1xi32>
        hivm.hir.sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_S>] flag = 2
        annotation.mark %161 {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<1xi32>
        %162 = arith.addi %arg18, %c1_i32 : i32
        %163 = arith.remsi %162, %c8388608_i32 : i32
        %164 = arith.cmpi eq, %163, %c0_i32 : i32
        %165 = arith.subi %extracted, %151 : i32
        %166 = arith.muli %165, %c1073741824_i32 : i32
        %167 = arith.subi %166, %c1073741696_i32 : i32
        %168 = arith.extui %164 : i1 to i32
        %169 = arith.muli %167, %168 : i32
        %170 = arith.subi %c1_i32, %168 : i32
        %171 = arith.muli %170, %c128_i32 : i32
        %172 = arith.addi %169, %171 : i32
        %173 = hivm.hir.vadd ins(%arg22, %172 : tensor<1x128xi32>, i32) outs(%71 : tensor<1x128xi32>) -> tensor<1x128xi32>
        %174 = arith.addi %arg23, %172 : i32
        scf.yield %147, %141, %130, %173, %174 : tensor<128x16xf32>, tensor<128xf32>, tensor<128xf32>, tensor<1x128xi32>, i32
      } {fixpipe_for_mmad_result_already_inserted = true}
      %48 = tensor.empty() : tensor<128xi1>
      %49 = hivm.hir.vcmp ins(%47#1, %cst_3 : tensor<128xf32>, f32) outs(%48 : tensor<128xi1>) -> tensor<128xi1>
      %50 = hivm.hir.vsel ins(%49, %cst_8, %47#1 : tensor<128xi1>, f32, tensor<128xf32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
      %expanded_12 = tensor.expand_shape %50 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
      %51 = hivm.hir.vdiv ins(%47#0, %expanded_12 : tensor<128x16xf32>, tensor<128x1xf32>) outs(%19 : tensor<128x16xf32>) broadcast = [1] -> tensor<128x16xf32>
      %52 = arith.index_cast %25 : i32 to index
      %53 = arith.index_cast %24 : i32 to index
      %54 = affine.apply #map6()[%53, %52, %31]
      %reinterpret_cast_13 = memref.reinterpret_cast %arg13 to offset: [%54], sizes: [128, 16], strides: [16, 1] : memref<?xf16> to memref<128x16xf16, strided<[16, 1], offset: ?>>
      %55 = tensor.empty() : tensor<128x16xf16>
      %56 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%51 : tensor<128x16xf32>) outs(%55 : tensor<128x16xf16>) -> tensor<128x16xf16>
      %57 = arith.minsi %35, %c128 : index
      %58 = arith.maxsi %57, %c0 : index
      %extracted_slice = tensor.extract_slice %56[0, 0] [%58, 16] [1, 1] : tensor<128x16xf16> to tensor<?x16xf16>
      %subview = memref.subview %reinterpret_cast_13[0, 0] [%58, 16] [1, 1] : memref<128x16xf16, strided<[16, 1], offset: ?>> to memref<?x16xf16, strided<[16, 1], offset: ?>>
      hivm.hir.store ins(%extracted_slice : tensor<?x16xf16>) outs(%subview : memref<?x16xf16, strided<[16, 1], offset: ?>>)
      %59 = arith.muli %6, %c4_i32 : i32
      %60 = arith.addi %59, %8 : i32
      %61 = arith.muli %60, %c277_i32 : i32
      %62 = arith.index_cast %61 : i32 to index
      %63 = affine.apply #map4()[%62, %31]
      %reinterpret_cast_14 = memref.reinterpret_cast %arg5 to offset: [%63], sizes: [128], strides: [1] : memref<?xf32> to memref<128xf32, strided<[1], offset: ?>>
      %64 = hivm.hir.vln ins(%50 : tensor<128xf32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
      %65 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_0 : f32) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
      %66 = hivm.hir.vln ins(%65 : tensor<128xf32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
      %67 = hivm.hir.vdiv ins(%64, %66 : tensor<128xf32>, tensor<128xf32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
      %68 = hivm.hir.vadd ins(%47#2, %67 : tensor<128xf32>, tensor<128xf32>) outs(%17 : tensor<128xf32>) -> tensor<128xf32>
      %extracted_slice_15 = tensor.extract_slice %68[0] [%35] [1] : tensor<128xf32> to tensor<?xf32>
      %subview_16 = memref.subview %reinterpret_cast_14[0] [%35] [1] : memref<128xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
      hivm.hir.store ins(%extracted_slice_15 : tensor<?xf32>) outs(%subview_16 : memref<?xf32, strided<[1], offset: ?>>)
      hivm.hir.set_ctrl true at ctrl[60]
    } {autoblockify.subloop}
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_S>, <PIPE_MTE3>] flag = 0
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_MTE1>, <PIPE_MTE3>] flag = 1
    return
  }
}

// -----
// Nested scf.if yields bufferization.to_tensor from ping-pong UB buffers.
// Sub-block tiling must bubble slices through those to_tensor ops and tile
// the ping-pong buffers along dim 0 (32 -> 16 per sub-block).
// The AIC reads the full L1 buffer. Each sub-block writes its own columns.
// CHECK: #[[$COL_OFFSET:[a-zA-Z0-9_]+]] = affine_map<()[s0] -> (s0 * 16)>
// CHECK-LABEL: func.func @if_to_tensor_bubble_up_slice_aiv
// CHECK: scf.for %[[BLOCK:[^ ]+]] =
// CHECK: %[[OFFSET:.*]] = affine.apply #[[$COL_OFFSET]]()[%[[BLOCK]]]
// CHECK: %[[L1:.*]] = memref.alloc() : memref<32x32xf32, #hivm.address_space<cbuf>>
// CHECK: annotation.mark %[[L1]] {{.*}}#hivm.tightly_coupled_buffer<0>
// CHECK: scf.if {{.*}} -> (tensor<16xi32>) {
// CHECK: bufferization.to_tensor {{.*}} restrict writable : memref<16xi32>
// CHECK: %[[TILE:.*]] = memref.subview %[[L1]][0, %[[OFFSET]]] [32, 16] [1, 1]
// CHECK: %[[DEST:.*]] = memref.memory_space_cast %[[TILE]]
// CHECK: hivm.hir.copy ins({{.*}} : tensor<32x16xf32>) outs(%[[DEST]] : memref<32x16xf32, strided<[32, 1], offset: ?>>) {tiled_op}
// CHECK: map_for_to_forall
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @if_to_tensor_bubble_up_slice_aiv() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c32_i32 = arith.constant 32 : i32
    %c64_i32 = arith.constant 64 : i32
    %empty_i32 = tensor.empty() : tensor<32xi32>
    %alloc = memref.alloc() : memref<32xi32, #hivm.address_space<cbuf>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<32xi32, #hivm.address_space<cbuf>>
    %mc0 = memref.memory_space_cast %alloc : memref<32xi32, #hivm.address_space<cbuf>> to memref<32xi32>
    %alloc1 = memref.alloc() : memref<32xi32, #hivm.address_space<ub>>
    %mc1 = memref.memory_space_cast %alloc1 : memref<32xi32, #hivm.address_space<ub>> to memref<32xi32>
    %alloc_cbuf = memref.alloc() : memref<32x32xf32, #hivm.address_space<cbuf>>
    annotation.mark %alloc_cbuf {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<32x32xf32, #hivm.address_space<cbuf>>
    %mc_cbuf = memref.memory_space_cast %alloc_cbuf : memref<32x32xf32, #hivm.address_space<cbuf>> to memref<32x32xf32>
    scf.for %i = %c0_i32 to %c64_i32 step %c32_i32 : i32 {
      hivm.hir.copy ins(%empty_i32 : tensor<32xi32>) outs(%mc0 : memref<32xi32>)
      %parity = arith.remsi %i, %c2_i32 : i32
      %use_first = arith.cmpi eq, %parity, %c0_i32 : i32
      %loaded = scf.if %use_first -> (tensor<32xi32>) {
        %t = bufferization.to_tensor %mc0 restrict writable : memref<32xi32>
        scf.yield %t : tensor<32xi32>
      } else {
        %t = bufferization.to_tensor %mc1 restrict writable : memref<32xi32>
        scf.yield %t : tensor<32xi32>
      }
      %expanded = tensor.expand_shape %loaded [[0, 1]] output_shape [1, 32] : tensor<32xi32> into tensor<1x32xi32>
      %empty_brc = tensor.empty() : tensor<32x32xi32>
      %brc = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%expanded : tensor<1x32xi32>) outs(%empty_brc : tensor<32x32xi32>) broadcast_dims = [0] -> tensor<32x32xi32>
      %empty_f32 = tensor.empty() : tensor<32x32xf32>
      %cast = hivm.hir.vcast ins(%brc : tensor<32x32xi32>) outs(%empty_f32 : tensor<32x32xf32>) -> tensor<32x32xf32>
      hivm.hir.copy ins(%cast : tensor<32x32xf32>) outs(%mc_cbuf : memref<32x32xf32>)
    }
    return
  }
}

// -----
// scf.while carrying a tensor plus i32 counters must tile the tensor to 16x32.
// Inner scf.for with hivm.hir.copy is not required once the outer loop is gone.
// CHECK-LABEL: func.func @tile_and_bind_while_carried_tensor
// CHECK: scf.while
// CHECK-SAME: tensor<16x32xf32>
// CHECK-NOT: tile_and_bind_subblock_reverted

module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @tile_and_bind_while_carried_tensor(%lim: i32) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
    %c0_i32 = arith.constant 0 : i32
    %c32_i32 = arith.constant 32 : i32
    %cst = arith.constant 0.0 : f32
    %lim2 = arith.minsi %lim, %c32_i32 : i32
    %empty = tensor.empty() : tensor<32x32xf32>
    %init = hivm.hir.vbrc ins(%cst : f32) outs(%empty : tensor<32x32xf32>) -> tensor<32x32xf32>
    %alloc = memref.alloc() : memref<32x32xf32, #hivm.address_space<cbuf>>
    annotation.mark %alloc {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<32x32xf32, #hivm.address_space<cbuf>>
    %cast = memref.memory_space_cast %alloc : memref<32x32xf32, #hivm.address_space<cbuf>> to memref<32x32xf32>
    %w:2 = scf.while (%t = %init, %c = %c0_i32) : (tensor<32x32xf32>, i32) -> (tensor<32x32xf32>, i32) {
      %cond = arith.cmpi slt, %c, %lim2 : i32
      scf.condition(%cond) %t, %c : tensor<32x32xf32>, i32
    } do {
    ^bb0(%t: tensor<32x32xf32>, %c: i32):
      hivm.hir.copy ins(%t : tensor<32x32xf32>) outs(%cast : memref<32x32xf32>)
      %ub = bufferization.to_tensor %cast restrict writable : memref<32x32xf32>
      %nc = arith.addi %c, %c32_i32 : i32
      scf.yield %ub, %nc : tensor<32x32xf32>, i32
    }
    return
  }
}

// -----
// Regbase mix AIV: nested scf.while carrying a tensor must not leave
// extract_slice/insert_slice at the start of the while after region when
// cancel-out insert slices are tagged during subtiling.
// CHECK-LABEL: func.func @while_carried_tensor_no_cancel_out_slices
// CHECK: scf.while
// CHECK: } do {
// CHECK: ^bb0(
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: tensor.insert_slice
// CHECK: memref.alloc
// CHECK: hivm.hir.vadd ins({{.*}}, %arg{{[0-9]+}} :
// CHECK: scf.while
// CHECK: } do {
// CHECK: ^bb0(
// CHECK-NOT: tensor.extract_slice
// CHECK-NOT: tensor.insert_slice
// CHECK: memref.alloc
// CHECK: hivm.hir.vadd ins({{.*}}, %arg{{[0-9]+}} :
// CHECK-NOT: tensor.insert_slice

module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @while_carried_tensor_no_cancel_out_slices(%out: memref<16x16xi32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c3_i32 = arith.constant 3 : i32
    %c0_i32 = arith.constant 0 : i32
    %empty = tensor.empty() : tensor<16x16xi32>
    %init = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%c0_i32 : i32) outs(%empty : tensor<16x16xi32>) -> tensor<16x16xi32>
    %trip = arith.constant 4 : i32
    %w0:2 = scf.while (%t = %init, %c = %trip) : (tensor<16x16xi32>, i32) -> (tensor<16x16xi32>, i32) {
      %cond = arith.cmpi sgt, %c, %c0_i32 : i32
      scf.condition(%cond) %t, %c : tensor<16x16xi32>, i32
    } do {
    ^bb0(%t: tensor<16x16xi32>, %c: i32):
      %buf = memref.alloc() : memref<16x16xi32, #hivm.address_space<ub>>
      annotation.mark %buf {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<16x16xi32, #hivm.address_space<ub>>
      %tensor = bufferization.to_tensor %buf restrict writable : memref<16x16xi32, #hivm.address_space<ub>>
      %acc = hivm.hir.vadd ins(%tensor, %t : tensor<16x16xi32>, tensor<16x16xi32>) outs(%empty : tensor<16x16xi32>) -> tensor<16x16xi32>
      scf.yield %acc, %c0_i32 : tensor<16x16xi32>, i32
    }
    %start = arith.addi %w0#1, %c3_i32 : i32
    %w1:2 = scf.while (%t = %w0#0, %c = %start) : (tensor<16x16xi32>, i32) -> (tensor<16x16xi32>, i32) {
      %cond = arith.cmpi sgt, %c, %c0_i32 : i32
      scf.condition(%cond) %t, %c : tensor<16x16xi32>, i32
    } do {
    ^bb0(%t: tensor<16x16xi32>, %c: i32):
      %buf = memref.alloc() : memref<16x16xi32, #hivm.address_space<ub>>
      annotation.mark %buf {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<16x16xi32, #hivm.address_space<ub>>
      %tensor = bufferization.to_tensor %buf restrict writable : memref<16x16xi32, #hivm.address_space<ub>>
      %acc = hivm.hir.vadd ins(%tensor, %t : tensor<16x16xi32>, tensor<16x16xi32>) outs(%empty : tensor<16x16xi32>) -> tensor<16x16xi32>
      scf.yield %acc, %c0_i32 : tensor<16x16xi32>, i32
    }
    hivm.hir.store ins(%w1#0 : tensor<16x16xi32>) outs(%out : memref<16x16xi32>)
    return
  }
}

// -----
// Odd 1:2 sub-block split on 210x112 (105-wide tiles): nested dynamic
// extract-of-extract must bubble so load reaches workspace block arg.
// CHECK-LABEL: func.func @triton_dot_inner_tile_mix_aiv
// CHECK-NOT: tile_and_bind_subblock_reverted
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} {
// CHECK:   %{{.*}} = affine.apply
// CHECK:   %{{.*}} = tensor.extract_slice %{{.*}}{{\[}}%{{.*}}, 0] [105, 112] [1, 1] {to_be_bubbled_slice = 0 : i64}
// CHECK:   scf.for %{{.*}} iter_args(
// CHECK:     scf.for %{{.*}} iter_args(
// CHECK:       %[[WS:.*]] = tensor.extract_slice %{{.*}}[0, %{{.*}}, 0] [4, 105, 112] [1, 1, 1] {to_be_bubbled_slice = 1 : i64}
// CHECK:       %[[TILE:.*]] = tensor.extract_slice %[[WS]]
// CHECK:       %[[ODD:.*]] = tensor.extract_slice %[[TILE]]{{\[}}%{{.*}}, 0] {{\[}}%{{.*}}, 112] [1, 1] : tensor<105x112xf32> to tensor<?x112xf32>
// CHECK:       hivm.hir.load ins(%[[ODD]] : tensor<?x112xf32>)
// CHECK:       scf.yield
// CHECK:     scf.yield
// CHECK:   %{{.*}} = memref.subview %{{.*}}{{\[}}%{{.*}}, 0] [105, 112] [1, 1] {to_be_bubbled_slice = 0 : i64}
// CHECK:   hivm.hir.store ins(%{{.*}} : tensor<105x112xf32>) outs(%{{.*}} : memref<105x112xf32, strided<[112, 1], offset: ?>>) {tiled_op}
// CHECK: } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @triton_dot_inner_tile_mix_aiv(
      %workspace: tensor<4x210x112xf32>,
      %other: tensor<210x112xf32>,
      %init: tensor<210x112xf32>,
      %out: memref<210x112xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix", parallel_mode = "simd"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c105 = arith.constant 105 : index
    %c210 = arith.constant 210 : index
    %empty105 = tensor.empty() : tensor<105x112xf32>
    %acc_init = tensor.empty() : tensor<210x112xf32>
    %result:2 = scf.for %outer = %c0 to %c2 step %c1 iter_args(%acc0 = %init, %acc1 = %acc_init) -> (tensor<210x112xf32>, tensor<210x112xf32>) {
      %ws_full = tensor.extract_slice %workspace[%outer, 0, 0] [1, 210, 112] [1, 1, 1]
          : tensor<4x210x112xf32> to tensor<210x112xf32>
      %inner:2 = scf.for %iv = %c0 to %c210 step %c105 iter_args(%a0 = %acc0, %a1 = %acc_init) -> (tensor<210x112xf32>, tensor<210x112xf32>) {
        %tile_ws = tensor.extract_slice %ws_full[%iv, 0] [105, 112] [1, 1]
            : tensor<210x112xf32> to tensor<105x112xf32>
        %loaded = hivm.hir.load ins(%tile_ws : tensor<105x112xf32>) outs(%empty105 : tensor<105x112xf32>) -> tensor<105x112xf32>
        %tile_other = tensor.extract_slice %other[%iv, 0] [105, 112] [1, 1]
            : tensor<210x112xf32> to tensor<105x112xf32>
        %tile_acc0 = tensor.extract_slice %a0[%iv, 0] [105, 112] [1, 1]
            : tensor<210x112xf32> to tensor<105x112xf32>
        %v0 = hivm.hir.vadd ins(%loaded, %tile_other : tensor<105x112xf32>, tensor<105x112xf32>)
            outs(%tile_acc0 : tensor<105x112xf32>) -> tensor<105x112xf32>
        %ins0 = tensor.insert_slice %v0 into %a0[%iv, 0] [105, 112] [1, 1]
            : tensor<105x112xf32> into tensor<210x112xf32>
        %tile_acc1 = tensor.extract_slice %a1[%iv, 0] [105, 112] [1, 1]
            : tensor<210x112xf32> to tensor<105x112xf32>
        %v1 = hivm.hir.vadd ins(%v0, %tile_other : tensor<105x112xf32>, tensor<105x112xf32>)
            outs(%empty105 : tensor<105x112xf32>) -> tensor<105x112xf32>
        %v2 = hivm.hir.vadd ins(%tile_acc1, %v1 : tensor<105x112xf32>, tensor<105x112xf32>)
            outs(%tile_acc1 : tensor<105x112xf32>) -> tensor<105x112xf32>
        %ins1 = tensor.insert_slice %v2 into %a1[%iv, 0] [105, 112] [1, 1]
            : tensor<105x112xf32> into tensor<210x112xf32>
        scf.yield %ins0, %ins1 : tensor<210x112xf32>, tensor<210x112xf32>
      }
      scf.yield %inner#0, %inner#1 : tensor<210x112xf32>, tensor<210x112xf32>
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, multibuffer_unroll_factor = 4 : i32}
    %extracted = tensor.extract_slice %result#1[%c0, %c0] [210, 112] [1, 1]
        : tensor<210x112xf32> to tensor<210x112xf32>
    hivm.hir.store ins(%extracted : tensor<210x112xf32>) outs(%out : memref<210x112xf32>)
    return
  }
}

// -----

// 1:0 has no vector core at all, so it takes the same path as 0:1.
// CHECK-LABEL:   func.func @store_with_static_mask_ratio_1_0(
// CHECK:           hivm.hir.vln ins(%{{.*}} : tensor<64xf32>)
// CHECK:           scf.if
// CHECK:             hivm.hir.store
// CHECK:           } {limit_sub_block_id0}
// CHECK-NOT:       map_for_to_forall
func.func @store_with_static_mask_ratio_1_0(%arg0: tensor<64xf32>, %arg1: memref<64xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.core_ratio = #hivm.core_ratio<1, 0>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %0 = tensor.empty() : tensor<64xf32>
  %1 = hivm.hir.vln ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
  %extracted_slice = tensor.extract_slice %1[0] [1] [1] : tensor<64xf32> to tensor<1xf32>
  %subview = memref.subview %arg1[0] [1] [1] : memref<64xf32> to memref<1xf32>
  hivm.hir.store ins(%extracted_slice : tensor<1xf32>) outs(%subview : memref<1xf32>)
  return
}

// -----

// The default ratio must be indistinguishable from no ratio at all: 1:2 still
// splits. Without this case a gate that fired on the mere presence of
// `hivm.core_ratio` would pass every other test in this file.
// CHECK-LABEL:   func.func @store_with_static_mask_ratio_1_2(
// CHECK:           scf.for
// CHECK:             hivm.hir.vln ins(%{{.*}} : tensor<32xf32>)
// CHECK:             hivm.hir.store {{.*}} {tiled_op}
// CHECK:           } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
func.func @store_with_static_mask_ratio_1_2(%arg0: tensor<64xf32>, %arg1: memref<64xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.core_ratio = #hivm.core_ratio<1, 2>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %0 = tensor.empty() : tensor<64xf32>
  %1 = hivm.hir.vln ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
  %extracted_slice = tensor.extract_slice %1[0] [1] [1] : tensor<64xf32> to tensor<1xf32>
  %subview = memref.subview %arg1[0] [1] [1] : memref<64xf32> to memref<1xf32>
  hivm.hir.store ins(%extracted_slice : tensor<1xf32>) outs(%subview : memref<1xf32>)
  return
}

// -----
// Custom ops without gm_addr_args_indices must not be sub-block guarded.
// Derived from autoencoder_encoding_kernel float2ll_rd_fp32 / exp_fp32 pattern.
// CHECK-LABEL: func.func @custom_op_no_gm_addr_skip_guard
// CHECK-NOT: limit_sub_block_id0
// CHECK: %{{.*}} = hivm.hir.custom {{.*}}float2ll_rd_fp32
// CHECK: hivm.hir.vmax
// CHECK: %{{.*}} = hivm.hir.custom {{.*}}exp_fp32
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_op_no_gm_addr_skip_guard(%arg0: memref<1024xf32>)
      attributes {hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>,
                  hivm.part_of_mix, mix_mode = "mix"} {
    %cst = arith.constant 0.000000e+00 : f32
    %alloc = memref.alloc() : memref<1024xf32>
    %input = bufferization.to_tensor %alloc restrict writable : memref<1024xf32>
    %empty_i64 = tensor.empty() : tensor<1024xi64>
    %custom_i64 = hivm.hir.custom {arg_attrs = [], bitcode = "",
        hivm.inline_mode = #hivm.inline_mode<always_inline>,
        hivm.pipe = #hivm.pipe<PIPE_V>,
        hivm.tcore_type = #hivm.tcore_type<VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "float2ll_rd_fp32"}
        "float2ll_rd_fp32"
        ins(%input : tensor<1024xf32>) outs(%empty_i64 : tensor<1024xi64>)
        -> tensor<1024xi64>
    %empty_buf = tensor.empty() : tensor<1024xf32>
    %exp_input = hivm.hir.vmax ins(%input, %cst : tensor<1024xf32>, f32)
        outs(%empty_buf : tensor<1024xf32>) -> tensor<1024xf32>
    %empty_f32 = tensor.empty() : tensor<1024xf32>
    %custom_f32 = hivm.hir.custom {arg_attrs = [], bitcode = "",
        hivm.inline_mode = #hivm.inline_mode<always_inline>,
        hivm.pipe = #hivm.pipe<PIPE_V>,
        hivm.tcore_type = #hivm.tcore_type<VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "exp_fp32"}
        "exp_fp32"
        ins(%exp_input : tensor<1024xf32>) outs(%empty_f32 : tensor<1024xf32>)
        -> tensor<1024xf32>
    return
  }
}

// -----
// Custom ops with gm_addr_args_indices and tensor.empty() outs are sub-block
// guarded; the else branch yields the tied empty init operand.
// CHECK-LABEL: func.func @custom_op_gm_addr_gets_guard
// CHECK: %[[EMPTY_I64:.*]] = tensor.empty() : tensor<1024xi64>
// CHECK: %[[IF_I64:.*]] = scf.if %{{.*}} -> (tensor<1024xi64>) {
// CHECK:   %{{.*}} = hivm.hir.custom {{.*}}float2ll_rd_fp32
// CHECK:   scf.yield %{{.*}} : tensor<1024xi64>
// CHECK: } else {
// CHECK:   scf.yield %[[EMPTY_I64]] : tensor<1024xi64>
// CHECK: } {limit_sub_block_id0}
// CHECK: hivm.hir.vmax
// CHECK: %[[EMPTY_F32:.*]] = tensor.empty() : tensor<1024xf32>
// CHECK: %[[IF_F32:.*]] = scf.if %{{.*}} -> (tensor<1024xf32>) {
// CHECK:   %{{.*}} = hivm.hir.custom {{.*}}exp_fp32
// CHECK:   scf.yield %{{.*}} : tensor<1024xf32>
// CHECK: } else {
// CHECK:   scf.yield %[[EMPTY_F32]] : tensor<1024xf32>
// CHECK: } {limit_sub_block_id0}
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_op_gm_addr_gets_guard(%arg0: memref<1024xf32>)
      attributes {hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>,
                  hivm.part_of_mix, mix_mode = "mix"} {
    %cst = arith.constant 0.000000e+00 : f32
    %alloc = memref.alloc() : memref<1024xf32>
    %input = bufferization.to_tensor %alloc restrict writable : memref<1024xf32>
    %empty_i64 = tensor.empty() : tensor<1024xi64>
    %custom_i64 = hivm.hir.custom {arg_attrs = [], bitcode = "",
        gm_addr_args_indices = array<i32: 0>,
        hivm.inline_mode = #hivm.inline_mode<always_inline>,
        hivm.pipe = #hivm.pipe<PIPE_V>,
        hivm.tcore_type = #hivm.tcore_type<VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "float2ll_rd_fp32"}
        "float2ll_rd_fp32"
        ins(%input : tensor<1024xf32>) outs(%empty_i64 : tensor<1024xi64>)
        -> tensor<1024xi64>
    %empty_buf = tensor.empty() : tensor<1024xf32>
    %exp_input = hivm.hir.vmax ins(%input, %cst : tensor<1024xf32>, f32)
        outs(%empty_buf : tensor<1024xf32>) -> tensor<1024xf32>
    %empty_f32 = tensor.empty() : tensor<1024xf32>
    %custom_f32 = hivm.hir.custom {arg_attrs = [], bitcode = "",
        gm_addr_args_indices = array<i32: 0>,
        hivm.inline_mode = #hivm.inline_mode<always_inline>,
        hivm.pipe = #hivm.pipe<PIPE_V>,
        hivm.tcore_type = #hivm.tcore_type<VECTOR>,
        hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "exp_fp32"}
        "exp_fp32"
        ins(%exp_input : tensor<1024xf32>) outs(%empty_f32 : tensor<1024xf32>)
        -> tensor<1024xf32>
    return
  }
}

// -----
// CustomMacroOp without gm_addr_args_indices must not be sub-block guarded.
// CHECK-LABEL: func.func @custom_macro_no_gm_addr_skip_guard
// CHECK-NOT: limit_sub_block_id0
// CHECK: %{{.*}} = hivm.hir.custom_macro
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_macro_no_gm_addr_skip_guard(%arg0: memref<1024xf32>)
      attributes {hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>,
                  hivm.part_of_mix, mix_mode = "mix"} {
    %alloc = memref.alloc() : memref<1024xf32>
    %input = bufferization.to_tensor %alloc restrict writable : memref<1024xf32>
    %empty = tensor.empty() : tensor<1024xf32>
    %custom = hivm.hir.custom_macro
        {hivm.inline_mode = #hivm.inline_mode<always_inline>,
         hivm.pipe_in = #hivm.pipe<PIPE_V>, hivm.pipe_out = #hivm.pipe<PIPE_V>,
         hivm.tcore_type = #hivm.tcore_type<VECTOR>,
         hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "my_custom_macro"}
        "my_custom_macro"
        ins(%input : tensor<1024xf32>) outs(%empty : tensor<1024xf32>)
        -> tensor<1024xf32>
    return
  }
}

// -----
// CustomMacroOp with gm_addr_args_indices is sub-block guarded.
// CHECK-LABEL: func.func @custom_macro_gm_addr_gets_guard
// CHECK: scf.if %{{.*}} -> (tensor<1024xf32>) {
// CHECK:   %{{.*}} = hivm.hir.custom_macro
// CHECK:   scf.yield %{{.*}} : tensor<1024xf32>
// CHECK: } else {
// CHECK:   scf.yield %{{.*}} : tensor<1024xf32>
// CHECK: } {limit_sub_block_id0}
module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @custom_macro_gm_addr_gets_guard(%arg0: memref<1024xf32>)
      attributes {hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>,
                  hivm.part_of_mix, mix_mode = "mix"} {
    %alloc = memref.alloc() : memref<1024xf32>
    %input = bufferization.to_tensor %alloc restrict writable : memref<1024xf32>
    %empty = tensor.empty() : tensor<1024xf32>
    %custom = hivm.hir.custom_macro
        {gm_addr_args_indices = array<i32: 0>,
         hivm.inline_mode = #hivm.inline_mode<always_inline>,
         hivm.pipe_in = #hivm.pipe<PIPE_V>, hivm.pipe_out = #hivm.pipe<PIPE_V>,
         hivm.tcore_type = #hivm.tcore_type<VECTOR>,
         hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "my_custom_macro"}
        "my_custom_macro"
        ins(%input : tensor<1024xf32>) outs(%empty : tensor<1024xf32>)
        -> tensor<1024xf32>
    return
  }
}

// -----

// CHECK-LABEL: func.func @tile_materialize_in_destination(
// CHECK:         scf.for %[[IV:.*]] = {{.*}} {
// CHECK:           %[[EMPTY:.*]] = tensor.empty() : tensor<32x128xi32>
// CHECK:           %[[VALUE:.*]] = hivm.hir.vbrc {{.*}} outs(%[[EMPTY]] : tensor<32x128xi32>) -> tensor<32x128xi32>
// CHECK:           %[[ALLOC0:.*]] = memref.alloc() : memref<32x128xi32, #hivm.address_space<ub>>
// CHECK:           %[[BUFFER0:.*]] = memref.memory_space_cast %[[ALLOC0]] : memref<32x128xi32, #hivm.address_space<ub>> to memref<32x128xi32>
// CHECK:           %[[ALLOC1:.*]] = memref.alloc() : memref<32x128xi32, #hivm.address_space<ub>>
// CHECK:           %[[BUFFER1:.*]] = memref.memory_space_cast %[[ALLOC1]] : memref<32x128xi32, #hivm.address_space<ub>> to memref<32x128xi32>
// CHECK:           %[[SELECTED:.*]] = arith.select %{{.*}}, %[[BUFFER0]], %[[BUFFER1]] : memref<32x128xi32>
// CHECK:           bufferization.materialize_in_destination %[[VALUE]] in restrict writable %[[SELECTED]] {tiled_op} : (tensor<32x128xi32>, memref<32x128xi32>) -> ()
// CHECK:           %[[RESULT:.*]] = bufferization.to_tensor %[[SELECTED]] restrict writable : memref<32x128xi32>
// CHECK:           hivm.hir.store ins(%[[RESULT]] : tensor<32x128xi32>) outs({{.*}} : memref<32x128xi32, strided<[128, 1], offset: ?>>) {tiled_op}
// CHECK:         } {map_for_to_forall, mapping = [#hivm.sub_block<x>]}
module attributes {
  dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"ARCH", "dav-c310">>>,
  hivm.module_core_type = #hivm.module_core_type<MIX>
} {
  func.func @tile_materialize_in_destination(%output: memref<64x128xi32>,
                                               %condition: i1)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c0_i32 = arith.constant 0 : i32
    %empty = tensor.empty() : tensor<64x128xi32>
    %value = hivm.hir.vbrc ins(%c0_i32 : i32) outs(%empty : tensor<64x128xi32>) -> tensor<64x128xi32>
    %alloc0 = memref.alloc() : memref<64x128xi32, #hivm.address_space<ub>>
    %buffer0 = memref.memory_space_cast %alloc0 : memref<64x128xi32, #hivm.address_space<ub>> to memref<64x128xi32>
    %alloc1 = memref.alloc() : memref<64x128xi32, #hivm.address_space<ub>>
    %buffer1 = memref.memory_space_cast %alloc1 : memref<64x128xi32, #hivm.address_space<ub>> to memref<64x128xi32>
    %selected = arith.select %condition, %buffer0, %buffer1 : memref<64x128xi32>
    bufferization.materialize_in_destination %value in restrict writable %selected : (tensor<64x128xi32>, memref<64x128xi32>) -> ()
    %result = bufferization.to_tensor %selected restrict writable : memref<64x128xi32>
    hivm.hir.store ins(%result : tensor<64x128xi32>) outs(%output : memref<64x128xi32>)
    return
  }
}
// -----

// AIV-only: copy to 1x4x16x16 cbuf marks the last fractal axis NotAligned; a
// later vreduce reduce_dims=[0] on 16x64 shares the structural group. Reduce
// marking must not overwrite NotAligned (otherwise dim 3 is wrongly selected).
// Reduction-dim fallback is temporarily skipped, so the pass reverts instead
// of tiling another axis.
// CHECK:           hivm.tile_and_bind_subblock_reverted
// CHECK-NOT:       1x4x16x16{{.*}}tiling_dim = 3
// CHECK-NOT:       1x4x16x8

#map3 = affine_map<()[s0, s1] -> (s0 - s1)>
#map11 = affine_map<()[s0, s1, s2] -> (s0 * 8 + s1 + s2)>
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @reduce_mark_preserve_not_aligned_mix_aiv(%arg8: f32, %arg14: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<SIMD>, mix_mode = "mix", parallel_mode = "simd"} {
    %c16 = arith.constant 16 : index
    %c0 = arith.constant 0 : index
    %cst_0 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant 1.000000e+00 : f32
    %c8_i32 = arith.constant 8 : i32
    %c0_i32 = arith.constant 0 : i32
    %c16_i32 = arith.constant 16 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.muli %arg16, %arg17 : i32
      %7 = arith.divsi %c0_i32, %0 : i32
      %8 = arith.remsi %7, %arg18 : i32
      %9 = arith.divsi %8, %c8_i32 : i32
      %10 = arith.remsi %8, %c8_i32 : i32
      %11 = arith.muli %9, %arg15 : i32
    %alloc = memref.alloc() : memref<64x64xf32>
    %44 = bufferization.to_tensor %alloc restrict writable : memref<64x64xf32>
    %alloc_6 = memref.alloc() : memref<64xf32>
    %55 = bufferization.to_tensor %alloc_6 restrict writable : memref<64xf32>
    %alloc_10 = memref.alloc() : memref<64xf16>
    %58 = bufferization.to_tensor %alloc_10 restrict writable : memref<64xf16>
    %alloc_12 = memref.alloc() : memref<64xf16>
    %59 = bufferization.to_tensor %alloc_12 restrict writable : memref<64xf16>
    %60 = arith.muli %11, %c8_i32 : i32
    %64 = arith.index_cast %60 : i32 to index
    %65 = arith.index_cast %10 : i32 to index
    %expanded = tensor.expand_shape %58 [[0, 1]] output_shape [1, 64] : tensor<64xf16> into tensor<1x64xf16>
    %67 = tensor.empty() : tensor<16x64xf16>
    %expanded_13 = tensor.expand_shape %59 [[0, 1]] output_shape [1, 64] : tensor<64xf16> into tensor<1x64xf16>
    %alloc_15 = memref.alloc() : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
    annotation.mark %alloc_15 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
    %alloc_16 = memref.alloc() : memref<1x4x16x16xf16, #hivm.address_space<cbuf>>
    annotation.mark %alloc_16 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<1x4x16x16xf16, #hivm.address_space<cbuf>>
    %alloc_17 = memref.alloc() : memref<4x1x16x16xf16, #hivm.address_space<cbuf>>
    annotation.mark %alloc_17 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<3>} : memref<4x1x16x16xf16, #hivm.address_space<cbuf>>
    %alloc_18 = memref.alloc() : memref<16x64xf32, #hivm.address_space<ub>>
    annotation.mark %alloc_18 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<4>} : memref<16x64xf32, #hivm.address_space<ub>>
    %alloc_19 = memref.alloc() : memref<64x64xf32, #hivm.address_space<ub>>
    annotation.mark %alloc_19 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<5>} : memref<64x64xf32, #hivm.address_space<ub>>
    %alloc_23 = memref.alloc() : memref<16x64xf16, #hivm.address_space<ub>>
    %memspacecast_24 = memref.memory_space_cast %alloc_23 : memref<16x64xf16, #hivm.address_space<ub>> to memref<16x64xf16>
    %68:2 = scf.for %arg20 = %c0_i32 to %c1_i32 step %c1_i32 iter_args(%arg21 = %44, %arg22 = %55) -> (tensor<64x64xf32>, tensor<64xf32>)  : i32 {
        %69 = tensor.empty() : tensor<64x64xf16>
        %70 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%arg21 : tensor<64x64xf32>) outs(%69 : tensor<64x64xf16>) -> tensor<64x64xf16>
        %expanded_29 = tensor.expand_shape %70 [[0], [1, 2]] output_shape [64, 4, 16] : tensor<64x64xf16> into tensor<64x4x16xf16>
        %77 = tensor.empty() : tensor<4x64x16xf16>
        %78 = hivm.hir.vtranspose ins(%expanded_29 : tensor<64x4x16xf16>) outs(%77 : tensor<4x64x16xf16>) permutation = [1, 0, 2] -> tensor<4x64x16xf16>
        %expanded_30 = tensor.expand_shape %78 [[0], [1, 2], [3]] output_shape [4, 4, 16, 16] : tensor<4x64x16xf16> into tensor<4x4x16x16xf16>
        hivm.hir.copy ins(%expanded_30 : tensor<4x4x16x16xf16>) outs(%alloc_15 : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>)
        %79 = arith.muli %arg20, %c16_i32 : i32
        %80 = arith.maxsi %79, %c0_i32 : i32
        %81 = arith.index_cast %80 : i32 to index
        %82 = arith.index_cast %arg15 : i32 to index
        %alloc_32 = memref.alloc() : memref<16x64xf16>
        %93 = arith.subi %c0_i32, %79 : i32
        %94 = arith.maxsi %93, %c0_i32 : i32
        %95 = arith.index_cast %94 : i32 to index
        %101 = bufferization.to_tensor %alloc_32 restrict writable : memref<16x64xf16>
        %102 = tensor.empty() : tensor<64x16xf16>
        %103 = hivm.hir.vtranspose ins(%101 : tensor<16x64xf16>) outs(%102 : tensor<64x16xf16>) permutation = [1, 0] -> tensor<64x16xf16>
        %104 = arith.constant 1.000000e+00 : f16
        %105 = hivm.hir.vmul ins(%103, %104 : tensor<64x16xf16>, f16) outs(%102 : tensor<64x16xf16>) -> tensor<64x16xf16>
        %expanded_35 = tensor.expand_shape %105 [[0, 1, 2], [3]] output_shape [1, 4, 16, 16] : tensor<64x16xf16> into tensor<1x4x16x16xf16>
        hivm.hir.copy ins(%expanded_35 : tensor<1x4x16x16xf16>) outs(%alloc_16 : memref<1x4x16x16xf16, #hivm.address_space<cbuf>>)
        hivm.hir.copy ins(%101 : tensor<16x64xf16>) outs(%memspacecast_24 : memref<16x64xf16>)
        %108 = bufferization.to_tensor %memspacecast_24 restrict writable : memref<16x64xf16>
        %memspacecast_36 = memref.memory_space_cast %alloc_18 : memref<16x64xf32, #hivm.address_space<ub>> to memref<16x64xf32>
        %109 = bufferization.to_tensor %memspacecast_36 restrict writable : memref<16x64xf32>
        %111 = affine.apply #map11()[%81, %64, %65]
        %reinterpret_cast_41 = memref.reinterpret_cast %arg14 to offset: [%111], sizes: [16, 1], strides: [8, 1] : memref<?xf32> to memref<16x1xf32, strided<[8, 1], offset: ?>>
        %alloc_42 = memref.alloc() : memref<16x64xf16>
        %126 = bufferization.to_tensor %alloc_42 restrict writable : memref<16x64xf16>
        %127 = tensor.empty() : tensor<16xf32>
        %128 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_0 : f32) outs(%127 : tensor<16xf32>) -> tensor<16xf32>
        %129 = affine.apply #map3()[%82, %81]
        %130 = arith.maxsi %129, %c0 : index
        %131 = arith.minsi %130, %c16 : index
        %132 = arith.minsi %95, %131 : index
        %133 = affine.apply #map3()[%131, %132]
        %subview_47 = memref.subview %reinterpret_cast_41[0, 0] [%133, 1] [1, 1] : memref<16x1xf32, strided<[8, 1], offset: ?>> to memref<?x1xf32, strided<[8, 1], offset: ?>>
        %expanded_49 = tensor.expand_shape %128 [[0, 1]] output_shape [16, 1] : tensor<16xf32> into tensor<16x1xf32>
        %134 = hivm.hir.vreduce <sum> ins(%109 : tensor<16x64xf32>) outs(%expanded_49 : tensor<16x1xf32>) reduce_dims = [1] -> tensor<16x1xf32>
        %135 = tensor.empty() : tensor<16x1xf32>
        %137 = tensor.empty() : tensor<16x64xf32>
        %144 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_2 : f32) outs(%135 : tensor<16x1xf32>) -> tensor<16x1xf32>
        %145 = hivm.hir.vdiv ins(%144, %134 : tensor<16x1xf32>, tensor<16x1xf32>) outs(%135 : tensor<16x1xf32>) -> tensor<16x1xf32>
        %146 = hivm.hir.vmul ins(%109, %145 : tensor<16x64xf32>, tensor<16x1xf32>) outs(%137 : tensor<16x64xf32>) broadcast = [1] -> tensor<16x64xf32>
        %147 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%146 : tensor<16x64xf32>) outs(%67 : tensor<16x64xf16>) -> tensor<16x64xf16>
        %148 = hivm.hir.vmul ins(%147, %expanded : tensor<16x64xf16>, tensor<1x64xf16>) outs(%67 : tensor<16x64xf16>) broadcast = [0] -> tensor<16x64xf16>
        %149 = hivm.hir.vadd ins(%148, %expanded_13 : tensor<16x64xf16>, tensor<1x64xf16>) outs(%67 : tensor<16x64xf16>) broadcast = [0] -> tensor<16x64xf16>
        %150 = hivm.hir.vsub ins(%149, %126 : tensor<16x64xf16>, tensor<16x64xf16>) outs(%67 : tensor<16x64xf16>) -> tensor<16x64xf16>
        %151 = hivm.hir.vadd ins(%150, %108 : tensor<16x64xf16>, tensor<16x64xf16>) outs(%67 : tensor<16x64xf16>) -> tensor<16x64xf16>
        %152 = hivm.hir.vmul ins(%151, %expanded : tensor<16x64xf16>, tensor<1x64xf16>) outs(%67 : tensor<16x64xf16>) broadcast = [0] -> tensor<16x64xf16>
        %154 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%152 : tensor<16x64xf16>) outs(%137 : tensor<16x64xf32>) -> tensor<16x64xf32>
        %155 = hivm.hir.vreduce <sum> ins(%154 : tensor<16x64xf32>) outs(%expanded_49 : tensor<16x1xf32>) reduce_dims = [1] -> tensor<16x1xf32>
        %collapsed = tensor.collapse_shape %155 [[0, 1]] : tensor<16x1xf32> into tensor<16xf32>
        %156 = tensor.empty() : tensor<16xf16>
        %157 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%collapsed : tensor<16xf32>) outs(%156 : tensor<16xf16>) -> tensor<16xf16>
        %expanded_50 = tensor.expand_shape %157 [[0, 1]] output_shape [16, 1] : tensor<16xf16> into tensor<16x1xf16>
        %158 = hivm.hir.vsub ins(%152, %expanded_50 : tensor<16x64xf16>, tensor<16x1xf16>) outs(%67 : tensor<16x64xf16>) broadcast = [1] -> tensor<16x64xf16>
        %159 = hivm.hir.vmul ins(%152, %147 : tensor<16x64xf16>, tensor<16x64xf16>) outs(%67 : tensor<16x64xf16>) -> tensor<16x64xf16>
        %160 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%159 : tensor<16x64xf16>) outs(%137 : tensor<16x64xf32>) -> tensor<16x64xf32>
        %161 = hivm.hir.vreduce <sum> ins(%160 : tensor<16x64xf32>) outs(%expanded_49 : tensor<16x1xf32>) reduce_dims = [1] -> tensor<16x1xf32>
        %collapsed_51 = tensor.collapse_shape %161 [[0, 1]] : tensor<16x1xf32> into tensor<16xf32>
        %162 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%collapsed_51 : tensor<16xf32>) outs(%156 : tensor<16xf16>) -> tensor<16xf16>
        %expanded_52 = tensor.expand_shape %162 [[0, 1]] output_shape [16, 1] : tensor<16xf16> into tensor<16x1xf16>
        %163 = hivm.hir.vmul ins(%147, %expanded_52 : tensor<16x64xf16>, tensor<16x1xf16>) outs(%67 : tensor<16x64xf16>) broadcast = [1] -> tensor<16x64xf16>
        %164 = hivm.hir.vsub ins(%158, %163 : tensor<16x64xf16>, tensor<16x64xf16>) outs(%67 : tensor<16x64xf16>) -> tensor<16x64xf16>
        %165 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%164 : tensor<16x64xf16>) outs(%137 : tensor<16x64xf32>) -> tensor<16x64xf32>
        %166 = hivm.hir.vmul ins(%145, %165 : tensor<16x1xf32>, tensor<16x64xf32>) outs(%137 : tensor<16x64xf32>) broadcast = [1] -> tensor<16x64xf32>
        %168 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%166 : tensor<16x64xf32>) outs(%67 : tensor<16x64xf16>) -> tensor<16x64xf16>
        %extracted_slice_55 = tensor.extract_slice %145[%132, 0] [%133, 1] [1, 1] : tensor<16x1xf32> to tensor<?x1xf32>
        %expanded_57 = tensor.expand_shape %168 [[0], [1, 2]] output_shape [16, 4, 16] : tensor<16x64xf16> into tensor<16x4x16xf16>
        %169 = tensor.empty() : tensor<4x16x16xf16>
        %170 = hivm.hir.vtranspose ins(%expanded_57 : tensor<16x4x16xf16>) outs(%169 : tensor<4x16x16xf16>) permutation = [1, 0, 2] -> tensor<4x16x16xf16>
        %expanded_58 = tensor.expand_shape %170 [[0], [1, 2], [3]] output_shape [4, 1, 16, 16] : tensor<4x16x16xf16> into tensor<4x1x16x16xf16>
        hivm.hir.copy ins(%expanded_58 : tensor<4x1x16x16xf16>) outs(%alloc_17 : memref<4x1x16x16xf16, #hivm.address_space<cbuf>>)
        hivm.hir.store ins(%extracted_slice_55 : tensor<?x1xf32>) outs(%subview_47 : memref<?x1xf32, strided<[8, 1], offset: ?>>)
        %memspacecast_59 = memref.memory_space_cast %alloc_19 : memref<64x64xf32, #hivm.address_space<ub>> to memref<64x64xf32>
        %171 = bufferization.to_tensor %memspacecast_59 restrict writable : memref<64x64xf32>
        %172 = tensor.empty() : tensor<64x64xf32>
        %173 = hivm.hir.vsub ins(%arg21, %171 : tensor<64x64xf32>, tensor<64x64xf32>) outs(%172 : tensor<64x64xf32>) -> tensor<64x64xf32>
        %176 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%168 : tensor<16x64xf16>) outs(%137 : tensor<16x64xf32>) -> tensor<16x64xf32>
        %177 = tensor.empty() : tensor<64xf32>
        %178 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_0 : f32) outs(%177 : tensor<64xf32>) -> tensor<64xf32>
        %expanded_60 = tensor.expand_shape %178 [[0, 1]] output_shape [1, 64] : tensor<64xf32> into tensor<1x64xf32>
        %179 = hivm.hir.vreduce <sum> ins(%176 : tensor<16x64xf32>) outs(%expanded_60 : tensor<1x64xf32>) reduce_dims = [0] -> tensor<1x64xf32>
        %collapsed_61 = tensor.collapse_shape %179 [[0, 1]] : tensor<1x64xf32> into tensor<64xf32>
        %180 = tensor.empty() : tensor<64xf16>
        %181 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%collapsed_61 : tensor<64xf32>) outs(%180 : tensor<64xf16>) -> tensor<64xf16>
        %182 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%181 : tensor<64xf16>) outs(%177 : tensor<64xf32>) -> tensor<64xf32>
        %183 = hivm.hir.vsub ins(%arg22, %182 : tensor<64xf32>, tensor<64xf32>) outs(%177 : tensor<64xf32>) -> tensor<64xf32>
        scf.yield %173, %183 : tensor<64x64xf32>, tensor<64xf32>
    }
    return
  }
}

// -----
// Register-based mix-AIV splits one value group's stores across parents that
// are not exclusive. Joining those parents tiles tightly coupled UB on
// dimension 0. Without the join the pass reverts.
// CHECK-LABEL: func.func @mix_aiv_partial_cover_ub_tile
// CHECK: #hivm.tightly_coupled_buffer<6>, hivm.tiling_dim = 0 : index, tiledAlloc{{.*}}memref<32x32xf32, #hivm.address_space<ub>>
// CHECK: #hivm.tightly_coupled_buffer<7>, hivm.tiling_dim = 0 : index, tiledAlloc{{.*}}memref<32x128xf32, #hivm.address_space<ub>>
// CHECK: map_for_to_forall
// CHECK-NOT: tile_and_bind_subblock_reverted
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @mix_aiv_partial_cover_ub_tile(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf16> {tt.tensor_kind = 1 : i32}, %arg6: memref<?xf32>, %arg7: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32, %arg20: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg21: memref<?xi32>, %arg22: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg23: i32, %arg24: i32, %arg25: i32, %arg26: i32, %arg27: i32, %arg28: i32, %arg29: memref<?xi64>, %arg30: i32, %arg31: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg32: i32, %arg33: i32, %arg34: i32, %arg35: i32) attributes {DirectlyUsedGMArgIdxList = [3, 31, 3, 31], SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[true, true, true, true, true, true, true, true, false, false, false, false, false, false, false, false, false, false, false, false, true, true, true, false, false, false, false, false, false, true, false, true, false, false, false, false]> : vector<36xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, hivm.vf_mode = #hivm.vf_mode<MIX>, mix_mode = "mix", parallel_mode = "mix_simd_simt"} {
    %c0_i32 = arith.constant 0 : i32
    %true = arith.constant true
    %cst = arith.constant 0xFF800000 : f32
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %cst_0 = arith.constant 0.000000e+00 : f16
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant 0.0883883461 : f32
    %c-1_i32 = arith.constant -1 : i32
    %c1_i32 = arith.constant 1 : i32
    %c28_i32 = arith.constant 28 : i32
    %2 = hivm.hir.get_block_idx -> i64
    %3 = arith.trunci %2 : i64 to i32
    scf.for %arg36 = %3 to %c0_i32 step %c28_i32  : i32 {
      %9 = tensor.empty() : tensor<32xi32>
      %11 = tensor.empty() : tensor<32xi8>
      %54 = tensor.empty() : tensor<64xf32>
      %55 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst : f32) outs(%54 : tensor<64xf32>) -> tensor<64xf32>
      %56 = tensor.empty() : tensor<64x128xf32>
      %57 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_1 : f32) outs(%56 : tensor<64x128xf32>) -> tensor<64x128xf32>
      %58 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_1 : f32) outs(%54 : tensor<64xf32>) -> tensor<64xf32>
      %61 = tensor.empty() : tensor<128x32xf16>
      %62 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_0 : f16) outs(%61 : tensor<128x32xf16>) -> tensor<128x32xf16>
      %reinterpret_cast = memref.reinterpret_cast %arg20 to offset: [%c0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
      %reinterpret_cast_8 = memref.reinterpret_cast %arg22 to offset: [%c0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
      %69 = memref.load %reinterpret_cast_8[%c0] : memref<1xi32, strided<[1], offset: ?>>
      scf.if %true {
        %107 = tensor.empty() : tensor<64xi32>
        %108 = hivm.hir.varange offset[%c0] strides[%c1] outs(%107 : tensor<64xi32>) -> tensor<64xi32>
        %111 = hivm.hir.varange offset[%c0] strides[%c1] outs(%9 : tensor<32xi32>) -> tensor<32xi32>
        %113 = tensor.empty() : tensor<128xi32>
        %114 = hivm.hir.varange offset[%c0] strides[%c1] outs(%113 : tensor<128xi32>) -> tensor<128xi32>
        %115 = tensor.empty() : tensor<128xi64>
        %116 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%114 : tensor<128xi32>) outs(%115 : tensor<128xi64>) -> tensor<128xi64>
        %expanded = tensor.expand_shape %116 [[0, 1]] output_shape [128, 1] : tensor<128xi64> into tensor<128x1xi64>
        %117 = tensor.empty() : tensor<128x32xi64>
        %118 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%expanded : tensor<128x1xi64>) outs(%117 : tensor<128x32xi64>) broadcast_dims = [1] -> tensor<128x32xi64>
        %expanded_12 = tensor.expand_shape %108 [[0, 1]] output_shape [64, 1] : tensor<64xi32> into tensor<64x1xi32>
        %123 = tensor.empty() : tensor<64x32xi32>
        %124 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%expanded_12 : tensor<64x1xi32>) outs(%123 : tensor<64x32xi32>) broadcast_dims = [1] -> tensor<64x32xi32>
        %alloc = memref.alloc() : memref<2x8x16x16xf16, #hivm.address_space<cbuf>>
        %alloc_18 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
        %alloc_19 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_19 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<15>} : memref<64x32xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_18 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>} : memref<64x32xf32, #hivm.address_space<ub>>
        %alloc_20 = memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
        %alloc_21 = memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_21 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<11>} : memref<64x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_20 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<7>} : memref<64x128xf32, #hivm.address_space<ub>>
        %alloc_22 = memref.alloc() : memref<32xi32, #hivm.address_space<ub>>
        %memspacecast = memref.memory_space_cast %alloc_22 : memref<32xi32, #hivm.address_space<ub>> to memref<32xi32>
        %alloc_23 = memref.alloc() : memref<32xi32, #hivm.address_space<ub>>
        %memspacecast_24 = memref.memory_space_cast %alloc_23 : memref<32xi32, #hivm.address_space<ub>> to memref<32xi32>
        %alloc_25 = memref.alloc() : memref<32xi32, #hivm.address_space<ub>>
        %memspacecast_26 = memref.memory_space_cast %alloc_25 : memref<32xi32, #hivm.address_space<ub>> to memref<32xi32>
        %alloc_27 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_28 = memref.memory_space_cast %alloc_27 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_29 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_30 = memref.memory_space_cast %alloc_29 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_31 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_32 = memref.memory_space_cast %alloc_31 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_33 = memref.alloc() : memref<32xi32, #hivm.address_space<ub>>
        %memspacecast_34 = memref.memory_space_cast %alloc_33 : memref<32xi32, #hivm.address_space<ub>> to memref<32xi32>
        %alloc_35 = memref.alloc() : memref<32xi32, #hivm.address_space<ub>>
        %memspacecast_36 = memref.memory_space_cast %alloc_35 : memref<32xi32, #hivm.address_space<ub>> to memref<32xi32>
        %alloc_37 = memref.alloc() : memref<32xi32, #hivm.address_space<ub>>
        %memspacecast_38 = memref.memory_space_cast %alloc_37 : memref<32xi32, #hivm.address_space<ub>> to memref<32xi32>
        %alloc_39 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_40 = memref.memory_space_cast %alloc_39 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_41 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_42 = memref.memory_space_cast %alloc_41 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_43 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_44 = memref.memory_space_cast %alloc_43 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_45 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_46 = memref.memory_space_cast %alloc_45 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_47 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_48 = memref.memory_space_cast %alloc_47 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_49 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_50 = memref.memory_space_cast %alloc_49 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %130:15 = scf.for %arg37 = %c0_i32 to %c0_i32 step %c1_i32 iter_args(%arg38 = %57, %arg39 = %55, %arg40 = %58, %arg41 = %c0_i32, %arg42 = %c0_i32, %arg43 = %c0_i32, %arg44 = %c0_i32, %arg45 = %c0_i32, %arg46 = %c0_i32, %arg47 = %c0_i32, %arg48 = %c0_i32, %arg49 = %c0_i32, %arg50 = %c0_i32, %arg51 = %c0_i32, %arg52 = %c0_i32) -> (tensor<64x128xf32>, tensor<64xf32>, tensor<64xf32>, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32)  : i32 {
          %158:4 = scf.if %true -> (i32, i32, i32, i32) {
            %211 = tensor.empty() : tensor<32xi1>
            %212 = hivm.hir.vcmp ins(%111, %69 : tensor<32xi32>, i32) outs(%211 : tensor<32xi1>) compare_mode = <lt> -> tensor<32xi1>
            %expanded_88 = tensor.expand_shape %111 [[0, 1]] output_shape [1, 32] : tensor<32xi32> into tensor<1x32xi32>
            %225 = tensor.empty() : tensor<1x32xi1>
            %226 = hivm.hir.vcmp ins(%expanded_88, %69 : tensor<1x32xi32>, i32) outs(%225 : tensor<1x32xi1>) compare_mode = <lt> -> tensor<1x32xi1>
            %collapsed = tensor.collapse_shape %226 [[0, 1]] : tensor<1x32xi1> into tensor<32xi1>
            %228 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%collapsed : tensor<32xi1>) outs(%11 : tensor<32xi8>) -> tensor<32xi8>
            %expanded_89 = tensor.expand_shape %228 [[0, 1]] output_shape [1, 32] : tensor<32xi8> into tensor<1x32xi8>
            %229 = tensor.empty() : tensor<128x32xi8>
            %230 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%expanded_89 : tensor<1x32xi8>) outs(%229 : tensor<128x32xi8>) broadcast_dims = [0] -> tensor<128x32xi8>
            %231 = hivm.hir.indirect_load ins(%arg3 : memref<?xf16>, %118 : tensor<128x32xi64>, %230 : tensor<128x32xi8>, %62 : tensor<128x32xf16>) outs(%61 : tensor<128x32xf16>) {hivm.vf_mode = #hivm.vf_mode<SIMT>, isVolatile = false} -> tensor<128x32xf16>
            %expanded_90 = tensor.expand_shape %231 [[0], [1, 2]] output_shape [128, 2, 16] : tensor<128x32xf16> into tensor<128x2x16xf16>
            %233 = tensor.empty() : tensor<2x128x16xf16>
            %234 = hivm.hir.vtranspose ins(%expanded_90 : tensor<128x2x16xf16>) outs(%233 : tensor<2x128x16xf16>) permutation = [1, 0, 2] -> tensor<2x128x16xf16>
            %expanded_91 = tensor.expand_shape %234 [[0], [1, 2], [3]] output_shape [2, 8, 16, 16] : tensor<2x128x16xf16> into tensor<2x8x16x16xf16>
            scf.if %true {
              hivm.hir.copy ins(%expanded_91 : tensor<2x8x16x16xf16>) outs(%alloc : memref<2x8x16x16xf16, #hivm.address_space<cbuf>>)
              scf.if %true {
                hivm.hir.copy ins(%111 : tensor<32xi32>) outs(%memspacecast_24 : memref<32xi32>)
              }
            }
            scf.yield %c0_i32, %c0_i32, %c0_i32, %c0_i32 : i32, i32, i32, i32
          } else {
            scf.yield %arg41, %arg49, %arg51, %arg43 : i32, i32, i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 15 : i32}
          %176:5 = scf.if %true -> (tensor<64xf32>, i32, i32, i32, i32) {
            %204 = scf.if %true -> (tensor<32xi32>) {
              %262 = bufferization.to_tensor %memspacecast restrict writable : memref<32xi32>
              scf.yield %262 : tensor<32xi32>
            } else {
              %263 = scf.if %true -> (tensor<32xi32>) {
                %264 = bufferization.to_tensor %memspacecast_24 restrict writable : memref<32xi32>
                scf.yield %264 : tensor<32xi32>
              } else {
                %264 = bufferization.to_tensor %memspacecast_26 restrict writable : memref<32xi32>
                scf.yield %264 : tensor<32xi32>
              }
              scf.yield %263 : tensor<32xi32>
            }
            %205 = scf.if %true -> (tensor<64x32xf32>) {
              %memspacecast_94 = memref.memory_space_cast %alloc_18 : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
              %262 = bufferization.to_tensor %memspacecast_94 restrict writable : memref<64x32xf32>
              scf.yield %262 : tensor<64x32xf32>
            } else {
              %memspacecast_94 = memref.memory_space_cast %alloc_19 : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
              %262 = bufferization.to_tensor %memspacecast_94 restrict writable : memref<64x32xf32>
              scf.yield %262 : tensor<64x32xf32>
            }
            %expanded_87 = tensor.expand_shape %204 [[0, 1]] output_shape [1, 32] : tensor<32xi32> into tensor<1x32xi32>
            %206 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%expanded_87 : tensor<1x32xi32>) outs(%123 : tensor<64x32xi32>) broadcast_dims = [0] -> tensor<64x32xi32>
            %207 = tensor.empty() : tensor<64x32xi1>
            %208 = hivm.hir.vcmp ins(%206, %124 : tensor<64x32xi32>, tensor<64x32xi32>) outs(%207 : tensor<64x32xi1>) compare_mode = <gt> -> tensor<64x32xi1>
            %209 = tensor.empty() : tensor<64x32xf32>
            %210 = hivm.hir.vsel ins(%208, %cst, %205 : tensor<64x32xi1>, f32, tensor<64x32xf32>) outs(%209 : tensor<64x32xf32>) -> tensor<64x32xf32>
            %211 = hivm.hir.bitcast %210 : tensor<64x32xf32> -> tensor<64x32xi32>
            %217 = hivm.hir.vcast {enable_overflow = false, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%211 : tensor<64x32xi32>) outs(%209 : tensor<64x32xf32>) -> tensor<64x32xf32>
            %218 = hivm.hir.vcmp ins(%217, %cst_1 : tensor<64x32xf32>, f32) outs(%207 : tensor<64x32xi1>) compare_mode = <ne> -> tensor<64x32xi1>
            %219 = hivm.hir.vsel ins(%218, %cst, %210 : tensor<64x32xi1>, f32, tensor<64x32xf32>) outs(%209 : tensor<64x32xf32>) -> tensor<64x32xf32>
            %expanded_88 = tensor.expand_shape %55 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
            %220 = hivm.hir.vreduce <max> ins(%219 : tensor<64x32xf32>) outs(%expanded_88 : tensor<64x1xf32>) reduce_dims = [1] -> tensor<64x1xf32>
            %collapsed = tensor.collapse_shape %220 [[0, 1]] : tensor<64x1xf32> into tensor<64xf32>
            %221 = hivm.hir.bitcast %arg39 : tensor<64xf32> -> tensor<64xi32>
            %227 = hivm.hir.vcast {enable_overflow = false, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%221 : tensor<64xi32>) outs(%54 : tensor<64xf32>) -> tensor<64xf32>
            %228 = tensor.empty() : tensor<64xi1>
            %229 = hivm.hir.vcmp ins(%227, %cst_1 : tensor<64xf32>, f32) outs(%228 : tensor<64xi1>) compare_mode = <ne> -> tensor<64xi1>
            %230 = hivm.hir.vsel ins(%229, %cst, %arg39 : tensor<64xi1>, f32, tensor<64xf32>) outs(%54 : tensor<64xf32>) -> tensor<64xf32>
            %231 = hivm.hir.bitcast %collapsed : tensor<64xf32> -> tensor<64xi32>
            %240 = hivm.hir.vcmp ins(%230, %cst : tensor<64xf32>, f32) outs(%228 : tensor<64xi1>) -> tensor<64xi1>
            %242 = hivm.hir.vsel ins(%240, %cst_1, %230 : tensor<64xi1>, f32, tensor<64xf32>) outs(%54 : tensor<64xf32>) -> tensor<64xf32>
            %expanded_89 = tensor.expand_shape %242 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
            %244 = hivm.hir.vsub ins(%210, %expanded_89 : tensor<64x32xf32>, tensor<64x1xf32>) outs(%209 : tensor<64x32xf32>) broadcast = [1] -> tensor<64x32xf32>
            %expanded_90 = tensor.expand_shape %58 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
            %251 = hivm.hir.vreduce <sum> ins(%244 : tensor<64x32xf32>) outs(%expanded_90 : tensor<64x1xf32>) reduce_dims = [1] -> tensor<64x1xf32>
            %collapsed_91 = tensor.collapse_shape %251 [[0, 1]] : tensor<64x1xf32> into tensor<64xf32>
            scf.if %true {
              scf.if %true {
                hivm.hir.copy ins(%collapsed_91 : tensor<64xf32>) outs(%memspacecast_50 : memref<64xf32>)
              }
            }
            scf.yield %230, %c0_i32, %c0_i32, %c0_i32, %c0_i32 : tensor<64xf32>, i32, i32, i32, i32
          } else {
            scf.yield %arg39, %arg50, %arg48, %158#2, %arg44 : tensor<64xf32>, i32, i32, i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 18 : i32}
          %185:5 = scf.if %true -> (tensor<64xf32>, i32, i32, i32, i32) {
            %202:2 = scf.if %true -> (tensor<64xf32>, tensor<64xf32>) {
              %211 = bufferization.to_tensor %memspacecast_46 restrict writable : memref<64xf32>
              %212 = bufferization.to_tensor %memspacecast_40 restrict writable : memref<64xf32>
              scf.yield %211, %212 : tensor<64xf32>, tensor<64xf32>
            } else {
              %212:2 = scf.if %true -> (tensor<64xf32>, tensor<64xf32>) {
                %213 = bufferization.to_tensor %memspacecast_48 restrict writable : memref<64xf32>
                %214 = bufferization.to_tensor %memspacecast_42 restrict writable : memref<64xf32>
                scf.yield %213, %214 : tensor<64xf32>, tensor<64xf32>
              } else {
                %213 = bufferization.to_tensor %memspacecast_50 restrict writable : memref<64xf32>
                %214 = bufferization.to_tensor %memspacecast_44 restrict writable : memref<64xf32>
                scf.yield %213, %214 : tensor<64xf32>, tensor<64xf32>
              }
              scf.yield %212#0, %212#1 : tensor<64xf32>, tensor<64xf32>
            }
            scf.yield %arg40, %c0_i32, %c0_i32, %c0_i32, %c0_i32 : tensor<64xf32>, i32, i32, i32, i32
          } else {
            scf.yield %arg40, %176#1, %176#2, %arg52, %arg45 : tensor<64xf32>, i32, i32, i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 19 : i32}
          %192:3 = scf.if %true -> (i32, i32, i32) {
            scf.for %arg53 = %c0 to %c0 step %c1 {
              %220 = scf.if %true -> (tensor<32xi32>) {
                %232 = bufferization.to_tensor %memspacecast_34 restrict writable : memref<32xi32>
                scf.yield %232 : tensor<32xi32>
              } else {
                %233 = scf.if %true -> (tensor<32xi32>) {
                  %234 = bufferization.to_tensor %memspacecast_36 restrict writable : memref<32xi32>
                  scf.yield %234 : tensor<32xi32>
                } else {
                  %234 = bufferization.to_tensor %memspacecast_38 restrict writable : memref<32xi32>
                  scf.yield %234 : tensor<32xi32>
                }
                scf.yield %233 : tensor<32xi32>
              }
            } {ExtractedLoadOrStore, hivm.parallel_loop}
            scf.yield %c0_i32, %c0_i32, %c0_i32 : i32, i32, i32
          } else {
            scf.yield %arg42, %158#1, %arg46 : i32, i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 16 : i32}
          %199:3 = scf.if %true -> (tensor<64x128xf32>, i32, i32) {
            %204 = scf.if %true -> (tensor<64xf32>) {
              %212 = bufferization.to_tensor %memspacecast_28 restrict writable : memref<64xf32>
              scf.yield %212 : tensor<64xf32>
            } else {
              %213 = scf.if %true -> (tensor<64xf32>) {
                %214 = bufferization.to_tensor %memspacecast_30 restrict writable : memref<64xf32>
                scf.yield %214 : tensor<64xf32>
              } else {
                %214 = bufferization.to_tensor %memspacecast_32 restrict writable : memref<64xf32>
                scf.yield %214 : tensor<64xf32>
              }
              scf.yield %213 : tensor<64xf32>
            }
            %205 = scf.if %true -> (tensor<64x128xf32>) {
              %memspacecast_88 = memref.memory_space_cast %alloc_20 : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
              %212 = bufferization.to_tensor %memspacecast_88 restrict writable : memref<64x128xf32>
              scf.yield %212 : tensor<64x128xf32>
            } else {
              %memspacecast_88 = memref.memory_space_cast %alloc_21 : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
              %212 = bufferization.to_tensor %memspacecast_88 restrict writable : memref<64x128xf32>
              scf.yield %212 : tensor<64x128xf32>
            }
            scf.yield %205, %c0_i32, %c0_i32 : tensor<64x128xf32>, i32, i32
          } else {
            scf.yield %arg38, %185#3, %arg47 : tensor<64x128xf32>, i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 20 : i32}
          scf.yield %199#0, %176#0, %185#0, %158#0, %192#0, %158#3, %176#4, %185#4, %192#2, %199#2, %185#2, %192#1, %185#1, %176#3, %199#1 : tensor<64x128xf32>, tensor<64xf32>, tensor<64xf32>, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32
        }
        %alloc_57 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
        %alloc_58 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_58 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<17>} : memref<64x32xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_57 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<8>} : memref<64x32xf32, #hivm.address_space<ub>>
        %alloc_59 = memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
        %alloc_60 = memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_60 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<13>} : memref<64x128xf32, #hivm.address_space<ub>>
        annotation.mark %alloc_59 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<9>} : memref<64x128xf32, #hivm.address_space<ub>>
        %alloc_61 = memref.alloc() : memref<32xi32, #hivm.address_space<ub>>
        %memspacecast_62 = memref.memory_space_cast %alloc_61 : memref<32xi32, #hivm.address_space<ub>> to memref<32xi32>
        %alloc_63 = memref.alloc() : memref<32xi32, #hivm.address_space<ub>>
        %memspacecast_64 = memref.memory_space_cast %alloc_63 : memref<32xi32, #hivm.address_space<ub>> to memref<32xi32>
        %alloc_65 = memref.alloc() : memref<32xi32, #hivm.address_space<ub>>
        %memspacecast_66 = memref.memory_space_cast %alloc_65 : memref<32xi32, #hivm.address_space<ub>> to memref<32xi32>
        %alloc_67 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_68 = memref.memory_space_cast %alloc_67 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_69 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_70 = memref.memory_space_cast %alloc_69 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_71 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_72 = memref.memory_space_cast %alloc_71 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_73 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_74 = memref.memory_space_cast %alloc_73 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_75 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_76 = memref.memory_space_cast %alloc_75 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_77 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_78 = memref.memory_space_cast %alloc_77 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_79 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_80 = memref.memory_space_cast %alloc_79 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_81 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_82 = memref.memory_space_cast %alloc_81 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %alloc_83 = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
        %memspacecast_84 = memref.memory_space_cast %alloc_83 : memref<64xf32, #hivm.address_space<ub>> to memref<64xf32>
        %134:12 = scf.for %arg37 = %c-1_i32 to %c0_i32 step %c1_i32 iter_args(%arg38 = %130#0, %arg39 = %130#1, %arg40 = %130#2, %arg41 = %c-1_i32, %arg42 = %c-1_i32, %arg43 = %c-1_i32, %arg44 = %c-1_i32, %arg45 = %c-1_i32, %arg46 = %c0_i32, %arg47 = %c0_i32, %arg48 = %c0_i32, %arg49 = %c0_i32) -> (tensor<64x128xf32>, tensor<64xf32>, tensor<64xf32>, i32, i32, i32, i32, i32, i32, i32, i32, i32)  : i32 {
          %156:2 = scf.if %true -> (i32, i32) {
            scf.if %true {
            }
            scf.yield %c0_i32, %c0_i32 : i32, i32
          } else {
            scf.yield %arg46, %arg41 : i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 21 : i32}
          %172:4 = scf.if %true -> (tensor<64xf32>, i32, i32, i32) {
            %198 = scf.if %true -> (tensor<64x32xf32>) {
              %memspacecast_93 = memref.memory_space_cast %alloc_57 : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
              %253 = bufferization.to_tensor %memspacecast_93 restrict writable : memref<64x32xf32>
              scf.yield %253 : tensor<64x32xf32>
            } else {
              %memspacecast_93 = memref.memory_space_cast %alloc_58 : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
              %253 = bufferization.to_tensor %memspacecast_93 restrict writable : memref<64x32xf32>
              scf.yield %253 : tensor<64x32xf32>
            }
            %199 = hivm.hir.bitcast %198 : tensor<64x32xf32> -> tensor<64x32xi32>
            %205 = tensor.empty() : tensor<64x32xf32>
            %206 = hivm.hir.vcast {enable_overflow = false, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%199 : tensor<64x32xi32>) outs(%205 : tensor<64x32xf32>) -> tensor<64x32xf32>
            %207 = tensor.empty() : tensor<64x32xi1>
            %208 = hivm.hir.vcmp ins(%206, %cst_1 : tensor<64x32xf32>, f32) outs(%207 : tensor<64x32xi1>) compare_mode = <ne> -> tensor<64x32xi1>
            %209 = hivm.hir.vsel ins(%208, %cst, %198 : tensor<64x32xi1>, f32, tensor<64x32xf32>) outs(%205 : tensor<64x32xf32>) -> tensor<64x32xf32>
            %expanded_87 = tensor.expand_shape %55 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
            %210 = hivm.hir.vreduce <max> ins(%209 : tensor<64x32xf32>) outs(%expanded_87 : tensor<64x1xf32>) reduce_dims = [1] -> tensor<64x1xf32>
            %collapsed = tensor.collapse_shape %210 [[0, 1]] : tensor<64x1xf32> into tensor<64xf32>
            %211 = hivm.hir.bitcast %arg39 : tensor<64xf32> -> tensor<64xi32>
            %217 = hivm.hir.vcast {enable_overflow = false, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%211 : tensor<64xi32>) outs(%54 : tensor<64xf32>) -> tensor<64xf32>
            %218 = tensor.empty() : tensor<64xi1>
            %219 = hivm.hir.vcmp ins(%217, %cst_1 : tensor<64xf32>, f32) outs(%218 : tensor<64xi1>) compare_mode = <ne> -> tensor<64xi1>
            %220 = hivm.hir.vsel ins(%219, %cst, %arg39 : tensor<64xi1>, f32, tensor<64xf32>) outs(%54 : tensor<64xf32>) -> tensor<64xf32>
            %221 = hivm.hir.bitcast %collapsed : tensor<64xf32> -> tensor<64xi32>
            %226 = hivm.hir.vcast {enable_overflow = false, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%221 : tensor<64xi32>) outs(%54 : tensor<64xf32>) -> tensor<64xf32>
            %227 = hivm.hir.vcmp ins(%226, %cst_1 : tensor<64xf32>, f32) outs(%218 : tensor<64xi1>) compare_mode = <ne> -> tensor<64xi1>
            %228 = hivm.hir.vsel ins(%227, %cst, %collapsed : tensor<64xi1>, f32, tensor<64xf32>) outs(%54 : tensor<64xf32>) -> tensor<64xf32>
            %229 = hivm.hir.vmax ins(%220, %228 : tensor<64xf32>, tensor<64xf32>) outs(%54 : tensor<64xf32>) -> tensor<64xf32>
            scf.yield %229, %c0_i32, %c0_i32, %c0_i32 : tensor<64xf32>, i32, i32, i32
          } else {
            scf.yield %arg39, %arg49, %arg47, %arg42 : tensor<64xf32>, i32, i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 23 : i32}
          %181:5 = scf.if %true -> (tensor<64xf32>, i32, i32, i32, i32) {
            %199:2 = scf.if %true -> (tensor<64xf32>, tensor<64xf32>) {
              %208 = bufferization.to_tensor %memspacecast_80 restrict writable : memref<64xf32>
              %209 = bufferization.to_tensor %memspacecast_74 restrict writable : memref<64xf32>
              scf.yield %208, %209 : tensor<64xf32>, tensor<64xf32>
            } else {
              %209:2 = scf.if %true -> (tensor<64xf32>, tensor<64xf32>) {
                %210 = bufferization.to_tensor %memspacecast_82 restrict writable : memref<64xf32>
                %211 = bufferization.to_tensor %memspacecast_76 restrict writable : memref<64xf32>
                scf.yield %210, %211 : tensor<64xf32>, tensor<64xf32>
              } else {
                %210 = bufferization.to_tensor %memspacecast_84 restrict writable : memref<64xf32>
                %211 = bufferization.to_tensor %memspacecast_78 restrict writable : memref<64xf32>
                scf.yield %210, %211 : tensor<64xf32>, tensor<64xf32>
              }
              scf.yield %209#0, %209#1 : tensor<64xf32>, tensor<64xf32>
            }
            %200 = hivm.hir.vmul ins(%199#1, %cst_2 : tensor<64xf32>, f32) outs(%54 : tensor<64xf32>) -> tensor<64xf32>
            %202 = hivm.hir.vmul ins(%arg40, %200 : tensor<64xf32>, tensor<64xf32>) outs(%54 : tensor<64xf32>) -> tensor<64xf32>
            scf.if %true {
              scf.if %true {
                hivm.hir.copy ins(%200 : tensor<64xf32>) outs(%memspacecast_72 : memref<64xf32>)
              }
            }
            scf.yield %202, %c0_i32, %c0_i32, %c0_i32, %c0_i32 : tensor<64xf32>, i32, i32, i32, i32
          } else {
            scf.yield %arg40, %172#1, %172#2, %arg48, %arg43 : tensor<64xf32>, i32, i32, i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 24 : i32}
          %188:2 = scf.if %true -> (i32, i32) {
            scf.for %arg50 = %c0 to %c0 step %c1 {
              %218 = scf.if %true -> (tensor<32xi32>) {
                %230 = bufferization.to_tensor %memspacecast_62 restrict writable : memref<32xi32>
                scf.yield %230 : tensor<32xi32>
              } else {
                %231 = scf.if %true -> (tensor<32xi32>) {
                  %232 = bufferization.to_tensor %memspacecast_64 restrict writable : memref<32xi32>
                  scf.yield %232 : tensor<32xi32>
                } else {
                  %232 = bufferization.to_tensor %memspacecast_66 restrict writable : memref<32xi32>
                  scf.yield %232 : tensor<32xi32>
                }
                scf.yield %231 : tensor<32xi32>
              }
            } {ExtractedLoadOrStore, hivm.parallel_loop}
            scf.yield %c0_i32, %c0_i32 : i32, i32
          } else {
            scf.yield %156#0, %arg44 : i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 22 : i32}
          %195:3 = scf.if %true -> (tensor<64x128xf32>, i32, i32) {
            %201 = scf.if %true -> (tensor<64xf32>) {
              %209 = bufferization.to_tensor %memspacecast_68 restrict writable : memref<64xf32>
              scf.yield %209 : tensor<64xf32>
            } else {
              %210 = scf.if %true -> (tensor<64xf32>) {
                %211 = bufferization.to_tensor %memspacecast_70 restrict writable : memref<64xf32>
                scf.yield %211 : tensor<64xf32>
              } else {
                %211 = bufferization.to_tensor %memspacecast_72 restrict writable : memref<64xf32>
                scf.yield %211 : tensor<64xf32>
              }
              scf.yield %210 : tensor<64xf32>
            }
            %202 = scf.if %true -> (tensor<64x128xf32>) {
              %memspacecast_88 = memref.memory_space_cast %alloc_59 : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
              %209 = bufferization.to_tensor %memspacecast_88 restrict writable : memref<64x128xf32>
              scf.yield %209 : tensor<64x128xf32>
            } else {
              %memspacecast_88 = memref.memory_space_cast %alloc_60 : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
              %209 = bufferization.to_tensor %memspacecast_88 restrict writable : memref<64x128xf32>
              scf.yield %209 : tensor<64x128xf32>
            }
            %expanded_87 = tensor.expand_shape %201 [[0, 1]] output_shape [64, 1] : tensor<64xf32> into tensor<64x1xf32>
            %203 = hivm.hir.vmul ins(%arg38, %expanded_87 : tensor<64x128xf32>, tensor<64x1xf32>) outs(%56 : tensor<64x128xf32>) broadcast = [1] -> tensor<64x128xf32>
            %204 = hivm.hir.vadd ins(%202, %203 : tensor<64x128xf32>, tensor<64x128xf32>) outs(%56 : tensor<64x128xf32>) -> tensor<64x128xf32>
            scf.yield %204, %c0_i32, %c0_i32 : tensor<64x128xf32>, i32, i32
          } else {
            scf.yield %arg38, %181#3, %arg45 : tensor<64x128xf32>, i32, i32
          } {hivm.matmul_limited_in_cube, ssbuffer.if = 25 : i32}
          scf.yield %195#0, %172#0, %181#0, %156#1, %172#3, %181#4, %188#1, %195#2, %188#0, %181#2, %195#1, %181#1 : tensor<64x128xf32>, tensor<64xf32>, tensor<64xf32>, i32, i32, i32, i32, i32, i32, i32, i32, i32
        }
      }
    } {autoblockify.subloop}
    return
  }
}

// -----

// Discrete parallel_loop load with tensor.extract of the induction index.
// The index tensor is sliced per sub-block, and a DiscreteMemAccess extract
// reads it with iv - tiledOffset. UB TCB0 is tiled on dim 0.
//
// CHECK-LABEL: func.func @parallel_loop_extract_ub_tile_mix_aiv
// CHECK-NOT: tile_and_bind_subblock_reverted
// CHECK: %[[OFF:.*]] = affine.apply
// CHECK: scf.for %[[IV:.*]] = %[[OFF]]
// CHECK: %[[LOCAL:.*]] = arith.subi %[[IV]], %[[OFF]] : index
// CHECK: tensor.extract %{{.*}}[%[[LOCAL]]] {DiscreteMemAccess, "DuplicateTensorExtractForCube::visitedLabel" = 1 : i32, tiled_op} : tensor<8xi32>
// CHECK: annotation.mark %{{.*}} {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>, hivm.tiling_dim = 0 : index, tiledAlloc} : memref<8x16xf32, #hivm.address_space<ub>>
// CHECK: map_for_to_forall
// CHECK-NOT: limit_sub_block_id0

#map = affine_map<()[s0, s1] -> (s0 + s1)>
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @parallel_loop_extract_ub_tile_mix_aiv(%arg3: memref<?xbf16>, %arg4: memref<?xi32>, %arg27: i32, %idx_base: index) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c1_i32 = arith.constant 1 : i32
    %cst = arith.constant -1.000000e+00 : f16
    %cst_2 = arith.constant 0.000000e+00 : f16
    %c2_i32 = arith.constant 2 : i32
    %cst_5 = arith.constant 0.000000e+00 : f32
    %c16 = arith.constant 16 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %c16_i32 = arith.constant 16 : i32
    %9 = tensor.empty() : tensor<16xf32>
    %10 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_5 : f32) outs(%9 : tensor<16xf32>) -> tensor<16xf32>
    %11 = tensor.empty() : tensor<16x512xf32>
    %12 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_5 : f32) outs(%11 : tensor<16x512xf32>) -> tensor<16x512xf32>
    %13 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_5 : f32) outs(%9 : tensor<16xf32>) -> tensor<16xf32>
    %47:3 = scf.for %arg33 = %c0_i32 to %c2_i32 step %c1_i32 iter_args(%arg34 = %10, %arg35 = %13, %arg36 = %12) -> (tensor<16xf32>, tensor<16xf32>, tensor<16x512xf32>)  : i32 {
      %75 = arith.muli %arg33, %c16_i32 : i32
      %77 = arith.index_cast %75 : i32 to index
      %78 = affine.apply #map()[%idx_base, %77]
      %reinterpret_cast_10 = memref.reinterpret_cast %arg4 to offset: [%78], sizes: [16], strides: [1] : memref<?xi32> to memref<16xi32, strided<[1], offset: ?>>
      %alloc = memref.alloc() : memref<16xi32>
      hivm.hir.load ins(%reinterpret_cast_10 : memref<16xi32, strided<[1], offset: ?>>) outs(%alloc : memref<16xi32>) eviction_policy = <EvictFirst> core_type = <VECTOR>
      %79 = bufferization.to_tensor %alloc restrict writable : memref<16xi32>
      %80 = tensor.empty() : tensor<16xi1>
      %81 = hivm.hir.vcmp ins(%79, %c0_i32 : tensor<16xi32>, i32) outs(%80 : tensor<16xi1>) compare_mode = <ge> -> tensor<16xi1>
      %82 = hivm.hir.vcmp ins(%79, %arg27 : tensor<16xi32>, i32) outs(%80 : tensor<16xi1>) compare_mode = <lt> -> tensor<16xi1>
      %83 = hivm.hir.vand ins(%81, %82 : tensor<16xi1>, tensor<16xi1>) outs(%80 : tensor<16xi1>) -> tensor<16xi1>
      %84 = tensor.empty() : tensor<16xi32>
      %85 = hivm.hir.vsel ins(%83, %79, %c0_i32 : tensor<16xi1>, tensor<16xi32>, i32) outs(%84 : tensor<16xi32>) -> tensor<16xi32>
      %86 = tensor.empty() : tensor<16xf16>
      %87 = hivm.hir.vsel ins(%83, %cst, %cst_2 : tensor<16xi1>, f16, f16) outs(%86 : tensor<16xf16>) -> tensor<16xf16>
      %expanded_11 = tensor.expand_shape %87 [[0, 1]] output_shape [16, 1] : tensor<16xf16> into tensor<16x1xf16>
      %88 = tensor.empty() : tensor<16x512xf16>
      %89 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%expanded_11 : tensor<16x1xf16>) outs(%88 : tensor<16x512xf16>) broadcast_dims = [1] -> tensor<16x512xf16>
      %90 = tensor.empty() : tensor<16x512xi1>
      %91 = hivm.hir.vcmp ins(%89, %cst_2 : tensor<16x512xf16>, f16) outs(%90 : tensor<16x512xi1>) compare_mode = <ne> -> tensor<16x512xi1>
      %alloc_12 = memref.alloc() : memref<16x512xbf16>
      scf.for %arg37 = %c0 to %c16 step %c1 {
        %extracted = tensor.extract %85[%arg37] {DiscreteMemAccess, "DuplicateTensorExtractForCube::visitedLabel" = 1 : i32} : tensor<16xi32>
        %167 = arith.index_cast %extracted : i32 to index
        %reinterpret_cast_34 = memref.reinterpret_cast %arg3 to offset: [%167], sizes: [1, 512], strides: [512, 1] : memref<?xbf16> to memref<1x512xbf16, strided<[512, 1], offset: ?>>
        %subview_35 = memref.subview %alloc_12[%arg37, 0] [1, 512] [1, 1] : memref<16x512xbf16> to memref<1x512xbf16, strided<[512, 1], offset: ?>>
        hivm.hir.load ins(%reinterpret_cast_34 : memref<1x512xbf16, strided<[512, 1], offset: ?>>) outs(%subview_35 : memref<1x512xbf16, strided<[512, 1], offset: ?>>) eviction_policy = <EvictFirst> core_type = <VECTOR>
      } {ExtractedLoadOrStore, hivm.parallel_loop}
      %92 = bufferization.to_tensor %alloc_12 restrict writable : memref<16x512xbf16>
      %93 = hivm.hir.vcast ins(%92 : tensor<16x512xbf16>) outs(%11 : tensor<16x512xf32>) -> tensor<16x512xf32>
      %94 = hivm.hir.vsel ins(%91, %93, %cst_5 : tensor<16x512xi1>, tensor<16x512xf32>, f32) outs(%11 : tensor<16x512xf32>) -> tensor<16x512xf32>
      %95 = tensor.empty() : tensor<16x512xbf16>
      %96 = hivm.hir.vcast ins(%94 : tensor<16x512xf32>) outs(%95 : tensor<16x512xbf16>) -> tensor<16x512xbf16>
      %expanded_16 = tensor.expand_shape %96 [[0], [1, 2]] output_shape [16, 32, 16] : tensor<16x512xbf16> into tensor<16x32x16xbf16>
      %109 = tensor.empty() : tensor<32x16x16xbf16>
      %110 = hivm.hir.vtranspose ins(%expanded_16 : tensor<16x32x16xbf16>) outs(%109 : tensor<32x16x16xbf16>) permutation = [1, 0, 2] -> tensor<32x16x16xbf16>
      %expanded_17 = tensor.expand_shape %110 [[0], [1, 2], [3]] output_shape [32, 1, 16, 16] : tensor<32x16x16xbf16> into tensor<32x1x16x16xbf16>
      %alloc_22 = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_22 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16x16xf32, #hivm.address_space<ub>>
      %memspacecast = memref.memory_space_cast %alloc_22 : memref<16x16xf32, #hivm.address_space<ub>> to memref<16x16xf32>
      %113 = bufferization.to_tensor %memspacecast restrict writable : memref<16x16xf32>
      %114 = hivm.hir.vbrc {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%cst_5 : f32) outs(%9 : tensor<16xf32>) -> tensor<16xf32>
      %122 = tensor.empty() : tensor<16x16xf32>
      %expanded_23 = tensor.expand_shape %114 [[0, 1]] output_shape [16, 1] : tensor<16xf32> into tensor<16x1xf32>
      %127 = hivm.hir.vreduce <max> ins(%113 : tensor<16x16xf32>) outs(%expanded_23 : tensor<16x1xf32>) reduce_dims = [1] -> tensor<16x1xf32>
      %collapsed = tensor.collapse_shape %127 [[0, 1]] : tensor<16x1xf32> into tensor<16xf32>
      %145 = hivm.hir.vmax ins(%arg34, %collapsed : tensor<16xf32>, tensor<16xf32>) outs(%9 : tensor<16xf32>) -> tensor<16xf32>
      %expanded_24 = tensor.expand_shape %145 [[0, 1]] output_shape [16, 1] : tensor<16xf32> into tensor<16x1xf32>
      %150 = hivm.hir.vsub ins(%113, %expanded_24 : tensor<16x16xf32>, tensor<16x1xf32>) outs(%122 : tensor<16x16xf32>) broadcast = [1] -> tensor<16x16xf32>
      %expanded_25 = tensor.expand_shape %13 [[0, 1]] output_shape [16, 1] : tensor<16xf32> into tensor<16x1xf32>
      %154 = hivm.hir.vreduce <sum> ins(%150 : tensor<16x16xf32>) outs(%expanded_25 : tensor<16x1xf32>) reduce_dims = [1] -> tensor<16x1xf32>
      %collapsed_26 = tensor.collapse_shape %154 [[0, 1]] : tensor<16x1xf32> into tensor<16xf32>
      %156 = hivm.hir.vadd ins(%arg35, %collapsed_26 : tensor<16xf32>, tensor<16xf32>) outs(%9 : tensor<16xf32>) -> tensor<16xf32>
      %expanded_27 = tensor.expand_shape %145 [[0, 1]] output_shape [16, 1] : tensor<16xf32> into tensor<16x1xf32>
      %159 = hivm.hir.vmul ins(%arg36, %expanded_27 : tensor<16x512xf32>, tensor<16x1xf32>) outs(%11 : tensor<16x512xf32>) broadcast = [1] -> tensor<16x512xf32>
      %alloc_31 = memref.alloc() : memref<32x1x16x16xbf16, #hivm.address_space<cbuf>>
      annotation.mark %alloc_31 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<6>} : memref<32x1x16x16xbf16, #hivm.address_space<cbuf>>
      hivm.hir.copy ins(%expanded_17 : tensor<32x1x16x16xbf16>) outs(%alloc_31 : memref<32x1x16x16xbf16, #hivm.address_space<cbuf>>) {"hivm.inserted-copy"}
      %alloc_32 = memref.alloc() : memref<16x512xf32, #hivm.address_space<ub>>
      annotation.mark %alloc_32 {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<1>} : memref<16x512xf32, #hivm.address_space<ub>>
      %memspacecast_33 = memref.memory_space_cast %alloc_32 : memref<16x512xf32, #hivm.address_space<ub>> to memref<16x512xf32>
      %162 = bufferization.to_tensor %memspacecast_33 restrict writable : memref<16x512xf32>
      %163 = hivm.hir.vadd ins(%162, %159 : tensor<16x512xf32>, tensor<16x512xf32>) outs(%11 : tensor<16x512xf32>) -> tensor<16x512xf32>
      scf.yield %145, %156, %163 : tensor<16xf32>, tensor<16xf32>, tensor<16x512xf32>
    }
    return
  }
}

// -----

// A direct store selects the index tensor axis independently of the gather.
// Extract slicing must be prepared before BubbleUp, using that selected axis.
// PRE-LABEL: After tileAndSliceStore: func.func @tile_extract_mix_aiv
// PRE: tensor.extract_slice {{.*}}[{{.*}}] [8] [1]
// PRE: %[[LOCAL:.*]] = arith.subi
// PRE: tensor.extract {{.*}}[%[[LOCAL]]] {DiscreteMemAccess, tiled_op} : tensor<8xi32>
// CHECK-LABEL: func.func @tile_extract_mix_aiv
// CHECK-NOT: tile_and_bind_subblock_reverted
// CHECK: memref.alloc() : memref<8x16xf32>
// CHECK: tensor.extract {{.*}} {DiscreteMemAccess, tiled_op} : tensor<8xi32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @tile_extract_mix_aiv(%indices: tensor<16xi32>, %source: memref<?xf32>, %output: memref<16x16xf32>, %index_output: memref<16xi32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %buffer = memref.alloc() : memref<16x16xf32>
    scf.for %iv = %c0 to %c16 step %c1 {
      %index = tensor.extract %indices[%iv] {DiscreteMemAccess} : tensor<16xi32>
      %address = arith.index_cast %index : i32 to index
      %src = memref.reinterpret_cast %source to offset: [%address], sizes: [1, 16], strides: [16, 1] : memref<?xf32> to memref<1x16xf32, strided<[16, 1], offset: ?>>
      %dst = memref.subview %buffer[%iv, 0] [1, 16] [1, 1] : memref<16x16xf32> to memref<1x16xf32, strided<[16, 1], offset: ?>>
      hivm.hir.load ins(%src : memref<1x16xf32, strided<[16, 1], offset: ?>>) outs(%dst : memref<1x16xf32, strided<[16, 1], offset: ?>>)
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    %tensor = bufferization.to_tensor %buffer restrict writable : memref<16x16xf32>
    hivm.hir.store ins(%tensor : tensor<16x16xf32>) outs(%output : memref<16x16xf32>)
    hivm.hir.store ins(%indices : tensor<16xi32>) outs(%index_output : memref<16xi32>)
    return
  }
}

// -----
// Extracts without DiscreteMemAccess retain the full index tensor.
// PRE-LABEL: After tileAndSliceStore: func.func @unmarked_extract_mix_aiv
// PRE-NOT: tensor.extract_slice {{.*}}] [8] [1]
// PRE: tensor.extract {{.*}} : tensor<16xi32>
// CHECK-LABEL: func.func @unmarked_extract_mix_aiv
// CHECK: memref.alloc() : memref<8x16xf32>
// CHECK: tensor.extract {{.*}} : tensor<16xi32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @unmarked_extract_mix_aiv(%indices: tensor<16xi32>, %source: memref<?xf32>, %output: memref<16x16xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %buffer = memref.alloc() : memref<16x16xf32>
    scf.for %iv = %c0 to %c16 step %c1 {
      %index = tensor.extract %indices[%iv] : tensor<16xi32>
      %address = arith.index_cast %index : i32 to index
      %src = memref.reinterpret_cast %source to offset: [%address], sizes: [1, 16], strides: [16, 1] : memref<?xf32> to memref<1x16xf32, strided<[16, 1], offset: ?>>
      %dst = memref.subview %buffer[%iv, 0] [1, 16] [1, 1] : memref<16x16xf32> to memref<1x16xf32, strided<[16, 1], offset: ?>>
      hivm.hir.load ins(%src : memref<1x16xf32, strided<[16, 1], offset: ?>>) outs(%dst : memref<1x16xf32, strided<[16, 1], offset: ?>>)
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    %tensor = bufferization.to_tensor %buffer restrict writable : memref<16x16xf32>
    hivm.hir.store ins(%tensor : tensor<16x16xf32>) outs(%output : memref<16x16xf32>)
    return
  }
}

// -----
// Sharing an IV does not select the index tensor's axis.
// PRE-LABEL: After tileAndSliceStore: func.func @independent_extract_mix_aiv
// PRE-NOT: tensor.extract_slice {{.*}}] [8] [1]
// PRE: tensor.extract {{.*}} {DiscreteMemAccess} : tensor<16xi32>
// CHECK-LABEL: func.func @independent_extract_mix_aiv
// CHECK: memref.alloc() : memref<8x16xf32>
// CHECK: tensor.extract {{.*}} {DiscreteMemAccess} : tensor<16xi32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @independent_extract_mix_aiv(%indices: tensor<16xi32>, %source: memref<?xf32>, %output: memref<16x16xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %buffer = memref.alloc() : memref<16x16xf32>
    scf.for %iv = %c0 to %c16 step %c1 {
      %index = tensor.extract %indices[%iv] {DiscreteMemAccess} : tensor<16xi32>
      %address = arith.index_cast %index : i32 to index
      %src = memref.reinterpret_cast %source to offset: [%address], sizes: [1, 16], strides: [16, 1] : memref<?xf32> to memref<1x16xf32, strided<[16, 1], offset: ?>>
      %dst = memref.subview %buffer[%iv, 0] [1, 16] [1, 1] : memref<16x16xf32> to memref<1x16xf32, strided<[16, 1], offset: ?>>
      hivm.hir.load ins(%src : memref<1x16xf32, strided<[16, 1], offset: ?>>) outs(%dst : memref<1x16xf32, strided<[16, 1], offset: ?>>)
    } {ExtractedLoadOrStore, hivm.parallel_loop}
    %tensor = bufferization.to_tensor %buffer restrict writable : memref<16x16xf32>
    hivm.hir.store ins(%tensor : tensor<16x16xf32>) outs(%output : memref<16x16xf32>)
    return
  }
}

// -----

// The final row tile has only 21 rows. Seed CV1:2 on the static column axis.
// CHECK-LABEL: func.func @partial_row_tile_mix_aiv
// CHECK: scf.for {{.*}} iter_args
// CHECK: %[[ROW:.*]] = affine.apply
// CHECK: %[[ROWS:.*]] = affine.min
// CHECK: tensor.extract_slice %{{.*}}[%[[ROW]], 0] [%[[ROWS]], 56] [1, 1] : tensor<210x56xf32> to tensor<?x56xf32>
// CHECK: hivm.hir.vabs ins(%{{.*}} : tensor<?x56xf32>)
// CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[%[[ROW]], 0] [%[[ROWS]], 56] [1, 1]
// CHECK: hivm.hir.store ins(%{{.*}} : tensor<210x56xf32>)
// PRE-LABEL: After tileAndSliceStore: func.func @partial_row_tile_mix_aiv
// PRE: hivm.hir.store ins({{.*}} : tensor<210x56xf32>)
#tail = affine_map<(d0) -> (210 - d0, 27)>
module attributes {hacc.target = #hacc.target<"Ascend910B3">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @partial_row_tile_mix_aiv(%src: tensor<210x112xf32>, %out: memref<210x112xf32>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c27 = arith.constant 27 : index
    %c210 = arith.constant 210 : index
    %init = tensor.empty() : tensor<210x112xf32>
    %result = scf.for %row = %c0 to %c210 step %c27 iter_args(%acc = %init) -> (tensor<210x112xf32>) {
      %rows = affine.min #tail(%row)
      %slice = tensor.extract_slice %src[%row, 0] [%rows, 112] [1, 1] : tensor<210x112xf32> to tensor<?x112xf32>
      %tile = tensor.empty(%rows) : tensor<?x112xf32>
      %abs = hivm.hir.vabs ins(%slice : tensor<?x112xf32>) outs(%tile : tensor<?x112xf32>) -> tensor<?x112xf32>
      %updated = tensor.insert_slice %abs into %acc[%row, 0] [%rows, 112] [1, 1] : tensor<?x112xf32> into tensor<210x112xf32>
      scf.yield %updated : tensor<210x112xf32>
    } {hivm.tile_cube_vector_loop, hivm.tiling_dim = 0 : i64}
    hivm.hir.store ins(%result : tensor<210x112xf32>) outs(%out : memref<210x112xf32>)
    return
  }
}

// -----

// Each 108-element sub-block processes eight tiles of alternating size.
// CHECK-DAG: #[[$TILE_START:map[0-9]*]] = affine_map<(d0)[s0] -> ((-d0 + s0 * 27 + 1) floordiv 2)>
// CHECK-DAG: #[[$TILE_SIZE:map[0-9]*]] = affine_map<(d0)[s0] -> ((-d0 + s0 * 27) floordiv 2 - (-d0 + s0 * 27 + 1) floordiv 2 + 14)>
// CHECK-LABEL: func.func @odd_loop_tile(
// CHECK-DAG: %[[OFFSET:[0-9]+]] = affine.apply #[[$TILE_START]]
// CHECK-DAG: %[[SIZE:[0-9]+]] = affine.apply #[[$TILE_SIZE]]
// CHECK: tensor.extract_slice {{.*}}[%[[OFFSET]]] [%[[SIZE]]] [1] : tensor<108xf32> to tensor<?xf32>
// CHECK: hivm.hir.vabs
// CHECK: tensor.insert_slice {{.*}}[%[[OFFSET]]] [%[[SIZE]]] [1] : tensor<?xf32> into tensor<108xf32>
// CHECK: hivm.hir.store
// CHECK: mapping = [#hivm.sub_block<x>]
module attributes {hacc.target = #hacc.target<"Ascend910B3">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @odd_loop_tile(%src: memref<216xf32>, %dst: memref<216xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
    %c0 = arith.constant 0 : index
    %c27 = arith.constant 27 : index
    %c216 = arith.constant 216 : index
    %input = bufferization.to_tensor %src restrict : memref<216xf32>
    %empty = tensor.empty() : tensor<216xf32>
    %result = scf.for %i = %c0 to %c216 step %c27 iter_args(%out = %empty) -> (tensor<216xf32>) {
      %tile = tensor.extract_slice %input[%i] [27] [1] : tensor<216xf32> to tensor<27xf32>
      %init = tensor.empty() : tensor<27xf32>
      %abs = hivm.hir.vabs ins(%tile : tensor<27xf32>) outs(%init : tensor<27xf32>) -> tensor<27xf32>
      %updated = tensor.insert_slice %abs into %out[%i] [27] [1] : tensor<27xf32> into tensor<216xf32>
      scf.yield %updated : tensor<216xf32>
    }
    hivm.hir.store ins(%result : tensor<216xf32>) outs(%dst : memref<216xf32>)
    return
  }
}

// -----

// The store seeds a row tile. The inner extract restricts the dynamic column
// dimension independently, so its width must survive bubbling the row tile.
// CHECK-LABEL: func.func @row_tile_with_dynamic_source_width(
// CHECK: scf.for
// CHECK: memref.subview %arg0[%{{.*}}, 0] [12, %{{.*}}] [1, 1]
// CHECK: tensor.extract_slice %{{.*}}[0, 0] [12, 10] [1, 1]
// CHECK: hivm.hir.store ins(%{{.*}} : tensor<12x10xi32>)
func.func @row_tile_with_dynamic_source_width(%src: memref<24x?xf32>, %dst: memref<24x10xi32>)
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix, mix_mode = "mix"} {
  %input = bufferization.to_tensor %src restrict : memref<24x?xf32>
  %columns = tensor.extract_slice %input[0, 0] [24, 10] [1, 1]
      : tensor<24x?xf32> to tensor<24x10xf32>
  %wide = hivm.hir.bitcast %columns : tensor<24x10xf32> -> tensor<24x10xi32>
  hivm.hir.store ins(%wide : tensor<24x10xi32>) outs(%dst : memref<24x10xi32>)
  return
}

// -----
//
// The store-only loop has no result through which BubbleUp can normalize it.
// Each sub-block traverses its 64 rows in eight tiles of eight rows.
// CHECK: #[[$BLOCK_MAP:.+]] = affine_map<()[s0] -> (s0 * 64)>
// CHECK: #[[$ITER_MAP:.+]] = affine_map<()[s0] -> (s0 * 8)>
// CHECK-LABEL: func.func @resultless_vector_tile
// CHECK-DAG: %[[EIGHT:.*]] = arith.constant 8 : index
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : index
// CHECK: scf.for %[[BLOCK_ID:.*]] =
// CHECK: %[[BLOCK_ROW:.*]] = affine.apply #[[$BLOCK_MAP]]()[%[[BLOCK_ID]]]
// CHECK: scf.for %[[ITER:.*]] = {{.*}} to %[[EIGHT]] step %[[ONE]]
// CHECK: %[[ITER_ROW:.*]] = affine.apply #[[$ITER_MAP]]()[%[[ITER]]]
// CHECK: tensor.extract_slice {{.*}} [8, 256] [1, 1] : tensor<64x256xf32> to tensor<8x256xf32>
// CHECK: %[[BLOCK_DST:.*]] = memref.subview %{{.*}}[%[[BLOCK_ROW]], 0] [64, 256] [1, 1]
// CHECK: %[[TILE_DST:.*]] = memref.subview %[[BLOCK_DST]][%[[ITER_ROW]], 0] [8, 256] [1, 1]
// CHECK: hivm.hir.store ins({{.*}} : tensor<8x256xf32>) outs(%[[TILE_DST]] : memref<8x256xf32
// CHECK: mapping = [#hivm.sub_block<x>]
module attributes {hacc.target = #hacc.target<"Ascend910B3">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @resultless_vector_tile(%src: tensor<128x256xf32>, %dst: memref<128x256xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c128 = arith.constant 128 : index
    scf.for %row = %c0 to %c128 step %c16 {
      %src_tile = tensor.extract_slice %src[%row, 0] [16, 256] [1, 1] : tensor<128x256xf32> to tensor<16x256xf32>
      %empty = tensor.empty() : tensor<16x256xf32>
      %loaded = hivm.hir.load ins(%src_tile : tensor<16x256xf32>) outs(%empty : tensor<16x256xf32>) -> tensor<16x256xf32>
      %dst_tile = memref.subview %dst[%row, 0] [16, 256] [1, 1] : memref<128x256xf32> to memref<16x256xf32, strided<[256, 1], offset: ?>>
      hivm.hir.store ins(%loaded : tensor<16x256xf32>) outs(%dst_tile : memref<16x256xf32, strided<[256, 1], offset: ?>>)
    } {hivm.tile_cube_vector_loop, hivm.tiling_dim = 0 : i64}
    return
  }
}

// -----
// A 32x64 store inside a step-32 row loop is column-split for the two
// sub-blocks. Bubble-up must slice the tensor source and the memref
// destination together, so the column-split store keeps matching shapes and
// the pass does not revert on a src/dst dimension mismatch.
// CHECK-NOT: hivm.tile_and_bind_subblock_reverted
// CHECK-LABEL: func.func @column_split_store_slice_mix_aiv
// CHECK: hivm.hir.store ins(%{{.*}} : tensor<16x64xf32>) outs(%{{.*}} : memref<16x64xf32
// CHECK-NOT: memref<32x16xf32>
// CHECK: map_for_to_forall

module attributes {hacc.target = #hacc.target<"Ascend910B3">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  // expected-remark @+1 {{Selected tiling dim might have broadcast two different axis. Automatically disables strict mode.}}
  func.func @column_split_store_slice_mix_aiv(%workspace: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %gm: memref<?xf32> {tt.tensor_kind = 1 : i32}, %ub: index, %len: index, %gm_off: index, %row_off: index, %col_off: index, %rows: index, %cols: index) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.part_of_mix} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %cst = arith.constant 0.000000e+00 : f32
    %w64 = memref_ext.alloc_workspace() from %workspace offset = [%c0] : from memref<?xi8> to memref<4x64x64xf32>
    %w64b = memref_ext.alloc_workspace() from %workspace offset = [%c0] : from memref<?xi8> to memref<4x64x64xf32>
    %w32 = memref_ext.alloc_workspace() from %workspace offset = [%c0] : from memref<?xi8> to memref<4x64x32xf32>
    %w32b = memref_ext.alloc_workspace() from %workspace offset = [%c0] : from memref<?xi8> to memref<4x64x32xf32>
    %acc = tensor.empty() : tensor<4x64x32xf32>
    %row = tensor.empty() : tensor<4x64xf32>
    %mask4 = tensor.empty() : tensor<4x64x64xi1>
    %mat4 = tensor.empty() : tensor<4x64x64xf32>
    %full = tensor.empty() : tensor<64x64xf32>
    %arange_out = tensor.empty() : tensor<64xi32>
    %arange = hivm.hir.varange {vector_producer_to_fuse_0} offset[%c0] strides[%c1] outs(%arange_out : tensor<64xi32>) -> tensor<64xi32>
    %brc_i = tensor.empty() : tensor<64x64xi32>
    %cmp_out = tensor.empty() : tensor<64x64xi1>
    %tail_out = tensor.empty() : tensor<64x32xf32>
    scf.for %iv = %c0 to %ub step %c1 {
      %produced:4 = scf.for %j = %c0 to %ub step %c1 iter_args(%a0 = %row, %a1 = %mask4, %a2 = %mat4, %a3 = %row) -> (tensor<4x64xf32>, tensor<4x64x64xi1>, tensor<4x64x64xf32>, tensor<4x64xf32>) {
        %alloc = memref.alloc() : memref<64x1xf32>
        %loaded = bufferization.to_tensor %alloc restrict writable : memref<64x1xf32>
        %collapsed = tensor.collapse_shape %loaded [[0, 1]] {vector_producer_to_fuse_0} : tensor<64x1xf32> into tensor<64xf32>
        // expected-warning @+1 {{Extract slice is not fully bubbled up}}
        %expanded = tensor.expand_shape %arange [[0, 1]] output_shape [64, 1] {vector_producer_to_fuse_0} : tensor<64xi32> into tensor<64x1xi32>
        %expanded_4 = tensor.expand_shape %arange [[0, 1]] output_shape [1, 64] {vector_producer_to_fuse_0} : tensor<64xi32> into tensor<1x64xi32>
        %broadcast = hivm.hir.vbrc {vector_producer_to_fuse_0} ins(%expanded_4 : tensor<1x64xi32>) outs(%brc_i : tensor<64x64xi32>) broadcast_dims = [0] -> tensor<64x64xi32>
        %vmax = hivm.hir.vmax {vector_producer_to_fuse_0} ins(%expanded, %expanded_4 : tensor<64x1xi32>, tensor<1x64xi32>) outs(%brc_i : tensor<64x64xi32>) broadcast = [0, 1] -> tensor<64x64xi32>
        %cmp = hivm.hir.vcmp {vector_producer_to_fuse_0} ins(%vmax, %broadcast : tensor<64x64xi32>, tensor<64x64xi32>) outs(%cmp_out : tensor<64x64xi1>) -> tensor<64x64xi1>
        %inserted_mask = tensor.insert_slice %cmp into %a1[%j, 0, 0] [1, 64, 64] [1, 1, 1] : tensor<64x64xi1> into tensor<4x64x64xi1>
        %expanded_9 = tensor.expand_shape %loaded [[0, 1], [2]] output_shape [1, 64, 1] : tensor<64x1xf32> into tensor<1x64x1xf32>
        %collapsed_10 = tensor.collapse_shape %expanded_9 [[0], [1, 2]] {vector_producer_to_fuse_0} : tensor<1x64x1xf32> into tensor<1x64xf32>
        %sub = hivm.hir.vsub {vector_producer_to_fuse_0} ins(%collapsed_10, %loaded : tensor<1x64xf32>, tensor<64x1xf32>) outs(%full : tensor<64x64xf32>) broadcast = [0, 1] -> tensor<64x64xf32>
        %inserted_mat = tensor.insert_slice %sub into %a2[%j, 0, 0] [1, 64, 64] [1, 1, 1] : tensor<64x64xf32> into tensor<4x64x64xf32>
        %inserted_row = tensor.insert_slice %collapsed into %a3[%j, 0] [1, 64] [1, 1] : tensor<64xf32> into tensor<4x64xf32>
        scf.yield %a0, %inserted_mask, %inserted_mat, %inserted_row : tensor<4x64xf32>, tensor<4x64x64xi1>, tensor<4x64x64xf32>, tensor<4x64xf32>
      }
      %src64 = bufferization.to_tensor %w64 restrict writable : memref<4x64x64xf32>
      %src32 = bufferization.to_tensor %w32b restrict writable : memref<4x64x32xf32>
      %carried = scf.for %j = %c0 to %ub step %c1 iter_args(%acc_j = %acc) -> (tensor<4x64x32xf32>) {
        %subview = memref.subview %w64b[%j, 0, 0] [1, 64, 64] [1, 1, 1] : memref<4x64x64xf32> to memref<1x64x64xf32, strided<[4096, 64, 1], offset: ?>>
        %collapse_shape = memref.collapse_shape %subview [[0, 1], [2]] : memref<1x64x64xf32, strided<[4096, 64, 1], offset: ?>> into memref<64x64xf32, strided<[64, 1], offset: ?>>
        %tile64 = tensor.extract_slice %src64[%j, 0, 0] [1, 64, 64] [1, 1, 1] : tensor<4x64x64xf32> to tensor<64x64xf32>
        %tile32 = tensor.extract_slice %src32[%j, 0, 0] [1, 64, 32] [1, 1, 1] : tensor<4x64x32xf32> to tensor<64x32xf32>
        %mat = tensor.extract_slice %produced#2[%j, 0, 0] [1, 64, 64] [1, 1, 1] : tensor<4x64x64xf32> to tensor<64x64xf32>
        %mask = tensor.extract_slice %produced#1[%j, 0, 0] [1, 64, 64] [1, 1, 1] : tensor<4x64x64xi1> to tensor<64x64xi1>
        %row_dyn = tensor.extract_slice %produced#3[%j, 0] [1, 64] [1, 1] : tensor<4x64xf32> to tensor<64xf32>
        %row_part = tensor.extract_slice %row_dyn[0] [%len] [1] : tensor<64xf32> to tensor<?xf32>
        %row_dst = tensor.extract_slice %produced#0[%j, 0] [1, 64] [1, 1] : tensor<4x64xf32> to tensor<64xf32>
        %inserted_slice = tensor.insert_slice %row_part into %row_dst[0] [%len] [1] : tensor<?xf32> into tensor<64xf32>
        %acc_tile = tensor.extract_slice %acc_j[%j, 0, 0] [1, 64, 32] [1, 1, 1] : tensor<4x64x32xf32> to tensor<64x32xf32>
        %reduced = scf.for %r = %c0 to %c64 step %c32 iter_args(%acc_r = %acc_tile) -> (tensor<64x32xf32>) {
          %mask_r = tensor.extract_slice %mask[%r, 0] [32, 64] [1, 1] : tensor<64x64xi1> to tensor<32x64xi1>
          %src_r = tensor.extract_slice %tile64[%r, 0] [32, 64] [1, 1] : tensor<64x64xf32> to tensor<32x64xf32>
          %buf = tensor.empty() : tensor<32x64xf32>
          %ld = hivm.hir.load ins(%src_r : tensor<32x64xf32>) outs(%buf : tensor<32x64xf32>) {"hivm.inserted-load", vector_producer_to_fuse_1} core_type = <VECTOR> -> tensor<32x64xf32>
          %mat_r = tensor.extract_slice %mat[%r, 0] [32, 64] [1, 1] : tensor<64x64xf32> to tensor<32x64xf32>
          %mul = hivm.hir.vmul {vector_producer_to_fuse_1} ins(%ld, %mat_r : tensor<32x64xf32>, tensor<32x64xf32>) outs(%buf : tensor<32x64xf32>) -> tensor<32x64xf32>
          %sel = hivm.hir.vsel {vector_producer_to_fuse_1} ins(%mask_r, %mul, %cst : tensor<32x64xi1>, tensor<32x64xf32>, f32) outs(%buf : tensor<32x64xf32>) -> tensor<32x64xf32>
          %dst = memref.subview %collapse_shape[%r, 0] [32, 64] [1, 1] : memref<64x64xf32, strided<[64, 1], offset: ?>> to memref<32x64xf32, strided<[64, 1], offset: ?>>
          hivm.hir.store ins(%sel : tensor<32x64xf32>) outs(%dst : memref<32x64xf32, strided<[64, 1], offset: ?>>) {op_to_tile_1_0}
          %part = tensor.extract_slice %tile32[%r, 0] [32, 32] [1, 1] : tensor<64x32xf32> to tensor<32x32xf32>
          %buf32 = tensor.empty() : tensor<32x32xf32>
          %ld32 = hivm.hir.load ins(%part : tensor<32x32xf32>) outs(%buf32 : tensor<32x32xf32>) {"hivm.inserted-load", vector_producer_to_fuse_1} core_type = <VECTOR> -> tensor<32x32xf32>
          %row_r = tensor.extract_slice %inserted_slice[%r] [32] [1] : tensor<64xf32> to tensor<32xf32>
          %expanded_row = tensor.expand_shape %row_r [[0, 1]] output_shape [32, 1] : tensor<32xf32> into tensor<32x1xf32>
          %acc_r_slice = tensor.extract_slice %acc_r[%r, 0] [32, 32] [1, 1] : tensor<64x32xf32> to tensor<32x32xf32>
          %mul_b = hivm.hir.vmul {vector_producer_to_fuse_1} ins(%ld32, %expanded_row : tensor<32x32xf32>, tensor<32x1xf32>) outs(%acc_r_slice : tensor<32x32xf32>) broadcast = [1] -> tensor<32x32xf32>
          %inserted = tensor.insert_slice %mul_b into %acc_r[%r, 0] [32, 32] [1, 1] : tensor<32x32xf32> into tensor<64x32xf32>
          scf.yield %inserted : tensor<64x32xf32>
        }
        %yield_acc = tensor.insert_slice %reduced into %acc_j[%j, 0, 0] [1, 64, 32] [1, 1, 1] : tensor<64x32xf32> into tensor<4x64x32xf32>
        scf.yield %yield_acc : tensor<4x64x32xf32>
      }
      %tail_src = bufferization.to_tensor %w32 restrict writable : memref<4x64x32xf32>
      scf.for %j = %c0 to %ub step %c1 {
        %view = memref.reinterpret_cast %gm to offset: [%gm_off], sizes: [64, 32], strides: [1024, 1] : memref<?xf32> to memref<64x32xf32, strided<[1024, 1], offset: ?>>
        %tile = tensor.extract_slice %tail_src[%j, 0, 0] [1, 64, 32] [1, 1, 1] : tensor<4x64x32xf32> to tensor<64x32xf32>
        %ld = hivm.hir.load ins(%tile : tensor<64x32xf32>) outs(%tail_out : tensor<64x32xf32>) {"hivm.inserted-load", vector_producer_to_fuse_2} core_type = <VECTOR> -> tensor<64x32xf32>
        %prev = tensor.extract_slice %carried[%j, 0, 0] [1, 64, 32] [1, 1, 1] : tensor<4x64x32xf32> to tensor<64x32xf32>
        %sum = hivm.hir.vadd {vector_producer_to_fuse_2} ins(%ld, %prev : tensor<64x32xf32>, tensor<64x32xf32>) outs(%tail_out : tensor<64x32xf32>) -> tensor<64x32xf32>
        %slice = tensor.extract_slice %sum[%row_off, %col_off] [%rows, %cols] [1, 1] : tensor<64x32xf32> to tensor<?x?xf32>
        %sub = memref.subview %view[0, 0] [%rows, %cols] [1, 1] : memref<64x32xf32, strided<[1024, 1], offset: ?>> to memref<?x?xf32, strided<[1024, 1], offset: ?>>
        hivm.hir.store ins(%slice : tensor<?x?xf32>) outs(%sub : memref<?x?xf32, strided<[1024, 1], offset: ?>>) {op_to_tile_2_0}
      }
    }
    return
  }
}

// -----

// A scalar bit RMW over a tiled GM base now admits the same row partition as
// the writer, so the private storage is halved and only this core's rows are
// read.
// CHECK-NOT: hivm.tile_and_bind_subblock_reverted
// CHECK-LABEL: func.func @scalar_bit_rmw_materialization
// CHECK: %[[RAW:.*]] = memref.alloc() {{.*}} : memref<2048xi8
// CHECK: hivm.hir.load
// CHECK: hivm.hir.store
// CHECK: mapping = [#hivm.sub_block<x>]
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950">,
                   hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @scalar_bit_rmw_materialization(
      %mask_base: memref<?xi8, #hivm.address_space<gm>>,
      %output_base: memref<?xf32, #hivm.address_space<gm>>,
      %base: index)
      attributes {hacc.entry, hivm.packed_bool_scalar_access,
                  hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>,
                  hivm.part_of_mix, mix_mode = "mix"} {
    %offset = arith.constant 0 : index
    %zero = arith.constant 0.0 : f32
    %byte_zero = arith.constant 0 : i8
    %mask_gm = memref.reinterpret_cast %mask_base to offset: [%base], sizes: [128, 16], strides: [16, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
    %output_gm = memref.reinterpret_cast %output_base to offset: [%base], sizes: [128, 16], strides: [16, 1] : memref<?xf32, #hivm.address_space<gm>> to memref<128x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
    %score = memref.alloc() : memref<128x16xf32, #hivm.address_space<ub>>
    annotation.mark %score {effects = ["write", "read"],
        hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}
        : memref<128x16xf32, #hivm.address_space<ub>>
    %storage = memref.alloc() {alignment = 32 : i64} : memref<4096xi8, #hivm.address_space<ub>>
    %rows = memref.view %storage[%offset][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x32xi8, #hivm.address_space<ub>>
    %payload = memref.subview %rows[0, 0] [128, 16] [1, 1] : memref<128x32xi8, #hivm.address_space<ub>> to memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    hivm.hir.load ins(%mask_gm : memref<128x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>) outs(%payload : memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>)
    %mask = bufferization.to_tensor %payload restrict writable : memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    %condition_empty = tensor.empty() : tensor<128x16xi1>
    %condition = hivm.hir.vcmp ins(%mask, %byte_zero : tensor<128x16xi8>, i8) outs(%condition_empty : tensor<128x16xi1>) compare_mode = <ne> -> tensor<128x16xi1>
    %scores = bufferization.to_tensor %score restrict writable : memref<128x16xf32, #hivm.address_space<ub>>
    %result_empty = tensor.empty() : tensor<128x16xf32>
    %result = hivm.hir.vsel ins(%condition, %scores, %zero : tensor<128x16xi1>, tensor<128x16xf32>, f32) outs(%result_empty : tensor<128x16xf32>) -> tensor<128x16xf32>
    hivm.hir.store ins(%result : tensor<128x16xf32>) outs(%output_gm : memref<128x16xf32, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
    return
  }
}

// -----

// The tensor writer and byte DMA are a single physical transaction. Both
// halves must be tiled together and still reference the same allocation.
// CHECK-NOT: hivm.tile_and_bind_subblock_reverted
// CHECK-LABEL: func.func @packed_store_aliases_mix_aiv
// CHECK: tensor<64x128xi1>
// CHECK: hivm.hir.copy
// CHECK-SAME: tensor<64x128xi1>
// CHECK: hivm.hir.store
// CHECK-SAME: memref<64x16xi8
// CHECK: mapping = [#hivm.sub_block<x>]
module attributes {hacc.target = #hacc.target<"Ascend950">,
                   hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @packed_store_aliases_mix_aiv(
      %gm_base: memref<?xi8, #hivm.address_space<gm>>, %base: index)
      attributes {hacc.entry,
                  hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>,
                  hivm.part_of_mix, mix_mode = "mix"} {
    %zero = arith.constant 0.0 : f32
    %gm = memref.reinterpret_cast %gm_base to offset: [%base], sizes: [128, 16], strides: [16, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
    %score = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>>
    annotation.mark %score {effects = ["write", "read"],
        hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}
        : memref<128x128xf32, #hivm.address_space<ub>>
    %tensor = bufferization.to_tensor %score restrict writable
        : memref<128x128xf32, #hivm.address_space<ub>>
    %empty = tensor.empty() : tensor<128x128xi1>
    %keep = hivm.hir.vcmp ins(%tensor, %zero : tensor<128x128xf32>, f32)
        outs(%empty : tensor<128x128xi1>) compare_mode = <gt>
        -> tensor<128x128xi1>
    %offset = arith.constant 0 : index
    %storage = memref.alloc() {alignment = 32 : i64, packed_bool_store_id = 0 : i64} : memref<4096xi8, #hivm.address_space<ub>>
    %byte_rows = memref.view %storage[%offset][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x32xi8, #hivm.address_space<ub>>
    %payload = memref.subview %byte_rows[0, 0] [128, 16] [1, 1] : memref<128x32xi8, #hivm.address_space<ub>> to memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    %bits = memref.view %storage[%offset][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x256xi1, #hivm.address_space<ub>>
    %dst = memref.subview %bits[0, 0] [128, 128] [1, 1] : memref<128x256xi1, #hivm.address_space<ub>> to memref<128x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
    hivm.hir.copy ins(%keep : tensor<128x128xi1>)
        outs(%dst : memref<128x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>)
    %payload_tensor = bufferization.to_tensor %payload restrict writable : memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    hivm.hir.store ins(%payload_tensor : tensor<128x16xi8>) outs(%gm : memref<128x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
    return
  }
}

// -----

// CHECK: hivm.tile_and_bind_subblock_reverted
// CHECK-LABEL: func.func @packed_store_dynamic_rows_mix_aiv
// CHECK-NOT: tensor<64x128xi1>
// CHECK: tensor<128x128xi1>
// CHECK: hivm.hir.store
// CHECK-NOT: mapping = [#hivm.sub_block<x>]
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950">,
                   hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @packed_store_dynamic_rows_mix_aiv(
      %gm_base: memref<?xi8, #hivm.address_space<gm>>, %base: index, %rows: index)
      attributes {hacc.entry,
                  hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>,
                  hivm.part_of_mix, mix_mode = "mix"} {
    %zero = arith.constant 0.0 : f32
    %gm = memref.reinterpret_cast %gm_base to offset: [%base], sizes: [128, 16], strides: [16, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
    %score = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>>
    annotation.mark %score {effects = ["write", "read"],
        hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}
        : memref<128x128xf32, #hivm.address_space<ub>>
    %tensor = bufferization.to_tensor %score restrict writable
        : memref<128x128xf32, #hivm.address_space<ub>>
    %empty = tensor.empty() : tensor<128x128xi1>
    %keep = hivm.hir.vcmp ins(%tensor, %zero : tensor<128x128xf32>, f32)
        outs(%empty : tensor<128x128xi1>) compare_mode = <gt>
        -> tensor<128x128xi1>
    %offset = arith.constant 0 : index
    %storage = memref.alloc() {alignment = 32 : i64, packed_bool_store_id = 0 : i64} : memref<4096xi8, #hivm.address_space<ub>>
    %byte_rows = memref.view %storage[%offset][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x32xi8, #hivm.address_space<ub>>
    %payload = memref.subview %byte_rows[0, 0] [128, 16] [1, 1] : memref<128x32xi8, #hivm.address_space<ub>> to memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    %bits = memref.view %storage[%offset][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x256xi1, #hivm.address_space<ub>>
    %dst = memref.subview %bits[0, 0] [128, 128] [1, 1] : memref<128x256xi1, #hivm.address_space<ub>> to memref<128x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
    hivm.hir.copy ins(%keep : tensor<128x128xi1>)
        outs(%dst : memref<128x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>)
    %short_src = memref.subview %payload[0, 0] [%rows, 16] [1, 1] : memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>> to memref<?x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    %short_dst = memref.subview %gm[0, 0] [%rows, 16] [1, 1] : memref<128x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>> to memref<?x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
    %short_tensor = bufferization.to_tensor %short_src restrict writable : memref<?x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    hivm.hir.store ins(%short_tensor : tensor<?x16xi8>) outs(%short_dst : memref<?x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
    return
  }
}

// -----

// An aligned i1 consumer may already be flattened while its byte DMA stays
// two-dimensional. Compare physical bit spans, not logical axis numbers.
// CHECK-NOT: hivm.tile_and_bind_subblock_reverted
// CHECK-LABEL: func.func @packed_store_flattened_mix_aiv
// CHECK: hivm.hir.copy
// CHECK-SAME: tensor<16384xi1>
// CHECK: hivm.hir.store
// CHECK-SAME: memref<64x32xi8
// CHECK: mapping = [#hivm.sub_block<x>]
module attributes {hacc.target = #hacc.target<"Ascend950">,
                   hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @packed_store_flattened_mix_aiv(
      %gm_base: memref<?xi8, #hivm.address_space<gm>>, %base: index)
      attributes {hacc.entry,
                  hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>,
                  hivm.part_of_mix, mix_mode = "mix"} {
    %zero = arith.constant 0.0 : f32
    %gm = memref.reinterpret_cast %gm_base to offset: [%base], sizes: [128, 32], strides: [32, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x32xi8, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>
    %score = memref.alloc() : memref<128x256xf32, #hivm.address_space<ub>>
    annotation.mark %score {effects = ["write", "read"],
        hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}
        : memref<128x256xf32, #hivm.address_space<ub>>
    %tensor = bufferization.to_tensor %score restrict writable
        : memref<128x256xf32, #hivm.address_space<ub>>
    %empty = tensor.empty() : tensor<128x256xi1>
    %keep = hivm.hir.vcmp ins(%tensor, %zero : tensor<128x256xf32>, f32)
        outs(%empty : tensor<128x256xi1>) compare_mode = <gt>
        -> tensor<128x256xi1>
    %offset = arith.constant 0 : index
    %storage = memref.alloc() {alignment = 32 : i64, packed_bool_store_id = 0 : i64} : memref<4096xi8, #hivm.address_space<ub>>
    %byte_rows = memref.view %storage[%offset][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x32xi8, #hivm.address_space<ub>>
    %payload = memref.subview %byte_rows[0, 0] [128, 32] [1, 1] : memref<128x32xi8, #hivm.address_space<ub>> to memref<128x32xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    %flat = tensor.collapse_shape %keep [[0, 1]] : tensor<128x256xi1> into tensor<32768xi1>
    %dst = memref.view %storage[%offset][] : memref<4096xi8, #hivm.address_space<ub>> to memref<32768xi1, #hivm.address_space<ub>>
    hivm.hir.copy ins(%flat : tensor<32768xi1>) outs(%dst : memref<32768xi1, #hivm.address_space<ub>>)
    %payload_tensor = bufferization.to_tensor %payload restrict writable : memref<128x32xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    hivm.hir.store ins(%payload_tensor : tensor<128x32xi8>) outs(%gm : memref<128x32xi8, strided<[32, 1], offset: ?>, #hivm.address_space<gm>>)
    return
  }
}

// -----

// A row reduction is legal when the two sub-block results are exchanged and
// combined before the predicate is materialized. Check both reduction stages,
// synchronization and the identical local physical span of the two writers.
// CHECK-NOT: hivm.tile_and_bind_subblock_reverted
// CHECK-LABEL: func.func @packed_store_reduction_axis_mix_aiv
// CHECK: hivm.hir.vreduce
// CHECK-SAME: tensor<64x128xf32>
// CHECK: memref_ext.alloc_workspace() : memref<2x128xf32>
// CHECK: hivm.hir.sync_block[<ALL_SUB_VECTOR>
// CHECK: hivm.hir.store
// CHECK: hivm.hir.sync_block[<ALL_SUB_VECTOR>
// CHECK: hivm.hir.load
// CHECK: hivm.hir.vreduce
// CHECK-SAME: tensor<2x128xf32>
// CHECK: hivm.hir.vbrc
// CHECK-SAME: tensor<64x128xf32>
// CHECK: hivm.hir.copy
// CHECK-SAME: tensor<64x128xi1>
// CHECK: hivm.hir.store
// CHECK-SAME: memref<64x16xi8
// CHECK: mapping = [#hivm.sub_block<x>]
module attributes {hacc.target = #hacc.target<"Ascend950">,
                   hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @packed_store_reduction_axis_mix_aiv(
      %gm_base: memref<?xi8, #hivm.address_space<gm>>, %base: index)
      attributes {hacc.entry,
                  hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>,
                  hivm.part_of_mix, mix_mode = "mix"} {
    %zero = arith.constant 0.0 : f32
    %gm = memref.reinterpret_cast %gm_base to offset: [%base], sizes: [128, 16], strides: [16, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
    %score = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>>
    annotation.mark %score {effects = ["write", "read"],
        hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}
        : memref<128x128xf32, #hivm.address_space<ub>>
    %tensor = bufferization.to_tensor %score restrict writable
        : memref<128x128xf32, #hivm.address_space<ub>>
    %reduced_empty = tensor.empty() : tensor<1x128xf32>
    %reduced = hivm.hir.vreduce <max> ins(%tensor : tensor<128x128xf32>) outs(%reduced_empty : tensor<1x128xf32>) reduce_dims = [0] -> tensor<1x128xf32>
    %threshold_empty = tensor.empty() : tensor<128x128xf32>
    %threshold = hivm.hir.vbrc ins(%reduced : tensor<1x128xf32>) outs(%threshold_empty : tensor<128x128xf32>) broadcast_dims = [0] -> tensor<128x128xf32>
    %empty = tensor.empty() : tensor<128x128xi1>
    %keep = hivm.hir.vcmp ins(%tensor, %threshold : tensor<128x128xf32>, tensor<128x128xf32>)
        outs(%empty : tensor<128x128xi1>) compare_mode = <gt>
        -> tensor<128x128xi1>
    %offset = arith.constant 0 : index
    %storage = memref.alloc() {alignment = 32 : i64, packed_bool_store_id = 0 : i64} : memref<4096xi8, #hivm.address_space<ub>>
    %byte_rows = memref.view %storage[%offset][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x32xi8, #hivm.address_space<ub>>
    %payload = memref.subview %byte_rows[0, 0] [128, 16] [1, 1] : memref<128x32xi8, #hivm.address_space<ub>> to memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    %bits = memref.view %storage[%offset][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x256xi1, #hivm.address_space<ub>>
    %dst = memref.subview %bits[0, 0] [128, 128] [1, 1] : memref<128x256xi1, #hivm.address_space<ub>> to memref<128x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
    hivm.hir.copy ins(%keep : tensor<128x128xi1>)
        outs(%dst : memref<128x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>)
    %payload_tensor = bufferization.to_tensor %payload restrict writable : memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    hivm.hir.store ins(%payload_tensor : tensor<128x16xi8>) outs(%gm : memref<128x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
    return
  }
}

// -----

// The tensor producer writes 128 rows but the GM writer covers only 127.
// The clamped row window tiles alongside the producer instead of reverting.
// CHECK-NOT: hivm.tile_and_bind_subblock_reverted
// CHECK-LABEL: func.func @packed_store_partial_physical_span_mix_aiv
// CHECK: memref.reinterpret_cast {{.*}} sizes: [127, 16]
// CHECK: %[[RAW:.*]] = memref.alloc() {{.*}} : memref<2048xi8
// CHECK: hivm.hir.store
// CHECK: mapping = [#hivm.sub_block<x>]
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950">,
                   hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @packed_store_partial_physical_span_mix_aiv(
      %gm_base: memref<?xi8, #hivm.address_space<gm>>, %base: index)
      attributes {hacc.entry,
                  hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>,
                  hivm.part_of_mix, mix_mode = "mix"} {
    %zero = arith.constant 0.0 : f32
    %gm = memref.reinterpret_cast %gm_base to offset: [%base], sizes: [127, 16], strides: [16, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<127x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
    %score = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>>
    annotation.mark %score {effects = ["write", "read"],
        hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}
        : memref<128x128xf32, #hivm.address_space<ub>>
    %tensor = bufferization.to_tensor %score restrict writable
        : memref<128x128xf32, #hivm.address_space<ub>>
    %empty = tensor.empty() : tensor<128x128xi1>
    %keep = hivm.hir.vcmp ins(%tensor, %zero : tensor<128x128xf32>, f32)
        outs(%empty : tensor<128x128xi1>) compare_mode = <gt>
        -> tensor<128x128xi1>
    %offset = arith.constant 0 : index
    %storage = memref.alloc() {alignment = 32 : i64, packed_bool_store_id = 0 : i64} : memref<4096xi8, #hivm.address_space<ub>>
    %byte_rows = memref.view %storage[%offset][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x32xi8, #hivm.address_space<ub>>
    %payload = memref.subview %byte_rows[0, 0] [127, 16] [1, 1] : memref<128x32xi8, #hivm.address_space<ub>> to memref<127x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    %bits = memref.view %storage[%offset][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x256xi1, #hivm.address_space<ub>>
    %dst = memref.subview %bits[0, 0] [128, 128] [1, 1] : memref<128x256xi1, #hivm.address_space<ub>> to memref<128x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
    hivm.hir.copy ins(%keep : tensor<128x128xi1>)
        outs(%dst : memref<128x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>)
    %payload_tensor = bufferization.to_tensor %payload restrict writable : memref<127x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    hivm.hir.store ins(%payload_tensor : tensor<127x16xi8>) outs(%gm : memref<127x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
    return
  }
}

// -----

// A direct buffer writer has no recognized tensor materialization copy. Do
// not partition its byte DMA independently from the packed predicate view.
// CHECK: hivm.tile_and_bind_subblock_reverted
// CHECK-LABEL: func.func @packed_store_fused_writer_mix_aiv
// CHECK: memref<4096xi8
// CHECK: hivm.hir.vcmp
// CHECK: hivm.hir.store
// CHECK-NOT: mapping = [#hivm.sub_block<x>]
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950">,
                   hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @packed_store_fused_writer_mix_aiv(
      %gm_base: memref<?xi8, #hivm.address_space<gm>>, %base: index)
      attributes {hacc.entry,
                  hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>,
                  hivm.part_of_mix, mix_mode = "mix"} {
    %zero = arith.constant 0.0 : f32
    %gm = memref.reinterpret_cast %gm_base to offset: [%base], sizes: [128, 16], strides: [16, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<128x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
    %score = memref.alloc() : memref<128x128xf32, #hivm.address_space<ub>>
    annotation.mark %score {effects = ["write", "read"],
        hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}
        : memref<128x128xf32, #hivm.address_space<ub>>
    %tensor = bufferization.to_tensor %score restrict writable
        : memref<128x128xf32, #hivm.address_space<ub>>
    %offset = arith.constant 0 : index
    %storage = memref.alloc() {alignment = 32 : i64, packed_bool_store_id = 0 : i64} : memref<4096xi8, #hivm.address_space<ub>>
    %byte_rows = memref.view %storage[%offset][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x32xi8, #hivm.address_space<ub>>
    %payload = memref.subview %byte_rows[0, 0] [128, 16] [1, 1] : memref<128x32xi8, #hivm.address_space<ub>> to memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    %bits = memref.view %storage[%offset][] : memref<4096xi8, #hivm.address_space<ub>> to memref<128x256xi1, #hivm.address_space<ub>>
    %dst = memref.subview %bits[0, 0] [128, 128] [1, 1] : memref<128x256xi1, #hivm.address_space<ub>> to memref<128x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>
    hivm.hir.vcmp ins(%tensor, %zero : tensor<128x128xf32>, f32)
        outs(%dst : memref<128x128xi1, strided<[256, 1]>, #hivm.address_space<ub>>)
        compare_mode = <gt>
    %payload_tensor = bufferization.to_tensor %payload restrict writable : memref<128x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>
    hivm.hir.store ins(%payload_tensor : tensor<128x16xi8>) outs(%gm : memref<128x16xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
    return
  }
}
