// RUN: bishengir-opt -hivm-insert-load-store-for-mix-cv -hivm-insert-load-store-for-scalar %s -split-input-file -verify-diagnostics --canonicalize-ext | FileCheck %s

// -----
// CHECK-LABEL: @convert_batched_vector_operand_to_fractal_before_cube_copy(
// CHECK: %[[TRANSPOSED:.*]] = hivm.hir.vtranspose {{.*}} -> tensor<2x2x32x32xbf16>
// CHECK: %[[COLLAPSED:.*]] = tensor.collapse_shape %[[TRANSPOSED]] {{.*}} into tensor<4x32x32xbf16>
// CHECK: %[[EXPANDED:.*]] = tensor.expand_shape %[[COLLAPSED]] {{.*}} output_shape [4, 32, 2, 16] : tensor<4x32x32xbf16> into tensor<4x32x2x16xbf16>
// CHECK: %[[LAYOUT_TRANSPOSED:.*]] = hivm.hir.vtranspose ins(%[[EXPANDED]] : tensor<4x32x2x16xbf16>) {{.*}} permutation = [0, 2, 1, 3] -> tensor<4x2x32x16xbf16>
// CHECK: %[[FRACTAL:.*]] = tensor.expand_shape %[[LAYOUT_TRANSPOSED]] {{.*}} output_shape [4, 2, 2, 16, 16] : tensor<4x2x32x16xbf16> into tensor<4x2x2x16x16xbf16>
// CHECK: %[[COPY:.*]] = hivm.hir.copy ins(%[[FRACTAL]] : tensor<4x2x2x16x16xbf16>)
// CHECK: hivm.hir.batchMmadL1 ins(%[[COPY]], {{.*}} : tensor<4x2x2x16x16xbf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @convert_batched_vector_operand_to_fractal_before_cube_copy(
    %a: tensor<2x2x32x32xbf16>, %b: tensor<4x32x32xbf16>, %output: memref<4x32x32xf32>)
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %true = arith.constant true
  %c32 = arith.constant 32 : index
  %transpose_init = tensor.empty() : tensor<2x2x32x32xbf16>
  %transposed = hivm.hir.vtranspose
    ins(%a : tensor<2x2x32x32xbf16>)
    outs(%transpose_init : tensor<2x2x32x32xbf16>)
    permutation = [0, 1, 3, 2] -> tensor<2x2x32x32xbf16>
  %collapsed = tensor.collapse_shape %transposed [[0, 1], [2], [3]]
    : tensor<2x2x32x32xbf16> into tensor<4x32x32xbf16>
  %out = tensor.empty() : tensor<4x32x32xf32>
  %result = hivm.hir.batchMmadL1
    ins(%collapsed, %b, %true, %c32, %c32, %c32
        : tensor<4x32x32xbf16>, tensor<4x32x32xbf16>, i1, index, index, index)
    outs(%out : tensor<4x32x32xf32>) -> tensor<4x32x32xf32>
  hivm.hir.store ins(%result : tensor<4x32x32xf32>) outs(%output : memref<4x32x32xf32>)
  return
}
}

// -----
// CHECK-LABEL: @no_insert_store_between_extract_and_non_vector_non_cube_user(
// CHECK: %[[EXTRACTED_INDEX:.*]] = tensor.extract %{{.*}}[%{{.*}}] : tensor<52xi64>
// CHECK: %{{[A-Za-z0-9_]+}} = arith.index_cast %[[EXTRACTED_INDEX:.*]] : i64 to index
// CHECK-NOT: %{{[A-Za-z0-9_]+}} = hivm.hir.store ins(%input_indices : tensor<52xi64>) outs(%{{[A-Za-z0-9_]+}} : tensor<52xi64>) -> tensor<52xi64>
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @no_insert_store_between_extract_and_non_vector_non_cube_user(%input_indices: tensor<52xi64>, %reinterpret_cast_1: memref<16384x768xf16, strided<[768, 1]>>, %alloc_2: memref<52x768xf16>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c52 = arith.constant 52 : index
  %empty = tensor.empty() : tensor<52xi64>
  %loaded = hivm.hir.load ins(%input_indices : tensor<52xi64>) outs(%empty : tensor<52xi64>) -> tensor<52xi64>
  scf.for %arg10 = %c0 to %c52 step %c1 {
    %extracted = tensor.extract %loaded[%arg10] : tensor<52xi64>
    %26 = arith.index_cast %extracted : i64 to index
    %subview_5 = memref.subview %reinterpret_cast_1[%26, 0] [1, 768] [1, 1] : memref<16384x768xf16, strided<[768, 1]>> to memref<1x768xf16, strided<[768, 1], offset: ?>>
    %subview_6 = memref.subview %alloc_2[%arg10, 0] [1, 768] [1, 1] : memref<52x768xf16> to memref<1x768xf16, strided<[768, 1], offset: ?>>
    annotation.mark %subview_6 {hivm.stride_align_dims = array<i32: 0>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<1x768xf16, strided<[768, 1], offset: ?>>
    hivm.hir.load ins(%subview_5 : memref<1x768xf16, strided<[768, 1], offset: ?>>) outs(%subview_6 : memref<1x768xf16, strided<[768, 1], offset: ?>>) left_padding_num = %c0 : index may_implicit_transpose_with_last_axis = false
  }
  return
}

}
// -----
// CHECK-LABEL: @insert_store_between_vector_and_cube_grandchild(
// CHECK: %[[LOADED_ARG1:.*]] = hivm.hir.load ins(%arg1 : tensor<1x16xf32>) outs(%{{.*}} : tensor<1x16xf32>)
// CHECK: %[[VEC_RESULT:.*]] = hivm.hir.vmul ins(%{{.*}}, %{{.*}} : tensor<16x16xf32>, tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf32>) -> tensor<16x16xf32>
// CHECK: %[[EXTRACTED:.*]] = tensor.extract %{{.*}}{{\[}}%{{.*}}] {{.*}} : tensor<256xf32>
// CHECK: %[[VEC:.*]] = tensor.splat %{{.*}} : tensor<1x16xf32>
// CHECK: %[[SUM:.*]] = hivm.hir.vadd ins(%[[VEC:.*]], %[[LOADED_ARG1]] : tensor<1x16xf32>, tensor<1x16xf32>) outs(%{{.*}} : tensor<1x16xf32>) -> tensor<1x16xf32>
// CHECK: %{{[A-Za-z0-9_]+}} = hivm.hir.store ins(%[[SUM:.*]] : tensor<1x16xf32>) outs(%{{.*}} : tensor<1x16xf32>) {"hivm.inserted-store"} -> tensor<1x16xf32>
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_store_between_vector_and_cube_grandchild(%2 : tensor<16x16xf32>, %arg0 : tensor<1x16xf32>, %other_matrix : tensor<16x1xf32>, %out_buf : memref<16x16x16xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c0 = arith.constant 0 : index
	%c1 = arith.constant 1 : index
	%c16 = arith.constant 16 : index
  %init = arith.constant 1 : i1
  %0 = tensor.empty() : tensor<16x16xf32>
	%tensor_result = hivm.hir.vmul ins(%2, %2 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %vec_result = tensor.collapse_shape %tensor_result [ [0, 1] ] : tensor<16x16xf32> into tensor<256xf32>
  scf.for %arg10 = %c0 to %c16 step %c1 {
    %extracted_val = tensor.extract %vec_result[%arg10] : tensor<256xf32>
    %extracted = tensor.splat %extracted_val : tensor<1x16xf32>
    %vec_sum_out = tensor.empty() : tensor<1x16xf32>
    %vec_sum = hivm.hir.vadd ins(%extracted, %arg0 : tensor<1x16xf32>, tensor<1x16xf32>) outs(%vec_sum_out : tensor<1x16xf32>) -> tensor<1x16xf32>
    %out_for_result = tensor.empty() : tensor<16x16xf32>
    %result = hivm.hir.mmadL1 ins(%other_matrix, %vec_sum, %init, %c16, %c16, %c16 : tensor<16x1xf32>, tensor<1x16xf32>, i1, index, index, index) outs(%out_for_result : tensor<16x16xf32>) -> tensor<16x16xf32>
    %reinterpret_cast_0 = memref.reinterpret_cast %out_buf to offset: [%arg10], sizes: [16, 16], strides: [16, 1] : memref<16x16x16xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
    hivm.hir.store ins(%result : tensor<16x16xf32>) outs(%reinterpret_cast_0 : memref<16x16xf32, strided<[16, 1], offset: ?>>)
	}
	return
}
}


// -----
// CHECK-LABEL: @insert_load_between_fixpipe_and_vector(
// CHECK-SAME: %[[ARG0:.*]]: memref<?xf16>, %[[ARG1:.*]]: memref<?xi8>, %{{.*}}: tensor<16x16xf32>)
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_load_between_fixpipe_and_vector(%arg0 : memref<?xf16>, %arg1 : memref<?xi8>, %matrix: tensor<16x16xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %cst_1 = arith.constant 2.000000e+00 : f16
  %reinterpret_cast_fixpipe_0 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1], offset: 0>>
  %fixpipe_tmp0_tensor = bufferization.to_tensor %reinterpret_cast_fixpipe_0 restrict writable : memref<16x16xf16, strided<[16, 1], offset: 0>>
  %1 = tensor.empty() : tensor<16x16xf32>
  %2 = tensor.empty() : tensor<16x16xf16>
  // CHECK: %[[VAL2:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%{{.*}} : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf16>) -> tensor<16x16xf16>
  // CHECK: %[[VAL3:.*]] = tensor.empty() : tensor<16x16xf16>
  // CHECK: %[[VAL4:.*]] = hivm.hir.load ins(%{{.*}} : tensor<16x16xf16>) outs(%[[VAL3]] : tensor<16x16xf16>) {"hivm.inserted-load"} core_type = <VECTOR> -> tensor<16x16xf16>
  // CHECK: %[[VAL5:.*]] = hivm.hir.vmul ins(%[[VAL4]], %{{.*}} : tensor<16x16xf16>, f16) outs(%{{.*}} : tensor<16x16xf16>) -> tensor<16x16xf16>
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %product = hivm.hir.mmadL1
      ins(%matrix, %matrix, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
      outs(%1 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %3 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%product : tensor<16x16xf32>)
                               outs(%fixpipe_tmp0_tensor : tensor<16x16xf16>) -> tensor<16x16xf16>
  %4 = hivm.hir.vmul ins(%3, %cst_1 : tensor<16x16xf16>, f16) outs(%2 : tensor<16x16xf16>) -> tensor<16x16xf16>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [512], strides: [ 1] : memref<?xi8> to memref<512xi8, strided<[1], offset: 0>>
  %cst0 = arith.constant 0 : index
  %view = memref.view %reinterpret_cast_0[%cst0][] : memref<512xi8, strided<[1], offset: 0>> to memref<16x16xf16>
  hivm.hir.store ins(%4 : tensor<16x16xf16>) outs(%view : memref<16x16xf16>)
  return
}

}
// -----
// The load dst mirrors the dynamic shape of the fixpipe result. Its static
// upper bound (derived from the fixpipe ins chain, extract_slice source
// tensor<2x128xf32>, i.e. 2 * 128 * 4 = 1024 bytes) is no longer marked
// here: the marking lives in hivm-infer-buffer-size (LoadOp pattern),
// which must run after this pass.
// CHECK-LABEL: @insert_load_between_dynamic_fixpipe_and_vector(
// CHECK-SAME: %[[ARG0:.*]]: memref<?xf32>, %[[ARG1:.*]]: memref<?xi8>, %[[N:.*]]: index, %{{.*}}: tensor<2x128xf32>, %{{.*}}: tensor<128x128xf32>)
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_load_between_dynamic_fixpipe_and_vector(%arg0 : memref<?xf32>, %arg1 : memref<?xi8>, %n : index, %matrix: tensor<2x128xf32>, %weights: tensor<128x128xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %cst_1 = arith.constant 2.000000e+00 : f32
  %reinterpret_cast_fixpipe_0 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [2, %n], strides: [%n, 1] : memref<?xf32> to memref<2x?xf32, strided<[?, 1], offset: 0>>
  %fixpipe_tmp0_tensor = bufferization.to_tensor %reinterpret_cast_fixpipe_0 restrict writable : memref<2x?xf32, strided<[?, 1], offset: 0>>
  %1 = tensor.empty() : tensor<2x128xf32>
  %c2 = arith.constant 2 : index
  %c128 = arith.constant 128 : index
  %true = arith.constant true
  %product = hivm.hir.mmadL1
      ins(%matrix, %weights, %true, %c2, %c128, %c128 : tensor<2x128xf32>, tensor<128x128xf32>, i1, index, index, index)
      outs(%1 : tensor<2x128xf32>) -> tensor<2x128xf32>
  %extracted_slice = tensor.extract_slice %product[0, 0] [2, %n] [1, 1] : tensor<2x128xf32> to tensor<2x?xf32>
  // CHECK: %[[VAL2:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%{{.*}} : tensor<2x?xf32>) outs(%{{.*}} : tensor<2x?xf32>) -> tensor<2x?xf32>
  // CHECK: %[[VAL3:.*]] = tensor.empty(%{{.*}}) : tensor<2x?xf32>
  // CHECK: %[[VAL4:.*]] = hivm.hir.load ins(%[[VAL2]] : tensor<2x?xf32>) outs(%[[VAL3]] : tensor<2x?xf32>) {"hivm.inserted-load"} core_type = <VECTOR> -> tensor<2x?xf32>
  %3 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%extracted_slice : tensor<2x?xf32>)
                               outs(%fixpipe_tmp0_tensor : tensor<2x?xf32>) -> tensor<2x?xf32>
  %4 = tensor.empty(%n) : tensor<2x?xf32>
  %5 = hivm.hir.vmul ins(%3, %cst_1 : tensor<2x?xf32>, f32) outs(%4 : tensor<2x?xf32>) -> tensor<2x?xf32>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [512], strides: [ 1] : memref<?xi8> to memref<512xi8, strided<[1], offset: 0>>
  %cst0 = arith.constant 0 : index
  %view = memref.view %reinterpret_cast_0[%cst0][%n] : memref<512xi8, strided<[1], offset: 0>> to memref<2x?xf32>
  hivm.hir.store ins(%5 : tensor<2x?xf32>) outs(%view : memref<2x?xf32>)
  return
}

}
// -----
// CHECK-LABEL: @insert_store_between_vector_and_load(
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_store_between_vector_and_load(%arg0 : memref<?xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %1 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: 0>>
  %2 = bufferization.to_tensor %1  restrict writable : memref<16x16xf32, strided<[16, 1], offset: 0>>
  %0 = tensor.empty() : tensor<16x16xf32>
  // CHECK: %[[VAL1:.*]] = hivm.hir.vmul ins(%{{.*}}, %{{.*}} : tensor<16x16xf32>, tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf32>) -> tensor<16x16xf32>
  // CHECK: %[[VAL2:.*]] = hivm.hir.store ins(%[[VAL1]] : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf32>) {"hivm.inserted-store"} -> tensor<16x16xf32>
  // CHECK: %[[VAL3:.*]] = tensor.empty() : tensor<16x16xf32>
  // CHECK: %[[VAL4:.*]] = hivm.hir.load ins(%[[VAL2]] : tensor<16x16xf32>) outs(%[[VAL3]] : tensor<16x16xf32>) core_type = <VECTOR> -> tensor<16x16xf32>
  %3 = hivm.hir.vmul ins(%2, %2 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %4 = tensor.empty() : tensor<16x16xf32>
  %5 = hivm.hir.load ins(%3 : tensor<16x16xf32>) outs(%4 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: 0>>
  hivm.hir.store ins(%5 : tensor<16x16xf32>) outs(%reinterpret_cast_0 : memref<16x16xf32, strided<[16, 1], offset: 0>>)
  return
}


}
// -----
// CHECK-LABEL: @insert_load_store_between_vector_and_cube
// CHECK: %[[VAL1:.*]] = hivm.hir.vmul ins(%{{.*}}, %{{.*}} : tensor<16x16xf32>, f32) outs(%{{.*}} : tensor<16x16xf32>) -> tensor<16x16xf32>
// CHECK: %[[VAL2:.*]] = hivm.hir.store ins(%[[VAL1]] : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf32>) {"hivm.inserted-store"} -> tensor<16x16xf32>
// CHECK: %[[VAL3:.*]] = hivm.hir.load ins(%[[VAL2]] : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf32>) {"hivm.inserted-load"} core_type = <CUBE> -> tensor<16x16xf32>
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_load_store_between_vector_and_cube(%arg0 : memref<?xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %cst_1 = arith.constant 2.000000e+00 : f32
  %c16 = arith.constant 16 : index
  %init_condition = arith.constant 0 : i1
  %0 = tensor.empty() : tensor<16x16xf32>
  %1 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: 0>>
  %2 = bufferization.to_tensor %1  restrict writable : memref<16x16xf32, strided<[16, 1], offset: 0>>
  %3 = hivm.hir.vmul ins(%2, %cst_1 : tensor<16x16xf32>, f32) outs(%0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %4 = tensor.empty() : tensor<16x16xf32>
  %5 = hivm.hir.mmadL1 ins(%3, %3, %init_condition, %c16, %c16, %c16 :
                                tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
                          outs(%4 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: 0>>
  hivm.hir.store ins(%5 : tensor<16x16xf32>) outs(%reinterpret_cast_0 : memref<16x16xf32, strided<[16, 1], offset: 0>>)
  %6 = tensor.empty() : tensor<16x16xf32>
  %7 = hivm.hir.vmul ins(%3, %cst_1 : tensor<16x16xf32>, f32) outs(%6 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %reinterpret_cast_1 = memref.reinterpret_cast %arg0 to offset: [1024], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: 1024>>
  hivm.hir.store ins(%7 : tensor<16x16xf32>) outs(%reinterpret_cast_1 : memref<16x16xf32, strided<[16, 1], offset: 1024>>)
  return
}
}


// -----
// CHECK-LABEL: @insert_load_between_fixpipe_and_madl1
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_load_between_fixpipe_and_madl1(%arg0 : memref<?xf32>, %arg1 : memref<?xf16>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %cst_1 = arith.constant 2.000000e+00 : f32
  %c16 = arith.constant 16 : index
  %init_condition = arith.constant 0 : i1
  %0 = tensor.empty() : tensor<16x16xf32>
  %1 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: 0>>
  %2 = bufferization.to_tensor %1  restrict writable : memref<16x16xf32, strided<[16, 1], offset: 0>>
  %3 = tensor.empty() : tensor<16x16xf32>
  %4 = hivm.hir.load ins(%2 : tensor<16x16xf32>) outs(%3 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %5 = hivm.hir.mmadL1 ins(%4, %4, %init_condition, %c16, %c16, %c16 :
                                tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
                          outs(%0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %6 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1], offset: 0>>
  %7 = bufferization.to_tensor %6 restrict writable :memref<16x16xf16, strided<[16, 1], offset: 0>>
  %8 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>, pre_relu = #hivm.fixpipe_pre_relu_mode<NO_RELU>}
        ins(%5 : tensor<16x16xf32>) outs(%7 : tensor<16x16xf16>) -> tensor<16x16xf16>
  // CHECK: %[[F_VAL:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
  // CHECK: %[[VAL1:.*]] = tensor.empty() : tensor<16x16xf16>
  // CHECK: %[[VAL2:.*]] = hivm.hir.load ins(%[[F_VAL]] : tensor<16x16xf16>) outs(%[[VAL1]] : tensor<16x16xf16>) {"hivm.inserted-load"} core_type = <CUBE> -> tensor<16x16xf16>
  %9 = hivm.hir.mmadL1 ins(%8, %8, %init_condition, %c16, %c16, %c16 :
                                 tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
                           outs(%0 : tensor<16x16xf32>) -> tensor<16x16xf32>

  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>, pre_relu = #hivm.fixpipe_pre_relu_mode<NO_RELU>}
       ins(%9 : tensor<16x16xf32>) outs(%6 : memref<16x16xf16, strided<[16, 1], offset: 0>>)
  return
}


}
// -----
// CHECK-LABEL: @fixpipe_with_loop
// CHECK-SAME: %[[ARG0:.*]]: tensor<128x64xf32>, %[[ARG1:.*]]: tensor<128x64xf32>, %{{.*}}: memref<128x64xf32>, %{{.*}}: tensor<64x64xf32>)
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @fixpipe_with_loop(%arg0: tensor<128x64xf32>, %arg1: tensor<128x64xf32>, %output: memref<128x64xf32>, %weights: tensor<64x64xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
    %cst = arith.constant 3.200000e+01 : f32
    %c8_i32 = arith.constant 8 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    %c64 = arith.constant 64 : index
    %c128 = arith.constant 128 : index
    %true = arith.constant true
    %accInit = tensor.empty() : tensor<128x64xf32>
    %product = hivm.hir.mmadL1
        ins(%arg0, %weights, %true, %c128, %c64, %c64 : tensor<128x64xf32>, tensor<64x64xf32>, i1, index, index, index)
        outs(%accInit : tensor<128x64xf32>) -> tensor<128x64xf32>
    %0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%product : tensor<128x64xf32>) outs(%arg1 : tensor<128x64xf32>) -> tensor<128x64xf32>
    // CHECK: hivm.hir.load ins(%{{.*}} : tensor<128x64xf32>) outs(%{{.*}} : tensor<128x64xf32>)
    %1 = scf.for %arg2 = %c0_i32 to %c32_i32 step %c8_i32 iter_args(%arg3 = %0) -> (tensor<128x64xf32>)  : i32 {
      // CHECK: hivm.hir.store ins(%{{.*}} : tensor<128x64xf32>) outs(%{{.*}} : tensor<128x64xf32>) {"hivm.inserted-store"} -> tensor<128x64xf32>
      %2 = tensor.empty() : tensor<128x64xf32>
      %3 = hivm.hir.load ins(%arg3 : tensor<128x64xf32>) outs(%2 : tensor<128x64xf32>) -> tensor<128x64xf32>
      %4 = tensor.empty() : tensor<128x64xf32>
      %5 = hivm.hir.vadd ins(%3, %cst : tensor<128x64xf32>, f32) outs(%4 : tensor<128x64xf32>) -> tensor<128x64xf32>
      scf.yield %5 : tensor<128x64xf32>
    }
    hivm.hir.store ins(%1 : tensor<128x64xf32>) outs(%output : memref<128x64xf32>)
    return
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @fixpipe_with_multiple_user(%arg0 : memref<?xf32>, %arg1 : memref<?xf16>, %arg2 : memref<?xf16>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %cst_1 = arith.constant 2.000000e+00 : f32
  %c16 = arith.constant 16 : index
  %init_condition = arith.constant 0 : i1
  %0 = tensor.empty() : tensor<16x16xf32>
  %1 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: 0>>
  %2 = bufferization.to_tensor %1  restrict writable : memref<16x16xf32, strided<[16, 1], offset: 0>>
  %3 = tensor.empty() : tensor<16x16xf32>
  %4 = hivm.hir.load ins(%2 : tensor<16x16xf32>) outs(%3 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %5 = hivm.hir.mmadL1 ins(%4, %4, %init_condition, %c16, %c16, %c16 :
                                tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
                          outs(%0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %6 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1], offset: 0>>
  %7 = bufferization.to_tensor %6 restrict writable :memref<16x16xf16, strided<[16, 1], offset: 0>>
  %8 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>, pre_relu = #hivm.fixpipe_pre_relu_mode<NO_RELU>}
        ins(%5 : tensor<16x16xf32>) outs(%7 : tensor<16x16xf16>) -> tensor<16x16xf16>
  // CHECK: %[[F_VAL:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
  // CHECK: %[[USE1:.*]] = hivm.hir.load ins(%[[F_VAL]] : tensor<16x16xf16>)
  // CHECK: %[[USE2:.*]] = hivm.hir.load ins(%[[F_VAL]] : tensor<16x16xf16>)
  // CHECK: hivm.hir.store ins(%[[USE1]] : tensor<16x16xf16>)
  // CHECK: hivm.hir.mmadL1 ins(%[[USE2]]
  %9 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1], offset: 0>>
  hivm.hir.store ins(%8 : tensor<16x16xf16>) outs(%9 : memref<16x16xf16, strided<[16, 1], offset: 0>>)
  %10 = tensor.empty() : tensor<16x16xf16>
  %11 = hivm.hir.mmadL1 ins(%8, %10, %init_condition, %c16, %c16, %c16 :
                                 tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
                           outs(%0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>, pre_relu = #hivm.fixpipe_pre_relu_mode<NO_RELU>}
       ins(%11 : tensor<16x16xf32>) outs(%6 : memref<16x16xf16, strided<[16, 1], offset: 0>>)
  return
}

}
// -----
// CHECK-LABEL: @insert_load_between_discrete_load_and_madl1
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_load_between_discrete_load_and_madl1(%arg0 : memref<?xf32>, %arg1 : memref<?xf16>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %cst_1 = arith.constant 2.000000e+00 : f32
  %c16 = arith.constant 16 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %init_condition = arith.constant 0 : i1
  %0 = tensor.empty() : tensor<16x16xf32>
  %1 = tensor.empty() : tensor<16x16xf32>
  %idx = tensor.empty() : tensor<16x16xi64>
  %2 = scf.for %arg25 = %c0 to %c16 step %c1 iter_args(%arg26 = %1) -> (tensor<16x16xf32>) {
    %3 = scf.for %arg27 = %c0 to %c16 step %c1 iter_args(%arg28 = %arg26) -> (tensor<16x16xf32>) {
      %extracted = tensor.extract %idx[%arg25, %arg27] : tensor<16x16xi64>
      %129 = arith.index_cast %extracted : i64 to index
      %reinterpret_cast_5 = memref.reinterpret_cast %arg0 to offset: [%129], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
      %130 = memref.load %reinterpret_cast_5[%c0] : memref<1xf32, strided<[1], offset: ?>>
      %131 = tensor.empty() : tensor<1x1xf32>
      %132 = hivm.hir.vbrc ins(%130 : f32) outs(%131 : tensor<1x1xf32>) -> tensor<1x1xf32>
      %inserted_slice = tensor.insert_slice %132 into %arg28[%arg25, %arg27] [1, 1] [16, 1] : tensor<1x1xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    scf.yield %3 : tensor<16x16xf32>
  } {ExtractedLoadOrStore}
  // CHECK: %[[VAL1:.*]] = hivm.hir.store ins(%{{.*}} : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf32>) {"hivm.inserted-store"} -> tensor<16x16xf32>
  // CHECK: %[[VAL2:.*]] = hivm.hir.load ins(%[[VAL1]] : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf32>) {"hivm.inserted-load"} core_type = <CUBE> -> tensor<16x16xf32>
  // CHECK: hivm.hir.mmadL1 ins(%[[VAL2]]
  %4 = tensor.empty() : tensor<16x16xf32>
  %5 = hivm.hir.mmadL1 ins(%2, %4, %init_condition, %c16, %c16, %c16 :
                                tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
                          outs(%0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %6 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1], offset: 0>>
  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>, pre_relu = #hivm.fixpipe_pre_relu_mode<NO_RELU>}
       ins(%5 : tensor<16x16xf32>) outs(%6 : memref<16x16xf16, strided<[16, 1], offset: 0>>)
  return
}

}
// -----
// CHECK-LABEL: @insert_store_load_between_implicit_transposeb_and_mmad
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_store_load_between_implicit_transposeb_and_mmad(%arg0: memref<16x16xf16>, %arg1: memref<16x16xf16>, %output: memref<16x16xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %0 = bufferization.to_tensor %arg0 restrict writable : memref<16x16xf16>
  %1 = bufferization.to_tensor %arg1 restrict writable : memref<16x16xf16>
  // CHECK: %[[TENSORB:.*]] = bufferization.to_tensor %{{.*}} restrict writable : memref<16x16xf16>
  // CHECK: %[[STORE:.*]] = hivm.hir.store ins(%[[TENSORB:.*]] : tensor<16x16xf16>) outs(%{{.*}} : tensor<16x16xf16>) {"hivm.inserted-store"} -> tensor<16x16xf16>
  // CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<16x16xf16>
  // CHECK: %[[LOAD:.*]] = hivm.hir.load ins(%[[STORE:.*]] : tensor<16x16xf16>) outs(%[[EMPTY]] : tensor<16x16xf16>) {"hivm.inserted-load"} core_type = <CUBE> -> tensor<16x16xf16>
  annotation.mark %1 {MayImplicitTransposeWithLastAxis} : tensor<16x16xf16>
  %2 = tensor.empty() : tensor<16x16xf32>
  %3 = hivm.hir.mmadL1 ins(%0, %1, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%2 : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%3 : tensor<16x16xf32>) outs(%output : memref<16x16xf32>)
  return
}

}
// -----
// CHECK-LABEL: @insert_load_between_fixpipe_and_mmad
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_load_between_fixpipe_and_mmad(%arg0: memref<16x16xf32>, %arg1: memref<16x16xf32>, %output: memref<16x16xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %0 = bufferization.to_tensor %arg0 restrict writable : memref<16x16xf32>
  %1 = bufferization.to_tensor %arg1 restrict writable : memref<16x16xf32>
  %accInit = tensor.empty() : tensor<16x16xf32>
  %product = hivm.hir.mmadL1
      ins(%0, %0, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
      outs(%accInit : tensor<16x16xf32>) -> tensor<16x16xf32>
  %2 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%product : tensor<16x16xf32>) outs(%1 : tensor<16x16xf32>) -> tensor<16x16xf32>
  // CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<16x16xf32>
  // CHECK: %[[LOAD:.*]] = hivm.hir.load ins(%{{.*}} : tensor<16x16xf32>) outs(%[[EMPTY1:.*]] : tensor<16x16xf32>) {"hivm.inserted-load"} core_type = <CUBE> -> tensor<16x16xf32>
  %3 = tensor.empty() : tensor<16x16xf32>
  %4 = hivm.hir.mmadL1 ins(%0, %2, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%3 : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%4 : tensor<16x16xf32>) outs(%output : memref<16x16xf32>)
  return
}


}
// -----
// CHECK-LABEL: @insert_load_between_fixpipe_and_vector
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_load_between_fixpipe_and_vector(%arg0: memref<16x16xf32>, %arg1: memref<16x16xf16>, %output: memref<16x16xf16>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = bufferization.to_tensor %arg0 restrict writable : memref<16x16xf32>
  %1 = bufferization.to_tensor %arg1 restrict writable : memref<16x16xf16>
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %accInit = tensor.empty() : tensor<16x16xf32>
  %product = hivm.hir.mmadL1
      ins(%0, %0, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
      outs(%accInit : tensor<16x16xf32>) -> tensor<16x16xf32>
  %2 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%product : tensor<16x16xf32>) outs(%1 : tensor<16x16xf16>) -> tensor<16x16xf16>
  // CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<16x16xf16>
  // CHECK: %[[LOAD:.*]] = hivm.hir.load ins(%{{.*}} : tensor<16x16xf16>) outs(%[[EMPTY1:.*]] : tensor<16x16xf16>) {"hivm.inserted-load"} core_type = <VECTOR> -> tensor<16x16xf16>
  %3 = tensor.empty() : tensor<16x16xf16>
  %4 = hivm.hir.vexp ins(%2 : tensor<16x16xf16>) outs(%3 : tensor<16x16xf16>) -> tensor<16x16xf16>
  hivm.hir.store ins(%4 : tensor<16x16xf16>) outs(%output : memref<16x16xf16>)
  return
}

}
// -----
// CHECK-LABEL: @insert_load_between_fixpipe_and_tensor_extract
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_load_between_fixpipe_and_tensor_extract(%arg0: memref<16x16xf32>, %arg1: memref<16x16xf16>) -> f16 attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c0 = arith.constant 0 : index
  %0 = bufferization.to_tensor %arg0 restrict writable : memref<16x16xf32>
  %1 = bufferization.to_tensor %arg1 restrict writable : memref<16x16xf16>
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %accInit = tensor.empty() : tensor<16x16xf32>
  %product = hivm.hir.mmadL1
      ins(%0, %0, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
      outs(%accInit : tensor<16x16xf32>) -> tensor<16x16xf32>
  %2 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%product : tensor<16x16xf32>) outs(%1 : tensor<16x16xf16>) -> tensor<16x16xf16>
  // CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<16x16xf16>
  // CHECK: %[[LOAD:.*]] = hivm.hir.load ins(%{{.*}} : tensor<16x16xf16>) outs(%[[EMPTY1:.*]] : tensor<16x16xf16>)
  %3 = tensor.extract %2[%c0, %c0] : tensor<16x16xf16>
  return %3 : f16
}

}
// -----
// CHECK-LABEL: @insert_load_between_store_and_vector
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_load_between_store_and_vector(%arg0: memref<16x16xf16>, %arg1: memref<16x16xf16>, %output: memref<16x16xf16>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = bufferization.to_tensor %arg0 restrict writable : memref<16x16xf16>
  %1 = bufferization.to_tensor %arg1 restrict writable : memref<16x16xf16>
  %2 = hivm.hir.store ins(%0 : tensor<16x16xf16>) outs(%1 : tensor<16x16xf16>) -> tensor<16x16xf16>
  // CHECK: %[[STORED:.*]] = hivm.hir.store
  // CHECK: %[[EMPTY1:.*]] = tensor.empty() : tensor<16x16xf16>
  // CHECK: %[[LOAD:.*]] = hivm.hir.load ins(%[[STORED]] : tensor<16x16xf16>) outs(%[[EMPTY1]] : tensor<16x16xf16>) {"hivm.inserted-load"} core_type = <VECTOR> -> tensor<16x16xf16>
  // CHECK: hivm.hir.vexp ins(%[[LOAD]] :
  %3 = tensor.empty() : tensor<16x16xf16>
  %4 = hivm.hir.vexp ins(%2 : tensor<16x16xf16>) outs(%3 : tensor<16x16xf16>) -> tensor<16x16xf16>
  hivm.hir.store ins(%4 : tensor<16x16xf16>) outs(%output : memref<16x16xf16>)
  return
}

}
// -----
// CHECK-LABEL: @no_store_on_tensor_load_outs
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @no_store_on_tensor_load_outs(%arg0: memref<16x16xf16>, %arg1: memref<16x16xf16>, %output: memref<16x16xf16>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %0 = bufferization.to_tensor %arg0 restrict writable : memref<16x16xf16>
  %1 = tensor.empty() : tensor<16x16xf16>
  %2 = hivm.hir.vexp ins(%0 : tensor<16x16xf16>) outs(%1 : tensor<16x16xf16>) -> tensor<16x16xf16>
  // CHECK: %[[VEC:.*]] = hivm.hir.vexp
  // CHECK-NOT: hivm.hir.store
  // CHECK: %[[RESULT:.*]] = hivm.hir.load {{.*}}outs(%[[VEC]] : tensor<16x16xf16>)
  // CHECK: hivm.hir.store ins(%[[RESULT]] :
  %3 = bufferization.to_tensor %arg1 restrict writable : memref<16x16xf16>
  %4 = hivm.hir.load ins(%3 : tensor<16x16xf16>) outs(%2 : tensor<16x16xf16>) -> tensor<16x16xf16>
  hivm.hir.store ins(%4 : tensor<16x16xf16>) outs(%output : memref<16x16xf16>)
  return
}

}
// -----
// CHECK-LABEL: func.func @test_no_store_on_load_outs
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @test_no_store_on_load_outs(%src_memref: memref<64x8xf32, strided<[8, 1]>>, %dst_alloc: memref<64x32xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %cst = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %dst_tensor = bufferization.to_tensor %dst_alloc restrict writable : memref<64x32xf32>
  %vec_res = hivm.hir.vbrc ins(%cst : f32) outs(%dst_tensor : tensor<64x32xf32>) -> tensor<64x32xf32>
  %vec_memref = bufferization.to_memref %vec_res : memref<64x32xf32>
  %dst_subview = memref.subview %vec_memref[0, 0] [64, 8] [1, 1] : memref<64x32xf32> to memref<64x8xf32, strided<[32, 1]>>
  // CHECK-NOT: hivm.hir.store
  // CHECK: hivm.hir.load ins(%arg0 : memref<64x8xf32, strided<[8, 1]>>) outs(%[[DST_SUBVIEW:.*]] : memref<64x8xf32, strided<[32, 1]>>)
  hivm.hir.load ins(%src_memref : memref<64x8xf32, strided<[8, 1]>>) outs(%dst_subview : memref<64x8xf32, strided<[32, 1]>>) left_padding_num = %c0 : index may_implicit_transpose_with_last_axis = false
  return
}

}
// -----
// CHECK-LABEL: @collapse
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @collapse(%arg0: memref<2x8x16xf16>, %arg1: memref<16x16xf16>, %output: memref<16x16xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %0 = bufferization.to_tensor %arg0 restrict writable : memref<2x8x16xf16>
  %1 = bufferization.to_tensor %arg1 restrict writable : memref<16x16xf16>
  %2 = tensor.empty() : tensor<16x16xf32>
  // CHECK: %[[COLLAPSE:.*]] = tensor.collapse_shape
  %collapsed = tensor.collapse_shape %0 [[0, 1], [2]] : tensor<2x8x16xf16> into tensor<16x16xf16>
  // CHECK: %[[STORE:.*]] = hivm.hir.store ins(%[[COLLAPSE]] : tensor<16x16xf16>)
  // CHECK: %[[LOAD:.*]] =  hivm.hir.load ins(%[[STORE]] : tensor<16x16xf16>)
  annotation.mark %collapsed {maybeUnCollapsibleReshape} : tensor<16x16xf16>
  %3 = hivm.hir.mmadL1 ins(%collapsed, %1, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%2 : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%3 : tensor<16x16xf32>) outs(%output : memref<16x16xf32>)
  return
}

}
// -----
// CHECK-LABEL: @insert_store_load_for_attr_parallel_loop
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_store_load_for_attr_parallel_loop(%arg0: memref<16x16xf16>, %arg1: memref<16x16xf16>, %output: memref<16x16xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %0 = bufferization.to_tensor %arg0 restrict writable : memref<16x16xf16>
  %1 = bufferization.to_tensor %arg1 restrict writable {gather_load} : memref<16x16xf16>
  // CHECK: %[[TENSORB:.*]] = bufferization.to_tensor %{{.*}} restrict writable {gather_load} : memref<16x16xf16>
  // CHECK: %[[STORE:.*]] = hivm.hir.store ins(%[[TENSORB:.*]] : tensor<16x16xf16>) outs(%{{.*}} : tensor<16x16xf16>) {"hivm.inserted-store"} -> tensor<16x16xf16>
  // CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<16x16xf16>
  // CHECK: %[[LOAD:.*]] = hivm.hir.load ins(%[[STORE:.*]] : tensor<16x16xf16>) outs(%[[EMPTY]] : tensor<16x16xf16>)
  %2 = tensor.empty() : tensor<16x16xf32>
  %3 = hivm.hir.mmadL1 ins(%0, %1, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%2 : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%3 : tensor<16x16xf32>) outs(%output : memref<16x16xf32>)
  return
}

}
// -----
// CHECK-LABEL: @gather_load_base_should_stay_gm(
// CHECK-SAME: %[[BASE:.*]]: memref<?xf16>, %{{.*}}: tensor<16x16xf16>, %{{.*}}: tensor<16x16xi64>, %{{.*}}: memref<16x16xf32>)
// CHECK-NOT: hivm.hir.load ins(%[[BASE]] : memref<?xf16>)
// CHECK: %[[GATHER:.*]] = hivm.hir.gather_load ins(%[[BASE]] : memref<?xf16>, %{{.*}} : tensor<16x16xi64>, %{{.*}} : i32, %{{.*}} : tensor<16x16xi1>, %{{.*}} : tensor<16x16xf16>) outs(%{{.*}} : tensor<16x16xf16>) -> tensor<16x16xf16>
// CHECK: %[[TENSOR:.*]] = tensor.empty() {hivm.address_space = #hivm.address_space<cbuf>, "hivm.inserted-tensor"} : tensor<1x1x16x16xf16>
// CHECK: %[[COPY:.*]] = hivm.hir.copy ins(%{{.*}} : tensor<1x1x16x16xf16>) outs(%[[TENSOR]] : tensor<1x1x16x16xf16>) {"hivm.inserted-copy"}
// CHECK: hivm.hir.mmadL1 ins(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : tensor<1x1x16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%{{.*}} : tensor<16x16xf32>) -> tensor<16x16xf32>
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func @gather_load_base_should_stay_gm(%base: memref<?xf16>, %rhs: tensor<16x16xf16>, %indices: tensor<16x16xi64>, %output: memref<16x16xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %c1_i32 = arith.constant 1 : i32
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %zero = arith.constant 0.000000e+00 : f16
    %init = tensor.empty() : tensor<16x16xf16>
    %other = hivm.hir.vbrc ins(%zero : f16) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %maskInit = tensor.empty() : tensor<16x16xi1>
    %mask = hivm.hir.vcmp ins(%rhs, %zero : tensor<16x16xf16>, f16) outs(%maskInit : tensor<16x16xi1>) compare_mode = <ne> -> tensor<16x16xi1>
    %g = hivm.hir.gather_load ins(%base : memref<?xf16>, %indices : tensor<16x16xi64>, %c1_i32 : i32, %mask : tensor<16x16xi1>, %other : tensor<16x16xf16>) outs(%init : tensor<16x16xf16>) -> tensor<16x16xf16>
    %out = tensor.empty() : tensor<16x16xf32>
    %res = hivm.hir.mmadL1 ins(%g, %rhs, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%out : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%output : memref<16x16xf32>)
    return
  }
}

// -----
// CHECK-LABEL: @scatter_store_base_should_stay_gm(
// CHECK-SAME: %[[BASE:.*]]: memref<?xf32>, %{{.*}}: tensor<16x16xi64>, %{{.*}}: tensor<16x16xf32>)
// CHECK-NOT: hivm.hir.load ins(%[[BASE]] : memref<?xf32>)
// CHECK: hivm.hir.scatter_store ins(%{{.*}} : tensor<16x16xi64>, %{{.*}} : tensor<16x16xf32>, %{{.*}} : i32) outs(%[[BASE]] : memref<?xf32>)
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func @scatter_store_base_should_stay_gm(%base: memref<?xf32>, %indices: tensor<16x16xi64>, %data: tensor<16x16xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %c1_i32 = arith.constant 1 : i32
    hivm.hir.scatter_store ins(%indices : tensor<16x16xi64>, %data : tensor<16x16xf32>, %c1_i32 : i32) outs(%base : memref<?xf32>) {cache = #hivm.cache_modifier<none>, evict = #hivm.eviction_policy<EvictLast>}
    return
  }
}

// -----
// CHECK-LABEL: @scatterT_dst_should_stay_gm(
// CHECK-SAME: %[[DST:.*]]: memref<?xf32>
// CHECK-NOT: hivm.hir.load ins(%[[DST]] : memref<?xf32>)
// CHECK: hivm.hir.scatterT ins(%[[DST]] : memref<?xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @scatterT_dst_should_stay_gm(%dst: memref<?xf32>, %src: memref<2x2xf32>, %idx: memref<2x2xi64>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv"} {
    %c0_i32 = arith.constant 0 : i32
    %c2_i32 = arith.constant 2 : i32
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c4_i64 = arith.constant 4 : i64
    %alloc = memref.alloc() : memref<2x2xf32>
    hivm.hir.load ins(%src : memref<2x2xf32>) outs(%alloc : memref<2x2xf32>)
    %value = bufferization.to_tensor %alloc restrict writable : memref<2x2xf32>
    %alloc_1 = memref.alloc() : memref<2x2xi64>
    hivm.hir.load ins(%idx : memref<2x2xi64>) outs(%alloc_1 : memref<2x2xi64>)
    %index_tile = bufferization.to_tensor %alloc_1 restrict writable : memref<2x2xi64>
    hivm.hir.scatterT ins(%dst : memref<?xf32>, %value : tensor<2x2xf32>, %index_tile : tensor<2x2xi64>, %c4_i64 : i64, %c0_i32 : i32, [%c2_i64, %c1_i64 : i64, i64], [%c2_i32, %c2_i32 : i32, i32], [%c0_i32, %c0_i32 : i32, i32]) {hivm.vf_mode = #hivm.vf_mode<SIMT>}
    return
  }
}

// -----
// CHECK-LABEL: @insert_load_store_between_cross_loop_vector_and_cube(
// CHECK-SAME: %[[ARG0:.*]]: tensor<128x64xf32>, %[[ARG1:.*]]: tensor<64x64xf32>, %{{.*}}: memref<128x64xf32>)
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @insert_load_store_between_cross_loop_vector_and_cube(%arg0: tensor<128x64xf32>, %arg1: tensor<64x64xf32>, %output: memref<128x64xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
    %c0 = arith.constant 0 : index
    %true = arith.constant true
    %cst = arith.constant 3.200000e+01 : f32
    %c8_i32 = arith.constant 8 : i32
    %c32_i32 = arith.constant 32 : i32
    %c0_i32 = arith.constant 0 : i32
    // CHECK-DAG: %[[LOOP_INIT:.*]] = hivm.hir.load ins(%[[ARG0]] : tensor<128x64xf32>) outs(%{{.*}} : tensor<128x64xf32>)
    // CHECK-DAG: %[[LOAD1:.*]] = hivm.hir.load ins(%[[ARG1]] : tensor<64x64xf32>) outs(%{{.*}} : tensor<64x64xf32>)
    // CHECK: scf.for {{.*}} iter_args(%[[ARG3:.*]] = %[[LOOP_INIT]]) -> (tensor<128x64xf32>)  : i32 {
    %1 = scf.for %arg2 = %c0_i32 to %c32_i32 step %c8_i32 iter_args(%arg3 = %arg0) -> (tensor<128x64xf32>)  : i32 {
      // CHECK-DAG: %[[STORE:.*]] = hivm.hir.store ins(%[[ARG3]] : tensor<128x64xf32>) outs(%{{.*}} : tensor<128x64xf32>) {"hivm.inserted-store"} -> tensor<128x64xf32>
      // CHECK-DAG: %[[LOAD2:.*]] = hivm.hir.load ins(%[[STORE]] : tensor<128x64xf32>) outs(%{{.*}} : tensor<128x64xf32>)
      %2 = tensor.empty() : tensor<128x64xf32>
      %3 = hivm.hir.mmadL1 ins(%arg3, %arg1, %true, %c0, %c0, %c0 : tensor<128x64xf32>, tensor<64x64xf32>, i1, index, index, index) outs(%2 : tensor<128x64xf32>) -> tensor<128x64xf32>
      %4 = tensor.empty() : tensor<128x64xf32>
      %5 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%3 : tensor<128x64xf32>) outs(%4 : tensor<128x64xf32>) -> tensor<128x64xf32>
      %6 = tensor.empty() : tensor<128x64xf32>
      %7 = hivm.hir.vadd ins(%5, %cst : tensor<128x64xf32>, f32) outs(%6 : tensor<128x64xf32>) -> tensor<128x64xf32>
      scf.yield %7 : tensor<128x64xf32>
    }
    hivm.hir.store ins(%1 : tensor<128x64xf32>) outs(%output : memref<128x64xf32>)
    return
  }
}

// -----
// CHECK-LABEL: func.func @test_insert_load_before_for
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @test_insert_load_before_for(%arg0: tensor<32x32xf32>, %arg1: tensor<32x32xf32>, %output: memref<32x32xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %true = arith.constant true
    %accInit = tensor.empty() : tensor<32x32xf32>
    %product = hivm.hir.mmadL1
        ins(%arg0, %arg0, %true, %c32, %c32, %c32 : tensor<32x32xf32>, tensor<32x32xf32>, i1, index, index, index)
        outs(%accInit : tensor<32x32xf32>) -> tensor<32x32xf32>
    %0 = hivm.hir.fixpipe {enable_nz2nd} ins(%product : tensor<32x32xf32>) outs(%arg1 : tensor<32x32xf32>) -> tensor<32x32xf32>
    // CHECK: %[[FIXPIPE_RES:.*]] = hivm.hir.fixpipe
    // CHECK: %[[LOOP_INIT:.*]] = hivm.hir.load ins(%[[FIXPIPE_RES]]
    // CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[ITER_ARG:.*]] = %[[LOOP_INIT]])
    %1 = scf.for %i = %c0 to %c32 step %c1 iter_args(%iter_arg = %0) -> (tensor<32x32xf32>) {
      // CHECK: %[[SLICE:.*]] = tensor.extract_slice %[[ITER_ARG]]
      %slice = tensor.extract_slice %iter_arg[0, 0] [1, 32] [1, 1] : tensor<32x32xf32> to tensor<1x32xf32>
      %res_slice = hivm.hir.vadd ins(%slice, %slice : tensor<1x32xf32>, tensor<1x32xf32>) outs(%slice : tensor<1x32xf32>) -> tensor<1x32xf32>
      %res = tensor.insert_slice %res_slice into %iter_arg[0, 0] [1, 32] [1, 1] : tensor<1x32xf32> into tensor<32x32xf32>

      scf.yield %res : tensor<32x32xf32>
    }

    hivm.hir.store ins(%1 : tensor<32x32xf32>) outs(%output : memref<32x32xf32>)
    return
  }
}

// -----
// CHECK-LABEL: func.func @test_insert_load_before_while
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @test_insert_load_before_while(%arg0: tensor<32x32xf32>, %arg1: tensor<32x32xf32>, %output: memref<32x32xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %c1 = arith.constant 1 : index
    %c1_i32 = arith.constant 1 : i32
    %c8_i32 = arith.constant 8 : i32
    %c32 = arith.constant 32 : index
    %true = arith.constant true
    %accInit = tensor.empty() : tensor<32x32xf32>
    %product = hivm.hir.mmadL1
        ins(%arg0, %arg0, %true, %c32, %c32, %c32 : tensor<32x32xf32>, tensor<32x32xf32>, i1, index, index, index)
        outs(%accInit : tensor<32x32xf32>) -> tensor<32x32xf32>
    %0 = hivm.hir.fixpipe {enable_nz2nd} ins(%product : tensor<32x32xf32>) outs(%arg1 : tensor<32x32xf32>) -> tensor<32x32xf32>
    // CHECK: %[[FIXPIPE_RES:.*]] = hivm.hir.fixpipe
    // CHECK: %[[LOAD_RES:.*]] = hivm.hir.load ins(%[[FIXPIPE_RES]]
    // CHECK: scf.while (%{{.*}} = %[[LOAD_RES]],
    %1:2 = scf.while (%arg8 = %0, %arg9 = %c0_i32) : (tensor<32x32xf32>, i32) -> (tensor<32x32xf32>, i32) {
      %18 = arith.cmpi slt, %arg9, %c8_i32 : i32
      scf.condition(%18) %arg8, %arg9 : tensor<32x32xf32>, i32
    } do {
      ^bb0(%arg8: tensor<32x32xf32>, %arg9: i32):
      %slice = tensor.extract_slice %arg8[0, 0] [1, 32] [1, 1] : tensor<32x32xf32> to tensor<1x32xf32>
      %res_slice = hivm.hir.vadd ins(%slice, %slice : tensor<1x32xf32>, tensor<1x32xf32>) outs(%slice : tensor<1x32xf32>) -> tensor<1x32xf32>
      %res = tensor.insert_slice %res_slice into %arg8[0, 0] [1, 32] [1, 1] : tensor<1x32xf32> into tensor<32x32xf32>
      %19 = arith.addi %arg9, %c1_i32 : i32
      scf.yield %res, %19 : tensor<32x32xf32>, i32
    }
    hivm.hir.store ins(%1#0 : tensor<32x32xf32>) outs(%output : memref<32x32xf32>)
    return
  }
}


// -----
// CHECK-LABEL: @insert_load_store_ignore_insert_slice
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @insert_load_store_ignore_insert_slice(%arg2: memref<?xf32>, %arg3: memref<?xf16>, %arg4: memref<?xf16>, %arg5: memref<?xf32> , %arg6: i32, %arg7: i32, %arg8: i32) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c3 = arith.constant 3 : index
    %c32 = arith.constant 32 : index
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    hivm.hir.set_mask_norm
    %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [0], sizes: [3, 16, 32], strides: [512, 32, 1] : memref<?xf16> to memref<3x16x32xf16, strided<[512, 32, 1]>>
    %alloc = memref.alloc() : memref<3x16x32xf16>
    hivm.hir.load ins(%reinterpret_cast : memref<3x16x32xf16, strided<[512, 32, 1]>>) outs(%alloc : memref<3x16x32xf16>)
    %0 = bufferization.to_tensor %alloc restrict writable : memref<3x16x32xf16>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [3, 32, 16], strides: [512, 16, 1] : memref<?xf16> to memref<3x32x16xf16, strided<[512, 16, 1]>>
    %alloc_1 = memref.alloc() : memref<3x32x16xf16>
    hivm.hir.load ins(%reinterpret_cast_0 : memref<3x32x16xf16, strided<[512, 16, 1]>>) outs(%alloc_1 : memref<3x32x16xf16>)
    %1 = bufferization.to_tensor %alloc_1 restrict writable : memref<3x32x16xf16>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [3, 16, 16], strides: [256, 16, 1] : memref<?xf32> to memref<3x16x16xf32, strided<[256, 16, 1]>>
    %alloc_3 = memref.alloc() : memref<3x16x16xf32>
    hivm.hir.load ins(%reinterpret_cast_2 : memref<3x16x16xf32, strided<[256, 16, 1]>>) outs(%alloc_3 : memref<3x16x16xf32>)
    %2 = bufferization.to_tensor %alloc_3 restrict writable : memref<3x16x16xf32>
    %3 = tensor.empty() : tensor<3x16x16xf32>
    %4 = scf.for %arg9 = %c0 to %c3 step %c1 iter_args(%arg10 = %3) -> (tensor<3x16x16xf32>) {
      %extracted_slice = tensor.extract_slice %0[%arg9, 0, 0] [1, 16, 32] [1, 1, 1] : tensor<3x16x32xf16> to tensor<16x32xf16>
      %extracted_slice_5 = tensor.extract_slice %1[%arg9, 0, 0] [1, 32, 16] [1, 1, 1] : tensor<3x32x16xf16> to tensor<32x16xf16>
      %9 = tensor.empty() : tensor<16x16xf32>
      // CHECK: %[[mmadL1:.*]] = hivm.hir.mmadL1
      %10 = hivm.hir.mmadL1 ins(%extracted_slice, %extracted_slice_5, %true, %c16, %c32, %c16 : tensor<16x32xf16>, tensor<32x16xf16>, i1, index, index, index) outs(%9 : tensor<16x16xf32>) -> tensor<16x16xf32>
      %extracted_slice_6 = tensor.extract_slice %arg10[%arg9, 0, 0] [1, 16, 16] [1, 1, 1] : tensor<3x16x16xf32> to tensor<16x16xf32>
      %11 = hivm.hir.fixpipe {enable_nz2nd} ins(%10 : tensor<16x16xf32>) outs(%extracted_slice_6 : tensor<16x16xf32>) -> tensor<16x16xf32>
      %inserted_slice = tensor.insert_slice %11 into %arg10[%arg9, 0, 0] [1, 16, 16] [1, 1, 1] {elide_after_bufferize} : tensor<16x16xf32> into tensor<3x16x16xf32>
      scf.yield %inserted_slice : tensor<3x16x16xf32>
    }
    // CHECK-NOT: %[[store:.*]] = hivm.hir.store
    %5 = tensor.empty() : tensor<3x16x16xf32>
    %6 = hivm.hir.load ins(%4 : tensor<3x16x16xf32>) outs(%5 : tensor<3x16x16xf32>) -> tensor<3x16x16xf32>
    %7 = tensor.empty() : tensor<3x16x16xf32>
    %8 = hivm.hir.vadd ins(%6, %2 : tensor<3x16x16xf32>, tensor<3x16x16xf32>) outs(%7 : tensor<3x16x16xf32>) -> tensor<3x16x16xf32>
    %reinterpret_cast_4 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [3, 16, 16], strides: [256, 16, 1] : memref<?xf32> to memref<3x16x16xf32, strided<[256, 16, 1]>>
    hivm.hir.store ins(%8 : tensor<3x16x16xf32>) outs(%reinterpret_cast_4 : memref<3x16x16xf32, strided<[256, 16, 1]>>)
    return
  }
}

// -----
// CHECK-LABEL: func.func @test_insert_store_scf_if
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @test_insert_store_scf_if(%arg0: tensor<32x32xf32>, %arg1: i1, %output: memref<32x32xf32>, %matrix: tensor<32x32xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
    %r = scf.if %arg1 -> (tensor<32x32xf32>) {
      %0 = tensor.empty() : tensor<32x32xf32>
      %c32 = arith.constant 32 : index
      %true = arith.constant true
      %product = hivm.hir.mmadL1
          ins(%matrix, %matrix, %true, %c32, %c32, %c32 : tensor<32x32xf32>, tensor<32x32xf32>, i1, index, index, index)
          outs(%0 : tensor<32x32xf32>) -> tensor<32x32xf32>
      %1 = hivm.hir.fixpipe {enable_nz2nd} ins(%product : tensor<32x32xf32>) outs(%arg0 : tensor<32x32xf32>) -> tensor<32x32xf32>
      // CHECK: hivm.hir.load
      scf.yield %1 : tensor<32x32xf32>
    } else {
      %2 = tensor.empty() : tensor<32x32xf32>
      %3 = tensor.empty() : tensor<32x32xf32>
      %4 = hivm.hir.vadd ins(%2, %2 : tensor<32x32xf32>, tensor<32x32xf32>) outs(%3 : tensor<32x32xf32>) -> tensor<32x32xf32>
      scf.yield %4 : tensor<32x32xf32>
    }
    %5 = tensor.empty() : tensor<32x32xf32>
    %6 = hivm.hir.vadd ins(%r, %r : tensor<32x32xf32>, tensor<32x32xf32>) outs(%5 : tensor<32x32xf32>) -> tensor<32x32xf32>
    hivm.hir.store ins(%6 : tensor<32x32xf32>) outs(%output : memref<32x32xf32>)
    return
  }
}

// -----
// CHECK-LABEL: func.func @test_insert_load_scf_for_yield
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @test_insert_load_scf_for_yield(%arg0: tensor<32x32xf32>, %arg1: i1, %output: memref<32x32xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %true = arith.constant true
    %0 = tensor.empty() : tensor<32x32xf32>
    %1 = tensor.empty() : tensor<32x32xf32>
    %2 = hivm.hir.vadd ins(%0, %0 : tensor<32x32xf32>, tensor<32x32xf32>) outs(%1 : tensor<32x32xf32>) -> tensor<32x32xf32>
    // CHECK: hivm.hir.store
    %r = scf.for %i = %c0 to %c32 step %c1 iter_args(%iter_arg = %2) -> (tensor<32x32xf32>) {
      %3 = tensor.empty() : tensor<32x32xf32>
      // CHECK: hivm.hir.load
      %4 = hivm.hir.mmadL1 ins(%iter_arg, %iter_arg, %true, %c32, %c32, %c32 : tensor<32x32xf32>, tensor<32x32xf32>, i1, index, index, index)
                           outs(%3 : tensor<32x32xf32>) -> tensor<32x32xf32>
      %5 = hivm.hir.fixpipe {enable_nz2nd} ins(%4 : tensor<32x32xf32>) outs(%arg0 : tensor<32x32xf32>) -> tensor<32x32xf32>
      %6 = tensor.empty() : tensor<32x32xf32>
      %7 = tensor.empty() : tensor<32x32xf32>
      %8 = hivm.hir.vadd ins(%6, %6 : tensor<32x32xf32>, tensor<32x32xf32>) outs(%7 : tensor<32x32xf32>) -> tensor<32x32xf32>
      %9 = hivm.hir.store ins(%8 : tensor<32x32xf32>) outs(%5 : tensor<32x32xf32>) -> tensor<32x32xf32>
      // CHECK: hivm.hir.store
      scf.yield %9 : tensor<32x32xf32>
    }
    hivm.hir.store ins(%r : tensor<32x32xf32>) outs(%output : memref<32x32xf32>)
    return
  }
}

// -----
// CHECK-LABEL: func.func @test_index_select_simd
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @test_index_select_simd(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.divisibility = 16 : i32}, %arg6: memref<?xi32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg7: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, true, false, false, false]> : vector<11xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "mix", parallel_mode = "simd", hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c4 = arith.constant 4 : index
  %true = arith.constant true
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c0 = arith.constant 0 : index
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg8, %arg9 : i32
  %1 = arith.muli %0, %arg10 : i32
  annotation.mark %1 {logical_block_num} : i32
  %reinterpret_cast = memref.reinterpret_cast %arg6 to offset: [0], sizes: [3], strides: [1] : memref<?xi32> to memref<3xi32, strided<[1]>>
  %alloc = memref.alloc() : memref<3xi32>
  hivm.hir.load ins(%reinterpret_cast : memref<3xi32, strided<[1]>>) outs(%alloc : memref<3xi32>) may_implicit_transpose_with_last_axis = false
  // CHECK: hivm.hir.load
  %2 = bufferization.to_tensor %alloc restrict writable : memref<3xi32>
  // CHECK: %[[VAL_20:.*]] = bufferization.to_tensor %{{.*}} restrict writable : memref<3xi32>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [6, 4], strides: [4, 1] : memref<?xf32> to memref<6x4xf32, strided<[4, 1]>>
  %alloc_1 = memref.alloc() : memref<3x4xf32>
  scf.for %arg11 = %c0 to %c3 step %c1 {
    // CHECK: %[[VAL_26:.*]] = tensor.extract %[[VAL_20]]
    %extracted = tensor.extract %2[%arg11] : tensor<3xi32>
    %7 = arith.index_cast %extracted : i32 to index
    %subview = memref.subview %reinterpret_cast_0[%7, 0] [1, 4] [1, 1] : memref<6x4xf32, strided<[4, 1]>> to memref<1x4xf32, strided<[4, 1], offset: ?>>
    %subview_5 = memref.subview %alloc_1[%arg11, 0] [1, 4] [1, 1] : memref<3x4xf32> to memref<1x4xf32, strided<[4, 1], offset: ?>>
    annotation.mark %subview_5 {hivm.stride_align_dims = array<i32: 0>, hivm.stride_align_value_in_byte = array<i32: 32>} : memref<1x4xf32, strided<[4, 1], offset: ?>>
    hivm.hir.load ins(%subview : memref<1x4xf32, strided<[4, 1], offset: ?>>) outs(%subview_5 : memref<1x4xf32, strided<[4, 1], offset: ?>>) left_padding_num = %c0 : index may_implicit_transpose_with_last_axis = false
    // CHECK: hivm.hir.load
  } {hivm.parallel_loop}
  %3 = bufferization.to_tensor %alloc_1 restrict writable {index_select_simd} : memref<3x4xf32>
  // CHECK: hivm.hir.store
  // CHECK: hivm.hir.load
  %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [4, 3], strides: [3, 1] : memref<?xf32> to memref<4x3xf32, strided<[3, 1]>>
  %alloc_3 = memref.alloc() : memref<4x3xf32>
  hivm.hir.load ins(%reinterpret_cast_2 : memref<4x3xf32, strided<[3, 1]>>) outs(%alloc_3 : memref<4x3xf32>) may_implicit_transpose_with_last_axis = false
  // CHECK: hivm.hir.load
  %4 = bufferization.to_tensor %alloc_3 restrict writable : memref<4x3xf32>
  %5 = tensor.empty() : tensor<3x3xf32>
  %6 = hivm.hir.mmadL1 {fixpipe_already_inserted = true} ins(%3, %4, %true, %c1, %c4, %c3 : tensor<3x4xf32>, tensor<4x3xf32>, i1, index, index, index) outs(%5 : tensor<3x3xf32>) -> tensor<3x3xf32>
  %reinterpret_cast_4 = memref.reinterpret_cast %arg7 to offset: [0], sizes: [3, 3], strides: [3, 1] : memref<?xf32> to memref<3x3xf32, strided<[3, 1]>>
  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%6 : tensor<3x3xf32>) outs(%reinterpret_cast_4 : memref<3x3xf32, strided<[3, 1]>>)
  return
}

}
// -----
// CHECK-LABEL: func.func @insert_load_store_between_cross_loop_vector_and_cube_batchMmad(
// CHECK-SAME: %[[ARG0:.*]]: tensor<2x128x64xf32>, %[[ARG1:.*]]: tensor<2x64x64xf32>, %{{.*}}: memref<2x128x64xf32>)
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_load_store_between_cross_loop_vector_and_cube_batchMmad(%arg0: tensor<2x128x64xf32>, %arg1: tensor<2x64x64xf32>, %output: memref<2x128x64xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c0 = arith.constant 0 : index
  %true = arith.constant true
  %cst = arith.constant 3.200000e+01 : f32
  %c8_i32 = arith.constant 8 : i32
  %c32_i32 = arith.constant 32 : i32
  %c0_i32 = arith.constant 0 : i32
  // CHECK-DAG: %[[LOOP_INIT:.*]] = hivm.hir.load ins(%[[ARG0]] : tensor<2x128x64xf32>) outs(%{{.*}} : tensor<2x128x64xf32>)
  // CHECK-DAG: %[[LOAD1:.*]] = hivm.hir.load ins(%[[ARG1]] : tensor<2x64x64xf32>) outs(%{{.*}} : tensor<2x64x64xf32>)
  // CHECK: scf.for {{.*}} iter_args(%[[ARG3:.*]] = %[[LOOP_INIT]]) -> (tensor<2x128x64xf32>)  : i32 {
  %1 = scf.for %arg2 = %c0_i32 to %c32_i32 step %c8_i32 iter_args(%arg3 = %arg0) -> (tensor<2x128x64xf32>)  : i32 {
    // CHECK: %[[STORE:.*]] = hivm.hir.store ins(%[[ARG3]] : tensor<2x128x64xf32>) outs(%{{.*}} : tensor<2x128x64xf32>) {"hivm.inserted-store"} -> tensor<2x128x64xf32>
    // CHECK: %[[LOAD2:.*]] = hivm.hir.load ins(%[[STORE]] : tensor<2x128x64xf32>) outs(%{{.*}} : tensor<2x128x64xf32>)
    // CHECK-DAG: %[[LOAD3:.*]] = hivm.hir.load ins(%{{.*}} : tensor<2x128x64xf32>) outs(%{{.*}} : tensor<2x128x64xf32>)
    %2 = tensor.empty() : tensor<2x128x64xf32>
    %3 = hivm.hir.batchMmadL1 ins(%arg3, %arg1, %true, %c0, %c0, %c0 : tensor<2x128x64xf32>, tensor<2x64x64xf32>, i1, index, index, index) outs(%2 : tensor<2x128x64xf32>) -> tensor<2x128x64xf32>
    %4 = tensor.empty() : tensor<2x128x64xf32>
    %5 = hivm.hir.fixpipe {enable_nz2nd} ins(%3 : tensor<2x128x64xf32>) outs(%4 : tensor<2x128x64xf32>) -> tensor<2x128x64xf32>
    %6 = tensor.empty() : tensor<2x128x64xf32>
    %7 = hivm.hir.vadd ins(%5, %cst : tensor<2x128x64xf32>, f32) outs(%6 : tensor<2x128x64xf32>) -> tensor<2x128x64xf32>
    scf.yield %7 : tensor<2x128x64xf32>
  }
  hivm.hir.store ins(%1 : tensor<2x128x64xf32>) outs(%output : memref<2x128x64xf32>)
  return
}

}
// -----
// CHECK-LABEL: func.func @mix_cv_batch
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @mix_cv_batch(%arg2: memref<?xf32>, %arg3: memref<?xf16>, %arg4: memref<?xf16>, %arg5: memref<?xf32> , %arg6: i32, %arg7: i32, %arg8: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %c32 = arith.constant 32 : index
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  hivm.hir.set_mask_norm
  %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [0], sizes: [3, 16, 32], strides: [512, 32, 1] : memref<?xf16> to memref<3x16x32xf16, strided<[512, 32, 1]>>
  %alloc = memref.alloc() : memref<3x16x32xf16>
  hivm.hir.load ins(%reinterpret_cast : memref<3x16x32xf16, strided<[512, 32, 1]>>) outs(%alloc : memref<3x16x32xf16>)
  %0 = bufferization.to_tensor %alloc restrict writable : memref<3x16x32xf16>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [3, 32, 16], strides: [512, 16, 1] : memref<?xf16> to memref<3x32x16xf16, strided<[512, 16, 1]>>
  %alloc_1 = memref.alloc() : memref<3x32x16xf16>
  hivm.hir.load ins(%reinterpret_cast_0 : memref<3x32x16xf16, strided<[512, 16, 1]>>) outs(%alloc_1 : memref<3x32x16xf16>)
  %1 = bufferization.to_tensor %alloc_1 restrict writable : memref<3x32x16xf16>
  %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [3, 16, 16], strides: [256, 16, 1] : memref<?xf32> to memref<3x16x16xf32, strided<[256, 16, 1]>>
  %alloc_3 = memref.alloc() : memref<3x16x16xf32>
  hivm.hir.load ins(%reinterpret_cast_2 : memref<3x16x16xf32, strided<[256, 16, 1]>>) outs(%alloc_3 : memref<3x16x16xf32>)
  %2 = bufferization.to_tensor %alloc_3 restrict writable : memref<3x16x16xf32>
  %3 = tensor.empty() : tensor<3x16x16xf32>
  %4 = hivm.hir.batchMmadL1 ins(%0, %1, %true, %c16, %c32, %c16 : tensor<3x16x32xf16>, tensor<3x32x16xf16>, i1, index, index, index) outs(%3 : tensor<3x16x16xf32>) -> tensor<3x16x16xf32>
  %5 = tensor.empty() : tensor<3x16x16xf32>
  %6 = hivm.hir.fixpipe {enable_nz2nd} ins(%4 : tensor<3x16x16xf32>) outs(%5 : tensor<3x16x16xf32>) -> tensor<3x16x16xf32>
  %7 = tensor.empty() : tensor<3x16x16xf32>
  // CHECK: %[[VAR:.*]] = hivm.hir.load ins(%{{.*}} : tensor<3x16x16xf32>) outs(%{{.*}} : tensor<3x16x16xf32>) {"hivm.inserted-load"} core_type = <VECTOR> -> tensor<3x16x16xf32>
  // CHECK: %[[RES:.*]] = hivm.hir.vadd ins(%[[VAR]], %{{.*}} : tensor<3x16x16xf32>, tensor<3x16x16xf32>) outs(%{{.*}} : tensor<3x16x16xf32>) -> tensor<3x16x16xf32>
  %8 = hivm.hir.vadd ins(%6, %2 : tensor<3x16x16xf32>, tensor<3x16x16xf32>) outs(%7 : tensor<3x16x16xf32>) -> tensor<3x16x16xf32>
  %reinterpret_cast_4 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [3, 16, 16], strides: [256, 16, 1] : memref<?xf32> to memref<3x16x16xf32, strided<[256, 16, 1]>>
  // CHECK: hivm.hir.store ins(%[[RES]] : tensor<3x16x16xf32>) outs(%{{.*}} : memref<3x16x16xf32, strided<[256, 16, 1]>>)
  hivm.hir.store ins(%8 : tensor<3x16x16xf32>) outs(%reinterpret_cast_4 : memref<3x16x16xf32, strided<[256, 16, 1]>>)
  return
}

}
// -----
// CHECK-LABEL: func.func @test_tensor_insert
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @test_tensor_insert(%arg0: memref<?xi32>, %arg1: memref<?xi32>, %arg2: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : index
  %true = arith.constant true
  %c3_i32 = arith.constant 3 : i32
  %0 = tensor.empty() : tensor<2x2xi32>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [2, 2], strides: [2, 1] : memref<?xi32> to memref<2x2xi32, strided<[2, 1]>>
  %alloc = memref.alloc() : memref<2x2xi32>
  hivm.hir.load ins(%reinterpret_cast : memref<2x2xi32, strided<[2, 1]>>) outs(%alloc : memref<2x2xi32>) may_implicit_transpose_with_last_axis = false
  %1 = bufferization.to_tensor %alloc restrict writable : memref<2x2xi32>
  // CHECK:  %[[INSERTED:.*]] = tensor.insert %[[VALUE:.*]] into %[[EMPTY:.*]]{{\[}}%[[CONST_0:.*]], %[[CONST_0]]] : tensor<2x2xi32>
  // CHECK:  %[[INSERTED_0:.*]] = tensor.insert %[[VALUE:.*]] into %[[INSERTED]]{{\[}}%[[CONST_0]], %[[CONST_1:.*]]] : tensor<2x2xi32>
  // CHECK:  %[[INSERTED_1:.*]] = tensor.insert %[[VALUE:.*]] into %[[INSERTED_0]]{{\[}}%[[CONST_1]], %[[CONST_0]]] : tensor<2x2xi32>
  // CHECK:  %[[INSERTED_2:.*]] = tensor.insert %[[VALUE:.*]] into %[[INSERTED_1]]{{\[}}%[[CONST_1]], %[[CONST_1]]] : tensor<2x2xi32>
  %inserted = tensor.insert %c3_i32 into %0[%c0, %c0] : tensor<2x2xi32>
  %inserted_0 = tensor.insert %c3_i32 into %inserted[%c0, %c1] : tensor<2x2xi32>
  %inserted_1 = tensor.insert %c3_i32 into %inserted_0[%c1, %c0] : tensor<2x2xi32>
  %inserted_2 = tensor.insert %c3_i32 into %inserted_1[%c1, %c1] : tensor<2x2xi32>
  %2 = tensor.empty() : tensor<2x2xi32>
  // CHECK:  %[[STORE:.*]] = hivm.hir.store ins(%[[INSERTED_2]] : tensor<2x2xi32>) outs(%[[EMPTY_0:.*]] : tensor<2x2xi32>) {"hivm.inserted-store"} -> tensor<2x2xi32>
  // CHECK:  %[[LOAD:.*]] = hivm.hir.load ins(%[[STORE]] : tensor<2x2xi32>) outs(%[[EMPTY_1:.*]] : tensor<2x2xi32>) {"hivm.inserted-load"} core_type = <CUBE> -> tensor<2x2xi32>
  // %[[MMADL1:.*]] = hivm.hir.mmadL1 {fixpipe_already_inserted = true} ins(%[[BUFFER:.*]], %[[LOAD]], %[[TRUE:.*]], %[[CONST_2:.*]], %[[CONST_2]], %[[CONST_2]] : tensor<2x2xi32>, tensor<2x2xi32>, i1, index, index, index) outs(%[[VAL_24]] : tensor<2x2xi32>) -> tensor<2x2xi32>
  %3 = hivm.hir.mmadL1 {fixpipe_already_inserted = true} ins(%1, %inserted_2, %true, %c2, %c2, %c2 : tensor<2x2xi32>, tensor<2x2xi32>, i1, index, index, index) outs(%2 : tensor<2x2xi32>) -> tensor<2x2xi32>
  %reinterpret_cast_3 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [2, 2], strides: [2, 1] : memref<?xi32> to memref<2x2xi32, strided<[2, 1]>>
  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%3 : tensor<2x2xi32>) outs(%reinterpret_cast_3 : memref<2x2xi32, strided<[2, 1]>>)
  return
}


}
// -----
// CHECK-LABEL: func.func @test_conv1d(
// CHECK: %{{.*}} = hivm.hir.store {{.*}} {"hivm.inserted-store"}
// CHECK: %{{.*}} = hivm.hir.load {{.*}} {"hivm.inserted-load"}
// CHECK: %{{.*}} = hivm.hir.store {{.*}} {"hivm.inserted-store"}
// CHECK: %{{.*}} = hivm.hir.load {{.*}} {"hivm.inserted-load"}
// CHECK: %{{.*}} = hivm.hir.Conv1dL1 {dilation = 1 : i32, fixpipe_already_inserted = true, groups = 2 : i32, outputAlreadyNormalized, padding = 0 : i32, stride = 1 : i32} ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<2x2x1x128x16xf16>, tensor<1x1x3x32x16xf16>, i1) outs(%{{.*}} : tensor<128x64xf32>) -> tensor<128x64xf32>
// CHECK: %{{.*}} = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%{{.*}} : tensor<126x64xf32>) outs(%{{.*}} : tensor<126x64xf16>) -> tensor<126x64xf16>
// CHECK: %{{.*}} = hivm.hir.load ins(%{{.*}} : tensor<126x64xf16>) outs(%{{.*}} : tensor<126x64xf16>) {"hivm.inserted-load"} core_type = <VECTOR> -> tensor<126x64xf16>
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @test_conv1d(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg6: memref<?xf16> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg7: i32, %arg8: i32, %arg9: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, true, false, false, false]> : vector<10xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv", parallel_mode = "simd"} {
  %true = arith.constant true
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg7, %arg8 : i32
  %1 = arith.muli %0, %arg9 : i32
  annotation.mark %1 {logical_block_num} : i32
  %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [0], sizes: [2, 32, 128], strides: [4096, 128, 1] : memref<?xf16> to memref<2x32x128xf16, strided<[4096, 128, 1]>>
  %alloc = memref.alloc() : memref<2x32x128xf16>
  hivm.hir.load ins(%reinterpret_cast : memref<2x32x128xf16, strided<[4096, 128, 1]>>) outs(%alloc : memref<2x32x128xf16>) may_implicit_transpose_with_last_axis = false
  %2 = bufferization.to_tensor %alloc restrict writable : memref<2x32x128xf16>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [32, 16, 3], strides: [48, 3, 1] : memref<?xf16> to memref<32x16x3xf16, strided<[48, 3, 1]>>
  %alloc_1 = memref.alloc() : memref<32x16x3xf16>
  hivm.hir.load ins(%reinterpret_cast_0 : memref<32x16x3xf16, strided<[48, 3, 1]>>) outs(%alloc_1 : memref<32x16x3xf16>) may_implicit_transpose_with_last_axis = false
  %3 = bufferization.to_tensor %alloc_1 restrict writable : memref<32x16x3xf16>
  %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [32], strides: [1] : memref<?xf16> to memref<32xf16, strided<[1]>>
  %alloc_3 = memref.alloc() : memref<32xf16>
  hivm.hir.load ins(%reinterpret_cast_2 : memref<32xf16, strided<[1]>>) outs(%alloc_3 : memref<32xf16>) may_implicit_transpose_with_last_axis = false
  %4 = bufferization.to_tensor %alloc_3 restrict writable : memref<32xf16>
  %expanded = tensor.expand_shape %2 [[0], [1, 2], [3]] output_shape [2, 2, 16, 128] : tensor<2x32x128xf16> into tensor<2x2x16x128xf16>
  %5 = tensor.empty() : tensor<2x2x128x16xf16>
  %6 = hivm.hir.vtranspose ins(%expanded : tensor<2x2x16x128xf16>) outs(%5 : tensor<2x2x128x16xf16>) permutation = [0, 1, 3, 2] -> tensor<2x2x128x16xf16>
  %expanded_4 = tensor.expand_shape %6 [[0], [1, 2], [3], [4]] output_shape [2, 2, 1, 128, 16] : tensor<2x2x128x16xf16> into tensor<2x2x1x128x16xf16>
  %expanded_5 = tensor.expand_shape %3 [[0], [1, 2], [3]] output_shape [32, 1, 16, 3] : tensor<32x16x3xf16> into tensor<32x1x16x3xf16>
  %7 = tensor.empty() : tensor<1x32x16x3xf16>
  %8 = hivm.hir.vtranspose ins(%expanded_5 : tensor<32x1x16x3xf16>) outs(%7 : tensor<1x32x16x3xf16>) permutation = [1, 0, 2, 3] -> tensor<1x32x16x3xf16>
  %9 = tensor.empty() : tensor<1x32x3x16xf16>
  %10 = hivm.hir.vtranspose ins(%8 : tensor<1x32x16x3xf16>) outs(%9 : tensor<1x32x3x16xf16>) permutation = [0, 1, 3, 2] -> tensor<1x32x3x16xf16>
  %11 = tensor.empty() : tensor<1x3x32x16xf16>
  %12 = hivm.hir.vtranspose ins(%10 : tensor<1x32x3x16xf16>) outs(%11 : tensor<1x3x32x16xf16>) permutation = [0, 2, 1, 3] -> tensor<1x3x32x16xf16>
  %expanded_6 = tensor.expand_shape %12 [[0, 1], [2], [3], [4]] output_shape [1, 1, 3, 32, 16] : tensor<1x3x32x16xf16> into tensor<1x1x3x32x16xf16>
  %13 = tensor.empty() : tensor<128x64xf32>
  %14 = hivm.hir.Conv1dL1 {dilation = 1 : i32, fixpipe_already_inserted = true, groups = 2 : i32, outputAlreadyNormalized, padding = 0 : i32, stride = 1 : i32} ins(%expanded_4, %expanded_6, %true : tensor<2x2x1x128x16xf16>, tensor<1x1x3x32x16xf16>, i1) outs(%13 : tensor<128x64xf32>) -> tensor<128x64xf32>
  %extracted_slice = tensor.extract_slice %14[0, 0] [126, 64] [1, 1] : tensor<128x64xf32> to tensor<126x64xf32>
  %15 = tensor.empty() : tensor<126x64xf16>
  %16 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%extracted_slice : tensor<126x64xf32>) outs(%15 : tensor<126x64xf16>) -> tensor<126x64xf16>
  %17 = tensor.empty() : tensor<64x126xf16>
  %18 = hivm.hir.vtranspose ins(%16 : tensor<126x64xf16>) outs(%17 : tensor<64x126xf16>) permutation = [1, 0] -> tensor<64x126xf16>
  %expanded_7 = tensor.expand_shape %18 [[0, 1], [2]] output_shape [2, 32, 126] : tensor<64x126xf16> into tensor<2x32x126xf16>
  %expanded_8 = tensor.expand_shape %4 [[0, 1, 2]] output_shape [1, 32, 1] : tensor<32xf16> into tensor<1x32x1xf16>
  %19 = tensor.empty() : tensor<2x32x126xf16>
  %20 = hivm.hir.vadd ins(%expanded_7, %expanded_8 : tensor<2x32x126xf16>, tensor<1x32x1xf16>) outs(%19 : tensor<2x32x126xf16>) broadcast = [0, 2] -> tensor<2x32x126xf16>
  %reinterpret_cast_9 = memref.reinterpret_cast %arg6 to offset: [0], sizes: [2, 32, 126], strides: [4032, 126, 1] : memref<?xf16> to memref<2x32x126xf16, strided<[4032, 126, 1]>>
  hivm.hir.store ins(%20 : tensor<2x32x126xf16>) outs(%reinterpret_cast_9 : memref<2x32x126xf16, strided<[4032, 126, 1]>>)
  return
}

}
// -----
// CHECK-LABEL: @extract_i1
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @extract_i1(%arg0: memref<16x16xf16>, %arg1: memref<16x16xf16>, %arg2: memref<?xf32>, %arg3: index, %arg4: index, %output: memref<16x16xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %init_condition = arith.constant 0 : i1
  %0 = bufferization.to_tensor %arg0 restrict writable : memref<16x16xf16>
  %1 = bufferization.to_tensor %arg1 restrict writable : memref<16x16xf16>
  %2 = tensor.empty() : tensor<16x16xi1>
  %3 = hivm.hir.vcmp ins(%0, %1 : tensor<16x16xf16>, tensor<16x16xf16>) outs(%2 : tensor<16x16xi1>) compare_mode = <lt> -> tensor<16x16xi1>
  %4 = tensor.extract %3[%c0, %c0] : tensor<16x16xi1>
  // CHECK:  %[[VAL_12:.*]] = tensor.extract {{.*}} {"DuplicateTensorExtractForCube::visitedLabel" = 1 : i32} : tensor<16x16xi1>
  // CHECK:  %[[VAL_19:.*]] = hivm.hir.store ins(%{{.*}} : tensor<1xi8>) outs(%{{.*}} : tensor<1xi8>) {"hivm.inserted-store"} -> tensor<1xi8>
  // CHECK:  annotation.mark %[[VAL_19]] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<1xi8>
  // CHECK:  %[[VAL_20:.*]] = tensor.extract %[[VAL_19]]{{\[}}%{{.*}}] {"DuplicateTensorExtractForCube::newExtractLabel" = 1 : i32, "DuplicateTensorExtractForCube::visitedLabel" = 1 : i32} : tensor<1xi8>
  // CHECK:  %[[VAL_21:.*]] = arith.trunci %[[VAL_20]] : i8 to i1
  // CHECK:  annotation.mark %[[VAL_12]] {"DuplicateTensorExtractForCube::replacementLabel" = 1 : i32} keys = [] values = {{\[}}%[[VAL_21]] : i1] : i1
  %5 = scf.if %4 -> (index) {
    scf.yield %arg3 : index
  } else {
    scf.yield %arg4 : index
  }
  %6 = memref.reinterpret_cast %arg2 to offset: [%5], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
  %7 = bufferization.to_tensor %6  restrict writable : memref<16x16xf32, strided<[16, 1], offset: ?>>
  %8 = tensor.empty() : tensor<16x16xf32>
  %9 = hivm.hir.load ins(%7 : tensor<16x16xf32>) outs(%8 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %10 = hivm.hir.mmadL1 ins(%9, %9, %init_condition, %c16, %c16, %c16 :
                            tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
                        outs(%8 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %11 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_relu = #hivm.fixpipe_pre_relu_mode<NO_RELU>}
        ins(%10 : tensor<16x16xf32>) outs(%8 : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%11 : tensor<16x16xf32>) outs(%output : memref<16x16xf32>)
  return
}

}
// -----
// CHECK-LABEL: @test_insert_load_scope
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @test_insert_load_scope(%arg0: tensor<32x32xf32>, %arg1: i1, %output: memref<32x32xf32>, %matrix: tensor<32x32xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %r = scope.scope : () -> tensor<32x32xf32> {
    %0 = tensor.empty() : tensor<32x32xf32>
    %c32 = arith.constant 32 : index
    %true = arith.constant true
    %product = hivm.hir.mmadL1
        ins(%matrix, %matrix, %true, %c32, %c32, %c32 : tensor<32x32xf32>, tensor<32x32xf32>, i1, index, index, index)
        outs(%0 : tensor<32x32xf32>) -> tensor<32x32xf32>
    %1 = hivm.hir.fixpipe {enable_nz2nd} ins(%product : tensor<32x32xf32>) outs(%arg0 : tensor<32x32xf32>) -> tensor<32x32xf32>
    // CHECK: hivm.hir.load
    scope.return %1 : tensor<32x32xf32>
  }
  %5 = tensor.empty() : tensor<32x32xf32>
  %6 = hivm.hir.vadd ins(%r, %r : tensor<32x32xf32>, tensor<32x32xf32>) outs(%5 : tensor<32x32xf32>) -> tensor<32x32xf32>
  hivm.hir.store ins(%6 : tensor<32x32xf32>) outs(%output : memref<32x32xf32>)
  return
}

}
// -----

// CHECK-LABEL: @annotated_to_tensor_is_vector_source
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @annotated_to_tensor_is_vector_source(
    %src: memref<16x16xf16>, %rhs: tensor<16x16xf16>,
    %out: memref<16x16xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %tensor = bufferization.to_tensor %src restrict writable : memref<16x16xf16>
  annotation.mark %tensor {MayImplicitTransposeWithLastAxis} : tensor<16x16xf16>
  // CHECK: %[[TENSOR:.*]] = bufferization.to_tensor
  // CHECK: hivm.hir.store ins(%[[TENSOR]] : tensor<16x16xf16>)
  // CHECK-SAME: "hivm.inserted-store"
  // CHECK: hivm.hir.load
  // CHECK: hivm.hir.mmadL1
  %empty = tensor.empty() : tensor<16x16xf32>
  %res = hivm.hir.mmadL1 ins(%tensor, %rhs, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
  return
}
}

// -----

// CHECK-LABEL: @plain_to_tensor_is_not_forced_vector
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @plain_to_tensor_is_not_forced_vector(
    %src: memref<16x16xf16>, %rhs: tensor<16x16xf16>,
    %out: memref<16x16xf32>) {
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %tensor = bufferization.to_tensor %src restrict writable : memref<16x16xf16>
  // CHECK: bufferization.to_tensor
  // CHECK-NOT: "hivm.inserted-store"
  // CHECK: hivm.hir.mmadL1
  %empty = tensor.empty() : tensor<16x16xf32>
  %res = hivm.hir.mmadL1 ins(%tensor, %rhs, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
  return
}

}
// -----

// CHECK-LABEL: @annotated_collapse_requires_boundary
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @annotated_collapse_requires_boundary(
    %src: tensor<2x8x16xf16>, %rhs: tensor<16x16xf16>,
    %out: memref<16x16xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %collapsed = tensor.collapse_shape %src [[0, 1], [2]] : tensor<2x8x16xf16> into tensor<16x16xf16>
  annotation.mark %collapsed {maybeUnCollapsibleReshape} : tensor<16x16xf16>
  // CHECK: %[[COLLAPSED:.*]] = tensor.collapse_shape
  // CHECK: hivm.hir.store ins(%[[COLLAPSED]] : tensor<16x16xf16>)
  // CHECK-SAME: "hivm.inserted-store"
  // CHECK: hivm.hir.load
  // CHECK: hivm.hir.mmadL1
  %empty = tensor.empty() : tensor<16x16xf32>
  %res = hivm.hir.mmadL1 ins(%collapsed, %rhs, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
  return
}

}
// -----

// CHECK-LABEL: @plain_collapse_is_not_forced_vector
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @plain_collapse_is_not_forced_vector(
    %src: tensor<2x8x16xf16>, %rhs: tensor<16x16xf16>,
    %out: memref<16x16xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %collapsed = tensor.collapse_shape %src [[0, 1], [2]] : tensor<2x8x16xf16> into tensor<16x16xf16>
  // CHECK: tensor.collapse_shape
  // CHECK-NOT: "hivm.inserted-store"
  // CHECK: hivm.hir.mmadL1
  %empty = tensor.empty() : tensor<16x16xf32>
  %res = hivm.hir.mmadL1 ins(%collapsed, %rhs, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
  return
}

}
// -----

// CHECK-LABEL: @extract_from_inserted_store_keeps_gm_boundary
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @extract_from_inserted_store_keeps_gm_boundary(
    %src: tensor<16x16xf32>, %out: memref<16x16xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c0 = arith.constant 0 : index
  %empty = tensor.empty() : tensor<16x16xf32>
  %stored = hivm.hir.store ins(%src : tensor<16x16xf32>) outs(%empty : tensor<16x16xf32>) {"hivm.inserted-store"} -> tensor<16x16xf32>
  // CHECK: hivm.hir.store
  // CHECK-SAME: "hivm.inserted-store"
  // CHECK: tensor.extract
  // CHECK: hivm.hir.vmul
  %scalar = tensor.extract %stored[%c0, %c0] : tensor<16x16xf32>
  %vec_empty = tensor.empty() : tensor<16x16xf32>
  %res = hivm.hir.vmul ins(%src, %scalar : tensor<16x16xf32>, f32) outs(%vec_empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
  return
}

}
// -----

// CHECK-LABEL: @extracted_load_or_store_loop_is_vector_boundary
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @extracted_load_or_store_loop_is_vector_boundary(
    %arg0: tensor<32x32xf32>, %out: memref<32x32xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  // CHECK: hivm.hir.load
  // CHECK-SAME: "hivm.inserted-load"
  // CHECK: scf.for
  %res = scf.for %i = %c0 to %c32 step %c1 iter_args(%iter = %arg0) -> (tensor<32x32xf32>) {
    %slice = tensor.extract_slice %iter[0, 0] [1, 32] [1, 1] : tensor<32x32xf32> to tensor<1x32xf32>
    %out_slice = tensor.empty() : tensor<1x32xf32>
    %vec = hivm.hir.vadd ins(%slice, %slice : tensor<1x32xf32>, tensor<1x32xf32>) outs(%out_slice : tensor<1x32xf32>) -> tensor<1x32xf32>
    %next = tensor.insert_slice %vec into %iter[0, 0] [1, 32] [1, 1] : tensor<1x32xf32> into tensor<32x32xf32>
    scf.yield %next : tensor<32x32xf32>
  } {ExtractedLoadOrStore}
  hivm.hir.store ins(%res : tensor<32x32xf32>) outs(%out : memref<32x32xf32>)
  return
}

}
// -----

// CHECK-LABEL: @propagate_through_if_result
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @propagate_through_if_result(
    %arg0: tensor<32x32xf32>, %pred: i1,
    %out: memref<32x32xf32>, %matrix: tensor<32x32xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %if_res = scf.if %pred -> (tensor<32x32xf32>) {
    %empty = tensor.empty() : tensor<32x32xf32>
    %c32 = arith.constant 32 : index
    %true = arith.constant true
    %product = hivm.hir.mmadL1
        ins(%matrix, %matrix, %true, %c32, %c32, %c32 : tensor<32x32xf32>, tensor<32x32xf32>, i1, index, index, index)
        outs(%empty : tensor<32x32xf32>) -> tensor<32x32xf32>
    %fix = hivm.hir.fixpipe {enable_nz2nd} ins(%product : tensor<32x32xf32>) outs(%arg0 : tensor<32x32xf32>) -> tensor<32x32xf32>
    scf.yield %fix : tensor<32x32xf32>
  } else {
    scf.yield %arg0 : tensor<32x32xf32>
  }
  // CHECK: scf.if
  // CHECK: hivm.hir.load
  // CHECK-SAME: "hivm.inserted-load"
  // CHECK: hivm.hir.vadd
  %vec_empty = tensor.empty() : tensor<32x32xf32>
  %res = hivm.hir.vadd ins(%if_res, %if_res : tensor<32x32xf32>, tensor<32x32xf32>) outs(%vec_empty : tensor<32x32xf32>) -> tensor<32x32xf32>
  hivm.hir.store ins(%res : tensor<32x32xf32>) outs(%out : memref<32x32xf32>)
  return
}

}
// -----

// CHECK-LABEL: @propagate_through_while_result
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @propagate_through_while_result(
    %arg0: tensor<32x32xf32>, %out: memref<32x32xf32>, %matrix: tensor<32x32xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %empty = tensor.empty() : tensor<32x32xf32>
  %c32 = arith.constant 32 : index
  %true = arith.constant true
  %product = hivm.hir.mmadL1
      ins(%matrix, %matrix, %true, %c32, %c32, %c32 : tensor<32x32xf32>, tensor<32x32xf32>, i1, index, index, index)
      outs(%empty : tensor<32x32xf32>) -> tensor<32x32xf32>
  %fix = hivm.hir.fixpipe {enable_nz2nd} ins(%product : tensor<32x32xf32>) outs(%arg0 : tensor<32x32xf32>) -> tensor<32x32xf32>
  %while_res:2 = scf.while (%iter = %fix, %i = %c0) : (tensor<32x32xf32>, index) -> (tensor<32x32xf32>, index) {
    %cond = arith.cmpi slt, %i, %c2 : index
    scf.condition(%cond) %iter, %i : tensor<32x32xf32>, index
  } do {
  ^bb0(%iter: tensor<32x32xf32>, %i: index):
    %slice = tensor.extract_slice %iter[0, 0] [1, 32] [1, 1] : tensor<32x32xf32> to tensor<1x32xf32>
    %out_slice = tensor.empty() : tensor<1x32xf32>
    %vec = hivm.hir.vadd ins(%slice, %slice : tensor<1x32xf32>, tensor<1x32xf32>) outs(%out_slice : tensor<1x32xf32>) -> tensor<1x32xf32>
    %next = tensor.insert_slice %vec into %iter[0, 0] [1, 32] [1, 1] : tensor<1x32xf32> into tensor<32x32xf32>
    %next_i = arith.addi %i, %c1 : index
    scf.yield %next, %next_i : tensor<32x32xf32>, index
  }
  // CHECK: hivm.hir.load
  // CHECK-SAME: "hivm.inserted-load"
  // CHECK: scf.while
  // CHECK: hivm.hir.vadd
  %vec_empty = tensor.empty() : tensor<32x32xf32>
  %res = hivm.hir.vadd ins(%while_res#0, %while_res#0 : tensor<32x32xf32>, tensor<32x32xf32>) outs(%vec_empty : tensor<32x32xf32>) -> tensor<32x32xf32>
  hivm.hir.store ins(%res : tensor<32x32xf32>) outs(%out : memref<32x32xf32>)
  return
}

}
// -----

// CHECK-LABEL: @propagate_through_scope_result
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @propagate_through_scope_result(
    %arg0: tensor<32x32xf32>, %out: memref<32x32xf32>, %matrix: tensor<32x32xf32>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %scope_res = scope.scope : () -> tensor<32x32xf32> {
    %empty = tensor.empty() : tensor<32x32xf32>
    %c32 = arith.constant 32 : index
    %true = arith.constant true
    %product = hivm.hir.mmadL1
        ins(%matrix, %matrix, %true, %c32, %c32, %c32 : tensor<32x32xf32>, tensor<32x32xf32>, i1, index, index, index)
        outs(%empty : tensor<32x32xf32>) -> tensor<32x32xf32>
    %fix = hivm.hir.fixpipe {enable_nz2nd} ins(%product : tensor<32x32xf32>) outs(%arg0 : tensor<32x32xf32>) -> tensor<32x32xf32>
    scope.return %fix : tensor<32x32xf32>
  }
  // CHECK: scope.scope
  // CHECK: hivm.hir.load
  // CHECK-SAME: "hivm.inserted-load"
  // CHECK: hivm.hir.vadd
  %vec_empty = tensor.empty() : tensor<32x32xf32>
  %res = hivm.hir.vadd ins(%scope_res, %scope_res : tensor<32x32xf32>, tensor<32x32xf32>) outs(%vec_empty : tensor<32x32xf32>) -> tensor<32x32xf32>
  hivm.hir.store ins(%res : tensor<32x32xf32>) outs(%out : memref<32x32xf32>)
  return
}

}
// -----

// CHECK-LABEL: @propagate_through_tensor_insert_slice
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @propagate_through_tensor_insert_slice(
    %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
    %out: memref<16x16xf16>) attributes { hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE> } {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %cube_empty = tensor.empty() : tensor<16x16xf32>
  %slice = tensor.extract_slice %lhs[0, 0] [1, 16] [1, 1] : tensor<16x16xf16> to tensor<1x16xf16>
  %inserted = tensor.insert_slice %slice into %rhs[0, 0] [1, 16] [1, 1] : tensor<1x16xf16> into tensor<16x16xf16>
  // CHECK: %[[VAL_8:.*]] = tensor.insert_slice
  // CHECK: %[[VAL_11:.*]] = hivm.hir.store ins(%[[VAL_8]] : tensor<16x16xf16>) outs(%[[VAL_10:.*]] : tensor<16x16xf16>) {"hivm.inserted-store"} -> tensor<16x16xf16>
  // CHECK: %[[VAL_13:.*]] = hivm.hir.load ins(%[[VAL_11]] : tensor<16x16xf16>) outs(%[[VAL_12:.*]] : tensor<16x16xf16>) {"hivm.inserted-load"} core_type = <CUBE> -> tensor<16x16xf16>
  // CHECK: %[[VAL_14:.*]] = hivm.hir.mmadL1 ins(%[[VAL_0:.*]], %[[VAL_13]]
  %cube = hivm.hir.mmadL1 ins(%lhs, %inserted, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%cube_empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  %empty = tensor.empty() : tensor<16x16xf16>
  %fix = hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>, enable_nz2nd} ins(%cube : tensor<16x16xf32>) outs(%empty : tensor<16x16xf16>) -> tensor<16x16xf16>
  hivm.hir.store ins(%fix : tensor<16x16xf16>) outs(%out : memref<16x16xf16>)
  return
}

}
// -----

// CHECK-LABEL: @multi_scope_user_propagator
// CHECK:           %[[VAL_15:.*]] = memref.alloc() : memref<16x16xf32>
// CHECK:           %[[VAL_16:.*]] = memref.alloc() : memref<16x16xf32>
// CHECK:           %[[VAL_17:.*]] = memref.subview %[[VAL_15]]
// CHECK:           %[[VAL_18:.*]] = memref.subview %[[VAL_16]]
// CHECK:           hivm.hir.load ins(%[[VAL_14:.*]] : memref<?x?xf32, strided<[16, 1], offset: ?>>) outs(%[[VAL_17]] : memref<?x?xf32, strided<[16, 1]>>) core_type = <CUBE>
// CHECK:           hivm.hir.load ins(%[[VAL_14]] : memref<?x?xf32, strided<[16, 1], offset: ?>>) outs(%[[VAL_18]] : memref<?x?xf32, strided<[16, 1]>>) core_type = <VECTOR>
// CHECK:           %[[VAL_19:.*]] = bufferization.to_tensor %[[VAL_15]] restrict writable : memref<16x16xf32>
// CHECK:           %[[VAL_20:.*]] = bufferization.to_tensor %[[VAL_16]] restrict writable : memref<16x16xf32>
// CHECK:           %[[VAL_21:.*]] = scf.for %[[VAL_22:.*]] = %[[VAL_10:.*]] to %[[VAL_8:.*]] step %[[VAL_9:.*]] iter_args(%[[VAL_23:.*]] = %[[VAL_20]]) -> (tensor<16x16xf32>)
// CHECK:           %[[VAL_27:.*]] = hivm.hir.mmadL1 ins(%[[VAL_19]]
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @multi_scope_user_propagator(%arg0: memref<?xf32>, %arg1: index, %arg2: index, %arg3: index, %arg4: tensor<16x16xf32>, %arg5: memref<16x16xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c16 = arith.constant 16 : index
  %false = arith.constant false
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
  %subview = memref.subview %reinterpret_cast[0, 0] [%arg2, %arg3] [1, 1] : memref<16x16xf32, strided<[16, 1], offset: ?>> to memref<?x?xf32, strided<[16, 1], offset: ?>>
  %alloc = memref.alloc() : memref<16x16xf32>
  %subview_0 = memref.subview %alloc[0, 0] [%arg2, %arg3] [1, 1] : memref<16x16xf32> to memref<?x?xf32, strided<[16, 1]>>
  hivm.hir.load ins(%subview : memref<?x?xf32, strided<[16, 1], offset: ?>>) outs(%subview_0 : memref<?x?xf32, strided<[16, 1]>>) may_implicit_transpose_with_last_axis = false
  %0 = bufferization.to_tensor %alloc restrict writable : memref<16x16xf32>
  %1 = scf.for %arg6 = %c0 to %c2 step %c1 iter_args(%arg7 = %0) -> (tensor<16x16xf32>) {
    %5 = tensor.empty() : tensor<16x16xf32>
    %6 = hivm.hir.vln ins(%arg7 : tensor<16x16xf32>) outs(%5 : tensor<16x16xf32>) -> tensor<16x16xf32>
    scf.yield %6 : tensor<16x16xf32>
  }
  %5 = tensor.empty() : tensor<16x16xf32>
  %6 = hivm.hir.mmadL1 ins(%0, %arg4, %false, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%5 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %7 = tensor.empty() : tensor<16x16xf32>
  %8 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%6 : tensor<16x16xf32>) outs(%7 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %9 = tensor.empty() : tensor<16x16xf32>
  %10 = hivm.hir.vadd ins(%1, %8 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%9 : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%10 : tensor<16x16xf32>) outs(%arg5 : memref<16x16xf32>)
  return
}

}
// -----

// Based on triton_dot_3: scf.if then=vadd (vector), else=batchMmad+fixpipe
// (cube), result consumed by cube batchMmad. Vector branch needs store+cube
// load before yield; cube branch needs cube load after fixpipe.
// CHECK-LABEL: @insert_load_store_scf_if_vector_else_cube
// CHECK-SAME: %[[ARG0:.*]]: tensor<1x16x16xf32>, %[[ARG1:.*]]: tensor<1x16x16xf32>, %[[ARG2:.*]]: tensor<1x16x16xf32>, %[[PRED:.*]]: i1
// CHECK-DAG: %[[VEC_A:.*]] = hivm.hir.load ins(%[[ARG0]] : tensor<1x16x16xf32>) outs(%{{.*}} : tensor<1x16x16xf32>) {"hivm.inserted-load"} core_type = <VECTOR>
// CHECK-DAG: %[[CUBE_A:.*]] = hivm.hir.load ins(%[[ARG0]] : tensor<1x16x16xf32>) outs(%{{.*}} : tensor<1x16x16xf32>) {"hivm.inserted-load"} core_type = <CUBE>
// CHECK-DAG: %[[VEC_B:.*]] = hivm.hir.load ins(%[[ARG1]] : tensor<1x16x16xf32>) outs(%{{.*}} : tensor<1x16x16xf32>) {"hivm.inserted-load"} core_type = <VECTOR>
// CHECK-DAG: %[[CUBE_B:.*]] = hivm.hir.load ins(%[[ARG1]] : tensor<1x16x16xf32>) outs(%{{.*}} : tensor<1x16x16xf32>) {"hivm.inserted-load"} core_type = <CUBE>
// CHECK-DAG: %[[CUBE_C:.*]] = hivm.hir.load ins(%[[ARG2]] : tensor<1x16x16xf32>) outs(%{{.*}} : tensor<1x16x16xf32>) {"hivm.inserted-load"} core_type = <CUBE>
// CHECK: %[[IF_RES:.*]] = scf.if %[[PRED]] -> (tensor<1x16x16xf32>) {
// CHECK:   %[[VADD:.*]] = hivm.hir.vadd ins(%[[VEC_A]], %[[VEC_B]]
// CHECK:   %[[STORE:.*]] = hivm.hir.store ins(%[[VADD]] : tensor<1x16x16xf32>) outs(%{{.*}} : tensor<1x16x16xf32>) {"hivm.inserted-store"}
// CHECK:   %[[THEN_LOAD:.*]] = hivm.hir.load ins(%[[STORE]] : tensor<1x16x16xf32>) outs(%{{.*}} : tensor<1x16x16xf32>) {"hivm.inserted-load"} core_type = <CUBE>
// CHECK:   scf.yield %[[THEN_LOAD]] : tensor<1x16x16xf32>
// CHECK: } else {
// CHECK:   %[[MM:.*]] = hivm.hir.batchMmadL1 {{.*}} ins(%[[CUBE_A]], %[[CUBE_B]]
// CHECK:   %[[FIX:.*]] = hivm.hir.fixpipe {{.*}} ins(%[[MM]]
// CHECK:   %[[ELSE_LOAD:.*]] = hivm.hir.load ins(%[[FIX]] : tensor<1x16x16xf32>) outs(%{{.*}} : tensor<1x16x16xf32>) {"hivm.inserted-load"} core_type = <CUBE>
// CHECK:   scf.yield %[[ELSE_LOAD]] : tensor<1x16x16xf32>
// CHECK: }
// CHECK: hivm.hir.batchMmadL1 {{.*}} ins(%[[IF_RES]], %[[CUBE_C]]
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
func.func @insert_load_store_scf_if_vector_else_cube(
    %arg0: tensor<1x16x16xf32>, %arg1: tensor<1x16x16xf32>,
    %arg2: tensor<1x16x16xf32>, %pred: i1,
    %out: memref<1x16x16xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %empty0 = tensor.empty() : tensor<1x16x16xf32>
  %if_res = scf.if %pred -> (tensor<1x16x16xf32>) {
    %v = hivm.hir.vadd ins(%arg0, %arg1 : tensor<1x16x16xf32>, tensor<1x16x16xf32>) outs(%empty0 : tensor<1x16x16xf32>) -> tensor<1x16x16xf32>
    scf.yield %v : tensor<1x16x16xf32>
  } else {
    %empty1 = tensor.empty() : tensor<1x16x16xf32>
    %mm = hivm.hir.batchMmadL1 {fixpipe_already_inserted = true} ins(%arg0, %arg1, %true, %c16, %c16, %c16 : tensor<1x16x16xf32>, tensor<1x16x16xf32>, i1, index, index, index) outs(%empty1 : tensor<1x16x16xf32>) -> tensor<1x16x16xf32>
    %empty2 = tensor.empty() : tensor<1x16x16xf32>
    %fp = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%mm : tensor<1x16x16xf32>) outs(%empty2 : tensor<1x16x16xf32>) -> tensor<1x16x16xf32>
    scf.yield %fp : tensor<1x16x16xf32>
  }
  %empty3 = tensor.empty() : tensor<1x16x16xf32>
  %res = hivm.hir.batchMmadL1 {fixpipe_already_inserted = true} ins(%if_res, %arg2, %true, %c16, %c16, %c16 : tensor<1x16x16xf32>, tensor<1x16x16xf32>, i1, index, index, index) outs(%empty3 : tensor<1x16x16xf32>) -> tensor<1x16x16xf32>
  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%res : tensor<1x16x16xf32>) outs(%out : memref<1x16x16xf32>)
  return
}

}
// -----

// An L0C accumulator that is carried through nested scf.for/scf.if regions and
// merged with a vector result afterwards: propagation runs per region, so the
// greedy driver must accept loops and conditionals as roots. Only the merged
// value leaves L0C, hence a single fixpipe after the control flow.
// CHECK-LABEL: func.func @mmad_l0c_across_nested_control_flow(
// CHECK: %[[OUTER:.*]] = scf.for {{.*}} iter_args(%[[OUTER_ACC:.*]] = %{{.*}}) -> (tensor<64x16xf32>)
// CHECK: scf.if
// CHECK: scf.for {{.*}} iter_args(%[[INNER_ACC:.*]] = %[[OUTER_ACC]]) -> (tensor<64x16xf32>)
// CHECK: %[[MMAD:.*]] = hivm.hir.mmadL1 {already_set_real_mkn, hivm.remain_in_l0c, normalized_in_L0C} ins(%{{.*}}, %{{.*}}, %true, %c64, %c16, %c16 : tensor<64x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%[[INNER_ACC]] : tensor<64x16xf32>) -> tensor<64x16xf32>
// CHECK: scf.yield %[[MMAD]]
// CHECK: normalized_in_L0C
// CHECK: %[[UB:.*]] = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<64x16xf32>
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, "hivm.inserted-fixpipe"} ins(%[[OUTER]] : tensor<64x16xf32>) outs(%[[UB]] : tensor<64x16xf32>) -> tensor<64x16xf32>
// CHECK: %[[MERGED:.*]] = scf.if
// CHECK: %[[ZERO:.*]] = hivm.hir.vbrc
// CHECK: scf.yield %[[ZERO]]
// CHECK: } else {
// CHECK: scf.yield %[[FIX]]
// CHECK: hivm.hir.vadd ins(%[[MERGED]],
// CHECK-NOT: hivm.hir.fixpipe
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @mmad_l0c_across_nested_control_flow(%arg0: tensor<64x16xf32>, %arg1: tensor<16x16xf32>, %arg2: tensor<64x16xf32>, %arg3: i1, %output: memref<64x16xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c3_i32 = arith.constant 3 : i32
    %true = arith.constant true
    %cst = arith.constant 0.000000e+00 : f32
    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index
    %0 = tensor.empty() : tensor<64x16xf32>
    %1 = scf.for %arg4 = %c0_i32 to %c3_i32 step %c1_i32 iter_args(%arg5 = %0) -> (tensor<64x16xf32>)  : i32 {
      %4 = scf.if %arg3 -> (tensor<64x16xf32>) {
        %5 = scf.for %arg6 = %c0_i32 to %c3_i32 step %c1_i32 iter_args(%arg7 = %arg5) -> (tensor<64x16xf32>)  : i32 {
          %6 = hivm.hir.mmadL1 {already_set_real_mkn, hivm.remain_in_l0c, normalized_in_L0C} ins(%arg0, %arg1, %true, %c64, %c16, %c16 : tensor<64x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%arg7 : tensor<64x16xf32>) -> tensor<64x16xf32>
          scf.yield %6 : tensor<64x16xf32>
        } {hivm.remain_in_l0c = [0 : i32]}
        scf.yield %5 : tensor<64x16xf32>
      } else {
        scf.yield %arg5 : tensor<64x16xf32>
      } {hivm.remain_in_l0c = [0 : i32]}
      scf.yield %4 : tensor<64x16xf32>
    } {hivm.remain_in_l0c = [0 : i32], may_not_exec, normalized_in_L0C = [0 : i32]}
    %2 = scf.if %arg3 -> (tensor<64x16xf32>) {
      %4 = tensor.empty() : tensor<64x16xf32>
      %5 = hivm.hir.vbrc ins(%cst : f32) outs(%4 : tensor<64x16xf32>) -> tensor<64x16xf32>
      scf.yield %5 : tensor<64x16xf32>
    } else {
      scf.yield %1 : tensor<64x16xf32>
    }
    %3 = hivm.hir.vadd ins(%2, %arg2 : tensor<64x16xf32>, tensor<64x16xf32>) outs(%0 : tensor<64x16xf32>) -> tensor<64x16xf32>
    hivm.hir.store ins(%3 : tensor<64x16xf32>) outs(%output : memref<64x16xf32>)
    return
  }
}

// -----
// CHECK-LABEL: func.func @scf_for_vbrc_init_mmad_fixpipe_yield
// CHECK-SAME: %[[INIT:.*]]: tensor<16x16xf32>, %[[RHS:.*]]: tensor<16x16xf32>, %[[OUT:.*]]: memref<16x16xf32>)
module attributes {hacc.target = #hacc.target<"Ascend910_9382">} {
  func.func @scf_for_vbrc_init_mmad_fixpipe_yield(
      %init: tensor<16x16xf32>, %rhs: tensor<16x16xf32>, %out: memref<16x16xf32>)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    // CHECK: %[[INIT_LOAD:.*]] = hivm.hir.load ins(%[[INIT]] : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf32>) {"hivm.inserted-load"} core_type = <CUBE> -> tensor<16x16xf32>
    // CHECK: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[ITER:.*]] = %[[INIT_LOAD]]) -> (tensor<16x16xf32>)
    %loop = scf.for %iv = %c0 to %c2 step %c1 iter_args(%iter = %init)
        -> (tensor<16x16xf32>) {
      // CHECK-DAG: %[[ITER_WS:.*]] = memref_ext.alloc_workspace() : memref<16x16xf32>
      // CHECK-DAG: %[[ITER_WS_TENSOR:.*]] = bufferization.to_tensor %[[ITER_WS]] restrict writable : memref<16x16xf32>
      // CHECK-DAG: %[[ITER_STORE:.*]] = hivm.hir.store ins(%[[ITER]] : tensor<16x16xf32>) outs(%[[ITER_WS_TENSOR]] : tensor<16x16xf32>) {"hivm.inserted-store"} -> tensor<16x16xf32>
      // CHECK-DAG: %[[ITER_VEC_LOAD:.*]] = hivm.hir.load ins(%[[ITER_STORE]] : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf32>) {"hivm.inserted-load"} core_type = <VECTOR> -> tensor<16x16xf32>
      // CHECK: %[[INNER:.*]] = scf.for {{.*}} iter_args(%[[INNER_ITER:.*]] = %[[ITER_VEC_LOAD]]) -> (tensor<16x16xf32>)
      %inner = scf.for %jv = %c0 to %c2 step %c1 iter_args(%inner_iter = %iter)
          -> (tensor<16x16xf32>) {
        %vec_empty = tensor.empty() : tensor<16x16xf32>
        // CHECK: %[[VEC:.*]] = hivm.hir.vexp ins(%[[INNER_ITER]]
        %vec = hivm.hir.vexp ins(%inner_iter : tensor<16x16xf32>)
            outs(%vec_empty : tensor<16x16xf32>) -> tensor<16x16xf32>
        // CHECK: scf.yield %[[VEC]]
        scf.yield %vec : tensor<16x16xf32>
      }
      // CHECK-DAG: %[[INNER_WS:.*]] = memref_ext.alloc_workspace() : memref<16x16xf32>
      // CHECK-DAG: %[[INNER_WS_TENSOR:.*]] = bufferization.to_tensor %[[INNER_WS]] restrict writable : memref<16x16xf32>
      // CHECK-DAG: %[[INNER_STORE:.*]] = hivm.hir.store ins(%[[INNER]] : tensor<16x16xf32>) outs(%[[INNER_WS_TENSOR]] : tensor<16x16xf32>) {"hivm.inserted-store"} -> tensor<16x16xf32>
      // CHECK-DAG: %[[INNER_LOAD:.*]] = hivm.hir.load ins(%[[INNER_STORE]] : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf32>) {"hivm.inserted-load"} core_type = <CUBE> -> tensor<16x16xf32>
      %mmad_empty = tensor.empty() : tensor<16x16xf32>
      // CHECK: %[[MMAD_IN:.*]] = hivm.hir.mmadL1 ins(%[[INNER_LOAD]]
      %mmad = hivm.hir.mmadL1 ins(%inner, %rhs, %true, %c16, %c16, %c16
          : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
          outs(%mmad_empty : tensor<16x16xf32>) -> tensor<16x16xf32>
      %fix_empty = tensor.empty() : tensor<16x16xf32>
      // CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {{.*}} ins(%[[MMAD_IN]]
      %fixed = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
          ins(%mmad : tensor<16x16xf32>) outs(%fix_empty : tensor<16x16xf32>)
          -> tensor<16x16xf32>
      // CHECK: %[[YIELD_LOAD:.*]] = hivm.hir.load ins(%[[FIX]] : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf32>) {"hivm.inserted-load"} core_type = <CUBE> -> tensor<16x16xf32>
      // CHECK: scf.yield %[[YIELD_LOAD]]
      scf.yield %fixed : tensor<16x16xf32>
    }
    %out_empty = tensor.empty() : tensor<16x16xf32>
    // CHECK: %[[MMAD_OUT:.*]] = hivm.hir.mmadL1 ins(%[[LOOP]]
    %result = hivm.hir.mmadL1 ins(%loop, %rhs, %true, %c16, %c16, %c16
        : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%out_empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    // CHECK: hivm.hir.fixpipe {{.*}} ins(%[[MMAD_OUT]] : tensor<16x16xf32>) outs(%[[OUT]] : memref<16x16xf32>)
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%result : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
    return
  }
}

// -----
// CHECK-LABEL: @extract_from_load_to_tensor_for_cube
// CHECK-DAG: bufferization.to_tensor {{.*}} restrict writable : memref<1xi32>
// CHECK-DAG: tensor.extract {{.*}} {"DuplicateTensorExtractForCube::visitedLabel" = 1 : i32} : tensor<1xi32>
// CHECK-DAG: hivm.hir.store ins({{.*}} : tensor<1xi32>) outs({{.*}} : tensor<1xi32>) {"hivm.inserted-store"} -> tensor<1xi32>
// CHECK-DAG: tensor.extract {{.*}} {"DuplicateTensorExtractForCube::newExtractLabel" = 1 : i32, "DuplicateTensorExtractForCube::visitedLabel" = 1 : i32} : tensor<1xi32>
// CHECK-DAG: annotation.mark {{.*}}DuplicateTensorExtractForCube::replacementLabel
// CHECK: hivm.hir.mmadL1
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @extract_from_load_to_tensor_for_cube(%src: memref<1xi32>, %lhs: tensor<8x8xi8>, %rhs: tensor<8x8xi8>, %out: memref<8x8xi32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %c8 = arith.constant 8 : index
    %true = arith.constant true
    %alloc = memref.alloc() : memref<1xi32>
    hivm.hir.load ins(%src : memref<1xi32>) outs(%alloc : memref<1xi32>)
    %tensor = bufferization.to_tensor %alloc restrict writable : memref<1xi32>
    %extracted = tensor.extract %tensor[%c0] : tensor<1xi32>
    %cond = arith.cmpi ne, %extracted, %c0_i32 : i32
    scf.if %cond {
      %empty = tensor.empty() : tensor<8x8xi32>
      %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %true, %c8, %c8, %c8 : tensor<8x8xi8>, tensor<8x8xi8>, i1, index, index, index) outs(%empty : tensor<8x8xi32>) -> tensor<8x8xi32>
      hivm.hir.store ins(%res : tensor<8x8xi32>) outs(%out : memref<8x8xi32>)
    }
    return
  }
}

// -----

// Simplified from a mix countdown loop whose mmad accumulator stays in L0C
// (hivm.remain_in_l0c / normalized_in_L0C) and is later consumed by a vector
// store. Mem-based targets have no direct L0C->UB DMA, so the exit is staged
// through GM: fixpipe L0C->GM, then load GM->UB. The loop-carried value stays
// in L0C.
// CHECK-LABEL: func.func @countdown_while_l0c_to_ub
// CHECK: %[[WHILE:.*]]:2 = scf.while
// CHECK: hivm.hir.mmadL1 {{.*}}normalized_in_L0C
// CHECK: scf.yield
// CHECK: %[[GM:.*]] = tensor.empty() {hivm.address_space = #hivm.address_space<gm>, "hivm.inserted-tensor"} : tensor<16x32xf32>
// CHECK: %[[FIX:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, "hivm.inserted-fixpipe"} ins(%[[WHILE]]#0 : tensor<16x32xf32>) outs(%[[GM]] : tensor<16x32xf32>) -> tensor<16x32xf32>
// CHECK: %[[LOAD:.*]] = hivm.hir.load ins(%[[FIX]] : tensor<16x32xf32>) outs(%{{.*}} : tensor<16x32xf32>) {"hivm.inserted-load"} core_type = <VECTOR> -> tensor<16x32xf32>
// CHECK: scf.if
// CHECK: hivm.hir.vbrc
// CHECK: } else {
// CHECK: scf.yield %[[LOAD]]
// CHECK: hivm.hir.store ins(%{{.*}} : tensor<16x32xf32>) outs(%{{.*}} : memref<16x32xf32>)
module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
  func.func @countdown_while_l0c_to_ub(%arg0: tensor<16x32xf32>, %arg1: tensor<32x32xf32>, %arg2: i32, %arg3: memref<16x32xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "mix"} {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %cst = arith.constant 0.000000e+00 : f32
    %true = arith.constant true
    %0 = tensor.empty() : tensor<16x32xf32>
    %1:2 = scf.while (%arg4 = %0, %arg5 = %arg2) : (tensor<16x32xf32>, i32) -> (tensor<16x32xf32>, i32) {
      %4 = arith.cmpi sgt, %arg5, %c0_i32 : i32
      scf.condition(%4) %arg4, %arg5 : tensor<16x32xf32>, i32
    } do {
    ^bb0(%arg4: tensor<16x32xf32>, %arg5: i32):
      %4 = arith.subi %arg5, %c1_i32 : i32
      %5 = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, hivm.remain_in_l0c, normalized_in_L0C} ins(%arg0, %arg1, %true, %c16, %c32, %c32 : tensor<16x32xf32>, tensor<32x32xf32>, i1, index, index, index) outs(%arg4 : tensor<16x32xf32>) -> tensor<16x32xf32>
      scf.yield %5, %4 : tensor<16x32xf32>, i32
    } attributes {hivm.remain_in_l0c = [0 : i32], may_not_exec, normalized_in_L0C = [0 : i32]}
    %2 = arith.cmpi eq, %arg2, %c0_i32 : i32
    %3 = scf.if %2 -> (tensor<16x32xf32>) {
      %4 = tensor.empty() : tensor<16x32xf32>
      %5 = hivm.hir.vbrc ins(%cst : f32) outs(%4 : tensor<16x32xf32>) -> tensor<16x32xf32>
      scf.yield %5 : tensor<16x32xf32>
    } else {
      scf.yield %1#0 : tensor<16x32xf32>
    } {fallback_not_exec}
    hivm.hir.store ins(%3 : tensor<16x32xf32>) outs(%arg3 : memref<16x32xf32>)
    return
  }
}

// -----

// The three cases below cover AddConvertLayoutUBToL1<scf::ForOp>, which must
// decide whether an `ExtractedLoadOrStore` loop found by traceDefOps yields a
// vector-produced value. It answers that by indexing the loop's scf.yield, so
// it needs the yield operand that corresponds to the value the trace started
// from. That value is only a result of the loop itself in the simplest shape;
// traceDefOps also looks through scf.if, scf.for and scope.scope results and
// through loop iter_arg block arguments, and in those shapes the result number
// of the traced value does not index this loop's yield. Each case below is one
// such shape, and each aborts on `Index < this->size()` or on
// `cast<Ty>() argument of incompatible type!` without the accompanying fix.
//
// The B operand and the accumulator come from `bufferization.to_tensor` of
// real memref arguments rather than from `tensor.empty()`, so the operands
// have genuine producers for this pass's propagation to walk; the A operand
// is the subject of each case.

// A preload CUBE scope exports the loop's tensor as scope result #1 while the
// loop has a single result, so result number 1 would index a 1-operand yield.
// Checks that the exported UB tensor still gets converted to the NZ fractal
// layout before the cube reads it, and that the dead i32 scope result is
// dropped.
// CHECK-LABEL: @convert_layout_scope_result_index_mismatch
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
func.func @convert_layout_scope_result_index_mismatch(
    %arg0: memref<?xf16>, %bmem: memref<16x16xf32>, %input: memref<16x16xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, mix_mode = "mix"} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %i0 = arith.constant 0 : i32
  %false = arith.constant 0 : i1
  %accmem = memref.alloc() : memref<16x16xf32>
  %acc = bufferization.to_tensor %accmem restrict writable : memref<16x16xf32>
  %init = bufferization.to_tensor %input restrict writable : memref<16x16xf32>
  %rhs = bufferization.to_tensor %bmem restrict writable : memref<16x16xf32>
  // Only the live tensor result survives; the unused i32 is eliminated.
  // CHECK: scope.scope : () -> tensor<16x16xf32>
  // CHECK: hivm.hir.vadd
  // CHECK: {ExtractedLoadOrStore}
  // CHECK: scope.return
  %scope:2 = scope.scope : () -> (i32, tensor<16x16xf32>) {
    %outer = scf.for %i = %c0 to %c16 step %c1 iter_args(%it = %init) -> (tensor<16x16xf32>) {
    %sl = tensor.extract_slice %it[0, 0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<1x16xf32>
    %e = tensor.empty() : tensor<1x16xf32>
    %v = hivm.hir.vadd ins(%sl, %sl : tensor<1x16xf32>, tensor<1x16xf32>) outs(%e : tensor<1x16xf32>) -> tensor<1x16xf32>
    %ins = tensor.insert_slice %v into %it[0, 0] [1, 16] [1, 1] : tensor<1x16xf32> into tensor<16x16xf32>
    scf.yield %ins : tensor<16x16xf32>
    } {ExtractedLoadOrStore}
    scope.return %i0, %outer : i32, tensor<16x16xf32>
  } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
  // The scope result is converted to NZ and mmadL1 reads the converted value.
  // CHECK: hivm.hir.vtranspose
  // CHECK: %[[NZ:.*]] = hivm.hir.copy
  // CHECK-SAME: "hivm.inserted-copy"
  // CHECK-SAME: -> tensor<2x1x16x8xf32>
  // CHECK: hivm.hir.mmadL1 ins(%[[NZ]],
  %mmad = hivm.hir.mmadL1 ins(%scope#1, %rhs, %false, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
  // CHECK: hivm.hir.fixpipe
  %dst = memref.reinterpret_cast %arg0 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1], offset: 0>>
  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>, pre_relu = #hivm.fixpipe_pre_relu_mode<NO_RELU>} ins(%mmad : tensor<16x16xf32>) outs(%dst : memref<16x16xf16, strided<[16, 1], offset: 0>>)
  return
}
}

// -----

// Same mismatch through an scf.if result, a boundary the tracer has always
// crossed, so this case also covers the crash as it exists before the scope
// support is added. Here the operand keeps its ND shape and only the staging
// copy into cbuf is inserted.
// CHECK-LABEL: @convert_layout_if_result_index_mismatch
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
func.func @convert_layout_if_result_index_mismatch(
    %arg0: memref<?xf16>, %pred: i1, %bmem: memref<16x16xf32>, %input: memref<16x16xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, mix_mode = "mix"} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %i0 = arith.constant 0 : i32
  %false = arith.constant 0 : i1
  %accmem = memref.alloc() : memref<16x16xf32>
  %acc = bufferization.to_tensor %accmem restrict writable : memref<16x16xf32>
  %init = bufferization.to_tensor %input restrict writable : memref<16x16xf32>
  %rhs = bufferization.to_tensor %bmem restrict writable : memref<16x16xf32>
  // CHECK: scf.if
  // CHECK: hivm.hir.vadd
  // CHECK: {ExtractedLoadOrStore}
  // CHECK: hivm.hir.copy
  // CHECK-SAME: "hivm.inserted-copy"
  %if:2 = scf.if %pred -> (i32, tensor<16x16xf32>) {
    %outer = scf.for %i = %c0 to %c16 step %c1 iter_args(%it = %init) -> (tensor<16x16xf32>) {
    %sl = tensor.extract_slice %it[0, 0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<1x16xf32>
    %e = tensor.empty() : tensor<1x16xf32>
    %v = hivm.hir.vadd ins(%sl, %sl : tensor<1x16xf32>, tensor<1x16xf32>) outs(%e : tensor<1x16xf32>) -> tensor<1x16xf32>
    %ins = tensor.insert_slice %v into %it[0, 0] [1, 16] [1, 1] : tensor<1x16xf32> into tensor<16x16xf32>
    scf.yield %ins : tensor<16x16xf32>
    } {ExtractedLoadOrStore}
    scf.yield %i0, %outer : i32, tensor<16x16xf32>
  } else {
    scf.yield %i0, %init : i32, tensor<16x16xf32>
  }
  // CHECK: hivm.hir.mmadL1
  %mmad = hivm.hir.mmadL1 ins(%if#1, %rhs, %false, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
  // CHECK: hivm.hir.fixpipe
  %dst = memref.reinterpret_cast %arg0 to offset: [0], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1], offset: 0>>
  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>, pre_relu = #hivm.fixpipe_pre_relu_mode<NO_RELU>} ins(%mmad : tensor<16x16xf32>) outs(%dst : memref<16x16xf16, strided<[16, 1], offset: 0>>)
  return
}
}

// -----

// mmadL1's A operand is a loop iter_arg, so the traced value is a
// BlockArgument and not an OpResult at all, while traceDefOps still reaches
// the `ExtractedLoadOrStore` loop through the iter init. Casting it to
// OpResult aborts outright. Checks that the conversion is still inserted
// inside the consuming loop.
// CHECK-LABEL: @convert_layout_loop_iter_arg_is_not_op_result
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
func.func @convert_layout_loop_iter_arg_is_not_op_result(
    %out: memref<16x16xf32>, %bmem: memref<16x16xf32>, %input: memref<16x16xf32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, hivm.part_of_mix, mix_mode = "mix"} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %false = arith.constant 0 : i1
  %accmem = memref.alloc() : memref<16x16xf32>
  %acc = bufferization.to_tensor %accmem restrict writable : memref<16x16xf32>
  %init = bufferization.to_tensor %input restrict writable : memref<16x16xf32>
  %rhs = bufferization.to_tensor %bmem restrict writable : memref<16x16xf32>
  // CHECK: hivm.hir.vadd
  // CHECK: {ExtractedLoadOrStore}
  %els = scf.for %i = %c0 to %c16 step %c1 iter_args(%it = %init) -> (tensor<16x16xf32>) {
    %sl = tensor.extract_slice %it[0, 0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<1x16xf32>
    %e = tensor.empty() : tensor<1x16xf32>
    %v = hivm.hir.vadd ins(%sl, %sl : tensor<1x16xf32>, tensor<1x16xf32>) outs(%e : tensor<1x16xf32>) -> tensor<1x16xf32>
    %ins = tensor.insert_slice %v into %it[0, 0] [1, 16] [1, 1] : tensor<1x16xf32> into tensor<16x16xf32>
    scf.yield %ins : tensor<16x16xf32>
  } {ExtractedLoadOrStore}
  // The iter_arg feeding mmadL1 is converted inside the consuming loop.
  // CHECK: scf.for
  // CHECK: hivm.hir.vtranspose
  // CHECK: %[[NZ:.*]] = hivm.hir.copy
  // CHECK-SAME: "hivm.inserted-copy"
  // CHECK-SAME: -> tensor<2x1x16x8xf32>
  // CHECK: hivm.hir.mmadL1 ins(%[[NZ]],
  %res = scf.for %j = %c0 to %c16 step %c1 iter_args(%carry = %els) -> (tensor<16x16xf32>) {
    %m = hivm.hir.mmadL1 ins(%carry, %rhs, %false, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
    scf.yield %m : tensor<16x16xf32>
  }
  // CHECK: hivm.hir.store
  hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
  return
}
}

// -----

// A5 fixpipe can write directly to GM. Its destination is a GM argument,
// and the following load can read the fixpipe result directly from GM.
// CHECK-LABEL: func.func @fixpipe_gm_destination_and_load(
// CHECK-SAME:    %{{[^:]+}}: tensor<16x16xf32>, %[[GM:[^:]+]]: tensor<16x16xf32>, %[[OUT:[^:]+]]: memref<16x16xf32>
// CHECK:         %[[FIX:.*]] = hivm.hir.fixpipe {{.*}} outs(%[[GM]] : tensor<16x16xf32>)
// CHECK:         %[[LOADED:.*]] = hivm.hir.load ins(%[[FIX]] : tensor<16x16xf32>)
// CHECK:         %[[SQUARED:.*]] = hivm.hir.vmul ins(%[[LOADED]], %[[LOADED]] :
// CHECK:         hivm.hir.store ins(%[[SQUARED]] : tensor<16x16xf32>) outs(%[[OUT]] : memref<16x16xf32>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @fixpipe_gm_destination_and_load(%matrix: tensor<16x16xf32>, %gm: tensor<16x16xf32>, %out: memref<16x16xf32>)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    %acc = tensor.empty() : tensor<1x1x16x16xf32>
    %product = hivm.hir.mmadL1
        ins(%matrix, %matrix, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%acc : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
    %fix = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
        ins(%product : tensor<1x1x16x16xf32>) outs(%gm : tensor<16x16xf32>) -> tensor<16x16xf32>
    %dst = tensor.empty() : tensor<16x16xf32>
    %loaded = hivm.hir.load ins(%fix : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) -> tensor<16x16xf32>
    %squared = hivm.hir.vmul ins(%loaded, %loaded : tensor<16x16xf32>, tensor<16x16xf32>)
        outs(%dst : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%squared : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
    return
  }
}
