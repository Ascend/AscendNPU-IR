// REQUIRES: hivmc
// UNSUPPORTED: bishengir_published
// RUN: bishengir-compile %s --target=Ascend910B3 \
// RUN:   --enable-lir-compile=false \
// RUN:   --enable-auto-multi-buffer=True \
// RUN:   --enable-auto-bind-sub-block=True \
// RUN:   --enable-optimized-metaop=True \
// RUN:   --enable-hivm-inject-barrier-all-sync=True \
// RUN:   --enable-auto-blockify-loop \
// RUN:   --enable-hfusion-compile=true \
// RUN:   --enable-hivm-compile=true \
// RUN:   --enable-triton-kernel-compile=true \
// RUN:   --enable-tuning-mode=True \
// RUN:   --enable-vf-merge-level=1 \
// RUN:   -o %t

module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
  func.func @dot_mask_3_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg5: i32, %arg6: i32,%arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %cst = arith.constant 0xFF800000 : f32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<1x1x12xf32>
    %1 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<1x1x12xf32>) -> tensor<1x1x12xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%0 : tensor<1x1x12xf32>) -> tensor<1x1x12xf32>
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [1, 1, 135], strides: [135, 135, 1] : memref<?xf16> to memref<1x1x135xf16, strided<[135, 135, 1]>>
    %alloc = memref.alloc() : memref<1x1x135xf16>
    memref.copy %reinterpret_cast, %alloc : memref<1x1x135xf16, strided<[135, 135, 1]>> to memref<1x1x135xf16>
    %3 = bufferization.to_tensor %alloc restrict writable : memref<1x1x135xf16>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [1, 135, 12], strides: [1620, 12, 1] : memref<?xf16> to memref<1x135x12xf16, strided<[1620, 12, 1]>>
    %alloc_2 = memref.alloc() : memref<1x135x12xf16>
    memref.copy %reinterpret_cast_1, %alloc_2 : memref<1x135x12xf16, strided<[1620, 12, 1]>> to memref<1x135x12xf16>
    %4 = bufferization.to_tensor %alloc_2 restrict writable : memref<1x135x12xf16>
    %5 = linalg.batch_matmul {input_precision = "ieee"} ins(%3, %4 : tensor<1x1x135xf16>, tensor<1x135x12xf16>) outs(%1 : tensor<1x1x12xf32>) -> tensor<1x1x12xf32>
    %extracted_slice = tensor.extract_slice %5[0, 0, 0] [1, 1, 10] [1, 1, 1] : tensor<1x1x12xf32> to tensor<1x1x10xf32>
    %inserted_slice = tensor.insert_slice %extracted_slice into %2[0, 0, 0] [1, 1, 10] [1, 1, 1] : tensor<1x1x10xf32> into tensor<1x1x12xf32>
    %6 = math.exp %inserted_slice : tensor<1x1x12xf32>
    %extracted_slice_3 = tensor.extract_slice %6[0, 0, 0] [1, 1, 10] [1, 1, 1] : tensor<1x1x12xf32> to tensor<1x1x10xf32>
    %inserted_slice_4 = tensor.insert_slice %extracted_slice_3 into %1[0, 0, 0] [1, 1, 10] [1, 1, 1] : tensor<1x1x10xf32> into tensor<1x1x12xf32>
    %reinterpret_cast_5 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [1, 1, 12], strides: [12, 12, 1] : memref<?xf32> to memref<1x1x12xf32, strided<[12, 12, 1]>>
    bufferization.materialize_in_destination %inserted_slice_4 in writable %reinterpret_cast_5 : (tensor<1x1x12xf32>, memref<1x1x12xf32, strided<[12, 12, 1]>>) -> ()
    return
  }
}
