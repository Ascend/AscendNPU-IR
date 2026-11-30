// REQUIRES: hivmc
// UNSUPPORTED: bishengir_published
// RUN: bishengir-compile %s --target=Ascend910B3 \
// RUN:   --enable-lir-compile=false \
// RUN:   --enable-auto-multi-buffer=True \
// RUN:   --enable-auto-bind-sub-block=True \
// RUN:   --enable-optimized-metaop=True \
// RUN:   --enable-auto-blockify-loop \
// RUN:   --enable-hfusion-compile=true \
// RUN:   --enable-hivm-compile=true \
// RUN:   --enable-triton-kernel-compile=true \
// RUN:   -o %t

module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
    func.func @triton_dot_3(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
        %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [0], sizes: [1, 1011, 1], strides: [1011, 1, 1] : memref<?xbf16> to memref<1x1011x1xbf16, strided<[1011, 1, 1]>>
        %alloc = memref.alloc() : memref<1x1011x1xbf16>
        memref.copy %reinterpret_cast, %alloc : memref<1x1011x1xbf16, strided<[1011, 1, 1]>> to memref<1x1011x1xbf16>
        %0 = bufferization.to_tensor %alloc restrict writable : memref<1x1011x1xbf16>
        %reinterpret_cast_0 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [1, 1, 1], strides: [1, 1, 1] : memref<?xbf16> to memref<1x1x1xbf16, strided<[1, 1, 1]>>
        %alloc_1 = memref.alloc() : memref<1x1x1xbf16>
        memref.copy %reinterpret_cast_0, %alloc_1 : memref<1x1x1xbf16, strided<[1, 1, 1]>> to memref<1x1x1xbf16>
        %1 = bufferization.to_tensor %alloc_1 restrict writable : memref<1x1x1xbf16>
        %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [1, 1011, 1], strides: [1011, 1, 1] : memref<?xf32> to memref<1x1011x1xf32, strided<[1011, 1, 1]>>
        %alloc_3 = memref.alloc() : memref<1x1011x1xf32>
        memref.copy %reinterpret_cast_2, %alloc_3 : memref<1x1011x1xf32, strided<[1011, 1, 1]>> to memref<1x1011x1xf32>
        %2 = bufferization.to_tensor %alloc_3 restrict writable : memref<1x1011x1xf32>
        %3 = linalg.batch_matmul {input_precision = "ieee"} ins(%0, %1 : tensor<1x1011x1xbf16>, tensor<1x1x1xbf16>) outs(%2 : tensor<1x1011x1xf32>) -> tensor<1x1011x1xf32>
        %reinterpret_cast_4 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [1, 1011, 1], strides: [1011, 1, 1] : memref<?xf32> to memref<1x1011x1xf32, strided<[1011, 1, 1]>>
        bufferization.materialize_in_destination %3 in writable %reinterpret_cast_4 : (tensor<1x1011x1xf32>, memref<1x1011x1xf32, strided<[1011, 1, 1]>>) -> ()
        return
    }
}
