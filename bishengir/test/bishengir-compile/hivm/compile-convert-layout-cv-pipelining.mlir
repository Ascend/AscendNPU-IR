// REQUIRES: hivmc
// UNSUPPORTED: bishengir_published
// RUN: bishengir-compile %s --target=Ascend950 \
// RUN:   --enable-auto-multi-buffer=True --enable-preload=True \
// RUN:   --enable-auto-bind-sub-block=True --enable-optimized-metaop=True \
// RUN:   --custom-aic-number=28 --custom-aiv-number=56 --disable-ffts \
// RUN:   --limit-auto-multi-buffer-of-local-buffer=no-limit \
// RUN:   --enable-auto-blockify-loop --enable-hfusion-compile=true \
// RUN:   --enable-triton-kernel-compile=true --enable-tuning-mode=True \
// RUN:   --enable-vf-merge-level=1 -o %t

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @convert_layout_cv_pipelining(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg6: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %cst = arith.constant 0xFF800000 : f32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %empty = tensor.empty() : tensor<64x64xf32>
    %zero_tile = linalg.fill ins(%cst_0 : f32) outs(%empty : tensor<64x64xf32>) -> tensor<64x64xf32>
    %row = tensor.empty() : tensor<64xf32>
    %zero_row = linalg.fill ins(%cst_0 : f32) outs(%row : tensor<64xf32>) -> tensor<64xf32>
    %neg_inf = linalg.fill ins(%cst : f32) outs(%row : tensor<64xf32>) -> tensor<64xf32>
    %q = memref.reinterpret_cast %arg2 to offset: [0], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32, strided<[64, 1]>>
    %q_alloc = memref.alloc() : memref<64x64xf32>
    memref.copy %q, %q_alloc : memref<64x64xf32, strided<[64, 1]>> to memref<64x64xf32>
    %q_tensor = bufferization.to_tensor %q_alloc restrict writable : memref<64x64xf32>
    %k = memref.reinterpret_cast %arg3 to offset: [0], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32, strided<[64, 1]>>
    %k_alloc = memref.alloc() : memref<64x64xf32>
    memref.copy %k, %k_alloc : memref<64x64xf32, strided<[64, 1]>> to memref<64x64xf32>
    %k_tensor = bufferization.to_tensor %k_alloc restrict writable : memref<64x64xf32>
    %scores = linalg.matmul {indexing_maps = [#map, #map1, #map2], input_precision = "ieee"} ins(%q_tensor, %k_tensor : tensor<64x64xf32>, tensor<64x64xf32>) outs(%zero_tile : tensor<64x64xf32>) -> tensor<64x64xf32>
    %row_max = linalg.reduce ins(%scores : tensor<64x64xf32>) outs(%neg_inf : tensor<64xf32>) dimensions = [0]
      (%in: f32, %init: f32) {
        %max = arith.maxnumf %in, %init : f32
        linalg.yield %max : f32
      }
    %broadcast_max = linalg.broadcast ins(%row_max : tensor<64xf32>) outs(%empty : tensor<64x64xf32>) dimensions = [0]
    %shifted = arith.subf %scores, %broadcast_max : tensor<64x64xf32>
    %probs = math.exp %shifted : tensor<64x64xf32>
    %row_sum = linalg.reduce ins(%probs : tensor<64x64xf32>) outs(%zero_row : tensor<64xf32>) dimensions = [0]
      (%in: f32, %init: f32) {
        %sum = arith.addf %in, %init : f32
        linalg.yield %sum : f32
      }
    %v = memref.reinterpret_cast %arg4 to offset: [0], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32, strided<[64, 1]>>
    %v_alloc = memref.alloc() : memref<64x64xf32>
    memref.copy %v, %v_alloc : memref<64x64xf32, strided<[64, 1]>> to memref<64x64xf32>
    %v_tensor = bufferization.to_tensor %v_alloc restrict writable : memref<64x64xf32>
    %transposed = linalg.transpose ins(%probs : tensor<64x64xf32>) outs(%empty : tensor<64x64xf32>) permutation = [1, 0]
    %acc = linalg.matmul {indexing_maps = [#map, #map1, #map2], input_precision = "ieee"} ins(%transposed, %v_tensor : tensor<64x64xf32>, tensor<64x64xf32>) outs(%zero_tile : tensor<64x64xf32>) -> tensor<64x64xf32>
    %broadcast_sum = linalg.broadcast ins(%row_sum : tensor<64xf32>) outs(%empty : tensor<64x64xf32>) dimensions = [1]
    %norm = arith.divf %acc, %broadcast_sum : tensor<64x64xf32>
    %log_sum = math.log %row_sum : tensor<64xf32>
    %lse = arith.addf %row_max, %log_sum : tensor<64xf32>
    %lse_view = memref.reinterpret_cast %arg6 to offset: [0], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32, strided<[1]>>
    bufferization.materialize_in_destination %lse in writable %lse_view : (tensor<64xf32>, memref<64xf32, strided<[1]>>) -> ()
    %out = memref.reinterpret_cast %arg5 to offset: [0], sizes: [64, 64], strides: [64, 1] : memref<?xf32> to memref<64x64xf32, strided<[64, 1]>>
    bufferization.materialize_in_destination %norm in writable %out : (tensor<64x64xf32>, memref<64x64xf32, strided<[64, 1]>>) -> ()
    return
  }
}
