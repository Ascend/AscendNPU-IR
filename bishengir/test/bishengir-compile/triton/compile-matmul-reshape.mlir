// REQUIRES: hivmc
// RUN: bishengir-compile %s --target=Ascend950 --enable-auto-multi-buffer=True \
// RUN:   --enable-auto-bind-sub-block=True --enable-optimized-metaop=True \
// RUN:   --custom-aic-number=28 --custom-aiv-number=56 --disable-ffts \
// RUN:   --limit-auto-multi-buffer-of-local-buffer=no-limit \
// RUN:   --enable-hfusion-compile=true --enable-triton-kernel-compile=true \
// RUN:   --only-run-hivm-pipeline -o %t
// RUN: FileCheck %s --implicit-check-not=vcvtff.f322f16 < %t

// Moving the reshape ahead of the cube-to-vector transfer broke PlanMemory.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @matmul_reshape(%lock: memref<?xi8>, %workspace: memref<?xi8>,
      %lhs: memref<32x32xf32>, %rhs: memref<32x32xf32>, %out: memref<1024xi32>,
      %gx: i32, %gy: i32, %gz: i32, %px: i32, %py: i32, %pz: i32)
      attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64,
                  global_kernel = "local", mix_mode = "mix", parallel_mode = "mix_simd_simt"} {
    %shape = arith.constant dense<1024> : tensor<1xi64>
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<32x32xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<32x32xf32>) -> tensor<32x32xf32>
    %a = bufferization.to_tensor %lhs restrict : memref<32x32xf32>
    %b = bufferization.to_tensor %rhs restrict : memref<32x32xf32>
    %acc = linalg.matmul {input_precision = "ieee"} ins(%a, %b : tensor<32x32xf32>, tensor<32x32xf32>)
        outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
    %flat = tensor.reshape %acc(%shape) : (tensor<32x32xf32>, tensor<1xi64>) -> tensor<1024xf32>
    %cast = arith.fptosi %flat : tensor<1024xf32> to tensor<1024xi32>
    bufferization.materialize_in_destination %cast in writable %out : (tensor<1024xi32>, memref<1024xi32>) -> ()
    return
  }

  // The FP32 accumulator is converted to FP16 on the direct write to GM.
  // CHECK-LABEL: llvm.func @matmul_expand_cast(
  // CHECK: llvm.call @fixpipe_nz2nd_float_to_half_4d_to_2d_gm(
  func.func @matmul_expand_cast(%lock: memref<?xi8>, %workspace: memref<?xi8>,
      %lhs: memref<64x128xf16>, %rhs: memref<128x64xf16>, %out: memref<64x64x1xf16>,
      %gx: i32, %gy: i32, %gz: i32, %px: i32, %py: i32, %pz: i32)
      attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64,
                  global_kernel = "local", mix_mode = "mix", parallel_mode = "mix_simd_simt"} {
    %shape = arith.constant dense<[64, 64, 1]> : tensor<3xi64>
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<64x64xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<64x64xf32>) -> tensor<64x64xf32>
    %a = bufferization.to_tensor %lhs restrict : memref<64x128xf16>
    %b = bufferization.to_tensor %rhs restrict : memref<128x64xf16>
    %acc = linalg.matmul {input_precision = "ieee"} ins(%a, %b : tensor<64x128xf16>, tensor<128x64xf16>)
        outs(%init : tensor<64x64xf32>) -> tensor<64x64xf32>
    %view = tensor.reshape %acc(%shape) : (tensor<64x64xf32>, tensor<3xi64>) -> tensor<64x64x1xf32>
    %cast = arith.truncf %view : tensor<64x64x1xf32> to tensor<64x64x1xf16>
    bufferization.materialize_in_destination %cast in writable %out : (tensor<64x64x1xf16>, memref<64x64x1xf16>) -> ()
    return
  }
}
