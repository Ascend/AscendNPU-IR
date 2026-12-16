// RUN: bishengir-compile %s --target=Ascend950 --custom-aic-number=28 --custom-aiv-number=56 \
// RUN:   --enable-preload=true --enable-hfusion-compile --enable-triton-kernel-compile --disable-ffts \
// RUN:   --only-run-hivm-pipeline --mlir-print-ir-after=hivm-reposition-preload-work -o %t 2> %t.log
// RUN: FileCheck %s < %t.log

// The first matmul keeps its result in L0C, so there is no intervening fixpipe.
// Hoist the L1 preparation chain immediately after the flat outer product's
// buffer view. The second matmul reads the copy and accumulates into the first result.
// CHECK-LABEL: IR Dump After RepositionPreloadWork
// CHECK-LABEL: func.func @preload_matmul_input(
// CHECK: %[[OUTER:.*]] = hivm.hir.vmul
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[OUTER]]
// CHECK: hivm.hir.copy ins(%[[FLAT]] : {{.*}}) outs(%[[SRC_BUF:[^ ]+]] :
// CHECK: %[[SRC:.*]] = bufferization.to_tensor %[[SRC_BUF]] {{.*}} : memref<16x256xf16>
// CHECK-NEXT: %[[EXPANDED:.*]] = tensor.expand_shape %[[SRC]]
// CHECK-NEXT: %[[TRANSPOSED:.*]] = hivm.hir.vtranspose ins(%[[EXPANDED]] :
// CHECK-NEXT: %[[PACKED:.*]] = tensor.expand_shape %[[TRANSPOSED]]
// CHECK-NEXT: %[[L1:.*]] = memref.alloc() : memref<16x1x16x16xf16, #hivm.address_space<cbuf>>
// CHECK-NEXT: annotation.mark %[[L1]]
// CHECK-NEXT: %[[LHS:.*]] = bufferization.to_tensor %[[L1]]
// CHECK-NEXT: hivm.hir.copy ins(%[[PACKED]] : {{.*}}) outs(%[[L1]] : {{.*}}) {"hivm.inserted-copy"}
// CHECK: %[[FIRST:.*]] = hivm.hir.mmadL1
// CHECK: {{.*}} = hivm.hir.mmadL1 {{.*}}ins(%[[LHS]], {{.*}}) outs(%[[FIRST]] :

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @preload_matmul_input(%lock: memref<?xi8>, %workspace: memref<?xi8>,
      %keys: memref<16x16xf16>, %grad1: memref<16x32xf32>, %grad2: memref<256x32xf32>,
      %out: memref<16x32xf32>, %gx: i32, %gy: i32, %gz: i32, %px: i32, %py: i32, %pz: i32)
      attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64,
                  global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %key_buf = memref.alloc() : memref<16x16xf16>
    memref.copy %keys, %key_buf : memref<16x16xf16> to memref<16x16xf16>
    %key = bufferization.to_tensor %key_buf restrict writable : memref<16x16xf16>
    %dh1_buf = memref.alloc() : memref<16x32xf32>
    memref.copy %grad1, %dh1_buf : memref<16x32xf32> to memref<16x32xf32>
    %dh1 = bufferization.to_tensor %dh1_buf restrict writable : memref<16x32xf32>
    %dh2_buf = memref.alloc() : memref<256x32xf32>
    memref.copy %grad2, %dh2_buf : memref<256x32xf32> to memref<256x32xf32>
    %dh2 = bufferization.to_tensor %dh2_buf restrict writable : memref<256x32xf32>

    %tile = tensor.empty() : tensor<16x16x16xf16>
    %lhs = linalg.broadcast ins(%key : tensor<16x16xf16>) outs(%tile : tensor<16x16x16xf16>) dimensions = [2]
    %rhs = linalg.broadcast ins(%key : tensor<16x16xf16>) outs(%tile : tensor<16x16x16xf16>) dimensions = [1]
    %outer = arith.mulf %lhs, %rhs : tensor<16x16x16xf16>
    %shape = arith.constant dense<[16, 256]> : tensor<2xi64>
    %flat = tensor.reshape %outer(%shape) : (tensor<16x16x16xf16>, tensor<2xi64>) -> tensor<16x256xf16>
    %flat_buf = memref.alloc() : memref<16x256xf16>
    bufferization.materialize_in_destination %flat in writable %flat_buf : (tensor<16x256xf16>, memref<16x256xf16>) -> ()
    %flat_view = bufferization.to_tensor %flat_buf restrict writable : memref<16x256xf16>

    %zero = arith.constant dense<0.0> : tensor<16x32xf32>
    %b1 = arith.truncf %dh1 : tensor<16x32xf32> to tensor<16x32xf16>
    %first = linalg.matmul ins(%key, %b1 : tensor<16x16xf16>, tensor<16x32xf16>)
        outs(%zero : tensor<16x32xf32>) -> tensor<16x32xf32>
    %b2 = arith.truncf %dh2 : tensor<256x32xf32> to tensor<256x32xf16>
    %second = linalg.matmul ins(%flat_view, %b2 : tensor<16x256xf16>, tensor<256x32xf16>)
        outs(%first : tensor<16x32xf32>) -> tensor<16x32xf32>
    bufferization.materialize_in_destination %second in writable %out : (tensor<16x32xf32>, memref<16x32xf32>) -> ()
    return
  }
}
