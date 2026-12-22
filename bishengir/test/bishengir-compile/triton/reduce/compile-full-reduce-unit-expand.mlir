// UNSUPPORTED: bishengir_published
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-hfusion-compile=true --enable-triton-kernel-compile=true --enable-auto-multi-buffer=true --enable-auto-bind-sub-block=true --disable-ffts --limit-auto-multi-buffer-of-local-buffer=no-limit --enable-auto-blockify-loop --enable-vf-merge-level=1 --enable-lir-compile=false -o %t

// Lifting the scalar-result expand prevents fusion with the multiply/cast
// producer, overflowing UB (372 KiB required, 248 KiB available).
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">, ssbuffer.insertionOptimization} {
  func.func @triton_mul_sum3d(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi8> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xi8> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xi8> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<63488> : tensor<1xi64>
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [32, 31, 64], strides: [1984, 64, 1] : memref<?xi8> to memref<32x31x64xi8, strided<[1984, 64, 1]>>
    %alloc = memref.alloc() : memref<32x31x64xi8>
    memref.copy %reinterpret_cast, %alloc : memref<32x31x64xi8, strided<[1984, 64, 1]>> to memref<32x31x64xi8>
    %0 = bufferization.to_tensor %alloc restrict writable : memref<32x31x64xi8>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [32, 31, 64], strides: [1984, 64, 1] : memref<?xi8> to memref<32x31x64xi8, strided<[1984, 64, 1]>>
    %alloc_1 = memref.alloc() : memref<32x31x64xi8>
    memref.copy %reinterpret_cast_0, %alloc_1 : memref<32x31x64xi8, strided<[1984, 64, 1]>> to memref<32x31x64xi8>
    %1 = bufferization.to_tensor %alloc_1 restrict writable : memref<32x31x64xi8>
    %2 = arith.muli %0, %1 : tensor<32x31x64xi8>
    %3 = arith.extsi %2 : tensor<32x31x64xi8> to tensor<32x31x64xi32>
    %reshape = tensor.reshape %3(%cst) : (tensor<32x31x64xi32>, tensor<1xi64>) -> tensor<63488xi32>
    %4 = bufferization.alloc_tensor() : tensor<i32>
    %5 = linalg.fill ins(%c0_i32 : i32) outs(%4 : tensor<i32>) -> tensor<i32>
    %reduced = linalg.reduce ins(%reshape : tensor<63488xi32>) outs(%5 : tensor<i32>) dimensions = [0]
      (%in: i32, %init: i32) {
        %8 = arith.addi %in, %init : i32
        linalg.yield %8 : i32
      }
    %extracted = tensor.extract %reduced[] : tensor<i32>
    %6 = arith.trunci %extracted : i32 to i8
    %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1]>>
    %7 = tensor.empty() : tensor<1xi8>
    %inserted = tensor.insert %6 into %7[%c0] : tensor<1xi8>
    bufferization.materialize_in_destination %inserted in writable %reinterpret_cast_2 : (tensor<1xi8>, memref<1xi8, strided<[1]>>) -> ()
    return
  }
}
