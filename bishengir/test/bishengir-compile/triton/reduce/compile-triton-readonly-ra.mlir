// REQUIRES: hivmc
// RUN: bishengir-compile %s --target=Ascend950PR_9579 \
// RUN:   --enable-hfusion-compile=true --enable-hivm-compile=true \
// RUN:   --enable-triton-kernel-compile=true \
// RUN:   --enable-tree-reduce=true --vf-fusion-mode=all-op \
// RUN:   --mlir-disable-threading --mlir-print-ir-before=outline-vector-function \
// RUN:   --mlir-print-ir-after=tensor-copy-insertion -o %t.o > %t.log 2>&1
// RUN: FileCheck %s < %t.log
// RUN: test -s %t.o

// An exclusive but read-only to_tensor must not be selected as in-place RA
// storage. A full argument copy would allocate another 128 KiB before the VF
// call. Use the 2x64 f32 fold partials instead.
// CHECK-LABEL: IR Dump Before OutlineVectorFunction
// CHECK: tensor.empty() : tensor<2x64xf32>
// CHECK-LABEL: IR Dump After TensorCopyInsertion
// CHECK-NOT: bufferization.alloc_tensor() copy({{.*}}) : tensor<8x32x128xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @batch_ra(%x: memref<8x32x128xf32>, %out: memref<8x128xf32>,
                      %y: memref<2x64xf32>, %other_out: memref<2x64xf32>,
                      %nx: i32, %ny: i32, %nz: i32, %ix: i32, %iy: i32, %iz: i32)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, global_kernel = "local"} {
    %local = memref.alloc() : memref<8x32x128xf32>
    memref.copy %x, %local : memref<8x32x128xf32> to memref<8x32x128xf32>
    %data = bufferization.to_tensor %local restrict : memref<8x32x128xf32>
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<8x128xf32>
    %seed = linalg.fill ins(%zero : f32) outs(%empty : tensor<8x128xf32>) -> tensor<8x128xf32>
    %sum = linalg.reduce ins(%data : tensor<8x32x128xf32>) outs(%seed : tensor<8x128xf32>) dimensions = [1]
      (%value: f32, %acc: f32) {
      %next = arith.addf %value, %acc : f32
      linalg.yield %next : f32
    }
    bufferization.materialize_in_destination %sum in writable %out : (tensor<8x128xf32>, memref<8x128xf32>) -> ()

    // A live non-reduction output keeps the driver on new RA rather than the
    // reduce-only TreeReduceV2 path.
    %other = memref.alloc() : memref<2x64xf32>
    memref.copy %y, %other : memref<2x64xf32> to memref<2x64xf32>
    %ty = bufferization.to_tensor %other restrict writable : memref<2x64xf32>
    %dst = tensor.empty() : tensor<2x64xf32>
    %mul = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
        ins(%ty, %ty : tensor<2x64xf32>, tensor<2x64xf32>)
        outs(%dst : tensor<2x64xf32>) -> tensor<2x64xf32>
    bufferization.materialize_in_destination %mul in writable %other_out : (tensor<2x64xf32>, memref<2x64xf32>) -> ()
    return
  }
}
