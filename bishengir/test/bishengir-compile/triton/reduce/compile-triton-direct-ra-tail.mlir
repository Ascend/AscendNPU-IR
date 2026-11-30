// REQUIRES: hivmc
// RUN: bishengir-compile %s --target=Ascend950PR_9579 \
// RUN:   --enable-hfusion-compile=true --enable-hivm-compile=true \
// RUN:   --enable-triton-kernel-compile=true --enable-tree-reduce=true \
// RUN:   --enable-flatten=false --vf-fusion-mode=all-op --mlir-disable-threading \
// RUN:   --mlir-print-ir-before=outline-vector-function -o %t.o > %t.log 2>&1
// RUN: FileCheck %s --implicit-check-not='scf.if {{.*}} -> (vector<' < %t.log
// RUN: test -s %t.o

// Both the sum and the multiply read the input, so the RA tree uses scratch.
// For R=70 the first radix-16 fold has two ranges of rows with different
// numbers of already folded leaves.
// CHECK-LABEL: IR Dump Before OutlineVectorFunction
// CHECK-LABEL: func.func @direct_buffered(
// CHECK: %[[TAIL:[^ ]+]] = scf.for {{.*}} = %c0 to %c6 step %c1 iter_args({{.*}}) -> (tensor<64x64xf32>)
// CHECK: %[[FIRST:[^ ]+]] = scf.for {{.*}} = %c0 to %c2 step %c1 iter_args(%{{[^ ]+}} = %[[TAIL]]) -> (tensor<64x64xf32>)
// CHECK: scf.for {{.*}} = %c2 to %c4 step %c1 iter_args(%{{[^ ]+}} = %[[FIRST]]) -> (tensor<64x64xf32>)

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @direct_buffered(%x: memref<3x70x64xf32>, %out: memref<3x64xf32>,
                             %other: memref<3x70x64xf32>,
                             %nx: i32, %ny: i32, %nz: i32,
                             %ix: i32, %iy: i32, %iz: i32)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>,
                  global_kernel = "local"} {
    %buffer = memref.alloc() : memref<3x70x64xf32>
    memref.copy %x, %buffer : memref<3x70x64xf32> to memref<3x70x64xf32>
    %data = bufferization.to_tensor %buffer restrict writable : memref<3x70x64xf32>
    %zero = arith.constant 0.0 : f32
    %seed = tensor.empty() : tensor<3x64xf32>
    %init = linalg.fill ins(%zero : f32) outs(%seed : tensor<3x64xf32>)
        -> tensor<3x64xf32>
    %sum = linalg.reduce ins(%data : tensor<3x70x64xf32>)
        outs(%init : tensor<3x64xf32>) dimensions = [1]
      (%row: f32, %acc: f32) {
        %next = arith.addf %acc, %row : f32
        linalg.yield %next : f32
      }
    bufferization.materialize_in_destination %sum in writable %out
        : (tensor<3x64xf32>, memref<3x64xf32>) -> ()
    %dst = tensor.empty() : tensor<3x70x64xf32>
    %square = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
        ins(%data, %data : tensor<3x70x64xf32>, tensor<3x70x64xf32>)
        outs(%dst : tensor<3x70x64xf32>) -> tensor<3x70x64xf32>
    bufferization.materialize_in_destination %square in writable %other
        : (tensor<3x70x64xf32>, memref<3x70x64xf32>) -> ()
    return
  }
}
