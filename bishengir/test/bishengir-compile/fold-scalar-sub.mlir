// The published build fails later, when the device bitcode is unavailable;
// this test only checks the IR the pass emits before that stage.
// RUN: (bishengir-compile %s --target=Ascend950PR_9579 --enable-hfusion-compile=true \
// RUN:   --enable-triton-kernel-compile=true --enable-lir-compile=false \
// RUN:   --fold-scalar-sub=true \
// RUN:   --mlir-print-ir-after=ave-replace-with-vector-scalar \
// RUN:   -o %t.on.ll 2>&1 || true) > %t.on.log
// RUN: (bishengir-compile %s --target=Ascend950PR_9579 --enable-hfusion-compile=true \
// RUN:   --enable-triton-kernel-compile=true --enable-lir-compile=false \
// RUN:   --fold-scalar-sub=false \
// RUN:   --mlir-print-ir-after=ave-replace-with-vector-scalar \
// RUN:   -o %t.off.ll 2>&1 || true) > %t.off.log
// RUN: (bishengir-compile %s --target=Ascend950PR_9579 --enable-hfusion-compile=true \
// RUN:   --enable-triton-kernel-compile=true --enable-lir-compile=false \
// RUN:   --mlir-print-ir-after=ave-replace-with-vector-scalar \
// RUN:   -o %t.default.ll 2>&1 || true) > %t.default.log
// RUN: FileCheck %s --check-prefix=ON --input-file=%t.on.log
// RUN: FileCheck %s --check-prefix=OFF --input-file=%t.off.log
// RUN: FileCheck %s --check-prefix=OFF --input-file=%t.default.log
//
// `out = x - c` with a run-time scalar, in the shape Triton hands to the
// compiler. The block of 1024 elements is a loop over chunks of 64 and the
// broadcast of the scalar sits before that loop.
//
// Off by default. With --fold-scalar-sub=true the negation is built where the
// broadcast is, outside the loop, and the loop body adds the negated scalar.
//
// ON-LABEL: func.func @sub_scalar_outlined_vf_1(
// ON: %[[NEG:.*]] = arith.subi %{{.*}}, %{{.*}} : i32
// ON-NEXT: scf.for
// ON: ave.hir.vadds %{{.*}}, %[[NEG]], %{{.*}} : vector<64xi32>, i32, vector<64xi1>
// ON-NOT: ave.hir.vsub
//
// With --fold-scalar-sub=false, and without the option, the broadcast and the
// vector-vector subtract stay.
//
// OFF-LABEL: func.func @sub_scalar_outlined_vf_1(
// OFF: ave.hir.scalar_broadcast %{{.*}} : i32 -> vector<64xi32>
// OFF-NEXT: scf.for
// OFF: ave.hir.vsub %{{.*}}, %{{.*}}, %{{.*}} : vector<64xi32>, vector<64xi1>
// OFF-NOT: ave.hir.vadds
// OFF-NOT: arith.subi %{{.*}}, %{{.*}} : i32

module {
  func.func @sub_scalar(%sync: memref<?xi8>, %workspace: memref<?xi8>,
      %x: memref<?xi32> {tt.tensor_kind = 0 : i32},
      %out: memref<?xi32> {tt.tensor_kind = 1 : i32},
      %n: i32, %c: i32,
      %gridX: i32, %gridY: i32, %gridZ: i32,
      %programIdX: i32, %programIdY: i32, %programIdZ: i32)
      attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c0_i32 = arith.constant 0 : i32
    %c1024 = arith.constant 1024 : index
    %c1024_i32 = arith.constant 1024 : i32
    %blockOffset = arith.muli %programIdX, %c1024_i32 : i32
    %offset = arith.index_cast %blockOffset : i32 to index
    %xTile = memref.reinterpret_cast %x to offset: [%offset], sizes: [1024], strides: [1]
      : memref<?xi32> to memref<1024xi32, strided<[1], offset: ?>>
    %tile = memref.alloc() : memref<1024xi32>
    %blockEnd = arith.addi %offset, %c1024 : index
    %nIdx = arith.index_cast %n : i32 to index
    %end = arith.maxsi %offset, %nIdx : index
    %clampedEnd = arith.minsi %blockEnd, %end : index
    %len = arith.subi %clampedEnd, %offset : index
    %isTail = arith.cmpi slt, %len, %c1024 : index
    scf.if %isTail {
      linalg.fill ins(%c0_i32 : i32) outs(%tile : memref<1024xi32>)
    } {hivm.unlikely_condition}
    %xPart = memref.subview %xTile[0] [%len] [1]
      : memref<1024xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>
    %tilePart = memref.subview %tile[0] [%len] [1]
      : memref<1024xi32> to memref<?xi32, strided<[1]>>
    memref.copy %xPart, %tilePart
      : memref<?xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1]>>
    %xTensor = bufferization.to_tensor %tile restrict writable : memref<1024xi32>
    %empty = tensor.empty() : tensor<1024xi32>
    %scalarTile = linalg.fill ins(%c : i32) outs(%empty : tensor<1024xi32>) -> tensor<1024xi32>
    %diff = arith.subi %xTensor, %scalarTile : tensor<1024xi32>
    %outTile = memref.reinterpret_cast %out to offset: [%offset], sizes: [1024], strides: [1]
      : memref<?xi32> to memref<1024xi32, strided<[1], offset: ?>>
    %diffPart = tensor.extract_slice %diff[0] [%len] [1]
      : tensor<1024xi32> to tensor<?xi32>
    %outPart = memref.subview %outTile[0] [%len] [1]
      : memref<1024xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %diffPart in writable %outPart
      : (tensor<?xi32>, memref<?xi32, strided<[1], offset: ?>>) -> ()
    return
  }
}
