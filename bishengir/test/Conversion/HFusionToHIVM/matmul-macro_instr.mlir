// RUN: bishengir-opt -convert-hfusion-to-hivm="mm-map-mode=macro_instr" -canonicalize %s -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @test_matmul_with_scope_matmul_limited_in_cube
// CHECK-SAME:    (%arg0: memref<16x16xf32>)
// CHECK-DAG: %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG: %[[FALSE:.+]] = arith.constant false
// CHECK: scope.scope : () -> ()
// CHECK: %[[OUT:.+]] = bufferization.to_tensor %arg0 restrict writable : memref<16x16xf32>
// CHECK: %[[ALLOC_A:.+]] = memref.alloc() : memref<16x16xf16>
// CHECK: %[[A:.+]] = bufferization.to_tensor %[[ALLOC_A]] restrict writable : memref<16x16xf16>
// CHECK: %[[ALLOC_B:.+]] = memref.alloc() : memref<16x16xf16>
// CHECK: %[[B:.+]] = bufferization.to_tensor %[[ALLOC_B]] restrict writable : memref<16x16xf16>
// CHECK: %[[RET:.+]] = hivm.hir.mmadL1 ins(%[[A]], %[[B]], %[[FALSE]], %[[C0]], %[[C0]], %[[C0]] : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%[[OUT]] : tensor<16x16xf32>) -> tensor<16x16xf32>
// CHECK: %[[CAST:.+]] = memref.cast %arg0 : memref<16x16xf32> to memref<16x16xf32, strided<[16, 1]>>
// CHECK: bufferization.materialize_in_destination %[[RET]] in writable %[[CAST]] : (tensor<16x16xf32>, memref<16x16xf32, strided<[16, 1]>>) -> ()
// CHECK: scope.return
// CHECK: } {hivm.matmul_limited_in_cube, hivm.tcore_type = #hivm.tcore_type<CUBE>}
// CHECK: return
func.func @test_matmul_with_scope_matmul_limited_in_cube(%arg1: memref<16x16xf32>){
  scope.scope : () -> () {
    %cst = arith.constant 0.000000e+00 : f32
    %mc = bufferization.to_tensor %arg1 restrict writable : memref<16x16xf32>
    %ma = memref.alloc() : memref<16x16xf16>
    %ma_tensor = bufferization.to_tensor %ma restrict writable : memref<16x16xf16>
    %mb = memref.alloc() : memref<16x16xf16>
    %mb_tensor = bufferization.to_tensor %mb restrict writable : memref<16x16xf16>
    %ret = linalg.matmul ins(%ma_tensor, %mb_tensor : tensor<16x16xf16>, tensor<16x16xf16>) outs(%mc : tensor<16x16xf32>) -> tensor<16x16xf32>
    %subview_104 = memref.subview %arg1[0, 0][16, 16][1, 1] : memref<16x16xf32> to memref<16x16xf32, strided<[16, 1], offset: 0>>
    bufferization.materialize_in_destination %ret in writable %subview_104 : (tensor<16x16xf32>, memref<16x16xf32, strided<[16, 1], offset: 0>>) -> ()
    scope.return
  } {hivm.tcore_type = #hivm.tcore_type<CUBE>, hivm.matmul_limited_in_cube}
  return
}

// -----
// Infer packed i4 mode directly from the input element types.
// CHECK-LABEL: func.func @test_packed_i4
// CHECK-SAME: %[[A:[^:]+]]: tensor<16x64xi4>, %[[B:[^:]+]]: tensor<64x64xi4>, %[[C:[^:]+]]: tensor<16x64xi32>
// CHECK: %[[RET:.+]] = hivm.hir.mmadL1 {enable_I4} ins(%[[A]], %[[B]],
// CHECK-SAME: : tensor<16x64xi4>, tensor<64x64xi4>, i1, index, index, index) outs(%[[C]] : tensor<16x64xi32>) -> tensor<16x64xi32>
// CHECK-NOT: annotation.mark
// CHECK: return %[[RET]] : tensor<16x64xi32>
module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @test_packed_i4(%a: tensor<16x64xi4>, %b: tensor<64x64xi4>,
                            %c: tensor<16x64xi32>) -> tensor<16x64xi32> {
    %d = linalg.matmul ins(%a, %b : tensor<16x64xi4>, tensor<64x64xi4>)
                       outs(%c : tensor<16x64xi32>) -> tensor<16x64xi32>
    return %d : tensor<16x64xi32>
  }
}

// -----
// Ordinary i8 matmul must not acquire the i4 flag.
// CHECK-LABEL: func.func @test_plain_i8
// CHECK-SAME: %[[A:[^:]+]]: tensor<16x64xi8>, %[[B:[^:]+]]: tensor<64x64xi8>, %[[C:[^:]+]]: tensor<16x64xi32>
// CHECK-NOT: enable_I4
// CHECK: %[[RET:.+]] = hivm.hir.mmadL1 ins(%[[A]], %[[B]],
// CHECK-SAME: : tensor<16x64xi8>, tensor<64x64xi8>, i1, index, index, index) outs(%[[C]] : tensor<16x64xi32>) -> tensor<16x64xi32>
// CHECK-NOT: enable_I4
// CHECK: return %[[RET]] : tensor<16x64xi32>
module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @test_plain_i8(%a: tensor<16x64xi8>, %b: tensor<64x64xi8>,
                           %c: tensor<16x64xi32>) -> tensor<16x64xi32> {
    %d = linalg.matmul ins(%a, %b : tensor<16x64xi8>, tensor<64x64xi8>)
                       outs(%c : tensor<16x64xi32>) -> tensor<16x64xi32>
    return %d : tensor<16x64xi32>
  }
}
