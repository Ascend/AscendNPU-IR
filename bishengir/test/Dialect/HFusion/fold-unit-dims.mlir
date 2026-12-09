// RUN: bishengir-opt -hfusion-fold-unit-dims -cse -canonicalize -split-input-file %s | FileCheck %s

// -----

// CHECK-LABEL: triton_ldst_and_totensor_01
// CHECK: memref.alloc() : memref<5x50x2xi16>
// CHECK: memref.copy
// CHECK-SAME: memref<5x50x2xi16, strided<[100, 2, 1]>> to memref<5x50x2xi16>
// CHECK: bufferization.to_tensor
// CHECK-SAME: memref<5x50x2xi16>
// CHECK: bufferization.materialize_in_destination
// CHECK-SAME: (tensor<5x50x2xi32>, memref<5x50x2xi32, strided<[100, 2, 1]>>)
func.func @triton_ldst_and_totensor_01(%arg2: memref<?xi16>, %arg3: memref<?xi32>) {
  %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [5, 50, 2, 1], strides: [100, 2, 1, 1] : memref<?xi16> to memref<5x50x2x1xi16, strided<[100, 2, 1, 1]>>
  %alloc = memref.alloc() : memref<5x50x2x1xi16>
  memref.copy %reinterpret_cast, %alloc : memref<5x50x2x1xi16, strided<[100, 2, 1, 1]>> to memref<5x50x2x1xi16>
  %3 = bufferization.to_tensor %alloc restrict writable : memref<5x50x2x1xi16>
  %4 = arith.extsi %3 : tensor<5x50x2x1xi16> to tensor<5x50x2x1xi32>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [5, 50, 2, 1], strides: [100, 2, 1, 1] : memref<?xi32> to memref<5x50x2x1xi32, strided<[100, 2, 1, 1]>>
  bufferization.materialize_in_destination %4 in writable %reinterpret_cast_0 : (tensor<5x50x2x1xi32>, memref<5x50x2x1xi32, strided<[100, 2, 1, 1]>>) -> ()
  return
}

// -----

// CHECK-LABEL: triton_ldst_and_totensor_02
// CHECK: memref.alloc() : memref<5xf32>
// CHECK: memref.subview
// CHECK-SAME: memref<5xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
// CHECK: memref.copy
// CHECK-SAME: memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
// CHECK: bufferization.materialize_in_destination
// CHECK-SAME: tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>
func.func @triton_ldst_and_totensor_02(%arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: index, %arg9: index) {
  %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%arg9], sizes: [1, 5], strides: [5, 1] : memref<?xf32> to memref<1x5xf32, strided<[5, 1], offset: ?>>
  %alloc = memref.alloc() : memref<1x5xf32>
  %subview = memref.subview %reinterpret_cast[0, 0] [1, %arg5] [1, 1] : memref<1x5xf32, strided<[5, 1], offset: ?>> to memref<1x?xf32, strided<[5, 1], offset: ?>>
  %subview_0 = memref.subview %alloc[0, 0] [1, %arg5] [1, 1] : memref<1x5xf32> to memref<1x?xf32, strided<[5, 1]>>
  memref.copy %subview, %subview_0 : memref<1x?xf32, strided<[5, 1], offset: ?>> to memref<1x?xf32, strided<[5, 1]>>
  %11 = bufferization.to_tensor %alloc restrict writable : memref<1x5xf32>
  %reinterpret_cast_1 = memref.reinterpret_cast %arg3 to offset: [%arg9], sizes: [1, 5], strides: [5, 1] : memref<?xf32> to memref<1x5xf32, strided<[5, 1], offset: ?>>
  %alloc_2 = memref.alloc() : memref<1x5xf32>
  %subview_3 = memref.subview %reinterpret_cast_1[0, 0] [1, %arg5] [1, 1] : memref<1x5xf32, strided<[5, 1], offset: ?>> to memref<1x?xf32, strided<[5, 1], offset: ?>>
  %subview_4 = memref.subview %alloc_2[0, 0] [1, %arg5] [1, 1] : memref<1x5xf32> to memref<1x?xf32, strided<[5, 1]>>
  memref.copy %subview_3, %subview_4 : memref<1x?xf32, strided<[5, 1], offset: ?>> to memref<1x?xf32, strided<[5, 1]>>
  %12 = bufferization.to_tensor %alloc_2 restrict writable : memref<1x5xf32>
  %13 = arith.addf %11, %12 : tensor<1x5xf32>
  %reinterpret_cast_5 = memref.reinterpret_cast %arg4 to offset: [%arg5], sizes: [1, 5], strides: [5, 1] : memref<?xf32> to memref<1x5xf32, strided<[5, 1], offset: ?>>
  %extracted_slice = tensor.extract_slice %13[0, 0] [1, %arg5] [1, 1] : tensor<1x5xf32> to tensor<1x?xf32>
  %subview_6 = memref.subview %reinterpret_cast_5[0, 0] [1, %arg5] [1, 1] : memref<1x5xf32, strided<[5, 1], offset: ?>> to memref<1x?xf32, strided<[5, 1], offset: ?>>
  bufferization.materialize_in_destination %extracted_slice in writable %subview_6 : (tensor<1x?xf32>, memref<1x?xf32, strided<[5, 1], offset: ?>>) -> ()
  return
}

// -----

// CHECK-LABEL: triton_ldst_and_totensor_03
// CHECK: memref.alloc() : memref<1xf32>
// CHECK: memref.copy
// CHECK-SAME: memref<1xf32, strided<[1], offset: ?>> to memref<1xf32>
// CHECK: bufferization.to_tensor
// CHECK-SAME: restrict writable : memref<1xf32>
// CHECK: memref.reinterpret_cast
// CHECK-SAME: memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
// CHECK: memref.copy
// CHECK-SAME: memref<1xf32, strided<[1], offset: ?>> to memref<1xf32>
// CHECK: bufferization.materialize_in_destination
// CHECK-SAME: tensor<1xf32>, memref<1xf32, strided<[1], offset: ?>>
func.func @triton_ldst_and_totensor_03(%arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg8: i32) {
  %0 = arith.index_cast %arg8 : i32 to index
  %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%0], sizes: [1, 1], strides: [1, 1] : memref<?xf32> to memref<1x1xf32, strided<[1, 1], offset: ?>>
  %alloc = memref.alloc() : memref<1x1xf32>
  memref.copy %reinterpret_cast, %alloc : memref<1x1xf32, strided<[1, 1], offset: ?>> to memref<1x1xf32>
  %1 = bufferization.to_tensor %alloc restrict writable : memref<1x1xf32>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [%0], sizes: [1, 1], strides: [1, 1] : memref<?xf32> to memref<1x1xf32, strided<[1, 1], offset: ?>>
  %alloc_1 = memref.alloc() : memref<1x1xf32>
  memref.copy %reinterpret_cast_0, %alloc_1 : memref<1x1xf32, strided<[1, 1], offset: ?>> to memref<1x1xf32>
  %2 = bufferization.to_tensor %alloc_1 restrict writable : memref<1x1xf32>
  %3 = math.absf %2 : tensor<1x1xf32>
  %4 = arith.addf %1, %3 : tensor<1x1xf32>
  %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [%0], sizes: [1, 1], strides: [1, 1] : memref<?xf32> to memref<1x1xf32, strided<[1, 1], offset: ?>>
  bufferization.materialize_in_destination %4 in writable %reinterpret_cast_2 : (tensor<1x1xf32>, memref<1x1xf32, strided<[1, 1], offset: ?>>) -> ()
  return
}

// -----

// CHECK-LABEL: triton_ldst_and_totensor_04
// CHECK: %[[BUF:.*]] = memref.reinterpret_cast {{.*}} sizes: [341, 2], strides: [2, 1]
// CHECK: %[[EXTRACT:.*]] = tensor.extract_slice %{{.*}}[0, 0, 0] [1, %{{.*}}, 1] [1, 1, 2] : tensor<1x341x2xf32> to tensor<?xf32>
// CHECK: %[[SUBVIEW:.*]] = memref.subview %[[BUF]][0, 0] [%{{.*}}, 1] [1, 1] : memref<341x2xf32, strided<[2, 1]>> to memref<?xf32, strided<[2]>>
// CHECK: bufferization.materialize_in_destination %[[EXTRACT]] in writable %[[SUBVIEW]]
func.func @triton_ldst_and_totensor_04(%arg0: tensor<1x341x2xf32>, %arg1: memref<?xf32>, %arg2: index, %arg3: index) {
  %extracted_slice = tensor.extract_slice %arg0[0, 0, 0] [1, %arg2, 1] [1, 1, 2] : tensor<1x341x2xf32> to tensor<1x?xf32>
  %reinterpret_cast_1 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [1, 341, 2], strides: [682, 2, 1] : memref<?xf32> to memref<1x341x2xf32, strided<[682, 2, 1]>>
  %subview_3 = memref.subview %reinterpret_cast_1[0, 0, 0] [1, %arg3, 1] [1, 1, 1] : memref<1x341x2xf32, strided<[682, 2, 1]>> to memref<1x?xf32, strided<[682, 2]>>
  bufferization.materialize_in_destination %extracted_slice in writable %subview_3 : (tensor<1x?xf32>, memref<1x?xf32, strided<[682, 2]>>) -> ()
  return
}

// -----

// CHECK-LABEL: triton_ldst_and_totensor_05
// CHECK: %[[CST1:.*]] = arith.constant 1 : index
// CHECK: %[[VAL8:.*]] = arith.minsi %[[VAL6:.*]], %[[CST1]] : index
// CHECK: %[[CAST:.*]] = memref.reinterpret_cast %[[ARG0:.*]] to offset: [%[[OFFSET2:.*]]], sizes: [8], strides: [1] : memref<?xf32> to memref<8xf32, strided<[1], offset: ?>>
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<8xf32>
// CHECK: %[[VAL10:.*]] = arith.muli %[[VAL8]], %[[VAL9:.*]] : index
// CHECK: %[[SUBVIEW:.*]] = memref.subview %[[CAST]][0] [%[[VAL10]]] [1] : memref<8xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
// CHECK: %[[SUBVIEW0:.*]] = memref.subview %[[ALLOC]][0] [%[[VAL10]]] [1] : memref<8xf32> to memref<?xf32, strided<[1]>>
// CHECK: memref.copy %[[SUBVIEW]], %[[SUBVIEW0]] : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
// CHECK: %[[TENSOR11:.*]] = bufferization.to_tensor %[[ALLOC]] restrict writable : memref<8xf32>
// CHECK: %[[CAST1:.*]] = memref.reinterpret_cast %[[ARG1:.*]] to offset: [%[[OFFSET2]]], sizes: [8], strides: [1] : memref<?xf32> to memref<8xf32, strided<[1], offset: ?>>
// CHECK: %[[SLICE:.*]] = tensor.extract_slice %[[TENSOR11]][0] [%[[VAL10]]] [1] : tensor<8xf32> to tensor<?xf32>
// CHECK: %[[SUBVIEW2:.*]] = memref.subview %[[CAST1]][0] [%[[VAL10]]] [1] : memref<8xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
// CHECK: bufferization.materialize_in_destination %[[SLICE]] in writable %[[SUBVIEW2]] : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
func.func @triton_ldst_and_totensor_05(%arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: i32, %arg9: i32) {
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %c0 = arith.constant 0 : index
  %c8_i32 = arith.constant 8 : i32
  %c1_i32 = arith.constant 1 : i32
  %0 = arith.cmpi slt, %arg9, %c1_i32 : i32
  %1 = arith.muli %arg9, %c8_i32 : i32
  %2 = arith.index_cast %1 : i32 to index
  %3 = arith.index_cast %arg5 : i32 to index
  %4 = arith.maxsi %3, %c0 : index
  %5 = arith.minsi %4, %c8 : index
  %6 = arith.index_castui %0 : i1 to index
  %7 = arith.muli %6, %c8 : index
  %8 = arith.minsi %6, %c1 : index
  %9 = arith.minsi %5, %7 : index
  %reinterpret_cast_1 = memref.reinterpret_cast %arg3 to offset: [%2], sizes: [1, 8], strides: [8, 1] : memref<?xf32> to memref<1x8xf32, strided<[8, 1], offset: ?>>
  %alloc_2 = memref.alloc() : memref<1x8xf32>
  %subview_3 = memref.subview %reinterpret_cast_1[0, 0] [%8, %9] [1, 1] : memref<1x8xf32, strided<[8, 1], offset: ?>> to memref<?x?xf32, strided<[8, 1], offset: ?>>
  %subview_4 = memref.subview %alloc_2[0, 0] [%8, %9] [1, 1] : memref<1x8xf32> to memref<?x?xf32, strided<[8, 1]>>
  memref.copy %subview_3, %subview_4 : memref<?x?xf32, strided<[8, 1], offset: ?>> to memref<?x?xf32, strided<[8, 1]>>
  %16 = bufferization.to_tensor %alloc_2 restrict writable : memref<1x8xf32>
  %reinterpret_cast_5 = memref.reinterpret_cast %arg4 to offset: [%2], sizes: [1, 8], strides: [8, 1] : memref<?xf32> to memref<1x8xf32, strided<[8, 1], offset: ?>>
  %extracted_slice = tensor.extract_slice %16[0, 0] [%8, %9] [1, 1] : tensor<1x8xf32> to tensor<?x?xf32>
  %subview_6 = memref.subview %reinterpret_cast_5[0, 0] [%8, %9] [1, 1] : memref<1x8xf32, strided<[8, 1], offset: ?>> to memref<?x?xf32, strided<[8, 1], offset: ?>>
  bufferization.materialize_in_destination %extracted_slice in writable %subview_6 : (tensor<?x?xf32>, memref<?x?xf32, strided<[8, 1], offset: ?>>) -> ()
  return
}

// -----

// CHECK-LABEL: triton_ldst_and_totensor_06
// CHECK: %[[CST1:.*]] = arith.constant 1 : index
// CHECK: %[[VAL0:.*]] = arith.minsi %[[ARG2:.*]], %[[CST1]] : index
// CHECK: %[[VAL1:.*]] = arith.minsi %[[ARG3:.*]], %[[ARG4:.*]] : index
// CHECK: %[[CAST:.*]] = memref.reinterpret_cast %[[ARG0:.*]] to offset: [%[[ARG1:.*]]], sizes: [2, 10, 64], strides: [640, 64, 1] : memref<?xf32> to memref<2x10x64xf32, strided<[640, 64, 1], offset: ?>>
// CHECK: %[[VAL2:.*]] = arith.muli %[[VAL0]], %[[VAL1]] : index
// CHECK: %[[VAL3:.*]] = arith.muli %[[VAL2]], %[[VAL0]] : index
// CHECK: %[[SUBVIEW:.*]] = memref.subview %[[CAST]][0, 0, 0] [%[[VAL3]], 10, 64] [1, 1, 1] : memref<2x10x64xf32, strided<[640, 64, 1], offset: ?>> to memref<?x10x64xf32, strided<[640, 64, 1], offset: ?>>
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x10x64xf32>
// CHECK: %[[SUBVIEW0:.*]] = memref.subview %[[ALLOC]][0, 0, 0] [%[[VAL3]], 10, 64] [1, 1, 1] : memref<2x10x64xf32> to memref<?x10x64xf32, strided<[640, 64, 1]>>
// CHECK: memref.copy %[[SUBVIEW]], %[[SUBVIEW0]] : memref<?x10x64xf32, strided<[640, 64, 1], offset: ?>> to memref<?x10x64xf32, strided<[640, 64, 1]>>
func.func @triton_ldst_and_totensor_06(%arg2: memref<?xf32>, %15: index, %19: index, %20: index, %25: index) {
  %c1 = arith.constant 1 : index
  %26 = arith.minsi %19, %c1 : index
  %27 = arith.minsi %20, %25 : index
  %alloc = memref.alloc() : memref<1x2x1x10x64xf32>
  %reinterpret_cast_1 = memref.reinterpret_cast %arg2 to offset: [%15], sizes: [1, 2, 1, 10, 64], strides: [1280, 640, 640, 64, 1] : memref<?xf32> to memref<1x2x1x10x64xf32, strided<[1280, 640, 640, 64, 1], offset: ?>>
  %subview = memref.subview %reinterpret_cast_1[0, 0, 0, 0, 0] [%26, %27, %26, 10, 64] [1, 1, 1, 1, 1] : memref<1x2x1x10x64xf32, strided<[1280, 640, 640, 64, 1], offset: ?>> to memref<?x?x?x10x64xf32, strided<[1280, 640, 640, 64, 1], offset: ?>>
  %subview_3 = memref.subview %alloc[0, 0, 0, 0, 0] [%26, %27, %26, 10, 64] [1, 1, 1, 1, 1] : memref<1x2x1x10x64xf32> to memref<?x?x?x10x64xf32, strided<[1280, 640, 640, 64, 1]>>
  memref.copy %subview, %subview_3 : memref<?x?x?x10x64xf32, strided<[1280, 640, 640, 64, 1], offset: ?>> to memref<?x?x?x10x64xf32, strided<[1280, 640, 640, 64, 1]>>
  return
}

// -----

// CHECK-LABEL: triton_ldst_and_totensor_07
// CHECK: %[[CST1:.*]] = arith.constant 1 : index
// CHECK: %[[VAL0:.*]] = arith.minsi %[[ARG2:.*]], %[[CST1]] : index
// CHECK: %[[VAL1:.*]] = arith.minsi %[[ARG3:.*]], %[[ARG4:.*]] : index
// CHECK: %[[CAST:.*]] = memref.reinterpret_cast %[[ARG0:.*]] to offset: [%[[ARG1:.*]]], sizes: [2, 10, 64], strides: [640, 64, 1] : memref<?xf32> to memref<2x10x64xf32, strided<[640, 64, 1], offset: ?>>
// CHECK: %[[VAL2:.*]] = arith.muli %[[VAL0]], %[[VAL1]] : index
// CHECK: %[[SUBVIEW:.*]] = memref.subview %[[CAST]][0, 0, 0] [%[[VAL2]], 10, 64] [1, 1, 1] : memref<2x10x64xf32, strided<[640, 64, 1], offset: ?>> to memref<?x10x64xf32, strided<[640, 64, 1], offset: ?>>
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x10x64xf32>
// CHECK: %[[SUBVIEW0:.*]] = memref.subview %[[ALLOC]][0, 0, 0] [%[[VAL2]], 10, 64] [1, 1, 1] : memref<2x10x64xf32> to memref<?x10x64xf32, strided<[640, 64, 1]>>
// CHECK: memref.copy %[[SUBVIEW]], %[[SUBVIEW0]] : memref<?x10x64xf32, strided<[640, 64, 1], offset: ?>> to memref<?x10x64xf32, strided<[640, 64, 1]>>
func.func @triton_ldst_and_totensor_07(%arg2: memref<?xf32>, %15: index, %19: index, %20: index, %25: index) {
  %c1 = arith.constant 1 : index
  %26 = arith.minsi %19, %c1 : index
  %27 = arith.minsi %20, %25 : index
  %alloc = memref.alloc() : memref<1x2x1x10x64xf32>
  %reinterpret_cast_1 = memref.reinterpret_cast %arg2 to offset: [%15], sizes: [1, 2, 1, 10, 64], strides: [1280, 640, 640, 64, 1] : memref<?xf32> to memref<1x2x1x10x64xf32, strided<[1280, 640, 640, 64, 1], offset: ?>>
  %subview = memref.subview %reinterpret_cast_1[0, 0, 0, 0, 0] [%26, %27, 1, 10, 64] [1, 1, 1, 1, 1] : memref<1x2x1x10x64xf32, strided<[1280, 640, 640, 64, 1], offset: ?>> to memref<?x?x1x10x64xf32, strided<[1280, 640, 640, 64, 1], offset: ?>>
  %subview_3 = memref.subview %alloc[0, 0, 0, 0, 0] [%26, %27, 1, 10, 64] [1, 1, 1, 1, 1] : memref<1x2x1x10x64xf32> to memref<?x?x1x10x64xf32, strided<[1280, 640, 640, 64, 1]>>
  memref.copy %subview, %subview_3 : memref<?x?x1x10x64xf32, strided<[1280, 640, 640, 64, 1], offset: ?>> to memref<?x?x1x10x64xf32, strided<[1280, 640, 640, 64, 1]>>
  return
}

// -----

// CHECK-LABEL: triton_ldst_and_totensor_08
// CHECK: memref.reinterpret_cast
// CHECK-SAME: memref<1xi16, strided<[1]>>
// CHECK: memref.alloc() : memref<1xi16>
// CHECK: memref.copy
// CHECK-SAME: memref<1xi16>
// CHECK: bufferization.to_tensor
// CHECK-SAME: memref<1xi16>
// CHECK: memref.reinterpret_cast
// CHECK-SAME: memref<1xi32, strided<[1]>>
// CHECK: bufferization.materialize_in_destination
// CHECK-SAME: (tensor<1xi32>, memref<1xi32, strided<[1]>>)
func.func @triton_ldst_and_totensor_08(%arg2: memref<?xi16>, %arg3: memref<?xi32>) {
  %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [1, 1, 1, 1], strides: [1, 1, 1, 1] : memref<?xi16> to memref<1x1x1x1xi16, strided<[1, 1, 1, 1]>>
  %alloc = memref.alloc() : memref<1x1x1x1xi16>
  memref.copy %reinterpret_cast, %alloc : memref<1x1x1x1xi16, strided<[1, 1, 1, 1]>> to memref<1x1x1x1xi16>
  %3 = bufferization.to_tensor %alloc restrict writable : memref<1x1x1x1xi16>
  %4 = arith.extsi %3 : tensor<1x1x1x1xi16> to tensor<1x1x1x1xi32>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [1, 1, 1, 1], strides: [1, 1, 1, 1] : memref<?xi32> to memref<1x1x1x1xi32, strided<[1, 1, 1, 1]>>
  bufferization.materialize_in_destination %4 in writable %reinterpret_cast_0 : (tensor<1x1x1x1xi32>, memref<1x1x1x1xi32, strided<[1, 1, 1, 1]>>) -> ()
  return
}

// -----

// CHECK-LABEL: triton_split
// CHECK: %[[EXTRACTED:.*]] = tensor.extract_slice %arg0[0, 0, 0, 0] [1, 1, 1, 1] [1, 1, 1, 2] : tensor<1x1x1x2xi32> to tensor<1xi32>
// CHECK-NEXT: bufferization.materialize_in_destination %[[EXTRACTED]]
func.func @triton_split(%arg0: tensor<1x1x1x2xi32>, %arg1: memref<?xi32>) {
  %extracted_slice = tensor.extract_slice %arg0[0, 0, 0, 0] [1, 1, 1, 1] [1, 1, 1, 2] : tensor<1x1x1x2xi32> to tensor<1x1x1xi32>
  %reinterpret_cast_1 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [1, 1, 1], strides: [1, 1, 1] : memref<?xi32> to memref<1x1x1xi32, strided<[1, 1, 1]>>
  bufferization.materialize_in_destination %extracted_slice in writable %reinterpret_cast_1 : (tensor<1x1x1xi32>, memref<1x1x1xi32, strided<[1, 1, 1]>>) -> ()
  return
}

// -----

// CHECK-LABEL: triton_extract_insert_slice_01
// CHECK: %[[MUL_RESULT:.*]] = arith.muli %{{.*}}, %{{.*}} : index
// CHECK: %[[EXTRACTED_SLICE:.*]] = tensor.extract_slice %{{.*}}[0] [%[[MUL_RESULT]]] [1] : tensor<8192xf32> to tensor<?xf32>
// CHECK: %[[INSERTED_SLICE:.*]] = tensor.insert_slice %[[EXTRACTED_SLICE]] into %{{.*}}[0] [%[[MUL_RESULT]]] [1] : tensor<?xf32> into tensor<8192xf32>
func.func @triton_extract_insert_slice_01(%3: i32) -> tensor<8192x1xf32> {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c0_i64 = arith.constant 0 : i64
  %c1 = arith.constant 1 : index
  %0 = tensor.empty() : tensor<8192x1xf32>
  %1 = linalg.fill ins(%c0_i64 : i64) outs(%0 : tensor<8192x1xf32>) -> tensor<8192x1xf32>
  %7 = scf.for %arg12 = %c0_i32 to %3 step %c1_i32 iter_args(%arg13 = %1) -> (tensor<8192x1xf32>) : i32 {
    %24 = arith.index_cast %arg12 : i32 to index
    %25 = arith.minsi %24, %c1 : index
    %30 = math.exp %arg13 : tensor<8192x1xf32>
    %extracted_slice_3 = tensor.extract_slice %30[0, 0] [%24, %25] [1, 1] : tensor<8192x1xf32> to tensor<?x?xf32>
    %inserted_slice = tensor.insert_slice %extracted_slice_3 into %arg13[0, 0] [%24, %25] [1, 1] : tensor<?x?xf32> into tensor<8192x1xf32>
    scf.yield %inserted_slice : tensor<8192x1xf32>
  }
  return %7 : tensor<8192x1xf32>
}

// -----

// CHECK-LABEL: triton_extract_insert_slice_02
// CHECK: %[[MUL_RESULT:.*]] = arith.muli %{{.*}}, %{{.*}} : index
// CHECK: %[[EXTRACTED_SLICE:.*]] = tensor.extract_slice %{{.*}}[0] [%[[MUL_RESULT]]] [1] : tensor<8192xf32> to tensor<?xf32>
// CHECK: %[[INSERTED_SLICE:.*]] = tensor.insert_slice %[[EXTRACTED_SLICE]] into %{{.*}}[0] [%[[MUL_RESULT]]] [1] : tensor<?xf32> into tensor<8192xf32>
func.func @triton_extract_insert_slice_02(%3: i32) -> tensor<1x8192x1xf32> {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c0_i64 = arith.constant 0 : i64
  %c1 = arith.constant 1 : index
  %0 = tensor.empty() : tensor<1x8192x1xf32>
  %1 = linalg.fill ins(%c0_i64 : i64) outs(%0 : tensor<1x8192x1xf32>) -> tensor<1x8192x1xf32>
  %7 = scf.for %arg12 = %c0_i32 to %3 step %c1_i32 iter_args(%arg13 = %1) -> (tensor<1x8192x1xf32>) : i32 {
    %24 = arith.index_cast %arg12 : i32 to index
    %25 = arith.minsi %24, %c1 : index
    %30 = math.exp %arg13 : tensor<1x8192x1xf32>
    %extracted_slice_3 = tensor.extract_slice %30[0, 0, 0] [1, %24, %25] [1, 1, 1] : tensor<1x8192x1xf32> to tensor<1x?x?xf32>
    %inserted_slice = tensor.insert_slice %extracted_slice_3 into %arg13[0, 0, 0] [1, %24, %25] [1, 1, 1] : tensor<1x?x?xf32> into tensor<1x8192x1xf32>
    scf.yield %inserted_slice : tensor<1x8192x1xf32>
  }
  return %7 : tensor<1x8192x1xf32>
}

// -----

// CHECK-LABEL: triton_scope
// CHECK: linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[NOT_COLLAPSED1:.*]], %[[NOT_COLLAPSED2:.*]] : tensor<1x64xf32>, tensor<1x64xf32>)
// CHECK: linalg.elemwise_unary {fun = #linalg.unary_fn<exp>} ins(%[[VAL:.*]] : tensor<1x64xf32>)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @triton_scope(%arg0: tensor<128x128xf32>, %arg1: tensor<128x128xf32>, %arg4: memref<?xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c64_i32 = arith.constant 64 : i32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %cst_1 = arith.constant 5.000000e-01 : f32
    %0 = tensor.empty() : tensor<128x128xf32>
    %1 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<128x128xf32>) -> tensor<128x128xf32>
    %alloc = memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
    scope.scope : () -> () {
      %2 = linalg.matmul {input_precison = "ieee"} ins(%arg0, %arg1 : tensor<128x128xf32>, tensor<128x128xf32>) outs(%1 : tensor<128x128xf32>) -> tensor<128x128xf32>
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%2 : tensor<128x128xf32>) outs(%alloc : memref<64x128xf32, #hivm.address_space<ub>>) dual_dst_mode = <ROW_SPLIT>
      scope.return
    } {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>, noinline}
    %3 = tensor.empty() : tensor<1x64xf32>
    %4 = linalg.fill ins(%cst_1 : f32) outs(%3 : tensor<1x64xf32>) -> tensor<1x64xf32>
    scope.scope : () -> () {
      %memspacecast = memref.memory_space_cast %alloc : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
      %5 = bufferization.to_tensor %memspacecast restrict writable : memref<64x128xf32>
      %8 = scf.for %arg2 = %c0_i32 to %c64_i32 step %c1_i32 iter_args(%arg3 = %4) -> (tensor<1x64xf32>)  : i32 {
        %6 = arith.index_cast %arg2 : i32 to index
        %extracted_slice = tensor.extract_slice %5[%6, 0] [1, 64] [1, 1] : tensor<64x128xf32> to tensor<1x64xf32>
        %7 = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%extracted_slice, %arg3 : tensor<1x64xf32>, tensor<1x64xf32>) outs(%3 : tensor<1x64xf32>) -> tensor<1x64xf32>
        scf.yield %7 : tensor<1x64xf32>
      }
      %10 = scope.scope : () -> (tensor<1x64xf32>) {
        %9 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>} ins(%8 : tensor<1x64xf32>) outs(%3 : tensor<1x64xf32>) -> tensor<1x64xf32>
        scope.return %9 : tensor<1x64xf32>
      } {noinline, outline, vector_mode = "simd"}
      %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [0], sizes: [1, 64], strides: [64, 1] : memref<?xf32> to memref<1x64xf32, strided<[64, 1]>>
      bufferization.materialize_in_destination %10 in writable %reinterpret_cast : (tensor<1x64xf32>, memref<1x64xf32, strided<[64, 1]>>) -> ()
      scope.return
    } {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, noinline}
    return
  }
}

// -----

// CHECK-LABEL: func.func @scffor_iterargs
// CHECK-NOT: tensor.expand_shape
// CHECK: scf.for
// CHECK-SAME: (tensor<20x32x4xf32>, tensor<32x4x8xf32>, i32)
// CHECK-NOT: tensor.collapse_shape
func.func @scffor_iterargs(%arg0: tensor<32x4x8xf32>, %arg1: index, %arg2: i32) -> tensor<1x32x4xf32> {
  %c0_i32 = arith.constant 0 : i32
  %c20_i32 = arith.constant 20 : i32
  %c1_i32 = arith.constant 1 : i32
  %cst = arith.constant 0.000000e+00 : f32
  %0 = tensor.empty() : tensor<32x4x8xf32>
  %1 = tensor.empty() : tensor<32x4xf32>
  %2 = linalg.fill ins(%cst : f32) outs(%1 : tensor<32x4xf32>) -> tensor<32x4xf32>
  %3 = tensor.empty() : tensor<20x32x4xf32>
  %expanded = tensor.expand_shape %3 [[0], [1], [2, 3]] output_shape [20, 32, 4, 1] : tensor<20x32x4xf32> into tensor<20x32x4x1xf32>
  %4 = linalg.fill ins(%cst : f32) outs(%expanded : tensor<20x32x4x1xf32>) -> tensor<20x32x4x1xf32>
  %5:3 = scf.for %arg3 = %c0_i32 to %c20_i32 step %c1_i32 iter_args(%arg4 = %4, %arg5 = %arg0, %arg6 = %arg2) -> (tensor<20x32x4x1xf32>, tensor<32x4x8xf32>, i32)  : i32 {
    %reduced = linalg.reduce ins(%arg5 : tensor<32x4x8xf32>) outs(%2 : tensor<32x4xf32>) dimensions = [2]
      (%in: f32, %init: f32) {
        %9 = arith.addf %in, %init : f32
        linalg.yield %9 : f32
      }
    %collapsed_0 = tensor.collapse_shape %arg4 [[0], [1], [2, 3]] : tensor<20x32x4x1xf32> into tensor<20x32x4xf32>
    %6 = arith.addi %arg3, %arg6 : i32
    %7 = arith.index_cast %6 : i32 to index
    %inserted_slice = tensor.insert_slice %reduced into %collapsed_0[%7, 0, 0] [1, 32, 4] [1, 1, 1] : tensor<32x4xf32> into tensor<20x32x4xf32>
    %expanded_1 = tensor.expand_shape %inserted_slice [[0], [1], [2, 3]] output_shape [20, 32, 4, 1] : tensor<20x32x4xf32> into tensor<20x32x4x1xf32>
    %8 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>} ins(%arg5 : tensor<32x4x8xf32>) outs(%0 : tensor<32x4x8xf32>) -> tensor<32x4x8xf32>
    scf.yield %expanded_1, %8, %6 : tensor<20x32x4x1xf32>, tensor<32x4x8xf32>, i32
  }
  %collapsed = tensor.collapse_shape %5#0 [[0], [1], [2, 3]] : tensor<20x32x4x1xf32> into tensor<20x32x4xf32>
  %extracted_slice = tensor.extract_slice %collapsed[%arg1, 0, 0] [1, 32, 4] [1, 1, 1] : tensor<20x32x4xf32> to tensor<1x32x4xf32>
  return %extracted_slice : tensor<1x32x4xf32>
}

// -----

// CHECK-LABEL: func.func @store_with_memref_cast
// CHECK-NOT: memref.cast
// CHECK: bufferization.materialize_in_destination %[[VAL0:.*]] in writable %[[REINTER_CAST_0:.*]] : (tensor<1xf32>, memref<1xf32, strided<[1]>>)
func.func @store_with_memref_cast(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg3: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv", parallel_mode = "simd"} {
  %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [0], sizes: [1, 1, 1, 1, 1, 1], strides: [1, 1, 1, 1, 1, 1] : memref<?xf32> to memref<1x1x1x1x1x1xf32, strided<[1, 1, 1, 1, 1, 1]>>
  %alloc = memref.alloc() : memref<1x1x1x1x1x1xf32>
  memref.copy %reinterpret_cast, %alloc : memref<1x1x1x1x1x1xf32, strided<[1, 1, 1, 1, 1, 1]>> to memref<1x1x1x1x1x1xf32>
  %0 = bufferization.to_tensor %alloc restrict writable : memref<1x1x1x1x1x1xf32>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [1, 1, 1, 1, 1, 1], strides: [1, 1, 1, 1, 1, 1] : memref<?xf32> to memref<1x1x1x1x1x1xf32, strided<[1, 1, 1, 1, 1, 1]>>
  %cast = memref.cast %reinterpret_cast_0 : memref<1x1x1x1x1x1xf32, strided<[1, 1, 1, 1, 1, 1]>> to memref<?x?x?x?x?x?xf32, strided<[1, 1, 1, 1, 1, 1], offset: ?>>
  bufferization.materialize_in_destination %0 in writable %cast : (tensor<1x1x1x1x1x1xf32>, memref<?x?x?x?x?x?xf32, strided<[1, 1, 1, 1, 1, 1], offset: ?>>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @store_with_memref_cast2
// CHECK: %[[CAST_0:.*]] = memref.cast
// CHECK: bufferization.materialize_in_destination %[[VAL0:.*]] in writable %[[CAST_0]] : (tensor<?x?xf32>, memref<?x?xf32, strided<[?, ?], offset: ?>>)
func.func @store_with_memref_cast2(%arg0: tensor<?x?xf32>, %arg1: memref<?x?xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %dim = memref.dim %arg1, %c0 : memref<?x?xf32>
  %dim_0 = memref.dim %arg1, %c1 : memref<?x?xf32>
  %subview = memref.subview %arg1[0, 0] [%dim, %dim_0] [1, 1] : memref<?x?xf32> to memref<?x?xf32, strided<[?, 1]>>
  %cast = memref.cast %subview : memref<?x?xf32, strided<[?, 1]>> to memref<?x?xf32, strided<[?, ?], offset: ?>>
  %extracted_slice = tensor.extract_slice %arg0[0, 0] [%dim, %dim_0] [1, 1] : tensor<?x?xf32> to tensor<?x?xf32>
  bufferization.materialize_in_destination %extracted_slice in writable %cast : (tensor<?x?xf32>, memref<?x?xf32, strided<[?, ?], offset: ?>>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @insert_slice_fallback_unit_dims(
// CHECK-SAME: [[SRC:%[^: ]+]]: tensor<2x1x2xf32>, [[DST:%[^: ]+]]: tensor<2x1x3xf32>
// CHECK-NEXT: [[RESULT:%[^ ]+]] = tensor.insert_slice [[SRC]] into [[DST]][0, 0, 0] [2, 1, 2] [1, 1, 1]
// CHECK-NEXT: return [[RESULT]] : tensor<2x1x3xf32>
func.func @insert_slice_fallback_unit_dims(%arg0: tensor<2x1x2xf32>, %arg1: tensor<2x1x3xf32>) -> tensor<2x1x3xf32> {
  %0 = tensor.insert_slice %arg0 into %arg1[0, 0, 0] [2, 1, 2] [1, 1, 1]
    : tensor<2x1x2xf32> into tensor<2x1x3xf32>
  return %0 : tensor<2x1x3xf32>
}

// -----

// CHECK-LABEL: func.func @insert_slice_dropped_dims(
// CHECK-SAME: [[REDUCED_SRC:%[^: ]+]]: tensor<2x2xf32>, [[REDUCED_DST:%[^: ]+]]: tensor<2x1x3x1xf32>
// CHECK-NEXT: [[REDUCED_RESULT:%[^ ]+]] = tensor.insert_slice [[REDUCED_SRC]] into [[REDUCED_DST]][0, 0, 0, 0] [2, 1, 2, 1] [1, 1, 1, 1]
// CHECK-NEXT: return [[REDUCED_RESULT]] : tensor<2x1x3x1xf32>
func.func @insert_slice_dropped_dims(%arg0: tensor<2x2xf32>, %arg1: tensor<2x1x3x1xf32>) -> tensor<2x1x3x1xf32> {
  // dst has unit dim at position 1, src does not - this is a dropped dims case
  %0 = tensor.insert_slice %arg0 into %arg1[0, 0, 0, 0] [2, 1, 2, 1] [1, 1, 1, 1]
    : tensor<2x2xf32> into tensor<2x1x3x1xf32>
  return %0 : tensor<2x1x3x1xf32>
}

// -----

// CHECK-LABEL: func.func @insert_slice_defined_static_source
// CHECK: %[[FILLED:.*]] = linalg.fill {{.*}} -> tensor<64xf32>
// CHECK-NEXT: %[[DST:.*]] = tensor.expand_shape %arg0 {{.*}} into tensor<64x2xf32>
// CHECK-NEXT: %[[INSERT:.*]] = tensor.insert_slice %[[FILLED]] into %[[DST]][0, 0] [64, 1] [1, 1] : tensor<64xf32> into tensor<64x2xf32>
// CHECK-NEXT: return %[[INSERT]]
func.func @insert_slice_defined_static_source(%arg0: tensor<128xf32>) -> tensor<64x2xf32> {
  %cst = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<64xf32>
  %filled = linalg.fill ins(%cst : f32) outs(%empty : tensor<64xf32>) -> tensor<64xf32>
  %expanded = tensor.expand_shape %arg0 [[0, 1, 2]] output_shape [64, 2, 1]
    : tensor<128xf32> into tensor<64x2x1xf32>
  %inserted = tensor.insert_slice %filled into %expanded[0, 0, 0] [64, 1, 1] [1, 1, 1]
    : tensor<64xf32> into tensor<64x2x1xf32>
  %collapsed = tensor.collapse_shape %inserted [[0], [1, 2]]
    : tensor<64x2x1xf32> into tensor<64x2xf32>
  return %collapsed : tensor<64x2xf32>
}

// -----

// CHECK-LABEL: func.func @deinterleave_trailing_unit_dim
// CHECK-NOT: tensor<64x1xf32>
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[ARG:.*]] {{\[\[}}0, 1]] : tensor<64x2xf32> into tensor<128xf32>
// CHECK: %[[DEINTERLEAVED:.*]] = hfusion.deinterleave %[[FLAT]] channel<0> : tensor<128xf32> -> tensor<64xf32>
// CHECK: return %[[DEINTERLEAVED]] : tensor<64xf32>
func.func @deinterleave_trailing_unit_dim(%arg0: tensor<64x2xf32>) -> tensor<64xf32> {
  %0 = hfusion.deinterleave %arg0 channel<0>
    : tensor<64x2xf32> -> tensor<64x1xf32>
  %1 = tensor.collapse_shape %0 [[0, 1]]
    : tensor<64x1xf32> into tensor<64xf32>
  return %1 : tensor<64xf32>
}

// -----

// CHECK-LABEL: func.func @deinterleave_unproven_channel_width(
// CHECK-NEXT: %[[DYN:.*]] = hfusion.deinterleave %arg0 channel<0> : tensor<64x?xf32> -> tensor<64x1xf32>
// CHECK-NEXT: %[[WIDE:.*]] = hfusion.deinterleave %arg1 channel<0> : tensor<64x4xf32> -> tensor<64x1xf32>
// CHECK-NEXT: return %[[DYN]], %[[WIDE]]
func.func @deinterleave_unproven_channel_width(%dynamic: tensor<64x?xf32>, %wide: tensor<64x4xf32>) -> (tensor<64x1xf32>, tensor<64x1xf32>) {
  %a = hfusion.deinterleave %dynamic channel<0> : tensor<64x?xf32> -> tensor<64x1xf32>
  %b = hfusion.deinterleave %wide channel<0> : tensor<64x4xf32> -> tensor<64x1xf32>
  return %a, %b : tensor<64x1xf32>, tensor<64x1xf32>
}

// -----

// CHECK-LABEL: func.func @rank_reduce_insert_slice
// CHECK-NEXT: %[[RESULT:.*]] = tensor.insert_slice %arg0 into %arg1[0, 0, 0] [1, 2, 1] [1, 1, 1] : tensor<1x2x1xf32> into tensor<3x2x4xf32>
// CHECK-NEXT: return %[[RESULT]]
func.func @rank_reduce_insert_slice(%arg0: tensor<1x2x1xf32>, %arg1: tensor<3x2x4xf32>) -> tensor<3x2x4xf32> {
  %0 = tensor.insert_slice %arg0 into %arg1[0, 0, 0] [1, 2, 1] [1, 1, 1]
    : tensor<1x2x1xf32> into tensor<3x2x4xf32>
  return %0 : tensor<3x2x4xf32>
}

// -----

// CHECK-LABEL: func.func @insert_slice_not_support_dynamic_src
// CHECK: tensor.insert_slice %arg0 into %arg1[0, 0, %arg2] [1, %arg3, 1] [1, 1, 1] : tensor<?xf32> into tensor<3x2x4xf32>

module {
  func.func @insert_slice_not_support_dynamic_src(%arg0: tensor<?xf32>, %arg1: tensor<3x2x4xf32>, %arg2: index, %arg3: index) -> tensor<3x2x4xf32> {
    %inserted_slice = tensor.insert_slice %arg0 into %arg1[0, 0, %arg2] [1, %arg3, 1] [1, 1, 1] : tensor<?xf32> into tensor<3x2x4xf32>
    return %inserted_slice : tensor<3x2x4xf32>
  }
}

// -----

// CHECK-LABEL: func.func @should_interleave
// CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[0, 0, 0, 0] [3, 2, 250, 1] [1, 1, 1, 2] : tensor<3x2x250xf32> into tensor<3x2x250x2xf32>
// CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[0, 0, 0, 1] [3, 2, 250, 1] [1, 1, 1, 2] : tensor<3x2x250xf32> into tensor<3x2x250x2xf32>
func.func @should_interleave(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg3: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv", parallel_mode = "simd"} {
  %0 = arith.index_cast %arg8 : i32 to index
  %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [%0], sizes: [3, 1, 1, 2, 250], strides: [500, 500, 500, 250, 1] : memref<?xf32> to memref<3x1x1x2x250xf32, strided<[500, 500, 500, 250, 1], offset: ?>>
  %alloc = memref.alloc() : memref<3x1x1x2x250xf32>
  memref.copy %reinterpret_cast, %alloc : memref<3x1x1x2x250xf32, strided<[500, 500, 500, 250, 1], offset: ?>> to memref<3x1x1x2x250xf32>
  %1 = bufferization.to_tensor %alloc restrict writable : memref<3x1x1x2x250xf32>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg4 to offset: [%0], sizes: [3, 1, 1, 2, 250], strides: [500, 500, 500, 250, 1] : memref<?xf32> to memref<3x1x1x2x250xf32, strided<[500, 500, 500, 250, 1], offset: ?>>
  %alloc_1 = memref.alloc() : memref<3x1x1x2x250xf32>
  memref.copy %reinterpret_cast_0, %alloc_1 : memref<3x1x1x2x250xf32, strided<[500, 500, 500, 250, 1], offset: ?>> to memref<3x1x1x2x250xf32>
  %2 = bufferization.to_tensor %alloc_1 restrict writable : memref<3x1x1x2x250xf32>
  %3 = tensor.empty() : tensor<3x1x1x2x250x2xf32>
  %inserted_slice = tensor.insert_slice %1 into %3[0, 0, 0, 0, 0, 0] [3, 1, 1, 2, 250, 1] [1, 1, 1, 1, 1, 2] : tensor<3x1x1x2x250xf32> into tensor<3x1x1x2x250x2xf32>
  %inserted_slice_2 = tensor.insert_slice %2 into %inserted_slice[0, 0, 0, 0, 0, 1] [3, 1, 1, 2, 250, 1] [1, 1, 1, 1, 1, 2] : tensor<3x1x1x2x250xf32> into tensor<3x1x1x2x250x2xf32>
  %reinterpret_cast_3 = memref.reinterpret_cast %arg2 to offset: [%0], sizes: [3, 1, 1, 2, 250, 2], strides: [1000, 1000, 1000, 500, 2, 1] : memref<?xf32> to memref<3x1x1x2x250x2xf32, strided<[1000, 1000, 1000, 500, 2, 1], offset: ?>>
  bufferization.materialize_in_destination %inserted_slice_2 in writable %reinterpret_cast_3 : (tensor<3x1x1x2x250x2xf32>, memref<3x1x1x2x250x2xf32, strided<[1000, 1000, 1000, 500, 2, 1], offset: ?>>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @store_with_dropped_dims
// CHECK: %[[DST:.*]] = tensor.extract_slice {{.*}}[0] [{{.*}}] [1] : tensor<64xf32> to tensor<?xf32>
// CHECK: hivm.hir.store ins(%[[DST]] : tensor<?xf32>) outs({{.*}} : memref<?xf32, strided<[1]>>) atomic = <add>
func.func @store_with_dropped_dims(%arg0: tensor<1x64xf32>, %arg1: memref<?x?xf32>, %arg2: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  %2 = arith.maxsi %c1, %c64 : index
  %cast_5 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [1, 64], strides: [64, 1] : memref<?x?xf32> to memref<1x64xf32, strided<[64, 1], offset: ?>>
  %subview = memref.subview %cast_5[0, 0] [%arg2, %2] [1, 1] : memref<1x64xf32, strided<[64, 1], offset: ?>> to memref<?x?xf32, strided<[64, 1], offset: ?>>
  %extracted_slice = tensor.extract_slice %arg0[0, 0] [%arg2, %2] [1, 1] : tensor<1x64xf32> to tensor<?x?xf32>
  hivm.hir.store ins(%extracted_slice : tensor<?x?xf32>) outs(%subview : memref<?x?xf32, strided<[64, 1], offset: ?>>) atomic = <add>
  return
}

// -----

// CHECK-LABEL: func.func @test_fold_print_op
// CHECK: %[[TENSOR:.*]] = tensor.empty() : tensor<49152xf8E4M3FN>
// CHECK: hfusion.print " x0: " {hex = false} %[[TENSOR]] : tensor<49152xf8E4M3FN>
func.func @test_fold_print_op() {
  %t = tensor.empty() : tensor<49152x1xf8E4M3FN>
  hfusion.print " x0: " {hex = false} %t : tensor<49152x1xf8E4M3FN>
  return
}

// -----

// HFusion convolution dimensions have fixed semantics. In particular, the
// unit IC-per-group dimension of a depthwise convolution must be preserved.
// CHECK-LABEL: func.func @keep_hfusion_depthwise_conv2d_unit_channel
// CHECK: hfusion.conv2d
// CHECK-SAME: ins(%{{.*}}, %{{.*}} : tensor<16x8x8xf16>, tensor<16x1x3x3xf16>)
// CHECK-SAME: outs(%{{.*}} : tensor<16x6x6xf16>)
func.func @keep_hfusion_depthwise_conv2d_unit_channel(
    %input: tensor<16x8x8xf16>, %weight: tensor<16x1x3x3xf16>,
    %init: tensor<16x6x6xf16>) -> tensor<16x6x6xf16> {
  %result = hfusion.conv2d {
      dilation = array<i64: 1, 1>, groups = 16 : i32,
      padding = array<i64: 0, 0>, stride = array<i64: 1, 1>}
      ins(%input, %weight : tensor<16x8x8xf16>, tensor<16x1x3x3xf16>)
      outs(%init : tensor<16x6x6xf16>) -> tensor<16x6x6xf16>
  return %result : tensor<16x6x6xf16>
}

// -----

// Squeezing multi-unit dimensions from view-changing allocations and casts
// must natively propagate into contiguous 1D subview components. Downstream
// metadata expand/collapse layers must completely cancel out, directly
// linking the optimized flat layout memory copies.
// CHECK-LABEL: func.func @test_moe_sum_reduce_minimized(
// CHECK-SAME:    %[[ARG0:.*]]: memref<?xf16>, %[[ARG1:.*]]: index, %[[ARG2:.*]]: index, %[[ARG3:.*]]: index, %[[ARG4:.*]]: index, %[[ARG5:.*]]: index, %[[ARG6:.*]]: index, %[[ARG7:.*]]: index)
// CHECK:      %[[CAST:.*]] = memref.reinterpret_cast %[[ARG0]] to offset: [%[[ARG1]]], sizes: [2048], strides: [1] : memref<?xf16> to memref<2048xf16, strided<[1], offset: ?>>
// CHECK:      %[[MUL:.*]] = arith.muli %[[ARG4]], %[[ARG5]] : index
// CHECK:      %[[SRC:.*]] = memref.subview %[[CAST]][0] [%[[MUL]]] [1] : memref<2048xf16, strided<[1], offset: ?>> to memref<?xf16, strided<[1], offset: ?>>
// CHECK:      %[[ALLOC:.*]] = memref.alloc() : memref<2048xf16>
// CHECK:      %[[DST:.*]] = memref.subview %[[ALLOC]][%[[ARG7]]] [%[[MUL]]] [1] : memref<2048xf16> to memref<?xf16, strided<[1], offset: ?>>
// CHECK:      memref.copy %[[SRC]], %[[DST]] : memref<?xf16, strided<[1], offset: ?>> to memref<?xf16, strided<[1], offset: ?>>
// CHECK:      return
func.func @test_moe_sum_reduce_minimized(
    %arg1: memref<?xf16>,
    %offset: index,
    %stride0: index,
    %stride1: index,
    %size0: index,
    %size1: index,
    %dest_offset0: index,
    %dest_offset1: index
) -> () {
  %reinterpret_cast_1 = memref.reinterpret_cast %arg1 to offset: [%offset], sizes: [1, 1, 2048], strides: [%stride0, %stride1, 1]
    : memref<?xf16> to memref<1x1x2048xf16, strided<[?, ?, 1], offset: ?>>
  %alloc = memref.alloc() : memref<1x1x2048xf16>
  %subview_2 = memref.subview %reinterpret_cast_1[0, 0, 0] [%size0, 1, %size1] [1, 1, 1]
    : memref<1x1x2048xf16, strided<[?, ?, 1], offset: ?>> to memref<?x1x?xf16, strided<[?, ?, 1], offset: ?>>
  %subview_3 = memref.subview %alloc[%dest_offset0, 0, %dest_offset1] [%size0, 1, %size1] [1, 1, 1]
    : memref<1x1x2048xf16> to memref<?x1x?xf16, strided<[2048, 2048, 1], offset: ?>>
  memref.copy %subview_2, %subview_3
    : memref<?x1x?xf16, strided<[?, ?, 1], offset: ?>> to memref<?x1x?xf16, strided<[2048, 2048, 1], offset: ?>>
  return
}

// -----

// CHECK-LABEL: func.func @test_materialize_destination(
// CHECK-SAME:    %[[ARG0:.*]]: memref<?xf16>, %[[ARG1:.*]]: index, %[[ARG2:.*]]: index, %[[ARG3:.*]]: tensor<1x2048xf16>, %[[ARG4:.*]]: index, %[[ARG5:.*]]: index, %[[ARG6:.*]]: index, %[[ARG7:.*]]: index)
// CHECK:      %[[CAST:.*]] = memref.reinterpret_cast %[[ARG0]] to offset: [%[[ARG1]]], sizes: [2048], strides: [1] : memref<?xf16> to memref<2048xf16, strided<[1], offset: ?>>
// CHECK:      %[[FLAT:.*]] = tensor.extract_slice %[[ARG3]][0, 0] [1, 2048] [1, 1] : tensor<1x2048xf16> to tensor<2048xf16>
// CHECK:      %[[MUL:.*]] = arith.muli %[[ARG6]], %[[ARG7]] : index
// CHECK:      %[[SLICE:.*]] = tensor.extract_slice %[[FLAT]][%[[ARG5]]] [%[[MUL]]] [1] : tensor<2048xf16> to tensor<?xf16>
// CHECK:      %[[SUBVIEW:.*]] = memref.subview %[[CAST]][0] [%[[MUL]]] [1] : memref<2048xf16, strided<[1], offset: ?>> to memref<?xf16, strided<[1], offset: ?>>
// CHECK:      bufferization.materialize_in_destination %[[SLICE]] in writable %[[SUBVIEW]] : (tensor<?xf16>, memref<?xf16, strided<[1], offset: ?>>) -> ()
// CHECK:      return
func.func @test_materialize_destination(
  %buffer: memref<?xf16>,
  %buf_offset: index,
  %buf_stride: index,
  %src_tensor: tensor<1x2048xf16>,
  %src_row_offset: index,
  %src_col_offset: index,
  %slice_rows: index,
  %slice_cols: index
) {
  %reinterpret_cast = memref.reinterpret_cast %buffer to offset: [%buf_offset], sizes: [1, 2048], strides: [%buf_stride, 1]
    : memref<?xf16> to memref<1x2048xf16, strided<[?, 1], offset: ?>>
  %extracted_slice = tensor.extract_slice %src_tensor[%src_row_offset, %src_col_offset] [%slice_rows, %slice_cols] [1, 1]
    : tensor<1x2048xf16> to tensor<?x?xf16>
  %subview = memref.subview %reinterpret_cast[0, 0] [%slice_rows, %slice_cols] [1, 1]
    : memref<1x2048xf16, strided<[?, 1], offset: ?>> to memref<?x?xf16, strided<[?, 1], offset: ?>>
  bufferization.materialize_in_destination %extracted_slice in writable %subview
    : (tensor<?x?xf16>, memref<?x?xf16, strided<[?, 1], offset: ?>>) -> ()

  return
}

// -----

// Multi-consumer lookahead optimization must seamlessly process shared view
// dependencies. When a single squeezed subview flows concurrently into
// multiple downstream copy allocations, the engine must safely clear all
// wrapper chains, routing the flat 1D dataflow directly to each target buffer.
// CHECK-LABEL: func.func @shared_slice(
// CHECK-SAME:    %[[ARG0:.*]]: memref<?xf32>, %[[ARG1:.*]]: memref<?xf32>, %[[ARG2:.*]]: memref<?xf32>, %[[ARG3:.*]]: index, %[[ARG4:.*]]: index)
// CHECK:      %[[CAST:.*]] = memref.reinterpret_cast %[[ARG0]] to offset: [0], sizes: [8], strides: [1] : memref<?xf32> to memref<8xf32, strided<[1]>>
// CHECK:      %[[MUL:.*]] = arith.muli %[[ARG3]], %[[ARG4]] : index
// CHECK:      %[[SRC:.*]] = memref.subview %[[CAST]][0] [%[[MUL]]] [1] : memref<8xf32, strided<[1]>> to memref<?xf32, strided<[1]>>
// CHECK:      %[[ALLOC1:.*]] = memref.alloc() : memref<8xf32>
// CHECK:      %[[DST1:.*]] = memref.subview %[[ALLOC1]][0] [%[[MUL]]] [1] : memref<8xf32> to memref<?xf32, strided<[1]>>
// CHECK:      memref.copy %[[SRC]], %[[DST1]] : memref<?xf32, strided<[1]>> to memref<?xf32, strided<[1]>>
// CHECK:      %[[ALLOC2:.*]] = memref.alloc() : memref<8xf32>
// CHECK:      %[[DST2:.*]] = memref.subview %[[ALLOC2]][0] [%[[MUL]]] [1] : memref<8xf32> to memref<?xf32, strided<[1]>>
// CHECK:      memref.copy %[[SRC]], %[[DST2]] : memref<?xf32, strided<[1]>> to memref<?xf32, strided<[1]>>
// CHECK:      return
func.func @shared_slice(%src: memref<?xf32>, %dst1: memref<?xf32>, %dst2: memref<?xf32>, %row_valid: index, %cols: index) {
  %reinterpret_cast_src = memref.reinterpret_cast %src to offset: [0], sizes: [1, 8], strides: [8, 1] : memref<?xf32> to memref<1x8xf32, strided<[8, 1]>>
  %subview_src = memref.subview %reinterpret_cast_src[0, 0] [%row_valid, %cols] [1, 1] : memref<1x8xf32, strided<[8, 1]>> to memref<?x?xf32, strided<[8, 1]>>

  %alloc1 = memref.alloc() : memref<1x8xf32>
  %subview_dst1 = memref.subview %alloc1[0, 0] [%row_valid, %cols] [1, 1] : memref<1x8xf32> to memref<?x?xf32, strided<[8, 1]>>
  memref.copy %subview_src, %subview_dst1 : memref<?x?xf32, strided<[8, 1]>> to memref<?x?xf32, strided<[8, 1]>>

  %alloc2 = memref.alloc() : memref<1x8xf32>
  %subview_dst2 = memref.subview %alloc2[0, 0] [%row_valid, %cols] [1, 1] : memref<1x8xf32> to memref<?x?xf32, strided<[8, 1]>>
  memref.copy %subview_src, %subview_dst2 : memref<?x?xf32, strided<[8, 1]>> to memref<?x?xf32, strided<[8, 1]>>

  return
}

// -----

// The generic consumes both windows with their original row stride.
// CHECK-LABEL: func.func @test_linalg_generic(
// CHECK-SAME:    %[[ARG0:.*]]: memref<?xf32>, %[[ARG1:.*]]: index, %[[ARG2:.*]]: index)
// CHECK:      %[[CAST:.*]] = memref.reinterpret_cast %[[ARG0]] to offset: [0], sizes: [1, 8], strides: [8, 1] : memref<?xf32> to memref<1x8xf32, strided<[8, 1]>>
// CHECK:      %[[ALLOC:.*]] = memref.alloc() : memref<1x8xf32>
// CHECK:      %[[SRC_SUB:.*]] = memref.subview %[[CAST]][0, 0] [%[[ARG1]], %[[ARG2]]] [1, 1] : memref<1x8xf32, strided<[8, 1]>> to memref<?x?xf32, strided<[8, 1]>>
// CHECK:      %[[DST_SUB:.*]] = memref.subview %[[ALLOC]][0, 0] [%[[ARG1]], %[[ARG2]]] [1, 1] : memref<1x8xf32> to memref<?x?xf32, strided<[8, 1]>>
// CHECK:      linalg.generic {indexing_maps = [{{#.*}}, {{#.*}}], iterator_types = ["parallel", "parallel"]} ins(%[[SRC_SUB]] : memref<?x?xf32, strided<[8, 1]>>) outs(%[[DST_SUB]] : memref<?x?xf32, strided<[8, 1]>>)
// CHECK:      return
#map = affine_map<(d0, d1) -> (d0, d1)>
func.func @test_linalg_generic(%arg0: memref<?xf32>, %row: index, %cols: index) {
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [1, 8], strides: [8, 1] : memref<?xf32> to memref<1x8xf32, strided<[8, 1]>>
  %alloc = memref.alloc() : memref<1x8xf32>
  %subview = memref.subview %reinterpret_cast[0, 0] [%row, %cols] [1, 1] : memref<1x8xf32, strided<[8, 1]>> to memref<?x?xf32, strided<[8, 1]>>
  %subview_1 = memref.subview %alloc[0, 0] [%row, %cols] [1, 1] : memref<1x8xf32> to memref<?x?xf32, strided<[8, 1]>>
  linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel","parallel"]}
      ins(%subview : memref<?x?xf32, strided<[8, 1]>>) outs(%subview_1 : memref<?x?xf32, strided<[8, 1]>>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
  }
  return
}

// -----

// When a 1x1 slice encounters asymmetrical strides (128 vs 1), the lookahead
// engine and stride selection filter must uniformly drop the row dimension 0.
// This forces both pipelines to converge identically on a contiguous stride-1
// output, completely removing all intermediate expand/collapse shapes.
// CHECK-LABEL: func.func @test_subview_rank1_collapse(
// CHECK-SAME:    %[[ARG0:.*]]: memref<?xf16>)
// CHECK:      %[[CAST:.*]] = memref.reinterpret_cast %[[ARG0]] to offset: [0], sizes: [128], strides: [1] : memref<?xf16> to memref<128xf16, strided<[1]>>
// CHECK:      %[[SRC:.*]] = memref.subview %[[CAST]][0] [1] [1] : memref<128xf16, strided<[1]>> to memref<1xf16, strided<[1]>>
// CHECK:      %[[ALLOC:.*]] = memref.alloc() : memref<128xf16>
// CHECK:      %[[DST:.*]] = memref.subview %[[ALLOC]][0] [1] [1] : memref<128xf16> to memref<1xf16, strided<[1]>>
// CHECK:      memref.copy %[[SRC]], %[[DST]] : memref<1xf16, strided<[1]>> to memref<1xf16, strided<[1]>>
// CHECK:      return
func.func @test_subview_rank1_collapse(
    %arg0: memref<?xf16>
) {
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [1, 128], strides: [128, 1]
    : memref<?xf16> to memref<1x128xf16, strided<[128, 1]>>
  %alloc = memref.alloc() : memref<1x128xf16>
  %subview_src = memref.subview %reinterpret_cast[0, 0] [1, 1] [1, 1]
    : memref<1x128xf16, strided<[128, 1]>> to memref<1x1xf16, strided<[128, 1]>>
  %subview_dst = memref.subview %alloc[0, 0] [1, 1] [1, 1]
    : memref<1x128xf16> to memref<1x1xf16, strided<[128, 1]>>
  memref.copy %subview_src, %subview_dst
    : memref<1x1xf16, strided<[128, 1]>> to memref<1x1xf16, strided<[128, 1]>>

  return
}

// -----

// CHECK-LABEL: func.func @triton_reduction_collapse(
// CHECK-SAME:    %[[ARG0:.*]]: memref<1x4x5x7xi32>) -> tensor<140xi32>
// CHECK-NEXT: %[[MEM:.*]] = memref.collapse_shape %[[ARG0]] {{\[\[}}0, 1, 2, 3]] : memref<1x4x5x7xi32> into memref<140xi32>
// CHECK-NEXT: %[[T:.*]] = bufferization.to_tensor %[[MEM]] restrict writable : memref<140xi32>
// CHECK-NEXT: return %[[T]] : tensor<140xi32>
func.func @triton_reduction_collapse(%alloc: memref<1x4x5x7xi32>) -> tensor<140xi32> {
  %0 = bufferization.to_tensor %alloc restrict writable : memref<1x4x5x7xi32>
  %collapsed = tensor.collapse_shape %0 [[0, 1, 2, 3]] : tensor<1x4x5x7xi32> into tensor<140xi32>
  return %collapsed : tensor<140xi32>
}

// -----

// CHECK-LABEL: func.func @reassoc_overlap(
// CHECK-SAME:    %[[ARG0:.*]]: memref<1x2x1x3xf32>) -> tensor<1x2x3xf32>
// CHECK-NEXT: %[[MEM:.*]] = memref.collapse_shape %[[ARG0]] {{\[\[}}0], [1], [2, 3]] : memref<1x2x1x3xf32> into memref<1x2x3xf32>
// CHECK-NEXT: %[[T:.*]] = bufferization.to_tensor %[[MEM]] restrict writable : memref<1x2x3xf32>
// CHECK-NEXT: return %[[T]] : tensor<1x2x3xf32>
func.func @reassoc_overlap(%src: memref<1x2x1x3xf32>) -> tensor<1x2x3xf32> {
  %t = bufferization.to_tensor %src restrict writable : memref<1x2x1x3xf32>
  %c = tensor.collapse_shape %t [[0], [1], [2, 3]] : tensor<1x2x1x3xf32> into tensor<1x2x3xf32>
  return %c : tensor<1x2x3xf32>
}

// -----

// CHECK-LABEL: func.func @fallback_dominance(
// CHECK-SAME:    %[[ARG0:.*]]: memref<1x4x5x7xf32>) -> tensor<140xf32>
// CHECK-NEXT: %[[T:.*]] = bufferization.to_tensor %[[ARG0]] restrict writable : memref<1x4x5x7xf32>
// CHECK-NEXT: call @consume(%[[T]]) : (tensor<1x4x5x7xf32>) -> ()
// CHECK-NEXT: %[[FLAT:.*]] = tensor.collapse_shape %[[T]] {{\[\[}}0, 1, 2, 3]] : tensor<1x4x5x7xf32> into tensor<140xf32>
// CHECK-NEXT: return %[[FLAT]] : tensor<140xf32>
func.func private @consume(tensor<1x4x5x7xf32>)
func.func @fallback_dominance(%src: memref<1x4x5x7xf32>) -> tensor<140xf32> {
  %t = bufferization.to_tensor %src restrict writable : memref<1x4x5x7xf32>
  func.call @consume(%t) : (tensor<1x4x5x7xf32>) -> ()
  %c = tensor.collapse_shape %t [[0, 1, 2, 3]] : tensor<1x4x5x7xf32> into tensor<140xf32>
  return %c : tensor<140xf32>
}

// -----

// Flattening this memref would read padding between rows. Keep the collapse
// on the tensor side of the conversion.
// CHECK-LABEL: func.func @gapped_buffer_conversion(
// CHECK-SAME: %[[BUF:.*]]: memref<1x2x3xf32, strided<[10, 5, 1]>>
// CHECK-NEXT: %[[T:.*]] = bufferization.to_tensor %[[BUF]]
// CHECK-NEXT: %[[FLAT:.*]] = tensor.collapse_shape %[[T]] {{.*}} into tensor<6xf32>
// CHECK-NEXT: return %[[FLAT]]
func.func @gapped_buffer_conversion(%src: memref<1x2x3xf32, strided<[10, 5, 1]>>) -> tensor<6xf32> {
  %t = bufferization.to_tensor %src restrict : memref<1x2x3xf32, strided<[10, 5, 1]>>
  %flat = tensor.collapse_shape %t [[0, 1, 2]] : tensor<1x2x3xf32> into tensor<6xf32>
  return %flat : tensor<6xf32>
}

// -----

// The first column of the second row begins at 512, even though the copy
// drops the size-one row axis.
// CHECK-LABEL: func.func @copy_second_row(
// CHECK-SAME: %[[SRC:.*]]: memref<2x512xf32>, %[[DST:.*]]: memref<1x512xf32>
// CHECK: %[[ROW:.*]] = memref.subview %[[SRC]][1, 0] [1, 512] [1, 1] : memref<2x512xf32> to memref<512xf32, strided<[1], offset: 512>>
// CHECK: memref.copy %[[ROW]], %{{.*}} : memref<512xf32, strided<[1], offset: 512>> to memref<512xf32>
func.func @copy_second_row(%src: memref<2x512xf32>, %dst: memref<1x512xf32>) {
  %row = memref.subview %src[1, 0] [1, 512] [1, 1]
      : memref<2x512xf32> to memref<1x512xf32, strided<[512, 1], offset: 512>>
  memref.copy %row, %dst : memref<1x512xf32, strided<[512, 1], offset: 512>> to memref<1x512xf32>
  return
}

// -----

// The length of the flat source cannot recover the individual factors m and n.
// CHECK-LABEL: func.func @tensor_dynamic_expand(
// CHECK-SAME: %[[SRC:[^:]+]]: tensor<?xf32>, %[[M:[^:]+]]: index, %[[N:[^:]+]]: index
// CHECK-NEXT: %[[E:.*]] = tensor.expand_shape %[[SRC]] {{.*}} output_shape [%[[M]], %[[N]]]
// CHECK-NEXT: return %[[E]]
func.func @tensor_dynamic_expand(%src: tensor<?xf32>, %m: index, %n: index) -> tensor<?x?xf32> {
  %e = tensor.expand_shape %src [[0, 1, 2]] output_shape [1, %m, %n] : tensor<?xf32> into tensor<1x?x?xf32>
  %r = tensor.collapse_shape %e [[0, 1], [2]] : tensor<1x?x?xf32> into tensor<?x?xf32>
  return %r : tensor<?x?xf32>
}

// -----

// CHECK-LABEL: func.func @memref_dynamic_expand(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<2x?xf32>, %[[M:[^:]+]]: index, %[[N:[^:]+]]: index
// CHECK-NEXT: %[[E:.*]] = memref.expand_shape %[[SRC]] {{\[\[}}0], [1, 2]] output_shape [2, %[[M]], %[[N]]]
// CHECK-NEXT: return %[[E]]
func.func @memref_dynamic_expand(%src: memref<2x?xf32>, %m: index, %n: index) -> memref<2x?x?xf32> {
  %e = memref.expand_shape %src [[0], [1, 2, 3]] output_shape [2, 1, %m, %n] : memref<2x?xf32> into memref<2x1x?x?xf32>
  %r = memref.collapse_shape %e [[0], [1, 2], [3]] : memref<2x1x?x?xf32> into memref<2x?x?xf32>
  return %r : memref<2x?x?xf32>
}

// -----

// Folding the broadcast exposes a rank-1 use of the converted buffer.
// CHECK-LABEL: func.func @broadcast_after_to_tensor(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<64xf32>
// CHECK-NEXT: %[[T:.*]] = bufferization.to_tensor %[[SRC]] restrict writable : memref<64xf32>
// CHECK-NEXT: %[[INIT:.*]] = tensor.empty() : tensor<8x64xf32>
// CHECK-NEXT: %[[B:.*]] = linalg.broadcast ins(%[[T]] : tensor<64xf32>) outs(%[[INIT]] : tensor<8x64xf32>) dimensions = [0]
// CHECK-NEXT: return %[[B]]
func.func @broadcast_after_to_tensor(%src: memref<64xf32>) -> tensor<8x64xf32> {
  %e = memref.expand_shape %src [[0, 1]] output_shape [1, 64] : memref<64xf32> into memref<1x64xf32>
  %t = bufferization.to_tensor %e restrict writable : memref<1x64xf32>
  %init = tensor.empty() : tensor<1x8x64xf32>
  %b = linalg.broadcast ins(%t : tensor<1x64xf32>) outs(%init : tensor<1x8x64xf32>) dimensions = [1]
  %r = tensor.collapse_shape %b [[0, 1], [2]] : tensor<1x8x64xf32> into tensor<8x64xf32>
  return %r : tensor<8x64xf32>
}

// -----

// CHECK-LABEL: func.func @collapse_singleton_alloc_to_scalar(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<1xi8>
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<1xi8>
// CHECK: memref.copy %[[SRC]], %[[BUF]]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[BUF]] restrict writable : memref<1xi8>
// CHECK: %[[SCALAR:.*]] = tensor.collapse_shape %[[T]] [] : tensor<1xi8> into tensor<i8>
// CHECK: return %[[SCALAR]] : tensor<i8>
func.func @collapse_singleton_alloc_to_scalar(%src: memref<1xi8>) -> tensor<i8> {
  %buf = memref.alloc() : memref<1xi8>
  memref.copy %src, %buf : memref<1xi8> to memref<1xi8>
  %t = bufferization.to_tensor %buf restrict writable : memref<1xi8>
  %scalar = tensor.collapse_shape %t [] : tensor<1xi8> into tensor<i8>
  return %scalar : tensor<i8>
}

// -----

// CHECK-LABEL: func.func @cancel_scalar_buffer_expansion(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<i8>
// CHECK-NEXT: %[[T:.*]] = bufferization.to_tensor %[[SRC]] restrict writable : memref<i8>
// CHECK-NEXT: return %[[T]] : tensor<i8>
func.func @cancel_scalar_buffer_expansion(%src: memref<i8>) -> tensor<i8> {
  %expanded = memref.expand_shape %src [] output_shape [1] : memref<i8> into memref<1xi8>
  %t = bufferization.to_tensor %expanded restrict writable : memref<1xi8>
  %scalar = tensor.collapse_shape %t [] : tensor<1xi8> into tensor<i8>
  return %scalar : tensor<i8>
}

// -----

func.func private @consume_matrix(tensor<1x?x?x1xf32>)

// Both dynamic factors must survive at the call, including when either is zero.
// CHECK-LABEL: func.func @dynamic_contiguous_copy(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<?xf32>, %[[OFF:[^:]+]]: index, %[[M:[^:]+]]: index, %[[N:[^:]+]]: index
// CHECK-NEXT: %[[LEN:.*]] = arith.muli %[[M]], %[[N]]
// CHECK-NEXT: %[[VIEW:.*]] = memref.reinterpret_cast %[[SRC]] to offset: [%[[OFF]]], sizes: [%[[LEN]]], strides: [1]
// CHECK-NEXT: %[[A:.*]] = memref.alloc(%[[LEN]]) {alignment = 32 : i64} : memref<?xf32>
// CHECK-NEXT: memref.copy %[[VIEW]], %[[A]]
// CHECK-NEXT: %[[T:.*]] = bufferization.to_tensor %[[A]] restrict writable : memref<?xf32>
// CHECK-NEXT: %[[FULL:.*]] = tensor.expand_shape %[[T]] {{.*}} output_shape [1, %[[M]], %[[N]], 1]
// CHECK-NEXT: call @consume_matrix(%[[FULL]])
// CHECK-NEXT: return %[[T]] : tensor<?xf32>
func.func @dynamic_contiguous_copy(%src: memref<?xf32>, %off: index, %m: index, %n: index) -> tensor<?xf32> {
  %v = memref.reinterpret_cast %src to offset: [%off], sizes: [1, %m, %n, 1], strides: [7, %n, 1, 9]
      : memref<?xf32> to memref<1x?x?x1xf32, strided<[7, ?, 1, 9], offset: ?>>
  %a = memref.alloc(%m, %n) {alignment = 32 : i64} : memref<1x?x?x1xf32>
  memref.copy %v, %a : memref<1x?x?x1xf32, strided<[7, ?, 1, 9], offset: ?>> to memref<1x?x?x1xf32>
  %t = bufferization.to_tensor %a restrict writable : memref<1x?x?x1xf32>
  func.call @consume_matrix(%t) : (tensor<1x?x?x1xf32>) -> ()
  %matrix = tensor.collapse_shape %t [[0, 1], [2, 3]] : tensor<1x?x?x1xf32> into tensor<?x?xf32>
  %flat = tensor.collapse_shape %matrix [[0, 1]] : tensor<?x?xf32> into tensor<?xf32>
  return %flat : tensor<?xf32>
}

// -----

// A separately supplied row pitch can leave gaps between consecutive rows.
// CHECK-LABEL: func.func @dynamic_copy_unknown_pitch(
// CHECK-SAME: %[[SRC:[^:]+]]: memref<?xf32>, %[[M:[^:]+]]: index, %[[N:[^:]+]]: index, %[[PITCH:[^:]+]]: index
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast %[[SRC]] {{.*}} sizes: [%[[M]], %[[N]]], strides: [%[[PITCH]], 1]
// CHECK: %[[A:.*]] = memref.alloc(%[[M]], %[[N]]) : memref<?x?xf32>
// CHECK: memref.copy %[[VIEW]], %[[A]] : memref<?x?xf32, strided<[?, 1]>> to memref<?x?xf32>
func.func @dynamic_copy_unknown_pitch(%src: memref<?xf32>, %m: index, %n: index, %pitch: index) -> tensor<?xf32> {
  %v = memref.reinterpret_cast %src to offset: [0], sizes: [%m, %n], strides: [%pitch, 1]
      : memref<?xf32> to memref<?x?xf32, strided<[?, 1]>>
  %a = memref.alloc(%m, %n) : memref<?x?xf32>
  memref.copy %v, %a : memref<?x?xf32, strided<[?, 1]>> to memref<?x?xf32>
  %t = bufferization.to_tensor %a restrict writable : memref<?x?xf32>
  %flat = tensor.collapse_shape %t [[0, 1]] : tensor<?x?xf32> into tensor<?xf32>
  return %flat : tensor<?xf32>
}

// -----

// CHECK-LABEL: func.func @extract_strided_row(
// CHECK-SAME: [[SRC:%[^: ]+]]: tensor<8x16xf32>, [[ROW:%[^: ]+]]: index
// CHECK-NEXT: [[SLICE:%[^ ]+]] = tensor.extract_slice [[SRC]]{{\[}}[[ROW]], 1] [1, 8] [1, 2] : tensor<8x16xf32> to tensor<1x8xf32>
// CHECK-NEXT: return [[SLICE]] : tensor<1x8xf32>
func.func @extract_strided_row(%src: tensor<8x16xf32>, %row: index) -> tensor<1x8xf32> {
  %slice = tensor.extract_slice %src[%row, 1] [1, 8] [1, 2] : tensor<8x16xf32> to tensor<1x8xf32>
  return %slice : tensor<1x8xf32>
}

// -----

// CHECK-LABEL: func.func @collapse_strided_row(
// CHECK-SAME: [[SRC:%[^: ]+]]: tensor<8x16xf32>, [[ROW:%[^: ]+]]: index
// CHECK-NEXT: [[SLICE:%[^ ]+]] = tensor.extract_slice [[SRC]]{{\[}}[[ROW]], 1] [1, 8] [1, 2] : tensor<8x16xf32> to tensor<8xf32>
// CHECK-NEXT: call @consume_flat_row([[SLICE]])
// CHECK-NEXT: return [[SLICE]] : tensor<8xf32>
func.func @collapse_strided_row(%src: tensor<8x16xf32>, %row: index) -> tensor<8xf32> {
  %slice = tensor.extract_slice %src[%row, 1] [1, 8] [1, 2] : tensor<8x16xf32> to tensor<1x8xf32>
  %flat = tensor.collapse_shape %slice [[0, 1]] : tensor<1x8xf32> into tensor<8xf32>
  func.call @consume_flat_row(%flat) : (tensor<8xf32>) -> ()
  %also_flat = tensor.collapse_shape %slice [[0, 1]] : tensor<1x8xf32> into tensor<8xf32>
  return %also_flat : tensor<8xf32>
}

func.func private @consume_flat_row(tensor<8xf32>)

// CHECK-LABEL: func.func @mixed_strided_row(
// CHECK-DAG: %[[ROW:.*]] = tensor.extract_slice %arg0[%arg1, 1] [1, 8] [1, 2] : tensor<8x16xf32> to tensor<1x8xf32>
// CHECK-DAG: %[[FLAT:.*]] = tensor.extract_slice %arg0[%arg1, 1] [1, 8] [1, 2] : tensor<8x16xf32> to tensor<8xf32>
// CHECK: call @consume_flat_row(%[[FLAT]])
// CHECK-NEXT: return %[[ROW]]
func.func @mixed_strided_row(%src: tensor<8x16xf32>, %i: index) -> tensor<1x8xf32> {
  %row = tensor.extract_slice %src[%i, 1] [1, 8] [1, 2] : tensor<8x16xf32> to tensor<1x8xf32>
  %flat = tensor.collapse_shape %row [[0, 1]] : tensor<1x8xf32> into tensor<8xf32>
  func.call @consume_flat_row(%flat) : (tensor<8xf32>) -> ()
  return %row : tensor<1x8xf32>
}

// -----

// CHECK-LABEL: func.func @parallel_rows(
// CHECK-SAME: %[[ROW:[^: ]+]]: tensor<1x8xf32>, %[[FLAT:[^: ]+]]: tensor<8xf32>
// CHECK-NEXT: {{.*}}scf.forall
// CHECK-NEXT: scf.forall.in_parallel
// CHECK-NEXT: tensor.parallel_insert_slice %[[ROW]] {{.*}} : tensor<1x8xf32> into tensor<4x8xf32>
// CHECK-NEXT: tensor.parallel_insert_slice %[[FLAT]] {{.*}} {test.tag} : tensor<8xf32> into tensor<4x8xf32>
func.func @parallel_rows(%row: tensor<1x8xf32>, %flat: tensor<8xf32>, %dst: tensor<4x8xf32>)
    -> (tensor<4x8xf32>, tensor<4x8xf32>) {
  %expanded = tensor.expand_shape %flat [[0, 1]] output_shape [1, 8] : tensor<8xf32> into tensor<1x8xf32>
  %r:2 = scf.forall (%i) in (4) shared_outs(%a = %dst, %b = %dst) -> (tensor<4x8xf32>, tensor<4x8xf32>) {
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %row into %a[%i, 0] [1, 8] [1, 1] : tensor<1x8xf32> into tensor<4x8xf32>
      tensor.parallel_insert_slice %expanded into %b[%i, 0] [1, 8] [1, 1] {test.tag} : tensor<1x8xf32> into tensor<4x8xf32>
    }
  }
  return %r#0, %r#1 : tensor<4x8xf32>, tensor<4x8xf32>
}

// -----

// CHECK-LABEL: func.func @extract_column_from_argument(
// CHECK-NEXT: %[[COL:.*]] = tensor.extract_slice %arg0[0, 1, 0] [8, 1, 1] [1, 1, 1] : tensor<8x2x1xf32> to tensor<8xf32>
// CHECK-NEXT: return %[[COL]]
func.func @extract_column_from_argument(%src: tensor<8x2x1xf32>) -> tensor<8xf32> {
  %col = tensor.extract_slice %src[0, 1, 0] [8, 1, 1] [1, 1, 1] : tensor<8x2x1xf32> to tensor<8x1x1xf32>
  %flat = tensor.collapse_shape %col [[0, 1, 2]] : tensor<8x1x1xf32> into tensor<8xf32>
  return %flat : tensor<8xf32>
}

// -----

// CHECK-LABEL: func.func @collapse_full_inner_window(
// CHECK-SAME: %[[BASE:[^: ]+]]: memref<?xf32>, %[[ROWS:[^: ]+]]: index
// CHECK-NEXT: %[[SRC:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [3], sizes: [4, 32], strides: [100, 1]
// CHECK-NEXT: %[[WIN:.*]] = memref.subview %[[SRC]][1, 0] [%[[ROWS]], 32] [2, 1]
// CHECK-SAME: to memref<?x32xf32, strided<[200, 1], offset: 103>>
// CHECK-NEXT: return %[[WIN]]
func.func @collapse_full_inner_window(%base: memref<?xf32>, %rows: index) -> memref<?x32xf32, strided<[200, 1], offset: 103>> {
  %src = memref.reinterpret_cast %base to offset: [3], sizes: [4, 4, 8], strides: [100, 8, 1] : memref<?xf32> to memref<4x4x8xf32, strided<[100, 8, 1], offset: 3>>
  %w = memref.subview %src[1, 0, 0] [%rows, 4, 8] [2, 1, 1] : memref<4x4x8xf32, strided<[100, 8, 1], offset: 3>> to memref<?x4x8xf32, strided<[200, 8, 1], offset: 103>>
  %flat = memref.collapse_shape %w [[0], [1, 2]] : memref<?x4x8xf32, strided<[200, 8, 1], offset: 103>> into memref<?x32xf32, strided<[200, 1], offset: 103>>
  return %flat : memref<?x32xf32, strided<[200, 1], offset: 103>>
}

// -----

// Selecting every other column keeps the flattened step of two.
// CHECK-LABEL: func.func @collapse_strided_inner_window(
// CHECK: %[[WIN:.*]] = memref.subview {{.*}}[0, 0, 0] [4, 4, 4] [1, 1, 2]
// CHECK: memref.collapse_shape %[[WIN]] {{.*}} into memref<4x16xf32, strided<[100, 2]>>
func.func @collapse_strided_inner_window(%base: memref<?xf32>) -> memref<4x16xf32, strided<[100, 2]>> {
  %src = memref.reinterpret_cast %base to offset: [0], sizes: [4, 4, 8], strides: [100, 8, 1] : memref<?xf32> to memref<4x4x8xf32, strided<[100, 8, 1]>>
  %w = memref.subview %src[0, 0, 0] [4, 4, 4] [1, 1, 2] : memref<4x4x8xf32, strided<[100, 8, 1]>> to memref<4x4x4xf32, strided<[100, 8, 2]>>
  %flat = memref.collapse_shape %w [[0], [1, 2]] : memref<4x4x4xf32, strided<[100, 8, 2]>> into memref<4x16xf32, strided<[100, 2]>>
  return %flat : memref<4x16xf32, strided<[100, 2]>>
}


// -----

// A zero-row window stays empty through both transfers. The destination
// descriptor must retain the runtime offset and use the same flat length.
// CHECK-LABEL: func.func @far_segment_provably_bounded(
// CHECK-SAME: %[[SRC:[^: ]+]]: memref<1x2x3xf16>, %[[DST:[^: ]+]]: memref<?xf16>, %[[OFF:[^: ]+]]: index, %[[ROWS:[^: ]+]]: index
// CHECK: %[[SIX:.*]] = arith.constant 6 : index
// CHECK: %[[BASE:.*]] = memref.collapse_shape %[[SRC]] {{.*}} into memref<6xf16>
// CHECK: %[[LEN:.*]] = arith.muli %[[ROWS]], %[[SIX]]
// CHECK: %[[WINDOW:.*]] = memref.subview %[[BASE]][0] [%[[LEN]]] [1]
// CHECK: %[[ALLOC:.*]] = memref.alloc({{.*}}) : memref<?xf16>
// CHECK: memref.copy %[[WINDOW]], %[[ALLOC]]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[ALLOC]]
// CHECK: %[[OUT:.*]] = memref.reinterpret_cast %[[DST]] to offset: [%[[OFF]]], sizes: [%[[LEN]]], strides: [1]
// CHECK: bufferization.materialize_in_destination %[[T]] in writable %[[OUT]] : (tensor<?xf16>,
func.func @far_segment_provably_bounded(%arg0: memref<1x2x3xf16>, %arg1: memref<?xf16>, %arg2: index, %arg3: index) {
  %subview = memref.subview %arg0[0, 0, 0] [%arg3, 2, 3] [1, 1, 1] : memref<1x2x3xf16> to memref<?x2x3xf16, strided<[6, 3, 1]>>
  %alloc = memref.alloc(%arg3) : memref<?x2x3xf16>
  memref.copy %subview, %alloc : memref<?x2x3xf16, strided<[6, 3, 1]>> to memref<?x2x3xf16>
  %0 = bufferization.to_tensor %alloc restrict writable : memref<?x2x3xf16>
  %collapsed = tensor.collapse_shape %0 [[0], [1, 2]] : tensor<?x2x3xf16> into tensor<?x6xf16>
  %reinterpret_cast = memref.reinterpret_cast %arg1 to offset: [%arg2], sizes: [%arg3, 6], strides: [6, 1] : memref<?xf16> to memref<?x6xf16, strided<[6, 1], offset: ?>>
  bufferization.materialize_in_destination %collapsed in writable %reinterpret_cast : (tensor<?x6xf16>, memref<?x6xf16, strided<[6, 1], offset: ?>>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @dynamic_cancellation(
// CHECK-NEXT: %[[LEN:.*]] = arith.muli %arg1, %arg2 : index
// CHECK-NEXT: return %[[LEN]]
func.func @dynamic_cancellation(%arg0: memref<?xf32>, %arg1: index, %arg2: index) -> index {
  %0 = arith.muli %arg1, %arg2 : index
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [1, %arg1, %arg2], strides: [%0, %arg2, 1] : memref<?xf32> to memref<1x?x?xf32, strided<[?, ?, 1]>>
  %collapse_shape = memref.collapse_shape %reinterpret_cast [[0], [1, 2]] : memref<1x?x?xf32, strided<[?, ?, 1]>> into memref<1x?xf32, strided<[?, ?]>>
  %c1 = arith.constant 1 : index
  %dim = memref.dim %collapse_shape, %c1 : memref<1x?xf32, strided<[?, ?]>>
  return %dim : index
}

// -----

// CHECK-LABEL: func.func @gapped_slice(
// CHECK-NEXT: %[[BASE:.*]] = memref.alloc() : memref<8x1xf32>
// CHECK-NEXT: %[[WIN:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [1], sizes: [2, 2], strides: [4, 1]
// CHECK: return {{.*}}, %[[BASE]]
func.func @gapped_slice() -> (tensor<4xf32>, memref<8x1xf32>) {
  %alloc = memref.alloc() : memref<2x4x1xf32>
  %subview = memref.subview %alloc[0, 1, 0] [2, 2, 1] [1, 1, 1] : memref<2x4x1xf32> to memref<2x2xf32, strided<[4, 1], offset: 1>>
  %0 = bufferization.to_tensor %subview restrict writable : memref<2x2xf32, strided<[4, 1], offset: 1>>
  %collapsed = tensor.collapse_shape %0 [[0, 1]] : tensor<2x2xf32> into tensor<4xf32>
  %collapse_shape = memref.collapse_shape %alloc [[0, 1], [2]] : memref<2x4x1xf32> into memref<8x1xf32>
  return %collapsed, %collapse_shape : tensor<4xf32>, memref<8x1xf32>
}

// -----

// CHECK-LABEL: func.func @collapse_joint_external_use_folds(
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<20xi32>
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[BUF]] restrict writable : memref<20xi32>
// CHECK-NEXT: %[[CALL_ARG:.*]] = tensor.expand_shape %[[T]] {{.*}} into tensor<1x20xi32>
// CHECK-NEXT: call @consume(%[[CALL_ARG]])
// CHECK: bufferization.materialize_in_destination %[[T]]
func.func private @consume(tensor<1x20xi32>)
func.func @collapse_joint_external_use_folds(%arg0: memref<?xi32>, %arg1: memref<?xi32>) {
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [1, 1, 4, 5, 1], strides: [20, 20, 5, 1, 1] : memref<?xi32> to memref<1x1x4x5x1xi32, strided<[20, 20, 5, 1, 1]>>
  %alloc = memref.alloc() : memref<1x1x4x5x1xi32>
  memref.copy %reinterpret_cast, %alloc : memref<1x1x4x5x1xi32, strided<[20, 20, 5, 1, 1]>> to memref<1x1x4x5x1xi32>
  %0 = bufferization.to_tensor %alloc restrict writable : memref<1x1x4x5x1xi32>
  %collapsed = tensor.collapse_shape %0 [[0], [1, 2, 3, 4]] : tensor<1x1x4x5x1xi32> into tensor<1x20xi32>
  call @consume(%collapsed) : (tensor<1x20xi32>) -> ()
  %reinterpret_cast_0 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [1, 20], strides: [20, 1] : memref<?xi32> to memref<1x20xi32, strided<[20, 1]>>
  bufferization.materialize_in_destination %collapsed in writable %reinterpret_cast_0 : (tensor<1x20xi32>, memref<1x20xi32, strided<[20, 1]>>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @fold_unit_in_dynamic_tensor_expand(
// CHECK-SAME: %[[SRC:[^: ]+]]: tensor<2x?xf32>, %[[M:[^: ]+]]: index, %[[N:[^: ]+]]: index
// CHECK-NEXT: %[[E:.*]] = tensor.expand_shape %[[SRC]] {{.*}} output_shape [2, %[[M]], %[[N]]]
// CHECK-NEXT: return %[[E]]
func.func @fold_unit_in_dynamic_tensor_expand(%arg0: tensor<2x?xf32>, %arg1: index, %arg2: index) -> tensor<2x?x?xf32> {
  %expanded = tensor.expand_shape %arg0 [[0], [1, 2, 3]] output_shape [2, 1, %arg1, %arg2] : tensor<2x?xf32> into tensor<2x1x?x?xf32>
  %collapsed = tensor.collapse_shape %expanded [[0], [1, 2], [3]] : tensor<2x1x?x?xf32> into tensor<2x?x?xf32>
  return %collapsed : tensor<2x?x?xf32>
}

// -----

func.func private @consume_buffer(memref<1x2x4xf32>)
// CHECK-LABEL: func.func @opaque_source_folded_slice(
// CHECK: %[[BASE:.*]] = memref.alloc() : memref<1x2x4xf32>
// CHECK: call @consume_buffer(%[[BASE]]) : (memref<1x2x4xf32>) -> ()
// CHECK: %[[VIEW:.*]] = memref.subview %[[BASE]][0, 0, 0] [1, 2, 1] [1, 1, 1] : {{.*}} to memref<2xf32, strided<[4]>>
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[VIEW]]
// CHECK: return %[[T]]
func.func @opaque_source_folded_slice() -> tensor<2xf32> {
  %alloc = memref.alloc() : memref<1x2x4xf32>
  call @consume_buffer(%alloc) : (memref<1x2x4xf32>) -> ()
  %subview = memref.subview %alloc[0, 0, 0] [1, 2, 1] [1, 1, 1] : memref<1x2x4xf32> to memref<2x1xf32, strided<[4, 1]>>
  %0 = bufferization.to_tensor %subview restrict writable : memref<2x1xf32, strided<[4, 1]>>
  %collapsed = tensor.collapse_shape %0 [[0, 1]] : tensor<2x1xf32> into tensor<2xf32>
  return %collapsed : tensor<2xf32>
}

// -----

// CHECK-LABEL: func.func @dynamic_subview_joint(
// CHECK-SAME: %[[N:[^: ]+]]: index, %[[ROW:[^: ]+]]: index, %[[COUNT:[^: ]+]]: index, %[[DST:[^: ]+]]: memref<?x8xf32>
// CHECK: %[[BUF:.*]] = memref.alloc(%[[N]]) : memref<?x8xf32>
// CHECK: %[[W:.*]] = memref.subview %[[BUF]]{{\[}}%[[ROW]], 0] [%[[COUNT]], 8] [1, 1]
// CHECK: memref.copy %[[W]], %[[DST]]
func.func @dynamic_subview_joint(%arg0: index, %arg1: index, %arg2: index, %arg3: memref<?x8xf32>) {
  %alloc = memref.alloc(%arg0) : memref<1x?x8xf32>
  %subview = memref.subview %alloc[0, %arg1, 0] [1, %arg2, 8] [1, 1, 1] : memref<1x?x8xf32> to memref<?x8xf32, strided<[8, 1], offset: ?>>
  memref.copy %subview, %arg3 : memref<?x8xf32, strided<[8, 1], offset: ?>> to memref<?x8xf32>
  return
}

// -----

// CHECK-LABEL: func.func @slice_source_layout_conflict(
// CHECK: %[[SRC:.*]] = memref.reinterpret_cast {{.*}}sizes: [2, 1, 8], strides: [32, 17, 1]
// CHECK: %[[WIN:.*]] = memref.subview %[[SRC]][0, 0, 0] [1, 1, 8] [1, 1, 1] : {{.*}} to memref<8xf32, strided<[1]>>
// CHECK: memref.copy %[[WIN]], {{.*}} : memref<8xf32, strided<[1]>> to memref<8xf32>
func.func @slice_source_layout_conflict(%arg0: memref<64xf32>, %arg1: memref<1x8xf32>) {
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [2, 1, 8], strides: [32, 17, 1] : memref<64xf32> to memref<2x1x8xf32, strided<[32, 17, 1]>>
  %subview = memref.subview %reinterpret_cast[0, 0, 0] [1, 1, 8] [1, 1, 1] : memref<2x1x8xf32, strided<[32, 17, 1]>> to memref<1x8xf32, strided<[17, 1]>>
  memref.copy %subview, %arg1 : memref<1x8xf32, strided<[17, 1]>> to memref<1x8xf32>
  return
}

// -----

// CHECK-LABEL: func.func @fold_expand_between_copy_and_store(
// CHECK-SAME: %[[SRC:[^: ]+]]: memref<?xf16>, %[[DST:[^: ]+]]: memref<?xf16>, %[[N:[^: ]+]]: index
// CHECK: %[[IN:.*]] = memref.reinterpret_cast %[[SRC]] to offset: [0], sizes: [%[[N]]], strides: [1]
// CHECK: %[[BUF:.*]] = memref.alloc(%[[N]]) : memref<?xf16>
// CHECK: memref.copy %[[IN]], %[[BUF]]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[BUF]]
// CHECK: %[[OUT:.*]] = memref.reinterpret_cast %[[DST]] to offset: [0], sizes: [%[[N]]], strides: [1]
// CHECK: bufferization.materialize_in_destination %[[T]] in writable %[[OUT]]
func.func @fold_expand_between_copy_and_store(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: index) {
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [1, %arg2], strides: [1, 1] : memref<?xf16> to memref<1x?xf16, strided<[1, 1]>>
  %alloc = memref.alloc(%arg2) : memref<1x?xf16>
  memref.copy %reinterpret_cast, %alloc : memref<1x?xf16, strided<[1, 1]>> to memref<1x?xf16>
  %0 = bufferization.to_tensor %alloc restrict writable : memref<1x?xf16>
  %expanded = tensor.expand_shape %0 [[0, 1], [2]] output_shape [1, 1, %arg2] : tensor<1x?xf16> into tensor<1x1x?xf16>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [1, 1, %arg2], strides: [1, 1, 1] : memref<?xf16> to memref<1x1x?xf16, strided<[1, 1, 1]>>
  bufferization.materialize_in_destination %expanded in writable %reinterpret_cast_0 : (tensor<1x1x?xf16>, memref<1x1x?xf16, strided<[1, 1, 1]>>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @collapse_dynamic_slice_after_copy(
// CHECK-SAME: %[[SRC:[^: ]+]]: memref<?xf32>, %[[M:[^: ]+]]: index, %[[N:[^: ]+]]: index
// CHECK: %[[IN:.*]] = memref.reinterpret_cast %[[SRC]] to offset: [0], sizes: [%[[M]], %[[N]]], strides: [%[[N]], 1]
// CHECK: %[[A:.*]] = memref.alloc(%[[M]], %[[N]]) : memref<?x?xf32>
// CHECK: memref.copy %[[IN]], %[[A]]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[A]]
// CHECK: %[[W:.*]] = tensor.extract_slice %[[T]][0, 0] [%[[M]], %[[N]]] [1, 1]
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[W]] {{.*}} into tensor<?xf32>
// CHECK: return %[[FLAT]]
func.func @collapse_dynamic_slice_after_copy(%arg0: memref<?xf32>, %arg1: index, %arg2: index) -> tensor<?xf32> {
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [%arg1, 1, %arg2], strides: [%arg2, %arg2, 1] : memref<?xf32> to memref<?x1x?xf32, strided<[?, ?, 1]>>
  %alloc = memref.alloc(%arg1, %arg2) : memref<?x1x?xf32>
  memref.copy %reinterpret_cast, %alloc : memref<?x1x?xf32, strided<[?, ?, 1]>> to memref<?x1x?xf32>
  %0 = bufferization.to_tensor %alloc restrict writable : memref<?x1x?xf32>
  %extracted_slice = tensor.extract_slice %0[0, 0, 0] [%arg1, 1, %arg2] [1, 1, 1] : tensor<?x1x?xf32> to tensor<?x?xf32>
  %collapsed = tensor.collapse_shape %extracted_slice [[0, 1]] : tensor<?x?xf32> into tensor<?xf32>
  return %collapsed : tensor<?xf32>
}

// -----

// CHECK-LABEL: func.func @crossing_consumer_after_mat_unsafe_narrowing(
// CHECK-SAME: %[[IN:[^: ]+]]: memref<?xf32>, %[[OUT:[^: ]+]]: memref<?xf32>, %[[ROWS:[^: ]+]]: index
// CHECK: %[[SRC:.*]] = memref.reinterpret_cast %[[IN]] to offset: [0], sizes: [1, 32, 1, 8], strides: [999, 1, 50, 1]
// CHECK: %[[WIN:.*]] = memref.subview %[[SRC]][0, 0, 0, 0] [%[[ROWS]], 32, 1, 8] [1, 1, 1, 1]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[WIN]]
// CHECK: %[[DST:.*]] = memref.reinterpret_cast %[[OUT]] to offset: [0], sizes: [1, 32, 1, 8], strides: [999, 1, 50, 1]
// CHECK: bufferization.materialize_in_destination %[[T]] in writable %[[DST]]
// CHECK: return %[[T]]
func.func @crossing_consumer_after_mat_unsafe_narrowing(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: index) -> tensor<?x32x1x8xf32> {
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [1, 4, 8, 1, 2, 4], strides: [999, 8, 1, 50, 4, 1] : memref<?xf32> to memref<1x4x8x1x2x4xf32, strided<[999, 8, 1, 50, 4, 1]>>
  %subview = memref.subview %reinterpret_cast[0, 0, 0, 0, 0, 0] [%arg2, 4, 8, 1, 2, 4] [1, 1, 1, 1, 1, 1] : memref<1x4x8x1x2x4xf32, strided<[999, 8, 1, 50, 4, 1]>> to memref<?x4x8x1x2x4xf32, strided<[999, 8, 1, 50, 4, 1]>>
  %collapse_shape = memref.collapse_shape %subview [[0], [1], [2], [3], [4, 5]] : memref<?x4x8x1x2x4xf32, strided<[999, 8, 1, 50, 4, 1]>> into memref<?x4x8x1x8xf32, strided<[999, 8, 1, 50, 1]>>
  %0 = bufferization.to_tensor %collapse_shape restrict : memref<?x4x8x1x8xf32, strided<[999, 8, 1, 50, 1]>>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [1, 4, 8, 1, 8], strides: [999, 8, 1, 50, 1] : memref<?xf32> to memref<?x4x8x1x8xf32, strided<[999, 8, 1, 50, 1]>>
  bufferization.materialize_in_destination %0 in writable %reinterpret_cast_0 : (tensor<?x4x8x1x8xf32>, memref<?x4x8x1x8xf32, strided<[999, 8, 1, 50, 1]>>) -> ()
  %collapsed = tensor.collapse_shape %0 [[0], [1, 2], [3], [4]] : tensor<?x4x8x1x8xf32> into tensor<?x32x1x8xf32>
  return %collapsed : tensor<?x32x1x8xf32>
}

// -----

// Both halves span two rows in the split QKV/RoPE kernel.
// CHECK-LABEL: func.func @rope_row_halves(
// CHECK: %[[M:.*]] = tensor.expand_shape %arg0 {{.*}} into tensor<2x512xf32>
// CHECK-DAG: %[[L:.*]] = tensor.extract_slice %[[M]][0, 0] [2, 256] [1, 1]
// CHECK-DAG: %[[R:.*]] = tensor.extract_slice %[[M]][0, 256] [2, 256] [1, 1]
// CHECK: return %[[L]], %[[R]]
func.func @rope_row_halves(%flat: tensor<1024xf32>) -> (tensor<2x256xf32>, tensor<2x256xf32>) {
  %matrix = tensor.expand_shape %flat [[0, 1]] output_shape [2, 512] : tensor<1024xf32> into tensor<2x512xf32>
  %left = tensor.extract_slice %matrix[0, 0] [2, 256] [1, 1] : tensor<2x512xf32> to tensor<2x256xf32>
  %right = tensor.extract_slice %matrix[0, 256] [2, 256] [1, 1] : tensor<2x512xf32> to tensor<2x256xf32>
  return %left, %right : tensor<2x256xf32>, tensor<2x256xf32>
}

// -----

// The tensor aliases the second row of the allocation returned alongside it.
// CHECK-LABEL: func.func @contiguous_second_row_and_allocation(
// CHECK: %[[BASE:.*]] = memref.alloc() : memref<8x1xf32>
// CHECK: %[[ROW:.*]] = memref.reinterpret_cast %[[BASE]] to offset: [4], sizes: [4], strides: [1]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[ROW]]
// CHECK: return %[[T]], %[[BASE]]
func.func @contiguous_second_row_and_allocation() -> (tensor<4xf32>, memref<8x1xf32>) {
  %alloc = memref.alloc() : memref<2x4x1xf32>
  %row = memref.subview %alloc[1, 0, 0] [1, 4, 1] [1, 1, 1] : memref<2x4x1xf32> to memref<1x4xf32, strided<[4, 1], offset: 4>>
  %t = bufferization.to_tensor %row restrict writable : memref<1x4xf32, strided<[4, 1], offset: 4>>
  %values = tensor.collapse_shape %t [[0, 1]] : tensor<1x4xf32> into tensor<4xf32>
  %base = memref.collapse_shape %alloc [[0, 1], [2]] : memref<2x4x1xf32> into memref<8x1xf32>
  return %values, %base : tensor<4xf32>, memref<8x1xf32>
}

// -----

// CHECK-LABEL: func.func @rank_reduce_tagged_insert(
// CHECK: tensor.insert_slice %arg0 into %arg1[1, 0] [1, 4] [1, 1] {test.tag}
func.func @rank_reduce_tagged_insert(%src: tensor<4xf32>, %dst: tensor<3x4xf32>) -> tensor<3x4xf32> {
  %e = tensor.expand_shape %src [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
  %r = tensor.insert_slice %e into %dst[1, 0] [1, 4] [1, 1] {test.tag} : tensor<1x4xf32> into tensor<3x4xf32>
  return %r : tensor<3x4xf32>
}
