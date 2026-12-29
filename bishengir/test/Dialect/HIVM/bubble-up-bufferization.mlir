// RUN: bishengir-opt -test-bubble-up-bufferization %s -split-input-file | FileCheck %s


// CHECK: Successfully bubble up bufferization
func.func @bubble_up_alloc_load_to_tensor(%arg0: memref<64x32xf32>) -> tensor<32x32xf32> {
  %alloc = memref.alloc() : memref<64x32xf32>
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%alloc : memref<64x32xf32>)
  %tensor = bufferization.to_tensor %alloc restrict writable : memref<64x32xf32>
  %slice = tensor.extract_slice %tensor[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %slice : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_alloc_dim0(%arg0: memref<64xf32>) -> tensor<32xf32> {
  %alloc = memref.alloc() : memref<64xf32>
  hivm.hir.load ins(%arg0 : memref<64xf32>) outs(%alloc : memref<64xf32>)
  %tensor = bufferization.to_tensor %alloc restrict writable : memref<64xf32>
  %slice = tensor.extract_slice %tensor[32] [32] [1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64xf32> to tensor<32xf32>
  return %slice : tensor<32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_alloc_dim1(%arg0: memref<64x32xf32>) -> tensor<64x16xf32> {
  %alloc = memref.alloc() : memref<64x32xf32>
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%alloc : memref<64x32xf32>)
  %tensor = bufferization.to_tensor %alloc restrict writable : memref<64x32xf32>
  %slice = tensor.extract_slice %tensor[0, 16] [64, 16] [1, 1] {to_be_bubbled_slice = 1 : i64}
      : tensor<64x32xf32> to tensor<64x16xf32>
  return %slice : tensor<64x16xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_memory_space_cast(%arg0: memref<64x32xf32>) -> tensor<32x32xf32> {
  %alloc = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %cast = memref.memory_space_cast %alloc
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  annotation.mark %cast {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}
      : memref<64x32xf32>
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%cast : memref<64x32xf32>)
  %tensor = bufferization.to_tensor %cast restrict writable : memref<64x32xf32>
  %slice = tensor.extract_slice %tensor[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %slice : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_subview_alloc(%arg0: memref<64x32xf32>) -> tensor<32x32xf32> {
  %alloc = memref.alloc() : memref<64x32xf32>
  %dst = memref.subview %alloc[32, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: 1024>>
  %src = memref.subview %arg0[32, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: 1024>>
  hivm.hir.load ins(%src : memref<32x32xf32, strided<[32, 1], offset: 1024>>)
      outs(%dst : memref<32x32xf32, strided<[32, 1], offset: 1024>>)
  %tensor = bufferization.to_tensor %alloc restrict writable : memref<64x32xf32>
  %slice = tensor.extract_slice %tensor[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %slice : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_reinterpret_cast(%arg0: memref<?xf32>) -> tensor<32x32xf32> {
  %alloc = memref.alloc() : memref<64x32xf32>
  %src = memref.reinterpret_cast %arg0 to offset: [0], sizes: [64, 32], strides: [32, 1]
      : memref<?xf32> to memref<64x32xf32, strided<[32, 1], offset: ?>>
  hivm.hir.load ins(%src : memref<64x32xf32, strided<[32, 1], offset: ?>>)
      outs(%alloc : memref<64x32xf32>)
  %tensor = bufferization.to_tensor %alloc restrict writable : memref<64x32xf32>
  %slice = tensor.extract_slice %tensor[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %slice : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_alloc_odd_buffer_size(
    %arg0: memref<?xf16>, %arg1: index) -> tensor<?x80xf16> {
  %alloc = memref.alloc() : memref<115x80xf16>
  %src = memref.reinterpret_cast %arg0 to offset: [0], sizes: [115, 80], strides: [80, 1]
      : memref<?xf16> to memref<115x80xf16, strided<[80, 1], offset: ?>>
  hivm.hir.load ins(%src : memref<115x80xf16, strided<[80, 1], offset: ?>>)
      outs(%alloc : memref<115x80xf16>)
  %tensor = bufferization.to_tensor %alloc restrict writable : memref<115x80xf16>
  %slice = tensor.extract_slice %tensor[0, 0] [%arg1, 80] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<115x80xf16> to tensor<?x80xf16>
  return %slice : tensor<?x80xf16>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_subview_alloc_odd_buffer_size(
    %arg0: memref<?xf16>, %arg1: index) -> tensor<?x80xf16> {
  %alloc = memref.alloc() : memref<115x80xf16>
  %dst = memref.subview %alloc[0, 0] [115, 80] [1, 1]
      : memref<115x80xf16> to memref<115x80xf16, strided<[80, 1]>>
  %src_base = memref.reinterpret_cast %arg0 to offset: [0], sizes: [115, 80], strides: [80, 1]
      : memref<?xf16> to memref<115x80xf16, strided<[80, 1], offset: ?>>
  %src = memref.subview %src_base[0, 0] [115, 80] [1, 1]
      : memref<115x80xf16, strided<[80, 1], offset: ?>> to memref<115x80xf16, strided<[80, 1], offset: ?>>
  hivm.hir.load ins(%src : memref<115x80xf16, strided<[80, 1], offset: ?>>)
      outs(%dst : memref<115x80xf16, strided<[80, 1]>>)
  %tensor = bufferization.to_tensor %alloc restrict writable : memref<115x80xf16>
  %slice = tensor.extract_slice %tensor[0, 0] [%arg1, 80] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<115x80xf16> to tensor<?x80xf16>
  return %slice : tensor<?x80xf16>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @no_transform_without_to_tensor(%arg0: tensor<64x32xf32>) -> tensor<32x32xf32> {
  %slice = tensor.extract_slice %arg0[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %slice : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_subview_dropped_dim(%arg0: memref<2x8x16x16xf16>) -> tensor<1x8x1x16x16xf16> {
  %alloc = memref.alloc() : memref<2x8x1x16x16xf16>
  %dst = memref.subview %alloc[0, 0, 0, 0, 0] [2, 8, 1, 16, 16] [1, 1, 1, 1, 1]
      : memref<2x8x1x16x16xf16> to memref<2x8x16x16xf16, strided<[2048, 256, 16, 1]>>
  hivm.hir.load ins(%arg0 : memref<2x8x16x16xf16>) outs(%dst : memref<2x8x16x16xf16, strided<[2048, 256, 16, 1]>>)
  %tensor = bufferization.to_tensor %alloc restrict writable : memref<2x8x1x16x16xf16>
  %slice = tensor.extract_slice %tensor[0, 0, 0, 0, 0] [1, 8, 1, 16, 16] [1, 1, 1, 1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<2x8x1x16x16xf16> to tensor<1x8x1x16x16xf16>
  return %slice : tensor<1x8x1x16x16xf16>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_multi_to_tensor_same_alloc(%arg0: memref<64x32xf32>)
    -> (tensor<32x32xf32>, tensor<32x32xf32>) {
  %alloc = memref.alloc() : memref<64x32xf32>
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%alloc : memref<64x32xf32>)
  %t0 = bufferization.to_tensor %alloc restrict writable : memref<64x32xf32>
  %t1 = bufferization.to_tensor %alloc restrict writable : memref<64x32xf32>
  %s0 = tensor.extract_slice %t0[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  %s1 = tensor.extract_slice %t1[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %s0, %s1 : tensor<32x32xf32>, tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_multi_alloc_dynamic_offset(
    %arg0: memref<64x32xf32>, %arg1: memref<64x32xf32>, %offset: index)
    -> (tensor<32x32xf32>, tensor<32x32xf32>) {
  %alloc0 = memref.alloc() : memref<64x32xf32>
  %alloc1 = memref.alloc() : memref<64x32xf32>
  %src0 = memref.subview %arg0[%offset, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
  %dst0 = memref.subview %alloc0[%offset, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
  hivm.hir.load ins(%src0 : memref<32x32xf32, strided<[32, 1], offset: ?>>)
      outs(%dst0 : memref<32x32xf32, strided<[32, 1], offset: ?>>)
  %src1 = memref.subview %arg1[%offset, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
  %dst1 = memref.subview %alloc1[%offset, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
  hivm.hir.load ins(%src1 : memref<32x32xf32, strided<[32, 1], offset: ?>>)
      outs(%dst1 : memref<32x32xf32, strided<[32, 1], offset: ?>>)
  %t0 = bufferization.to_tensor %alloc0 restrict writable : memref<64x32xf32>
  %t1 = bufferization.to_tensor %alloc1 restrict writable : memref<64x32xf32>
  %s0 = tensor.extract_slice %t0[%offset, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  %s1 = tensor.extract_slice %t1[%offset, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %s0, %s1 : tensor<32x32xf32>, tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_multi_to_tensor_elementwise(
    %arg0: memref<64x32xf32>, %offset: index) -> tensor<32x32xf32> {
  %alloc = memref.alloc() : memref<64x32xf32>
  %src = memref.subview %arg0[%offset, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
  %dst = memref.subview %alloc[%offset, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
  hivm.hir.load ins(%src : memref<32x32xf32, strided<[32, 1], offset: ?>>)
      outs(%dst : memref<32x32xf32, strided<[32, 1], offset: ?>>)
  %t0 = bufferization.to_tensor %alloc restrict writable : memref<64x32xf32>
  %t1 = bufferization.to_tensor %alloc restrict writable : memref<64x32xf32>
  %s0 = tensor.extract_slice %t0[%offset, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  %s1 = tensor.extract_slice %t1[%offset, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  %sum = arith.addf %s0, %s1 : tensor<32x32xf32>
  return %sum : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_multi_to_tensor_dropped_dim_static(%arg0: memref<2x8x16x16xf16>)
    -> (tensor<1x8x1x16x16xf16>, tensor<1x8x1x16x16xf16>) {
  %alloc = memref.alloc() : memref<2x8x1x16x16xf16>
  %dst = memref.subview %alloc[0, 0, 0, 0, 0] [2, 8, 1, 16, 16] [1, 1, 1, 1, 1]
      : memref<2x8x1x16x16xf16> to memref<2x8x16x16xf16, strided<[2048, 256, 16, 1]>>
  hivm.hir.load ins(%arg0 : memref<2x8x16x16xf16>) outs(%dst : memref<2x8x16x16xf16, strided<[2048, 256, 16, 1]>>)
  %t0 = bufferization.to_tensor %alloc restrict writable : memref<2x8x1x16x16xf16>
  %t1 = bufferization.to_tensor %alloc restrict writable : memref<2x8x1x16x16xf16>
  %s0 = tensor.extract_slice %t0[0, 0, 0, 0, 0] [1, 8, 1, 16, 16] [1, 1, 1, 1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<2x8x1x16x16xf16> to tensor<1x8x1x16x16xf16>
  %s1 = tensor.extract_slice %t1[0, 0, 0, 0, 0] [1, 8, 1, 16, 16] [1, 1, 1, 1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<2x8x1x16x16xf16> to tensor<1x8x1x16x16xf16>
  return %s0, %s1 : tensor<1x8x1x16x16xf16>, tensor<1x8x1x16x16xf16>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_multi_to_tensor_dropped_dim_dynamic(
    %arg0: memref<2x8x16x16xf16>, %offset: index)
    -> (tensor<1x8x1x16x16xf16>, tensor<1x8x1x16x16xf16>) {
  %alloc = memref.alloc() : memref<2x8x1x16x16xf16>
  %dst = memref.subview %alloc[0, 0, 0, 0, 0] [2, 8, 1, 16, 16] [1, 1, 1, 1, 1]
      : memref<2x8x1x16x16xf16> to memref<2x8x16x16xf16, strided<[2048, 256, 16, 1]>>
  hivm.hir.load ins(%arg0 : memref<2x8x16x16xf16>) outs(%dst : memref<2x8x16x16xf16, strided<[2048, 256, 16, 1]>>)
  %t0 = bufferization.to_tensor %alloc restrict writable : memref<2x8x1x16x16xf16>
  %t1 = bufferization.to_tensor %alloc restrict writable : memref<2x8x1x16x16xf16>
  %s0 = tensor.extract_slice %t0[%offset, 0, 0, 0, 0] [1, 8, 1, 16, 16] [1, 1, 1, 1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<2x8x1x16x16xf16> to tensor<1x8x1x16x16xf16>
  %s1 = tensor.extract_slice %t1[%offset, 0, 0, 0, 0] [1, 8, 1, 16, 16] [1, 1, 1, 1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<2x8x1x16x16xf16> to tensor<1x8x1x16x16xf16>
  return %s0, %s1 : tensor<1x8x1x16x16xf16>, tensor<1x8x1x16x16xf16>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_multi_subview_multi_load(%arg0: memref<64x32xf32>) -> tensor<32x32xf32> {
  %alloc = memref.alloc() : memref<64x32xf32>
  %tile = memref.subview %alloc[32, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: 1024>>
  %dst0 = memref.subview %tile[0, 0] [16, 32] [1, 1]
      : memref<32x32xf32, strided<[32, 1], offset: 1024>> to memref<16x32xf32, strided<[32, 1], offset: 1024>>
  %dst1 = memref.subview %tile[16, 0] [16, 32] [1, 1]
      : memref<32x32xf32, strided<[32, 1], offset: 1024>> to memref<16x32xf32, strided<[32, 1], offset: 1536>>
  %src0 = memref.subview %arg0[32, 0] [16, 32] [1, 1]
      : memref<64x32xf32> to memref<16x32xf32, strided<[32, 1], offset: 1024>>
  %src1 = memref.subview %arg0[48, 0] [16, 32] [1, 1]
      : memref<64x32xf32> to memref<16x32xf32, strided<[32, 1], offset: 1536>>
  hivm.hir.load ins(%src0 : memref<16x32xf32, strided<[32, 1], offset: 1024>>) outs(%dst0 : memref<16x32xf32, strided<[32, 1], offset: 1024>>)
  hivm.hir.load ins(%src1 : memref<16x32xf32, strided<[32, 1], offset: 1536>>) outs(%dst1 : memref<16x32xf32, strided<[32, 1], offset: 1536>>)
  %t0 = bufferization.to_tensor %alloc restrict writable : memref<64x32xf32>
  %t1 = bufferization.to_tensor %alloc restrict writable : memref<64x32xf32>
  %s0 = tensor.extract_slice %t0[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  %s1 = tensor.extract_slice %t1[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  %sum = arith.addf %s0, %s1 : tensor<32x32xf32>
  return %sum : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_shared_subview_users(%arg0: memref<64x32xf32>) -> tensor<32x32xf32> {
  %alloc = memref.alloc() : memref<64x32xf32>
  %shared = memref.subview %alloc[32, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: 1024>>
  %inner = memref.subview %shared[0, 0] [32, 32] [1, 1]
      : memref<32x32xf32, strided<[32, 1], offset: 1024>> to memref<32x32xf32, strided<[32, 1], offset: 1024>>
  %src = memref.subview %arg0[32, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: 1024>>
  hivm.hir.load ins(%src : memref<32x32xf32, strided<[32, 1], offset: 1024>>) outs(%inner : memref<32x32xf32, strided<[32, 1], offset: 1024>>)
  %t = bufferization.to_tensor %alloc restrict writable : memref<64x32xf32>
  %s = tensor.extract_slice %t[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %s : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
// CHECK-LABEL: func.func @bubble_up_multi_memspace_cast_users(
// CHECK-SAME: %{{.*}}: memref<64x32xf32>, %[[ARG:.*]]: memref<64x32xf32>, %[[OFFSET:.*]]: index
// CHECK: %[[C32:.*]] = arith.constant 32 : index
// CHECK: %[[BEGIN:.*]] = arith.minsi %[[OFFSET]], %[[C32]]
// CHECK: %[[REMAIN:.*]] = arith.subi %[[C32]], %[[BEGIN]]
// CHECK: %[[EXTENT:.*]] = arith.minsi %[[REMAIN]], %[[C32]]
// CHECK: %[[WINDOW:.*]] = memref.subview %[[ARG]][0, 0] [32, 32]
// CHECK: %[[CHILD:.*]] = memref.subview %[[WINDOW]][%[[BEGIN]], 0] [%[[EXTENT]], 32]
// CHECK-SAME: to memref<?x32xf32, strided<[32, 1], offset: ?>>
// CHECK: hivm.hir.load ins(%[[CHILD]]
func.func @bubble_up_multi_memspace_cast_users(
    %arg0: memref<64x32xf32>, %arg1: memref<64x32xf32>, %offset: index)
    -> (tensor<32x32xf32>, tensor<32x32xf32>) {
  %alloc = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %cast = memref.memory_space_cast %alloc
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  annotation.mark %cast {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}
      : memref<64x32xf32>
  %dst0 = memref.subview %cast[%offset, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
  %dst1 = memref.subview %cast[0, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1]>>
  %src0 = memref.subview %arg0[%offset, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
  %src1 = memref.subview %arg1[0, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1]>>
  hivm.hir.load ins(%src0 : memref<32x32xf32, strided<[32, 1], offset: ?>>) outs(%dst0 : memref<32x32xf32, strided<[32, 1], offset: ?>>)
  hivm.hir.load ins(%src1 : memref<32x32xf32, strided<[32, 1]>>) outs(%dst1 : memref<32x32xf32, strided<[32, 1]>>)
  %t0 = bufferization.to_tensor %cast restrict writable : memref<64x32xf32>
  %t1 = bufferization.to_tensor %cast restrict writable : memref<64x32xf32>
  %s0 = tensor.extract_slice %t0[%offset, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  %s1 = tensor.extract_slice %t1[%offset, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %s0, %s1 : tensor<32x32xf32>, tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_dual_memspace_cast_users(
    %arg0: memref<64x32xf32>, %offset: index) -> (tensor<32x32xf32>, tensor<32x32xf32>) {
  %alloc = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %cast0 = memref.memory_space_cast %alloc
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  %cast1 = memref.memory_space_cast %alloc
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  annotation.mark %cast0 {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}
      : memref<64x32xf32>
  %dst = memref.subview %cast1[%offset, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
  %src = memref.subview %arg0[%offset, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
  hivm.hir.load ins(%src : memref<32x32xf32, strided<[32, 1], offset: ?>>) outs(%dst : memref<32x32xf32, strided<[32, 1], offset: ?>>)
  %t0 = bufferization.to_tensor %cast0 restrict writable : memref<64x32xf32>
  %t1 = bufferization.to_tensor %cast1 restrict writable : memref<64x32xf32>
  %s0 = tensor.extract_slice %t0[%offset, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  %s1 = tensor.extract_slice %t1[%offset, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %s0, %s1 : tensor<32x32xf32>, tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_multi_load_subview_cast(
    %arg0: memref<64x32xf32>, %arg1: memref<64x32xf32>, %offset: index) -> tensor<32x32xf32> {
  %alloc = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %cast = memref.memory_space_cast %alloc
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  %tile = memref.subview %cast[%offset, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
  %dst0 = memref.subview %tile[0, 0] [32, 16] [1, 1]
      : memref<32x32xf32, strided<[32, 1], offset: ?>> to memref<32x16xf32, strided<[32, 1], offset: ?>>
  %dst1 = memref.subview %tile[0, 16] [32, 16] [1, 1]
      : memref<32x32xf32, strided<[32, 1], offset: ?>> to memref<32x16xf32, strided<[32, 1], offset: ?>>
  %src0 = memref.subview %arg0[%offset, 0] [32, 16] [1, 1]
      : memref<64x32xf32> to memref<32x16xf32, strided<[32, 1], offset: ?>>
  %src1 = memref.subview %arg1[%offset, 16] [32, 16] [1, 1]
      : memref<64x32xf32> to memref<32x16xf32, strided<[32, 1], offset: ?>>
  hivm.hir.load ins(%src0 : memref<32x16xf32, strided<[32, 1], offset: ?>>) outs(%dst0 : memref<32x16xf32, strided<[32, 1], offset: ?>>)
  hivm.hir.load ins(%src1 : memref<32x16xf32, strided<[32, 1], offset: ?>>) outs(%dst1 : memref<32x16xf32, strided<[32, 1], offset: ?>>)
  %t = bufferization.to_tensor %cast restrict writable : memref<64x32xf32>
  %s = tensor.extract_slice %t[%offset, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %s : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_subview_shared_by_mark_and_load(
    %arg0: memref<64x32xf32>, %offset: index) -> (tensor<32x32xf32>, tensor<32x32xf32>) {
  %alloc = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %cast = memref.memory_space_cast %alloc
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  %tile = memref.subview %cast[%offset, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
  annotation.mark %tile {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}
      : memref<32x32xf32, strided<[32, 1], offset: ?>>
  %src = memref.subview %arg0[%offset, 0] [32, 32] [1, 1]
      : memref<64x32xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
  hivm.hir.load ins(%src : memref<32x32xf32, strided<[32, 1], offset: ?>>) outs(%tile : memref<32x32xf32, strided<[32, 1], offset: ?>>)
  %t0 = bufferization.to_tensor %cast restrict writable : memref<64x32xf32>
  %t1 = bufferization.to_tensor %cast restrict writable : memref<64x32xf32>
  %s0 = tensor.extract_slice %t0[%offset, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  %s1 = tensor.extract_slice %t1[%offset, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %s0, %s1 : tensor<32x32xf32>, tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_propagate_down_subview_dropped_dim(
    %index: index, %offset: index) -> tensor<16x128xf32> {
  %alloc = memref.alloc() : memref<2x16x128xf32>
  %ucc = builtin.unrealized_conversion_cast %alloc, %offset
      : memref<2x16x128xf32>, index to memref<2x32x128xf32>
      {bubble_up_propagate_down, tiling_dim_info = [1 : index, -9223372036854775808 : index, 16 : index]}
  %subview = memref.subview %ucc[%index, 0, 0] [1, 32, 128] [1, 1, 1]
      : memref<2x32x128xf32> to memref<32x128xf32, strided<[128, 1], offset: ?>>
  %tensor = bufferization.to_tensor %subview restrict writable : memref<32x128xf32, strided<[128, 1], offset: ?>>
  %slice = tensor.extract_slice %tensor[%offset, 0] [16, 128] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<32x128xf32> to tensor<16x128xf32>
  return %slice : tensor<16x128xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_select_alloc(%arg0: memref<64x32xf32>, %cond: i1) -> tensor<32x32xf32> {
  %alloc0 = memref.alloc() : memref<64x32xf32>
  %alloc1 = memref.alloc() : memref<64x32xf32>
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%alloc0 : memref<64x32xf32>)
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%alloc1 : memref<64x32xf32>)
  %sel = arith.select %cond, %alloc0, %alloc1 : memref<64x32xf32>
  %tensor = bufferization.to_tensor %sel restrict writable : memref<64x32xf32>
  %slice = tensor.extract_slice %tensor[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %slice : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_select_memspace_cast(%arg0: memref<64x32xf32>, %cond: i1) -> tensor<32x32xf32> {
  %alloc0 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %alloc1 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %cast0 = memref.memory_space_cast %alloc0
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  %cast1 = memref.memory_space_cast %alloc1
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%cast0 : memref<64x32xf32>)
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%cast1 : memref<64x32xf32>)
  %sel = arith.select %cond, %cast0, %cast1 : memref<64x32xf32>
  %tensor = bufferization.to_tensor %sel restrict writable : memref<64x32xf32>
  %slice = tensor.extract_slice %tensor[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %slice : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_nested_select_memspace_cast(
    %arg0: memref<64x32xf32>, %cond0: i1, %cond1: i1) -> tensor<32x32xf32> {
  %alloc0 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %alloc1 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %alloc2 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %cast0 = memref.memory_space_cast %alloc0
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  %cast1 = memref.memory_space_cast %alloc1
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  %cast2 = memref.memory_space_cast %alloc2
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%cast0 : memref<64x32xf32>)
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%cast1 : memref<64x32xf32>)
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%cast2 : memref<64x32xf32>)
  %sel0 = arith.select %cond0, %cast1, %cast0 : memref<64x32xf32>
  %sel1 = arith.select %cond1, %cast2, %sel0 : memref<64x32xf32>
  %tensor = bufferization.to_tensor %sel1 restrict writable : memref<64x32xf32>
  %slice = tensor.extract_slice %tensor[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %slice : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_if_alloc(%arg0: memref<64x32xf32>, %cond: i1) -> tensor<32x32xf32> {
  %alloc0 = memref.alloc() : memref<64x32xf32>
  %alloc1 = memref.alloc() : memref<64x32xf32>
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%alloc0 : memref<64x32xf32>)
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%alloc1 : memref<64x32xf32>)
  %sel = scf.if %cond -> memref<64x32xf32> {
    scf.yield %alloc0 : memref<64x32xf32>
  } else {
    scf.yield %alloc1 : memref<64x32xf32>
  }
  %tensor = bufferization.to_tensor %sel restrict writable : memref<64x32xf32>
  %slice = tensor.extract_slice %tensor[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %slice : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_if_memspace_cast(%arg0: memref<64x32xf32>, %cond: i1) -> tensor<32x32xf32> {
  %alloc0 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %alloc1 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %cast0 = memref.memory_space_cast %alloc0
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  %cast1 = memref.memory_space_cast %alloc1
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%cast0 : memref<64x32xf32>)
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%cast1 : memref<64x32xf32>)
  %sel = scf.if %cond -> memref<64x32xf32> {
    scf.yield %cast0 : memref<64x32xf32>
  } else {
    scf.yield %cast1 : memref<64x32xf32>
  }
  %tensor = bufferization.to_tensor %sel restrict writable : memref<64x32xf32>
  %slice = tensor.extract_slice %tensor[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %slice : tensor<32x32xf32>
}

// -----
// CHECK: Successfully bubble up bufferization
func.func @bubble_up_nested_if_memspace_cast(
    %arg0: memref<64x32xf32>, %cond0: i1, %cond1: i1) -> tensor<32x32xf32> {
  %alloc0 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %alloc1 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %alloc2 = memref.alloc() : memref<64x32xf32, #hivm.address_space<ub>>
  %cast0 = memref.memory_space_cast %alloc0
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  %cast1 = memref.memory_space_cast %alloc1
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  %cast2 = memref.memory_space_cast %alloc2
      : memref<64x32xf32, #hivm.address_space<ub>> to memref<64x32xf32>
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%cast0 : memref<64x32xf32>)
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%cast1 : memref<64x32xf32>)
  hivm.hir.load ins(%arg0 : memref<64x32xf32>) outs(%cast2 : memref<64x32xf32>)
  %sel0 = scf.if %cond0 -> memref<64x32xf32> {
    scf.yield %cast1 : memref<64x32xf32>
  } else {
    scf.yield %cast0 : memref<64x32xf32>
  }
  %sel1 = scf.if %cond1 -> memref<64x32xf32> {
    scf.yield %cast2 : memref<64x32xf32>
  } else {
    scf.yield %sel0 : memref<64x32xf32>
  }
  %tensor = bufferization.to_tensor %sel1 restrict writable : memref<64x32xf32>
  %slice = tensor.extract_slice %tensor[32, 0] [32, 32] [1, 1] {to_be_bubbled_slice = 0 : i64}
      : tensor<64x32xf32> to tensor<32x32xf32>
  return %slice : tensor<32x32xf32>
}

// -----
// CHECK-LABEL: func.func @down_space(
// CHECK: %[[UB:.*]] = memref.memory_space_cast %{{.*}} : memref<16xf32, strided<[1], offset: 16>> to memref<16xf32, strided<[1], offset: 16>, #hivm.address_space<ub>>
// CHECK: annotation.mark %[[UB]]
func.func @down_space(%tile: memref<16xf32, strided<[1], offset: 16>>) {
  %down = builtin.unrealized_conversion_cast %tile : memref<16xf32, strided<[1], offset: 16>> to memref<32xf32> {bubble_up_propagate_down, tiling_dim_info = [0 : index, 16 : index, 16 : index]}
  %ub = memref.memory_space_cast %down : memref<32xf32> to memref<32xf32, #hivm.address_space<ub>>
  annotation.mark %ub : memref<32xf32, #hivm.address_space<ub>>
  return
}

// -----
// CHECK-LABEL: func.func @indexed_load_layout(
// CHECK-SAME: %[[BASE:[^:]+]]: memref<32xf32, strided<[1], offset: ?>>, %[[IDX:[^:]+]]: tensor<8xi32>
// CHECK: hivm.hir.gather_load ins(%[[BASE]] : memref<32xf32, strided<[1], offset: ?>>, %[[IDX]] : tensor<8xi32>
// CHECK: hivm.hir.indirect_load ins(%[[BASE]] : memref<32xf32, strided<[1], offset: ?>>, %[[IDX]] : tensor<8xi32>
func.func @indexed_load_layout(%base: memref<32xf32, strided<[1], offset: ?>>, %indices: tensor<8xi32>, %init: tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>) {
  %one = arith.constant 1 : i32
  %link = builtin.unrealized_conversion_cast %base : memref<32xf32, strided<[1], offset: ?>> to memref<32xf32> {bubble_up_propagate_layout_down}
  %g = hivm.hir.gather_load ins(%link : memref<32xf32>, %indices : tensor<8xi32>, %one : i32) outs(%init : tensor<8xf32>) -> tensor<8xf32>
  %i = hivm.hir.indirect_load ins(%link : memref<32xf32>, %indices : tensor<8xi32>) outs(%init : tensor<8xf32>) -> tensor<8xf32>
  return %g, %i : tensor<8xf32>, tensor<8xf32>
}
