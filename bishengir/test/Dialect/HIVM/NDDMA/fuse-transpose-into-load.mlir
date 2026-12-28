// RUN: bishengir-opt %s -hivm-fuse-transpose-into-load --split-input-file | FileCheck %s

// Legacy pad_mode does not initialize [offset + size, rootLast) or zero-sized
// loads, so keep the fill with its original guard without offset != 0 gating
// and without expanding dest.
// CHECK-LABEL: func.func @fuse_load_with_dyn_size
// CHECK:       %[[NEW:.*]] = memref.alloc() : memref<256x128xbf16>
// CHECK-NOT:   arith.cmpi ne
// CHECK:       scf.if
// CHECK:         linalg.fill ins(%{{.*}} : bf16) outs(%[[NEW]] : memref<256x128xbf16>)
// Dynamic last-dim offset: keep fill, do not expand dest to rootLast-offset.
// CHECK-NOT:   arith.subi
// CHECK:       %[[res:.*]] = bufferization.to_tensor
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<256x?xbf16, strided<[1, 256], offset: ?>>)
// CHECK-SAME:                outs(%{{.*}} : memref<256x?xbf16, strided<[128, 1], offset: ?>>)
// CHECK-NOT:   transpose
// CHECK:       return %[[res]] : tensor<256x128xbf16>
func.func @fuse_load_with_dyn_size(%arg0: memref<?xbf16>, %arg1: index, %arg2: index, %arg3: index, %arg4: i1) -> tensor<256x128xbf16> {
  %c128 = arith.constant 128 : index
  %cst = arith.constant 0.000000e+00 : bf16
  %alloc = memref.alloc() : memref<128x256xbf16>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [128, 256], strides: [256, 1] : memref<?xbf16> to memref<128x256xbf16, strided<[256, 1], offset: ?>>
  %subview = memref.subview %reinterpret_cast[0, 0] [%arg3, 256] [1, 1] : memref<128x256xbf16, strided<[256, 1], offset: ?>> to memref<?x256xbf16, strided<[256, 1], offset: ?>>
  %subview_0 = memref.subview %alloc[%arg2, 0] [%arg3, 256] [1, 1] : memref<128x256xbf16> to memref<?x256xbf16, strided<[256, 1], offset: ?>>
  %0 = arith.cmpi slt, %arg3, %c128 : index
  %1 = arith.ori %arg4, %0 : i1
  scf.if %1 {
    linalg.fill ins(%cst : bf16) outs(%alloc : memref<128x256xbf16>)
  }
  hivm.hir.load ins(%subview : memref<?x256xbf16, strided<[256, 1], offset: ?>>) outs(%subview_0 : memref<?x256xbf16, strided<[256, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst : bf16
  %2 = bufferization.to_tensor %alloc restrict writable : memref<128x256xbf16>
  %3 = tensor.empty() : tensor<256x128xbf16>
  %transposed = linalg.transpose ins(%2 : tensor<128x256xbf16>) outs(%3 : tensor<256x128xbf16>) permutation = [1, 0]
  return %transposed : tensor<256x128xbf16>
}

// -----

// Same last-dim-only pad as fuse_load_with_dyn_size, with dest row offset
// IndexBound-proven 0 (`%arg2 - %arg2`). Dynamic %arg3 can still be < 128 or
// 0, so keep the fill with its original guard and do not expand last dim.
// CHECK-LABEL: func.func @fuse_load_last_dim_proven_zero_offset
// CHECK:       %[[NEW:.*]] = memref.alloc() : memref<256x128xbf16>
// CHECK-NOT:   arith.cmpi ne
// CHECK:       scf.if
// CHECK:         linalg.fill ins(%{{.*}} : bf16) outs(%[[NEW]] : memref<256x128xbf16>)
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<256x?xbf16, strided<[1, 256], offset: ?>>)
// CHECK-SAME:                outs(%{{.*}} : memref<256x?xbf16, strided<[128, 1], offset: ?>>)
// CHECK-NOT:   transpose
// CHECK:       return %{{.*}} : tensor<256x128xbf16>
func.func @fuse_load_last_dim_proven_zero_offset(%arg0: memref<?xbf16>, %arg1: index, %arg2: index, %arg3: index, %arg4: i1) -> tensor<256x128xbf16> {
  %c128 = arith.constant 128 : index
  %cst = arith.constant 0.000000e+00 : bf16
  %alloc = memref.alloc() : memref<128x256xbf16>
  %off = arith.subi %arg2, %arg2 : index
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [128, 256], strides: [256, 1] : memref<?xbf16> to memref<128x256xbf16, strided<[256, 1], offset: ?>>
  %subview = memref.subview %reinterpret_cast[0, 0] [%arg3, 256] [1, 1] : memref<128x256xbf16, strided<[256, 1], offset: ?>> to memref<?x256xbf16, strided<[256, 1], offset: ?>>
  %subview_0 = memref.subview %alloc[%off, 0] [%arg3, 256] [1, 1] : memref<128x256xbf16> to memref<?x256xbf16, strided<[256, 1], offset: ?>>
  %0 = arith.cmpi slt, %arg3, %c128 : index
  %1 = arith.ori %arg4, %0 : i1
  scf.if %1 {
    linalg.fill ins(%cst : bf16) outs(%alloc : memref<128x256xbf16>)
  }
  hivm.hir.load ins(%subview : memref<?x256xbf16, strided<[256, 1], offset: ?>>) outs(%subview_0 : memref<?x256xbf16, strided<[256, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst : bf16
  %2 = bufferization.to_tensor %alloc restrict writable : memref<128x256xbf16>
  %3 = tensor.empty() : tensor<256x128xbf16>
  %transposed = linalg.transpose ins(%2 : tensor<128x256xbf16>) outs(%3 : tensor<256x128xbf16>) permutation = [1, 0]
  return %transposed : tensor<256x128xbf16>
}

// -----

// CHECK-LABEL: func.func @fuse_load_with_min_max_bounded_sizes
// CHECK:       %[[ALLOC:.*]] = memref.alloc() : memref<32x32xf16>
// CHECK:       linalg.fill ins(%{{.*}} : f16) outs(%[[ALLOC]] : memref<32x32xf16>)
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<?x?xf16, strided<[1, 128], offset: ?>>)
// CHECK-SAME:                outs(%{{.*}} : memref<?x32xf16, strided<[32, 1]>>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<32x32xf16>
func.func @fuse_load_with_min_max_bounded_sizes(%arg0: memref<?xf16>, %arg1: index, %arg2: index, %arg3: index) -> tensor<32x32xf16> {
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<32x32xf16>
  linalg.fill ins(%cst : f16) outs(%alloc : memref<32x32xf16>)
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [32, 32], strides: [128, 1] : memref<?xf16> to memref<32x32xf16, strided<[128, 1], offset: ?>>
  %0 = arith.maxsi %arg2, %c0 : index
  %1 = arith.minsi %0, %c32 : index
  %2 = arith.maxsi %arg3, %c0 : index
  %3 = arith.minsi %2, %c32 : index
  %subview = memref.subview %reinterpret_cast[0, 0] [%1, %3] [1, 1] : memref<32x32xf16, strided<[128, 1], offset: ?>> to memref<?x?xf16, strided<[128, 1], offset: ?>>
  %subview_0 = memref.subview %alloc[0, 0] [%1, %3] [1, 1] : memref<32x32xf16> to memref<?x?xf16, strided<[32, 1]>>
  hivm.hir.load ins(%subview : memref<?x?xf16, strided<[128, 1], offset: ?>>) outs(%subview_0 : memref<?x?xf16, strided<[32, 1]>>) pad_mode = <PadValue> pad_value = %cst : f16
  %4 = bufferization.to_tensor %alloc restrict writable : memref<32x32xf16>
  %5 = tensor.empty() : tensor<32x32xf16>
  %transposed = linalg.transpose ins(%4 : tensor<32x32xf16>) outs(%5 : tensor<32x32xf16>) permutation = [1, 0]
  return %transposed : tensor<32x32xf16>
}

// -----

// CHECK-LABEL: func.func @fuse_loop_tail_rank_reduced_dst_with_bounded_sizes
// CHECK:       scf.for
// CHECK:       %[[ALLOC:.*]] = memref.alloc() : memref<2x32x32xf16>
// CHECK:       %[[READ:.*]] = memref.subview %[[ALLOC]][%{{.*}}, 0, 0] [1, 32, 32] [1, 1, 1] : memref<2x32x32xf16> to memref<32x32xf16, strided<[32, 1], offset: ?>>
// CHECK:       %[[RETURN:.*]] = bufferization.to_tensor %[[READ]] restrict writable : memref<32x32xf16, strided<[32, 1], offset: ?>>
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<?x?xf16, strided<[1, 128], offset: ?>>)
// CHECK-SAME:                outs(%{{.*}} : memref<?x32xf16, strided<[32, 1], offset: ?>>)
// CHECK-NOT:   linalg.transpose
// CHECK:       scf.yield %[[RETURN]] : tensor<32x32xf16>
#map = affine_map<(d0)[s0] -> (d0 + s0)>
#map1 = affine_map<()[s0, s1, s2] -> (s0 + s1 + s2 * 128)>
#map2 = affine_map<()[s0, s1] -> (-s1 - s0 floordiv 128 + 128)>
#map3 = affine_map<()[s0] -> (-s0 + (s0 floordiv 128) * 128 + 128)>
func.func @fuse_loop_tail_rank_reduced_dst_with_bounded_sizes(%arg0: memref<?xf16>, %arg1: index, %arg2: index, %arg3: index, %arg4: tensor<32x32xf16>) -> tensor<32x32xf16> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c32 = arith.constant 32 : index
  %c0_i32 = arith.constant 0 : i32
  %c32_i32 = arith.constant 32 : i32
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<2x32x32xf16>
  %0 = scf.for %arg5 = %c0 to %c2 step %c1 iter_args(%arg6 = %arg4) -> (tensor<32x32xf16>) {
    %subview = memref.subview %alloc[%arg5, 0, 0] [1, 32, 32] [1, 1, 1] : memref<2x32x32xf16> to memref<32x32xf16, strided<[32, 1], offset: ?>>
    %1 = affine.apply #map(%arg5)[%arg2]
    %2 = arith.index_cast %1 : index to i32
    %3 = arith.muli %2, %c32_i32 : i32
    %4 = arith.maxsi %3, %c0_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = affine.apply #map1()[%5, %arg1, %arg3]
    %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%6], sizes: [32, 32], strides: [128, 1] : memref<?xf16> to memref<32x32xf16, strided<[128, 1], offset: ?>>
    %7 = affine.apply #map2()[%5, %arg3]
    %8 = arith.maxsi %7, %c0 : index
    %9 = arith.minsi %8, %c32 : index
    %10 = affine.apply #map3()[%5]
    %11 = arith.maxsi %10, %c0 : index
    %12 = arith.minsi %11, %c32 : index
    %13 = arith.cmpi slt, %9, %c32 : index
    %14 = arith.cmpi slt, %12, %c32 : index
    %15 = arith.ori %13, %14 : i1
    %subview_0 = memref.subview %reinterpret_cast[0, 0] [%9, %12] [1, 1] : memref<32x32xf16, strided<[128, 1], offset: ?>> to memref<?x?xf16, strided<[128, 1], offset: ?>>
    %subview_1 = memref.subview %alloc[%arg5, 0, 0] [1, %9, %12] [1, 1, 1] : memref<2x32x32xf16> to memref<?x?xf16, strided<[32, 1], offset: ?>>
    scf.if %15 {
      linalg.fill ins(%cst : f16) outs(%alloc : memref<2x32x32xf16>)
    }
    hivm.hir.load ins(%subview_0 : memref<?x?xf16, strided<[128, 1], offset: ?>>) outs(%subview_1 : memref<?x?xf16, strided<[32, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst : f16
    %16 = bufferization.to_tensor %subview restrict writable : memref<32x32xf16, strided<[32, 1], offset: ?>>
    %17 = tensor.empty() : tensor<32x32xf16>
    %transposed = linalg.transpose ins(%16 : tensor<32x32xf16>) outs(%17 : tensor<32x32xf16>) permutation = [1, 0]
    scf.yield %transposed : tensor<32x32xf16>
  }
  return %0 : tensor<32x32xf16>
}

// -----

// Generic fill is not linalg.fill; inspectLoadUses must reject it so the
// transpose is not fused.
// CHECK-LABEL: func.func @fuse_load_with_generic_fill
// CHECK:       linalg.generic
// CHECK:       hivm.hir.load
// CHECK:       linalg.transpose
func.func @fuse_load_with_generic_fill(%arg0: memref<?xf16>, %arg1: index, %arg2: index) -> tensor<32x32xf16> {
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<2x32x32xf16>
  linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} outs(%alloc : memref<2x32x32xf16>) {
  ^bb0(%out: f16):
    linalg.yield %cst : f16
  }
  %subview = memref.subview %alloc[%arg2, 0, 0] [1, 32, 32] [1, 1, 1] : memref<2x32x32xf16> to memref<32x32xf16, strided<[32, 1], offset: ?>>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [32, 32], strides: [128, 1] : memref<?xf16> to memref<32x32xf16, strided<[128, 1], offset: ?>>
  hivm.hir.load ins(%reinterpret_cast : memref<32x32xf16, strided<[128, 1], offset: ?>>) outs(%subview : memref<32x32xf16, strided<[32, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst : f16
  %subview_0 = memref.subview %alloc[%arg2, 0, 0] [1, 32, 32] [1, 1, 1] : memref<2x32x32xf16> to memref<32x32xf16, strided<[32, 1], offset: ?>>
  %0 = bufferization.to_tensor %subview_0 restrict writable : memref<32x32xf16, strided<[32, 1], offset: ?>>
  %1 = tensor.empty() : tensor<32x32xf16>
  %transposed = linalg.transpose ins(%0 : tensor<32x32xf16>) outs(%1 : tensor<32x32xf16>) permutation = [1, 0]
  return %transposed : tensor<32x32xf16>
}

// -----

// CHECK-LABEL: func.func @fuse_load_dst_with_rank_reduce_subview
// CHECK:       %[[res:.*]] = bufferization.to_tensor
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<32x32xf16, strided<[1, 128], offset: ?>>)
// CHECK-SAME:                outs(%{{.*}} : memref<32x32xf16, strided<[32, 1], offset: ?>>)
// CHECK-NOT:   transpose
// CHECK:       return %[[res]] : tensor<32x32xf16>
func.func @fuse_load_dst_with_rank_reduce_subview(%arg0: memref<?xf16>, %arg1: index, %arg2: index) -> tensor<32x32xf16> {
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<2x32x32xf16>
  linalg.fill ins(%cst : f16) outs(%alloc : memref<2x32x32xf16>)
  %subview = memref.subview %alloc[%arg2, 0, 0] [1, 32, 32] [1, 1, 1] : memref<2x32x32xf16> to memref<32x32xf16, strided<[32, 1], offset: ?>>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [32, 32], strides: [128, 1] : memref<?xf16> to memref<32x32xf16, strided<[128, 1], offset: ?>>
  hivm.hir.load ins(%reinterpret_cast : memref<32x32xf16, strided<[128, 1], offset: ?>>) outs(%subview : memref<32x32xf16, strided<[32, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst : f16
  %subview_0 = memref.subview %alloc[%arg2, 0, 0] [1, 32, 32] [1, 1, 1] : memref<2x32x32xf16> to memref<32x32xf16, strided<[32, 1], offset: ?>>
  %0 = bufferization.to_tensor %subview_0 restrict writable : memref<32x32xf16, strided<[32, 1], offset: ?>>
  %1 = tensor.empty() : tensor<32x32xf16>
  %transposed = linalg.transpose ins(%0 : tensor<32x32xf16>) outs(%1 : tensor<32x32xf16>) permutation = [1, 0]
  return %transposed : tensor<32x32xf16>
}

// -----

// CHECK-LABEL: func.func @fuse_load_dst_with_rank_reduce_rectangular
func.func @fuse_load_dst_with_rank_reduce_rectangular(%arg0: memref<?xf16>, %arg1: index, %arg2: index) -> tensor<32x16xf16> {
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<2x16x32xf16>
  linalg.fill ins(%cst : f16) outs(%alloc : memref<2x16x32xf16>)
  %subview = memref.subview %alloc[%arg2, 0, 0] [1, 16, 32] [1, 1, 1] : memref<2x16x32xf16> to memref<16x32xf16, strided<[32, 1], offset: ?>>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [16, 32], strides: [128, 1] : memref<?xf16> to memref<16x32xf16, strided<[128, 1], offset: ?>>
  hivm.hir.load ins(%reinterpret_cast : memref<16x32xf16, strided<[128, 1], offset: ?>>) outs(%subview : memref<16x32xf16, strided<[32, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst : f16
  %subview_0 = memref.subview %alloc[%arg2, 0, 0] [1, 16, 32] [1, 1, 1] : memref<2x16x32xf16> to memref<16x32xf16, strided<[32, 1], offset: ?>>
  %0 = bufferization.to_tensor %subview_0 restrict writable : memref<16x32xf16, strided<[32, 1], offset: ?>>
  %1 = tensor.empty() : tensor<32x16xf16>
  %transposed = linalg.transpose ins(%0 : tensor<16x32xf16>) outs(%1 : tensor<32x16xf16>) permutation = [1, 0]
  return %transposed : tensor<32x16xf16>
}

// -----

// CHECK-LABEL: func.func @fuse_load_rectangular_padded_dst_nested_src_subview
// CHECK:       %[[res:.*]] = bufferization.to_tensor
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<?x?xbf16, strided<[1, 128], offset: ?>>)
// CHECK-SAME:                outs(%{{.*}} : memref<?x?xbf16, strided<[64, 1], offset: ?>>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %[[res]] : tensor<32x64xbf16>
func.func @fuse_load_rectangular_padded_dst_nested_src_subview(%arg0: memref<?xbf16>, %arg1: index, %arg2: index, %arg3: index, %arg4: i32, %arg5: index) -> tensor<32x64xbf16> {
  %c0 = arith.constant 0 : index
  %c0_i32 = arith.constant 0 : i32
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %cst = arith.constant 0.000000e+00 : bf16
  %col_base = affine.apply affine_map<()[s0] -> (s0 * 32)>()[%arg5]
  %col_limit = affine.apply affine_map<()[s0] -> (s0 * 32 + 32)>()[%arg5]
  %alloc = memref.alloc() : memref<64x32xbf16>
  %row_max = arith.maxsi %arg3, %c0 : index
  %row_extent = arith.minsi %row_max, %c64 : index
  %col_max = arith.maxsi %arg2, %c0 : index
  %col_extent = arith.minsi %col_max, %c64 : index
  %row_pad = arith.subi %c0_i32, %arg4 : i32
  %row_pad_nonneg = arith.maxsi %row_pad, %c0_i32 : i32
  %row_off = arith.index_cast %row_pad_nonneg : i32 to index
  %dst_row = arith.minsi %row_off, %row_extent : index
  %col_pad = arith.minsi %arg5, %col_extent : index
  %col_pad2 = arith.minsi %col_pad, %col_extent : index
  %row_size = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%row_extent, %dst_row]
  %col_size_src = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%col_extent, %col_pad2]
  %src_col_size = arith.minsi %col_base, %col_size_src : index
  %src_col_size2 = affine.apply affine_map<()[s0, s1, s2] -> (-s0 + s1 - s2)>()[%src_col_size, %col_extent, %col_pad2]
  %src_col_size3 = arith.minsi %src_col_size2, %c32 : index
  %dst_col_base = arith.maxsi %col_pad2, %col_base : index
  %dst_col_bound = arith.minsi %col_extent, %col_limit : index
  %dst_col_max = arith.maxsi %dst_col_base, %dst_col_bound : index
  %dst_col_size = affine.apply affine_map<()[s0, s1] -> (s0 - s1)>()[%dst_col_max, %dst_col_base]
  %dst_col_off = affine.apply affine_map<()[s0, s1] -> (s0 - s1 * 32)>()[%dst_col_base, %arg5]
  %needs_fill = arith.cmpi slt, %row_size, %c64 : index
  linalg.fill ins(%cst : bf16) outs(%alloc : memref<64x32xbf16>)
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [64, 64], strides: [128, 1] : memref<?xbf16> to memref<64x64xbf16, strided<[128, 1], offset: ?>>
  %subview = memref.subview %reinterpret_cast[0, %col_base] [64, 32] [1, 1] : memref<64x64xbf16, strided<[128, 1], offset: ?>> to memref<64x32xbf16, strided<[128, 1], offset: ?>>
  %subview_0 = memref.subview %subview[0, 0] [%row_size, %src_col_size3] [1, 1] : memref<64x32xbf16, strided<[128, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1], offset: ?>>
  %subview_1 = memref.subview %alloc[%dst_row, %dst_col_off] [%row_size, %dst_col_size] [1, 1] : memref<64x32xbf16> to memref<?x?xbf16, strided<[32, 1], offset: ?>>
  scf.if %needs_fill {
    linalg.fill ins(%cst : bf16) outs(%alloc : memref<64x32xbf16>)
  }
  hivm.hir.load ins(%subview_0 : memref<?x?xbf16, strided<[128, 1], offset: ?>>) outs(%subview_1 : memref<?x?xbf16, strided<[32, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst : bf16
  %5 = bufferization.to_tensor %alloc restrict writable : memref<64x32xbf16>
  %6 = tensor.empty() : tensor<32x64xbf16>
  %transposed = linalg.transpose ins(%5 : tensor<64x32xbf16>) outs(%6 : tensor<32x64xbf16>) permutation = [1, 0]
  return %transposed : tensor<32x64xbf16>
}

// -----

// CHECK-LABEL: func.func @no_fuse_load_with_padding
// CHECK: linalg.transpose
func.func @no_fuse_load_with_padding(%arg0: memref<?xf16>, %arg1: index, %arg2: index) -> tensor<32x32xf16> {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<2x32x32xf16>
  linalg.fill ins(%cst : f16) outs(%alloc : memref<2x32x32xf16>)
  %subview = memref.subview %alloc[%arg2, 0, 0] [1, 32, 32] [1, 1, 1] : memref<2x32x32xf16> to memref<32x32xf16, strided<[32, 1], offset: ?>>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [32, 32], strides: [128, 1] : memref<?xf16> to memref<32x32xf16, strided<[128, 1], offset: ?>>
  hivm.hir.load ins(%reinterpret_cast : memref<32x32xf16, strided<[128, 1], offset: ?>>) outs(%subview : memref<32x32xf16, strided<[32, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst : f16 left_padding_num = %c0 : index
  %subview_0 = memref.subview %alloc[%arg2, 0, 0] [1, 32, 32] [1, 1, 1] : memref<2x32x32xf16> to memref<32x32xf16, strided<[32, 1], offset: ?>>
  %0 = bufferization.to_tensor %subview_0 restrict writable : memref<32x32xf16, strided<[32, 1], offset: ?>>
  %1 = tensor.empty() : tensor<32x32xf16>
  %transposed = linalg.transpose ins(%0 : tensor<32x32xf16>) outs(%1 : tensor<32x32xf16>) permutation = [1, 0]
  return %transposed : tensor<32x32xf16>
}

// CHECK-LABEL: func.func @no_fuse_multi_use_to_tensor
// CHECK: linalg.transpose
func.func @no_fuse_multi_use_to_tensor(%arg0: memref<?xf16>, %arg1: index, %arg2: index) -> (tensor<32x32xf16>, tensor<32x32xf16>) {
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<2x32x32xf16>
  linalg.fill ins(%cst : f16) outs(%alloc : memref<2x32x32xf16>)
  %subview = memref.subview %alloc[%arg2, 0, 0] [1, 32, 32] [1, 1, 1] : memref<2x32x32xf16> to memref<32x32xf16, strided<[32, 1], offset: ?>>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [32, 32], strides: [128, 1] : memref<?xf16> to memref<32x32xf16, strided<[128, 1], offset: ?>>
  hivm.hir.load ins(%reinterpret_cast : memref<32x32xf16, strided<[128, 1], offset: ?>>) outs(%subview : memref<32x32xf16, strided<[32, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst : f16
  %subview_0 = memref.subview %alloc[%arg2, 0, 0] [1, 32, 32] [1, 1, 1] : memref<2x32x32xf16> to memref<32x32xf16, strided<[32, 1], offset: ?>>
  %0 = bufferization.to_tensor %subview_0 restrict writable : memref<32x32xf16, strided<[32, 1], offset: ?>>
  %1 = tensor.empty() : tensor<32x32xf16>
  %transposed = linalg.transpose ins(%0 : tensor<32x32xf16>) outs(%1 : tensor<32x32xf16>) permutation = [1, 0]
  return %transposed, %0 : tensor<32x32xf16>, tensor<32x32xf16>
}

// -----

// Same partial last-dim case as fuse_load_with_dyn_size; keep the fill with
// its original unlikely guard and transfer the multi_buffer mark without
// gating on offset != 0.
// CHECK-LABEL: func.func @fuse_load_with_multibuffer_annotation
// CHECK:       %[[NEW:.*]] = memref.alloc() : memref<128x32xbf16>
// CHECK-NOT:   arith.cmpi ne
// CHECK:       scf.if
// CHECK:         linalg.fill ins(%{{.*}} : bf16) outs(%[[NEW]] : memref<128x32xbf16>)
// CHECK:       } {hivm.unlikely_condition}
// CHECK:       annotation.mark %[[NEW]] {hivm.multi_buffer = 2 : i32}
// CHECK:       %[[res:.*]] = bufferization.to_tensor
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<128x?xbf16, strided<[1, 4096], offset: ?>>)
// CHECK-SAME:                outs(%{{.*}} : memref<128x?xbf16, strided<[32, 1], offset: ?>>)
// CHECK-NOT:   transpose
// CHECK:       return %[[res]] : tensor<128x32xbf16>
func.func @fuse_load_with_multibuffer_annotation(%arg0: memref<?xbf16>, %arg1: index, %arg2: index, %arg3: index, %arg4: i1) -> tensor<128x32xbf16> {
  %c32 = arith.constant 32 : index
  %cst = arith.constant 0.000000e+00 : bf16
  %alloc = memref.alloc() : memref<32x128xbf16>
  annotation.mark %alloc {hivm.multi_buffer = 2 : i32} : memref<32x128xbf16>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [32, 128], strides: [4096, 1] : memref<?xbf16> to memref<32x128xbf16, strided<[4096, 1], offset: ?>>
  %subview = memref.subview %reinterpret_cast[0, 0] [%arg3, 128] [1, 1] : memref<32x128xbf16, strided<[4096, 1], offset: ?>> to memref<?x128xbf16, strided<[4096, 1], offset: ?>>
  %subview_0 = memref.subview %alloc[%arg2, 0] [%arg3, 128] [1, 1] : memref<32x128xbf16> to memref<?x128xbf16, strided<[128, 1], offset: ?>>
  %0 = arith.cmpi slt, %arg3, %c32 : index
  %1 = arith.ori %arg4, %0 : i1
  scf.if %1 {
    linalg.fill ins(%cst : bf16) outs(%alloc : memref<32x128xbf16>)
  } {hivm.unlikely_condition}
  hivm.hir.load ins(%subview : memref<?x128xbf16, strided<[4096, 1], offset: ?>>) outs(%subview_0 : memref<?x128xbf16, strided<[128, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst : bf16
  %2 = bufferization.to_tensor %alloc restrict writable : memref<32x128xbf16>
  %3 = tensor.empty() : tensor<128x32xbf16>
  %transposed = linalg.transpose ins(%2 : tensor<32x128xbf16>) outs(%3 : tensor<128x32xbf16>) permutation = [1, 0]
  return %transposed : tensor<128x32xbf16>
}

// -----

// Full static tile (src and dst both cover the 32x16 root): drop fill, no
// expand, no runtime offset gate.
// CHECK-LABEL: func.func @fuse_load_transfer_multi_buffer_mark
// CHECK:       %[[NEW_ALLOC:.*]] = memref.alloc() : memref<32x16xf16>
// CHECK:       annotation.mark %[[NEW_ALLOC]] {hivm.multi_buffer = 2 : i32} : memref<32x16xf16>
// CHECK-NOT:   arith.cmpi ne
// CHECK-NOT:   linalg.fill
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<32x16xf16, strided<[1, 128], offset: ?>>)
// CHECK-SAME:                outs(%[[NEW_ALLOC]] : memref<32x16xf16>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<32x16xf16>
func.func @fuse_load_transfer_multi_buffer_mark(%arg0: memref<?xf16>, %arg1: index) -> tensor<32x16xf16> {
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<16x32xf16>
  annotation.mark %alloc {hivm.multi_buffer = 2 : i32} : memref<16x32xf16>
  linalg.fill ins(%cst : f16) outs(%alloc : memref<16x32xf16>)
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [16, 32], strides: [128, 1] : memref<?xf16> to memref<16x32xf16, strided<[128, 1], offset: ?>>
  hivm.hir.load ins(%reinterpret_cast : memref<16x32xf16, strided<[128, 1], offset: ?>>) outs(%alloc : memref<16x32xf16>) pad_mode = <PadValue> pad_value = %cst : f16 eviction_policy = <EvictFirst>
  %0 = bufferization.to_tensor %alloc restrict writable : memref<16x32xf16>
  %1 = tensor.empty() : tensor<32x16xf16>
  %transposed = linalg.transpose ins(%0 : tensor<16x32xf16>) outs(%1 : tensor<32x16xf16>) permutation = [1, 0]
  return %transposed : tensor<32x16xf16>
}

// -----

// CHECK-LABEL: func.func @fuse_load_transfer_mark_rank_reduced_subview
// CHECK:       %[[NEW_ALLOC:.*]] = memref.alloc() : memref<2x64x32xf16>
// CHECK:       annotation.mark %[[NEW_ALLOC]] {hivm.multi_buffer = 2 : i32} : memref<2x64x32xf16>
// CHECK-NOT:   linalg.fill
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<64x32xf16, strided<[1, 128], offset: ?>>)
// CHECK-SAME:                outs(%{{.*}} : memref<64x32xf16, strided<[32, 1], offset: ?>>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<64x32xf16>
func.func @fuse_load_transfer_mark_rank_reduced_subview(%arg0: memref<?xf16>, %arg1: index, %arg2: index) -> tensor<64x32xf16> {
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<2x32x64xf16>
  annotation.mark %alloc {hivm.multi_buffer = 2 : i32} : memref<2x32x64xf16>
  linalg.fill ins(%cst : f16) outs(%alloc : memref<2x32x64xf16>)
  %subview = memref.subview %alloc[%arg2, 0, 0] [1, 32, 64] [1, 1, 1] : memref<2x32x64xf16> to memref<32x64xf16, strided<[64, 1], offset: ?>>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [32, 64], strides: [128, 1] : memref<?xf16> to memref<32x64xf16, strided<[128, 1], offset: ?>>
  hivm.hir.load ins(%reinterpret_cast : memref<32x64xf16, strided<[128, 1], offset: ?>>) outs(%subview : memref<32x64xf16, strided<[64, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst : f16 eviction_policy = <EvictFirst>
  %subview_0 = memref.subview %alloc[%arg2, 0, 0] [1, 32, 64] [1, 1, 1] : memref<2x32x64xf16> to memref<32x64xf16, strided<[64, 1], offset: ?>>
  %0 = bufferization.to_tensor %subview_0 restrict writable : memref<32x64xf16, strided<[64, 1], offset: ?>>
  %1 = tensor.empty() : tensor<64x32xf16>
  %transposed = linalg.transpose ins(%0 : tensor<32x64xf16>) outs(%1 : tensor<64x32xf16>) permutation = [1, 0]
  return %transposed : tensor<64x32xf16>
}

// -----

// CHECK-LABEL: func.func @fuse_load_transfer_plain_mark
// CHECK:       %[[NEW_ALLOC:.*]] = memref.alloc() : memref<2x64x32xf16>
// CHECK:       annotation.mark %[[NEW_ALLOC]] {some_other_attr = 1 : i32} : memref<2x64x32xf16>
// CHECK-NOT:   linalg.fill
// CHECK:       hivm.hir.load
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<64x32xf16>
func.func @fuse_load_transfer_plain_mark(%arg0: memref<?xf16>, %arg1: index) -> tensor<64x32xf16> {
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<2x32x64xf16>
  annotation.mark %alloc {some_other_attr = 1 : i32} : memref<2x32x64xf16>
  linalg.fill ins(%cst : f16) outs(%alloc : memref<2x32x64xf16>)
  %subview = memref.subview %alloc[%arg1, 0, 0] [1, 32, 64] [1, 1, 1] : memref<2x32x64xf16> to memref<32x64xf16, strided<[64, 1], offset: ?>>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [32, 64], strides: [128, 1] : memref<?xf16> to memref<32x64xf16, strided<[128, 1], offset: ?>>
  hivm.hir.load ins(%reinterpret_cast : memref<32x64xf16, strided<[128, 1], offset: ?>>) outs(%subview : memref<32x64xf16, strided<[64, 1], offset: ?>>) pad_mode = <PadValue> pad_value = %cst : f16 eviction_policy = <EvictFirst>
  %subview_0 = memref.subview %alloc[%arg1, 0, 0] [1, 32, 64] [1, 1, 1] : memref<2x32x64xf16> to memref<32x64xf16, strided<[64, 1], offset: ?>>
  %0 = bufferization.to_tensor %subview_0 restrict writable : memref<32x64xf16, strided<[64, 1], offset: ?>>
  %1 = tensor.empty() : tensor<64x32xf16>
  %transposed = linalg.transpose ins(%0 : tensor<32x64xf16>) outs(%1 : tensor<64x32xf16>) permutation = [1, 0]
  return %transposed : tensor<64x32xf16>
}

// -----

// GLA k/gk shape: fill the 16x32 dest, DMA a prefix, to_tensor the full
// alloc, then transpose to 32x16. The fill must follow the new dest; otherwise
// pad K lanes are leftover UB.
// CHECK-LABEL: func.func @fuse_load_keep_fill_on_transposed_dst
// CHECK:       %[[NEW:.*]] = memref.alloc() : memref<32x16xbf16>
// CHECK:       linalg.fill ins(%{{.*}} : bf16) outs(%[[NEW]] : memref<32x16xbf16>)
// CHECK-NOT:   arith.cmpi ne
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<?x?xbf16, strided<[1, 32], offset: ?>>)
// CHECK-SAME:                outs(%{{.*}} : memref<?x16xbf16, strided<[16, 1]>>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<32x16xbf16>
func.func @fuse_load_keep_fill_on_transposed_dst(%arg0: memref<?xbf16>, %arg1: index, %arg2: index, %arg3: index) -> tensor<32x16xbf16> {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %cst = arith.constant 0.000000e+00 : bf16
  %alloc = memref.alloc() : memref<16x32xbf16>
  linalg.fill ins(%cst : bf16) outs(%alloc : memref<16x32xbf16>)
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [16, 32], strides: [32, 1] : memref<?xbf16> to memref<16x32xbf16, strided<[32, 1], offset: ?>>
  %0 = arith.maxsi %arg2, %c0 : index
  %1 = arith.minsi %0, %c16 : index
  %2 = arith.maxsi %arg3, %c0 : index
  %3 = arith.minsi %2, %c32 : index
  %subview = memref.subview %reinterpret_cast[0, 0] [%1, %3] [1, 1] : memref<16x32xbf16, strided<[32, 1], offset: ?>> to memref<?x?xbf16, strided<[32, 1], offset: ?>>
  %subview_0 = memref.subview %alloc[0, 0] [%1, %3] [1, 1] : memref<16x32xbf16> to memref<?x?xbf16, strided<[32, 1]>>
  hivm.hir.load ins(%subview : memref<?x?xbf16, strided<[32, 1], offset: ?>>) outs(%subview_0 : memref<?x?xbf16, strided<[32, 1]>>) pad_mode = <PadValue> pad_value = %cst : bf16
  %4 = bufferization.to_tensor %alloc restrict writable : memref<16x32xbf16>
  %5 = tensor.empty() : tensor<32x16xbf16>
  %transposed = linalg.transpose ins(%4 : tensor<16x32xbf16>) outs(%5 : tensor<32x16xbf16>) permutation = [1, 0]
  return %transposed : tensor<32x16xbf16>
}
// -----

// Same GLA prefix-load shape as fuse_load_keep_fill_on_transposed_dst, but the
// fill is behind ConvertToHIVMOp's then-only scf.if. The fill must still land
// on the transposed dest, and the guard must be kept (full tiles skip it).
// CHECK-LABEL: func.func @fuse_load_keep_fill_in_unlikely_if
// CHECK:       %[[NEW:.*]] = memref.alloc() : memref<32x16xbf16>
// CHECK:       scf.if
// CHECK:         linalg.fill ins(%{{.*}} : bf16) outs(%[[NEW]] : memref<32x16xbf16>)
// CHECK:       } {hivm.unlikely_condition}
// CHECK-NOT:   arith.cmpi ne
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<?x?xbf16, strided<[1, 32], offset: ?>>)
// CHECK-SAME:                outs(%{{.*}} : memref<?x16xbf16, strided<[16, 1]>>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<32x16xbf16>
func.func @fuse_load_keep_fill_in_unlikely_if(%arg0: memref<?xbf16>, %arg1: index, %arg2: index, %arg3: index) -> tensor<32x16xbf16> {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c32 = arith.constant 32 : index
  %cst = arith.constant 0.000000e+00 : bf16
  %alloc = memref.alloc() : memref<16x32xbf16>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [16, 32], strides: [32, 1] : memref<?xbf16> to memref<16x32xbf16, strided<[32, 1], offset: ?>>
  %0 = arith.maxsi %arg2, %c0 : index
  %1 = arith.minsi %0, %c16 : index
  %2 = arith.maxsi %arg3, %c0 : index
  %3 = arith.minsi %2, %c32 : index
  %4 = arith.cmpi slt, %3, %c32 : index
  scf.if %4 {
    linalg.fill ins(%cst : bf16) outs(%alloc : memref<16x32xbf16>)
  } {hivm.unlikely_condition}
  %subview = memref.subview %reinterpret_cast[0, 0] [%1, %3] [1, 1] : memref<16x32xbf16, strided<[32, 1], offset: ?>> to memref<?x?xbf16, strided<[32, 1], offset: ?>>
  %subview_0 = memref.subview %alloc[0, 0] [%1, %3] [1, 1] : memref<16x32xbf16> to memref<?x?xbf16, strided<[32, 1]>>
  hivm.hir.load ins(%subview : memref<?x?xbf16, strided<[32, 1], offset: ?>>) outs(%subview_0 : memref<?x?xbf16, strided<[32, 1]>>) pad_mode = <PadValue> pad_value = %cst : bf16
  %5 = bufferization.to_tensor %alloc restrict writable : memref<16x32xbf16>
  %6 = tensor.empty() : tensor<32x16xbf16>
  %transposed = linalg.transpose ins(%5 : tensor<16x32xbf16>) outs(%6 : tensor<32x16xbf16>) permutation = [1, 0]
  return %transposed : tensor<32x16xbf16>
}

// -----

// Non-last-two-dim permutation: swap axes 0 and 1 of a 3D tile.
// CHECK-LABEL: func.func @fuse_non_tail_3d
// CHECK:       memref.reinterpret_cast %{{.*}} : memref<?xf32> to memref<32x13x3xf32, strided<[3, 96, 1], offset: ?>>
// CHECK:       %[[ALLOC:.*]] = memref.alloc() : memref<32x13x3xf32>
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<32x13x3xf32, strided<[3, 96, 1], offset: ?>>)
// CHECK-SAME:                outs(%[[ALLOC]] : memref<32x13x3xf32>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<32x13x3xf32>
module attributes {hacc.target = #hacc.target<"Ascend960">} {
func.func @fuse_non_tail_3d(%arg0: memref<?xf32>, %off: index) -> tensor<32x13x3xf32> {
  %alloc = memref.alloc() : memref<13x32x3xf32>
  %rc = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [13, 32, 3], strides: [96, 3, 1] : memref<?xf32> to memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>
  hivm.hir.load ins(%rc : memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>) outs(%alloc : memref<13x32x3xf32>)
  %t = bufferization.to_tensor %alloc restrict writable : memref<13x32x3xf32>
  %empty = tensor.empty() : tensor<32x13x3xf32>
  %tr = linalg.transpose ins(%t : tensor<13x32x3xf32>) outs(%empty : tensor<32x13x3xf32>) permutation = [1, 0, 2]
  return %tr : tensor<32x13x3xf32>
}
}

// -----

// Non-last-two-dim permutation at rank 4: swap the two middle axes.
// CHECK-LABEL: func.func @fuse_non_tail_4d
// CHECK:       memref.reinterpret_cast %{{.*}} : memref<?xf16> to memref<6x128x8x15xf16, strided<[15360, 15, 1920, 1], offset: ?>>
// CHECK:       %[[ALLOC:.*]] = memref.alloc() : memref<6x128x8x15xf16>
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<6x128x8x15xf16, strided<[15360, 15, 1920, 1], offset: ?>>)
// CHECK-SAME:                outs(%[[ALLOC]] : memref<6x128x8x15xf16>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<6x128x8x15xf16>
module attributes {hacc.target = #hacc.target<"Ascend960">} {
func.func @fuse_non_tail_4d(%arg0: memref<?xf16>, %off: index) -> tensor<6x128x8x15xf16> {
  %alloc = memref.alloc() : memref<6x8x128x15xf16>
  %rc = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [6, 8, 128, 15], strides: [15360, 1920, 15, 1] : memref<?xf16> to memref<6x8x128x15xf16, strided<[15360, 1920, 15, 1], offset: ?>>
  hivm.hir.load ins(%rc : memref<6x8x128x15xf16, strided<[15360, 1920, 15, 1], offset: ?>>) outs(%alloc : memref<6x8x128x15xf16>)
  %t = bufferization.to_tensor %alloc restrict writable : memref<6x8x128x15xf16>
  %empty = tensor.empty() : tensor<6x128x8x15xf16>
  %tr = linalg.transpose ins(%t : tensor<6x8x128x15xf16>) outs(%empty : tensor<6x128x8x15xf16>) permutation = [0, 2, 1, 3]
  return %tr : tensor<6x128x8x15xf16>
}
}

// -----

// A6 fuses tail-split permutations: the resulting load can only be moved by
// NDDMA, whose descriptor covers the permuted source strides.
// CHECK-LABEL: func.func @fuse_tail_split_4d_a6
// CHECK:       memref.reinterpret_cast %{{.*}} : memref<?xf32> to memref<1x256x16x8xf32, strided<[32768, 1, 256, 4096], offset: ?>>
// CHECK:       %[[ALLOC:.*]] = memref.alloc() : memref<1x256x16x8xf32>
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<1x256x16x8xf32, strided<[32768, 1, 256, 4096], offset: ?>>)
// CHECK-SAME:                outs(%[[ALLOC]] : memref<1x256x16x8xf32>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<1x256x16x8xf32>
module attributes {hacc.target = #hacc.target<"Ascend960">} {
func.func @fuse_tail_split_4d_a6(%arg0: memref<?xf32>, %off: index) -> tensor<1x256x16x8xf32> {
  %alloc = memref.alloc() : memref<1x8x16x256xf32>
  %rc = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [1, 8, 16, 256], strides: [32768, 4096, 256, 1] : memref<?xf32> to memref<1x8x16x256xf32, strided<[32768, 4096, 256, 1], offset: ?>>
  hivm.hir.load ins(%rc : memref<1x8x16x256xf32, strided<[32768, 4096, 256, 1], offset: ?>>) outs(%alloc : memref<1x8x16x256xf32>)
  %t = bufferization.to_tensor %alloc restrict writable : memref<1x8x16x256xf32>
  %empty = tensor.empty() : tensor<1x256x16x8xf32>
  %tr = linalg.transpose ins(%t : tensor<1x8x16x256xf32>) outs(%empty : tensor<1x256x16x8xf32>) permutation = [0, 3, 2, 1]
  return %tr : tensor<1x256x16x8xf32>
}
}

// -----

// Rank-3 tail split: src last axis (stride 1) lands on dst dim 2.
// CHECK-LABEL: func.func @fuse_tail_split_3d_a6
// CHECK:       memref.reinterpret_cast %{{.*}} : memref<?xf32> to memref<32x3x13xf32, strided<[3, 1, 96], offset: ?>>
// CHECK:       %[[ALLOC:.*]] = memref.alloc() : memref<32x3x13xf32>
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<32x3x13xf32, strided<[3, 1, 96], offset: ?>>)
// CHECK-SAME:                outs(%[[ALLOC]] : memref<32x3x13xf32>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<32x3x13xf32>
module attributes {hacc.target = #hacc.target<"Ascend960">} {
func.func @fuse_tail_split_3d_a6(%arg0: memref<?xf32>, %off: index) -> tensor<32x3x13xf32> {
  %alloc = memref.alloc() : memref<13x32x3xf32>
  %rc = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [13, 32, 3], strides: [96, 3, 1] : memref<?xf32> to memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>
  hivm.hir.load ins(%rc : memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>) outs(%alloc : memref<13x32x3xf32>)
  %t = bufferization.to_tensor %alloc restrict writable : memref<13x32x3xf32>
  %empty = tensor.empty() : tensor<32x3x13xf32>
  %tr = linalg.transpose ins(%t : tensor<13x32x3xf32>) outs(%empty : tensor<32x3x13xf32>) permutation = [1, 2, 0]
  return %tr : tensor<32x3x13xf32>
}
}

// -----

// Tail-adjacent 3-cycle (NHWC -> NCHW): dst last axis comes from the
// second-to-last source axis, but the source tail moves elsewhere.
// CHECK-LABEL: func.func @fuse_tail_cycle_4d_a6
// CHECK:       memref.reinterpret_cast %{{.*}} : memref<?xf32> to memref<2x24x9x16xf32, strided<[3456, 1, 384, 24], offset: ?>>
// CHECK:       %[[ALLOC:.*]] = memref.alloc() : memref<2x24x9x16xf32>
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<2x24x9x16xf32, strided<[3456, 1, 384, 24], offset: ?>>)
// CHECK-SAME:                outs(%[[ALLOC]] : memref<2x24x9x16xf32>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<2x24x9x16xf32>
module attributes {hacc.target = #hacc.target<"Ascend960">} {
func.func @fuse_tail_cycle_4d_a6(%arg0: memref<?xf32>, %off: index) -> tensor<2x24x9x16xf32> {
  %alloc = memref.alloc() : memref<2x9x16x24xf32>
  %rc = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [2, 9, 16, 24], strides: [3456, 384, 24, 1] : memref<?xf32> to memref<2x9x16x24xf32, strided<[3456, 384, 24, 1], offset: ?>>
  hivm.hir.load ins(%rc : memref<2x9x16x24xf32, strided<[3456, 384, 24, 1], offset: ?>>) outs(%alloc : memref<2x9x16x24xf32>)
  %t = bufferization.to_tensor %alloc restrict writable : memref<2x9x16x24xf32>
  %empty = tensor.empty() : tensor<2x24x9x16xf32>
  %tr = linalg.transpose ins(%t : tensor<2x9x16x24xf32>) outs(%empty : tensor<2x24x9x16xf32>) permutation = [0, 3, 1, 2]
  return %tr : tensor<2x24x9x16xf32>
}
}

// -----

// 64-bit elements have no NDDMA instantiation, so the fused load would fall
// back to a scalar copy; keep the transpose instead.
// CHECK-LABEL: func.func @no_fuse_tail_split_b64_a6
// CHECK:       linalg.transpose
module attributes {hacc.target = #hacc.target<"Ascend960">} {
func.func @no_fuse_tail_split_b64_a6(%arg0: memref<?xi64>, %off: index) -> tensor<2x24x16x9xi64> {
  %alloc = memref.alloc() : memref<2x9x16x24xi64>
  %rc = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [2, 9, 16, 24], strides: [3456, 384, 24, 1] : memref<?xi64> to memref<2x9x16x24xi64, strided<[3456, 384, 24, 1], offset: ?>>
  hivm.hir.load ins(%rc : memref<2x9x16x24xi64, strided<[3456, 384, 24, 1], offset: ?>>) outs(%alloc : memref<2x9x16x24xi64>)
  %t = bufferization.to_tensor %alloc restrict writable : memref<2x9x16x24xi64>
  %empty = tensor.empty() : tensor<2x24x16x9xi64>
  %tr = linalg.transpose ins(%t : tensor<2x9x16x24xi64>) outs(%empty : tensor<2x24x16x9xi64>) permutation = [0, 3, 2, 1]
  return %tr : tensor<2x24x16x9xi64>
}
}

// -----

// A5 must keep rejecting tail splits.
// CHECK-LABEL: func.func @no_fuse_tail_split_a5
// CHECK:       memref.reinterpret_cast %{{.*}} : memref<?xf32> to memref<1x8x16x256xf32, strided<[32768, 4096, 256, 1], offset: ?>>
// CHECK:       linalg.transpose
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @no_fuse_tail_split_a5(%arg0: memref<?xf32>, %off: index) -> tensor<1x256x16x8xf32> {
  %alloc = memref.alloc() : memref<1x8x16x256xf32>
  %rc = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [1, 8, 16, 256], strides: [32768, 4096, 256, 1] : memref<?xf32> to memref<1x8x16x256xf32, strided<[32768, 4096, 256, 1], offset: ?>>
  hivm.hir.load ins(%rc : memref<1x8x16x256xf32, strided<[32768, 4096, 256, 1], offset: ?>>) outs(%alloc : memref<1x8x16x256xf32>)
  %t = bufferization.to_tensor %alloc restrict writable : memref<1x8x16x256xf32>
  %empty = tensor.empty() : tensor<1x256x16x8xf32>
  %tr = linalg.transpose ins(%t : tensor<1x8x16x256xf32>) outs(%empty : tensor<1x256x16x8xf32>) permutation = [0, 3, 2, 1]
  return %tr : tensor<1x256x16x8xf32>
}
}

// -----

// A5 must keep the historical last-two-dim only behavior.
// CHECK-LABEL: func.func @no_fuse_non_tail_a5
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>)
// CHECK:       linalg.transpose
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @no_fuse_non_tail_a5(%arg0: memref<?xf32>, %off: index) -> tensor<32x13x3xf32> {
  %alloc = memref.alloc() : memref<13x32x3xf32>
  %rc = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [13, 32, 3], strides: [96, 3, 1] : memref<?xf32> to memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>
  hivm.hir.load ins(%rc : memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>) outs(%alloc : memref<13x32x3xf32>)
  %t = bufferization.to_tensor %alloc restrict writable : memref<13x32x3xf32>
  %empty = tensor.empty() : tensor<32x13x3xf32>
  %tr = linalg.transpose ins(%t : tensor<13x32x3xf32>) outs(%empty : tensor<32x13x3xf32>) permutation = [1, 0, 2]
  return %tr : tensor<32x13x3xf32>
}
}

// -----

// A source stride above the 40-bit descriptor field must not be fused.
// CHECK-LABEL: func.func @no_fuse_tail_split_huge_stride_a6
// CHECK:       linalg.transpose
module attributes {hacc.target = #hacc.target<"Ascend960">} {
func.func @no_fuse_tail_split_huge_stride_a6(%arg0: memref<?xf32>, %off: index) -> tensor<2x5x4x3xf32> {
  %alloc = memref.alloc() : memref<2x3x4x5xf32>
  %rc = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [2, 3, 4, 5], strides: [2199023255552, 20, 5, 1] : memref<?xf32> to memref<2x3x4x5xf32, strided<[2199023255552, 20, 5, 1], offset: ?>>
  hivm.hir.load ins(%rc : memref<2x3x4x5xf32, strided<[2199023255552, 20, 5, 1], offset: ?>>) outs(%alloc : memref<2x3x4x5xf32>)
  %t = bufferization.to_tensor %alloc restrict writable : memref<2x3x4x5xf32>
  %empty = tensor.empty() : tensor<2x5x4x3xf32>
  %tr = linalg.transpose ins(%t : tensor<2x3x4x5xf32>) outs(%empty : tensor<2x5x4x3xf32>) permutation = [0, 3, 2, 1]
  return %tr : tensor<2x5x4x3xf32>
}
}

// -----

// The to_tensor memref is a rank-reduced subview: the permuted root gains a
// leading dimension and the load keeps the transposed view.
// CHECK-LABEL: func.func @fuse_inner_subview_a6
// CHECK:       memref.reinterpret_cast %{{.*}} : memref<?xf32> to memref<32x13x3xf32, strided<[3, 96, 1], offset: ?>>
// CHECK:       %[[ALLOC:.*]] = memref.alloc() : memref<2x32x13x3xf32>
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<32x13x3xf32, strided<[3, 96, 1], offset: ?>>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<32x13x3xf32>
module attributes {hacc.target = #hacc.target<"Ascend960">} {
func.func @fuse_inner_subview_a6(%arg0: memref<?xf32>, %off: index, %slice: index) -> tensor<32x13x3xf32> {
  %alloc = memref.alloc() : memref<2x13x32x3xf32>
  %dst = memref.subview %alloc[%slice, 0, 0, 0] [1, 13, 32, 3] [1, 1, 1, 1] : memref<2x13x32x3xf32> to memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>
  %rc = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [13, 32, 3], strides: [96, 3, 1] : memref<?xf32> to memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>
  hivm.hir.load ins(%rc : memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>) outs(%dst : memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>)
  %src = memref.subview %alloc[%slice, 0, 0, 0] [1, 13, 32, 3] [1, 1, 1, 1] : memref<2x13x32x3xf32> to memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>
  %t = bufferization.to_tensor %src restrict writable : memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>
  %empty = tensor.empty() : tensor<32x13x3xf32>
  %tr = linalg.transpose ins(%t : tensor<13x32x3xf32>) outs(%empty : tensor<32x13x3xf32>) permutation = [1, 0, 2]
  return %tr : tensor<32x13x3xf32>
}
}

// -----

// Without a target attribute the pass keeps the historical A5 behaviour.
// CHECK-LABEL: func.func @no_fuse_no_target_inner
// CHECK:       linalg.transpose
func.func @no_fuse_no_target_inner(%arg0: memref<?xf32>, %off: index) -> tensor<32x13x3xf32> {
  %alloc = memref.alloc() : memref<13x32x3xf32>
  %rc = memref.reinterpret_cast %arg0 to offset: [%off], sizes: [13, 32, 3], strides: [96, 3, 1] : memref<?xf32> to memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>
  hivm.hir.load ins(%rc : memref<13x32x3xf32, strided<[96, 3, 1], offset: ?>>) outs(%alloc : memref<13x32x3xf32>)
  %t = bufferization.to_tensor %alloc restrict writable : memref<13x32x3xf32>
  %empty = tensor.empty() : tensor<32x13x3xf32>
  %tr = linalg.transpose ins(%t : tensor<13x32x3xf32>) outs(%empty : tensor<32x13x3xf32>) permutation = [1, 0, 2]
  return %tr : tensor<32x13x3xf32>
}

// -----

// Static offset 0 with dynamic last-dim size (wall_attn dq tail shape):
// legacy pad_mode leaves [size, 32) (and all lanes when size == 0) unwritten.
// Keep the unlikely-guarded fill on the new alloc and do not expand dest.
// CHECK-LABEL: func.func @fuse_load_static_zero_offset_partial_last_dim
// CHECK:       %[[NEW:.*]] = memref.alloc() : memref<32x32xbf16>
// CHECK-NOT:   arith.cmpi ne
// CHECK:       scf.if %{{.*}} {
// CHECK:         linalg.fill ins(%{{.*}} : bf16) outs(%[[NEW]] : memref<32x32xbf16>)
// CHECK:       } {hivm.unlikely_condition}
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<32x?xbf16, strided<[1, 32], offset: ?>>)
// CHECK-SAME:                outs(%{{.*}} : memref<32x?xbf16, strided<[32, 1]>>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<32x32xbf16>
func.func @fuse_load_static_zero_offset_partial_last_dim(%arg0: memref<?xbf16>, %arg1: index, %arg2: index) -> tensor<32x32xbf16> {
  %c32 = arith.constant 32 : index
  %cst = arith.constant 0.000000e+00 : bf16
  %alloc = memref.alloc() : memref<32x32xbf16>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [32, 32], strides: [32, 1] : memref<?xbf16> to memref<32x32xbf16, strided<[32, 1], offset: ?>>
  %subview = memref.subview %reinterpret_cast[0, 0] [%arg2, 32] [1, 1] : memref<32x32xbf16, strided<[32, 1], offset: ?>> to memref<?x32xbf16, strided<[32, 1], offset: ?>>
  %subview_0 = memref.subview %alloc[0, 0] [%arg2, 32] [1, 1] : memref<32x32xbf16> to memref<?x32xbf16, strided<[32, 1]>>
  %0 = arith.cmpi slt, %arg2, %c32 : index
  scf.if %0 {
    linalg.fill ins(%cst : bf16) outs(%alloc : memref<32x32xbf16>)
  } {hivm.unlikely_condition}
  hivm.hir.load ins(%subview : memref<?x32xbf16, strided<[32, 1], offset: ?>>) outs(%subview_0 : memref<?x32xbf16, strided<[32, 1]>>) pad_mode = <PadValue> pad_value = %cst : bf16
  %1 = bufferization.to_tensor %alloc restrict writable : memref<32x32xbf16>
  %2 = tensor.empty() : tensor<32x32xbf16>
  %transposed = linalg.transpose ins(%1 : tensor<32x32xbf16>) outs(%2 : tensor<32x32xbf16>) permutation = [1, 0]
  return %transposed : tensor<32x32xbf16>
}

// -----

// Static offset 0 with static partial last-dim size (16 < 32): legacy pad_mode
// does not initialize [16, 32), so keep the fill and do not expand dest.
// CHECK-LABEL: func.func @fuse_load_static_partial_last_dim_keep_fill
// CHECK:       %[[NEW:.*]] = memref.alloc() : memref<32x32xbf16>
// CHECK:       linalg.fill ins(%{{.*}} : bf16) outs(%[[NEW]] : memref<32x32xbf16>)
// CHECK:       hivm.hir.load ins(%{{.*}} : memref<32x16xbf16, strided<[1, 32], offset: ?>>)
// CHECK-SAME:                outs(%{{.*}} : memref<32x16xbf16, strided<[32, 1]>>)
// CHECK-NOT:   linalg.transpose
// CHECK:       return %{{.*}} : tensor<32x32xbf16>
func.func @fuse_load_static_partial_last_dim_keep_fill(%arg0: memref<?xbf16>, %arg1: index) -> tensor<32x32xbf16> {
  %cst = arith.constant 0.000000e+00 : bf16
  %alloc = memref.alloc() : memref<32x32xbf16>
  linalg.fill ins(%cst : bf16) outs(%alloc : memref<32x32xbf16>)
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [16, 32], strides: [32, 1] : memref<?xbf16> to memref<16x32xbf16, strided<[32, 1], offset: ?>>
  %subview = memref.subview %alloc[0, 0] [16, 32] [1, 1] : memref<32x32xbf16> to memref<16x32xbf16, strided<[32, 1]>>
  hivm.hir.load ins(%reinterpret_cast : memref<16x32xbf16, strided<[32, 1], offset: ?>>) outs(%subview : memref<16x32xbf16, strided<[32, 1]>>) pad_mode = <PadValue> pad_value = %cst : bf16
  %0 = bufferization.to_tensor %alloc restrict writable : memref<32x32xbf16>
  %1 = tensor.empty() : tensor<32x32xbf16>
  %transposed = linalg.transpose ins(%0 : tensor<32x32xbf16>) outs(%1 : tensor<32x32xbf16>) permutation = [1, 0]
  return %transposed : tensor<32x32xbf16>
}

// -----

// A pad scalar defined inside the guard must not escape its region.
// CHECK-LABEL: func.func @branch_local_pad
// CHECK: %[[PARTIAL:.*]] = arith.cmpi slt
// CHECK: %[[DST:.*]] = memref.alloc()
// CHECK: scf.if %[[PARTIAL]] {
// CHECK:   %[[PAD:.*]] = arith.truncf
// CHECK:   linalg.fill ins(%[[PAD]] : bf16) outs(%[[DST]] : memref<32x32xbf16>)
// CHECK: } {hivm.unlikely_condition}
// CHECK: hivm.hir.load ins(%{{.*}} : memref<32x?xbf16, strided<[1, 32], offset: ?>>)
// CHECK-NOT: linalg.transpose
// CHECK: return
func.func @branch_local_pad(%arg0: memref<?xbf16>, %arg1: index, %arg2: index, %v: f32) -> tensor<32x32xbf16> {
  %c32 = arith.constant 32 : index
  %cst = arith.truncf %v : f32 to bf16
  %alloc = memref.alloc() : memref<32x32xbf16>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [32, 32], strides: [32, 1] : memref<?xbf16> to memref<32x32xbf16, strided<[32, 1], offset: ?>>
  %subview = memref.subview %reinterpret_cast[0, 0] [%arg2, 32] [1, 1] : memref<32x32xbf16, strided<[32, 1], offset: ?>> to memref<?x32xbf16, strided<[32, 1], offset: ?>>
  %subview_0 = memref.subview %alloc[0, 0] [%arg2, 32] [1, 1] : memref<32x32xbf16> to memref<?x32xbf16, strided<[32, 1]>>
  %0 = arith.cmpi slt, %arg2, %c32 : index
  scf.if %0 {
    %branchval = arith.truncf %v : f32 to bf16
    linalg.fill ins(%branchval : bf16) outs(%alloc : memref<32x32xbf16>)
  } {hivm.unlikely_condition}
  hivm.hir.load ins(%subview : memref<?x32xbf16, strided<[32, 1], offset: ?>>) outs(%subview_0 : memref<?x32xbf16, strided<[32, 1]>>) pad_mode = <PadValue> pad_value = %cst : bf16
  %1 = bufferization.to_tensor %alloc restrict writable : memref<32x32xbf16>
  %2 = tensor.empty() : tensor<32x32xbf16>
  %transposed = linalg.transpose ins(%1 : tensor<32x32xbf16>) outs(%2 : tensor<32x32xbf16>) permutation = [1, 0]
  return %transposed : tensor<32x32xbf16>
}

// -----

// Empty and non-empty partial tiles have separate initialization paths.
// CHECK-LABEL: func.func @two_guarded_fills
// CHECK: %[[EMPTY:.*]] = arith.cmpi eq
// CHECK: %[[SOME:.*]] = arith.andi
// CHECK: %[[DST:.*]] = memref.alloc()
// CHECK: scf.if %[[EMPTY]] {
// CHECK:   linalg.fill ins(%{{.*}} : bf16) outs(%[[DST]] : memref<32x32xbf16>)
// CHECK: scf.if %[[SOME]] {
// CHECK:   linalg.fill ins(%{{.*}} : bf16) outs(%[[DST]] : memref<32x32xbf16>)
// CHECK: } {hivm.unlikely_condition}
// CHECK: hivm.hir.load ins(%{{.*}} : memref<32x?xbf16, strided<[1, 32], offset: ?>>)
// CHECK-NOT: linalg.transpose
// CHECK: return
func.func @two_guarded_fills(%arg0: memref<?xbf16>, %arg1: index, %arg2: index) -> tensor<32x32xbf16> {
  %c32 = arith.constant 32 : index
  %cst = arith.constant 0.000000e+00 : bf16
  %alloc = memref.alloc() : memref<32x32xbf16>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [32, 32], strides: [32, 1] : memref<?xbf16> to memref<32x32xbf16, strided<[32, 1], offset: ?>>
  %subview = memref.subview %reinterpret_cast[0, 0] [%arg2, 32] [1, 1] : memref<32x32xbf16, strided<[32, 1], offset: ?>> to memref<?x32xbf16, strided<[32, 1], offset: ?>>
  %subview_0 = memref.subview %alloc[0, 0] [%arg2, 32] [1, 1] : memref<32x32xbf16> to memref<?x32xbf16, strided<[32, 1]>>
  %0 = arith.cmpi slt, %arg2, %c32 : index
  %z = arith.constant 0 : index
  %empty = arith.cmpi eq, %arg2, %z : index
  %positive = arith.cmpi sgt, %arg2, %z : index
  %some = arith.andi %0, %positive : i1
  scf.if %empty {
    linalg.fill ins(%cst : bf16) outs(%alloc : memref<32x32xbf16>)
  }
  scf.if %some {
    linalg.fill ins(%cst : bf16) outs(%alloc : memref<32x32xbf16>)
  } {hivm.unlikely_condition}
  hivm.hir.load ins(%subview : memref<?x32xbf16, strided<[32, 1], offset: ?>>) outs(%subview_0 : memref<?x32xbf16, strided<[32, 1]>>) pad_mode = <PadValue> pad_value = %cst : bf16
  %1 = bufferization.to_tensor %alloc restrict writable : memref<32x32xbf16>
  %2 = tensor.empty() : tensor<32x32xbf16>
  %transposed = linalg.transpose ins(%1 : tensor<32x32xbf16>) outs(%2 : tensor<32x32xbf16>) permutation = [1, 0]
  return %transposed : tensor<32x32xbf16>
}

// -----

// A fill that overwrites the load is not a pad initialization.
// CHECK-LABEL: func.func @no_fuse_after_load_fill
// CHECK: hivm.hir.load
// CHECK: linalg.fill
// CHECK: linalg.transpose
func.func @no_fuse_after_load_fill(%src: memref<?xf16>) -> tensor<32x16xf16> {
  %zero = arith.constant 0.0 : f16
  %dst = memref.alloc() : memref<16x32xf16>
  %gm = memref.reinterpret_cast %src to offset: [0], sizes: [16, 32], strides: [32, 1] : memref<?xf16> to memref<16x32xf16>
  hivm.hir.load ins(%gm : memref<16x32xf16>) outs(%dst : memref<16x32xf16>)
  linalg.fill ins(%zero : f16) outs(%dst : memref<16x32xf16>)
  %t = bufferization.to_tensor %dst restrict writable : memref<16x32xf16>
  %init = tensor.empty() : tensor<32x16xf16>
  %r = linalg.transpose ins(%t : tensor<16x32xf16>) outs(%init : tensor<32x16xf16>) permutation = [1, 0]
  return %r : tensor<32x16xf16>
}

// -----

// The second iteration writes only 15 columns after permutation. Its last
// column must survive from the first iteration, so initialize only once.
// CHECK-LABEL: func.func @fuse_loop_outer_fill
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<32x16xf16>
// CHECK: linalg.fill ins(%{{.*}} : f16) outs(%[[BUF]] : memref<32x16xf16>)
// CHECK: scf.for
// CHECK-NOT: memref.alloc
// CHECK-NOT: linalg.fill
// CHECK: %[[OUT:.*]] = memref.subview %[[BUF]][0, 0] [32, %{{.*}}] [1, 1]
// CHECK: %[[T:.*]] = bufferization.to_tensor %[[BUF]]
// CHECK-NOT: linalg.fill
// CHECK: hivm.hir.load ins(%{{.*}} : memref<32x?xf16, strided<[1, 32], offset: ?>>)
// CHECK-SAME: outs(%[[OUT]] : memref<32x?xf16, strided<[16, 1]>>)
// CHECK-NOT: linalg.transpose
// CHECK: scf.yield %[[T]] : tensor<32x16xf16>
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @fuse_loop_outer_fill(%src: memref<?xf16>, %seed: tensor<32x16xf16>) -> tensor<32x16xf16> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c16 = arith.constant 16 : index
    %pad = arith.constant 0.0 : f16
    %buf = memref.alloc() : memref<16x32xf16>
    linalg.fill ins(%pad : f16) outs(%buf : memref<16x32xf16>)
    %result = scf.for %i = %c0 to %c2 step %c1 iter_args(%prev = %seed) -> (tensor<32x16xf16>) {
      %n = arith.subi %c16, %i : index
      %gm = memref.reinterpret_cast %src to offset: [%i], sizes: [16, 32], strides: [32, 1] : memref<?xf16> to memref<16x32xf16, strided<[32, 1], offset: ?>>
      %in = memref.subview %gm[0, 0] [%n, 32] [1, 1] : memref<16x32xf16, strided<[32, 1], offset: ?>> to memref<?x32xf16, strided<[32, 1], offset: ?>>
      %out = memref.subview %buf[0, 0] [%n, 32] [1, 1] : memref<16x32xf16> to memref<?x32xf16, strided<[32, 1]>>
      hivm.hir.load ins(%in : memref<?x32xf16, strided<[32, 1], offset: ?>>) outs(%out : memref<?x32xf16, strided<[32, 1]>>) pad_mode = <PadValue> pad_value = %pad : f16
      %t = bufferization.to_tensor %buf restrict writable : memref<16x32xf16>
      %tr = linalg.transpose ins(%t : tensor<16x32xf16>) outs(%prev : tensor<32x16xf16>) permutation = [1, 0]
      scf.yield %tr : tensor<32x16xf16>
    }
    return %result : tensor<32x16xf16>
  }
}

// -----

// Full writes make even an outer initialization redundant.
// CHECK-LABEL: func.func @fuse_loop_outer_fill_full_load
// CHECK-NOT: linalg.fill
// CHECK: scf.for
// CHECK-NOT: linalg.fill
// CHECK: hivm.hir.load ins(%{{.*}} : memref<32x16xf16, strided<[1, 32], offset: ?>>)
// CHECK-SAME: outs(%{{.*}} : memref<32x16xf16>)
// CHECK-NOT: linalg.transpose
// CHECK: scf.yield
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @fuse_loop_outer_fill_full_load(%src: memref<?xf16>, %seed: tensor<32x16xf16>) -> tensor<32x16xf16> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %pad = arith.constant 0.0 : f16
    %buf = memref.alloc() : memref<16x32xf16>
    linalg.fill ins(%pad : f16) outs(%buf : memref<16x32xf16>)
    %result = scf.for %i = %c0 to %c2 step %c1 iter_args(%prev = %seed) -> (tensor<32x16xf16>) {
      %gm = memref.reinterpret_cast %src to offset: [%i], sizes: [16, 32], strides: [32, 1] : memref<?xf16> to memref<16x32xf16, strided<[32, 1], offset: ?>>
      hivm.hir.load ins(%gm : memref<16x32xf16, strided<[32, 1], offset: ?>>) outs(%buf : memref<16x32xf16>) pad_mode = <PadValue> pad_value = %pad : f16
      %t = bufferization.to_tensor %buf restrict writable : memref<16x32xf16>
      %tr = linalg.transpose ins(%t : tensor<16x32xf16>) outs(%prev : tensor<32x16xf16>) permutation = [1, 0]
      scf.yield %tr : tensor<32x16xf16>
    }
    return %result : tensor<32x16xf16>
  }
}

// -----

// A fill after the loop is not an initialization of the loop's load.
// CHECK-LABEL: func.func @no_fuse_fill_after_loop
// CHECK: scf.for
// CHECK: hivm.hir.load
// CHECK: linalg.transpose
// CHECK: scf.yield
// CHECK: linalg.fill
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @no_fuse_fill_after_loop(%src: memref<?xf16>, %seed: tensor<32x16xf16>) -> tensor<32x16xf16> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %pad = arith.constant 0.0 : f16
    %buf = memref.alloc() : memref<16x32xf16>
    %result = scf.for %i = %c0 to %c2 step %c1 iter_args(%prev = %seed) -> (tensor<32x16xf16>) {
      %gm = memref.reinterpret_cast %src to offset: [%i], sizes: [16, 32], strides: [32, 1] : memref<?xf16> to memref<16x32xf16, strided<[32, 1], offset: ?>>
      hivm.hir.load ins(%gm : memref<16x32xf16, strided<[32, 1], offset: ?>>) outs(%buf : memref<16x32xf16>) pad_mode = <PadValue> pad_value = %pad : f16
      %t = bufferization.to_tensor %buf restrict writable : memref<16x32xf16>
      %tr = linalg.transpose ins(%t : tensor<16x32xf16>) outs(%prev : tensor<32x16xf16>) permutation = [1, 0]
      scf.yield %tr : tensor<32x16xf16>
    }
    linalg.fill ins(%pad : f16) outs(%buf : memref<16x32xf16>)
    return %result : tensor<32x16xf16>
  }
}
