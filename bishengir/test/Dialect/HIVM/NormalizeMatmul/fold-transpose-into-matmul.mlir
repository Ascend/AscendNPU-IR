// RUN: bishengir-opt -hivm-fold-transpose-into-matmul --hivm-normalize-matmul %s -split-input-file -verify-diagnostics -allow-unregistered-dialect | FileCheck %s

//===----------------------------------------------------------------------===//
// A5 / Ascend950 (reg-based)
//===----------------------------------------------------------------------===//

// A5: a vtranspose feeding A is absorbed into a_transpose, and real MKN is then
// read from the pre-transpose operand: (A[1], A[0], B[1]) = (16, 64, 32).
// CHECK-LABEL: func.func @test_mmadL1_fold_vtranspose_a
// CHECK-DAG: %[[C32:.*]] = arith.constant 32 : index
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : index
// CHECK-DAG: %[[C64:.*]] = arith.constant 64 : index
// CHECK-NOT: hivm.hir.vtranspose
// CHECK: hivm.hir.mmadL1 {a_transpose, already_set_real_mkn} ins(%{{.*}}, %{{.*}}, %{{.*}}, %[[C16]], %[[C64]], %[[C32]] : tensor<64x16xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @test_mmadL1_fold_vtranspose_a(%a: tensor<64x16xf16>, %b: tensor<64x32xf16>) -> tensor<16x32xf32> {
  %true = arith.constant true
  %c0 = arith.constant 0 : index
  %at_init = tensor.empty() : tensor<16x64xf16>
  %at = hivm.hir.vtranspose ins(%a : tensor<64x16xf16>) outs(%at_init : tensor<16x64xf16>) permutation = [1, 0] -> tensor<16x64xf16>
  %empty = tensor.empty() : tensor<16x32xf32>
  %r = hivm.hir.mmadL1 ins(%at, %b, %true, %c0, %c0, %c0 : tensor<16x64xf16>, tensor<64x32xf16>, i1, index, index, index) outs(%empty : tensor<16x32xf32>) -> tensor<16x32xf32>
  return %r : tensor<16x32xf32>
}
}

// -----
// A5: a vtranspose feeding B is absorbed into b_transpose.
// CHECK-LABEL: func.func @test_mmadL1_fold_vtranspose_b
// CHECK-NOT: hivm.hir.vtranspose
// CHECK: hivm.hir.mmadL1 {already_set_real_mkn, b_transpose} ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<16x64xf16>, tensor<32x64xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @test_mmadL1_fold_vtranspose_b(%a: tensor<16x64xf16>, %b: tensor<32x64xf16>) -> tensor<16x32xf32> {
  %true = arith.constant true
  %c0 = arith.constant 0 : index
  %bt_init = tensor.empty() : tensor<64x32xf16>
  %bt = hivm.hir.vtranspose ins(%b : tensor<32x64xf16>) outs(%bt_init : tensor<64x32xf16>) permutation = [1, 0] -> tensor<64x32xf16>
  %empty = tensor.empty() : tensor<16x32xf32>
  %r = hivm.hir.mmadL1 ins(%a, %bt, %true, %c0, %c0, %c0 : tensor<16x64xf16>, tensor<64x32xf16>, i1, index, index, index) outs(%empty : tensor<16x32xf32>) -> tensor<16x32xf32>
  return %r : tensor<16x32xf32>
}
}

// -----
// A5: `dot_pad_only_k` is a hint consumed only by this pass, so the mark is
// dropped once it has been read. A leftover mark would keep the already-folded
// vtranspose alive, because annotation.mark writes the value it marks.
// CHECK-LABEL: func.func @test_mmadL1_fold_vtranspose_b_drop_pad_hint
// CHECK-NOT: hivm.hir.vtranspose
// CHECK-NOT: dot_pad_only_k
// CHECK: hivm.hir.mmadL1 {already_set_real_mkn, b_transpose} ins(%{{.*}}, %{{.*}}, %{{.*}} : tensor<16x64xf16>, tensor<32x64xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @test_mmadL1_fold_vtranspose_b_drop_pad_hint(%a: tensor<16x64xf16>, %b: tensor<32x64xf16>) -> tensor<16x32xf32> {
  %true = arith.constant true
  %c0 = arith.constant 0 : index
  %bt_init = tensor.empty() : tensor<64x32xf16>
  %bt = hivm.hir.vtranspose ins(%b : tensor<32x64xf16>) outs(%bt_init : tensor<64x32xf16>) permutation = [1, 0] -> tensor<64x32xf16>
  annotation.mark %bt {dot_pad_only_k} : tensor<64x32xf16>
  %empty = tensor.empty() : tensor<16x32xf32>
  %r = hivm.hir.mmadL1 ins(%a, %bt, %true, %c0, %c0, %c0 : tensor<16x64xf16>, tensor<64x32xf16>, i1, index, index, index) outs(%empty : tensor<16x32xf32>) -> tensor<16x32xf32>
  return %r : tensor<16x32xf32>
}
}

// -----
// A5: the `dot_pad_only_k` hint on a folded vtranspose has to reach the mmad
// operand, otherwise the L1 pad of that operand cannot be dropped. The hint is
// consumed by this pass and dropped afterwards, so the pad-less load is the
// observable effect here. %arg4 is real_n, i.e. the tail extent the mmad uses
// once the pad of the B load is optimized away.
// CHECK-LABEL: func.func @test_mmadL1_fold_vtranspose_b_pad_hint_reaches_mmad
// CHECK-NOT: hivm.hir.vtranspose
// CHECK-NOT: dot_pad_only_k
// The load must end right after outs(...): pad_mode/pad_value/left_padding_num/
// init_out_buffer/init_condition would print between outs(...) and the end of
// that line. A trailing CHECK-NOT could not catch them (NOT only scans whole
// lines after the previous match), so anchor the line instead.
// CHECK: hivm.hir.load ins({{.*}}) outs({{.*}}){{$}}
// CHECK: hivm.hir.mmadL1 {already_set_real_mkn, b_transpose} ins(%{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %{{[a-z0-9_]+}}, %arg4 : tensor<16x64xi8>, tensor<?x?xi8>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @test_mmadL1_fold_vtranspose_b_pad_hint_reaches_mmad(%gm_b: memref<?x?xi8>, %a: tensor<16x64xi8>, %tile_n: index, %tile_k: index, %real_n: index, %real_k: index) -> tensor<16x32xi32> {
  %c0 = arith.constant 0 : index
  %c0_i8 = arith.constant 0 : i8
  %init_cond = arith.constant 1 : i1
  %true = arith.constant true
  %gm_subview_b = memref.subview %gm_b[0, 0] [%real_n, %real_k] [1, 1] : memref<?x?xi8> to memref<?x?xi8, strided<[?, 1]>>
  %alloc_b = memref.alloc(%tile_n, %tile_k) : memref<?x?xi8>
  %subview_b = memref.subview %alloc_b[0, 0] [%real_n, %real_k] [1, 1] : memref<?x?xi8> to memref<?x?xi8, strided<[?, 1]>>
  hivm.hir.load ins(%gm_subview_b : memref<?x?xi8, strided<[?, 1]>>) outs(%subview_b : memref<?x?xi8, strided<[?, 1]>>)
    pad_mode = <PadValue>
    pad_value = %c0_i8 : i8
    left_padding_num = %c0 : index
    init_out_buffer = true
    init_condition = %init_cond : i1
  %tensor_b = bufferization.to_tensor %alloc_b restrict writable : memref<?x?xi8>
  %bt_init = tensor.empty(%real_k, %real_n) : tensor<?x?xi8>
  %bt = hivm.hir.vtranspose ins(%tensor_b : tensor<?x?xi8>) outs(%bt_init : tensor<?x?xi8>) permutation = [1, 0] -> tensor<?x?xi8>
  annotation.mark %bt {dot_pad_only_k} : tensor<?x?xi8>
  %empty = tensor.empty() : tensor<16x32xi32>
  %r = hivm.hir.mmadL1 ins(%a, %bt, %true, %c0, %c0, %c0 : tensor<16x64xi8>, tensor<?x?xi8>, i1, index, index, index) outs(%empty : tensor<16x32xi32>) -> tensor<16x32xi32>
  return %r : tensor<16x32xi32>
}
}

// -----
// A5: a batch vtranspose swapping the two innermost axes is absorbed.
// CHECK-LABEL: func.func @test_batchMmadL1_fold_vtranspose_innermost
// CHECK-NOT: hivm.hir.vtranspose
// CHECK: hivm.hir.batchMmadL1 {a_transpose, already_set_real_mkn} ins(%{{.*}} : tensor<2x64x16xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @test_batchMmadL1_fold_vtranspose_innermost(%a: tensor<2x64x16xf16>, %b: tensor<2x64x32xf16>) -> tensor<2x16x32xf32> {
  %true = arith.constant true
  %c0 = arith.constant 0 : index
  %at_init = tensor.empty() : tensor<2x16x64xf16>
  %at = hivm.hir.vtranspose ins(%a : tensor<2x64x16xf16>) outs(%at_init : tensor<2x16x64xf16>) permutation = [0, 2, 1] -> tensor<2x16x64xf16>
  %empty = tensor.empty() : tensor<2x16x32xf32>
  %r = hivm.hir.batchMmadL1 ins(%at, %b, %true, %c0, %c0, %c0 : tensor<2x16x64xf16>, tensor<2x64x32xf16>, i1, index, index, index) outs(%empty : tensor<2x16x32xf32>) -> tensor<2x16x32xf32>
  return %r : tensor<2x16x32xf32>
}
}

// -----
// A5: a_transpose/b_transpose can only express a swap of the two innermost
// axes. This vtranspose swaps the outermost and innermost axis, which is legal
// for vtranspose but not representable by the flag, so it must be left alone.
// CHECK-LABEL: func.func @test_batchMmadL1_no_fold_outer_axis_vtranspose
// CHECK: hivm.hir.vtranspose
// CHECK-NOT: batchMmadL1 {a_transpose
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @test_batchMmadL1_no_fold_outer_axis_vtranspose(%a: tensor<64x16x2xf16>, %b: tensor<2x64x32xf16>) -> tensor<2x16x32xf32> {
  %true = arith.constant true
  %c0 = arith.constant 0 : index
  %at_init = tensor.empty() : tensor<2x16x64xf16>
  %at = hivm.hir.vtranspose ins(%a : tensor<64x16x2xf16>) outs(%at_init : tensor<2x16x64xf16>) permutation = [2, 1, 0] -> tensor<2x16x64xf16>
  %empty = tensor.empty() : tensor<2x16x32xf32>
  %r = hivm.hir.batchMmadL1 ins(%at, %b, %true, %c0, %c0, %c0 : tensor<2x16x64xf16>, tensor<2x64x32xf16>, i1, index, index, index) outs(%empty : tensor<2x16x32xf32>) -> tensor<2x16x32xf32>
  return %r : tensor<2x16x32xf32>
}
}

// -----
// A5: the operand is a slice of the transposed tensor, so the vtranspose source
// cannot be handed to the mmad directly and the fold must be skipped.
// CHECK-LABEL: func.func @test_mmadL1_no_fold_vtranspose_through_slice
// CHECK: hivm.hir.vtranspose
// CHECK-NOT: mmadL1 {a_transpose
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @test_mmadL1_no_fold_vtranspose_through_slice(%a: tensor<64x64xf16>, %b: tensor<32x32xf16>) -> tensor<32x32xf32> {
  %true = arith.constant true
  %c0 = arith.constant 0 : index
  %at_init = tensor.empty() : tensor<64x64xf16>
  %at = hivm.hir.vtranspose ins(%a : tensor<64x64xf16>) outs(%at_init : tensor<64x64xf16>) permutation = [1, 0] -> tensor<64x64xf16>
  %slice = tensor.extract_slice %at[0, 0] [32, 32] [1, 1] : tensor<64x64xf16> to tensor<32x32xf16>
  %empty = tensor.empty() : tensor<32x32xf32>
  %r = hivm.hir.mmadL1 ins(%slice, %b, %true, %c0, %c0, %c0 : tensor<32x32xf16>, tensor<32x32xf16>, i1, index, index, index) outs(%empty : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %r : tensor<32x32xf32>
}
}

//===----------------------------------------------------------------------===//
// A3 / mem-based (Ascend910B4)
//===----------------------------------------------------------------------===//

// -----
// A3 / mem-based: the vtranspose feeding A is absorbed into a_transpose here
// as well.
// CHECK-LABEL: func.func @test_mmadL1_membase_folds_vtranspose
// CHECK-NOT: hivm.hir.vtranspose
// CHECK: hivm.hir.mmadL1 {a_transpose, already_set_real_mkn} ins(%{{.*}} : tensor<64x16xf16>, tensor<64x32xf16>
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
func.func @test_mmadL1_membase_folds_vtranspose(%a: tensor<64x16xf16>, %b: tensor<64x32xf16>) -> tensor<16x32xf32> {
  %true = arith.constant true
  %c0 = arith.constant 0 : index
  %at_init = tensor.empty() : tensor<16x64xf16>
  %at = hivm.hir.vtranspose ins(%a : tensor<64x16xf16>) outs(%at_init : tensor<16x64xf16>) permutation = [1, 0] -> tensor<16x64xf16>
  %empty = tensor.empty() : tensor<16x32xf32>
  %r = hivm.hir.mmadL1 ins(%at, %b, %true, %c0, %c0, %c0 : tensor<16x64xf16>, tensor<64x32xf16>, i1, index, index, index) outs(%empty : tensor<16x32xf32>) -> tensor<16x32xf32>
  return %r : tensor<16x32xf32>
}
}

// -----
// vtranspose feeding into mmadmxL1 A side — folds to a_transpose
// CHECK-LABEL: func.func @test_fold_vtranspose_mmadmx_a
// CHECK: hivm.hir.mmadmxL1
// CHECK-SAME: lhsFormat = 1 : i32
// CHECK-SAME: rhsFormat = 1 : i32
// CHECK-SAME: a_transpose
// CHECK-SAME: tensor<8x4xi8>, tensor<8x16xi8>
// CHECK-NOT: hivm.hir.vtranspose
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @test_fold_vtranspose_mmadmx_a() -> tensor<4x16xf32> {
    %c0 = arith.constant 0 : index
    %true = arith.constant true
    %alloc_a = memref.alloc() : memref<8x4xi8>
    %a_src = bufferization.to_tensor %alloc_a restrict writable : memref<8x4xi8>
    %empty_t = tensor.empty() : tensor<4x8xi8>
    %a_vtrans = hivm.hir.vtranspose ins(%a_src : tensor<8x4xi8>) outs(%empty_t : tensor<4x8xi8>) permutation = [1, 0] -> tensor<4x8xi8>
    %alloc_b = memref.alloc() : memref<8x16xi8>
    %b = bufferization.to_tensor %alloc_b restrict writable : memref<8x16xi8>
    %alloc_sa = memref.alloc() : memref<4x1xi8>
    %scaleA = bufferization.to_tensor %alloc_sa restrict writable : memref<4x1xi8>
    %alloc_sb = memref.alloc() : memref<16x1xi8>
    %scaleB = bufferization.to_tensor %alloc_sb restrict writable : memref<16x1xi8>
    %empty = tensor.empty() : tensor<4x16xf32>
    %result = hivm.hir.mmadmxL1 {lhsFormat = 1 : i32, rhsFormat = 1 : i32}
        ins(%a_vtrans, %b, %scaleA, %scaleB, %true, %c0, %c0, %c0
            : tensor<4x8xi8>, tensor<8x16xi8>, tensor<4x1xi8>, tensor<16x1xi8>, i1, index, index, index)
        outs(%empty : tensor<4x16xf32>) -> tensor<4x16xf32>
    return %result : tensor<4x16xf32>
}
}

// -----
// vtranspose feeding into mmadmxL1 B side — folds to b_transpose
// CHECK-LABEL: func.func @test_fold_vtranspose_mmadmx_b
// CHECK: hivm.hir.mmadmxL1
// CHECK-SAME: b_transpose
// CHECK-SAME: tensor<4x8xf8E5M2>, tensor<16x8xf8E5M2>
// CHECK-NOT: hivm.hir.vtranspose
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @test_fold_vtranspose_mmadmx_b() -> tensor<4x16xf32> {
    %c0 = arith.constant 0 : index
    %true = arith.constant true
    %alloc_a = memref.alloc() : memref<4x8xf8E5M2>
    %a = bufferization.to_tensor %alloc_a restrict writable : memref<4x8xf8E5M2>
    %alloc_b = memref.alloc() : memref<16x8xf8E5M2>
    %b_src = bufferization.to_tensor %alloc_b restrict writable : memref<16x8xf8E5M2>
    %empty_t = tensor.empty() : tensor<8x16xf8E5M2>
    %b_vtrans = hivm.hir.vtranspose ins(%b_src : tensor<16x8xf8E5M2>) outs(%empty_t : tensor<8x16xf8E5M2>) permutation = [1, 0] -> tensor<8x16xf8E5M2>
    %alloc_sa = memref.alloc() : memref<1xui8>
    %scaleA = bufferization.to_tensor %alloc_sa restrict writable : memref<1xui8>
    %alloc_sb = memref.alloc() : memref<1xui8>
    %scaleB = bufferization.to_tensor %alloc_sb restrict writable : memref<1xui8>
    %empty = tensor.empty() : tensor<4x16xf32>
    %result = hivm.hir.mmadmxL1
        ins(%a, %b_vtrans, %scaleA, %scaleB, %true, %c0, %c0, %c0
            : tensor<4x8xf8E5M2>, tensor<8x16xf8E5M2>, tensor<1xui8>, tensor<1xui8>, i1, index, index, index)
        outs(%empty : tensor<4x16xf32>) -> tensor<4x16xf32>
    return %result : tensor<4x16xf32>
}
}
