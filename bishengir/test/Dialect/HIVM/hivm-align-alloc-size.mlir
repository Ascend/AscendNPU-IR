// RUN: bishengir-opt -hivm-align-alloc-size -split-input-file %s | FileCheck %s

// CHECK-LABEL: func @test_static_transpose
func.func @test_static_transpose() {
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<16x16x16xf16
// CHECK: %[[SRC_SUBVIEW:.*]] = memref.subview %[[SRC]][0, 0, 0] [2, 16, 15] [1, 1, 1]
// CHECK: %[[DST:.*]] = memref.alloc() : memref<16x16x16xf16
// CHECK: %[[DST_SUBVIEW:.*]] = memref.subview %[[DST]][0, 0, 0] [15, 16, 2] [1, 1, 1]
// CHECK: hivm.hir.vtranspose ins(%[[SRC_SUBVIEW]]
// CHECK-SAME: %[[DST_SUBVIEW]]
  %src = memref.alloc() : memref<2x16x15xf16, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<15x16x2xf16, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<2x16x15xf16, #hivm.address_space<ub>>)
                      outs(%dst : memref<15x16x2xf16, #hivm.address_space<ub>>)
                      permutation = [2, 1, 0]
  return
}

// -----

// CHECK: func @test_dyn_transpose(%[[INDEX0:.*]]: index, %[[INDEX1:.*]]: index)
func.func @test_dyn_transpose(%index0: index, %index1: index) {
// CHECK: %[[SRC:.*]] = memref.alloc(
// CHECK-SAME: memref<?x16x?xf16
// CHECK: %[[SRC_SUBVIEW:.*]] = memref.subview %[[SRC]][0, 0, 0] [%[[INDEX0]], 16, %[[INDEX1]]] [1, 1, 1]
// CHECK: %[[DST:.*]] = memref.alloc(
// CHECK-SAME: memref<?x16x?xf16
// CHECK: %[[DST_SUBVIEW:.*]] = memref.subview %[[DST]][0, 0, 0] [%[[INDEX0]], 16, %[[INDEX1]]] [1, 1, 1]
// CHECK: hivm.hir.vtranspose ins(%[[SRC_SUBVIEW]]
// CHECK-SAME: %[[DST_SUBVIEW]]
  %src = memref.alloc(%index0, %index1) : memref<?x16x?xf16, #hivm.address_space<ub>>
  %dst = memref.alloc(%index0, %index1) : memref<?x16x?xf16, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<?x16x?xf16, #hivm.address_space<ub>>)
                      outs(%dst : memref<?x16x?xf16, #hivm.address_space<ub>>)
                      permutation = [2, 1, 0]
  return
}

// -----

func.func @test_cast_s322s8_2d() {
  // CHECK: %[[SRC:.*]] = memref.alloc() : memref<32x16xi32, #hivm.address_space<ub>>
  // CHECK: %[[SRC_SUBVIEW:.*]] = memref.subview %[[SRC:.*]][0, 0] [2, 16] [1, 1]
  // CHECK: %[[TMP:.*]] = memref.alloc() : memref<32x32xi8, #hivm.address_space<ub>>
  // CHECK: %[[TMP_SUBVIEW:.*]] = memref.subview %[[TMP:.*]][0, 0] [2, 16] [1, 1]
  // CHECK: hivm.hir.vcast ins(%[[SRC_SUBVIEW:.*]] : memref<2x16xi32, strided<[16, 1]>, #hivm.address_space<ub>>) outs(%[[TMP_SUBVIEW:.*]] : memref<2x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
  %s32 = memref.alloc() : memref<2x16xi32, #hivm.address_space<ub>>
  %s8 = memref.alloc() : memref<2x16xi8, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%s32 : memref<2x16xi32, #hivm.address_space<ub>>)
                outs(%s8 : memref<2x16xi8, #hivm.address_space<ub>>)
                round_mode = #hivm.round_mode<truncwithoverflow>
  return
}

// -----

func.func @test_cast_s322s8_2d_extra() attributes {hivm.disable_size_align_for_cast} {
  // CHECK: %[[SRC:.*]] = memref.alloc() : memref<2x16xi32, #hivm.address_space<ub>>
  // CHECK: %[[TMP:.*]] = memref.alloc() : memref<2x16xi8, #hivm.address_space<ub>>
  // CHECK: hivm.hir.vcast ins(%[[SRC:.*]] : memref<2x16xi32, #hivm.address_space<ub>>) outs(%[[TMP:.*]] : memref<2x16xi8, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
  %s32 = memref.alloc() : memref<2x16xi32, #hivm.address_space<ub>>
  %s8 = memref.alloc() : memref<2x16xi8, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%s32 : memref<2x16xi32, #hivm.address_space<ub>>)
                 outs(%s8 : memref<2x16xi8, #hivm.address_space<ub>>)
                 round_mode = #hivm.round_mode<truncwithoverflow>
  return
}

// -----
// CHECK-LABEL: func @test_cast_s322s8_2d_no_extra
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<32x16xi32, #hivm.address_space<ub>>
// CHECK-EXTRA: %[[SRC_SUBVIEW:.*]] = memref.subview %[[SRC]][0, 0] [2, 16] [1, 1]
// CHECK-EXTRA: %[[TMP:.*]] = memref.alloc() : memref<32x32xi8, #hivm.address_space<ub>>
// CHECK-EXTRA: %[[TMP_SUBVIEW:.*]] = memref.subview %[[TMP]][0, 0] [2, 16] [1, 1]
// CHECK-EXTRA: hivm.hir.vcast ins(%[[SRC_SUBVIEW:.*]] : memref<2x16xi32, #hivm.address_space<ub>>) outs(%[[TMP_SUBVIEW:.*]] : memref<2x16xi8, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>

func.func @test_cast_s322s8_2d_no_extra() {
  %s32 = memref.alloc() : memref<2x16xi32, #hivm.address_space<ub>>
  %s8 = memref.alloc() : memref<2x16xi8, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%s32 : memref<2x16xi32, #hivm.address_space<ub>>)
                 outs(%s8 : memref<2x16xi8, #hivm.address_space<ub>>)
                 round_mode = #hivm.round_mode<truncwithoverflow>
  return
}

// -----
// CHECK-LABEL: func @test_cast_s322s8_2d_extra
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<2x16xi32, #hivm.address_space<ub>>
// CHECK: %[[TMP:.*]] = memref.alloc() : memref<2x16xi8, #hivm.address_space<ub>>
// CHECK: hivm.hir.vcast ins(%[[SRC:.*]] : memref<2x16xi32, #hivm.address_space<ub>>) outs(%[[TMP:.*]] : memref<2x16xi8, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>

func.func @test_cast_s322s8_2d_extra() attributes {hivm.disable_size_align_for_cast} {
  %s32 = memref.alloc() : memref<2x16xi32, #hivm.address_space<ub>>
  %s8 = memref.alloc() : memref<2x16xi8, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%s32 : memref<2x16xi32, #hivm.address_space<ub>>)
                 outs(%s8 : memref<2x16xi8, #hivm.address_space<ub>>)
                 round_mode = #hivm.round_mode<truncwithoverflow>
  return
}

// -----

func.func @test_cast_s322s8_1d() {
  // CHECK: %[[SRC:.*]] = memref.alloc() : memref<256xi32, #hivm.address_space<ub>>
  // CHECK: %[[SRC_SUBVIEW:.*]] = memref.subview %[[SRC:.*]][0] [2] [1]
  // CHECK: %[[TMP:.*]] = memref.alloc() : memref<1024xi8, #hivm.address_space<ub>>
  // CHECK: %[[TMP_SUBVIEW:.*]] = memref.subview %[[TMP:.*]][0] [2] [1]
  // CHECK: hivm.hir.vcast ins(%[[SRC_SUBVIEW:.*]] : memref<2xi32, strided<[1]>, #hivm.address_space<ub>>) outs(%[[TMP_SUBVIEW:.*]] : memref<2xi8, strided<[1]>, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
  %s32 = memref.alloc() : memref<2xi32, #hivm.address_space<ub>>
  %s8 = memref.alloc() : memref<2xi8, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%s32 : memref<2xi32, #hivm.address_space<ub>>)
                outs(%s8 : memref<2xi8, #hivm.address_space<ub>>)
                round_mode = #hivm.round_mode<truncwithoverflow>
  return
}

// -----

func.func @test_cast_s322s8_1d_extra() attributes {hivm.disable_size_align_for_cast} {
  // CHECK: %[[SRC:.*]] = memref.alloc() : memref<2xi32, #hivm.address_space<ub>>
  // CHECK: %[[TMP:.*]] = memref.alloc() : memref<2xi8, #hivm.address_space<ub>>
  // CHECK: hivm.hir.vcast ins(%[[SRC:.*]] memref<2xi32, #hivm.address_space<ub>>) outs(%[[TMP:.*]] : memref<2xi8, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
  %s32 = memref.alloc() : memref<2xi32, #hivm.address_space<ub>>
  %s8 = memref.alloc() : memref<2xi8, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%s32 : memref<2xi32, #hivm.address_space<ub>>)
                 outs(%s8 : memref<2xi8, #hivm.address_space<ub>>)
                 round_mode = #hivm.round_mode<truncwithoverflow>
  return
}

// -----

func.func @test_cast_s162s8_2d() {
  // CHECK: %[[SRC:.*]] = memref.alloc() : memref<32x16xi16, #hivm.address_space<ub>>
  // CHECK: %[[SRC_SUBVIEW:.*]] = memref.subview  %[[SRC:.*]][0, 0] [2, 16] [1, 1]
  // CHECK: %[[TMP:.*]] = memref.alloc() : memref<32x32xi8, #hivm.address_space<ub>>
  // CHECK: %[[TMP_SUBVIEW:.*]] = memref.subview %[[TMP:.*]][0, 0] [2, 16] [1, 1]
  // CHECK: hivm.hir.vcast ins(%[[SRC_SUBVIEW:.*]] : memref<2x16xi16, strided<[16, 1]>, #hivm.address_space<ub>>) outs(%[[TMP_SUBVIEW:.*]] : memref<2x16xi8, strided<[32, 1]>, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
  %s16 = memref.alloc() : memref<2x16xi16, #hivm.address_space<ub>>
  %s8 = memref.alloc() : memref<2x16xi8, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%s16 : memref<2x16xi16, #hivm.address_space<ub>>)
                outs(%s8 : memref<2x16xi8, #hivm.address_space<ub>>)
                round_mode = #hivm.round_mode<truncwithoverflow>
  return
}

// -----

func.func @test_cast_s162s8_2d_extra() attributes {hivm.disable_size_align_for_cast} {
  // CHECK: %[[SRC:.*]] = memref.alloc() : memref<2x16xi16, #hivm.address_space<ub>>
  // CHECK: %[[TMP:.*]] = memref.alloc() : memref<2x16xi8, #hivm.address_space<ub>>
  // CHECK: hivm.hir.vcast ins(%[[SRC:.*]] : memref<2x16xi16, #hivm.address_space<ub>>) outs(%[[TMP:.*]] : memref<2x16xi8, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
  %s16 = memref.alloc() : memref<2x16xi16, #hivm.address_space<ub>>
  %s8 = memref.alloc() : memref<2x16xi8, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%s16 : memref<2x16xi16, #hivm.address_space<ub>>)
                 outs(%s8 : memref<2x16xi8, #hivm.address_space<ub>>)
                 round_mode = #hivm.round_mode<truncwithoverflow>
  return
}
// -----

func.func @test_cast_s162s8_1d() {
  // CHECK: %[[SRC:.*]] = memref.alloc() : memref<512xi16, #hivm.address_space<ub>>
  // CHECK: %[[SRC_SUBVIEW:.*]] = memref.subview %[[SRC:.*]][0] [2] [1]
  // CHECK: %[[TMP:.*]] = memref.alloc() : memref<1024xi8, #hivm.address_space<ub>>
  // CHECK: %[[TMP_SUBVIEW:.*]] = memref.subview %[[TMP:.*]][0] [2] [1]
  // CHECK: hivm.hir.vcast ins(%[[SRC_SUBVIEW:.*]] : memref<2xi16, strided<[1]>, #hivm.address_space<ub>>) outs(%[[TMP_SUBVIEW:.*]] : memref<2xi8, strided<[1]>, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
  %s16 = memref.alloc() : memref<2xi16, #hivm.address_space<ub>>
  %s8 = memref.alloc() : memref<2xi8, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%s16 : memref<2xi16, #hivm.address_space<ub>>)
                outs(%s8 : memref<2xi8, #hivm.address_space<ub>>)
                round_mode = #hivm.round_mode<truncwithoverflow>
  return
}

// -----

func.func @test_cast_s162s8_1d_extra() attributes {hivm.disable_size_align_for_cast} {
  // CHECK: %[[SRC:.*]] = memref.alloc() : memref<2xi16, #hivm.address_space<ub>>
  // CHECK: %[[TMP:.*]] = memref.alloc() : memref<2xi8, #hivm.address_space<ub>>
  // CHECK: hivm.hir.vcast ins(%[[SRC:.*]] : memref<2xi16, #hivm.address_space<ub>>)  outs(%[[TMP:.*]] : memref<2xi8, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
  %s16 = memref.alloc() : memref<2xi16, #hivm.address_space<ub>>
  %s8 = memref.alloc() : memref<2xi8, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%s16 : memref<2xi16, #hivm.address_space<ub>>)
                 outs(%s8 : memref<2xi8, #hivm.address_space<ub>>)
                 round_mode = #hivm.round_mode<truncwithoverflow>
  return
}

// -----

func.func @test_sort_float() {
  // CHECK: %[[SRC:.*]] = memref.alloc() : memref<32xf32, #hivm.address_space<ub>>
  // CHECK: %[[SRC_SUBVIEW:.*]] = memref.subview %[[SRC:.*]][0] [8] [1]
  // CHECK: %[[DST_VALUE:.*]] = memref.alloc() : memref<32xf32, #hivm.address_space<ub>>
  // CHECK: %[[DST_VALUE_SUBVIEW:.*]] = memref.subview %[[DST_VALUE:.*]][0] [8] [1]
  // CHECK: %[[DST_INDEX:.*]] = memref.alloc() : memref<32xi32, #hivm.address_space<ub>>
  // CHECK: %[[DST_INDEX_SUBVIEW:.*]] = memref.subview %[[DST_INDEX:.*]][0] [8] [1]
  %src = memref.alloc() : memref<8xf32, #hivm.address_space<ub>>
  %dst_value = memref.alloc() : memref<8xf32, #hivm.address_space<ub>>
  %dst_index = memref.alloc() : memref<8xi32, #hivm.address_space<ub>>
  hivm.hir.vsort ins(%src : memref<8xf32, #hivm.address_space<ub>>)
                 outs(%dst_value: memref<8xf32, #hivm.address_space<ub>>)
                 descending = false
                 sort_axis = 0
  hivm.hir.vsort ins(%src : memref<8xf32, #hivm.address_space<ub>>)
                 outs(%dst_value, %dst_index : memref<8xf32, #hivm.address_space<ub>>, memref<8xi32, #hivm.address_space<ub>>)
                 descending = false
                 sort_axis = 0
  return
}

// -----

func.func @test_sort_half() {
  // CHECK: %[[SRC:.*]] = memref.alloc() : memref<32xf16, #hivm.address_space<ub>>
  // CHECK: %[[SRC_SUBVIEW:.*]] = memref.subview %[[SRC:.*]][0] [8] [1]
  // CHECK: %[[DST_VALUE:.*]] = memref.alloc() : memref<32xf16, #hivm.address_space<ub>>
  // CHECK: %[[DST_VALUE_SUBVIEW:.*]] = memref.subview %[[DST_VALUE:.*]][0] [8] [1]
  // CHECK: %[[DST_INDEX:.*]] = memref.alloc() : memref<32xi32, #hivm.address_space<ub>>
  // CHECK: %[[DST_INDEX_SUBVIEW:.*]] = memref.subview %[[DST_INDEX:.*]][0] [8] [1]
  // CHECK: hivm.hir.vsort ins(%[[SRC_SUBVIEW:.*]] : memref<8xf16, strided<[1]>, #hivm.address_space<ub>>) outs(%[[DST_VALUE_SUBVIEW:.*]] : memref<8xf16, strided<[1]>, #hivm.address_space<ub>>) descending = false sort_axis = 0
  // CHECK: hivm.hir.vsort ins(%[[SRC_SUBVIEW:.*]] : memref<8xf16, strided<[1]>, #hivm.address_space<ub>>) outs(%[[DST_VALUE_SUBVIEW:.*]], %[[DST_INDEX_SUBVIEW:.*]] : memref<8xf16, strided<[1]>, #hivm.address_space<ub>>, memref<8xi32, strided<[1]>, #hivm.address_space<ub>>) descending = false sort_axis = 0
  %src = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
  %dst_value = memref.alloc() : memref<8xf16, #hivm.address_space<ub>>
  %dst_index = memref.alloc() : memref<8xi32, #hivm.address_space<ub>>
  hivm.hir.vsort ins(%src : memref<8xf16, #hivm.address_space<ub>>)
                 outs(%dst_value: memref<8xf16, #hivm.address_space<ub>>)
                 descending = false
                 sort_axis = 0
  hivm.hir.vsort ins(%src : memref<8xf16, #hivm.address_space<ub>>)
                 outs(%dst_value, %dst_index : memref<8xf16, #hivm.address_space<ub>>, memref<8xi32, #hivm.address_space<ub>>)
                 descending = false
                 sort_axis = 0
  return
}

// -----

// Rank > 3 i32->i8 VCast: alloc size alignment is skipped and the
// disable_size_align_for_cast attribute is set on the op.
// CHECK-LABEL: func @test_cast_s322s8_4d
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<2x2x2x2xi32, #hivm.address_space<ub>>
// CHECK: %[[DST:.*]] = memref.alloc() : memref<2x2x2x2xi8, #hivm.address_space<ub>>
// CHECK: hivm.hir.vcast {hivm.disable_size_align_for_cast} ins(%[[SRC]] : memref<2x2x2x2xi32, #hivm.address_space<ub>>) outs(%[[DST]] : memref<2x2x2x2xi8, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
func.func @test_cast_s322s8_4d() {
  %s32 = memref.alloc() : memref<2x2x2x2xi32, #hivm.address_space<ub>>
  %s8 = memref.alloc() : memref<2x2x2x2xi8, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%s32 : memref<2x2x2x2xi32, #hivm.address_space<ub>>)
                outs(%s8 : memref<2x2x2x2xi8, #hivm.address_space<ub>>)
                round_mode = #hivm.round_mode<truncwithoverflow>
  return
}

// -----

// Rank > 3 i16->i8 VCast: same behaviour as i32->i8.
// CHECK-LABEL: func @test_cast_s162s8_4d
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<2x2x2x2xi16, #hivm.address_space<ub>>
// CHECK: %[[DST:.*]] = memref.alloc() : memref<2x2x2x2xi8, #hivm.address_space<ub>>
// CHECK: hivm.hir.vcast {hivm.disable_size_align_for_cast} ins(%[[SRC]] : memref<2x2x2x2xi16, #hivm.address_space<ub>>) outs(%[[DST]] : memref<2x2x2x2xi8, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
func.func @test_cast_s162s8_4d() {
  %s16 = memref.alloc() : memref<2x2x2x2xi16, #hivm.address_space<ub>>
  %s8 = memref.alloc() : memref<2x2x2x2xi8, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%s16 : memref<2x2x2x2xi16, #hivm.address_space<ub>>)
                outs(%s8 : memref<2x2x2x2xi8, #hivm.address_space<ub>>)
                round_mode = #hivm.round_mode<truncwithoverflow>
  return
}

// -----

// CHECK:           %[[VAL_16:.*]] = memref.alloc(){{.*}}: memref<1x1x1x1x32xi8, #hivm.address_space<ub>>
// CHECK:           %[[VAL_20:.*]] = scf.for %[[VAL_21:.*]] = %[[VAL_9:.*]] to %[[VAL_10:.*]] step %[[VAL_9:.*]] iter_args(%[[VAL_22:.*]] = %[[VAL_17:.*]]) -> (memref<1x1x1x1x32xi8, #hivm.address_space<ub>>)  : i32 {
// CHECK-DAG:             %[[VAL_28:.*]] = memref.alloc(){{.*}}: memref<1x1x1x1x32xi8, #hivm.address_space<ub>>
// CHECK-DAG:             hivm.hir.vcast {hivm.disable_size_align_for_cast} ins(%[[VAL_27:.*]] : memref<1x1x1x1x32xi32, #hivm.address_space<ub>>) outs(%[[VAL_28]] : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
// CHECK-DAG:             scf.yield %[[VAL_28]] : memref<1x1x1x1x32xi8, {{.*}}#hivm.address_space<ub>>
// CHECK:           }
func.func @triton_yield_iter_args(%arg0: i64, %arg1: memref<?xi8, #hivm.address_space<gm>>, %arg2: memref<?xi8, #hivm.address_space<gm>>, %arg3: memref<?xi8, #hivm.address_space<gm>>, %arg4: memref<?xi8, #hivm.address_space<gm>>, %arg5: memref<?xi8, #hivm.address_space<gm>>, %arg6: i32,  %arg7: i32,  %arg8: i32) {
  %c1_i32 = arith.constant 1 : i32
  %c3_i32 = arith.constant 3 : i32
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg6, %arg7 : i32
  %1 = arith.muli %0, %arg8 : i32
  annotation.mark %1 {logical_block_num} : i32
  %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [0], sizes: [1, 1, 1, 1, 32], strides: [32, 32, 32, 32, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<1x1x1x1x32xi8, strided<[32, 32, 32, 32, 1]>, #hivm.address_space<gm>>
  %alloc = memref.alloc() : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>
  hivm.hir.load ins(%reinterpret_cast : memref<1x1x1x1x32xi8, strided<[32, 32, 32, 32, 1]>, #hivm.address_space<gm>>) outs(%alloc : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
  %reinterpret_cast_0 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [1, 1, 1, 1, 32], strides: [32, 32, 32, 32, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<1x1x1x1x32xi8, strided<[32, 32, 32, 32, 1]>, #hivm.address_space<gm>>
  %alloc_1 = memref.alloc() : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>
  hivm.hir.load ins(%reinterpret_cast_0 : memref<1x1x1x1x32xi8, strided<[32, 32, 32, 32, 1]>, #hivm.address_space<gm>>) outs(%alloc_1 : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
  %alloc_2 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xf16, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%alloc : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) outs(%alloc_2 : memref<1x1x1x1x32xf16, #hivm.address_space<ub>>)
  %alloc_3 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%alloc_2 : memref<1x1x1x1x32xf16, #hivm.address_space<ub>>) outs(%alloc_3 : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>)
  %2 = scf.for %arg9 = %c1_i32 to %c3_i32 step %c1_i32 iter_args(%arg10 = %alloc_1) -> (memref<1x1x1x1x32xi8, #hivm.address_space<ub>>)  : i32 {
    %alloc_5 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xf16, #hivm.address_space<ub>>
    hivm.hir.vcast ins(%arg10 : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) outs(%alloc_5 : memref<1x1x1x1x32xf16, #hivm.address_space<ub>>)
    %alloc_6 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>
    hivm.hir.vcast ins(%alloc_5 : memref<1x1x1x1x32xf16, #hivm.address_space<ub>>) outs(%alloc_6 : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>)
    %alloc_7 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>
    hivm.hir.vadd ins(%alloc_3, %alloc_6 : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>, memref<1x1x1x1x32xf32, #hivm.address_space<ub>>) outs(%alloc_7 : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>)
    %alloc_8 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xi32, #hivm.address_space<ub>>
    hivm.hir.vcast ins(%alloc_7 : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>) outs(%alloc_8 : memref<1x1x1x1x32xi32, #hivm.address_space<ub>>) round_mode = <trunc>
    %alloc_9 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>
    hivm.hir.vcast ins(%alloc_8 : memref<1x1x1x1x32xi32, #hivm.address_space<ub>>) outs(%alloc_9 : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
    scf.yield %alloc_9 : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>
  }
  %reinterpret_cast_4 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [1, 1, 1, 1, 32], strides: [32, 32, 32, 32, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<1x1x1x1x32xi8, strided<[32, 32, 32, 32, 1]>, #hivm.address_space<gm>>
  hivm.hir.store ins(%2 : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) outs(%reinterpret_cast_4 : memref<1x1x1x1x32xi8, strided<[32, 32, 32, 32, 1]>, #hivm.address_space<gm>>)
  return
}

// -----

// CHECK:           %[[VAL_16:.*]] = memref.alloc(){{.*}}: memref<1x1x1x1x32xi8, #hivm.address_space<ub>>
// CHECK:           %[[VAL_20:.*]] = scf.for %[[VAL_21:.*]] = %[[VAL_9:.*]] to %[[VAL_10:.*]] step %[[VAL_9:.*]] iter_args(%[[VAL_22:.*]] = %[[VAL_17:.*]]) -> (memref<1x1x1x1x32xi8, #hivm.address_space<ub>>)  : i32 {
// CHECK-DAG:             %[[VAL_28:.*]] = memref.alloc(){{.*}}: memref<1x1x1x1x32xi8, #hivm.address_space<ub>>
// CHECK-DAG:             hivm.hir.vcast ins(%[[VAL_27:.*]] : memref<1x1x1x1x32xi32, #hivm.address_space<ub>>) outs(%[[VAL_28]] : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
// CHECK-DAG:             scf.yield %[[VAL_28]] : memref<1x1x1x1x32xi8, {{.*}}#hivm.address_space<ub>>
// CHECK:           }
func.func @triton_yield_iter_args_extra(%arg0: i64, %arg1: memref<?xi8, #hivm.address_space<gm>>, %arg2: memref<?xi8, #hivm.address_space<gm>>, %arg3: memref<?xi8, #hivm.address_space<gm>>, %arg4: memref<?xi8, #hivm.address_space<gm>>, %arg5: memref<?xi8, #hivm.address_space<gm>>, %arg6: i32,  %arg7: i32,  %arg8: i32) attributes {hivm.disable_size_align_for_cast} {
  %c1_i32 = arith.constant 1 : i32
  %c3_i32 = arith.constant 3 : i32
  hivm.hir.set_mask_norm
  %0 = arith.muli %arg6, %arg7 : i32
  %1 = arith.muli %0, %arg8 : i32
  annotation.mark %1 {logical_block_num} : i32
  %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [0], sizes: [1, 1, 1, 1, 32], strides: [32, 32, 32, 32, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<1x1x1x1x32xi8, strided<[32, 32, 32, 32, 1]>, #hivm.address_space<gm>>
  %alloc = memref.alloc() : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>
  hivm.hir.load ins(%reinterpret_cast : memref<1x1x1x1x32xi8, strided<[32, 32, 32, 32, 1]>, #hivm.address_space<gm>>) outs(%alloc : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
  %reinterpret_cast_0 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [1, 1, 1, 1, 32], strides: [32, 32, 32, 32, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<1x1x1x1x32xi8, strided<[32, 32, 32, 32, 1]>, #hivm.address_space<gm>>
  %alloc_1 = memref.alloc() : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>
  hivm.hir.load ins(%reinterpret_cast_0 : memref<1x1x1x1x32xi8, strided<[32, 32, 32, 32, 1]>, #hivm.address_space<gm>>) outs(%alloc_1 : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
  %alloc_2 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xf16, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%alloc : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) outs(%alloc_2 : memref<1x1x1x1x32xf16, #hivm.address_space<ub>>)
  %alloc_3 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>
  hivm.hir.vcast ins(%alloc_2 : memref<1x1x1x1x32xf16, #hivm.address_space<ub>>) outs(%alloc_3 : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>)
  %2 = scf.for %arg9 = %c1_i32 to %c3_i32 step %c1_i32 iter_args(%arg10 = %alloc_1) -> (memref<1x1x1x1x32xi8, #hivm.address_space<ub>>)  : i32 {
    %alloc_5 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xf16, #hivm.address_space<ub>>
    hivm.hir.vcast ins(%arg10 : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) outs(%alloc_5 : memref<1x1x1x1x32xf16, #hivm.address_space<ub>>)
    %alloc_6 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>
    hivm.hir.vcast ins(%alloc_5 : memref<1x1x1x1x32xf16, #hivm.address_space<ub>>) outs(%alloc_6 : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>)
    %alloc_7 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>
    hivm.hir.vadd ins(%alloc_3, %alloc_6 : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>, memref<1x1x1x1x32xf32, #hivm.address_space<ub>>) outs(%alloc_7 : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>)
    %alloc_8 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xi32, #hivm.address_space<ub>>
    hivm.hir.vcast ins(%alloc_7 : memref<1x1x1x1x32xf32, #hivm.address_space<ub>>) outs(%alloc_8 : memref<1x1x1x1x32xi32, #hivm.address_space<ub>>) round_mode = <trunc>
    %alloc_9 = memref.alloc() {alignment = 64 : i64} : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>
    hivm.hir.vcast ins(%alloc_8 : memref<1x1x1x1x32xi32, #hivm.address_space<ub>>) outs(%alloc_9 : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) round_mode = <truncwithoverflow>
    scf.yield %alloc_9 : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>
  }
  %reinterpret_cast_4 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [1, 1, 1, 1, 32], strides: [32, 32, 32, 32, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<1x1x1x1x32xi8, strided<[32, 32, 32, 32, 1]>, #hivm.address_space<gm>>
  hivm.hir.store ins(%2 : memref<1x1x1x1x32xi8, #hivm.address_space<ub>>) outs(%reinterpret_cast_4 : memref<1x1x1x1x32xi8, strided<[32, 32, 32, 32, 1]>, #hivm.address_space<gm>>)
  return
}

// -----

// Trailing unit dims are folded away by `hivm-flatten-ops`, so
// `13x1x4x1, permutation = [2, 1, 0, 3]` ends up as a last-axis `13x4` ->
// `4x13` transpose. Its alloc sizes must be padded here, otherwise the
// `transpose_2d_with_last_axis` template rounds the sizes up to whole blocks
// and runs off the end of the buffers.
// CHECK-LABEL: func @test_transpose_trailing_unit_dim
func.func @test_transpose_trailing_unit_dim() {
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<16x1x8x1xf32
// CHECK: %[[SRC_SUBVIEW:.*]] = memref.subview %[[SRC]][0, 0, 0, 0] [13, 1, 4, 1] [1, 1, 1, 1]
// CHECK: %[[DST:.*]] = memref.alloc() : memref<8x1x16x1xf32
// CHECK: %[[DST_SUBVIEW:.*]] = memref.subview %[[DST]][0, 0, 0, 0] [4, 1, 13, 1] [1, 1, 1, 1]
// CHECK: hivm.hir.vtranspose ins(%[[SRC_SUBVIEW]]
// CHECK-SAME: %[[DST_SUBVIEW]]
  %src = memref.alloc() : memref<13x1x4x1xf32, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<4x1x13x1xf32, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<13x1x4x1xf32, #hivm.address_space<ub>>)
                      outs(%dst : memref<4x1x13x1xf32, #hivm.address_space<ub>>)
                      permutation = [2, 1, 0, 3]
  return
}

// -----

// The innermost dim is not a unit dim here, so the transpose really does leave
// the last axis alone: no alloc size alignment, stride alignment handles it.
// CHECK-LABEL: func @test_transpose_non_unit_last_dim
func.func @test_transpose_non_unit_last_dim() {
// CHECK: memref.alloc() : memref<13x1x4x2xf32
// CHECK-NOT: memref.subview
// CHECK: memref.alloc() : memref<4x1x13x2xf32
// CHECK-NOT: memref.subview
  %src = memref.alloc() : memref<13x1x4x2xf32, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<4x1x13x2xf32, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<13x1x4x2xf32, #hivm.address_space<ub>>)
                      outs(%dst : memref<4x1x13x2xf32, #hivm.address_space<ub>>)
                      permutation = [2, 1, 0, 3]
  return
}

// -----

// Non-last-axis transpose: unchanged.
// CHECK-LABEL: func @test_transpose_outer_dims_only
func.func @test_transpose_outer_dims_only() {
// CHECK: memref.alloc() : memref<13x4x5x2xf32
// CHECK-NOT: memref.subview
// CHECK: memref.alloc() : memref<4x13x5x2xf32
// CHECK-NOT: memref.subview
  %src = memref.alloc() : memref<13x4x5x2xf32, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<4x13x5x2xf32, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<13x4x5x2xf32, #hivm.address_space<ub>>)
                      outs(%dst : memref<4x13x5x2xf32, #hivm.address_space<ub>>)
                      permutation = [1, 0, 2, 3]
  return
}

// -----

// Swapping a leading unit axis with the size-13 axis is data-identity once the
// unit dims are folded away, so the flatten result is not a last-axis
// transpose and no alloc size alignment should be applied.
// CHECK-LABEL: func @test_transpose_leading_unit_swap
func.func @test_transpose_leading_unit_swap() {
// CHECK: memref.alloc() : memref<1x13x4x1xf32
// CHECK-NOT: memref.subview
// CHECK: memref.alloc() : memref<13x1x4x1xf32
// CHECK-NOT: memref.subview
  %src = memref.alloc() : memref<1x13x4x1xf32, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<13x1x4x1xf32, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<1x13x4x1xf32, #hivm.address_space<ub>>)
                      outs(%dst : memref<13x1x4x1xf32, #hivm.address_space<ub>>)
                      permutation = [1, 0, 2, 3]
  return
}

// -----

// The leading unit dim collapses, leaving a genuine last-axis 13x4 -> 4x13
// transpose, so alloc sizes must be padded even though the transposed axes are
// not the literal outer dims.
// CHECK-LABEL: func @test_transpose_leading_unit_collapse
func.func @test_transpose_leading_unit_collapse() {
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<1x16x8xf32
// CHECK: %[[SRC_SUBVIEW:.*]] = memref.subview %[[SRC]][0, 0, 0] [1, 13, 4] [1, 1, 1]
// CHECK: %[[DST:.*]] = memref.alloc() : memref<1x8x16xf32
// CHECK: %[[DST_SUBVIEW:.*]] = memref.subview %[[DST]][0, 0, 0] [1, 4, 13] [1, 1, 1]
// CHECK: hivm.hir.vtranspose ins(%[[SRC_SUBVIEW]]
// CHECK-SAME: %[[DST_SUBVIEW]]
  %src = memref.alloc() : memref<1x13x4xf32, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<1x4x13xf32, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<1x13x4xf32, #hivm.address_space<ub>>)
                      outs(%dst : memref<1x4x13xf32, #hivm.address_space<ub>>)
                      permutation = [0, 2, 1]
  return
}

// -----

// The regbase pipeline also runs `hivm-flatten-ops` after the align passes
// (HIVMRegbasePipelines.cpp), so an explicit regbase target must reach the same
// verdict as the membased case above: pad the alloc sizes.
// CHECK-LABEL: func @test_transpose_trailing_unit_dim_regbase
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @test_transpose_trailing_unit_dim_regbase() {
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<16x1x8x1xf32
// CHECK: %[[SRC_SUBVIEW:.*]] = memref.subview %[[SRC]][0, 0, 0, 0] [13, 1, 4, 1] [1, 1, 1, 1]
// CHECK: %[[DST:.*]] = memref.alloc() : memref<8x1x16x1xf32
// CHECK: %[[DST_SUBVIEW:.*]] = memref.subview %[[DST]][0, 0, 0, 0] [4, 1, 13, 1] [1, 1, 1, 1]
// CHECK: hivm.hir.vtranspose ins(%[[SRC_SUBVIEW]]
// CHECK-SAME: %[[DST_SUBVIEW]]
  %src = memref.alloc() : memref<13x1x4x1xf32, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<4x1x13x1xf32, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<13x1x4x1xf32, #hivm.address_space<ub>>)
                      outs(%dst : memref<4x1x13x1xf32, #hivm.address_space<ub>>)
                      permutation = [2, 1, 0, 3]
  return
}
}

// -----

// Same shape family on an explicit membased target, for symmetry with the
// regbase case above.
// CHECK-LABEL: func @test_transpose_trailing_unit_dim_membased
module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
func.func @test_transpose_trailing_unit_dim_membased() {
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<16x1x8x1xf32
// CHECK: %[[SRC_SUBVIEW:.*]] = memref.subview %[[SRC]][0, 0, 0, 0] [13, 1, 4, 1] [1, 1, 1, 1]
// CHECK: %[[DST:.*]] = memref.alloc() : memref<8x1x16x1xf32
// CHECK: %[[DST_SUBVIEW:.*]] = memref.subview %[[DST]][0, 0, 0, 0] [4, 1, 13, 1] [1, 1, 1, 1]
  %src = memref.alloc() : memref<13x1x4x1xf32, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<4x1x13x1xf32, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<13x1x4x1xf32, #hivm.address_space<ub>>)
                      outs(%dst : memref<4x1x13x1xf32, #hivm.address_space<ub>>)
                      permutation = [2, 1, 0, 3]
  return
}
}

// -----

// Regbase, innermost dim is not a unit dim: still not a last-axis transpose, so
// no alloc size alignment.
// CHECK-LABEL: func @test_transpose_non_unit_last_dim_regbase
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @test_transpose_non_unit_last_dim_regbase() {
// CHECK: memref.alloc() : memref<13x1x4x2xf32
// CHECK-NOT: memref.subview
// CHECK: memref.alloc() : memref<4x1x13x2xf32
// CHECK-NOT: memref.subview
  %src = memref.alloc() : memref<13x1x4x2xf32, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<4x1x13x2xf32, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<13x1x4x2xf32, #hivm.address_space<ub>>)
                      outs(%dst : memref<4x1x13x2xf32, #hivm.address_space<ub>>)
                      permutation = [2, 1, 0, 3]
  return
}
}

// -----

// Swapping unit dimensions while preserving the relative order of all non-unit
// dimensions (80, 2) is a logical no-op and must skip alloc size alignment.
// CHECK-LABEL: func @test_transpose_noop_swapping_unit_dims
module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
func.func @test_transpose_noop_swapping_unit_dims() {
// CHECK: memref.alloc() : memref<1x1x80x1x2x1x1xbf16
// CHECK-NOT: memref.subview
// CHECK: memref.alloc() : memref<1x1x80x1x2x1x1xbf16
// CHECK-NOT: memref.subview
  %src = memref.alloc() : memref<1x1x80x1x2x1x1xbf16, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<1x1x80x1x2x1x1xbf16, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<1x1x80x1x2x1x1xbf16, #hivm.address_space<ub>>)
                      outs(%dst : memref<1x1x80x1x2x1x1xbf16, #hivm.address_space<ub>>)
                      permutation = [5, 1, 2, 3, 4, 0, 6]
  return
}
}

// -----

// Chained 7D transposes (no-op feeding real transpose): the no-op is skipped
// and the real transpose pads only non-unit transposed axes.
// CHECK-LABEL: func @test_transpose_noop_chained_with_real_transpose
module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
func.func @test_transpose_noop_chained_with_real_transpose() {
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<1x1x80x1x2x1x1xbf16
// CHECK: %[[MID:.*]] = memref.alloc() : memref<1x1x80x1x16x1x1xbf16
// CHECK: %[[MID_VIEW:.*]] = memref.subview %[[MID]][0, 0, 0, 0, 0, 0, 0] [1, 1, 80, 1, 2, 1, 1] [1, 1, 1, 1, 1, 1, 1]
// CHECK: hivm.hir.vtranspose ins(%[[SRC]] : {{.*}}) outs(%[[MID_VIEW]] : {{.*}}) permutation = [6, 1, 2, 3, 4, 5, 0]
// CHECK: %[[DST:.*]] = memref.alloc() : memref<16x1x80x1x1x1x1xbf16
// CHECK: %[[DST_VIEW:.*]] = memref.subview %[[DST]][0, 0, 0, 0, 0, 0, 0] [2, 1, 80, 1, 1, 1, 1] [1, 1, 1, 1, 1, 1, 1]
// CHECK: hivm.hir.vtranspose ins(%[[MID_VIEW]] : {{.*}}) outs(%[[DST_VIEW]] : {{.*}}) permutation = [4, 1, 2, 3, 0, 5, 6]
  %src = memref.alloc() : memref<1x1x80x1x2x1x1xbf16, #hivm.address_space<ub>>
  %mid = memref.alloc() : memref<1x1x80x1x2x1x1xbf16, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<1x1x80x1x2x1x1xbf16, #hivm.address_space<ub>>)
                      outs(%mid : memref<1x1x80x1x2x1x1xbf16, #hivm.address_space<ub>>)
                      permutation = [6, 1, 2, 3, 4, 5, 0]
  %dst = memref.alloc() : memref<2x1x80x1x1x1x1xbf16, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%mid : memref<1x1x80x1x2x1x1xbf16, #hivm.address_space<ub>>)
                      outs(%dst : memref<2x1x80x1x1x1x1xbf16, #hivm.address_space<ub>>)
                      permutation = [4, 1, 2, 3, 0, 5, 6]
  return
}
}

// -----

// Chained 6D real transposes sharing %mid (4x5x3x1x2x1): skipping extent-1
// transposed axes keeps %mid at 4x16x16x1x16x1 instead of 4x16x16x1x16x16.
// CHECK-LABEL: func @test_transpose_chained_real_with_unit_dim
module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
func.func @test_transpose_chained_real_with_unit_dim() {
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<4x16x3x1x16x1xi16
// CHECK: %[[MID:.*]] = memref.alloc() : memref<4x16x16x1x16x1xi16
// CHECK: %[[DST:.*]] = memref.alloc() : memref<4x5x1x1x2x16xi16
  %src = memref.alloc() : memref<4x2x3x1x5x1xi16, #hivm.address_space<ub>>
  %mid = memref.alloc() : memref<4x5x3x1x2x1xi16, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<4x2x3x1x5x1xi16, #hivm.address_space<ub>>)
                      outs(%mid : memref<4x5x3x1x2x1xi16, #hivm.address_space<ub>>)
                      permutation = [0, 4, 2, 3, 1, 5]
  %dst = memref.alloc() : memref<4x5x1x1x2x3xi16, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%mid : memref<4x5x3x1x2x1xi16, #hivm.address_space<ub>>)
                      outs(%dst : memref<4x5x1x1x2x3xi16, #hivm.address_space<ub>>)
                      permutation = [0, 1, 5, 3, 4, 2]
  return
}
}

// -----

// Exchanged outer unit dim on both membased and regbase skips padding the
// extent-1 axis and pads only the non-unit transposed axis (3000 -> 3008).
// CHECK-LABEL: func @test_transpose_exchanged_outer_unit_dim
func.func @test_transpose_exchanged_outer_unit_dim() {
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<1x4x3008x1xf32
// CHECK: %[[DST:.*]] = memref.alloc() : memref<3008x4x1x1xf32
  %src = memref.alloc() : memref<1x4x3000x1xf32, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<3000x4x1x1xf32, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<1x4x3000x1xf32, #hivm.address_space<ub>>)
                      outs(%dst : memref<3000x4x1x1xf32, #hivm.address_space<ub>>)
                      permutation = [2, 1, 0, 3]
  return
}

// -----

// CHECK-LABEL: func @test_transpose_exchanged_outer_unit_dim_regbase
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @test_transpose_exchanged_outer_unit_dim_regbase() {
// CHECK: %[[SRC:.*]] = memref.alloc() : memref<1x4x3008x1xf32
// CHECK: %[[DST:.*]] = memref.alloc() : memref<3008x4x1x1xf32
  %src = memref.alloc() : memref<1x4x3000x1xf32, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<3000x4x1x1xf32, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src : memref<1x4x3000x1xf32, #hivm.address_space<ub>>)
                      outs(%dst : memref<3000x4x1x1xf32, #hivm.address_space<ub>>)
                      permutation = [2, 1, 0, 3]
  return
}
}

// -----

// All-unit and single-non-unit transposes have <= 1 non-unit dims and are
// pure no-ops.
// CHECK-LABEL: func @test_transpose_noop_all_unit_and_single_non_unit
func.func @test_transpose_noop_all_unit_and_single_non_unit() {
// CHECK: memref.alloc() : memref<1x13x1xf32
// CHECK: memref.alloc() : memref<13x1x1xf32
// CHECK: memref.alloc() : memref<1x1x1xf32
// CHECK: memref.alloc() : memref<1x1x1xf32
// CHECK-NOT: memref.subview
  %src0 = memref.alloc() : memref<1x13x1xf32, #hivm.address_space<ub>>
  %dst0 = memref.alloc() : memref<13x1x1xf32, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src0 : memref<1x13x1xf32, #hivm.address_space<ub>>)
                      outs(%dst0 : memref<13x1x1xf32, #hivm.address_space<ub>>)
                      permutation = [1, 0, 2]
  %src1 = memref.alloc() : memref<1x1x1xf32, #hivm.address_space<ub>>
  %dst1 = memref.alloc() : memref<1x1x1xf32, #hivm.address_space<ub>>
  hivm.hir.vtranspose ins(%src1 : memref<1x1x1xf32, #hivm.address_space<ub>>)
                      outs(%dst1 : memref<1x1x1xf32, #hivm.address_space<ub>>)
                      permutation = [2, 1, 0]
  return
}
