// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9589 -convert-hivm-to-std -split-input-file| FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9589 -convert-hivm-to-std="mark-libcall-noinline=true" -split-input-file | FileCheck %s --check-prefix=NOINLINE

module {
  func.func private @triton_argmax_dim0_3d_outlined_vf_0(%arg0: memref<13x270xi8, #hivm.address_space<ub>>, %arg1: memref<13x270xf16, #hivm.address_space<ub>>)
  func.func @triton_argmax_dim0_3d(%arg0: i64, %arg1: memref<?xi8, #hivm.address_space<gm>>, %arg2: memref<?xi8, #hivm.address_space<gm>>, %arg3: memref<?xi8, #hivm.address_space<gm>> , %arg4: memref<?xi32, #hivm.address_space<gm>> , %arg5: i32, %arg6: i32, %arg7: i32) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %c11104_i64 = arith.constant 11104 : i64
    %c10560_i64 = arith.constant 10560 : i64
    %c3520_i64 = arith.constant 3520 : i64
    %c0_i64 = arith.constant 0 : i64
    hivm.hir.set_ctrl false at ctrl[60]
    hivm.hir.set_ctrl true at ctrl[48]
    %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [0], sizes: [13, 27, 10], strides: [270, 10, 1] : memref<?xi8, #hivm.address_space<gm>> to memref<13x27x10xi8, strided<[270, 10, 1]>, #hivm.address_space<gm>>
    %collapse_shape = memref.collapse_shape %reinterpret_cast [[0], [1, 2]] : memref<13x27x10xi8, strided<[270, 10, 1]>, #hivm.address_space<gm>> into memref<13x270xi8, strided<[270, 1]>, #hivm.address_space<gm>>
    %0 = hivm.hir.pointer_cast(%c0_i64) : memref<13x270xi8, #hivm.address_space<ub>>
    hivm.hir.load ins(%collapse_shape : memref<13x270xi8, strided<[270, 1]>, #hivm.address_space<gm>>) outs(%0 : memref<13x270xi8, #hivm.address_space<ub>>) eviction_policy = <EvictFirst>
    hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
    %1 = hivm.hir.pointer_cast(%c3520_i64) : memref<13x270xf16, #hivm.address_space<ub>>
    hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, <EVENT_ID0>]
    call @triton_argmax_dim0_3d_outlined_vf_0(%0, %1) {hivm.vector_function, no_inline} : (memref<13x270xi8, #hivm.address_space<ub>>, memref<13x270xf16, #hivm.address_space<ub>>) -> ()
    %2 = hivm.hir.pointer_cast(%c10560_i64) : memref<1x270xf16, #hivm.address_space<ub>>
    %3 = hivm.hir.pointer_cast(%c11104_i64) : memref<1x270xi32, #hivm.address_space<ub>>
    // CHECK: call @reduce_max_with_index_left_ra_half(%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}})
    // NOINLINE: func.func private @reduce_max_with_index_left_ra_half({{.*}}) attributes {
    // NOINLINE-SAME: hacc.noinline
    hivm.hir.vreduce <max_with_index_left> ins(%1 : memref<13x270xf16, #hivm.address_space<ub>>) outs(%2, %3 : memref<1x270xf16, #hivm.address_space<ub>>, memref<1x270xi32, #hivm.address_space<ub>>) unsigned_src = true tie_break_left = true reduce_dims = [0]
    hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
    %collapse_shape_0 = memref.collapse_shape %3 [[0, 1]] : memref<1x270xi32, #hivm.address_space<ub>> into memref<270xi32, #hivm.address_space<ub>>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [27, 10], strides: [10, 1] : memref<?xi32, #hivm.address_space<gm>> to memref<27x10xi32, strided<[10, 1]>, #hivm.address_space<gm>>
    %collapse_shape_2 = memref.collapse_shape %reinterpret_cast_1 [[0, 1]] : memref<27x10xi32, strided<[10, 1]>, #hivm.address_space<gm>> into memref<270xi32, strided<[1]>, #hivm.address_space<gm>>
    hivm.hir.wait_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
    hivm.hir.store ins(%collapse_shape_0 : memref<270xi32, #hivm.address_space<ub>>) outs(%collapse_shape_2 : memref<270xi32, strided<[1]>, #hivm.address_space<gm>>)
    hivm.hir.pipe_barrier[<PIPE_ALL>]
    return
  }
}
// -----
module {
  // CHECK-LABEL: test_mmadmxL1_transpose
  func.func @test_mmadmxL1_transpose() {
    %ma = memref.alloc() : memref<256x128xf8E5M2>
    %mb = memref.alloc() : memref<128x256xf8E5M2>
    %ma_t = memref.alloc() : memref<128x256xf8E5M2>
    %mb_t = memref.alloc() : memref<256x128xf8E5M2>
    %scaleA = memref.alloc() : memref<256x4xui8>
    %scaleB = memref.alloc() : memref<256x4xui8>
    %mc = memref.alloc() : memref<256x256xf32>
    %init = arith.constant 1 : i1
    %c256 = arith.constant 256 : index
    %c128 = arith.constant 128 : index

    // CHECK: call @mmadmxL1_float8_e5m2_t_float8_e5m2_t_to_float_ta
    hivm.hir.mmadmxL1 {a_transpose}
      ins(%ma_t, %mb, %scaleA, %scaleB, %init, %c256, %c128, %c256 :
          memref<128x256xf8E5M2>, memref<128x256xf8E5M2>,
          memref<256x4xui8>, memref<256x4xui8>, i1, index, index, index)
      outs(%mc : memref<256x256xf32>)

    // CHECK: call @mmadmxL1_float8_e5m2_t_float8_e5m2_t_to_float_tb
    hivm.hir.mmadmxL1 {b_transpose}
      ins(%ma, %mb_t, %scaleA, %scaleB, %init, %c256, %c128, %c256 :
          memref<256x128xf8E5M2>, memref<256x128xf8E5M2>,
          memref<256x4xui8>, memref<256x4xui8>, i1, index, index, index)
      outs(%mc : memref<256x256xf32>)

    // CHECK: call @mmadmxL1_float8_e5m2_t_float8_e5m2_t_to_float_ta_tb
    hivm.hir.mmadmxL1 {a_transpose, b_transpose}
      ins(%ma_t, %mb_t, %scaleA, %scaleB, %init, %c256, %c128, %c256 :
          memref<128x256xf8E5M2>, memref<256x128xf8E5M2>,
          memref<256x4xui8>, memref<256x4xui8>, i1, index, index, index)
      outs(%mc : memref<256x256xf32>)
    return
  }
}
// -----
module {
  // CHECK-LABEL: test_mmadmxL1_mixed_native_fp8
  func.func @test_mmadmxL1_mixed_native_fp8() {
    %ma = memref.alloc() : memref<256x128xf8E4M3FN>
    %mb = memref.alloc() : memref<128x256xf8E5M2>
    %ma_t = memref.alloc() : memref<128x256xf8E4M3FN>
    %mb_t = memref.alloc() : memref<256x128xf8E5M2>
    %scaleA = memref.alloc() : memref<256x4xui8>
    %scaleB = memref.alloc() : memref<256x4xui8>
    %mc = memref.alloc() : memref<256x256xf32>
    %init = arith.constant 1 : i1
    %c256 = arith.constant 256 : index
    %c128 = arith.constant 128 : index

    // CHECK: call @mmadmxL1_float8_e4m3_t_float8_e5m2_t_to_float
    hivm.hir.mmadmxL1
      ins(%ma, %mb, %scaleA, %scaleB, %init, %c256, %c128, %c256 :
          memref<256x128xf8E4M3FN>, memref<128x256xf8E5M2>,
          memref<256x4xui8>, memref<256x4xui8>, i1, index, index, index)
      outs(%mc : memref<256x256xf32>)

    // CHECK: call @mmadmxL1_float8_e4m3_t_float8_e5m2_t_to_float_ta
    hivm.hir.mmadmxL1 {a_transpose}
      ins(%ma_t, %mb, %scaleA, %scaleB, %init, %c256, %c128, %c256 :
          memref<128x256xf8E4M3FN>, memref<128x256xf8E5M2>,
          memref<256x4xui8>, memref<256x4xui8>, i1, index, index, index)
      outs(%mc : memref<256x256xf32>)

    // CHECK: call @mmadmxL1_float8_e4m3_t_float8_e5m2_t_to_float_tb
    hivm.hir.mmadmxL1 {b_transpose}
      ins(%ma, %mb_t, %scaleA, %scaleB, %init, %c256, %c128, %c256 :
          memref<256x128xf8E4M3FN>, memref<256x128xf8E5M2>,
          memref<256x4xui8>, memref<256x4xui8>, i1, index, index, index)
      outs(%mc : memref<256x256xf32>)

    // CHECK: call @mmadmxL1_float8_e4m3_t_float8_e5m2_t_to_float_ta_tb
    hivm.hir.mmadmxL1 {a_transpose, b_transpose}
      ins(%ma_t, %mb_t, %scaleA, %scaleB, %init, %c256, %c128, %c256 :
          memref<128x256xf8E4M3FN>, memref<256x128xf8E5M2>,
          memref<256x4xui8>, memref<256x4xui8>, i1, index, index, index)
      outs(%mc : memref<256x256xf32>)
    return
  }
}
// -----
module {
  // CHECK-LABEL: test_mmadmxL1_fp8_format
  func.func @test_mmadmxL1_fp8_format() {
    %ma = memref.alloc() : memref<256x128xi8>
    %mb = memref.alloc() : memref<128x256xi8>
    %scaleA = memref.alloc() : memref<256x4xui8>
    %scaleB = memref.alloc() : memref<256x4xui8>
    %mc = memref.alloc() : memref<256x256xf32>
    %init = arith.constant 1 : i1
    %c256 = arith.constant 256 : index
    %c128 = arith.constant 128 : index

    // CHECK: call @mmadmxL1_int8_t_to_float_lhs_format_fp8_e5m2_t_rhs_format_fp8_e5m2_t
    hivm.hir.mmadmxL1 {lhsFormat = 1 : i32, rhsFormat = 1 : i32}
      ins(%ma, %mb, %scaleA, %scaleB, %init, %c256, %c128, %c256 :
          memref<256x128xi8>, memref<128x256xi8>,
          memref<256x4xui8>, memref<256x4xui8>, i1, index, index, index)
      outs(%mc : memref<256x256xf32>)

    // CHECK: call @mmadmxL1_int8_t_to_float_lhs_format_fp8_e4m3_t_rhs_format_fp8_e4m3_t
    hivm.hir.mmadmxL1 {lhsFormat = 2 : i32, rhsFormat = 2 : i32}
      ins(%ma, %mb, %scaleA, %scaleB, %init, %c256, %c128, %c256 :
          memref<256x128xi8>, memref<128x256xi8>,
          memref<256x4xui8>, memref<256x4xui8>, i1, index, index, index)
      outs(%mc : memref<256x256xf32>)

    // CHECK: call @mmadmxL1_int8_t_to_float_lhs_format_fp8_e5m2_t_rhs_format_fp8_e4m3_t
    hivm.hir.mmadmxL1 {lhsFormat = 1 : i32, rhsFormat = 2 : i32}
      ins(%ma, %mb, %scaleA, %scaleB, %init, %c256, %c128, %c256 :
          memref<256x128xi8>, memref<128x256xi8>,
          memref<256x4xui8>, memref<256x4xui8>, i1, index, index, index)
      outs(%mc : memref<256x256xf32>)
    return
  }
}
// -----
module {
  // CHECK-LABEL: func @test_sync_block_lock_unlock
  func.func @test_sync_block_lock_unlock() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %lock = memref.alloc() : memref<1xi64>
    // CHECK: call @sync_block_lock
    hivm.hir.sync_block_lock lock_var(%lock : memref<1xi64>)
    // CHECK: call @sync_block_unlock
    hivm.hir.sync_block_unlock lock_var(%lock : memref<1xi64>)
    return
  }
}
// -----
module {
  // CHECK-LABEL: func @test_sync_block_lock_unlock_with_subblock
  func.func @test_sync_block_lock_unlock_with_subblock() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %lock = memref.alloc() : memref<1xi64>
    // CHECK: call @sync_block_lock_with_subblock
    hivm.hir.sync_block_lock {hivm.sync_block_lock_with_subblock} lock_var(%lock : memref<1xi64>)
    // CHECK: call @sync_block_unlock_with_subblock
    hivm.hir.sync_block_unlock {hivm.sync_block_lock_with_subblock} lock_var(%lock : memref<1xi64>)
    return
  }
}
// -----
module {
  // CHECK-LABEL: func @test_sync_block_lock_unlock_unordered
  func.func @test_sync_block_lock_unlock_unordered() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %lock = memref.alloc() : memref<1xi64>
    // CHECK: call @sync_block_lock_unordered
    hivm.hir.sync_block_lock {ordering = #hivm.ordering<unordered>} lock_var(%lock : memref<1xi64>)
    // CHECK: call @sync_block_unlock_unordered
    hivm.hir.sync_block_unlock {ordering = #hivm.ordering<unordered>} lock_var(%lock : memref<1xi64>)
    // CHECK-NOT: ordering
    return
  }
}
// -----
module {
  // CHECK-LABEL: func @test_sync_block_lock_unlock_unordered_with_subblock
  func.func @test_sync_block_lock_unlock_unordered_with_subblock() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %lock = memref.alloc() : memref<1xi64>
    // CHECK: call @sync_block_lock_unordered_with_subblock
    hivm.hir.sync_block_lock {hivm.sync_block_lock_with_subblock, ordering = #hivm.ordering<unordered>}
        lock_var(%lock : memref<1xi64>)
    // CHECK: call @sync_block_unlock_unordered_with_subblock
    hivm.hir.sync_block_unlock {hivm.sync_block_lock_with_subblock, ordering = #hivm.ordering<unordered>}
        lock_var(%lock : memref<1xi64>)
    // CHECK-NOT: ordering
    return
  }
}
// -----
module {
  // CHECK-LABEL: func.func @convert_conv1d(
  // CHECK: %[[STRIDE_W:.*]] = arith.constant 3 : i64
  // CHECK: %[[DILATION_W:.*]] = arith.constant 4 : i64
  // CHECK: call @conv2d_group_half_to_float({{.*}}, %[[STRIDE_W]], {{.*}}, %[[DILATION_W]], {{.*}})
  // CHECK-NOT: hivm.hir.Conv1dL1
  func.func @convert_conv1d(
      %input: memref<1x2x1x128x16xf16, #hivm.address_space<cbuf>>,
      %weight: memref<1x1x5x32x16xf16, #hivm.address_space<cbuf>>,
      %output: memref<128x32xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    hivm.hir.Conv1dL1 {dilation = 4 : i32, groups = 2 : i32,
                       padding = 1 : i32, stride = 3 : i32}
        ins(%input, %weight, %true
            : memref<1x2x1x128x16xf16, #hivm.address_space<cbuf>>,
              memref<1x1x5x32x16xf16, #hivm.address_space<cbuf>>, i1)
        outs(%output : memref<128x32xf32, #hivm.address_space<cc>>)
    return
  }
}
// -----
module {
  // CHECK-LABEL: func.func @convert_conv1d_asymmetric_padding(
  // CHECK-DAG: %[[PAD1_L:.*]] = arith.constant 1 : i64
  // CHECK-DAG: %[[PAD1_R:.*]] = arith.constant 2 : i64
  // CHECK: call @conv2d_group_half_to_float({{.*}}, %[[PAD1_L]], %[[PAD1_R]], {{.*}})
  // CHECK-NOT: hivm.hir.Conv1dL1
  func.func @convert_conv1d_asymmetric_padding(
      %input: memref<1x2x1x128x16xf16, #hivm.address_space<cbuf>>,
      %weight: memref<1x1x5x32x16xf16, #hivm.address_space<cbuf>>,
      %output: memref<128x32xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    hivm.hir.Conv1dL1 {dilation = 1 : i32, groups = 2 : i32, padding = [1, 2], stride = 3 : i32}
        ins(%input, %weight, %true
            : memref<1x2x1x128x16xf16, #hivm.address_space<cbuf>>,
              memref<1x1x5x32x16xf16, #hivm.address_space<cbuf>>, i1)
        outs(%output : memref<128x32xf32, #hivm.address_space<cc>>)
    return
  }
}
// -----
module {
  // CHECK-LABEL: func.func @convert_conv2d(
  // CHECK-DAG: %[[STRIDE_H:.*]] = arith.constant 2 : i64
  // CHECK-DAG: %[[STRIDE_W:.*]] = arith.constant 3 : i64
  // CHECK-DAG: %[[DILATION_H:.*]] = arith.constant 4 : i64
  // CHECK-DAG: %[[DILATION_W:.*]] = arith.constant 5 : i64
  // CHECK: call @conv2d_group_half_to_float({{.*}}, %[[STRIDE_H]], %[[STRIDE_W]], %[[DILATION_H]], %[[DILATION_W]], {{.*}})
  // CHECK-NOT: hivm.hir.Conv2dL1
  func.func @convert_conv2d(
      %input: memref<1x1x1x128x16xf16, #hivm.address_space<cbuf>>,
      %weight: memref<1x1x5x32x16xf16, #hivm.address_space<cbuf>>,
      %output: memref<128x32xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    hivm.hir.Conv2dL1 {dilation = [4, 5], groups = 1 : i32,
                       padding = 1 : i32, stride = [2, 3]}
        ins(%input, %weight, %true
            : memref<1x1x1x128x16xf16, #hivm.address_space<cbuf>>,
              memref<1x1x5x32x16xf16, #hivm.address_space<cbuf>>, i1)
        outs(%output : memref<128x32xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----
module {
  // CHECK-LABEL: func.func @convert_conv2d_asymmetric_padding(
  // CHECK-DAG: %[[PAD_T:.*]] = arith.constant 1 : i64
  // CHECK-DAG: %[[PAD_B:.*]] = arith.constant 2 : i64
  // CHECK-DAG: %[[PAD_L:.*]] = arith.constant 3 : i64
  // CHECK-DAG: %[[PAD_R:.*]] = arith.constant 4 : i64
  // CHECK: call @conv2d_group_half_to_float({{.*}}, %[[PAD_T]], %[[PAD_B]], %[[PAD_L]], %[[PAD_R]], {{.*}})
  // CHECK-NOT: hivm.hir.Conv2dL1
  func.func @convert_conv2d_asymmetric_padding(
      %input: memref<1x1x1x128x16xf16, #hivm.address_space<cbuf>>,
      %weight: memref<1x1x5x32x16xf16, #hivm.address_space<cbuf>>,
      %output: memref<128x32xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    hivm.hir.Conv2dL1 {dilation = 1 : i32, groups = 1 : i32, padding = [1, 2, 3, 4], stride = [2, 3]}
        ins(%input, %weight, %true
            : memref<1x1x1x128x16xf16, #hivm.address_space<cbuf>>,
              memref<1x1x5x32x16xf16, #hivm.address_space<cbuf>>, i1)
        outs(%output : memref<128x32xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----
module {
  // CHECK-LABEL: func.func @convert_conv2d_scalar_stride(
  // CHECK-DAG: %[[GROUP:.*]] = arith.constant 2 : i64
  // CHECK-DAG: %[[STRIDE:.*]] = arith.constant 3 : i64
  // CHECK: call @conv2d_group_half_to_float({{.*}}, %[[GROUP]], {{.*}}, %[[STRIDE]], %[[STRIDE]], {{.*}})
  // CHECK-NOT: hivm.hir.Conv2dL1
  func.func @convert_conv2d_scalar_stride(
      %input: memref<1x2x1x128x16xf16, #hivm.address_space<cbuf>>,
      %weight: memref<1x1x5x32x16xf16, #hivm.address_space<cbuf>>,
      %output: memref<128x32xf32, #hivm.address_space<cc>>) {
    %true = arith.constant true
    hivm.hir.Conv2dL1 {dilation = 1 : i32, groups = 2 : i32, padding = 1 : i32, stride = 3 : i32}
        ins(%input, %weight, %true
            : memref<1x2x1x128x16xf16, #hivm.address_space<cbuf>>,
              memref<1x1x5x32x16xf16, #hivm.address_space<cbuf>>, i1)
        outs(%output : memref<128x32xf32, #hivm.address_space<cc>>)
    return
  }
}

// -----
module {
  // CHECK-DAG: func.func private @vshl_2d_int16_t(memref<{{.*}}>, memref<{{.*}}>, memref<{{.*}}>)
  // CHECK-DAG: func.func private @vshr_2d_int16_t(memref<{{.*}}>, memref<{{.*}}>, memref<{{.*}}>)
  func.func @test_binary_vector_vv_2d_int16() attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %ubA = memref.alloc() : memref<3x16xi16>
    %ubShift = memref.alloc() : memref<3x16xi16>
    %ubB = memref.alloc() : memref<3x16xi16>
    // CHECK: call @vshl_2d_int16_t
    hivm.hir.vshl ins(%ubA, %ubShift : memref<3x16xi16>, memref<3x16xi16>) outs(%ubB : memref<3x16xi16>)
    // CHECK: call @vshr_2d_int16_t
    hivm.hir.vshr ins(%ubA, %ubShift : memref<3x16xi16>, memref<3x16xi16>) outs(%ubB : memref<3x16xi16>)
    return
  }
}
