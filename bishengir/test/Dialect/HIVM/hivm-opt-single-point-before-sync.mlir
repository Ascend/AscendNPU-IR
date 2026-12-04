// RUN: bishengir-opt %s --lower-hivm-pipeline="target=Ascend950PR_9579 enable-preload=true enable-mixed-cv=true set-cv-pipeline-mode=skew set-workspace-multibuffer=2 enable-triton-kernel-compile=true" | FileCheck %s

// Regression test from:
//   test_cross_iter_from_cv_pipelining.py::test_tc_ci_cvp_005[if_true-float16-1-1]
// Verify that hivm-opt-single-point is NOT re-run inside post-sync
// canonicalizationHIVMPipeline: the 1-element UB->UB hivm.hir.copy into the
// strided<[8]> subview must remain a PIPE_V hivm.hir.copy (not scalarized to
// PIPE_S memref.load/memref.store after sync flags have already been inserted).

// CHECK-LABEL: func.func @kernel_ci_cvfor_if_c_else_v_mix_aiv(
// CHECK:       hivm.hir.copy ins(%collapse_shape{{.*}} : memref<1xf32, #hivm.address_space<ub>>) outs(%collapse_shape{{.*}} : memref<1xf32, strided<[8]>, #hivm.address_space<ub>>)
// CHECK:       hivm.hir.copy ins({{.*}} : memref<128xf32, #hivm.address_space<ub>>) outs({{.*}} : memref<128xf32, #hivm.address_space<ub>>)
// CHECK-NEXT:  hivm.hir.set_flag[<PIPE_V>, <PIPE_MTE3>, <EVENT_ID0>]
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">, #dlti.dl_entry<"UB_BANK_GROUP_COUNT", 16 : i32>>>, hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @kernel_ci_cvfor_if_c_else_v(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg2: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg3: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg4: memref<?xf16>, %arg5: memref<?xf16> {tt.tensor_kind = 0 : i32}, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, true, false, false, false, false]> : vector<10xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %c0_i32 = arith.constant 0 : i32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %cst_1 = arith.constant -1.000000e+00 : f32
    %false = arith.constant false
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %0 = arith.muli %arg7, %arg8 : i32
    %1 = arith.muli %0, %arg9 : i32
    annotation.mark %1 {logical_block_num} : i32
    %2 = tensor.empty() : tensor<1x1xf32>
    %3 = hivm.hir.vbrc ins(%cst : f32) outs(%2 : tensor<1x1xf32>) -> tensor<1x1xf32>
    %reinterpret_cast = memref.reinterpret_cast %arg5 to offset: [0], sizes: [1, 1], strides: [1, 1] : memref<?xf16> to memref<1x1xf16, strided<[1, 1]>>
    %4 = scf.for %arg10 = %c0_i32 to %arg6 step %c1_i32 iter_args(%arg11 = %3) -> (tensor<1x1xf32>)  : i32 {
      %alloc = memref.alloc() : memref<1x1xf16>
      hivm.hir.load ins(%reinterpret_cast : memref<1x1xf16, strided<[1, 1]>>) outs(%alloc : memref<1x1xf16>) eviction_policy = <EvictFirst>
      %5 = bufferization.to_tensor %alloc restrict writable : memref<1x1xf16>
      %6 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%5 : tensor<1x1xf16>) outs(%2 : tensor<1x1xf32>) -> tensor<1x1xf32>
      %7 = hivm.hir.mmadL1 ins(%arg11, %6, %false, %c0, %c0, %c0 : tensor<1x1xf32>, tensor<1x1xf32>, i1, index, index, index) outs(%3 : tensor<1x1xf32>) -> tensor<1x1xf32>
      %8 = hivm.hir.vmul ins(%7, %cst_1 : tensor<1x1xf32>, f32) outs(%2 : tensor<1x1xf32>) -> tensor<1x1xf32>
      %9 = hivm.hir.vexp ins(%8 : tensor<1x1xf32>) outs(%2 : tensor<1x1xf32>) -> tensor<1x1xf32>
      %10 = hivm.hir.vadd ins(%9, %cst_0 : tensor<1x1xf32>, f32) outs(%2 : tensor<1x1xf32>) -> tensor<1x1xf32>
      %11 = tensor.empty() : tensor<1x1xf32>
      %12 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%11 : tensor<1x1xf32>) -> tensor<1x1xf32>
      %13 = hivm.hir.vdiv ins(%12, %10 : tensor<1x1xf32>, tensor<1x1xf32>) outs(%2 : tensor<1x1xf32>) -> tensor<1x1xf32>
      scf.yield %13 : tensor<1x1xf32>
    }
    %reinterpret_cast_2 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [1, 1], strides: [1, 1] : memref<?xf32> to memref<1x1xf32, strided<[1, 1]>>
    hivm.hir.store ins(%4 : tensor<1x1xf32>) outs(%reinterpret_cast_2 : memref<1x1xf32, strided<[1, 1]>>)
    return
  }
}
