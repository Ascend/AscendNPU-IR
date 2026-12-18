// RUN: bishengir-opt %s --adapt-gpu-kernel -o %t.mlir
// RUN: cat %t.mlir | FileCheck %s
// RUN: bishengir-opt %s --adapt-gpu-kernel="pass-raw-program-id=true" -o %t.raw.mlir
// RUN: FileCheck %s --check-prefix=RAW --input-file=%t.raw.mlir --implicit-check-not=llvm.udiv --implicit-check-not=llvm.urem

// Raw IDs are an explicit wrapper ABI choice, independent of the compile flow.
// RAW-LABEL: llvm.func @adapt_gpu_kernel_test(
// RAW: %[[RAW_ID:.*]] = hivm.hir.get_block_idx -> i64
// RAW-NEXT: %[[RAW_GX:.*]] = llvm.zext %{{.*}} : i32 to i64
// RAW-NEXT: %[[RAW_GY:.*]] = llvm.zext %{{.*}} : i32 to i64
// RAW-NEXT: %[[RAW_GZ:.*]] = llvm.zext %{{.*}} : i32 to i64
// RAW-NEXT: %[[ZERO_Y:.*]] = llvm.mlir.constant(0 : i64)
// RAW-NEXT: %[[ZERO_Z:.*]] = llvm.mlir.constant(0 : i64)
// RAW: launch_func @adapt_gpu_kernel_test_vf_simt
// RAW-SAME: %[[RAW_GX]]
// RAW-SAME: %[[RAW_GY]]
// RAW-SAME: %[[RAW_GZ]]
// RAW-SAME: %[[RAW_ID]]
// RAW-SAME: %[[ZERO_Y]]
// RAW-SAME: %[[ZERO_Z]]

module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 32 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 32 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 64 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend910_9589">, "ttg.simt-optimization-mode" = 100 : i32, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.shared = 128 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32} {
    llvm.mlir.global external @global_smem() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<0 x i8>
    // CHECK: llvm.mlir.global private constant @_debug_prefix_keep("debug") {addr_space = 1 : i32}
    llvm.mlir.global private constant @_debug_prefix_keep("debug") {addr_space = 1 : i32}
    // CHECK: llvm.mlir.global private constant @_debug_msg_keep("message") {addr_space = 1 : i32}
    llvm.mlir.global private constant @_debug_msg_keep("message") {addr_space = 1 : i32}
    // CHECK-LABEL: @adapt_gpu_kernel_test
    // CHECK-SAME: hivm_regbaseintrins.target = #hivm_regbaseintrins.target<"dav-c310">
    // CHECK: %[[BLOCKIDX:.*]] = hivm.hir.get_block_idx -> i64
    // CHECK-NEXT: %[[DIMX:.*]] = llvm.zext %[[ARG2:.*]] : i32 to i64
    // CHECK-NEXT: %[[DIMY:.*]] = llvm.zext %[[ARG3:.*]] : i32 to i64
    // CHECK-NEXT: %[[DIMZ:.*]] = llvm.zext %[[ARG4:.*]] : i32 to i64
    // CHECK-NEXT: %[[IDX:.*]] = llvm.urem %[[BLOCKIDX]], %[[DIMX]]
    // CHECK-NEXT: %[[TMP1:.*]] = llvm.udiv %[[BLOCKIDX]], %[[DIMX]]
    // CHECK-NEXT: %[[IDY:.*]] = llvm.urem %[[TMP1]], %[[DIMY]]
    // CHECK-NEXT: %[[IDZ:.*]] = llvm.udiv %[[TMP1]], %[[DIMY]]
    // CHECK: launch_func @adapt_gpu_kernel_test_vf_simt
    // CHECK-SAME: %[[DIMX]]
    // CHECK-SAME: %[[DIMY]]
    // CHECK-SAME: %[[DIMZ]]
    // CHECK-SAME: %[[IDX]]
    // CHECK-SAME: %[[IDY]]
    // CHECK-SAME: %[[IDZ]]

    // ---

    // CHECK-LABEL: llvm.func @adapt_gpu_kernel_test_vf_simt
    // CHECK-SAME: %arg0
    // CHECK-SAME: %arg1
    // CHECK-SAME: %arg2
    // CHECK-SAME: %arg3
    // CHECK-SAME: %arg4
    // CHECK-SAME: %arg5
    llvm.func @adapt_gpu_kernel_test(%arg0: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg1: !llvm.ptr<1> {tt.divisibility = 16 : i32}, %arg2: i32 {gpu.block = #gpu.block<x>, tt.divisibility = 1 : i32}, %arg3: i32 {gpu.block = #gpu.block<y>, tt.divisibility = 1 : i32}, %arg4: i32 {gpu.block = #gpu.block<z>, tt.divisibility = 1 : i32}, %arg5: !llvm.ptr<1>, %arg6: !llvm.ptr<1>) attributes {noinline = false, nvvm.kernel = 1 : ui1, nvvm.reqntid = array<i32: 64>} {
        // CHECK: %arg3
        %1 = ascend_dpx.block_idx_x
        // CHECK: %arg4
        %2 = ascend_dpx.block_idx_y
        // CHECK: %arg5
        %3 = ascend_dpx.block_idx_z
        // CHECK: %arg0
        %4 = ascend_dpx.grid_dim_x
        // CHECK: %arg1
        %5 = ascend_dpx.grid_dim_y
        // CHECK: %arg2
        %6 = ascend_dpx.grid_dim_z
        %7 = llvm.mlir.addressof @global_smem : !llvm.ptr<3>
        // CHECK: llvm.mlir.addressof @_debug_prefix_keep : !llvm.ptr<1>
        %debug_prefix = llvm.mlir.addressof @_debug_prefix_keep : !llvm.ptr<1>
        // CHECK: llvm.mlir.addressof @_debug_msg_keep : !llvm.ptr<1>
        %debug_msg = llvm.mlir.addressof @_debug_msg_keep : !llvm.ptr<1>
        ascend_dpx.store %7, %4 : !llvm.ptr<3>, i32
        llvm.return
    }
}
