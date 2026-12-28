// REQUIRES: hivmc, enable_triton_ir_compiless
// RUN: split-file %s %t.src
// RUN: bishengir-compile %t.src/gm.mlir --target=Ascend950PR_9579 --enable-triton-kernel-compile=true --enable-tla-mode --num-warps=4 --threads-per-warp=32 --save-temps=%t -o %t/kernel.o
// RUN: FileCheck %s --input-file=%t/module.hivm.opt.mlir --implicit-check-not=memref.alloc --implicit-check-not=unrealized_conversion_cast --implicit-check-not=tt.load --implicit-check-not=tt.store
// RUN: FileCheck %s --check-prefix=LLVM --input-file=%t/kernel.ll
// RUN: bishengir-compile %t.src/gm.mlir --target=Ascend950PR_9579 --enable-triton-kernel-compile=true --enable-tla-mode --num-warps=8 --threads-per-warp=32 --save-temps=%t.w8 -o %t.w8/kernel.o
// RUN: FileCheck %s --check-prefix=W8 --input-file=%t.w8/module.hivm.opt.mlir
// RUN: bishengir-compile %t.src/tile-superblock.mlir --target=Ascend950PR_9579 --enable-triton-kernel-compile=true --enable-tla-mode --num-warps=8 --save-temps=%t.sb -o %t.sb/kernel.o
// RUN: FileCheck %s --check-prefix=SB --input-file=%t.sb/module.hivm.opt.mlir --implicit-check-not=gpu.subgroup_id --implicit-check-not=hivm_regbaseintrins.intrins.sync_threads

// A tensor constant outside the scope is cloned into the VF. Only GM memrefs
// cross the scope boundary; no shared placeholder is appended to the call.
// CHECK: func.func private @gm_add_one_scope_0(
// CHECK-SAME: memref<?xf32, #hivm.address_space<gm>> {hivm.memory_effect = #hivm.memory_effect<read>
// CHECK-SAME: memref<?xf32, #hivm.address_space<gm>> {hivm.memory_effect = #hivm.memory_effect<write>
// CHECK-SAME: i32, i32, i32)
// CHECK: func.func @gm_add_one(
// CHECK-SAME: func_dyn_memref_args = dense<[true, true, true, true, false, false, false]> : vector<7xi1>
// CHECK: call @gm_add_one_scope_0({{.*}}) : (memref<?xf32, #hivm.address_space<gm>>, memref<?xf32, #hivm.address_space<gm>>, i32, i32, i32) -> ()
// CHECK: hacc.simt_module
// CHECK-SAME: ttg.shared = 0 : i32
// CHECK: llvm.func @gm_add_one_scope_0(
// CHECK: hivm_regbaseintrins.intrins.launch_func @gm_add_one_scope_0_vf_simt
// CHECK: llvm.func @gm_add_one_scope_0_vf_simt(
// CHECK-SAME: hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<128>
// W8: hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_entry<256>
// LLVM-LABEL: define dso_local void @gm_add_one(
// LLVM: call simt_entry void @gm_add_one_scope_0_vf_simt(ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(6) null)
// LLVM-LABEL: define internal simt_entry void @gm_add_one_scope_0_vf_simt(
// LLVM: load <1 x float>
// LLVM: fadd float {{.*}}, 1.000000e+00
// LLVM: store <1 x i32>

//--- gm.mlir
module attributes {hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @gm_add_one(
      %sync: memref<?xi8>, %workspace: memref<?xi8>,
      %input: memref<?xf32>, %output: memref<?xf32>,
      %gx: i32, %gy: i32, %gz: i32, %px: i32, %py: i32, %pz: i32)
      attributes {
        SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64,
        global_kernel = "local",
        hivm.func_core_type = #hivm.func_core_type<AIV>,
        hivm.vf_mode = #hivm.vf_mode<MIX>,
        mix_mode = "aiv", parallel_mode = "simd"
      } {
    %one = arith.constant dense<1.0> : tensor<128xf32>
    scope.scope : () -> () {
      scope.scope : () -> () {
        %ip = builtin.unrealized_conversion_cast %input : memref<?xf32> to !tt.ptr<f32>
        %op = builtin.unrealized_conversion_cast %output : memref<?xf32> to !tt.ptr<f32>
        %offsets = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
        %ips = tt.splat %ip : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
        %iptrs = tt.addptr %ips, %offsets : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
        %value = tt.load %iptrs : tensor<128x!tt.ptr<f32>>
        %result = arith.addf %value, %one : tensor<128xf32>
        %ops = tt.splat %op : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
        %optrs = tt.addptr %ops, %offsets : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
        tt.store %optrs, %result : tensor<128x!tt.ptr<f32>>
        scope.return
      } {
        hivm.func_core_type = #hivm.func_core_type<AIV>,
        hivm.vf_mode = #hivm.vf_mode<SIMT>, no_inline, outline
      }
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
    return
  }
}

// A 16-element Tile has redundant writers within its single warp. Assign
// each of the four tasks its own output range.
// SB: hacc.simt_module
// SB-SAME: "ttg.num-warps" = 1 : i32
// SB-SAME: ttg.shared = 0 : i32
// SB-SAME: "ttg.super-block-factor" = 4 : ui32
// SB-LABEL: llvm.func @grouped_tile_scope_0(
// SB: %[[BLOCK:.*]] = llvm.mlir.constant(128 : i64)
// SB: launch_func @grouped_tile_scope_0_vf_simt threads in (%[[BLOCK]],
// SB-LABEL: llvm.func @grouped_tile_scope_0_vf_simt(
// SB: %[[TASK_MASK:.*]] = llvm.mlir.constant(3 : i32)
// SB: %[[RAW:.*]] = hivm_regbaseintrins.thread_id_x
// SB: %[[WARP:.*]] = llvm.udiv %[[RAW]],
// SB: llvm.udiv %[[WARP]],
// SB: llvm.and %[[WARP]], %[[TASK_MASK]]
// SB: llvm.icmp "eq"
// SB: llvm.store

//--- tile-superblock.mlir
module attributes {hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @grouped_tile(
      %sync: memref<?xi8>, %workspace: memref<?xi8>, %out: memref<?xi32>,
      %gx: i32, %gy: i32, %gz: i32, %px: i32, %py: i32, %pz: i32)
      attributes {
        SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64,
        global_kernel = "local",
        hivm.func_core_type = #hivm.func_core_type<AIV>,
        hivm.vf_mode = #hivm.vf_mode<MIX>,
        mix_mode = "aiv", parallel_mode = "simd"
      } {
    scope.scope : () -> () {
      %ptr = builtin.unrealized_conversion_cast %out : memref<?xi32> to !tt.ptr<i32>
      %raw_warp = gpu.subgroup_id : index
      %warp = arith.index_cast %raw_warp : index to i32
      %mask = arith.constant 3 : i32
      %size = arith.constant 16 : i32
      %task = arith.andi %warp, %mask : i32
      %base = arith.muli %task, %size : i32
      %range = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
      %bases = tt.splat %base : i32 -> tensor<16xi32>
      %offsets = arith.addi %range, %bases : tensor<16xi32>
      %ptrs = tt.splat %ptr : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
      %dest = tt.addptr %ptrs, %offsets : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
      tt.store %dest, %range : tensor<16x!tt.ptr<i32>>
      scope.return
    } {
      hivm.func_core_type = #hivm.func_core_type<AIV>,
      hivm.vf_mode = #hivm.vf_mode<SIMT>, no_inline, outline,
      "num-warps" = 1 : i32, "super-block-factor" = 4 : i32
    }
    return
  }
}
