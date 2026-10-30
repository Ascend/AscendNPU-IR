// REQUIRES: hivmc, enable_triton_ir_compiless
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-triton-kernel-compile=true --enable-tla-mode --num-warps=4 --threads-per-warp=32 --save-temps=%t -o %t/kernel.o
// RUN: FileCheck %s --input-file=%t/module.hivm.opt.mlir --implicit-check-not=memref.alloc --implicit-check-not=unrealized_conversion_cast --implicit-check-not=tt.load --implicit-check-not=tt.store
// RUN: FileCheck %s --check-prefix=LLVM --input-file=%t/kernel.ll
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-triton-kernel-compile=true --enable-tla-mode --num-warps=8 --threads-per-warp=32 --save-temps=%t.w8 -o %t.w8/kernel.o
// RUN: FileCheck %s --check-prefix=W8 --input-file=%t.w8/module.hivm.opt.mlir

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
