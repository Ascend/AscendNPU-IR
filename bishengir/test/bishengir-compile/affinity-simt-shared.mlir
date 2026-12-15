// REQUIRES: enable_triton_ir_compiless
// RUN: not bishengir-compile %s --target=Ascend950PR_9579 --enable-triton-kernel-compile=true --enable-tla-mode --num-warps=4 --threads-per-warp=32 -o %t.o 2>&1 | FileCheck %s

// A cross-warp reduction needs compiler-generated shared storage. Affinity
// compilation must reject it instead of silently allocating a UB placeholder.
// CHECK: affinity SIMT VF does not support implicit shared memory: ttg.shared = {{[1-9][0-9]*}} bytes

module attributes {hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @reduce(
      %sync: memref<?xi8>, %workspace: memref<?xi8>,
      %input: memref<?xf32>, %output: memref<?xf32>,
      %gx: i32, %gy: i32, %gz: i32, %px: i32, %py: i32, %pz: i32)
      attributes {
        SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64,
        global_kernel = "local",
        hivm.func_core_type = #hivm.func_core_type<AIV>,
        hivm.vf_mode = #hivm.vf_mode<MIX>, mix_mode = "aiv"
      } {
    scope.scope : () -> () {
      scope.scope : () -> () {
        %ip = builtin.unrealized_conversion_cast %input : memref<?xf32> to !tt.ptr<f32>
        %op = builtin.unrealized_conversion_cast %output : memref<?xf32> to !tt.ptr<f32>
        %offsets = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
        %ips = tt.splat %ip : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
        %iptrs = tt.addptr %ips, %offsets : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
        %values = tt.load %iptrs : tensor<128x!tt.ptr<f32>>
        %sum = "tt.reduce"(%values) <{axis = 0 : i32}> ({
        ^bb0(%lhs: f32, %rhs: f32):
          %value = arith.addf %lhs, %rhs : f32
          tt.reduce.return %value : f32
        }) : (tensor<128xf32>) -> f32
        tt.store %op, %sum : !tt.ptr<f32>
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
