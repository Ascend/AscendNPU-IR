// REQUIRES: hivmc, enable_triton_ir_compiless
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-triton-kernel-compile=true --enable-tla-mode --save-temps=%t -o %t/kernel.o
// RUN: FileCheck %s --input-file=%t/kernel.ll
// RUN: FileCheck %s --check-prefix=SHARED --input-file=%t/module.hivm.opt.mlir

// UB and GM accesses must both use 1 + 2*i. Replacing the UB pointer with a
// whole-buffer memdesc silently drops this user-defined addressing.
// CHECK-LABEL: define internal simt_entry void @root_pointer_load_store_scope_0_vf_simt(
// CHECK: %[[SCALED:.*]] = mul i32 %{{.*}}, 2
// CHECK: %[[OFFSET:.*]] = add i32 %[[SCALED]], 1
// CHECK: %[[UB:.*]] = getelementptr float, ptr addrspace(6) %{{.*}}, i32 %[[OFFSET]]
// CHECK: load <1 x float>, ptr addrspace(6) %[[UB]]
// CHECK: getelementptr float, ptr addrspace(1) %{{.*}}, i32 %[[OFFSET]]
// CHECK: store <1 x i32> %{{.*}}, ptr addrspace(6) %[[UB]]
// SHARED: hacc.simt_module
// SHARED-SAME: ttg.shared = 0 : i32

module attributes {hacc.mode = "tla", hacc.target = #hacc.target<"Ascend950PR_9579">, hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @root_pointer_load_store(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vf_mode = #hivm.vf_mode<MIX>, mix_mode = "aiv", parallel_mode = "simd"} {
    %c0 = arith.constant 0 : index
    %cst = arith.constant dense<1.000000e+00> : tensor<128xf32>
    %cst_0 = arith.constant dense<1> : tensor<128xi32>
    %cst_1 = arith.constant dense<2> : tensor<128xi32>
    %alloc = memref.alloc() : memref<256xf32, #hivm.address_space<ub>>
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%c0], sizes: [256], strides: [1] : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg3 to offset: [%c0], sizes: [256], strides: [1] : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    scope.scope : () -> () {
      hivm.hir.load ins(%reinterpret_cast : memref<256xf32, strided<[1], offset: ?>>) outs(%alloc : memref<256xf32, #hivm.address_space<ub>>)
      scope.scope : () -> () {
        %0 = builtin.unrealized_conversion_cast %arg2 : memref<?xf32> to !tt.ptr<f32>
        %1 = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32>
        %2 = arith.muli %1, %cst_1 : tensor<128xi32>
        %3 = arith.addi %2, %cst_0 : tensor<128xi32>
        %4 = builtin.unrealized_conversion_cast %alloc : memref<256xf32, #hivm.address_space<ub>> to !tt.ptr<f32, 6>
        %5 = tt.splat %4 : !tt.ptr<f32, 6> -> tensor<128x!tt.ptr<f32, 6>>
        %6 = tt.addptr %5, %3 : tensor<128x!tt.ptr<f32, 6>>, tensor<128xi32>
        %7 = tt.load %6 : tensor<128x!tt.ptr<f32, 6>>
        %8 = tt.splat %0 : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
        %9 = tt.addptr %8, %3 : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
        %10 = tt.load %9 : tensor<128x!tt.ptr<f32>>
        %11 = tt.splat %4 : !tt.ptr<f32, 6> -> tensor<128x!tt.ptr<f32, 6>>
        %12 = tt.addptr %11, %3 : tensor<128x!tt.ptr<f32, 6>>, tensor<128xi32>
        %13 = arith.addf %7, %10 : tensor<128xf32>
        %14 = arith.addf %13, %cst : tensor<128xf32>
        tt.store %12, %14 : tensor<128x!tt.ptr<f32, 6>>
        scope.return
      } {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMT>, no_inline, outline, vector_mode = "simt"}
      hivm.hir.store ins(%alloc : memref<256xf32, #hivm.address_space<ub>>) outs(%reinterpret_cast_2 : memref<256xf32, strided<[1], offset: ?>>)
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
    return
  }
}
