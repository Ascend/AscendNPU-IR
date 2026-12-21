// Copyright 2025 Huawei Technologies Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

// REQUIRES: hivmc, shmem
// RUN: rm -rf %t.dir %t.v2
// RUN: bishengir-compile %s --target=Ascend950 --custom-aic-number=28 --custom-aiv-number=56 \
// RUN:   --enable-auto-blockify-loop --enable-auto-bind-sub-block --enable-preload \
// RUN:   --enable-triton-kernel-compile --enable-hfusion-compile --save-temps=%t.dir -o %t.o
// RUN: cat %t.dir/*_mix_aiv.ll | FileCheck %s --check-prefix=AIV
// RUN: cat %t.dir/*_mix_aic.ll | FileCheck %s --check-prefix=AIC
// RUN: bishengir-compile %s --target=Ascend950 --custom-aic-number=28 --custom-aiv-number=56 \
// RUN:   --enable-auto-blockify-loop --enable-auto-bind-sub-block --enable-preload --use-pipelinev2 \
// RUN:   --enable-triton-kernel-compile --enable-hfusion-compile --save-temps=%t.v2 -o %t.v2.o
// RUN: cat %t.v2/*_mix_aiv.ll | FileCheck %s --check-prefix=AIV
// RUN: cat %t.v2/*_mix_aic.ll | FileCheck %s --check-prefix=AIC

// The two peer pointers may alias. The load must stay after the barrier
// even when the program ID loop would otherwise be eligible for preload.
// AIV-NOT: call void @load_gm_to_ubuf
// AIV: call void @store_ubuf_to_gm
// AIV: call void @_mlir_ciface_aclshmem_barrier_all{{(_mix_1_2)?}}.vector()
// AIV: call void @load_gm_to_ubuf
// AIC: call void @_mlir_ciface_aclshmem_barrier_all{{(_mix_1_2)?}}.cube()

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @barrier_order(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi64> {tt.tensor_kind = 2 : i32}, %arg3: memref<?xi64> {tt.tensor_kind = 1 : i32}, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %c10 = arith.constant 10 : index
    %c0_i32 = arith.constant 0 : i32
    %c200_i64 = arith.constant 200 : i64
    %0 = tensor.empty() : tensor<10xi64>
    %1 = linalg.fill ins(%c200_i64 : i64) outs(%0 : tensor<10xi64>) -> tensor<10xi64>
    %2 = arith.index_cast %arg7 : i32 to index
    %3 = arith.addi %2, %c10 : index
    %4 = hivm.hir.custom {gm_addr_args_indices = array<i32: 0>, hivm.is_distributed, hivm.pipe = #hivm.pipe<PIPE_S>, hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "aclshmem_ptr_int64"} "dist.aclshmem_ptr_int64" ins(%arg2, %c0_i32 : memref<?xi64>, i32) -> memref<?xi64>
    %reinterpret_cast = memref.reinterpret_cast %4 to offset: [%3], sizes: [10], strides: [1] : memref<?xi64> to memref<10xi64, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %1 in writable %reinterpret_cast : (tensor<10xi64>, memref<10xi64, strided<[1], offset: ?>>) -> ()
    hivm.hir.custom {already_sub_block_bound, gm_addr_args_indices = array<i32>, hivm.is_distributed, hivm.pipe = #hivm.pipe<PIPE_S>, hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, libname = "libshmem_device", libpath = "", pure = false, symbol = "aclshmem_barrier_all"} "dist.aclshmem_barrier_all"
    %5 = hivm.hir.custom {gm_addr_args_indices = array<i32: 0>, hivm.is_distributed, hivm.pipe = #hivm.pipe<PIPE_S>, hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "aclshmem_ptr_int64"} "dist.aclshmem_ptr_int64" ins(%arg2, %c0_i32 : memref<?xi64>, i32) -> memref<?xi64>
    %reinterpret_cast_0 = memref.reinterpret_cast %5 to offset: [%2], sizes: [20], strides: [1] : memref<?xi64> to memref<20xi64, strided<[1], offset: ?>>
    %alloc = memref.alloc() : memref<20xi64>
    memref.copy %reinterpret_cast_0, %alloc : memref<20xi64, strided<[1], offset: ?>> to memref<20xi64>
    %6 = bufferization.to_tensor %alloc restrict writable : memref<20xi64>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg3 to offset: [%2], sizes: [20], strides: [1] : memref<?xi64> to memref<20xi64, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %6 in writable %reinterpret_cast_1 : (tensor<20xi64>, memref<20xi64, strided<[1], offset: ?>>) -> ()
    return
  }
}
