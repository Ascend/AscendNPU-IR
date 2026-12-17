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
// RUN: cat %t.dir/*_mix_aic.ll | FileCheck %s --check-prefix=AIC
// RUN: bishengir-compile %s --target=Ascend950 --custom-aic-number=28 --custom-aiv-number=56 \
// RUN:   --enable-auto-blockify-loop --enable-auto-bind-sub-block --enable-preload --use-pipelinev2 \
// RUN:   --enable-triton-kernel-compile --enable-hfusion-compile --save-temps=%t.v2 -o %t.v2.o
// RUN: cat %t.v2/*_mix_aic.ll | FileCheck %s --check-prefix=AIC

// A peer posts arrival only after seeing the producer's ready signal.
// The pipeline prologue must not start by waiting for that response.
// AIC-NOT: call i32 @aclshmem_wait_int32.cube
// AIC: call void @aclshmemx_signal_op.cube
// AIC: call i32 @aclshmem_wait_int32.cube

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @cv_wait_order(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %a: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %work: memref<?xbf16> {tt.tensor_kind = 2 : i32}, %signals: memref<?xi32>, %rank: i32, %sources: i32, %batches: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %acc = arith.constant 0 : i32
    %acc_0 = arith.constant 1024 : i32
    %acc_1 = arith.constant 0.000000e+00 : f32
    %acc_2 = arith.constant 1 : i32
    %arrival = arith.constant 16 : i32
    %0 = tensor.empty() : tensor<32x32xf32>
    %1 = linalg.fill ins(%acc_1 : f32) outs(%0 : tensor<32x32xf32>) -> tensor<32x32xf32>
    %acc_3 = tensor.empty() : tensor<32xf32>
    %acc_4 = linalg.fill ins(%acc_1 : f32) outs(%acc_3 : tensor<32xf32>) -> tensor<32xf32>
    %ready = arith.muli %arg11, %arrival : i32
    %ready_5 = arith.index_cast %ready : i32 to index
    %arrival_base = arith.muli %batches, %arrival : i32
    %arrival_base_6 = arith.index_cast %arrival_base : i32 to index
    scf.for %batch = %acc to %batches step %acc_2  : i32 {
      %data = memref.reinterpret_cast %a to offset: [0], sizes: [32, 32], strides: [32, 1] : memref<?xbf16> to memref<32x32xbf16, strided<[32, 1]>>
      %data_7 = memref.alloc() : memref<32x32xbf16>
      memref.copy %data, %data_7 : memref<32x32xbf16, strided<[32, 1]>> to memref<32x32xbf16>
      %data_8 = bufferization.to_tensor %data_7 restrict writable : memref<32x32xbf16>
      %2 = linalg.matmul {indexing_maps = [#map, #map1, #map2], input_precision = "ieee"} ins(%data_8, %data_8 : tensor<32x32xbf16>, tensor<32x32xbf16>) outs(%1 : tensor<32x32xf32>) -> tensor<32x32xf32>
      %3 = arith.truncf %2 : tensor<32x32xf32> to tensor<32x32xbf16>
      %reinterpret_cast = memref.reinterpret_cast %work to offset: [0], sizes: [32, 32], strides: [32, 1] : memref<?xbf16> to memref<32x32xbf16, strided<[32, 1]>>
      bufferization.materialize_in_destination %3 in writable %reinterpret_cast : (tensor<32x32xbf16>, memref<32x32xbf16, strided<[32, 1]>>) -> ()
      %4 = arith.muli %batch, %arrival : i32
      %5 = arith.index_cast %4 : i32 to index
      %6 = arith.addi %ready_5, %5 : index
      %reinterpret_cast_9 = memref.reinterpret_cast %signals to offset: [%6], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
      hivm.hir.custom {commScope = 2 : i32, gm_addr_args_indices = array<i32>, hivm.is_distributed, hivm.pipe = #hivm.pipe<PIPE_S>, hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, sigOp = 1 : i32, symbol = "aclshmemx_signal_op"} "dist.aclshmemx_signal_op" ins(%reinterpret_cast_9, %acc_2, %acc, %rank : memref<1xi32, strided<[1], offset: ?>>, i32, i32, i32)
    }
    scf.for %batch = %acc to %batches step %acc_2  : i32 {
      %arrival_7 = arith.muli %batch, %arrival : i32
      %arrival_8 = arith.index_cast %arrival_7 : i32 to index
      %arrival_9 = arith.addi %arrival_base_6, %arrival_8 : index
      %arrival_10 = memref.reinterpret_cast %signals to offset: [%arrival_9], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
      %token = hivm.hir.custom {gm_addr_args_indices = array<i32>, hivm.is_distributed, hivm.pipe = #hivm.pipe<PIPE_S>, hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, scope = 3 : i32, semantic = 2 : i32, symbol = "aclshmem_wait_int32"} "dist.aclshmem_wait_int32" ins(%arrival_10, %sources, %acc_2 : memref<1xi32, strided<[1], offset: ?>>, i32, i32) -> i32
      %dst = hivm.hir.custom {gm_addr_args_indices = array<i32: 0>, hivm.is_distributed, hivm.pipe = #hivm.pipe<PIPE_S>, hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, no_side_effect, symbol = "aclshmem_consume_token_bfloat16_ptr_1d"} "dist.aclshmem_consume_token_bfloat16_ptr_1d" ins(%work, %token : memref<?xbf16>, i32) -> memref<?xbf16>
      %dst_11 = memref.reinterpret_cast %dst to offset: [0], sizes: [32], strides: [1] : memref<?xbf16> to memref<32xbf16, strided<[1]>>
      %acc_12 = scf.for %source = %acc to %sources step %acc_2 iter_args(%acc_13 = %acc_4) -> (tensor<32xf32>)  : i32 {
        %acc_14 = arith.muli %source, %acc_0 : i32
        %acc_15 = arith.index_cast %acc_14 : i32 to index
        %acc_16 = memref.reinterpret_cast %dst to offset: [%acc_15], sizes: [32], strides: [1] : memref<?xbf16> to memref<32xbf16, strided<[1], offset: ?>>
        %acc_17 = memref.alloc() : memref<32xbf16>
        memref.copy %acc_16, %acc_17 : memref<32xbf16, strided<[1], offset: ?>> to memref<32xbf16>
        %acc_18 = bufferization.to_tensor %acc_17 restrict writable : memref<32xbf16>
        %acc_19 = arith.extf %acc_18 : tensor<32xbf16> to tensor<32xf32>
        %acc_20 = arith.addf %acc_13, %acc_19 : tensor<32xf32>
        scf.yield %acc_20 : tensor<32xf32>
      }
      %2 = arith.truncf %acc_12 : tensor<32xf32> to tensor<32xbf16>
      bufferization.materialize_in_destination %2 in writable %dst_11 : (tensor<32xbf16>, memref<32xbf16, strided<[1]>>) -> ()
    }
    return
  }
}
