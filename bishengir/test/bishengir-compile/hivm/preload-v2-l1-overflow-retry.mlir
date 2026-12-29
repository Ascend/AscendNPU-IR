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

// The two double-buffered f16 inputs of the first matmul fill 512 KiB of
// L1 at K=2048. The V2 schedule needs additional L1 space for the second
// matmul. The legacy schedule fits without changing the tile or VF fusion.
// DEFINE: %{compile} = bishengir-compile --target=Ascend950 --enable-hfusion-compile --enable-triton-kernel-compile --enable-auto-multi-buffer --enable-auto-bind-sub-block --custom-aic-number=28 --custom-aiv-number=56 --disable-ffts --enable-auto-blockify-loop --enable-preload --use-pipelinev2=true --only-run-hivm-pipeline -o %t.out

// L1 (cbuf) overflow goes straight to legacy CV on the first failure.
// RUN: %{compile} %s 2> %t.log
// RUN: FileCheck %s --check-prefix=RETRY < %t.log
// RETRY: [NOTE] l1_overflow_mix_aic: cbuf overflow with Preload V2 at attempt 1, retrying with legacy CV pipeline.
// RETRY-NOT: retrying with legacy CV pipeline
// RETRY-NOT: error:

// Tuning exposes the original L1 failure without retrying.
// RUN: not %{compile} %s --enable-tuning-mode 2> %t.log
// RUN: FileCheck %s --check-prefix=TUNING --implicit-check-not="retrying with legacy" < %t.log
// TUNING: error: cbuf overflow, requires

// At K=2560 even the first matmul exceeds L1 capacity. Retry only once
// and report the final legacy allocation (640 KiB).
// RUN: sed -e 's/2048/2560/g' -e 's/65536/81920/g' %s > %t.large.mlir
// RUN: not %{compile} %t.large.mlir 2> %t.log
// RUN: FileCheck %s --check-prefix=LARGE < %t.log
// LARGE: [NOTE] l1_overflow_mix_aic: cbuf overflow with Preload V2 at attempt 1, retrying with legacy CV pipeline.
// LARGE-NOT: retrying with legacy CV pipeline
// LARGE: error: cbuf overflow, requires 5242880 bits while 4194304 bits available

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @l1_overflow(%lock: memref<?xi8>, %workspace: memref<?xi8>,
      %lhs: memref<?xf16>, %rhs: memref<?xf16>, %output: memref<?xf32>, %n: i32,
      %pid0: i32, %pid1: i32, %pid2: i32, %num0: i32, %num1: i32, %num2: i32)
      attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64,
                  global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %tileSize = arith.constant 65536 : index
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<32x32xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<32x32xf32>) -> tensor<32x32xf32>
    %result = scf.for %i = %c0 to %n step %c1 iter_args(%state = %init) -> tensor<32x32xf32> : i32 {
      %idx = arith.index_cast %i : i32 to index
      %offset = arith.muli %idx, %tileSize : index
      %lhs_view = memref.reinterpret_cast %lhs to offset: [%offset], sizes: [32, 2048], strides: [2048, 1]
          : memref<?xf16> to memref<32x2048xf16, strided<[2048, 1], offset: ?>>
      %rhs_view = memref.reinterpret_cast %rhs to offset: [%offset], sizes: [2048, 32], strides: [32, 1]
          : memref<?xf16> to memref<2048x32xf16, strided<[32, 1], offset: ?>>
      %a = memref.alloc() : memref<32x2048xf16>
      %b = memref.alloc() : memref<2048x32xf16>
      memref.copy %lhs_view, %a : memref<32x2048xf16, strided<[2048, 1], offset: ?>> to memref<32x2048xf16>
      memref.copy %rhs_view, %b : memref<2048x32xf16, strided<[32, 1], offset: ?>> to memref<2048x32xf16>
      %a_tensor = bufferization.to_tensor %a restrict writable : memref<32x2048xf16>
      %b_tensor = bufferization.to_tensor %b restrict writable : memref<2048x32xf16>
      %dot = linalg.matmul {indexing_maps = [#map, #map1, #map2], input_precision = "ieee"}
          ins(%a_tensor, %b_tensor : tensor<32x2048xf16>, tensor<2048x32xf16>)
          outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
      %product = arith.mulf %dot, %state : tensor<32x32xf32>
      %tile = arith.truncf %product : tensor<32x32xf32> to tensor<32x32xf16>
      %tile2 = arith.truncf %dot : tensor<32x32xf32> to tensor<32x32xf16>
      %dot2 = linalg.matmul {indexing_maps = [#map, #map1, #map2], input_precision = "ieee"}
          ins(%tile, %tile2 : tensor<32x32xf16>, tensor<32x32xf16>)
          outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
      %next = arith.addf %state, %dot2 : tensor<32x32xf32>
      %output_view = memref.reinterpret_cast %output to offset: [%offset], sizes: [32, 32], strides: [32, 1]
          : memref<?xf32> to memref<32x32xf32, strided<[32, 1], offset: ?>>
      bufferization.materialize_in_destination %next in writable %output_view
          : (tensor<32x32xf32>, memref<32x32xf32, strided<[32, 1], offset: ?>>) -> ()
      scf.yield %next : tensor<32x32xf32>
    }
    return
  }
}
