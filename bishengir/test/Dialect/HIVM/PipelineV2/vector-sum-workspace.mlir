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

// RUN: bishengir-opt %s -hivm-insert-load-store-for-mix-cv | FileCheck %s --check-prefix=MIX
// RUN: bishengir-opt %s -hivm-insert-load-store-for-mix-cv -normalize-workspace-store -outline-cv-scopes \
// RUN:   -merge-cv-scopes -intra-stage-scheduling -pipeline-staging="max-pipeline-multibuffer=3" \
// RUN:   -wrap-cv-preload-scopes | FileCheck %s --check-prefix=STAGED

// InsertLoadStoreForMixCV stores the original one-element tensor and
// introduces a second extract for the CUBE user.
// MIX-LABEL: func.func @vector_sum_to_cube
// MIX: %[[SUM:.*]] = hivm.hir.vreduce <sum>
// MIX: %[[WS:.*]] = memref_ext.alloc_workspace() : memref<1xf32>
// MIX: %[[VIEW:.*]] = bufferization.to_tensor %[[WS]] restrict writable
// MIX: %[[STORED:.*]] = hivm.hir.store ins(%[[SUM]] : tensor<1xf32>) outs(%[[VIEW]] : tensor<1xf32>)
// MIX: tensor.extract %[[STORED]][

// After normalization and staging the store targets the hoisted workspace.
// The MMAD K operand comes from the workspace extract.
// STAGED-LABEL: func.func @vector_sum_to_cube
// STAGED: %[[WS:.*]] = memref_ext.alloc_workspace() : memref<1xf32>
// STAGED: %[[SUM:.*]] = hivm.hir.vreduce <sum>
// STAGED: hivm.hir.store ins(%[[SUM]] : tensor<1xf32>) outs(%[[WS]] : memref<1xf32>)
// STAGED: hivm.loop_core_type = #hivm.tcore_type<VECTOR>
// STAGED: %[[VIEW:.*]] = bufferization.to_tensor %[[WS]] restrict writable
// STAGED: %[[E:.*]] = tensor.extract %[[VIEW]][
// STAGED: %[[KI:.*]] = arith.fptosi %[[E]] : f32 to i32
// STAGED: %[[K:.*]] = arith.index_cast %[[KI]] : i32 to index
// STAGED: hivm.hir.mmadL1 ins({{.*}}, %[[K]] :
// STAGED: hivm.loop_core_type = #hivm.tcore_type<CUBE>

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @vector_sum_to_cube(%n: index, %a: tensor<16x16xf16>, %b: tensor<16x16xf16>,
      %src: tensor<16xf32>, %dst: memref<16x16xf32>)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    scf.for %i = %c0 to %n step %c1 {
      %empty = tensor.empty() : tensor<1xf32>
      %sum = hivm.hir.vreduce <sum> ins(%src : tensor<16xf32>) outs(%empty : tensor<1xf32>) reduce_dims = [0] -> tensor<1xf32>
      %v = tensor.extract %sum[%c0] : tensor<1xf32>
      %ki = arith.fptosi %v : f32 to i32
      %k = arith.index_cast %ki : i32 to index
      %e = tensor.empty() : tensor<16x16xf32>
      %dot = hivm.hir.mmadL1 ins(%a, %b, %true, %c16, %c16, %k : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%e : tensor<16x16xf32>) -> tensor<16x16xf32>
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%dot : tensor<16x16xf32>) outs(%dst : memref<16x16xf32>)
    }
    return
  }
}
