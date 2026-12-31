//===- v2.mlir ------------------------------------------------------------===//
//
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

// RUN: bishengir-opt %s --pass-pipeline='builtin.module(convert-to-hivm-pipeline{enable-triton-kernel-compile=true enable-regbase-hivmpipe=true},builtin.module(hivm-v2-pre-vectorize-pipeline{target=Ascend960 set-target-spec=false}))' | FileCheck %s

// The inner module inherits its target for both matmul and scale loads.
// Keep real_k in A storage bytes through the V2 pre-vectorization pipeline.
// CHECK-LABEL: func.func @packed_fp4_logical_k64(
// CHECK-DAG: %[[M:.*]] = arith.constant 16 : index
// CHECK-DAG: %[[K:.*]] = arith.constant 32 : index
// CHECK-DAG: %[[N:.*]] = arith.constant 64 : index
// CHECK: hivm.hir.mmadmxL1
// CHECK-SAME: lhsFormat = 3 : i32
// CHECK-SAME: rhsFormat = 3 : i32
// CHECK-SAME: %[[M]], %[[K]], %[[N]] : tensor<1x1x16x32xi8>, tensor<2x1x32x32xi8>,
// CHECK-SAME: tensor<1x1x16x2xi8>, tensor<4x1x16x2xi8>
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  module {
    func.func @packed_fp4_logical_k64(
        %a: tensor<16x32xi8>, %b: tensor<32x64xi8>,
        %sa: tensor<16x2xi8>, %sb: tensor<64x2xi8>,
        %acc: tensor<16x64xf32>) -> tensor<16x64xf32> {
      %r = hfusion.matmul_mx {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
          ins(%a, %b, %sa, %sb : tensor<16x32xi8>, tensor<32x64xi8>,
              tensor<16x2xi8>, tensor<64x2xi8>)
          outs(%acc : tensor<16x64xf32>) -> tensor<16x64xf32>
      return %r : tensor<16x64xf32>
    }
  }
}
