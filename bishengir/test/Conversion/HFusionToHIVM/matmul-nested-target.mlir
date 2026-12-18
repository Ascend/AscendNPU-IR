//===- matmul-nested-target.mlir    ---------------------------------------===//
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

// RUN: bishengir-opt -convert-hfusion-to-hivm="mm-map-mode=macro_instr" -canonicalize-ext %s | FileCheck %s

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  // C220 folds the transpose into MMAD during conversion.
  // CHECK-LABEL: func.func @outer_c220(
  // CHECK-NOT: hivm.hir.vtranspose
  // CHECK: hivm.hir.mmadL1 {a_transpose} ins(
  // CHECK-SAME: tensor<32x16xf16>, tensor<32x16xf16>
  func.func @outer_c220(%a: tensor<32x16xf16>, %b: tensor<32x16xf16>,
                        %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %tmp = tensor.empty() : tensor<16x32xf16>
    %at = linalg.transpose ins(%a : tensor<32x16xf16>)
        outs(%tmp : tensor<16x32xf16>) permutation = [1, 0]
    %r = linalg.matmul ins(%at, %b : tensor<16x32xf16>, tensor<32x16xf16>)
        outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %r : tensor<16x16xf32>
  }

  // The unannotated module inherits C310 from its nearest targeted parent.
  // C310 leaves the transpose for NormalizeMatmul.
  module attributes {hacc.target = #hacc.target<"Ascend950">} {
    module {
      // CHECK-LABEL: func.func @inherited_c310(
      // CHECK: %[[AT:.*]] = hivm.hir.vtranspose
      // CHECK: hivm.hir.mmadL1 ins(%[[AT]],
      // CHECK-SAME: tensor<16x32xf16>, tensor<32x16xf16>
      func.func @inherited_c310(%a: tensor<32x16xf16>, %b: tensor<32x16xf16>,
                                %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
        %tmp = tensor.empty() : tensor<16x32xf16>
        %at = linalg.transpose ins(%a : tensor<32x16xf16>)
            outs(%tmp : tensor<16x32xf16>) permutation = [1, 0]
        %r = linalg.matmul ins(%at, %b : tensor<16x32xf16>, tensor<32x16xf16>)
            outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
        return %r : tensor<16x16xf32>
      }
    }
  }
}
