//===- batch.mlir ---------------------------------------------------------===//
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

// RUN: bishengir-opt %s --convert-hfusion-to-hivm=mm-map-mode=macro_instr \
// RUN:   --hivm-normalize-matmul --hivm-cache-module-target --hivm-insert-fixpipe \
// RUN:   --hivm-inline-fixpipe --hivm-tile-batchmm-into-loop | FileCheck %s

// C220 implements batch matmul with a loop of regular MMADs.
// CHECK-LABEL: func.func @legacy_batch
// CHECK: scf.for
// CHECK: hivm.hir.mmadL1 {batch_matmul, enable_I4
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @legacy_batch(%a: tensor<2x16x32xi8>, %b: tensor<2x32x16xi8>, %c: tensor<2x16x16xi32>) -> tensor<2x16x16xi32> {
    %r = linalg.batch_matmul ins(%a, %b : tensor<2x16x32xi8>, tensor<2x32x16xi8>)
                       outs(%c : tensor<2x16x16xi32>) -> tensor<2x16x16xi32>
    annotation.mark %r {enable_i4} : tensor<2x16x16xi32>
    return %r : tensor<2x16x16xi32>
  }
}
