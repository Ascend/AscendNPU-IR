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

// RUN: bishengir-compile %s --target=Ascend950PR_9579 --use-pipeline-version=1 \
// RUN:   --only-run-hivm-pipeline --mlir-disable-threading \
// RUN:   --mlir-print-ir-after=hivm-clone-tensor-empty -o %t 2>&1 | FileCheck %s

func.func private @fill(%dst: tensor<16xf32>) -> tensor<16xf32>
    attributes {hivm.vector_function, no_inline} {
  %zero = arith.constant 0.0 : f32
  %result = hivm.hir.vbrc ins(%zero : f32) outs(%dst : tensor<16xf32>) -> tensor<16xf32>
  return %result : tensor<16xf32>
}

// V1 clones the destination at the VF call. Only the static size is available
// there because the original mark uses %extent defined after the call.
// CHECK-LABEL: func.func @late_mark(
// CHECK: %[[ORIG:.*]] = tensor.empty()
// CHECK: %[[CLONE:.*]] = tensor.empty()
// CHECK: annotation.mark %[[CLONE]] {buffer_size_in_byte = 64 : i64} : tensor<16xf32>
// CHECK: call @fill(%[[CLONE]])
// CHECK: %[[EXTENT:.*]] = arith.addi
// CHECK: annotation.mark %[[ORIG]] {buffer_size_in_byte = 64 : i64} keys = ["test.dynamic"] values = [%[[EXTENT]] : index]
func.func @late_mark(%n: index) -> tensor<16xf32> {
  %init = tensor.empty() : tensor<16xf32>
  %result = func.call @fill(%init) {hivm.vector_function, no_inline}
      : (tensor<16xf32>) -> tensor<16xf32>
  %extent = arith.addi %n, %n : index
  annotation.mark %init {buffer_size_in_byte = 64 : i64} keys = ["test.dynamic"] values = [%extent : index] : tensor<16xf32>
  return %result : tensor<16xf32>
}
