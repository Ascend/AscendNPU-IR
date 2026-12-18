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

// RUN: bishengir-opt %s -normalize-vector | FileCheck %s

// CHECK-LABEL: func.func @flatten_fma(
// CHECK-SAME: %[[A:[^ :]+]]: vector<8x8xf32>, %[[B:[^ :]+]]: vector<8x8xf32>, %[[C:[^ :]+]]: vector<8x8xf32>
// CHECK-DAG: %[[FLAT_A:[^ ]+]] = vector.shape_cast %[[A]] : vector<8x8xf32> to vector<64xf32>
// CHECK-DAG: %[[FLAT_B:[^ ]+]] = vector.shape_cast %[[B]] : vector<8x8xf32> to vector<64xf32>
// CHECK-DAG: %[[FLAT_C:[^ ]+]] = vector.shape_cast %[[C]] : vector<8x8xf32> to vector<64xf32>
// CHECK: %[[FMA:[^ ]+]] = math.fma %[[FLAT_A]], %[[FLAT_B]], %[[FLAT_C]] fastmath<nnan> : vector<64xf32>
// CHECK: %[[RESULT:[^ ]+]] = vector.shape_cast %[[FMA]] : vector<64xf32> to vector<8x8xf32>
// CHECK: return %[[RESULT]] : vector<8x8xf32>
func.func @flatten_fma(%a: vector<8x8xf32>, %b: vector<8x8xf32>,
                       %c: vector<8x8xf32>) -> vector<8x8xf32> {
  %result = math.fma %a, %b, %c fastmath<nnan> : vector<8x8xf32>
  return %result : vector<8x8xf32>
}
