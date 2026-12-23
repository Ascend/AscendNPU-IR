//===- library.mlir -------------------------------------------------------===//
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

// RUN: bishengir-opt %s --split-input-file --hivm-normalize-matmul --canonicalize \
// RUN:   --hivm-verify-capability="strict=true" --convert-hivm-to-std | FileCheck %s

// Recompute M/K/N directly from already tiled A and B. This starts without
// the marker that tells later normalization passes to leave M/K/N alone.
// CHECK-LABEL: func.func @a6_tiled_fp4(
// CHECK-DAG: %[[M:.*]] = arith.constant 16 : index
// CHECK-DAG: %[[K:.*]] = arith.constant 32 : index
// CHECK-DAG: %[[N:.*]] = arith.constant 64 : index
// CHECK: call @mmadmxL1_int8_t_to_float_lhs_format_fp4x2_e2m1_t_rhs_format_fp4x2_e2m1_t(
// CHECK-SAME: %[[M]], %[[K]], %[[N]],
!a = memref<1x1x16x32xi8, #hivm.address_space<cbuf>>
!b = memref<2x1x32x32xi8, #hivm.address_space<cbuf>>
!sa = memref<1x1x16x2xi8, #hivm.address_space<cbuf>>
!sb = memref<4x1x16x2xi8, #hivm.address_space<cbuf>>
!c = memref<16x64xf32, #hivm.address_space<cc>>
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @a6_tiled_fp4(%a: !a, %b: !b, %sa: !sa, %sb: !sb, %c: !c) {
    %init = arith.constant true
    %zero = arith.constant 0 : index
    hivm.hir.mmadmxL1 {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
      ins(%a, %b, %sa, %sb, %init, %zero, %zero, %zero
          : !a, !b, !sa, !sb, i1, index, index, index)
      outs(%c : !c)
    return
  }
}

// -----

// CHECK-LABEL: func.func @a6_transposed_fp4(
// CHECK-DAG: %[[M:.*]] = arith.constant 16 : index
// CHECK-DAG: %[[K:.*]] = arith.constant 32 : index
// CHECK-DAG: %[[N:.*]] = arith.constant 64 : index
// CHECK: call @mmadmxL1_int8_t_to_float_ta_tb_lhs_format_fp4x2_e2m1_t_rhs_format_fp4x2_e2m1_t(
// CHECK-SAME: %[[M]], %[[K]], %[[N]],
!a = memref<32x16xi8, #hivm.address_space<cbuf>>
!b = memref<64x32xi8, #hivm.address_space<cbuf>>
!sa = memref<16x2xi8, #hivm.address_space<cbuf>>
!sb = memref<64x2xi8, #hivm.address_space<cbuf>>
!c = memref<16x64xf32, #hivm.address_space<cc>>
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @a6_transposed_fp4(%a: !a, %b: !b, %sa: !sa, %sb: !sb, %c: !c) {
    %init = arith.constant true
    %zero = arith.constant 0 : index
    hivm.hir.mmadmxL1 {a_transpose, b_transpose, lhsFormat = 3 : i32, rhsFormat = 3 : i32}
      ins(%a, %b, %sa, %sb, %init, %zero, %zero, %zero
          : !a, !b, !sa, !sb, i1, index, index, index)
      outs(%c : !c)
    return
  }
}
