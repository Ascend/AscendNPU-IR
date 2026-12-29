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

// RUN: bishengir-opt %s --hivm-v2-pipeline="target=Ascend950PR_9579" --verify-each | FileCheck %s
// RUN: bishengir-opt %s --hivm-v2-pipeline="target=Ascend960" --verify-each | FileCheck %s

// Issue #1400. The second iteration must read the sum from the first.
// Both operations share a tensor.empty, and storing the product keeps it live.
func.func @accumulate(%input: memref<32x64xf32>, %x: memref<32x64xf32>, %y: memref<32x64xf32>,
                      %out: memref<32x64xf32>, %tmp: memref<32x64xf32>)
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>,
                hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix"} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %zero = arith.constant 0.0 : f32
  %step = bufferization.to_tensor %input restrict : memref<32x64xf32>
  %lhs = bufferization.to_tensor %x restrict : memref<32x64xf32>
  %rhs = bufferization.to_tensor %y restrict : memref<32x64xf32>
  %empty = tensor.empty() : tensor<32x64xf32>
  %start = hivm.hir.vbrc ins(%zero : f32) outs(%empty : tensor<32x64xf32>) -> tensor<32x64xf32>
  %result = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %start) -> tensor<32x64xf32> {
    %init = tensor.empty() : tensor<32x64xf32>
    %sum = hivm.hir.vadd ins(%acc, %step : tensor<32x64xf32>, tensor<32x64xf32>)
        outs(%init : tensor<32x64xf32>) -> tensor<32x64xf32>
    %product = hivm.hir.vmul ins(%lhs, %rhs : tensor<32x64xf32>, tensor<32x64xf32>)
        outs(%init : tensor<32x64xf32>) -> tensor<32x64xf32>
    hivm.hir.store ins(%product : tensor<32x64xf32>) outs(%tmp : memref<32x64xf32>)
    scf.yield %sum : tensor<32x64xf32>
  }
  hivm.hir.store ins(%result : tensor<32x64xf32>) outs(%out : memref<32x64xf32>)
  return
}

// The VF reads the accumulator from argument 1 and writes the new sum to
// argument 0. The product has its own destination in argument 3.
// CHECK-LABEL: func.func @accumulate_fused_0(
// CHECK: scf.for
// CHECK: %[[ACC_ROW:.*]] = memref.subview %arg1[
// CHECK: %[[STEP_ROW:.*]] = memref.subview %arg2[
// CHECK: %[[SUM_ROW:.*]] = memref.subview %arg0[
// CHECK: %[[ACC_VIEW:.*]] = memref.subview %[[ACC_ROW]][
// CHECK: %[[OLD:.*]] = vector.transfer_read %[[ACC_VIEW]][
// CHECK: %[[STEP_VIEW:.*]] = memref.subview %[[STEP_ROW]][
// CHECK: %[[STEP:.*]] = vector.transfer_read %[[STEP_VIEW]][
// CHECK: %[[SUM:.*]] = arith.addf %[[OLD]], %[[STEP]] :
// CHECK: %[[SUM_VIEW:.*]] = memref.subview %[[SUM_ROW]][
// CHECK: vector.transfer_write %[[SUM]], %[[SUM_VIEW]][
// CHECK: scf.for
// CHECK: %[[PRODUCT_ROW:.*]] = memref.subview %arg3[
// CHECK: %[[PRODUCT:.*]] = arith.mulf
// CHECK: %[[PRODUCT_VIEW:.*]] = memref.subview %[[PRODUCT_ROW]][
// CHECK: vector.transfer_write %[[PRODUCT]], %[[PRODUCT_VIEW]][

// An initialization copy before the VF call could overwrite the carried sum.
// Follow the buffers through the call, yield and stores regardless of UB offsets.
// CHECK-LABEL: func.func @accumulate_mix_aiv(
// CHECK: %[[TWO:.*]] = arith.constant 2 : index
// CHECK: call @accumulate_fused_1(%[[START:[a-zA-Z0-9_]+]])
// CHECK: %[[RESULT:.*]] = scf.for {{.*}} to %[[TWO]] step {{.*}} iter_args(%[[ACC:.*]] = %[[START]])
// CHECK-NOT: hivm.hir.copy
// CHECK: func.call @accumulate_fused_0(%[[NEXT:[^,]+]], %[[ACC]], %{{[^,]+}}, %[[TEMP:[^,]+]], %{{[^,]+}}, %{{[^)]+}})
// CHECK: %[[FLAT_TMP:.*]] = memref.collapse_shape %[[TEMP]] [
// CHECK: %[[TMP_DST:.*]] = memref.collapse_shape %arg4 [
// CHECK: hivm.hir.store ins(%[[FLAT_TMP]] : {{.*}}) outs(%[[TMP_DST]] :
// CHECK: scf.yield %[[NEXT]] :
// CHECK: %[[FLAT_SUM:.*]] = memref.collapse_shape %[[RESULT]] [
// CHECK: %[[SUM_DST:.*]] = memref.collapse_shape %arg3 [
// CHECK: hivm.hir.store ins(%[[FLAT_SUM]] : {{.*}}) outs(%[[SUM_DST]] :
