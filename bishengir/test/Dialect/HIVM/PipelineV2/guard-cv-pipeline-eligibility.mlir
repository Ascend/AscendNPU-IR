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

// RUN: bishengir-opt %s -guard-cv-pipeline-eligibility -split-input-file | FileCheck %s
// RUN: bishengir-opt %s -guard-cv-pipeline-ub -split-input-file | FileCheck %s --check-prefix=UB

// Nested scopes belong to the same stage. Only the eligibility guard rolls
// back this function before staging assigns preload numbers.
// UB-LABEL: func.func @single_merged_stage(
// UB: cv_merged_scope
// UB: hivm.cv_pipelined_loop
// CHECK-LABEL: func.func @single_merged_stage(
// CHECK-NOT: scope.scope
// CHECK-NOT: hivm.cv_pipelined_loop
// CHECK: return %arg0 : tensor<4xf32>
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @single_merged_stage(%in: tensor<4xf32>) -> tensor<4xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %out = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %in) -> (tensor<4xf32>) {
      %stage = scope.scope : () -> tensor<4xf32> {
        %a = scope.scope : () -> tensor<4xf32> {
          scope.return %acc : tensor<4xf32>
        } {no_inline}
        %b = scope.scope : () -> tensor<4xf32> {
          scope.return %a : tensor<4xf32>
        } {no_inline}
        scope.return %b : tensor<4xf32>
      } {cv_merged_scope, no_inline}
      scf.yield %stage : tensor<4xf32>
    } {hivm.cv_pipelined_loop}
    return %out : tensor<4xf32>
  }
  func.func private @single_merged_stage.cv_pipeline_snapshot(%in: tensor<4xf32>) -> tensor<4xf32>
      attributes {hivm.cv_pipeline_snapshot = @single_merged_stage} {
    return %in : tensor<4xf32>
  }
}

// -----

// Keep an unmerged stage, two merged stages, and a mixed pair of stages.
// Only the last loop has a single merged scope and no snapshot.
// CHECK-LABEL: func.func @keep_other_stages(
// CHECK: scope.scope
// CHECK: hivm.cv_pipelined_loop
// CHECK: scope.scope
// CHECK: cv_merged_scope
// CHECK: scope.scope
// CHECK: cv_merged_scope
// CHECK: hivm.cv_pipelined_loop
// CHECK: scope.scope
// CHECK: scope.scope
// CHECK: cv_merged_scope
// CHECK: hivm.cv_pipelined_loop
// CHECK: scf.for
// CHECK-NOT: scope.scope
// CHECK-NOT: hivm.cv_pipelined_loop
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @keep_other_stages() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %i = %c0 to %c2 step %c1 {
      scope.scope : () -> () {
        scope.return
      } {no_inline}
    } {hivm.cv_pipelined_loop}
    scf.for %i = %c0 to %c2 step %c1 {
      scope.scope : () -> () {
        scope.return
      } {cv_merged_scope, no_inline}
      scope.scope : () -> () {
        scope.return
      } {cv_merged_scope, no_inline}
    } {hivm.cv_pipelined_loop}
    scf.for %i = %c0 to %c2 step %c1 {
      scope.scope : () -> () {
        scope.return
      } {no_inline}
      scope.scope : () -> () {
        scope.return
      } {cv_merged_scope, no_inline}
    } {hivm.cv_pipelined_loop}
    scf.for %i = %c0 to %c2 step %c1 {
      scope.scope : () -> () {
        scope.return
      } {cv_merged_scope, no_inline}
    } {hivm.cv_pipelined_loop}
    return
  }
}

// -----

// Neither an empty pipelined loop nor an unmarked loop is eligible for rollback.
// CHECK-LABEL: func.func @keep_other_loops(
// CHECK: scf.for
// CHECK: hivm.cv_pipelined_loop
// CHECK: scf.for
// CHECK: scope.scope
// CHECK: cv_merged_scope
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @keep_other_loops() {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %i = %c0 to %c2 step %c1 {
    } {hivm.cv_pipelined_loop}
    scf.for %i = %c0 to %c2 step %c1 {
      scope.scope : () -> () {
        scope.return
      } {cv_merged_scope, no_inline}
    }
    return
  }
}
