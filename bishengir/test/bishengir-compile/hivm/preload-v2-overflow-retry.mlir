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

// The loop-carried value feeds the second matmul through the vector stage.
// With 144x144 tiles its V2 schedule overflows UB. Legacy CV fits.
// DEFINE: %{options} = --enable-hfusion-compile --enable-triton-kernel-compile --enable-auto-multi-buffer --enable-auto-bind-sub-block --custom-aic-number=28 --custom-aiv-number=56 --disable-ffts --enable-auto-blockify-loop --enable-preload --only-run-hivm-pipeline -o %t.out
// DEFINE: %{compile} = bishengir-compile --target=Ascend950 %{options}

// Explicit V2 and automatic selection both exhaust the UB fallback first.
// RUN: %{compile} %s --use-pipelinev2=true 2> %t.log
// RUN: FileCheck %s --check-prefix=RETRY < %t.log
// RUN: %{compile} %s 2> %t.log
// RUN: FileCheck %s --check-prefix=RETRY < %t.log
// The same CV V2 overflow on Ascend960 must also reach the retry.
// RUN: sed 's/Ascend950/Ascend960/g' %s > %t.a6.mlir
// RUN: bishengir-compile --target=Ascend960 %{options} %t.a6.mlir --use-pipeline-version=1 --use-pipelinev2=true 2> %t.log
// RUN: FileCheck %s --check-prefix=RETRY < %t.log
// RETRY: [NOTE] cv_overflow_mix_aiv: ub overflow with Preload V2 at attempt 2, retrying with legacy CV pipeline.
// RETRY-NOT: retrying with legacy CV pipeline
// RETRY-NOT: error:

// RUN: %{compile} %s --use-pipelinev2=true --vf-fusion-mode=all-op 2> %t.log
// RUN: FileCheck %s --check-prefix=ALLOP < %t.log
// ALLOP: ub overflow with Preload V2 at attempt 1, retrying with legacy CV pipeline.
// ALLOP-NOT: retrying with legacy CV pipeline

// A leading private declaration must neither suppress the retry nor
// replace the failing AIV function in the diagnostic.
// RUN: sed 's/func.func @cv_overflow/func.func private @other() func.func @cv_overflow/' %s > %t.decl.mlir
// RUN: %{compile} %t.decl.mlir --use-pipelinev2=true 2> %t.log
// RUN: FileCheck %s --check-prefix=RETRY < %t.log

// Prepend a smaller kernel that fits. The second kernel triggers the
// module-wide retry, and only its name should appear in the NOTE.
// RUN: sed -n '/^  func.func @cv_overflow/,/^  }/p' %s | sed -e 's/cv_overflow/small_kernel/g' -e 's/144/64/g' -e 's/20736/4096/g' > %t.small
// RUN: sed '/^module attributes/r %t.small' %s > %t.multi.mlir
// RUN: %{compile} %t.multi.mlir --use-pipelinev2=true 2> %t.log
// RUN: FileCheck %s --check-prefix=RETRY < %t.log

// Tuning must retain the original error without retrying.
// RUN: not %{compile} %s --use-pipelinev2=true --enable-tuning-mode 2> %t.log
// RUN: FileCheck %s --check-prefix=FAIL --implicit-check-not="retrying with legacy" < %t.log
// FAIL: error: ub overflow, requires

// Four L0C slots overflow on the cube side. Report the original error
// without switching to legacy CV.
// RUN: not %{compile} %s --use-pipelinev2=true "--multibuffer-mode=[(gm, 2), (l1, 2), (l0c, 4), (ub, 2)]" 2> %t.log
// RUN: FileCheck %s --check-prefix=L0C --implicit-check-not="retrying with legacy" < %t.log
// L0C: error: cc overflow, requires

// Larger tiles overflow even with legacy CV. Keep the terminal error.
// RUN: sed -e 's/144/152/g' -e 's/20736/23104/g' %s > %t.large.mlir
// RUN: not %{compile} %t.large.mlir --use-pipelinev2=true 2> %t.log
// RUN: FileCheck %s --check-prefix=LARGE < %t.log
// LARGE: retrying with legacy CV pipeline
// LARGE-NOT: retrying with legacy CV pipeline
// LARGE: error: ub overflow, requires

// The full HIVM V2 pipeline uses legacy CV here. UB overflow alone
// must not trigger a CV V2 retry.
// RUN: not %{compile} %t.large.mlir --use-pipeline-version=2 --use-pipelinev2=true 2> %t.log
// RUN: FileCheck %s --check-prefix=FAIL --implicit-check-not="retrying with legacy" < %t.log

#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @cv_overflow(%lock: memref<?xi8>, %workspace: memref<?xi8>,
      %lhs: memref<?xf16>, %rhs: memref<?xf16>, %output: memref<?xf32>, %n: i32,
      %pid0: i32, %pid1: i32, %pid2: i32, %num0: i32, %num1: i32, %num2: i32)
      attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64,
                  global_kernel = "local", mix_mode = "mix", parallel_mode = "simd"} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c20736 = arith.constant 20736 : index
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<144x144xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<144x144xf32>) -> tensor<144x144xf32>
    %result = scf.for %i = %c0 to %n step %c1 iter_args(%state = %init) -> tensor<144x144xf32> : i32 {
      %idx = arith.index_cast %i : i32 to index
      %offset = arith.muli %idx, %c20736 : index
      %lhs_view = memref.reinterpret_cast %lhs to offset: [%offset], sizes: [144, 144], strides: [144, 1]
          : memref<?xf16> to memref<144x144xf16, strided<[144, 1], offset: ?>>
      %rhs_view = memref.reinterpret_cast %rhs to offset: [%offset], sizes: [144, 144], strides: [144, 1]
          : memref<?xf16> to memref<144x144xf16, strided<[144, 1], offset: ?>>
      %a = memref.alloc() : memref<144x144xf16>
      %b = memref.alloc() : memref<144x144xf16>
      memref.copy %lhs_view, %a : memref<144x144xf16, strided<[144, 1], offset: ?>> to memref<144x144xf16>
      memref.copy %rhs_view, %b : memref<144x144xf16, strided<[144, 1], offset: ?>> to memref<144x144xf16>
      %a_tensor = bufferization.to_tensor %a restrict writable : memref<144x144xf16>
      %b_tensor = bufferization.to_tensor %b restrict writable : memref<144x144xf16>
      %dot = linalg.matmul {indexing_maps = [#map, #map1, #map2], input_precision = "ieee"}
          ins(%a_tensor, %b_tensor : tensor<144x144xf16>, tensor<144x144xf16>)
          outs(%init : tensor<144x144xf32>) -> tensor<144x144xf32>
      %product = arith.mulf %dot, %state : tensor<144x144xf32>
      %p = arith.truncf %product : tensor<144x144xf32> to tensor<144x144xf16>
      %dot2 = linalg.matmul {indexing_maps = [#map, #map1, #map2], input_precision = "ieee"}
          ins(%p, %b_tensor : tensor<144x144xf16>, tensor<144x144xf16>)
          outs(%init : tensor<144x144xf32>) -> tensor<144x144xf32>
      %next = arith.addf %state, %dot2 : tensor<144x144xf32>
      %output_view = memref.reinterpret_cast %output to offset: [%offset], sizes: [144, 144], strides: [144, 1]
          : memref<?xf32> to memref<144x144xf32, strided<[144, 1], offset: ?>>
      bufferization.materialize_in_destination %next in writable %output_view
          : (tensor<144x144xf32>, memref<144x144xf32, strided<[144, 1], offset: ?>>) -> ()
      scf.yield %next : tensor<144x144xf32>
    }
    return
  }
}
