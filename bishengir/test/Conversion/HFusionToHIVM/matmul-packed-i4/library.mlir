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

// RUN: bishengir-opt %s --convert-hivm-to-std --split-input-file --verify-diagnostics

// N is the declared output width. The existing packed template doubles it.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @ordinary_b(%a: memref<16x32xi8>, %b: memref<32x16xi8>,
                       %c: memref<16x16xi32>, %init: i1, %n: index, %k: index)
      attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    // expected-error@+2 {{packed signed i4 MMAD library lowering is unsupported}}
    // expected-error@+1 {{failed to legalize operation 'hivm.hir.mmadL1'}}
    hivm.hir.mmadL1 {enable_I4}
        ins(%a, %b, %init, %n, %k, %n :
            memref<16x32xi8>, memref<32x16xi8>, i1, index, index, index)
        outs(%c : memref<16x16xi32>)
    return
  }
}

// -----

// The packed transposed-B loader is unimplemented.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @transposed_b(%a: memref<16x32xi8>, %b: memref<16x32xi8>,
                         %c: memref<16x16xi32>, %init: i1, %n: index, %k: index)
      attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    // expected-error@+2 {{packed signed i4 MMAD library lowering is unsupported}}
    // expected-error@+1 {{failed to legalize operation 'hivm.hir.mmadL1'}}
    hivm.hir.mmadL1 {b_transpose, enable_I4}
        ins(%a, %b, %init, %n, %k, %n :
            memref<16x32xi8>, memref<16x32xi8>, i1, index, index, index)
        outs(%c : memref<16x16xi32>)
    return
  }
}
