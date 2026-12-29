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

// REQUIRES: enable-lir-compile
// RUN: mkdir -p %t
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-triton-ir-compile \
// RUN:   --pure-simt --num-warps=4 --threads-per-warp=32 --save-temps=%t \
// RUN:   --enable-bin-relocation=false -o %t/helper.o
// RUN: FileCheck %s --input-file=%t/helper.ll --implicit-check-not=GET.BLOCK.IDX --implicit-check-not='!hivm.annotations'
// RUN: llvm-readelf -h %t/helper.o | FileCheck %s --check-prefix=ELF
// RUN: llvm-nm --defined-only %t/helper.o | FileCheck %s --check-prefix=SYMBOL

// CHECK-LABEL: define {{.*}}void @_mlir_ciface_store_tile(
// CHECK-SAME: i64 %{{[0-9]+}}, i32 %{{[0-9]+}})
// CHECK: call simt_entry void @_mlir_ciface_store_tile_vf_simt(
// CHECK: define internal simt_entry void @_mlir_ciface_store_tile_vf_simt(
// ELF: Type: {{ *}}REL (
// SYMBOL: T _mlir_ciface_store_tile{{$}}

module {
  tt.func public @_mlir_ciface_store_tile(%addr: i64, %pid: i32) attributes {export_device} {
    %ptr = tt.int_to_ptr %addr : i64 -> !tt.ptr<i32>
    %out = tt.addptr %ptr, %pid : !tt.ptr<i32>, i32
    tt.store %out, %pid : !tt.ptr<i32>
    tt.return
  }
}
