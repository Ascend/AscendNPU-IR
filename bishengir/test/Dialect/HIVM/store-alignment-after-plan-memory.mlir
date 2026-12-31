// Copyright 2025 Huawei Technologies Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// RUN: bishengir-opt %s --pass-pipeline="builtin.module(hacc-append-device-spec{target=Ascend910B1},optimize-hivm-pipeline{disable-hivm-tensor-compile=true})" | FileCheck %s
// RUN: bishengir-opt %s --pass-pipeline="builtin.module(hacc-append-device-spec{target=Ascend910B1},optimize-hivm-pipeline{disable-hivm-tensor-compile=true disable-hivm-auto-inject-sync=true})" | FileCheck %s

// Two 128 KiB buffers exceed the 192 KiB UB. The guarded copy can reuse
// the source because the direct store is on the mutually exclusive path.
// CHECK-LABEL: func.func @store_tile(
// CHECK: %[[ADDR:.+]] = arith.constant 0 : i64
// CHECK: hivm.hir.pointer_cast(%[[ADDR]]) : memref<256x256xf16
// CHECK: hivm.hir.pointer_cast(%[[ADDR]]) : memref<256x256xf16
// CHECK: memref.extract_aligned_pointer_as_index
// CHECK: scf.if
// CHECK: call @copy_ubuf_to_ubuf_2d_half_by_scalar
// CHECK: call @store_ubuf_to_gm_2d_half
// CHECK: } else {
// CHECK-NOT: call @copy_ubuf_to_ubuf
// CHECK: call @store_ubuf_to_gm_2d_half
// CHECK: return
module attributes {hivm.module_core_type = #hivm.module_core_type<AIV>, memref.memref_as_ptr} {
  func.func @store_tile(%in: memref<256x256xf16, #hivm.address_space<gm>>,
                        %out: memref<256x256xf16, #hivm.address_space<gm>>,
                        %start: index, %width: index)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>, mix_mode = "aiv"} {
    %buf = memref.alloc() : memref<256x256xf16, #hivm.address_space<ub>>
    hivm.hir.load ins(%in : memref<256x256xf16, #hivm.address_space<gm>>)
                  outs(%buf : memref<256x256xf16, #hivm.address_space<ub>>)
    %src = memref.subview %buf[0, %start] [256, %width] [1, 1]
      : memref<256x256xf16, #hivm.address_space<ub>>
     to memref<256x?xf16, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>
    %dst = memref.subview %out[0, 0] [256, %width] [1, 1]
      : memref<256x256xf16, #hivm.address_space<gm>>
     to memref<256x?xf16, strided<[256, 1]>, #hivm.address_space<gm>>
    hivm.hir.store ins(%src : memref<256x?xf16, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>)
                   outs(%dst : memref<256x?xf16, strided<[256, 1]>, #hivm.address_space<gm>>)
    return
  }

  // Issue #1422: a tensor descriptor can select a dynamic rectangle of a
  // 16-byte-wide tile. StrideAlign pads each UB row to 32 bytes. Querying
  // the old layout before alignment used to create a dynamic fallback alloc.
  // CHECK-LABEL: func.func @descriptor_store(
  // CHECK: hivm.hir.pointer_cast({{.*}}) : memref<16x32x1xi8
  // CHECK: memref.extract_strided_metadata %[[SRC:[a-zA-Z0-9_]+]] : memref<?x?xi8, strided<[32, 1], offset: ?>
  // CHECK: memref.extract_aligned_pointer_as_index %[[SRC]]
  // CHECK: scf.if
  // CHECK: call @copy_ubuf_to_ubuf_2d_int8_t_by_scalar
  // CHECK: call @store_ubuf_to_gm_2d_int8_t
  // CHECK: } else {
  // CHECK-NOT: call @copy_ubuf_to_ubuf
  // CHECK: call @store_ubuf_to_gm_2d_int8_t
  // CHECK: return
  func.func @descriptor_store(%in: memref<16x16xi8, #hivm.address_space<gm>>,
                              %out: memref<16x16xi8, #hivm.address_space<gm>>,
                              %row: index, %col: index, %rows: index, %cols: index)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>, mix_mode = "aiv"} {
    %buf = memref.alloc() : memref<16x16xi8, #hivm.address_space<ub>>
    hivm.hir.load ins(%in : memref<16x16xi8, #hivm.address_space<gm>>)
                  outs(%buf : memref<16x16xi8, #hivm.address_space<ub>>)
    %src = memref.subview %buf[%row, %col] [%rows, %cols] [1, 1]
      : memref<16x16xi8, #hivm.address_space<ub>>
     to memref<?x?xi8, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
    %dst = memref.subview %out[%row, %col] [%rows, %cols] [1, 1]
      : memref<16x16xi8, #hivm.address_space<gm>>
     to memref<?x?xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>
    hivm.hir.store ins(%src : memref<?x?xi8, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>)
                   outs(%dst : memref<?x?xi8, strided<[16, 1], offset: ?>, #hivm.address_space<gm>>)
    return
  }
}
