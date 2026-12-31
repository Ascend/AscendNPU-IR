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

// RUN: split-file %s %t
// RUN: bishengir-opt %t/f32.mlir -split-input-file -hacc-append-device-spec=target=Ascend950PR_9579 \
// RUN:   -convert-vector-to-hivmave -convert-hivmave-to-ave-intrin | FileCheck %s
// RUN: bishengir-opt %t/packed.mlir -split-input-file -hacc-append-device-spec=target=Ascend950PR_9579 \
// RUN:   -convert-vector-to-hivmave | FileCheck %s --check-prefix=PACKED
// RUN: bishengir-opt %t/packed.mlir -split-input-file -hacc-append-device-spec=target=Ascend960DT_968B7 \
// RUN:   -convert-vector-to-hivmave | FileCheck %s --check-prefix=PACKED

//--- f32.mlir

// A 32-byte aligned f32 access needs an element offset divisible by eight.
// Both terms of the load offset are aligned for any matrix and row. For the
// store, the loop step provides the factor missing from the scale of four.
// CHECK-LABEL: func.func @aligned_mul_add(
// CHECK: intr.hivm.vldsx1.v64f32
// CHECK: intr.hivm.vstsx1.v64f32
func.func @aligned_mul_add(%src: memref<?xf32, #hivm.address_space<ub>>,
                           %dst: memref<512xf32, #hivm.address_space<ub>>,
                           %matrix: index, %row: index) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %c128 = arith.constant 128 : index
  %c256 = arith.constant 256 : index
  %base = arith.muli %matrix, %c256 : index
  %delta = arith.muli %c16, %row : index
  %offset = arith.addi %base, %delta : index
  %v = vector.load %src[%offset] : memref<?xf32, #hivm.address_space<ub>>, vector<64xf32>
  scf.for %i = %c0 to %c128 step %c16 {
    %start = arith.muli %i, %c4 : index
    %slice = memref.subview %dst[%start] [64] [1] : memref<512xf32, #hivm.address_space<ub>> to memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>
    vector.store %v, %slice[%c0] : memref<64xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<64xf32>
  }
  return
}

// -----

// Adding one element breaks alignment. Multiplication by four alone does
// not guarantee alignment for an arbitrary index either.
// CHECK-LABEL: func.func @unaligned_offsets(
// CHECK: intr.hivm.vldus.post.f32
// CHECK: intr.hivm.vstus.post.f32
// CHECK: intr.hivm.vstas
func.func @unaligned_offsets(%src: memref<?xf32, #hivm.address_space<ub>>,
                             %dst: memref<?xf32, #hivm.address_space<ub>>,
                             %i: index) {
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %base = arith.muli %i, %c8 : index
  %offset = arith.addi %base, %c1 : index
  %v = vector.load %src[%offset] : memref<?xf32, #hivm.address_space<ub>>, vector<64xf32>
  %start = arith.muli %i, %c4 : index
  vector.store %v, %dst[%start] : memref<?xf32, #hivm.address_space<ub>>, vector<64xf32>
  return
}

// -----

// A product of two unknown indices gives no alignment guarantee. An aligned
// index cannot compensate for a buffer with an unknown initial offset.
// CHECK-LABEL: func.func @unknown_alignment(
// CHECK: intr.hivm.vldus.post.f32
// CHECK: intr.hivm.vstus.post.f32
// CHECK: intr.hivm.vstas
func.func @unknown_alignment(%src: memref<?xf32, #hivm.address_space<ub>>,
                             %dst: memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>,
                             %i: index, %j: index) {
  %c8 = arith.constant 8 : index
  %offset = arith.muli %i, %j : index
  %v = vector.load %src[%offset] : memref<?xf32, #hivm.address_space<ub>>, vector<64xf32>
  %start = arith.muli %i, %c8 : index
  vector.store %v, %dst[%start] : memref<?xf32, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<64xf32>
  return
}

// -----

// A wrapped product need not remain a multiple of 24. Dividing by three
// therefore cannot guarantee the multiple of eight required for f32.
// CHECK-LABEL: func.func @non_power_of_two(
// CHECK: intr.hivm.vstus.post.f32
func.func @non_power_of_two(%dst: memref<?xf32, #hivm.address_space<ub>>,
                            %i: index, %v: vector<64xf32>) {
  %c24 = arith.constant 24 : index
  %product = arith.muli %i, %c24 : index
  %offset = affine.apply affine_map<(d0) -> (d0 floordiv 3)>(%product)
  vector.store %v, %dst[%offset] : memref<?xf32, #hivm.address_space<ub>>, vector<64xf32>
  return
}

//--- packed.mlir

// The descriptor contributes 32 bits (4 bytes). Proving the index alone
// must not make the load or the subview store appear 32-byte aligned.
// PACKED-LABEL: func.func @packed_i1(
// PACKED: ave.hir.vload
// PACKED-SAME: ave.unaligned_ub_access
// PACKED: ave.hir.masked_store
// PACKED-SAME: ave.unaligned_ub_access
!bits = memref<8192xi1, strided<[1], offset: 32>, #hivm.address_space<ub>>
!slice = memref<256xi1, strided<[1], offset: ?>, #hivm.address_space<ub>>
func.func @packed_i1(%src: !bits, %dst: !bits, %i: index) {
  %c0 = arith.constant 0 : index
  %c256 = arith.constant 256 : index
  %false = arith.constant false
  %offset = arith.muli %i, %c256 : index
  %v = vector.transfer_read %src[%offset], %false {in_bounds = [true]} : !bits, vector<256xi1>
  %slice = memref.subview %dst[%offset] [256] [1] : !bits to !slice
  vector.transfer_write %v, %slice[%c0] {in_bounds = [true]} : vector<256xi1>, !slice
  return
}

// -----

// Preserve the existing affine and constant proofs for packed predicates.
// PACKED-LABEL: func.func @aligned_i1(
// PACKED: ave.hir.vload
// PACKED-NOT: ave.unaligned_ub_access
// PACKED: ave.hir.masked_store
// PACKED-NOT: ave.unaligned_ub_access
// PACKED: return
!bits = memref<8192xi1, #hivm.address_space<ub>>
func.func @aligned_i1(%src: !bits, %dst: !bits, %i: index) {
  %c0 = arith.constant 0 : index
  %false = arith.constant false
  %offset = affine.apply affine_map<(d0) -> (d0 * 256)>(%i)
  %v = vector.transfer_read %src[%offset], %false {in_bounds = [true]} : !bits, vector<256xi1>
  vector.transfer_write %v, %dst[%c0] {in_bounds = [true]} : vector<256xi1>, !bits
  return
}
