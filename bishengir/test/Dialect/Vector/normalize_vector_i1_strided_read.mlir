// RUN: split-file %s %t
// RUN: bishengir-opt %t/reads.mlir -normalize-vector --mlir-print-elementsattrs-with-hex-if-larger=-1 | FileCheck %s --implicit-check-not=vector.gather
// RUN: not bishengir-opt %t/unsupported.mlir -hacc-append-device-spec -normalize-vector -convert-vector-to-hivmave 2>&1 | FileCheck %s --check-prefix=ERROR

//--- reads.mlir

// Issue #19: the first 32 lanes select the low bit of bytes 0, 32, ..., 992.
// CHECK-LABEL: func.func @packed_mask
// CHECK-DAG: %[[ONE:.*]] = arith.constant dense<1> : vector<128xi8>
// CHECK-DAG: %[[INDEX:.*]] = arith.constant dense<[0, 32, 64, {{.*}}, 992, 0, {{.*}}]> : vector<128xi16>
// CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0> : vector<128xi8>
// CHECK-DAG: %[[MASK:.*]] = vector.constant_mask [32] : vector<128xi1>
// CHECK-DAG: %[[PTR:.*]] = memref.extract_aligned_pointer_as_index %arg0
// CHECK: %[[ADDR:.*]] = arith.index_castui %[[PTR]] : index to i64
// CHECK: %[[STORAGE:.*]] = hivm.hir.pointer_cast(%[[ADDR]]) : memref<993xi8, #hivm.address_space<ub>>
// CHECK: %[[VIEW:.*]] = memref.subview %[[STORAGE]][0] [32] [32]
// CHECK: %[[BYTES:.*]] = vector.gather %[[VIEW]][{{.*}}] [%[[INDEX]]], %[[MASK]], %[[ZERO]] : memref<32xi8, strided<[32]>, #hivm.address_space<ub>>, vector<128xi16>, vector<128xi1>, vector<128xi8> into vector<128xi8>
// CHECK: %[[BITS:.*]] = arith.andi %[[BYTES]], %[[ONE]] : vector<128xi8>
// CHECK: %[[PRED:.*]] = arith.cmpi eq, %[[BITS]], %[[ONE]] : vector<128xi8>
// CHECK: arith.select %[[PRED]], %arg1, %arg2
func.func @packed_mask(%src: memref<32xi1, strided<[256]>, #hivm.address_space<ub>>, %true: vector<128xf16>, %false: vector<128xf16>) -> vector<128xf16> {
  %c0 = arith.constant 0 : index
  %pad = arith.constant false
  %mask = vector.constant_mask [32] : vector<128xi1>
  %pred = vector.transfer_read %src[%c0], %pad, %mask {in_bounds = [true]} : memref<32xi1, strided<[256]>, #hivm.address_space<ub>>, vector<128xi1>
  %value = arith.select %pred, %true, %false : vector<128xi1>, vector<128xf16>
  return %value : vector<128xf16>
}

// CHECK-LABEL: func.func @byte_stride_with_offset
// CHECK: %[[STORAGE:.*]] = hivm.hir.pointer_cast({{.*}}) : memref<130xi8, #hivm.address_space<ub>>
// CHECK: %[[VIEW:.*]] = memref.subview %[[STORAGE]][2] [128] [1]
// CHECK: %[[BYTES:.*]] = vector.transfer_read %[[VIEW]][{{.*}}], {{.*}} : memref<128xi8, strided<[1], offset: 2>, #hivm.address_space<ub>>, vector<128xi8>
// CHECK: %[[BITS:.*]] = arith.andi %[[BYTES]], {{.*}} : vector<128xi8>
// CHECK: %[[PRED:.*]] = arith.cmpi eq, %[[BITS]], {{.*}} : vector<128xi8>
// CHECK: return %[[PRED]] : vector<128xi1>
func.func @byte_stride_with_offset(%src: memref<128xi1, strided<[8], offset: 16>, #hivm.address_space<ub>>) -> vector<128xi1> {
  %c0 = arith.constant 0 : index
  %pad = arith.constant false
  %pred = vector.transfer_read %src[%c0], %pad {in_bounds = [true]} : memref<128xi1, strided<[8], offset: 16>, #hivm.address_space<ub>>, vector<128xi1>
  return %pred : vector<128xi1>
}

// CHECK-LABEL: func.func @unchanged_reads
// CHECK-NOT: hivm.hir.pointer_cast
// CHECK: vector.transfer_read %arg0[{{.*}}]{{.*}} : {{.*}}vector<128xi1>
// CHECK: vector.transfer_read %arg1[{{.*}}]{{.*}} : {{.*}}vector<128xi1>
// CHECK: vector.transfer_read %arg2[{{.*}}]{{.*}} : {{.*}}vector<128xi1>
// CHECK: vector.transfer_read %arg3[{{.*}}], %true, {{.*}} : {{.*}}vector<128xi1>
// CHECK: vector.transfer_read %arg4[{{.*}}]{{.*}} : {{.*}}vector<128xi1>
func.func @unchanged_reads(
    %contiguous: memref<128xi1, strided<[1]>, #hivm.address_space<ub>>,
    %misaligned: memref<128xi1, strided<[12]>, #hivm.address_space<ub>>,
    %gm: memref<128xi1, strided<[8]>, #hivm.address_space<gm>>,
    %padded: memref<64xi1, strided<[8]>, #hivm.address_space<ub>>,
    %dynamic: memref<128xi1, strided<[8], offset: ?>, #hivm.address_space<ub>>)
    -> (vector<128xi1>, vector<128xi1>, vector<128xi1>, vector<128xi1>, vector<128xi1>) {
  %c0 = arith.constant 0 : index
  %false = arith.constant false
  %true = arith.constant true
  %mask = vector.constant_mask [64] : vector<128xi1>
  %contig = vector.transfer_read %contiguous[%c0], %false {in_bounds = [true]} : memref<128xi1, strided<[1]>, #hivm.address_space<ub>>, vector<128xi1>
  %bad_stride = vector.transfer_read %misaligned[%c0], %false {in_bounds = [true]} : memref<128xi1, strided<[12]>, #hivm.address_space<ub>>, vector<128xi1>
  %global = vector.transfer_read %gm[%c0], %false {in_bounds = [true]} : memref<128xi1, strided<[8]>, #hivm.address_space<gm>>, vector<128xi1>
  %bad_padding = vector.transfer_read %padded[%c0], %true, %mask {in_bounds = [true]} : memref<64xi1, strided<[8]>, #hivm.address_space<ub>>, vector<128xi1>
  %bad_offset = vector.transfer_read %dynamic[%c0], %false {in_bounds = [true]} : memref<128xi1, strided<[8], offset: ?>, #hivm.address_space<ub>>, vector<128xi1>
  return %contig, %bad_stride, %global, %bad_padding, %bad_offset : vector<128xi1>, vector<128xi1>, vector<128xi1>, vector<128xi1>, vector<128xi1>
}

//--- unsupported.mlir

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @non_byte_aligned(%src: memref<128xi1, strided<[2]>, #hivm.address_space<ub>>) -> vector<128xi1> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %pad = arith.constant false
    // ERROR: error: unsupported transfer_read: expected BRC/NORM/E2B/BLK layout
    %pred = vector.transfer_read %src[%c0], %pad {in_bounds = [true]} : memref<128xi1, strided<[2]>, #hivm.address_space<ub>>, vector<128xi1>
    return %pred : vector<128xi1>
  }
}
