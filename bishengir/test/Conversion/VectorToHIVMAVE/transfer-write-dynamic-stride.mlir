// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9579 \
// RUN: -convert-vector-to-hivmave -verify-each \
// RUN: | FileCheck %s --check-prefix=AVE --implicit-check-not=-9223372036854775808 --implicit-check-not=vector.transfer_write
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9579 \
// RUN: -convert-vector-to-hivmave -ave-process-vsstb \
// RUN: -convert-hivmave-to-ave-intrin -verify-each \
// RUN: | FileCheck %s --check-prefix=INTRINSIC --implicit-check-not=ave.hir.store_with_stride

// The type does not specify the row stride. Read it from the destination
// metadata and use that value to configure VSSTB, not the marker for '?'.
// AVE-LABEL: func.func @dynamic_memref_stride(
// AVE-SAME: %[[DST:.*]]: memref<4x16xbf16, strided<[?, 1]>, #hivm.address_space<ub>>,
// AVE: %[[ZERO:.*]] = arith.constant 0 : index
// AVE: %{{.*}}, %[[STRIDES:[a-zA-Z0-9_]+]]:2 = memref.extract_strided_metadata %[[DST]]
// AVE: ave.hir.store_with_stride %[[DST]][%[[ZERO]], %[[ZERO]]], %[[STRIDES]]#0,

// BF16 has 16 elements per 32-byte block. Put the block stride in bits 31:16.
// INTRINSIC-LABEL: func.func @dynamic_memref_stride(
// INTRINSIC: %{{.*}}, %[[STRIDES:[a-zA-Z0-9_]+]]:2 = memref.extract_strided_metadata
// INTRINSIC: %[[STRIDE64:.*]] = builtin.unrealized_conversion_cast %[[STRIDES]]#0 : index to i64
// INTRINSIC: %[[BLOCK_SIZE:.*]] = llvm.mlir.constant(16 : i32) : i32
// INTRINSIC: %[[SHIFT:.*]] = llvm.mlir.constant(16 : i32) : i32
// INTRINSIC: %[[STRIDE32:.*]] = llvm.trunc %[[STRIDE64]] : i64 to i32
// INTRINSIC: %[[BLOCKS:.*]] = llvm.sdiv %[[STRIDE32]], %[[BLOCK_SIZE]] {{.*}}: i32
// INTRINSIC: %[[CONFIG:.*]] = llvm.shl %[[BLOCKS]], %[[SHIFT]] : i32
// INTRINSIC: "hivm_regbaseintrins.intr.hivm.vsstb.v128bf16"(%{{[^,]+}}, %{{[^,]+}}, %[[CONFIG]],
func.func @dynamic_memref_stride(
    %dst: memref<4x16xbf16, strided<[?, 1]>, #hivm.address_space<ub>>,
    %value: vector<4x16xbf16>) {
  %c0 = arith.constant 0 : index
  vector.transfer_write %value, %dst[%c0, %c0]
      {in_bounds = [true, true]} : vector<4x16xbf16>,
      memref<4x16xbf16, strided<[?, 1]>, #hivm.address_space<ub>>
  return
}
