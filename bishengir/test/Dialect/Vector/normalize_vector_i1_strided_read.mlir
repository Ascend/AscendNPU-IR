// RUN: split-file %s %t
// RUN: bishengir-opt %t/reads.mlir -normalize-vector --mlir-print-elementsattrs-with-hex-if-larger=-1 | FileCheck %s --implicit-check-not=vector.gather
// RUN: bishengir-opt %t/intrin.mlir -hacc-append-device-spec -normalize-vector -convert-vector-to-hivmave -convert-arith-to-hivmave -analyze-vector-layout -ave-normalize-ops -convert-hivmave-to-ave-intrin | FileCheck %s --check-prefix=INTRIN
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

// CHECK-LABEL: func.func @gather_rejections
// CHECK: vector.mask {{.*}} { vector.transfer_read
// CHECK: vector.transfer_read {{.*}} : {{.*}}vector<129xi1>
func.func @gather_rejections(
    %src: memref<129xi1, strided<[256]>, #hivm.address_space<ub>>,
    %mask: vector<128xi1>, %passthru: vector<128xi1>)
    -> (vector<128xi1>, vector<129xi1>) {
  %c0 = arith.constant 0 : index
  %pad = arith.constant false
  %masked = vector.mask %mask, %passthru { vector.transfer_read %src[%c0], %pad {in_bounds = [true]} : memref<129xi1, strided<[256]>, #hivm.address_space<ub>>, vector<128xi1> } : vector<128xi1> -> vector<128xi1>
  %wide = vector.transfer_read %src[%c0], %pad {in_bounds = [true]} : memref<129xi1, strided<[256]>, #hivm.address_space<ub>>, vector<129xi1>
  return %masked, %wide : vector<128xi1>, vector<129xi1>
}

//--- intrin.mlir

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // INTRIN-LABEL: func.func @pd1895
  // INTRIN: "hivm_regbaseintrins.intr.hivm.vsel"{{.*}} -> vector<128xi16>
  // INTRIN: %[[VL32:.*]] = llvm.mlir.constant(7 : i32)
  // INTRIN-NEXT: %[[PGE_OFFSET:.*]] = llvm.mlir.constant(0 : i32)
  // INTRIN-NEXT: %[[ACTIVE:.*]] = "hivm_regbaseintrins.intr.hivm.pge.b8"(%[[VL32]], %[[PGE_OFFSET]]) {mask_bit_width = 8 : i32}
  // INTRIN-NEXT: %[[MASK:.*]] = builtin.unrealized_conversion_cast %[[ACTIVE]] : vector<256xi1> to vector<128xi1>
  // INTRIN: memref.extract_aligned_pointer_as_index %arg0
  // INTRIN: %[[GATHER_MASK:.*]] = builtin.unrealized_conversion_cast %[[MASK]] : vector<128xi1> to vector<256xi1>
  // INTRIN: %[[GATHER:.*]] = "hivm_regbaseintrins.intr.hivm.vgather2_v300.v256s8"({{[^,]+}}, {{[^,]+}}, %[[GATHER_MASK]])
  // INTRIN: %[[GATHER_BYTES:.*]] = llvm.bitcast %[[GATHER]] : vector<128xi16> to vector<256xi8>
  // INTRIN: %[[BYTES:.*]] = builtin.unrealized_conversion_cast %[[GATHER_BYTES]] : vector<256xi8> to vector<128xi8>
  // INTRIN: %[[VBYTES:.*]] = builtin.unrealized_conversion_cast %[[BYTES]] : vector<128xi8> to vector<256xi8>
  // INTRIN: %[[BITS:.*]] = "hivm_regbaseintrins.intr.hivm.vand.x"(%[[VBYTES]],
  // INTRIN: %[[LBITS:.*]] = builtin.unrealized_conversion_cast %[[BITS]] : vector<256xi8> to vector<128xi8>
  // INTRIN: %[[VBITS:.*]] = builtin.unrealized_conversion_cast %[[LBITS]] : vector<128xi8> to vector<256xi8>
  // INTRIN: %[[CMP:.*]] = "hivm_regbaseintrins.intr.hivm.vcmp.eq.s.z"(%[[VBITS]],
  // INTRIN: %[[LCMP:.*]] = builtin.unrealized_conversion_cast %[[CMP]] : vector<256xi1> to vector<128xi1>
  // INTRIN: %[[VCMP:.*]] = builtin.unrealized_conversion_cast %[[LCMP]] : vector<128xi1> to vector<256xi1>
  // INTRIN: %[[SELECTED:.*]] = "hivm_regbaseintrins.intr.hivm.vsel"({{[^,]+}}, {{[^,]+}}, %[[VCMP]]){{.*}} -> vector<128xf16>
  // INTRIN: %[[OUT:.*]] = builtin.unrealized_conversion_cast %[[SELECTED]] : vector<128xf16> to vector<128xf16>
  // INTRIN: "hivm_regbaseintrins.intr.hivm.vstsx1.v128f16"(%[[OUT]],
  func.func @pd1895(%src: memref<32xi1, strided<[256]>, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %pad = arith.constant false
    %mask = vector.constant_mask [32] : vector<128xi1>
    %on = arith.constant dense<1.0> : vector<128xf16>
    %off = arith.constant dense<0.0> : vector<128xf16>
    %pred = vector.transfer_read %src[%c0], %pad, %mask {in_bounds = [true]} : memref<32xi1, strided<[256]>, #hivm.address_space<ub>>, vector<128xi1>
    %value = arith.select %pred, %on, %off : vector<128xi1>, vector<128xf16>
    vector.transfer_write %value, %dst[%c0] {in_bounds = [true]} : vector<128xf16>, memref<128xf16, #hivm.address_space<ub>>
    return
  }

  // INTRIN-LABEL: func.func @dynamic_read
  // INTRIN: %[[START:.*]] = builtin.unrealized_conversion_cast %arg2 : index to i64
  // INTRIN: %[[COUNT:.*]] = builtin.unrealized_conversion_cast %arg3 : index to i64
  // INTRIN: %[[COUNT32:.*]] = llvm.trunc %[[COUNT]] : i64 to i32
  // INTRIN: %[[PLT:.*]] = "hivm_regbaseintrins.intr.hivm.plt.b8.v300"(%[[COUNT32]])
  // INTRIN: %[[ACTIVE:.*]] = llvm.extractvalue %[[PLT]][0] {mask_bit_width = 8 : i32}
  // INTRIN: %[[MASK:.*]] = builtin.unrealized_conversion_cast %[[ACTIVE]] : vector<256xi1> to vector<128xi1>
  // INTRIN: %[[VIEW:.*]] = memref.subview {{.*}}[32] [256] [32]
  // INTRIN: %[[DESC:.*]] = builtin.unrealized_conversion_cast %[[VIEW]]
  // INTRIN: %[[BASE:.*]] = llvm.extractvalue %[[DESC]][1]
  // INTRIN: %[[OFFSET:.*]] = llvm.mlir.constant(32 : index) : i64
  // INTRIN: %[[OFFSET_BASE:.*]] = llvm.getelementptr %[[BASE]][%[[OFFSET]]]
  // INTRIN: %[[STRIDE:.*]] = llvm.mlir.constant(32 : index) : i64
  // INTRIN: %[[DELTA:.*]] = llvm.mul %[[START]], %[[STRIDE]] : i64
  // INTRIN: %[[PTR:.*]] = llvm.getelementptr %[[OFFSET_BASE]][%[[DELTA]]]
  // INTRIN: %[[GATHER_MASK:.*]] = builtin.unrealized_conversion_cast %[[MASK]] : vector<128xi1> to vector<256xi1>
  // INTRIN: "hivm_regbaseintrins.intr.hivm.vgather2_v300.v256s8"(%[[PTR]], {{[^,]+}}, %[[GATHER_MASK]])
  // INTRIN: "hivm_regbaseintrins.intr.hivm.vcmp.eq.s.z"
  // INTRIN: "hivm_regbaseintrins.intr.hivm.vsel"{{.*}} -> vector<128xf16>
  func.func @dynamic_read(%src: memref<256xi1, strided<[256], offset: 256>, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<ub>>, %start: index, %active: index) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %pad = arith.constant false
    %mask = vector.create_mask %active : vector<128xi1>
    %on = arith.constant dense<1.0> : vector<128xf16>
    %off = arith.constant dense<0.0> : vector<128xf16>
    %pred = vector.transfer_read %src[%start], %pad, %mask {in_bounds = [true]} : memref<256xi1, strided<[256], offset: 256>, #hivm.address_space<ub>>, vector<128xi1>
    %value = arith.select %pred, %on, %off : vector<128xi1>, vector<128xf16>
    vector.transfer_write %value, %dst[%c0] {in_bounds = [true]} : vector<128xf16>, memref<128xf16, #hivm.address_space<ub>>
    return
  }
}

//--- unsupported.mlir

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @non_byte_aligned(%src: memref<128xi1, strided<[2]>, #hivm.address_space<ub>>) -> vector<128xi1> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %pad = arith.constant false
    // ERROR: error: unsupported transfer_read
    %pred = vector.transfer_read %src[%c0], %pad {in_bounds = [true]} : memref<128xi1, strided<[2]>, #hivm.address_space<ub>>, vector<128xi1>
    return %pred : vector<128xi1>
  }
}
