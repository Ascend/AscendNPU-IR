// RUN: bishengir-opt -ave-i1op-soft-impl %s | FileCheck %s --check-prefix=FALLBACK
// RUN: bishengir-opt -ave-promote-i1-blocks -cse %s | FileCheck %s
// RUN: bishengir-opt -ave-promote-i1-blocks -ave-i1op-soft-impl -hacc-append-device-spec=target=Ascend910_9589 \
// RUN:   -hivm-legalize-loop-iter-arg -analyze-vector-layout -ave-normalize-ops -remove-vector-layout-attr \
// RUN:   -convert-hivmave-to-ave-intrin %s | FileCheck %s --check-prefix=LOWER

// The f32 input and sink are separate allocations, disjoint from the predicate
// argument. The root descriptor offset contributes 256 bits, giving the bit
// offset 256 + 256*row + col relative to the aligned data pointer.
// Load and commit use byte offset 32 + 32*row through a zero-offset view of
// size 1024. The block is carried through repeat and col; the read between
// stores must use the first updated block, and the second store must use it too.

// FALLBACK-LABEL: func.func @promote_invariant_block
// FALLBACK-NOT: iter_args
// FALLBACK: ave.hir.vload <NORM>
// FALLBACK-NOT: iter_args
// FALLBACK: ave.hir.masked_store <NORM_B8>
// FALLBACK-NOT: iter_args
// FALLBACK: return

// CHECK-LABEL: func.func @promote_invariant_block
// CHECK:         %[[ZERO:.*]] = arith.constant 0 : index
// CHECK:         %[[ONE:.*]] = arith.constant 1 : index
// CHECK:         scf.for %[[ROW:.*]] =
// CHECK:           %[[VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [1024], strides: [1]
// CHECK:           %[[BYTE_STEP:.*]] = arith.constant 32 : index
// CHECK:           %[[ROW_BYTES:.*]] = arith.muli %[[ROW]], %[[BYTE_STEP]] : index
// CHECK:           %[[BASE:.*]] = arith.addi %[[ROW_BYTES]], %[[BYTE_STEP]] : index
// CHECK:           %[[SEED:.*]] = ave.hir.vload <NORM> %[[VIEW]][%[[BASE]]]
// CHECK-NEXT:      %[[REPEAT:.*]] = scf.for {{.*}} iter_args(%[[P:.*]] = %[[SEED]]) -> (vector<256xi1>)
// CHECK-NOT:         ave.hir.vload <NORM> %[[VIEW]]
// CHECK-NOT:         ave.hir.masked_store <NORM_B8> %[[VIEW]]
// CHECK:             %[[COL:.*]] = scf.for %[[IV:.*]] = {{.*}} iter_args(%[[Q:.*]] = %[[P]]) -> (vector<256xi1>)
// CHECK-NOT:           ave.hir.vload <NORM> %[[VIEW]]
// CHECK-NOT:           ave.hir.masked_store <NORM_B8> %[[VIEW]]
// CHECK: %[[LANE:.*]] = arith.addi %[[IV]], %[[ZERO]] : index
// CHECK: %[[NEXT:.*]] = arith.addi %[[LANE]], %[[ONE]] : index
// CHECK: %[[HI:[^,]+]], {{.*}} = ave.hir.plt %[[NEXT]] :
// CHECK: %[[LO:[^,]+]], {{.*}} = ave.hir.plt %[[LANE]] :
// CHECK: %[[SEL:.*]] = ave.hir.preg.xor <b8> %[[HI]], %[[LO]],
// CHECK:               %[[FIRST:.*]] = ave.hir.preg.psel <b8> {{.*}}, %[[Q]], %[[SEL]]
// CHECK-NOT:           ave.hir.vload <NORM> %[[VIEW]]
// CHECK-NOT:           ave.hir.masked_store <NORM_B8> %[[VIEW]]
// CHECK: %[[READ_BLOCK:.*]] = builtin.unrealized_conversion_cast %[[FIRST]] : vector<256xi1> to vector<256xi1>
// CHECK: %[[READ_BYTES:.*]] = ave.hir.vsel %[[READ_BLOCK]],
// CHECK: ave.hir.reduction <xori>, %[[READ_BYTES]], %[[SEL]]
// CHECK-NOT:           ave.hir.vload <NORM> %[[VIEW]]
// CHECK-NOT:           ave.hir.masked_store <NORM_B8> %[[VIEW]]
// CHECK:               %[[SECOND:.*]] = ave.hir.preg.psel <b8> {{.*}}, %[[FIRST]], %[[SEL]]
// CHECK-NOT:           ave.hir.vload <NORM> %[[VIEW]]
// CHECK-NOT:           ave.hir.masked_store <NORM_B8> %[[VIEW]]
// CHECK:               scf.yield %[[SECOND]]
// CHECK-NOT:         ave.hir.vload <NORM> %[[VIEW]]
// CHECK-NOT:         ave.hir.masked_store <NORM_B8> %[[VIEW]]
// CHECK:             scf.yield %[[COL]]
// CHECK-NOT:       ave.hir.vload <NORM> %[[VIEW]]
// CHECK-NOT:       ave.hir.masked_store <NORM_B8> %[[VIEW]]
// CHECK:           ave.hir.masked_store <NORM_B8> %[[VIEW]][%[[BASE]]], {{.*}}, %[[REPEAT]] {"1xi1 processed"}
func.func @promote_invariant_block(%out: memref<3x256xi1, strided<[256, 1], offset: 256>, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c16 = arith.constant 16 : index
  %c18 = arith.constant 18 : index
  %in = memref.alloc() : memref<3x16xf32, #hivm.address_space<ub>>
  %sink = memref.alloc() : memref<3x16xf32, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<64xi1>
  %zero_scalar = arith.constant 0.0 : f32
  %zero_mask = ave.hir.pge <ALL> : vector<64xi1>
  %zero = ave.hir.broadcast %zero_scalar, %zero_mask : f32, vector<64xi1> -> vector<64xf32>
  scf.for %row = %c0 to %c3 step %c1 {
    scf.for %repeat = %c0 to %c18 step %c1 {
      scf.for %col = %c0 to %c16 step %c1 {
        %din = memref.subview %in[%row, %col] [1, 1] [1, 1] : memref<3x16xf32, #hivm.address_space<ub>> to memref<1x1xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
        %dst = memref.subview %out[%row, %col] [1, 1] [1, 1] : memref<3x256xi1, strided<[256, 1], offset: 256>, #hivm.address_space<ub>> to memref<1x1xi1, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>
        %val = ave.hir.vload <BRC_B32> %din[%c0, %c0] {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1x1xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>> into vector<64xf32>
        %all = ave.hir.pge <ALL> : vector<64xi1>
        %cmp = ave.hir.vcmp <EQ> %val, %val, %all : vector<64xf32>, vector<64xi1> -> vector<64xi1>
        ave.hir.masked_store <NORM_B8> %dst[%c0, %c0], %mask, %cmp {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1x1xi1, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi1>
        // Reads the bit just written: must come from the carried block.
        %back = ave.hir.vload <NORM> %dst[%c0, %c0] {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1x1xi1, strided<[256, 1], offset: ?>, #hivm.address_space<ub>> into vector<64xi1>
        %selected = ave.hir.vsel %back, %val, %zero : vector<64xi1>, vector<64xf32>
        %sink_elem = memref.subview %sink[%row, %col] [1, 1] [1, 1] : memref<3x16xf32, #hivm.address_space<ub>> to memref<1x1xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>
        ave.hir.masked_store <NORM_B32> %sink_elem[%c0, %c0], %all, %selected {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1x1xf32, strided<[16, 1], offset: ?>, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
        %cmp2 = ave.hir.vcmp <NE> %val, %val, %all : vector<64xf32>, vector<64xi1> -> vector<64xi1>
        ave.hir.masked_store <NORM_B8> %dst[%c0, %c0], %mask, %cmp2 {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1x1xi1, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi1>
      }
    }
  }
  return
}

// The live read is a mask for a B32 select. Verify that layout analysis and
// normalization preserve that consumer and intrinsic lowering reaches both
// PSEL updates and the B32 select/store path on Ascend910_9589.

// LOWER-LABEL: func.func @promote_invariant_block
// LOWER:         %[[FIRST:.*]] = "hivm_regbaseintrins.intr.hivm.psel"
// LOWER:         "hivm_regbaseintrins.intr.hivm.vsel"{{.*}} : (vector<64xf32>, vector<64xf32>, vector<256xi1>) -> vector<64xf32>
// LOWER:         "hivm_regbaseintrins.intr.hivm.vstus.post.f32"
// LOWER:         %[[SECOND:.*]] = "hivm_regbaseintrins.intr.hivm.psel"
// LOWER:         "hivm_regbaseintrins.intr.hivm.psts.b8"


// Pairing a lane-safe access with a block-crossing one to the same buffer: the
// crossing access cannot join the promoted set, and it aliases the block, so
// nothing is promoted.

// CHECK-LABEL: func.func @reject_mixed_lane_and_crossing
// CHECK-NOT:     iter_args
func.func @reject_mixed_lane_and_crossing(%arg0: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<16x256xi1, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %i = %c0 to %c16 step %c1 {
    %lane = memref.subview %buf[0, %i] [1, 1] [1, 1] : memref<16x256xi1, #hivm.address_space<ub>> to memref<1x1xi1, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %lane[%c0, %c0], %mask, %arg0 {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1x1xi1, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
    %cross = memref.subview %buf[%i, 0] [1, 1] [1, 1] : memref<16x256xi1, #hivm.address_space<ub>> to memref<1x1xi1, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %cross[%c0, %c0], %mask, %arg0 {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1x1xi1, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

// A whole-row store overlaps the singleton updates but cannot join their
// promoted group. A final block commit could overwrite that store's changes,
// so promotion must be refused.

// CHECK-LABEL: func.func @reject_overlapping_observer
// CHECK-NOT:     iter_args
func.func @reject_overlapping_observer(%arg0: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<3x256xi1, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  %all = ave.hir.pge <ALL> : vector<256xi1>
  scf.for %i = %c0 to %c16 step %c1 {
    %dst = memref.subview %buf[0, %i] [1, 1] [1, 1] : memref<3x256xi1, #hivm.address_space<ub>> to memref<1x1xi1, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %dst[%c0, %c0], %mask, %arg0 {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1x1xi1, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
    %row = memref.subview %buf[0, 0] [1, 256] [1, 1] : memref<3x256xi1, #hivm.address_space<ub>> to memref<256xi1, strided<[1]>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %row[%c0], %all, %arg0 : memref<256xi1, strided<[1]>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

// CHECK-LABEL: func.func @promote_inside_guard
// CHECK:         scf.for
// CHECK:           scf.if
// CHECK:             ave.hir.vload <NORM>
// CHECK:             scf.for {{.*}} iter_args({{.*}}) -> (vector<256xi1>)
// CHECK:               ave.hir.preg.psel
// CHECK:             ave.hir.masked_store <NORM_B8>
func.func @promote_inside_guard(%arg0: vector<256xi1>, %arg1: i1) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<3x256xi1, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %row = %c0 to %c3 step %c1 {
    scf.if %arg1 {
      scf.for %col = %c0 to %c16 step %c1 {
        %dst = memref.subview %buf[%row, %col] [1, 1] [1, 1] : memref<3x256xi1, #hivm.address_space<ub>> to memref<1x1xi1, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>
        ave.hir.masked_store <NORM_B8> %dst[%c0, %c0], %mask, %arg0 {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1x1xi1, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
      }
    }
  }
  return
}

// Exercise rank reduction and slicing strides together. Equal source strides
// make either unit-dimension reduction equivalent: the subview offset adds i
// and the local index adds 2*i. Check the generated coefficient 3 explicitly;
// the only runtime index is zero, keeping the singleton access in bounds.
// CHECK-LABEL: func.func @promote_local_index_rank_reduced
// CHECK: %[[SEED:.*]] = ave.hir.vload <NORM>
// CHECK: scf.for %[[IV:.*]] = {{.*}} iter_args({{.*}} = %[[SEED]])
// CHECK: %[[SCALE:.*]] = arith.constant 3 : index
// CHECK: %[[TERM:.*]] = arith.muli %[[IV]], %[[SCALE]] : index
// CHECK: %[[LANE:.*]] = arith.addi %[[TERM]], {{.*}} : index
// CHECK: ave.hir.plt %[[LANE]]
// CHECK-NOT: ave.hir.vload
// CHECK: ave.hir.preg.psel <b8>
// CHECK: scf.yield
// CHECK: ave.hir.masked_store <NORM_B8>
func.func @promote_local_index_rank_reduced(%value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %buf = memref.alloc() : memref<1x256xi1, strided<[1, 1]>, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %i = %c0 to %c1 step %c1 {
    %dst = memref.subview %buf[0, %i] [1, 1] [2, 2] : memref<1x256xi1, strided<[1, 1]>, #hivm.address_space<ub>> to memref<1xi1, strided<[2], offset: ?>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %dst[%i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[2], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

// The root begins at bit 259. The selected bit is 513: block [512, 768),
// lane one.
// Both its load and its commit are wholly inside the root storage span.
// CHECK-LABEL: func.func @promote_unaligned_root_offset
// CHECK: %[[LANE:c1]] = arith.constant 1 : index
// CHECK: %[[VIEW:.*]] = memref.reinterpret_cast {{.*}} to offset: [0], sizes: [1283], strides: [1]
// CHECK: %[[BYTE:c64]] = arith.constant 64 : index
// CHECK: %[[SEED:.*]] = ave.hir.vload <NORM> %[[VIEW]][%[[BYTE]]]
// CHECK: %[[RESULT:.*]] = scf.for {{.*}} iter_args({{.*}} = %[[SEED]])
// CHECK-NOT: ave.hir.vload
// CHECK-NOT: ave.hir.masked_store
// CHECK: ave.hir.plt %[[LANE]]
// CHECK: ave.hir.preg.psel <b8>
// CHECK: scf.yield
// CHECK: ave.hir.masked_store <NORM_B8> %[[VIEW]][%[[BYTE]]], {{.*}}, %[[RESULT]]
func.func @promote_unaligned_root_offset(%buf: memref<1024xi1, strided<[1], offset: 259>, #hivm.address_space<ub>>, %value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c254 = arith.constant 254 : index
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %col = %c0 to %c16 step %c1 {
    %dst = memref.subview %buf[%c254] [1] [1] : memref<1024xi1, strided<[1], offset: 259>, #hivm.address_space<ub>> to memref<1xi1, strided<[1], offset: ?>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %dst[%c0], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

// The containing block begins before the root; backing storage is not proven.
// CHECK-LABEL: func.func @reject_root_prefix_block
// CHECK: scf.for
// CHECK-NOT: iter_args
// CHECK-NOT: ave.hir.vload <NORM>
// CHECK: ave.hir.masked_store <NORM_B8>
func.func @reject_root_prefix_block(%buf: memref<256xi1, strided<[1], offset: 3>, #hivm.address_space<ub>>, %value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %col = %c0 to %c16 step %c1 {
    %dst = memref.subview %buf[%col] [1] [1] : memref<256xi1, strided<[1], offset: 3>, #hivm.address_space<ub>> to memref<1xi1, strided<[1], offset: ?>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %dst[%c0], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

// The varying lane crosses a physical block boundary.
// CHECK-LABEL: func.func @reject_offset_block_crossing
// CHECK: scf.for
// CHECK-NOT: iter_args
// CHECK-NOT: ave.hir.vload <NORM>
// CHECK: ave.hir.masked_store <NORM_B8>
func.func @reject_offset_block_crossing(%buf: memref<1024xi1, strided<[1], offset: 256>, #hivm.address_space<ub>>, %value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %lb = arith.constant 255 : index
  %ub = arith.constant 257 : index
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %col = %lb to %ub step %c1 {
    %dst = memref.subview %buf[%col] [1] [1] : memref<1024xi1, strided<[1], offset: 256>, #hivm.address_space<ub>> to memref<1xi1, strided<[1], offset: ?>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %dst[%c0], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

// Adjacent in-block range must promote.
// CHECK-LABEL: func.func @promote_offset_block_edge
// CHECK: %[[SEED:.*]] = ave.hir.vload <NORM>
// CHECK: scf.for {{.*}} iter_args({{.*}} = %[[SEED]])
// CHECK: ave.hir.preg.psel
// CHECK: ave.hir.masked_store
func.func @promote_offset_block_edge(%buf: memref<1024xi1, strided<[1], offset: 256>, #hivm.address_space<ub>>, %value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %lb = arith.constant 254 : index
  %ub = arith.constant 256 : index
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %col = %lb to %ub step %c1 {
    %dst = memref.subview %buf[%col] [1] [1] : memref<1024xi1, strided<[1], offset: 256>, #hivm.address_space<ub>> to memref<1xi1, strided<[1], offset: ?>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %dst[%c0], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

// Full blocks must fit in storage, both for nonzero and zero root offsets.
// CHECK-LABEL: func.func @reject_root_suffix_block
// CHECK-NOT: ave.hir.vload
// CHECK: scf.for
// CHECK-NOT: iter_args
// CHECK-NOT: ave.hir.vload
// CHECK: ave.hir.masked_store <NORM_B8>
// CHECK-NOT: ave.hir.vload
// CHECK: scf.for
// CHECK-NOT: iter_args
// CHECK-NOT: ave.hir.vload
// CHECK: ave.hir.masked_store <NORM_B8>
// CHECK-NOT: ave.hir.vload
// CHECK: return
func.func @reject_root_suffix_block(%short: memref<1xi1, #hivm.address_space<ub>>, %buf: memref<256xi1, strided<[1], offset: 259>, #hivm.address_space<ub>>, %value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %c253 = arith.constant 253 : index
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %col = %c0 to %c16 step %c1 {
    %dst = memref.subview %buf[%c253] [1] [1] : memref<256xi1, strided<[1], offset: 259>, #hivm.address_space<ub>> to memref<1xi1, strided<[1], offset: ?>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %dst[%c0], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  scf.for %repeat = %c0 to %c16 step %c1 {
    ave.hir.masked_store <NORM_B8> %short[%c0], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

// A valid injective layout collects a,b in the direct access and b,a through
// subview offsets/local indices. The outer loop keeps local index a in bounds;
// the guard limits promotion to the inner loop.
// CHECK-LABEL: func.func @promote_reordered_terms
// CHECK: %[[SEED:.*]] = ave.hir.vload <NORM>
// CHECK: %[[RESULT:.*]] = scf.for {{.*}} iter_args(%[[BLOCK:.*]] = %[[SEED]])
// CHECK-NOT: ave.hir.vload
// CHECK: %[[FIRST:.*]] = ave.hir.preg.psel <b8> {{.*}}, %[[BLOCK]],
// CHECK: %[[SECOND:.*]] = ave.hir.preg.psel <b8> {{.*}}, %[[FIRST]],
// CHECK: scf.yield %[[SECOND]]
// CHECK: ave.hir.masked_store <NORM_B8> {{.*}}, %[[RESULT]]
func.func @promote_reordered_terms(%guard: i1, %value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<2x2x256xi1, strided<[512, 256, 1]>, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %b = %c0 to %c2 step %c1 {
  scf.for %a = %c0 to %c1 step %c1 {
    scf.if %guard {
      scf.for %i = %c0 to %c16 step %c1 {
        ave.hir.masked_store <NORM_B8> %buf[%a, %b, %i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<2x2x256xi1, strided<[512, 256, 1]>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
        %dst = memref.subview %buf[0, %b, %i] [1, 1, 1] [1, 1, 1] : memref<2x2x256xi1, strided<[512, 256, 1]>, #hivm.address_space<ub>> to memref<1x1x1xi1, strided<[512, 256, 1], offset: ?>, #hivm.address_space<ub>>
        ave.hir.masked_store <NORM_B8> %dst[%a, %c0, %c0], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1x1x1xi1, strided<[512, 256, 1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
      }
    }
  }
  }
  return
}


// Combine repeated contributions 384*a + 128*a into the block term 512*a.
// CHECK-LABEL: func.func @promote_combined_terms
// CHECK: %[[SCALE:.*]] = arith.constant 64 : index
// CHECK: %[[TERM:.*]] = arith.muli %{{.*}}, %[[SCALE]] : index
// CHECK: %[[BASE:.*]] = arith.addi %[[TERM]], {{.*}} : index
// CHECK: %[[SEED:.*]] = ave.hir.vload <NORM> %[[VIEW:.*]][%[[BASE]]]
// CHECK: %[[RESULT:.*]] = scf.for {{.*}} iter_args(%[[BLOCK:.*]] = %[[SEED]])
// CHECK-NOT: ave.hir.vload
// CHECK: %[[FIRST:.*]] = ave.hir.preg.psel <b8> {{.*}}, %[[BLOCK]],
// CHECK: %[[SECOND:.*]] = ave.hir.preg.psel <b8> {{.*}}, %[[FIRST]],
// CHECK: scf.yield %[[SECOND]]
// CHECK: ave.hir.masked_store <NORM_B8> %[[VIEW]][%[[BASE]]], {{.*}}, %[[RESULT]]
func.func @promote_combined_terms(%guard: i1, %value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<3x2x128xi1, strided<[384, 128, 1]>, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %a = %c0 to %c2 step %c1 {
    scf.if %guard {
  scf.for %i = %c0 to %c16 step %c1 {
    ave.hir.masked_store <NORM_B8> %buf[%a, %a, %i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<3x2x128xi1, strided<[384, 128, 1]>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
    %dst = memref.subview %buf[%a, %a, %i] [1, 1, 1] [1, 1, 1] : memref<3x2x128xi1, strided<[384, 128, 1]>, #hivm.address_space<ub>> to memref<1x1x1xi1, strided<[384, 128, 1], offset: ?>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %dst[%c0, %c0, %c0], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1x1x1xi1, strided<[384, 128, 1], offset: ?>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
    }
  }
  return
}
