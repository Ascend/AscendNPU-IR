// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend960DT_968B7 \
// RUN:   --hivm-vectorize=phase=backend -normalize-vector \
// RUN:   --convert-vector-to-hivmave=enable-triton-compile=true \
// RUN:   --convert-arith-to-hivmave -analyze-vector-layout -canonicalize \
// RUN:   --ave-normalize-ops -remove-vector-layout-attr \
// RUN:   --convert-hivmave-to-ave-intrin -canonicalize --verify-each \
// RUN:   | FileCheck %s

// A sub-VL strided vector store must use the full-register scatter instead of
// the contiguous-only masked-store path. The backend compatibility phase pads
// the data and predicate to one VL before the AVE conversion runs.

module attributes {hacc.target = #hacc.target<"Ascend960DT_968B7">} {
  func.func @subvl_strided_store(
      %src: memref<4xi16, strided<[1], offset: ?>, #hivm.address_space<ub>>,
      %dst: memref<?xi16, #hivm.address_space<ub>>)
      attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0 : i16
    %col = arith.constant 1 : index
    %v = vector.transfer_read %src[%c0], %zero {in_bounds = [true]}
        : memref<4xi16, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<4xi16>
    %view = memref.reinterpret_cast %dst to offset: [%col], sizes: [4], strides: [16]
        : memref<?xi16, #hivm.address_space<ub>>
          to memref<4xi16, affine_map<(d0)[s0] -> (d0 * 16 + s0)>, #hivm.address_space<ub>>
    vector.transfer_write %v, %view[%c0] {in_bounds = [true]}
        : vector<4xi16>, memref<4xi16, affine_map<(d0)[s0] -> (d0 * 16 + s0)>, #hivm.address_space<ub>>
    return
  }

  // An explicit mask must be padded to a full predicate as well.
  func.func @masked_subvl_strided_store(
      %src: memref<4xi16, strided<[1], offset: ?>, #hivm.address_space<ub>>,
      %dst: memref<?xi16, #hivm.address_space<ub>>)
      attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0 : i16
    %col = arith.constant 1 : index
    %v = vector.transfer_read %src[%c0], %zero {in_bounds = [true]}
        : memref<4xi16, strided<[1], offset: ?>, #hivm.address_space<ub>>, vector<4xi16>
    %mask = vector.constant_mask [2] : vector<4xi1>
    %view = memref.reinterpret_cast %dst to offset: [%col], sizes: [4], strides: [16]
        : memref<?xi16, #hivm.address_space<ub>>
          to memref<4xi16, affine_map<(d0)[s0] -> (d0 * 16 + s0)>, #hivm.address_space<ub>>
    vector.transfer_write %v, %view[%c0], %mask {in_bounds = [true]}
        : vector<4xi16>, memref<4xi16, affine_map<(d0)[s0] -> (d0 * 16 + s0)>, #hivm.address_space<ub>>
    return
  }

  // Multi-dimensional sub-VL stores are lowered as well.
  func.func @rank2_subvl_strided_store(
      %src: memref<2x2xi16, strided<[2, 1], offset: ?>, #hivm.address_space<ub>>,
      %dst: memref<?xi16, #hivm.address_space<ub>>)
      attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0 : i16
    %col = arith.constant 1 : index
    %v = vector.transfer_read %src[%c0, %c0], %zero {in_bounds = [true, true]}
        : memref<2x2xi16, strided<[2, 1], offset: ?>, #hivm.address_space<ub>>, vector<2x2xi16>
    %view = memref.reinterpret_cast %dst to offset: [%col], sizes: [2, 2], strides: [16, 1]
        : memref<?xi16, #hivm.address_space<ub>>
          to memref<2x2xi16, affine_map<(d0, d1)[s0] -> (d0 * 16 + d1 + s0)>, #hivm.address_space<ub>>
    vector.transfer_write %v, %view[%c0, %c0] {in_bounds = [true, true]}
        : vector<2x2xi16>, memref<2x2xi16, affine_map<(d0, d1)[s0] -> (d0 * 16 + d1 + s0)>, #hivm.address_space<ub>>
    return
  }

  // An inner extent that is not a power of two exercises the generic
  // (non-shift) lane grouping.
  func.func @rank2_odd_subvl_strided_store(
      %src: memref<2x3xi16, strided<[3, 1], offset: ?>, #hivm.address_space<ub>>,
      %dst: memref<?xi16, #hivm.address_space<ub>>)
      attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0 : i16
    %col = arith.constant 1 : index
    %v = vector.transfer_read %src[%c0, %c0], %zero {in_bounds = [true, true]}
        : memref<2x3xi16, strided<[3, 1], offset: ?>, #hivm.address_space<ub>>, vector<2x3xi16>
    %view = memref.reinterpret_cast %dst to offset: [%col], sizes: [2, 3], strides: [16, 1]
        : memref<?xi16, #hivm.address_space<ub>>
          to memref<2x3xi16, affine_map<(d0, d1)[s0] -> (d0 * 16 + d1 + s0)>, #hivm.address_space<ub>>
    vector.transfer_write %v, %view[%c0, %c0] {in_bounds = [true, true]}
        : vector<2x3xi16>, memref<2x3xi16, affine_map<(d0, d1)[s0] -> (d0 * 16 + d1 + s0)>, #hivm.address_space<ub>>
    return
  }

  // 32-bit sub-VL stores use the same path.
  func.func @subvl_strided_store_f32(
      %dst: memref<?xf32, strided<[8], offset: ?>, #hivm.address_space<ub>>,
      %value: vector<8xf32>, %base: index)
      attributes {hivm.vector_function} {
    vector.transfer_write %value, %dst[%base] {in_bounds = [true]}
        : vector<8xf32>, memref<?xf32, strided<[8], offset: ?>, #hivm.address_space<ub>>
    return
  }

  // Full-register strided stores keep using the existing conversion path.
  func.func @full_register_strided_store(
      %dst: memref<?xf16, strided<[16]>, #hivm.address_space<ub>>,
      %value: vector<128xf16>, %base: index)
      attributes {hivm.vector_function} {
    vector.transfer_write %value, %dst[%base] {in_bounds = [true]}
        : vector<128xf16>, memref<?xf16, strided<[16]>, #hivm.address_space<ub>>
    return
  }
}

// CHECK-LABEL: func.func @subvl_strided_store
// CHECK: hivm_regbaseintrins.intr.hivm.vscatter
// CHECK-NOT: vstus
// CHECK-NOT: ave.hir.masked_store
// CHECK: return

// CHECK-LABEL: func.func @masked_subvl_strided_store
// CHECK: hivm_regbaseintrins.intr.hivm.vscatter
// CHECK-NOT: vstus
// CHECK-NOT: ave.hir.masked_store
// CHECK: return

// CHECK-LABEL: func.func @rank2_subvl_strided_store
// CHECK: hivm_regbaseintrins.intr.hivm.vscatter
// CHECK-NOT: vstus
// CHECK-NOT: ave.hir.masked_store
// CHECK: return

// CHECK-LABEL: func.func @rank2_odd_subvl_strided_store
// CHECK: hivm_regbaseintrins.intr.hivm.vscatter
// CHECK-NOT: vstus
// CHECK-NOT: ave.hir.masked_store
// CHECK: return

// CHECK-LABEL: func.func @subvl_strided_store_f32
// CHECK: hivm_regbaseintrins.intr.hivm.vscatter
// CHECK-NOT: vstus
// CHECK-NOT: ave.hir.masked_store
// CHECK: return

// CHECK-LABEL: func.func @full_register_strided_store
// CHECK: hivm_regbaseintrins.intr.hivm.vscatter
// CHECK-NOT: ave.hir.masked_store
// CHECK: return
