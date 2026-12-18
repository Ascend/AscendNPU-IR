// RUN: split-file %s %t
// RUN: bishengir-opt %t/supported.mlir -normalize-vector -cse | FileCheck %s --check-prefix=NORM
// RUN: bishengir-opt %t/supported.mlir -normalize-vector -convert-vector-to-hivmave -canonicalize -cse -convert-arith-to-hivmave | FileCheck %s --check-prefix=AVE
// RUN: bishengir-opt %t/deferred.mlir -normalize-vector -cse | FileCheck %s --check-prefix=KEEP

// NormalizeVector must lower the outer mask before creating gather operations.
// Run it directly: a preceding lower-vector-mask would hide the regression.

//--- supported.mlir
// NORM-DAG: #[[$BROADCAST_MAP:.*]] = affine_map<(d0, d1) -> (d1, 0)>
module {
  // Unwrap the B8 read and pass its 200-lane mask to the dual-index gather.
  // NORM-LABEL: func.func @b8(
  // NORM-NOT: vector.mask
  // NORM: %[[MASK_b8:.*]] = vector.constant_mask [200] : vector<256xi1>
  // NORM: vector.gather {{.*}}, %[[MASK_b8]], {{.*}} {secondary_index = {{.*}}} : {{.*}} into vector<256xi8>
  // NORM-NOT: vector.mask
  // NORM: return

  func.func @b8(%src: memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>)
      -> vector<1x256xi8> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %padding = arith.constant 0 : i8
    %mask = vector.constant_mask [200, 1] : vector<256x1xi1>
    %result = vector.mask %mask {
      vector.transfer_read %src[%c0, %c0], %padding
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>, vector<1x256xi8>
    } : vector<256x1xi1> -> vector<1x256xi8>
    return %result : vector<1x256xi8>
  }

  // Lower a masked i16 permuted read outside the wrapper, preserving its
  // 100-lane prefix in the normalized gather.
  // NORM-LABEL: func.func @b16(
  // NORM-NOT: vector.mask
  // NORM: %[[MASK_b16:.*]] = vector.constant_mask [100] : vector<128xi1>
  // NORM: %[[G_b16:.*]] = vector.gather {{.*}}, %[[MASK_b16]], {{.*}} : {{.*}} into vector<128xi16>
  // NORM-NOT: vector.mask
  // NORM: return

  func.func @b16(%src: memref<100x1xi16, strided<[16, 1]>, #hivm.address_space<ub>>)
      -> vector<1x128xi16> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %padding = arith.constant 0 : i16
    %mask = vector.constant_mask [100, 1] : vector<128x1xi1>
    %result = vector.mask %mask {
      vector.transfer_read %src[%c0, %c0], %padding
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<100x1xi16, strided<[16, 1]>, #hivm.address_space<ub>>, vector<1x128xi16>
    } : vector<128x1xi1> -> vector<1x128xi16>
    return %result : vector<1x128xi16>
  }

  // With no inner mask and no OOB accesses, padding 7 is unused. Replace it
  // with zero to implement the explicit zero outer passthru.
  // NORM-LABEL: func.func @zero_passthru(
  // NORM-NOT: vector.mask
  // NORM: %[[P_zero_passthru:.*]] = arith.constant dense<0> : vector<256xi8>
  // NORM: %[[M_zero_passthru:.*]] = vector.constant_mask [200] : vector<256xi1>
  // NORM: vector.gather {{.*}}, %[[M_zero_passthru]], %[[P_zero_passthru]] {{.*}} into vector<256xi8>
  // NORM-NOT: vector.mask
  // NORM: return
  func.func @zero_passthru(%src: memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>)
      -> vector<1x256xi8> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %padding = arith.constant 7 : i8
    %outer = vector.constant_mask [200, 1] : vector<256x1xi1>
    %passthru = arith.constant dense<0> : vector<1x256xi8>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>, vector<1x256xi8>
    } : vector<256x1xi1> -> vector<1x256xi8>
    return %result : vector<1x256xi8>
  }

  // Intersect outer [200] with inner [199]. Padding and outer passthru are
  // both zero, so a single read with mask [199] represents both fallbacks.
  // NORM-LABEL: func.func @zero_passthru_inner_mask(
  // NORM-NOT: vector.mask
  // NORM: %[[M_zero_passthru_inner_mask:.*]] = vector.constant_mask [199] : vector<256xi1>
  // NORM: vector.gather {{.*}}, %[[M_zero_passthru_inner_mask]], {{.*}} into vector<256xi8>
  // NORM-NOT: vector.mask
  // NORM: return
  func.func @zero_passthru_inner_mask(%src: memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>)
      -> vector<1x256xi8> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %padding = arith.constant 0 : i8
    %outer = vector.constant_mask [200, 1] : vector<256x1xi1>
    %inner = vector.constant_mask [199, 1] : vector<256x1xi1>
    %passthru = arith.constant dense<0> : vector<1x256xi8>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding, %inner
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>, vector<1x256xi8>
    } : vector<256x1xi1> -> vector<1x256xi8>
    return %result : vector<1x256xi8>
  }

  // Outer [199] must restrict inner [200], including the source's OOB lane
  // 199. Original runtime padding is unused in the outer-active region, so
  // replace it with zero to implement the outer passthru.
  // NORM-LABEL: func.func @outer_mask_smaller(
  // NORM-NOT: vector.mask
  // NORM: %[[P_outer_mask_smaller:.*]] = arith.constant dense<0> : vector<256xi8>
  // NORM: %[[M_outer_mask_smaller:.*]] = vector.constant_mask [199] : vector<256xi1>
  // NORM: vector.gather {{.*}}, %[[M_outer_mask_smaller]], %[[P_outer_mask_smaller]] {{.*}} into vector<256xi8>
  // NORM-NOT: vector.mask
  // NORM: return
  func.func @outer_mask_smaller(%src: memref<199x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>,
                                %padding: i8)
      -> vector<1x256xi8> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %outer = vector.constant_mask [199, 1] : vector<256x1xi1>
    %inner = vector.constant_mask [200, 1] : vector<256x1xi1>
    %passthru = arith.constant dense<0> : vector<1x256xi8>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding, %inner
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<199x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>, vector<1x256xi8>
    } : vector<256x1xi1> -> vector<1x256xi8>
    return %result : vector<1x256xi8>
  }

  // An empty inner mask makes the intersection empty. With zero padding
  // and zero outer passthru, the normalized gather mask must enable no lanes.
  // NORM-LABEL: func.func @empty_intersection(
  // NORM-NOT: vector.mask
  // NORM: %[[EMPTY:.*]] = vector.constant_mask [0] : vector<256xi1>
  // NORM: vector.gather {{.*}}, %[[EMPTY]], {{.*}}
  // NORM: return
  func.func @empty_intersection(%src: memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>) -> vector<1x256xi8> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0 : i8
    %outer = vector.constant_mask [200, 1] : vector<256x1xi1>
    %inner = vector.constant_mask [0, 0] : vector<256x1xi1>
    %pass = arith.constant dense<0> : vector<1x256xi8>
    %result = vector.mask %outer, %pass {
      vector.transfer_read %src[%c0, %c0], %zero, %inner {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>} : memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>, vector<1x256xi8>
    } : vector<256x1xi1> -> vector<1x256xi8>
    return %result : vector<1x256xi8>
  }

  // Lane 199 gets padding 7; lanes 200..255 get outer passthru 0.
  // The access mask is their intersection; selects retain both fallbacks.
  // NORM-LABEL: func.func @zero_passthru_nonzero_padding(
  // NORM-DAG: %[[PAD7:.*]] = arith.constant dense<7> : vector<256xi8>
  // NORM-DAG: %[[ZERO7:.*]] = arith.constant dense<0> : vector<256xi8>
  // NORM-DAG: %[[INNER7:.*]] = vector.constant_mask [199] : vector<256xi1>
  // NORM: %[[READ7:.*]] = vector.gather {{.*}}, %[[INNER7]], %[[ZERO7]] {secondary_index
  // NORM: %[[WITHPAD7:.*]] = arith.select %[[INNER7]], %[[READ7]], %[[PAD7]] : vector<256xi1>, vector<256xi8>
  // NORM: %[[OUTER7:.*]] = vector.constant_mask [200] : vector<256xi1>
  // NORM: arith.select %[[OUTER7]], %[[WITHPAD7]], %[[ZERO7]] : vector<256xi1>, vector<256xi8>
  // NORM-NOT: vector.mask
  // NORM: return
  // AVE-LABEL: func.func @zero_passthru_nonzero_padding(
  // AVE-NOT: arith.select
  // AVE: ave.hir.vsel
  // AVE: ave.hir.vsel
  // AVE-NOT: arith.select
  // AVE: return
  func.func @zero_passthru_nonzero_padding(%src: memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>) -> vector<1x256xi8> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %padding = arith.constant 7 : i8
    %outer = vector.constant_mask [200, 1] : vector<256x1xi1>
    %inner = vector.constant_mask [199, 1] : vector<256x1xi1>
    %passthru = arith.constant dense<0> : vector<1x256xi8>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding, %inner
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>, vector<1x256xi8>
    } : vector<256x1xi1> -> vector<1x256xi8>
    return %result : vector<1x256xi8>
  }

  // With outer [200] and inner [199], lane 199 receives the runtime i8
  // padding argument; lanes 200..255 receive zero outer passthru.
  // There is dual gather (i8 case).
  // NORM-LABEL: func.func @zero_passthru_dynamic_padding_i8(
  // NORM-DAG: %[[ZEROD:.*]] = arith.constant dense<0> : vector<256xi8>
  // NORM-DAG: %[[INNERD:.*]] = vector.constant_mask [199] : vector<256xi1>
  // NORM: %[[GD:.*]] = vector.gather {{.*}}, %[[INNERD]], %[[ZEROD]] {secondary_index
  // NORM: %[[PADD:.*]] = vector.broadcast %arg1 : i8 to vector<256xi8>
  // NORM: %[[WD:.*]] = arith.select %[[INNERD]], %[[GD]], %[[PADD]] : vector<256xi1>, vector<256xi8>
  // NORM: %[[OUTERD:.*]] = vector.constant_mask [200] : vector<256xi1>
  // NORM: arith.select %[[OUTERD]], %[[WD]], %[[ZEROD]] : vector<256xi1>, vector<256xi8>
  // NORM-NOT: vector.mask
  // NORM: return
  // AVE-LABEL: func.func @zero_passthru_dynamic_padding_i8(
  // AVE: ave.hir.scalar_broadcast %arg1
  // AVE: ave.hir.vsel
  // AVE: ave.hir.vsel
  // AVE: return
  func.func @zero_passthru_dynamic_padding_i8(%src: memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>, %padding: i8) -> vector<1x256xi8> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %outer = vector.constant_mask [200, 1] : vector<256x1xi1>
    %inner = vector.constant_mask [199, 1] : vector<256x1xi1>
    %passthru = arith.constant dense<0> : vector<1x256xi8>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding, %inner
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>, vector<1x256xi8>
    } : vector<256x1xi1> -> vector<1x256xi8>
    return %result : vector<1x256xi8>
  }

  // Identity order needs no permutation. Preserve source index 1 in the
  // normalized gather. Lane 199 gets 7; lanes 200..255 get 0.
  // NORM-LABEL: func.func @identity_nonzero_index(
  // NORM-DAG: %[[IZERO:.*]] = arith.constant dense<0> : vector<256xi8>
  // NORM-DAG: %[[IPAD:.*]] = arith.constant dense<7> : vector<256xi8>
  // NORM-DAG: %[[IONE:.*]] = arith.constant 1 : index
  // NORM-DAG: %[[IINNER:.*]] = vector.constant_mask [199] : vector<256xi1>
  // NORM: %[[IREAD:.*]] = vector.gather %arg0[%[[IONE]]] {{.*}}, %[[IINNER]], %[[IZERO]] {secondary_index
  // NORM: %[[IWITHPAD:.*]] = arith.select %[[IINNER]], %[[IREAD]], %[[IPAD]] : vector<256xi1>, vector<256xi8>
  // NORM: %[[IOUTER:.*]] = vector.constant_mask [200] : vector<256xi1>
  // NORM: %[[IRESULT:.*]] = arith.select %[[IOUTER]], %[[IWITHPAD]], %[[IZERO]] : vector<256xi1>, vector<256xi8>
  // NORM-NOT: vector.mask
  // NORM: return %[[IRESULT]]
  // AVE-LABEL: func.func @identity_nonzero_index(
  // AVE: %[[SEL:.*]] = ave.hir.vsel {{.*}} : vector<256xi1>, vector<256xi8>
  // AVE: ave.hir.vsel {{.*}}, %[[SEL]], {{.*}} : vector<256xi1>, vector<256xi8>
  // AVE: return
  func.func @identity_nonzero_index(
      %src: memref<257xi8, strided<[16]>, #hivm.address_space<ub>>)
      -> vector<256xi8> attributes {hivm.vector_function} {
    %c1 = arith.constant 1 : index
    %padding = arith.constant 7 : i8
    %outer = vector.constant_mask [200] : vector<256xi1>
    %inner = vector.constant_mask [199] : vector<256xi1>
    %passthru = arith.constant dense<0> : vector<256xi8>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c1], %padding, %inner {in_bounds = [true]}
          : memref<257xi8, strided<[16]>, #hivm.address_space<ub>>, vector<256xi8>
    } : vector<256xi1> -> vector<256xi8>
    return %result : vector<256xi8>
  }

  // d0 is projected out; the last result dimension repeats each element.
  // A single-element source supports the BRC_B32 load. Only its valid element
  // is accessed: outer [2] and inner [1] intersect at [1]. In result order,
  // inner [1, 2] and outer [2, 2] flatten to prefixes [2] and [4].
  // Result rows are [src[0, 0], src[0, 0]], [padding, padding], and [0, 0].
  // NORM-LABEL: func.func @projected_broadcast_padding(
  // NORM-DAG: %[[BZERO:.*]] = arith.constant dense<0> : vector<6xi32>
  // NORM-DAG: %[[BSCALARZERO:.*]] = arith.constant 0 : i32
  // NORM: %[[BACCESS:.*]] = vector.constant_mask [1] : vector<3xi1>
  // NORM: %[[BREAD:.*]] = vector.transfer_read %arg0[{{.*}}], %[[BSCALARZERO]], %[[BACCESS]] {{.*}}permutation_map = #[[$BROADCAST_MAP]]{{.*}} : memref<1x1xi32>, vector<3x2xi32>
  // NORM: %[[BFLAT:.*]] = vector.shape_cast %[[BREAD]] : vector<3x2xi32> to vector<6xi32>
  // NORM: %[[BPAD:.*]] = vector.broadcast %arg1 : i32 to vector<6xi32>
  // NORM: %[[BINNER:.*]] = vector.constant_mask [2] : vector<6xi1>
  // NORM: %[[BWITHPAD:.*]] = arith.select %[[BINNER]], %[[BFLAT]], %[[BPAD]] : vector<6xi1>, vector<6xi32>
  // NORM: %[[BOUTER:.*]] = vector.constant_mask [4] : vector<6xi1>
  // NORM: %[[BRESULT:.*]] = arith.select %[[BOUTER]], %[[BWITHPAD]], %[[BZERO]] : vector<6xi1>, vector<6xi32>
  // NORM: %[[BRETURN:.*]] = vector.shape_cast %[[BRESULT]] : vector<6xi32> to vector<3x2xi32>
  // NORM-NOT: vector.mask
  // NORM: return %[[BRETURN]]
  // AVE-LABEL: func.func @projected_broadcast_padding(
  // AVE: %[[BLOAD:.*]] = ave.hir.vload <BRC_B32> %arg0
  // AVE: %[[BAVEPAD:.*]] = ave.hir.scalar_broadcast %arg1 : i32 -> vector<6xi32>
  // AVE: %[[BAVINNER:.*]] = ave.hir.pge <VL2> : vector<6xi1>
  // AVE: %[[BAVEWITHPAD:.*]] = ave.hir.vsel %[[BAVINNER]], %[[BLOAD]], %[[BAVEPAD]] : vector<6xi1>, vector<6xi32>
  // AVE: %[[BAVEOUTER:.*]] = ave.hir.pge <VL4> : vector<6xi1>
  // AVE: ave.hir.vsel %[[BAVEOUTER]], %[[BAVEWITHPAD]], {{.*}} : vector<6xi1>, vector<6xi32>
  // AVE-NOT: arith.select
  // AVE-NOT: vector.mask
  // AVE: return
  func.func @projected_broadcast_padding(%src: memref<1x1xi32>, %padding: i32)
      -> vector<3x2xi32> {
    %c0 = arith.constant 0 : index
    %outer = vector.constant_mask [2] : vector<3xi1>
    %inner = vector.constant_mask [1] : vector<3xi1>
    %passthru = arith.constant dense<0> : vector<3x2xi32>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding, %inner
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, 0)>}
          : memref<1x1xi32>, vector<3x2xi32>
    } : vector<3xi1> -> vector<3x2xi32>
    return %result : vector<3x2xi32>
  }

  // An empty inner mask stays empty across a non-unit broadcast: do not
  // construct invalid bounds [0, 2]. The outer result mask is [2, 2], so
  // rows are [7, 7], [7, 7], and [0, 0]. AVE conversion removes the read.
  // NORM-LABEL: func.func @projected_broadcast_empty_inner(
  // NORM-DAG: %[[BEZERO:.*]] = arith.constant dense<0> : vector<6xi32>
  // NORM-DAG: %[[BEPAD:.*]] = arith.constant dense<7> : vector<6xi32>
  // NORM-DAG: %[[BESCALARZERO:.*]] = arith.constant 0 : i32
  // NORM: %[[BEACCESS:.*]] = vector.constant_mask [0] : vector<3xi1>
  // NORM: %[[BEREAD:.*]] = vector.transfer_read %arg0[{{.*}}], %[[BESCALARZERO]], %[[BEACCESS]] {{.*}}permutation_map = #[[$BROADCAST_MAP]]{{.*}} : memref<1x1xi32>, vector<3x2xi32>
  // NORM: %[[BEFLAT:.*]] = vector.shape_cast %[[BEREAD]] : vector<3x2xi32> to vector<6xi32>
  // NORM: %[[BEINNER:.*]] = vector.constant_mask [0] : vector<6xi1>
  // NORM: %[[BEWITHPAD:.*]] = arith.select %[[BEINNER]], %[[BEFLAT]], %[[BEPAD]] : vector<6xi1>, vector<6xi32>
  // NORM: %[[BEOUTER:.*]] = vector.constant_mask [4] : vector<6xi1>
  // NORM: %[[BERESULT:.*]] = arith.select %[[BEOUTER]], %[[BEWITHPAD]], %[[BEZERO]] : vector<6xi1>, vector<6xi32>
  // NORM: %[[BERETURN:.*]] = vector.shape_cast %[[BERESULT]] : vector<6xi32> to vector<3x2xi32>
  // NORM-NOT: vector.mask
  // NORM: return %[[BERETURN]]
  // AVE-LABEL: func.func @projected_broadcast_empty_inner(
  // AVE-NOT: ave.hir.vload
  // AVE-NOT: vector.transfer_read
  // AVE-NOT: vector.mask
  // AVE-NOT: arith.select
  // AVE: return
  func.func @projected_broadcast_empty_inner(%src: memref<1x1xi32>)
      -> vector<3x2xi32> {
    %c0 = arith.constant 0 : index
    %padding = arith.constant 7 : i32
    %outer = vector.constant_mask [2] : vector<3xi1>
    %inner = vector.constant_mask [0] : vector<3xi1>
    %passthru = arith.constant dense<0> : vector<3x2xi32>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding, %inner
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, 0)>}
          : memref<1x1xi32>, vector<3x2xi32>
    } : vector<3xi1> -> vector<3x2xi32>
    return %result : vector<3x2xi32>
  }

  // No inner mask: padding is unused, but the nonzero outer passthru still
  // needs a select. Keep the gather's own passthru zero.
  // NORM-LABEL: func.func @nonzero_passthru_no_inner(
  // NORM-DAG: %[[NINE:.*]] = arith.constant dense<9> : vector<256xi8>
  // NORM-DAG: %[[ZERO:.*]] = arith.constant dense<0> : vector<256xi8>
  // NORM-DAG: %[[OUTER:.*]] = vector.constant_mask [200] : vector<256xi1>
  // NORM-NOT: vector.mask
  // NORM: %[[READ:.*]] = vector.gather {{.*}}, %[[OUTER]], %[[ZERO]] {secondary_index
  // NORM: arith.select %[[OUTER]], %[[READ]], %[[NINE]] : vector<256xi1>, vector<256xi8>
  // NORM-NOT: arith.select
  // NORM: return
  // AVE-LABEL: func.func @nonzero_passthru_no_inner(
  // AVE-NOT: vector.mask
  // AVE-NOT: vector.gather
  // AVE: ave.hir.vsel
  // AVE-NOT: arith.select
  // AVE: return
  func.func @nonzero_passthru_no_inner(
      %src: memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>,
      %padding: i8) -> vector<1x256xi8> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %outer = vector.constant_mask [200, 1] : vector<256x1xi1>
    %passthru = arith.constant dense<9> : vector<1x256xi8>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>, vector<1x256xi8>
    } : vector<256x1xi1> -> vector<1x256xi8>
    return %result : vector<1x256xi8>
  }

  // Zero inner padding needs no padding select. The outer select must still
  // restore the runtime passthru in lanes 100..127, while lane 99 stays zero.
  // NORM-LABEL: func.func @runtime_passthru_zero_padding(
  // NORM-DAG: %[[ZERO16:.*]] = arith.constant dense<0> : vector<128xi16>
  // NORM-DAG: %[[INNER16:.*]] = vector.constant_mask [99] : vector<128xi1>
  // NORM: %[[READ16:.*]] = vector.gather {{.*}}, %[[INNER16]], %[[ZERO16]] : {{.*}} into vector<128xi16>
  // NORM: %[[OUTER16:.*]] = vector.constant_mask [100] : vector<128xi1>
  // NORM: %[[PASS16:.*]] = vector.shape_cast %arg1 : vector<1x128xi16> to vector<128xi16>
  // NORM: arith.select %[[OUTER16]], %[[READ16]], %[[PASS16]] : vector<128xi1>, vector<128xi16>
  // NORM-NOT: arith.select
  // NORM-NOT: vector.mask
  // NORM: return
  // AVE-LABEL: func.func @runtime_passthru_zero_padding(
  // AVE: ave.hir.vsel {{.*}}, {{.*}}, %{{.*}} : vector<128xi1>, vector<128xi16>
  // AVE-NOT: arith.select
  // AVE: return
  func.func @runtime_passthru_zero_padding(
      %src: memref<100x1xi16, strided<[16, 1]>, #hivm.address_space<ub>>,
      %passthru: vector<1x128xi16>) -> vector<1x128xi16>
      attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %padding = arith.constant 0 : i16
    %outer = vector.constant_mask [100, 1] : vector<128x1xi1>
    %inner = vector.constant_mask [99, 1] : vector<128x1xi1>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding, %inner
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<100x1xi16, strided<[16, 1]>, #hivm.address_space<ub>>, vector<1x128xi16>
    } : vector<128x1xi1> -> vector<1x128xi16>
    return %result : vector<1x128xi16>
  }

  // Independent dynamic fallbacks: lane 49 gets scalar padding, whereas
  // lanes 50..63 get the corresponding elements of the passthru vector.
  // NORM-LABEL: func.func @runtime_passthru_and_padding(
  // NORM-DAG: %[[FZERO:.*]] = arith.constant dense<0.000000e+00> : vector<64xf32>
  // NORM-DAG: %[[FINNER:.*]] = vector.constant_mask [49] : vector<64xi1>
  // NORM: %[[FREAD:.*]] = vector.gather {{.*}}, %[[FINNER]], %[[FZERO]] : {{.*}} into vector<64xf32>
  // NORM: %[[FPAD:.*]] = vector.broadcast %arg1 : f32 to vector<64xf32>
  // NORM: %[[FWITHPAD:.*]] = arith.select %[[FINNER]], %[[FREAD]], %[[FPAD]] : vector<64xi1>, vector<64xf32>
  // NORM: %[[FOUTER:.*]] = vector.constant_mask [50] : vector<64xi1>
  // NORM: %[[FPASS:.*]] = vector.shape_cast %arg2 : vector<1x64xf32> to vector<64xf32>
  // NORM: %[[FRESULT:.*]] = arith.select %[[FOUTER]], %[[FWITHPAD]], %[[FPASS]] : vector<64xi1>, vector<64xf32>
  // NORM: %[[FRETURN:.*]] = vector.shape_cast %[[FRESULT]] : vector<64xf32> to vector<1x64xf32>
  // NORM-NOT: vector.mask
  // NORM: return %[[FRETURN]]
  // AVE-LABEL: func.func @runtime_passthru_and_padding(
  // AVE: %[[PAD:.*]] = ave.hir.scalar_broadcast %arg1 : f32 -> vector<64xf32>
  // AVE: %[[WITHPAD:.*]] = ave.hir.vsel {{.*}}, %[[PAD]] : vector<64xi1>, vector<64xf32>
  // AVE: ave.hir.vsel {{.*}}, %[[WITHPAD]], {{.*}} : vector<64xi1>, vector<64xf32>
  // AVE-NOT: arith.select
  // AVE: return
  func.func @runtime_passthru_and_padding(
      %src: memref<50x1xf32, strided<[16, 1]>, #hivm.address_space<ub>>,
      %padding: f32, %passthru: vector<1x64xf32>) -> vector<1x64xf32>
      attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %outer = vector.constant_mask [50, 1] : vector<64x1xi1>
    %inner = vector.constant_mask [49, 1] : vector<64x1xi1>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding, %inner
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<50x1xf32, strided<[16, 1]>, #hivm.address_space<ub>>, vector<1x64xf32>
    } : vector<64x1xi1> -> vector<1x64xf32>
    return %result : vector<1x64xf32>
  }

  // The source mask selects one row; broadcasting repeats it over both
  // columns. The passthru is already in result order and is only flattened.
  // NORM-LABEL: func.func @broadcast_passthru(
  // NORM: %[[BMASK:.*]] = vector.constant_mask [2] : vector<6xi1>
  // NORM: %[[BPASS:.*]] = vector.shape_cast %arg1 : vector<3x2xi32> to vector<6xi32>
  // NORM: arith.select %[[BMASK]], {{.*}}, %[[BPASS]] : vector<6xi1>, vector<6xi32>
  // NORM-NOT: vector.mask
  // NORM: return
  // AVE-LABEL: func.func @broadcast_passthru(
  // AVE: ave.hir.vsel
  // AVE-NOT: arith.select
  // AVE: return
  func.func @broadcast_passthru(%src: memref<1x1xi32>,
                                %passthru: vector<3x2xi32>) -> vector<3x2xi32> {
    %c0 = arith.constant 0 : index
    %padding = arith.constant 0 : i32
    %outer = vector.constant_mask [1] : vector<3xi1>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, 0)>}
          : memref<1x1xi32>, vector<3x2xi32>
    } : vector<3xi1> -> vector<3x2xi32>
    return %result : vector<3x2xi32>
  }
}

//--- deferred.mlir
module {
  // Only the first two source rows may be read before broadcasting each bit.
  // KEEP-LABEL: func.func @masked_i1_broadcast(
  // KEEP-DAG: %[[FALSE:.*]] = arith.constant false
  // KEEP-DAG: %[[ROWS:.*]] = vector.constant_mask [2] : vector<4xi1>
  // KEEP-NOT: vector.mask
  // KEEP: vector.transfer_read %arg0[{{.*}}], %[[FALSE]], %[[ROWS]] {{.*}} : memref<4xi1>, vector<4x1xi1>
  func.func @masked_i1_broadcast(%src: memref<4xi1>) -> vector<4x2xi1> {
    %c0 = arith.constant 0 : index
    %false = arith.constant false
    %outer = vector.constant_mask [2] : vector<4xi1>
    %passthru = arith.constant dense<false> : vector<4x2xi1>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0], %false
          {in_bounds = [true, true], permutation_map = affine_map<(d0) -> (d0, 0)>}
          : memref<4xi1>, vector<4x2xi1>
    } : vector<4xi1> -> vector<4x2xi1>
    return %result : vector<4x2xi1>
  }

  // Lane 199 is outer-active but inner-inactive, so it needs padding 7.
  // With no outer passthru, preserve that padding in the resulting gather.
  // KEEP-LABEL: func.func @nonzero_padding(
  // KEEP: %[[P:.*]] = arith.constant dense<7> : vector<256xi8>
  // KEEP: %[[M:.*]] = vector.constant_mask [199] : vector<256xi1>
  // KEEP: vector.gather {{.*}}, %[[M]], %[[P]] {secondary_index = {{.*}}}
  // KEEP-NOT: vector.mask
  // KEEP: return
  func.func @nonzero_padding(%src: memref<200x1xi8, strided<[16, 1]>>)
      -> vector<1x256xi8> {
    %c0 = arith.constant 0 : index
    %padding = arith.constant 7 : i8
    %mask = vector.constant_mask [200, 1] : vector<256x1xi1>
    %inner = vector.constant_mask [199, 1] : vector<256x1xi1>
    %result = vector.mask %mask {
      vector.transfer_read %src[%c0, %c0], %padding, %inner
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<200x1xi8, strided<[16, 1]>>, vector<1x256xi8>
    } : vector<256x1xi1> -> vector<1x256xi8>
    return %result : vector<1x256xi8>
  }

  // Selection masks must follow result order, not source order. For the
  // transpose, inner [3, 2] becomes [2, 3] and outer [2, 4] becomes [4, 2].
  // These rectangles have holes when flattened; do not replace them.
  // KEEP-LABEL: func.func @padding_mask_permutation(
  // KEEP-DAG: %[[PMZERO:.*]] = arith.constant dense<0> : vector<16xi16>
  // KEEP-DAG: %[[ACCESS:.*]] = vector.constant_mask [2, 2] : vector<4x4xi1>
  // KEEP-NOT: vector.mask
  // KEEP-NOT: vector.gather
  // KEEP: %[[PMREAD:.*]] = vector.transfer_read {{.*}}, %[[ACCESS]] {{.*}}
  // KEEP: %[[PMFLAT:.*]] = vector.shape_cast %[[PMREAD]] : vector<4x4xi16> to vector<16xi16>
  // KEEP: %[[PMPAD:.*]] = vector.broadcast %arg1 : i16 to vector<16xi16>
  // KEEP: %[[PMI:.*]] = vector.constant_mask [2, 3] : vector<4x4xi1>
  // KEEP: %[[PMIF:.*]] = vector.shape_cast %[[PMI]] : vector<4x4xi1> to vector<16xi1>
  // KEEP: %[[PMW:.*]] = arith.select %[[PMIF]], %[[PMFLAT]], %[[PMPAD]] : vector<16xi1>, vector<16xi16>
  // KEEP: %[[PMO:.*]] = vector.constant_mask [4, 2] : vector<4x4xi1>
  // KEEP: %[[PMOF:.*]] = vector.shape_cast %[[PMO]] : vector<4x4xi1> to vector<16xi1>
  // KEEP: arith.select %[[PMOF]], %[[PMW]], %[[PMZERO]] : vector<16xi1>, vector<16xi16>
  // KEEP-NOT: vector.mask
  // KEEP: return
  func.func @padding_mask_permutation(%src: memref<4x4xi16, strided<[8, 1]>>,
                                     %padding: i16) -> vector<4x4xi16> {
    %c0 = arith.constant 0 : index
    %outer = vector.constant_mask [2, 4] : vector<4x4xi1>
    %inner = vector.constant_mask [3, 2] : vector<4x4xi1>
    %passthru = arith.constant dense<0> : vector<4x4xi16>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding, %inner
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<4x4xi16, strided<[8, 1]>>, vector<4x4xi16>
    } : vector<4x4xi1> -> vector<4x4xi16>
    return %result : vector<4x4xi16>
  }

  // createResultMask does not handle runtime masks yet. Preserve the
  // wrapper and its passthru
  // KEEP-LABEL: func.func @outer_passthru(
  // KEEP-NOT: vector.gather
  // KEEP: %[[R:.*]] = vector.mask %arg1, %arg2 { vector.transfer_read {{.*}} }
  // KEEP-NOT: vector.gather
  // KEEP: return %[[R]]
  func.func @outer_passthru(%src: memref<200x1xi8, strided<[16, 1]>>,
                           %outer: vector<256x1xi1>, %passthru: vector<1x256xi8>)
      -> vector<1x256xi8> {
    %c0 = arith.constant 0 : index
    %padding = arith.constant 0 : i8
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<200x1xi8, strided<[16, 1]>>, vector<1x256xi8>
    } : vector<256x1xi1> -> vector<1x256xi8>
    return %result : vector<1x256xi8>
  }

  // Neither runtime predicate has recoverable constant bounds. Retain
  // both masks inside the wrapper and preserve the original padding 7.
  // KEEP-LABEL: func.func @inner_mask_nonzero_padding(
  // KEEP: %[[PAD:.*]] = arith.constant 7 : i8
  // KEEP-NOT: vector.gather
  // KEEP: %[[R:.*]] = vector.mask %arg1 { vector.transfer_read {{.*}}, %[[PAD]], %arg2 {{.*}} }
  // KEEP-NOT: vector.gather
  // KEEP: return %[[R]]
  func.func @inner_mask_nonzero_padding(%src: memref<200x1xi8, strided<[16, 1]>>,
                                       %outer: vector<256x1xi1>, %inner: vector<256x1xi1>)
      -> vector<1x256xi8> {
    %c0 = arith.constant 0 : index
    %padding = arith.constant 7 : i8
    %result = vector.mask %outer {
      vector.transfer_read %src[%c0, %c0], %padding, %inner
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<200x1xi8, strided<[16, 1]>>, vector<1x256xi8>
    } : vector<256x1xi1> -> vector<1x256xi8>
    return %result : vector<1x256xi8>
  }

  // Outer [201] enables one element beyond the 200-element source. That
  // element must receive read padding. Zero outer passthru does not make this
  // access in-bounds: keep the wrapper rather than emit an unsafe gather.
  // KEEP-LABEL: func.func @zero_passthru_oob_read(
  // KEEP-NOT: vector.gather
  // KEEP: %[[R:.*]] = vector.mask {{.*}} { vector.transfer_read {{.*}}in_bounds = [true, false]{{.*}} }
  // KEEP-NOT: vector.gather
  // KEEP: return %[[R]]
  func.func @zero_passthru_oob_read(%src: memref<200x1xi8, strided<[16, 1]>>)
      -> vector<1x256xi8> {
    %c0 = arith.constant 0 : index
    %padding = arith.constant 0 : i8
    %outer = vector.constant_mask [201, 1] : vector<256x1xi1>
    %passthru = arith.constant dense<0> : vector<1x256xi8>
    %result = vector.mask %outer, %passthru {
      vector.transfer_read %src[%c0, %c0], %padding
          {in_bounds = [true, false], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<200x1xi8, strided<[16, 1]>>, vector<1x256xi8>
    } : vector<256x1xi1> -> vector<1x256xi8>
    return %result : vector<1x256xi8>
  }

}
