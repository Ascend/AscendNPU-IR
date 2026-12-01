// RUN: bishengir-opt %s -ave-normalize-ops -split-input-file | FileCheck %s
// RUN: bishengir-opt %s -ave-normalize-ops -convert-hivmave-to-ave-intrin \
// RUN:   -split-input-file | FileCheck %s --check-prefix=INTRIN

/// The 8-bit form of the multiplier is unusable, so byte multiplication is
/// expanded the way HFusion Normalize expands it on tensors: widen to f32,
/// multiply there, and wrap the product back into a byte. A packed byte
/// register needs four f32 registers, so the sequence runs once per byte
/// class, addressed by the two #part attributes and returned by #pp.

/// A byte multiply must never reach the intrinsic conversion.
// INTRIN-NOT: ave.hir.vmul
// INTRIN-NOT: ave.hir.vmuls
// INTRIN-NOT: intr.hivm.vmul.{{[su]}}.x"{{.*}}vector<256x{{[su]?}}i8>

/// The widening conversions predicate their 8-bit source lanes, so the shared
/// predicate must be a B8 one. An all-true B16 predicate sets only the even
/// bits and would drop every odd source byte.
// CHECK-LABEL: func.func @vmul_i8(
// CHECK-SAME:      %[[A:.*]]: vector<256xi8>, %[[B:.*]]: vector<256xi8>,
// CHECK-SAME:      %[[MASK:.*]]: vector<256xi1>
// CHECK: %[[ALL:.*]] = ave.hir.pge <ALL> : vector<256xi1>

/// Two integer widenings per operand; the float widening below splits each
/// result into two byte classes, so all four classes share them.
// CHECK: %[[AE:.*]] = ave.hir.vsitofp %[[A]], %[[ALL]] {part = #ave.vcvt_part_type<part_even>} : vector<256xi8>, vector<256xi1>, vector<128xf16>
// CHECK: %[[AO:.*]] = ave.hir.vsitofp %[[A]], %[[ALL]] {part = #ave.vcvt_part_type<part_odd>} : vector<256xi8>, vector<256xi1>, vector<128xf16>
// CHECK: %[[BE:.*]] = ave.hir.vsitofp %[[B]], %[[ALL]] {part = #ave.vcvt_part_type<part_even>}
// CHECK: %[[BO:.*]] = ave.hir.vsitofp %[[B]], %[[ALL]] {part = #ave.vcvt_part_type<part_odd>}

/// One low-byte splat for all four narrowings.
// CHECK: %[[SPLAT:.*]] = ave.hir.broadcast %{{.*}} : i32, vector<64xi1> -> vector<64xi32>

/// Byte class 4k: even source byte, then even halfword, returned to pp0.
// CHECK: %[[A0:.*]] = ave.hir.vextf %[[AE]], <part_even>, %[[ALL]] : vector<128xf16>, vector<64xf32>, vector<256xi1>
// CHECK: %[[B0:.*]] = ave.hir.vextf %[[BE]], <part_even>, %[[ALL]]
// CHECK: %[[P0:.*]] = ave.hir.vmul %[[A0]], %[[B0]], %[[ALL]] : vector<64xf32>, vector<256xi1>
// CHECK: %[[I0:.*]] = ave.hir.vfptosi %[[P0]], <truncwithoverflow>, %[[ALL]] {sat = true} : vector<64xf32>, vector<256xi1>, vector<64xi32>
// CHECK: %[[L0:.*]] = ave.hir.vand %[[I0]], %[[SPLAT]], %[[ALL]]
// CHECK: %[[C0:.*]] = ave.hir.vtrunci %[[L0]], false, %[[ALL]] {pp = #ave.vcvt_pp_type<pp0>, uni = #hivm.unsigned_mode<si2ui>} : vector<64xi32>, vector<256xi8>, vector<256xi1>

/// Byte class 4k + 1: odd source byte, even halfword, pp1.
// CHECK: %[[A1:.*]] = ave.hir.vextf %[[AO]], <part_even>, %[[ALL]]
// CHECK: %[[B1:.*]] = ave.hir.vextf %[[BO]], <part_even>, %[[ALL]]
// CHECK: ave.hir.vmul %[[A1]], %[[B1]], %[[ALL]]
// CHECK: %[[C1:.*]] = ave.hir.vtrunci %{{.*}} {pp = #ave.vcvt_pp_type<pp1>,

/// Byte class 4k + 2: even source byte, odd halfword, pp2.
// CHECK: %[[A2:.*]] = ave.hir.vextf %[[AE]], <part_odd>, %[[ALL]]
// CHECK: %[[B2:.*]] = ave.hir.vextf %[[BE]], <part_odd>, %[[ALL]]
// CHECK: ave.hir.vmul %[[A2]], %[[B2]], %[[ALL]]
// CHECK: %[[C2:.*]] = ave.hir.vtrunci %{{.*}} {pp = #ave.vcvt_pp_type<pp2>,

/// Byte class 4k + 3: odd source byte, odd halfword, pp3.
// CHECK: %[[A3:.*]] = ave.hir.vextf %[[AO]], <part_odd>, %[[ALL]]
// CHECK: %[[B3:.*]] = ave.hir.vextf %[[BO]], <part_odd>, %[[ALL]]
// CHECK: ave.hir.vmul %[[A3]], %[[B3]], %[[ALL]]
// CHECK: %[[C3:.*]] = ave.hir.vtrunci %{{.*}} {pp = #ave.vcvt_pp_type<pp3>,

/// Recombine. The first two merges stay all-true: an inactive byte of one
/// class must not clear its active neighbour from another class. The original
/// predicate applies once, at the end, which is also where the multiplier's
/// zeroing of inactive lanes is restored.
// CHECK: %[[LOW:.*]] = ave.hir.vor %[[C0]], %[[C1]], %[[ALL]] : vector<256xi8>, vector<256xi1>
// CHECK: %[[HIGH:.*]] = ave.hir.vor %[[C2]], %[[C3]], %[[ALL]]
// CHECK: %[[RES:.*]] = ave.hir.vor %[[LOW]], %[[HIGH]], %[[MASK]] : vector<256xi8>, vector<256xi1>
// CHECK: return %[[RES]]
func.func @vmul_i8(%a: vector<256xi8>, %b: vector<256xi8>,
                   %mask: vector<256xi1>) -> vector<256xi8> {
  %res = ave.hir.vmul %a, %b, %mask : vector<256xi8>, vector<256xi1>
  return %res : vector<256xi8>
}

// -----

/// The scalar converts once on the scalar side, so the vector-scalar form
/// keeps one widened operand and needs no broadcast. Signed conversion also
/// serves an unsigned scalar: byte 0xFF widens to -1.0 and the product's low
/// byte is unchanged modulo 256.
// CHECK-LABEL: func.func @vmuls_i8(
// CHECK-SAME:      %[[A:.*]]: vector<256xi8>, %[[S:.*]]: i8,
// CHECK: %[[ALL:.*]] = ave.hir.pge <ALL> : vector<256xi1>
// CHECK: ave.hir.vsitofp %[[A]], %[[ALL]] {part = #ave.vcvt_part_type<part_even>}
// CHECK: ave.hir.vsitofp %[[A]], %[[ALL]] {part = #ave.vcvt_part_type<part_odd>}
// CHECK: %[[F32:.*]] = arith.sitofp %[[S]] : i8 to f32
// CHECK-COUNT-4: ave.hir.vmuls %{{.*}}, %[[F32]], %[[ALL]] : vector<64xf32>, f32, vector<256xi1>
// CHECK-NOT: ave.hir.vmuls
// CHECK: return
func.func @vmuls_i8(%a: vector<256xi8>, %scalar: i8,
                    %mask: vector<256xi1>) -> vector<256xi8> {
  %res = ave.hir.vmuls %a, %scalar, %mask : vector<256xi8>, i8, vector<256xi1>
  return %res : vector<256xi8>
}

// -----

/// A signed byte element type reaches the signless conversions through a
/// cast, and the result casts back. One signed widening serves si8 and ui8
/// alike because the product's low byte is the same.
// CHECK-LABEL: func.func @vmul_si8(
// CHECK: %[[CA:.*]] = builtin.unrealized_conversion_cast %arg0 : vector<256xsi8> to vector<256xi8>
// CHECK: ave.hir.vsitofp %[[CA]],
// CHECK: %[[CB:.*]] = builtin.unrealized_conversion_cast %arg1 : vector<256xsi8> to vector<256xi8>
// CHECK: ave.hir.vsitofp %[[CB]],
// CHECK: %[[OUT:.*]] = builtin.unrealized_conversion_cast %{{.*}} : vector<256xi8> to vector<256xsi8>
// CHECK: return %[[OUT]]
func.func @vmul_si8(%a: vector<256xsi8>, %b: vector<256xsi8>,
                    %mask: vector<256xi1>) -> vector<256xsi8> {
  %res = ave.hir.vmul %a, %b, %mask : vector<256xsi8>, vector<256xi1>
  return %res : vector<256xsi8>
}

// -----

// CHECK-LABEL: func.func @vmul_ui8(
// CHECK: ave.hir.vsitofp
// CHECK-COUNT-4: ave.hir.vmul %{{.*}} : vector<64xf32>, vector<256xi1>
// CHECK: return
func.func @vmul_ui8(%a: vector<256xui8>, %b: vector<256xui8>,
                    %mask: vector<256xi1>) -> vector<256xui8> {
  %res = ave.hir.vmul %a, %b, %mask : vector<256xui8>, vector<256xi1>
  return %res : vector<256xui8>
}

// -----

/// The lane count of the operation is logical: the layout solver assigns the
/// packed byte layout whether the vector covers a whole register or not, so a
/// shorter vector takes the same expansion and the original predicate still
/// bounds the result.
// CHECK-LABEL: func.func @vmul_partial(
// CHECK: ave.hir.pge <ALL> : vector<256xi1>
// CHECK-COUNT-4: ave.hir.vmul %{{.*}} : vector<64xf32>, vector<256xi1>
// CHECK: ave.hir.vor %{{.*}}, %{{.*}}, %arg2 : vector<64xi8>, vector<64xi1>
// CHECK: return
func.func @vmul_partial(%a: vector<64xi8>, %b: vector<64xi8>,
                        %mask: vector<64xi1>) -> vector<64xi8> {
  %res = ave.hir.vmul %a, %b, %mask : vector<64xi8>, vector<64xi1>
  return %res : vector<64xi8>
}

// -----

/// Wider integer lanes keep their native multiplier.
// CHECK-LABEL: func.func @vmul_i16(
// CHECK-NEXT: %[[R:.*]] = ave.hir.vmul %arg0, %arg1, %arg2 : vector<128xi16>, vector<128xi1>
// CHECK-NEXT: return %[[R]]
// INTRIN-LABEL: func.func @vmul_i16(
// INTRIN: intr.hivm.vmul.s.x
func.func @vmul_i16(%a: vector<128xi16>, %b: vector<128xi16>,
                    %mask: vector<128xi1>) -> vector<128xi16> {
  %res = ave.hir.vmul %a, %b, %mask : vector<128xi16>, vector<128xi1>
  return %res : vector<128xi16>
}

// -----

/// Float lanes are untouched: the expansion only matches 8-bit integers.
// CHECK-LABEL: func.func @vmul_f32(
// CHECK-NEXT: %[[R:.*]] = ave.hir.vmul %arg0, %arg1, %arg2 : vector<64xf32>, vector<64xi1>
// CHECK-NEXT: return %[[R]]
func.func @vmul_f32(%a: vector<64xf32>, %b: vector<64xf32>,
                    %mask: vector<64xi1>) -> vector<64xf32> {
  %res = ave.hir.vmul %a, %b, %mask : vector<64xf32>, vector<64xi1>
  return %res : vector<64xf32>
}
