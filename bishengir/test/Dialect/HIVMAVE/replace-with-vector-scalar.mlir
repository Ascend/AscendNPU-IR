// RUN: bishengir-opt -ave-replace-with-vector-scalar %s -split-input-file | FileCheck %s
// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9579 -ave-replace-with-vector-scalar -convert-hivmave-to-ave-intrin %s -split-input-file | FileCheck %s --check-prefix=INTR

// Test that a vector-vector op with a broadcast scalar operand is folded into
// its vector-scalar variant for the supported element types.

// -----

// CHECK-LABEL: @fold_vmax_f16
func.func @fold_vmax_f16(%vec : vector<64xf16>, %mask : vector<64xi1>) -> vector<64xf16> {
  %cst = arith.constant 2.000000e+00 : f16
  %bcast = ave.hir.scalar_broadcast %cst : f16 -> vector<64xf16>
  %res = ave.hir.vmax %vec, %bcast, %mask : vector<64xf16>, vector<64xi1>
  // CHECK-NOT: ave.hir.scalar_broadcast
  // CHECK: ave.hir.vmaxs %{{.+}}, %{{.+}}, %{{.+}} : vector<64xf16>, f16, vector<64xi1>
  func.return %res : vector<64xf16>
}

// -----

// CHECK-LABEL: @fold_vmin_f16
func.func @fold_vmin_f16(%vec : vector<64xf16>, %mask : vector<64xi1>) -> vector<64xf16> {
  %cst = arith.constant 2.000000e+00 : f16
  %bcast = ave.hir.scalar_broadcast %cst : f16 -> vector<64xf16>
  %res = ave.hir.vmin %vec, %bcast, %mask : vector<64xf16>, vector<64xi1>
  // CHECK-NOT: ave.hir.scalar_broadcast
  // CHECK: ave.hir.vmins %{{.+}}, %{{.+}}, %{{.+}} : vector<64xf16>, f16, vector<64xi1>
  func.return %res : vector<64xf16>
}

// -----

// A masked BF16 broadcast with the consumer's mask also folds to scalar form.
// CHECK-LABEL: @fold_vmax_bf16_masked_broadcast
func.func @fold_vmax_bf16_masked_broadcast(%vec : vector<128xbf16>, %scalar : bf16, %mask : vector<128xi1>) -> vector<128xbf16> {
  %bcast = ave.hir.broadcast %scalar, %mask : bf16, vector<128xi1> -> vector<128xbf16>
  %res = ave.hir.vmax %vec, %bcast, %mask : vector<128xbf16>, vector<128xi1>
  // CHECK-NOT: ave.hir.broadcast
  // CHECK: ave.hir.vmaxs %{{.+}}, %{{.+}}, %{{.+}} : vector<128xbf16>, bf16, vector<128xi1>
  func.return %res : vector<128xbf16>
}

// -----

// CHECK-LABEL: @fold_vmin_bf16_masked_broadcast
func.func @fold_vmin_bf16_masked_broadcast(%vec : vector<128xbf16>, %scalar : bf16, %mask : vector<128xi1>) -> vector<128xbf16> {
  %bcast = ave.hir.broadcast %scalar, %mask : bf16, vector<128xi1> -> vector<128xbf16>
  %res = ave.hir.vmin %vec, %bcast, %mask : vector<128xbf16>, vector<128xi1>
  // CHECK-NOT: ave.hir.broadcast
  // CHECK: ave.hir.vmins %{{.+}}, %{{.+}}, %{{.+}} : vector<128xbf16>, bf16, vector<128xi1>
  func.return %res : vector<128xbf16>
}

// -----

// A non-broadcast BF16 RHS must remain a vector-vector operation.
// CHECK-LABEL: @no_fold_vmax_bf16_non_broadcast
func.func @no_fold_vmax_bf16_non_broadcast(%vec : vector<128xbf16>, %rhs : vector<128xbf16>, %mask : vector<128xi1>) -> vector<128xbf16> {
  %res = ave.hir.vmax %vec, %rhs, %mask : vector<128xbf16>, vector<128xi1>
  // CHECK: ave.hir.vmax %{{.+}}, %{{.+}}, %{{.+}} : vector<128xbf16>, vector<128xi1>
  // CHECK-NOT: ave.hir.vmaxs
  func.return %res : vector<128xbf16>
}

// -----

// CHECK-LABEL: @no_fold_vmin_bf16_non_broadcast
func.func @no_fold_vmin_bf16_non_broadcast(%vec : vector<128xbf16>, %rhs : vector<128xbf16>, %mask : vector<128xi1>) -> vector<128xbf16> {
  %res = ave.hir.vmin %vec, %rhs, %mask : vector<128xbf16>, vector<128xi1>
  // CHECK: ave.hir.vmin %{{.+}}, %{{.+}}, %{{.+}} : vector<128xbf16>, vector<128xi1>
  // CHECK-NOT: ave.hir.vmins
  func.return %res : vector<128xbf16>
}

// -----

// BF16 max/min vector-scalar variants are supported.
// CHECK-LABEL: @fold_vmax_bf16
func.func @fold_vmax_bf16(%vec : vector<64xbf16>, %mask : vector<64xi1>) -> vector<64xbf16> {
  %cst = arith.constant 2.000000e+00 : bf16
  %bcast = ave.hir.scalar_broadcast %cst : bf16 -> vector<64xbf16>
  %res = ave.hir.vmax %vec, %bcast, %mask : vector<64xbf16>, vector<64xi1>
  // CHECK-NOT: ave.hir.scalar_broadcast
  // CHECK: ave.hir.vmaxs %{{.+}}, %{{.+}}, %{{.+}} : vector<64xbf16>, bf16, vector<64xi1>
  func.return %res : vector<64xbf16>
}

// -----

// CHECK-LABEL: @fold_vmin_bf16
func.func @fold_vmin_bf16(%vec : vector<64xbf16>, %mask : vector<64xi1>) -> vector<64xbf16> {
  %cst = arith.constant 2.000000e+00 : bf16
  %bcast = ave.hir.scalar_broadcast %cst : bf16 -> vector<64xbf16>
  %res = ave.hir.vmin %vec, %bcast, %mask : vector<64xbf16>, vector<64xi1>
  // CHECK-NOT: ave.hir.scalar_broadcast
  // CHECK: ave.hir.vmins %{{.+}}, %{{.+}}, %{{.+}} : vector<64xbf16>, bf16, vector<64xi1>
  func.return %res : vector<64xbf16>
}

// -----

// CHECK-LABEL: @fold_vmul_f16
func.func @fold_vmul_f16(%vec : vector<64xf16>, %mask : vector<64xi1>) -> vector<64xf16> {
  %cst = arith.constant 2.000000e+00 : f16
  %bcast = ave.hir.scalar_broadcast %cst : f16 -> vector<64xf16>
  %res = ave.hir.vmul %vec, %bcast, %mask : vector<64xf16>, vector<64xi1>
  // CHECK-NOT: ave.hir.scalar_broadcast
  // CHECK: ave.hir.vmuls %{{.+}}, %{{.+}}, %{{.+}} : vector<64xf16>, f16, vector<64xi1>
  func.return %res : vector<64xf16>
}

// -----

// CHECK-LABEL: @no_fold_vmul_bf16
func.func @no_fold_vmul_bf16(%vec : vector<64xbf16>, %mask : vector<64xi1>) -> vector<64xbf16> {
  %cst = arith.constant 2.000000e+00 : bf16
  %bcast = ave.hir.scalar_broadcast %cst : bf16 -> vector<64xbf16>
  %res = ave.hir.vmul %vec, %bcast, %mask : vector<64xbf16>, vector<64xi1>
  // CHECK: ave.hir.scalar_broadcast
  // CHECK: ave.hir.vmul %{{.+}}, %{{.+}}, %{{.+}} : vector<64xbf16>, vector<64xi1>
  // CHECK-NOT: ave.hir.vmuls
  func.return %res : vector<64xbf16>
}

// -----

// BF16 add vector-scalar variants are supported.
// CHECK-LABEL: @fold_vadd_bf16
func.func @fold_vadd_bf16(%vec: vector<128xbf16>, %scalar: bf16, %mask: vector<128xi1>) -> vector<128xbf16> {
  %bcast = ave.hir.scalar_broadcast %scalar : bf16 -> vector<128xbf16>
  %res = ave.hir.vadd %vec, %bcast, %mask : vector<128xbf16>, vector<128xi1>
  // CHECK-NOT: ave.hir.scalar_broadcast
  // CHECK: ave.hir.vadds %{{.+}}, %{{.+}}, %{{.+}} : vector<128xbf16>, bf16, vector<128xi1>
  return %res : vector<128xbf16>
}

// -----

// A masked BF16 broadcast with the consumer's mask also folds to scalar form.
// CHECK-LABEL: @fold_vadd_bf16_masked_broadcast
func.func @fold_vadd_bf16_masked_broadcast(%vec: vector<128xbf16>, %scalar: bf16, %mask: vector<128xi1>) -> vector<128xbf16> {
  %bcast = ave.hir.broadcast %scalar, %mask : bf16, vector<128xi1> -> vector<128xbf16>
  %res = ave.hir.vadd %vec, %bcast, %mask : vector<128xbf16>, vector<128xi1>
  // CHECK-NOT: ave.hir.broadcast
  // CHECK: ave.hir.vadds %{{.+}}, %{{.+}}, %{{.+}} : vector<128xbf16>, bf16, vector<128xi1>
  return %res : vector<128xbf16>
}

// -----

// Different producer/consumer masks do not establish scalar values on all
// consumer lanes, so the BF16 rewrite must conservatively keep the broadcast.
// CHECK-LABEL: @no_fold_vadd_bf16_different_masks
func.func @no_fold_vadd_bf16_different_masks(%vec: vector<128xbf16>, %scalar: bf16, %bm: vector<128xi1>, %cm: vector<128xi1>) -> vector<128xbf16> {
  %b = ave.hir.broadcast %scalar, %bm : bf16, vector<128xi1> -> vector<128xbf16>
  %r = ave.hir.vadd %vec, %b, %cm : vector<128xbf16>, vector<128xi1>
  // CHECK: ave.hir.broadcast
  // CHECK: ave.hir.vadd %{{.+}}, %{{.+}}, %{{.+}} : vector<128xbf16>, vector<128xi1>
  // CHECK-NOT: ave.hir.vadds
  return %r : vector<128xbf16>
}

// -----

// Different producer/consumer masks do not establish scalar values on all
// consumer lanes, so the BF16 rewrite must conservatively keep the broadcast.
// CHECK-LABEL: @no_fold_vmax_bf16_different_masks
func.func @no_fold_vmax_bf16_different_masks(%vec: vector<128xbf16>, %scalar: bf16, %bm: vector<128xi1>, %cm: vector<128xi1>) -> vector<128xbf16> {
  %b = ave.hir.broadcast %scalar, %bm : bf16, vector<128xi1> -> vector<128xbf16>
  %r = ave.hir.vmax %vec, %b, %cm : vector<128xbf16>, vector<128xi1>
  // CHECK: ave.hir.broadcast
  // CHECK: ave.hir.vmax %{{.+}}, %{{.+}}, %{{.+}} : vector<128xbf16>, vector<128xi1>
  // CHECK-NOT: ave.hir.vmaxs
  return %r : vector<128xbf16>
}

// -----

// Different producer/consumer masks do not establish scalar values on all
// consumer lanes, so the BF16 rewrite must conservatively keep the broadcast.
// CHECK-LABEL: @no_fold_vmin_bf16_different_masks
func.func @no_fold_vmin_bf16_different_masks(%vec: vector<128xbf16>, %scalar: bf16, %bm: vector<128xi1>, %cm: vector<128xi1>) -> vector<128xbf16> {
  %b = ave.hir.broadcast %scalar, %bm : bf16, vector<128xi1> -> vector<128xbf16>
  %r = ave.hir.vmin %vec, %b, %cm : vector<128xbf16>, vector<128xi1>
  // CHECK: ave.hir.broadcast
  // CHECK: ave.hir.vmin %{{.+}}, %{{.+}}, %{{.+}} : vector<128xbf16>, vector<128xi1>
  // CHECK-NOT: ave.hir.vmins
  return %r : vector<128xbf16>
}

// -----

// Folding one user must not erase a broadcast still used by another operation.
// CHECK-LABEL: @shared_broadcast_bf16
func.func @shared_broadcast_bf16(%vec: vector<128xbf16>, %scalar: bf16, %mask: vector<128xi1>) -> (vector<128xbf16>, vector<128xbf16>) {
  %b = ave.hir.scalar_broadcast %scalar : bf16 -> vector<128xbf16>
  %a = ave.hir.vmax %vec, %b, %mask : vector<128xbf16>, vector<128xi1>
  %m = ave.hir.vmul %vec, %b, %mask : vector<128xbf16>, vector<128xi1>
  // CHECK: %[[B:.*]] = ave.hir.scalar_broadcast
  // CHECK: ave.hir.vmaxs
  // CHECK: ave.hir.vmul %{{.*}}, %[[B]],
  return %a, %m : vector<128xbf16>, vector<128xbf16>
}

// -----

// There is no vector-scalar subtract: `x - s` is `vadds x, -s`.
// CHECK-LABEL: @fold_vsub_i32_const
func.func @fold_vsub_i32_const(%vec : vector<64xi32>, %mask : vector<64xi1>) -> vector<64xi32> {
  %cst = arith.constant 3 : i32
  %bcast = ave.hir.scalar_broadcast %cst : i32 -> vector<64xi32>
  %res = ave.hir.vsub %vec, %bcast, %mask : vector<64xi32>, vector<64xi1>
  // CHECK: %[[NEG:.*]] = arith.constant -3 : i32
  // CHECK: %[[RESULT:.*]] = ave.hir.vadds %arg0, %[[NEG]], %arg1 : vector<64xi32>, i32, vector<64xi1>
  // CHECK-NOT: ave.hir.scalar_broadcast
  // CHECK-NOT: ave.hir.vsub
  // CHECK: return %[[RESULT]] : vector<64xi32>
  return %res : vector<64xi32>
}

// -----

// The negation wraps, as the subtract does.
// CHECK-LABEL: @fold_vsub_i32_min
func.func @fold_vsub_i32_min(%vec : vector<64xi32>, %mask : vector<64xi1>) -> vector<64xi32> {
  %cst = arith.constant -2147483648 : i32
  %bcast = ave.hir.scalar_broadcast %cst : i32 -> vector<64xi32>
  %res = ave.hir.vsub %vec, %bcast, %mask : vector<64xi32>, vector<64xi1>
  // CHECK: %[[NEG:.*]] = arith.constant -2147483648 : i32
  // CHECK: %[[RESULT:.*]] = ave.hir.vadds %arg0, %[[NEG]], %arg1 : vector<64xi32>, i32, vector<64xi1>
  // CHECK-NOT: ave.hir.scalar_broadcast
  // CHECK-NOT: ave.hir.vsub
  // CHECK: return %[[RESULT]] : vector<64xi32>
  return %res : vector<64xi32>
}

// -----

// A runtime scalar is negated on the scalar, not on a vector.
// CHECK-LABEL: @fold_vsub_i16_scalar
func.func @fold_vsub_i16_scalar(%vec : vector<128xi16>, %scalar : i16, %mask : vector<128xi1>) -> vector<128xi16> {
  %bcast = ave.hir.scalar_broadcast %scalar : i16 -> vector<128xi16>
  %res = ave.hir.vsub %vec, %bcast, %mask : vector<128xi16>, vector<128xi1>
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i16
  // CHECK-DAG: %[[NEG:.*]] = arith.subi %[[ZERO]], %arg1 : i16
  // CHECK: %[[RESULT:.*]] = ave.hir.vadds %arg0, %[[NEG]], %arg2 : vector<128xi16>, i16, vector<128xi1>
  // CHECK-NOT: ave.hir.scalar_broadcast
  // CHECK-NOT: ave.hir.vsub
  // CHECK: return %[[RESULT]] : vector<128xi16>
  return %res : vector<128xi16>
}

// -----

// CHECK-LABEL: @fold_vsub_i8_const
func.func @fold_vsub_i8_const(%vec : vector<256xi8>, %mask : vector<256xi1>) -> vector<256xi8> {
  %cst = arith.constant 5 : i8
  %bcast = ave.hir.scalar_broadcast %cst : i8 -> vector<256xi8>
  %res = ave.hir.vsub %vec, %bcast, %mask : vector<256xi8>, vector<256xi1>
  // CHECK: %[[NEG:.*]] = arith.constant -5 : i8
  // CHECK: %[[RESULT:.*]] = ave.hir.vadds %arg0, %[[NEG]], %arg1 : vector<256xi8>, i8, vector<256xi1>
  // CHECK-NOT: ave.hir.scalar_broadcast
  // CHECK-NOT: ave.hir.vsub
  // CHECK: return %[[RESULT]] : vector<256xi8>
  return %res : vector<256xi8>
}

// -----

// A masked broadcast folds when it uses the consumer's own mask.
// CHECK-LABEL: @fold_vsub_i32_same_mask
func.func @fold_vsub_i32_same_mask(%vec : vector<64xi32>, %scalar : i32, %mask : vector<64xi1>) -> vector<64xi32> {
  %bcast = ave.hir.broadcast %scalar, %mask : i32, vector<64xi1> -> vector<64xi32>
  %res = ave.hir.vsub %vec, %bcast, %mask : vector<64xi32>, vector<64xi1>
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[NEG:.*]] = arith.subi %[[ZERO]], %arg1 : i32
  // CHECK: %[[RESULT:.*]] = ave.hir.vadds %arg0, %[[NEG]], %arg2 : vector<64xi32>, i32, vector<64xi1>
  // CHECK-NOT: ave.hir.broadcast
  // CHECK-NOT: ave.hir.vsub
  // CHECK: return %[[RESULT]] : vector<64xi32>
  return %res : vector<64xi32>
}

// -----

// A partially masked broadcast does not stand for the scalar under another
// mask, so the subtract stays.
// CHECK-LABEL: @no_fold_vsub_i32_different_masks
func.func @no_fold_vsub_i32_different_masks(%vec : vector<64xi32>, %scalar : i32, %bm : vector<64xi1>, %cm : vector<64xi1>) -> vector<64xi32> {
  %bcast = ave.hir.broadcast %scalar, %bm : i32, vector<64xi1> -> vector<64xi32>
  %res = ave.hir.vsub %vec, %bcast, %cm : vector<64xi32>, vector<64xi1>
  // CHECK: ave.hir.broadcast
  // CHECK: %[[RESULT:.*]] = ave.hir.vsub %arg0, %{{.*}}, %arg3 : vector<64xi32>, vector<64xi1>
  // CHECK-NOT: ave.hir.vadds
  // CHECK: return %[[RESULT]] : vector<64xi32>
  return %res : vector<64xi32>
}

// -----

// A vector on the right is not a scalar; the subtract stays.
// CHECK-LABEL: @no_fold_vsub_i32_vector_rhs
func.func @no_fold_vsub_i32_vector_rhs(%vec : vector<64xi32>, %rhs : vector<64xi32>, %mask : vector<64xi1>) -> vector<64xi32> {
  %res = ave.hir.vsub %vec, %rhs, %mask : vector<64xi32>, vector<64xi1>
  // CHECK: %[[RESULT:.*]] = ave.hir.vsub %arg0, %arg1, %arg2 : vector<64xi32>, vector<64xi1>
  // CHECK-NOT: ave.hir.vadds
  // CHECK: return %[[RESULT]] : vector<64xi32>
  return %res : vector<64xi32>
}

// -----

// i64 has no RegBase vector-scalar add intrinsic, so the subtract stays.
// CHECK-LABEL: @no_fold_vsub_i64_const
func.func @no_fold_vsub_i64_const(%vec : vector<32xi64>, %mask : vector<32xi1>) -> vector<32xi64> {
  %cst = arith.constant 3 : i64
  %bcast = ave.hir.scalar_broadcast %cst : i64 -> vector<32xi64>
  %res = ave.hir.vsub %vec, %bcast, %mask : vector<32xi64>, vector<32xi1>
  // CHECK: ave.hir.scalar_broadcast
  // CHECK: %[[RESULT:.*]] = ave.hir.vsub %arg0, %{{.*}}, %arg1 : vector<32xi64>, vector<32xi1>
  // CHECK-NOT: ave.hir.vadds
  // CHECK: return %[[RESULT]] : vector<32xi64>
  return %res : vector<32xi64>
}

// -----

// The rewrite is exact for integers only.
// CHECK-LABEL: @no_fold_vsub_f32_const
func.func @no_fold_vsub_f32_const(%vec : vector<64xf32>, %mask : vector<64xi1>) -> vector<64xf32> {
  %cst = arith.constant 3.0 : f32
  %bcast = ave.hir.scalar_broadcast %cst : f32 -> vector<64xf32>
  %res = ave.hir.vsub %vec, %bcast, %mask : vector<64xf32>, vector<64xi1>
  // CHECK: ave.hir.scalar_broadcast
  // CHECK: %[[RESULT:.*]] = ave.hir.vsub %arg0, %{{.*}}, %arg1 : vector<64xf32>, vector<64xi1>
  // CHECK-NOT: ave.hir.vadds
  // CHECK: return %[[RESULT]] : vector<64xf32>
  return %res : vector<64xf32>
}

// -----

// CHECK-LABEL: @no_fold_vsub_bf16_const
func.func @no_fold_vsub_bf16_const(%vec : vector<64xbf16>, %mask : vector<64xi1>) -> vector<64xbf16> {
  %cst = arith.constant 3.0 : bf16
  %bcast = ave.hir.scalar_broadcast %cst : bf16 -> vector<64xbf16>
  %res = ave.hir.vsub %vec, %bcast, %mask : vector<64xbf16>, vector<64xi1>
  // CHECK: ave.hir.scalar_broadcast
  // CHECK: %[[RESULT:.*]] = ave.hir.vsub %arg0, %{{.*}}, %arg1 : vector<64xbf16>, vector<64xi1>
  // CHECK-NOT: ave.hir.vadds
  // CHECK: return %[[RESULT]] : vector<64xbf16>
  return %res : vector<64xbf16>
}

// -----

// i1 has no vector-scalar add, so the subtract stays.
// CHECK-LABEL: @no_fold_vsub_i1_const
func.func @no_fold_vsub_i1_const(%vec : vector<64xi1>, %mask : vector<64xi1>) -> vector<64xi1> {
  %cst = arith.constant true
  %bcast = ave.hir.scalar_broadcast %cst : i1 -> vector<64xi1>
  %res = ave.hir.vsub %vec, %bcast, %mask : vector<64xi1>, vector<64xi1>
  // CHECK: ave.hir.scalar_broadcast
  // CHECK: %[[RESULT:.*]] = ave.hir.vsub %arg0, %{{.*}}, %arg1 : vector<64xi1>, vector<64xi1>
  // CHECK-NOT: ave.hir.vadds
  // CHECK: return %[[RESULT]] : vector<64xi1>
  return %res : vector<64xi1>
}

// -----

// Shifts and subtracts are not commutative: a broadcast in the left operand
// is not the scalar being subtracted.
// CHECK-LABEL: @no_fold_vsub_i32_lhs_broadcast
func.func @no_fold_vsub_i32_lhs_broadcast(%vec : vector<64xi32>, %mask : vector<64xi1>) -> vector<64xi32> {
  %cst = arith.constant 3 : i32
  %bcast = ave.hir.scalar_broadcast %cst : i32 -> vector<64xi32>
  %res = ave.hir.vsub %bcast, %vec, %mask : vector<64xi32>, vector<64xi1>
  // CHECK: %[[BCAST:.*]] = ave.hir.scalar_broadcast %c3_i32 : i32 -> vector<64xi32>
  // CHECK: %[[RESULT:.*]] = ave.hir.vsub %[[BCAST]], %arg0, %arg1 : vector<64xi32>, vector<64xi1>
  // CHECK-NOT: ave.hir.vadds
  // CHECK: return %[[RESULT]] : vector<64xi32>
  return %res : vector<64xi32>
}

// -----

// A VL pattern that covers the whole mask vector is all-true.
// CHECK-LABEL: @fold_vsub_i32_full_vl_broadcast_other_mask
func.func @fold_vsub_i32_full_vl_broadcast_other_mask(%vec : vector<64xi32>, %scalar : i32, %cm : vector<64xi1>) -> vector<64xi32> {
  %full = ave.hir.pge <VL64> : vector<64xi1>
  %bcast = ave.hir.broadcast %scalar, %full : i32, vector<64xi1> -> vector<64xi32>
  %res = ave.hir.vsub %vec, %bcast, %cm : vector<64xi32>, vector<64xi1>
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[NEG:.*]] = arith.subi %[[ZERO]], %arg1 : i32
  // CHECK: %[[RESULT:.*]] = ave.hir.vadds %arg0, %[[NEG]], %arg2 : vector<64xi32>, i32, vector<64xi1>
  // CHECK-NOT: ave.hir.broadcast
  // CHECK-NOT: ave.hir.vsub
  // CHECK: return %[[RESULT]] : vector<64xi32>
  return %res : vector<64xi32>
}

// -----

// A VL pattern shorter than the mask vector leaves lanes without the scalar.
// CHECK-LABEL: @no_fold_vsub_i32_partial_vl_broadcast_other_mask
func.func @no_fold_vsub_i32_partial_vl_broadcast_other_mask(%vec : vector<64xi32>, %scalar : i32, %cm : vector<64xi1>) -> vector<64xi32> {
  %half = ave.hir.pge <VL32> : vector<64xi1>
  %bcast = ave.hir.broadcast %scalar, %half : i32, vector<64xi1> -> vector<64xi32>
  %res = ave.hir.vsub %vec, %bcast, %cm : vector<64xi32>, vector<64xi1>
  // CHECK: %[[BCAST:.*]] = ave.hir.broadcast %arg1, %{{.*}} : i32, vector<64xi1> -> vector<64xi32>
  // CHECK: %[[RESULT:.*]] = ave.hir.vsub %arg0, %[[BCAST]], %arg2 : vector<64xi32>, vector<64xi1>
  // CHECK-NOT: ave.hir.vadds
  // CHECK: return %[[RESULT]] : vector<64xi32>
  return %res : vector<64xi32>
}

// -----

// The scalar must have the vector's element type; the rewrite does not
// convert a broadcast of another type.
// CHECK-LABEL: @no_fold_vsub_i16_wider_scalar
// CHECK-NOT: arith.trunci
func.func @no_fold_vsub_i16_wider_scalar(%vec : vector<64xi16>, %scalar : i32, %mask : vector<64xi1>) -> vector<64xi16> {
  %bcast = ave.hir.scalar_broadcast %scalar : i32 -> vector<64xi16>
  %res = ave.hir.vsub %vec, %bcast, %mask : vector<64xi16>, vector<64xi1>
  // CHECK: ave.hir.scalar_broadcast
  // CHECK: %[[RESULT:.*]] = ave.hir.vsub %arg0, %{{.*}}, %arg2 : vector<64xi16>, vector<64xi1>
  // CHECK-NOT: ave.hir.vadds
  // CHECK: return %[[RESULT]] : vector<64xi16>
  return %res : vector<64xi16>
}

// -----

// The conversion passes build a separate all-true mask for the broadcast and
// for the subtract, so identity of masks cannot be required. This is the shape
// `x - 3` arrives in.
// RUN: bishengir-opt -hacc-append-device-spec -convert-vector-to-hivmave -convert-arith-to-hivmave -canonicalize -legalize-opt-hivmave -ave-replace-with-vector-scalar %s -split-input-file | FileCheck %s --check-prefix=PIPE
// PIPE-LABEL: @pipeline_sub_splat_i32
// PIPE-NOT: ave.hir.broadcast
// PIPE-NOT: ave.hir.vsub
// PIPE: %[[NEG:.*]] = arith.constant -3 : i32
// PIPE: %[[RESULT:.*]] = ave.hir.vadds %arg0, %[[NEG]], %{{.*}} : vector<64xi32>, i32, vector<64xi1>
// PIPE: return %[[RESULT]] : vector<64xi32>
// INTR-LABEL: func.func @pipeline_sub_splat_i32
// INTR-NOT: "hivm_regbaseintrins.intr.hivm.vbr"
// INTR-NOT: "hivm_regbaseintrins.intr.hivm.vsub.s.x"
// INTR: "hivm_regbaseintrins.intr.hivm.vadds.s.x"({{.*}}) : (vector<64xi32>, i32, vector<256xi1>) -> vector<64xi32>
func.func @pipeline_sub_splat_i32(%vec: vector<64xi32>) -> vector<64xi32> {
  %cst = arith.constant dense<3> : vector<64xi32>
  %res = arith.subi %vec, %cst : vector<64xi32>
  return %res : vector<64xi32>
}

// -----

// A separate all-true broadcast mask is the shape the conversion passes
// produce; it holds the scalar on every lane, so it folds too.
// CHECK-LABEL: @fold_vsub_i32_all_true_broadcast_other_mask
func.func @fold_vsub_i32_all_true_broadcast_other_mask(%vec : vector<64xi32>, %scalar : i32, %cm : vector<64xi1>) -> vector<64xi32> {
  %all = ave.hir.pge <ALL> : vector<64xi1>
  %bcast = ave.hir.broadcast %scalar, %all : i32, vector<64xi1> -> vector<64xi32>
  %res = ave.hir.vsub %vec, %bcast, %cm : vector<64xi32>, vector<64xi1>
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[NEG:.*]] = arith.subi %[[ZERO]], %arg1 : i32
  // CHECK: %[[RESULT:.*]] = ave.hir.vadds %arg0, %[[NEG]], %arg2 : vector<64xi32>, i32, vector<64xi1>
  // CHECK-NOT: ave.hir.broadcast
  // CHECK-NOT: ave.hir.vsub
  // CHECK: return %[[RESULT]] : vector<64xi32>
  return %res : vector<64xi32>
}
