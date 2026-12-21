// RUN: bishengir-opt -ave-replace-with-vector-scalar=fold-scalar-sub=true %s -split-input-file | FileCheck %s
// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9579 -convert-vector-to-hivmave -convert-arith-to-hivmave -canonicalize -legalize-opt-hivmave -ave-replace-with-vector-scalar=fold-scalar-sub=true -convert-hivmave-to-ave-intrin %s -split-input-file | FileCheck %s --check-prefix=INTR
// RUN: bishengir-opt -ave-replace-with-vector-scalar=fold-scalar-sub=false %s -split-input-file | FileCheck %s --check-prefix=OFF
// RUN: bishengir-opt -ave-replace-with-vector-scalar %s -split-input-file | FileCheck %s --check-prefix=OFF

// Test that a vector-vector op with a broadcast scalar operand is folded into
// its vector-scalar variant for the supported element types. The fold of a
// subtract is off by default: the first two runs switch it on, the last run
// checks that without the option the subtract stays.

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
  // OFF: %[[BCAST:.*]] = ave.hir.scalar_broadcast %c3_i32 : i32 -> vector<64xi32>
  // OFF: %[[RESULT:.*]] = ave.hir.vsub %arg0, %[[BCAST]], %arg1 : vector<64xi32>, vector<64xi1>
  // OFF-NOT: ave.hir.vadds
  // OFF: return %[[RESULT]] : vector<64xi32>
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
  // OFF-NOT: arith.subi
  // OFF: %[[BCAST:.*]] = ave.hir.broadcast %arg1, %arg2 : i32, vector<64xi1> -> vector<64xi32>
  // OFF: %[[RESULT:.*]] = ave.hir.vsub %arg0, %[[BCAST]], %arg2 : vector<64xi32>, vector<64xi1>
  // OFF-NOT: ave.hir.vadds
  // OFF: return %[[RESULT]] : vector<64xi32>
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

// A VL pattern counts elements of the mask vector. On 128 lanes VL128 is
// all-true, so an i16 broadcast under it folds as under ALL.
// CHECK-LABEL: @fold_vsub_i16_full_vl_broadcast_other_mask
func.func @fold_vsub_i16_full_vl_broadcast_other_mask(%vec : vector<128xi16>, %cm : vector<128xi1>) -> vector<128xi16> {
  %cst = arith.constant 3 : i16
  %full = ave.hir.pge <VL128> : vector<128xi1>
  %bcast = ave.hir.broadcast %cst, %full : i16, vector<128xi1> -> vector<128xi16>
  %res = ave.hir.vsub %vec, %bcast, %cm : vector<128xi16>, vector<128xi1>
  // CHECK: %[[NEG:.*]] = arith.constant -3 : i16
  // CHECK: %[[RESULT:.*]] = ave.hir.vadds %arg0, %[[NEG]], %arg1 : vector<128xi16>, i16, vector<128xi1>
  // CHECK-NOT: ave.hir.broadcast
  // CHECK-NOT: ave.hir.vsub
  // CHECK: return %[[RESULT]] : vector<128xi16>
  // OFF: %[[BCAST:.*]] = ave.hir.broadcast %c3_i16, %{{.*}} : i16, vector<128xi1> -> vector<128xi16>
  // OFF: %[[RESULT:.*]] = ave.hir.vsub %arg0, %[[BCAST]], %arg1 : vector<128xi16>, vector<128xi1>
  // OFF-NOT: ave.hir.vadds
  func.return %res : vector<128xi16>
}

// -----

// VL64 on 128 lanes is the lower half, not all-true: the subtract stays.
// CHECK-LABEL: @no_fold_vsub_i16_half_vl_broadcast_other_mask
func.func @no_fold_vsub_i16_half_vl_broadcast_other_mask(%vec : vector<128xi16>, %scalar : i16, %cm : vector<128xi1>) -> vector<128xi16> {
  %half = ave.hir.pge <VL64> : vector<128xi1>
  %bcast = ave.hir.broadcast %scalar, %half : i16, vector<128xi1> -> vector<128xi16>
  %res = ave.hir.vsub %vec, %bcast, %cm : vector<128xi16>, vector<128xi1>
  // CHECK: %[[BCAST:.*]] = ave.hir.broadcast %arg1, %{{.*}} : i16, vector<128xi1> -> vector<128xi16>
  // CHECK: %[[RESULT:.*]] = ave.hir.vsub %arg0, %[[BCAST]], %arg2 : vector<128xi16>, vector<128xi1>
  // CHECK-NOT: ave.hir.vadds
  // CHECK: return %[[RESULT]] : vector<128xi16>
  func.return %res : vector<128xi16>
}

// -----

// The largest VL pattern, VL128, is the lower half of a 256-lane i8 mask.
// CHECK-LABEL: @no_fold_vsub_i8_half_vl_broadcast_other_mask
func.func @no_fold_vsub_i8_half_vl_broadcast_other_mask(%vec : vector<256xi8>, %scalar : i8, %cm : vector<256xi1>) -> vector<256xi8> {
  %half = ave.hir.pge <VL128> : vector<256xi1>
  %bcast = ave.hir.broadcast %scalar, %half : i8, vector<256xi1> -> vector<256xi8>
  %res = ave.hir.vsub %vec, %bcast, %cm : vector<256xi8>, vector<256xi1>
  // CHECK: %[[BCAST:.*]] = ave.hir.broadcast %arg1, %{{.*}} : i8, vector<256xi1> -> vector<256xi8>
  // CHECK: %[[RESULT:.*]] = ave.hir.vsub %arg0, %[[BCAST]], %arg2 : vector<256xi8>, vector<256xi1>
  // CHECK-NOT: ave.hir.vadds
  // CHECK: return %[[RESULT]] : vector<256xi8>
  func.return %res : vector<256xi8>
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
// RUN: bishengir-opt -hacc-append-device-spec -convert-vector-to-hivmave -convert-arith-to-hivmave -canonicalize -legalize-opt-hivmave -ave-replace-with-vector-scalar=fold-scalar-sub=true %s -split-input-file | FileCheck %s --check-prefix=PIPE
// With the default the fold is off: the broadcast and the subtract stay.
// RUN: bishengir-opt -hacc-append-device-spec -convert-vector-to-hivmave -convert-arith-to-hivmave -canonicalize -legalize-opt-hivmave -ave-replace-with-vector-scalar %s -split-input-file | FileCheck %s --check-prefix=PIPE-OFF
// PIPE-LABEL: @pipeline_sub_splat_i32
// PIPE-NOT: ave.hir.broadcast
// PIPE-NOT: ave.hir.vsub
// PIPE: %[[NEG:.*]] = arith.constant -3 : i32
// PIPE: %[[RESULT:.*]] = ave.hir.vadds %arg0, %[[NEG]], %{{.*}} : vector<64xi32>, i32, vector<64xi1>
// PIPE: return %[[RESULT]] : vector<64xi32>
// PIPE-OFF-LABEL: @pipeline_sub_splat_i32
// PIPE-OFF: %[[BCAST:.*]] = ave.hir.broadcast %c3_i32, %{{.*}} : i32, vector<64xi1> -> vector<64xi32>
// PIPE-OFF: %[[RESULT:.*]] = ave.hir.vsub %arg0, %[[BCAST]], %{{.*}} : vector<64xi32>, vector<64xi1>
// PIPE-OFF-NOT: arith.constant -3
// PIPE-OFF-NOT: ave.hir.vadds
// PIPE-OFF: return %[[RESULT]] : vector<64xi32>
// INTR-LABEL: func.func @pipeline_sub_splat_i32
// INTR-NOT: "hivm_regbaseintrins.intr.hivm.vbr"
// INTR-NOT: "hivm_regbaseintrins.intr.hivm.vsub.s.x"
// The intrinsic is this function's own: no other function may lie between its label
// and the match, so a later function cannot meet the assertion in its place.
// INTR-NOT: func.func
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

// -----

// One broadcast feeds a subtract and an add: the subtract takes the negated
// scalar, the add the scalar, and the broadcast goes.
// CHECK-LABEL: @fold_vsub_i32_shared_broadcast
func.func @fold_vsub_i32_shared_broadcast(%vec : vector<64xi32>, %scalar : i32, %mask : vector<64xi1>) -> (vector<64xi32>, vector<64xi32>) {
  %bcast = ave.hir.scalar_broadcast %scalar : i32 -> vector<64xi32>
  %diff = ave.hir.vsub %vec, %bcast, %mask : vector<64xi32>, vector<64xi1>
  %sum = ave.hir.vadd %vec, %bcast, %mask : vector<64xi32>, vector<64xi1>
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[NEG:.*]] = arith.subi %[[ZERO]], %arg1 : i32
  // CHECK-DAG: %[[DIFF:.*]] = ave.hir.vadds %arg0, %[[NEG]], %arg2 : vector<64xi32>, i32, vector<64xi1>
  // CHECK-DAG: %[[SUM:.*]] = ave.hir.vadds %arg0, %arg1, %arg2 : vector<64xi32>, i32, vector<64xi1>
  // CHECK-NOT: ave.hir.scalar_broadcast
  // CHECK: return %[[DIFF]], %[[SUM]] : vector<64xi32>, vector<64xi32>
  // OFF: %[[BCAST:.*]] = ave.hir.scalar_broadcast %arg1 : i32 -> vector<64xi32>
  // OFF: %[[DIFF:.*]] = ave.hir.vsub %arg0, %[[BCAST]], %arg2 : vector<64xi32>, vector<64xi1>
  // OFF: %[[SUM:.*]] = ave.hir.vadds %arg0, %arg1, %arg2 : vector<64xi32>, i32, vector<64xi1>
  // OFF-NOT: arith.subi
  // OFF: return %[[DIFF]], %[[SUM]] : vector<64xi32>, vector<64xi32>
  func.return %diff, %sum : vector<64xi32>, vector<64xi32>
}

// -----

// A broadcast that is loop-invariant sits before its loop by the time this
// pass runs. The negation is built where the broadcast is, so it runs once
// and not on every iteration.
// CHECK-LABEL: @fold_vsub_i32_broadcast_before_loop
func.func @fold_vsub_i32_broadcast_before_loop(%vec : vector<64xi32>, %scalar : i32, %mask : vector<64xi1>) -> vector<64xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %bcast = ave.hir.scalar_broadcast %scalar : i32 -> vector<64xi32>
  %res = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %vec) -> vector<64xi32> {
    %diff = ave.hir.vsub %acc, %bcast, %mask : vector<64xi32>, vector<64xi1>
    scf.yield %diff : vector<64xi32>
  }
  // CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[NEG:.*]] = arith.subi %[[ZERO]], %arg1 : i32
  // CHECK: scf.for
  // CHECK-NOT: arith.subi
  // CHECK: %[[DIFF:.*]] = ave.hir.vadds %{{.*}}, %[[NEG]], %arg2 : vector<64xi32>, i32, vector<64xi1>
  // CHECK-NEXT: scf.yield %[[DIFF]] : vector<64xi32>
  // CHECK-NOT: arith.subi
  // CHECK-NOT: ave.hir.vsub
  // CHECK-NOT: ave.hir.scalar_broadcast
  // CHECK: return {{.*}} : vector<64xi32>
  // OFF: %[[BCAST:.*]] = ave.hir.scalar_broadcast %arg1 : i32 -> vector<64xi32>
  // OFF-NEXT: scf.for
  // OFF: ave.hir.vsub %{{.*}}, %[[BCAST]], %arg2 : vector<64xi32>, vector<64xi1>
  // OFF-NOT: arith.subi
  // OFF-NOT: ave.hir.vadds
  func.return %res : vector<64xi32>
}

// -----

// A broadcast inside a loop keeps its negation inside too, right where the
// broadcast was: the scalar may exist only there.
// CHECK-LABEL: @fold_vsub_i16_broadcast_in_loop
func.func @fold_vsub_i16_broadcast_in_loop(%vec : vector<128xi16>, %mask : vector<128xi1>, %lb : index, %ub : index) -> vector<128xi16> {
  %c1 = arith.constant 1 : index
  %c3_i16 = arith.constant 3 : i16
  // CHECK-NOT: arith.subi
  %res = scf.for %i = %lb to %ub step %c1 iter_args(%acc = %vec) -> vector<128xi16> {
    // CHECK: scf.for
    // CHECK-NEXT: %[[IDX:.*]] = arith.index_cast %{{.*}} : index to i16
    %idx = arith.index_cast %i : index to i16
    // CHECK-NEXT: %[[SCALAR:.*]] = arith.muli %[[IDX]], %c3_i16 : i16
    %scalar = arith.muli %idx, %c3_i16 : i16
    %bcast = ave.hir.scalar_broadcast %scalar : i16 -> vector<128xi16>
    %diff = ave.hir.vsub %acc, %bcast, %mask : vector<128xi16>, vector<128xi1>
    // CHECK: %[[NEG:.*]] = arith.subi %{{.*}}, %[[SCALAR]] : i16
    // CHECK-NEXT: %[[RESULT:.*]] = ave.hir.vadds %{{.*}}, %[[NEG]], %arg1 : vector<128xi16>, i16, vector<128xi1>
    // CHECK-NEXT: scf.yield %[[RESULT]] : vector<128xi16>
    scf.yield %diff : vector<128xi16>
  }
  // CHECK-NOT: arith.subi
  // CHECK: return {{.*}} : vector<128xi16>
  func.return %res : vector<128xi16>
}
