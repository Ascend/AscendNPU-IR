// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 --hfusion-normalize-ops %s -split-input-file -verify-diagnostics | FileCheck %s
// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 --hfusion-normalize-ops -cse -canonicalize %s -split-input-file -verify-diagnostics | FileCheck %s --check-prefix=REUSE
// CHECK-LABEL: func.func @test_NormalizeToTargetType_broadcast_i1(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<trunc>} ins(%arg0 : tensor<8xi1>) outs(%{{.*}} : tensor<8xf16>) -> tensor<8xf16>
// CHECK: %[[BCAST:.*]] = linalg.broadcast ins(%[[CAST]] : tensor<8xf16>) outs(%{{.*}} : tensor<8x16xf16>) dimensions = [1]
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%[[BCAST]], %[[CST]] : tensor<8x16xf16>, f16) outs(%{{.*}} : tensor<8x16xi1>) -> tensor<8x16xi1>
// CHECK: return %[[CMP]] : tensor<8x16xi1>
func.func @test_NormalizeToTargetType_broadcast_i1(%arg0: tensor<8xi1>, %arg1: tensor<8x16xi1>) -> tensor<8x16xi1> {
  %0 = tensor.empty() : tensor<8x16xi1>
  %1 = linalg.broadcast
    ins(%arg0 : tensor<8xi1>)
    outs(%0 : tensor<8x16xi1>)
    dimensions = [1]
  return %1 : tensor<8x16xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_broadcast_i8(
// CHECK: %[[BCAST:.*]] = linalg.broadcast ins(%arg0 : tensor<8xi8>) outs(%{{.*}} : tensor<8x16xi8>) dimensions = [1]
// CHECK: return %[[BCAST]] : tensor<8x16xi8>
func.func @test_NormalizeToTargetType_broadcast_i8(%arg0: tensor<8xi8>, %arg1: tensor<8x16xi8>) -> tensor<8x16xi8> {
  %0 = tensor.empty() : tensor<8x16xi8>
  %1 = linalg.broadcast
    ins(%arg0 : tensor<8xi8>)
    outs(%0 : tensor<8x16xi8>)
    dimensions = [1]
  return %1 : tensor<8x16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_concat_i1(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<2048xi1>) outs(%{{.*}} : tensor<2048xf16>) -> tensor<2048xf16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg1 : tensor<2048xi1>) outs(%{{.*}} : tensor<2048xf16>) -> tensor<2048xf16>
// CHECK: %[[V:.*]] = tensor.concat dim(0) %[[CAST]], %[[CAST_1]] : (tensor<2048xf16>, tensor<2048xf16>) -> tensor<4096xf16>
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%[[V]], %[[CST]] : tensor<4096xf16>, f16) outs(%{{.*}} : tensor<4096xi1>) -> tensor<4096xi1>
// CHECK: return %[[CMP]] : tensor<4096xi1>
func.func @test_NormalizeToTargetType_concat_i1(%arg0: tensor<2048xi1>, %arg1: tensor<2048xi1>) -> tensor<4096xi1> {
  %0 = tensor.concat dim(0) %arg0, %arg1 : (tensor<2048xi1>, tensor<2048xi1>) -> tensor<4096xi1>
  return %0 : tensor<4096xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_compare_i1(
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<32xi1>) outs(%{{.*}} : tensor<32xf16>) -> tensor<32xf16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg1 : tensor<32xi1>) outs(%{{.*}} : tensor<32xf16>) -> tensor<32xf16>
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%[[CAST]], %[[CAST_1]] : tensor<32xf16>, tensor<32xf16>) outs(%{{.*}} : tensor<32xi1>) -> tensor<32xi1>
// CHECK: return %[[CMP]] : tensor<32xi1>
func.func @test_NormalizeToTargetType_compare_i1(%arg0: tensor<32xi1>, %arg1: tensor<32xi1>) -> tensor<32xi1> {
  %0 = tensor.empty() : tensor<32xi1>
  %1 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>}
    ins(%arg0, %arg1 : tensor<32xi1>, tensor<32xi1>)
    outs(%0 : tensor<32xi1>) -> tensor<32xi1>
  return %1 : tensor<32xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_transpose_i1(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%{{.*}} : tensor<32x8xi1>) outs(%{{.*}} : tensor<32x8xf16>) -> tensor<32x8xf16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%{{.*}} : tensor<8x32xi1>) outs(%{{.*}} : tensor<8x32xf16>) -> tensor<8x32xf16>
// CHECK: %[[TRANS:.*]] = linalg.transpose ins(%[[CAST]] : tensor<32x8xf16>) outs(%[[CAST_1]] : tensor<8x32xf16>) permutation = [1, 0]
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%[[TRANS]], %[[CST]] : tensor<8x32xf16>, f16) outs(%{{.*}} : tensor<8x32xi1>) -> tensor<8x32xi1>
// CHECK: return %[[CMP]] : tensor<8x32xi1>
func.func @test_NormalizeToTargetType_transpose_i1() -> tensor<8x32xi1> {
  %src = tensor.empty() : tensor<32x8xi1>
  %dst = tensor.empty() : tensor<8x32xi1>
  %transposed = linalg.transpose ins(%src : tensor<32x8xi1>) outs(%dst : tensor<8x32xi1>) permutation = [1, 0]
  return %transposed : tensor<8x32xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_interleave_i1(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%{{.*}} : tensor<4x2x64xi1>) outs(%{{.*}} : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%{{.*}} : tensor<4x2x64xi1>) outs(%{{.*}} : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
// CHECK: %[[V:.*]] = hfusion.interleave %[[CAST]], %[[CAST_1]] : tensor<4x2x64xf16>, tensor<4x2x64xf16> -> tensor<4x2x128xf16>
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%[[V]], %[[CST]] : tensor<4x2x128xf16>, f16) outs(%{{.*}} : tensor<4x2x128xi1>) -> tensor<4x2x128xi1>
// CHECK: return %[[CMP]] : tensor<4x2x128xi1>
func.func @test_NormalizeToTargetType_interleave_i1() -> tensor<4x2x128xi1> {
  %0 = tensor.empty() : tensor<4x2x64xi1>
  %1 = tensor.empty() : tensor<4x2x64xi1>
  %2 = hfusion.interleave %0, %1 : tensor<4x2x64xi1>, tensor<4x2x64xi1> -> tensor<4x2x128xi1>
  return %2 : tensor<4x2x128xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_interleave_i8(
// CHECK: %[[V:.*]] = hfusion.interleave %{{.*}}, %{{.*}} : tensor<4x2x64xi8>, tensor<4x2x64xi8> -> tensor<4x2x128xi8>
// CHECK: return %[[V]] : tensor<4x2x128xi8>
func.func @test_NormalizeToTargetType_interleave_i8() -> tensor<4x2x128xi8> {
  %0 = tensor.empty() : tensor<4x2x64xi8>
  %1 = tensor.empty() : tensor<4x2x64xi8>
  %2 = hfusion.interleave %0, %1 : tensor<4x2x64xi8>, tensor<4x2x64xi8> -> tensor<4x2x128xi8>
  return %2 : tensor<4x2x128xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_interleave_f16(
// CHECK: %[[V:.*]] = hfusion.interleave %{{.*}}, %{{.*}} : tensor<4x2x64xf16>, tensor<4x2x64xf16> -> tensor<4x2x128xf16>
// CHECK: return %[[V]] : tensor<4x2x128xf16>
func.func @test_NormalizeToTargetType_interleave_f16() -> tensor<4x2x128xf16> {
  %0 = tensor.empty() : tensor<4x2x64xf16>
  %1 = tensor.empty() : tensor<4x2x64xf16>
  %2 = hfusion.interleave %0, %1 : tensor<4x2x64xf16>, tensor<4x2x64xf16> -> tensor<4x2x128xf16>
  return %2 : tensor<4x2x128xf16>
}

// -----

// CHECK-LABEL: @test_NormalizeToTargetType_normalize_interleave_i1
// CHECK:  %[[res_f16:.*]] = hfusion.interleave %[[arg0_f16:.*]], %[[arg1_f16:.*]] : tensor<4x2x32xf16>, tensor<4x2x32xf16> -> tensor<4x2x64xf16>
func.func @test_NormalizeToTargetType_normalize_interleave_i1(%arg0 : tensor<4x2x32xi1>, %arg1 : tensor<4x2x32xi1>) -> tensor<4x2x64xi1> {
  %0 = tensor.empty() : tensor<4x2x64xi1>
  %1 = hfusion.interleave %arg0, %arg1 : tensor<4x2x32xi1>, tensor<4x2x32xi1> -> tensor<4x2x64xi1>
  return %1 : tensor<4x2x64xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_normalize_interleave_i8(
// CHECK: %[[V:.*]] = hfusion.interleave %arg0, %arg1 : tensor<4x2x32xi8>, tensor<4x2x32xi8> -> tensor<4x2x64xi8>
// CHECK: return %[[V]] : tensor<4x2x64xi8>
func.func @test_NormalizeToTargetType_normalize_interleave_i8(%arg0 : tensor<4x2x32xi8>, %arg1 : tensor<4x2x32xi8>) -> tensor<4x2x64xi8> {
  %0 = tensor.empty() : tensor<4x2x64xi8>
  %1 = hfusion.interleave %arg0, %arg1 : tensor<4x2x32xi8>, tensor<4x2x32xi8> -> tensor<4x2x64xi8>
  return %1 : tensor<4x2x64xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_normalize_deinterleave_i8(
// CHECK: %[[V:.*]] = hfusion.deinterleave %{{.*}} channel<1> : tensor<4x2x128xi8> -> tensor<4x2x64xi8>
// CHECK: return %[[V]] : tensor<4x2x64xi8>
func.func @test_NormalizeToTargetType_normalize_deinterleave_i8() -> tensor<4x2x64xi8> {
  %0 = tensor.empty() : tensor<4x2x128xi8>
  %1 = hfusion.deinterleave %0 channel<1> : tensor<4x2x128xi8> -> tensor<4x2x64xi8>
  return %1 : tensor<4x2x64xi8>
}

// -----

// REUSE-LABEL: func.func @split_bool(
// REUSE: %[[SHARED:.*]] = hfusion.cast {{.*}}<cast_unsigned>{{.*}} -> tensor<?x2xi8>
// REUSE: hfusion.deinterleave %[[SHARED]] channel<0>
// REUSE: hfusion.deinterleave %[[SHARED]] channel<1>
// CHECK-LABEL: func.func @split_bool(
// CHECK-SAME: %[[SRC:.*]]: tensor<?x2xi1>
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i8
// CHECK: %[[BYTES:.*]] = hfusion.cast {{.*}}cast_unsigned{{.*}} ins(%[[SRC]] : tensor<?x2xi1>) {{.*}} -> tensor<?x2xi8>
// CHECK: %[[EVEN:.*]] = hfusion.deinterleave %[[BYTES]] channel<0> : tensor<?x2xi8> -> tensor<?x1xi8>
// CHECK: %[[B0:.*]] = hfusion.compare {{.*}}<vne>{{.*}} ins(%[[EVEN]], %[[ZERO]] : tensor<?x1xi8>, i8)
// CHECK: %[[ODD:.*]] = hfusion.deinterleave %{{.*}} channel<1> : tensor<?x2xi8> -> tensor<?x1xi8>
// CHECK: %[[B1:.*]] = hfusion.compare {{.*}}<vne>{{.*}} ins(%[[ODD]], %[[ZERO]] : tensor<?x1xi8>, i8)
// CHECK: return %[[B0]], %[[B1]] : tensor<?x1xi1>, tensor<?x1xi1>
func.func @split_bool(%src: tensor<?x2xi1>) -> (tensor<?x1xi1>, tensor<?x1xi1>) {
  %even = hfusion.deinterleave %src channel<0> : tensor<?x2xi1> -> tensor<?x1xi1>
  %odd = hfusion.deinterleave %src channel<1> : tensor<?x2xi1> -> tensor<?x1xi1>
  return %even, %odd : tensor<?x1xi1>, tensor<?x1xi1>
}

// CHECK-LABEL: func.func @split_bool_all(
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i8
// CHECK: %[[BYTES:.*]] = hfusion.cast {{.*}}<cast_unsigned>{{.*}} -> tensor<?xi8>
// CHECK: %[[PAIR:.*]]:2 = hfusion.deinterleave %[[BYTES]] channel<all> : tensor<?xi8> -> tensor<?xi8>, tensor<?xi8>
// CHECK: %[[EVEN:.*]] = hfusion.compare {{.*}}<vne>{{.*}} ins(%[[PAIR]]#0, %[[ZERO]] : tensor<?xi8>, i8)
// CHECK: %[[ODD:.*]] = hfusion.compare {{.*}}<vne>{{.*}} ins(%[[PAIR]]#1, %[[ZERO]] : tensor<?xi8>, i8)
// CHECK: return %[[EVEN]], %[[ODD]] : tensor<?xi1>, tensor<?xi1>
func.func @split_bool_all(%src: tensor<?xi1>) -> (tensor<?xi1>, tensor<?xi1>) {
  %even, %odd = hfusion.deinterleave %src channel<all> : tensor<?xi1> -> tensor<?xi1>, tensor<?xi1>
  return %even, %odd : tensor<?xi1>, tensor<?xi1>
}

// CHECK-LABEL: func.func @split_byte(
// CHECK-SAME: %[[SRC:.*]]: tensor<8xi8>
// CHECK-NEXT: %[[ODD:.*]] = hfusion.deinterleave %[[SRC]] channel<1> : tensor<8xi8> -> tensor<4xi8>
// CHECK-NEXT: return %[[ODD]] : tensor<4xi8>
func.func @split_byte(%src: tensor<8xi8>) -> tensor<4xi8> {
  %odd = hfusion.deinterleave %src channel<1> : tensor<8xi8> -> tensor<4xi8>
  return %odd : tensor<4xi8>
}

// -----

#one = #sparse_tensor.encoding<{map = (d0) -> (d0 : compressed), explicitVal = true}>
#compressed = #sparse_tensor.encoding<{map = (d0) -> (d0 : compressed)}>
// CHECK-LABEL: func.func @split_signedness(
// CHECK-NEXT: %[[S:.*]] = hfusion.deinterleave %arg0 channel<0> : tensor<8xsi1> -> tensor<4xsi1>
// CHECK-NEXT: %[[U:.*]] = hfusion.deinterleave %arg1 channel<1> : tensor<8xui1> -> tensor<4xui1>
// CHECK-NEXT: return %[[S]], %[[U]]
func.func @split_signedness(%s: tensor<8xsi1>, %u: tensor<8xui1>) -> (tensor<4xsi1>, tensor<4xui1>) {
  %even = hfusion.deinterleave %s channel<0> : tensor<8xsi1> -> tensor<4xsi1>
  %odd = hfusion.deinterleave %u channel<1> : tensor<8xui1> -> tensor<4xui1>
  return %even, %odd : tensor<4xsi1>, tensor<4xui1>
}

// The explicit sparse value is typed i1. Check both sides independently.
// CHECK-LABEL: func.func @split_typed_encodings(
// CHECK-NEXT: %[[E:.*]] = hfusion.deinterleave %arg0 channel<0> : tensor<8xi1, #[[ENC:[a-zA-Z0-9_]+]]> -> tensor<4xi1>
// CHECK-NEXT: %[[O:.*]] = hfusion.deinterleave %arg1 channel<1> : tensor<8xi1> -> tensor<4xi1, #[[ENC]]>
// CHECK-NEXT: return %[[E]], %[[O]]
func.func @split_typed_encodings(%encoded: tensor<8xi1, #one>, %dense: tensor<8xi1>) -> (tensor<4xi1>, tensor<4xi1, #one>) {
  %even = hfusion.deinterleave %encoded channel<0> : tensor<8xi1, #one> -> tensor<4xi1>
  %odd = hfusion.deinterleave %dense channel<1> : tensor<8xi1> -> tensor<4xi1, #one>
  return %even, %odd : tensor<4xi1>, tensor<4xi1, #one>
}

// CHECK-LABEL: func.func @split_compatible_encoding(
// CHECK-SAME: tensor<8xi1, #[[LAYOUT:[a-zA-Z0-9_]+]]>
// CHECK: hfusion.deinterleave %{{.*}} channel<1> : tensor<8xi8, #[[LAYOUT]]> -> tensor<4xi8, #[[LAYOUT]]>
// CHECK: return %{{.*}} : tensor<4xi1, #[[LAYOUT]]>
func.func @split_compatible_encoding(%src: tensor<8xi1, #compressed>) -> tensor<4xi1, #compressed> {
  %odd = hfusion.deinterleave %src channel<1> : tensor<8xi1, #compressed> -> tensor<4xi1, #compressed>
  return %odd : tensor<4xi1, #compressed>
}

// -----

// CHECK-LABEL: @test_NormalizeToTargetType_reduce_with_index_i1_return_value
// CHECK %[[reduce:.*]] = hfusion.reduce_with_index {tie_break_left = true, unsigned_src = false} <min>  ins(%[[arg0:.*]], %[[arg1:.*] : tensor<32x32x128xf16>
func.func @test_NormalizeToTargetType_reduce_with_index_i1_return_value(%arg0: tensor<32x32x128xi1>, %arg1: tensor<32x32x128xi32>) -> tensor<32x128xi1> {
  %0 = tensor.empty() : tensor<32x128xi1>
  %1 = tensor.empty() : tensor<32x128xi32>
  %reduced:2 = hfusion.reduce_with_index {tie_break_left = true, unsigned_src = false} <min>
                ins(%arg0, %arg1 : tensor<32x32x128xi1>, tensor<32x32x128xi32>)
                outs(%0, %1 : tensor<32x128xi1>, tensor<32x128xi32>)
                dimensions = [1] -> tensor<32x128xi1>, tensor<32x128xi32>
  return %reduced#0 : tensor<32x128xi1>
}

// -----

// CHECK-LABEL: @test_NormalizeToTargetType_reduce_with_index_i1_return_index
// CHECK %[[reduce:.*]] = hfusion.reduce_with_index {tie_break_left = true, unsigned_src = false} <min>  ins(%[[arg0:.*]], %[[arg1:.*] : tensor<32x32x128xf16>
func.func @test_NormalizeToTargetType_reduce_with_index_i1_return_index(%arg0: tensor<32x32x128xi1>, %arg1: tensor<32x32x128xi32>) -> tensor<32x128xi32> {
  %0 = tensor.empty() : tensor<32x128xi1>
  %1 = tensor.empty() : tensor<32x128xi32>
  %reduced:2 = hfusion.reduce_with_index {tie_break_left = true, unsigned_src = false} <min>
                ins(%arg0, %arg1 : tensor<32x32x128xi1>, tensor<32x32x128xi32>)
                outs(%0, %1 : tensor<32x128xi1>, tensor<32x128xi32>)
                dimensions = [1] -> tensor<32x128xi1>, tensor<32x128xi32>
  return %reduced#1 : tensor<32x128xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_reduce_i1_addi(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[CST_1:.*]] = arith.constant 0 : i16
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<16x32x64xi1>) outs(%{{.*}} : tensor<16x32x64xf16>) -> tensor<16x32x64xf16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<trunc>} ins(%[[CAST]] : tensor<16x32x64xf16>) outs(%{{.*}} : tensor<16x32x64xi16>) -> tensor<16x32x64xi16>
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[CST_1]] : i16) outs(%{{.*}} : tensor<16x64xi16>) -> tensor<16x64xi16>
// CHECK: %[[RED:.*]] = linalg.reduce ins(%[[CAST_1]] : tensor<16x32x64xi16>) outs(%[[FILL]] : tensor<16x64xi16>) dimensions = [1]
// CHECK: (%in: i16, %init: i16) {
// CHECK: %[[V:.*]] = arith.xori %in, %init : i16
// CHECK: linalg.yield %[[V]] : i16
func.func @test_NormalizeToTargetType_reduce_i1_addi(%arg0: tensor<16x32x64xi1>) -> tensor<16x64xi1> {
  %0 = tensor.empty() : tensor<16x64xi1>
  %reduce = linalg.reduce { arith.addi } ins(%arg0 : tensor<16x32x64xi1>) outs(%0 : tensor<16x64xi1>) dimensions = [1]
  return %reduce : tensor<16x64xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_reduce_i1_muli(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[CST_1:.*]] = arith.constant -1 : i16
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<16x32x64xi1>) outs(%{{.*}} : tensor<16x32x64xf16>) -> tensor<16x32x64xf16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<trunc>} ins(%[[CAST]] : tensor<16x32x64xf16>) outs(%{{.*}} : tensor<16x32x64xi16>) -> tensor<16x32x64xi16>
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[CST_1]] : i16) outs(%{{.*}} : tensor<16x64xi16>) -> tensor<16x64xi16>
// CHECK: %[[RED:.*]] = linalg.reduce ins(%[[CAST_1]] : tensor<16x32x64xi16>) outs(%[[FILL]] : tensor<16x64xi16>) dimensions = [1]
// CHECK: (%in: i16, %init: i16) {
// CHECK: %[[V:.*]] = arith.maxsi %in, %init : i16
// CHECK: linalg.yield %[[V]] : i16
func.func @test_NormalizeToTargetType_reduce_i1_muli(%arg0: tensor<16x32x64xi1>) -> tensor<16x64xi1> {
  %0 = tensor.empty() : tensor<16x64xi1>
  %reduce = linalg.reduce { arith.muli } ins(%arg0 : tensor<16x32x64xi1>) outs(%0 : tensor<16x64xi1>) dimensions = [1]
  return %reduce : tensor<16x64xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_reduce_i1_maxi(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[CST_1:.*]] = arith.constant 0 : i16
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<16x32x64xi1>) outs(%{{.*}} : tensor<16x32x64xf16>) -> tensor<16x32x64xf16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<trunc>} ins(%[[CAST]] : tensor<16x32x64xf16>) outs(%{{.*}} : tensor<16x32x64xi16>) -> tensor<16x32x64xi16>
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[CST_1]] : i16) outs(%{{.*}} : tensor<16x64xi16>) -> tensor<16x64xi16>
// CHECK: %[[RED:.*]] = linalg.reduce ins(%[[CAST_1]] : tensor<16x32x64xi16>) outs(%[[FILL]] : tensor<16x64xi16>) dimensions = [1]
// CHECK: (%in: i16, %init: i16) {
// CHECK: %[[V:.*]] = arith.minsi %in, %init : i16
// CHECK: linalg.yield %[[V]] : i16
func.func @test_NormalizeToTargetType_reduce_i1_maxi(%arg0: tensor<16x32x64xi1>) -> (tensor<16x64xi1>, tensor<16x64xi1>) {
  %0 = tensor.empty() : tensor<16x64xi1>
  %reduce = linalg.reduce { arith.maxui } ins(%arg0 : tensor<16x32x64xi1>) outs(%0 : tensor<16x64xi1>) dimensions = [1]
  %reduce_0 = linalg.reduce { arith.maxsi } ins(%arg0 : tensor<16x32x64xi1>) outs(%0 : tensor<16x64xi1>) dimensions = [1]
  return %reduce, %reduce_0 : tensor<16x64xi1>, tensor<16x64xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_reduce_i1_mini(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[CST_1:.*]] = arith.constant -1 : i16
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<16x32x64xi1>) outs(%{{.*}} : tensor<16x32x64xf16>) -> tensor<16x32x64xf16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<trunc>} ins(%[[CAST]] : tensor<16x32x64xf16>) outs(%{{.*}} : tensor<16x32x64xi16>) -> tensor<16x32x64xi16>
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[CST_1]] : i16) outs(%{{.*}} : tensor<16x64xi16>) -> tensor<16x64xi16>
// CHECK: %[[RED:.*]] = linalg.reduce ins(%[[CAST_1]] : tensor<16x32x64xi16>) outs(%[[FILL]] : tensor<16x64xi16>) dimensions = [1]
// CHECK: (%in: i16, %init: i16) {
// CHECK: %[[V:.*]] = arith.maxsi %in, %init : i16
// CHECK: linalg.yield %[[V]] : i16
func.func @test_NormalizeToTargetType_reduce_i1_mini(%arg0: tensor<16x32x64xi1>) -> (tensor<16x64xi1>, tensor<16x64xi1>) {
  %0 = tensor.empty() : tensor<16x64xi1>
  %reduce = linalg.reduce { arith.minui } ins(%arg0 : tensor<16x32x64xi1>) outs(%0 : tensor<16x64xi1>) dimensions = [1]
  %reduce_0 = linalg.reduce { arith.minsi } ins(%arg0 : tensor<16x32x64xi1>) outs(%0 : tensor<16x64xi1>) dimensions = [1]
  return %reduce, %reduce_0 : tensor<16x64xi1>, tensor<16x64xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_i8_elemwise_binary(
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>) outs(%{{.*}} : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[BIN]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_i8_elemwise_binary(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
        ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
        outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: @test_NormalizeToTargetType_i8_elemwise_binary
// CHECK-SAME: %[[arg0:.*]]: tensor<16xi8>, %[[arg1:.*]]: tensor<16xi8>
// CHECK: linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[arg0]], %[[arg1]] : tensor<16xi8>, tensor<16xi8>) outs(%{{.*}} : tensor<16xi8>)
func.func @test_NormalizeToTargetType_i8_elemwise_binary(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
        ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
        outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_triton_maximum(
// CHECK: %[[CST:.*]] = arith.constant 64 : i32
// CHECK: %[[CST_1:.*]] = arith.constant 0 : i32
// CHECK: %[[CST_2:.*]] = arith.constant 128 : i32
// CHECK: scf.for %arg5 = %[[CST_1]] to %[[CST_2]] step %[[CST]]  : i32 {
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<64xi8>
// CHECK: %[[TO_TENSOR:.*]] = bufferization.to_tensor %[[ALLOC]] restrict writable : memref<64xi8>
// CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<64xi8>
// CHECK: %[[TO_TENSOR_1:.*]] = bufferization.to_tensor %[[ALLOC_1]] restrict writable : memref<64xi8>
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%[[TO_TENSOR]], %[[TO_TENSOR_1]] : tensor<64xi8>, tensor<64xi8>) outs(%{{.*}} : tensor<64xi8>) -> tensor<64xi8>
// CHECK: %[[REINTERP:.*]] = memref.reinterpret_cast %arg2 to offset: [%arg4], sizes: [64], strides: [1] : memref<?xi8> to memref<64xi8, strided<[1], offset: ?>>
// CHECK: %[[SLICE:.*]] = tensor.extract_slice %[[BIN]][0] [%arg3] [1] : tensor<64xi8> to tensor<?xi8>
// CHECK: %[[SUBVIEW:.*]] = memref.subview %[[REINTERP]][0] [%arg3] [1] : memref<64xi8, strided<[1], offset: ?>> to memref<?xi8, strided<[1], offset: ?>>
// CHECK: bufferization.materialize_in_destination %[[SLICE]] in writable %[[SUBVIEW]] : (tensor<?xi8>, memref<?xi8, strided<[1], offset: ?>>) -> ()
func.func @test_NormalizeToTargetType_triton_maximum(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi8>, %arg3: index, %arg4: index) {
  %c64 = arith.constant 64 : index
  %c64_i32 = arith.constant 64 : i32
  %c0_i32 = arith.constant 0 : i32
  %c128_i32 = arith.constant 128 : i32
  scf.for %arg10 = %c0_i32 to %c128_i32 step %c64_i32  : i32 {
    %alloc = memref.alloc() : memref<64xi8>
    %8 = bufferization.to_tensor %alloc restrict writable : memref<64xi8>
    %alloc_2 = memref.alloc() : memref<64xi8>
    %9 = bufferization.to_tensor %alloc_2 restrict writable : memref<64xi8>
    %10 = tensor.empty() : tensor<64xi8>
    %11 = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%8, %9 : tensor<64xi8>, tensor<64xi8>) outs(%10 : tensor<64xi8>) -> tensor<64xi8>
    %reinterpret_cast_5 = memref.reinterpret_cast %arg2 to offset: [%arg4], sizes: [64], strides: [1] : memref<?xi8> to memref<64xi8, strided<[1], offset: ?>>
    %extracted_slice = tensor.extract_slice %11[0] [%arg3] [1] : tensor<64xi8> to tensor<?xi8>
    %subview_6 = memref.subview %reinterpret_cast_5[0] [%arg3] [1] : memref<64xi8, strided<[1], offset: ?>> to memref<?xi8, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice in writable %subview_6 : (tensor<?xi8>, memref<?xi8, strided<[1], offset: ?>>) -> ()
  }
  return
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_i8_elemwise_unary_relu(
// CHECK: %[[CST:.*]] = arith.constant 0 : i8
// CHECK: %[[UN:.*]] = hfusion.elemwise_unary {fun = #hfusion.unary_fn<relu>} ins(%arg0 : tensor<16xi8>) outs(%{{.*}} : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[UN]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_i8_elemwise_unary_relu(%arg0: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = hfusion.elemwise_unary {fun = #hfusion.unary_fn<relu>}
          ins(%arg0 : tensor<16xi8>)
          outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}


// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_reduce_max_with_index(
// CHECK: %[[CST_5:.*]] = arith.constant 0xFC00 : f16
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4x64xi8>) outs(%{{.*}} : tensor<4x64xf16>) -> tensor<4x64xf16>
// CHECK: %[[BITS:.*]] = hfusion.bitcast ins(%[[CAST]] : tensor<4x64xf16>) outs(%{{.*}} : tensor<4x64xi16>)
// CHECK: %[[ABS_BITS:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%[[BITS]], %{{.*}} : tensor<4x64xi16>, tensor<4x64xi16>)
// CHECK: %[[DELTA:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[ABS_BITS]], %{{.*}} : tensor<4x64xi16>, i16)
// CHECK: %[[MIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<min_signed>} ins(%[[DELTA]], %{{.*}} : tensor<4x64xi16>, i16)
// CHECK: %[[MAX:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%[[MIN]], %{{.*}} : tensor<4x64xi16>, i16)
// CHECK: %[[NAN:.*]] = hfusion.cast {{.*}} ins(%[[MAX]] : tensor<4x64xi16>) outs(%{{.*}} : tensor<4x64xf16>)
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%[[NAN]], %{{.*}} : tensor<4x64xf16>, f16) outs(%{{.*}} : tensor<4x64xi1>) -> tensor<4x64xi1>
// CHECK: %[[SEL:.*]] = hfusion.select ins(%[[CMP]], %[[CST_5]], %[[CAST]] : tensor<4x64xi1>, f16, tensor<4x64xf16>) outs(%{{.*}} : tensor<4x64xf16>) -> tensor<4x64xf16>
// CHECK: %[[RWI:.*]]:2 = hfusion.reduce_with_index {already_initialize_init, tie_break_left = true, unsigned_src = false} <max> ins(%[[SEL]], %arg1 : tensor<4x64xf16>, tensor<4x64xi32>) outs(%{{.*}}, %{{.*}} : tensor<4xf16>, tensor<4xi32>) dimensions = [1]  -> tensor<4xf16>, tensor<4xi32>
// CHECK: %[[CAST_2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<trunc>} ins(%[[RWI]]#0 : tensor<4xf16>) outs(%{{.*}} : tensor<4xi8>) -> tensor<4xi8>
// CHECK: return %[[CAST_2]], %[[RWI]]#1 : tensor<4xi8>, tensor<4xi32>
func.func @test_NormalizeToTargetType_reduce_max_with_index(%arg0: tensor<4x64xi8>, %arg1: tensor<4x64xi32>) -> (tensor<4xi8>, tensor<4xi32>) {
  %0 = tensor.empty() : tensor<4xi8>
  %1 = tensor.empty() : tensor<4xi32>
  %2:2 = hfusion.reduce_with_index {tie_break_left = true, unsigned_src = false} <max> ins(%arg0, %arg1 : tensor<4x64xi8>, tensor<4x64xi32>) outs(%0, %1 : tensor<4xi8>, tensor<4xi32>) dimensions = [1] -> tensor<4xi8>, tensor<4xi32>
  return %2#0, %2#1 : tensor<4xi8>, tensor<4xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_gather_b8(
// CHECK: %[[V:.*]] = hfusion.gather ins(%arg0, %arg1 : tensor<4x64xi8>, tensor<4x32xi32>) outs(%{{.*}} : tensor<4x32xi8>) axis = 1 -> tensor<4x32xi8>
// CHECK: return %[[V]] : tensor<4x32xi8>
func.func @test_NormalizeToTargetType_gather_b8(%arg0: tensor<4x64xi8>, %arg1: tensor<4x32xi32>) -> tensor<4x32xi8> {
  %0 = tensor.empty() : tensor<4x32xi8>
  %1 = hfusion.gather ins(%arg0, %arg1 : tensor<4x64xi8>, tensor<4x32xi32>) outs(%0 : tensor<4x32xi8>) axis = 1 -> tensor<4x32xi8>
  return %1 : tensor<4x32xi8>
}

// -----

// CHECK-LABEL: @test_NormalizeToTargetType_gather_f8e4m3fn
// CHECK: hfusion.gather {operandSegmentSizes = array<i32: 2, 1>} ins(%[[INPUT0:.*]], %arg1 : tensor<4x64xf16>, tensor<4x32xi32>) outs(%[[OUTPUT0:.*]] : tensor<4x32xf16>) axis = 1 -> tensor<4x32xf16>
func.func @test_NormalizeToTargetType_gather_f8e4m3fn(%arg0: tensor<4x64xf8E4M3FN>, %arg1: tensor<4x32xi32>) -> tensor<4x32xf8E4M3FN> {
  %0 = tensor.empty() : tensor<4x32xf8E4M3FN>
  %1 = hfusion.gather ins(%arg0, %arg1 : tensor<4x64xf8E4M3FN>, tensor<4x32xi32>) outs(%0 : tensor<4x32xf8E4M3FN>) axis = 1 -> tensor<4x32xf8E4M3FN>
  return %1 : tensor<4x32xf8E4M3FN>
}

// -----

// CHECK-LABEL: @test_NormalizeToTargetType_gather_f8e5m2
// CHECK: hfusion.gather {operandSegmentSizes = array<i32: 2, 1>} ins(%[[INPUT0:.*]], %arg1 : tensor<4x64xf16>, tensor<4x32xi32>) outs(%[[OUTPUT0:.*]] : tensor<4x32xf16>) axis = 1 -> tensor<4x32xf16>
func.func @test_NormalizeToTargetType_gather_f8e5m2(%arg0: tensor<4x64xf8E5M2>, %arg1: tensor<4x32xi32>) -> tensor<4x32xf8E5M2> {
  %0 = tensor.empty() : tensor<4x32xf8E5M2>
  %1 = hfusion.gather ins(%arg0, %arg1 : tensor<4x64xf8E5M2>, tensor<4x32xi32>) outs(%0 : tensor<4x32xf8E5M2>) axis = 1 -> tensor<4x32xf8E5M2>
  return %1 : tensor<4x32xf8E5M2>
}

// -----

// CHECK-LABEL: @test_NormalizeGatherIndexToI32
// CHECK: %[[IDX32:.*]] = hfusion.cast {{.*}} ins(%arg1 : tensor<4x32xi16>) outs(%{{.*}} : tensor<4x32xi32>) -> tensor<4x32xi32>
// CHECK: hfusion.gather {{.*}} ins(%arg0, %[[IDX32]] : tensor<4x64xf16>, tensor<4x32xi32>)
func.func @test_NormalizeGatherIndexToI32(%arg0: tensor<4x64xf16>, %arg1: tensor<4x32xi16>) -> tensor<4x32xf16> {
  %0 = tensor.empty() : tensor<4x32xf16>
  %1 = hfusion.gather ins(%arg0, %arg1 : tensor<4x64xf16>, tensor<4x32xi16>) outs(%0 : tensor<4x32xf16>) axis = 1 -> tensor<4x32xf16>
  return %1 : tensor<4x32xf16>
}



// -----

// CHECK-LABEL: @test_NormalizeToTargetType_reduce_i8_xori
// CHECK: linalg.reduce { arith.xori } ins({{.*}} : tensor<16x32x64xi8>)
func.func @test_NormalizeToTargetType_reduce_i8_xori(%arg0: tensor<16x32x64xi8>) -> tensor<16x32xi8> {
  %0 = tensor.empty() : tensor<16x32xi8>
  %reduce = linalg.reduce { arith.xori } ins(%arg0 : tensor<16x32x64xi8>) outs(%0 : tensor<16x32xi8>) dimensions = [2]
  return %reduce : tensor<16x32xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeF16ToF32Type_normalize_i8_to_f32
// CHECK: %[[cast0:.*]] = hfusion.cast {{.*}} ins({{.*}} : tensor<1xi8>) outs({{.*}} : tensor<1xf16>)
// CHECK: %[[cast1:.*]] = hfusion.cast {{.*}} ins(%[[cast0]] : tensor<1xf16>) outs({{.*}} : tensor<1xf32>)
// CHECK: %[[cast2:.*]] = hfusion.cast {{.*}} ins({{.*}} : tensor<1xi8>) outs({{.*}} : tensor<1xf16>)
// CHECK: %[[cast3:.*]] = hfusion.cast {{.*}} ins(%[[cast2]] : tensor<1xf16>) outs({{.*}} : tensor<1xf32>)
// CHECK: linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%[[cast1]], %[[cast3]] : tensor<1xf32>, tensor<1xf32>)
func.func @test_NormalizeF16ToF32Type_normalize_i8_to_f32(%arg0: memref<?xi8>, %arg1: tensor<1xi8>, %arg2: tensor<1xi8>) {
  %0 = tensor.empty() : tensor<1xf32>
  %1 = hfusion.cast {enable_overflow = true, round_mode = #hfusion.round_mode<trunc>} ins(%arg1 : tensor<1xi8>) outs(%0 : tensor<1xf32>) -> tensor<1xf32>
  %2 = tensor.empty() : tensor<1xf32>
  %3 = hfusion.cast {enable_overflow = true, round_mode = #hfusion.round_mode<trunc>} ins(%arg2 : tensor<1xi8>) outs(%2 : tensor<1xf32>) -> tensor<1xf32>
  %4 = tensor.empty() : tensor<1xf32>
  %5 = linalg.elemwise_binary {fun = #linalg.binary_fn<div>} ins(%1, %3 : tensor<1xf32>, tensor<1xf32>) outs(%4 : tensor<1xf32>) -> tensor<1xf32>
  %6 = tensor.empty() : tensor<1xi8>
  %7 = hfusion.cast {enable_overflow = true, round_mode = #hfusion.round_mode<trunc>} ins(%5 : tensor<1xf32>) outs(%6 : tensor<1xi8>) -> tensor<1xi8>
  %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1], offset: ?>>
  bufferization.materialize_in_destination %7 in writable %reinterpret_cast : (tensor<1xi8>, memref<1xi8, strided<[1], offset: ?>>) -> ()
  return
}

// -----

// CHECK-LABEL: @test_NormalizeF16ToF32Type_linalg_log_f16
// CHECK: %[[CAST_IN:.*]] = hfusion.cast {{.*}} ins(%arg0 : tensor<16xf16>) outs({{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[LOG:.*]] = linalg.elemwise_unary {fun = #linalg.unary_fn<log>} ins(%[[CAST_IN]] : tensor<16xf32>) outs({{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: hfusion.cast {{.*}} ins(%[[LOG]] : tensor<16xf32>) outs({{.*}} : tensor<16xf16>) -> tensor<16xf16>
func.func @test_NormalizeF16ToF32Type_linalg_log_f16(%arg0: tensor<16xf16>) -> tensor<16xf16> {
  %0 = tensor.empty() : tensor<16xf16>
  %1 = linalg.elemwise_unary {fun = #linalg.unary_fn<log>}
    ins(%arg0 : tensor<16xf16>)
    outs(%0 : tensor<16xf16>) -> tensor<16xf16>
  return %1 : tensor<16xf16>
}

// -----

// CHECK-LABEL: @test_NormalizeF16ToF32Type_hfusion_powf_f16
// CHECK: %[[CAST_LHS:.*]] = hfusion.cast {{.*}} ins(%arg0 : tensor<16xf16>) outs({{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[CAST_RHS:.*]] = hfusion.cast {{.*}} ins(%arg1 : tensor<16xf16>) outs({{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: linalg.elemwise_unary {fun = #linalg.unary_fn<log>} ins({{.*}} : tensor<16xf32>) outs({{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: linalg.elemwise_unary {fun = #linalg.unary_fn<exp>} ins({{.*}} : tensor<16xf32>) outs({{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: hfusion.cast {{.*}} ins({{.*}} : tensor<16xf32>) outs({{.*}} : tensor<16xf16>) -> tensor<16xf16>
func.func @test_NormalizeF16ToF32Type_hfusion_powf_f16(%arg0: tensor<16xf16>, %arg1: tensor<16xf16>) -> tensor<16xf16> {
  %0 = tensor.empty() : tensor<16xf16>
  %1 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<powf>}
    ins(%arg0, %arg1 : tensor<16xf16>, tensor<16xf16>)
    outs(%0 : tensor<16xf16>) -> tensor<16xf16>
  return %1 : tensor<16xf16>
}

// -----

// CHECK-LABEL: @test_NormalizeF16ToF32Type_hfusion_rsqrt_f16
// CHECK: %[[CAST_IN:.*]] = hfusion.cast {{.*}} ins(%arg0 : tensor<16xf16>) outs({{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[SQRT:.*]] = hfusion.elemwise_unary {fun = #hfusion.unary_fn<sqrt>} ins(%[[CAST_IN]] : tensor<16xf32>) outs({{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[REC:.*]] = hfusion.elemwise_unary {fun = #hfusion.unary_fn<rec>} ins(%[[SQRT]] : tensor<16xf32>) outs({{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: hfusion.cast {{.*}} ins(%[[REC]] : tensor<16xf32>) outs({{.*}} : tensor<16xf16>) -> tensor<16xf16>
func.func @test_NormalizeF16ToF32Type_hfusion_rsqrt_f16(%arg0: tensor<16xf16>) -> tensor<16xf16> {
  %0 = tensor.empty() : tensor<16xf16>
  %1 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<rsqrt>}
    ins(%arg0 : tensor<16xf16>)
    outs(%0 : tensor<16xf16>) -> tensor<16xf16>
  return %1 : tensor<16xf16>
}

// -----

// CHECK-LABEL: @test_NormalizeCumOpF16ToF32Type_cumsum_f16
// CHECK: %[[INPUT_F32:.*]] = hfusion.cast {{.*}} ins(%arg0 : tensor<4x64xf16>) outs({{.*}} : tensor<4x64xf32>) -> tensor<4x64xf32>
// CHECK: %[[CUMSUM:.*]] = hfusion.cumsum %[[INPUT_F32]] : tensor<4x64xf32> cum_dims = [0] reverse = true -> tensor<4x32xf32>
// CHECK: hfusion.cast {{.*}} ins(%[[CUMSUM]] : tensor<4x32xf32>) outs({{.*}} : tensor<4x32xf16>) -> tensor<4x32xf16>
func.func @test_NormalizeCumOpF16ToF32Type_cumsum_f16(%arg0: tensor<4x64xf16>, %reverse: tensor<?xi1>) -> tensor<4x32xf16> {
  %0 = tensor.empty() : tensor<4x32xf16>
  %1 = hfusion.cumsum %arg0 : tensor<4x64xf16> cum_dims = [0] reverse = true -> tensor<4x32xf16>
  return %1 : tensor<4x32xf16>
}

// -----

// CHECK-LABEL: @test_NormalizeCumOpF16ToF32Type_cumprod_f16
// CHECK: %[[INPUT_F32:.*]] = hfusion.cast {{.*}} ins(%arg0 : tensor<4x64xf16>) outs({{.*}} : tensor<4x64xf32>) -> tensor<4x64xf32>
// CHECK: %[[CUMPROD:.*]] = hfusion.cumprod %[[INPUT_F32]] : tensor<4x64xf32> cum_dims = [1] reverse = true -> tensor<4x32xf32>
// CHECK: hfusion.cast {{.*}} ins(%[[CUMPROD]] : tensor<4x32xf32>) outs({{.*}} : tensor<4x32xf16>) -> tensor<4x32xf16>
func.func @test_NormalizeCumOpF16ToF32Type_cumprod_f16(%arg0: tensor<4x64xf16>, %reverse: tensor<?xi1>) -> tensor<4x32xf16> {
  %0 = tensor.empty() : tensor<4x32xf16>
  %1 = hfusion.cumprod %arg0 : tensor<4x64xf16> cum_dims = [1] reverse = true -> tensor<4x32xf16>
  return %1 : tensor<4x32xf16>
}

// CHECK-LABEL: func.func @test_ReduceNormalize910_95_linalg_reduce_with_index
// CHECK-NOT: i16
func.func @test_ReduceNormalize910_95_linalg_reduce_with_index(%0: tensor<3x1x1x2x600xi8>, %1: tensor<3x1x1x2x600xi32>) -> tensor<3x1x1x2xi32> {
  %2 = tensor.empty() : tensor<3x1x1x2xi8>
  %3 = tensor.empty() : tensor<3x1x1x2xi32>
  %reduced:2 = linalg.reduce ins(%0, %1 : tensor<3x1x1x2x600xi8>, tensor<3x1x1x2x600xi32>) outs(%2, %3 : tensor<3x1x1x2xi8>, tensor<3x1x1x2xi32>) dimensions = [4]  {reduce_mode = "max_with_index", tie_break_left = "true"}
      (%in: i8, %in_6: i32, %init: i8, %init_7: i32) {
        %8 = arith.cmpi sgt, %in, %init : i8
        %9 = arith.cmpi eq, %in, %init : i8
        %10 = arith.cmpi slt, %in_6, %init_7 : i32
        %11 = arith.andi %9, %10 : i1
        %12 = arith.ori %8, %11 : i1
        %13 = arith.select %12, %in, %init : i8
        %14 = arith.select %12, %in_6, %init_7 : i32
        linalg.yield %13, %14 : i8, i32
      }
  return %reduced#1 : tensor<3x1x1x2xi32>
}

// -----

// CHECK-LABEL: func.func @test_ReduceNormalize910_95_triton_sum_dim0_dim2
// CHECK: %reduced = linalg.reduce ins({{.*}} : tensor<5x8x7xi16>) outs({{.*}} : tensor<8xi16>) dimensions = [0, 2]
func.func @test_ReduceNormalize910_95_triton_sum_dim0_dim2(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi8>, %arg3: memref<?xi8>) {
  %c0_i8 = arith.constant 0 : i8
  %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [5, 8, 7], strides: [56, 7, 1] : memref<?xi8> to memref<5x8x7xi8, strided<[56, 7, 1]>>
  %alloc = memref.alloc() : memref<5x8x7xi8>
  memref.copy %reinterpret_cast, %alloc : memref<5x8x7xi8, strided<[56, 7, 1]>> to memref<5x8x7xi8>
  %0 = bufferization.to_tensor %alloc restrict writable : memref<5x8x7xi8>
  %1 = tensor.empty() : tensor<8xi8>
  %2 = linalg.fill ins(%c0_i8 : i8) outs(%1 : tensor<8xi8>) -> tensor<8xi8>
  %reduced = linalg.reduce ins(%0 : tensor<5x8x7xi8>) outs(%2 : tensor<8xi8>) dimensions = [0, 2]
    (%in: i8, %init: i8) {
      %3 = arith.addi %in, %init : i8
      linalg.yield %3 : i8
    }
  %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [8], strides: [1] : memref<?xi8> to memref<8xi8, strided<[1]>>
  bufferization.materialize_in_destination %reduced in writable %reinterpret_cast_0 : (tensor<8xi8>, memref<8xi8, strided<[1]>>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCumOpI8ToTargetType_cumsum_b8(
// CHECK: %[[V:.*]] = hfusion.cumsum %arg0 : tensor<4x64xi8> cum_dims = [0] reverse = true -> tensor<4x32xi8>
// CHECK: return %[[V]] : tensor<4x32xi8>
func.func @test_NormalizeCumOpI8ToTargetType_cumsum_b8(%arg0: tensor<4x64xi8>, %reverse: tensor<?xi1>) -> tensor<4x32xi8> {
  %0 = tensor.empty() : tensor<4x32xi8>
  %1 = hfusion.cumsum %arg0 : tensor<4x64xi8> cum_dims = [0] reverse = true -> tensor<4x32xi8>
  return %1 : tensor<4x32xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCumOpI8ToTargetType_cumprod_b8(
// CHECK: %[[V:.*]] = hfusion.cumprod %arg0 : tensor<4x64xi8> cum_dims = [1] reverse = true -> tensor<4x32xi8>
// CHECK: return %[[V]] : tensor<4x32xi8>
func.func @test_NormalizeCumOpI8ToTargetType_cumprod_b8(%arg0: tensor<4x64xi8>, %reverse: tensor<?xi1>) -> tensor<4x32xi8> {
  %0 = tensor.empty() : tensor<4x32xi8>
  %1 = hfusion.cumprod %arg0 : tensor<4x64xi8> cum_dims = [1] reverse = true -> tensor<4x32xi8>
  return %1 : tensor<4x32xi8>
}

// -----

// CHECK-LABEL: @test_ReduceI1AddToSelectXorCompare_reduce_i1_add_to_select_xor_compare
// CHECK: hfusion.select
// CHECK: linalg.reduce
// CHECK: arith.xori
// CHECK: hfusion.compare
func.func @test_ReduceI1AddToSelectXorCompare_reduce_i1_add_to_select_xor_compare(%arg0: tensor<8xi1> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}) -> tensor<i1> attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv", parallel_mode = "simd"} {
  %cst_0 = arith.constant false
  %0 = bufferization.alloc_tensor() : tensor<i1>
  %1 = linalg.fill ins(%cst_0 : i1) outs(%0 : tensor<i1>) -> tensor<i1>
  %reduced = linalg.reduce ins(%arg0 : tensor<8xi1>) outs(%1 : tensor<i1>) dimensions = [0]
      (%in: i1, %init: i1) {
        %2 = arith.addi %in, %init : i1
        linalg.yield %2 : i1
      }
  return %reduced : tensor<i1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_select_i1(
// CHECK: %[[CST:.*]] = arith.constant dense<1> : tensor<16xi16>
// CHECK: %[[CST_1:.*]] = arith.constant dense<0> : tensor<16xi16>
// CHECK: %[[SEL:.*]] = hfusion.select ins(%arg1, %[[CST]], %[[CST_1]] : tensor<16xi1>, tensor<16xi16>, tensor<16xi16>) outs(%{{.*}} : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[SEL_1:.*]] = hfusion.select ins(%arg2, %[[CST]], %[[CST_1]] : tensor<16xi1>, tensor<16xi16>, tensor<16xi16>) outs(%{{.*}} : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[SEL_2:.*]] = hfusion.select ins(%arg0, %[[SEL]], %[[SEL_1]] : tensor<16xi1>, tensor<16xi16>, tensor<16xi16>) outs(%{{.*}} : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%[[SEL_2]], %[[CST_1]] : tensor<16xi16>, tensor<16xi16>) outs(%{{.*}} : tensor<16xi1>) -> tensor<16xi1>
// CHECK: return %[[CMP]] : tensor<16xi1>
func.func @test_NormalizeToTargetType_select_i1(%arg0: tensor<16xi1>, %arg1: tensor<16xi1>, %arg2: tensor<16xi1>) -> tensor<16xi1> {
  %dst = tensor.empty() : tensor<16xi1>
  %res = hfusion.select
    ins(%arg0, %arg1, %arg2 : tensor<16xi1>, tensor<16xi1>, tensor<16xi1>)
    outs(%dst : tensor<16xi1>) -> tensor<16xi1>
  return %res : tensor<16xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_select_i8(
// CHECK: %[[SEL:.*]] = hfusion.select ins(%arg0, %arg1, %arg2 : tensor<16xi1>, tensor<16xi8>, tensor<16xi8>) outs(%{{.*}} : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[SEL]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_select_i8(%arg0: tensor<16xi1>, %arg1: tensor<16xi8>, %arg2: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = hfusion.select
    ins(%arg0, %arg1, %arg2 : tensor<16xi1>, tensor<16xi8>, tensor<16xi8>)
    outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_i8_elemwise_unary_absi(
// CHECK: %[[UN:.*]] = hfusion.elemwise_unary {fun = #hfusion.unary_fn<absi>} ins(%arg0 : tensor<16xi8>) outs(%{{.*}} : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[UN]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_i8_elemwise_unary_absi(%arg0: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = hfusion.elemwise_unary {fun = #hfusion.unary_fn<absi>}
          ins(%arg0 : tensor<16xi8>)
          outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_i8_elemwise_binary_mod(
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<16xi8>) outs(%{{.*}} : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg1 : tensor<16xi8>) outs(%{{.*}} : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[BIN:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<mod>} ins(%[[CAST]], %[[CAST_1]] : tensor<16xi16>, tensor<16xi16>) outs(%{{.*}} : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[CAST_2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%[[BIN]] : tensor<16xi16>) outs(%{{.*}} : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[CAST_2]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_i8_elemwise_binary_mod(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = hfusion.elemwise_binary {fun = #hfusion.binary_fn<mod>}
          ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
          outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_i8_elemwise_binary_modui(
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<16xi8>) outs(%{{.*}} : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg1 : tensor<16xi8>) outs(%{{.*}} : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[BIN:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<modui>} ins(%[[CAST]], %[[CAST_1]] : tensor<16xi16>, tensor<16xi16>) outs(%{{.*}} : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[CAST_2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%[[BIN]] : tensor<16xi16>) outs(%{{.*}} : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[CAST_2]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_i8_elemwise_binary_modui(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = hfusion.elemwise_binary {fun = #hfusion.binary_fn<modui>}
          ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
          outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_i8_elemwise_binary_max_unsigned(
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<max_unsigned>} ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>) outs(%{{.*}} : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[BIN]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_i8_elemwise_binary_max_unsigned(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = linalg.elemwise_binary {fun = #linalg.binary_fn<max_unsigned>}
        ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
        outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  %out = tensor.empty() : tensor<16xf32>
  %marker = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>}
            ins(%res : tensor<16xi8>) outs(%out : tensor<16xf32>) -> tensor<16xf32>
  %use = tensor.empty() : tensor<16xf32>
  %ret = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
         ins(%marker, %marker : tensor<16xf32>, tensor<16xf32>)
         outs(%use : tensor<16xf32>) -> tensor<16xf32>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_i8_elemwise_binary_min_unsigned(
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<min_unsigned>} ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>) outs(%{{.*}} : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[BIN]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_i8_elemwise_binary_min_unsigned(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = linalg.elemwise_binary {fun = #linalg.binary_fn<min_unsigned>}
        ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
        outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  %out = tensor.empty() : tensor<16xf32>
  %marker = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>}
            ins(%res : tensor<16xi8>) outs(%out : tensor<16xf32>) -> tensor<16xf32>
  %use = tensor.empty() : tensor<16xf32>
  %ret = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
         ins(%marker, %marker : tensor<16xf32>, tensor<16xf32>)
         outs(%use : tensor<16xf32>) -> tensor<16xf32>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: @test_DoNotNormalizeToTargetType_i8_elemwise_unary_vnot
// CHECK-NOT: hfusion.cast
// CHECK: hfusion.elemwise_unary {fun = #hfusion.unary_fn<vnot>}
func.func @test_DoNotNormalizeToTargetType_i8_elemwise_unary_vnot(%arg0: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = hfusion.elemwise_unary {fun = #hfusion.unary_fn<vnot>}
          ins(%arg0 : tensor<16xi8>)
          outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: @test_DoNotNormalizeToTargetType_i8_elemwise_binary_vor
// CHECK-NOT: hfusion.cast
// CHECK: hfusion.elemwise_binary {fun = #hfusion.binary_fn<vor>}
func.func @test_DoNotNormalizeToTargetType_i8_elemwise_binary_vor(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vor>}
          ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
          outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_i8_elemwise_binary_sub(
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>) outs(%{{.*}} : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[BIN]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_i8_elemwise_binary_sub(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
        ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
        outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_i8_elemwise_binary_mul(
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<16xi8>) outs(%{{.*}} : tensor<16xf16>) -> tensor<16xf16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%[[CAST]] : tensor<16xf16>) outs(%{{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[CAST_2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg1 : tensor<16xi8>) outs(%{{.*}} : tensor<16xf16>) -> tensor<16xf16>
// CHECK: %[[CAST_3:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%[[CAST_2]] : tensor<16xf16>) outs(%{{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[CAST_4:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%{{.*}} : tensor<16xi8>) outs(%{{.*}} : tensor<16xf16>) -> tensor<16xf16>
// CHECK: %[[CAST_5:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%[[CAST_4]] : tensor<16xf16>) outs(%{{.*}} : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[BIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[CAST_1]], %[[CAST_3]] : tensor<16xf32>, tensor<16xf32>) outs(%[[CAST_5]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[CAST_6:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = false, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%[[BIN]] : tensor<16xf32>) outs(%{{.*}} : tensor<16xi32>) -> tensor<16xi32>
// CHECK: %[[CAST_7:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<trunc>} ins(%[[CAST_6]] : tensor<16xi32>) outs(%{{.*}} : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[CAST_7]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_i8_elemwise_binary_mul(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
        ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
        outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_i8_linalg_elemwise_unary_abs(
// CHECK: %[[UN:.*]] = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%arg0 : tensor<16xi8>) outs(%{{.*}} : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[UN]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_i8_linalg_elemwise_unary_abs(%arg0: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>}
          ins(%arg0 : tensor<16xi8>)
          outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}
