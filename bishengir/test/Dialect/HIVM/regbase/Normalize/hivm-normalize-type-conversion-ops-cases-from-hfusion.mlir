// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 --convert-hfusion-to-hivm --hivm-normalize-ops %s -split-input-file -verify-diagnostics | FileCheck %s
// CHECK-LABEL: func.func @test_NormalizeToTargetType_compare_i1(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<32xi1>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<32xf16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<32xi1>) outs(%[[EMPTY_1]] : tensor<32xf16>) -> tensor<32xf16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<32xf16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%arg1 : tensor<32xi1>) outs(%[[EMPTY_2]] : tensor<32xf16>) -> tensor<32xf16>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[CAST]], %[[CAST_1]] : tensor<32xf16>, tensor<32xf16>) outs(%[[EMPTY]] : tensor<32xi1>) compare_mode = <ne> -> tensor<32xi1>
// CHECK: return %[[CMP]] : tensor<32xi1>
func.func @test_NormalizeToTargetType_compare_i1(%arg0: tensor<32xi1>, %arg1: tensor<32xi1>) -> tensor<32xi1> {
  %0 = tensor.empty() : tensor<32xi1>
  %1 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>}
    ins(%arg0, %arg1 : tensor<32xi1>, tensor<32xi1>)
    outs(%0 : tensor<32xi1>) -> tensor<32xi1>
  return %1 : tensor<32xi1>
}
// CHECK-LABEL: func.func @test_NormalizeToTargetType_select_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<16xi8>
// CHECK: %[[SEL:.*]] = hivm.hir.vsel ins(%arg0, %arg1, %arg2 : tensor<16xi1>, tensor<16xi8>, tensor<16xi8>) outs(%[[EMPTY]] : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[SEL]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_select_i8(%arg0: tensor<16xi1>, %arg1: tensor<16xi8>, %arg2: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = hfusion.select
    ins(%arg0, %arg1, %arg2 : tensor<16xi1>, tensor<16xi8>, tensor<16xi8>)
    outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_broadcast_i1(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<8x16xi1>
// CHECK: %[[EXPAND:.*]] = tensor.expand_shape %arg0 {{\[\[}}0, 1{{\]\]}} output_shape [8, 1] : tensor<8xi1> into tensor<8x1xi1>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<8x1xf16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%[[EXPAND]] : tensor<8x1xi1>) outs(%[[EMPTY_1]] : tensor<8x1xf16>) -> tensor<8x1xf16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<8x16xf16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%[[EMPTY]] : tensor<8x16xi1>) outs(%[[EMPTY_2]] : tensor<8x16xf16>) -> tensor<8x16xf16>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[CAST]] : tensor<8x1xf16>) outs(%[[CAST_1]] : tensor<8x16xf16>) broadcast_dims = [1] -> tensor<8x16xf16>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<8x16xf16>
// CHECK: %[[BRC_1:.*]] = hivm.hir.vbrc ins(%[[CST]] : f16) outs(%[[EMPTY_3]] : tensor<8x16xf16>) -> tensor<8x16xf16>
// CHECK: %[[EMPTY_4:.*]] = tensor.empty() : tensor<8x16xi1>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[BRC]], %[[BRC_1]] : tensor<8x16xf16>, tensor<8x16xf16>) outs(%[[EMPTY_4]] : tensor<8x16xi1>) compare_mode = <ne> -> tensor<8x16xi1>
// CHECK: return %[[CMP]] : tensor<8x16xi1>
func.func @test_NormalizeToTargetType_broadcast_i1(%arg0: tensor<8xi1>) -> tensor<8x16xi1> {
  %0 = tensor.empty() : tensor<8x16xi1>
  %1 = linalg.broadcast
    ins(%arg0 : tensor<8xi1>)
    outs(%0 : tensor<8x16xi1>)
    dimensions = [1]
  return %1 : tensor<8x16xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_broadcast_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<8x16xi8>
// CHECK: %[[EXPAND:.*]] = tensor.expand_shape %arg0 {{\[\[}}0, 1{{\]\]}} output_shape [8, 1] : tensor<8xi8> into tensor<8x1xi8>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[EXPAND]] : tensor<8x1xi8>) outs(%[[EMPTY]] : tensor<8x16xi8>) broadcast_dims = [1] -> tensor<8x16xi8>
// CHECK: return %[[BRC]] : tensor<8x16xi8>
func.func @test_NormalizeToTargetType_broadcast_i8(%arg0: tensor<8xi8>) -> tensor<8x16xi8> {
  %0 = tensor.empty() : tensor<8x16xi8>
  %1 = linalg.broadcast
    ins(%arg0 : tensor<8xi8>)
    outs(%0 : tensor<8x16xi8>)
    dimensions = [1]
  return %1 : tensor<8x16xi8>
}
// CHECK-LABEL: func.func @test_NormalizeToTargetType_transpose_i1(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<8x32xi1>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<32x8xf16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<32x8xi1>) outs(%[[EMPTY_1]] : tensor<32x8xf16>) -> tensor<32x8xf16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<8x32xf16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%[[EMPTY]] : tensor<8x32xi1>) outs(%[[EMPTY_2]] : tensor<8x32xf16>) -> tensor<8x32xf16>
// CHECK: %[[TRANS:.*]] = hivm.hir.vtranspose ins(%[[CAST]] : tensor<32x8xf16>) outs(%[[CAST_1]] : tensor<8x32xf16>) permutation = [1, 0] -> tensor<8x32xf16>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<8x32xf16>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[CST]] : f16) outs(%[[EMPTY_3]] : tensor<8x32xf16>) -> tensor<8x32xf16>
// CHECK: %[[EMPTY_4:.*]] = tensor.empty() : tensor<8x32xi1>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[TRANS]], %[[BRC]] : tensor<8x32xf16>, tensor<8x32xf16>) outs(%[[EMPTY_4]] : tensor<8x32xi1>) compare_mode = <ne> -> tensor<8x32xi1>
// CHECK: return %[[CMP]] : tensor<8x32xi1>
func.func @test_NormalizeToTargetType_transpose_i1(%arg0: tensor<32x8xi1>) -> tensor<8x32xi1> {
  %dst = tensor.empty() : tensor<8x32xi1>
  %transposed = linalg.transpose ins(%arg0 : tensor<32x8xi1>) outs(%dst : tensor<8x32xi1>) permutation = [1, 0]
  return %transposed : tensor<8x32xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_interleave_i1(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<4x2x64xi1>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<4x2x32xf16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<4x2x32xi1>) outs(%[[EMPTY_1]] : tensor<4x2x32xf16>) -> tensor<4x2x32xf16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<4x2x32xf16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%arg1 : tensor<4x2x32xi1>) outs(%[[EMPTY_2]] : tensor<4x2x32xf16>) -> tensor<4x2x32xf16>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<4x2x64xf16>
// CHECK: %[[CAST_2:.*]] = hivm.hir.vcast ins(%[[EMPTY]] : tensor<4x2x64xi1>) outs(%[[EMPTY_3]] : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
// CHECK: %[[INTER:.*]] = hivm.hir.vinterleave ins(%[[CAST]], %[[CAST_1]] : tensor<4x2x32xf16>, tensor<4x2x32xf16>) outs(%[[CAST_2]] : tensor<4x2x64xf16>) interleave_channel_nums = 2 -> tensor<4x2x64xf16>
// CHECK: %[[EMPTY_4:.*]] = tensor.empty() : tensor<4x2x64xf16>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[CST]] : f16) outs(%[[EMPTY_4]] : tensor<4x2x64xf16>) -> tensor<4x2x64xf16>
// CHECK: %[[EMPTY_5:.*]] = tensor.empty() : tensor<4x2x64xi1>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[INTER]], %[[BRC]] : tensor<4x2x64xf16>, tensor<4x2x64xf16>) outs(%[[EMPTY_5]] : tensor<4x2x64xi1>) compare_mode = <ne> -> tensor<4x2x64xi1>
// CHECK: return %[[CMP]] : tensor<4x2x64xi1>
func.func @test_NormalizeToTargetType_interleave_i1(%arg0: tensor<4x2x32xi1>, %arg1: tensor<4x2x32xi1>) -> tensor<4x2x64xi1> {
  %1 = tensor.empty() : tensor<4x2x64xi1>
  %2 = hfusion.interleave %arg0, %arg1 : tensor<4x2x32xi1>, tensor<4x2x32xi1> -> tensor<4x2x64xi1>
  return %2 : tensor<4x2x64xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_interleave_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<4x2x64xi8>
// CHECK: %[[INTER:.*]] = hivm.hir.vinterleave ins(%arg0, %arg1 : tensor<4x2x32xi8>, tensor<4x2x32xi8>) outs(%[[EMPTY]] : tensor<4x2x64xi8>) interleave_channel_nums = 2 -> tensor<4x2x64xi8>
// CHECK: return %[[INTER]] : tensor<4x2x64xi8>
func.func @test_NormalizeToTargetType_interleave_i8(%arg0: tensor<4x2x32xi8>, %arg1: tensor<4x2x32xi8>) -> tensor<4x2x64xi8> {
  %2 = hfusion.interleave %arg0, %arg1 : tensor<4x2x32xi8>, tensor<4x2x32xi8> -> tensor<4x2x64xi8>
  return %2 : tensor<4x2x64xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_deinterleave_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<16xi8>
// CHECK: %[[DEINTER:.*]] = hivm.hir.vdeinterleave ins(%arg0 : tensor<32xi8>) outs(%[[EMPTY]] : tensor<16xi8>) index_mode = <CHANNEL_0> -> tensor<16xi8>
// CHECK: return %[[DEINTER]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_deinterleave_i8(%arg0: tensor<32xi8>) -> tensor<16xi8> {
  %1 = hfusion.deinterleave %arg0 channel<0> : tensor<32xi8> -> tensor<16xi8>
  return %1 : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_reduce_with_index_i1
// CHECK: %[[SRC_F16:.*]] = hivm.hir.vcast ins(%arg0 : tensor<32x32xi1>) outs(%{{.*}} : tensor<32x32xf16>) -> tensor<32x32xf16>
// CHECK: %[[NAN_SEL:.*]] = hivm.hir.vsel ins(%{{.*}}, %{{.*}}, %[[SRC_F16]] : tensor<32x32xi1>, f16, tensor<32x32xf16>) outs(%{{.*}} : tensor<32x32xf16>) -> tensor<32x32xf16>
// CHECK: %[[RED:.*]]:2 = hivm.hir.vreduce {already_initialize_init} <min_with_index_left> ins(%[[NAN_SEL]] : tensor<32x32xf16>) outs(%{{.*}}, %{{.*}} : tensor<32x1xf16>, tensor<32x1xi32>) reduce_dims = [1] -> tensor<32x1xf16>, tensor<32x1xi32>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[RED]]#0, %{{.*}} : tensor<32x1xf16>, tensor<32x1xf16>) outs(%{{.*}} : tensor<32x1xi1>) compare_mode = <ne> -> tensor<32x1xi1>
// Map the winning position back to the caller-provided indices.
// CHECK: %[[GATHER:.*]] = hivm.hir.vgather {hivm.vf_mode = #hivm.vf_mode<SIMT>} ins(%arg1 : tensor<32x32xi32>) indices(%[[RED]]#1 : tensor<32x1xi32>) outs(%{{.*}} : tensor<32x1xi32>) gather_axis = 1 -> tensor<32x1xi32>
// CHECK: %[[BOOL:.*]] = tensor.collapse_shape %[[CMP]]
// CHECK-SAME: tensor<32x1xi1> into tensor<32xi1>
// CHECK: %[[IDX:.*]] = tensor.collapse_shape %[[GATHER]]
// CHECK-SAME: tensor<32x1xi32> into tensor<32xi32>
// CHECK: return %[[BOOL]], %[[IDX]] : tensor<32xi1>, tensor<32xi32>
func.func @test_NormalizeToTargetType_reduce_with_index_i1(%arg0: tensor<32x32xi1>, %arg1: tensor<32x32xi32>) -> (tensor<32xi1>, tensor<32xi32>) {
  %0 = tensor.empty() : tensor<32xi1>
  %1 = tensor.empty() : tensor<32xi32>
  %reduced:2 = hfusion.reduce_with_index {tie_break_left = true, unsigned_src = false} <min>
                ins(%arg0, %arg1 : tensor<32x32xi1>, tensor<32x32xi32>)
                outs(%0, %1 : tensor<32xi1>, tensor<32xi32>)
                dimensions = [1] -> tensor<32xi1>, tensor<32xi32>
  return %reduced#0, %reduced#1 : tensor<32xi1>, tensor<32xi32>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_reduce_with_index_i8(
// CHECK: %[[SRC_F16:.*]] = hivm.hir.vcast ins(%arg0 : tensor<4x64xi8>) outs(%{{.*}} : tensor<4x64xf16>) -> tensor<4x64xf16>
// CHECK: %[[NAN_SEL:.*]] = hivm.hir.vsel ins(%{{.*}}, %{{.*}}, %[[SRC_F16]] : tensor<4x64xi1>, f16, tensor<4x64xf16>) outs(%{{.*}} : tensor<4x64xf16>) -> tensor<4x64xf16>
// CHECK: %[[RED:.*]]:2 = hivm.hir.vreduce {already_initialize_init} <max_with_index_left> ins(%[[NAN_SEL]] : tensor<4x64xf16>) outs(%{{.*}}, %{{.*}} : tensor<4x1xf16>, tensor<4x1xi32>) reduce_dims = [1] -> tensor<4x1xf16>, tensor<4x1xi32>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%[[RED]]#0 : tensor<4x1xf16>) outs(%{{.*}} : tensor<4x1xi8>) round_mode = <trunc> -> tensor<4x1xi8>
// CHECK: %[[GATHER:.*]] = hivm.hir.vgather {hivm.vf_mode = #hivm.vf_mode<SIMT>} ins(%arg1 : tensor<4x64xi32>) indices(%[[RED]]#1 : tensor<4x1xi32>) outs(%{{.*}} : tensor<4x1xi32>) gather_axis = 1 -> tensor<4x1xi32>
// CHECK: %[[COLLAPSED:.*]] = tensor.collapse_shape %[[CAST]] {{\[\[}}0, 1{{\]\]}} : tensor<4x1xi8> into tensor<4xi8>
// CHECK: %[[COLLAPSED_1:.*]] = tensor.collapse_shape %[[GATHER]] {{\[\[}}0, 1{{\]\]}} : tensor<4x1xi32> into tensor<4xi32>
// CHECK: return %[[COLLAPSED]], %[[COLLAPSED_1]] : tensor<4xi8>, tensor<4xi32>
func.func @test_NormalizeToTargetType_reduce_with_index_i8(%arg0: tensor<4x64xi8>, %arg1: tensor<4x64xi32>) -> (tensor<4xi8>, tensor<4xi32>) {
  %0 = tensor.empty() : tensor<4xi8>
  %1 = tensor.empty() : tensor<4xi32>
  %2:2 = hfusion.reduce_with_index {tie_break_left = true, unsigned_src = false} <max> ins(%arg0, %arg1 : tensor<4x64xi8>, tensor<4x64xi32>) outs(%0, %1 : tensor<4xi8>, tensor<4xi32>) dimensions = [1] -> tensor<4xi8>, tensor<4xi32>
  return %2#0, %2#1 : tensor<4xi8>, tensor<4xi32>
}
// CHECK-LABEL: func.func @test_NormalizeToTargetType_gather_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<4x32xi8>
// CHECK: %[[GATHER:.*]] = hivm.hir.vgather {hivm.vf_mode = #hivm.vf_mode<SIMT>} ins(%arg0 : tensor<4x64xi8>) indices(%arg1 : tensor<4x32xi32>) outs(%[[EMPTY]] : tensor<4x32xi8>) gather_axis = 1 -> tensor<4x32xi8>
// CHECK: return %[[GATHER]] : tensor<4x32xi8>
func.func @test_NormalizeToTargetType_gather_i8(%arg0: tensor<4x64xi8>, %arg1: tensor<4x32xi32>) -> tensor<4x32xi8> {
  %0 = tensor.empty() : tensor<4x32xi8>
  %1 = hfusion.gather ins(%arg0, %arg1 : tensor<4x64xi8>, tensor<4x32xi32>) outs(%0 : tensor<4x32xi8>) axis = 1 -> tensor<4x32xi8>
  return %1 : tensor<4x32xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_mod_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<16xi16>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<16xi16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<16xi8>) outs(%[[EMPTY_1]] : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<16xi16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%arg1 : tensor<16xi8>) outs(%[[EMPTY_2]] : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[MOD:.*]] = hivm.hir.vmod ins(%[[CAST]], %[[CAST_1]] : tensor<16xi16>, tensor<16xi16>) outs(%[[EMPTY]] : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<16xi8>
// CHECK: %[[CAST_2:.*]] = hivm.hir.vcast ins(%[[MOD]] : tensor<16xi16>) outs(%[[EMPTY_3]] : tensor<16xi8>) round_mode = <truncwithoverflow> -> tensor<16xi8>
// CHECK: return %[[CAST_2]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_mod_i8(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = hfusion.elemwise_binary {fun = #hfusion.binary_fn<mod>}
          ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
          outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_modui_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<16xi16>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<16xi16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<16xi8>) outs(%[[EMPTY_1]] : tensor<16xi16>) cast = <cast_unsigned> -> tensor<16xi16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<16xi16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%arg1 : tensor<16xi8>) outs(%[[EMPTY_2]] : tensor<16xi16>) cast = <cast_unsigned> -> tensor<16xi16>
// CHECK: %[[MODUI:.*]] = hivm.hir.vmodui ins(%[[CAST]], %[[CAST_1]] : tensor<16xi16>, tensor<16xi16>) outs(%[[EMPTY]] : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<16xi8>
// CHECK: %[[CAST_2:.*]] = hivm.hir.vcast ins(%[[MODUI]] : tensor<16xi16>) outs(%[[EMPTY_3]] : tensor<16xi8>) round_mode = <truncwithoverflow> cast = <cast_unsigned> -> tensor<16xi8>
// CHECK: return %[[CAST_2]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_modui_i8(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = hfusion.elemwise_binary {fun = #hfusion.binary_fn<modui>}
          ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
          outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_add_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<16xi8>
// CHECK: %[[ADD:.*]] = hivm.hir.vadd ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>) outs(%[[EMPTY]] : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[ADD]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_add_i8(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
          ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
          outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_sub_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<16xi8>
// CHECK: %[[SUB:.*]] = hivm.hir.vsub ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>) outs(%[[EMPTY]] : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[SUB]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_sub_i8(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
          ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
          outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_mul_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<16xi8>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<16xf16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<16xi8>) outs(%[[EMPTY_1]] : tensor<16xf16>) -> tensor<16xf16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<16xf32>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%[[CAST]] : tensor<16xf16>) outs(%[[EMPTY_2]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<16xf16>
// CHECK: %[[CAST_2:.*]] = hivm.hir.vcast ins(%arg1 : tensor<16xi8>) outs(%[[EMPTY_3]] : tensor<16xf16>) -> tensor<16xf16>
// CHECK: %[[EMPTY_4:.*]] = tensor.empty() : tensor<16xf32>
// CHECK: %[[CAST_3:.*]] = hivm.hir.vcast ins(%[[CAST_2]] : tensor<16xf16>) outs(%[[EMPTY_4]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[EMPTY_5:.*]] = tensor.empty() : tensor<16xf16>
// CHECK: %[[CAST_4:.*]] = hivm.hir.vcast ins(%[[EMPTY]] : tensor<16xi8>) outs(%[[EMPTY_5]] : tensor<16xf16>) -> tensor<16xf16>
// CHECK: %[[EMPTY_6:.*]] = tensor.empty() : tensor<16xf32>
// CHECK: %[[CAST_5:.*]] = hivm.hir.vcast ins(%[[CAST_4]] : tensor<16xf16>) outs(%[[EMPTY_6]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[MUL:.*]] = hivm.hir.vmul ins(%[[CAST_1]], %[[CAST_3]] : tensor<16xf32>, tensor<16xf32>) outs(%[[CAST_5]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[EMPTY_7:.*]] = tensor.empty() : tensor<16xi32>
// CHECK: %[[CAST_6:.*]] = hivm.hir.vcast ins(%[[MUL]] : tensor<16xf32>) outs(%[[EMPTY_7]] : tensor<16xi32>) round_mode = <truncwithoverflow> -> tensor<16xi32>
// CHECK: %[[EMPTY_8:.*]] = tensor.empty() : tensor<16xi8>
// CHECK: %[[CAST_7:.*]] = hivm.hir.vcast ins(%[[CAST_6]] : tensor<16xi32>) outs(%[[EMPTY_8]] : tensor<16xi8>) round_mode = <trunc> -> tensor<16xi8>
// CHECK: annotation.mark %[[CAST_7]] {overflow_mode = "trunc"} : tensor<16xi8>
// CHECK: return %[[CAST_7]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_mul_i8(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
          ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
          outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeToTargetType_absi_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<16xi8>
// CHECK: %[[ABS:.*]] = hivm.hir.vabs ins(%arg0 : tensor<16xi8>) outs(%[[EMPTY]] : tensor<16xi8>) -> tensor<16xi8>
// CHECK: return %[[ABS]] : tensor<16xi8>
func.func @test_NormalizeToTargetType_absi_i8(%arg0: tensor<16xi8>) -> tensor<16xi8> {
  %dst = tensor.empty() : tensor<16xi8>
  %res = hfusion.elemwise_unary {fun = #hfusion.unary_fn<absi>}
          ins(%arg0 : tensor<16xi8>)
          outs(%dst : tensor<16xi8>) -> tensor<16xi8>
  return %res : tensor<16xi8>
}
// Ascend950: linalg.elemwise_binary {add} i8 → hivm.hir.vadd i8.
// Both HFusion and HIVM skip i8 add normalization on Ascend950.

// CHECK-LABEL: func.func @test_DoNotNormalizeToTargetType_add_i8_ascend950
// CHECK-NOT: hivm.hir.vcast
// CHECK: hivm.hir.vadd ins(%{{.*}}, %{{.*}} : tensor<16xi8>, tensor<16xi8>)
  func.func @test_DoNotNormalizeToTargetType_add_i8_ascend950(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
    %dst = tensor.empty() : tensor<16xi8>
    %res = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
            ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
            outs(%dst : tensor<16xi8>) -> tensor<16xi8>
    return %res : tensor<16xi8>
}

// -----

// Ascend950: linalg.elemwise_binary {sub} i8 → hivm.hir.vsub i8.
// Both HFusion and HIVM skip i8 sub normalization on Ascend950.

// CHECK-LABEL: func.func @test_DoNotNormalizeToTargetType_sub_i8_ascend950
// CHECK-NOT: hivm.hir.vcast
// CHECK: hivm.hir.vsub ins(%{{.*}}, %{{.*}} : tensor<16xi8>, tensor<16xi8>)
  func.func @test_DoNotNormalizeToTargetType_sub_i8_ascend950(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi8> {
    %dst = tensor.empty() : tensor<16xi8>
    %res = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
            ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
            outs(%dst : tensor<16xi8>) -> tensor<16xi8>
    return %res : tensor<16xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeF16ToF32Type_linalg_log_f16
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16xf16>) -> tensor<16xf16>
// CHECK: %[[EMPTY_IN_F32:.*]] = tensor.empty() : tensor<16xf32>
// CHECK: %[[CAST_IN:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<16xf16>) outs(%[[EMPTY_IN_F32]] : tensor<16xf32>)
// CHECK: %[[EMPTY_OUT_F32:.*]] = tensor.empty() : tensor<16xf32>
// CHECK: %[[CAST_OUT:.*]] = hivm.hir.vcast ins(%0 : tensor<16xf16>) outs(%[[EMPTY_OUT_F32]] : tensor<16xf32>)
// CHECK: %[[VLN:.*]] = hivm.hir.vln ins(%[[CAST_IN]] : tensor<16xf32>) outs(%[[CAST_OUT]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[EMPTY_OUT_F16:.*]] = tensor.empty() : tensor<16xf16>
// CHECK: %[[RES:.*]] = hivm.hir.vcast ins(%[[VLN]] : tensor<16xf32>) outs(%[[EMPTY_OUT_F16]] : tensor<16xf16>)
// CHECK: return %[[RES]]
func.func @test_NormalizeF16ToF32Type_linalg_log_f16(%arg0: tensor<16xf16>) -> tensor<16xf16> {
  %0 = tensor.empty() : tensor<16xf16>
  %1 = linalg.elemwise_unary {fun = #linalg.unary_fn<log>}
    ins(%arg0 : tensor<16xf16>)
    outs(%0 : tensor<16xf16>) -> tensor<16xf16>
  return %1 : tensor<16xf16>
}

// vrsqrt is decomposed into vsqrt+vrec by HIVM PrimaryMath before the f16->f32
// type conversion runs, matching the pure HIVM path behavior.
// CHECK-LABEL: func.func @test_NormalizeF16ToF32Type_hfusion_rsqrt_f16
// CHECK-SAME: (%[[ARG0:.*]]: tensor<16xf16>) -> tensor<16xf16>
// CHECK: %[[EMPTY_F16_0:.*]] = tensor.empty() : tensor<16xf16>
// CHECK: %[[EMPTY_F32_0:.*]] = tensor.empty() : tensor<16xf32>
// CHECK: %[[CAST_IN:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<16xf16>) outs(%[[EMPTY_F32_0]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[EMPTY_F32_1:.*]] = tensor.empty() : tensor<16xf32>
// CHECK: %[[CAST_DST:.*]] = hivm.hir.vcast ins(%[[EMPTY_F16_0]] : tensor<16xf16>) outs(%[[EMPTY_F32_1]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[EMPTY_F32_2:.*]] = tensor.empty() : tensor<16xf32>
// CHECK: %[[SQRT:.*]] = hivm.hir.vsqrt ins(%[[CAST_IN]] : tensor<16xf32>) outs(%[[EMPTY_F32_2]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[REC:.*]] = hivm.hir.vrec ins(%[[SQRT]] : tensor<16xf32>) outs(%[[CAST_DST]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[EMPTY_F16_1:.*]] = tensor.empty() : tensor<16xf16>
// CHECK: %[[CAST_BACK:.*]] = hivm.hir.vcast ins(%[[REC]] : tensor<16xf32>) outs(%[[EMPTY_F16_1]] : tensor<16xf16>) -> tensor<16xf16>
// CHECK: return %[[CAST_BACK]]
func.func @test_NormalizeF16ToF32Type_hfusion_rsqrt_f16(%arg0: tensor<16xf16>) -> tensor<16xf16> {
  %0 = tensor.empty() : tensor<16xf16>
  %1 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<rsqrt>}
    ins(%arg0 : tensor<16xf16>)
    outs(%0 : tensor<16xf16>) -> tensor<16xf16>
  return %1 : tensor<16xf16>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCumOpF16ToF32Type_cumsum_f16
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x64xf16>) -> tensor<4x32xf16>
// CHECK: %[[EMPTY_IN_F32:.*]] = tensor.empty() : tensor<4x64xf32>
// CHECK: %[[CAST_IN:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<4x64xf16>) outs(%[[EMPTY_IN_F32]] : tensor<4x64xf32>)
// CHECK: %[[EMPTY_OUT_F32:.*]] = tensor.empty() : tensor<4x32xf32>
// CHECK: %[[CAST_OUT:.*]] = hivm.hir.vcast ins(%0 : tensor<4x32xf16>) outs(%[[EMPTY_OUT_F32]] : tensor<4x32xf32>)
// CHECK: %[[CUMSUM:.*]] = hivm.hir.vcumsum ins(%[[CAST_IN]] : tensor<4x64xf32>) outs(%[[CAST_OUT]] : tensor<4x32xf32>) cum_dims = [0] reverse = true -> tensor<4x32xf32>
// CHECK: %[[EMPTY_OUT_F16:.*]] = tensor.empty() : tensor<4x32xf16>
// CHECK: %[[RES:.*]] = hivm.hir.vcast ins(%[[CUMSUM]] : tensor<4x32xf32>) outs(%[[EMPTY_OUT_F16]] : tensor<4x32xf16>)
// CHECK: return %[[RES]]
func.func @test_NormalizeCumOpF16ToF32Type_cumsum_f16(%arg0: tensor<4x64xf16>) -> tensor<4x32xf16> {
  %0 = tensor.empty() : tensor<4x32xf16>
  %1 = hfusion.cumsum %arg0 : tensor<4x64xf16> cum_dims = [0] reverse = true -> tensor<4x32xf16>
  return %1 : tensor<4x32xf16>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCumOpF16ToF32Type_cumprod_f16
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x64xf16>) -> tensor<4x32xf16>
// CHECK: %[[EMPTY_IN_F32:.*]] = tensor.empty() : tensor<4x64xf32>
// CHECK: %[[CAST_IN:.*]] = hivm.hir.vcast ins(%[[ARG0]] : tensor<4x64xf16>) outs(%[[EMPTY_IN_F32]] : tensor<4x64xf32>)
// CHECK: %[[EMPTY_OUT_F32:.*]] = tensor.empty() : tensor<4x32xf32>
// CHECK: %[[CAST_OUT:.*]] = hivm.hir.vcast ins(%0 : tensor<4x32xf16>) outs(%[[EMPTY_OUT_F32]] : tensor<4x32xf32>)
// CHECK: %[[CUMPROD:.*]] = hivm.hir.vcumprod ins(%[[CAST_IN]] : tensor<4x64xf32>) outs(%[[CAST_OUT]] : tensor<4x32xf32>) cum_dims = [1] reverse = true -> tensor<4x32xf32>
// CHECK: %[[EMPTY_OUT_F16:.*]] = tensor.empty() : tensor<4x32xf16>
// CHECK: %[[RES:.*]] = hivm.hir.vcast ins(%[[CUMPROD]] : tensor<4x32xf32>) outs(%[[EMPTY_OUT_F16]] : tensor<4x32xf16>)
// CHECK: return %[[RES]]
func.func @test_NormalizeCumOpF16ToF32Type_cumprod_f16(%arg0: tensor<4x64xf16>) -> tensor<4x32xf16> {
  %0 = tensor.empty() : tensor<4x32xf16>
  %1 = hfusion.cumprod %arg0 : tensor<4x64xf16> cum_dims = [1] reverse = true -> tensor<4x32xf16>
  return %1 : tensor<4x32xf16>
}

// -----

// The old membase rewrite widened i8 cum-ops to f16/f32 and cast back.
// Regbased targets must leave the op in i8.
// CHECK-LABEL: func.func @test_NormalizeCumOpI8_cumsum_unchanged(
// CHECK-NOT: hivm.hir.vcast
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<4x32xi8>
// CHECK: %[[CUMSUM:.*]] = hivm.hir.vcumsum ins(%arg0 : tensor<4x64xi8>) outs(%[[EMPTY]] : tensor<4x32xi8>) cum_dims = [0] reverse = true -> tensor<4x32xi8>
// CHECK-NOT: hivm.hir.vcast
// CHECK: return %[[CUMSUM]] : tensor<4x32xi8>
func.func @test_NormalizeCumOpI8_cumsum_unchanged(%arg0: tensor<4x64xi8>) -> tensor<4x32xi8> {
  %0 = tensor.empty() : tensor<4x32xi8>
  %1 = hfusion.cumsum %arg0 : tensor<4x64xi8> cum_dims = [0] reverse = true -> tensor<4x32xi8>
  return %1 : tensor<4x32xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCumOpI8_cumprod_unchanged(
// CHECK-NOT: hivm.hir.vcast
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<4x32xi8>
// CHECK: %[[CUMPROD:.*]] = hivm.hir.vcumprod ins(%arg0 : tensor<4x64xi8>) outs(%[[EMPTY]] : tensor<4x32xi8>) cum_dims = [1] reverse = true -> tensor<4x32xi8>
// CHECK-NOT: hivm.hir.vcast
// CHECK: return %[[CUMPROD]] : tensor<4x32xi8>
func.func @test_NormalizeCumOpI8_cumprod_unchanged(%arg0: tensor<4x64xi8>) -> tensor<4x32xi8> {
  %0 = tensor.empty() : tensor<4x32xi8>
  %1 = hfusion.cumprod %arg0 : tensor<4x64xi8> cum_dims = [1] reverse = true -> tensor<4x32xi8>
  return %1 : tensor<4x32xi8>
}

// -----

// CHECK-LABEL: func.func @test_ReduceI1AddToSelectXorCompare_from_hfusion(
// CHECK: %[[CST:.*]] = arith.constant 0 : i16
// CHECK: %[[CST_1:.*]] = arith.constant 1 : i16
// CHECK: %[[ALLOC:.*]] = bufferization.alloc_tensor() : tensor<i1>
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<8xi16>
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[CST_1]] : i16) outs(%[[EMPTY]] : tensor<8xi16>) -> tensor<8xi16>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<8xi16>
// CHECK: %[[FILL_1:.*]] = linalg.fill ins(%[[CST]] : i16) outs(%[[EMPTY_1]] : tensor<8xi16>) -> tensor<8xi16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<8xi16>
// CHECK: %[[SEL:.*]] = hivm.hir.vsel ins(%arg0, %[[FILL]], %[[FILL_1]] : tensor<8xi1>, tensor<8xi16>, tensor<8xi16>) outs(%[[EMPTY_2]] : tensor<8xi16>) -> tensor<8xi16>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<1xi16>
// CHECK: %[[FILL_2:.*]] = linalg.fill ins(%[[CST]] : i16) outs(%[[EMPTY_3]] : tensor<1xi16>) -> tensor<1xi16>
// CHECK: %[[RED:.*]] = hivm.hir.vreduce <xori> ins(%[[SEL]] : tensor<8xi16>) outs(%[[FILL_2]] : tensor<1xi16>) reduce_dims = [0] -> tensor<1xi16>
// CHECK: %[[EMPTY_4:.*]] = tensor.empty() : tensor<1xi1>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[RED]], %[[CST]] : tensor<1xi16>, i16) outs(%[[EMPTY_4]] : tensor<1xi1>) compare_mode = <ne> -> tensor<1xi1>
// CHECK: %[[COLLAPSED:.*]] = tensor.collapse_shape %[[CMP]] [] : tensor<1xi1> into tensor<i1>
// CHECK: return %[[COLLAPSED]] : tensor<i1>
  func.func @test_ReduceI1AddToSelectXorCompare_from_hfusion(%arg0: tensor<8xi1>) -> tensor<i1> {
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

// CHECK-LABEL: func.func @test_ReduceI1AndOrToI16_from_hfusion_any(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[CST_1:.*]] = arith.constant 0 : i16
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<1x1024xf16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<1x1024xi1>) outs(%[[EMPTY]] : tensor<1x1024xf16>) -> tensor<1x1024xf16>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<1x1024xi16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%[[CAST]] : tensor<1x1024xf16>) outs(%[[EMPTY_1]] : tensor<1x1024xi16>) round_mode = <trunc> -> tensor<1x1024xi16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<1x1xi16>
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[CST_1]] : i16) outs(%[[EMPTY_2]] : tensor<1x1xi16>) -> tensor<1x1xi16>
// CHECK: %[[RED:.*]] = hivm.hir.vreduce <min> ins(%[[CAST_1]] : tensor<1x1024xi16>) outs(%[[FILL]] : tensor<1x1xi16>) reduce_dims = [1] -> tensor<1x1xi16>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<1x1xf16>
// CHECK: %[[CAST_2:.*]] = hivm.hir.vcast ins(%[[RED]] : tensor<1x1xi16>) outs(%[[EMPTY_3]] : tensor<1x1xf16>) -> tensor<1x1xf16>
// CHECK: %[[EMPTY_4:.*]] = tensor.empty() : tensor<1x1xf16>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[CST]] : f16) outs(%[[EMPTY_4]] : tensor<1x1xf16>) -> tensor<1x1xf16>
// CHECK: %[[EMPTY_5:.*]] = tensor.empty() : tensor<1x1xi1>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[CAST_2]], %[[BRC]] : tensor<1x1xf16>, tensor<1x1xf16>) outs(%[[EMPTY_5]] : tensor<1x1xi1>) compare_mode = <ne> -> tensor<1x1xi1>
// CHECK: %[[COLLAPSED:.*]] = tensor.collapse_shape %[[CMP]] {{\[\[}}0, 1{{\]\]}} : tensor<1x1xi1> into tensor<1xi1>
// CHECK: return %[[COLLAPSED]] : tensor<1xi1>
  func.func @test_ReduceI1AndOrToI16_from_hfusion_any(%arg0: tensor<1x1024xi1>) -> tensor<1xi1> {
    %dst = tensor.empty() : tensor<1xi1>
    %reduced = linalg.reduce ins(%arg0 : tensor<1x1024xi1>) outs(%dst : tensor<1xi1>) dimensions = [1]
      (%in: i1, %init: i1) {
        %0 = arith.ori %in, %init : i1
        linalg.yield %0 : i1
      }
    return %reduced : tensor<1xi1>
  }

// -----

// CHECK-LABEL: func.func @test_ReduceI1AndOrToI16_from_hfusion_all(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[CST_1:.*]] = arith.constant -1 : i16
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<1x1024xf16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<1x1024xi1>) outs(%[[EMPTY]] : tensor<1x1024xf16>) -> tensor<1x1024xf16>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<1x1024xi16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%[[CAST]] : tensor<1x1024xf16>) outs(%[[EMPTY_1]] : tensor<1x1024xi16>) round_mode = <trunc> -> tensor<1x1024xi16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<1x1xi16>
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[CST_1]] : i16) outs(%[[EMPTY_2]] : tensor<1x1xi16>) -> tensor<1x1xi16>
// CHECK: %[[RED:.*]] = hivm.hir.vreduce <max> ins(%[[CAST_1]] : tensor<1x1024xi16>) outs(%[[FILL]] : tensor<1x1xi16>) reduce_dims = [1] -> tensor<1x1xi16>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<1x1xf16>
// CHECK: %[[CAST_2:.*]] = hivm.hir.vcast ins(%[[RED]] : tensor<1x1xi16>) outs(%[[EMPTY_3]] : tensor<1x1xf16>) -> tensor<1x1xf16>
// CHECK: %[[EMPTY_4:.*]] = tensor.empty() : tensor<1x1xf16>
// CHECK: %[[BRC:.*]] = hivm.hir.vbrc ins(%[[CST]] : f16) outs(%[[EMPTY_4]] : tensor<1x1xf16>) -> tensor<1x1xf16>
// CHECK: %[[EMPTY_5:.*]] = tensor.empty() : tensor<1x1xi1>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[CAST_2]], %[[BRC]] : tensor<1x1xf16>, tensor<1x1xf16>) outs(%[[EMPTY_5]] : tensor<1x1xi1>) compare_mode = <ne> -> tensor<1x1xi1>
// CHECK: %[[COLLAPSED:.*]] = tensor.collapse_shape %[[CMP]] {{\[\[}}0, 1{{\]\]}} : tensor<1x1xi1> into tensor<1xi1>
// CHECK: return %[[COLLAPSED]] : tensor<1xi1>
  func.func @test_ReduceI1AndOrToI16_from_hfusion_all(%arg0: tensor<1x1024xi1>) -> tensor<1xi1> {
    %dst = tensor.empty() : tensor<1xi1>
    %reduced = linalg.reduce ins(%arg0 : tensor<1x1024xi1>) outs(%dst : tensor<1xi1>) dimensions = [1]
      (%in: i1, %init: i1) {
        %0 = arith.andi %in, %init : i1
        linalg.yield %0 : i1
      }
    return %reduced : tensor<1xi1>
  }

// -----

// CHECK-LABEL: func.func @test_ReduceNormalize910_95_from_hfusion_sum_i8(
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<8xi8>
// CHECK: %[[EXPAND:.*]] = tensor.expand_shape %[[EMPTY]] {{\[\[}}0, 1, 2{{\]\]}} output_shape [1, 8, 1] : tensor<8xi8> into tensor<1x8x1xi8>
// CHECK: %[[EMPTY_1:.*]] = tensor.empty() : tensor<5x8x7xi16>
// CHECK: %[[CAST:.*]] = hivm.hir.vcast ins(%arg0 : tensor<5x8x7xi8>) outs(%[[EMPTY_1]] : tensor<5x8x7xi16>) -> tensor<5x8x7xi16>
// CHECK: %[[EMPTY_2:.*]] = tensor.empty() : tensor<1x8x1xi16>
// CHECK: %[[CAST_1:.*]] = hivm.hir.vcast ins(%[[EXPAND]] : tensor<1x8x1xi8>) outs(%[[EMPTY_2]] : tensor<1x8x1xi16>) -> tensor<1x8x1xi16>
// CHECK: %[[RED:.*]] = hivm.hir.vreduce <sum> ins(%[[CAST]] : tensor<5x8x7xi16>) outs(%[[CAST_1]] : tensor<1x8x1xi16>) reduce_dims = [0, 2] -> tensor<1x8x1xi16>
// CHECK: %[[EMPTY_3:.*]] = tensor.empty() : tensor<1x8x1xi8>
// CHECK: %[[CAST_2:.*]] = hivm.hir.vcast ins(%[[RED]] : tensor<1x8x1xi16>) outs(%[[EMPTY_3]] : tensor<1x8x1xi8>) round_mode = <truncwithoverflow> -> tensor<1x8x1xi8>
// CHECK: %[[COLLAPSED:.*]] = tensor.collapse_shape %[[CAST_2]] {{\[\[}}0, 1, 2{{\]\]}} : tensor<1x8x1xi8> into tensor<8xi8>
// CHECK: return %[[COLLAPSED]] : tensor<8xi8>
  func.func @test_ReduceNormalize910_95_from_hfusion_sum_i8(%arg0: tensor<5x8x7xi8>) -> tensor<8xi8> {
    %dst = tensor.empty() : tensor<8xi8>
    %reduced = linalg.reduce ins(%arg0 : tensor<5x8x7xi8>) outs(%dst : tensor<8xi8>) dimensions = [0, 2]
      (%in: i8, %init: i8) {
        %0 = arith.addi %in, %init : i8
        linalg.yield %0 : i8
      }
    return %reduced : tensor<8xi8>
}

// -----

// The I1SelectTemplate is only registered on regbased architectures.
// CHECK-LABEL: func.func @test_NormalizeToTargetType_select_i1
// CHECK: %[[TRUE_I16:.*]] = hivm.hir.vsel ins(%arg1, %{{.*}}, %{{.*}} : tensor<16xi1>, tensor<16xi16>, tensor<16xi16>) outs(%{{.*}} : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[FALSE_I16:.*]] = hivm.hir.vsel ins(%arg2, %{{.*}}, %{{.*}} : tensor<16xi1>, tensor<16xi16>, tensor<16xi16>) outs(%{{.*}} : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[SEL_I16:.*]] = hivm.hir.vsel ins(%arg0, %[[TRUE_I16]], %[[FALSE_I16]] : tensor<16xi1>, tensor<16xi16>, tensor<16xi16>) outs(%{{.*}} : tensor<16xi16>) -> tensor<16xi16>
// CHECK: %[[CMP:.*]] = hivm.hir.vcmp ins(%[[SEL_I16]], {{.*}} : tensor<16xi16>, tensor<16xi16>) outs(%{{.*}} : tensor<16xi1>) compare_mode = <ne> -> tensor<16xi1>
// CHECK: return %[[CMP]]
  func.func @test_NormalizeToTargetType_select_i1(%arg0: tensor<16xi1>, %arg1: tensor<16xi1>, %arg2: tensor<16xi1>) -> tensor<16xi1> {
    %dst = tensor.empty() : tensor<16xi1>
    %res = hfusion.select
      ins(%arg0, %arg1, %arg2 : tensor<16xi1>, tensor<16xi1>, tensor<16xi1>)
      outs(%dst : tensor<16xi1>) -> tensor<16xi1>
    return %res : tensor<16xi1>
  }
