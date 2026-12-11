// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 --hfusion-normalize-ops %s -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @test_NormalizeXor_xori(
// CHECK: %[[BIN:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vxor>} ins(%arg0, %arg1 : tensor<512xi16>, tensor<512xi16>) outs(%{{.*}} : tensor<512xi16>) -> tensor<512xi16>
// CHECK: return %[[BIN]] : tensor<512xi16>
func.func @test_NormalizeXor_xori(%arg0: tensor<512xi16>, %arg1: tensor<512xi16>) -> tensor<512xi16> {
    %0 = tensor.empty() : tensor<512xi16>
    %1 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vxor>} ins(%arg0, %arg1 : tensor<512xi16>, tensor<512xi16>) outs(%0 : tensor<512xi16>) -> tensor<512xi16>
    return %1 : tensor<512xi16>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeShiftI8ToI16_i8_shrsi(
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<32xi8>) outs(%{{.*}} : tensor<32xi16>) -> tensor<32xi16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg1 : tensor<32xi8>) outs(%{{.*}} : tensor<32xi16>) -> tensor<32xi16>
// CHECK: %[[BIN:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrsi>} ins(%[[CAST]], %[[CAST_1]] : tensor<32xi16>, tensor<32xi16>) outs(%{{.*}} : tensor<32xi16>) -> tensor<32xi16>
// CHECK: %[[CAST_2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%[[BIN]] : tensor<32xi16>) outs(%{{.*}} : tensor<32xi8>) -> tensor<32xi8>
// CHECK: return %[[CAST_2]] : tensor<32xi8>
func.func @test_NormalizeShiftI8ToI16_i8_shrsi(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  %0 = tensor.empty() : tensor<32xi8>
  %1 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrsi>} ins(%arg0, %arg1 : tensor<32xi8>, tensor<32xi8>) outs(%0 : tensor<32xi8>) -> tensor<32xi8>
  return %1 : tensor<32xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeShiftI8ToI16_i8_shrui(
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<32xi8>) outs(%{{.*}} : tensor<32xi16>) -> tensor<32xi16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg1 : tensor<32xi8>) outs(%{{.*}} : tensor<32xi16>) -> tensor<32xi16>
// CHECK: %[[BIN:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrui>} ins(%[[CAST]], %[[CAST_1]] : tensor<32xi16>, tensor<32xi16>) outs(%{{.*}} : tensor<32xi16>) -> tensor<32xi16>
// CHECK: %[[CAST_2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%[[BIN]] : tensor<32xi16>) outs(%{{.*}} : tensor<32xi8>) -> tensor<32xi8>
// CHECK: return %[[CAST_2]] : tensor<32xi8>
func.func @test_NormalizeShiftI8ToI16_i8_shrui(%arg0: tensor<32xi8>, %arg1: tensor<32xi8>) -> tensor<32xi8> {
  %0 = tensor.empty() : tensor<32xi8>
  %1 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrui>} ins(%arg0, %arg1 : tensor<32xi8>, tensor<32xi8>) outs(%0 : tensor<32xi8>) -> tensor<32xi8>
  return %1 : tensor<32xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeShiftI8ToI16_i8_shift(
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<200xi8>) outs(%{{.*}} : tensor<200xi16>) -> tensor<200xi16>
// CHECK: %[[CAST_1:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg1 : tensor<200xi8>) outs(%{{.*}} : tensor<200xi16>) -> tensor<200xi16>
// CHECK: %[[BIN:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shli>} ins(%[[CAST]], %[[CAST_1]] : tensor<200xi16>, tensor<200xi16>) outs(%{{.*}} : tensor<200xi16>) -> tensor<200xi16>
// CHECK: %[[CAST_2:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%[[BIN]] : tensor<200xi16>) outs(%{{.*}} : tensor<200xi8>) -> tensor<200xi8>
// CHECK: return %[[CAST_2]] : tensor<200xi8>
func.func @test_NormalizeShiftI8ToI16_i8_shift(%arg0: tensor<200xi8>, %arg1: tensor<200xi8>) -> tensor<200xi8>{
  %0 = tensor.empty() : tensor<200xi8>
  %1 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shli>} ins(%arg0, %arg1: tensor<200xi8>, tensor<200xi8>) outs(%0 : tensor<200xi8>) -> tensor<200xi8>
  return %1 : tensor<200xi8>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCmpToCast_hfusion_compare_neq_ops(
// CHECK: %[[CST:.*]] = arith.constant 0 : i64
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[CST]] : i64) outs(%{{.*}} : tensor<1024xi64>) -> tensor<1024xi64>
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%arg0, %[[FILL]] : tensor<1024xi64>, tensor<1024xi64>) outs(%arg1 : tensor<1024xi1>) -> tensor<1024xi1>
// CHECK: return %[[CMP]] : tensor<1024xi1>
func.func @test_NormalizeCmpToCast_hfusion_compare_neq_ops(
  %src1 : tensor<1024xi64>,  %dst : tensor<1024xi1>) ->  tensor<1024xi1> {
  %c0_i64 = arith.constant 0 : i64
  %0 = tensor.empty() : tensor<1024xi64>
  %1 = linalg.fill ins(%c0_i64 : i64) outs(%0 : tensor<1024xi64>) -> tensor<1024xi64>
  %ret = hfusion.compare {compare_fn  = #hfusion.compare_fn<vne>}
    ins(%src1, %1 : tensor<1024xi64>, tensor<1024xi64>)
    outs(%dst : tensor<1024xi1>)
    -> tensor<1024xi1>
  return %ret : tensor<1024xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCmpToCast_hfusion_compare_neq_ops_left_zero(
// CHECK: %[[CST:.*]] = arith.constant 0 : i64
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[CST]] : i64) outs(%{{.*}} : tensor<1024xi64>) -> tensor<1024xi64>
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%[[FILL]], %arg0 : tensor<1024xi64>, tensor<1024xi64>) outs(%arg1 : tensor<1024xi1>) -> tensor<1024xi1>
// CHECK: return %[[CMP]] : tensor<1024xi1>
func.func @test_NormalizeCmpToCast_hfusion_compare_neq_ops_left_zero(
  %src1 : tensor<1024xi64>,  %dst : tensor<1024xi1>) ->  tensor<1024xi1> {
  %c0_i64 = arith.constant 0 : i64
  %0 = tensor.empty() : tensor<1024xi64>
  %1 = linalg.fill ins(%c0_i64 : i64) outs(%0 : tensor<1024xi64>) -> tensor<1024xi64>
  %ret = hfusion.compare {compare_fn  = #hfusion.compare_fn<vne>}
    ins(%1, %src1 : tensor<1024xi64>, tensor<1024xi64>)
    outs(%dst : tensor<1024xi1>)
    -> tensor<1024xi1>
  return %ret : tensor<1024xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCmpVne_normalize_compare_neq_to_Not_eq(
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%arg0, %arg1 : tensor<1024xi64>, tensor<1024xi64>) outs(%arg2 : tensor<1024xi1>) -> tensor<1024xi1>
// CHECK: return %[[CMP]] : tensor<1024xi1>
func.func @test_NormalizeCmpVne_normalize_compare_neq_to_Not_eq(
  %src1 : tensor<1024xi64>, %src2 : tensor<1024xi64>,  %dst : tensor<1024xi1>) ->  tensor<1024xi1> {
  %ret = hfusion.compare {compare_fn  = #hfusion.compare_fn<vne>}
    ins(%src1, %src2 : tensor<1024xi64>, tensor<1024xi64>)
    outs(%dst : tensor<1024xi1>)
    -> tensor<1024xi1>
  return %ret : tensor<1024xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCmpVne_normalize_f32_compare_neq_to_Not_eq(
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%arg0, %arg1 : tensor<128xf32>, tensor<128xf32>) outs(%arg2 : tensor<128xi1>) -> tensor<128xi1>
// CHECK: return %[[CMP]] : tensor<128xi1>
func.func @test_NormalizeCmpVne_normalize_f32_compare_neq_to_Not_eq(
  %src1 : tensor<128xf32>, %src2 : tensor<128xf32>,  %dst : tensor<128xi1>) ->  tensor<128xi1> {
  %ret = hfusion.compare {compare_fn  = #hfusion.compare_fn<vne>}
    ins(%src1, %src2 : tensor<128xf32>, tensor<128xf32>)
    outs(%dst : tensor<128xi1>)
    -> tensor<128xi1>
  return %ret : tensor<128xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCmpVne_triton_where_hfusion_compare_select(
// CHECK: %[[CST:.*]] = arith.constant 0 : i8
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[CST]] : i8) outs(%{{.*}} : tensor<8x8x4xi8>) -> tensor<8x8x4xi8>
// CHECK: %[[REINTERP:.*]] = memref.reinterpret_cast %arg1 to offset: [0], sizes: [8, 8, 4], strides: [32, 4, 1] : memref<?xi8> to memref<8x8x4xi8, strided<[32, 4, 1]>>
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<8x8x4xi8>
// CHECK: memref.copy %[[REINTERP]], %[[ALLOC]] : memref<8x8x4xi8, strided<[32, 4, 1]>> to memref<8x8x4xi8>
// CHECK: %[[TO_TENSOR:.*]] = bufferization.to_tensor %[[ALLOC]] restrict writable : memref<8x8x4xi8>
// CHECK: %[[REINTERP_1:.*]] = memref.reinterpret_cast %arg2 to offset: [0], sizes: [8, 8, 4], strides: [32, 4, 1] : memref<?xi8> to memref<8x8x4xi8, strided<[32, 4, 1]>>
// CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<8x8x4xi8>
// CHECK: memref.copy %[[REINTERP_1]], %[[ALLOC_1]] : memref<8x8x4xi8, strided<[32, 4, 1]>> to memref<8x8x4xi8>
// CHECK: %[[TO_TENSOR_1:.*]] = bufferization.to_tensor %[[ALLOC_1]] restrict writable : memref<8x8x4xi8>
// CHECK: %[[REINTERP_2:.*]] = memref.reinterpret_cast %arg3 to offset: [0], sizes: [8, 8, 4], strides: [32, 4, 1] : memref<?xi8> to memref<8x8x4xi8, strided<[32, 4, 1]>>
// CHECK: %[[ALLOC_2:.*]] = memref.alloc() : memref<8x8x4xi8>
// CHECK: memref.copy %[[REINTERP_2]], %[[ALLOC_2]] : memref<8x8x4xi8, strided<[32, 4, 1]>> to memref<8x8x4xi8>
// CHECK: %[[TO_TENSOR_2:.*]] = bufferization.to_tensor %[[ALLOC_2]] restrict writable : memref<8x8x4xi8>
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%[[TO_TENSOR_2]], %[[FILL]] : tensor<8x8x4xi8>, tensor<8x8x4xi8>) outs(%{{.*}} : tensor<8x8x4xi1>) -> tensor<8x8x4xi1>
// CHECK: %[[SEL:.*]] = hfusion.select ins(%[[CMP]], %[[TO_TENSOR]], %[[TO_TENSOR_1]] : tensor<8x8x4xi1>, tensor<8x8x4xi8>, tensor<8x8x4xi8>) outs(%{{.*}} : tensor<8x8x4xi8>) -> tensor<8x8x4xi8>
// CHECK: %[[REINTERP_3:.*]] = memref.reinterpret_cast %arg0 to offset: [0], sizes: [8, 8, 4], strides: [32, 4, 1] : memref<?xi8> to memref<8x8x4xi8, strided<[32, 4, 1]>>
// CHECK: %[[MCAST:.*]] = memref.cast %[[REINTERP_3]] : memref<8x8x4xi8, strided<[32, 4, 1]>> to memref<8x8x4xi8, strided<[?, ?, ?], offset: ?>>
// CHECK: bufferization.materialize_in_destination %[[SEL]] in writable %[[MCAST]] : (tensor<8x8x4xi8>, memref<8x8x4xi8, strided<[?, ?, ?], offset: ?>>) -> ()
// CHECK: return
func.func @test_NormalizeCmpVne_triton_where_hfusion_compare_select(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi8>, %arg3: memref<?xi8>, %arg4: memref<?xi8>, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32) attributes {global_kernel = "local"} {
  %c0_i8 = arith.constant 0 : i8
  %0 = tensor.empty() : tensor<8x8x4xi8>
  %1 = linalg.fill ins(%c0_i8 : i8) outs(%0 : tensor<8x8x4xi8>) -> tensor<8x8x4xi8>
  %reinterpret_cast = memref.reinterpret_cast %arg1 to offset: [0], sizes: [8, 8, 4], strides: [32, 4, 1] : memref<?xi8> to memref<8x8x4xi8, strided<[32, 4, 1]>>
  %alloc = memref.alloc() : memref<8x8x4xi8>
  memref.copy %reinterpret_cast, %alloc : memref<8x8x4xi8, strided<[32, 4, 1]>> to memref<8x8x4xi8>
  %2 = bufferization.to_tensor %alloc restrict writable : memref<8x8x4xi8>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [8, 8, 4], strides: [32, 4, 1] : memref<?xi8> to memref<8x8x4xi8, strided<[32, 4, 1]>>
  %alloc_1 = memref.alloc() : memref<8x8x4xi8>
  memref.copy %reinterpret_cast_0, %alloc_1 : memref<8x8x4xi8, strided<[32, 4, 1]>> to memref<8x8x4xi8>
  %3 = bufferization.to_tensor %alloc_1 restrict writable : memref<8x8x4xi8>
  %reinterpret_cast_2 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [8, 8, 4], strides: [32, 4, 1] : memref<?xi8> to memref<8x8x4xi8, strided<[32, 4, 1]>>
  %alloc_3 = memref.alloc() : memref<8x8x4xi8>
  memref.copy %reinterpret_cast_2, %alloc_3 : memref<8x8x4xi8, strided<[32, 4, 1]>> to memref<8x8x4xi8>
  %4 = bufferization.to_tensor %alloc_3 restrict writable : memref<8x8x4xi8>
  %5 = tensor.empty() : tensor<8x8x4xi1>
  %6 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%4, %1 : tensor<8x8x4xi8>, tensor<8x8x4xi8>) outs(%5 : tensor<8x8x4xi1>) -> tensor<8x8x4xi1>
  %7 = hfusion.select ins(%6, %2, %3 : tensor<8x8x4xi1>, tensor<8x8x4xi8>, tensor<8x8x4xi8>) outs(%0 : tensor<8x8x4xi8>) -> tensor<8x8x4xi8>
  %reinterpret_cast_4 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [8, 8, 4], strides: [32, 4, 1] : memref<?xi8> to memref<8x8x4xi8, strided<[32, 4, 1]>>
  %cast = memref.cast %reinterpret_cast_4 : memref<8x8x4xi8, strided<[32, 4, 1]>> to memref<8x8x4xi8, strided<[?, ?, ?], offset: ?>>
  bufferization.materialize_in_destination %7 in writable %cast : (tensor<8x8x4xi8>, memref<8x8x4xi8, strided<[?, ?, ?], offset: ?>>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @test_NormalizeI8I32Cmp_normalize_i8_hfusion_compare(
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>) outs(%{{.*}} : tensor<16xi1>) -> tensor<16xi1>
// CHECK: return %[[CMP]] : tensor<16xi1>
func.func @test_NormalizeI8I32Cmp_normalize_i8_hfusion_compare(%arg0: tensor<16xi8>, %arg1: tensor<16xi8>) -> tensor<16xi1> {
  %dst1 = tensor.empty() : tensor<16xi1>
  %dst2 = tensor.empty() : tensor<16xi1>
  %res1 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>}
    ins(%arg0, %arg1 : tensor<16xi8>, tensor<16xi8>)
    outs(%dst1 : tensor<16xi1>) -> tensor<16xi1>
  return %res1 : tensor<16xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeI8I32Cmp_normalize_i32_hfusion_compare(
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<veq>} ins(%arg0, %arg1 : tensor<16xi32>, tensor<16xi32>) outs(%{{.*}} : tensor<16xi1>) -> tensor<16xi1>
// CHECK: %[[CMP_1:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%arg0, %arg0 : tensor<16xi32>, tensor<16xi32>) outs(%{{.*}} : tensor<16xi1>) -> tensor<16xi1>
// CHECK: return %[[CMP]], %[[CMP_1]] : tensor<16xi1>, tensor<16xi1>
func.func @test_NormalizeI8I32Cmp_normalize_i32_hfusion_compare(%arg0: tensor<16xi32>, %arg1: tensor<16xi32>) -> (tensor<16xi1>, tensor<16xi1>) {
  %dst1 = tensor.empty() : tensor<16xi1>
  %dst2 = tensor.empty() : tensor<16xi1>
  %res1 = hfusion.compare {compare_fn = #hfusion.compare_fn<veq>}
    ins(%arg0, %arg1 : tensor<16xi32>, tensor<16xi32>)
    outs(%dst1 : tensor<16xi1>) -> tensor<16xi1>
  %res2 = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>}
    ins(%arg0, %arg0 : tensor<16xi32>, tensor<16xi32>)
    outs(%dst2 : tensor<16xi1>) -> tensor<16xi1>
  return %res1, %res2 : tensor<16xi1>, tensor<16xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeI8I32Cmp_normalize_i32_hfusion_compare_vlt(
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%arg0, %arg1 : tensor<16xi32>, tensor<16xi32>) outs(%{{.*}} : tensor<16xi1>) -> tensor<16xi1>
// CHECK: return %[[CMP]] : tensor<16xi1>
func.func @test_NormalizeI8I32Cmp_normalize_i32_hfusion_compare_vlt(%arg0: tensor<16xi32>, %arg1: tensor<16xi32>) -> tensor<16xi1> {
  %dst = tensor.empty() : tensor<16xi1>
  %res = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>}
    ins(%arg0, %arg1 : tensor<16xi32>, tensor<16xi32>)
    outs(%dst : tensor<16xi1>) -> tensor<16xi1>
  return %res : tensor<16xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeI8I32Cmp_normalize_i32_hfusion_compare_dynamic(
// CHECK: hfusion.compare {fun = #hfusion.compare_fn<veq>} ins(%[[ARG0:.*]], %[[ARG1:.*]] : tensor<?x?xi32>, tensor<?x?xi32>)
func.func @test_NormalizeI8I32Cmp_normalize_i32_hfusion_compare_dynamic(%arg0: tensor<?x?xi32>) -> (tensor<?x?xi32>, tensor<?x?xi1>) attributes {OperatorType = "Default", compute_capability = "", frontend_symbol = {input_0 = ["s93", "s94"], output_0 = ["s93", "s94"], output_1 = ["s93", "s94"]}, hacc.function_kind = #hacc.function_kind<HOST>, mindspore_kernel, process = "aicore"} {
  %c0_i32 = arith.constant 0 : i32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32319_i32 = arith.constant 32319 : i32
  %dim = tensor.dim %arg0, %c0 : tensor<?x?xi32>
  %dim_0 = tensor.dim %arg0, %c1 : tensor<?x?xi32>
  %0 = tensor.empty(%dim, %dim_0) : tensor<?x?xi32>
  %1 = linalg.fill ins(%c0_i32 : i32) outs(%0 : tensor<?x?xi32>) -> tensor<?x?xi32>
  %2 = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%arg0, %1 : tensor<?x?xi32>, tensor<?x?xi32>) outs(%0 : tensor<?x?xi32>) -> tensor<?x?xi32>
  %3 = tensor.empty(%dim, %dim_0) : tensor<?x?xi32>
  %4 = linalg.fill ins(%c32319_i32 : i32) outs(%3 : tensor<?x?xi32>) -> tensor<?x?xi32>
  %5 = linalg.elemwise_binary {fun = #linalg.binary_fn<min_signed>} ins(%2, %4 : tensor<?x?xi32>, tensor<?x?xi32>) outs(%3 : tensor<?x?xi32>) -> tensor<?x?xi32>
  %6 = tensor.empty(%dim, %dim_0) : tensor<?x?xi1>
  %7 = hfusion.compare {fun = #hfusion.compare_fn<veq>} ins(%arg0, %5 : tensor<?x?xi32>, tensor<?x?xi32>) outs(%6 : tensor<?x?xi1>) -> tensor<?x?xi1>
  return %5, %7 : tensor<?x?xi32>, tensor<?x?xi1>
}

// -----

// CHECK-LABEL: @test_NormalizeI8I32Cmp_select_i1_to_i16_compare
// CHECK: hfusion.select
// CHECK: hfusion.select
// CHECK: hfusion.select
// CHECK: hfusion.compare
func.func @test_NormalizeI8I32Cmp_select_i1_to_i16_compare(
  %arg0: tensor<8xi1> {hacc.arg_type = #hacc.arg_type<sync_block_lock>},
  %arg1: tensor<8xi1>,
  %arg2: tensor<8xi1>) -> tensor<8xi1> {
  %out = tensor.empty() : tensor<8xi1>
  %0 = hfusion.select
      ins(%arg0, %arg1, %arg2 : tensor<8xi1>, tensor<8xi1>, tensor<8xi1>)
      outs(%out : tensor<8xi1>) -> tensor<8xi1>
  return %0 : tensor<8xi1>
}

// -----

// CHECK-LABEL: @test_NormalizeCmpOp_compare_i1
// CHECK: %[[ret:.*]] = hfusion.compare  {compare_fn = #hfusion.compare_fn<vlt>} ins(%[[in1:.*]], %[[in2:.*]] : tensor<16x32xf16>, tensor<16x32xf16>)
func.func @test_NormalizeCmpOp_compare_i1(%arg0: tensor<16x32xi1>,%arg1: tensor<16x32xi1>,  %dst : tensor<16x32xi1>) -> (tensor<16x32xi1>) {
  %ret = hfusion.compare {compare_fn  = #hfusion.compare_fn<vlt>}
    ins(%arg0, %arg1 : tensor<16x32xi1>, tensor<16x32xi1>)
    outs(%dst : tensor<16x32xi1>)
    -> tensor<16x32xi1>
  return %ret : tensor<16x32xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeCmpOp_remove_overflow_annotation
// CHECK: %[[RET:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%[[IN1:.*]], %[[IN2:.*]] : tensor<8xf32>, tensor<8xf32>) outs(%[[DST:.*]] : tensor<8xi1>) -> tensor<8xi1>
// CHECK-NOT: annotation.mark
// CHECK: return %[[RET]] : tensor<8xi1>
func.func @test_NormalizeCmpOp_remove_overflow_annotation(%arg0: tensor<8xf32>, %arg1: tensor<8xf32>, %dst: tensor<8xi1>) -> tensor<8xi1> {
  %ret = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>}
    ins(%arg0, %arg1 : tensor<8xf32>, tensor<8xf32>)
    outs(%dst : tensor<8xi1>)
    -> tensor<8xi1>
  annotation.mark %ret {overflow_mode = "trunc"} : tensor<8xi1>
  return %ret : tensor<8xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeIsInf_isinf(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[CST_1:.*]] = arith.constant -1 : i32
// CHECK: %[[CST_2:.*]] = arith.constant 1 : i32
// CHECK: %[[CST_3:.*]] = arith.constant -2139095040 : i32
// CHECK: %[[CST_4:.*]] = arith.constant 2147483647 : i32
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[CST_4]] : i32) outs(%{{.*}} : tensor<8192xi32>) -> tensor<8192xi32>
// CHECK: %[[BITCAST:.*]] = hfusion.bitcast ins(%{{.*}} : tensor<8192xf32>) outs(%{{.*}} : tensor<8192xi32>) -> tensor<8192xi32>
// CHECK: %[[BIN:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%[[BITCAST]], %[[FILL]] : tensor<8192xi32>, tensor<8192xi32>) outs(%{{.*}} : tensor<8192xi32>) -> tensor<8192xi32>
// CHECK: %[[BIN_1:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[BIN]], %[[CST_3]] : tensor<8192xi32>, i32) outs(%{{.*}} : tensor<8192xi32>) -> tensor<8192xi32>
// CHECK: %[[BITCAST_1:.*]] = hfusion.bitcast ins(%[[BIN_1]] : tensor<8192xi32>) outs(%{{.*}} : tensor<8192xf32>) -> tensor<8192xf32>
// CHECK: %[[UN:.*]] = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%[[BITCAST_1]] : tensor<8192xf32>) outs(%{{.*}} : tensor<8192xf32>) -> tensor<8192xf32>
// CHECK: %[[BITCAST_2:.*]] = hfusion.bitcast ins(%[[UN]] : tensor<8192xf32>) outs(%{{.*}} : tensor<8192xi32>) -> tensor<8192xi32>
// CHECK: %[[BIN_2:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<min_signed>} ins(%[[BITCAST_2]], %[[CST_2]] : tensor<8192xi32>, i32) outs(%{{.*}} : tensor<8192xi32>) -> tensor<8192xi32>
// CHECK: %[[BIN_3:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[BIN_2]], %[[CST_1]] : tensor<8192xi32>, i32) outs(%[[BIN_2]] : tensor<8192xi32>) -> tensor<8192xi32>
// CHECK: %[[BIN_4:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[BIN_3]], %[[CST_2]] : tensor<8192xi32>, i32) outs(%[[BIN_3]] : tensor<8192xi32>) -> tensor<8192xi32>
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = false, round_mode = #hfusion.round_mode<rint>} ins(%[[BIN_4]] : tensor<8192xi32>) outs(%{{.*}} : tensor<8192xf32>) -> tensor<8192xf32>
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%[[CAST]], %[[CST]] : tensor<8192xf32>, f32) outs(%{{.*}} : tensor<8192xi1>) -> tensor<8192xi1>
// CHECK: return %[[CMP]] : tensor<8192xi1>
func.func @test_NormalizeIsInf_isinf() -> tensor<8192xi1> {
  %0 = tensor.empty() : tensor<8192xf32>
  %2 = hfusion.isinf %0 : tensor<8192xf32> -> tensor<8192xi1>
  return %2 : tensor<8192xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeIsInf_isinf_f16(
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f16
// CHECK: %[[CST_1:.*]] = arith.constant -1 : i16
// CHECK: %[[CST_2:.*]] = arith.constant 1 : i16
// CHECK: %[[CST_3:.*]] = arith.constant -31744 : i16
// CHECK: %[[CST_4:.*]] = arith.constant 32767 : i16
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[CST_4]] : i16) outs(%{{.*}} : tensor<256xi16>) -> tensor<256xi16>
// CHECK: %[[BITCAST:.*]] = hfusion.bitcast ins(%{{.*}} : tensor<256xf16>) outs(%{{.*}} : tensor<256xi16>) -> tensor<256xi16>
// CHECK: %[[BIN:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%[[BITCAST]], %[[FILL]] : tensor<256xi16>, tensor<256xi16>) outs(%{{.*}} : tensor<256xi16>) -> tensor<256xi16>
// CHECK: %[[BIN_1:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[BIN]], %[[CST_3]] : tensor<256xi16>, i16) outs(%{{.*}} : tensor<256xi16>) -> tensor<256xi16>
// CHECK: %[[BITCAST_1:.*]] = hfusion.bitcast ins(%[[BIN_1]] : tensor<256xi16>) outs(%{{.*}} : tensor<256xf16>) -> tensor<256xf16>
// CHECK: %[[UN:.*]] = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%[[BITCAST_1]] : tensor<256xf16>) outs(%{{.*}} : tensor<256xf16>) -> tensor<256xf16>
// CHECK: %[[BITCAST_2:.*]] = hfusion.bitcast ins(%[[UN]] : tensor<256xf16>) outs(%{{.*}} : tensor<256xi16>) -> tensor<256xi16>
// CHECK: %[[BIN_2:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<min_signed>} ins(%[[BITCAST_2]], %[[CST_2]] : tensor<256xi16>, i16) outs(%{{.*}} : tensor<256xi16>) -> tensor<256xi16>
// CHECK: %[[BIN_3:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[BIN_2]], %[[CST_1]] : tensor<256xi16>, i16) outs(%[[BIN_2]] : tensor<256xi16>) -> tensor<256xi16>
// CHECK: %[[BIN_4:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[BIN_3]], %[[CST_2]] : tensor<256xi16>, i16) outs(%[[BIN_3]] : tensor<256xi16>) -> tensor<256xi16>
// CHECK: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = false, round_mode = #hfusion.round_mode<rint>} ins(%[[BIN_4]] : tensor<256xi16>) outs(%{{.*}} : tensor<256xf16>) -> tensor<256xf16>
// CHECK: %[[CMP:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%[[CAST]], %[[CST]] : tensor<256xf16>, f16) outs(%{{.*}} : tensor<256xi1>) -> tensor<256xi1>
// CHECK: return %[[CMP]] : tensor<256xi1>
func.func @test_NormalizeIsInf_isinf_f16() -> tensor<256xi1> {
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hfusion.isinf %0 : tensor<256xf16> -> tensor<256xi1>
  return %1 : tensor<256xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeIsInf_isinf_bf16
// CHECK: %[[NEGINF:.*]] = arith.constant -31744 : i16
// CHECK: %[[MASKVAL:.*]] = arith.constant 32767 : i16
// CHECK: %[[VDUPOP:.*]] = linalg.fill ins(%[[MASKVAL]] : i16) outs(%[[MASKRES:.*]] : tensor<128xi16>) -> tensor<128xi16>
// CHECK: %[[BITCASTINPUT:.*]] = hfusion.bitcast ins(%{{.*}} : tensor<128xbf16>) outs(%[[BITCASTOUT:.*]] : tensor<128xi16>) -> tensor<128xi16>
// CHECK: %[[VADDOP:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%{{.*}}, %[[NEGINF]] : tensor<128xi16>, i16) outs(%[[VADDRES:.*]] : tensor<128xi16>) -> tensor<128xi16>
// CHECK: %[[BITCASTADD:.*]] = hfusion.bitcast ins(%[[VADDOP]] : tensor<128xi16>) outs(%[[BITCASTADDOUT:.*]] : tensor<128xbf16>) -> tensor<128xbf16>
// CHECK: %[[VABSOP:.*]] = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%[[BITCASTADD]] : tensor<128xbf16>) outs(%[[ABSOUT:.*]] : tensor<128xbf16>) -> tensor<128xbf16>
// CHECK: return %[[RES:.*]] : tensor<128xi1>
func.func @test_NormalizeIsInf_isinf_bf16() -> tensor<128xi1> {
  %0 = tensor.empty() : tensor<128xbf16>
  %1 = hfusion.isinf %0 : tensor<128xbf16> -> tensor<128xi1>
  return %1 : tensor<128xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeIsNan_isnan(
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK: %[[ONE:.*]] = arith.constant 1 : i32
// CHECK: %[[NEG_INF:.*]] = arith.constant -2139095040 : i32
// CHECK: %[[MASK:.*]] = arith.constant 2147483647 : i32
// CHECK: %[[INPUT:.*]] = tensor.empty() : tensor<8192xf32>
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[MASK]] : i32) outs(%{{.*}} : tensor<8192xi32>) -> tensor<8192xi32>
// CHECK: %[[BITS:.*]] = hfusion.bitcast ins(%[[INPUT]] : tensor<8192xf32>) outs(%{{.*}} : tensor<8192xi32>) -> tensor<8192xi32>
// CHECK: %[[ABS_BITS:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%[[BITS]], %[[FILL]] : tensor<8192xi32>, tensor<8192xi32>)
// CHECK: %[[DELTA:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[ABS_BITS]], %[[NEG_INF]] : tensor<8192xi32>, i32)
// CHECK: %[[MIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<min_signed>} ins(%[[DELTA]], %[[ONE]] : tensor<8192xi32>, i32)
// CHECK: %[[MAX:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%[[MIN]], %[[ZERO]] : tensor<8192xi32>, i32)
// CHECK: %[[CAST:.*]] = hfusion.cast {{.*}} ins(%[[MAX]] : tensor<8192xi32>) outs(%{{.*}} : tensor<8192xf32>) -> tensor<8192xf32>
// CHECK: %[[RESULT:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%[[CAST]], %{{.*}} : tensor<8192xf32>, f32)
// CHECK: return %[[RESULT]]
func.func @test_NormalizeIsNan_isnan() -> tensor<8192xi1> {
  %0 = tensor.empty() : tensor<8192xf32>
  %2 = hfusion.isnan %0 : tensor<8192xf32> -> tensor<8192xi1>
  return %2 : tensor<8192xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeIsNan_isnan_f16(
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i16
// CHECK: %[[ONE:.*]] = arith.constant 1 : i16
// CHECK: %[[NEG_INF:.*]] = arith.constant -31744 : i16
// CHECK: %[[MASK:.*]] = arith.constant 32767 : i16
// CHECK: %[[INPUT:.*]] = tensor.empty() : tensor<256xf16>
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[MASK]] : i16) outs(%{{.*}} : tensor<256xi16>) -> tensor<256xi16>
// CHECK: %[[BITS:.*]] = hfusion.bitcast ins(%[[INPUT]] : tensor<256xf16>) outs(%{{.*}} : tensor<256xi16>) -> tensor<256xi16>
// CHECK: %[[ABS_BITS:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>} ins(%[[BITS]], %[[FILL]] : tensor<256xi16>, tensor<256xi16>)
// CHECK: %[[DELTA:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[ABS_BITS]], %[[NEG_INF]] : tensor<256xi16>, i16)
// CHECK: %[[MIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<min_signed>} ins(%[[DELTA]], %[[ONE]] : tensor<256xi16>, i16)
// CHECK: %[[MAX:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%[[MIN]], %[[ZERO]] : tensor<256xi16>, i16)
// CHECK: %[[CAST:.*]] = hfusion.cast {{.*}} ins(%[[MAX]] : tensor<256xi16>) outs(%{{.*}} : tensor<256xf16>) -> tensor<256xf16>
// CHECK: %[[RESULT:.*]] = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%[[CAST]], %{{.*}} : tensor<256xf16>, f16)
// CHECK: return %[[RESULT]]
func.func @test_NormalizeIsNan_isnan_f16() -> tensor<256xi1> {
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hfusion.isnan %0 : tensor<256xf16> -> tensor<256xi1>
  return %1 : tensor<256xi1>
}

// -----

// CHECK-LABEL: func.func @test_NormalizeIsNan_isnan_bf16
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i16
// CHECK: %[[ONE:.*]] = arith.constant 1 : i16
// CHECK: %[[NEG_INF:.*]] = arith.constant -31744 : i16
// CHECK: %[[MASK:.*]] = arith.constant 32767 : i16
// CHECK: %[[INPUT:.*]] = tensor.empty() : tensor<128xbf16>
// CHECK: %[[FILL:.*]] = linalg.fill ins(%[[MASK]] : i16) outs(%{{.*}} : tensor<128xi16>) -> tensor<128xi16>
// CHECK: %[[BITS:.*]] = hfusion.bitcast ins(%[[INPUT]] : tensor<128xbf16>) outs(%{{.*}} : tensor<128xi16>) -> tensor<128xi16>
// CHECK: %[[DELTA:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%{{.*}}, %[[NEG_INF]] : tensor<128xi16>, i16)
// CHECK: %[[MIN:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<min_signed>} ins(%[[DELTA]], %[[ONE]] : tensor<128xi16>, i16)
// CHECK: %[[MAX:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%[[MIN]], %[[ZERO]] : tensor<128xi16>, i16)
// CHECK: return %[[RESULT:.*]] : tensor<128xi1>
func.func @test_NormalizeIsNan_isnan_bf16() -> tensor<128xi1> {
  %0 = tensor.empty() : tensor<128xbf16>
  %1 = hfusion.isnan %0 : tensor<128xbf16> -> tensor<128xi1>
  return %1 : tensor<128xi1>
}
