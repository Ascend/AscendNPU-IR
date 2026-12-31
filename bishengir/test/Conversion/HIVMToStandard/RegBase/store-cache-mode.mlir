// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9589 -hivm-verify-capability -convert-hivm-to-std | FileCheck %s
// RUN: bishengir-opt %s | bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 -hivm-verify-capability -convert-hivm-to-std | FileCheck %s
// RUN: not bishengir-opt %s -hivm-verify-capability 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: not bishengir-opt %s -hacc-append-device-spec=target=Ascend960 -hivm-verify-capability 2>&1 | FileCheck %s --check-prefix=ERROR
// RUN: sed -n '/^func.func @legacy/,/^}/p' %s | bishengir-opt -hivm-verify-capability -verify-diagnostics
// MISSING: no #hacc.target on this operation or an enclosing module
// ERROR: target Ascend960 does not support DMA L2 cache control

// CHECK-LABEL: func.func @explicit_1d
// CHECK: %[[ONE:.*]] = arith.constant 1 : i32
// CHECK: call @store_ubuf_to_gm_1d_half_with_cache({{.*}}, %[[ONE]])
func.func @explicit_1d(%src: memref<128xf16, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<gm>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  hivm.hir.store ins(%src : memref<128xf16, #hivm.address_space<ub>>) outs(%dst : memref<128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 1 : i32}
  return
}

// CHECK-LABEL: func.func @explicit_2d
// CHECK: %[[FOUR:.*]] = arith.constant 4 : i32
// CHECK: call @store_ubuf_to_gm_2d_half_with_cache({{.*}}, %[[FOUR]])
func.func @explicit_2d(%src: memref<4x128xf16, #hivm.address_space<ub>>, %dst: memref<4x128xf16, #hivm.address_space<gm>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  hivm.hir.store ins(%src : memref<4x128xf16, #hivm.address_space<ub>>) outs(%dst : memref<4x128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 4 : i32}
  return
}

// CHECK-LABEL: func.func @explicit
// CHECK: %[[CACHE:.*]] = arith.constant 12 : i32
// CHECK: call @store_ubuf_to_gm_3d_half_with_cache({{.*}}, %[[CACHE]])
func.func @explicit(%src: memref<1x4x128xf16, #hivm.address_space<ub>>, %dst: memref<1x4x128xf16, #hivm.address_space<gm>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  hivm.hir.store ins(%src : memref<1x4x128xf16, #hivm.address_space<ub>>) outs(%dst : memref<1x4x128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 12 : i32}
  return
}

// CHECK-LABEL: func.func @explicit_zero
// CHECK: %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK: call @store_ubuf_to_gm_1d_half_with_cache({{.*}}, %[[ZERO]])
func.func @explicit_zero(%src: memref<128xf16, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<gm>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  hivm.hir.store ins(%src : memref<128xf16, #hivm.address_space<ub>>) outs(%dst : memref<128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 0 : i32}
  return
}

// CHECK-LABEL: func.func @legacy
// CHECK: call @store_ubuf_to_gm_3d_half({{[^,]+}}, {{[^,]+}}, {{[^,)]+}})
func.func @legacy(%src: memref<1x4x128xf16, #hivm.address_space<ub>>, %dst: memref<1x4x128xf16, #hivm.address_space<gm>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  hivm.hir.store ins(%src : memref<1x4x128xf16, #hivm.address_space<ub>>) outs(%dst : memref<1x4x128xf16, #hivm.address_space<gm>>)
  return
}

// CHECK-LABEL: func.func @raw_atomic
// CHECK-DAG: %[[ATOMIC:.*]] = arith.constant 1 : i32
// CHECK-DAG: %[[CACHE_MODE:.*]] = arith.constant 12 : i32
// CHECK: call @store_ubuf_to_gm_1d_float_with_cache({{.*}}, %[[ATOMIC]], %[[CACHE_MODE]])
func.func @raw_atomic(%src: memref<128xf32, #hivm.address_space<ub>>, %dst: memref<128xf32, #hivm.address_space<gm>>) {
  hivm.hir.store ins(%src : memref<128xf32, #hivm.address_space<ub>>) outs(%dst : memref<128xf32, #hivm.address_space<gm>>) {l2_cache_mode = 12 : i32} atomic = <add>
  return
}

// CHECK-LABEL: func.func @raw_mode_2
// CHECK: %[[MODE_2:.*]] = arith.constant 2 : i32
// CHECK: call @store_ubuf_to_gm_1d_half_with_cache({{.*}}, %[[MODE_2]])
func.func @raw_mode_2(%src: memref<128xf16, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<gm>>) {
  hivm.hir.store ins(%src : memref<128xf16, #hivm.address_space<ub>>) outs(%dst : memref<128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 2 : i32}
  return
}

// CHECK-LABEL: func.func @raw_rank4
// CHECK: %[[R4:.*]] = arith.constant 4 : i32
// CHECK: call @store_ubuf_to_gm_3d_float_with_cache({{.*}}, %[[R4]])
func.func @raw_rank4(%src: memref<2x2x4x32xf32, #hivm.address_space<ub>>, %dst: memref<2x2x4x32xf32, #hivm.address_space<gm>>) {
  hivm.hir.store ins(%src : memref<2x2x4x32xf32, #hivm.address_space<ub>>) outs(%dst : memref<2x2x4x32xf32, #hivm.address_space<gm>>) {l2_cache_mode = 4 : i32}
  return
}

// FP8 is registered by the existing DMA templates too.
// CHECK-LABEL: func.func @raw_fp8
// CHECK: %[[FP8_MODE:.*]] = arith.constant 4 : i32
// CHECK: call @store_ubuf_to_gm_1d_float8_e4m3_t_with_cache({{.*}}, %[[FP8_MODE]])
func.func @raw_fp8(%src: memref<128xf8E4M3FN, #hivm.address_space<ub>>, %dst: memref<128xf8E4M3FN, #hivm.address_space<gm>>) {
  hivm.hir.store ins(%src : memref<128xf8E4M3FN, #hivm.address_space<ub>>) outs(%dst : memref<128xf8E4M3FN, #hivm.address_space<gm>>) {l2_cache_mode = 4 : i32}
  return
}
