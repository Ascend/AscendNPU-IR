// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9589 -hivm-verify-capability -convert-hivm-to-std | FileCheck %s
// RUN: bishengir-opt %s | bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 -hivm-verify-capability -convert-hivm-to-std | FileCheck %s
// RUN: not bishengir-opt %s -hivm-verify-capability 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: not bishengir-opt %s -hacc-append-device-spec=target=Ascend960 -hivm-verify-capability 2>&1 | FileCheck %s --check-prefix=ERROR
// RUN: sed -n '/^func.func @legacy/,/^}/p' %s | bishengir-opt -hivm-verify-capability -verify-diagnostics
// MISSING: no #hacc.target on this operation or an enclosing module
// ERROR: target Ascend960 does not support DMA L2 cache control

// A raw cache field reaches the existing final i32 argument unchanged.
// CHECK-LABEL: func.func @raw_keep
// CHECK: %[[KEEP:.*]] = arith.constant 4 : i32
// CHECK: call @load_gm_to_ubuf_2d_{{.*}}({{.*}}, %[[KEEP]])
func.func @raw_keep(%src: memref<64x128xi8, #hivm.address_space<gm>>, %dst: memref<64x128xi8, #hivm.address_space<ub>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  hivm.hir.load ins(%src : memref<64x128xi8, #hivm.address_space<gm>>) outs(%dst : memref<64x128xi8, #hivm.address_space<ub>>) {l2_cache_mode = 4 : i32}
  return
}

// CHECK-LABEL: func.func @legacy_default
// CHECK: %[[DEFAULT:.*]] = arith.constant 0 : i32
// CHECK: call @load_gm_to_ubuf_2d_{{.*}}({{.*}}, %[[DEFAULT]])
func.func @legacy_default(%src: memref<64x128xi8, #hivm.address_space<gm>>, %dst: memref<64x128xi8, #hivm.address_space<ub>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  hivm.hir.load ins(%src : memref<64x128xi8, #hivm.address_space<gm>>) outs(%dst : memref<64x128xi8, #hivm.address_space<ub>>)
  return
}

// CHECK-LABEL: func.func @legacy_last
// CHECK: %[[LAST:.*]] = arith.constant 1 : i32
// CHECK: call @load_gm_to_ubuf_2d_{{.*}}({{.*}}, %[[LAST]])
func.func @legacy_last(%src: memref<64x128xi8, #hivm.address_space<gm>>, %dst: memref<64x128xi8, #hivm.address_space<ub>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  hivm.hir.load ins(%src : memref<64x128xi8, #hivm.address_space<gm>>) outs(%dst : memref<64x128xi8, #hivm.address_space<ub>>) eviction_policy = #hivm.eviction_policy<EvictLast>
  return
}

// Rank reduction must retain the raw control field too.
// CHECK-LABEL: func.func @raw_rank4
// CHECK: %[[RAW:.*]] = arith.constant 4 : i32
// CHECK: call @load_gm_to_ubuf_3d_{{.*}}({{.*}}, %[[RAW]])
func.func @raw_rank4(%src: memref<2x2x2x128xi8, #hivm.address_space<gm>>, %dst: memref<2x2x2x128xi8, #hivm.address_space<ub>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  hivm.hir.load ins(%src : memref<2x2x2x128xi8, #hivm.address_space<gm>>) outs(%dst : memref<2x2x2x128xi8, #hivm.address_space<ub>>) {l2_cache_mode = 4 : i32}
  return
}

// A raw mode wins over a legacy hint rather than losing the explicit field.
// CHECK-LABEL: func.func @raw_over_legacy
// CHECK: %[[RAW_MODE:.*]] = arith.constant 6 : i32
// CHECK: call @load_gm_to_ubuf_1d_float({{.*}}, %[[RAW_MODE]])
func.func @raw_over_legacy(%src: memref<128xf32, #hivm.address_space<gm>>, %dst: memref<128xf32, #hivm.address_space<ub>>) {
  hivm.hir.load ins(%src : memref<128xf32, #hivm.address_space<gm>>) outs(%dst : memref<128xf32, #hivm.address_space<ub>>) {l2_cache_mode = 6 : i32} eviction_policy = #hivm.eviction_policy<EvictLast>
  return
}

// CHECK-LABEL: func.func @raw_mode_0
// CHECK: %[[MODE_0:.*]] = arith.constant 0 : i32
// CHECK: call @load_gm_to_ubuf_1d_float({{.*}}, %[[MODE_0]])
func.func @raw_mode_0(%src: memref<128xf32, #hivm.address_space<gm>>, %dst: memref<128xf32, #hivm.address_space<ub>>) {
  hivm.hir.load ins(%src : memref<128xf32, #hivm.address_space<gm>>) outs(%dst : memref<128xf32, #hivm.address_space<ub>>) {l2_cache_mode = 0 : i32}
  return
}

// CHECK-LABEL: func.func @raw_mode_1
// CHECK: %[[MODE_1:.*]] = arith.constant 1 : i32
// CHECK: call @load_gm_to_ubuf_1d_float({{.*}}, %[[MODE_1]])
func.func @raw_mode_1(%src: memref<128xf32, #hivm.address_space<gm>>, %dst: memref<128xf32, #hivm.address_space<ub>>) {
  hivm.hir.load ins(%src : memref<128xf32, #hivm.address_space<gm>>) outs(%dst : memref<128xf32, #hivm.address_space<ub>>) {l2_cache_mode = 1 : i32}
  return
}

// CHECK-LABEL: func.func @raw_mode_2
// CHECK: %[[MODE_2:.*]] = arith.constant 2 : i32
// CHECK: call @load_gm_to_ubuf_1d_float({{.*}}, %[[MODE_2]])
func.func @raw_mode_2(%src: memref<128xf32, #hivm.address_space<gm>>, %dst: memref<128xf32, #hivm.address_space<ub>>) {
  hivm.hir.load ins(%src : memref<128xf32, #hivm.address_space<gm>>) outs(%dst : memref<128xf32, #hivm.address_space<ub>>) {l2_cache_mode = 2 : i32}
  return
}

// CHECK-LABEL: func.func @raw_mode_5
// CHECK: %[[MODE_5:.*]] = arith.constant 5 : i32
// CHECK: call @load_gm_to_ubuf_1d_float({{.*}}, %[[MODE_5]])
func.func @raw_mode_5(%src: memref<128xf32, #hivm.address_space<gm>>, %dst: memref<128xf32, #hivm.address_space<ub>>) {
  hivm.hir.load ins(%src : memref<128xf32, #hivm.address_space<gm>>) outs(%dst : memref<128xf32, #hivm.address_space<ub>>) {l2_cache_mode = 5 : i32}
  return
}
