// RUN: bishengir-opt %s --split-input-file --verify-diagnostics
// RUN: sed -n '/^module .*Ascend910B1/,/^}/p' %s | not bishengir-opt -hivm-verify-capability 2>&1 | FileCheck %s
// CHECK: target Ascend910B1 does not support DMA L2 cache control

module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @reserved(%src: memref<128xf16, #hivm.address_space<gm>>, %dst: memref<128xf16, #hivm.address_space<ub>>) {
    // expected-error @below {{l2_cache_mode must be 0, 1, 2, 4, 5 or 6}}
    hivm.hir.load ins(%src : memref<128xf16, #hivm.address_space<gm>>) outs(%dst : memref<128xf16, #hivm.address_space<ub>>) {l2_cache_mode = 7 : i32}
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @wrong_type(%src: memref<128xf16, #hivm.address_space<gm>>, %dst: memref<128xf16, #hivm.address_space<ub>>) {
    // expected-error @below {{attribute 'l2_cache_mode' failed to satisfy constraint}}
    hivm.hir.load ins(%src : memref<128xf16, #hivm.address_space<gm>>) outs(%dst : memref<128xf16, #hivm.address_space<ub>>) {l2_cache_mode = 4 : i64}
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @conflicting(%src: memref<128xf16, #hivm.address_space<gm>>, %dst: memref<128xf16, #hivm.address_space<ub>>) {
    hivm.hir.load ins(%src : memref<128xf16, #hivm.address_space<gm>>) outs(%dst : memref<128xf16, #hivm.address_space<ub>>) {l2_cache_mode = 4 : i32} eviction_policy = #hivm.eviction_policy<EvictLast>
    return
  }
}

// -----

// The capability pass checks the target after op verification.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @unsupported_target(%src: memref<128xf16, #hivm.address_space<gm>>, %dst: memref<128xf16, #hivm.address_space<ub>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    hivm.hir.load ins(%src : memref<128xf16, #hivm.address_space<gm>>) outs(%dst : memref<128xf16, #hivm.address_space<ub>>) {l2_cache_mode = 4 : i32}
    return
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @invalid_mode_minus_1(%src: memref<128xf16, #hivm.address_space<gm>>, %dst: memref<128xf16, #hivm.address_space<ub>>) {
    // expected-error @below {{l2_cache_mode must be 0, 1, 2, 4, 5 or 6}}
    hivm.hir.load ins(%src : memref<128xf16, #hivm.address_space<gm>>) outs(%dst : memref<128xf16, #hivm.address_space<ub>>) {l2_cache_mode = -1 : i32}
    return
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @invalid_mode_3(%src: memref<128xf16, #hivm.address_space<gm>>, %dst: memref<128xf16, #hivm.address_space<ub>>) {
    // expected-error @below {{l2_cache_mode must be 0, 1, 2, 4, 5 or 6}}
    hivm.hir.load ins(%src : memref<128xf16, #hivm.address_space<gm>>) outs(%dst : memref<128xf16, #hivm.address_space<ub>>) {l2_cache_mode = 3 : i32}
    return
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @invalid_mode_8(%src: memref<128xf16, #hivm.address_space<gm>>, %dst: memref<128xf16, #hivm.address_space<ub>>) {
    // expected-error @below {{l2_cache_mode must be 0, 1, 2, 4, 5 or 6}}
    hivm.hir.load ins(%src : memref<128xf16, #hivm.address_space<gm>>) outs(%dst : memref<128xf16, #hivm.address_space<ub>>) {l2_cache_mode = 8 : i32}
    return
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @invalid_mode_15(%src: memref<128xf16, #hivm.address_space<gm>>, %dst: memref<128xf16, #hivm.address_space<ub>>) {
    // expected-error @below {{l2_cache_mode must be 0, 1, 2, 4, 5 or 6}}
    hivm.hir.load ins(%src : memref<128xf16, #hivm.address_space<gm>>) outs(%dst : memref<128xf16, #hivm.address_space<ub>>) {l2_cache_mode = 15 : i32}
    return
  }
}
