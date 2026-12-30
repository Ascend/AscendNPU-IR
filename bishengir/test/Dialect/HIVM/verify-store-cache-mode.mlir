// RUN: bishengir-opt %s --split-input-file --verify-diagnostics
// RUN: sed -n '/^module .*Ascend910B1/,/^}/p' %s | not bishengir-opt -hivm-verify-capability 2>&1 | FileCheck %s
// CHECK: target Ascend910B1 does not support DMA L2 cache control

module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @invalid_mode(%src: memref<128xf16, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<gm>>) {
    // expected-error @below {{UB-to-GM cache mode must be 0, 1, 2, 4 or 12}}
    hivm.hir.store ins(%src : memref<128xf16, #hivm.address_space<ub>>) outs(%dst : memref<128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 7 : i32}
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @atomic(%src: memref<128xf16, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<gm>>) {
    hivm.hir.store ins(%src : memref<128xf16, #hivm.address_space<ub>>) outs(%dst : memref<128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 12 : i32} atomic = <add>
    return
  }
}

// -----

// The capability pass checks the target after op verification.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @wrong_target(%src: memref<128xf16, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<gm>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    hivm.hir.store ins(%src : memref<128xf16, #hivm.address_space<ub>>) outs(%dst : memref<128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 12 : i32}
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @explicit_atomic_state(%src: memref<128xf32, #hivm.address_space<ub>>, %dst: memref<128xf32, #hivm.address_space<gm>>) {
    hivm.hir.set_atomic kind = <add>[type = f32]
    hivm.hir.store ins(%src : memref<128xf32, #hivm.address_space<ub>>) outs(%dst : memref<128xf32, #hivm.address_space<gm>>) {l2_cache_mode = 12 : i32}
    hivm.hir.set_atomic kind = <none>[type = f32]
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @after_atomic_reset(%src: memref<128xf32, #hivm.address_space<ub>>, %dst: memref<128xf32, #hivm.address_space<gm>>) {
    hivm.hir.set_atomic kind = <add>[type = f32]
    hivm.hir.set_atomic kind = <none>[type = f32]
    hivm.hir.store ins(%src : memref<128xf32, #hivm.address_space<ub>>) outs(%dst : memref<128xf32, #hivm.address_space<gm>>) {l2_cache_mode = 12 : i32}
    return
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @invalid_mode_minus_1(%src: memref<128xf16, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<gm>>) {
    // expected-error @below {{UB-to-GM cache mode must be 0, 1, 2, 4 or 12}}
    hivm.hir.store ins(%src : memref<128xf16, #hivm.address_space<ub>>) outs(%dst : memref<128xf16, #hivm.address_space<gm>>) {l2_cache_mode = -1 : i32}
    return
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @invalid_mode_3(%src: memref<128xf16, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<gm>>) {
    // expected-error @below {{UB-to-GM cache mode must be 0, 1, 2, 4 or 12}}
    hivm.hir.store ins(%src : memref<128xf16, #hivm.address_space<ub>>) outs(%dst : memref<128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 3 : i32}
    return
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @invalid_mode_5(%src: memref<128xf16, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<gm>>) {
    // expected-error @below {{UB-to-GM cache mode must be 0, 1, 2, 4 or 12}}
    hivm.hir.store ins(%src : memref<128xf16, #hivm.address_space<ub>>) outs(%dst : memref<128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 5 : i32}
    return
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @invalid_mode_6(%src: memref<128xf16, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<gm>>) {
    // expected-error @below {{UB-to-GM cache mode must be 0, 1, 2, 4 or 12}}
    hivm.hir.store ins(%src : memref<128xf16, #hivm.address_space<ub>>) outs(%dst : memref<128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 6 : i32}
    return
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @invalid_mode_8(%src: memref<128xf16, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<gm>>) {
    // expected-error @below {{UB-to-GM cache mode must be 0, 1, 2, 4 or 12}}
    hivm.hir.store ins(%src : memref<128xf16, #hivm.address_space<ub>>) outs(%dst : memref<128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 8 : i32}
    return
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @invalid_mode_13(%src: memref<128xf16, #hivm.address_space<ub>>, %dst: memref<128xf16, #hivm.address_space<gm>>) {
    // expected-error @below {{UB-to-GM cache mode must be 0, 1, 2, 4 or 12}}
    hivm.hir.store ins(%src : memref<128xf16, #hivm.address_space<ub>>) outs(%dst : memref<128xf16, #hivm.address_space<gm>>) {l2_cache_mode = 13 : i32}
    return
  }
}
