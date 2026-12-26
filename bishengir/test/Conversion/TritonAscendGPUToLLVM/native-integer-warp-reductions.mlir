// RUN: bishengir-opt %s -convert-triton-ascend-gpu-to-llvm -split-input-file | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {
    hacc.target = #hacc.target<"Ascend950PR_9579">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
    "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @redux_count32
  // CHECK: ascend_dpx.reduce.add
  // CHECK-NOT: ascend_dpx.shfl.bfly
  tt.func @redux_count32(%arg0: tensor<32xi1, #blocked>, %out: !tt.ptr<i32>) {
    %x = arith.extui %arg0 : tensor<32xi1, #blocked> to tensor<32xi32, #blocked>
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: @redux_max32
  // CHECK: ascend_dpx.reduce.max
  // CHECK-NOT: ascend_dpx.shfl.bfly
  tt.func @redux_max32(%arg0: tensor<32xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.maxsi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: @redux_fp_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @redux_fp_fallback(%arg0: tensor<32xf32, #blocked>, %out: !tt.ptr<f32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xf32, #blocked>) -> f32
    tt.store %out, %r : !tt.ptr<f32>
    tt.return
  }

  // CHECK-LABEL: @redux_unknown_sum_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @redux_unknown_sum_fallback(%arg0: tensor<32xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: @redux_subwarp_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @redux_subwarp_fallback(%arg0: tensor<16xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.maxsi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<16xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: @signed_bool_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @signed_bool_fallback(%arg0: tensor<32xi1, #blocked>, %out: !tt.ptr<i32>) {
    %x = arith.extsi %arg0 : tensor<32xi1, #blocked> to tensor<32xi32, #blocked>
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: @overflow_nsw_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @overflow_nsw_fallback(%arg0: tensor<32xi1, #blocked>, %out: !tt.ptr<i32>) {
    %x = arith.extui %arg0 : tensor<32xi1, #blocked> to tensor<32xi32, #blocked>
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b overflow<nsw> : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: @overflow_nuw_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @overflow_nuw_fallback(%arg0: tensor<32xi1, #blocked>, %out: !tt.ptr<i32>) {
    %x = arith.extui %arg0 : tensor<32xi1, #blocked> to tensor<32xi32, #blocked>
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b overflow<nuw> : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: @redux_minsi
  // CHECK: ascend_dpx.reduce.min
  // CHECK-NOT: ascend_dpx.shfl.bfly
  tt.func @redux_minsi(%arg0: tensor<32xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.minsi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: @redux_maxui
  // CHECK: ascend_dpx.reduce.umax
  // CHECK-NOT: ascend_dpx.shfl.bfly
  tt.func @redux_maxui(%arg0: tensor<32xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.maxui %b, %a : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: @redux_minui
  // CHECK: ascend_dpx.reduce.umin
  // CHECK-NOT: ascend_dpx.shfl.bfly
  tt.func @redux_minui(%arg0: tensor<32xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.minui %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: @i64_max_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @i64_max_fallback(%arg0: tensor<32xi64, #blocked>, %out: !tt.ptr<i64>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i64, %b: i64):
      %v = arith.maxsi %a, %b : i64
      tt.reduce.return %v : i64
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi64, #blocked>) -> i64
    tt.store %out, %r : !tt.ptr<i64>
    tt.return
  }

  // CHECK-LABEL: @i64_boolean_sum_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @i64_boolean_sum_fallback(%arg0: tensor<32xi1, #blocked>, %out: !tt.ptr<i64>) {
    %x = arith.extui %arg0 : tensor<32xi1, #blocked> to tensor<32xi64, #blocked>
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: i64, %b: i64):
      %v = arith.addi %a, %b : i64
      tt.reduce.return %v : i64
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi64, #blocked>) -> i64
    tt.store %out, %r : !tt.ptr<i64>
    tt.return
  }

  // CHECK-LABEL: @repeat_operand_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @repeat_operand_fallback(%arg0: tensor<32xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.maxsi %a, %a : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }

  // CHECK-LABEL: @nontrivial_combiner_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @nontrivial_combiner_fallback(%arg0: tensor<32xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.maxsi %a, %b : i32
      %adjust = arith.subi %v, %a : i32
      tt.reduce.return %adjust : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
module attributes {
    hacc.target = #hacc.target<"Ascend910_9589">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32,
    "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @boolean_count128_warps2
  // CHECK: ascend_dpx.reduce.add
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @boolean_count128_warps2(%arg0: tensor<128xi1, #blocked>, %out: !tt.ptr<i32>) {
    %x = arith.extui %arg0 : tensor<128xi1, #blocked> to tensor<128xi32, #blocked>
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<128xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }

  // 32 elements per lane exceed the limit for the native path.
  // CHECK-LABEL: @boolean_count2048_warps2_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  // CHECK-NOT: ascend_dpx.reduce.
  tt.func @boolean_count2048_warps2_fallback(%arg0: tensor<2048xi1, #blocked>, %out: !tt.ptr<i32>) {
    %x = arith.extui %arg0 : tensor<2048xi1, #blocked> to tensor<2048xi32, #blocked>
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<2048xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {
    hacc.target = #hacc.target<"Ascend910_9589">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
    "ttg.super-block-factor" = 2 : ui32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @boolean_count256_warps4
  // CHECK: ascend_dpx.reduce.add
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @boolean_count256_warps4(%arg0: tensor<256xi1, #blocked>, %out: !tt.ptr<i32>) {
    %x = arith.extui %arg0 : tensor<256xi1, #blocked> to tensor<256xi32, #blocked>
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<256xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {
    hacc.target = #hacc.target<"Ascend910_9589">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
    "ttg.threads-per-warp" = 32 : i32} {
  // Four warps reduce the same extent with 16 elements per lane.
  // CHECK-LABEL: @boolean_count2048_warps4
  // CHECK: ascend_dpx.reduce.add
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @boolean_count2048_warps4(%arg0: tensor<2048xi1, #blocked>, %out: !tt.ptr<i32>) {
    %x = arith.extui %arg0 : tensor<2048xi1, #blocked> to tensor<2048xi32, #blocked>
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<2048xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {
    hacc.target = #hacc.target<"Ascend910_9589">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
    "ttg.super-block-factor" = 4 : ui32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @redux_max32_superblock4_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  // CHECK-NOT: ascend_dpx.reduce.
  tt.func @redux_max32_superblock4_fallback(%arg0: tensor<32xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.maxsi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {
    hacc.target = #hacc.target<"Ascend910_9589">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
    "ttg.super-block-factor" = 16 : ui32, "ttg.threads-per-warp" = 32 : i32} {
  // The one-warp sampler layout packs 16 logical blocks together.
  // CHECK-LABEL: @redux_max32_superblock16_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  // CHECK-NOT: ascend_dpx.reduce.
  tt.func @redux_max32_superblock16_fallback(%arg0: tensor<32xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.maxsi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [8], order = [0]}>
module attributes {
    hacc.target = #hacc.target<"Ascend910_9589">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32,
    "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @boolean_count1024_warps8
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  // CHECK-NOT: ascend_dpx.reduce.
  tt.func @boolean_count1024_warps8(%arg0: tensor<1024xi1, #blocked>, %out: !tt.ptr<i32>) {
    %x = arith.extui %arg0 : tensor<1024xi1, #blocked> to tensor<1024xi32, #blocked>
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<1024xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [16], order = [0]}>
module attributes {
    hacc.target = #hacc.target<"Ascend910_9589">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32,
    "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @boolean_count1024_warps16
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  // CHECK-NOT: ascend_dpx.reduce.
  tt.func @boolean_count1024_warps16(%arg0: tensor<1024xi1, #blocked>, %out: !tt.ptr<i32>) {
    %x = arith.extui %arg0 : tensor<1024xi1, #blocked> to tensor<1024xi32, #blocked>
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<1024xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [32], order = [0]}>
module attributes {
    hacc.target = #hacc.target<"Ascend910_9589">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 32 : i32,
    "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @boolean_count1024_warps32
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  // CHECK-NOT: ascend_dpx.reduce.
  tt.func @boolean_count1024_warps32(%arg0: tensor<1024xi1, #blocked>, %out: !tt.ptr<i32>) {
    %x = arith.extui %arg0 : tensor<1024xi1, #blocked> to tensor<1024xi32, #blocked>
    %r = "tt.reduce"(%x) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.addi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<1024xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {
    hacc.target = #hacc.target<"Ascend910B1">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
    "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @ascend910b1_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @ascend910b1_fallback(%arg0: tensor<32xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.maxsi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {
    hacc.target = #hacc.target<"Ascend960">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
    "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @ascend960_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @ascend960_fallback(%arg0: tensor<32xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.maxsi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {
    "ttg.simt-optimization-mode" = 900100 : i32, "ttg.num-ctas" = 1 : i32,
    "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @missing_target_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @missing_target_fallback(%arg0: tensor<32xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.maxsi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<32xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {
    hacc.target = #hacc.target<"Ascend910_9589">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
    "ttg.threads-per-warp" = 64 : i32} {
  // CHECK-LABEL: @warp64_fallback
  // CHECK-NOT: ascend_dpx.reduce.
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @warp64_fallback(%arg0: tensor<64xi32, #blocked>, %out: !tt.ptr<i32>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.maxsi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 0 : i32, allocation.offset = 0 : i32} : (tensor<64xi32, #blocked>) -> i32
    tt.store %out, %r : !tt.ptr<i32>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [16, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {
    hacc.target = #hacc.target<"Ascend950PR_9579">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32,
    "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @row_umax
  // CHECK: ascend_dpx.reduce.umax
  // CHECK-NOT: ascend_dpx.shfl.bfly
  tt.func @row_umax(%arg0: tensor<16x32xi32, #blocked>, %out: tensor<16x!tt.ptr<i32>, #slice>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.maxui %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 1 : i32, allocation.offset = 0 : i32} : (tensor<16x32xi32, #blocked>) -> tensor<16xi32, #slice>
    tt.store %out, %r : tensor<16x!tt.ptr<i32>, #slice>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {
    hacc.target = #hacc.target<"Ascend950PR_9579">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32,
    "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @row_min
  // CHECK: ascend_dpx.reduce.min
  // CHECK-NOT: ascend_dpx.shfl.bfly
  tt.func @row_min(%arg0: tensor<8x32xi32, #blocked>, %out: tensor<8x!tt.ptr<i32>, #slice>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.minsi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 1 : i32, allocation.offset = 0 : i32} : (tensor<8x32xi32, #blocked>) -> tensor<8xi32, #slice>
    tt.store %out, %r : tensor<8x!tt.ptr<i32>, #slice>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {
    hacc.target = #hacc.target<"Ascend950PR_9579">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32,
    "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @row_repeated_fallback
  // CHECK-NOT: ascend_dpx.reduce
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @row_repeated_fallback(%arg0: tensor<16x32xi32, #blocked>, %out: tensor<16x!tt.ptr<i32>, #slice>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.maxui %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 1 : i32, allocation.offset = 0 : i32} : (tensor<16x32xi32, #blocked>) -> tensor<16xi32, #slice>
    tt.store %out, %r : tensor<16x!tt.ptr<i32>, #slice>
    tt.return
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 2], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #blocked}>
module attributes {
    hacc.target = #hacc.target<"Ascend950PR_9579">, "ttg.simt-optimization-mode" = 900100 : i32,
    "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 16 : i32,
    "ttg.threads-per-warp" = 32 : i32} {
  // CHECK-LABEL: @row_split_fallback
  // CHECK-NOT: ascend_dpx.reduce
  // CHECK: ascend_dpx.shfl.bfly
  tt.func @row_split_fallback(%arg0: tensor<8x64xi32, #blocked>, %out: tensor<8x!tt.ptr<i32>, #slice>) {
    %r = "tt.reduce"(%arg0) ({
    ^bb0(%a: i32, %b: i32):
      %v = arith.minsi %a, %b : i32
      tt.reduce.return %v : i32
    }) {axis = 1 : i32, allocation.offset = 0 : i32} : (tensor<8x64xi32, #blocked>) -> tensor<8xi32, #slice>
    tt.store %out, %r : tensor<8x!tt.ptr<i32>, #slice>
    tt.return
  }
}
