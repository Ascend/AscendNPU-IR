// RUN: bishengir-opt %s -split-input-file --simt-fast-div | FileCheck %s --implicit-check-not=arith.extui --implicit-check-not=arith.trunci

// /1, /2 and the sensitive generated /32 keep magic=1 descriptor transport.
// Undefined /0 retains legacy selection only; no numerical claim is made.
// CHECK-LABEL: @literal_one_legacy(
// CHECK-COUNT-2: tt.call_scalar
// CHECK-COUNT-2: ttg.local_load
// CHECK: [[H:%[^ ]+]] = ascend_dpx.umulhi
// CHECK-NEXT: [[SUM:%[^ ]+]] = arith.addi [[H]],
// CHECK-NEXT: [[Q:%[^ ]+]] = arith.shrui [[SUM]],
// CHECK-NEXT: tt.return [[Q]] : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @literal_one_legacy(%n: i32) -> i32 {
    %d = arith.constant 1 : i32
    %q = arith.divui %n, %d : i32
    tt.return %q : i32
  }
}

// -----

// CHECK-LABEL: @literal_two_legacy(
// CHECK-COUNT-2: tt.call_scalar
// CHECK-COUNT-2: ttg.local_load
// CHECK: [[H:%[^ ]+]] = ascend_dpx.umulhi
// CHECK-NEXT: [[SUM:%[^ ]+]] = arith.addi [[H]],
// CHECK-NEXT: [[Q:%[^ ]+]] = arith.shrui [[SUM]],
// CHECK-NEXT: tt.return [[Q]] : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @literal_two_legacy(%n: i32) -> i32 {
    %d = arith.constant 2 : i32
    %q = arith.divui %n, %d : i32
    tt.return %q : i32
  }
}

// -----

// CHECK-LABEL: @literal_thirtytwo_legacy(
// CHECK-COUNT-2: tt.call_scalar
// CHECK-COUNT-2: ttg.local_load
// CHECK: [[H:%[^ ]+]] = ascend_dpx.umulhi
// CHECK-NEXT: [[SUM:%[^ ]+]] = arith.addi [[H]],
// CHECK-NEXT: [[Q:%[^ ]+]] = arith.shrui [[SUM]],
// CHECK-NEXT: tt.return [[Q]] : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @literal_thirtytwo_legacy(%n: i32) -> i32 {
    %d = arith.constant 32 : i32
    %q = arith.divui %n, %d : i32
    tt.return %q : i32
  }
}

// -----

// The high-bit power of two is still an unsigned power of two, not a negative
// non-power-of-two literal. Both results retain the exact legacy evaluator.
// CHECK-LABEL: @literal_high_power_of_two_legacy(
// CHECK-SAME: [[N:%[^:]+]]: i32)
// CHECK: arith.constant -2147483648 : i32
// CHECK-COUNT-2: tt.call_scalar
// CHECK-NOT: tt.call_scalar
// CHECK-COUNT-2: ttg.local_load
// CHECK: [[H:%[^ ]+]] = ascend_dpx.umulhi
// CHECK-NEXT: [[SUM:%[^ ]+]] = arith.addi [[H]], [[N]] : i32
// CHECK-NEXT: [[Q:%[^ ]+]] = arith.shrui [[SUM]],
// CHECK-COUNT-2: ttg.local_load
// CHECK: [[RH:%[^ ]+]] = ascend_dpx.umulhi
// CHECK-NEXT: [[RSUM:%[^ ]+]] = arith.addi [[RH]], [[N]] : i32
// CHECK-NEXT: [[RQ:%[^ ]+]] = arith.shrui [[RSUM]],
// CHECK-NEXT: [[P:%[^ ]+]] = arith.muli [[RQ]],
// CHECK-NEXT: [[R:%[^ ]+]] = arith.subi [[N]], [[P]] : i32
// CHECK-NEXT: tt.return [[Q]], [[R]] : i32, i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @literal_high_power_of_two_legacy(%n: i32) -> (i32, i32) {
    %d = arith.constant -2147483648 : i32
    %q = arith.divui %n, %d : i32
    %r = arith.remui %n, %d : i32
    tt.return %q, %r : i32, i32
  }
}

// -----

// CHECK-LABEL: @literal_zero_legacy(
// CHECK-COUNT-2: tt.call_scalar
// CHECK-COUNT-2: ttg.local_load
// CHECK: [[H:%[^ ]+]] = ascend_dpx.umulhi
// CHECK-NEXT: [[SUM:%[^ ]+]] = arith.addi [[H]],
// CHECK-NEXT: [[Q:%[^ ]+]] = arith.shrui [[SUM]],
// CHECK-NEXT: tt.return [[Q]] : i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @literal_zero_legacy(%n: i32) -> i32 {
    %d = arith.constant 0 : i32
    %q = arith.divui %n, %d : i32
    tt.return %q : i32
  }
}

// -----

// The runtime u32 algorithm and descriptor sharing are deliberately unchanged.
// CHECK-LABEL: @runtime_unsigned_legacy(
// CHECK-COUNT-2: tt.call_scalar
// CHECK-NOT: tt.call_scalar
// CHECK-COUNT-2: ttg.local_load
// CHECK: [[H:%[^ ]+]] = ascend_dpx.umulhi
// CHECK-NEXT: [[SUM:%[^ ]+]] = arith.addi [[H]],
// CHECK-NEXT: [[Q:%[^ ]+]] = arith.shrui [[SUM]],
// CHECK-COUNT-2: ttg.local_load
// CHECK: [[RH:%[^ ]+]] = ascend_dpx.umulhi
// CHECK-NEXT: [[RSUM:%[^ ]+]] = arith.addi [[RH]],
// CHECK-NEXT: [[RQ:%[^ ]+]] = arith.shrui [[RSUM]],
// CHECK-NEXT: [[P:%[^ ]+]] = arith.muli [[RQ]],
// CHECK-NEXT: [[R:%[^ ]+]] = arith.subi {{%[^ ]+}}, [[P]]
// CHECK-NEXT: tt.return [[Q]], [[R]] : i32, i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @runtime_unsigned_legacy(%n: i32, %d: i32) -> (i32, i32) {
    %q = arith.divui %n, %d : i32
    %r = arith.remui %n, %d : i32
    tt.return %q, %r : i32, i32
  }
}

// -----

// The corrected use appears first. Signed /3 must still create its descriptor;
// corrected uses must not read it or require their own map entry.
// CHECK-LABEL: @mixed_scalar_same_constant_rank(
// CHECK-COUNT-2: tt.call_scalar
// CHECK-NOT: tt.call_scalar
// CHECK-NOT: ttg.local_load
// CHECK: [[M:%[^ ]+]] = arith.constant -1431655765 : i32
// CHECK-NEXT: [[UH:%[^ ]+]] = ascend_dpx.umulhi {{%[^ ]+}}, [[M]]
// CHECK: [[UQ:%[^ ]+]] = arith.shrui [[UH]],
// CHECK-COUNT-2: ttg.local_load
// CHECK: [[SH:%[^ ]+]] = ascend_dpx.umulhi
// CHECK-NEXT: [[SUM:%[^ ]+]] = arith.addi [[SH]],
// CHECK-NEXT: [[SQ:%[^ ]+]] = arith.shrui [[SUM]],
// CHECK-NOT: ttg.local_load
// CHECK: [[RH:%[^ ]+]] = ascend_dpx.umulhi
// CHECK: [[RQ:%[^ ]+]] = arith.shrui [[RH]],
// CHECK-NEXT: [[P:%[^ ]+]] = arith.muli [[RQ]],
// CHECK-NEXT: [[R:%[^ ]+]] = arith.subi {{%[^ ]+}}, [[P]]
// CHECK-NEXT: tt.return [[UQ]], [[SQ]], [[R]] : i32, i32, i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @mixed_scalar_same_constant_rank(%n: i32) -> (i32, i32, i32) {
    %d = arith.constant 3 : i32
    %uq = arith.divui %n, %d : i32
    %sq = arith.divsi %n, %d : i32
    %ur = arith.remui %n, %d : i32
    tt.return %uq, %sq, %ur : i32, i32, i32
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
// Odd-magic tensor uses and legacy signed uses share only the input literal.
// CHECK-LABEL: @mixed_tensor_same_constant_rank(
// CHECK-COUNT-2: tt.call_scalar
// CHECK-NOT: tt.call_scalar
// CHECK-NOT: ttg.local_load
// CHECK: [[UH:%[^ ]+]] = tt.mulhiui
// CHECK: [[DELTA:%[^ ]+]] = arith.subi {{%[^ ]+}}, [[UH]]
// CHECK: [[HALF:%[^ ]+]] = arith.shrui [[DELTA]],
// CHECK-NEXT: [[AVG:%[^ ]+]] = arith.addi [[UH]], [[HALF]]
// CHECK: [[UQ:%[^ ]+]] = arith.shrui [[AVG]],
// CHECK-COUNT-2: ttg.local_load
// CHECK: [[SH:%[^ ]+]] = tt.mulhiui
// CHECK-NEXT: [[SUM:%[^ ]+]] = arith.addi [[SH]],
// CHECK-NEXT: [[SQ:%[^ ]+]] = arith.shrui [[SUM]],
// CHECK-NOT: ttg.local_load
// CHECK: [[RAVG:%[^ ]+]] = arith.addi
// CHECK: [[RQ:%[^ ]+]] = arith.shrui [[RAVG]],
// CHECK-NEXT: [[P:%[^ ]+]] = arith.muli [[RQ]],
// CHECK-NEXT: [[R:%[^ ]+]] = arith.subi {{%[^ ]+}}, [[P]]
// CHECK-NEXT: tt.return [[UQ]], [[SQ]], [[R]]
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @mixed_tensor_same_constant_rank(%n: tensor<32xi32, #blocked>) -> (tensor<32xi32, #blocked>, tensor<32xi32, #blocked>, tensor<32xi32, #blocked>) {
    %d = arith.constant 7 : i32
    %ds = tt.splat %d : i32 -> tensor<32xi32, #blocked>
    %uq = arith.divui %n, %ds : tensor<32xi32, #blocked>
    %sq = arith.divsi %n, %ds : tensor<32xi32, #blocked>
    %ur = arith.remui %n, %ds : tensor<32xi32, #blocked>
    tt.return %uq, %sq, %ur : tensor<32xi32, #blocked>, tensor<32xi32, #blocked>, tensor<32xi32, #blocked>
  }
}
