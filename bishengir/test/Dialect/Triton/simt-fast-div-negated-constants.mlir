// RUN: bishengir-opt %s -split-input-file --simt-fast-div | FileCheck %s

// Temporary explicit-negation containment, not a general signed-div repair.
// Preserve truncation div/rem and the caller's floor correction together.
// CHECK-LABEL: tt.func public @negated_sub_with_floor
// CHECK-NOT: tt.call_scalar
// CHECK-NOT: ttg.local_alloc
// CHECK: [[NEG:%.*]] = arith.subi
// CHECK: [[Q:%.*]] = arith.divsi [[NEG]],
// CHECK: [[R:%.*]] = arith.remsi [[NEG]],
// CHECK: arith.cmpi slt, [[NEG]],
// CHECK: arith.cmpi ne, [[R]],
// CHECK: arith.andi
// CHECK: arith.subi [[Q]],
// CHECK: arith.select
// CHECK-NOT: tt.call_scalar
// CHECK: tt.return
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @negated_sub_with_floor(%x: i32) -> (i32, i32, i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %neg = arith.subi %c0, %x : i32
    %q = arith.divsi %neg, %c2 : i32
    %r = arith.remsi %neg, %c2 : i32
    %negative = arith.cmpi slt, %neg, %c0 : i32
    %nonzero = arith.cmpi ne, %r, %c0 : i32
    %adjust = arith.andi %negative, %nonzero : i1
    %qm1 = arith.subi %q, %c1 : i32
    %floor = arith.select %adjust, %qm1, %q : i32
    tt.return %q, %r, %floor : i32, i32, i32
  }
}

// -----

// CHECK-LABEL: tt.func public @negated_mul_rhs
// CHECK-NOT: tt.call_scalar
// CHECK: [[NEG:%.*]] = arith.muli
// CHECK: arith.divsi [[NEG]],
// CHECK: arith.remsi [[NEG]],
// CHECK-NOT: tt.call_scalar
// CHECK: tt.return
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @negated_mul_rhs(%x: i32) -> (i32, i32) {
    %cm1 = arith.constant -1 : i32
    %c2 = arith.constant 2 : i32
    %neg = arith.muli %x, %cm1 : i32
    %q = arith.divsi %neg, %c2 : i32
    %r = arith.remsi %neg, %c2 : i32
    tt.return %q, %r : i32, i32
  }
}

// -----

// Match either multiplication operand and negative constant divisors.
// CHECK-LABEL: tt.func public @negated_mul_lhs
// CHECK-NOT: tt.call_scalar
// CHECK: [[NEG:%.*]] = arith.muli
// CHECK: arith.divsi [[NEG]],
// CHECK: arith.remsi [[NEG]],
// CHECK-NOT: tt.call_scalar
// CHECK: tt.return
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @negated_mul_lhs(%x: i32) -> (i32, i32) {
    %cm1 = arith.constant -1 : i32
    %cm24 = arith.constant -24 : i32
    %neg = arith.muli %cm1, %x : i32
    %q = arith.divsi %neg, %cm24 : i32
    %r = arith.remsi %neg, %cm24 : i32
    tt.return %q, %r : i32, i32
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
// Constant operands represented by tt.splat need explicit unwrapping.
// CHECK-LABEL: tt.func public @tensor_negated_splat
// CHECK-NOT: tt.call_scalar
// CHECK: [[NEG:%.*]] = arith.muli
// CHECK: arith.divsi [[NEG]],
// CHECK: arith.remsi [[NEG]],
// CHECK-NOT: tt.call_scalar
// CHECK: tt.return
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_negated_splat(%x: tensor<32xi32, #blocked>) -> (tensor<32xi32, #blocked>, tensor<32xi32, #blocked>) {
    %cm1 = arith.constant -1 : i32
    %c7 = arith.constant 7 : i32
    %minus_one = tt.splat %cm1 : i32 -> tensor<32xi32, #blocked>
    %divisor = tt.splat %c7 : i32 -> tensor<32xi32, #blocked>
    %neg = arith.muli %x, %minus_one : tensor<32xi32, #blocked>
    %q = arith.divsi %neg, %divisor : tensor<32xi32, #blocked>
    %r = arith.remsi %neg, %divisor : tensor<32xi32, #blocked>
    tt.return %q, %r : tensor<32xi32, #blocked>, tensor<32xi32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
// A dense all-ones tensor is also an explicit negation operand.
// CHECK-LABEL: tt.func public @tensor_negated_dense
// CHECK-NOT: tt.call_scalar
// CHECK: [[NEG:%.*]] = arith.muli
// CHECK: arith.divsi [[NEG]],
// CHECK: arith.remsi [[NEG]],
// CHECK-NOT: tt.call_scalar
// CHECK: tt.return
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_negated_dense(%x: tensor<32xi32, #blocked>) -> (tensor<32xi32, #blocked>, tensor<32xi32, #blocked>) {
    %minus_one = arith.constant dense<-1> : tensor<32xi32, #blocked>
    %c2 = arith.constant 2 : i32
    %divisor = tt.splat %c2 : i32 -> tensor<32xi32, #blocked>
    %neg = arith.muli %minus_one, %x : tensor<32xi32, #blocked>
    %q = arith.divsi %neg, %divisor : tensor<32xi32, #blocked>
    %r = arith.remsi %neg, %divisor : tensor<32xi32, #blocked>
    tt.return %q, %r : tensor<32xi32, #blocked>, tensor<32xi32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
// CHECK-LABEL: tt.func public @outer_splat_negation
// CHECK-NOT: tt.call_scalar
// CHECK: arith.subi
// CHECK: [[NEG:%.*]] = tt.splat
// CHECK: arith.divsi [[NEG]],
// CHECK: arith.remsi [[NEG]],
// CHECK-NOT: tt.call_scalar
// CHECK: tt.return
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @outer_splat_negation(%x: i32) -> (tensor<32xi32, #blocked>, tensor<32xi32, #blocked>) {
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %neg = arith.subi %c0, %x : i32
    %neg_tensor = tt.splat %neg : i32 -> tensor<32xi32, #blocked>
    %divisor = tt.splat %c2 : i32 -> tensor<32xi32, #blocked>
    %q = arith.divsi %neg_tensor, %divisor : tensor<32xi32, #blocked>
    %r = arith.remsi %neg_tensor, %divisor : tensor<32xi32, #blocked>
    tt.return %q, %r : tensor<32xi32, #blocked>, tensor<32xi32, #blocked>
  }
}

// -----

// Selection-only: leaving an undefined zero-divisor operation unchanged does
// not claim it has any defined numerical result.
// CHECK-LABEL: tt.func public @negated_zero_divisor_selection
// CHECK-NOT: tt.call_scalar
// CHECK: [[NEG:%.*]] = arith.subi
// CHECK: arith.divsi [[NEG]],
// CHECK: arith.remsi [[NEG]],
// CHECK-NOT: tt.call_scalar
// CHECK: tt.return
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @negated_zero_divisor_selection(%x: i32) -> (i32, i32) {
    %c0 = arith.constant 0 : i32
    %neg = arith.subi %c0, %x : i32
    %q = arith.divsi %neg, %c0 : i32
    %r = arith.remsi %neg, %c0 : i32
    tt.return %q, %r : i32, i32
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
// CHECK-LABEL: tt.func public @tensor_negated_zero_splat
// CHECK-NOT: tt.call_scalar
// CHECK: [[NEG:%.*]] = arith.subi
// CHECK: arith.divsi [[NEG]],
// CHECK: arith.remsi [[NEG]],
// CHECK-NOT: tt.call_scalar
// CHECK: tt.return
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_negated_zero_splat(%x: tensor<32xi32, #blocked>) -> (tensor<32xi32, #blocked>, tensor<32xi32, #blocked>) {
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %zero = tt.splat %c0 : i32 -> tensor<32xi32, #blocked>
    %divisor = tt.splat %c2 : i32 -> tensor<32xi32, #blocked>
    %neg = arith.subi %zero, %x : tensor<32xi32, #blocked>
    %q = arith.divsi %neg, %divisor : tensor<32xi32, #blocked>
    %r = arith.remsi %neg, %divisor : tensor<32xi32, #blocked>
    tt.return %q, %r : tensor<32xi32, #blocked>, tensor<32xi32, #blocked>
  }
}

// -----

// Other constant signed operations and unsigned/runtime fast paths stay enabled.
// The signed positive value is bounded so this control is not a regression
// asserting correctness of the known-bad arbitrary-negative legacy path.
// CHECK-LABEL: tt.func public @mixed_fast_paths
// CHECK: tt.call_scalar
// CHECK: [[NEG:%.*]] = arith.subi
// CHECK: arith.divsi [[NEG]],
// CHECK: arith.remsi [[NEG]],
// CHECK: ascend_dpx.umulhi
// CHECK: ascend_dpx.umulhi
// CHECK: ascend_dpx.umulhi
// CHECK: tt.return
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @mixed_fast_paths(%x: i32, %runtime: i32) -> (i32, i32, i32, i32, i32) {
    %c0 = arith.constant 0 : i32
    %c31 = arith.constant 31 : i32
    %c2 = arith.constant 2 : i32
    %neg = arith.subi %c0, %x : i32
    %q = arith.divsi %neg, %c2 : i32
    %r = arith.remsi %neg, %c2 : i32
    %positive = arith.andi %x, %c31 : i32
    %signed = arith.divsi %positive, %c2 : i32
    %unsigned = arith.divui %neg, %c2 : i32
    %dynamic = arith.remui %x, %runtime : i32
    tt.return %q, %r, %signed, %unsigned, %dynamic : i32, i32, i32, i32, i32
  }
}
