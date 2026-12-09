// RUN: bishengir-opt %s -split-input-file --simt-fast-div | FileCheck %s --implicit-check-not=llvm.func --implicit-check-not=tt.call_scalar --implicit-check-not=ttg.local_ --implicit-check-not=arith.extui --implicit-check-not=arith.trunci
// RUN: bishengir-opt %s -split-input-file --simt-fast-div --mlir-print-debuginfo | FileCheck %s --check-prefix=LOC --implicit-check-not=llvm.func --implicit-check-not=tt.call_scalar --implicit-check-not=ttg.local_ --implicit-check-not=arith.extui --implicit-check-not=arith.trunci

// These already-eligible literals need no descriptor transport or i64 IR.
// /3 has even magic: (2^32 + 0x55555556)/2 = 0xaaaaaaab.
// CHECK-LABEL: @scalar_divrem_three(
// CHECK-SAME: [[N:%[^:]+]]: i32)
// CHECK: [[M:%[^ ]+]] = arith.constant -1431655765 : i32
// CHECK-NEXT: [[H:%[^ ]+]] = ascend_dpx.umulhi [[N]], [[M]]
// CHECK-NEXT: [[S:%[^ ]+]] = arith.constant 1 : i32
// CHECK-NEXT: [[Q:%[^ ]+]] = arith.shrui [[H]], [[S]] : i32
// CHECK: [[RH:%[^ ]+]] = ascend_dpx.umulhi [[N]],
// CHECK: [[RQ:%[^ ]+]] = arith.shrui [[RH]],
// CHECK-NEXT: [[P:%[^ ]+]] = arith.muli [[RQ]], {{%[^ ]+}} : i32
// CHECK-NEXT: [[R:%[^ ]+]] = arith.subi [[N]], [[P]] : i32
// CHECK-NEXT: tt.return [[Q]], [[R]] : i32, i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scalar_divrem_three(%n: i32) -> (i32, i32) {
    %d = arith.constant 3 : i32
    %q = arith.divui %n, %d : i32
    %r = arith.remui %n, %d : i32
    tt.return %q, %r : i32, i32
  }
}

// -----

// /7 has odd magic: preserve carry with the bounded average, not n + h.
// CHECK-LABEL: @scalar_divrem_seven(
// CHECK-SAME: [[N:%[^:]+]]: i32)
// CHECK: [[M:%[^ ]+]] = arith.constant 613566757 : i32
// CHECK-NEXT: [[H:%[^ ]+]] = ascend_dpx.umulhi [[N]], [[M]]
// CHECK-NEXT: [[ONE:%[^ ]+]] = arith.constant 1 : i32
// CHECK-NEXT: [[D:%[^ ]+]] = arith.subi [[N]], [[H]] : i32
// CHECK-NEXT: [[HALF:%[^ ]+]] = arith.shrui [[D]], [[ONE]] : i32
// CHECK-NEXT: [[AVG:%[^ ]+]] = arith.addi [[H]], [[HALF]] : i32
// CHECK-NEXT: [[S:%[^ ]+]] = arith.constant 2 : i32
// CHECK-NEXT: [[Q:%[^ ]+]] = arith.shrui [[AVG]], [[S]] : i32
// CHECK: [[RAVG:%[^ ]+]] = arith.addi
// CHECK: [[RQ:%[^ ]+]] = arith.shrui [[RAVG]],
// CHECK-NEXT: [[P:%[^ ]+]] = arith.muli [[RQ]], {{%[^ ]+}} : i32
// CHECK-NEXT: [[R:%[^ ]+]] = arith.subi [[N]], [[P]] : i32
// CHECK-NEXT: tt.return [[Q]], [[R]] : i32, i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scalar_divrem_seven(%n: i32) -> (i32, i32) {
    %d = arith.constant 7 : i32
    %q = arith.divui %n, %d : i32
    %r = arith.remui %n, %d : i32
    tt.return %q, %r : i32, i32
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
// CHECK-LABEL: @tensor_divrem_three_splat(
// CHECK-SAME: [[N:%[^:]+]]: tensor<32xi32,
// CHECK: [[M:%[^ ]+]] = arith.constant -1431655765 : i32
// CHECK-NEXT: [[MT:%[^ ]+]] = tt.splat [[M]]
// CHECK-NEXT: [[H:%[^ ]+]] = tt.mulhiui [[N]], [[MT]]
// CHECK-NEXT: [[S:%[^ ]+]] = arith.constant 1 : i32
// CHECK-NEXT: [[ST:%[^ ]+]] = tt.splat [[S]]
// CHECK-NEXT: [[Q:%[^ ]+]] = arith.shrui [[H]], [[ST]]
// CHECK: [[RH:%[^ ]+]] = tt.mulhiui [[N]],
// CHECK: [[RQ:%[^ ]+]] = arith.shrui [[RH]],
// CHECK-NEXT: [[P:%[^ ]+]] = arith.muli [[RQ]],
// CHECK-NEXT: [[R:%[^ ]+]] = arith.subi [[N]], [[P]]
// CHECK-NEXT: tt.return [[Q]], [[R]]
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_divrem_three_splat(%n: tensor<32xi32, #blocked>) -> (tensor<32xi32, #blocked>, tensor<32xi32, #blocked>) {
    %d = arith.constant 3 : i32
    %ds = tt.splat %d : i32 -> tensor<32xi32, #blocked>
    %q = arith.divui %n, %ds : tensor<32xi32, #blocked>
    %r = arith.remui %n, %ds : tensor<32xi32, #blocked>
    tt.return %q, %r : tensor<32xi32, #blocked>, tensor<32xi32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
// CHECK-LABEL: @tensor_divrem_seven_splat(
// CHECK-SAME: [[N:%[^:]+]]: tensor<32xi32,
// CHECK: [[M:%[^ ]+]] = arith.constant 613566757 : i32
// CHECK-NEXT: [[MT:%[^ ]+]] = tt.splat [[M]]
// CHECK-NEXT: [[H:%[^ ]+]] = tt.mulhiui [[N]], [[MT]]
// CHECK-NEXT: [[ONE:%[^ ]+]] = arith.constant 1 : i32
// CHECK-NEXT: [[ONES:%[^ ]+]] = tt.splat [[ONE]]
// CHECK-NEXT: [[D:%[^ ]+]] = arith.subi [[N]], [[H]]
// CHECK-NEXT: [[HALF:%[^ ]+]] = arith.shrui [[D]], [[ONES]]
// CHECK-NEXT: [[AVG:%[^ ]+]] = arith.addi [[H]], [[HALF]]
// CHECK-NEXT: [[S:%[^ ]+]] = arith.constant 2 : i32
// CHECK-NEXT: [[ST:%[^ ]+]] = tt.splat [[S]]
// CHECK-NEXT: [[Q:%[^ ]+]] = arith.shrui [[AVG]], [[ST]]
// CHECK: [[RAVG:%[^ ]+]] = arith.addi
// CHECK: [[RQ:%[^ ]+]] = arith.shrui [[RAVG]],
// CHECK-NEXT: [[P:%[^ ]+]] = arith.muli [[RQ]],
// CHECK-NEXT: [[R:%[^ ]+]] = arith.subi [[N]], [[P]]
// CHECK-NEXT: tt.return [[Q]], [[R]]
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_divrem_seven_splat(%n: tensor<32xi32, #blocked>) -> (tensor<32xi32, #blocked>, tensor<32xi32, #blocked>) {
    %d = arith.constant 7 : i32
    %ds = tt.splat %d : i32 -> tensor<32xi32, #blocked>
    %q = arith.divui %n, %ds : tensor<32xi32, #blocked>
    %r = arith.remui %n, %ds : tensor<32xi32, #blocked>
    tt.return %q, %r : tensor<32xi32, #blocked>, tensor<32xi32, #blocked>
  }
}

// -----

// The unsigned bits 0x80000001 have odd magic 0xfffffffd and S = 32.
// CHECK-LABEL: @scalar_high_odd(
// CHECK-SAME: [[N:%[^:]+]]: i32)
// CHECK: [[DIVISOR:%[^ ]+]] = arith.constant -2147483647 : i32
// CHECK: [[M:%[^ ]+]] = arith.constant -3 : i32
// CHECK-NEXT: [[H:%[^ ]+]] = ascend_dpx.umulhi [[N]], [[M]]
// CHECK-NEXT: [[ONE:%[^ ]+]] = arith.constant 1 : i32
// CHECK-NEXT: [[D:%[^ ]+]] = arith.subi [[N]], [[H]] : i32
// CHECK-NEXT: [[HALF:%[^ ]+]] = arith.shrui [[D]], [[ONE]] : i32
// CHECK-NEXT: [[AVG:%[^ ]+]] = arith.addi [[H]], [[HALF]] : i32
// CHECK-NEXT: [[S:%[^ ]+]] = arith.constant 31 : i32
// CHECK-NEXT: [[Q:%[^ ]+]] = arith.shrui [[AVG]], [[S]] : i32
// CHECK-NEXT: [[RM:%[^ ]+]] = arith.constant -3 : i32
// CHECK-NEXT: [[RH:%[^ ]+]] = ascend_dpx.umulhi [[N]], [[RM]]
// CHECK-NEXT: [[RONE:%[^ ]+]] = arith.constant 1 : i32
// CHECK-NEXT: [[RD:%[^ ]+]] = arith.subi [[N]], [[RH]] : i32
// CHECK-NEXT: [[RHALF:%[^ ]+]] = arith.shrui [[RD]], [[RONE]] : i32
// CHECK-NEXT: [[RAVG:%[^ ]+]] = arith.addi [[RH]], [[RHALF]] : i32
// CHECK-NEXT: [[RS:%[^ ]+]] = arith.constant 31 : i32
// CHECK-NEXT: [[RQ:%[^ ]+]] = arith.shrui [[RAVG]], [[RS]] : i32
// CHECK-NEXT: [[P:%[^ ]+]] = arith.muli [[RQ]], [[DIVISOR]] : i32
// CHECK-NEXT: [[R:%[^ ]+]] = arith.subi [[N]], [[P]] : i32
// CHECK-NEXT: tt.return [[Q]], [[R]] : i32, i32
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @scalar_high_odd(%n: i32) -> (i32, i32) {
    %d = arith.constant -2147483647 : i32
    %q = arith.divui %n, %d : i32
    %r = arith.remui %n, %d : i32
    tt.return %q, %r : i32, i32
  }
}

// -----

// Even-magic quotient: only the final shift retains the variable name.
// LOC-LABEL: tt.func public @named_literal_unsigned_quotient
// LOC: arith.constant -1431655765 : i32 loc(#[[QINNER:loc[0-9]+]])
// LOC-NEXT: ascend_dpx.umulhi {{.*}} loc(#[[QINNER]])
// LOC-NEXT: arith.constant 1 : i32 loc(#[[QINNER]])
// LOC-NEXT: arith.shrui {{.*}} loc(#[[QFINAL:loc[0-9]+]])
// LOC-DAG: #[[QFINAL]] = loc("literal_q"(#[[QINNER]]))
// LOC-DAG: #[[QINNER]] = loc("literal_source.py":12:27)
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @named_literal_unsigned_quotient(%n: i32) -> i32 {
    %d = arith.constant 3 : i32
    %q = arith.divui %n, %d : i32 loc("literal_q"("literal_source.py":12:27))
    tt.return %q : i32
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
// Odd-magic remainder: both quotient shifts and the product are intermediates;
// only the final subtraction retains the variable name.
// LOC-LABEL: tt.func public @named_literal_unsigned_remainder
// LOC: arith.constant 613566757 : i32 loc(#[[RINNER:loc[0-9]+]])
// LOC-NEXT: tt.splat {{.*}} loc(#[[RINNER]])
// LOC-NEXT: tt.mulhiui {{.*}} loc(#[[RINNER]])
// LOC-NEXT: arith.constant 1 : i32 loc(#[[RINNER]])
// LOC-NEXT: tt.splat {{.*}} loc(#[[RINNER]])
// LOC-NEXT: arith.subi {{.*}} loc(#[[RINNER]])
// LOC-NEXT: arith.shrui {{.*}} loc(#[[RINNER]])
// LOC-NEXT: arith.addi {{.*}} loc(#[[RINNER]])
// LOC-NEXT: arith.constant 2 : i32 loc(#[[RINNER]])
// LOC-NEXT: tt.splat {{.*}} loc(#[[RINNER]])
// LOC-NEXT: arith.shrui {{.*}} loc(#[[RINNER]])
// LOC-NEXT: arith.muli {{.*}} loc(#[[RINNER]])
// LOC-NEXT: arith.subi {{.*}} loc(#[[RFINAL:loc[0-9]+]])
// LOC-DAG: #[[RFINAL]] = loc("literal_r"(#[[RINNER]]))
// LOC-DAG: #[[RINNER]] = loc("literal_source.py":23:9)
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @named_literal_unsigned_remainder(%n: tensor<32xi32, #blocked>) -> tensor<32xi32, #blocked> {
    %d = arith.constant 7 : i32
    %ds = tt.splat %d : i32 -> tensor<32xi32, #blocked>
    %r = arith.remui %n, %ds : tensor<32xi32, #blocked> loc("literal_r"("literal_source.py":23:9))
    tt.return %r : tensor<32xi32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
// The unsigned bits 0xffffffff have even magic 2 and S = 32.
// CHECK-LABEL: @tensor_max_unsigned_splat(
// CHECK-SAME: [[N:%[^:]+]]: tensor<32xi32,
// CHECK: [[M:%[^ ]+]] = arith.constant -2147483647 : i32
// CHECK-NEXT: [[MT:%[^ ]+]] = tt.splat [[M]]
// CHECK-NEXT: [[H:%[^ ]+]] = tt.mulhiui [[N]], [[MT]]
// CHECK-NEXT: [[S:%[^ ]+]] = arith.constant 31 : i32
// CHECK-NEXT: [[ST:%[^ ]+]] = tt.splat [[S]]
// CHECK-NEXT: [[Q:%[^ ]+]] = arith.shrui [[H]], [[ST]]
// CHECK: [[RH:%[^ ]+]] = tt.mulhiui [[N]],
// CHECK: [[RQ:%[^ ]+]] = arith.shrui [[RH]],
// CHECK-NEXT: [[P:%[^ ]+]] = arith.muli [[RQ]],
// CHECK-NEXT: [[R:%[^ ]+]] = arith.subi [[N]], [[P]]
// CHECK-NEXT: tt.return [[Q]], [[R]]
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @tensor_max_unsigned_splat(%n: tensor<32xi32, #blocked>) -> (tensor<32xi32, #blocked>, tensor<32xi32, #blocked>) {
    %d = arith.constant -1 : i32
    %ds = tt.splat %d : i32 -> tensor<32xi32, #blocked>
    %q = arith.divui %n, %ds : tensor<32xi32, #blocked>
    %r = arith.remui %n, %ds : tensor<32xi32, #blocked>
    tt.return %q, %r : tensor<32xi32, #blocked>, tensor<32xi32, #blocked>
  }
}

// -----

#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
// Dense tensor constants remain outside the original scalar/tt.splat matcher.
// CHECK-LABEL: @dense_divisor_not_newly_matched(
// CHECK: arith.divui
// CHECK: arith.remui
// CHECK: tt.return
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @dense_divisor_not_newly_matched(%n: tensor<32xi32, #blocked>) -> (tensor<32xi32, #blocked>, tensor<32xi32, #blocked>) {
    %d = arith.constant dense<3> : tensor<32xi32, #blocked>
    %q = arith.divui %n, %d : tensor<32xi32, #blocked>
    %r = arith.remui %n, %d : tensor<32xi32, #blocked>
    tt.return %q, %r : tensor<32xi32, #blocked>, tensor<32xi32, #blocked>
  }
}
