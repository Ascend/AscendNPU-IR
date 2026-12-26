// RUN: bishengir-opt %s -convert-proton-to-hivm | FileCheck %s --check-prefixes=COMMON,ON
// RUN: bishengir-opt %s -convert-proton-to-hivm='enable-collection-guards=false' | FileCheck %s --check-prefix=COMMON --implicit-check-not=4095

// COMMON-LABEL: func.func @scopes
// COMMON-NEXT: %[[OUTER_START:.*]] = arith.constant 1024 : i32
// COMMON-NEXT: hivm.hir.custom
// COMMON-SAME: "__builtin_proton_scope_boundary" ins(%[[OUTER_START]] : i32)
// COMMON-NEXT: %[[INNER_START:.*]] = arith.constant 1025 : i32
// COMMON-NEXT: hivm.hir.custom
// COMMON-SAME: "__builtin_proton_scope_boundary" ins(%[[INNER_START]] : i32)
// COMMON-NEXT: %[[INNER_END:.*]] = arith.constant 3073 : i32
// COMMON-NEXT: hivm.hir.custom
// COMMON-SAME: "__builtin_proton_scope_boundary" ins(%[[INNER_END]] : i32)
// COMMON-NEXT: %[[OUTER_END:.*]] = arith.constant 3072 : i32
// COMMON-NEXT: hivm.hir.custom
// COMMON-SAME: "__builtin_proton_scope_boundary" ins(%[[OUTER_END]] : i32)
// ON-NEXT: %[[DRAIN:.*]] = arith.constant 4095 : i32
// ON-NEXT: hivm.hir.custom
// ON-SAME: "__builtin_proton_scope_boundary" ins(%[[DRAIN]] : i32)
// COMMON-NEXT: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @scopes() {
    proton.record start "outer"
    proton.record start "inner"
    proton.record end "inner"
    proton.record end "outer"
    return
  }
}
