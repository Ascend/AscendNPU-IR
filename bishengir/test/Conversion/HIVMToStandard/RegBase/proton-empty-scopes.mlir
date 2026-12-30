// RUN: bishengir-opt %s -convert-proton-to-hivm -hivm-split-mix-kernel -hivm-finalize-proton-scopes -convert-hivm-to-std -split-input-file | FileCheck %s --implicit-check-not='call @proton_scope_boundary' --implicit-check-not=hivm.proton_outer_drain
// RUN: bishengir-opt %s -convert-proton-to-hivm -hivm-v2-split-kernel -hivm-finalize-proton-scopes -convert-hivm-to-std -split-input-file | FileCheck %s --implicit-check-not='call @proton_scope_boundary' --implicit-check-not=hivm.proton_outer_drain
// RUN: bishengir-opt %s -convert-proton-to-hivm -hivm-finalize-proton-scopes -split-input-file | FileCheck %s --check-prefix=FINAL --implicit-check-not=hivm.proton_outer_drain

// Only the vector core retains the call, its enclosing scopes and the outer
// drain. The empty sibling disappears on both cores.
// CHECK-LABEL: func.func @mixed_mix_aic(
// CHECK: return
// CHECK-LABEL: func.func @mixed_mix_aiv(
// CHECK-COUNT-2: call @proton_scope_boundary
// CHECK: call @work
// CHECK-COUNT-3: call @proton_scope_boundary
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func private @work() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>}
  func.func @mixed() attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    proton.record start "outer"
    proton.record start "empty"
    proton.record end "empty"
    proton.record start "live"
    func.call @work() : () -> ()
    proton.record end "live"
    proton.record end "outer"
    return
  }
}

// -----

// With cube-only work, both enclosing scopes and the drain survive only on AIC.
// CHECK-LABEL: func.func @cube_work_mix_aic(
// CHECK: %[[CUBE_DRAIN:.*]] = arith.constant 4095 : i32
// CHECK-COUNT-2: call @proton_scope_boundary
// CHECK: call @work
// CHECK-COUNT-2: call @proton_scope_boundary
// CHECK-NEXT: call @proton_scope_boundary(%[[CUBE_DRAIN]])
// CHECK: return
// CHECK-LABEL: func.func @cube_work_mix_aiv(
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func private @work() attributes {hivm.func_core_type = #hivm.func_core_type<AIC>}
  func.func @cube_work() attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    proton.record start "outer"
    proton.record start "empty"
    proton.record end "empty"
    proton.record start "live"
    func.call @work() : () -> ()
    proton.record end "live"
    proton.record end "outer"
    return
  }
}

// -----

// Splitting can leave a resultless if with only an anchor on AIC.
// CHECK-LABEL: func.func @conditional_mix_aic(
// CHECK: return
// CHECK-LABEL: func.func @conditional_mix_aiv(
// CHECK: %[[DRAIN:.*]] = arith.constant 4095 : i32
// CHECK: call @proton_scope_boundary
// CHECK: call @work
// CHECK: call @proton_scope_boundary
// CHECK-NEXT: call @proton_scope_boundary(%[[DRAIN]])
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func private @work() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>}
  func.func @conditional(%cond: i1) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    proton.record start "outer"
    scf.if %cond {
      hivm.hir.anchor {id = 0 : i64}
    } else {
      func.call @work() : () -> ()
    }
    proton.record end "outer"
    return
  }
}

// -----

// Selecting an SSA result is work even when both branches just yield it.
// FINAL-LABEL: func.func @select_value(
// FINAL: "__builtin_proton_scope_boundary"
// FINAL: scf.if
// FINAL: "__builtin_proton_scope_boundary"
// FINAL-NEXT: %[[DRAIN:.*]] = arith.constant 4095 : i32
// FINAL-NEXT: {{.*}}"__builtin_proton_scope_boundary" ins(%[[DRAIN]] : i32)
// CHECK-LABEL: func.func @select_value(
// CHECK-COUNT-3: call @proton_scope_boundary
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func @select_value(%cond: i1, %x: i32, %y: i32) -> i32 attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    proton.record start "select"
    %result = scf.if %cond -> (i32) {
      scf.yield %x : i32
    } else {
      scf.yield %y : i32
    }
    proton.record end "select"
    return %result : i32
  }
}

// -----

// FINAL-LABEL: func.func @single(
// FINAL-NOT: hivm.hir.custom
// FINAL: return
// CHECK-LABEL: func.func @single(
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func @single() attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    proton.record start "parent"
    proton.record start "child"
    proton.record end "child"
    proton.record end "parent"
    proton.record start "sibling"
    proton.record end "sibling"
    return
  }
}

// -----

// A scalar store and a synchronization-only interval are both observable.
// FINAL-LABEL: func.func @live(
// FINAL: memref.store
// FINAL: "__builtin_proton_scope_boundary"
// FINAL-NEXT: %[[FIRST_DRAIN:.*]] = arith.constant 4095 : i32
// FINAL-NEXT: {{.*}}"__builtin_proton_scope_boundary" ins(%[[FIRST_DRAIN]] : i32)
// FINAL: hivm.hir.pipe_barrier
// FINAL: "__builtin_proton_scope_boundary"
// FINAL-NEXT: %[[SECOND_DRAIN:.*]] = arith.constant 4095 : i32
// FINAL-NEXT: {{.*}}"__builtin_proton_scope_boundary" ins(%[[SECOND_DRAIN]] : i32)
// FINAL-NEXT: return
// CHECK-LABEL: func.func @live(
// CHECK-DAG: %[[STORE_END:.*]] = arith.constant 3072 : i32
// CHECK-DAG: %[[WAIT_END:.*]] = arith.constant 3073 : i32
// CHECK-DAG: %[[DRAIN:.*]] = arith.constant 4095 : i32
// CHECK: call @proton_scope_boundary
// CHECK: memref.store
// CHECK-NEXT: call @proton_scope_boundary(%[[STORE_END]])
// CHECK-NEXT: call @proton_scope_boundary(%[[DRAIN]])
// CHECK: call @proton_scope_boundary
// CHECK: hivm.hir.pipe_barrier
// CHECK-NEXT: call @proton_scope_boundary(%[[WAIT_END]])
// CHECK-NEXT: call @proton_scope_boundary(%[[DRAIN]])
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func @live(%dst: memref<1xi32>, %value: i32) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %idx = arith.constant 0 : index
    proton.record start "store"
    memref.store %value, %dst[%idx] : memref<1xi32>
    proton.record end "store"
    proton.record start "wait"
    hivm.hir.pipe_barrier[<PIPE_ALL>]
    proton.record end "wait"
    return
  }
}

// -----

// An intervening call detaches the drain. Drop the empty pair alone.
// CHECK-LABEL: func.func @detached(
// CHECK: call @work
// CHECK: call @proton_scope_boundary
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func private @work()
  func.func @detached() attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %start = arith.constant 1024 : i32
    %end = arith.constant 3072 : i32
    %drain = arith.constant 4095 : i32
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%start : i32)
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%end : i32)
    func.call @work() : () -> ()
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%drain : i32)
    return
  }
}

// -----

// Position and value markers generate no device work. A marker between the
// outer end and its drain does not detach the drain.
// CHECK-LABEL: func.func @markers(
// CHECK: hivm.hir.anchor
// CHECK: annotation.mark
// CHECK: annotation.mark
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func @markers(%value: i32) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %start = arith.constant 1024 : i32
    %end = arith.constant 3072 : i32
    %drain = arith.constant 4095 : i32
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%start : i32)
    hivm.hir.anchor {id = 0 : i64}
    %tag = arith.constant 7 : i32
    annotation.mark %tag {tag} : i32
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%end : i32)
    annotation.mark %value {tag} : i32
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%drain : i32)
    return
  }
}

// -----

// A marked end can already have an explicit drain in partially lowered HIVM.
// CHECK-LABEL: func.func @already_materialized(
// CHECK: %[[DRAIN:.*]] = arith.constant 4095 : i32
// CHECK: call @proton_scope_boundary
// CHECK: call @work
// CHECK: call @proton_scope_boundary
// CHECK-NEXT: call @proton_scope_boundary(%[[DRAIN]])
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func private @work()
  func.func @already_materialized() attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %start = arith.constant 1024 : i32
    %end = arith.constant 3072 : i32
    %drain = arith.constant 4095 : i32
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%start : i32)
    func.call @work() : () -> ()
    hivm.hir.custom {hivm.proton_outer_drain} "__builtin_proton_scope_boundary" ins(%end : i32)
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%drain : i32)
    return
  }
}

// -----

// A source constant shared with actual work is not an instrumentation-only ID.
// CHECK-LABEL: func.func @scalar_constant(
// CHECK: call @proton_scope_boundary
// CHECK-COUNT-2: call @proton_scope_boundary
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func @scalar_constant() -> i32 attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %start = arith.constant 1024 : i32
    %drain = arith.constant 4095 : i32
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%start : i32)
    %end = arith.constant 3072 : i32
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%end : i32)
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%drain : i32)
    return %end : i32
  }
}

// -----

// An unclosed start makes the entire plan ambiguous. Leave the earlier
// well-formed pair intact as well.
// CHECK-LABEL: func.func @unpaired(
// CHECK-COUNT-4: call @proton_scope_boundary
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func @unpaired() attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %start = arith.constant 1024 : i32
    %end = arith.constant 3072 : i32
    %drain = arith.constant 4095 : i32
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%start : i32)
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%end : i32)
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%drain : i32)
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%start : i32)
    return
  }
}

// -----

// The non-RegBase conversion visits only device functions.
// CHECK-LABEL: func.func @host(
// CHECK-COUNT-2: hivm.hir.custom "__builtin_proton_scope_boundary"
// CHECK: return
// CHECK-LABEL: func.func @device(
// CHECK-NOT: hivm.hir.custom
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @host() attributes {hacc.function_kind = #hacc.function_kind<HOST>} {
    %start = arith.constant 1024 : i32
    %end = arith.constant 3072 : i32
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%start : i32)
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%end : i32)
    return
  }
  func.func @device() attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %start = arith.constant 1024 : i32
    %end = arith.constant 3072 : i32
    hivm.hir.custom "__builtin_proton_scope_boundary" ins(%start : i32)
    hivm.hir.custom {hivm.proton_outer_drain} "__builtin_proton_scope_boundary" ins(%end : i32)
    return
  }
}
