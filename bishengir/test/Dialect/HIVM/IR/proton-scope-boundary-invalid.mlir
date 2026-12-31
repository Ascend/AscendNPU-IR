// RUN: bishengir-opt %s -split-input-file -verify-diagnostics

func.func @region_id_above_12_bits() {
  %region_id = arith.constant 4096 : i32
  // expected-error @+1 {{region_id must fit in 12 bits}}
  hivm.hir.custom "__builtin_proton_scope_boundary" ins(%region_id : i32)
  return
}

// -----

func.func @negative_region_id() {
  %region_id = arith.constant -1 : i32
  // expected-error @+1 {{region_id must fit in 12 bits}}
  hivm.hir.custom "__builtin_proton_scope_boundary" ins(%region_id : i32)
  return
}

// -----

func.func @dynamic_region_id(%region_id: i32) {
  // expected-error @+1 {{region_id must be a constant}}
  hivm.hir.custom "__builtin_proton_scope_boundary" ins(%region_id : i32)
  return
}

// -----

func.func @outer_drain_on_start() {
  %start = arith.constant 1024 : i32
  // expected-error @+1 {{hivm.proton_outer_drain requires a user scope end}}
  hivm.hir.custom {hivm.proton_outer_drain} "__builtin_proton_scope_boundary" ins(%start : i32)
  return
}

// -----

func.func @outer_drain_value() {
  %end = arith.constant 3072 : i32
  // expected-error @+1 {{'hivm.proton_outer_drain' must be a unit attribute}}
  hivm.hir.custom {hivm.proton_outer_drain = false} "__builtin_proton_scope_boundary" ins(%end : i32)
  return
}

// -----

// expected-error @+1 {{'hivm.proton_outer_drain' cannot be attached to 'builtin.module'}}
module attributes {hivm.proton_outer_drain} {}
