// RUN: bishengir-opt %s -convert-arith-to-hfusion -split-input-file -verify-diagnostics

// Unsigned 16/32/64-bit div/rem are out of spec on memory-based targets (A2/A3).
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @umod_u64(%a: tensor<16xi64>, %b: tensor<16xi64>) -> tensor<16xi64> {
    // expected-error@+2 {{unsigned 64-bit integer division/remainder is not supported on this target}}
    // expected-error@+1 {{failed to legalize operation 'arith.remui'}}
    %r = arith.remui %a, %b : tensor<16xi64>
    return %r : tensor<16xi64>
  }
}

// -----

// Reg-based targets support these datatypes.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @umod_u64_regbase(%a: tensor<16xi64>, %b: tensor<16xi64>) -> tensor<16xi64> {
    %r = arith.remui %a, %b : tensor<16xi64>
    return %r : tensor<16xi64>
  }
}
