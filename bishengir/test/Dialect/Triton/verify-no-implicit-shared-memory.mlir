// REQUIRES: enable_triton_ir_compiless
// RUN: bishengir-opt %s --verify-no-implicit-shared-memory --split-input-file --verify-diagnostics

module attributes {ttg.shared = 0 : i32} {
}

// -----

// expected-error@+1 {{affinity SIMT VF requires ttg.shared after shared-memory allocation}}
module {
}

// -----

// expected-error@+1 {{affinity SIMT VF does not support implicit shared memory: ttg.shared = 256 bytes}}
module attributes {ttg.shared = 256 : i32} {
}

// -----

// expected-error@+1 {{affinity SIMT VF requires ttg.shared after shared-memory allocation}}
module attributes {ttg.shared = "unknown"} {
}
