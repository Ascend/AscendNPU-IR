// REQUIRES: enable_triton_ir_compiless
// RUN: bishengir-opt %s --infer-simt-vf-memory-effect --verify-diagnostics --split-input-file

// Unknown pointer provenance must not silently omit the call's memory effects.
func.func @unknown_pointer(%address: i64)
    attributes {hivm.vf_mode = #hivm.vf_mode<SIMT>} {
  %ptr = tt.int_to_ptr %address : i64 -> !tt.ptr<f32>
  // expected-error@+1 {{cannot trace Triton pointer to SIMT VF memory arguments}}
  %value = tt.load %ptr : !tt.ptr<f32>
  return
}

// -----

// Atomic pointers use the same provenance checks as ordinary loads and stores.
func.func @unknown_atomic_pointer(%address: i64)
    attributes {hivm.vf_mode = #hivm.vf_mode<SIMT>} {
  %ptr = tt.int_to_ptr %address : i64 -> !tt.ptr<i32>
  %one = arith.constant 1 : i32
  // expected-error@+1 {{cannot trace Triton pointer to SIMT VF memory arguments}}
  %old = tt.atomic_rmw add, relaxed, gpu, %ptr, %one : (!tt.ptr<i32>, i32) -> i32
  return
}

// -----

// A known initial pointer must not hide an untraceable pointer from the backedge.
func.func @unknown_yielded_pointer(%buffer: memref<?xf32>, %address: i64,
                                  %count: index)
    attributes {hivm.vf_mode = #hivm.vf_mode<SIMT>} {
  %ptr = builtin.unrealized_conversion_cast %buffer : memref<?xf32> to !tt.ptr<f32>
  %zero = arith.constant 0 : index
  %step = arith.constant 1 : index
  %end = scf.for %i = %zero to %count step %step iter_args(%p = %ptr) -> (!tt.ptr<f32>) {
    // expected-error@+1 {{cannot trace Triton pointer to SIMT VF memory arguments}}
    %value = tt.load %p : !tt.ptr<f32>
    %next = tt.int_to_ptr %address : i64 -> !tt.ptr<f32>
    scf.yield %next : !tt.ptr<f32>
  }
  return
}
