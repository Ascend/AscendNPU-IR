// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_950z -hivm-buf-intra-core-gss=buf-solver-version=v2 -split-input-file -verify-diagnostics %s | FileCheck %s

// An internal slot has no boundary SET/WAIT. Its operand comes from the
// solver's event allocation even when there are no surrounding conflicts.
// CHECK-LABEL: func.func @internal_slot
func.func @internal_slot(%buf: memref<16xf16, #hivm.address_space<ub>>) {
  // CHECK: %[[EVENT:.*]] = arith.constant 0 : i64
  // CHECK: hivm.hir.custom_macro
  // CHECK-SAME: sync_related_args(%[[EVENT]] : i64)
  hivm.hir.custom_macro
      {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
       hivm.vf_mode = #hivm.vf_mode<SIMD>,
       hivm.pipe_in = #hivm.pipe<PIPE_MTE2>,
       hivm.pipe_out = #hivm.pipe<PIPE_V>,
       symbol = "internal",
       sync_event_slots = [#hivm.sync_event_slot<internal>]}
      "user.internal" ins(%buf : memref<16xf16, #hivm.address_space<ub>>)
      outs(%buf : memref<16xf16, #hivm.address_space<ub>>)
  return
}

// -----

#internal = #hivm.sync_event_slot<internal>

// MTE2 to V has seven allocatable flag IDs. Check the diagnostic before
// code generation could substitute the default -1 operand for a missing ID.
// expected-error @+1 {{could not allocate an event id for custom_macro internal sync_event_slot}}
func.func @exhaust_internal_slots(%buf: memref<16xf16, #hivm.address_space<ub>>) {
  hivm.hir.custom_macro
      {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
       hivm.vf_mode = #hivm.vf_mode<SIMD>,
       hivm.pipe_in = #hivm.pipe<PIPE_MTE2>,
       hivm.pipe_out = #hivm.pipe<PIPE_V>,
       symbol = "internal",
       sync_event_slots = [#internal, #internal, #internal, #internal,
                           #internal, #internal, #internal, #internal]}
      "user.internal" ins(%buf : memref<16xf16, #hivm.address_space<ub>>)
      outs(%buf : memref<16xf16, #hivm.address_space<ub>>)
  return
}

// -----

// A custom macro without event slots can use GET/RLS for a loop-carried
// dependency.
// CHECK-LABEL: func.func @loop_carried
func.func @loop_carried(%src: memref<16xf16, #hivm.address_space<gm>>, %n: index) {
  %z = arith.constant 0 : i64
  %slot = hivm.hir.pointer_cast(%z) : memref<16xf16, #hivm.address_space<ub>>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // CHECK: scf.for
  scf.for %i = %c0 to %n step %c1 {
    // CHECK: hivm.hir.get_buf[<PIPE_MTE2>, [[ID:[0-9]+]], false]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_MTE2>, [[ID]], false]
    // CHECK-NEXT: hivm.hir.load
    hivm.hir.load ins(%src : memref<16xf16, #hivm.address_space<gm>>) outs(%slot : memref<16xf16, #hivm.address_space<ub>>)
    // CHECK: hivm.hir.custom_macro
    hivm.hir.custom_macro
        {hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>,
         hivm.pipe_in = #hivm.pipe<PIPE_V>, hivm.pipe_out = #hivm.pipe<PIPE_V>,
         symbol = "op"}
        "user.op" ins(%slot : memref<16xf16, #hivm.address_space<ub>>)
        outs(%slot : memref<16xf16, #hivm.address_space<ub>>)
    // CHECK-NEXT: hivm.hir.get_buf[<PIPE_V>, [[ID]], true]
    // CHECK-NEXT: hivm.hir.rls_buf[<PIPE_V>, [[ID]], true]
  }
  return
}
