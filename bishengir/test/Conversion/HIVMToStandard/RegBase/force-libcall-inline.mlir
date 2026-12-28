// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9589 -convert-hivm-to-std="mark-libcall-noinline=true" -split-input-file | FileCheck %s --check-prefix=DEFAULT
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9589 -convert-hivm-to-std="mark-libcall-noinline=true force-libcall-inline=true" -split-input-file | FileCheck %s --check-prefix=FORCED

// A custom op that explicitly asks for no_inline keeps hacc.noinline by
// default; the sanitizer/profiler override must flip it to hacc.always_inline.
module {
  func.func @custom_explicit_no_inline(%src: memref<16xf32>,
                                       %dst: memref<16xf32>)
      attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    hivm.hir.custom
        {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
         hivm.pipe = #hivm.pipe<PIPE_V>,
         hivm.vf_mode = #hivm.vf_mode<SIMD>,
         hivm.inline_mode = #hivm.inline_mode<no_inline>,
         symbol = "custom_explicit_no_inline_impl"}
        "user.custom_explicit_no_inline"
        ins(%src : memref<16xf32>)
        outs(%dst : memref<16xf32>)
    return
  }
}

// DEFAULT-LABEL: func.func private @custom_explicit_no_inline_impl
// DEFAULT-SAME:  hacc.noinline
// FORCED-LABEL: func.func private @custom_explicit_no_inline_impl
// FORCED-SAME:  hacc.always_inline

// -----

// A custom op without inline_mode falls back to noinline as well.
module {
  func.func @custom_default(%src: memref<16xf32>, %dst: memref<16xf32>)
      attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    hivm.hir.custom
        {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
         hivm.pipe = #hivm.pipe<PIPE_V>,
         hivm.vf_mode = #hivm.vf_mode<SIMD>,
         symbol = "custom_default_impl"}
        "user.custom_default"
        ins(%src : memref<16xf32>)
        outs(%dst : memref<16xf32>)
    return
  }
}

// DEFAULT-LABEL: func.func private @custom_default_impl
// DEFAULT-SAME:  hacc.noinline
// FORCED-LABEL: func.func private @custom_default_impl
// FORCED-SAME:  hacc.always_inline
