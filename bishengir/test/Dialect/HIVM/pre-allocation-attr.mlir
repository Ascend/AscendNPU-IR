// RUN: bishengir-opt %s -split-input-file | FileCheck %s
// RUN: bishengir-opt %s --pass-pipeline='builtin.module(func.func(hivm-mark-pre-allocation{enable=true}))' -split-input-file | FileCheck %s --check-prefix=ENABLE

// CHECK-LABEL: func.func @nd2nz_pre_allocate
// CHECK: hivm.hir.nd2nz {dst_continuous, pre_alloc}
// ENABLE-LABEL: func.func @nd2nz_pre_allocate
// ENABLE: hivm.hir.nd2nz {dst_continuous, pre_alloc}
func.func @nd2nz_pre_allocate() {
  %gm = memref.alloc() : memref<256x128xf16>
  %l1 = memref.alloc() : memref<256x128xf16>
  hivm.hir.nd2nz {dst_continuous, pre_alloc}
    ins(%gm : memref<256x128xf16>)
    outs(%l1 : memref<256x128xf16>)
  return
}

// -----

// CHECK-LABEL: func.func @default_is_absent
// CHECK-NOT: pre_alloc
// ENABLE-LABEL: func.func @default_is_absent
// ENABLE: hivm.hir.nd2nz {dst_continuous, pre_alloc}
func.func @default_is_absent() {
  %gm = memref.alloc() : memref<256x128xf16>
  %l1 = memref.alloc() : memref<256x128xf16>
  hivm.hir.nd2nz {dst_continuous}
    ins(%gm : memref<256x128xf16>)
    outs(%l1 : memref<256x128xf16>)
  return
}

// -----

// CHECK-LABEL: func.func @input_arg_fresh
// The pass must not emit any NOP/BARRIER workaround.
// ENABLE-LABEL: func.func @input_arg_fresh
// ENABLE-NOT: nop_pipe
// ENABLE: hivm.hir.nd2nz {dst_continuous, pre_alloc}
func.func @input_arg_fresh(%gm: memref<256x128xf16>) {
  %l1 = memref.alloc() : memref<256x128xf16>
  hivm.hir.nd2nz {dst_continuous}
    ins(%gm : memref<256x128xf16>)
    outs(%l1 : memref<256x128xf16>)
  return
}

// -----

// ENABLE-LABEL: func.func @alloc_written_before
// ENABLE: hivm.hir.nd2nz {dst_continuous} ins
func.func @alloc_written_before() {
  %gm = memref.alloc() : memref<256x128xf16>
  %l1 = memref.alloc() : memref<256x128xf16>
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f16
  memref.store %zero, %gm[%c0, %c0] : memref<256x128xf16>
  hivm.hir.nd2nz {dst_continuous}
    ins(%gm : memref<256x128xf16>)
    outs(%l1 : memref<256x128xf16>)
  return
}

// -----

// AIC ND2NZ + AIV NDDMA(GM->UB) in the same mix task disables both.
// ENABLE-LABEL: func.func @mix_task_mix_aic
// ENABLE: hivm.hir.nd2nz {dst_continuous} ins
// ENABLE-LABEL: func.func @mix_task_mix_aiv
// ENABLE: hivm.hir.load ins
module {
  func.func @mix_task_mix_aic() attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %gm = memref.alloc() : memref<256x128xf16>
    %l1 = memref.alloc() : memref<256x128xf16>
    hivm.hir.nd2nz {dst_continuous}
      ins(%gm : memref<256x128xf16>)
      outs(%l1 : memref<256x128xf16>)
    return
  }
  func.func @mix_task_mix_aiv(%gm: memref<256x128xf16, #hivm.address_space<gm>>, %ub: memref<256x128xf16, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    hivm.hir.load ins(%gm : memref<256x128xf16, #hivm.address_space<gm>>) outs(%ub : memref<256x128xf16, #hivm.address_space<ub>>)
    return
  }
}

// -----

// Output/inout args described through tt.tensor_kind must keep the bit clear.
// ENABLE-LABEL: func.func @output_arg
// ENABLE: hivm.hir.nd2nz {dst_continuous} ins
func.func @output_arg(%gm: memref<256x128xf16> {tt.tensor_kind = 1 : i32}) {
  %l1 = memref.alloc() : memref<256x128xf16>
  hivm.hir.nd2nz {dst_continuous, pre_alloc}
    ins(%gm : memref<256x128xf16>)
    outs(%l1 : memref<256x128xf16>)
  return
}

// -----

// Users can opt an individual DMA op in with the `pre_alloc` unit attribute,
// with no function-level policy and without the global pass switch.
// CHECK-LABEL: func.func @load_user_opt_in
// CHECK: hivm.hir.load ins({{.*}}) outs({{.*}}) {pre_alloc}
// CHECK-LABEL: func.func @copy_user_opt_in
// CHECK: hivm.hir.copy ins({{.*}}) outs({{.*}}) {pre_alloc}
func.func @load_user_opt_in(%gm: memref<256x128xf16, #hivm.address_space<gm>>, %l1: memref<256x128xf16, #hivm.address_space<cbuf>>) {
  hivm.hir.load ins(%gm : memref<256x128xf16, #hivm.address_space<gm>>) outs(%l1 : memref<256x128xf16, #hivm.address_space<cbuf>>) {pre_alloc}
  return
}
func.func @copy_user_opt_in(%gm: memref<256x128xf16, #hivm.address_space<gm>>, %l1: memref<256x128xf16, #hivm.address_space<cbuf>>) {
  hivm.hir.copy ins(%gm : memref<256x128xf16, #hivm.address_space<gm>>) outs(%l1 : memref<256x128xf16, #hivm.address_space<cbuf>>) {pre_alloc}
  return
}

// -----

// A per-op instruction has higher priority than the global switch in both
// directions: `no_pre_alloc` turns an otherwise auto-marked load off, while
// `pre_alloc` keeps it on. If both are present, `no_pre_alloc` wins.
// CHECK-LABEL: func.func @global_on_user_off
// CHECK: hivm.hir.load ins({{.*}}) outs({{.*}}) {no_pre_alloc}
// ENABLE-LABEL: func.func @global_on_user_off
// ENABLE: hivm.hir.load ins({{.*}}) outs({{.*}}) {no_pre_alloc}
// CHECK-LABEL: func.func @global_on_user_on
// CHECK: hivm.hir.load ins({{.*}}) outs({{.*}}) {pre_alloc}
// ENABLE-LABEL: func.func @global_on_user_on
// ENABLE: hivm.hir.load ins({{.*}}) outs({{.*}}) {pre_alloc}
// CHECK-LABEL: func.func @global_on_both
// CHECK: hivm.hir.load ins({{.*}}) outs({{.*}}) {no_pre_alloc, pre_alloc}
// ENABLE-LABEL: func.func @global_on_both
// ENABLE: hivm.hir.load ins({{.*}}) outs({{.*}}) {no_pre_alloc}
func.func @global_on_user_off(%gm: memref<256x128xf16, #hivm.address_space<gm>>, %l1: memref<256x128xf16, #hivm.address_space<cbuf>>) {
  hivm.hir.load ins(%gm : memref<256x128xf16, #hivm.address_space<gm>>) outs(%l1 : memref<256x128xf16, #hivm.address_space<cbuf>>) {no_pre_alloc}
  return
}
func.func @global_on_user_on(%gm: memref<256x128xf16, #hivm.address_space<gm>>, %l1: memref<256x128xf16, #hivm.address_space<cbuf>>) {
  hivm.hir.load ins(%gm : memref<256x128xf16, #hivm.address_space<gm>>) outs(%l1 : memref<256x128xf16, #hivm.address_space<cbuf>>) {pre_alloc}
  return
}
func.func @global_on_both(%gm: memref<256x128xf16, #hivm.address_space<gm>>, %l1: memref<256x128xf16, #hivm.address_space<cbuf>>) {
  hivm.hir.load ins(%gm : memref<256x128xf16, #hivm.address_space<gm>>) outs(%l1 : memref<256x128xf16, #hivm.address_space<cbuf>>) {pre_alloc, no_pre_alloc}
  return
}
