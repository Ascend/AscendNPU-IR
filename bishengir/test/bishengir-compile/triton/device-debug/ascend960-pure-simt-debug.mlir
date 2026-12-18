// REQUIRES: enable-lir-compile, enable_triton_ir_compiless
//
// Regression test for Ascend960 pure-SIMT kernels using Triton device debug
// ops: `_mlir_ciface_*_simt` definitions must resolve from the Ascend960
// template bitcode.
//
// RUN: mkdir -p %t.saved
// RUN: env BISHENG_BACKEND=process bishengir-compile %s --target=Ascend960 \
// RUN:   --pure-simt --enable-triton-ir-compile --enable-triton-kernel-compile \
// RUN:   --enable-simt-device-debug=true --save-temps=%t.saved \
// RUN:   -o %t.saved/kernel.o
// RUN: test -s %t.saved/kernel.o
// RUN: FileCheck %s --input-file=%t.saved/kernel.ll

// CHECK: declare extern_weak dso_local void @_mlir_ciface_print_scalar_int32_t_gm_simt(ptr addrspace(1), i64, i32, i8)
// CHECK: declare extern_weak dso_local void @_mlir_ciface_assert_scalar_bool_gm_simt(ptr addrspace(1), i64, i1)
// CHECK-LABEL: define dso_local void @debug_ops(
// CHECK: call void @_mlir_ciface_init_debug
// CHECK: call simt_entry void @debug_ops_vf_simt(
// CHECK-LABEL: define internal simt_entry void @debug_ops_vf_simt(
// CHECK: call void @_mlir_ciface_print_scalar_int32_t_gm_simt(
// CHECK: call void @_mlir_ciface_assert_scalar_bool_gm_simt(

module {
  tt.func public @debug_ops(%condition: i1, %value: i32)
      attributes {noinline = false} {
    tt.print "value: " {hex = false, isSigned = array<i32: 1>}
      : %value : i32
    tt.assert %condition, "condition failed" : i1
    tt.return
  }
}
