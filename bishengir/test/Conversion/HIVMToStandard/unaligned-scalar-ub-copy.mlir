// RUN: bishengir-opt %s -convert-hivm-to-std -split-input-file | FileCheck %s

// CHECK: func.func private @copy_ubuf_to_ubuf_1d_float_by_scalar(memref<{{.*}}>, memref<{{.*}}>) attributes
// CHECK-LABEL: func.func @ub_copy_scalar_a3
// CHECK: call @copy_ubuf_to_ubuf_1d_float_by_scalar(%{{.*}}, %{{.*}}) : (memref<{{.*}}>, memref<{{.*}}>) -> ()
module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
  func.func @ub_copy_scalar_a3(
      %src: memref<8xf32, #hivm.address_space<ub>>,
      %dst: memref<8xf32, #hivm.address_space<ub>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    hivm.hir.copy ins(%src : memref<8xf32, #hivm.address_space<ub>>)
        outs(%dst : memref<8xf32, #hivm.address_space<ub>>) {unaligned_scalar_copy}
    return
  }
}

// -----

// CHECK: func.func private @copy_ubuf_to_ubuf_2d_float_by_scalar(memref<{{.*}}>, memref<{{.*}}>) attributes
// CHECK-LABEL: func.func @ub_copy_scalar_2d_a3
// CHECK: call @copy_ubuf_to_ubuf_2d_float_by_scalar(%{{.*}}, %{{.*}}) : (memref<{{.*}}>, memref<{{.*}}>) -> ()
module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
  func.func @ub_copy_scalar_2d_a3(
      %src: memref<4x8xf32, #hivm.address_space<ub>>,
      %dst: memref<4x8xf32, #hivm.address_space<ub>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    hivm.hir.copy ins(%src : memref<4x8xf32, #hivm.address_space<ub>>)
        outs(%dst : memref<4x8xf32, #hivm.address_space<ub>>) {unaligned_scalar_copy}
    return
  }
}

// -----

// CHECK: func.func private @copy_ubuf_to_ubuf_1d_float(
// CHECK-NOT: _by_scalar
// CHECK-LABEL: func.func @ub_copy_default_a3
// CHECK: call @copy_ubuf_to_ubuf_1d_float(%{{.*}}, %{{.*}}) : (memref<{{.*}}>, memref<{{.*}}>) -> ()
module attributes {hacc.target = #hacc.target<"Ascend910B3">} {
  func.func @ub_copy_default_a3(
      %src: memref<8xf32, #hivm.address_space<ub>>,
      %dst: memref<8xf32, #hivm.address_space<ub>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    hivm.hir.copy ins(%src : memref<8xf32, #hivm.address_space<ub>>)
        outs(%dst : memref<8xf32, #hivm.address_space<ub>>)
    return
  }
}

// -----

// CHECK: func.func private @copy_ubuf_to_ubuf_1d_float(
// CHECK-NOT: _by_scalar
// CHECK-LABEL: func.func @ub_copy_scalar_a5
// CHECK: call @copy_ubuf_to_ubuf_1d_float(
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @ub_copy_scalar_a5(
      %src: memref<8xf32, #hivm.address_space<ub>>,
      %dst: memref<8xf32, #hivm.address_space<ub>>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
    hivm.hir.copy ins(%src : memref<8xf32, #hivm.address_space<ub>>)
        outs(%dst : memref<8xf32, #hivm.address_space<ub>>) {unaligned_scalar_copy}
    return
  }
}
