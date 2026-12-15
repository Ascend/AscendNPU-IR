// RUN: bishengir-opt %s --hivm-vectorize=phase=buffers --verify-each \
// RUN:   | FileCheck %s

// i8 transposes are scalarized before the V2 buffer vectorizer because the
// regbase scatter/gather paths cannot express byte-granular sub-VL stores.

module {
  func.func @transpose_i8(%src: memref<3x13xi8>, %dst: memref<13x3xi8>) {
    hivm.hir.vtranspose ins(%src : memref<3x13xi8>)
        outs(%dst : memref<13x3xi8>) permutation = [1, 0]
    return
  }
}

// CHECK-LABEL: func.func private @transpose_i8_fused_0(
// CHECK-NOT: hivm.hir.vtranspose
// CHECK: scf.for
// CHECK: memref.load
// CHECK: memref.store
// CHECK-LABEL: func.func @transpose_i8
// CHECK: call @transpose_i8_fused_0
