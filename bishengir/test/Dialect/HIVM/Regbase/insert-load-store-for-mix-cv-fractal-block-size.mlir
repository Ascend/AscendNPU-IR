// RUN: bishengir-opt %s \
// RUN:   -hivm-insert-load-store-for-mix-cv \
// RUN:   | FileCheck %s

// UB-to-L1 layout conversion is not inserted, so both operands stay rank-2
// and are consumed by mmadL1 directly.

// CHECK-LABEL: @test_ub2l1_fractal_block_size_a5_b8
// CHECK-NOT: tensor.expand_shape
// CHECK-NOT: hivm.hir.vtranspose
// CHECK: hivm.hir.mmadL1 {{.*}} ins(%{{.*}}, %{{.*}}, %true, %c32, %c32, %c32 : tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>, i1, index, index, index)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9599">} {
  func.func @test_ub2l1_fractal_block_size_a5_b8(%arg0: tensor<32x32xf8E4M3FN>, %arg1: tensor<32x32xf8E4M3FN>)
      -> tensor<32x32xf32>
      attributes {hacc.entry,
                  hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %true = arith.constant true
    %c32 = arith.constant 32 : index
    %init = tensor.empty() : tensor<32x32xf32>
    %scope_result = scope.scope : () -> tensor<32x32xf8E4M3FN> {
      scope.return %arg1 : tensor<32x32xf8E4M3FN>
    }
    %res = hivm.hir.mmadL1 {already_set_real_mkn}
        ins(%arg0, %scope_result, %true, %c32, %c32, %c32
            : tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>, i1, index, index, index)
        outs(%init : tensor<32x32xf32>) -> tensor<32x32xf32>
    return %res : tensor<32x32xf32>
  }
}
