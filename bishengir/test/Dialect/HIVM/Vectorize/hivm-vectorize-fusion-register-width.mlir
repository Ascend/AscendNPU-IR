// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend950PR_9579 \
// RUN:   --hivm-vectorize --verify-each | FileCheck %s

module {
  // CHECK-LABEL: func.func private @narrow_then_multiply_fused_0
  // CHECK: %[[STEP:.*]] = arith.constant 64 : index
  // CHECK: scf.for {{.*}} step %[[STEP]]
  // CHECK: arith.truncf {{.*}} : vector<64xf32> to vector<64xf16>
  // CHECK: arith.mulf {{.*}} : vector<64xf16>
  // CHECK-LABEL: func.func @narrow_then_multiply(
  // CHECK: call @narrow_then_multiply_fused_0
  func.func @narrow_then_multiply(%input: tensor<1x128xf32>,
                                  %rhs: tensor<1x128xf16>,
                                  %init: tensor<1x128xf16>)
      -> tensor<1x128xf16> {
    %narrow = hivm.hir.vcast ins(%input : tensor<1x128xf32>)
        outs(%init : tensor<1x128xf16>) -> tensor<1x128xf16>
    %result = hivm.hir.vmul ins(%narrow, %rhs : tensor<1x128xf16>, tensor<1x128xf16>)
        outs(%init : tensor<1x128xf16>) -> tensor<1x128xf16>
    return %result : tensor<1x128xf16>
  }

  // A group containing only f16 values can still use the full 128-lane tile.
  // CHECK-LABEL: func.func private @f16_chain_fused_0
  // CHECK: arith.addf {{.*}} : vector<128xf16>
  // CHECK: arith.mulf {{.*}} : vector<128xf16>
  // CHECK-LABEL: func.func @f16_chain(
  // CHECK: call @f16_chain_fused_0
  func.func @f16_chain(%lhs: tensor<1x128xf16>,
                       %rhs: tensor<1x128xf16>,
                       %init: tensor<1x128xf16>) -> tensor<1x128xf16> {
    %sum = hivm.hir.vadd ins(%lhs, %rhs : tensor<1x128xf16>, tensor<1x128xf16>)
        outs(%init : tensor<1x128xf16>) -> tensor<1x128xf16>
    %result = hivm.hir.vmul ins(%sum, %rhs : tensor<1x128xf16>, tensor<1x128xf16>)
        outs(%init : tensor<1x128xf16>) -> tensor<1x128xf16>
    return %result : tensor<1x128xf16>
  }
}
