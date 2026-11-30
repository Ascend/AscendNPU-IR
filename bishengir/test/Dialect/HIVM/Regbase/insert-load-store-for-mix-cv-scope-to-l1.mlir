// RUN: bishengir-opt %s -split-input-file \
// RUN:   -hivm-insert-load-store-for-mix-cv \
// RUN:   | FileCheck %s

// CHECK-LABEL: @scope_to_mmadL1
// CHECK: %[[SCOPE:.+]] = scope.scope
// The scope result is consumed directly; no UB-to-L1 layout conversion.
// CHECK-NOT: tensor.expand_shape
// CHECK-NOT: hivm.hir.vtranspose
// CHECK: hivm.hir.mmadL1 {{.*}}ins(%[[SCOPE]]
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func @scope_to_mmadL1(%arg0: tensor<16x16xf32>)
      -> tensor<16x16xf32>
      attributes {hacc.entry,
                  hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %true = arith.constant true
    %c16 = arith.constant 16 : index
    %init = tensor.empty() : tensor<16x16xf32>
    %scope_result = scope.scope : () -> tensor<16x16xf32> {
      scope.return %arg0 : tensor<16x16xf32>
    }
    %res = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_already_inserted = true}
        ins(%scope_result, %arg0, %true, %c16, %c16, %c16
            : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index)
        outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %res : tensor<16x16xf32>
  }
}
