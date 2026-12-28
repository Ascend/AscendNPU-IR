// RUN: bishengir-opt %s --hivm-vectorize --verify-each | FileCheck %s
// RUN: bishengir-opt %s --hivm-vectorize \
// RUN:   --insert-loop-init-copies="bufferize-function-boundaries" \
// RUN:   --verify-each | FileCheck %s --check-prefix=INIT

// The outline stage extracts a selected group into a private vector function.
// Escaping results flow through the function result, the call site keeps the
// group order, and inherited core metadata is corrected to AIV.

module {
  func.func @mix(%a: tensor<64xf32>, %b: tensor<64xf32>,
                 %init: tensor<64xf32>) -> tensor<64xf32>
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>,
                  mix_mode = "mix"} {
    %sum = hivm.hir.vadd ins(%a, %b : tensor<64xf32>, tensor<64xf32>)
        outs(%init : tensor<64xf32>) -> tensor<64xf32>
    %product = hivm.hir.vmul ins(%sum, %b : tensor<64xf32>, tensor<64xf32>)
        outs(%init : tensor<64xf32>) -> tensor<64xf32>
    return %product : tensor<64xf32>
  }

  // Both results escape the VF. A shared empty destination must become two
  // independent loop inits without copying undefined data.
  func.func @shared_empty(%a: tensor<32x64xf32>, %b: tensor<32x64xf32>,
                          %x: tensor<32x64xf32>, %y: tensor<32x64xf32>)
      -> (tensor<32x64xf32>, tensor<32x64xf32>) {
    %init = tensor.empty() : tensor<32x64xf32>
    annotation.mark %init {buffer_size_in_byte = 8192 : i64} : tensor<32x64xf32>
    %sum = hivm.hir.vadd ins(%a, %b : tensor<32x64xf32>, tensor<32x64xf32>)
        outs(%init : tensor<32x64xf32>) -> tensor<32x64xf32>
    %product = hivm.hir.vmul ins(%x, %y : tensor<32x64xf32>, tensor<32x64xf32>)
        outs(%init : tensor<32x64xf32>) -> tensor<32x64xf32>
    return %sum, %product : tensor<32x64xf32>, tensor<32x64xf32>
  }

  // A caller-provided destination may contain data that must be preserved.
  func.func @shared_arg(%init: tensor<32x64xf32>, %a: tensor<32x64xf32>,
                        %b: tensor<32x64xf32>, %x: tensor<32x64xf32>,
                        %y: tensor<32x64xf32>)
      -> (tensor<32x64xf32>, tensor<32x64xf32>) {
    %sum = hivm.hir.vadd ins(%a, %b : tensor<32x64xf32>, tensor<32x64xf32>)
        outs(%init : tensor<32x64xf32>) -> tensor<32x64xf32>
    %product = hivm.hir.vmul ins(%x, %y : tensor<32x64xf32>, tensor<32x64xf32>)
        outs(%init : tensor<32x64xf32>) -> tensor<32x64xf32>
    return %sum, %product : tensor<32x64xf32>, tensor<32x64xf32>
  }

  // The clone inherits the early mark in full. Only the static buffer size
  // can be taken from the late mark because %extent is defined after the VF.
  func.func @shared_empty_marks(%n: index, %a: tensor<32x64xf32>, %b: tensor<32x64xf32>,
                                %x: tensor<32x64xf32>, %y: tensor<32x64xf32>)
      -> (tensor<32x64xf32>, tensor<32x64xf32>) {
    %init = tensor.empty() : tensor<32x64xf32>
    annotation.mark %init {test.keep = 1 : i64} keys = ["test.early"] values = [%n : index] : tensor<32x64xf32>
    %sum = hivm.hir.vadd ins(%a, %b : tensor<32x64xf32>, tensor<32x64xf32>)
        outs(%init : tensor<32x64xf32>) -> tensor<32x64xf32>
    %product = hivm.hir.vmul ins(%x, %y : tensor<32x64xf32>, tensor<32x64xf32>)
        outs(%init : tensor<32x64xf32>) -> tensor<32x64xf32>
    %extent = arith.addi %n, %n : index
    annotation.mark %init {buffer_size_in_byte = 8192 : i64, test.late = 2 : i64} keys = ["test.dynamic"] values = [%extent : index] : tensor<32x64xf32>
    return %sum, %product : tensor<32x64xf32>, tensor<32x64xf32>
  }
}

// CHECK-LABEL: func.func private @mix_fused_0(
// CHECK-SAME: hivm.func_core_type = #hivm.func_core_type<AIV>
// CHECK-SAME: hivm.vector_function
// CHECK-SAME: mix_mode = "aiv"
// CHECK-SAME: no_inline
// CHECK: arith.addf
// CHECK: arith.mulf
// CHECK: return
// CHECK-LABEL: func.func @mix(
// CHECK: call @mix_fused_0
// CHECK-SAME: {hivm.vector_function, no_inline}
// CHECK-NOT: hivm.hir.vadd
// CHECK: return

// INIT-LABEL: func.func private @shared_empty_fused_0(
// INIT-NOT: bufferization.alloc_tensor
// INIT: %[[ADD:.*]] = scf.for {{.*}} iter_args({{.*}} = %arg2)
// INIT-NOT: bufferization.alloc_tensor
// INIT: arith.addf
// INIT-NOT: bufferization.alloc_tensor
// INIT: %[[MUL:.*]] = scf.for {{.*}} iter_args({{.*}} = %arg5)
// INIT: arith.mulf
// INIT: return %[[ADD]], %[[MUL]] :
// INIT-LABEL: func.func @shared_empty(
// INIT: %[[SUM:.*]] = tensor.empty()
// INIT: annotation.mark %[[SUM]] {buffer_size_in_byte = 8192 : i64}
// INIT: %[[PRODUCT:.*]] = tensor.empty()
// INIT: annotation.mark %[[PRODUCT]] {buffer_size_in_byte = 8192 : i64}
// INIT: %[[OUT:.*]]:2 = call @shared_empty_fused_0(%arg0, %arg1, %[[SUM]], %arg2, %arg3, %[[PRODUCT]])
// INIT-NEXT: return %[[OUT]]#0, %[[OUT]]#1 :

// INIT-LABEL: func.func private @shared_arg_fused_0(
// INIT: %[[COPY:.*]] = bufferization.alloc_tensor() copy(%arg2)
// INIT: %[[ADD:.*]] = scf.for {{.*}} iter_args({{.*}} = %[[COPY]])
// INIT: arith.addf
// INIT: %[[MUL:.*]] = scf.for {{.*}} iter_args({{.*}} = %arg2)
// INIT: arith.mulf
// INIT: return %[[ADD]], %[[MUL]] :
// INIT-LABEL: func.func @shared_arg(
// INIT: %[[OUT:.*]]:2 = call @shared_arg_fused_0(%arg1, %arg2, %arg0, %arg3, %arg4)
// INIT-NEXT: return %[[OUT]]#0, %[[OUT]]#1 :

// CHECK-LABEL: func.func @shared_empty_marks(
// CHECK: %[[ORIG:.*]] = tensor.empty()
// CHECK: annotation.mark %[[ORIG]] {test.keep = 1 : i64} keys = ["test.early"] values = [%arg0 : index]
// CHECK: %[[CLONE:.*]] = tensor.empty()
// CHECK-DAG: annotation.mark %[[CLONE]] {test.keep = 1 : i64} keys = ["test.early"] values = [%arg0 : index]
// CHECK-DAG: annotation.mark %[[CLONE]] {buffer_size_in_byte = 8192 : i64} : tensor<32x64xf32>
// CHECK: call @shared_empty_marks_fused_0(%arg1, %arg2, %[[ORIG]], %arg3, %arg4, %[[CLONE]])
// CHECK: %[[EXTENT:.*]] = arith.addi %arg0, %arg0
// CHECK: annotation.mark %[[ORIG]] {buffer_size_in_byte = 8192 : i64, test.late = 2 : i64} keys = ["test.dynamic"] values = [%[[EXTENT]] : index]
