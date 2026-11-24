// RUN: bishengir-opt -hivm-clone-zero-vbrc %s -split-input-file | FileCheck %s

// A scalar-zero vbrc is cloned so each use has its own vbrc and empty.
// CHECK-LABEL: func.func @clone_zero_vbrc_per_use(
// CHECK: %[[EA:.*]] = tensor.empty() : tensor<16x16xf32>
// CHECK: %[[EB:.*]] = tensor.empty() : tensor<16x16xf32>
// CHECK: %[[CLONE:.*]] = hivm.hir.vbrc ins(%{{.*}} : f32) outs(%[[EB]] : tensor<16x16xf32>)
// CHECK: %[[ORIG:.*]] = hivm.hir.vbrc ins(%{{.*}} : f32) outs(%[[EA]] : tensor<16x16xf32>)
// CHECK: hivm.hir.vadd ins(%[[CLONE]],
// CHECK: hivm.hir.vadd ins(%[[ORIG]],
func.func @clone_zero_vbrc_per_use(
    %lhs: tensor<16x16xf32>, %rhs: tensor<16x16xf32>)
    -> (tensor<16x16xf32>, tensor<16x16xf32>) {
  %cst = arith.constant 0.000000e+00 : f32
  %empty = tensor.empty() : tensor<16x16xf32>
  %zero = hivm.hir.vbrc ins(%cst : f32) outs(%empty : tensor<16x16xf32>)
      -> tensor<16x16xf32>
  %out0 = tensor.empty() : tensor<16x16xf32>
  %out1 = tensor.empty() : tensor<16x16xf32>
  %a = hivm.hir.vadd ins(%zero, %lhs : tensor<16x16xf32>, tensor<16x16xf32>)
      outs(%out0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %b = hivm.hir.vadd ins(%zero, %rhs : tensor<16x16xf32>, tensor<16x16xf32>)
      outs(%out1 : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %a, %b : tensor<16x16xf32>, tensor<16x16xf32>
}

// -----

// A non-zero scalar broadcast stays shared.
// CHECK-LABEL: func.func @keep_nonzero_vbrc(
// CHECK: hivm.hir.vbrc
// CHECK-NOT: hivm.hir.vbrc
// CHECK: return
func.func @keep_nonzero_vbrc(
    %lhs: tensor<16x16xf32>, %rhs: tensor<16x16xf32>)
    -> (tensor<16x16xf32>, tensor<16x16xf32>) {
  %cst = arith.constant 1.000000e+00 : f32
  %empty = tensor.empty() : tensor<16x16xf32>
  %one = hivm.hir.vbrc ins(%cst : f32) outs(%empty : tensor<16x16xf32>)
      -> tensor<16x16xf32>
  %out0 = tensor.empty() : tensor<16x16xf32>
  %out1 = tensor.empty() : tensor<16x16xf32>
  %a = hivm.hir.vadd ins(%one, %lhs : tensor<16x16xf32>, tensor<16x16xf32>)
      outs(%out0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %b = hivm.hir.vadd ins(%one, %rhs : tensor<16x16xf32>, tensor<16x16xf32>)
      outs(%out1 : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %a, %b : tensor<16x16xf32>, tensor<16x16xf32>
}
