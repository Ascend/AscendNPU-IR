// RUN: bishengir-opt -convert-hfusion-to-hivm %s --split-input-file | FileCheck %s

// High-precision sqrt keeps its semantic marker on the HIVM op so that
// converting the vector side back to HFusion/linalg does not lose precision.
func.func @sqrtfhp_to_hivm(%in: tensor<32x32xf32>, %out: tensor<32x32xf32>) -> tensor<32x32xf32> {
  %0 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<sqrtfhp>}
      ins(%in : tensor<32x32xf32>) outs(%out : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %0 : tensor<32x32xf32>
}

// CHECK-LABEL: func.func @sqrtfhp_to_hivm
// CHECK: hivm.hir.vsqrt {{.*}} isHP = true
// CHECK-NOT: hfusion.elemwise_unary

// -----

// Default sqrt keeps the default non-HP form.
func.func @sqrt_to_hivm(%in: tensor<32x32xf32>, %out: tensor<32x32xf32>) -> tensor<32x32xf32> {
  %0 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<sqrt>}
      ins(%in : tensor<32x32xf32>) outs(%out : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %0 : tensor<32x32xf32>
}

// CHECK-LABEL: func.func @sqrt_to_hivm
// CHECK: hivm.hir.vsqrt
// CHECK-NOT: isHP
// CHECK-NOT: hfusion.elemwise_unary
