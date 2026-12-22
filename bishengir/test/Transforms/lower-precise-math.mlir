// RUN: bishengir-opt --lower-precise-math %s -split-input-file -o - | FileCheck %s

// f32 tensor division -> hfusion divfhp (vector high precision path).
module {
  func.func @precise_div_tensor_f32(%lhs: tensor<4x8xf32>, %rhs: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = arithExt.divfhp %lhs, %rhs : tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
}

// CHECK-LABEL: func.func @precise_div_tensor_f32
// CHECK: hfusion.elemwise_binary {fun = #hfusion.binary_fn<divfhp>}
// CHECK-SAME: ins(%{{.*}}, %{{.*}} : tensor<4x8xf32>, tensor<4x8xf32>)
// CHECK-NOT: arithExt.divfhp

// -----

// f32 tensor sqrt -> hfusion sqrtfhp (vector high precision path).
module {
  func.func @precise_sqrt_tensor_f32(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = mathExt.sqrtfhp %arg0 : tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
}

// CHECK-LABEL: func.func @precise_sqrt_tensor_f32
// CHECK: hfusion.elemwise_unary {fun = #hfusion.unary_fn<sqrtfhp>}
// CHECK-SAME: ins(%{{.*}} : tensor<4x8xf32>)
// CHECK-NOT: mathExt.sqrtfhp

// -----

// Non-f32 tensor sqrt falls back to the default sqrt semantics.
module {
  func.func @precise_sqrt_tensor_f16(%arg0: tensor<4x8xf16>) -> tensor<4x8xf16> {
    %0 = mathExt.sqrtfhp %arg0 : tensor<4x8xf16>
    return %0 : tensor<4x8xf16>
  }
}

// CHECK-LABEL: func.func @precise_sqrt_tensor_f16
// CHECK: hfusion.elemwise_unary {fun = #hfusion.unary_fn<sqrt>}
// CHECK-NOT: mathExt.sqrtfhp

// -----

// Scalar f32 div uses the correctly rounded SIMT entry.
module {
  func.func @precise_div_scalar_f32(%lhs: f32, %rhs: f32) -> f32 {
    %0 = arithExt.divfhp %lhs, %rhs : f32
    return %0 : f32
  }
}

// CHECK-LABEL: func.func @precise_div_scalar_f32
// CHECK: ascend_dpx.div_rn {{.*}}, {{.*}} : (f32, f32) -> f32
// CHECK-NOT: arithExt.divfhp

// -----

// Scalar non-f32 div falls back to arith.divf.
module {
  func.func @precise_div_scalar_f16(%lhs: f16, %rhs: f16) -> f16 {
    %0 = arithExt.divfhp %lhs, %rhs : f16
    return %0 : f16
  }
}

// CHECK-LABEL: func.func @precise_div_scalar_f16
// CHECK: arith.divf {{.*}}, {{.*}} : f16
// CHECK-NOT: arithExt.divfhp

// -----

// Scalar f32 sqrt uses the correctly rounded SIMT entry.
module {
  func.func @precise_sqrt_scalar_f32(%arg0: f32) -> f32 {
    %0 = mathExt.sqrtfhp %arg0 : f32
    return %0 : f32
  }
}

// CHECK-LABEL: func.func @precise_sqrt_scalar_f32
// CHECK: ascend_dpx.sqrt_rn {{.*}} : (f32) -> f32
// CHECK-NOT: mathExt.sqrtfhp

// -----

// Scalar non-f32 sqrt falls back to math.sqrt.
module {
  func.func @precise_sqrt_scalar_f16(%arg0: f16) -> f16 {
    %0 = mathExt.sqrtfhp %arg0 : f16
    return %0 : f16
  }
}

// CHECK-LABEL: func.func @precise_sqrt_scalar_f16
// CHECK: math.sqrt {{.*}} : f16
// CHECK-NOT: mathExt.sqrtfhp

// -----

// Scalar mathExt.sqrtfhp inside a linalg.generic is the internal op produced
// by HFusion and must be left untouched for later vectorization.
module {
  func.func @internal_sqrt_in_linalg(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %empty = tensor.empty() : tensor<4x8xf32>
    %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%arg0 : tensor<4x8xf32>) outs(%empty : tensor<4x8xf32>) {
    ^bb0(%in: f32, %out: f32):
      %r = mathExt.sqrtfhp %in : f32
      linalg.yield %r : f32
    } -> tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
}

// CHECK-LABEL: func.func @internal_sqrt_in_linalg
// CHECK: mathExt.sqrtfhp {{.*}} : f32
// CHECK-NOT: ascend_dpx.sqrt_rn

// -----

// Dynamic shapes: tensor.empty must carry the input's dynamic sizes.
module {
  func.func @precise_sqrt_tensor_dynamic(%arg0: tensor<?x?xf32>) -> tensor<?x?xf32> {
    %0 = mathExt.sqrtfhp %arg0 : tensor<?x?xf32>
    return %0 : tensor<?x?xf32>
  }
}

// CHECK-LABEL: func.func @precise_sqrt_tensor_dynamic
// CHECK: tensor.dim {{.*}} : tensor<?x?xf32>
// CHECK: tensor.empty(%{{.*}}, %{{.*}}) : tensor<?x?xf32>
// CHECK: hfusion.elemwise_unary {fun = #hfusion.unary_fn<sqrtfhp>}
// CHECK-NOT: mathExt.sqrtfhp

// -----

// Dynamic shapes for division use the lhs sizes.
module {
  func.func @precise_div_tensor_dynamic(%lhs: tensor<?x?xf32>, %rhs: tensor<?x?xf32>) -> tensor<?x?xf32> {
    %0 = arithExt.divfhp %lhs, %rhs : tensor<?x?xf32>
    return %0 : tensor<?x?xf32>
  }
}

// CHECK-LABEL: func.func @precise_div_tensor_dynamic
// CHECK: tensor.dim {{.*}} : tensor<?x?xf32>
// CHECK: tensor.empty(%{{.*}}, %{{.*}}) : tensor<?x?xf32>
// CHECK: hfusion.elemwise_binary {fun = #hfusion.binary_fn<divfhp>}
// CHECK-NOT: arithExt.divfhp
