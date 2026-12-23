// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 %s -hfusion-pre-vectorization-fusion | FileCheck %s --check-prefix=DIRECT
// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 %s --hfusion-normalize-ops \
// RUN:   -hfusion-pre-vectorization-fusion | FileCheck %s --check-prefix=DIRECT

// Verify that generalizing an HFusion high-precision sqrt preserves its
// precision semantics in the scalar body of the resulting linalg.generic.

// DIRECT-LABEL: func.func @preserve_sqrtfhp
// DIRECT: linalg.generic
// DIRECT-NOT: math.sqrt
// DIRECT: mathExt.sqrtfhp
// DIRECT-NOT: math.sqrt
// DIRECT: return
func.func @preserve_sqrtfhp(%in: tensor<512xf32>, %out: tensor<512xf32>)
    -> tensor<512xf32> {
  %result = hfusion.elemwise_unary {fun = #hfusion.unary_fn<sqrtfhp>}
      ins(%in : tensor<512xf32>)
      outs(%out : tensor<512xf32>) -> tensor<512xf32>
  return %result : tensor<512xf32>
}
