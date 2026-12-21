// RUN: bishengir-opt %s --hfusion-normalize-ops | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9589 --hfusion-normalize-ops | FileCheck %s

// CHECK-LABEL: func.func @powf_nonsplat_exponent
// CHECK: arith.constant dense<[2.000000e+00, 3.000000e+00, 4.000000e+00, 5.000000e+00]>
// CHECK: hfusion.select
// CHECK: return
func.func @powf_nonsplat_exponent(%base: tensor<4xf32>) -> tensor<4xf32> {
  %exp = arith.constant dense<[2.0, 3.0, 4.0, 5.0]> : tensor<4xf32>
  %out = tensor.empty() : tensor<4xf32>
  %res = hfusion.elemwise_binary {fun = #hfusion.binary_fn<powf>}
    ins(%base, %exp : tensor<4xf32>, tensor<4xf32>)
    outs(%out : tensor<4xf32>) -> tensor<4xf32>
  return %res : tensor<4xf32>
}

// CHECK-LABEL: func.func @powf_cast_runtime_fill
// CHECK: linalg.fill ins(%arg1 : f16)
// CHECK: hfusion.select
// CHECK: return
func.func @powf_cast_runtime_fill(%base: tensor<4xf32>, %scalar: f16) -> tensor<4xf32> {
  %empty_f16 = tensor.empty() : tensor<4xf16>
  %fill = linalg.fill ins(%scalar : f16) outs(%empty_f16 : tensor<4xf16>) -> tensor<4xf16>
  %out = tensor.empty() : tensor<4xf32>
  %exp = hfusion.cast {enable_overflow = true, round_mode = #hfusion.round_mode<trunc>}
    ins(%fill : tensor<4xf16>) outs(%out : tensor<4xf32>) -> tensor<4xf32>
  %res = hfusion.elemwise_binary {fun = #hfusion.binary_fn<powf>}
    ins(%base, %exp : tensor<4xf32>, tensor<4xf32>)
    outs(%out : tensor<4xf32>) -> tensor<4xf32>
  return %res : tensor<4xf32>
}
