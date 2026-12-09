// RUN: not bishengir-opt -hacc-append-device-spec=target=Ascend910B4 %s --hivm-normalize-ops 2>&1 | FileCheck %s

// The pass only runs on regbased targets and reports a diagnostic instead of
// crashing when it is asked to run on a membased one.
// CHECK: hivm-normalize-ops only supports regbased targets
func.func @membased_target_rejected(%a: tensor<4xf32>) -> tensor<4xf32> {
  %e = tensor.empty() : tensor<4xf32>
  return %e : tensor<4xf32>
}
