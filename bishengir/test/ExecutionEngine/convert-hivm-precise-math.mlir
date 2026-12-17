// REQUIRES: execution-engine
// RUN: bishengir-opt --execution-engine-convert-hivm-to-upstream="convert-to-named-op=true" %s --split-input-file | FileCheck %s --check-prefixes=COMMON,NAMED
// RUN: bishengir-opt --execution-engine-convert-hivm-to-upstream="convert-to-named-op=false" %s --split-input-file | FileCheck %s --check-prefixes=COMMON,DIRECT
// RUN: bishengir-opt --convert-hivm-to-hfusion="convert-to-named-op=true" %s --split-input-file | FileCheck %s --check-prefixes=COMMON,NAMED
// RUN: bishengir-opt --convert-hivm-to-hfusion="convert-to-named-op=false" %s --split-input-file | FileCheck %s --check-prefixes=COMMON,DIRECT

// The high-precision marker is preserved when HIVM sqrt is converted back to
// upstream dialects.
func.func @hp_sqrt(%in: tensor<32x32xf32>, %out: tensor<32x32xf32>) -> tensor<32x32xf32> {
  %0 = hivm.hir.vsqrt ins(%in : tensor<32x32xf32>) outs(%out : tensor<32x32xf32>) isHP = true -> tensor<32x32xf32>
  return %0 : tensor<32x32xf32>
}

// COMMON-LABEL: func.func @hp_sqrt
// NAMED: hfusion.elemwise_unary {fun = #hfusion.unary_fn<sqrtfhp>}
// DIRECT: linalg.map
// DIRECT: mathExt.sqrtfhp
// COMMON-NOT: linalg.sqrt

// -----

// Default sqrt keeps the default linalg.sqrt lowering.
func.func @default_sqrt(%in: tensor<32x32xf32>, %out: tensor<32x32xf32>) -> tensor<32x32xf32> {
  %0 = hivm.hir.vsqrt ins(%in : tensor<32x32xf32>) outs(%out : tensor<32x32xf32>) -> tensor<32x32xf32>
  return %0 : tensor<32x32xf32>
}

// COMMON-LABEL: func.func @default_sqrt
// COMMON: linalg.sqrt
// COMMON-NOT: sqrtfhp
