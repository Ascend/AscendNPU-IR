// REQUIRES: asserts
// RUN: bishengir-opt %s -split-input-file -mlir-disable-threading \
// RUN:   -hfusion-auto-vectorize-v2="emit-transform-sequence=true" \
// RUN:   -debug-only=av2-fusion-debug -o /dev/null 2>&1 | FileCheck %s --strict-whitespace

// CHECK-LABEL: {{^}}AV2 plan for @vsstb_producer (attempt 1, MCF=on)
// CHECK:       {{^}}  Try to fuse Op=#1 as a producer through consumer Op=#2
// CHECK-NEXT:  {{^}}    Producer fusion rejected. Reason: A VSSTB operation cannot fuse as a producer
// CHECK:       {{^}}Attempt #1 skipped transform application (emit-only){{$}}
func.func @vsstb_producer(%arg0: tensor<2x2x16xf16>) -> tensor<2x2x16xf16>
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = tensor.empty() : tensor<2x2x16xf16>
  %transposed = linalg.transpose ins(%arg0 : tensor<2x2x16xf16>) outs(%0 : tensor<2x2x16xf16>) permutation = [1, 0, 2]
  %1 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
      ins(%transposed : tensor<2x2x16xf16>) outs(%0 : tensor<2x2x16xf16>)
      -> tensor<2x2x16xf16>
  return %1 : tensor<2x2x16xf16>
}

// -----

// The second user of this non-generic producer is the return.
// CHECK-LABEL: {{^}}AV2 plan for @returned_producer (attempt 1, MCF=on)
// CHECK:       {{^}}  Try to fuse Op=#1 as a producer through consumer Op=#2
// CHECK-NEXT:  {{^}}    Producer fusion rejected. Reason: The producer's users do not all share a fusion group
// CHECK:       {{^}}Attempt #1 skipped transform application (emit-only){{$}}
func.func @returned_producer(%arg0: tensor<64xf32>) -> (tensor<64xf32>, tensor<64xf32>)
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = tensor.empty() : tensor<64xf32>
  %1 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
      ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>)
      -> tensor<64xf32>
  %2 = linalg.elemwise_unary {fun = #linalg.unary_fn<log>}
      ins(%1 : tensor<64xf32>) outs(%0 : tensor<64xf32>)
      -> tensor<64xf32>
  return %1, %2 : tensor<64xf32>, tensor<64xf32>
}
