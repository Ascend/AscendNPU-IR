// RUN: bishengir-opt %s --hfusion-auto-vectorize-v2 --outline-vector-function -split-input-file 2>&1 | FileCheck %s --implicit-check-not="AutoVectorizeV2 failed"

// A user that AV2 never plans (here hfusion.flip) is an exterior consumer of
// the outlined region. It must not hide its producer from leaf planning: the
// producer becomes a leaf, is tiled/outlined, and the flip stays outside.

// CHECK-LABEL: func.func @flip_consumes_interleave_outlined_vf_0(
// CHECK-SAME: hivm.vector_function
// CHECK: hfusion.interleave
// CHECK-LABEL: func.func @flip_consumes_interleave(
// CHECK: func.call @flip_consumes_interleave_outlined_vf_0
// CHECK: hfusion.flip
func.func @flip_consumes_interleave(
    %arg0: tensor<4x8xf32>, %arg1: tensor<4x8xf32>) -> tensor<4x16xf32>
    attributes {
      hacc.function_kind = #hacc.function_kind<DEVICE>,
      parallel_mode = "simd"
    } {
  %interleave = hfusion.interleave %arg0, %arg1
      : tensor<4x8xf32>, tensor<4x8xf32> -> tensor<4x16xf32>
  %flip = hfusion.flip %interleave
      : tensor<4x16xf32> flip_axis = 1 -> tensor<4x16xf32>
  return %flip : tensor<4x16xf32>
}

// -----

// CHECK-LABEL: func.func @flip_consumes_generic_outlined_vf_0(
// CHECK-SAME: hivm.vector_function
// CHECK: arith.addf {{.*}} : vector<
// CHECK-LABEL: func.func @flip_consumes_generic(
// CHECK: func.call @flip_consumes_generic_outlined_vf_0
// CHECK: hfusion.flip
func.func @flip_consumes_generic(
    %arg0: tensor<64x16xf32>, %arg1: tensor<64x16xf32>) -> tensor<64x16xf32>
    attributes {
      hacc.function_kind = #hacc.function_kind<DEVICE>,
      parallel_mode = "simd"
    } {
  %empty = tensor.empty() : tensor<64x16xf32>
  %sum = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>,
                       affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]
    } ins(%arg0, %arg1 : tensor<64x16xf32>, tensor<64x16xf32>)
      outs(%empty : tensor<64x16xf32>) {
  ^bb0(%a: f32, %b: f32, %out: f32):
    %added = arith.addf %a, %b : f32
    linalg.yield %added : f32
  } -> tensor<64x16xf32>
  %flip = hfusion.flip %sum
      : tensor<64x16xf32> flip_axis = 1 -> tensor<64x16xf32>
  return %flip : tensor<64x16xf32>
}
