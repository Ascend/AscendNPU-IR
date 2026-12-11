// RUN: bishengir-opt %s -hfusion-auto-vectorize-v2="emit-transform-sequence=true tree-reduce=false" | FileCheck %s --implicit-check-not=transform.structured.tree_reduce_ra
// RUN: bishengir-opt %s -hfusion-auto-vectorize-v2="tree-reduce=false" -outline-vector-function -hfusion-auto-vectorize-verifier

// A reduction candidate and a plain sibling share a batch loop when both
// use ordinary tiling.
// CHECK-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_sibling_tree_disabled
// CHECK: transform.loop.fuse_sibling
module attributes {hfusion.regular_tree_reduction_scope} {
  func.func @ra_sibling_tree_disabled(%data: tensor<7x8x128xf32>,
                                      %other: tensor<7x128xf32>,
                                      %sum_init: tensor<7x128xf32>,
                                      %mul_init: tensor<7x128xf32>)
      -> (tensor<7x128xf32>, tensor<7x128xf32>) attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %sum = linalg.reduce ins(%data : tensor<7x8x128xf32>)
        outs(%sum_init : tensor<7x128xf32>) dimensions = [1]
      (%in: f32, %acc: f32) {
        %next = arith.addf %in, %acc : f32
        linalg.yield %next : f32
      }
    %mul = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
        ins(%other, %other : tensor<7x128xf32>, tensor<7x128xf32>)
        outs(%mul_init : tensor<7x128xf32>) -> tensor<7x128xf32>
    return %sum, %mul : tensor<7x128xf32>, tensor<7x128xf32>
  }
}
