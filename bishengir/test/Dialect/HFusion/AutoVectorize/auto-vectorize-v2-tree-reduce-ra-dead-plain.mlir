// RUN: bishengir-opt %s -split-input-file -canonicalize -hfusion-auto-vectorize-v2="tree-reduce=true emit-transform-sequence=true" | FileCheck %s --check-prefix=PLAN
// RUN: bishengir-opt %s -split-input-file -canonicalize -hfusion-auto-vectorize-v2="tree-reduce=true" -outline-vector-function -hfusion-auto-vectorize-verifier | FileCheck %s --check-prefix=OUTLINE

// As in the compiler pipeline, canonicalize removes the dead sibling before
// AV2 plans loop fusion.
// PLAN-LABEL: func.func @ra_dead_plain(
// PLAN: linalg.reduce
// PLAN-NOT: linalg.elemwise_binary
// PLAN: return
// PLAN-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_dead_plain
// PLAN: transform.structured.tree_reduce_ra
// PLAN-NOT: transform.loop.fuse_sibling
// PLAN: transform.structured.vectorize
// OUTLINE-LABEL: func.func @ra_dead_plain_outlined_vf_0
// OUTLINE: arith.addf {{.*}} : vector<64xf32>
module attributes {hfusion.regular_tree_reduction_scope} {
  func.func @ra_dead_plain(%data: tensor<7x8x128xf32>,
                           %other: tensor<7x128xf32>,
                           %sum_init: tensor<7x128xf32>,
                           %mul_init: tensor<7x128xf32>) -> tensor<7x128xf32>
      attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %sum = linalg.reduce ins(%data : tensor<7x8x128xf32>)
        outs(%sum_init : tensor<7x128xf32>) dimensions = [1]
      (%value: f32, %acc: f32) {
        %next = arith.addf %value, %acc : f32
        linalg.yield %next : f32
      }
    %unused = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
        ins(%other, %other : tensor<7x128xf32>, tensor<7x128xf32>)
        outs(%mul_init : tensor<7x128xf32>) -> tensor<7x128xf32>
    return %sum : tensor<7x128xf32>
  }
}

// -----

// Canonicalize folds the identity consumer and drops the unused RA producer
// before AV2 schedules fusion and tiling.
// PLAN-LABEL: func.func @ra_short_erased_producer(
// PLAN-SAME: %{{[^:]+}}: tensor<8x3x6xf32>, %{{[^:]+}}: tensor<8x6xf32>, %[[OTHER:[^:]+]]: tensor<8x6xf32>
// PLAN-NEXT: return %[[OTHER]] : tensor<8x6xf32>
// PLAN-NOT: transform.structured.tree_reduce_ra
// OUTLINE-LABEL: func.func @ra_short_erased_producer(
// OUTLINE-NEXT: return
#id = affine_map<(b, c) -> (b, c)>
module attributes {hfusion.regular_tree_reduction_scope} {
  func.func @ra_short_erased_producer(%input: tensor<8x3x6xf32>,
                                      %seed: tensor<8x6xf32>,
                                      %other: tensor<8x6xf32>,
                                      %dst: tensor<8x6xf32>) -> tensor<8x6xf32>
      attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %sum = linalg.reduce ins(%input : tensor<8x3x6xf32>)
        outs(%seed : tensor<8x6xf32>) dimensions = [1]
      (%v: f32, %a: f32) {
        %next = arith.addf %a, %v : f32
        linalg.yield %next : f32
      }
    %result = linalg.generic {indexing_maps = [#id, #id, #id],
        iterator_types = ["parallel", "parallel"]}
        ins(%sum, %other : tensor<8x6xf32>, tensor<8x6xf32>)
        outs(%dst : tensor<8x6xf32>) {
    ^bb0(%unused: f32, %v: f32, %a: f32):
      linalg.yield %v : f32
    } -> tensor<8x6xf32>
    return %result : tensor<8x6xf32>
  }
}
