// RUN: bishengir-opt %s -hfusion-auto-vectorize-v2="emit-transform-sequence=true tree-reduce=true" -hfusion-auto-vectorize-interpreter | FileCheck %s
// RUN: bishengir-opt %s -hfusion-auto-vectorize-v2="tree-reduce=true" -outline-vector-function -hfusion-auto-vectorize-verifier | FileCheck %s --check-prefix=OUTLINE
// RUN: bishengir-opt %s -hfusion-auto-vectorize-v2="emit-transform-sequence=true tree-reduce=true" | FileCheck %s --check-prefix=TRANSFORM

// The in-place short column must be promoted at plan time as well. The late
// function-level single-iteration removal must not see a column loop after the
// tree has emitted its masks; the unit batch loop stays as the outline host.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_unit_short_inplace_producer
// TRANSFORM: %[[RA:[^ ]+]] = transform.structured.match attributes {"[[RA_TAG:hfusion-auto-vectorize-target-[0-9]+]]"}
// TRANSFORM: %{{[^,]+}}, %[[RA_LOOPS:[^:]+]]:2 = transform.structured.tile_using_for %[[RA]] tile_sizes [1, 0, 64]
// TRANSFORM: transform.loop.promote_if_one_iteration %[[RA_LOOPS]]#1
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} {in_place = true}
// TRANSFORM: annotate %[[RA_LOOPS]]#0 "outlined-loop-target-{{[0-9]+}}"
// CHECK-LABEL: func.func @ra_unit_short_inplace_producer(
// CHECK: vector.transfer_write {{.*}} vector<64xf32>, tensor<1x24x6xf32>
// CHECK: vector.transfer_write {{.*}} vector<64xf32>, tensor<1x6xf32>
// OUTLINE-LABEL: func.func @ra_unit_short_inplace_producer_outlined_vf_
// OUTLINE: %[[RA_MASK:[^ ]+]] = vector.constant_mask [6] : vector<64xi1>
// OUTLINE: vector.mask %[[RA_MASK]] { vector.transfer_read {{.*}} tensor<1x24x6xf32>, vector<64xf32>
// OUTLINE: vector.mask %[[RA_MASK]] { vector.transfer_write {{.*}} vector<64xf32>, tensor<1x6xf32>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @ra_unit_short_inplace_producer(%ra_init: tensor<1x6xf32>,
      %ar_input: tensor<4x128x64xf32>, %ar_init: tensor<4x128xf32>,
      %bias: tensor<4x128xf32>) -> (tensor<1x6xf32>, tensor<4x128xf32>)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>} {
    %buf = memref.alloc() : memref<1x24x6xf32>
    %ra_input = bufferization.to_tensor %buf restrict writable : memref<1x24x6xf32>
    %ra = linalg.reduce ins(%ra_input : tensor<1x24x6xf32>)
        outs(%ra_init : tensor<1x6xf32>) dimensions = [1]
      (%in: f32, %acc: f32) {
        %sum = arith.addf %in, %acc : f32
        linalg.yield %sum : f32
      }
    %empty = tensor.empty() : tensor<4x128xf32>
    %ar = linalg.reduce ins(%ar_input : tensor<4x128x64xf32>)
        outs(%ar_init : tensor<4x128xf32>) dimensions = [2]
      (%in: f32, %acc: f32) {
        %sum = arith.addf %in, %acc : f32
        linalg.yield %sum : f32
      }
    %add = linalg.add ins(%ar, %bias : tensor<4x128xf32>, tensor<4x128xf32>)
        outs(%empty : tensor<4x128xf32>) -> tensor<4x128xf32>
    return %ra, %add : tensor<1x6xf32>, tensor<4x128xf32>
  }
}
