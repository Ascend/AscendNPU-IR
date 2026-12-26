// REQUIRES: asserts
// RUN: bishengir-opt %s -split-input-file -mlir-disable-threading -hfusion-auto-vectorize-v2 \
// RUN:   -debug-only=av2-fusion-debug \
// RUN:   -o /dev/null 2>&1 | FileCheck %s --strict-whitespace \
// RUN:   --implicit-check-not="AutoVectorizeV2 failed" --implicit-check-not="(attempt 2"

// CHECK:       {{^}}Labeled IR:
// CHECK:       {{^}}func.func @cloned_pending_user
// CHECK:       {{^}}  %[[A:[0-9]+]] = linalg.elemwise_unary {{.*}}"hfusion-auto-vectorize-target-1"} ins(%arg0
// CHECK-NEXT:  {{^}}  %[[B:[0-9]+]] = linalg.elemwise_unary {{.*}}"hfusion-auto-vectorize-target-2"} ins(%[[A]]
// CHECK-NEXT:  {{^}}  %[[C:[0-9]+]] = linalg.elemwise_unary {{.*}}"hfusion-auto-vectorize-target-3"} ins(%[[A]]
// CHECK-NEXT:  {{^}}  %[[D:[0-9]+]] = linalg.elemwise_unary {{.*}}"hfusion-auto-vectorize-target-4"} ins(%[[B]]
// CHECK-NEXT:  {{^}}  return %[[C]], %[[D]]
// CHECK-LABEL: {{^}}AV2 plan for @pending_user (attempt 1, MCF=on)
// CHECK:       {{^}}  Try to fuse Op=#3 as a sibling
// CHECK:       {{^}}    Search for an eligible group:
// CHECK:       {{^}}      No eligible group found
// CHECK:       {{^}}    Planned: create a new group for Op=#3
// CHECK:       {{^}}  Try to fuse Op=#4 as a sibling
// CHECK:       {{^}}    Search for an eligible group:
// CHECK:       {{^}}      Group=[#3] accepted
// CHECK:       {{^}}    Planned: add Op=#4 to Group=[#3] as a leaf
// CHECK:       {{^}}  Try to fuse Op=#1 as a producer through consumer Op=#3
// CHECK:       {{^}}    Deferred: user Op=#2 has not been processed yet
// CHECK:       {{^}}  Try to fuse Op=#2 as a producer through consumer Op=#4
// CHECK:       {{^}}    Search for an eligible consumer group:
// CHECK-NEXT:  {{^}}      Group=[#3,#4] is eligible
// CHECK-NEXT:  {{^}}    Selected Group=[#3,#4]
// CHECK:       {{^}}    Validate the selected group:
// CHECK:       {{^}}    Planned: add Op=#2 to Group=[#3,#4] as a producer
// CHECK:       {{^}}  Try to fuse Op=#1 as a producer through consumer Op=#2
// CHECK:       {{^}}    Search for an eligible consumer group:
// CHECK-NEXT:  {{^}}      Group=[#2,#3,#4] is eligible
// CHECK-NEXT:  {{^}}    Selected Group=[#2,#3,#4]
// CHECK:       {{^}}    Validate the selected group:
// CHECK:       {{^}}    Planned: add Op=#1 to Group=[#2,#3,#4] as a producer
// CHECK:       {{^}}Final plan{{$}}
// CHECK:       {{^}}  Group=[#1,#2,#3,#4] Loop=outlined-loop-target-1
// CHECK:       {{^}}    Op=#1 Role=producer Shape=[64] TileSize=[64]{{$}}
// CHECK:       {{^}}    Op=#2 Role=producer Shape=[64] TileSize=[64]{{$}}
// CHECK:       {{^}}    Op=#3 Role=leaf Shape=[64] TileSize=[64]{{$}}
// CHECK:       {{^}}    Op=#4 Role=leaf Shape=[64] TileSize=[64]{{$}}

module {
  func.func @pending_user(%arg0: tensor<64xf32>)
      -> (tensor<64xf32>, tensor<64xf32>)
      attributes {hacc.entry,
                  hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %0 = tensor.empty() : tensor<64xf32>
    %1 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
        ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>)
        -> tensor<64xf32>
    %2 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
        ins(%1 : tensor<64xf32>) outs(%0 : tensor<64xf32>)
        -> tensor<64xf32>
    %3 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
        ins(%1 : tensor<64xf32>) outs(%0 : tensor<64xf32>)
        -> tensor<64xf32>
    %4 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
        ins(%2 : tensor<64xf32>) outs(%0 : tensor<64xf32>)
        -> tensor<64xf32>
    return %3, %4 : tensor<64xf32>, tensor<64xf32>
  }
}

// -----

// Consolidating Op=#2 with Op=#4 moves their group past Op=#3.
// CHECK-LABEL: {{^}}AV2 plan for @skip_later_group (attempt 1, MCF=on)
// CHECK:       {{^}}    Planned: add Op=#4 to Group=[#2] as a leaf
// CHECK:       {{^}}    Search for an eligible consumer group:
// CHECK-NEXT:  {{^}}      Group=[#3] is eligible
// CHECK-NEXT:  {{^}}      Skipped Group=[#2,#4]: an eligible group occurs earlier in the block
// CHECK-NEXT:  {{^}}    Selected Group=[#3]
// CHECK:       {{^}}    Planned: add Op=#1 to Group=[#3] as a producer
#id = affine_map<(d0) -> (d0)>
func.func @skip_later_group(%arg: tensor<64xf32>) -> (tensor<2x64xf32>, tensor<64xf32>, tensor<2x64xf32>)
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %empty = tensor.empty() : tensor<64xf32>
  %wide = tensor.empty() : tensor<2x64xf32>
  %p = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]}
      ins(%arg : tensor<64xf32>) outs(%empty : tensor<64xf32>) {
  ^bb0(%in: f32, %out: f32):
    %v = math.exp %in : f32
    linalg.yield %v : f32
  } -> tensor<64xf32>
  %a = linalg.broadcast ins(%p : tensor<64xf32>) outs(%wide : tensor<2x64xf32>) dimensions = [0]
  %b = linalg.elemwise_unary {fun = #linalg.unary_fn<log>}
      ins(%p : tensor<64xf32>) outs(%empty : tensor<64xf32>) -> tensor<64xf32>
  %c = linalg.broadcast ins(%arg : tensor<64xf32>) outs(%wide : tensor<2x64xf32>) dimensions = [0]
  return %a, %b, %c : tensor<2x64xf32>, tensor<64xf32>, tensor<2x64xf32>
}
