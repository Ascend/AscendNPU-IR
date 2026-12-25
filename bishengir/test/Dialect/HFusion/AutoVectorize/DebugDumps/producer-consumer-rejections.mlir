// REQUIRES: asserts
// RUN: bishengir-opt %s -split-input-file -mlir-disable-threading \
// RUN:   -hfusion-auto-vectorize-v2="emit-transform-sequence=true" \
// RUN:   -debug-only=av2-fusion-debug -o /dev/null 2>&1 | FileCheck %s --strict-whitespace

// CHECK-LABEL: {{^}}AV2 plan for @dps_init (attempt 1, MCF=on)
// CHECK:       {{^}}    Search for an eligible consumer group:
// CHECK-NEXT:  {{^}}      Group=[#2] rejected. Reason: Producer result used as a destination operand
func.func @dps_init(%arg0: tensor<64xf32>) -> tensor<64xf32>
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = tensor.empty() : tensor<64xf32>
  %cst = arith.constant 0.0 : f32
  %1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
  %2 = linalg.elemwise_unary {fun = #linalg.unary_fn<log>}
      ins(%arg0 : tensor<64xf32>) outs(%1 : tensor<64xf32>)
      -> tensor<64xf32>
  return %2 : tensor<64xf32>
}

// -----

// The consumer also captures its input in a nested tensor.extract.
// CHECK-LABEL: {{^}}AV2 plan for @nested_producer_use (attempt 1, MCF=on)
// CHECK:       {{^}}    Search for an eligible consumer group:
// CHECK-NEXT:  {{^}}      Group=[#2] rejected. Reason: Producer result used by a nested operation
func.func @nested_producer_use(%arg0: tensor<64xf32>) -> tensor<64xf32>
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = tensor.empty() : tensor<64xf32>
  %1 = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]
    } ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>) {
  ^bb0(%in: f32, %out: f32):
    %3 = arith.mulf %in, %in : f32
    linalg.yield %3 : f32
  } -> tensor<64xf32>
  %2 = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]
    } ins(%1 : tensor<64xf32>) outs(%0 : tensor<64xf32>) {
  ^bb0(%in: f32, %out: f32):
    %3 = linalg.index 0 : index
    %extracted = tensor.extract %1[%3] : tensor<64xf32>
    %4 = arith.addf %in, %extracted : f32
    linalg.yield %4 : f32
  } -> tensor<64xf32>
  return %2 : tensor<64xf32>
}

// -----

// CHECK-LABEL: {{^}}AV2 plan for @tile_local_domain (attempt 1, MCF=on)
// CHECK:       {{^}}    Search for an eligible consumer group:
// CHECK-NEXT:  {{^}}      Group=[#2] rejected. Reason: Incomplete reduction domain
func.func @tile_local_domain(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> tensor<2xf32>
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = tensor.empty() : tensor<2x2x128xf32>
  %broadcasted = linalg.broadcast ins(%arg0 : tensor<2xf32>) outs(%0 : tensor<2x2x128xf32>) dimensions = [1, 2]
  %1 = linalg.generic {
      indexing_maps = [affine_map<(d0,d1,d2)->(d0,d1,d2)>, affine_map<(d0,d1,d2)->(d0)>],
      iterator_types = ["parallel", "reduction", "reduction"]
    } ins(%broadcasted : tensor<2x2x128xf32>) outs(%arg1 : tensor<2xf32>) {
  ^bb0(%in: f32, %out: f32):
    %2 = arith.mulf %in, %in : f32
    %3 = arith.addf %2, %out : f32
    linalg.yield %3 : f32
  } -> tensor<2xf32>
  return %1 : tensor<2xf32>
}

// -----

// CHECK-LABEL: {{^}}AV2 plan for @transpose_consumer (attempt 1, MCF=on)
// CHECK:       {{^}}  Try to fuse Op=#2 as a sibling
// CHECK:       {{^}}    Search for an eligible group:
// CHECK:       {{^}}      No eligible group found
// CHECK:       {{^}}    Planned: create a new group for Op=#2
// CHECK:       {{^}}  Try to fuse Op=#1 as a producer through consumer Op=#2
// CHECK:       {{^}}    Search for an eligible consumer group:
// CHECK-NEXT:  {{^}}      Group=[#2] is eligible
// CHECK-NEXT:  {{^}}    Selected Group=[#2]
// CHECK:       {{^}}    Validate the selected group:
// CHECK:       {{^}}      Group=[#2] rejected. Reason: Consumer Op=#2 is a non-VSSTB transpose
// CHECK:       {{^}}    No producer fusion target
// CHECK:       {{^}}    Fallback to sibling fusion for Op=#1
// CHECK:       {{^}}      Search for an eligible group:
// CHECK:       {{^}}        Group=[#2] rejected. Reason: Data dependency between the candidate and Op=#2
// CHECK:       {{^}}        No eligible group found
// CHECK:       {{^}}      Planned: create a new group for Op=#1
// CHECK:       {{^}}Final plan{{$}}
// CHECK:       {{^}}  Group=[#1] Loop=outlined-loop-target-2
// CHECK:       {{^}}    Op=#1 Role=leaf Shape=[4,4] TileSize=[1,64]
// CHECK:       {{^}}  Group=[#2] Loop=outlined-loop-target-1
// CHECK:       {{^}}    Op=#2 Role=leaf Shape=[4,4] TileSize=[1,64]

module {
  func.func @transpose_consumer(%arg0: tensor<4x4xf32>) -> tensor<4x4xf32>
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %0 = tensor.empty() : tensor<4x4xf32>
    %1 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
        ins(%arg0 : tensor<4x4xf32>) outs(%0 : tensor<4x4xf32>)
        -> tensor<4x4xf32>
    %transposed = linalg.transpose ins(%1 : tensor<4x4xf32>) outs(%0 : tensor<4x4xf32>) permutation = [1, 0]
    return %transposed : tensor<4x4xf32>
  }
}

// -----

// Check the shared group exactly once even though both leaves use Op=#1.
// CHECK-LABEL: {{^}}AV2 plan for @inconsistent_consumer_maps (attempt 1, MCF=on)
// CHECK:       {{^}}    Search for an eligible consumer group:
// CHECK-NEXT:  {{^}}      Group=[#2,#3] is eligible
// CHECK-NEXT:  {{^}}    Selected Group=[#2,#3]
// CHECK-NEXT:  {{^}}    Validate the selected group:
// CHECK-NEXT:  {{^}}      Group=[#2,#3] rejected. Reason: Consumer Op=#2 uses a different indexing map
#identity = affine_map<(d0, d1) -> (d0, d1)>
#transpose = affine_map<(d0, d1) -> (d1, d0)>
func.func @inconsistent_consumer_maps(%arg0: tensor<4x4xf32>)
    -> (tensor<4x4xf32>, tensor<4x4xf32>)
    attributes {hacc.entry,
                hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = tensor.empty() : tensor<4x4xf32>
  %1 = linalg.generic {
      indexing_maps = [#identity, #identity],
      iterator_types = ["parallel", "parallel"]
    } ins(%arg0 : tensor<4x4xf32>) outs(%0 : tensor<4x4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %4 = arith.mulf %in, %in : f32
    linalg.yield %4 : f32
  } -> tensor<4x4xf32>
  %2 = linalg.generic {
      indexing_maps = [#identity, #identity],
      iterator_types = ["parallel", "parallel"]
    } ins(%1 : tensor<4x4xf32>) outs(%0 : tensor<4x4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %4 = arith.addf %in, %in : f32
    linalg.yield %4 : f32
  } -> tensor<4x4xf32>
  %3 = linalg.generic {
      indexing_maps = [#transpose, #identity],
      iterator_types = ["parallel", "parallel"]
    } ins(%1 : tensor<4x4xf32>) outs(%0 : tensor<4x4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %4 = arith.negf %in : f32
    linalg.yield %4 : f32
  } -> tensor<4x4xf32>
  return %2, %3 : tensor<4x4xf32>, tensor<4x4xf32>
}

// -----

// CHECK-LABEL: {{^}}AV2 plan for @non_last_axis_broadcast (attempt 1, MCF=on)
// CHECK:       {{^}}    Validate the selected group:
// CHECK-NEXT:  {{^}}      Group=[#2] rejected. Reason: Consumer Op=#2 uses an unsupported broadcast of the reduction result
func.func @non_last_axis_broadcast(%arg0: tensor<4x4xf32>, %arg1: tensor<4xf32>) -> tensor<4x4xf32>
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = tensor.empty() : tensor<4x4xf32>
  %1 = linalg.generic {
      indexing_maps = [affine_map<(d0,d1)->(d0,d1)>, affine_map<(d0,d1)->(d0)>],
      iterator_types = ["parallel", "reduction"]
    } ins(%arg0 : tensor<4x4xf32>) outs(%arg1 : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %2 = arith.addf %in, %out : f32
    linalg.yield %2 : f32
  } -> tensor<4xf32>
  %broadcasted = linalg.broadcast ins(%1 : tensor<4xf32>) outs(%0 : tensor<4x4xf32>) dimensions = [0]
  return %broadcasted : tensor<4x4xf32>
}
