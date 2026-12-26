// REQUIRES: asserts
// RUN: bishengir-opt %s -split-input-file -mlir-disable-threading \
// RUN:   -hfusion-auto-vectorize-v2="emit-transform-sequence=true tree-reduce=true" \
// RUN:   -debug-only=av2-fusion-debug -o /dev/null 2>&1 | FileCheck %s --strict-whitespace

// CHECK-LABEL: {{^}}AV2 plan for @memref_target (attempt 1, MCF=on)
// CHECK:       {{^}}  Skip sibling search for Op=#1: memref output
// CHECK:       {{^}}  Try to fuse Op=#2 as a sibling
// CHECK:       {{^}}      Group=[#1] rejected. Reason: Memref operations need separate sibling groups
func.func @memref_target(%arg0: memref<64xf32>, %arg1: tensor<64xf32>)
    -> tensor<64xf32>
    attributes {hacc.entry,
                hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %cst = arith.constant 0.0 : f32
  linalg.fill ins(%cst : f32) outs(%arg0 : memref<64xf32>)
  %0 = tensor.empty() : tensor<64xf32>
  %1 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
      ins(%arg1 : tensor<64xf32>) outs(%0 : tensor<64xf32>)
      -> tensor<64xf32>
  return %1 : tensor<64xf32>
}

// -----

// CHECK-LABEL: {{^}}AV2 plan for @rank_reducing_with_vsstb (attempt 1, MCF=on)
// CHECK:       {{^}}  Try to fuse Op=#2 as a sibling
// CHECK:       {{^}}      Group=[#1] rejected. Reason: Candidate uses VSSTB and group contains a rank-reducing operation
func.func @rank_reducing_with_vsstb(%arg0: tensor<2x2x16xf16>, %arg1: tensor<2xf16>) -> (tensor<2x2x16xf16>, tensor<2x2x16xf16>)
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = tensor.empty() : tensor<2x2x16xf16>
  %1 = linalg.generic {
      indexing_maps = [affine_map<(d0,d1,d2)->(d0)>, affine_map<(d0,d1,d2)->(d0,d1,d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%arg1 : tensor<2xf16>) outs(%0 : tensor<2x2x16xf16>) {
  ^bb0(%in: f16, %out: f16):
    linalg.yield %in : f16
  } -> tensor<2x2x16xf16>
  %transposed = linalg.transpose ins(%arg0 : tensor<2x2x16xf16>) outs(%0 : tensor<2x2x16xf16>) permutation = [1, 0, 2]
  return %transposed, %1 : tensor<2x2x16xf16>, tensor<2x2x16xf16>
}

// -----

// CHECK-LABEL: {{^}}AV2 plan for @vsstb_with_rank_reducing (attempt 1, MCF=on)
// CHECK:       {{^}}  Try to fuse Op=#2 as a sibling
// CHECK:       {{^}}      Group=[#1] rejected. Reason: Group uses VSSTB and candidate reduces rank
func.func @vsstb_with_rank_reducing(%arg0: tensor<2x2x16xf16>, %arg1: tensor<2xf16>) -> (tensor<2x2x16xf16>, tensor<2x2x16xf16>)
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = tensor.empty() : tensor<2x2x16xf16>
  %transposed = linalg.transpose ins(%arg0 : tensor<2x2x16xf16>) outs(%0 : tensor<2x2x16xf16>) permutation = [1, 0, 2]
  %1 = linalg.generic {
      indexing_maps = [affine_map<(d0,d1,d2)->(d0)>, affine_map<(d0,d1,d2)->(d0,d1,d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%arg1 : tensor<2xf16>) outs(%0 : tensor<2x2x16xf16>) {
  ^bb0(%in: f16, %out: f16):
    linalg.yield %in : f16
  } -> tensor<2x2x16xf16>
  return %transposed, %1 : tensor<2x2x16xf16>, tensor<2x2x16xf16>
}

// -----

// CHECK-LABEL: {{^}}AV2 plan for @different_leading_extents (attempt 1, MCF=on)
// CHECK:       {{^}}  Try to fuse Op=#1 as a sibling
// CHECK:       {{^}}    Search for an eligible group:
// CHECK:       {{^}}      No eligible group found
// CHECK:       {{^}}    Planned: create a new group for Op=#1
// CHECK:       {{^}}  Try to fuse Op=#2 as a sibling
// CHECK:       {{^}}    Search for an eligible group:
// CHECK:       {{^}}      Group=[#1] rejected. Reason: Incompatible shapes
// CHECK:       {{^}}        Candidate shape: [5,8], group leaf shape: [4,8]
// CHECK:       {{^}}      No eligible group found
// CHECK:       {{^}}    Planned: create a new group for Op=#2
// CHECK:       {{^}}Final plan{{$}}
// CHECK:       {{^}}  Group=[#1] Loop=outlined-loop-target-1
// CHECK:       {{^}}    Op=#1 Role=leaf Shape=[4,8] TileSize=[1,64]
// CHECK:       {{^}}  Group=[#2] Loop=outlined-loop-target-2
// CHECK:       {{^}}    Op=#2 Role=leaf Shape=[5,8] TileSize=[1,64]

func.func @different_leading_extents(%arg0: tensor<4x8xf32>, %arg1: tensor<5x8xf32>) -> (tensor<4x8xf32>, tensor<5x8xf32>)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %0 = tensor.empty() : tensor<4x8xf32>
    %1 = tensor.empty() : tensor<5x8xf32>
    %2 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
        ins(%arg0 : tensor<4x8xf32>) outs(%0 : tensor<4x8xf32>)
        -> tensor<4x8xf32>
    %3 = linalg.elemwise_unary {fun = #linalg.unary_fn<log>}
        ins(%arg1 : tensor<5x8xf32>) outs(%1 : tensor<5x8xf32>)
        -> tensor<5x8xf32>
    return %2, %3 : tensor<4x8xf32>, tensor<5x8xf32>
}

// CHECK-LABEL: {{^}}AV2 plan for @dynamic_extent (attempt 1, MCF=on)
// CHECK:       {{^}}      Group=[#1] rejected. Reason: Incompatible shapes
// CHECK-NEXT:  {{^}}        Candidate shape: [?,8], group leaf shape: [4,8]
// CHECK:       {{^}}Final plan{{$}}
// CHECK:       {{^}}    Op=#2 Role=leaf Shape=[?,8] TileSize=[1,64]
func.func @dynamic_extent(%arg0: tensor<4x8xf32>, %arg1: tensor<?x8xf32>)
    -> (tensor<4x8xf32>, tensor<?x8xf32>)
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %a = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
      ins(%arg0 : tensor<4x8xf32>) outs(%arg0 : tensor<4x8xf32>) -> tensor<4x8xf32>
  %b = linalg.elemwise_unary {fun = #linalg.unary_fn<log>}
      ins(%arg1 : tensor<?x8xf32>) outs(%arg1 : tensor<?x8xf32>) -> tensor<?x8xf32>
  return %a, %b : tensor<4x8xf32>, tensor<?x8xf32>
}

// -----

// Plan the inner block first. The if separates the two outer leaves.
// CHECK-LABEL: {{^}}AV2 plan for @region_barrier (attempt 1, MCF=on)
// CHECK:       {{^}}    Planned: create a new group for Op=#2
// CHECK:       {{^}}  Try to fuse Op=#3 as a sibling
// CHECK:       {{^}}      Group=[#1] rejected. Reason: Ordering conflict with Op=#1
// CHECK:       {{^}}Final plan
// CHECK:       {{^}}  Group=[#1] Loop=outlined-loop-target-2
// CHECK:       {{^}}  Group=[#2] Loop=outlined-loop-target-1
// CHECK:       {{^}}  Group=[#3] Loop=outlined-loop-target-3
func.func @region_barrier(%arg: tensor<64xf32>, %cond: i1)
    -> (tensor<64xf32>, tensor<64xf32>, tensor<64xf32>)
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %empty = tensor.empty() : tensor<64xf32>
  %before = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
      ins(%arg : tensor<64xf32>) outs(%empty : tensor<64xf32>) -> tensor<64xf32>
  %branch = scf.if %cond -> tensor<64xf32> {
    %inner = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>}
        ins(%arg : tensor<64xf32>) outs(%empty : tensor<64xf32>) -> tensor<64xf32>
    scf.yield %inner : tensor<64xf32>
  } else {
    scf.yield %arg : tensor<64xf32>
  }
  %after = linalg.elemwise_unary {fun = #linalg.unary_fn<log>}
      ins(%arg : tensor<64xf32>) outs(%empty : tensor<64xf32>) -> tensor<64xf32>
  return %before, %branch, %after : tensor<64xf32>, tensor<64xf32>, tensor<64xf32>
}

// -----

// Merging the leaves would create a cycle through tensor.extract.
// CHECK-LABEL: {{^}}AV2 plan for @ordering_conflict (attempt 1, MCF=on)
// CHECK:       {{^}}  Try to fuse Op=#2 as a sibling
// CHECK:       {{^}}      Group=[#1] rejected. Reason: Fusion would create an ordering cycle
func.func @ordering_conflict(%arg0: tensor<128xf32>) -> tensor<128xf32>
    attributes {hacc.entry,
                hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = tensor.empty() : tensor<128xf32>
  %1 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
      ins(%arg0 : tensor<128xf32>) outs(%0 : tensor<128xf32>)
      -> tensor<128xf32>
  %c0 = arith.constant 0 : index
  %extracted = tensor.extract %1[%c0] : tensor<128xf32>
  %2 = linalg.generic {
      indexing_maps = [affine_map<(d0) -> ()>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]
    } ins(%extracted : f32) outs(%0 : tensor<128xf32>) {
  ^bb0(%in: f32, %out: f32):
    %3 = math.log %in : f32
    linalg.yield %3 : f32
  } -> tensor<128xf32>
  return %2 : tensor<128xf32>
}

// -----

// CHECK-LABEL: {{^}}AV2 plan for @register_tree_producer (attempt 1, MCF=on)
// CHECK:       {{^}}    Validate the selected group:
// CHECK-NEXT:  {{^}}      Group=[#2] rejected. Reason: Cannot share a tree reduction loop
// CHECK:       {{^}}    Fallback to sibling fusion for Op=#1
// CHECK:       {{^}}        Group=[#2] rejected. Reason: Cannot share a tree reduction loop
func.func @register_tree_producer(%arg0: tensor<1x64xf32>, %arg1: tensor<64xf32>) -> tensor<64xf32>
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = tensor.empty() : tensor<1x64xf32>
  %1 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
      ins(%arg0 : tensor<1x64xf32>) outs(%0 : tensor<1x64xf32>)
      -> tensor<1x64xf32>
  %2 = linalg.generic {
      indexing_maps = [affine_map<(d0,d1)->(d0,d1)>, affine_map<(d0,d1)->(d1)>],
      iterator_types = ["reduction", "parallel"]
    } ins(%1 : tensor<1x64xf32>) outs(%arg1 : tensor<64xf32>) {
  ^bb0(%in: f32, %out: f32):
    %3 = arith.addf %in, %out : f32
    linalg.yield %3 : f32
  } -> tensor<64xf32>
  return %2 : tensor<64xf32>
}

// -----

// The nested extract keeps the producer in the sibling search.
// CHECK-LABEL: {{^}}AV2 plan for @sibling_dependent_siblings (attempt 1, MCF=on)
// CHECK:       {{^}}  Try to fuse Op=#2 as a sibling
// CHECK:       {{^}}      Group=[#1] rejected. Reason: Data dependency between the candidate and Op=#1
func.func @sibling_dependent_siblings(%arg0: tensor<64xf32>)
    -> tensor<64xf32>
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = tensor.empty() : tensor<64xf32>
  %1 = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
      ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>)
      -> tensor<64xf32>
  %2 = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]
    } outs(%0 : tensor<64xf32>) {
  ^bb0(%out: f32):
    %3 = linalg.index 0 : index
    %extracted = tensor.extract %1[%3] : tensor<64xf32>
    %4 = math.log %extracted : f32
    linalg.yield %4 : f32
  } -> tensor<64xf32>
  return %2 : tensor<64xf32>
}
