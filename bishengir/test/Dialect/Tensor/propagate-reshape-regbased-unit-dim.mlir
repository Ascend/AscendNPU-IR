// RUN: bishengir-opt %s -propagate-reshape="for-regbased=false" -split-input-file | FileCheck %s --check-prefix=DEFAULT
// RUN: bishengir-opt %s -propagate-reshape="for-regbased=true" -split-input-file | FileCheck %s --check-prefix=REGBASE

// Lifting the result expand leaves a reshape barrier at the producer when
// propagation reaches the entry-rank limit. Keep the full reduction scalar.
// DEFAULT-LABEL: func.func @scalar_reduce_unit_expand(
// DEFAULT: linalg.reduce {{.*}} dimensions = [1, 2, 3]
// REGBASE-LABEL: func.func @scalar_reduce_unit_expand(
// REGBASE: %[[PRODUCER:.*]] = linalg.elemwise_unary {{.*}} -> tensor<2x3x4xi32>
// REGBASE: %[[SUM:.*]] = linalg.reduce ins(%[[PRODUCER]] : tensor<2x3x4xi32>) outs(%arg1 : tensor<i32>) dimensions = [0, 1, 2]
// REGBASE: %[[EXPANDED:.*]] = tensor.expand_shape %[[SUM]] [] output_shape [1]
// REGBASE: linalg.copy ins(%[[EXPANDED]] : tensor<1xi32>)
func.func @scalar_reduce_unit_expand(
    %src: tensor<2x3x4xi32>, %init: tensor<i32>) -> tensor<1xi32> {
  %empty = tensor.empty() : tensor<2x3x4xi32>
  %producer = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>}
      ins(%src : tensor<2x3x4xi32>) outs(%empty : tensor<2x3x4xi32>)
      -> tensor<2x3x4xi32>
  %flat = tensor.collapse_shape %producer [[0, 1, 2]] :
      tensor<2x3x4xi32> into tensor<24xi32>
  %reduced = linalg.reduce ins(%flat : tensor<24xi32>)
      outs(%init : tensor<i32>) dimensions = [0]
      (%in: i32, %acc: i32) {
        %sum = arith.addi %in, %acc : i32
        linalg.yield %sum : i32
      }
  %expanded = tensor.expand_shape %reduced [] output_shape [1] :
      tensor<i32> into tensor<1xi32>
  %out = tensor.empty() : tensor<1xi32>
  %copied = linalg.copy ins(%expanded : tensor<1xi32>)
      outs(%out : tensor<1xi32>) -> tensor<1xi32>
  return %copied : tensor<1xi32>
}

// -----

// DEFAULT-LABEL: func.func @extract_slice_unit_expand(
// DEFAULT: %[[EXPANDED_SRC:.*]] = tensor.expand_shape %arg0 {{\[\[}}0], [1, 2]] output_shape [2, 1, 4]
// DEFAULT: tensor.extract_slice %[[EXPANDED_SRC]][0, 0, 0] [1, 1, 4] [1, 1, 1]
// REGBASE-LABEL: func.func @extract_slice_unit_expand(
// Rank 3 is already present at entry, so lifting this unit expand is allowed.
// REGBASE: %[[EXPANDED_SRC:.*]] = tensor.expand_shape %arg0 {{\[\[}}0], [1, 2]] output_shape [2, 1, 4]
// REGBASE: %[[SLICE:.*]] = tensor.extract_slice %[[EXPANDED_SRC]][0, 0, 0] [1, 1, 4] [1, 1, 1]
// REGBASE: linalg.copy ins(%[[SLICE]] : tensor<1x1x4xi32>)
func.func @extract_slice_unit_expand(
    %src: tensor<2x4xi32>) -> tensor<1x1x4xi32> {
  %slice = tensor.extract_slice %src[0, 0] [1, 4] [1, 1] :
      tensor<2x4xi32> to tensor<1x4xi32>
  %expanded = tensor.expand_shape %slice [[0], [1, 2]]
      output_shape [1, 1, 4] :
      tensor<1x4xi32> into tensor<1x1x4xi32>
  %out = tensor.empty() : tensor<1x1x4xi32>
  %copied = linalg.copy ins(%expanded : tensor<1x1x4xi32>)
      outs(%out : tensor<1x1x4xi32>) -> tensor<1x1x4xi32>
  return %copied : tensor<1x1x4xi32>
}

// -----

// DEFAULT-LABEL: func.func @collapse_unit_insert_slice(
// DEFAULT: %[[EXPANDED_DEST:.*]] = tensor.expand_shape %arg2 {{\[\[}}0, 1]] output_shape [4, 1]
// DEFAULT: %[[INSERTED:.*]] = tensor.insert_slice {{.*}} into %[[EXPANDED_DEST]][1, 0] [2, 1] [1, 1]
// DEFAULT: tensor.collapse_shape %[[INSERTED]] {{\[\[}}0, 1]]
// REGBASE-LABEL: func.func @collapse_unit_insert_slice(
// RegBase does not lift a collapse that only drops unit dimensions into
// insert_slice: the expanded source would be rank-preserving, so the rewrite
// recreates the matched collapse and never reaches a fixed point (issue #527).
// REGBASE: %[[COPIED:.*]] = linalg.copy ins(%arg0 : tensor<2x1xi32>) outs(%arg1 : tensor<2x1xi32>) -> tensor<2x1xi32>
// REGBASE: %[[COLLAPSED:.*]] = tensor.collapse_shape %[[COPIED]] {{\[\[}}0, 1]] : tensor<2x1xi32> into tensor<2xi32>
// REGBASE: %[[INSERTED:.*]] = tensor.insert_slice %[[COLLAPSED]] into %arg2[1] [2] [1] : tensor<2xi32> into tensor<4xi32>
// REGBASE: return %[[INSERTED]] : tensor<4xi32>
func.func @collapse_unit_insert_slice(
    %src: tensor<2x1xi32>, %init: tensor<2x1xi32>,
    %dest: tensor<4xi32>) -> tensor<4xi32> {
  %copied = linalg.copy ins(%src : tensor<2x1xi32>)
      outs(%init : tensor<2x1xi32>) -> tensor<2x1xi32>
  %collapsed = tensor.collapse_shape %copied [[0, 1]] :
      tensor<2x1xi32> into tensor<2xi32>
  %inserted = tensor.insert_slice %collapsed into %dest[1] [2] [1] :
      tensor<2xi32> into tensor<4xi32>
  return %inserted : tensor<4xi32>
}

// -----

// DEFAULT-LABEL: func.func @triton_cumprod_4D(
// DEFAULT: %[[VIEW:.*]] = memref.reinterpret_cast %arg2
// DEFAULT-SAME: to memref<3x9x8xi8, strided<[72, 8, 1]>>
// DEFAULT: %[[ALLOC:.*]] = memref.alloc() : memref<3x9x8xi8>
// DEFAULT: memref.copy %[[VIEW]], %[[ALLOC]]
// DEFAULT: %[[EXPANDED:.*]] = memref.expand_shape %[[ALLOC]]
// DEFAULT-SAME: into memref<3x9x8x1xi8>
// DEFAULT: %[[TENSOR:.*]] = bufferization.to_tensor %[[EXPANDED]]
// DEFAULT: %[[RESULT:.*]] = hfusion.cumprod %[[TENSOR]]
// DEFAULT: %[[DEST:.*]] = memref.reinterpret_cast %arg3
// DEFAULT-SAME: to memref<3x9x8xi8, strided<[72, 8, 1]>>
// DEFAULT: %[[COLLAPSED:.*]] = tensor.collapse_shape %[[RESULT]]
// DEFAULT: bufferization.materialize_in_destination %[[COLLAPSED]]
// DEFAULT-SAME: in writable %[[DEST]]
// REGBASE-LABEL: func.func @triton_cumprod_4D(
// REGBASE: %[[VIEW:.*]] = memref.reinterpret_cast %arg2
// REGBASE-SAME: to memref<3x9x8x1xi8, strided<[72, 8, 1, 1]>>
// REGBASE: %[[ALLOC:.*]] = memref.alloc() : memref<3x9x8x1xi8>
// REGBASE: memref.copy %[[VIEW]], %[[ALLOC]]
// REGBASE-NOT: expand_shape
// REGBASE: %[[TENSOR:.*]] = bufferization.to_tensor %[[ALLOC]]
// REGBASE: %[[RESULT:.*]] = hfusion.cumprod %[[TENSOR]]
// Tensor rank 4 is present at entry. The matching destination may therefore
// expand to rank 4 and the redundant tensor collapse is removed.
// REGBASE: %[[DEST:.*]] = memref.reinterpret_cast %arg3
// REGBASE-SAME: to memref<3x9x8x1xi8, strided<[72, 8, 1, 1]>>
// REGBASE-NOT: collapse_shape
// REGBASE: bufferization.materialize_in_destination %[[RESULT]]
// REGBASE-SAME: in writable %[[DEST]]
func.func @triton_cumprod_4D(
    %arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>},
    %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>},
    %arg2: memref<?xi8> {tt.divisibility = 16 : i32,
                         tt.tensor_kind = 0 : i32},
    %arg3: memref<?xi8> {tt.divisibility = 16 : i32,
                         tt.tensor_kind = 1 : i32},
    %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32)
    attributes {
      SyncBlockLockArgIdx = 0 : i64,
      WorkspaceArgIdx = 1 : i64,
      hacc.entry,
      hacc.function_kind = #hacc.function_kind<DEVICE>,
      mix_mode = "aiv",
      parallel_mode = "simd"
    } {
  %view = memref.reinterpret_cast %arg2 to offset: [0],
      sizes: [3, 9, 8], strides: [72, 8, 1] :
      memref<?xi8> to memref<3x9x8xi8, strided<[72, 8, 1]>>
  %alloc = memref.alloc() : memref<3x9x8xi8>
  memref.copy %view, %alloc :
      memref<3x9x8xi8, strided<[72, 8, 1]>> to memref<3x9x8xi8>
  %tensor = bufferization.to_tensor %alloc restrict writable :
      memref<3x9x8xi8>
  %expanded = tensor.expand_shape %tensor [[0], [1], [2, 3]]
      output_shape [3, 9, 8, 1] :
      tensor<3x9x8xi8> into tensor<3x9x8x1xi8>
  %result = hfusion.cumprod %expanded :
      tensor<3x9x8x1xi8> cum_dims = [0] reverse = false
      -> tensor<3x9x8x1xi8>
  %dest = memref.reinterpret_cast %arg3 to offset: [0],
      sizes: [3, 9, 8], strides: [72, 8, 1] :
      memref<?xi8> to memref<3x9x8xi8, strided<[72, 8, 1]>>
  %collapsed = tensor.collapse_shape %result [[0], [1], [2, 3]] :
      tensor<3x9x8x1xi8> into tensor<3x9x8xi8>
  bufferization.materialize_in_destination %collapsed in writable %dest :
      (tensor<3x9x8xi8>,
       memref<3x9x8xi8, strided<[72, 8, 1]>>) -> ()
  return
}

// -----

// REGBASE-LABEL: func.func @unit_dim_expand_over_fill_is_kept(
// REGBASE: %[[FILLED:.*]] = linalg.fill {{.*}} -> tensor<4xf32>
// REGBASE: tensor.expand_shape %[[FILLED]] {{\[\[}}0, 1, 2, 3, 4, 5, 6, 7, 8]] output_shape [2, 1, 1, 1, 1, 1, 1, 1, 2]
func.func @unit_dim_expand_over_fill_is_kept() -> tensor<2x1x1x1x1x1x1x1x2xf32> {
  %cst = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<4xf32>
  %filled = linalg.fill ins(%cst : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32>
  %expanded = tensor.expand_shape %filled [[0, 1, 2, 3, 4, 5, 6, 7, 8]]
      output_shape [2, 1, 1, 1, 1, 1, 1, 1, 2]
      : tensor<4xf32> into tensor<2x1x1x1x1x1x1x1x2xf32>
  return %expanded : tensor<2x1x1x1x1x1x1x1x2xf32>
}

// -----

// REGBASE-LABEL: func.func @unit_dim_collapse_over_fill_is_kept(
// The source establishes entry rank 9; propagation up to rank 9 is permitted.
// REGBASE: %[[FILLED:.*]] = linalg.fill {{.*}} -> tensor<2x1x1x1x1x1x1x1x2xf32>
// REGBASE: %[[EXP_INIT:.*]] = tensor.expand_shape {{.*}} output_shape [2, 1, 1, 1, 1, 1, 1, 1, 2]
// REGBASE: %[[ABS:.*]] = linalg.elemwise_unary {{.*}} ins(%[[FILLED]] : tensor<2x1x1x1x1x1x1x1x2xf32>) outs(%[[EXP_INIT]] : tensor<2x1x1x1x1x1x1x1x2xf32>)
// REGBASE: %[[COLLAPSED:.*]] = tensor.collapse_shape %[[ABS]] {{.*}} : tensor<2x1x1x1x1x1x1x1x2xf32> into tensor<2x2xf32>
// REGBASE: return %[[COLLAPSED]] : tensor<2x2xf32>
func.func @unit_dim_collapse_over_fill_is_kept() -> tensor<2x2xf32> {
  %cst = arith.constant 0.0 : f32
  %src_empty = tensor.empty() : tensor<2x1x1x1x1x1x1x1x2xf32>
  %src = linalg.fill ins(%cst : f32) outs(%src_empty : tensor<2x1x1x1x1x1x1x1x2xf32>) -> tensor<2x1x1x1x1x1x1x1x2xf32>
  %collapsed = tensor.collapse_shape %src [[0, 1, 2, 3, 4, 5, 6, 7], [8]]
      : tensor<2x1x1x1x1x1x1x1x2xf32> into tensor<2x2xf32>
  %dst = tensor.empty() : tensor<2x2xf32>
  %abs = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>}
      ins(%collapsed : tensor<2x2xf32>) outs(%dst : tensor<2x2xf32>)
      -> tensor<2x2xf32>
  return %abs : tensor<2x2xf32>
}

// -----

// DEFAULT-LABEL: func.func @unit_dim_swap_chain(
// DEFAULT: %[[OP:.*]] = linalg.elemwise_unary {{.*}} -> tensor<1x2x2xf32>
// DEFAULT: %[[INIT:.*]] = tensor.empty() : tensor<2x2x1xf32>
// DEFAULT: %[[C:.*]] = tensor.collapse_shape %[[INIT]] {{\[\[}}0], [1, 2]] : tensor<2x2x1xf32> into tensor<2x2xf32>
// DEFAULT: tensor.expand_shape %[[C]] {{\[\[}}0, 1], [2]] output_shape [1, 2, 2]
// REGBASE-LABEL: func.func @unit_dim_swap_chain(
// REGBASE: %[[OP:.*]] = linalg.elemwise_unary {{.*}} -> tensor<1x2x2xf32>
// REGBASE: %[[C:.*]] = tensor.collapse_shape %[[OP]] {{\[\[}}0, 1], [2]] : tensor<1x2x2xf32> into tensor<2x2xf32>
// REGBASE: tensor.expand_shape %[[C]] {{\[\[}}0], [1, 2]] output_shape [2, 2, 1]
// REGBASE-NOT: tensor<1x2x2x1xf32>
func.func @unit_dim_swap_chain(%arg0: tensor<1x2x2xf32>) -> tensor<2x2x1xf32> {
  %e0 = tensor.empty() : tensor<1x2x2xf32>
  %t0 = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%arg0 : tensor<1x2x2xf32>) outs(%e0 : tensor<1x2x2xf32>) -> tensor<1x2x2xf32>
  %c0 = tensor.collapse_shape %t0 [[0], [1, 2]] : tensor<1x2x2xf32> into tensor<1x4xf32>
  %ex0 = tensor.expand_shape %c0 [[0], [1, 2]] output_shape [1, 2, 2] : tensor<1x4xf32> into tensor<1x2x2xf32>
  %c1 = tensor.collapse_shape %ex0 [[0, 1], [2]] : tensor<1x2x2xf32> into tensor<2x2xf32>
  %ex1 = tensor.expand_shape %c1 [[0], [1, 2]] output_shape [2, 2, 1] : tensor<2x2xf32> into tensor<2x2x1xf32>
  %e1 = tensor.empty() : tensor<2x2x1xf32>
  %u = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%ex1 : tensor<2x2x1xf32>) outs(%e1 : tensor<2x2x1xf32>) -> tensor<2x2x1xf32>
  return %u : tensor<2x2x1xf32>
}

// -----

// DEFAULT-LABEL: func.func @unit_dim_expand_through_elementwise(
// DEFAULT: %[[OP:.*]] = linalg.elemwise_unary {{.*}} -> tensor<4xf32>
// DEFAULT: %[[INIT:.*]] = tensor.empty() : tensor<4x1xf32>
// DEFAULT: %[[C:.*]] = tensor.collapse_shape %[[INIT]] {{\[\[}}0, 1]] : tensor<4x1xf32> into tensor<4xf32>
// DEFAULT: tensor.expand_shape {{.*}} {{\[\[}}0, 1]] output_shape [4, 1]
// The unused old-rank consumer is removed by the greedy driver. The new policy
// permits propagation to the existing entry rank 2, independently of bridges.
// Check the high-rank producer and consumer explicitly.
// REGBASE-LABEL: func.func @unit_dim_expand_through_elementwise(
// REGBASE: %[[SRC:.*]] = tensor.expand_shape %arg0 {{\[\[}}0, 1]] output_shape [4, 1]
// REGBASE: %[[INIT:.*]] = tensor.empty() : tensor<4xf32>
// REGBASE: %[[EXP_INIT:.*]] = tensor.expand_shape %[[INIT]] {{\[\[}}0, 1]] output_shape [4, 1]
// REGBASE: %[[OP:.*]] = linalg.elemwise_unary {{.*}} ins(%[[SRC]] : tensor<4x1xf32>) outs(%[[EXP_INIT]] : tensor<4x1xf32>) -> tensor<4x1xf32>
// REGBASE: %[[OUT:.*]] = linalg.elemwise_unary {{.*}} ins(%[[OP]] : tensor<4x1xf32>)
// REGBASE-NOT: tensor.collapse_shape
// REGBASE: return %[[OUT]] : tensor<4x1xf32>
func.func @unit_dim_expand_through_elementwise(%arg0: tensor<4xf32>) -> tensor<4x1xf32> {
  %e0 = tensor.empty() : tensor<4xf32>
  %op = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%arg0 : tensor<4xf32>) outs(%e0 : tensor<4xf32>) -> tensor<4xf32>
  %ex = tensor.expand_shape %op [[0, 1]] output_shape [4, 1] : tensor<4xf32> into tensor<4x1xf32>
  %e1 = tensor.empty() : tensor<4xf32>
  %old = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%op : tensor<4xf32>) outs(%e1 : tensor<4xf32>) -> tensor<4xf32>
  %e2 = tensor.empty() : tensor<4x1xf32>
  %u = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%ex : tensor<4x1xf32>) outs(%e2 : tensor<4x1xf32>) -> tensor<4x1xf32>
  return %u : tensor<4x1xf32>
}

// -----

// DEFAULT-LABEL: func.func @unit_dim_expand_to_tensor_other_user(
// DEFAULT: %[[T:.*]] = bufferization.to_tensor %arg0 {{.*}} : memref<2x4xf32>
// DEFAULT: %[[TR:.*]] = linalg.transpose ins(%[[T]] : tensor<2x4xf32>)
// DEFAULT: tensor.collapse_shape {{.*}} : tensor<2x4x1xf32> into tensor<2x4xf32>
// REGBASE-LABEL: func.func @unit_dim_expand_to_tensor_other_user(
// Entry tensor rank 3 allows the to_tensor and its old transpose user to adapt.
// REGBASE: %[[MEM:.*]] = memref.expand_shape %arg0 {{.*}} output_shape [2, 4, 1]
// REGBASE: %[[T:.*]] = bufferization.to_tensor %[[MEM]] {{.*}} : memref<2x4x1xf32>
// REGBASE: %[[TR:.*]] = linalg.transpose ins(%[[T]] : tensor<2x4x1xf32>) {{.*}} permutation = [1, 2, 0]
// REGBASE: %[[DEST:.*]] = memref.expand_shape %arg1 {{.*}} output_shape [4, 1, 2]
// REGBASE: bufferization.materialize_in_destination %[[TR]] in writable %[[DEST]]
// REGBASE: linalg.elemwise_unary {{.*}} ins(%[[T]] : tensor<2x4x1xf32>)
func.func @unit_dim_expand_to_tensor_other_user(%m: memref<2x4xf32>, %out: memref<4x2xf32>) -> tensor<2x4x1xf32> {
  %t = bufferization.to_tensor %m restrict writable : memref<2x4xf32>
  %e0 = tensor.empty() : tensor<4x2xf32>
  %old = linalg.transpose ins(%t : tensor<2x4xf32>) outs(%e0 : tensor<4x2xf32>) permutation = [1, 0]
  bufferization.materialize_in_destination %old in writable %out : (tensor<4x2xf32>, memref<4x2xf32>) -> ()
  %ex = tensor.expand_shape %t [[0], [1, 2]] output_shape [2, 4, 1] : tensor<2x4xf32> into tensor<2x4x1xf32>
  %e1 = tensor.empty() : tensor<2x4x1xf32>
  %u = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%ex : tensor<2x4x1xf32>) outs(%e1 : tensor<2x4x1xf32>) -> tensor<2x4x1xf32>
  return %u : tensor<2x4x1xf32>
}

// -----

// DEFAULT-LABEL: func.func @unit_dim_collapse_through_elementwise(
// DEFAULT: %[[OP:.*]] = linalg.elemwise_unary {{.*}} -> tensor<4x1xf32>
// DEFAULT: tensor.expand_shape {{.*}} output_shape [4, 1]
// REGBASE-LABEL: func.func @unit_dim_collapse_through_elementwise(
// REGBASE: %[[OP:.*]] = linalg.elemwise_unary {{.*}} -> tensor<4x1xf32>
// Stay at entry rank 2 through both elementwise operations, then adapt return.
// REGBASE: %[[INIT:.*]] = tensor.expand_shape {{.*}} output_shape [4, 1]
// REGBASE: %[[OUT:.*]] = linalg.elemwise_unary {{.*}} ins(%[[OP]] : tensor<4x1xf32>) outs(%[[INIT]] : tensor<4x1xf32>)
// REGBASE: %[[COLLAPSED:.*]] = tensor.collapse_shape %[[OUT]] {{\[\[}}0, 1]] : tensor<4x1xf32> into tensor<4xf32>
// REGBASE: return %[[COLLAPSED]] : tensor<4xf32>
func.func @unit_dim_collapse_through_elementwise(%arg0: tensor<4x1xf32>) -> tensor<4xf32> {
  %e0 = tensor.empty() : tensor<4x1xf32>
  %t = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%arg0 : tensor<4x1xf32>) outs(%e0 : tensor<4x1xf32>) -> tensor<4x1xf32>
  %c = tensor.collapse_shape %t [[0, 1]] : tensor<4x1xf32> into tensor<4xf32>
  %e1 = tensor.empty() : tensor<4xf32>
  %u = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%c : tensor<4xf32>) outs(%e1 : tensor<4xf32>) -> tensor<4xf32>
  return %u : tensor<4xf32>
}

// -----

// The policy evaluates the entire reshape, not each reassociation group. The
// real 15 -> 5x3 split permits mixed fan-out; candidate rank 14 is already at
// entry as well. No independent rejection is based on adapter liveness.
// REGBASE-LABEL: func.func @unit_dim_fanout_mixed(
// REGBASE: %[[SRC:.*]] = tensor.expand_shape %arg0 {{\[\[}}0], [1, 2, 3], [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]] output_shape [2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 5, 3, 1, 1]
// REGBASE: %[[INIT:.*]] = tensor.empty() : tensor<2x1x15xf32>
// REGBASE: %[[EXP_INIT:.*]] = tensor.expand_shape %[[INIT]] {{\[\[}}0], [1, 2, 3], [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]] output_shape [2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 5, 3, 1, 1]
// REGBASE: %[[OP:.*]] = linalg.elemwise_unary {{.*}} ins(%[[SRC]] : tensor<2x1x1x1x1x1x1x1x1x1x5x3x1x1xf32>) outs(%[[EXP_INIT]] : tensor<2x1x1x1x1x1x1x1x1x1x5x3x1x1xf32>) -> tensor<2x1x1x1x1x1x1x1x1x1x5x3x1x1xf32>
// REGBASE: %[[OUT:.*]] = linalg.elemwise_unary {{.*}} ins(%[[OP]] : tensor<2x1x1x1x1x1x1x1x1x1x5x3x1x1xf32>)
// REGBASE-NOT: tensor.collapse_shape
// REGBASE: return %[[OUT]] : tensor<2x1x1x1x1x1x1x1x1x1x5x3x1x1xf32>
func.func @unit_dim_fanout_mixed(%arg0: tensor<2x1x15xf32>) -> tensor<2x1x1x1x1x1x1x1x1x1x5x3x1x1xf32> {
  %e0 = tensor.empty() : tensor<2x1x15xf32>
  %op = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%arg0 : tensor<2x1x15xf32>) outs(%e0 : tensor<2x1x15xf32>) -> tensor<2x1x15xf32>
  %ex = tensor.expand_shape %op [[0], [1, 2, 3], [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]]
        output_shape [2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 5, 3, 1, 1]
        : tensor<2x1x15xf32> into tensor<2x1x1x1x1x1x1x1x1x1x5x3x1x1xf32>
  %e1 = tensor.empty() : tensor<2x1x15xf32>
  %old = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%op : tensor<2x1x15xf32>) outs(%e1 : tensor<2x1x15xf32>) -> tensor<2x1x15xf32>
  %e2 = tensor.empty() : tensor<2x1x1x1x1x1x1x1x1x1x5x3x1x1xf32>
  %u = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%ex : tensor<2x1x1x1x1x1x1x1x1x1x5x3x1x1xf32>) outs(%e2 : tensor<2x1x1x1x1x1x1x1x1x1x5x3x1x1xf32>) -> tensor<2x1x1x1x1x1x1x1x1x1x5x3x1x1xf32>
  return %u : tensor<2x1x1x1x1x1x1x1x1x1x5x3x1x1xf32>
}
