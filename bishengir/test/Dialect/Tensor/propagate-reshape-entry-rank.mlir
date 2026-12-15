// RUN: bishengir-opt %s -propagate-reshape="for-regbased=true" -split-input-file | FileCheck %s

// The rank limit is captured once, at pass entry (rank 2 here). The first
// collapse-down and expand-up steps are legal: max and acos can become rank 2.
// Pushing the resulting old-type bridge across broadcast would create rank 3
// by inserting only a unit dimension, so that entire match must be rejected.
// CHECK-LABEL: func.func @broadcast_loop_stops_at_entry_rank(
// CHECK-NOT: tensor<1x1x1xf32>
// CHECK: %[[S:.*]] = hfusion.elemwise_unary {{.*}} -> tensor<1x1xf32>
// CHECK: %[[OLD:.*]] = tensor.collapse_shape %[[S]] {{.*}} : tensor<1x1xf32> into tensor<1xf32>
// CHECK: %[[B:.*]] = linalg.broadcast ins(%[[OLD]] : tensor<1xf32>) outs(%arg1 : tensor<1x1xf32>) dimensions = [0]
// CHECK: %[[V:.*]] = hfusion.elemwise_binary {{.*}} ins(%[[S]], %[[B]] : tensor<1x1xf32>, tensor<1x1xf32>) {{.*}} -> tensor<1x1xf32>
// CHECK: %[[RESULT:.*]] = tensor.collapse_shape %[[V]] {{.*}} : tensor<1x1xf32> into tensor<1xf32>
// CHECK-NOT: tensor<1x1x1xf32>
// CHECK: return %[[RESULT]] : tensor<1xf32>
func.func @broadcast_loop_stops_at_entry_rank(%arg: tensor<1xf32>, %init: tensor<1x1xf32>) -> tensor<1xf32> {
  %s = hfusion.elemwise_unary {fun = #hfusion.unary_fn<acos>} ins(%arg : tensor<1xf32>) outs(%arg : tensor<1xf32>) -> tensor<1xf32>
  %b = linalg.broadcast ins(%s : tensor<1xf32>) outs(%init : tensor<1x1xf32>) dimensions = [0]
  %c = tensor.collapse_shape %b [[0, 1]] : tensor<1x1xf32> into tensor<1xf32>
  %v = hfusion.elemwise_binary {fun = #hfusion.binary_fn<maxf>} ins(%s, %c : tensor<1xf32>, tensor<1xf32>) outs(%arg : tensor<1xf32>) -> tensor<1xf32>
  return %v : tensor<1xf32>
}

// -----

// A scalar function result does not erase the tensor rank-2 entry baseline.
// Internal tensor types, not just function result types, determine the cap.
// CHECK-LABEL: func.func @scalar_return_uses_internal_entry_rank(
// CHECK-NOT: tensor<1x1x1xf32>
// CHECK: hfusion.elemwise_unary {{.*}} -> tensor<1x1xf32>
// CHECK: linalg.broadcast {{.*}} tensor<1x1xf32>
// CHECK: hfusion.elemwise_binary {{.*}} -> tensor<1x1xf32>
// CHECK-NOT: tensor<1x1x1xf32>
// CHECK: tensor.extract
// CHECK: return {{.*}} : f32
func.func @scalar_return_uses_internal_entry_rank(%arg: tensor<1xf32>, %init: tensor<1x1xf32>) -> f32 {
  %zero = arith.constant 0 : index
  %s = hfusion.elemwise_unary {fun = #hfusion.unary_fn<acos>} ins(%arg : tensor<1xf32>) outs(%arg : tensor<1xf32>) -> tensor<1xf32>
  %b = linalg.broadcast ins(%s : tensor<1xf32>) outs(%init : tensor<1x1xf32>) dimensions = [0]
  %c = tensor.collapse_shape %b [[0, 1]] : tensor<1x1xf32> into tensor<1xf32>
  %v = hfusion.elemwise_binary {fun = #hfusion.binary_fn<maxf>} ins(%s, %c : tensor<1xf32>, tensor<1xf32>) outs(%arg : tensor<1xf32>) -> tensor<1xf32>
  %value = tensor.extract %v[%zero] : tensor<1xf32>
  return %value : f32
}

// -----

// Rule A: the common refinement [1,4,2,1] exceeds the entry maximum rank 3.
// Both source-to-candidate and result-to-candidate only insert unit dimensions.
// Opaque producer and observer ensure the swap is actually considered.
// CHECK-LABEL: func.func @swap_unit_refinement_above_entry_rejected(
// CHECK-NEXT: %[[P:.*]] = call @produce(%arg0) : (tensor<1x4x2xf32>) -> tensor<1x4x2xf32>
// CHECK-NEXT: %[[C:.*]] = tensor.collapse_shape %[[P]] {{.*}} : tensor<1x4x2xf32> into tensor<4x2xf32>
// CHECK-NEXT: %[[E:.*]] = tensor.expand_shape %[[C]] {{.*}} output_shape [4, 2, 1] : tensor<4x2xf32> into tensor<4x2x1xf32>
// CHECK-NEXT: call @observe(%[[E]]) : (tensor<4x2x1xf32>) -> ()
// CHECK-NEXT: return %[[E]] : tensor<4x2x1xf32>
func.func @swap_unit_refinement_above_entry_rejected(%src: tensor<1x4x2xf32>) -> tensor<4x2x1xf32> {
  %p = func.call @produce(%src) : (tensor<1x4x2xf32>) -> tensor<1x4x2xf32>
  %c = tensor.collapse_shape %p [[0, 1], [2]] : tensor<1x4x2xf32> into tensor<4x2xf32>
  %e = tensor.expand_shape %c [[0], [1, 2]] output_shape [4, 2, 1] : tensor<4x2xf32> into tensor<4x2x1xf32>
  func.call @observe(%e) : (tensor<4x2x1xf32>) -> ()
  return %e : tensor<4x2x1xf32>
}
func.func private @produce(tensor<1x4x2xf32>) -> tensor<1x4x2xf32>
func.func private @observe(tensor<4x2x1xf32>)

// -----

// An unrelated, unused function argument still belongs to the entry IR. It
// raises the fixed maximum to rank 4, making exactly the same swap legal.
// CHECK-LABEL: func.func @unused_argument_raises_entry_rank(
// CHECK-SAME: tensor<7x1x1x1xf32>
// CHECK: %[[P:.*]] = call @produce(%arg0) : (tensor<1x4x2xf32>) -> tensor<1x4x2xf32>
// CHECK-NEXT: %[[E:.*]] = tensor.expand_shape %[[P]] {{.*}} output_shape [1, 4, 2, 1] : tensor<1x4x2xf32> into tensor<1x4x2x1xf32>
// CHECK-NEXT: %[[C:.*]] = tensor.collapse_shape %[[E]] {{.*}} : tensor<1x4x2x1xf32> into tensor<4x2x1xf32>
// CHECK-NEXT: call @observe(%[[C]]) : (tensor<4x2x1xf32>) -> ()
// CHECK-NEXT: return %[[C]] : tensor<4x2x1xf32>
func.func @unused_argument_raises_entry_rank(%src: tensor<1x4x2xf32>, %unused: tensor<7x1x1x1xf32>) -> tensor<4x2x1xf32> {
  %p = func.call @produce(%src) : (tensor<1x4x2xf32>) -> tensor<1x4x2xf32>
  %c = tensor.collapse_shape %p [[0, 1], [2]] : tensor<1x4x2xf32> into tensor<4x2xf32>
  %e = tensor.expand_shape %c [[0], [1, 2]] output_shape [4, 2, 1] : tensor<4x2xf32> into tensor<4x2x1xf32>
  func.call @observe(%e) : (tensor<4x2x1xf32>) -> ()
  return %e : tensor<4x2x1xf32>
}
func.func private @produce(tensor<1x4x2xf32>) -> tensor<1x4x2xf32>
func.func private @observe(tensor<4x2x1xf32>)

// -----

// Entry types include non-entry block arguments, even in an independent block.
// Looking only at operation result types would miss the rank-4 cap here.
// CHECK-LABEL: func.func @block_argument_raises_entry_rank(
// CHECK: %[[P:.*]] = call @produce(%arg0) : (tensor<1x4x2xf32>) -> tensor<1x4x2xf32>
// CHECK-NEXT: %[[E:.*]] = tensor.expand_shape %[[P]] {{.*}} output_shape [1, 4, 2, 1] : tensor<1x4x2xf32> into tensor<1x4x2x1xf32>
// CHECK-NEXT: %[[C:.*]] = tensor.collapse_shape %[[E]] {{.*}} : tensor<1x4x2x1xf32> into tensor<4x2x1xf32>
// CHECK-NEXT: call @observe(%[[C]]) : (tensor<4x2x1xf32>) -> ()
// CHECK-NEXT: return %[[C]] : tensor<4x2x1xf32>
func.func @block_argument_raises_entry_rank(%src: tensor<1x4x2xf32>) -> tensor<4x2x1xf32> {
  %p = func.call @produce(%src) : (tensor<1x4x2xf32>) -> tensor<1x4x2xf32>
  %c = tensor.collapse_shape %p [[0, 1], [2]] : tensor<1x4x2xf32> into tensor<4x2xf32>
  %e = tensor.expand_shape %c [[0], [1, 2]] output_shape [4, 2, 1] : tensor<4x2xf32> into tensor<4x2x1xf32>
  func.call @observe(%e) : (tensor<4x2x1xf32>) -> ()
  return %e : tensor<4x2x1xf32>
^bb1(%independent: tensor<7x1x1x1xf32>):
  %empty = tensor.empty() : tensor<4x2x1xf32>
  return %empty : tensor<4x2x1xf32>
}
func.func private @produce(tensor<1x4x2xf32>) -> tensor<1x4x2xf32>
func.func private @observe(tensor<4x2x1xf32>)

// -----

// Rule B no longer rejects a live unit-only bridge merely for being new.
// The rank-2 expand already occurs in the entry IR, so producer propagation and
// the rank-2-to-rank-1 result bridge must both be allowed.
// CHECK-LABEL: func.func @live_bridge_within_entry_rank_allowed(
// CHECK: %[[SRC:.*]] = tensor.expand_shape %arg0 {{.*}} output_shape [4, 1]
// CHECK: %[[HIGH:.*]] = linalg.elemwise_unary {{.*}} ins(%[[SRC]] : tensor<4x1xf32>) {{.*}} -> tensor<4x1xf32>
// CHECK: %[[OLD:.*]] = tensor.collapse_shape %[[HIGH]] {{.*}} : tensor<4x1xf32> into tensor<4xf32>
// CHECK-NEXT: call @observe(%[[HIGH]]) : (tensor<4x1xf32>) -> ()
// CHECK-NEXT: return %[[HIGH]], %[[OLD]] : tensor<4x1xf32>, tensor<4xf32>
func.func @live_bridge_within_entry_rank_allowed(%src: tensor<4xf32>) -> (tensor<4x1xf32>, tensor<4xf32>) {
  %init = tensor.empty() : tensor<4xf32>
  %old = linalg.elemwise_unary {fun = #linalg.unary_fn<abs>} ins(%src : tensor<4xf32>) outs(%init : tensor<4xf32>) -> tensor<4xf32>
  %e = tensor.expand_shape %old [[0, 1]] output_shape [4, 1] : tensor<4xf32> into tensor<4x1xf32>
  func.call @observe(%e) : (tensor<4x1xf32>) -> ()
  return %e, %old : tensor<4x1xf32>, tensor<4xf32>
}
func.func private @observe(tensor<4x1xf32>)

// -----

// The entry maximum is 2, but expanding broadcast's output to rank 3 preserves
// the genuine 4 = 2*2 split. A numerical rank cap must not reject this match.
// CHECK-LABEL: func.func @real_split_broadcast_above_entry_allowed(
// CHECK: %[[P:.*]] = call @produce(%arg0) : (tensor<2x2xf32>) -> tensor<2x2xf32>
// CHECK: %[[HIGH:.*]] = linalg.broadcast ins(%[[P]] : tensor<2x2xf32>) {{.*}} dimensions = [0]
// CHECK: tensor.collapse_shape %[[HIGH]] {{.*}} : tensor<3x2x2xf32> into tensor<3x4xf32>
// CHECK: return
func.func @real_split_broadcast_above_entry_allowed(%src: tensor<2x2xf32>, %init: tensor<3x4xf32>) -> tensor<3x4xf32> {
  %p = func.call @produce(%src) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %c = tensor.collapse_shape %p [[0, 1]] : tensor<2x2xf32> into tensor<4xf32>
  %b = linalg.broadcast ins(%c : tensor<4xf32>) outs(%init : tensor<3x4xf32>) dimensions = [0]
  return %b : tensor<3x4xf32>
}
func.func private @produce(tensor<2x2xf32>) -> tensor<2x2xf32>

// -----

// The candidate common refinement exceeds entry rank 3, but genuinely splits
// the old 4 dimension. Rule A must allow this even though it increases rank.
// CHECK-LABEL: func.func @real_split_swap_above_entry_allowed(
// CHECK: %[[P:.*]] = call @produce(%arg0) : (tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
// CHECK-NEXT: %[[E:.*]] = tensor.expand_shape %[[P]] {{.*}} output_shape [2, 3, 2, 2] : tensor<2x3x4xf32> into tensor<2x3x2x2xf32>
// CHECK-NEXT: %[[C:.*]] = tensor.collapse_shape %[[E]] {{.*}} : tensor<2x3x2x2xf32> into tensor<6x2x2xf32>
// CHECK-NEXT: call @observe(%[[C]]) : (tensor<6x2x2xf32>) -> ()
// CHECK-NEXT: return %[[C]] : tensor<6x2x2xf32>
func.func @real_split_swap_above_entry_allowed(%src: tensor<2x3x4xf32>) -> tensor<6x2x2xf32> {
  %p = func.call @produce(%src) : (tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
  %c = tensor.collapse_shape %p [[0, 1], [2]] : tensor<2x3x4xf32> into tensor<6x4xf32>
  %e = tensor.expand_shape %c [[0], [1, 2]] output_shape [6, 2, 2] : tensor<6x4xf32> into tensor<6x2x2xf32>
  func.call @observe(%e) : (tensor<6x2x2xf32>) -> ()
  return %e : tensor<6x2x2xf32>
}
func.func private @produce(tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
func.func private @observe(tensor<6x2x2xf32>)

// -----

// Mixed groups: 1 -> 1*1 is unit-only, whereas 4 -> 2*2 is a genuine split.
// Propagating through broadcast creates rank 5 above the entry rank 4; this is
// still not a unit-only rank increase and must not be rejected as one.
// CHECK-LABEL: func.func @mixed_split_unit_fanout_above_entry_allowed(
// CHECK: %[[P:.*]] = call @produce(%arg0) : (tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
// CHECK: %[[HIGH:.*]] = linalg.broadcast ins(%[[P]] : tensor<1x1x2x2xf32>) {{.*}} dimensions = [0]
// CHECK: tensor.collapse_shape %[[HIGH]] {{.*}} : tensor<3x1x1x2x2xf32> into tensor<3x1x4xf32>
// CHECK: return
func.func @mixed_split_unit_fanout_above_entry_allowed(%src: tensor<1x1x2x2xf32>, %init: tensor<3x1x4xf32>) -> tensor<3x1x4xf32> {
  %p = func.call @produce(%src) : (tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>
  %c = tensor.collapse_shape %p [[0, 1], [2, 3]] : tensor<1x1x2x2xf32> into tensor<1x4xf32>
  %b = linalg.broadcast ins(%c : tensor<1x4xf32>) outs(%init : tensor<3x1x4xf32>) dimensions = [0]
  return %b : tensor<3x1x4xf32>
}
func.func private @produce(tensor<1x1x2x2xf32>) -> tensor<1x1x2x2xf32>

// -----

// Keeping one dynamic dimension and adding a non-unit factor is not unit-only:
// ? = ? * 2 is a genuine reassociation split, even though its printed collapsed
// dimension is also '?'. Never classify it by textual shape equality alone.
// CHECK-LABEL: func.func @dynamic_real_split_above_entry_allowed(
// CHECK: %[[P:.*]] = call @produce(%arg0) : (tensor<?x2xf32>) -> tensor<?x2xf32>
// CHECK: %[[HIGH:.*]] = linalg.broadcast ins(%[[P]] : tensor<?x2xf32>) {{.*}} dimensions = [0]
// CHECK: tensor.collapse_shape %[[HIGH]] {{.*}} : tensor<3x?x2xf32> into tensor<3x?xf32>
// CHECK: return
func.func @dynamic_real_split_above_entry_allowed(%src: tensor<?x2xf32>, %init: tensor<3x?xf32>) -> tensor<3x?xf32> {
  %p = func.call @produce(%src) : (tensor<?x2xf32>) -> tensor<?x2xf32>
  %c = tensor.collapse_shape %p [[0, 1]] : tensor<?x2xf32> into tensor<?xf32>
  %b = linalg.broadcast ins(%c : tensor<?xf32>) outs(%init : tensor<3x?xf32>) dimensions = [0]
  return %b : tensor<3x?xf32>
}
func.func private @produce(tensor<?x2xf32>) -> tensor<?x2xf32>

// -----

// The dynamic factor is unchanged; rank 2 -> 3 only inserts a static 1. The
// candidate exceeds the entry rank and must be rejected without materializing
// tensor.dim or arithmetic shape computations in the original IR.
// CHECK-LABEL: func.func @dynamic_unit_only_above_entry_rejected(
// CHECK-NEXT: %[[P:.*]] = call @produce(%arg0) : (tensor<?x1xf32>) -> tensor<?x1xf32>
// CHECK-NEXT: %[[C:.*]] = tensor.collapse_shape %[[P]] {{.*}} : tensor<?x1xf32> into tensor<?xf32>
// CHECK-NEXT: %[[B:.*]] = linalg.broadcast ins(%[[C]] : tensor<?xf32>) outs(%arg1 : tensor<3x?xf32>) dimensions = [0]
// CHECK-NEXT: return %[[B]] : tensor<3x?xf32>
func.func @dynamic_unit_only_above_entry_rejected(%src: tensor<?x1xf32>, %init: tensor<3x?xf32>) -> tensor<3x?xf32> {
  %p = func.call @produce(%src) : (tensor<?x1xf32>) -> tensor<?x1xf32>
  %c = tensor.collapse_shape %p [[0, 1]] : tensor<?x1xf32> into tensor<?xf32>
  %b = linalg.broadcast ins(%c : tensor<?xf32>) outs(%init : tensor<3x?xf32>) dimensions = [0]
  return %b : tensor<3x?xf32>
}
func.func private @produce(tensor<?x1xf32>) -> tensor<?x1xf32>

// -----

// A rank-3 argument raises the cap, but only once: the same loop can reach rank
// 3, not rank 4. Updating the cap after each successful rewrite would never stop.
// CHECK-LABEL: func.func @broadcast_loop_uses_fixed_raised_cap(
// CHECK-NOT: tensor<1x1x1x1xf32>
// CHECK: hfusion.elemwise_unary {{.*}} -> tensor<1x1x1xf32>
// CHECK: linalg.broadcast {{.*}} : tensor<1x1x1xf32>
// CHECK: hfusion.elemwise_binary {{.*}} -> tensor<1x1x1xf32>
// CHECK-NOT: tensor<1x1x1x1xf32>
// CHECK: return
func.func @broadcast_loop_uses_fixed_raised_cap(%arg: tensor<1xf32>, %init: tensor<1x1xf32>, %unused: tensor<1x1x1xf32>) -> tensor<1xf32> {
  %s = hfusion.elemwise_unary {fun = #hfusion.unary_fn<acos>} ins(%arg : tensor<1xf32>) outs(%arg : tensor<1xf32>) -> tensor<1xf32>
  %b = linalg.broadcast ins(%s : tensor<1xf32>) outs(%init : tensor<1x1xf32>) dimensions = [0]
  %c = tensor.collapse_shape %b [[0, 1]] : tensor<1x1xf32> into tensor<1xf32>
  %v = hfusion.elemwise_binary {fun = #hfusion.binary_fn<maxf>} ins(%s, %c : tensor<1xf32>, tensor<1xf32>) outs(%arg : tensor<1xf32>) -> tensor<1xf32>
  return %v : tensor<1xf32>
}

// -----

// The result expand stays below entry rank 3, but its planned reduction input
// becomes rank 4 by inserting a unit axis. Preflight every candidate type.
// NEXT requires rejection before input expansion, dim queries or region edits.
// CHECK-LABEL: func.func @reduce_input_above_entry_rejected(
// CHECK-NEXT: %[[R:.*]] = linalg.reduce ins(%arg0 : tensor<2x3x4xf32>) outs(%arg1 : tensor<4xf32>) dimensions = [0, 1]
// CHECK-NEXT: (%[[IN:.*]]: f32, %[[ACC:.*]]: f32) {
// CHECK-NEXT: %[[SUM:.*]] = arith.addf %[[IN]], %[[ACC]] : f32
// CHECK-NEXT: linalg.yield %[[SUM]] : f32
// CHECK-NEXT: }
// CHECK-NEXT: %[[E:.*]] = tensor.expand_shape %[[R]] {{.*}} output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
// CHECK-NEXT: call @observe(%[[E]]) : (tensor<1x4xf32>) -> ()
// CHECK-NEXT: return %[[E]], %[[R]] : tensor<1x4xf32>, tensor<4xf32>
func.func @reduce_input_above_entry_rejected(%src: tensor<2x3x4xf32>, %init: tensor<4xf32>) -> (tensor<1x4xf32>, tensor<4xf32>) {
  %r = linalg.reduce ins(%src : tensor<2x3x4xf32>) outs(%init : tensor<4xf32>) dimensions = [0, 1]
      (%in: f32, %acc: f32) {
        %sum = arith.addf %in, %acc : f32
        linalg.yield %sum : f32
      }
  %e = tensor.expand_shape %r [[0, 1]] output_shape [1, 4] : tensor<4xf32> into tensor<1x4xf32>
  func.call @observe(%e) : (tensor<1x4xf32>) -> ()
  return %e, %r : tensor<1x4xf32>, tensor<4xf32>
}
func.func private @observe(tensor<1x4xf32>)

// -----

// The entry rank permits rank 2, but an empty reassociation cannot propagate
// these axes to the slice source. Keep the expand after the scalar slice.
// CHECK-LABEL: func.func @scalar_slice_keeps_result_expand(
// CHECK-NEXT: %[[S:.*]] = tensor.extract_slice %arg0[2] [1] [1] : tensor<8xf32> to tensor<f32>
// CHECK-NEXT: %[[E:.*]] = tensor.expand_shape %[[S]] [] output_shape [1, 1] : tensor<f32> into tensor<1x1xf32>
// CHECK-NEXT: %[[R:.*]] = math.absf %[[E]] : tensor<1x1xf32>
// CHECK-NEXT: return %[[R]] : tensor<1x1xf32>
func.func @scalar_slice_keeps_result_expand(%src: tensor<8xf32>) -> tensor<1x1xf32> {
  %s = tensor.extract_slice %src[2] [1] [1] : tensor<8xf32> to tensor<f32>
  %e = tensor.expand_shape %s [] output_shape [1, 1] : tensor<f32> into tensor<1x1xf32>
  %r = math.absf %e : tensor<1x1xf32>
  return %r : tensor<1x1xf32>
}
