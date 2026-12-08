// RUN: bishengir-opt %s -pass-pipeline="builtin.module(func.func( \
// RUN:      hfusion-flatten-ops{flatten-mode=tidy}))" -split-input-file \
// RUN:   | FileCheck %s

// Regression tests for arith.select type synchronization in the tidy
// flattener. arith.select requires cond/true/false/result to share one type,
// but the flattener collapsed only the operands: the producers RAUW'd (or
// retyped) the collapsed values into the select while the select result kept
// its rank, producing verifier-invalid IR that later crashed AutoVectorizeV2
// ("AV2 fusion planning produced invalid IR"). Flattener::adjustSelectOp
// rewrites the result type from the select's own collapse group and
// compensates operands with reshape ops when needed.

// The select is printed in the shorthanded form exactly because all operand
// and result types agree after the fix; the mismatched case would print as a
// generic op with diverging types.
//
// CHECK-LABEL: func.func @select_follows_collapse_group
// CHECK: arith.select {{%.*}}, {{%.*}}, {{%.*}} : tensor<16xi1>
// CHECK: tensor.expand_shape {{%.*}} {{\[\[}}0, 1]] output_shape [1, 16] : tensor<16xi1> into tensor<1x16xi1>
func.func @select_follows_collapse_group(%cond: i1) -> tensor<1x16xi1> {
  %cst_true = arith.constant true
  %cst_false = arith.constant false
  %empty = tensor.empty() : tensor<1x16xi1>
  %tv = linalg.fill ins(%cst_true : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %fv = linalg.fill ins(%cst_false : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %res = arith.select %cond, %tv, %fv : tensor<1x16xi1>
  // A structured consumer keeps the select's result in the analyzer's BFS
  // graph (like the func.call argument in the original crash).
  %other = linalg.fill ins(%cst_true : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %out = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%res, %other : tensor<1x16xi1>, tensor<1x16xi1>) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  return %out : tensor<1x16xi1>
}

// -----

// The fix is dtype-agnostic: floating point selects must collapse the same way.
//
// CHECK-LABEL: func.func @select_f32_follows_collapse_group
// CHECK: arith.select {{%.*}}, {{%.*}}, {{%.*}} : tensor<16xf32>
// CHECK: tensor.expand_shape {{%.*}} {{\[\[}}0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
func.func @select_f32_follows_collapse_group(%cond: i1) -> tensor<1x16xf32> {
  %cst_true = arith.constant 1.0 : f32
  %cst_false = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<1x16xf32>
  %tv = linalg.fill ins(%cst_true : f32) outs(%empty : tensor<1x16xf32>) -> tensor<1x16xf32>
  %fv = linalg.fill ins(%cst_false : f32) outs(%empty : tensor<1x16xf32>) -> tensor<1x16xf32>
  %res = arith.select %cond, %tv, %fv : tensor<1x16xf32>
  %other = linalg.fill ins(%cst_true : f32) outs(%empty : tensor<1x16xf32>) -> tensor<1x16xf32>
  %out = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%res, %other : tensor<1x16xf32>, tensor<1x16xf32>) outs(%empty : tensor<1x16xf32>) -> tensor<1x16xf32>
  return %out : tensor<1x16xf32>
}

// -----

// A tensor condition operand is synchronized as well: the select's cond does
// not have to be a scalar for the type mismatch to appear.
//
// CHECK-LABEL: func.func @select_tensor_cond
// CHECK: arith.select {{%.*}}, {{%.*}}, {{%.*}} : tensor<16xi1>, tensor<16xi1>
// CHECK: tensor.expand_shape {{%.*}} {{\[\[}}0, 1]] output_shape [1, 16] : tensor<16xi1> into tensor<1x16xi1>
func.func @select_tensor_cond() -> tensor<1x16xi1> {
  %cst_true = arith.constant true
  %cst_false = arith.constant false
  %empty = tensor.empty() : tensor<1x16xi1>
  %cond = linalg.fill ins(%cst_true : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %tv = linalg.fill ins(%cst_true : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %fv = linalg.fill ins(%cst_false : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %res = "arith.select"(%cond, %tv, %fv) : (tensor<1x16xi1>, tensor<1x16xi1>, tensor<1x16xi1>) -> tensor<1x16xi1>
  %out = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%res, %cond : tensor<1x16xi1>, tensor<1x16xi1>) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  return %out : tensor<1x16xi1>
}

// -----

// Selects nested in region operations must be handled with a valid insertion
// point: the reshape compensation (if any) may only reference values that
// dominate the select.
//
// CHECK-LABEL: func.func @select_in_for_region
// CHECK: scf.for {{%.*}} = {{%.*}} to {{%.*}} step {{%.*}} iter_args({{%.*}} = {{%.*}}) -> (tensor<16xi1>) {
// CHECK: arith.select {{%.*}}, {{%.*}}, {{%.*}} : tensor<16xi1>
// CHECK: }
// CHECK: tensor.expand_shape {{%.*}} {{\[\[}}0, 1]] output_shape [1, 16] : tensor<16xi1> into tensor<1x16xi1>
func.func @select_in_for_region(%cond: i1, %c0: index, %c4: index, %c1: index) -> tensor<1x16xi1> {
  %cst_true = arith.constant true
  %cst_false = arith.constant false
  %empty = tensor.empty() : tensor<1x16xi1>
  %tv = linalg.fill ins(%cst_true : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %fv = linalg.fill ins(%cst_false : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %init = linalg.fill ins(%cst_true : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %init) -> (tensor<1x16xi1>) {
    %res = arith.select %cond, %tv, %fv : tensor<1x16xi1>
    %next = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%res, %acc : tensor<1x16xi1>, tensor<1x16xi1>) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
    scf.yield %next : tensor<1x16xi1>
  }
  return %r : tensor<1x16xi1>
}

// -----

// A select consumed only by func.return has no modeled consumer to bind its
// result to a collapse group. Since arith.select is modeled by the analyzer
// (operands/results share the producers' dim refs), the result still follows
// its group and the return boundary compensates with an expand.
//
// CHECK-LABEL: func.func @select_tail_only
// CHECK: arith.select {{%.*}}, {{%.*}}, {{%.*}} : tensor<16xf32>
// CHECK: tensor.expand_shape {{%.*}} {{\[\[}}0, 1]] output_shape [2, 8] : tensor<16xf32> into tensor<2x8xf32>
func.func @select_tail_only(%cond: i1) -> tensor<2x8xf32> {
  %cst_t = arith.constant 1.0 : f32
  %cst_f = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x8xf32>
  %tv = linalg.fill ins(%cst_t : f32) outs(%empty : tensor<2x8xf32>) -> tensor<2x8xf32>
  %fv = linalg.fill ins(%cst_f : f32) outs(%empty : tensor<2x8xf32>) -> tensor<2x8xf32>
  %res = arith.select %cond, %tv, %fv : tensor<2x8xf32>
  return %res : tensor<2x8xf32>
}

// -----

// Chained selects: the first select's result feeds a second select. Before
// arith.select was modeled by the analyzer, the second select failed
// VerifyCollapsedOperand (its operand had no dim ref), leaving both selects
// with mismatched types; now the whole chain collapses consistently.
//
// CHECK-LABEL: func.func @select_chained
// CHECK: %[[S1:.*]] = arith.select {{%.*}}, {{%.*}}, {{%.*}} : tensor<16xi1>
// CHECK: %[[S2:.*]] = arith.select {{%.*}}, %[[S1]], {{%.*}} : tensor<16xi1>
// CHECK: tensor.expand_shape {{%.*}} {{\[\[}}0, 1]] output_shape [1, 16] : tensor<16xi1> into tensor<1x16xi1>
func.func @select_chained(%cond: i1) -> tensor<1x16xi1> {
  %cst_true = arith.constant true
  %cst_false = arith.constant false
  %empty = tensor.empty() : tensor<1x16xi1>
  %tv = linalg.fill ins(%cst_true : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %fv = linalg.fill ins(%cst_false : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %s1 = arith.select %cond, %tv, %fv : tensor<1x16xi1>
  %s2 = arith.select %cond, %s1, %fv : tensor<1x16xi1>
  %out = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%s2, %tv : tensor<1x16xi1>, tensor<1x16xi1>) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  return %out : tensor<1x16xi1>
}

// -----

// A tensor condition only shares the result's shape (its element type is
// always i1), so a full-type comparison against the result would force a
// bogus reshape on every mask even when nothing collapses
// (e.g. tensor.collapse_shape from tensor<16xi1> to tensor<16xf32>). The
// operand's target type must be derived from its own element type, and an
// operand whose shape already matches is left untouched.
//
// CHECK-LABEL: func.func @select_tensor_cond_dtype_mismatch
// CHECK-NOT: tensor.expand_shape
// CHECK-NOT: tensor.collapse_shape
// CHECK: arith.select {{%.*}}, {{%.*}}, {{%.*}} : tensor<16xi1>, tensor<16xf32>
// CHECK-NOT: tensor.collapse_shape
// CHECK-NOT: tensor.expand_shape
func.func @select_tensor_cond_dtype_mismatch(%mask: tensor<16xi1>, %t: tensor<16xf32>, %f: tensor<16xf32>) -> tensor<16xf32> {
  %sel = arith.select %mask, %t, %f : tensor<16xi1>, tensor<16xf32>
  %empty = tensor.empty() : tensor<16xf32>
  %out = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%sel, %t : tensor<16xf32>, tensor<16xf32>) outs(%empty : tensor<16xf32>) -> tensor<16xf32>
  return %out : tensor<16xf32>
}

// -----

// A select consumed by linalg.reduce/transpose keeps its rank together with
// its operands: the modeled consumer reconnects the dim refs, so no reshape
// compensation may fire around the select. (Before arith.select was modeled,
// the reduce/transpose consumer disconnected the result-side refs while the
// producers collapsed, and the expand branch fabricated an invalid reshape.)
//
// CHECK-LABEL: func.func @select_reduce_consumer_keep_rank
// CHECK-NOT: tensor.expand_shape
// CHECK-NOT: tensor.collapse_shape
// CHECK: arith.select {{%.*}}, {{%.*}}, {{%.*}} : tensor<2x8xf32>
// CHECK: linalg.reduce
// CHECK-NOT: tensor.expand_shape
// CHECK-NOT: tensor.collapse_shape
func.func @select_reduce_consumer_keep_rank(%cond: i1, %t: tensor<2x8xf32>, %f: tensor<2x8xf32>, %init0: tensor<8xf32>) -> tensor<8xf32> {
  %sel = arith.select %cond, %t, %f : tensor<2x8xf32>
  %red = linalg.reduce ins(%sel : tensor<2x8xf32>) outs(%init0 : tensor<8xf32>) dimensions = [0]
    (%in: f32, %init: f32) {
      %add = arith.addf %in, %init : f32
      linalg.yield %add : f32
    }
  return %red : tensor<8xf32>
}

// -----

// Chained selects over function-argument operands: the args are collapsed by
// collapseTensorArg and both selects join the collapsed group, so the whole
// chain stays consistent (skipped by adjustSelectOp) and the return boundary
// compensates once with an expand.
//
// CHECK-LABEL: func.func @select_chain_args_tail
// CHECK: tensor.collapse_shape {{%.*}} {{\[\[}}0, 1]] : tensor<1x16xf32> into tensor<16xf32>
// CHECK: tensor.collapse_shape {{%.*}} {{\[\[}}0, 1]] : tensor<1x16xf32> into tensor<16xf32>
// CHECK: %[[S1:.*]] = arith.select {{%.*}}, {{%.*}}, {{%.*}} : tensor<16xf32>
// CHECK: %[[S2:.*]] = arith.select {{%.*}}, %[[S1]], {{%.*}} : tensor<16xf32>
// CHECK: tensor.expand_shape %[[S2]] {{\[\[}}0, 1]] output_shape [1, 16] : tensor<16xf32> into tensor<1x16xf32>
func.func @select_chain_args_tail(%cond: i1, %t: tensor<1x16xf32>, %f: tensor<1x16xf32>) -> tensor<1x16xf32> {
  %s1 = arith.select %cond, %t, %f : tensor<1x16xf32>
  %s2 = arith.select %cond, %s1, %f : tensor<1x16xf32>
  return %s2 : tensor<1x16xf32>
}
