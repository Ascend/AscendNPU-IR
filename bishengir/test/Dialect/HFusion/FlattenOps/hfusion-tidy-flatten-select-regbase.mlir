// RUN: bishengir-opt %s --hfusion-flatten-ops="flatten-mode=tidy register-based=true" \
// RUN:   -split-input-file | FileCheck %s

// Same arith.select type-synchronization regression as
// hfusion-tidy-flatten-select.mlir, exercised through the register-based
// flattener configuration (the configuration the original crash pipeline
// used). The scalar-mask i1 flattening walk only runs with register-based=true,
// so the select/type interplay differs from the default tidy mode.

// CHECK-LABEL: func.func @select_regbase_follows_collapse_group
// CHECK: arith.select {{%.*}}, {{%.*}}, {{%.*}} : tensor<16xi1>
// CHECK: tensor.expand_shape {{%.*}} {{\[\[}}0, 1]] output_shape [1, 16] : tensor<16xi1> into tensor<1x16xi1>
func.func @select_regbase_follows_collapse_group(%cond: i1) -> tensor<1x16xi1> {
  %cst_true = arith.constant true
  %cst_false = arith.constant false
  %empty = tensor.empty() : tensor<1x16xi1>
  %tv = linalg.fill ins(%cst_true : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %fv = linalg.fill ins(%cst_false : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %res = arith.select %cond, %tv, %fv : tensor<1x16xi1>
  %other = linalg.fill ins(%cst_true : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %out = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%res, %other : tensor<1x16xi1>, tensor<1x16xi1>) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  return %out : tensor<1x16xi1>
}

// -----

// Negative case: when the select's collapse group is disconnected (here by the
// while-loop rank-preservation walk), the select and its operands keep their
// rank together and adjustSelectOp must leave the IR untouched — in
// particular it must not insert reshapes or change the result type.
//
// CHECK-LABEL: func.func @select_while_keep_rank
// CHECK-NOT: tensor.expand_shape
// CHECK-NOT: tensor.collapse_shape
// CHECK: arith.select {{%.*}}, {{%.*}}, {{%.*}} : tensor<1x16xi1>
// CHECK-NOT: tensor.expand_shape
// CHECK-NOT: tensor.collapse_shape
// CHECK: scf.while
// CHECK-NOT: tensor.expand_shape
// CHECK-NOT: tensor.collapse_shape
func.func @select_while_keep_rank(%cond: i1) -> tensor<1x16xi1> {
  %cst_true = arith.constant true
  %cst_false = arith.constant false
  %empty = tensor.empty() : tensor<1x16xi1>
  %tv = linalg.fill ins(%cst_true : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %fv = linalg.fill ins(%cst_false : i1) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %res = arith.select %cond, %tv, %fv : tensor<1x16xi1>
  %used = linalg.elemwise_binary {fun = #linalg.binary_fn<max_signed>} ins(%res, %tv : tensor<1x16xi1>, tensor<1x16xi1>) outs(%empty : tensor<1x16xi1>) -> tensor<1x16xi1>
  %w0 = scf.while (%a = %used) : (tensor<1x16xi1>) -> (tensor<1x16xi1>) {
    scf.condition(%cond) %a : tensor<1x16xi1>
  } do {
  ^bb0(%a: tensor<1x16xi1>):
    scf.yield %a : tensor<1x16xi1>
  }
  return %w0 : tensor<1x16xi1>
}
