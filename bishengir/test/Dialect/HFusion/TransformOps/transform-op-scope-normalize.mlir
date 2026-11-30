// RUN: bishengir-opt -transform-interpreter --verify-diagnostics --split-input-file %s | FileCheck %s

// A tensor.empty whose dynamic size is already defined before the scope is
// extracted out of it, so outlining forwards it instead of allocating inside.
// CHECK-LABEL: func.func @hoist_empty_with_outer_size
// CHECK:         %[[SIZE:.*]] = arith.constant 4 : index
// CHECK:         %[[EMPTY:.*]] = tensor.empty(%[[SIZE]]) : tensor<?xf32>
// CHECK:         %[[SCOPE:.*]] = scope.scope
// CHECK-NOT:       tensor.empty
// CHECK:           scope.return %[[EMPTY]] : tensor<?xf32>
// CHECK:         } {no_inline}
// CHECK:         return %[[SCOPE]] : tensor<?xf32>
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["scope.scope"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.scope.normalize %0 : !transform.any_op
    transform.yield
  }

  func.func @hoist_empty_with_outer_size() -> tensor<?xf32> {
    %c4 = arith.constant 4 : index
    %0 = scope.scope : () -> (tensor<?xf32>) {
      %1 = tensor.empty(%c4) : tensor<?xf32>
      scope.return %1 : tensor<?xf32>
    } {no_inline}
    return %0 : tensor<?xf32>
  }
}

// -----

// A tensor.empty whose dynamic size is computed inside the scope cannot be
// moved before it. The op warns and leaves the empty in place instead of
// hoisting it.
// CHECK-LABEL: func.func @keep_empty_with_inner_size
// CHECK:         scope.scope
// CHECK:           %[[SIZE:.*]] = arith.constant 4 : index
// CHECK:           %[[EMPTY:.*]] = tensor.empty(%[[SIZE]]) : tensor<?xf32>
// CHECK:           scope.return %[[EMPTY]] : tensor<?xf32>
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["scope.scope"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.scope.normalize %0 : !transform.any_op
    transform.yield
  }

  func.func @keep_empty_with_inner_size() -> tensor<?xf32> {
    %0 = scope.scope : () -> (tensor<?xf32>) {
      %c4 = arith.constant 4 : index
      // expected-warning @+1 {{dynamic size of tensor.empty is defined inside the scope}}
      %1 = tensor.empty(%c4) : tensor<?xf32>
      scope.return %1 : tensor<?xf32>
    } {no_inline}
    return %0 : tensor<?xf32>
  }
}

// -----

// A dominating tensor.empty is only reused when its dynamic sizes are the exact
// same SSA values. Two tensor.empty ops can share the same result type
// (tensor<?xf32>) while producing buffers of different dynamic extent, so
// reusing the wrong one would silently change the scope result. The empty
// inside the scope must be cloned with its own size instead.
// CHECK-LABEL: func.func @do_not_reuse_empty_with_different_dynamic_size
// CHECK:         %[[SIZE_A:.*]] = arith.constant 4 : index
// CHECK:         %[[SIZE_B:.*]] = arith.constant 8 : index
// CHECK:         %[[EMPTY_A:.*]] = tensor.empty(%[[SIZE_A]]) : tensor<?xf32>
// CHECK:         %[[EMPTY_B:.*]] = tensor.empty(%[[SIZE_B]]) : tensor<?xf32>
// CHECK:         %[[SCOPE:.*]] = scope.scope
// CHECK-NOT:       tensor.empty
// CHECK:           scope.return %[[EMPTY_B]] : tensor<?xf32>
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["scope.scope"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.scope.normalize %0 : !transform.any_op
    transform.yield
  }

  func.func @do_not_reuse_empty_with_different_dynamic_size() -> tensor<?xf32> {
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %a = tensor.empty(%c4) : tensor<?xf32>
    %0 = scope.scope : () -> (tensor<?xf32>) {
      %b = tensor.empty(%c8) : tensor<?xf32>
      scope.return %b : tensor<?xf32>
    } {no_inline}
    return %0 : tensor<?xf32>
  }
}

// -----

// The positive counterpart: a dominating tensor.empty with the very same
// dynamic-size SSA value is equivalent and is reused instead of being cloned, so
// the scope returns the existing empty.
// CHECK-LABEL: func.func @reuse_empty_with_same_dynamic_size
// CHECK:         %[[SIZE:.*]] = arith.constant 4 : index
// CHECK:         %[[EMPTY:.*]] = tensor.empty(%[[SIZE]]) : tensor<?xf32>
// CHECK:         %[[SCOPE:.*]] = scope.scope
// CHECK-NOT:       tensor.empty
// CHECK:           scope.return %[[EMPTY]] : tensor<?xf32>
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["scope.scope"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.scope.normalize %0 : !transform.any_op
    transform.yield
  }

  func.func @reuse_empty_with_same_dynamic_size() -> tensor<?xf32> {
    %c4 = arith.constant 4 : index
    %a = tensor.empty(%c4) : tensor<?xf32>
    %0 = scope.scope : () -> (tensor<?xf32>) {
      %b = tensor.empty(%c4) : tensor<?xf32>
      scope.return %b : tensor<?xf32>
    } {no_inline}
    return %0 : tensor<?xf32>
  }
}

// -----

// Static-shape empties have no operands, so a dominating one is equivalent and
// is reused.
// CHECK-LABEL: func.func @reuse_static_shape_empty
// CHECK:         %[[EMPTY:.*]] = tensor.empty() : tensor<4xf32>
// CHECK:         %[[SCOPE:.*]] = scope.scope
// CHECK-NOT:       tensor.empty
// CHECK:           scope.return %[[EMPTY]] : tensor<4xf32>
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["scope.scope"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.scope.normalize %0 : !transform.any_op
    transform.yield
  }

  func.func @reuse_static_shape_empty() -> tensor<4xf32> {
    %a = tensor.empty() : tensor<4xf32>
    %0 = scope.scope : () -> (tensor<4xf32>) {
      %b = tensor.empty() : tensor<4xf32>
      scope.return %b : tensor<4xf32>
    } {no_inline}
    return %0 : tensor<4xf32>
  }
}

// -----

// Equivalence also requires the result types to match, so a dynamic empty
// outside the scope and a static empty inside it are never conflated even when
// the dynamic extent happens to be the same constant. The static empty is
// cloned before the scope.
// CHECK-LABEL: func.func @do_not_reuse_dynamic_for_static
// CHECK:         %[[DYN:.*]] = tensor.empty(%[[SIZE:.*]]) : tensor<?xf32>
// CHECK:         %[[STATIC:.*]] = tensor.empty() : tensor<4xf32>
// CHECK:         %[[SCOPE:.*]] = scope.scope
// CHECK:           scope.return %[[STATIC]] : tensor<4xf32>
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["scope.scope"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.scope.normalize %0 : !transform.any_op
    transform.yield
  }

  func.func @do_not_reuse_dynamic_for_static(%size: index) -> tensor<4xf32> {
    %dyn = tensor.empty(%size) : tensor<?xf32>
    %0 = scope.scope : () -> (tensor<4xf32>) {
      %static = tensor.empty() : tensor<4xf32>
      scope.return %static : tensor<4xf32>
    } {no_inline}
    return %0 : tensor<4xf32>
  }
}

// -----

// The reverse of the previous case: a static empty outside the scope is not
// reused for a dynamic empty inside it, because the result types differ. The
// dynamic empty is cloned before the scope.
// CHECK-LABEL: func.func @do_not_reuse_static_for_dynamic
// CHECK:         %[[STATIC:.*]] = tensor.empty() : tensor<4xf32>
// CHECK:         %[[DYN:.*]] = tensor.empty(%[[SIZE:.*]]) : tensor<?xf32>
// CHECK:         %[[SCOPE:.*]] = scope.scope
// CHECK:           scope.return %[[DYN]] : tensor<?xf32>
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["scope.scope"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.scope.normalize %0 : !transform.any_op
    transform.yield
  }

  func.func @do_not_reuse_static_for_dynamic(%size: index) -> tensor<?xf32> {
    %static = tensor.empty() : tensor<4xf32>
    %0 = scope.scope : () -> (tensor<?xf32>) {
      %dyn = tensor.empty(%size) : tensor<?xf32>
      scope.return %dyn : tensor<?xf32>
    } {no_inline}
    return %0 : tensor<?xf32>
  }
}

// -----

// Only empties inside the target scope are normalized. Empties that live
// entirely outside it are left untouched, even when they are mutually
// equivalent.
// CHECK-LABEL: func.func @ignores_empties_outside_scope
// CHECK:         %[[E1:.*]] = tensor.empty(%[[SIZE_A:.*]]) : tensor<?xf32>
// CHECK:         %[[E2:.*]] = tensor.empty(%[[SIZE_B:.*]]) : tensor<?xf32>
// CHECK:         scope.scope : () -> ()
// CHECK:           scope.return
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
    %0 = transform.structured.match ops{["scope.scope"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.scope.normalize %0 : !transform.any_op
    transform.yield
  }

  func.func @ignores_empties_outside_scope(%sizeA: index, %sizeB: index) {
    %e1 = tensor.empty(%sizeA) : tensor<?xf32>
    %e2 = tensor.empty(%sizeB) : tensor<?xf32>
    scope.scope : () -> () {
      scope.return
    } {no_inline}
    return
  }
}
