// RUN: bishengir-opt %s -insert-loop-init-copies="analysis-heuristic=top-down allow-return-allocs-from-loops bufferize-function-boundaries" -hivm-decompose-alloc-tensor-copy \
// RUN:     -split-input-file | FileCheck %s --check-prefix=CHECK-INIT
// RUN: bishengir-opt %s -insert-loop-init-copies="analysis-heuristic=top-down allow-return-allocs-from-loops bufferize-function-boundaries" -hivm-decompose-alloc-tensor-copy \
// RUN:     -tensor-copy-insertion="allow-return-allocs-from-loops bufferize-function-boundaries analysis-heuristic=top-down" -hivm-decompose-alloc-tensor-copy \
// RUN:     -split-input-file | FileCheck %s --check-prefix=CHECK-SINGLE
// RUN: bishengir-opt %s -insert-loop-init-copies="analysis-heuristic=top-down allow-return-allocs-from-loops bufferize-function-boundaries" -hivm-decompose-alloc-tensor-copy \
// RUN:     -tensor-copy-insertion="analysis-heuristic=top-down allow-return-allocs-from-loops bufferize-function-boundaries" -hivm-decompose-alloc-tensor-copy \
// RUN:     -tensor-copy-insertion="allow-return-allocs-from-loops bufferize-function-boundaries analysis-heuristic=top-down" -hivm-decompose-alloc-tensor-copy \
// RUN:     -split-input-file | FileCheck %s --check-prefix=CHECK-DOUBLE

// The second copy insertion should leave the same number of copies per function.

// CHECK-INIT-LABEL: func.func @test_not_copy_in_scf_whileOp(

// CHECK-SINGLE-LABEL: func.func @test_not_copy_in_scf_whileOp(
// CHECK-SINGLE: scf.while (%[[BEFORE:[^ ]+]] =
// CHECK-SINGLE: scf.condition(%{{.*}}) %[[BEFORE]] : tensor<16xf32>
// CHECK-SINGLE: } do {
// CHECK-SINGLE-NOT: hivm.hir.copy
// CHECK-SINGLE: %[[SUM:.*]] = hivm.hir.vadd
// CHECK-SINGLE-NEXT: scf.yield %[[SUM]] : tensor<16xf32>

// CHECK-DOUBLE-LABEL: func.func @test_not_copy_in_scf_whileOp(
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_not_copy_in_scf_whileOp(%arg0: i32) -> tensor<16xf32> {
  %cst = arith.constant 0.0 : f32
  %cst_0 = arith.constant 1.0 : f32
  %cst_1 = arith.constant 100 : i32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  %2 = scf.while (%arg1 = %1) : (tensor<16xf32>) -> tensor<16xf32> {
    %3 = arith.cmpi eq, %arg0, %cst_1 : i32
    scf.condition(%3) %arg1 : tensor<16xf32>
  } do {
  ^bb0(%arg2: tensor<16xf32>):
    %4 = tensor.empty() : tensor<16xf32>
    %5 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%4 : tensor<16xf32>) -> tensor<16xf32>
    %6 = tensor.empty() : tensor<16xf32>
    %7 = hivm.hir.vadd ins(%arg2, %5 : tensor<16xf32>, tensor<16xf32>) outs(%6 : tensor<16xf32>) -> tensor<16xf32>
    scf.yield %7 : tensor<16xf32>
  }
  return %2 : tensor<16xf32>
}

// -----

// CHECK-INIT-LABEL: func.func @test_copy_in_scf_whileOp(

// CHECK-SINGLE-LABEL: func.func @test_copy_in_scf_whileOp(
// CHECK-SINGLE: scf.while (%[[BEFORE:[^ ]+]] =
// CHECK-SINGLE: scf.condition(%{{.*}}) %[[BEFORE]] : tensor<16xf32>
// CHECK-SINGLE: %[[SUM:.*]] = hivm.hir.vadd
// CHECK-SINGLE-NEXT: hivm.hir.debug
// CHECK-SINGLE-NEXT: %[[ALLOC:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
// CHECK-SINGLE-NEXT: %[[COPY:.*]] = hivm.hir.copy ins(%[[SUM]] : tensor<16xf32>) outs(%[[ALLOC]] : tensor<16xf32>)
// CHECK-SINGLE-NEXT: scf.yield %[[COPY]] : tensor<16xf32>

// CHECK-DOUBLE-LABEL: func.func @test_copy_in_scf_whileOp(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_copy_in_scf_whileOp(%arg0: i32) -> tensor<16xf32> {
  %cst = arith.constant 0.0 : f32
  %cst_0 = arith.constant 1.0 : f32
  %cst_1 = arith.constant 100 : i32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  %2 = scf.while (%arg1 = %1) : (tensor<16xf32>) -> tensor<16xf32> {
    %3 = arith.cmpi eq, %arg0, %cst_1 : i32
    scf.condition(%3) %arg1 : tensor<16xf32>
  } do {
  ^bb0(%arg2: tensor<16xf32>):
    %4 = tensor.empty() : tensor<16xf32>
    %5 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%4 : tensor<16xf32>) -> tensor<16xf32>
    %6 = tensor.empty() : tensor<16xf32>
    %7 = hivm.hir.vadd ins(%arg2, %5 : tensor<16xf32>, tensor<16xf32>) outs(%6 : tensor<16xf32>) -> tensor<16xf32>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg3 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg2 : tensor<16xf32>
    scf.yield %7 : tensor<16xf32>
  }
  return %2 : tensor<16xf32>
}

// -----

// The while condition still forwards the init. The after region copies the
// tensor defined outside the loop.
// CHECK-INIT-LABEL: func.func @while_yield_other(

// CHECK-SINGLE-LABEL: func.func @while_yield_other(
// CHECK-SINGLE: %[[BUF0:.*]] = hivm.hir.vbrc ins(%{{[^ ]+}} : f32) {{.*}} -> tensor<16xf32>
// CHECK-SINGLE: %[[BUF1:.*]] = hivm.hir.vbrc ins(%{{[^ ]+}} : f32) {{.*}} -> tensor<16xf32>
// CHECK-SINGLE-NEXT: {{.*}}scf.while (%[[CARRIED:[^ ]+]] = %[[BUF0]],
// CHECK-SINGLE-NEXT: scf.condition(%{{.*}}) %[[CARRIED]]
// CHECK-SINGLE: ^bb0(
// CHECK-SINGLE-NEXT: %[[ALLOC:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
// CHECK-SINGLE-NEXT: %[[COPY:.*]] = hivm.hir.copy ins(%[[BUF1]] : tensor<16xf32>) outs(%[[ALLOC]] : tensor<16xf32>)
// CHECK-SINGLE-NEXT: scf.yield %[[COPY]], %false

// CHECK-DOUBLE-LABEL: func.func @while_yield_other(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @while_yield_other() -> tensor<16xf32> {
  %cst = arith.constant true
  %cst_0 = arith.constant false
  %cst_1 = arith.constant 0.0 : f32
  %cst_2 = arith.constant 1.0 : f32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = hivm.hir.vbrc ins(%cst_1 : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  %2 = tensor.empty() : tensor<16xf32>
  %3 = hivm.hir.vbrc ins(%cst_2 : f32) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
  %4 = scf.while (%arg0 = %1, %arg1 = %cst) : (tensor<16xf32>, i1) -> tensor<16xf32> {
    scf.condition(%arg1) %arg0 : tensor<16xf32>
  } do {
  ^bb0(%arg2: tensor<16xf32>):
    scf.yield %3, %cst_0 : tensor<16xf32>, i1
  }
  return %4 : tensor<16xf32>
}

// -----

// The nested for updates the loop-carried tensor, while the else branch
// captures the original init.
// CHECK-INIT-LABEL: func.func @while_init_captured_in_if(
// CHECK-INIT: %[[ZERO:.*]] = hivm.hir.vbrc
// CHECK-INIT-NEXT: %[[ALLOC:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
// CHECK-INIT-NEXT: %[[INIT_COPY:.*]] = hivm.hir.copy ins(%[[ZERO]] : tensor<16xf32>) outs(%[[ALLOC]] : tensor<16xf32>)
// CHECK-INIT-NEXT: {{.*}}scf.while ({{[^,]+}}, %{{[^ ]+}} = %[[INIT_COPY]])
// CHECK-INIT: } else {
// CHECK-INIT-NEXT: scf.yield %[[ZERO]] : tensor<16xf32>

// CHECK-SINGLE-LABEL: func.func @while_init_captured_in_if(
// CHECK-SINGLE: %[[ZERO:.*]] = hivm.hir.vbrc
// CHECK-SINGLE-NEXT: %[[ALLOC:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
// CHECK-SINGLE-NEXT: %[[INIT_COPY:.*]] = hivm.hir.copy ins(%[[ZERO]] : tensor<16xf32>) outs(%[[ALLOC]] : tensor<16xf32>)
// CHECK-SINGLE-NEXT: {{.*}}scf.while ({{[^,]+}}, %{{[^ ]+}} = %[[INIT_COPY]])
// CHECK-SINGLE: } else {
// CHECK-SINGLE-NEXT: %[[ELSE_ALLOC:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
// CHECK-SINGLE-NEXT: %[[ELSE_COPY:.*]] = hivm.hir.copy ins(%[[ZERO]] : tensor<16xf32>) outs(%[[ELSE_ALLOC]] : tensor<16xf32>)
// CHECK-SINGLE-NEXT: scf.yield %[[ELSE_COPY]] : tensor<16xf32>

// CHECK-DOUBLE-LABEL: func.func @while_init_captured_in_if(
// CHECK-DOUBLE-COUNT-2: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @while_init_captured_in_if(%arg0: i1, %arg1: index) -> tensor<16xf32> {
  %cst = arith.constant false
  %cst_0 = arith.constant 0 : index
  %cst_1 = arith.constant 1 : index
  %cst_2 = arith.constant 0.0 : f32
  %cst_3 = arith.constant 1.0 : f32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = hivm.hir.vbrc ins(%cst_2 : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  %2 = scf.while (%arg2 = %arg0, %arg3 = %1) : (i1, tensor<16xf32>) -> tensor<16xf32> {
    scf.condition(%arg2) %arg3 : tensor<16xf32>
  } do {
  ^bb0(%arg4: tensor<16xf32>):
    %3 = scf.for %arg5 = %cst_0 to %arg1 step %cst_1 iter_args(%arg6 = %arg4) -> (tensor<16xf32>) {
      %4 = arith.cmpi eq, %arg5, %cst_0 : index
      %5 = scf.if %4 -> tensor<16xf32> {
        %6 = tensor.empty() : tensor<16xf32>
        %7 = hivm.hir.vbrc ins(%cst_3 : f32) outs(%6 : tensor<16xf32>) -> tensor<16xf32>
        scf.yield %7 : tensor<16xf32>
      } else {
        scf.yield %1 : tensor<16xf32>
      }
      %8 = tensor.empty() : tensor<16xf32>
      %9 = hivm.hir.vadd ins(%arg6, %5 : tensor<16xf32>, tensor<16xf32>) outs(%8 : tensor<16xf32>) -> tensor<16xf32>
      scf.yield %9 : tensor<16xf32>
    }
    scf.yield %cst, %3 : i1, tensor<16xf32>
  }
  return %2 : tensor<16xf32>
}

// -----

// Forward the two before arguments in reverse order and update both tensors
// in the after region.
// CHECK-INIT-LABEL: func.func @while_condition_swapped_args(

// CHECK-SINGLE-LABEL: func.func @while_condition_swapped_args(
// CHECK-SINGLE: scf.while (%[[BEFORE0:[^ ]+]] = {{.*}}, %[[BEFORE1:[^ ]+]] = {{.*}})
// CHECK-SINGLE-NEXT: scf.condition(%{{.*}}) %[[BEFORE1]], %[[BEFORE0]] : tensor<32xf32>, tensor<16xf32>
// CHECK-SINGLE: ^bb0(%[[AFTER0:[^ :]+]]: tensor<32xf32>, %[[AFTER1:[^ :]+]]: tensor<16xf32>):
// CHECK-SINGLE: %[[NEXT0:.*]] = hivm.hir.vadd ins(%[[AFTER0]], %[[AFTER0]]
// CHECK-SINGLE: %[[NEXT1:.*]] = hivm.hir.vadd ins(%[[AFTER1]], %[[AFTER1]]
// CHECK-SINGLE-NEXT: scf.yield %[[NEXT1]], %[[NEXT0]] : tensor<16xf32>, tensor<32xf32>

// CHECK-DOUBLE-LABEL: func.func @while_condition_swapped_args(
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @while_condition_swapped_args(%arg0: i1) -> (tensor<32xf32>, tensor<16xf32>) {
  %cst = arith.constant 1.0 : f32
  %cst_0 = arith.constant 2.0 : f32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = tensor.empty() : tensor<32xf32>
  %2 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  %3 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%1 : tensor<32xf32>) -> tensor<32xf32>
  %4:2 = scf.while (%5 = %2, %arg1 = %3) : (tensor<16xf32>, tensor<32xf32>) -> (tensor<32xf32>, tensor<16xf32>) {
    scf.condition(%arg0) %arg1, %5 : tensor<32xf32>, tensor<16xf32>
  } do {
  ^bb0(%arg2: tensor<32xf32>, %arg3: tensor<16xf32>):
    %6 = tensor.empty() : tensor<32xf32>
    %7 = hivm.hir.vadd ins(%arg2, %arg2 : tensor<32xf32>, tensor<32xf32>) outs(%6 : tensor<32xf32>) -> tensor<32xf32>
    %8 = tensor.empty() : tensor<16xf32>
    %9 = hivm.hir.vadd ins(%arg3, %arg3 : tensor<16xf32>, tensor<16xf32>) outs(%8 : tensor<16xf32>) -> tensor<16xf32>
    scf.yield %9, %7 : tensor<16xf32>, tensor<32xf32>
  }
  return %4#0, %4#1 : tensor<32xf32>, tensor<16xf32>
}

// -----

// The before region updates both tensors and the after region forwards them
// in the same order.
// CHECK-INIT-LABEL: func.func @while_condition_updates_args(

// CHECK-SINGLE-LABEL: func.func @while_condition_updates_args(
// CHECK-SINGLE: scf.while (%[[BEFORE0:[^ ]+]] = {{.*}}, %[[BEFORE1:[^ ]+]] = {{.*}})
// CHECK-SINGLE: %[[NEXT0:.*]] = hivm.hir.vadd ins(%[[BEFORE0]], %[[BEFORE0]]
// CHECK-SINGLE: %[[NEXT1:.*]] = hivm.hir.vadd ins(%[[BEFORE1]], %[[BEFORE1]]
// CHECK-SINGLE-NEXT: scf.condition(%{{.*}}) %[[NEXT0]], %[[NEXT1]] : tensor<16xf32>, tensor<32xf32>
// CHECK-SINGLE: ^bb0(%[[AFTER0:[^ :]+]]: tensor<16xf32>, %[[AFTER1:[^ :]+]]: tensor<32xf32>):
// CHECK-SINGLE-NEXT: %[[ALLOC0:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
// CHECK-SINGLE-NEXT: %[[COPY0:.*]] = hivm.hir.copy ins(%[[AFTER0]] : tensor<16xf32>) outs(%[[ALLOC0]] : tensor<16xf32>)
// CHECK-SINGLE-NEXT: %[[ALLOC1:.*]] = bufferization.alloc_tensor() : tensor<32xf32>
// CHECK-SINGLE-NEXT: %[[COPY1:.*]] = hivm.hir.copy ins(%[[AFTER1]] : tensor<32xf32>) outs(%[[ALLOC1]] : tensor<32xf32>)
// CHECK-SINGLE-NEXT: scf.yield %[[COPY0]], %[[COPY1]] : tensor<16xf32>, tensor<32xf32>

// CHECK-DOUBLE-LABEL: func.func @while_condition_updates_args(
// CHECK-DOUBLE-COUNT-2: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @while_condition_updates_args(%arg0: i1) -> (tensor<16xf32>, tensor<32xf32>) {
  %cst = arith.constant 1.0 : f32
  %cst_0 = arith.constant 2.0 : f32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = tensor.empty() : tensor<32xf32>
  %2 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  %3 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%1 : tensor<32xf32>) -> tensor<32xf32>
  %4:2 = scf.while (%5 = %2, %arg1 = %3)
      : (tensor<16xf32>, tensor<32xf32>) -> (tensor<16xf32>, tensor<32xf32>) {
    %6 = tensor.empty() : tensor<16xf32>
    %7 = hivm.hir.vadd ins(%5, %5 : tensor<16xf32>, tensor<16xf32>)
        outs(%6 : tensor<16xf32>) -> tensor<16xf32>
    %8 = tensor.empty() : tensor<32xf32>
    %9 = hivm.hir.vadd ins(%arg1, %arg1 : tensor<32xf32>, tensor<32xf32>)
        outs(%8 : tensor<32xf32>) -> tensor<32xf32>
    scf.condition(%arg0) %7, %9 : tensor<16xf32>, tensor<32xf32>
  } do {
  ^bb0(%arg2: tensor<16xf32>, %arg3: tensor<32xf32>):
    scf.yield %arg2, %arg3 : tensor<16xf32>, tensor<32xf32>
  }
  return %4#0, %4#1 : tensor<16xf32>, tensor<32xf32>
}

// -----

// The before region updates one tensor and forwards it in the second slot.
// Only that tensor needs a copy when it is yielded back to the first slot.
// CHECK-INIT-LABEL: func.func @while_condition_swaps_one_updated_arg(

// CHECK-SINGLE-LABEL: func.func @while_condition_swaps_one_updated_arg(
// CHECK-SINGLE: scf.while (%[[LHS:[^ ]+]] = {{[^,]+}}, %[[RHS:[^ ]+]] = {{[^)]+}})
// CHECK-SINGLE: %[[NEXT:[^ ]+]] = hivm.hir.vadd ins(%[[LHS]], %[[LHS]]
// CHECK-SINGLE-NEXT: scf.condition(%{{.*}}) %[[RHS]], %[[NEXT]] : tensor<16xf32>, tensor<16xf32>
// CHECK-SINGLE: ^bb0(%[[AFTER_RHS:[^ :]+]]: tensor<16xf32>, %[[AFTER_NEXT:[^ :]+]]: tensor<16xf32>):
// CHECK-SINGLE: %[[UPDATED:[^ ]+]] = hivm.hir.vadd ins(%[[AFTER_RHS]], %[[AFTER_RHS]]
// CHECK-SINGLE-NEXT: %[[ALLOC:[^ ]+]] = bufferization.alloc_tensor() : tensor<16xf32>
// CHECK-SINGLE-NEXT: %[[COPY:[^ ]+]] = hivm.hir.copy ins(%[[AFTER_NEXT]] : tensor<16xf32>) outs(%[[ALLOC]] : tensor<16xf32>)
// CHECK-SINGLE-NEXT: scf.yield %[[COPY]], %[[UPDATED]] : tensor<16xf32>, tensor<16xf32>

// CHECK-DOUBLE-LABEL: func.func @while_condition_swaps_one_updated_arg(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @while_condition_swaps_one_updated_arg(%arg0: i1) -> (tensor<16xf32>, tensor<16xf32>) {
  %cst = arith.constant 1.0 : f32
  %cst_0 = arith.constant 2.0 : f32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = tensor.empty() : tensor<16xf32>
  %2 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  %3 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%1 : tensor<16xf32>) -> tensor<16xf32>
  %4:2 = scf.while (%5 = %2, %arg1 = %3)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
    %6 = tensor.empty() : tensor<16xf32>
    %7 = hivm.hir.vadd ins(%5, %5 : tensor<16xf32>, tensor<16xf32>) outs(%6 : tensor<16xf32>) -> tensor<16xf32>
    scf.condition(%arg0) %arg1, %7 : tensor<16xf32>, tensor<16xf32>
  } do {
  ^bb0(%arg2: tensor<16xf32>, %arg3: tensor<16xf32>):
    %8 = tensor.empty() : tensor<16xf32>
    %9 = hivm.hir.vadd ins(%arg2, %arg2 : tensor<16xf32>, tensor<16xf32>) outs(%8 : tensor<16xf32>) -> tensor<16xf32>
    scf.yield %arg3, %9 : tensor<16xf32>, tensor<16xf32>
  }
  return %4#0, %4#1 : tensor<16xf32>, tensor<16xf32>
}

// -----

// The scalar is carried only through the before region. The condition
// forwards the tensor arguments in reverse order.
// CHECK-INIT-LABEL: func.func @while_condition_drops_scalar_and_reorders_tensors(

// CHECK-SINGLE-LABEL: func.func @while_condition_drops_scalar_and_reorders_tensors(
// CHECK-SINGLE: scf.while (%[[GUARD:[^ ]+]] = {{[^,]+}}, %[[NARROW:[^ ]+]] = {{[^,]+}}, %[[WIDE:[^ ]+]] = {{[^)]+}})
// CHECK-SINGLE-NEXT: %[[CONTINUE:[^ ]+]] = arith.andi %[[GUARD]],
// CHECK-SINGLE-NEXT: scf.condition(%[[CONTINUE]]) %[[WIDE]], %[[NARROW]] : tensor<32xf32>, tensor<16xf32>
// CHECK-SINGLE: ^bb0(%[[AFTER_WIDE:[^ :]+]]: tensor<32xf32>, %[[AFTER_NARROW:[^ :]+]]: tensor<16xf32>):
// CHECK-SINGLE: %[[NEXT:[^ ]+]] = hivm.hir.vadd ins(%[[AFTER_WIDE]], %[[AFTER_WIDE]]
// CHECK-SINGLE-NEXT: scf.yield %false, %[[AFTER_NARROW]], %[[NEXT]] : i1, tensor<16xf32>, tensor<32xf32>

// CHECK-DOUBLE-LABEL: func.func @while_condition_drops_scalar_and_reorders_tensors(
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @while_condition_drops_scalar_and_reorders_tensors(%arg0: i1) -> (tensor<32xf32>, tensor<16xf32>) {
  %cst = arith.constant 1.0 : f32
  %cst_0 = arith.constant 2.0 : f32
  %cst_1 = arith.constant true
  %cst_2 = arith.constant false
  %0 = tensor.empty() : tensor<16xf32>
  %1 = tensor.empty() : tensor<32xf32>
  %2 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  %3 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%1 : tensor<32xf32>) -> tensor<32xf32>
  %4:2 = scf.while (%5 = %cst_1, %arg1 = %2, %arg2 = %3)
      : (i1, tensor<16xf32>, tensor<32xf32>) -> (tensor<32xf32>, tensor<16xf32>) {
    %6 = arith.andi %5, %arg0 : i1
    scf.condition(%6) %arg2, %arg1 : tensor<32xf32>, tensor<16xf32>
  } do {
  ^bb0(%arg3: tensor<32xf32>, %arg4: tensor<16xf32>):
    %7 = tensor.empty() : tensor<32xf32>
    %8 = hivm.hir.vadd ins(%arg3, %arg3 : tensor<32xf32>, tensor<32xf32>) outs(%7 : tensor<32xf32>) -> tensor<32xf32>
    scf.yield %cst_2, %arg4, %8 : i1, tensor<16xf32>, tensor<32xf32>
  }
  return %4#0, %4#1 : tensor<32xf32>, tensor<16xf32>
}

// -----

// Each iteration inserts a shrinking prefix into the same loop-external
// tensor. The untouched suffix must retain its original contents.
// CHECK-INIT-LABEL: func.func @copy_in_while_after(

// CHECK-SINGLE-LABEL: func.func @copy_in_while_after(
// CHECK-SINGLE: %[[INIT:[^ ]+]] = hivm.hir.vbrc
// CHECK-SINGLE: } do {
// CHECK-SINGLE: %[[COPY:[^ ]+]] = hivm.hir.copy ins(%[[INIT]] : tensor<4xf32>)
// CHECK-SINGLE-NEXT: %[[UPDATED:[^ ]+]] = tensor.insert_slice {{.*}} into %[[COPY]][0]
// CHECK-SINGLE-NEXT: vector.transfer_read %[[UPDATED]]

// CHECK-DOUBLE-LABEL: func.func @copy_in_while_after(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @copy_in_while_after() -> vector<1xf32> {
  %cst = arith.constant 0 : index
  %cst_0 = arith.constant 1 : index
  %cst_1 = arith.constant 3 : index
  %cst_2 = arith.constant 4 : index
  %cst_3 = arith.constant 0.0 : f32
  %cst_4 = arith.constant 1.0 : f32
  %0 = tensor.empty() : tensor<4xf32>
  %1 = hivm.hir.vbrc ins(%cst_3 : f32) outs(%0 : tensor<4xf32>) -> tensor<4xf32>
  %2 = tensor.empty() : tensor<4xf32>
  %3 = hivm.hir.vbrc ins(%cst_4 : f32) outs(%2 : tensor<4xf32>) -> tensor<4xf32>
  %cst_5 = arith.constant dense<0.0> : vector<1xf32>
  %4:2 = scf.while (%5 = %cst_2, %arg0 = %cst_5) : (index, vector<1xf32>) -> (index, vector<1xf32>) {
    %6 = arith.cmpi sgt, %5, %cst : index
    scf.condition(%6) %5, %arg0 : index, vector<1xf32>
  } do {
  ^bb0(%arg1: index, %arg2: vector<1xf32>):
    %7 = tensor.extract_slice %3[0] [%arg1] [1] : tensor<4xf32> to tensor<?xf32>
    %8 = tensor.insert_slice %7 into %1[0] [%arg1] [1] : tensor<?xf32> into tensor<4xf32>
    %9 = vector.transfer_read %8[%cst_1], %cst_3 {in_bounds = [true]} : tensor<4xf32>, vector<1xf32>
    %10 = arith.addf %arg2, %9 : vector<1xf32>
    %11 = arith.subi %arg1, %cst_0 : index
    scf.yield %11, %10 : index, vector<1xf32>
  }
  return %4#1 : vector<1xf32>
}

// -----

// The before region also executes repeatedly, including the exit test.
// CHECK-INIT-LABEL: func.func @copy_in_while_before(

// CHECK-SINGLE-LABEL: func.func @copy_in_while_before(
// CHECK-SINGLE: %[[INIT:[^ ]+]] = hivm.hir.vbrc
// CHECK-SINGLE: scf.while
// CHECK-SINGLE: %[[COPY:[^ ]+]] = hivm.hir.copy ins(%[[INIT]] : tensor<4xf32>)
// CHECK-SINGLE-NEXT: %[[UPDATED:[^ ]+]] = tensor.insert_slice {{.*}} into %[[COPY]][0]
// CHECK-SINGLE-NEXT: vector.transfer_read %[[UPDATED]]
// CHECK-SINGLE: scf.condition

// CHECK-DOUBLE-LABEL: func.func @copy_in_while_before(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @copy_in_while_before() -> vector<1xf32> {
  %cst = arith.constant 0 : index
  %cst_0 = arith.constant 1 : index
  %cst_1 = arith.constant 3 : index
  %cst_2 = arith.constant 4 : index
  %cst_3 = arith.constant 0.0 : f32
  %cst_4 = arith.constant 1.0 : f32
  %0 = tensor.empty() : tensor<4xf32>
  %1 = hivm.hir.vbrc ins(%cst_3 : f32) outs(%0 : tensor<4xf32>) -> tensor<4xf32>
  %2 = tensor.empty() : tensor<4xf32>
  %3 = hivm.hir.vbrc ins(%cst_4 : f32) outs(%2 : tensor<4xf32>) -> tensor<4xf32>
  %cst_5 = arith.constant dense<0.0> : vector<1xf32>
  %4:2 = scf.while (%5 = %cst_2, %arg0 = %cst_5) : (index, vector<1xf32>) -> (index, vector<1xf32>) {
    %6 = tensor.extract_slice %3[0] [%5] [1] : tensor<4xf32> to tensor<?xf32>
    %7 = tensor.insert_slice %6 into %1[0] [%5] [1] : tensor<?xf32> into tensor<4xf32>
    %8 = vector.transfer_read %7[%cst_1], %cst_3 {in_bounds = [true]} : tensor<4xf32>, vector<1xf32>
    %9 = arith.addf %arg0, %8 : vector<1xf32>
    %10 = arith.cmpi sgt, %5, %cst : index
    scf.condition(%10) %5, %9 : index, vector<1xf32>
  } do {
  ^bb0(%arg1: index, %arg2: vector<1xf32>):
    %11 = arith.subi %arg1, %cst_0 : index
    scf.yield %11, %arg2 : index, vector<1xf32>
  }
  return %4#1 : vector<1xf32>
}

// -----

// Each while iteration initializes the destination before the inner for
// visits its disjoint slices.
// CHECK-INIT-LABEL: func.func @while_after_for_slice_fresh_dest(

// CHECK-SINGLE-LABEL: func.func @while_after_for_slice_fresh_dest(
// CHECK-SINGLE: } do {
// CHECK-SINGLE: %[[DEST:[^ ]+]] = hivm.hir.vbrc {{.*}} -> tensor<8xf32>
// CHECK-SINGLE-NEXT: {{.*}}scf.for %[[IV:[^ ]+]]
// CHECK-SINGLE: %[[SLICE:[^ ]+]] = tensor.extract_slice %[[DEST]][%[[IV]]] [4] [1]
// CHECK-SINGLE-NEXT: vector.transfer_read %[[SLICE]]
// CHECK-SINGLE-NEXT: %[[UPDATED:[^ ]+]] = tensor.insert_slice {{.*}} into %[[DEST]][%[[IV]]] [4] [1]
// CHECK-SINGLE-NEXT: vector.transfer_read %[[UPDATED]]

// CHECK-DOUBLE-LABEL: func.func @while_after_for_slice_fresh_dest(
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @while_after_for_slice_fresh_dest() -> vector<1xf32> {
  %cst = arith.constant 0 : index
  %cst_0 = arith.constant 1 : index
  %cst_1 = arith.constant 2 : index
  %cst_2 = arith.constant 4 : index
  %cst_3 = arith.constant 8 : index
  %cst_4 = arith.constant 0.0 : f32
  %cst_5 = arith.constant 1.0 : f32
  %0 = tensor.empty() : tensor<4xf32>
  %1 = hivm.hir.vbrc ins(%cst_5 : f32) outs(%0 : tensor<4xf32>) -> tensor<4xf32>
  %cst_6 = arith.constant dense<0.0> : vector<1xf32>
  %2:2 = scf.while (%arg0 = %cst, %arg1 = %cst_6) : (index, vector<1xf32>) -> (index, vector<1xf32>) {
    %3 = arith.cmpi slt, %arg0, %cst_1 : index
    scf.condition(%3) %arg0, %arg1 : index, vector<1xf32>
  } do {
  ^bb0(%arg2: index, %arg3: vector<1xf32>):
    %4 = tensor.empty() : tensor<8xf32>
    %5 = hivm.hir.vbrc ins(%cst_4 : f32) outs(%4 : tensor<8xf32>) -> tensor<8xf32>
    %6 = scf.for %arg4 = %cst to %cst_3 step %cst_2 iter_args(%arg5 = %arg3) -> (vector<1xf32>) {
      %7 = tensor.extract_slice %5[%arg4] [4] [1] : tensor<8xf32> to tensor<4xf32>
      %8 = vector.transfer_read %7[%cst], %cst_4 {in_bounds = [true]} : tensor<4xf32>, vector<1xf32>
      %9 = tensor.insert_slice %1 into %5[%arg4] [4] [1] : tensor<4xf32> into tensor<8xf32>
      %10 = vector.transfer_read %9[%arg4], %cst_4 {in_bounds = [true]} : tensor<8xf32>, vector<1xf32>
      %11 = arith.addf %8, %10 : vector<1xf32>
      %12 = arith.addf %arg5, %11 : vector<1xf32>
      scf.yield %12 : vector<1xf32>
    }
    %13 = arith.addi %arg2, %cst_0 : index
    scf.yield %13, %6 : index, vector<1xf32>
  }
  return %2#1 : vector<1xf32>
}

// -----

// Each while iteration revisits the same slices of the loop-external
// destination. Copy it before the inner for writes a slice.
// CHECK-INIT-LABEL: func.func @while_after_for_slice_shared_dest(

// CHECK-SINGLE-LABEL: func.func @while_after_for_slice_shared_dest(
// CHECK-SINGLE: %[[DEST:[^ ]+]] = hivm.hir.vbrc {{.*}} -> tensor<8xf32>
// CHECK-SINGLE: } do {
// CHECK-SINGLE: scf.for %[[IV:[^ ]+]]
// CHECK-SINGLE: %[[SLICE:[^ ]+]] = tensor.extract_slice %[[DEST]][%[[IV]]] [4] [1]
// CHECK-SINGLE-NEXT: vector.transfer_read %[[SLICE]]
// CHECK-SINGLE-NEXT: %[[ALLOC:[^ ]+]] = bufferization.alloc_tensor() : tensor<8xf32>
// CHECK-SINGLE-NEXT: %[[COPY:[^ ]+]] = hivm.hir.copy ins(%[[DEST]] : tensor<8xf32>) outs(%[[ALLOC]] : tensor<8xf32>)
// CHECK-SINGLE-NEXT: %[[UPDATED:[^ ]+]] = tensor.insert_slice {{.*}} into %[[COPY]][%[[IV]]] [4] [1]
// CHECK-SINGLE-NEXT: vector.transfer_read %[[UPDATED]]

// CHECK-DOUBLE-LABEL: func.func @while_after_for_slice_shared_dest(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @while_after_for_slice_shared_dest() -> vector<1xf32> {
  %cst = arith.constant 0 : index
  %cst_0 = arith.constant 1 : index
  %cst_1 = arith.constant 2 : index
  %cst_2 = arith.constant 4 : index
  %cst_3 = arith.constant 8 : index
  %cst_4 = arith.constant 0.0 : f32
  %cst_5 = arith.constant 1.0 : f32
  %0 = tensor.empty() : tensor<4xf32>
  %1 = hivm.hir.vbrc ins(%cst_5 : f32) outs(%0 : tensor<4xf32>) -> tensor<4xf32>
  %2 = tensor.empty() : tensor<8xf32>
  %3 = hivm.hir.vbrc ins(%cst_4 : f32) outs(%2 : tensor<8xf32>) -> tensor<8xf32>
  %cst_6 = arith.constant dense<0.0> : vector<1xf32>
  %4:2 = scf.while (%arg0 = %cst, %arg1 = %cst_6) : (index, vector<1xf32>) -> (index, vector<1xf32>) {
    %5 = arith.cmpi slt, %arg0, %cst_1 : index
    scf.condition(%5) %arg0, %arg1 : index, vector<1xf32>
  } do {
  ^bb0(%arg2: index, %arg3: vector<1xf32>):
    %6 = scf.for %arg4 = %cst to %cst_3 step %cst_2 iter_args(%arg5 = %arg3) -> (vector<1xf32>) {
      %7 = tensor.extract_slice %3[%arg4] [4] [1] : tensor<8xf32> to tensor<4xf32>
      %8 = vector.transfer_read %7[%cst], %cst_4 {in_bounds = [true]} : tensor<4xf32>, vector<1xf32>
      %9 = tensor.insert_slice %1 into %3[%arg4] [4] [1] : tensor<4xf32> into tensor<8xf32>
      %10 = vector.transfer_read %9[%arg4], %cst_4 {in_bounds = [true]} : tensor<8xf32>, vector<1xf32>
      %11 = arith.addf %8, %10 : vector<1xf32>
      %12 = arith.addf %arg5, %11 : vector<1xf32>
      scf.yield %12 : vector<1xf32>
    }
    %13 = arith.addi %arg2, %cst_0 : index
    scf.yield %13, %6 : index, vector<1xf32>
  }
  return %4#1 : vector<1xf32>
}
