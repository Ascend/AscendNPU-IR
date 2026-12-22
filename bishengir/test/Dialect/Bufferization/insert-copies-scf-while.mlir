// DEFINE: %{oneshot-analysis-options}=analysis-heuristic=top-down allow-return-allocs-from-loops bufferize-function-boundaries
// RUN: bishengir-opt %s -insert-loop-init-copies="%{oneshot-analysis-options}" -hivm-decompose-alloc-tensor-copy \
// RUN:     -split-input-file | FileCheck %s --check-prefix=CHECK-INIT
// RUN: bishengir-opt %s -insert-loop-init-copies="%{oneshot-analysis-options}" -hivm-decompose-alloc-tensor-copy \
// RUN:     -tensor-copy-insertion="%{oneshot-analysis-options}" -hivm-decompose-alloc-tensor-copy \
// RUN:     -split-input-file | FileCheck %s --check-prefix=CHECK-SINGLE
// RUN: bishengir-opt %s -insert-loop-init-copies="%{oneshot-analysis-options}" -hivm-decompose-alloc-tensor-copy \
// RUN:     -tensor-copy-insertion="%{oneshot-analysis-options}" -hivm-decompose-alloc-tensor-copy \
// RUN:     -tensor-copy-insertion="%{oneshot-analysis-options}" -hivm-decompose-alloc-tensor-copy \
// RUN:     -split-input-file | FileCheck %s --check-prefix=CHECK-DOUBLE

// The second copy insertion should leave the same number of copies per function.

// CHECK-INIT-LABEL: func.func @test_not_copy_in_scf_whileOp(

// CHECK-SINGLE-LABEL: func.func @test_not_copy_in_scf_whileOp(

// CHECK-DOUBLE-LABEL: func.func @test_not_copy_in_scf_whileOp(
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_not_copy_in_scf_whileOp(%arg0: i32) -> tensor<16xf32> {
  %cst = arith.constant 0.0 : f32
  %cst_0 = arith.constant 1.0 : f32
  %cst_1 = arith.constant 100 : i32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  // CHECK-SINGLE: scf.while (%[[BEFORE:[^ ]+]] =
  %2 = scf.while (%arg1 = %1) : (tensor<16xf32>) -> tensor<16xf32> {
    %3 = arith.cmpi eq, %arg0, %cst_1 : i32
    // CHECK-SINGLE: scf.condition(%{{.*}}) %[[BEFORE]] : tensor<16xf32>
    scf.condition(%3) %arg1 : tensor<16xf32>
  // CHECK-SINGLE: } do {
  } do {
  ^bb0(%arg2: tensor<16xf32>):
    %4 = tensor.empty() : tensor<16xf32>
    %5 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%4 : tensor<16xf32>) -> tensor<16xf32>
    %6 = tensor.empty() : tensor<16xf32>
    // CHECK-SINGLE-NOT: hivm.hir.copy
    // CHECK-SINGLE: %[[SUM:.*]] = hivm.hir.vadd
    %7 = hivm.hir.vadd ins(%arg2, %5 : tensor<16xf32>, tensor<16xf32>) outs(%6 : tensor<16xf32>) -> tensor<16xf32>
    // CHECK-SINGLE-NEXT: scf.yield %[[SUM]] : tensor<16xf32>
    scf.yield %7 : tensor<16xf32>
  }
  return %2 : tensor<16xf32>
}

// -----

// CHECK-INIT-LABEL: func.func @test_copy_in_scf_whileOp(

// CHECK-SINGLE-LABEL: func.func @test_copy_in_scf_whileOp(

// CHECK-DOUBLE-LABEL: func.func @test_copy_in_scf_whileOp(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_copy_in_scf_whileOp(%arg0: i32) -> tensor<16xf32> {
  %cst = arith.constant 0.0 : f32
  %cst_0 = arith.constant 1.0 : f32
  %cst_1 = arith.constant 100 : i32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  // CHECK-SINGLE: scf.while (%[[BEFORE:[^ ]+]] =
  %2 = scf.while (%arg1 = %1) : (tensor<16xf32>) -> tensor<16xf32> {
    %3 = arith.cmpi eq, %arg0, %cst_1 : i32
    // CHECK-SINGLE: scf.condition(%{{.*}}) %[[BEFORE]] : tensor<16xf32>
    scf.condition(%3) %arg1 : tensor<16xf32>
  } do {
  ^bb0(%arg2: tensor<16xf32>):
    %4 = tensor.empty() : tensor<16xf32>
    %5 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%4 : tensor<16xf32>) -> tensor<16xf32>
    %6 = tensor.empty() : tensor<16xf32>
    // CHECK-SINGLE: %[[SUM:.*]] = hivm.hir.vadd
    %7 = hivm.hir.vadd ins(%arg2, %5 : tensor<16xf32>, tensor<16xf32>) outs(%6 : tensor<16xf32>) -> tensor<16xf32>
    // CHECK-SINGLE-NEXT: hivm.hir.debug
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg3 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg2 : tensor<16xf32>
    // CHECK-SINGLE-NEXT: %[[ALLOC:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
    // CHECK-SINGLE-NEXT: %[[COPY:.*]] = hivm.hir.copy ins(%[[SUM]] : tensor<16xf32>) outs(%[[ALLOC]] : tensor<16xf32>)
    // CHECK-SINGLE-NEXT: scf.yield %[[COPY]] : tensor<16xf32>
    scf.yield %7 : tensor<16xf32>
  }
  return %2 : tensor<16xf32>
}

// -----

// The while condition still forwards the init. The after region copies the
// tensor defined outside the loop.
// CHECK-INIT-LABEL: func.func @while_yield_other(

// CHECK-SINGLE-LABEL: func.func @while_yield_other(

// CHECK-DOUBLE-LABEL: func.func @while_yield_other(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @while_yield_other() -> tensor<16xf32> {
  %cst = arith.constant true
  %cst_0 = arith.constant false
  %cst_1 = arith.constant 0.0 : f32
  %cst_2 = arith.constant 1.0 : f32
  %0 = tensor.empty() : tensor<16xf32>
  // CHECK-SINGLE: %[[BUF0:.*]] = hivm.hir.vbrc ins(%{{[^ ]+}} : f32) {{.*}} -> tensor<16xf32>
  %1 = hivm.hir.vbrc ins(%cst_1 : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  %2 = tensor.empty() : tensor<16xf32>
  // CHECK-SINGLE: %[[BUF1:.*]] = hivm.hir.vbrc ins(%{{[^ ]+}} : f32) {{.*}} -> tensor<16xf32>
  %3 = hivm.hir.vbrc ins(%cst_2 : f32) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
  // CHECK-SINGLE-NEXT: {{.*}}scf.while (%[[CARRIED:[^ ]+]] = %[[BUF0]],
  %4 = scf.while (%arg0 = %1, %arg1 = %cst) : (tensor<16xf32>, i1) -> tensor<16xf32> {
    // CHECK-SINGLE-NEXT: scf.condition(%{{.*}}) %[[CARRIED]]
    scf.condition(%arg1) %arg0 : tensor<16xf32>
  } do {
  // CHECK-SINGLE: ^bb0(
  ^bb0(%arg2: tensor<16xf32>):
    // CHECK-SINGLE-NEXT: %[[ALLOC:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
    // CHECK-SINGLE-NEXT: %[[COPY:.*]] = hivm.hir.copy ins(%[[BUF1]] : tensor<16xf32>) outs(%[[ALLOC]] : tensor<16xf32>)
    // CHECK-SINGLE-NEXT: scf.yield %[[COPY]], %false
    scf.yield %3, %cst_0 : tensor<16xf32>, i1
  }
  return %4 : tensor<16xf32>
}

// -----

// The nested for updates the loop-carried tensor, while the else branch
// captures the original init.
// CHECK-INIT-LABEL: func.func @while_init_captured_in_if(

// CHECK-SINGLE-LABEL: func.func @while_init_captured_in_if(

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
  // CHECK-SINGLE: %[[ZERO:.*]] = hivm.hir.vbrc
  // CHECK-INIT: %[[ZERO:.*]] = hivm.hir.vbrc
  %1 = hivm.hir.vbrc ins(%cst_2 : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  // CHECK-SINGLE-NEXT: %[[ALLOC:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
  // CHECK-SINGLE-NEXT: %[[INIT_COPY:.*]] = hivm.hir.copy ins(%[[ZERO]] : tensor<16xf32>) outs(%[[ALLOC]] : tensor<16xf32>)
  // CHECK-SINGLE-NEXT: {{.*}}scf.while ({{[^,]+}}, %{{[^ ]+}} = %[[INIT_COPY]])
  // CHECK-INIT-NEXT: %[[ALLOC:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
  // CHECK-INIT-NEXT: %[[INIT_COPY:.*]] = hivm.hir.copy ins(%[[ZERO]] : tensor<16xf32>) outs(%[[ALLOC]] : tensor<16xf32>)
  // CHECK-INIT-NEXT: {{.*}}scf.while ({{[^,]+}}, %{{[^ ]+}} = %[[INIT_COPY]])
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
      // CHECK-SINGLE: } else {
      // CHECK-INIT: } else {
      } else {
        // CHECK-SINGLE-NEXT: %[[ELSE_ALLOC:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
        // CHECK-SINGLE-NEXT: %[[ELSE_COPY:.*]] = hivm.hir.copy ins(%[[ZERO]] : tensor<16xf32>) outs(%[[ELSE_ALLOC]] : tensor<16xf32>)
        // CHECK-SINGLE-NEXT: scf.yield %[[ELSE_COPY]] : tensor<16xf32>
        // CHECK-INIT-NEXT: scf.yield %[[ZERO]] : tensor<16xf32>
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

// CHECK-DOUBLE-LABEL: func.func @while_condition_swapped_args(
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @while_condition_swapped_args(%arg0: i1) -> (tensor<32xf32>, tensor<16xf32>) {
  %cst = arith.constant 1.0 : f32
  %cst_0 = arith.constant 2.0 : f32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = tensor.empty() : tensor<32xf32>
  %2 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  %3 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%1 : tensor<32xf32>) -> tensor<32xf32>
  // CHECK-SINGLE: scf.while (%[[BEFORE0:[^ ]+]] = {{.*}}, %[[BEFORE1:[^ ]+]] = {{.*}})
  %4:2 = scf.while (%5 = %2, %arg1 = %3) : (tensor<16xf32>, tensor<32xf32>) -> (tensor<32xf32>, tensor<16xf32>) {
    // CHECK-SINGLE-NEXT: scf.condition(%{{.*}}) %[[BEFORE1]], %[[BEFORE0]] : tensor<32xf32>, tensor<16xf32>
    scf.condition(%arg0) %arg1, %5 : tensor<32xf32>, tensor<16xf32>
  } do {
  // CHECK-SINGLE: ^bb0(%[[AFTER0:[^ :]+]]: tensor<32xf32>, %[[AFTER1:[^ :]+]]: tensor<16xf32>):
  ^bb0(%arg2: tensor<32xf32>, %arg3: tensor<16xf32>):
    %6 = tensor.empty() : tensor<32xf32>
    // CHECK-SINGLE: %[[NEXT0:.*]] = hivm.hir.vadd ins(%[[AFTER0]], %[[AFTER0]]
    %7 = hivm.hir.vadd ins(%arg2, %arg2 : tensor<32xf32>, tensor<32xf32>) outs(%6 : tensor<32xf32>) -> tensor<32xf32>
    %8 = tensor.empty() : tensor<16xf32>
    // CHECK-SINGLE: %[[NEXT1:.*]] = hivm.hir.vadd ins(%[[AFTER1]], %[[AFTER1]]
    %9 = hivm.hir.vadd ins(%arg3, %arg3 : tensor<16xf32>, tensor<16xf32>) outs(%8 : tensor<16xf32>) -> tensor<16xf32>
    // CHECK-SINGLE-NEXT: scf.yield %[[NEXT1]], %[[NEXT0]] : tensor<16xf32>, tensor<32xf32>
    scf.yield %9, %7 : tensor<16xf32>, tensor<32xf32>
  }
  return %4#0, %4#1 : tensor<32xf32>, tensor<16xf32>
}

// -----

// The before region updates both tensors and the after region forwards them
// in the same order.
// CHECK-INIT-LABEL: func.func @while_condition_updates_args(

// CHECK-SINGLE-LABEL: func.func @while_condition_updates_args(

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
  // CHECK-SINGLE: scf.while (%[[BEFORE0:[^ ]+]] = {{.*}}, %[[BEFORE1:[^ ]+]] = {{.*}})
  %4:2 = scf.while (%5 = %2, %arg1 = %3)
      : (tensor<16xf32>, tensor<32xf32>) -> (tensor<16xf32>, tensor<32xf32>) {
    %6 = tensor.empty() : tensor<16xf32>
    // CHECK-SINGLE: %[[NEXT0:.*]] = hivm.hir.vadd ins(%[[BEFORE0]], %[[BEFORE0]]
    %7 = hivm.hir.vadd ins(%5, %5 : tensor<16xf32>, tensor<16xf32>)
        outs(%6 : tensor<16xf32>) -> tensor<16xf32>
    %8 = tensor.empty() : tensor<32xf32>
    // CHECK-SINGLE: %[[NEXT1:.*]] = hivm.hir.vadd ins(%[[BEFORE1]], %[[BEFORE1]]
    %9 = hivm.hir.vadd ins(%arg1, %arg1 : tensor<32xf32>, tensor<32xf32>)
        outs(%8 : tensor<32xf32>) -> tensor<32xf32>
    // CHECK-SINGLE-NEXT: scf.condition(%{{.*}}) %[[NEXT0]], %[[NEXT1]] : tensor<16xf32>, tensor<32xf32>
    scf.condition(%arg0) %7, %9 : tensor<16xf32>, tensor<32xf32>
  } do {
  // CHECK-SINGLE: ^bb0(%[[AFTER0:[^ :]+]]: tensor<16xf32>, %[[AFTER1:[^ :]+]]: tensor<32xf32>):
  ^bb0(%arg2: tensor<16xf32>, %arg3: tensor<32xf32>):
    // CHECK-SINGLE-NEXT: %[[ALLOC0:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
    // CHECK-SINGLE-NEXT: %[[COPY0:.*]] = hivm.hir.copy ins(%[[AFTER0]] : tensor<16xf32>) outs(%[[ALLOC0]] : tensor<16xf32>)
    // CHECK-SINGLE-NEXT: %[[ALLOC1:.*]] = bufferization.alloc_tensor() : tensor<32xf32>
    // CHECK-SINGLE-NEXT: %[[COPY1:.*]] = hivm.hir.copy ins(%[[AFTER1]] : tensor<32xf32>) outs(%[[ALLOC1]] : tensor<32xf32>)
    // CHECK-SINGLE-NEXT: scf.yield %[[COPY0]], %[[COPY1]] : tensor<16xf32>, tensor<32xf32>
    scf.yield %arg2, %arg3 : tensor<16xf32>, tensor<32xf32>
  }
  return %4#0, %4#1 : tensor<16xf32>, tensor<32xf32>
}

// -----

// The before region updates one tensor and forwards it in the second slot.
// Only that tensor needs a copy when it is yielded back to the first slot.
// CHECK-INIT-LABEL: func.func @while_condition_swaps_one_updated_arg(

// CHECK-SINGLE-LABEL: func.func @while_condition_swaps_one_updated_arg(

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
  // CHECK-SINGLE: scf.while (%[[LHS:[^ ]+]] = {{[^,]+}}, %[[RHS:[^ ]+]] = {{[^)]+}})
  %4:2 = scf.while (%5 = %2, %arg1 = %3)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
    %6 = tensor.empty() : tensor<16xf32>
    // CHECK-SINGLE: %[[NEXT:[^ ]+]] = hivm.hir.vadd ins(%[[LHS]], %[[LHS]]
    %7 = hivm.hir.vadd ins(%5, %5 : tensor<16xf32>, tensor<16xf32>) outs(%6 : tensor<16xf32>) -> tensor<16xf32>
    // CHECK-SINGLE-NEXT: scf.condition(%{{.*}}) %[[RHS]], %[[NEXT]] : tensor<16xf32>, tensor<16xf32>
    scf.condition(%arg0) %arg1, %7 : tensor<16xf32>, tensor<16xf32>
  } do {
  // CHECK-SINGLE: ^bb0(%[[AFTER_RHS:[^ :]+]]: tensor<16xf32>, %[[AFTER_NEXT:[^ :]+]]: tensor<16xf32>):
  ^bb0(%arg2: tensor<16xf32>, %arg3: tensor<16xf32>):
    %8 = tensor.empty() : tensor<16xf32>
    // CHECK-SINGLE: %[[UPDATED:[^ ]+]] = hivm.hir.vadd ins(%[[AFTER_RHS]], %[[AFTER_RHS]]
    %9 = hivm.hir.vadd ins(%arg2, %arg2 : tensor<16xf32>, tensor<16xf32>) outs(%8 : tensor<16xf32>) -> tensor<16xf32>
    // CHECK-SINGLE-NEXT: %[[ALLOC:[^ ]+]] = bufferization.alloc_tensor() : tensor<16xf32>
    // CHECK-SINGLE-NEXT: %[[COPY:[^ ]+]] = hivm.hir.copy ins(%[[AFTER_NEXT]] : tensor<16xf32>) outs(%[[ALLOC]] : tensor<16xf32>)
    // CHECK-SINGLE-NEXT: scf.yield %[[COPY]], %[[UPDATED]] : tensor<16xf32>, tensor<16xf32>
    scf.yield %arg3, %9 : tensor<16xf32>, tensor<16xf32>
  }
  return %4#0, %4#1 : tensor<16xf32>, tensor<16xf32>
}

// -----

// The scalar is carried only through the before region. The condition
// forwards the tensor arguments in reverse order.
// CHECK-INIT-LABEL: func.func @while_condition_drops_scalar_and_reorders_tensors(

// CHECK-SINGLE-LABEL: func.func @while_condition_drops_scalar_and_reorders_tensors(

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
  // CHECK-SINGLE: scf.while (%[[GUARD:[^ ]+]] = {{[^,]+}}, %[[NARROW:[^ ]+]] = {{[^,]+}}, %[[WIDE:[^ ]+]] = {{[^)]+}})
  %4:2 = scf.while (%5 = %cst_1, %arg1 = %2, %arg2 = %3)
      : (i1, tensor<16xf32>, tensor<32xf32>) -> (tensor<32xf32>, tensor<16xf32>) {
    // CHECK-SINGLE-NEXT: %[[CONTINUE:[^ ]+]] = arith.andi %[[GUARD]],
    %6 = arith.andi %5, %arg0 : i1
    // CHECK-SINGLE-NEXT: scf.condition(%[[CONTINUE]]) %[[WIDE]], %[[NARROW]] : tensor<32xf32>, tensor<16xf32>
    scf.condition(%6) %arg2, %arg1 : tensor<32xf32>, tensor<16xf32>
  } do {
  // CHECK-SINGLE: ^bb0(%[[AFTER_WIDE:[^ :]+]]: tensor<32xf32>, %[[AFTER_NARROW:[^ :]+]]: tensor<16xf32>):
  ^bb0(%arg3: tensor<32xf32>, %arg4: tensor<16xf32>):
    %7 = tensor.empty() : tensor<32xf32>
    // CHECK-SINGLE: %[[NEXT:[^ ]+]] = hivm.hir.vadd ins(%[[AFTER_WIDE]], %[[AFTER_WIDE]]
    %8 = hivm.hir.vadd ins(%arg3, %arg3 : tensor<32xf32>, tensor<32xf32>) outs(%7 : tensor<32xf32>) -> tensor<32xf32>
    // CHECK-SINGLE-NEXT: scf.yield %false, %[[AFTER_NARROW]], %[[NEXT]] : i1, tensor<16xf32>, tensor<32xf32>
    scf.yield %cst_2, %arg4, %8 : i1, tensor<16xf32>, tensor<32xf32>
  }
  return %4#0, %4#1 : tensor<32xf32>, tensor<16xf32>
}

// -----

// Each iteration inserts a shrinking prefix into the same loop-external
// tensor. The untouched suffix must retain its original contents.
// CHECK-INIT-LABEL: func.func @copy_in_while_after(

// CHECK-SINGLE-LABEL: func.func @copy_in_while_after(

// CHECK-DOUBLE-LABEL: func.func @copy_in_while_after(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @copy_in_while_after() -> tensor<4xf32> {
  %cst = arith.constant 0 : index
  %cst_0 = arith.constant 1 : index
  %cst_2 = arith.constant 4 : index
  %cst_3 = arith.constant 0.0 : f32
  %cst_4 = arith.constant 1.0 : f32
  %0 = tensor.empty() : tensor<4xf32>
  // CHECK-SINGLE: %[[INIT:[^ ]+]] = hivm.hir.vbrc
  %1 = hivm.hir.vbrc ins(%cst_3 : f32) outs(%0 : tensor<4xf32>) -> tensor<4xf32>
  %4 = tensor.empty() : tensor<4xf32>
  %5 = hivm.hir.vbrc ins(%cst_3 : f32) outs(%4 : tensor<4xf32>) -> tensor<4xf32>
  %6:2 = scf.while (%7 = %cst_2, %arg0 = %5) : (index, tensor<4xf32>) -> (index, tensor<4xf32>) {
    %8 = arith.cmpi sgt, %7, %cst : index
    scf.condition(%8) %7, %arg0 : index, tensor<4xf32>
  // CHECK-SINGLE: } do {
  } do {
  ^bb0(%arg1: index, %arg2: tensor<4xf32>):
    %2 = tensor.empty() : tensor<4xf32>
    %3 = hivm.hir.vbrc ins(%cst_4 : f32) outs(%2 : tensor<4xf32>) -> tensor<4xf32>
    %9 = tensor.extract_slice %3[0] [%arg1] [1] : tensor<4xf32> to tensor<?xf32>
    // CHECK-SINGLE: %[[COPY:[^ ]+]] = hivm.hir.copy ins(%[[INIT]] : tensor<4xf32>)
    // CHECK-SINGLE-NEXT: %[[UPDATED:[^ ]+]] = tensor.insert_slice {{.*}} into %[[COPY]][0]
    %10 = tensor.insert_slice %9 into %1[0] [%arg1] [1] : tensor<?xf32> into tensor<4xf32>
    // CHECK-SINGLE-NEXT: hivm.hir.vadd ins({{.*}}, %[[UPDATED]] :
    %11 = hivm.hir.vadd ins(%arg2, %10 : tensor<4xf32>, tensor<4xf32>) outs(%arg2 : tensor<4xf32>) -> tensor<4xf32>
    %12 = arith.subi %arg1, %cst_0 : index
    scf.yield %12, %11 : index, tensor<4xf32>
  }
  return %6#1 : tensor<4xf32>
}

// -----

// The before region also executes repeatedly, including the exit test.
// CHECK-INIT-LABEL: func.func @copy_in_while_before(

// CHECK-SINGLE-LABEL: func.func @copy_in_while_before(

// CHECK-DOUBLE-LABEL: func.func @copy_in_while_before(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @copy_in_while_before() -> tensor<4xf32> {
  %cst = arith.constant 0 : index
  %cst_0 = arith.constant 1 : index
  %cst_2 = arith.constant 4 : index
  %cst_3 = arith.constant 0.0 : f32
  %cst_4 = arith.constant 1.0 : f32
  %0 = tensor.empty() : tensor<4xf32>
  // CHECK-SINGLE: %[[INIT:[^ ]+]] = hivm.hir.vbrc
  %1 = hivm.hir.vbrc ins(%cst_3 : f32) outs(%0 : tensor<4xf32>) -> tensor<4xf32>
  %4 = tensor.empty() : tensor<4xf32>
  %5 = hivm.hir.vbrc ins(%cst_3 : f32) outs(%4 : tensor<4xf32>) -> tensor<4xf32>
  // CHECK-SINGLE: scf.while
  %6:2 = scf.while (%7 = %cst_2, %arg0 = %5) : (index, tensor<4xf32>) -> (index, tensor<4xf32>) {
    %2 = tensor.empty() : tensor<4xf32>
    %3 = hivm.hir.vbrc ins(%cst_4 : f32) outs(%2 : tensor<4xf32>) -> tensor<4xf32>
    %8 = tensor.extract_slice %3[0] [%7] [1] : tensor<4xf32> to tensor<?xf32>
    // CHECK-SINGLE: %[[COPY:[^ ]+]] = hivm.hir.copy ins(%[[INIT]] : tensor<4xf32>)
    // CHECK-SINGLE-NEXT: %[[UPDATED:[^ ]+]] = tensor.insert_slice {{.*}} into %[[COPY]][0]
    %9 = tensor.insert_slice %8 into %1[0] [%7] [1] : tensor<?xf32> into tensor<4xf32>
    // CHECK-SINGLE-NEXT: hivm.hir.vadd ins({{.*}}, %[[UPDATED]] :
    %10 = hivm.hir.vadd ins(%arg0, %9 : tensor<4xf32>, tensor<4xf32>) outs(%arg0 : tensor<4xf32>) -> tensor<4xf32>
    %11 = arith.cmpi sgt, %7, %cst : index
    // CHECK-SINGLE: scf.condition
    scf.condition(%11) %7, %10 : index, tensor<4xf32>
  } do {
  ^bb0(%arg1: index, %arg2: tensor<4xf32>):
    %12 = arith.subi %arg1, %cst_0 : index
    scf.yield %12, %arg2 : index, tensor<4xf32>
  }
  return %6#1 : tensor<4xf32>
}

// -----

// Each while iteration uses a fresh destination. The inner for writes
// disjoint slices. The while yields a copy of the inner loop result.

// CHECK-INIT-LABEL: func.func @while_after_for_slice_fresh_dest(
// CHECK-INIT-NOT: = hivm.hir.copy

// CHECK-SINGLE-LABEL: func.func @while_after_for_slice_fresh_dest(

// CHECK-DOUBLE-LABEL: func.func @while_after_for_slice_fresh_dest(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
// CHECK-DOUBLE: return
func.func @while_after_for_slice_fresh_dest(%arg0: tensor<4xf32>) -> tensor<8xf32> {
  %0 = arith.constant 0 : index
  %1 = arith.constant 1 : index
  %2 = arith.constant 2 : index
  %3 = arith.constant 4 : index
  %4 = arith.constant 8 : index
  %5 = arith.constant 0.0 : f32
  %6 = tensor.empty() : tensor<8xf32>
  %7 = hivm.hir.vbrc ins(%5 : f32) outs(%6 : tensor<8xf32>) -> tensor<8xf32>
  %8:2 = scf.while (%arg1 = %0, %arg2 = %7) : (index, tensor<8xf32>) -> (index, tensor<8xf32>) {
    %9 = arith.cmpi slt, %arg1, %2 : index
    scf.condition(%9) %arg1, %arg2 : index, tensor<8xf32>
  // CHECK-SINGLE: } do {
  } do {
  // CHECK-SINGLE-NOT: = hivm.hir.copy
  ^bb0(%arg3: index, %arg4: tensor<8xf32>):
    %11 = tensor.empty() : tensor<8xf32>
    // CHECK-SINGLE: %[[TILES:[^ ]+]] = scf.for {{.*}} iter_args(%[[INNER:[^ ]+]] = %{{[^ ]+}})
    %13 = scf.for %arg5 = %0 to %4 step %3 iter_args(%arg6 = %11) -> (tensor<8xf32>) {
      // CHECK-SINGLE-NOT: = hivm.hir.copy
      %14 = tensor.extract_slice %arg4[%arg5] [4] [1] : tensor<8xf32> to tensor<4xf32>
      %15 = tensor.extract_slice %arg6[%arg5] [4] [1] : tensor<8xf32> to tensor<4xf32>
      // CHECK-SINGLE: %[[SUM:[^ ]+]] = hivm.hir.vadd
      %16 = hivm.hir.vadd ins(%14, %arg0 : tensor<4xf32>, tensor<4xf32>) outs(%15 : tensor<4xf32>) -> tensor<4xf32>
      // CHECK-SINGLE-NEXT: tensor.insert_slice %[[SUM]] into %[[INNER]]
      %17 = tensor.insert_slice %16 into %arg6[%arg5] [4] [1] : tensor<4xf32> into tensor<8xf32>
      // CHECK-SINGLE-NOT: = hivm.hir.copy
      scf.yield %17 : tensor<8xf32>
    }
    %18 = arith.addi %arg3, %1 : index
    // CHECK-SINGLE: %[[YIELD_COPY:[^ ]+]] = hivm.hir.copy ins(%[[TILES]] : tensor<8xf32>)
    // CHECK-SINGLE-NEXT: scf.yield %{{[^,]+}}, %[[YIELD_COPY]] : index, tensor<8xf32>
    scf.yield %18, %13 : index, tensor<8xf32>
  }
  // CHECK-SINGLE-NOT: = hivm.hir.copy
  return %8#1 : tensor<8xf32>
}

// -----

// The destination is initialized before the while loop. Each iteration
// copies it before passing it to the inner for loop.

// CHECK-INIT-LABEL: func.func @while_after_for_slice_shared_dest(

// CHECK-SINGLE-LABEL: func.func @while_after_for_slice_shared_dest(

// CHECK-DOUBLE-LABEL: func.func @while_after_for_slice_shared_dest(
// CHECK-DOUBLE-COUNT-2: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
// CHECK-DOUBLE: return
func.func @while_after_for_slice_shared_dest(%arg0: tensor<4xf32>) -> tensor<8xf32> {
  %0 = arith.constant 0 : index
  %1 = arith.constant 1 : index
  %2 = arith.constant 2 : index
  %3 = arith.constant 4 : index
  %4 = arith.constant 8 : index
  %5 = arith.constant 0.0 : f32
  %6 = tensor.empty() : tensor<8xf32>
  // CHECK-SINGLE: %[[DEST:[^ ]+]] = hivm.hir.vbrc
  %7 = hivm.hir.vbrc ins(%5 : f32) outs(%6 : tensor<8xf32>) -> tensor<8xf32>
  %8 = tensor.empty() : tensor<8xf32>
  %9 = hivm.hir.vbrc ins(%5 : f32) outs(%8 : tensor<8xf32>) -> tensor<8xf32>
  %10:2 = scf.while (%arg1 = %0, %arg2 = %9) : (index, tensor<8xf32>) -> (index, tensor<8xf32>) {
    %11 = arith.cmpi slt, %arg1, %2 : index
    scf.condition(%11) %arg1, %arg2 : index, tensor<8xf32>
  // CHECK-SINGLE: } do {
  } do {
  ^bb0(%arg3: index, %arg4: tensor<8xf32>):
    // CHECK-SINGLE: %[[COPY:[^ ]+]] = hivm.hir.copy ins(%[[DEST]] : tensor<8xf32>)
    // CHECK-SINGLE: %[[TILES:[^ ]+]] = scf.for {{.*}} iter_args(%[[INNER:[^ ]+]] = %[[COPY]])
    // CHECK-INIT: = hivm.hir.copy
    %13 = scf.for %arg5 = %0 to %4 step %3 iter_args(%arg6 = %7) -> (tensor<8xf32>) {
      // CHECK-SINGLE-NOT: = hivm.hir.copy
      %14 = tensor.extract_slice %arg4[%arg5] [4] [1] : tensor<8xf32> to tensor<4xf32>
      %15 = tensor.extract_slice %arg6[%arg5] [4] [1] : tensor<8xf32> to tensor<4xf32>
      // CHECK-SINGLE: %[[SUM:[^ ]+]] = hivm.hir.vadd
      %16 = hivm.hir.vadd ins(%14, %arg0 : tensor<4xf32>, tensor<4xf32>) outs(%15 : tensor<4xf32>) -> tensor<4xf32>
      // CHECK-SINGLE-NEXT: tensor.insert_slice %[[SUM]] into %[[INNER]]
      %17 = tensor.insert_slice %16 into %arg6[%arg5] [4] [1] : tensor<4xf32> into tensor<8xf32>
      scf.yield %17 : tensor<8xf32>
    }
    %18 = arith.addi %arg3, %1 : index
    // CHECK-SINGLE: = hivm.hir.copy ins(%[[TILES]] : tensor<8xf32>)
    // CHECK-SINGLE-NOT: = hivm.hir.copy
    // CHECK-INIT-NOT: = hivm.hir.copy
    scf.yield %18, %13 : index, tensor<8xf32>
  }
  // CHECK-SINGLE: return
  // CHECK-INIT: return
  return %10#1 : tensor<8xf32>
}
