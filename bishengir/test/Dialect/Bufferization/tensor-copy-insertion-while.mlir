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
func.func @test_not_copy_in_scf_whileOp(%arg2: i32) -> tensor<16xf32> {
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %c100_i32 = arith.constant 100 : i32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = hivm.hir.vbrc ins(%zero : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  %2 = scf.while (%arg3 = %1) : (tensor<16xf32>) -> tensor<16xf32> {
    %3 = arith.cmpi eq, %arg2, %c100_i32 : i32
    scf.condition(%3) %arg3 : tensor<16xf32>
  } do {
  ^bb0(%arg3: tensor<16xf32>):
    %3 = tensor.empty() : tensor<16xf32>
    %4 = hivm.hir.vbrc ins(%one : f32) outs(%3 : tensor<16xf32>) -> tensor<16xf32>
    %5 = tensor.empty() : tensor<16xf32>
    %6 = hivm.hir.vadd ins(%arg3, %4 : tensor<16xf32>, tensor<16xf32>) outs(%5 : tensor<16xf32>) -> tensor<16xf32>
    scf.yield %6 : tensor<16xf32>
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
func.func @test_copy_in_scf_whileOp(%arg2: i32) -> tensor<16xf32> {
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %c100_i32 = arith.constant 100 : i32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = hivm.hir.vbrc ins(%zero : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  %2 = scf.while (%arg3 = %1) : (tensor<16xf32>) -> tensor<16xf32> {
    %3 = arith.cmpi eq, %arg2, %c100_i32 : i32
    scf.condition(%3) %arg3 : tensor<16xf32>
  } do {
  ^bb0(%arg3: tensor<16xf32>):
    %3 = tensor.empty() : tensor<16xf32>
    %4 = hivm.hir.vbrc ins(%one : f32) outs(%3 : tensor<16xf32>) -> tensor<16xf32>
    %5 = tensor.empty() : tensor<16xf32>
    %6 = hivm.hir.vadd ins(%arg3, %4 : tensor<16xf32>, tensor<16xf32>) outs(%5 : tensor<16xf32>) -> tensor<16xf32>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg3 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg3 : tensor<16xf32>
    scf.yield %6 : tensor<16xf32>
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
  %true = arith.constant true
  %false = arith.constant false
  %zero = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %empty0 = tensor.empty() : tensor<16xf32>
  %buffer0 = hivm.hir.vbrc ins(%zero : f32) outs(%empty0 : tensor<16xf32>) -> tensor<16xf32>
  %empty1 = tensor.empty() : tensor<16xf32>
  %buffer1 = hivm.hir.vbrc ins(%one : f32) outs(%empty1 : tensor<16xf32>) -> tensor<16xf32>
  %r = scf.while (%arg = %buffer0, %cond = %true) : (tensor<16xf32>, i1) -> tensor<16xf32> {
    scf.condition(%cond) %arg : tensor<16xf32>
  } do {
  ^bb0(%arg: tensor<16xf32>):
    scf.yield %buffer1, %false : tensor<16xf32>, i1
  }
  return %r : tensor<16xf32>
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
func.func @while_init_captured_in_if(%enabled: i1, %limit: index) -> tensor<16xf32> {
  %false = arith.constant false
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0.0 : f32
  %one = arith.constant 1.0 : f32
  %empty = tensor.empty() : tensor<16xf32>
  %zero = hivm.hir.vbrc ins(%z : f32) outs(%empty : tensor<16xf32>) -> tensor<16xf32>
  %result = scf.while (%cond = %enabled, %acc = %zero) : (i1, tensor<16xf32>) -> tensor<16xf32> {
    scf.condition(%cond) %acc : tensor<16xf32>
  } do {
  ^bb0(%acc: tensor<16xf32>):
    %next = scf.for %i = %c0 to %limit step %c1 iter_args(%running = %acc) -> (tensor<16xf32>) {
      %first = arith.cmpi eq, %i, %c0 : index
      %part = scf.if %first -> tensor<16xf32> {
        %empty_1 = tensor.empty() : tensor<16xf32>
        %res = hivm.hir.vbrc ins(%one : f32) outs(%empty_1 : tensor<16xf32>) -> tensor<16xf32>
        scf.yield %res : tensor<16xf32>
      } else {
        scf.yield %zero : tensor<16xf32>
      }
      %dst = tensor.empty() : tensor<16xf32>
      %sum = hivm.hir.vadd ins(%running, %part : tensor<16xf32>, tensor<16xf32>) outs(%dst : tensor<16xf32>) -> tensor<16xf32>
      scf.yield %sum : tensor<16xf32>
    }
    scf.yield %false, %next : i1, tensor<16xf32>
  }
  return %result : tensor<16xf32>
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
  %0 = arith.constant 1.0 : f32
  %1 = arith.constant 2.0 : f32
  %2 = tensor.empty() : tensor<16xf32>
  %3 = tensor.empty() : tensor<32xf32>
  %4 = hivm.hir.vbrc ins(%0 : f32) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
  %5 = hivm.hir.vbrc ins(%1 : f32) outs(%3 : tensor<32xf32>) -> tensor<32xf32>
  %6:2 = scf.while (%arg3 = %4, %arg4 = %5) : (tensor<16xf32>, tensor<32xf32>) -> (tensor<32xf32>, tensor<16xf32>) {
    scf.condition(%arg0) %arg4, %arg3 : tensor<32xf32>, tensor<16xf32>
  } do {
  ^bb0(%arg3: tensor<32xf32>, %arg4: tensor<16xf32>):
    %7 = tensor.empty() : tensor<32xf32>
    %8 = hivm.hir.vadd ins(%arg3, %arg3 : tensor<32xf32>, tensor<32xf32>) outs(%7 : tensor<32xf32>) -> tensor<32xf32>
    %9 = tensor.empty() : tensor<16xf32>
    %10 = hivm.hir.vadd ins(%arg4, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%9 : tensor<16xf32>) -> tensor<16xf32>
    scf.yield %10, %8 : tensor<16xf32>, tensor<32xf32>
  }
  return %6#0, %6#1 : tensor<32xf32>, tensor<16xf32>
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
  %0 = arith.constant 1.0 : f32
  %1 = arith.constant 2.0 : f32
  %2 = tensor.empty() : tensor<16xf32>
  %3 = tensor.empty() : tensor<32xf32>
  %4 = hivm.hir.vbrc ins(%0 : f32) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
  %5 = hivm.hir.vbrc ins(%1 : f32) outs(%3 : tensor<32xf32>) -> tensor<32xf32>
  %6:2 = scf.while (%arg1 = %4, %arg2 = %5)
      : (tensor<16xf32>, tensor<32xf32>) -> (tensor<16xf32>, tensor<32xf32>) {
    %7 = tensor.empty() : tensor<16xf32>
    %8 = hivm.hir.vadd ins(%arg1, %arg1 : tensor<16xf32>, tensor<16xf32>)
        outs(%7 : tensor<16xf32>) -> tensor<16xf32>
    %9 = tensor.empty() : tensor<32xf32>
    %10 = hivm.hir.vadd ins(%arg2, %arg2 : tensor<32xf32>, tensor<32xf32>)
        outs(%9 : tensor<32xf32>) -> tensor<32xf32>
    scf.condition(%arg0) %8, %10 : tensor<16xf32>, tensor<32xf32>
  } do {
  ^bb0(%arg1: tensor<16xf32>, %arg2: tensor<32xf32>):
    scf.yield %arg1, %arg2 : tensor<16xf32>, tensor<32xf32>
  }
  return %6#0, %6#1 : tensor<16xf32>, tensor<32xf32>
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
func.func @while_condition_swaps_one_updated_arg(%keepGoing: i1) -> (tensor<16xf32>, tensor<16xf32>) {
  %one = arith.constant 1.0 : f32
  %two = arith.constant 2.0 : f32
  %empty0 = tensor.empty() : tensor<16xf32>
  %empty1 = tensor.empty() : tensor<16xf32>
  %init0 = hivm.hir.vbrc ins(%one : f32) outs(%empty0 : tensor<16xf32>) -> tensor<16xf32>
  %init1 = hivm.hir.vbrc ins(%two : f32) outs(%empty1 : tensor<16xf32>) -> tensor<16xf32>
  %result:2 = scf.while (%lhs = %init0, %rhs = %init1)
      : (tensor<16xf32>, tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
    %empty = tensor.empty() : tensor<16xf32>
    %next = hivm.hir.vadd ins(%lhs, %lhs : tensor<16xf32>, tensor<16xf32>) outs(%empty : tensor<16xf32>) -> tensor<16xf32>
    scf.condition(%keepGoing) %rhs, %next : tensor<16xf32>, tensor<16xf32>
  } do {
  ^bb0(%rhs: tensor<16xf32>, %next: tensor<16xf32>):
    %empty = tensor.empty() : tensor<16xf32>
    %updated = hivm.hir.vadd ins(%rhs, %rhs : tensor<16xf32>, tensor<16xf32>) outs(%empty : tensor<16xf32>) -> tensor<16xf32>
    scf.yield %next, %updated : tensor<16xf32>, tensor<16xf32>
  }
  return %result#0, %result#1 : tensor<16xf32>, tensor<16xf32>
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
func.func @while_condition_drops_scalar_and_reorders_tensors(%keepGoing: i1) -> (tensor<32xf32>, tensor<16xf32>) {
  %one = arith.constant 1.0 : f32
  %two = arith.constant 2.0 : f32
  %true = arith.constant true
  %false = arith.constant false
  %empty0 = tensor.empty() : tensor<16xf32>
  %empty1 = tensor.empty() : tensor<32xf32>
  %init0 = hivm.hir.vbrc ins(%one : f32) outs(%empty0 : tensor<16xf32>) -> tensor<16xf32>
  %init1 = hivm.hir.vbrc ins(%two : f32) outs(%empty1 : tensor<32xf32>) -> tensor<32xf32>
  %result:2 = scf.while (%guard = %true, %narrow = %init0, %wide = %init1)
      : (i1, tensor<16xf32>, tensor<32xf32>) -> (tensor<32xf32>, tensor<16xf32>) {
    %again = arith.andi %guard, %keepGoing : i1
    scf.condition(%again) %wide, %narrow : tensor<32xf32>, tensor<16xf32>
  } do {
  ^bb0(%wide: tensor<32xf32>, %narrow: tensor<16xf32>):
    %empty = tensor.empty() : tensor<32xf32>
    %next = hivm.hir.vadd ins(%wide, %wide : tensor<32xf32>, tensor<32xf32>) outs(%empty : tensor<32xf32>) -> tensor<32xf32>
    scf.yield %false, %narrow, %next : i1, tensor<16xf32>, tensor<32xf32>
  }
  return %result#0, %result#1 : tensor<32xf32>, tensor<16xf32>
}
