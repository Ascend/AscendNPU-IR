// RUN: bishengir-opt --convert-wait-prev-task-call %s -split-input-file | FileCheck %s

func.func private @hivm_wait_prev_task(i64)

// CHECK-LABEL: func.func @wait_prev_task
// CHECK: %[[C1:.*]] = arith.constant 1 : i64
// CHECK: hivm.hir.wait_prev_task[%[[C1]]] : i64
func.func @wait_prev_task() {
  %c1 = arith.constant 1 : i64
  func.call @hivm_wait_prev_task(%c1) : (i64) -> ()
  return
}

// -----

func.func private @hivm_wait_prev_task()

// CHECK-LABEL: func.func @wait_prev_task_default_pipe
// CHECK: %[[C0:.*]] = arith.constant 0 : i64
// CHECK: hivm.hir.wait_prev_task[%[[C0]]] : i64
func.func @wait_prev_task_default_pipe() {
  func.call @hivm_wait_prev_task() : () -> ()
  return
}
