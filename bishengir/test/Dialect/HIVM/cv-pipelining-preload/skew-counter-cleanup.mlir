// RUN: bishengir-opt -cv-pipelining="pipeline-mode=skew" -allow-unregistered-dialect -split-input-file %s | FileCheck %s

// The counter is read outside the inner loop, but both reads feed CUBE.
// Keep the actual accumulation and publish it once to VECTOR.
// CHECK-LABEL: func.func @cube_counter
// CHECK: scf.for
// CHECK-NOT: scf.for
// CHECK-NOT: memref.alloca
// CHECK: scope.scope
// CHECK: %[[CNT:.*]] = memref.alloca() {normalize_matmul_counter}
// CHECK: scf.for
// CHECK: hivm.hir.mmadL1
// CHECK: memref.store %{{.*}}, %[[CNT]][]
// CHECK: scf.yield
// CHECK-NOT: scf.for
// CHECK: memref.load %[[CNT]][]
// CHECK: hivm.hir.mmadL1
// CHECK: hivm.hir.fixpipe
// CHECK: scope.scope
// CHECK-NOT: scf.for
// CHECK: hivm.hir.vexp
// CHECK: hivm.cv_pipelined_loop
// CHECK-NOT: scf.for
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @cube_counter(%n: i32, %a: tensor<16x16xf16>, %acc: tensor<16x16xf32>, %out: memref<16x16xf32, #hivm.address_space<ub>>) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %c16 = arith.constant 16 : index
    scf.for %i = %zero to %n step %one : i32 {
      %counter = memref.alloca() {normalize_matmul_counter} : memref<i32>
      memref.store %zero, %counter[] : memref<i32>
      %partial = scf.for %k = %zero to %n step %one iter_args(%sum = %acc) -> tensor<16x16xf32> : i32 {
        %count = memref.load %counter[] : memref<i32>
        %first = arith.cmpi eq, %count, %zero : i32
        %dot = hivm.hir.mmadL1 ins(%a, %a, %first, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%sum : tensor<16x16xf32>) -> tensor<16x16xf32>
        %next = arith.addi %count, %one : i32
        memref.store %next, %counter[] : memref<i32>
        scf.yield %dot : tensor<16x16xf32>
      }
      %count = memref.load %counter[] : memref<i32>
      %first = arith.cmpi eq, %count, %zero : i32
      %total = hivm.hir.mmadL1 ins(%a, %a, %first, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%partial : tensor<16x16xf32>) -> tensor<16x16xf32>
      annotation.mark %out {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16x16xf32, #hivm.address_space<ub>>
      hivm.hir.fixpipe ins(%total : tensor<16x16xf32>) outs(%out : memref<16x16xf32, #hivm.address_space<ub>>)
      %view = bufferization.to_tensor %out restrict writable : memref<16x16xf32, #hivm.address_space<ub>>
      %vinit = tensor.empty() : tensor<16x16xf32>
      %v = hivm.hir.vexp ins(%view : tensor<16x16xf32>) outs(%vinit : tensor<16x16xf32>) -> tensor<16x16xf32>
    }
    return
  }
}

// -----

// The predicate has a user outside both work items. Reject the partial
// rewrite, restoring the single original loop including its side effects.
// CHECK-LABEL: func.func @rollback_live_user
// CHECK: scf.for
// CHECK: %[[P:.*]] = arith.cmpi
// CHECK: "observe"(%[[P]])
// CHECK: hivm.hir.mmadL1
// CHECK: hivm.hir.fixpipe
// CHECK: hivm.hir.vexp
// CHECK-NOT: scf.for
// CHECK-NOT: scope.scope
// CHECK-NOT: hivm.cv_pipelined_loop
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @rollback_live_user(%n: i32, %a: tensor<16x16xf16>, %acc: tensor<16x16xf32>, %out: memref<16x16xf32, #hivm.address_space<ub>>) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %c16 = arith.constant 16 : index
    scf.for %i = %zero to %n step %one : i32 {
      %first = arith.cmpi eq, %i, %zero : i32
      "observe"(%first) : (i1) -> ()
      %total = hivm.hir.mmadL1 ins(%a, %a, %first, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
      annotation.mark %out {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16x16xf32, #hivm.address_space<ub>>
      hivm.hir.fixpipe ins(%total : tensor<16x16xf32>) outs(%out : memref<16x16xf32, #hivm.address_space<ub>>)
      %view = bufferization.to_tensor %out restrict writable : memref<16x16xf32, #hivm.address_space<ub>>
      %vinit = tensor.empty() : tensor<16x16xf32>
      %v = hivm.hir.vexp ins(%view : tensor<16x16xf32>) outs(%vinit : tensor<16x16xf32>) -> tensor<16x16xf32>
    }
    return
  }
}
