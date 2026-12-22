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

// Copy insertion for scf.for loops with loop-carried iter_args. CHECK-INIT only
// inserts loop-init copies, CHECK-SINGLE runs one tensor-copy insertion and
// CHECK-DOUBLE runs it twice.

// CHECK-INIT-LABEL: func.func @test_clone_for_init(
// CHECK-SINGLE-LABEL: func.func @test_clone_for_init(
// CHECK-DOUBLE-LABEL: func.func @test_clone_for_init(
// The second insertion must not add another copy.
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_clone_for_init(%arg0: i32, %arg1: tensor<256xf16>, %arg2: memref<256xf16>) {
  %cst = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  // The init copy is inserted before the inner loop that carries it.
  scf.for %arg3 = %c0 to %c4 step %c1 {
    // CHECK-INIT: %[[INIT_ALLOC:.*]] = bufferization.alloc_tensor() : tensor<256xf16>
    // CHECK-INIT-NEXT: %[[INIT_COPY:.*]] = hivm.hir.copy ins(%{{.*}} : tensor<256xf16>) outs(%[[INIT_ALLOC]] : tensor<256xf16>)
    // CHECK-INIT-NEXT: %{{.*}} = scf.for {{.*}} iter_args(%{{.*}} = %[[INIT_COPY]]) -> (tensor<256xf16>) {
    // CHECK-SINGLE: %[[INIT_ALLOC:.*]] = bufferization.alloc_tensor() : tensor<256xf16>
    // CHECK-SINGLE-NEXT: %[[INIT_COPY:.*]] = hivm.hir.copy ins(%{{.*}} : tensor<256xf16>) outs(%[[INIT_ALLOC]] : tensor<256xf16>)
    // CHECK-SINGLE-NEXT: %{{.*}} = scf.for {{.*}} iter_args(%{{.*}} = %[[INIT_COPY]]) -> (tensor<256xf16>) {
    %2 = scf.for %arg4 = %c0 to %c4 step %c1 iter_args(%arg5 = %1) -> (tensor<256xf16>) {
      %3 = tensor.empty() : tensor<256xf16>
      %4 = hivm.hir.vadd ins(%arg5, %arg1 : tensor<256xf16>, tensor<256xf16>) outs(%3 : tensor<256xf16>) -> tensor<256xf16>
      scf.yield %4 : tensor<256xf16>
    }
    hivm.hir.store ins(%2 : tensor<256xf16>) outs(%arg2 : memref<256xf16>)
  }
  return
}

// -----

// CHECK-INIT-LABEL: func.func @test_clone_yield_operands_in_for(
// CHECK-INIT-NOT: = hivm.hir.copy
// CHECK-INIT: return

// CHECK-SINGLE-LABEL: func.func @test_clone_yield_operands_in_for(
// CHECK-DOUBLE-LABEL: func.func @test_clone_yield_operands_in_for(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_clone_yield_operands_in_for(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = tensor.empty() : tensor<256xf16>
    // CHECK-SINGLE: %[[SUM:.*]] = hivm.hir.vadd ins(%{{.*}}, %{{.*}} : tensor<256xf16>, tensor<256xf16>) outs(%{{.*}} : tensor<256xf16>)
    %4 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%3 : tensor<256xf16>) -> tensor<256xf16>
    // CHECK-SINGLE: hivm.hir.debug
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
    // The vadd is live out of the loop, so its result is copied before the yield.
    // CHECK-SINGLE-NEXT: %[[ALLOC:.*]] = bufferization.alloc_tensor() : tensor<256xf16>
    // CHECK-SINGLE-NEXT: %[[COPY:.*]] = hivm.hir.copy ins(%[[SUM]] : tensor<256xf16>) outs(%[[ALLOC]] : tensor<256xf16>)
    // CHECK-SINGLE-NEXT: scf.yield %[[COPY]] : tensor<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----

// CHECK-INIT-LABEL: func.func @test_not_clone_yield_operands_in_for(
// CHECK-INIT-NOT: = hivm.hir.copy
// CHECK-INIT: return

// CHECK-SINGLE-LABEL: func.func @test_not_clone_yield_operands_in_for(
// CHECK-DOUBLE-LABEL: func.func @test_not_clone_yield_operands_in_for(
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_not_clone_yield_operands_in_for(%arg0: i32, %arg1 : tensor<256xf16>,
                                                            %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  // The iter_arg tensor is only used as an input, so no copy is needed.
  // CHECK-SINGLE: %{{.*}} = scf.for {{.*}} iter_args(%[[ARG_0:.*]] = %{{.*}}) -> (tensor<256xf16>) {
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = tensor.empty() : tensor<256xf16>
    // CHECK-SINGLE: %[[SUM:.*]] = hivm.hir.vadd ins(%[[ARG_0]], %{{.*}} : tensor<256xf16>, tensor<256xf16>) outs(%{{.*}} : tensor<256xf16>)
    %4 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%3 : tensor<256xf16>) -> tensor<256xf16>
    // CHECK-SINGLE-NEXT: scf.yield %[[SUM]] : tensor<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  // CHECK-SINGLE-NOT: = hivm.hir.copy
  // CHECK-SINGLE: return
  return %2 : tensor<256xf16>
}

// -----

// CHECK-INIT-LABEL: func.func @test_clone_yield_operands_in_for_and_if(
// CHECK-INIT-NOT: = hivm.hir.copy
// CHECK-INIT: return

// CHECK-SINGLE-LABEL: func.func @test_clone_yield_operands_in_for_and_if(
// CHECK-DOUBLE-LABEL: func.func @test_clone_yield_operands_in_for_and_if(
// The second insertion keeps exactly the two copies from the single insertion.
// CHECK-DOUBLE-COUNT-2: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_clone_yield_operands_in_for_and_if(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  // CHECK-SINGLE: %{{.*}} = scf.for {{.*}} iter_args(%[[ARG_0:.*]] = %{{.*}}) -> (tensor<256xf16>) {
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = arith.cmpi eq, %arg3, %c1 : index
    // CHECK-SINGLE: %[[SCF_IF_RESULT:.*]] = scf.if {{.*}} -> (tensor<256xf16>) {
    %4 = scf.if %3 -> tensor<256xf16> {
      %5 = tensor.empty() : tensor<256xf16>
      %6 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%5 : tensor<256xf16>) -> tensor<256xf16>
      hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
      scf.yield %6 : tensor<256xf16>
    // CHECK-SINGLE: } else {
    } else {
      // The else branch just forwards the iter_arg, so it is copied.
      // CHECK-SINGLE-NEXT: %[[ALLOC_1:.*]] = bufferization.alloc_tensor() : tensor<256xf16>
      // CHECK-SINGLE-NEXT: %[[COPY_1:.*]] = hivm.hir.copy ins(%[[ARG_0]] : tensor<256xf16>) outs(%[[ALLOC_1]] : tensor<256xf16>)
      // CHECK-SINGLE-NEXT: scf.yield %[[COPY_1]] : tensor<256xf16>
      scf.yield %arg4 : tensor<256xf16>
    }
    // CHECK-SINGLE: %[[ALLOC_2:.*]] = bufferization.alloc_tensor() : tensor<256xf16>
    // CHECK-SINGLE-NEXT: %[[COPY_2:.*]] = hivm.hir.copy ins(%[[SCF_IF_RESULT]] : tensor<256xf16>) outs(%[[ALLOC_2]] : tensor<256xf16>)
    // CHECK-SINGLE-NEXT: scf.yield %[[COPY_2]] : tensor<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----

// CHECK-INIT-LABEL: func.func @test_not_clone_yield_operands_in_for_and_if(
// CHECK-INIT-NOT: = hivm.hir.copy
// CHECK-INIT: return

// CHECK-SINGLE-LABEL: func.func @test_not_clone_yield_operands_in_for_and_if(
// CHECK-DOUBLE-LABEL: func.func @test_not_clone_yield_operands_in_for_and_if(
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_not_clone_yield_operands_in_for_and_if(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  // CHECK-SINGLE: %{{.*}} = scf.for {{.*}} iter_args(%[[ARG_0:.*]] = %{{.*}}) -> (tensor<256xf16>) {
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = arith.cmpi eq, %arg3, %c1 : index
    // CHECK-SINGLE: %[[SCF_IF_RESULT:.*]] = scf.if {{.*}} -> (tensor<256xf16>) {
    %4 = scf.if %3 -> tensor<256xf16> {
      %5 = tensor.empty() : tensor<256xf16>
      %6 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%5 : tensor<256xf16>) -> tensor<256xf16>
      scf.yield %6 : tensor<256xf16>
    // CHECK-SINGLE: } else {
    } else {
      // The else branch forwards the iter_arg, and the loop yields the if
      // result directly: no copy is inserted anywhere.
      // CHECK-SINGLE-NEXT: hivm.hir.debug
      hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
      // CHECK-SINGLE-NEXT: scf.yield %[[ARG_0]] : tensor<256xf16>
      scf.yield %arg4 : tensor<256xf16>
    }
    // CHECK-SINGLE: scf.yield %[[SCF_IF_RESULT]] : tensor<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  // CHECK-SINGLE-NOT: = hivm.hir.copy
  // CHECK-SINGLE: return
  return %2 : tensor<256xf16>
}

// -----

// CHECK-INIT-LABEL: func.func @test_clone_yield_operands_in_for_out_if(
// CHECK-INIT-NOT: = hivm.hir.copy
// CHECK-INIT: return

// CHECK-SINGLE-LABEL: func.func @test_clone_yield_operands_in_for_out_if(
// CHECK-DOUBLE-LABEL: func.func @test_clone_yield_operands_in_for_out_if(
// CHECK-DOUBLE-COUNT-2: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_clone_yield_operands_in_for_out_if(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  // CHECK-SINGLE: %{{.*}} = scf.for {{.*}} iter_args(%[[ARG_0:.*]] = %{{.*}}) -> (tensor<256xf16>) {
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = arith.cmpi eq, %arg3, %c1 : index
    // CHECK-SINGLE: %[[SCF_IF_RESULT:.*]] = scf.if {{.*}} -> (tensor<256xf16>) {
    %4 = scf.if %3 -> tensor<256xf16> {
      %5 = tensor.empty() : tensor<256xf16>
      %6 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%5 : tensor<256xf16>) -> tensor<256xf16>
      scf.yield %6 : tensor<256xf16>
    // CHECK-SINGLE: } else {
    } else {
      // CHECK-SINGLE-NEXT: %[[ALLOC_1:.*]] = bufferization.alloc_tensor() : tensor<256xf16>
      // CHECK-SINGLE-NEXT: %[[COPY_1:.*]] = hivm.hir.copy ins(%[[ARG_0]] : tensor<256xf16>) outs(%[[ALLOC_1]] : tensor<256xf16>)
      // CHECK-SINGLE-NEXT: scf.yield %[[COPY_1]] : tensor<256xf16>
      scf.yield %arg4 : tensor<256xf16>
    }
    // The debug op outside the if forces the if result to be copied as well.
    // CHECK-SINGLE: hivm.hir.debug
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
    // CHECK-SINGLE-NEXT: %[[ALLOC_2:.*]] = bufferization.alloc_tensor() : tensor<256xf16>
    // CHECK-SINGLE-NEXT: %[[COPY_2:.*]] = hivm.hir.copy ins(%[[SCF_IF_RESULT]] : tensor<256xf16>) outs(%[[ALLOC_2]] : tensor<256xf16>)
    // CHECK-SINGLE-NEXT: scf.yield %[[COPY_2]] : tensor<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----

// CHECK-INIT-LABEL: func.func @test_clone_yield_operands_alias_by_for_operands(
// CHECK-INIT-NOT: = hivm.hir.copy
// CHECK-INIT: return

// CHECK-SINGLE-LABEL: func.func @test_clone_yield_operands_alias_by_for_operands(
// CHECK-DOUBLE-LABEL: func.func @test_clone_yield_operands_alias_by_for_operands(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_clone_yield_operands_alias_by_for_operands(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = arith.cmpi eq, %arg3, %c1 : index
    // CHECK-SINGLE: %[[SCF_IF_RESULT:.*]] = scf.if {{.*}} -> (tensor<256xf16>) {
    %4 = scf.if %3 -> tensor<256xf16> {
      %5 = tensor.empty() : tensor<256xf16>
      %6 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%5 : tensor<256xf16>) -> tensor<256xf16>
      scf.yield %6 : tensor<256xf16>
    // CHECK-SINGLE: } else {
    } else {
      // Both branches write a fresh tensor, so the if itself needs no copy.
      // CHECK-SINGLE-NEXT: %{{.*}} = tensor.empty()
      %5 = tensor.empty() : tensor<256xf16>
      // CHECK-SINGLE-NEXT: %[[ELSE_SUM:.*]] = hivm.hir.vadd ins(%{{.*}}, %{{.*}} : tensor<256xf16>, tensor<256xf16>) outs(%{{.*}} : tensor<256xf16>)
      %6 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%5 : tensor<256xf16>) -> tensor<256xf16>
      // CHECK-SINGLE-NEXT: hivm.hir.debug
      hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
      // CHECK-SINGLE-NEXT: scf.yield %[[ELSE_SUM]] : tensor<256xf16>
      scf.yield %6 : tensor<256xf16>
    }
    // Only the loop-carried yield needs a copy.
    // CHECK-SINGLE-NOT: = hivm.hir.copy
    // CHECK-SINGLE: hivm.hir.debug
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
    // CHECK-SINGLE-NEXT: %[[ALLOC_1:.*]] = bufferization.alloc_tensor() : tensor<256xf16>
    // CHECK-SINGLE-NEXT: %[[COPY_1:.*]] = hivm.hir.copy ins(%[[SCF_IF_RESULT]] : tensor<256xf16>) outs(%[[ALLOC_1]] : tensor<256xf16>)
    // CHECK-SINGLE-NEXT: scf.yield %[[COPY_1]] : tensor<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----

// The first run already copies both yielded values: the other iter arg, then
// the vadd. The second copy insertion does not add a copy.
// CHECK-INIT-LABEL: func.func @test_cross_yield_operands_in_for(
// CHECK-SINGLE-LABEL: func.func @test_cross_yield_operands_in_for(
// CHECK-DOUBLE-LABEL: func.func @test_cross_yield_operands_in_for(
// CHECK-DOUBLE-COUNT-2: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_cross_yield_operands_in_for(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %6 = tensor.empty() : tensor<256xf16>
  %5 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%6 : tensor<256xf16>) -> tensor<256xf16>
  // CHECK-INIT: iter_args(%[[A:.*]] = %{{.*}}, %[[B:.*]] = %{{.*}})
  // CHECK-SINGLE: iter_args(%[[A:.*]] = %{{.*}}, %[[B:.*]] = %{{.*}})
  %2:2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1, %arg5 = %5) -> (tensor<256xf16>, tensor<256xf16>) {
    %3 = tensor.empty() : tensor<256xf16>
    // CHECK-INIT: %[[SUM:.*]] = hivm.hir.vadd {{.*}} outs(%{{.*}} : tensor<256xf16>)
    // CHECK-SINGLE: %[[SUM:.*]] = hivm.hir.vadd {{.*}} outs(%{{.*}} : tensor<256xf16>)
    %4 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%3 : tensor<256xf16>) -> tensor<256xf16>
    // CHECK-INIT: %[[COPIED_B:.*]] = hivm.hir.copy ins(%[[B]] : tensor<256xf16>) outs(%{{.*}} : tensor<256xf16>)
    // CHECK-INIT: scf.yield %[[COPIED_B]], %[[SUM]] : tensor<256xf16>, tensor<256xf16>
    // CHECK-SINGLE: %[[COPIED_B:.*]] = hivm.hir.copy ins(%[[B]] : tensor<256xf16>) outs(%{{.*}} : tensor<256xf16>)
    // CHECK-SINGLE: %[[COPIED_SUM:.*]] = hivm.hir.copy ins(%[[SUM]] : tensor<256xf16>) outs(%{{.*}} : tensor<256xf16>)
    // CHECK-SINGLE: scf.yield %[[COPIED_B]], %[[COPIED_SUM]] : tensor<256xf16>, tensor<256xf16>
    scf.yield %arg5, %4 : tensor<256xf16>, tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----

// Swapping the two iter args needs a third copy. The first insertion copies
// them in yield order, and the second insertion copies the first result again
// so the write into the first slot happens after that slot is read.
// CHECK-INIT-LABEL: func.func @test_swap_yield_operands_in_for(
// CHECK-SINGLE-LABEL: func.func @test_swap_yield_operands_in_for(
// CHECK-DOUBLE-LABEL: func.func @test_swap_yield_operands_in_for(
// CHECK-DOUBLE-COUNT-3: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_swap_yield_operands_in_for(%arg0: i32, %arg1 : tensor<256xf16>,
                                           %arg2 : tensor<256xf16>) -> (tensor<256xf16>, tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = tensor.empty() : tensor<256xf16>
  %3 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%2 : tensor<256xf16>) -> tensor<256xf16>
  // CHECK-INIT: iter_args(%[[A:.*]] = %{{.*}}, %[[B:.*]] = %{{.*}})
  // CHECK-SINGLE: iter_args(%[[A:.*]] = %{{.*}}, %[[B:.*]] = %{{.*}})
  %4:2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1, %arg5 = %3) -> (tensor<256xf16>, tensor<256xf16>) {
    // CHECK-INIT: %[[TMP:.*]] = hivm.hir.copy ins(%[[B]] : tensor<256xf16>) outs(%{{.*}} : tensor<256xf16>)
    // CHECK-INIT: %[[NEXT_B:.*]] = hivm.hir.copy ins(%[[A]] : tensor<256xf16>) outs(%{{.*}} : tensor<256xf16>)
    // CHECK-INIT-NEXT: scf.yield %[[TMP]], %[[NEXT_B]] : tensor<256xf16>, tensor<256xf16>
    // CHECK-SINGLE: %[[TMP:.*]] = hivm.hir.copy ins(%[[B]] : tensor<256xf16>) outs(%{{.*}} : tensor<256xf16>)
    // CHECK-SINGLE: %[[NEXT_B:.*]] = hivm.hir.copy ins(%[[A]] : tensor<256xf16>) outs(%{{.*}} : tensor<256xf16>)
    // CHECK-SINGLE: %[[NEXT_A:.*]] = hivm.hir.copy ins(%[[TMP]] : tensor<256xf16>) outs(%{{.*}} : tensor<256xf16>)
    // CHECK-SINGLE-NEXT: scf.yield %[[NEXT_A]], %[[NEXT_B]] : tensor<256xf16>, tensor<256xf16>
    scf.yield %arg5, %arg4 : tensor<256xf16>, tensor<256xf16>
  }
  return %4#0, %4#1 : tensor<256xf16>, tensor<256xf16>
}

// -----

// CHECK-INIT-LABEL: func.func @test_clone_for_init_in_resolveConflict(
// CHECK-SINGLE-LABEL: func.func @test_clone_for_init_in_resolveConflict(
// CHECK-DOUBLE-LABEL: func.func @test_clone_for_init_in_resolveConflict(
// The second insertion adds one more copy of the loop result.
// CHECK-DOUBLE-COUNT-4: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @test_clone_for_init_in_resolveConflict(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  // CHECK-INIT: %[[INIT_ALLOC:.*]] = bufferization.alloc_tensor() : tensor<256xf16>
  // CHECK-INIT-NEXT: %[[INIT_COPY:.*]] = hivm.hir.copy ins(%{{.*}} : tensor<256xf16>) outs(%[[INIT_ALLOC]] : tensor<256xf16>)
  // CHECK-INIT-NEXT: %{{.*}} = scf.for {{.*}} iter_args(%[[ARG_0:.*]] = %[[INIT_COPY]]) -> (tensor<256xf16>) {
  // CHECK-SINGLE: %[[INIT_ALLOC:.*]] = bufferization.alloc_tensor() : tensor<256xf16>
  // CHECK-SINGLE-NEXT: %[[INIT_COPY:.*]] = hivm.hir.copy ins(%{{.*}} : tensor<256xf16>) outs(%[[INIT_ALLOC]] : tensor<256xf16>)
  // CHECK-SINGLE-NEXT: %{{.*}} = scf.for {{.*}} iter_args(%[[ARG_0:.*]] = %[[INIT_COPY]]) -> (tensor<256xf16>) {
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = arith.cmpi eq, %arg3, %c1 : index
    // CHECK-INIT: %[[IF_RESULT:.*]] = scf.if {{.*}} -> (tensor<256xf16>) {
    // CHECK-SINGLE: %[[IF_RESULT:.*]] = scf.if {{.*}} -> (tensor<256xf16>) {
    %4 = scf.if %3 -> tensor<256xf16> {
      %5 = tensor.empty() : tensor<256xf16>
      %6 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%5 : tensor<256xf16>) -> tensor<256xf16>
      hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
      scf.yield %6 : tensor<256xf16>
    // CHECK-INIT: } else {
    // CHECK-SINGLE: } else {
    } else {
      // The select may yield the loop init, so its result is copied.
      // CHECK-INIT-NEXT: %[[SELECT:.*]] = arith.select
      // CHECK-SINGLE-NEXT: %[[SELECT:.*]] = arith.select
      %7 = arith.select %3, %1, %arg4 : tensor<256xf16>
      // CHECK-INIT: scf.yield %[[SELECT]] : tensor<256xf16>
      // CHECK-SINGLE: %[[SEL_ALLOC:.*]] = bufferization.alloc_tensor() : tensor<256xf16>
      // CHECK-SINGLE-NEXT: %[[SEL_COPY:.*]] = hivm.hir.copy ins(%[[SELECT]] : tensor<256xf16>) outs(%[[SEL_ALLOC]] : tensor<256xf16>)
      // CHECK-SINGLE-NEXT: scf.yield %[[SEL_COPY]] : tensor<256xf16>
      scf.yield %7 : tensor<256xf16>
    }
    // CHECK-INIT: scf.yield %[[IF_RESULT]] : tensor<256xf16>
    // CHECK-SINGLE: %[[IF_ALLOC:.*]] = bufferization.alloc_tensor() : tensor<256xf16>
    // CHECK-SINGLE-NEXT: %[[IF_COPY:.*]] = hivm.hir.copy ins(%[[IF_RESULT]] : tensor<256xf16>) outs(%[[IF_ALLOC]] : tensor<256xf16>)
    // CHECK-SINGLE-NEXT: scf.yield %[[IF_COPY]] : tensor<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  // CHECK-SINGLE-NOT: = hivm.hir.copy
  // CHECK-SINGLE: return
  return %2 : tensor<256xf16>
}

// -----

// The upper bound is not constant, so the loop may execute zero times and the
// result may still be the init. Yielding buffer1 then conflicts with that
// read, and the yield is copied.
// CHECK-INIT-LABEL: func.func @for_yield_other(
// CHECK-INIT-NOT: = hivm.hir.copy
// CHECK-INIT: return

// CHECK-SINGLE-LABEL: func.func @for_yield_other(
// CHECK-DOUBLE-LABEL: func.func @for_yield_other(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @for_yield_other(%src0: tensor<16xf32>, %src1: tensor<16xf32>, %x: index) -> tensor<16xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %empty0 = tensor.empty() : tensor<16xf32>
  // CHECK-SINGLE: %[[BUF0:.*]] = hivm.hir.load ins(%{{.*}}
  %buffer0 = hivm.hir.load ins(%src0 : tensor<16xf32>) outs(%empty0 : tensor<16xf32>) -> tensor<16xf32>
  %empty1 = tensor.empty() : tensor<16xf32>
  // CHECK-SINGLE: %[[BUF1:.*]] = hivm.hir.load ins(%{{.*}}
  %buffer1 = hivm.hir.load ins(%src1 : tensor<16xf32>) outs(%empty1 : tensor<16xf32>) -> tensor<16xf32>
  // CHECK-SINGLE: scf.for {{.*}} iter_args(%{{.*}} = %[[BUF0]])
  %r = scf.for %i = %c0 to %x step %c1 iter_args(%iter = %buffer0) -> (tensor<16xf32>) {
    // The yielded buffer is copied right before the yield.
    // CHECK-SINGLE-NOT: = hivm.hir.copy
    // CHECK-SINGLE: %[[ALLOC:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
    // CHECK-SINGLE-NEXT: %[[COPIED:.*]] = hivm.hir.copy ins(%[[BUF1]] : tensor<16xf32>) outs(%[[ALLOC]] : tensor<16xf32>)
    // CHECK-SINGLE-NEXT: scf.yield %[[COPIED]] : tensor<16xf32>
    scf.yield %buffer1 : tensor<16xf32>
  }
  return %r : tensor<16xf32>
}

// -----

// The bounds are constant and the trip count is non-zero, so the init is not
// read. buffer1 is written after buffer0, and neither tensor is copied.
// CHECK-INIT-LABEL: func.func @for_yield_other_constant(
// CHECK-INIT-NOT: = hivm.hir.copy
// CHECK-INIT: return

// CHECK-SINGLE-LABEL: func.func @for_yield_other_constant(
// CHECK-DOUBLE-LABEL: func.func @for_yield_other_constant(
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @for_yield_other_constant(%src0: tensor<16xf32>, %src1: tensor<16xf32>) -> tensor<16xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %empty0 = tensor.empty() : tensor<16xf32>
  // CHECK-SINGLE: %[[BUF0:.*]] = hivm.hir.load ins(%{{.*}}
  %buffer0 = hivm.hir.load ins(%src0 : tensor<16xf32>) outs(%empty0 : tensor<16xf32>) -> tensor<16xf32>
  %empty1 = tensor.empty() : tensor<16xf32>
  // CHECK-SINGLE: %[[BUF1:.*]] = hivm.hir.load ins(%{{.*}}
  %buffer1 = hivm.hir.load ins(%src1 : tensor<16xf32>) outs(%empty1 : tensor<16xf32>) -> tensor<16xf32>
  // CHECK-SINGLE: scf.for {{.*}} iter_args(%{{.*}} = %[[BUF0]])
  %r = scf.for %i = %c0 to %c2 step %c1 iter_args(%iter = %buffer0) -> (tensor<16xf32>) {
    // No copy is inserted: the init is not read and the yield reuses buffer1.
    // CHECK-SINGLE-NOT: = hivm.hir.copy
    // CHECK-SINGLE: scf.yield %[[BUF1]] : tensor<16xf32>
    scf.yield %buffer1 : tensor<16xf32>
  }
  return %r : tensor<16xf32>
}
