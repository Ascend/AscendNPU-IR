// RUN: bishengir-opt -optimize-reduction-loop -split-input-file %s | FileCheck %s
// RUN: bishengir-opt -optimize-reduction-loop='max-split=2' -split-input-file %s | FileCheck %s --check-prefix=DEPTH

// Preserve masks, independent accumulators and the remainder result.
// For dynamic_ub and dynamic_min_max, callers must provide input storage
// readable through ceil(ub / 64) * 64 elements when ub > 0.
// vload reads full vectors; vsel only excludes tail lanes from the reduction.
// This test checks that splitting preserves the input loop's load behavior.
// CHECK-LABEL: func.func @dynamic_ub(
// CHECK-SAME: %[[INPUT:[^:]+]]: memref<?xi32, #hivm.address_space<ub>>, %[[UB:[^:]+]]: index)
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[STEP:.*]] = arith.constant 64 : index
// CHECK-DAG: %[[INIT:.*]] = arith.constant dense<0> : vector<64xi32>
// CHECK: %[[SPAN:.*]] = arith.muli %{{.*}}, %[[STEP]] : index
// CHECK: %[[REM_LB:.*]] = arith.addi %[[SPAN]], %[[SPAN]] : index
// CHECK: %[[SPLIT:.*]]:2 = scf.for %[[IV:.*]] = %[[C0]] to %[[SPAN]] step %[[STEP]] iter_args(%[[ACC0:.*]] = %[[INIT]], %[[ACC1:.*]] = %[[INIT]])
// CHECK: %[[SECOND_IV:.*]] = arith.addi %[[IV]], %[[SPAN]] : index
// CHECK: %[[LEN0:.*]] = arith.subi %[[UB]], %[[IV]] : index
// CHECK: %[[MASK0:.*]] = ave.hir.pltm %[[C0]], %[[LEN0]]
// CHECK: %[[LOAD0:.*]] = ave.hir.vload <NORM> %[[INPUT]][%[[IV]]]
// CHECK: %[[VALID0:.*]] = ave.hir.vsel %[[MASK0]], %[[LOAD0]], %[[INIT]]
// CHECK: %[[NEXT0:.*]] = ave.hir.vadd %[[VALID0]], %[[ACC0]],
// CHECK: %[[LEN1:.*]] = arith.subi %[[UB]], %[[SECOND_IV]] : index
// CHECK: %[[MASK1:.*]] = ave.hir.pltm %[[C0]], %[[LEN1]]
// CHECK: %[[LOAD1:.*]] = ave.hir.vload <NORM> %[[INPUT]][%[[SECOND_IV]]]
// CHECK: %[[VALID1:.*]] = ave.hir.vsel %[[MASK1]], %[[LOAD1]], %[[INIT]]
// CHECK: %[[NEXT1:.*]] = ave.hir.vadd %[[VALID1]], %[[ACC1]],
// CHECK: scf.yield %[[NEXT0]], %[[NEXT1]]
// CHECK: } {reductionLoop, splitDepth = 1 : i64}
// CHECK: %[[COMBINED:.*]] = ave.hir.vadd %[[SPLIT]]#0, %[[SPLIT]]#1
// CHECK: %[[RESULT:.*]] = scf.for %[[REM_IV:.*]] = %[[REM_LB]] to %[[UB]] step %[[STEP]] iter_args(%[[REM_ACC:.*]] = %[[COMBINED]])
// CHECK: %[[REM_LEN:.*]] = arith.subi %[[UB]], %[[REM_IV]] : index
// CHECK: %[[REM_MASK:.*]] = ave.hir.pltm %[[C0]], %[[REM_LEN]]
// CHECK: %[[REM_LOAD:.*]] = ave.hir.vload <NORM> %[[INPUT]][%[[REM_IV]]]
// CHECK: %[[REM_VALID:.*]] = ave.hir.vsel %[[REM_MASK]], %[[REM_LOAD]], %[[INIT]]
// CHECK: %[[REM_NEXT:.*]] = ave.hir.vadd %[[REM_VALID]], %[[REM_ACC]],
// CHECK: scf.yield %[[REM_NEXT]]
// CHECK-NEXT: }{{$}}
// CHECK: return %[[RESULT]] : vector<64xi32>

// At depth two, combine four accumulators through two untagged remainders.
// DEPTH-LABEL: func.func @dynamic_ub(
// DEPTH: %[[SPLIT:.*]]:4 = scf.for
// DEPTH: } {reductionLoop, splitDepth = 2 : i64}
// DEPTH: %[[PAIR0:.*]] = ave.hir.vadd %[[SPLIT]]#0, %[[SPLIT]]#1
// DEPTH: %[[PAIR1:.*]] = ave.hir.vadd %[[SPLIT]]#2, %[[SPLIT]]#3
// DEPTH: %[[REM2:.*]]:2 = scf.for %{{.*}} iter_args(%{{.*}} = %[[PAIR0]], %{{.*}} = %[[PAIR1]])
// DEPTH: scf.yield
// DEPTH-NEXT: }{{$}}
// DEPTH: %[[COMBINED:.*]] = ave.hir.vadd %[[REM2]]#0, %[[REM2]]#1
// DEPTH: %[[RESULT:.*]] = scf.for %{{.*}} iter_args(%{{.*}} = %[[COMBINED]])
// DEPTH: scf.yield
// DEPTH-NEXT: }{{$}}
// DEPTH: return %[[RESULT]] : vector<64xi32>
func.func @dynamic_ub(%input: memref<?xi32, #hivm.address_space<ub>>, %ub: index) -> vector<64xi32> {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %init = arith.constant dense<0> : vector<64xi32>
  %all = ave.hir.pge <ALL> : vector<64xi1>
  %result = scf.for %iv = %c0 to %ub step %c64 iter_args(%acc = %init) -> vector<64xi32> {
    %remaining = arith.subi %ub, %iv : index
    %mask = ave.hir.pltm %c0, %remaining : vector<64xi1>
    %value = ave.hir.vload <NORM> %input[%iv] : memref<?xi32, #hivm.address_space<ub>> into vector<64xi32>
    %valid = ave.hir.vsel %mask, %value, %init : vector<64xi1>, vector<64xi32>
    %next = ave.hir.vadd %valid, %acc, %all {reductionOp} : vector<64xi32>, vector<64xi1>
    scf.yield %next : vector<64xi32>
  } {reductionLoop}
  return %result : vector<64xi32>
}

// -----

// Compare the bounds before selecting the unsigned distance: ub - lb may
// overflow. Check the calculation once, including both endpoints' lb offset.
// CHECK-LABEL: func.func @dynamic_lb_ub(
// CHECK-SAME: %[[LB:[^:]+]]: index, %[[UB:[^:]+]]: index)
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[STEP:.*]] = arith.constant 64 : index
// CHECK: %[[NONEMPTY:.*]] = arith.cmpi sgt, %[[UB]], %[[LB]] : index
// CHECK: %[[DISTANCE:.*]] = arith.subi %[[UB]], %[[LB]] : index
// CHECK: %[[CLAMPED:.*]] = arith.select %[[NONEMPTY]], %[[DISTANCE]], %[[C0]] : index
// CHECK: %[[FULL:.*]] = arith.divui %[[CLAMPED]], %[[STEP]] : index
// CHECK: %[[HALF:.*]] = arith.divui %[[FULL]], %[[C2]] : index
// CHECK: %[[SPAN:.*]] = arith.muli %[[HALF]], %[[STEP]] : index
// CHECK: %[[MAIN_UB:.*]] = arith.addi %[[LB]], %[[SPAN]] : index
// CHECK: %[[REM_LB:.*]] = arith.addi %[[MAIN_UB]], %[[SPAN]] : index
// CHECK: %{{.*}}:2 = scf.for %{{.*}} = %[[LB]] to %[[MAIN_UB]] step %[[STEP]]
// CHECK: %{{.*}} = scf.for %{{.*}} = %[[REM_LB]] to %[[UB]] step %[[STEP]]

// Both split levels and their remainders must retain the dynamic lb offset.
// DEPTH-LABEL: func.func @dynamic_lb_ub(
// DEPTH-SAME: %[[LB:[^:]+]]: index, %[[UB:[^:]+]]: index)
// DEPTH-DAG: %[[C0:.*]] = arith.constant 0 : index
// DEPTH-DAG: %[[STEP:.*]] = arith.constant 64 : index
// DEPTH: %[[SPAN1:.*]] = arith.muli %{{.*}}, %[[STEP]] : index
// DEPTH: %[[MAIN_UB1:.*]] = arith.addi %[[LB]], %[[SPAN1]] : index
// DEPTH: %[[REM_LB1:.*]] = arith.addi %[[MAIN_UB1]], %[[SPAN1]] : index
// DEPTH: %[[SPAN2:.*]] = arith.muli %{{.*}}, %[[STEP]] : index
// DEPTH: %[[MAIN_UB2:.*]] = arith.addi %[[LB]], %[[SPAN2]] : index
// DEPTH: %[[REM_LB2:.*]] = arith.addi %[[MAIN_UB2]], %[[SPAN2]] : index
// DEPTH: %[[SPLIT:.*]]:4 = scf.for %{{.*}} = %[[LB]] to %[[MAIN_UB2]] step %[[STEP]] iter_args(%{{.*}} = %[[C0]], %{{.*}} = %[[C0]], %{{.*}} = %[[C0]], %{{.*}} = %[[C0]])
// DEPTH: } {reductionLoop, splitDepth = 2 : i64}
// DEPTH: %[[PAIR0:.*]] = arith.addi %[[SPLIT]]#0, %[[SPLIT]]#1 : index
// DEPTH: %[[PAIR1:.*]] = arith.addi %[[SPLIT]]#2, %[[SPLIT]]#3 : index
// DEPTH: %[[REM2:.*]]:2 = scf.for %{{.*}} = %[[REM_LB2]] to %[[MAIN_UB1]] step %[[STEP]] iter_args(%{{.*}} = %[[PAIR0]], %{{.*}} = %[[PAIR1]])
// DEPTH: scf.yield
// DEPTH-NEXT: }{{$}}
// DEPTH: %[[COMBINED:.*]] = arith.addi %[[REM2]]#0, %[[REM2]]#1 : index
// DEPTH: %[[RESULT:.*]] = scf.for %{{.*}} = %[[REM_LB1]] to %[[UB]] step %[[STEP]] iter_args(%{{.*}} = %[[COMBINED]])
// DEPTH: scf.yield
// DEPTH-NEXT: }{{$}}
// DEPTH: return %[[RESULT]] : index
func.func @dynamic_lb_ub(%lb: index, %ub: index) -> index {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %result = scf.for %iv = %lb to %ub step %c64 iter_args(%acc = %c0) -> index {
    %next = arith.addi %acc, %iv {reductionOp} : index
    scf.yield %next : index
  } {reductionLoop}
  return %result : index
}

// -----

// Match distinct combiners to yield order, even though max precedes min.
// CHECK-LABEL: func.func @dynamic_min_max(
// CHECK-DAG: %[[MIN_INIT:.*]] = arith.constant dense<-1> : vector<64xi32>
// CHECK-DAG: %[[MAX_INIT:.*]] = arith.constant dense<0> : vector<64xi32>
// CHECK: %[[SPLIT:.*]]:4 = scf.for %{{.*}} iter_args(%[[MIN0:.*]] = %[[MIN_INIT]], %[[MIN1:.*]] = %[[MIN_INIT]], %[[MAX0:.*]] = %[[MAX_INIT]], %[[MAX1:.*]] = %[[MAX_INIT]])
// CHECK: %[[NEXT_MAX0:.*]] = ave.hir.vumax %{{.*}}, %[[MAX0]],
// CHECK: %[[NEXT_MIN0:.*]] = ave.hir.vumin %{{.*}}, %[[MIN0]],
// CHECK: %[[NEXT_MAX1:.*]] = ave.hir.vumax %{{.*}}, %[[MAX1]],
// CHECK: %[[NEXT_MIN1:.*]] = ave.hir.vumin %{{.*}}, %[[MIN1]],
// CHECK: scf.yield %[[NEXT_MIN0]], %[[NEXT_MIN1]], %[[NEXT_MAX0]], %[[NEXT_MAX1]]
// CHECK: %[[MIN:.*]] = ave.hir.vumin %[[SPLIT]]#0, %[[SPLIT]]#1
// CHECK: %[[MAX:.*]] = ave.hir.vumax %[[SPLIT]]#2, %[[SPLIT]]#3
// CHECK: %[[RESULT:.*]]:2 = scf.for %{{.*}} iter_args(%[[REM_MIN:.*]] = %[[MIN]], %[[REM_MAX:.*]] = %[[MAX]])
// CHECK: %[[REM_NEXT_MAX:.*]] = ave.hir.vumax %{{.*}}, %[[REM_MAX]],
// CHECK: %[[REM_NEXT_MIN:.*]] = ave.hir.vumin %{{.*}}, %[[REM_MIN]],
// CHECK: scf.yield %[[REM_NEXT_MIN]], %[[REM_NEXT_MAX]]
// CHECK-NEXT: }{{$}}
// CHECK: return %[[RESULT]]#0, %[[RESULT]]#1

// At depth two, keep all min/max pairs in yield order through both remainders.
// DEPTH-LABEL: func.func @dynamic_min_max(
// DEPTH-DAG: %[[MIN_INIT:.*]] = arith.constant dense<-1> : vector<64xi32>
// DEPTH-DAG: %[[MAX_INIT:.*]] = arith.constant dense<0> : vector<64xi32>
// DEPTH: %[[SPLIT:.*]]:8 = scf.for
// DEPTH-SAME: iter_args(%[[MIN00:.*]] = %[[MIN_INIT]], %[[MIN01:.*]] = %[[MIN_INIT]], %[[MIN10:.*]] = %[[MIN_INIT]], %[[MIN11:.*]] = %[[MIN_INIT]], %[[MAX00:.*]] = %[[MAX_INIT]], %[[MAX01:.*]] = %[[MAX_INIT]], %[[MAX10:.*]] = %[[MAX_INIT]], %[[MAX11:.*]] = %[[MAX_INIT]])
// DEPTH: %[[NEXT_MAX00:.*]] = ave.hir.vumax %{{.*}}, %[[MAX00]],
// DEPTH: %[[NEXT_MIN00:.*]] = ave.hir.vumin %{{.*}}, %[[MIN00]],
// DEPTH: %[[NEXT_MAX10:.*]] = ave.hir.vumax %{{.*}}, %[[MAX10]],
// DEPTH: %[[NEXT_MIN10:.*]] = ave.hir.vumin %{{.*}}, %[[MIN10]],
// DEPTH: %[[NEXT_MAX01:.*]] = ave.hir.vumax %{{.*}}, %[[MAX01]],
// DEPTH: %[[NEXT_MIN01:.*]] = ave.hir.vumin %{{.*}}, %[[MIN01]],
// DEPTH: %[[NEXT_MAX11:.*]] = ave.hir.vumax %{{.*}}, %[[MAX11]],
// DEPTH: %[[NEXT_MIN11:.*]] = ave.hir.vumin %{{.*}}, %[[MIN11]],
// DEPTH: scf.yield %[[NEXT_MIN00]], %[[NEXT_MIN01]], %[[NEXT_MIN10]], %[[NEXT_MIN11]], %[[NEXT_MAX00]], %[[NEXT_MAX01]], %[[NEXT_MAX10]], %[[NEXT_MAX11]]
// DEPTH-NEXT: } {reductionLoop, splitDepth = 2 : i64}
// DEPTH: %[[MIN_PAIR0:.*]] = ave.hir.vumin %[[SPLIT]]#0, %[[SPLIT]]#1
// DEPTH: %[[MIN_PAIR1:.*]] = ave.hir.vumin %[[SPLIT]]#2, %[[SPLIT]]#3
// DEPTH: %[[MAX_PAIR0:.*]] = ave.hir.vumax %[[SPLIT]]#4, %[[SPLIT]]#5
// DEPTH: %[[MAX_PAIR1:.*]] = ave.hir.vumax %[[SPLIT]]#6, %[[SPLIT]]#7
// DEPTH: %[[REM2:.*]]:4 = scf.for
// DEPTH-SAME: iter_args(%[[REM_MIN0:.*]] = %[[MIN_PAIR0]], %[[REM_MIN1:.*]] = %[[MIN_PAIR1]], %[[REM_MAX0:.*]] = %[[MAX_PAIR0]], %[[REM_MAX1:.*]] = %[[MAX_PAIR1]])
// DEPTH: %[[REM_NEXT_MAX0:.*]] = ave.hir.vumax %{{.*}}, %[[REM_MAX0]],
// DEPTH: %[[REM_NEXT_MIN0:.*]] = ave.hir.vumin %{{.*}}, %[[REM_MIN0]],
// DEPTH: %[[REM_NEXT_MAX1:.*]] = ave.hir.vumax %{{.*}}, %[[REM_MAX1]],
// DEPTH: %[[REM_NEXT_MIN1:.*]] = ave.hir.vumin %{{.*}}, %[[REM_MIN1]],
// DEPTH: scf.yield %[[REM_NEXT_MIN0]], %[[REM_NEXT_MIN1]], %[[REM_NEXT_MAX0]], %[[REM_NEXT_MAX1]]
// DEPTH-NEXT: }{{$}}
// DEPTH: %[[MIN:.*]] = ave.hir.vumin %[[REM2]]#0, %[[REM2]]#1
// DEPTH: %[[MAX:.*]] = ave.hir.vumax %[[REM2]]#2, %[[REM2]]#3
// DEPTH: %[[RESULT:.*]]:2 = scf.for
// DEPTH-SAME: iter_args(%[[REM_MIN:.*]] = %[[MIN]], %[[REM_MAX:.*]] = %[[MAX]])
// DEPTH: %[[REM_NEXT_MAX:.*]] = ave.hir.vumax %{{.*}}, %[[REM_MAX]],
// DEPTH: %[[REM_NEXT_MIN:.*]] = ave.hir.vumin %{{.*}}, %[[REM_MIN]],
// DEPTH: scf.yield %[[REM_NEXT_MIN]], %[[REM_NEXT_MAX]]
// DEPTH-NEXT: }{{$}}
// DEPTH: return %[[RESULT]]#0, %[[RESULT]]#1
func.func @dynamic_min_max(%input: memref<?xi32, #hivm.address_space<ub>>, %ub: index) -> (vector<64xi32>, vector<64xi32>) {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %min_init = arith.constant dense<-1> : vector<64xi32>
  %max_init = arith.constant dense<0> : vector<64xi32>
  %all = ave.hir.pge <ALL> : vector<64xi1>
  %result:2 = scf.for %iv = %c0 to %ub step %c64
      iter_args(%min = %min_init, %max = %max_init) -> (vector<64xi32>, vector<64xi32>) {
    %remaining = arith.subi %ub, %iv : index
    %mask = ave.hir.pltm %c0, %remaining : vector<64xi1>
    %value = ave.hir.vload <NORM> %input[%iv] : memref<?xi32, #hivm.address_space<ub>> into vector<64xi32>
    %max_valid = ave.hir.vsel %mask, %value, %max_init : vector<64xi1>, vector<64xi32>
    %min_valid = ave.hir.vsel %mask, %value, %min_init : vector<64xi1>, vector<64xi32>
    %next_max = ave.hir.vumax %max_valid, %max, %all {reductionOp} : vector<64xi32>, vector<64xi1>
    %next_min = ave.hir.vumin %min_valid, %min, %all {reductionOp} : vector<64xi32>, vector<64xi1>
    scf.yield %next_min, %next_max : vector<64xi32>, vector<64xi32>
  } {reductionLoop}
  return %result#0, %result#1 : vector<64xi32>, vector<64xi32>
}
