// RUN: bishengir-opt -ave-promote-i1-blocks -ave-i1op-soft-impl -analyze-vector-layout %s | FileCheck %s --check-prefix=LAYOUT
// RUN: bishengir-opt -ave-promote-i1-blocks %s | FileCheck %s

// LAYOUT-LABEL: func.func @preserve_iter_args
// LAYOUT: scf.for {{.*}} iter_args({{.*}}) -> (index, vector<256xi1
// LAYOUT: scf.yield {{.*}} : index, vector<256xi1
// LAYOUT: return {{.*}} : index

// Existing loop state and its live result survive addition of the block state.
// CHECK-LABEL: func.func @preserve_iter_args
// CHECK: %[[SEED:.*]] = ave.hir.vload <NORM>
// CHECK: %[[RESULT:.*]]:2 = scf.for {{.*}} iter_args(%[[ACC:.*]] = %{{.*}}, %[[BLOCK:.*]] = %[[SEED]]) -> (index, vector<256xi1>)
// CHECK: %[[NEXT:.*]] = arith.addi %[[ACC]],
// CHECK: %[[UPDATED:.*]] = ave.hir.preg.psel <b8> {{.*}}, %[[BLOCK]],
// CHECK: scf.yield %[[NEXT]], %[[UPDATED]] : index, vector<256xi1>
// CHECK: ave.hir.masked_store <NORM_B8> {{.*}}, %[[RESULT]]#1
// CHECK: return %[[RESULT]]#0 : index
func.func @preserve_iter_args(%value: vector<256xi1>) -> index attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<256xi1, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  %result = scf.for %i = %c0 to %c16 step %c1 iter_args(%acc = %c0) -> index {
    %next = arith.addi %acc, %c1 : index
    ave.hir.masked_store <NORM_B8> %buf[%i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<256xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
    scf.yield %next : index
  }
  return %result : index
}

// Both sibling nests must be visited after the first replacement.
// CHECK-LABEL: func.func @independent_nests
// CHECK: %[[SEED1:.*]] = ave.hir.vload <NORM>
// CHECK: %[[R1:.*]] = scf.for {{.*}} iter_args({{.*}} = %[[SEED1]])
// CHECK: ave.hir.masked_store <NORM_B8> {{.*}}, %[[R1]]
// CHECK: %[[SEED2:.*]] = ave.hir.vload <NORM>
// CHECK: %[[R2:.*]] = scf.for {{.*}} iter_args({{.*}} = %[[SEED2]])
// CHECK: ave.hir.masked_store <NORM_B8> {{.*}}, %[[R2]]
func.func @independent_nests(%value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<256xi1, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %i = %c0 to %c16 step %c1 {
    ave.hir.masked_store <NORM_B8> %buf[%i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<256xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  scf.for %i = %c0 to %c16 step %c1 {
    ave.hir.masked_store <NORM_B8> %buf[%i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<256xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

func.func private @unknown_effect()

// CHECK-LABEL: func.func @reject_call
// CHECK-NOT: iter_args
// CHECK: scf.for
// CHECK-NOT: iter_args
// CHECK: return
func.func @reject_call(%value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<256xi1, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %i = %c0 to %c16 step %c1 {
    ave.hir.masked_store <NORM_B8> %buf[%i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<256xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
    func.call @unknown_effect() : () -> ()
    ave.hir.masked_store <NORM_B8> %buf[%i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<256xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

// CHECK-LABEL: func.func @reject_barrier
// CHECK-NOT: iter_args
// CHECK: scf.for
// CHECK-NOT: iter_args
// CHECK: return
func.func @reject_barrier(%value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<256xi1, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %i = %c0 to %c16 step %c1 {
    ave.hir.masked_store <NORM_B8> %buf[%i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<256xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
    hivm.hir.pipe_barrier[<PIPE_ALL>]
    ave.hir.masked_store <NORM_B8> %buf[%i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<256xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

// Both views share one allocation. Without the byte observer the inner loop
// must promote, ensuring that the negative case reaches interference analysis.
// CHECK-LABEL: func.func @reject_byte_alias
// CHECK: scf.for {{.*}} iter_args({{.*}}) -> (memref<256xi1
// CHECK: scf.for
// CHECK-NOT: iter_args
// CHECK: return
func.func @reject_byte_alias(%value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %guard = arith.constant true
  %bytes = memref.alloc() : memref<32xi8, #hivm.address_space<ub>>
  %bits = memref.view %bytes[%c0][] : memref<32xi8, #hivm.address_space<ub>> to memref<256xi1, #hivm.address_space<ub>>
  %sink = memref.alloc() : memref<1xi8, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  %carried = scf.for %outer = %c0 to %c1 step %c1 iter_args(%buf = %bits) -> memref<256xi1, #hivm.address_space<ub>> {
    scf.if %guard {
    scf.for %i = %c0 to %c16 step %c1 {
      ave.hir.masked_store <NORM_B8> %buf[%i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<256xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
      %byte = memref.load %bytes[%c0] : memref<32xi8, #hivm.address_space<ub>>
      memref.store %byte, %sink[%c0] : memref<1xi8, #hivm.address_space<ub>>
      ave.hir.masked_store <NORM_B8> %buf[%i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<256xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
    }
    }
    scf.yield %buf : memref<256xi1, #hivm.address_space<ub>>
  }
  return
}

// CHECK-LABEL: func.func @promote_without_byte_observer
// CHECK: %[[SEED:.*]] = ave.hir.vload <NORM>
// CHECK: scf.for {{.*}} iter_args({{.*}} = %[[SEED]]) -> (vector<256xi1>)
// CHECK: ave.hir.preg.psel <b8>
// CHECK: ave.hir.masked_store <NORM_B8>
func.func @promote_without_byte_observer(%value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %guard = arith.constant true
  %bytes = memref.alloc() : memref<32xi8, #hivm.address_space<ub>>
  %bits = memref.view %bytes[%c0][] : memref<32xi8, #hivm.address_space<ub>> to memref<256xi1, #hivm.address_space<ub>>
  %sink = memref.alloc() : memref<1xi8, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  %carried = scf.for %outer = %c0 to %c1 step %c1 iter_args(%buf = %bits) -> memref<256xi1, #hivm.address_space<ub>> {
    scf.if %guard {
    scf.for %i = %c0 to %c16 step %c1 {
      ave.hir.masked_store <NORM_B8> %buf[%i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<256xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
      ave.hir.masked_store <NORM_B8> %buf[%i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<256xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
    }
    }
    scf.yield %buf : memref<256xi1, #hivm.address_space<ub>>
  }
  return
}

// An unranked alias is a memory observer even when the ranked sink is disjoint.
// CHECK-LABEL: func.func @reject_unranked_observer
// CHECK-NOT: iter_args
// CHECK: return
func.func @reject_unranked_observer(%value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<256xi1, #hivm.address_space<ub>>
  %sink = memref.alloc() : memref<256xi1, #hivm.address_space<ub>>
  %alias = memref.cast %buf : memref<256xi1, #hivm.address_space<ub>> to memref<*xi1, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %i = %c0 to %c16 step %c1 {
    ave.hir.masked_store <NORM_B8> %buf[%i], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<256xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
    memref.copy %alias, %sink : memref<*xi1, #hivm.address_space<ub>> to memref<256xi1, #hivm.address_space<ub>>
  }
  return
}
