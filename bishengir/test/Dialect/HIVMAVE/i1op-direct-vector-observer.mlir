// RUN: bishengir-opt -ave-promote-i1-blocks %s | FileCheck %s

// A direct vector read observes the whole block and must prevent promotion.
// CHECK-LABEL: func.func @reject_direct_vector_read
// CHECK: scf.for
// CHECK-NOT: iter_args
// CHECK: ave.hir.vload <NORM>
// CHECK: ave.hir.masked_store <NORM_B8>
func.func @reject_direct_vector_read(%value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %buf = memref.alloc() : memref<256xi1, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %i = %c0 to %c16 step %c1 {
    %whole = ave.hir.vload <NORM> %buf[%c0] : memref<256xi1, #hivm.address_space<ub>> into vector<256xi1>
    ave.hir.masked_store <NORM_B8> %buf[%i], %mask, %whole {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<256xi1, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}
