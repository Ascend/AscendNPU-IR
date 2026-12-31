// RUN: bishengir-opt -ave-promote-i1-blocks %s | FileCheck %s

// The singleton access is in bounds, but its local-index coefficient cannot
// be represented in int64_t: INT64_MAX * 2. Decline promotion safely.
// CHECK-LABEL: func.func @reject_coefficient_overflow
// CHECK: scf.for
// CHECK-NOT: iter_args
// CHECK-NOT: ave.hir.vload <NORM>
// CHECK: ave.hir.masked_store <NORM_B8>
func.func @reject_coefficient_overflow(%value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %buf = memref.alloc() : memref<1xi1, strided<[9223372036854775807]>, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %i = %c0 to %c2 step %c1 {
    %dst = memref.subview %buf[0] [1] [2] : memref<1xi1, strided<[9223372036854775807]>, #hivm.address_space<ub>> to memref<1xi1, strided<[-2]>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %dst[%c0], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[-2]>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}
