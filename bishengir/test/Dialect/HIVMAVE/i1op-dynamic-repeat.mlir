// RUN: bishengir-opt -ave-promote-i1-blocks %s | FileCheck %s

// The counter does not affect the address. min(n, 0) <= 0 < 1 <= max(n, 1)
// proves nonemptiness while both loop bounds remain dynamic.
// CHECK-LABEL: func.func @dynamic_repeat
// CHECK: %[[SEED:.*]] = ave.hir.vload <NORM>
// CHECK: %[[RESULT:.*]] = scf.for {{.*}} iter_args({{.*}} = %[[SEED]])
// CHECK-NOT: ave.hir.vload
// CHECK-NOT: ave.hir.masked_store
// CHECK: ave.hir.preg.psel <b8>
// CHECK: scf.yield
// CHECK: ave.hir.masked_store <NORM_B8> {{.*}}, %[[RESULT]]
func.func @dynamic_repeat(%n: index, %value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %lb = arith.minsi %n, %c0 : index
  %ub = arith.maxsi %n, %c1 : index
  %buf = memref.alloc() : memref<256xi1, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %repeat = %lb to %ub step %c1 {
    %dst = memref.subview %buf[0] [1] [1] : memref<256xi1, #hivm.address_space<ub>> to memref<1xi1, strided<[1]>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %dst[%c0], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1]>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

// A fixed address alone does not justify unconditional accesses for an empty
// or potentially empty loop.
// CHECK-LABEL: func.func @possibly_empty_repeat
// CHECK: scf.for
// CHECK-NOT: iter_args
// CHECK-NOT: ave.hir.vload <NORM>
// CHECK: ave.hir.masked_store <NORM_B8>
func.func @possibly_empty_repeat(%n: index, %value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %buf = memref.alloc() : memref<256xi1, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for %repeat = %c0 to %n step %c1 {
    %dst = memref.subview %buf[0] [1] [1] : memref<256xi1, #hivm.address_space<ub>> to memref<1xi1, strided<[1]>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %dst[%c0], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1]>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

// Signed -1 < 0, but unsigned -1 is maximal: this loop is empty.
// Constant bounds isolate the unsignedCmp guard from range-inference precision.
// CHECK-LABEL: func.func @reject_unsigned_empty_repeat
// CHECK-NOT: ave.hir.vload
// CHECK: scf.for unsigned
// CHECK-NOT: iter_args
// CHECK-NOT: ave.hir.vload <NORM>
// CHECK: ave.hir.masked_store <NORM_B8>
func.func @reject_unsigned_empty_repeat(%value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %cminus1 = arith.constant -1 : index
  %buf = memref.alloc() : memref<256xi1, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  scf.for unsigned %repeat = %cminus1 to %c0 step %c1 {
    %dst = memref.subview %buf[0] [1] [1] : memref<256xi1, #hivm.address_space<ub>> to memref<1xi1, strided<[1]>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %dst[%c0], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1]>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}

// Do not infer nonemptiness using signed or non-wrapping arithmetic.
// CHECK-LABEL: func.func @reject_wrapping_bound
// CHECK-NOT: iter_args
// CHECK: scf.for
// CHECK-NOT: iter_args
// CHECK-NOT: ave.hir.vload <NORM>
// CHECK: ave.hir.masked_store <NORM_B8>
func.func @reject_wrapping_bound(%n: index, %value: vector<256xi1>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %buf = memref.alloc() : memref<256xi1, #hivm.address_space<ub>>
  %mask = ave.hir.pge <VL1> : vector<256xi1>
  %ub = arith.addi %n, %c1 : index
  scf.for %repeat = %n to %ub step %c1 {
    %dst = memref.subview %buf[0] [1] [1] : memref<256xi1, #hivm.address_space<ub>> to memref<1xi1, strided<[1]>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B8> %dst[%c0], %mask, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1]>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi1>
  }
  return
}
