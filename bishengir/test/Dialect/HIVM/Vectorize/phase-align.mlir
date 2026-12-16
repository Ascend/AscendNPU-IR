// RUN: bishengir-opt %s \
// RUN:   --hacc-append-device-spec=target=Ascend960DT_968B7 \
// RUN:   --hivm-vectorize=phase=align --verify-each | FileCheck %s

// The align phase protects vector-function allocation layouts from stride
// padding. Only rank-2-or-higher non-i1 allocations passed to a vector
// function are marked with skip_stride_align_for_vload; unrelated allocations
// and rank-2-or-higher i1 predicate allocations are left for MarkStrideAlign.

module {
  func.func private @vf(
      %src: memref<8x16xf32, #hivm.address_space<ub>>,
      %dst: memref<8x16xf32, #hivm.address_space<ub>>)
      attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %v = memref.load %src[%c0, %c0]
        : memref<8x16xf32, #hivm.address_space<ub>>
    memref.store %v, %dst[%c0, %c0]
        : memref<8x16xf32, #hivm.address_space<ub>>
    return
  }

  func.func private @vf_pred(
      %pred: memref<47x16xi1, #hivm.address_space<ub>>)
      attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %true = arith.constant true
    memref.store %true, %pred[%c0, %c0]
        : memref<47x16xi1, #hivm.address_space<ub>>
    return
  }

  func.func @caller() {
    %wide = memref.alloc() : memref<8x16xf32, #hivm.address_space<ub>>
    %unused = memref.alloc() : memref<16xf32, #hivm.address_space<ub>>
    %pred = memref.alloc() : memref<47x16xi1, #hivm.address_space<ub>>
    call @vf(%wide, %wide)
        : (memref<8x16xf32, #hivm.address_space<ub>>,
           memref<8x16xf32, #hivm.address_space<ub>>) -> ()
    call @vf_pred(%pred)
        : (memref<47x16xi1, #hivm.address_space<ub>>) -> ()
    return
  }
}

// CHECK-LABEL: func.func @caller(
// CHECK: %[[WIDE:.*]] = memref.alloc()
// CHECK-SAME: memref<8x16xf32, #hivm.address_space<ub>>
// CHECK-NEXT: annotation.mark %[[WIDE]]
// CHECK-SAME: hivm.skip_stride_align_for_vload
// CHECK: %[[UNUSED:.*]] = memref.alloc()
// CHECK-SAME: memref<16xf32, #hivm.address_space<ub>>
// CHECK-NOT: annotation.mark %[[UNUSED]]
// CHECK: %[[PRED:.*]] = memref.alloc()
// CHECK-SAME: memref<47x16xi1, #hivm.address_space<ub>>
// CHECK-NEXT: annotation.mark %[[PRED]]
// CHECK-NOT: hivm.skip_stride_align_for_vload
// CHECK-SAME: hivm.stride_align_dims = array<i32: 1>
// CHECK-SAME: hivm.stride_align_value_in_byte = array<i32: 32>
// CHECK: call @vf(%[[WIDE]], %[[WIDE]])
// CHECK: call @vf_pred(%[[PRED]])
