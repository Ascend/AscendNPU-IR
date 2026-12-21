// RUN: split-file %s %t
// RUN: bishengir-opt %t/ops.mlir -hacc-append-device-spec=target=Ascend950PR_9579 -convert-hivm-to-std | FileCheck %s --implicit-check-not=llvm.call
// RUN: bishengir-opt %t/ops.mlir -hacc-append-device-spec=target=Ascend960 -convert-hivm-to-std | FileCheck %s --implicit-check-not=llvm.call
// RUN: bishengir-opt %t/ops.mlir -hacc-append-device-spec=target=Ascend950PR_9579 -convert-hivm-to-std -convert-hivm-to-llvm -reconcile-unrealized-casts | FileCheck %s --check-prefix=ABI
// RUN: bishengir-opt %t/ops.mlir -inline | FileCheck %s --check-prefix=INLINE
// RUN: not bishengir-opt %t/block.mlir -hacc-append-device-spec=target=Ascend910B1 -convert-hivm-to-std 2>&1 | FileCheck %s --check-prefix=BLOCK-ERROR
// RUN: not bishengir-opt %t/merge.mlir -hacc-append-device-spec=target=Ascend910B1 -convert-hivm-to-std 2>&1 | FileCheck %s --check-prefix=MERGE-ERROR
// RUN: not bishengir-opt %t/pairs.mlir -hacc-append-device-spec=target=Ascend910B1 -convert-hivm-to-std 2>&1 | FileCheck %s --check-prefix=PAIRS-ERROR
// RUN: not bishengir-opt %t/pairs.mlir -hacc-append-device-spec=target=Ascend310B1 -convert-hivm-to-std 2>&1 | FileCheck %s --check-prefix=PAIRS-ERROR

// ABI-DAG: llvm.func @_mlir_ciface_vbs_1d_float
// ABI-DAG: llvm.func @_mlir_ciface_mergesort_1d_float
// ABI-DAG: llvm.func @_mlir_ciface_sort_pairs_1d_float
// ABI-DAG: llvm.func @_mlir_ciface_vbs_1d_half
// ABI-DAG: llvm.func @_mlir_ciface_mergesort_1d_half
// ABI-DAG: llvm.func @_mlir_ciface_sort_pairs_1d_half

//--- ops.mlir
#ub = #hivm.address_space<ub>
!scores = memref<96xf32, strided<[1], offset: 8>, #ub>
!indices = memref<96xi32, #ub>
!pairs = memref<192xf32, #ub>
!scratch = memref<192xi32, #ub>

// Three blocks, with a separate merge stage. Check the packed buffer order.
// CHECK-LABEL: @blocks(
// CHECK-SAME: [[S:%[^:]+]]: {{[^%]*}}, [[I:%[^:]+]]: {{[^%]*}}, [[B:%[^:]+]]:
func.func private @blocks(%s: !scores, %i: !indices, %b: !pairs, %d: !pairs) {
  // CHECK-DAG: [[SC:%[^ ]+]] = memref.cast [[S]] :
  // CHECK-DAG: [[IC:%[^ ]+]] = memref.cast [[I]] :
  // CHECK-DAG: [[BC:%[^ ]+]] = memref.cast [[B]] : memref<192xf32,
  // CHECK-DAG: call @vbs_1d_float([[SC]], [[IC]], [[BC]])
  // CHECK-DAG: [[LEN:%[^ ]+]] = arith.constant 32 : i64
  // CHECK: call @mergesort_1d_float({{.*}}, [[LEN]])
  hivm.hir.vbs32 %s, %i into %b : !scores, !indices, !pairs
  hivm.hir.mergesort %b into %d run_size = 32 : !pairs, !pairs
  return
}

// INLINE-LABEL: func.func @caller(
// INLINE-NOT: call @blocks
// INLINE: hivm.hir.vbs32 {{.*}} into [[BUF:%[^ ]+]]
// INLINE: hivm.hir.mergesort [[BUF]] into {{.*}} run_size = 32
func.func @caller(%s: !scores, %i: !indices, %b: !pairs, %d: !pairs) {
  call @blocks(%s, %i, %b, %d) : (!scores, !indices, !pairs, !pairs) -> ()
  return
}

// CHECK-LABEL: func.func @sort_pairs(
// CHECK-SAME: [[S:%[^:]+]]: {{[^%]*}}, [[I:%[^:]+]]: {{[^%]*}}, [[D:%[^:]+]]: {{[^%]*}}, [[W:%[^:]+]]:
func.func @sort_pairs(%s: !scores, %i: !indices, %d: !pairs, %w: !scratch) {
  // CHECK-DAG: [[SC:%[^ ]+]] = memref.cast [[S]] :
  // CHECK-DAG: [[IC:%[^ ]+]] = memref.cast [[I]] :
  // CHECK-DAG: [[DC:%[^ ]+]] = memref.cast [[D]] : memref<192xf32,
  // CHECK-DAG: [[WC:%[^ ]+]] = memref.cast [[W]] : memref<192xi32,
  // CHECK: call @sort_pairs_1d_float([[SC]], [[IC]], [[DC]], [[WC]])
  hivm.hir.vsort_pairs ins(%s, %i : !scores, !indices) outs(%d : !pairs) scratch(%w : !scratch)
  return
}

// VBS32 needs 257 repeats. A separate four-way merge also exceeds 255 groups.
!blocks = memref<16448xf32, #ub>
// CHECK-LABEL: func.func @large_batches(
func.func @large_batches(%s: memref<8224xf32, #ub>, %i: memref<8256xi32, #ub>,
                         %b: !blocks, %d: memref<16512xf32, #ub>) {
  // CHECK: call @vbs_1d_float(
  // CHECK: call @mergesort_1d_float(
  hivm.hir.vbs32 %s, %i into %b : memref<8224xf32, #ub>, memref<8256xi32, #ub>, !blocks
  hivm.hir.mergesort %b into %d run_size = 1 : !blocks, memref<16512xf32, #ub>
  return
}

// FP16 pairs use four f16 elements. Check the full-sort and per-run limits.
!half_scores = memref<8192xf16, strided<[1], offset: 16>, #ub>
!half_pairs = memref<32768xf16, #ub>
!runs = memref<32760xf16, strided<[1], offset: 4>, #ub>
// CHECK-LABEL: func.func @half_limits(
func.func @half_limits(%s: !half_scores, %i: memref<8192xi32, #ub>, %d: !half_pairs,
                       %w: memref<16384xi32, #ub>, %src: !runs) {
  // CHECK-DAG: call @vbs_1d_half(
  // CHECK-DAG: call @sort_pairs_1d_half(
  // CHECK-DAG: [[MAX:%[^ ]+]] = arith.constant 4095 : i64
  // CHECK: call @mergesort_1d_half({{.*}}, [[MAX]])
  hivm.hir.vbs32 %s, %i into %d : !half_scores, memref<8192xi32, #ub>, !half_pairs
  hivm.hir.vsort_pairs ins(%s, %i : !half_scores, memref<8192xi32, #ub>)
      outs(%d : !half_pairs) scratch(%w : memref<16384xi32, #ub>)
  hivm.hir.mergesort %src into %d run_size = 4095 : !runs, !half_pairs
  return
}

//--- block.mlir
#ub = #hivm.address_space<ub>
func.func @block(%s: memref<32xf32, #ub>, %i: memref<32xi32, #ub>, %d: memref<64xf32, #ub>)
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
  // BLOCK-ERROR: failed to legalize operation 'hivm.hir.vbs32'
  hivm.hir.vbs32 %s, %i into %d : memref<32xf32, #ub>, memref<32xi32, #ub>, memref<64xf32, #ub>
  return
}

//--- merge.mlir
!buf = memref<128xf32, #hivm.address_space<ub>>
func.func @merge(%s: !buf, %d: !buf)
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
  // MERGE-ERROR: failed to legalize operation 'hivm.hir.mergesort'
  hivm.hir.mergesort %s into %d run_size = 32 : !buf, !buf
  return
}

//--- pairs.mlir
#ub = #hivm.address_space<ub>
!buf = memref<64xi32, #ub>
func.func @pairs(%s: memref<32xf32, #ub>, %i: !buf, %d: memref<64xf32, #ub>, %w: !buf)
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
  // PAIRS-ERROR: failed to legalize operation 'hivm.hir.vsort_pairs'
  hivm.hir.vsort_pairs ins(%s, %i : memref<32xf32, #ub>, !buf) outs(%d : memref<64xf32, #ub>) scratch(%w : !buf)
  return
}
