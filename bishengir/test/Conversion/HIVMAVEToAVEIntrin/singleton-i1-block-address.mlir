// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend960DT_968B7 -ave-i1op-soft-impl -hivm-complex-reduction-intermediate-lowering -canonicalize -analyze-vector-layout -ave-normalize-ops -remove-vector-layout-attr -convert-hivmave-to-ave-intrin -expand-strided-metadata -finalize-memref-to-llvm -convert-func-to-llvm -reconcile-unrealized-casts -canonicalize -cse | bishengir-translate -mlir-to-llvmir | FileCheck %s --check-prefixes=CHECK,A6
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9579 -ave-i1op-soft-impl -hivm-complex-reduction-intermediate-lowering -canonicalize -analyze-vector-layout -ave-normalize-ops -remove-vector-layout-attr -convert-hivmave-to-ave-intrin -expand-strided-metadata -finalize-memref-to-llvm -convert-func-to-llvm -reconcile-unrealized-casts -canonicalize -cse | bishengir-translate -mlir-to-llvmir | FileCheck %s --check-prefixes=CHECK,A5

// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9579 -ave-i1op-soft-impl -canonicalize -cse | FileCheck %s --check-prefixes=DYN,DYN5
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend960DT_968B7 -ave-i1op-soft-impl -canonicalize -cse | FileCheck %s --check-prefixes=DYN,DYN6

// Source element 259 with a five-bit descriptor offset selects bit 264.
// Copy it to bit 261. Both predicate blocks start at bit 256 (byte 32).
// The destination read and write must use the same block to preserve its other bits.
// CHECK-LABEL: define internal ptc_simdvf void @copy_singleton(
// A6: %[[INPUT:[0-9]+]] = getelementptr i8, {{.*}}, i64 32
// A5: %[[INPUT:[0-9]+]] = getelementptr i1, {{.*}}, i32 32
// CHECK: call <256 x i1> @llvm.hivm.plds.b8(ptr addrspace(6) %[[INPUT]],
// CHECK: @llvm.hivm.plt.b8.v300(i32 9)
// CHECK: @llvm.hivm.plt.b8.v300(i32 8)
// A6: %[[OUTPUT:[0-9]+]] = getelementptr i8, {{.*}}, i64 32
// A5: %[[OUTPUT:[0-9]+]] = getelementptr i1, {{.*}}, i32 32
// CHECK: call <256 x i1> @llvm.hivm.plds.b8(ptr addrspace(6) %[[OUTPUT]],
// CHECK: call void @llvm.hivm.psts.b8({{.*}}, ptr addrspace(6) %[[OUTPUT]],
func.func @copy_singleton(%input: memref<768xi1, strided<[1], offset: 5>, 6>, %output: memref<768xi1, 6>) attributes {hivm.vector_function} {
  %zero = arith.constant 0 : index
  %one = ave.hir.pge <VL1> : vector<256xi1>
  %in = memref.subview %input[259] [1] [1] : memref<768xi1, strided<[1], offset: 5>, 6> to memref<1xi1, strided<[1], offset: 264>, 6>
  %out = memref.subview %output[261] [1] [1] : memref<768xi1, 6> to memref<1xi1, strided<[1], offset: 261>, 6>
  %v = ave.hir.vload <NORM> %in[%zero] {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1], offset: 264>, 6> into vector<256xi1>
  ave.hir.masked_store <NORM_B8> %out[%zero], %one, %v {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1], offset: 261>, 6>, vector<256xi1>, vector<256xi1>
  return
}

// CHECK-LABEL: define internal ptc_simdvf void @load_byte_aligned_singleton(
// A6: %[[BLOCK:[0-9]+]] = getelementptr i8, {{.*}}, i64 32
// A5: %[[BLOCK:[0-9]+]] = getelementptr i1, {{.*}}, i32 32
// CHECK: call <256 x i1> @llvm.hivm.plds.b8(ptr addrspace(6) %[[BLOCK]],
// CHECK: @llvm.hivm.plt.b8.v300(i32 9)
// CHECK: @llvm.hivm.plt.b8.v300(i32 8)
func.func @load_byte_aligned_singleton(%input: memref<1xi1, strided<[1], offset: 264>, 6>, %output: memref<256xi1, 6>) attributes {hivm.vector_function} {
  %zero = arith.constant 0 : index
  %all = ave.hir.pge <ALL> : vector<256xi1>
  %value = ave.hir.vload <NORM> %input[%zero] {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1], offset: 264>, 6> into vector<256xi1>
  ave.hir.masked_store <NORM_B8> %output[%zero], %all, %value : memref<256xi1, 6>, vector<256xi1>, vector<256xi1>
  return
}

// DYN-LABEL: func.func @load_dynamic_singleton(
// DYN: %[[ROOT:[^,]+]], %[[OFF:[^,]+]], {{.*}} = memref.extract_strided_metadata %arg0
// DYN: %[[END:.*]] = arith.addi %[[OFF]], %c1 : index
// DYN: %[[VIEW:.*]] = memref.reinterpret_cast %[[ROOT]] to offset: [0], sizes: [%[[END]]]
// DYN: %[[POS:.*]] = arith.index_cast %[[OFF]] : index to i32
// DYN: %[[NUM:.*]] = arith.divsi %[[POS]], %c256_i32
// DYN: %[[BITS:.*]] = arith.muli %[[NUM]], %c256_i32
// DYN: %[[REM:.*]] = arith.subi %[[POS]], %[[BITS]]
// DYN5: %[[BYTES:.*]] = arith.divsi %[[BITS]], %c8_i32
// DYN5: %[[BASE:.*]] = arith.index_cast %[[BYTES]] : i32 to index
// DYN6: %[[BASE:.*]] = arith.index_cast %[[BITS]] : i32 to index
// DYN: %[[LANE:.*]] = arith.index_cast %[[REM]] : i32 to index
// DYN: ave.hir.vload <NORM> %[[VIEW]][%[[BASE]]]
// DYN: %[[NEXT:.*]] = arith.addi %[[LANE]], %c1 : index
// DYN: ave.hir.plt %[[NEXT]] :
// DYN: ave.hir.plt %[[LANE]] :
func.func @load_dynamic_singleton(%input: memref<1xi1, strided<[1], offset: ?>, 6>, %output: memref<256xi1, 6>) attributes {hivm.vector_function} {
  %zero = arith.constant 0 : index
  %all = ave.hir.pge <ALL> : vector<256xi1>
  %value = ave.hir.vload <NORM> %input[%zero] {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1], offset: ?>, 6> into vector<256xi1>
  ave.hir.masked_store <NORM_B8> %output[%zero], %all, %value : memref<256xi1, 6>, vector<256xi1>, vector<256xi1>
  return
}

// CHECK-LABEL: define internal ptc_simdvf void @load_reinterpreted_singleton(
// CHECK-NOT: udiv
// A6: %[[CASTBLOCK:[0-9]+]] = getelementptr i8, {{.*}}, i64 32
// A5: %[[CASTBLOCK:[0-9]+]] = getelementptr i1, {{.*}}, i32 32
// CHECK: call <256 x i1> @llvm.hivm.plds.b8(ptr addrspace(6) %[[CASTBLOCK]],
// CHECK: @llvm.hivm.plt.b8.v300(i32 9)
// CHECK: @llvm.hivm.plt.b8.v300(i32 8)
// DYN-LABEL: func.func @load_reinterpreted_singleton(
// DYN: memref.reinterpret_cast {{.*}} to offset: [0], sizes: [265]
func.func @load_reinterpreted_singleton(%source: memref<768xi1, strided<[1], offset: ?>, 6>, %output: memref<256xi1, 6>) attributes {hivm.vector_function} {
  %zero = arith.constant 0 : index
  %all = ave.hir.pge <ALL> : vector<256xi1>
  %input = memref.reinterpret_cast %source to offset: [264], sizes: [1], strides: [1] : memref<768xi1, strided<[1], offset: ?>, 6> to memref<1xi1, strided<[1], offset: 264>, 6>
  %value = ave.hir.vload <NORM> %input[%zero] {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1], offset: 264>, 6> into vector<256xi1>
  ave.hir.masked_store <NORM_B8> %output[%zero], %all, %value : memref<256xi1, 6>, vector<256xi1>, vector<256xi1>
  return
}

// CHECK-LABEL: define internal ptc_simdvf void @store_singleton_root(
// A6: %[[DST:[0-9]+]] = getelementptr i8, {{.*}}, i64 32
// A5: %[[DST:[0-9]+]] = getelementptr i1, {{.*}}, i32 32
// CHECK: call <256 x i1> @llvm.hivm.plds.b8(ptr addrspace(6) %[[DST]],
// CHECK: @llvm.hivm.plt.b8.v300(i32 9)
// CHECK: @llvm.hivm.plt.b8.v300(i32 8)
// CHECK: call void @llvm.hivm.psts.b8({{.*}}, ptr addrspace(6) %[[DST]],
func.func @store_singleton_root(%input: memref<256xi1, 6>, %output: memref<1xi1, strided<[1], offset: 264>, 6>) attributes {hivm.vector_function} {
  %zero = arith.constant 0 : index
  %one = ave.hir.pge <VL1> : vector<256xi1>
  %value = ave.hir.vload <NORM> %input[%zero] : memref<256xi1, 6> into vector<256xi1>
  ave.hir.masked_store <NORM_B8> %output[%zero], %one, %value {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xi1, strided<[1], offset: 264>, 6>, vector<256xi1>, vector<256xi1>
  return
}
