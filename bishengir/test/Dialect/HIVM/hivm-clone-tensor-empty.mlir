// RUN: bishengir-opt %s -hivm-clone-tensor-empty -split-input-file | FileCheck %s
// RUN: bishengir-opt %s -hivm-clone-tensor-empty -split-input-file --mlir-print-debuginfo | FileCheck %s --check-prefix=LOC
// RUN: bishengir-opt -one-shot-bufferize="allow-return-allocs-from-loops" %s | FileCheck %s --check-prefix=NO-CLONE
// RUN: bishengir-opt -hivm-clone-tensor-empty -one-shot-bufferize="allow-return-allocs-from-loops" %s | FileCheck %s --check-prefix=CLONE

// -----
module {
  func.func @test_clone_tensor_fixpipe(%arg1 : tensor<16x16xf16>,
                                     %arg2 : tensor<16x16xf16>,
                                     %arg3 : tensor<16x16xf16>) -> tensor<16x16xf16> {
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    %0 = tensor.empty() : tensor<16x16xf16>
    // CHECK: tensor.empty() : tensor<16x16xf16>
    %1 = hivm.hir.copy ins(%arg1 : tensor<16x16xf16>) outs(%0 : tensor<16x16xf16>) -> tensor<16x16xf16>
    // CHECK: tensor.empty() : tensor<16x16xf16>
    %2 = hivm.hir.copy ins(%arg2 : tensor<16x16xf16>) outs(%0 : tensor<16x16xf16>) -> tensor<16x16xf16>
    %c_init = tensor.empty() : tensor<16x16xf32>
    // CHECK: tensor.empty() : tensor<16x16xf32>
    %4 = hivm.hir.mmadL1 ins(%1, %2, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%c_init : tensor<16x16xf32>) -> tensor<16x16xf32>
    // CHECK: tensor.empty() : tensor<16x16xf16>
    %5 = hivm.hir.fixpipe {enable_nz2nd, pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>} ins(%4 : tensor<16x16xf32>) outs(%0 : tensor<16x16xf16>) -> tensor<16x16xf16>
    %6 = hivm.hir.copy ins(%5 : tensor<16x16xf16>) outs(%arg3 : tensor<16x16xf16>) -> tensor<16x16xf16>
    return %6 : tensor<16x16xf16>
  }
}

// -----
module {
  func.func @test_clone_tensor_empty_static(%arg1 : tensor<4096xf16>,
                                     %arg2 : tensor<4096xf16>,
                                     %arg3 : tensor<4096xf16>) -> tensor<4096xf16> {
    %0 = tensor.empty() : tensor<4096xf16>
    %2 = tensor.empty() : tensor<4096xf16>
    %6 = tensor.empty() : tensor<4096xf16>
    // CHECK: tensor.empty() : tensor<4096xf16>
    %1 = hivm.hir.copy ins(%arg1 : tensor<4096xf16>) outs(%0 : tensor<4096xf16>) -> tensor<4096xf16>
    // CHECK: tensor.empty() : tensor<4096xf16>
    %3 = hivm.hir.copy ins(%arg2 : tensor<4096xf16>) outs(%2 : tensor<4096xf16>) -> tensor<4096xf16>
    // CHECK: tensor.empty() : tensor<4096xf16>
    %4 = hivm.hir.vmul ins(%1, %3 : tensor<4096xf16>, tensor<4096xf16>)
    outs(%6 : tensor<4096xf16>) -> tensor<4096xf16>
    // CHECK: tensor.empty() : tensor<4096xf16>
    %5 = hivm.hir.vrec ins(%4 : tensor<4096xf16>) outs(%0 : tensor<4096xf16>) -> tensor<4096xf16>
    %7 = hivm.hir.copy ins(%5 : tensor<4096xf16>) outs(%arg3 : tensor<4096xf16>) -> tensor<4096xf16>
    return %5 : tensor<4096xf16>
  }
}

// -----
module {
  func.func @test_clone_tensor_empty_dynamic(%arg0 : index, %arg1 : tensor<?x4096xf16>,
                                     %arg2 : tensor<?x4096xf16>,
                                     %arg3 : tensor<?x4096xf16>) -> tensor<?x4096xf16> {
    %0 = tensor.empty(%arg0) : tensor<?x4096xf16>
    %2 = tensor.empty(%arg0) : tensor<?x4096xf16>
    %6 = tensor.empty(%arg0) : tensor<?x4096xf16>
    // CHECK: tensor.empty(%arg0) : tensor<?x4096xf16>
    %1 = hivm.hir.copy ins(%arg1 : tensor<?x4096xf16>) outs(%0 : tensor<?x4096xf16>) -> tensor<?x4096xf16>
    // CHECK: tensor.empty(%arg0) : tensor<?x4096xf16>
    %3 = hivm.hir.copy ins(%arg2 : tensor<?x4096xf16>) outs(%2 : tensor<?x4096xf16>) -> tensor<?x4096xf16>
    // CHECK: tensor.empty(%arg0) : tensor<?x4096xf16>
    %4 = hivm.hir.vmul ins(%1, %3 : tensor<?x4096xf16>, tensor<?x4096xf16>)
    outs(%6 : tensor<?x4096xf16>) -> tensor<?x4096xf16>
    // CHECK: tensor.empty(%arg0) : tensor<?x4096xf16>
    %5 = hivm.hir.vrec ins(%4 : tensor<?x4096xf16>) outs(%0 : tensor<?x4096xf16>) -> tensor<?x4096xf16>
    %7 = hivm.hir.copy ins(%5 : tensor<?x4096xf16>) outs(%arg3 : tensor<?x4096xf16>) -> tensor<?x4096xf16>
    return %5 : tensor<?x4096xf16>
  }
}

// -----
// CHECK-LABEL: func.func @while_kernel
#map = affine_map<()[s0] -> (s0 + 128)>
#map1 = affine_map<()[s0, s1] -> (s0 - s1)>
func.func @while_kernel(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32) {
  %c1_i32 = arith.constant 1 : i32
  %cst = arith.constant 0.000000e+00 : f32
  %c128_i32 = arith.constant 128 : i32
  %c0_i32 = arith.constant 0 : i32
  %c8_i32 = arith.constant 8 : i32
  %c0 = arith.constant 0 : index
  hivm.hir.set_ctrl false at ctrl[60]
  hivm.hir.set_ctrl true at ctrl[48]
  %0 = arith.muli %arg5, %arg6 : i32
  %1 = arith.muli %0, %arg7 : i32
  annotation.mark %1 {logical_block_num} : i32
  %2 = hivm.hir.get_block_idx -> i64
  %3 = arith.trunci %2 : i64 to i32
  %4 = arith.muli %arg7, %arg6 : i32
  %5 = arith.divsi %3, %4 : i32
  %6 = arith.remsi %5, %arg5 : i32
  %7 = tensor.empty() : tensor<128xf32>
  %8 = tensor.empty() : tensor<128xf32>
  %9 = arith.muli %6, %c128_i32 : i32
  %10 = arith.index_cast %9 : i32 to index
  %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%10], sizes: [128], strides: [1] : memref<?xf32> to memref<128xf32, strided<[1], offset: ?>>
  %alloc = memref.alloc() : memref<128xf32>
  %11 = affine.apply #map()[%10]
  %12 = arith.index_cast %arg4 : i32 to index
  %13 = arith.maxsi %10, %12 : index
  %14 = arith.minsi %11, %13 : index
  %15 = affine.apply #map1()[%14, %10]
  %subview = memref.subview %reinterpret_cast[0] [%15] [1] : memref<128xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
  %subview_0 = memref.subview %alloc[0] [%15] [1] : memref<128xf32> to memref<?xf32>
  hivm.hir.load ins(%subview : memref<?xf32, strided<[1], offset: ?>>) outs(%subview_0 : memref<?xf32>) pad_mode = <PadValue> pad_value = %cst : f32 left_padding_num = %c0 : index
  %16 = bufferization.to_tensor %alloc restrict writable : memref<128xf32>
  %17:2 = scf.while (%arg8 = %16, %arg9 = %c0_i32) : (tensor<128xf32>, i32) -> (tensor<128xf32>, i32) {
    %18 = arith.cmpi slt, %arg9, %c8_i32 : i32
    scf.condition(%18) %arg8, %arg9 : tensor<128xf32>, i32
  } do {
  ^bb0(%arg8: tensor<128xf32>, %arg9: i32):
    // CHECK: tensor.empty() : tensor<128xf32>
    // CHECK: hivm.hir.vadd
    %18 = hivm.hir.vadd ins(%arg8, %7 : tensor<128xf32>, tensor<128xf32>) outs(%8 : tensor<128xf32>) -> tensor<128xf32>
    %19 = arith.addi %arg9, %c1_i32 : i32
    scf.yield %18, %19 : tensor<128xf32>, i32
  }
  %reinterpret_cast_1 = memref.reinterpret_cast %arg3 to offset: [%10], sizes: [128], strides: [1] : memref<?xf32> to memref<128xf32, strided<[1], offset: ?>>
  %extracted_slice = tensor.extract_slice %17#0[0] [%15] [1] : tensor<128xf32> to tensor<?xf32>
  %subview_2 = memref.subview %reinterpret_cast_1[0] [%15] [1] : memref<128xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
  hivm.hir.store ins(%extracted_slice : tensor<?xf32>) outs(%subview_2 : memref<?xf32, strided<[1], offset: ?>>)
  return
}

// -----
// NO-CLONE-LABEL: test_sink_empty
// CLONE-LABEL: test_sink_empty
func.func @test_sink_empty() -> tensor<16xf32>{
  %c0 = arith.constant 0 : i32
  %ci = arith.constant 0.0 : f32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  // NO-CLONE: memref.alloc
  // CLONE: memref.alloc
  %empty = tensor.empty() : tensor<16xf32>
  %init = hivm.hir.vbrc ins(%ci:f32) outs(%empty:tensor<16xf32>) -> tensor<16xf32>
  // NO-CLONE: memref.alloc
  // NO-CLONE: memref.copy
  // NO-CLONE: scf.for

  // CLONE: scf.for
  // CLONE: memref.alloc
  // CLONE-NOT: memref.copy
  %ret = scf.for %i = %c0 to %c2 step %c1 iter_args(%arg0 = %init) -> tensor<16xf32> : i32 {
    %res = hivm.hir.vabs ins(%arg0 : tensor<16xf32>) outs(%empty : tensor<16xf32>) -> tensor<16xf32>
    scf.yield %res : tensor<16xf32>
  }

  return %ret : tensor<16xf32>
}

// -----
// CHECK-LABEL: func.func @rewrite_tensor_before_use
// CHECK: scf.for %[[IV:.*]] = %c0 to %c4096 step %c1
// CHECK:   %[[EMP:.*]] = tensor.empty() : tensor<1xi32>
// CHECK:   %[[INS:.*]] = tensor.insert %c42_i32 into %[[EMP]][%c0] : tensor<1xi32>

func.func @rewrite_tensor_before_use(%arg0: memref<?xi32>) {
  %c42_i32 = arith.constant 42 : i32
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4096 = arith.constant 4096 : index
  %7 = tensor.empty() : tensor<1xi32>
  scf.for %arg1 = %c0 to %c4096 step %c1 {
    %inserted = tensor.insert %c42_i32 into %7[%c0] : tensor<1xi32>
    %reinterpret_cast =
      memref.reinterpret_cast %arg0 to offset: [%arg1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
      hivm.hir.store ins(%inserted : tensor<1xi32>) outs(%reinterpret_cast : memref<1xi32, strided<[1], offset: ?>>)
    }
  return
}

// -----
// CHECK-LABEL: func.func @clone_tensor_empty_with_annotation
// NO-CLONE-LABEL: func.func @clone_tensor_empty_with_annotation
// CLONE-LABEL: func.func @clone_tensor_empty_with_annotation
// This test verifies that annotation.mark is copied when cloning tensor.empty.
// The original tensor.empty has annotation.mark, and each cloned copy should
// also have the annotation.mark copied.
// CHECK: tensor.empty() : tensor<16x16xf16>
// CHECK: annotation.mark {{.*}} {buffer_size_in_byte = 4096 : i64}
// CHECK: tensor.empty() : tensor<16x16xf16>
// CHECK: annotation.mark {{.*}} {buffer_size_in_byte = 4096 : i64}
// CHECK: hivm.hir.copy
// NO-CLONE: memref.alloc() {{.*}} : memref<16x16xf16>
// NO-CLONE: annotation.mark {{.*}} {buffer_size_in_byte = 4096 : i64}
// CLONE: memref.alloc() {{.*}} : memref<16x16xf16>
// CLONE: annotation.mark {{.*}} {buffer_size_in_byte = 4096 : i64}
module {
  func.func @clone_tensor_empty_with_annotation(%arg0 : tensor<16x16xf16>,
                                                %arg1 : tensor<16x16xf16>,
                                                %arg2 : tensor<16x16xf16>) -> tensor<16x16xf16> {
    %0 = tensor.empty() : tensor<16x16xf16>
    annotation.mark %0 {buffer_size_in_byte = 4096 : i64} : tensor<16x16xf16>
    %1 = hivm.hir.copy ins(%arg0 : tensor<16x16xf16>) outs(%0 : tensor<16x16xf16>) -> tensor<16x16xf16>
    %2 = hivm.hir.copy ins(%arg1 : tensor<16x16xf16>) outs(%0 : tensor<16x16xf16>) -> tensor<16x16xf16>
    %3 = hivm.hir.copy ins(%2 : tensor<16x16xf16>) outs(%arg2 : tensor<16x16xf16>) -> tensor<16x16xf16>
    return %1 : tensor<16x16xf16>
  }

  // The same mark dominates only the second use of the shared destination.
  // Capture the actual outs operands, ignoring unused clones. CHECK-SAME
  // requires the consumer to come last in each DAG group, after its mark.
  // CHECK-LABEL: func.func @marks_at_each_use(
  // CHECK: %[[ORIG:.*]] = tensor.empty()
  // CHECK-DAG: %[[ADD:.*]] = hivm.hir.vadd ins(%arg1, %arg1 : {{.*}}) outs(%[[FIRST:[0-9]+]] :
  // CHECK-DAG: %[[FIRST]] = tensor.empty()
  // CHECK-DAG: annotation.mark %[[FIRST]] {buffer_size_in_byte = 64 : i64} : tensor<16xf32>
  // CHECK-SAME: -> tensor<16xf32>
  // CHECK: %[[EXTENT:.*]] = arith.addi %arg0, %arg0
  // CHECK: annotation.mark %[[ORIG]] {buffer_size_in_byte = 64 : i64, test.keep = 1 : i64} keys = ["test.dynamic"] values = [%[[EXTENT]] : index]
  // CHECK-DAG: %[[MUL:.*]] = hivm.hir.vmul ins(%arg1, %arg1 : {{.*}}) outs(%[[SECOND:[0-9]+]] :
  // CHECK-DAG: %[[SECOND]] = tensor.empty()
  // CHECK-DAG: annotation.mark %[[SECOND]] {buffer_size_in_byte = 64 : i64, test.keep = 1 : i64} keys = ["test.dynamic"] values = [%[[EXTENT]] : index]
  // CHECK-SAME: -> tensor<16xf32>
  // CHECK: return %[[ADD]], %[[MUL]] :
  func.func @marks_at_each_use(%n: index, %x: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
    %init = tensor.empty() : tensor<16xf32>
    %a = hivm.hir.vadd ins(%x, %x : tensor<16xf32>, tensor<16xf32>)
        outs(%init : tensor<16xf32>) -> tensor<16xf32>
    %extent = arith.addi %n, %n : index
    annotation.mark %init {buffer_size_in_byte = 64 : i64, test.keep = 1 : i64} keys = ["test.dynamic"] values = [%extent : index] : tensor<16xf32>
    %b = hivm.hir.vmul ins(%x, %x : tensor<16xf32>, tensor<16xf32>)
        outs(%init : tensor<16xf32>) -> tensor<16xf32>
    return %a, %b : tensor<16xf32>, tensor<16xf32>
  }
}

// -----
// LOC-LABEL: func.func @test_clone_tensor_empty_loc
func.func @test_clone_tensor_empty_loc(%arg0: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
  // Both ops consume the same tensor.empty (as CSE would leave it); the cloned
  // empties must carry the location of their own consumer.
  %0 = tensor.empty() : tensor<16xf32> loc("a")
  // LOC: %[[EMPTY_A:.*]] = tensor.empty() : tensor<16xf32> loc(#[[LA:loc[0-9]+]])
  // LOC: hivm.hir.vmul{{.*}}outs(%[[EMPTY_A]] : tensor<16xf32>) -> tensor<16xf32> loc(#[[LA]])
  %1 = hivm.hir.vmul ins(%arg0, %arg0 : tensor<16xf32>, tensor<16xf32>) outs(%0 : tensor<16xf32>) -> tensor<16xf32> loc("a")
  // LOC: %[[EMPTY_B:.*]] = tensor.empty() : tensor<16xf32> loc(#[[LB:loc[0-9]+]])
  // LOC: hivm.hir.vadd{{.*}}outs(%[[EMPTY_B]] : tensor<16xf32>) -> tensor<16xf32> loc(#[[LB]])
  %2 = hivm.hir.vadd ins(%arg0, %arg0 : tensor<16xf32>, tensor<16xf32>) outs(%0 : tensor<16xf32>) -> tensor<16xf32> loc("b")
  // LOC: return %{{.*}} : tensor<16xf32>, tensor<16xf32>
  return %1, %2 : tensor<16xf32>, tensor<16xf32>
}
// LOC-DAG: #[[LA]] = loc("a")
// LOC-DAG: #[[LB]] = loc("b")
