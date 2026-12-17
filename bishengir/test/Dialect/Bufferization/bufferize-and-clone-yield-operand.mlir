// DEFINE: %{oneshot-analysis-options}=analysis-heuristic=top-down allow-return-allocs-from-loops bufferize-function-boundaries
// DEFINE: %{bufferize-options}=function-boundary-type-conversion=identity-layout-map unknown-type-conversion=identity-layout-map
// RUN: bishengir-opt %s -one-shot-bufferize="%{oneshot-analysis-options} %{bufferize-options}" -split-input-file | FileCheck %s
// RUN: bishengir-opt %s -tensor-copy-insertion="%{oneshot-analysis-options}" -hivm-decompose-alloc-tensor-copy \
// RUN:    -tensor-copy-insertion="%{oneshot-analysis-options}" -bufferize-module-op="%{bufferize-options}" \
// RUN:    -split-input-file | FileCheck %s --check-prefix=CHECK-DOUBLE

// -----
// CHECK-LABEL: func.func @test_clone_same_yield_operands
func.func @test_clone_same_yield_operands(%arg0: i32,
                                          %arg1 : tensor<256xf16>,
                                          %arg2 : tensor<256xf16>,
                                          %arg3 : tensor<256xf16>) -> (tensor<256xf16>, tensor<256xf16>, tensor<256xf16>) {
  %c1_i32 = arith.constant 1 : i32
  %0 = arith.cmpi eq, %arg0, %c1_i32 : i32
  %1:3 = scf.if %0 -> (tensor<256xf16>, tensor<256xf16>, tensor<256xf16>) {
    %2 = tensor.empty() : tensor<256xf16>
    %3 = tensor.empty() : tensor<256xf16>
    %4 = tensor.empty() : tensor<256xf16>
    %5 = hivm.hir.copy ins(%arg1 : tensor<256xf16>) outs(%2 : tensor<256xf16>) -> tensor<256xf16>
    %6 = hivm.hir.copy ins(%arg2 : tensor<256xf16>) outs(%3 : tensor<256xf16>) -> tensor<256xf16>
    %7 = hivm.hir.copy ins(%arg3 : tensor<256xf16>) outs(%4 : tensor<256xf16>) -> tensor<256xf16>
    scf.yield %5, %6, %7 : tensor<256xf16>, tensor<256xf16>, tensor<256xf16>
  } else {
    %2 = tensor.empty() : tensor<256xf16>
    // CHECK: } else {
    // CHECK: hivm.hir.copy ins(%arg1 : memref<256xf16>) outs(%[[ALLOC_0:.*]] : memref<256xf16>)
    %3 = hivm.hir.copy ins(%arg1 : tensor<256xf16>) outs(%2 : tensor<256xf16>) -> tensor<256xf16>
    // CHECK: memref.copy %[[ALLOC_0]], %[[ALLOC_1:.*]] : memref<256xf16> to memref<256xf16>
    // CHECK: memref.copy %[[ALLOC_0]], %[[ALLOC_2:.*]] : memref<256xf16> to memref<256xf16>
    // CHECK: scf.yield %[[ALLOC_1]], %[[ALLOC_2]], %[[ALLOC_0]] : memref<256xf16>, memref<256xf16>, memref<256xf16>
    scf.yield %3, %3, %3 : tensor<256xf16>, tensor<256xf16>, tensor<256xf16>
  }
  return %1#0, %1#1, %1#2 : tensor<256xf16>, tensor<256xf16>, tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_clone_use_after_SCFIf
func.func @test_clone_use_after_SCFIf(%arg0: i32, %arg1 : tensor<256xf16>,
                                      %arg2 : tensor<256xf16>) -> tensor<256xf16> {
  %c1_i32 = arith.constant 1 : i32
  %cst_0 = arith.constant 0.000000e+00 : f16
  %0 = tensor.empty() : tensor<256xf16>
  // CHECK: hivm.hir.vbrc ins({{.*}} : f16) outs(%[[ALLOC_0:.*]] : memref<256xf16>)
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = arith.cmpi eq, %arg0, %c1_i32 : i32
  %3 = scf.if %2 -> tensor<256xf16> {
    %4 = tensor.empty() : tensor<256xf16>
    %5 = hivm.hir.vadd ins(%arg1, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%4 : tensor<256xf16>) -> tensor<256xf16>
    scf.yield %5 : tensor<256xf16>
  } else {
    // CHECK: } else {
    // CHECK: memref.copy %[[ALLOC_0]], %[[ALLOC_1:.*]] : memref<256xf16> to memref<256xf16>
    // CHECK: scf.yield %[[ALLOC_1]] : memref<256xf16>
    scf.yield %1 : tensor<256xf16>
  }
  hivm.hir.debug {debugtype = "print", hex = false, prefix = " %1 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %1 : tensor<256xf16>
  return %3 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_clone_use_after_write_in_SCFIf
func.func @test_clone_use_after_write_in_SCFIf(%arg0: i32, %arg1 : tensor<256xf16>,
                                      %arg2 : tensor<256xf16>) -> tensor<256xf16> {
  %c1_i32 = arith.constant 1 : i32
  %cst_0 = arith.constant 0.000000e+00 : f16
  %0 = tensor.empty() : tensor<256xf16>
  // CHECK: hivm.hir.vbrc ins({{.*}} : f16) outs(%[[ALLOC_0:.*]] : memref<256xf16>)
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = arith.cmpi eq, %arg0, %c1_i32 : i32
  %3 = scf.if %2 -> tensor<256xf16> {
    %4 = tensor.empty() : tensor<256xf16>
    %5 = hivm.hir.vadd ins(%arg1, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%4 : tensor<256xf16>) -> tensor<256xf16>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %1 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %1 : tensor<256xf16>
    scf.yield %5 : tensor<256xf16>
  } else {
    // CHECK: } else {
    // CHECK: memref.copy %[[ALLOC_0]], %[[ALLOC_1:.*]] : memref<256xf16> to memref<256xf16>
    // CHECK: scf.yield %[[ALLOC_1]] : memref<256xf16>
    scf.yield %1 : tensor<256xf16>
  }
  return %3 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_not_clone_in_SCFIf
func.func @test_not_clone_in_SCFIf(%arg0: i32, %arg1 : tensor<256xf16>,
                                      %arg2 : tensor<256xf16>) -> tensor<256xf16> {
  %c1_i32 = arith.constant 1 : i32
  %cst_0 = arith.constant 0.000000e+00 : f16
  %0 = tensor.empty() : tensor<256xf16>
  // CHECK: hivm.hir.vbrc ins({{.*}} : f16) outs(%[[ALLOC_0:.*]] : memref<256xf16>)
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = arith.cmpi eq, %arg0, %c1_i32 : i32
  %3 = scf.if %2 -> tensor<256xf16> {
    %4 = tensor.empty() : tensor<256xf16>
    %5 = hivm.hir.vadd ins(%arg1, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%4 : tensor<256xf16>) -> tensor<256xf16>
    scf.yield %5 : tensor<256xf16>
  } else {
    // CHECK: } else {
    // CHECK: scf.yield %[[ALLOC_0]] : memref<256xf16>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %1 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %1 : tensor<256xf16>
    scf.yield %1 : tensor<256xf16>
  }
  return %3 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_not_clone_before_SCFIf
func.func @test_not_clone_before_SCFIf(%arg0: i32, %arg1 : tensor<256xf16>,
                                      %arg2 : tensor<256xf16>) -> tensor<256xf16> {
  %c1_i32 = arith.constant 1 : i32
  %cst_0 = arith.constant 0.000000e+00 : f16
  %0 = tensor.empty() : tensor<256xf16>
  // CHECK: hivm.hir.vbrc ins({{.*}} : f16) outs(%[[ALLOC_0:.*]] : memref<256xf16>)
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  hivm.hir.debug {debugtype = "print", hex = false, prefix = " %1 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %1 : tensor<256xf16>
  %2 = arith.cmpi eq, %arg0, %c1_i32 : i32
  %3 = scf.if %2 -> tensor<256xf16> {
    %4 = tensor.empty() : tensor<256xf16>
    %5 = hivm.hir.vadd ins(%arg1, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%4 : tensor<256xf16>) -> tensor<256xf16>
    scf.yield %5 : tensor<256xf16>
  } else {
    // CHECK: } else {
    // CHECK: scf.yield %[[ALLOC_0]] : memref<256xf16>
    scf.yield %1 : tensor<256xf16>
  }
  return %3 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_clone_double_SCFIf
func.func @test_clone_double_SCFIf(%arg0: i32, %arg1 : tensor<256xf16>,
                                      %arg2 : tensor<256xf16>) -> tensor<256xf16> {
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %cst_0 = arith.constant 0.000000e+00 : f16
  %0 = tensor.empty() : tensor<256xf16>
  // CHECK: hivm.hir.vbrc ins({{.*}} : f16) outs(%[[ALLOC_0:.*]] : memref<256xf16>)
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = arith.cmpi eq, %arg0, %c1_i32 : i32
  %3 = scf.if %2 -> tensor<256xf16> {
    %6 = tensor.empty() : tensor<256xf16>
    %7 = hivm.hir.vadd ins(%arg1, %arg1 : tensor<256xf16>, tensor<256xf16>) outs(%6 : tensor<256xf16>) -> tensor<256xf16>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %1 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %1 : tensor<256xf16>
    scf.yield %7 : tensor<256xf16>
  } else {
    // CHECK: } else {
    %6 = tensor.empty() : tensor<256xf16>
    %7 = hivm.hir.vadd ins(%arg2, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%6 : tensor<256xf16>) -> tensor<256xf16>
    scf.yield %7 : tensor<256xf16>
  }
  %4 = arith.cmpi eq, %arg0, %c2_i32 : i32
  %5 = scf.if %4 -> tensor<256xf16> {
    scf.yield %3 : tensor<256xf16>
  } else {
    // CHECK: } else {
    // CHECK: memref.copy %[[ALLOC_0]], %[[ALLOC_1:.*]] : memref<256xf16> to memref<256xf16>
    // CHECK: scf.yield %[[ALLOC_1]] : memref<256xf16>
    scf.yield %1 : tensor<256xf16>
  }
  return %5 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_clone_double_SCFIf_v1
func.func @test_clone_double_SCFIf_v1(%arg0: i32, %arg1 : tensor<256xf16>,
                                      %arg2 : tensor<256xf16>) -> tensor<256xf16> {
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %cst_0 = arith.constant 0.000000e+00 : f16
  %0 = tensor.empty() : tensor<256xf16>
  // CHECK: hivm.hir.vbrc ins({{.*}} : f16) outs(%[[ALLOC_0:.*]] : memref<256xf16>)
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = arith.cmpi eq, %arg0, %c1_i32 : i32
  %3 = scf.if %2 -> tensor<256xf16> {
    %6 = tensor.empty() : tensor<256xf16>
    %7 = hivm.hir.vadd ins(%arg1, %arg1 : tensor<256xf16>, tensor<256xf16>) outs(%6 : tensor<256xf16>) -> tensor<256xf16>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %1 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %1 : tensor<256xf16>
    scf.yield %7 : tensor<256xf16>
  } else {
    // CHECK: } else {
    // CHECK: memref.copy %[[ALLOC_0]], %[[ALLOC_1:.*]] : memref<256xf16> to memref<256xf16>
    // CHECK: scf.yield %[[ALLOC_1]] : memref<256xf16>
    scf.yield %1 : tensor<256xf16>
  }
  %4 = arith.cmpi eq, %arg0, %c2_i32 : i32
  %5 = scf.if %4 -> tensor<256xf16> {
    scf.yield %3 : tensor<256xf16>
  } else {
    // CHECK: } else {
    // CHECK: memref.copy %[[ALLOC_0]], %[[ALLOC_2:.*]] : memref<256xf16> to memref<256xf16>
    // CHECK: scf.yield %[[ALLOC_2]] : memref<256xf16>
    scf.yield %1 : tensor<256xf16>
  }
  return %5 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_clone_double_SCFIf_v2
func.func @test_clone_double_SCFIf_v2(%arg0: i32, %arg1 : tensor<256xf16>,
                                      %arg2 : tensor<256xf16>) -> tensor<256xf16> {
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %cst_0 = arith.constant 0.000000e+00 : f16
  %0 = tensor.empty() : tensor<256xf16>
  // CHECK: hivm.hir.vbrc ins({{.*}} : f16) outs(%[[ALLOC_0:.*]] : memref<256xf16>)
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = arith.cmpi eq, %arg0, %c1_i32 : i32
  %3 = scf.if %2 -> tensor<256xf16> {
    %4 = arith.cmpi eq, %arg0, %c2_i32 : i32
    %5 = scf.if %4 -> tensor<256xf16> {
      %6 = tensor.empty() : tensor<256xf16>
      %7 = hivm.hir.vadd ins(%arg1, %arg1 : tensor<256xf16>, tensor<256xf16>) outs(%6 : tensor<256xf16>) -> tensor<256xf16>
      scf.yield %7 : tensor<256xf16>
    } else {
      // CHECK: } else {
      // CHECK: memref.copy %[[ALLOC_0]], %[[ALLOC_1:.*]] : memref<256xf16> to memref<256xf16>
      // CHECK: scf.yield %[[ALLOC_1]] : memref<256xf16>
      scf.yield %1 : tensor<256xf16>
    }
    scf.yield %5 : tensor<256xf16>
  } else {
    // CHECK: } else {
    // CHECK: memref.copy %[[ALLOC_0]], %[[ALLOC_2:.*]] : memref<256xf16> to memref<256xf16>
    // CHECK: scf.yield %[[ALLOC_2]] : memref<256xf16>
    scf.yield %1 : tensor<256xf16>
  }
  hivm.hir.debug {debugtype = "print", hex = false, prefix = " %1 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %1 : tensor<256xf16>
  return %3 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_not_clone_double_SCFIf
func.func @test_not_clone_double_SCFIf(%arg0: i32, %arg1 : tensor<256xf16>,
                                      %arg2 : tensor<256xf16>) -> tensor<256xf16> {
  %c1_i32 = arith.constant 1 : i32
  %c2_i32 = arith.constant 2 : i32
  %cst_0 = arith.constant 0.000000e+00 : f16
  %0 = tensor.empty() : tensor<256xf16>
  // CHECK: hivm.hir.vbrc ins({{.*}} : f16) outs(%[[ALLOC_0:.*]] : memref<256xf16>)
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = arith.cmpi eq, %arg0, %c1_i32 : i32
  %3 = scf.if %2 -> tensor<256xf16> {
    %4 = arith.cmpi eq, %arg0, %c2_i32 : i32
    %5 = scf.if %4 -> tensor<256xf16> {
      %6 = tensor.empty() : tensor<256xf16>
      %7 = hivm.hir.vadd ins(%arg1, %arg1 : tensor<256xf16>, tensor<256xf16>) outs(%6 : tensor<256xf16>) -> tensor<256xf16>
      scf.yield %7 : tensor<256xf16>
    } else {
      // CHECK: } else {
      // CHECK: scf.yield %[[ALLOC_0]] : memref<256xf16>
      scf.yield %1 : tensor<256xf16>
    }
    scf.yield %5 : tensor<256xf16>
  } else {
    // CHECK: } else {
    // CHECK: scf.yield %[[ALLOC_0]] : memref<256xf16>
    scf.yield %1 : tensor<256xf16>
  }
  return %3 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_clone_if_yield_operands_defined_out_of_forOp
func.func @test_clone_if_yield_operands_defined_out_of_forOp(%arg0: i32, %arg1: tensor<256xf16>, %arg2: memref<256xf16>) {
  %cst = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %c4_i32 = arith.constant 4 : i32
  %c1_i32 = arith.constant 1 : i32
  %c0_i32 = arith.constant 0 : i32
  %0 = tensor.empty() : tensor<256xf16>
  // CHECK: hivm.hir.vbrc ins(%{{.*}} : f16) outs(%[[ALLOC_0:.*]] : memref<256xf16>)
  %1 = hivm.hir.vbrc ins(%cst : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = scf.for %arg3 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg4 = %c0_i32) -> (i32)  : i32 {
    %3 = arith.index_cast %arg4 : i32 to index
    %4 = arith.addi %3, %c1 : index
    %5 = arith.cmpi slt, %3, %c0 : index
    %6 = arith.cmpi sge, %3, %c4 : index
    %7 = arith.ori %5, %6 : i1
    %8 = scf.if %7 -> (tensor<256xf16>) {
      // CHECK: memref.copy %[[ALLOC_0]], %[[ALLOC_1:.*]] : memref<256xf16> to memref<256xf16>
      // CHECK: scf.yield %[[ALLOC_1]] : memref<256xf16>
      scf.yield %1 : tensor<256xf16>
    } else {
      %extracted_slice = tensor.extract_slice %arg1[0] [%4] [1] : tensor<256xf16> to tensor<?xf16>
      %inserted_slice = tensor.insert_slice %extracted_slice into %1[0] [%4] [1] : tensor<?xf16> into tensor<256xf16>
      // CHECK: } else {
      scf.yield %inserted_slice : tensor<256xf16>
    }
    bufferization.materialize_in_destination %8 in writable %arg2 : (tensor<256xf16>, memref<256xf16>) -> ()
    %9 = arith.addi %arg4, %c1_i32 : i32
    scf.yield %9 : i32
  }
  return
}

// -----
// CHECK-LABEL: func.func @test_clone_trace_insertSliceOp
func.func @test_clone_trace_insertSliceOp(%arg0: i32, %arg1: tensor<16x16xf32>, %arg2: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %c1_i32 = arith.constant 1 : i32
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %cst_0 = arith.constant 0xFF800000 : f32
  %0 = tensor.empty() : tensor<16x16xf32>
  // CHECK: hivm.hir.vbrc ins(%{{.*}} : f32) outs(%[[ALLOC_0:.*]] : memref<16x16xf32>)
  %1 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %2 = tensor.empty() : tensor<16x16xf32>
  // CHECK: hivm.hir.vbrc ins(%{{.*}} : f32) outs(%[[ALLOC_1:.*]] : memref<16x16xf32>)
  %3 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%2 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %4 = arith.cmpi eq, %arg0, %c1_i32 : i32
  %5 = scf.if %4 -> (tensor<16x16xf32>) {
    %extracted_slice = tensor.extract_slice %1[0, 0] [16, %c1] [1, 1] : tensor<16x16xf32> to tensor<16x?xf32>
    %inserted_slice = tensor.insert_slice %extracted_slice into %3[0, 0] [16, %c1] [1, 1] : tensor<16x?xf32> into tensor<16x16xf32>
    scf.yield %inserted_slice : tensor<16x16xf32>
  } else {
    // CHECK: } else {
    // CHECK: memref.copy %[[ALLOC_0]], %[[ALLOC_2:.*]] : memref<16x16xf32> to memref<16x16xf32>
    // CHECK: scf.yield %[[ALLOC_2]] : memref<16x16xf32>
    scf.yield %1 : tensor<16x16xf32>
  }
  return %5 : tensor<16x16xf32>
}

// -----
// CHECK-DOUBLE-LABEL: func.func @test_clone_if_yield_operands_for_extra_uWrite
// CHECK-LABEL: func.func @test_clone_if_yield_operands_for_extra_uWrite
func.func @test_clone_if_yield_operands_for_extra_uWrite(%arg0: i32, %arg1: tensor<256xf16>, %arg2: memref<256xf16>) {
  %cst = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %c4_i32 = arith.constant 4 : i32
  %c1_i32 = arith.constant 1 : i32
  %c0_i32 = arith.constant 0 : i32
  %0 = tensor.empty() : tensor<256xf16>
  // CHECK-DOUBLE: hivm.hir.vbrc ins(%{{.*}} : f16) outs(%[[ALLOC_0:.*]] : memref<256xf16>)
  %1 = hivm.hir.vbrc ins(%cst : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = scf.for %arg3 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg4 = %c0_i32) -> (i32)  : i32 {
    %3 = tensor.empty() : tensor<256xf16>
    %4 = hivm.hir.vbrc ins(%cst : f16) outs(%3 : tensor<256xf16>) -> tensor<256xf16>
    %5 = arith.index_cast %arg3 : i32 to index
    %7 = arith.cmpi eq, %5, %c1 : index
    %8 = scf.if %7 -> (tensor<256xf16>) {
      scf.yield %4 : tensor<256xf16>
    } else {
      // CHECK-DOUBLE: } else {
      %extracted_slice = tensor.extract_slice %4[0] [%5] [1] : tensor<256xf16> to tensor<?xf16>
      // CHECK-DOUBLE: hivm.hir.copy ins(%[[ALLOC_0]] : memref<256xf16>) outs(%[[ALLOC_1:.*]] : memref<256xf16>)
      %inserted_slice = tensor.insert_slice %extracted_slice into %1[0] [%5] [1] : tensor<?xf16> into tensor<256xf16>
      // CHECK-DOUBLE: memref.copy %subview
      // CHECK-DOUBLE: memref.copy %[[ALLOC_1]], %[[ALLOC_2:.*]] : memref<256xf16> to memref<256xf16>
      // CHECK-DOUBLE: scf.yield %[[ALLOC_2]] : memref<256xf16>
      scf.yield %inserted_slice : tensor<256xf16>
    }
    bufferization.materialize_in_destination %8 in writable %arg2 : (tensor<256xf16>, memref<256xf16>) -> ()
    %9 = arith.addi %arg4, %c1_i32 : i32
    scf.yield %9 : i32
  }
  return
}

// -----
// CHECK-DOUBLE-LABEL: func.func @test_not_clone_trace_insertSliceOp
// CHECK-LABEL: func.func @test_not_clone_trace_insertSliceOp
func.func @test_not_clone_trace_insertSliceOp(%arg0: i32, %arg1: tensor<16x16xf32>, %arg2: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %c1_i32 = arith.constant 1 : i32
  %c1 = arith.constant 1 : index
  %cst = arith.constant 0.000000e+00 : f32
  %cst_0 = arith.constant 0xFF800000 : f32
  %0 = tensor.empty() : tensor<16x16xf32>
  // CHECK: hivm.hir.vbrc ins(%{{.*}} : f32) outs(%[[ALLOC_0:.*]] : memref<16x16xf32>)
  %1 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %2 = tensor.empty() : tensor<16x16xf32>
  // CHECK: hivm.hir.vbrc ins(%{{.*}} : f32) outs(%[[ALLOC_1:.*]] : memref<16x16xf32>)
  %3 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%2 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %4 = arith.cmpi eq, %arg0, %c1_i32 : i32
  %5 = scf.if %4 -> (tensor<16x16xf32>) {
    %extracted_slice = tensor.extract_slice %3[0, 0] [16, %c1] [1, 1] : tensor<16x16xf32> to tensor<16x?xf32>
    %inserted_slice = tensor.insert_slice %extracted_slice into %1[0, 0] [16, %c1] [1, 1] : tensor<16x?xf32> into tensor<16x16xf32>
    scf.yield %inserted_slice : tensor<16x16xf32>
  } else {
    // CHECK: } else {
    // CHECK: scf.yield %[[ALLOC_0]] : memref<16x16xf32>
    scf.yield %1 : tensor<16x16xf32>
  }
  return %5 : tensor<16x16xf32>
}

// -----

// CHECK-LABEL: func.func @test_not_clone_in_AIC
// CHECK-NOT: memref.copy
func.func @test_not_clone_in_AIC(%arg0: memref<64xf32>) {
  %cst_0 = arith.constant 0.000000e+00 : f32
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %false = arith.constant false
  %0 = tensor.empty() : tensor<64xf32>
  %1 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
  scf.for %arg4 = %c0 to %c4 step %c1  {
    %2 = tensor.empty() : tensor<64xf32>
    %3 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%2 : tensor<64xf32>) -> tensor<64xf32>
    %4 = tensor.empty() : tensor<64xf32>
    %5 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%4 : tensor<64xf32>) -> tensor<64xf32>
    %6 = hivm.hir.mmadL1 ins(%1, %3, %false, %c0, %c0, %c0 : tensor<64xf32>, tensor<64xf32>, i1, index, index, index) outs(%1 : tensor<64xf32>) -> tensor<64xf32>
    %7 = hivm.hir.mmadL1 ins(%1, %3, %false, %c0, %c0, %c0 : tensor<64xf32>, tensor<64xf32>, i1, index, index, index) outs(%6 : tensor<64xf32>) -> tensor<64xf32>
    hivm.hir.store ins(%6 : tensor<64xf32>) outs(%arg0 : memref<64xf32>)
  }
  return
}

// -----

// CHECK-LABEL: func.func @test_clone_yield_operands_for_preload
func.func @test_clone_yield_operands_for_preload(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = arith.cmpi eq, %arg3, %c1 : index
    // CHECK: %[[SCOPE_RESULT:.*]] = scope.scope : () -> memref<256xf16> {
    %4 = scope.scope : () -> tensor<256xf16> {
      %5 = tensor.empty() : tensor<256xf16>
      // CHECK: hivm.hir.vadd ins({{.*}}, {{.*}} : memref<256xf16>, memref<256xf16>) outs(%[[ALLOC:.*]] : memref<256xf16>)
      %6 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%5 : tensor<256xf16>) -> tensor<256xf16>
      hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
      // CHECK: memref.copy %[[ALLOC]], %[[ALLOC_1:.*]] : memref<256xf16> to memref<256xf16>
      // CHECK: scope.return %[[ALLOC_1]] : memref<256xf16>
      scope.return %6 : tensor<256xf16>
    } {hivm.preload_num = 1 : i32}
    // CHECK: scf.yield %[[SCOPE_RESULT]] : memref<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----

// CHECK-LABEL: func.func @test_move_copy_for_preload
func.func @test_move_copy_for_preload(%arg0: i32, %arg1 : tensor<256xf16>,
                                      %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = arith.cmpi eq, %arg3, %c1 : index
    // CHECK: %[[SCOPE_RESULT:.*]] = scope.scope : () -> memref<256xf16> {
    %4 = scope.scope : () -> tensor<256xf16> {
      %7 = tensor.empty() : tensor<256xf16>
      // CHECK: hivm.hir.vadd ins({{.*}}, {{.*}} : memref<256xf16>, memref<256xf16>) outs(%[[ALLOC:.*]] : memref<256xf16>)
      %8 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%7 : tensor<256xf16>) -> tensor<256xf16>
      hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
      // CHECK: memref.copy %[[ALLOC]], %[[ALLOC_1:.*]] : memref<256xf16> to memref<256xf16>
      // CHECK: scope.return %[[ALLOC_1]] : memref<256xf16>
      scope.return %8 : tensor<256xf16>
    } {hivm.preload_num = 1 : i32}
    %5 = bufferization.alloc_tensor() copy(%4): tensor<256xf16>
    // CHECK: scf.yield %[[SCOPE_RESULT]] : memref<256xf16>
    scf.yield %5 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}
