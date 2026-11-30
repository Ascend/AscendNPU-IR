// RUN: bishengir-opt %s -insert-loop-init-copies="analysis-heuristic=top-down allow-return-allocs-from-loops bufferize-function-boundaries" -hivm-decompose-alloc-tensor-copy \
// RUN:    -one-shot-bufferize="allow-return-allocs-from-loops bufferize-function-boundaries analysis-heuristic=top-down function-boundary-type-conversion=identity-layout-map unknown-type-conversion=identity-layout-map" -split-input-file | FileCheck %s
// RUN: bishengir-opt %s -insert-loop-init-copies="analysis-heuristic=top-down allow-return-allocs-from-loops bufferize-function-boundaries" -hivm-decompose-alloc-tensor-copy \
// RUN:    -tensor-copy-insertion="analysis-heuristic=top-down allow-return-allocs-from-loops bufferize-function-boundaries" -hivm-decompose-alloc-tensor-copy \
// RUN:    -tensor-copy-insertion="allow-return-allocs-from-loops bufferize-function-boundaries analysis-heuristic=top-down" \
// RUN:    -bufferize-module-op="function-boundary-type-conversion=identity-layout-map unknown-type-conversion=identity-layout-map" -split-input-file | FileCheck %s --check-prefix=CHECK-DOUBLE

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
// CHECK-LABEL: func.func @test_clone_for_init
func.func @test_clone_for_init(%arg0: i32, %arg1: tensor<256xf16>, %arg2: memref<256xf16>) {
  %cst = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  // CHECK: hivm.hir.vbrc ins({{.*}} : f16) outs(%[[ALLOC_0:.*]] : memref<256xf16>)
  scf.for %arg3 = %c0 to %c4 step %c1 {
    // CHECK: hivm.hir.copy ins(%[[ALLOC_0]] : memref<256xf16>) outs(%[[ALLOC_1:.*]] : memref<256xf16>)
    // CHECK: %{{.*}} = scf.for {{.*}} iter_args(%{{.*}} = %[[ALLOC_1]]) -> (memref<256xf16>) {
    %2 = scf.for %arg4 = %c0 to %c4 step %c1 iter_args(%arg5 = %1) -> (tensor<256xf16>) {
      %3 = tensor.empty() : tensor<256xf16>
      %4 = hivm.hir.vadd ins(%arg5, %arg1 : tensor<256xf16>, tensor<256xf16>) outs(%3 : tensor<256xf16>) -> tensor<256xf16>
      scf.yield %4 : tensor<256xf16>
    }
    hivm.hir.store ins(%2 : tensor<256xf16>) outs(%arg2 : memref<256xf16>)
  }
  return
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
// CHECK-LABEL: func.func @test_clone_yield_operands_in_for
func.func @test_clone_yield_operands_in_for(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = tensor.empty() : tensor<256xf16>
    // CHECK: hivm.hir.vadd ins(%{{.*}}, %{{.*}} : memref<256xf16>, memref<256xf16>) outs(%[[ALLOC:.*]] : memref<256xf16>)
    %4 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%3 : tensor<256xf16>) -> tensor<256xf16>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
    // CHECK: memref.copy %[[ALLOC]], %[[ALLOC_1:.*]] : memref<256xf16> to memref<256xf16>
    // CHECK: scf.yield %[[ALLOC_1]] : memref<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_not_clone_yield_operands_in_for
func.func @test_not_clone_yield_operands_in_for(%arg0: i32, %arg1 : tensor<256xf16>,
                                                            %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  // CHECK: %{{.*}} = scf.for {{.*}} iter_args(%[[ARG_0:.*]] = %{{.*}}) -> (memref<256xf16>) {
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = tensor.empty() : tensor<256xf16>
    // CHECK: hivm.hir.vadd ins(%{{.*}}, %{{.*}} : memref<256xf16>, memref<256xf16>) outs(%[[ALLOC:.*]] : memref<256xf16>)
    %4 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%3 : tensor<256xf16>) -> tensor<256xf16>
    // CHECK: scf.yield %[[ALLOC]] : memref<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_clone_yield_operands_in_for_and_if
func.func @test_clone_yield_operands_in_for_and_if(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  // CHECK: %{{.*}} = scf.for {{.*}} iter_args(%[[ARG_0:.*]] = %{{.*}}) -> (memref<256xf16>) {
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = arith.cmpi eq, %arg3, %c1 : index
    // CHECK: %[[SCF_IF_RESULT:.*]] = scf.if {{.*}} -> (memref<256xf16>) {
    %4 = scf.if %3 -> tensor<256xf16> {
      %5 = tensor.empty() : tensor<256xf16>
      %6 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%5 : tensor<256xf16>) -> tensor<256xf16>
      hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
      scf.yield %6 : tensor<256xf16>
    } else {
      // CHECK: } else {
      // CHECK: memref.copy %[[ARG_0]], %[[ALLOC_1:.*]] : memref<256xf16> to memref<256xf16>
      // CHECK: scf.yield %[[ALLOC_1]] : memref<256xf16>
      scf.yield %arg4 : tensor<256xf16>
    }
    // CHECK: memref.copy %[[SCF_IF_RESULT]], %[[ALLOC_2:.*]] : memref<256xf16> to memref<256xf16>
    // CHECK: scf.yield %[[ALLOC_2]] : memref<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_not_clone_yield_operands_in_for_and_if
func.func @test_not_clone_yield_operands_in_for_and_if(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  // CHECK: %{{.*}} = scf.for {{.*}} iter_args(%[[ARG_0:.*]] = %{{.*}}) -> (memref<256xf16>) {
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = arith.cmpi eq, %arg3, %c1 : index
    // CHECK: %[[SCF_IF_RESULT:.*]] = scf.if {{.*}} -> (memref<256xf16>) {
    %4 = scf.if %3 -> tensor<256xf16> {
      %5 = tensor.empty() : tensor<256xf16>
      %6 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%5 : tensor<256xf16>) -> tensor<256xf16>
      scf.yield %6 : tensor<256xf16>
    } else {
      // CHECK: } else {
      // CHECK: scf.yield %[[ARG_0]] : memref<256xf16>
      hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
      scf.yield %arg4 : tensor<256xf16>
    }
    // CHECK: scf.yield %[[SCF_IF_RESULT]] : memref<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_clone_yield_operands_in_for_out_if
func.func @test_clone_yield_operands_in_for_out_if(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  // CHECK: %{{.*}} = scf.for {{.*}} iter_args(%[[ARG_0:.*]] = %{{.*}}) -> (memref<256xf16>) {
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = arith.cmpi eq, %arg3, %c1 : index
    // CHECK: %[[SCF_IF_RESULT:.*]] = scf.if {{.*}} -> (memref<256xf16>) {
    %4 = scf.if %3 -> tensor<256xf16> {
      %5 = tensor.empty() : tensor<256xf16>
      %6 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%5 : tensor<256xf16>) -> tensor<256xf16>
      scf.yield %6 : tensor<256xf16>
    } else {
      // CHECK: } else {
      // CHECK: memref.copy %[[ARG_0]], %[[ALLOC_1:.*]] : memref<256xf16> to memref<256xf16>
      // CHECK: scf.yield %[[ALLOC_1]] : memref<256xf16>
      scf.yield %arg4 : tensor<256xf16>
    }
    // CHECK: memref.copy %[[SCF_IF_RESULT]], %[[ALLOC_2:.*]] : memref<256xf16> to memref<256xf16>
    // CHECK: scf.yield %[[ALLOC_2]] : memref<256xf16>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_clone_yield_operands_alias_by_for_operands
func.func @test_clone_yield_operands_alias_by_for_operands(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = arith.cmpi eq, %arg3, %c1 : index
    // CHECK: %[[SCF_IF_RESULT:.*]] = scf.if {{.*}}
    %4 = scf.if %3 -> tensor<256xf16> {
      %5 = tensor.empty() : tensor<256xf16>
      %6 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%5 : tensor<256xf16>) -> tensor<256xf16>
      scf.yield %6 : tensor<256xf16>
    } else {
      %5 = tensor.empty() : tensor<256xf16>
      // CHECK: } else {
      // CHECK: scf.yield
      %6 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%5 : tensor<256xf16>) -> tensor<256xf16>
      hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
      scf.yield %6 : tensor<256xf16>
    }
    // CHECK: memref.copy %[[SCF_IF_RESULT]], %[[ALLOC_1:.*]] : memref
    // CHECK: scf.yield %[[ALLOC_1]] : memref<256xf16>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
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
// CHECK-LABEL: func.func @test_clone_use_after_write_in_SCFIf_for_buffer
func.func @test_clone_use_after_write_in_SCFIf_for_buffer(%arg0: i32, %arg1 : tensor<256xf16>,
                                      %arg2 : tensor<256xf16>) -> tensor<256xf16> {
  %c1_i32 = arith.constant 1 : i32
  %cst_0 = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<256xf16, #hivm.address_space<ub>>
  annotation.mark %alloc {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<2>} : memref<256xf16, #hivm.address_space<ub>>
  %0 = memref.memory_space_cast %alloc : memref<256xf16, #hivm.address_space<ub>> to memref<256xf16>
  %1 = bufferization.to_tensor %0 restrict writable : memref<256xf16>
  // CHECK: %[[CASTED_ALLOC:.*]] = memref.memory_space_cast {{.*}} : memref<256xf16, #hivm.address_space<ub>> to memref<256xf16>
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_S>] flag = 1
  %2 = arith.cmpi eq, %arg0, %c1_i32 : i32
  %3 = scf.if %2 -> tensor<256xf16> {
    %4 = tensor.empty() : tensor<256xf16>
    %5 = hivm.hir.vadd ins(%arg1, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%4 : tensor<256xf16>) -> tensor<256xf16>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %1 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %1 : tensor<256xf16>
    scf.yield %5 : tensor<256xf16>
  } else {
    // CHECK: } else {
    // CHECK: memref.copy %[[CASTED_ALLOC]], %[[ALLOC_0:.*]] : memref<256xf16> to memref<256xf16>
    // CHECK: scf.yield %[[ALLOC_0]] : memref<256xf16>
    scf.yield %1 : tensor<256xf16>
  }
  return %3 : tensor<256xf16>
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
// The first run already copies both yielded values: the other iter arg, then
// the vadd. The second tensor-copy-insertion does not add a copy. Decompose
// turns the two copies into hivm.hir.copy, so the count stays two.
// CHECK-LABEL: func.func @test_cross_yield_operands_in_for
// CHECK-DOUBLE-LABEL: func.func @test_cross_yield_operands_in_for
func.func @test_cross_yield_operands_in_for(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %6 = tensor.empty() : tensor<256xf16>
  %5 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%6 : tensor<256xf16>) -> tensor<256xf16>
  %2:2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1, %arg5 = %5) -> (tensor<256xf16>, tensor<256xf16>) {
    %3 = tensor.empty() : tensor<256xf16>
    // CHECK: iter_args(%[[A:.*]] = %{{.*}}, %[[B:.*]] = %{{.*}})
    // CHECK: hivm.hir.vadd {{.*}} outs(%[[SUM:.*]] :
    // CHECK: hivm.hir.copy ins(%[[B]] : memref<256xf16>) outs(%[[COPIED_B:[^ :,]*]] : memref<256xf16>)
    // CHECK: memref.copy %[[SUM]], %[[COPIED_SUM:[^ :,]*]]
    // CHECK: scf.yield %[[COPIED_B]], %[[COPIED_SUM]]

    // Ensure the number of hivm.hir.copy is not increased by the second run.
    // CHECK-DOUBLE-COUNT-2: hivm.hir.copy
    // CHECK-DOUBLE-NOT: hivm.hir.copy
    // CHECK-DOUBLE-NOT: memref.copy
    %4 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%3 : tensor<256xf16>) -> tensor<256xf16>
    scf.yield %arg5, %4 : tensor<256xf16>, tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----
// Swapping the two iter args needs a third copy. The first insertion copies
// them in yield order, and the second insertion copies the first result again
// so the write into the first slot happens after that slot is read.
// CHECK-LABEL: func.func @test_swap_yield_operands_in_for
// CHECK-DOUBLE-LABEL: func.func @test_swap_yield_operands_in_for
func.func @test_swap_yield_operands_in_for(%arg0: i32, %arg1 : tensor<256xf16>,
                                           %arg2 : tensor<256xf16>) -> (tensor<256xf16>, tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  %2 = tensor.empty() : tensor<256xf16>
  %3 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%2 : tensor<256xf16>) -> tensor<256xf16>
  // CHECK-DOUBLE: %[[INIT0:.*]] = memref.alloc()
  // CHECK-DOUBLE: hivm.hir.vbrc {{.*}} outs(%[[INIT0]] :
  // CHECK-DOUBLE: %[[INIT1:.*]] = memref.alloc()
  // CHECK-DOUBLE: hivm.hir.vbrc {{.*}} outs(%[[INIT1]] :
  // CHECK-DOUBLE: iter_args(%[[A:.*]] = %[[INIT0]], %[[B:.*]] = %[[INIT1]])
  // CHECK-DOUBLE: hivm.hir.copy ins(%[[B]] : {{.*}}) outs(%[[TMP:.*]] :
  // CHECK-DOUBLE: hivm.hir.copy ins(%[[A]] : {{.*}}) outs(%[[NEXT_B:.*]] :
  // CHECK-DOUBLE: hivm.hir.copy ins(%[[TMP]] : memref<256xf16>) outs(%[[NEXT_A:.*]] : memref<256xf16>)
  // CHECK-DOUBLE: scf.yield %[[NEXT_A]], %[[NEXT_B]]
  %4:2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1, %arg5 = %3) -> (tensor<256xf16>, tensor<256xf16>) {
    scf.yield %arg5, %arg4 : tensor<256xf16>, tensor<256xf16>
  }
  return %4#0, %4#1 : tensor<256xf16>, tensor<256xf16>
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

module {

  func.func @init_vf(%arg0: tensor<16xf32>) -> tensor<16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %c0 = arith.constant 0 : index
    %mask = vector.constant_mask [16] : vector<64xi1>
    %ret = vector.transfer_write %cst, %arg0[%c0], %mask {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
    return %ret : tensor<16xf32>
  }

  func.func @test_vf(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = vector.transfer_write %cst, %arg1[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
    %4 = vector.transfer_read %1[%c0], %cst_1, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
    %2 = vector.transfer_read %arg0[%c0], %cst_1, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
    %5 = arith.addf %2, %4 : vector<64xf32>
    %3 = vector.transfer_write %5, %arg1[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
    return %3 : tensor<16xf32>
  }
  // CHECK-LABEL: func.func @test_conflict_in_vf
  func.func @test_conflict_in_vf(%arg0: tensor<16xf32>, %arg1: memref<16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16xf32>
    %1 = func.call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16xf32>) -> tensor<16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16xf32>) : i32 {
      %3 = tensor.empty() : tensor<16xf32>
      // CHECK: %[[CALL_RESULT:.*]] = func.call @test_vf
      %4 = func.call @test_vf(%arg3, %3) {hivm.vector_function, no_inline} : (tensor<16xf32>, tensor<16xf32>) -> tensor<16xf32>
      // CHECK: memref.copy %[[CALL_RESULT]], %[[ALLOC:.*]] : memref<16xf32> to memref<16xf32>
      // CHECK: scf.yield %[[ALLOC]] : memref<16xf32>
      scf.yield %4 : tensor<16xf32>
    }
    return
  }
}

// -----

module {
  func.func @init_vf(%arg0: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %0 = vector.constant_mask [16] : vector<64xi1>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg0) -> (tensor<16x16xf32>) {
      %extracted_slice_0 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %3 = vector.transfer_write %cst, %extracted_slice_0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %3 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %1 : tensor<16x16xf32>
  }
  // CHECK-LABEL: func.func @test_vf
  // CHECK-NOT: hivm.hir.copy
  func.func @test_vf(%arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<0.000000e+00> : vector<64xf32>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg1) -> (tensor<16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %extracted_slice_0 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %2 = vector.transfer_read %extracted_slice[%c0], %cst_1, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
      %3 = vector.transfer_write %2, %extracted_slice_0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %3 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %1 : tensor<16x16xf32>
  }
  // CHECK-LABEL: func.func @test_not_conflict_in_vf
  func.func @test_not_conflict_in_vf(%arg0: tensor<16x16xf32>, %arg1: memref<16x16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16x16xf32>
    %1 = func.call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16x16xf32>) -> tensor<16x16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16x16xf32>) : i32 {
      %3 = tensor.empty() : tensor<16x16xf32>
      // CHECK: %[[CALL_RESULT:.*]] = func.call @test_vf
      %4 = func.call @test_vf(%arg3, %3) {hivm.vector_function, no_inline} : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
      // CHECK: scf.yield %[[CALL_RESULT]] : memref<16x16xf32>
      scf.yield %4 : tensor<16x16xf32>
    }
    return
  }
}

// -----

module {
  func.func @init_vf(%arg0: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %0 = vector.constant_mask [16] : vector<64xi1>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg0) -> (tensor<16x16xf32>) {
      %extracted_slice_0 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %3 = vector.transfer_write %cst, %extracted_slice_0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %3 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %1 : tensor<16x16xf32>
  }

  func.func @test_vf(%arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<0.000000e+00> : vector<64xf32>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg1) -> (tensor<16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%c0, %arg2] [16, 1] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %extracted_slice_0 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %2 = vector.transfer_read %extracted_slice[%c0], %cst_1, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
      %3 = vector.transfer_write %2, %extracted_slice_0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %3 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %1 : tensor<16x16xf32>
  }
  // CHECK-LABEL: func.func @test_transpose_in_vf
  func.func @test_transpose_in_vf(%arg0: tensor<16x16xf32>, %arg1: memref<16x16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16x16xf32>
    %1 = func.call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16x16xf32>) -> tensor<16x16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16x16xf32>) : i32 {
      %3 = tensor.empty() : tensor<16x16xf32>
      // CHECK: %[[CALL_RESULT:.*]] = func.call @test_vf
      %4 = func.call @test_vf(%arg3, %3) {hivm.vector_function, no_inline} : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
      // CHECK: memref.copy %[[CALL_RESULT]], %[[ALLOC:.*]] : memref<16x16xf32> to memref<16x16xf32>
      // CHECK: scf.yield %[[ALLOC]] : memref<16x16xf32>
      scf.yield %4 : tensor<16x16xf32>
    }
    return
  }
}

// -----

module {
  func.func @init_vf(%arg0: tensor<16x16x16xf32>) -> tensor<16x16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %0 = vector.constant_mask [16] : vector<64xi1>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %1 = scf.for %arg1 = %c0 to %c16 step %c1 iter_args(%arg2 = %arg0) -> (tensor<16x16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg2[%arg1, %c0, %c0] [1, 1, 16] [1, 1, 1] : tensor<16x16x16xf32> to tensor<16xf32>
      %2 = vector.transfer_write %cst, %extracted_slice[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %2 into %arg2[%arg1, %c0, %c0] [1, 1, 16] [1, 1, 1] : tensor<16xf32> into tensor<16x16x16xf32>
      scf.yield %inserted_slice : tensor<16x16x16xf32>
    }
    return %1 : tensor<16x16x16xf32>
  }
  func.func @test_vf(%arg0: tensor<16x16x16xf32>, %arg1: tensor<16x16x16xf32>) -> tensor<16x16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<0.000000e+00> : vector<64xf32>
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg1) -> (tensor<16x16x16xf32>) {
      %2 = scf.for %arg4 = %c0 to %c16 step %c1 iter_args(%arg5 = %arg3) -> (tensor<16x16x16xf32>) {
        %extracted_slice_2 = tensor.extract_slice %arg0[%arg2, %arg4, %c0] [1, 1, 16] [1, 1, 1] : tensor<16x16x16xf32> to tensor<16xf32>
        %extracted_slice_3 = tensor.extract_slice %arg5[%arg2, %arg4, %c0] [1, 1, 16] [1, 1, 1] : tensor<16x16x16xf32> to tensor<16xf32>
        %3 = vector.transfer_read %extracted_slice_2[%c0], %cst_0, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
        %4 = vector.transfer_write %3, %extracted_slice_3[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
        %inserted_slice_4 = tensor.insert_slice %4 into %arg5[%arg2, %arg4, %c0] [1, 1, 16] [1, 1, 1] : tensor<16xf32> into tensor<16x16x16xf32>
        scf.yield %inserted_slice_4 : tensor<16x16x16xf32>
      }
      scf.yield %2 : tensor<16x16x16xf32>
    }
    return %1 : tensor<16x16x16xf32>
  }
  // CHECK-LABEL: func.func @test_not_conflict_in_vf_with_nest_loop
  func.func @test_not_conflict_in_vf_with_nest_loop(%arg0: tensor<16x16x16xf32>, %arg1: memref<16x16x16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16x16x16xf32>
    %1 = call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16x16x16xf32>) -> tensor<16x16x16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16x16x16xf32>)  : i32 {
      %3 = tensor.empty() : tensor<16x16x16xf32>
      // CHECK: %[[CALL_RESULT:.*]] = func.call @test_vf
      %4 = func.call @test_vf(%arg3, %3) {hivm.vector_function, no_inline} : (tensor<16x16x16xf32>, tensor<16x16x16xf32>) -> tensor<16x16x16xf32>
      // CHECK: scf.yield %[[CALL_RESULT]] : memref<16x16x16xf32>
      scf.yield %4 : tensor<16x16x16xf32>
    }
    return
  }
}

// -----

module {
  func.func @init_vf(%arg0: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %0 = vector.constant_mask [16] : vector<64xi1>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg0) -> (tensor<16x16xf32>) {
      %extracted_slice_0 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %3 = vector.transfer_write %cst, %extracted_slice_0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %3 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %1 : tensor<16x16xf32>
  }

  func.func @test_double_for_vf(%arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<0.000000e+00> : vector<64xf32>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg1) -> (tensor<16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %extracted_slice_0 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %2 = vector.transfer_read %extracted_slice[%c0], %cst_1, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
      %3 = vector.transfer_write %2, %extracted_slice_0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %3 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    %2 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %1) -> (tensor<16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %extracted_slice_0 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %2 = vector.transfer_read %extracted_slice[%c0], %cst_1, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
      %3 = vector.transfer_write %2, %extracted_slice_0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %3 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %2 : tensor<16x16xf32>
  }

  // CHECK-LABEL: func.func @test_double_for_conflict_in_vf
  func.func @test_double_for_conflict_in_vf(%arg0: tensor<16x16xf32>, %arg1: memref<16x16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16x16xf32>
    %1 = func.call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16x16xf32>) -> tensor<16x16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16x16xf32>) : i32 {
      %3 = tensor.empty() : tensor<16x16xf32>
      // CHECK: %[[CALL_RESULT:.*]] = func.call @test_double_for_vf
      %4 = func.call @test_double_for_vf(%arg3, %3) {hivm.vector_function, no_inline} : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
      // CHECK: memref.copy %[[CALL_RESULT]], %[[ALLOC:.*]] : memref<16x16xf32> to memref<16x16xf32>
      // CHECK: scf.yield %[[ALLOC]] : memref<16x16xf32>
      scf.yield %4 : tensor<16x16xf32>
    }
    return
  }
}

// -----

module {
  func.func @init_vf(%arg0: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %0 = vector.constant_mask [16] : vector<64xi1>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %1 = scf.for %arg1 = %c0 to %c16 step %c1 iter_args(%arg2 = %arg0) -> (tensor<16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg2[%arg1, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %2 = vector.transfer_write %cst, %extracted_slice[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %2 into %arg2[%arg1, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %1 : tensor<16x16xf32>
  }
  func.func @test_double_for_vf(%arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>, %arg2: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<0.000000e+00> : vector<64xf32>
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = scf.for %arg3 = %c0 to %c16 step %c1 iter_args(%arg4 = %arg2) -> (tensor<16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%arg3, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %extracted_slice_1 = tensor.extract_slice %arg4[%arg3, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %3 = vector.transfer_read %extracted_slice[%c0], %cst_0, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
      %4 = vector.transfer_write %3, %extracted_slice_1[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %4 into %arg4[%arg3, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    %2 = scf.for %arg3 = %c0 to %c16 step %c1 iter_args(%arg4 = %arg1) -> (tensor<16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%arg3, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %extracted_slice_1 = tensor.extract_slice %arg4[%arg3, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %3 = vector.transfer_read %extracted_slice[%c0], %cst_0, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
      %4 = vector.transfer_write %3, %extracted_slice_1[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %4 into %arg4[%arg3, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %2 : tensor<16x16xf32>
  }
  // CHECK-LABEL: func.func @test_double_for_not_conflict_in_vf
  func.func @test_double_for_not_conflict_in_vf(%arg0: tensor<16x16xf32>, %arg1: memref<16x16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16x16xf32>
    %1 = call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16x16xf32>) -> tensor<16x16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16x16xf32>)  : i32 {
      %3 = tensor.empty() : tensor<16x16xf32>
      %4 = tensor.empty() : tensor<16x16xf32>
      // CHECK: %[[CALL_RESULT:.*]] = func.call @test_double_for_vf
      %5 = func.call @test_double_for_vf(%arg3, %3, %4) {hivm.vector_function, no_inline} : (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
      // CHECK: scf.yield %[[CALL_RESULT]] : memref<16x16xf32>
      scf.yield %5 : tensor<16x16xf32>
    }
    return
  }
}

// -----

module {

  func.func @init_vf(%arg0: tensor<16xf32>) -> tensor<16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %c0 = arith.constant 0 : index
    %mask = vector.constant_mask [16] : vector<64xi1>
    %ret = vector.transfer_write %cst, %arg0[%c0], %mask {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
    return %ret : tensor<16xf32>
  }

  func.func @test_vf(%arg0: tensor<16xf32>) -> tensor<16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = vector.transfer_read %arg0[%c0], %cst_1, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
    %2 = arith.addf %1, %cst : vector<64xf32>
    %3 = vector.transfer_write %2, %arg0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
    return %3 : tensor<16xf32>
  }
  // CHECK-LABEL: func.func @test_conflict_in_for
  func.func @test_conflict_in_for(%arg0: tensor<16xf32>, %arg1: memref<16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16xf32>
    // CHECK: %[[CALL_RESULT:.*]] = call @init_vf
    %1 = func.call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16xf32>) -> tensor<16xf32>
    scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 : i32 {
      // CHECK: memref.copy %[[CALL_RESULT]], %[[ALLOC:.*]] : memref<16xf32> to memref<16xf32>
      %2 = func.call @test_vf(%1) {hivm.vector_function, no_inline} : (tensor<16xf32>) -> tensor<16xf32>
      hivm.hir.store ins(%2 : tensor<16xf32>) outs(%arg1 : memref<16xf32>)
    }
    return
  }
}

// -----

// CHECK-LABEL: func.func @test_not_copy_in_scf_whileOp
func.func @test_not_copy_in_scf_whileOp(%arg0: tensor<16xf32>,
                                        %arg1: tensor<16xf32>,
                                        %arg2: i32) -> tensor<16xf32> {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c100_i32 = arith.constant 100 : i32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = hivm.hir.load ins(%arg0 : tensor<16xf32>) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  // CHECK: %{{.*}} = scf.while (%[[BEFORE_ARG:.*]] = %{{.*}}) : (memref<16xf32>) -> memref<16xf32> {
  %2 = scf.while (%arg3 = %1) : (tensor<16xf32>) -> tensor<16xf32> {
    %3 = arith.cmpi eq, %arg2, %c100_i32 : i32
    // CHECK: scf.condition(%{{.*}}) %[[BEFORE_ARG]] : memref<16xf32>
    scf.condition(%3) %arg3 : tensor<16xf32>
  } do {
  ^bb0(%arg3: tensor<16xf32>):
    %3 = tensor.empty() : tensor<16xf32>
    %4 = hivm.hir.load ins(%arg1 : tensor<16xf32>) outs(%3 : tensor<16xf32>) -> tensor<16xf32>
    %5 = tensor.empty() : tensor<16xf32>
    // CHECK: hivm.hir.vadd ins(%{{.*}}, %{{.*}} : memref<16xf32>, memref<16xf32>) outs(%[[ALLOC:.*]] : memref<16xf32>)
    %6 = hivm.hir.vadd ins(%arg3, %4 : tensor<16xf32>, tensor<16xf32>) outs(%5 : tensor<16xf32>) -> tensor<16xf32>
    // CHECK: scf.yield %[[ALLOC]] : memref<16xf32>
    scf.yield %6 : tensor<16xf32>
  }
  return %2 : tensor<16xf32>
}

// -----

// CHECK-LABEL: func.func @test_copy_in_scf_whileOp
func.func @test_copy_in_scf_whileOp(%arg0: tensor<16xf32>,
                                    %arg1: tensor<16xf32>,
                                    %arg2: i32) -> tensor<16xf32> {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c100_i32 = arith.constant 100 : i32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = hivm.hir.load ins(%arg0 : tensor<16xf32>) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  // CHECK: %{{.*}} = scf.while (%[[BEFORE_ARG:.*]] = %{{.*}}) : (memref<16xf32>) -> memref<16xf32> {
  %2 = scf.while (%arg3 = %1) : (tensor<16xf32>) -> tensor<16xf32> {
    %3 = arith.cmpi eq, %arg2, %c100_i32 : i32
    // CHECK: scf.condition(%{{.*}}) %[[BEFORE_ARG]] : memref<16xf32>
    scf.condition(%3) %arg3 : tensor<16xf32>
  } do {
  ^bb0(%arg3: tensor<16xf32>):
    %3 = tensor.empty() : tensor<16xf32>
    %4 = hivm.hir.load ins(%arg1 : tensor<16xf32>) outs(%3 : tensor<16xf32>) -> tensor<16xf32>
    %5 = tensor.empty() : tensor<16xf32>
    // CHECK: hivm.hir.vadd ins(%{{.*}}, %{{.*}} : memref<16xf32>, memref<16xf32>) outs(%[[ALLOC:.*]] : memref<16xf32>)
    %6 = hivm.hir.vadd ins(%arg3, %4 : tensor<16xf32>, tensor<16xf32>) outs(%5 : tensor<16xf32>) -> tensor<16xf32>
    hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg3 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg3 : tensor<16xf32>
    // CHECK: memref.copy %[[ALLOC]], %[[ALLOC_1:.*]] : memref<16xf32> to memref<16xf32>
    // CHECK: scf.yield %[[ALLOC_1]] : memref<16xf32>
    scf.yield %6 : tensor<16xf32>
  }
  return %2 : tensor<16xf32>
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
      // CHECK: hivm.hir.copy ins(%[[ALLOC]] : memref<256xf16>) outs(%[[ALLOC_1:.*]] : memref<256xf16>)
      // CHECK: scope.return %[[ALLOC_1]] : memref<256xf16>
      scope.return %8 : tensor<256xf16>
    } {hivm.preload_num = 1 : i32}
    %5 = bufferization.alloc_tensor() copy(%4): tensor<256xf16>
    // CHECK: scf.yield %[[SCOPE_RESULT]] : memref<256xf16>
    scf.yield %5 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----
// CHECK-LABEL: func.func @test_clone_for_init_in_resolveConflict
func.func @test_clone_for_init_in_resolveConflict(%arg0: i32, %arg1 : tensor<256xf16>,
                                                              %arg2 : tensor<256xf16>) -> (tensor<256xf16>) {
  %cst_0 = arith.constant 0.000000e+00 : f16
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c0 = arith.constant 0 : index
  %0 = tensor.empty() : tensor<256xf16>
  // CHECK: hivm.hir.vbrc ins({{.*}} : f16) outs(%[[ALLOC:.*]] : memref<256xf16>)
  %1 = hivm.hir.vbrc ins(%cst_0 : f16) outs(%0 : tensor<256xf16>) -> tensor<256xf16>
  // CHECK: hivm.hir.copy ins(%[[ALLOC]] : memref<256xf16>) outs(%[[ALLOC_0:.*]] : memref<256xf16>)
  // CHECK: %{{.*}} = scf.for {{.*}} iter_args(%[[ARG_0:.*]] = %[[ALLOC_0]]) -> (memref<256xf16>) {
  %2 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %1) -> (tensor<256xf16>) {
    %3 = arith.cmpi eq, %arg3, %c1 : index
    // CHECK: %[[SCF_IF_RESULT:.*]] = scf.if {{.*}} -> (memref<256xf16>) {
    %4 = scf.if %3 -> tensor<256xf16> {
      %5 = tensor.empty() : tensor<256xf16>
      %6 = hivm.hir.vadd ins(%arg4, %arg2 : tensor<256xf16>, tensor<256xf16>) outs(%5 : tensor<256xf16>) -> tensor<256xf16>
      hivm.hir.debug {debugtype = "print", hex = false, prefix = " %arg4 : ", tcoretype = #hivm.tcore_type<CUBE_OR_VECTOR>} %arg4 : tensor<256xf16>
      scf.yield %6 : tensor<256xf16>
    } else {
      // CHECK: } else {
      // CHECK: %[[SELECT:.*]] = arith.select
      // CHECK: memref.copy %[[SELECT]], %[[ALLOC_1:.*]] : memref<256xf16> to memref<256xf16>
      // CHECK: scf.yield %[[ALLOC_1]] : memref<256xf16>
      %7 = arith.select %3, %1, %arg4 : tensor<256xf16>
      scf.yield %7 : tensor<256xf16>
    }
    // CHECK: memref.copy %[[SCF_IF_RESULT]], %[[ALLOC_2:.*]] : memref<256xf16> to memref<256xf16>
    // CHECK: scf.yield %[[ALLOC_2]] : memref<256xf16>
    scf.yield %4 : tensor<256xf16>
  }
  return %2 : tensor<256xf16>
}

// -----

// The upper bound is not constant, so the loop may execute zero times and the
// result may still be the init. Yielding buffer1 then conflicts with that
// read, and the yield is copied.
// CHECK-LABEL: func.func @for_yield_other
// CHECK-DOUBLE-LABEL: func.func @for_yield_other
func.func @for_yield_other(%src0: tensor<16xf32>, %src1: tensor<16xf32>, %x: index) -> tensor<16xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %empty0 = tensor.empty() : tensor<16xf32>
  // CHECK: %[[BUF0:.*]] = memref.alloc()
  // CHECK: hivm.hir.load ins(%arg0{{.*}}) outs(%[[BUF0]]
  // CHECK-DOUBLE: %[[BUF0:.*]] = memref.alloc()
  // CHECK-DOUBLE: hivm.hir.load ins(%arg0{{.*}}) outs(%[[BUF0]]
  %buffer0 = hivm.hir.load ins(%src0 : tensor<16xf32>) outs(%empty0 : tensor<16xf32>) -> tensor<16xf32>
  %empty1 = tensor.empty() : tensor<16xf32>
  // CHECK: %[[BUF1:.*]] = memref.alloc()
  // CHECK: hivm.hir.load ins(%arg1{{.*}}) outs(%[[BUF1]]
  // CHECK-DOUBLE: %[[BUF1:.*]] = memref.alloc()
  // CHECK-DOUBLE: hivm.hir.load ins(%arg1{{.*}}) outs(%[[BUF1]]
  %buffer1 = hivm.hir.load ins(%src1 : tensor<16xf32>) outs(%empty1 : tensor<16xf32>) -> tensor<16xf32>
  // CHECK: scf.for {{.*}} iter_args(%{{.*}} = %[[BUF0]])
  // CHECK: memref.copy %[[BUF1]], %[[COPIED:[^ :,]*]]
  // CHECK: scf.yield %[[COPIED]]
  // CHECK-DOUBLE: scf.for {{.*}} iter_args(%{{.*}} = %[[BUF0]])
  // CHECK-DOUBLE: hivm.hir.copy ins(%[[BUF1]] : {{.*}}) outs(%[[COPIED:.*]] :
  // CHECK-DOUBLE: scf.yield %[[COPIED]]
  %r = scf.for %i = %c0 to %x step %c1 iter_args(%iter = %buffer0) -> (tensor<16xf32>) {
    scf.yield %buffer1 : tensor<16xf32>
  }
  return %r : tensor<16xf32>
}

// -----

// The bounds are constant and the trip count is non-zero, so the init is not
// read. buffer1 is written after buffer0, and neither tensor is copied.
// CHECK-LABEL: func.func @for_yield_other_constant
// CHECK-DOUBLE-LABEL: func.func @for_yield_other_constant
func.func @for_yield_other_constant(%src0: tensor<16xf32>, %src1: tensor<16xf32>) -> tensor<16xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %empty0 = tensor.empty() : tensor<16xf32>
  // CHECK: %[[BUF0:.*]] = memref.alloc()
  // CHECK: hivm.hir.load ins(%arg0{{.*}}) outs(%[[BUF0]]
  // CHECK-DOUBLE: %[[BUF0:.*]] = memref.alloc()
  // CHECK-DOUBLE: hivm.hir.load ins(%arg0{{.*}}) outs(%[[BUF0]]
  %buffer0 = hivm.hir.load ins(%src0 : tensor<16xf32>) outs(%empty0 : tensor<16xf32>) -> tensor<16xf32>
  %empty1 = tensor.empty() : tensor<16xf32>
  // CHECK: %[[BUF1:.*]] = memref.alloc()
  // CHECK: hivm.hir.load ins(%arg1{{.*}}) outs(%[[BUF1]]
  // CHECK-DOUBLE: %[[BUF1:.*]] = memref.alloc()
  // CHECK-DOUBLE: hivm.hir.load ins(%arg1{{.*}}) outs(%[[BUF1]]
  %buffer1 = hivm.hir.load ins(%src1 : tensor<16xf32>) outs(%empty1 : tensor<16xf32>) -> tensor<16xf32>
  // CHECK: scf.for {{.*}} iter_args(%{{.*}} = %[[BUF0]])
  // CHECK-NOT: memref.copy
  // CHECK-NOT: hivm.hir.copy
  // CHECK: scf.yield %[[BUF1]]
  // CHECK-DOUBLE: scf.for {{.*}} iter_args(%{{.*}} = %[[BUF0]])
  // CHECK-DOUBLE-NOT: memref.copy
  // CHECK-DOUBLE-NOT: hivm.hir.copy
  // CHECK-DOUBLE: scf.yield %[[BUF1]]
  %r = scf.for %i = %c0 to %c2 step %c1 iter_args(%iter = %buffer0) -> (tensor<16xf32>) {
    scf.yield %buffer1 : tensor<16xf32>
  }
  return %r : tensor<16xf32>
}

// -----

// The while condition still forwards the init. The after region copies the
// tensor defined outside the loop.
// CHECK-LABEL: func.func @while_yield_other
// CHECK-DOUBLE-LABEL: func.func @while_yield_other
func.func @while_yield_other(%src0: tensor<16xf32>, %src1: tensor<16xf32>) -> tensor<16xf32> {
  %true = arith.constant true
  %false = arith.constant false
  %empty0 = tensor.empty() : tensor<16xf32>
  // CHECK: %[[BUF0:.*]] = memref.alloc()
  // CHECK: hivm.hir.load ins(%arg0{{.*}}) outs(%[[BUF0]]
  %buffer0 = hivm.hir.load ins(%src0 : tensor<16xf32>) outs(%empty0 : tensor<16xf32>) -> tensor<16xf32>
  %empty1 = tensor.empty() : tensor<16xf32>
  // CHECK: %[[BUF1:.*]] = memref.alloc()
  // CHECK: hivm.hir.load ins(%arg1{{.*}}) outs(%[[BUF1]]
  // CHECK-DOUBLE: %[[BUF0:.*]] = memref.alloc()
  // CHECK-DOUBLE: hivm.hir.load ins(%arg0{{.*}}) outs(%[[BUF0]]
  // CHECK-DOUBLE: %[[BUF1:.*]] = memref.alloc()
  // CHECK-DOUBLE: hivm.hir.load ins(%arg1{{.*}}) outs(%[[BUF1]]
  %buffer1 = hivm.hir.load ins(%src1 : tensor<16xf32>) outs(%empty1 : tensor<16xf32>) -> tensor<16xf32>
  // CHECK: scf.while (%[[CARRIED:.*]] = %[[BUF0]]
  // CHECK: scf.condition(%{{.*}}) %[[CARRIED]]
  // CHECK: memref.copy %[[BUF1]], %[[COPIED:[^ :,]*]]
  // CHECK: scf.yield %[[COPIED]]
  // CHECK-DOUBLE: scf.while (%[[CARRIED:.*]] = %[[BUF0]]
  // CHECK-DOUBLE: scf.condition(%{{.*}}) %[[CARRIED]]
  // CHECK-DOUBLE: hivm.hir.copy ins(%[[BUF1]] : {{.*}}) outs(%[[COPIED:.*]] :
  // CHECK-DOUBLE: scf.yield %[[COPIED]]
  %r = scf.while (%arg = %buffer0, %cond = %true) : (tensor<16xf32>, i1) -> tensor<16xf32> {
    scf.condition(%cond) %arg : tensor<16xf32>
  } do {
  ^bb0(%arg: tensor<16xf32>):
    scf.yield %buffer1, %false : tensor<16xf32>, i1
  }
  return %r : tensor<16xf32>
}

// -----

// The nested for updates the loop-carried tensor, while the else branch
// captures the original init.
// CHECK-LABEL: func.func @while_init_captured_in_if(
// CHECK: hivm.hir.vbrc {{.*}} outs(%[[ZERO:[^ ]+]] :
// CHECK: hivm.hir.copy ins(%[[ZERO]] : memref<16xf32>) outs(%[[COPIED:[^ ]+]] : memref<16xf32>)
// CHECK-NEXT: scf.while ({{[^,]+}}, %{{[^ ]+}} = %[[COPIED]])
// CHECK: } else {
// CHECK: memref.copy %[[ZERO]], %[[ELSE:[^ ]+]]
// CHECK-NEXT: scf.yield %[[ELSE]]
func.func @while_init_captured_in_if(%enabled: i1, %limit: index, %input: tensor<16xf32>) -> tensor<16xf32> {
  %false = arith.constant false
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<16xf32>
  %zero = hivm.hir.vbrc ins(%z : f32) outs(%empty : tensor<16xf32>) -> tensor<16xf32>
  %result = scf.while (%cond = %enabled, %acc = %zero) : (i1, tensor<16xf32>) -> tensor<16xf32> {
    scf.condition(%cond) %acc : tensor<16xf32>
  } do {
  ^bb0(%acc: tensor<16xf32>):
    %next = scf.for %i = %c0 to %limit step %c1 iter_args(%running = %acc) -> (tensor<16xf32>) {
      %first = arith.cmpi eq, %i, %c0 : index
      %part = scf.if %first -> tensor<16xf32> {
        %empty_1 = tensor.empty() : tensor<16xf32>
        %res = hivm.hir.load ins(%input: tensor<16xf32>) outs(%empty_1 : tensor<16xf32>) -> tensor<16xf32>
        scf.yield %res : tensor<16xf32>
      } else {
        scf.yield %zero : tensor<16xf32>
      }
      %dst = tensor.empty() : tensor<16xf32>
      %sum = hivm.hir.vadd ins(%running, %part : tensor<16xf32>, tensor<16xf32>) outs(%dst : tensor<16xf32>) -> tensor<16xf32>
      scf.yield %sum : tensor<16xf32>
    }
    scf.yield %false, %next : i1, tensor<16xf32>
  }
  return %result : tensor<16xf32>
}

// -----

// Forward the two before arguments in reverse order and update both tensors
// in the after region.
// CHECK-LABEL: func.func @while_condition_swapped_args(
// CHECK: scf.while (%[[BEFORE0:[^ ]+]] = {{.*}}, %[[BEFORE1:[^ ]+]] = {{.*}})
// CHECK: scf.condition(%{{.*}}) %[[BEFORE1]], %[[BEFORE0]] : memref<32xf32>, memref<16xf32>
// CHECK: ^bb0(%[[AFTER0:[^ :]+]]: memref<32xf32>, %[[AFTER1:[^ :]+]]: memref<16xf32>):
// CHECK: hivm.hir.vadd ins(%[[AFTER0]], %[[AFTER0]] : {{.*}}) outs(%[[NEXT0:[^ ]+]] : memref<32xf32>)
// CHECK: hivm.hir.vadd ins(%[[AFTER1]], %[[AFTER1]] : {{.*}}) outs(%[[NEXT1:[^ ]+]] : memref<16xf32>)
// CHECK: scf.yield %[[NEXT1]], %[[NEXT0]] : memref<16xf32>, memref<32xf32>
func.func @while_condition_swapped_args(%arg0: i1) -> (tensor<32xf32>, tensor<16xf32>) {
  %0 = arith.constant 1.0 : f32
  %1 = arith.constant 2.0 : f32
  %2 = tensor.empty() : tensor<16xf32>
  %3 = tensor.empty() : tensor<32xf32>
  %4 = hivm.hir.vbrc ins(%0 : f32) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
  %5 = hivm.hir.vbrc ins(%1 : f32) outs(%3 : tensor<32xf32>) -> tensor<32xf32>
  %6:2 = scf.while (%arg3 = %4, %arg4 = %5) : (tensor<16xf32>, tensor<32xf32>) -> (tensor<32xf32>, tensor<16xf32>) {
    scf.condition(%arg0) %arg4, %arg3 : tensor<32xf32>, tensor<16xf32>
  } do {
  ^bb0(%arg3: tensor<32xf32>, %arg4: tensor<16xf32>):
    %7 = tensor.empty() : tensor<32xf32>
    %8 = hivm.hir.vadd ins(%arg3, %arg3 : tensor<32xf32>, tensor<32xf32>) outs(%7 : tensor<32xf32>) -> tensor<32xf32>
    %9 = tensor.empty() : tensor<16xf32>
    %10 = hivm.hir.vadd ins(%arg4, %arg4 : tensor<16xf32>, tensor<16xf32>) outs(%9 : tensor<16xf32>) -> tensor<16xf32>
    scf.yield %10, %8 : tensor<16xf32>, tensor<32xf32>
  }
  return %6#0, %6#1 : tensor<32xf32>, tensor<16xf32>
}

// -----

// The before region updates both tensors and the after region forwards them
// in the same order.
// CHECK-LABEL: func.func @while_condition_updates_args(
// CHECK: scf.while (%[[BEFORE_NARROW:[^ ]+]] = {{.*}}, %[[BEFORE_WIDE:[^ ]+]] = {{.*}})
// CHECK: hivm.hir.vadd ins(%[[BEFORE_NARROW]], %[[BEFORE_NARROW]] : {{.*}}) outs(%[[NEXT_NARROW:[^ ]+]] : memref<16xf32>)
// CHECK: hivm.hir.vadd ins(%[[BEFORE_WIDE]], %[[BEFORE_WIDE]] : {{.*}}) outs(%[[NEXT_WIDE:[^ ]+]] : memref<32xf32>)
// CHECK: scf.condition(%{{.*}}) %[[NEXT_NARROW]], %[[NEXT_WIDE]] : memref<16xf32>, memref<32xf32>
// CHECK: ^bb0(%[[AFTER_NARROW:[^ :]+]]: memref<16xf32>, %[[AFTER_WIDE:[^ :]+]]: memref<32xf32>):
// CHECK: memref.copy %[[AFTER_NARROW]], %[[YIELD_NARROW:[^ ]+]] : memref<16xf32> to memref<16xf32>
// CHECK: memref.copy %[[AFTER_WIDE]], %[[YIELD_WIDE:[^ ]+]] : memref<32xf32> to memref<32xf32>
// CHECK-NEXT: scf.yield %[[YIELD_NARROW]], %[[YIELD_WIDE]] : memref<16xf32>, memref<32xf32>
func.func @while_condition_updates_args(%arg0: i1) -> (tensor<16xf32>, tensor<32xf32>) {
  %0 = arith.constant 1.0 : f32
  %1 = arith.constant 2.0 : f32
  %2 = tensor.empty() : tensor<16xf32>
  %3 = tensor.empty() : tensor<32xf32>
  %4 = hivm.hir.vbrc ins(%0 : f32) outs(%2 : tensor<16xf32>) -> tensor<16xf32>
  %5 = hivm.hir.vbrc ins(%1 : f32) outs(%3 : tensor<32xf32>) -> tensor<32xf32>
  %6:2 = scf.while (%arg1 = %4, %arg2 = %5)
      : (tensor<16xf32>, tensor<32xf32>) -> (tensor<16xf32>, tensor<32xf32>) {
    %7 = tensor.empty() : tensor<16xf32>
    %8 = hivm.hir.vadd ins(%arg1, %arg1 : tensor<16xf32>, tensor<16xf32>)
        outs(%7 : tensor<16xf32>) -> tensor<16xf32>
    %9 = tensor.empty() : tensor<32xf32>
    %10 = hivm.hir.vadd ins(%arg2, %arg2 : tensor<32xf32>, tensor<32xf32>)
        outs(%9 : tensor<32xf32>) -> tensor<32xf32>
    scf.condition(%arg0) %8, %10 : tensor<16xf32>, tensor<32xf32>
  } do {
  ^bb0(%arg1: tensor<16xf32>, %arg2: tensor<32xf32>):
    scf.yield %arg1, %arg2 : tensor<16xf32>, tensor<32xf32>
  }
  return %6#0, %6#1 : tensor<16xf32>, tensor<32xf32>
}
