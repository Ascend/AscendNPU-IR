// DEFINE: %{oneshot-analysis-options}=analysis-heuristic=top-down allow-return-allocs-from-loops bufferize-function-boundaries
// RUN: bishengir-opt %s -tensor-copy-insertion="%{oneshot-analysis-options}" -hivm-decompose-alloc-tensor-copy \
// RUN:     -split-input-file | FileCheck %s --check-prefix=CHECK-SINGLE
// RUN: bishengir-opt %s -tensor-copy-insertion="%{oneshot-analysis-options}" -hivm-decompose-alloc-tensor-copy \
// RUN:     -tensor-copy-insertion="%{oneshot-analysis-options}" -hivm-decompose-alloc-tensor-copy \
// RUN:     -split-input-file | FileCheck %s --check-prefix=CHECK-DOUBLE

// CHECK-SINGLE-LABEL: module {
// CHECK-DOUBLE-LABEL: module {
module {

  func.func @init_vf(%arg0: tensor<16xf32>) -> tensor<16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %c0 = arith.constant 0 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = vector.transfer_write %cst, %arg0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
    return %1 : tensor<16xf32>
  }

  func.func @test_vf(%arg0: tensor<16xf32>, %arg1: tensor<16xf32>) -> tensor<16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = vector.transfer_write %cst, %arg1[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
    %2 = vector.transfer_read %1[%c0], %cst_0, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
    %3 = vector.transfer_read %arg0[%c0], %cst_0, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
    %4 = arith.addf %3, %2 : vector<64xf32>
    %5 = vector.transfer_write %4, %arg1[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
    return %5 : tensor<16xf32>
  }
  // CHECK-SINGLE-LABEL: func.func @test_conflict_in_vf(
  // CHECK-DOUBLE-LABEL: func.func @test_conflict_in_vf(
  // CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
  // CHECK-DOUBLE-NOT: = hivm.hir.copy
  func.func @test_conflict_in_vf(%arg0: tensor<16xf32>, %arg1: memref<16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16xf32>
    %1 = func.call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16xf32>) -> tensor<16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16xf32>) : i32 {
      %3 = tensor.empty() : tensor<16xf32>
      // CHECK-SINGLE: %[[CALL_RESULT:.*]] = func.call @test_vf
      %4 = func.call @test_vf(%arg3, %3) {hivm.vector_function, no_inline} : (tensor<16xf32>, tensor<16xf32>) -> tensor<16xf32>
      // CHECK-SINGLE: %[[ALLOC:.*]] = hivm.hir.copy ins(%[[CALL_RESULT]] : tensor<16xf32>)
      // CHECK-SINGLE: scf.yield %[[ALLOC]] : tensor<16xf32>
      scf.yield %4 : tensor<16xf32>
    }
    return
  }
}

// -----

// CHECK-SINGLE-LABEL: module {
// CHECK-DOUBLE-LABEL: module {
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
  // CHECK-SINGLE-LABEL: func.func @test_vf(
  // CHECK-SINGLE-NOT: hivm.hir.copy
  // CHECK-DOUBLE-LABEL: func.func @test_vf(
  // CHECK-DOUBLE-NOT: = hivm.hir.copy
  func.func @test_vf(%arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<0.000000e+00> : vector<64xf32>
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg1) -> (tensor<16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %extracted_slice_1 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %2 = vector.transfer_read %extracted_slice[%c0], %cst_0, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
      %3 = vector.transfer_write %2, %extracted_slice_1[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %3 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %1 : tensor<16x16xf32>
  }
  // CHECK-SINGLE-LABEL: func.func @test_not_conflict_in_vf(
  // CHECK-DOUBLE-LABEL: func.func @test_not_conflict_in_vf(
  // CHECK-DOUBLE-NOT: = hivm.hir.copy
  func.func @test_not_conflict_in_vf(%arg0: tensor<16x16xf32>, %arg1: memref<16x16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16x16xf32>
    %1 = func.call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16x16xf32>) -> tensor<16x16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16x16xf32>) : i32 {
      %3 = tensor.empty() : tensor<16x16xf32>
      // CHECK-SINGLE: %[[CALL_RESULT:.*]] = func.call @test_vf
      %4 = func.call @test_vf(%arg3, %3) {hivm.vector_function, no_inline} : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
      // CHECK-SINGLE: scf.yield %[[CALL_RESULT]] : tensor<16x16xf32>
      scf.yield %4 : tensor<16x16xf32>
    }
    return
  }
}

// -----

// CHECK-SINGLE-LABEL: module {
// CHECK-DOUBLE-LABEL: module {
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

  func.func @test_vf(%arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<0.000000e+00> : vector<64xf32>
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg1) -> (tensor<16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%c0, %arg2] [16, 1] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %extracted_slice_1 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %2 = vector.transfer_read %extracted_slice[%c0], %cst_0, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
      %3 = vector.transfer_write %2, %extracted_slice_1[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %3 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %1 : tensor<16x16xf32>
  }
  // CHECK-SINGLE-LABEL: func.func @test_transpose_in_vf(
  // CHECK-DOUBLE-LABEL: func.func @test_transpose_in_vf(
  // CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
  // CHECK-DOUBLE-NOT: = hivm.hir.copy
  func.func @test_transpose_in_vf(%arg0: tensor<16x16xf32>, %arg1: memref<16x16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16x16xf32>
    %1 = func.call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16x16xf32>) -> tensor<16x16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16x16xf32>) : i32 {
      %3 = tensor.empty() : tensor<16x16xf32>
      // CHECK-SINGLE: %[[CALL_RESULT:.*]] = func.call @test_vf
      %4 = func.call @test_vf(%arg3, %3) {hivm.vector_function, no_inline} : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
      // CHECK-SINGLE: %[[ALLOC:.*]] = hivm.hir.copy ins(%[[CALL_RESULT]] : tensor<16x16xf32>)
      // CHECK-SINGLE: scf.yield %[[ALLOC]] : tensor<16x16xf32>
      scf.yield %4 : tensor<16x16xf32>
    }
    return
  }
}

// -----

// CHECK-SINGLE-LABEL: module {
// CHECK-DOUBLE-LABEL: module {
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
        %extracted_slice = tensor.extract_slice %arg0[%arg2, %arg4, %c0] [1, 1, 16] [1, 1, 1] : tensor<16x16x16xf32> to tensor<16xf32>
        %extracted_slice_1 = tensor.extract_slice %arg5[%arg2, %arg4, %c0] [1, 1, 16] [1, 1, 1] : tensor<16x16x16xf32> to tensor<16xf32>
        %3 = vector.transfer_read %extracted_slice[%c0], %cst_0, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
        %4 = vector.transfer_write %3, %extracted_slice_1[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
        %inserted_slice = tensor.insert_slice %4 into %arg5[%arg2, %arg4, %c0] [1, 1, 16] [1, 1, 1] : tensor<16xf32> into tensor<16x16x16xf32>
        scf.yield %inserted_slice : tensor<16x16x16xf32>
      }
      scf.yield %2 : tensor<16x16x16xf32>
    }
    return %1 : tensor<16x16x16xf32>
  }
  // CHECK-SINGLE-LABEL: func.func @test_not_conflict_in_vf_with_nest_loop(
  // CHECK-DOUBLE-LABEL: func.func @test_not_conflict_in_vf_with_nest_loop(
  // CHECK-DOUBLE-NOT: = hivm.hir.copy
  func.func @test_not_conflict_in_vf_with_nest_loop(%arg0: tensor<16x16x16xf32>, %arg1: memref<16x16x16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16x16x16xf32>
    %1 = call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16x16x16xf32>) -> tensor<16x16x16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16x16x16xf32>)  : i32 {
      %3 = tensor.empty() : tensor<16x16x16xf32>
      // CHECK-SINGLE: %[[CALL_RESULT:.*]] = func.call @test_vf
      %4 = func.call @test_vf(%arg3, %3) {hivm.vector_function, no_inline} : (tensor<16x16x16xf32>, tensor<16x16x16xf32>) -> tensor<16x16x16xf32>
      // CHECK-SINGLE: scf.yield %[[CALL_RESULT]] : tensor<16x16x16xf32>
      scf.yield %4 : tensor<16x16x16xf32>
    }
    return
  }
}

// -----

// CHECK-SINGLE-LABEL: module {
// CHECK-DOUBLE-LABEL: module {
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

  func.func @test_double_for_vf(%arg0: tensor<16x16xf32>, %arg1: tensor<16x16xf32>) -> tensor<16x16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<0.000000e+00> : vector<64xf32>
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %arg1) -> (tensor<16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %extracted_slice_1 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %3 = vector.transfer_read %extracted_slice[%c0], %cst_0, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
      %4 = vector.transfer_write %3, %extracted_slice_1[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %4 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    %3 = scf.for %arg2 = %c0 to %c16 step %c1 iter_args(%arg3 = %1) -> (tensor<16x16xf32>) {
      %extracted_slice = tensor.extract_slice %arg0[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %extracted_slice_1 = tensor.extract_slice %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16x16xf32> to tensor<16xf32>
      %3 = vector.transfer_read %extracted_slice[%c0], %cst_0, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
      %4 = vector.transfer_write %3, %extracted_slice_1[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
      %inserted_slice = tensor.insert_slice %4 into %arg3[%arg2, %c0] [1, 16] [1, 1] : tensor<16xf32> into tensor<16x16xf32>
      scf.yield %inserted_slice : tensor<16x16xf32>
    }
    return %3 : tensor<16x16xf32>
  }


  // CHECK-SINGLE-LABEL: func.func @test_double_for_conflict_in_vf(
  // CHECK-DOUBLE-LABEL: func.func @test_double_for_conflict_in_vf(
  // CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
  // CHECK-DOUBLE-NOT: = hivm.hir.copy
  func.func @test_double_for_conflict_in_vf(%arg0: tensor<16x16xf32>, %arg1: memref<16x16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16x16xf32>
    %1 = func.call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16x16xf32>) -> tensor<16x16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16x16xf32>) : i32 {
      %3 = tensor.empty() : tensor<16x16xf32>
      // CHECK-SINGLE: %[[CALL_RESULT:.*]] = func.call @test_double_for_vf
      %4 = func.call @test_double_for_vf(%arg3, %3) {hivm.vector_function, no_inline} : (tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
      // CHECK-SINGLE: %[[ALLOC:.*]] = hivm.hir.copy ins(%[[CALL_RESULT]] : tensor<16x16xf32>)
      // CHECK-SINGLE: scf.yield %[[ALLOC]] : tensor<16x16xf32>
      scf.yield %4 : tensor<16x16xf32>
    }
    return
  }
}

// -----

// CHECK-SINGLE-LABEL: module {
// CHECK-DOUBLE-LABEL: module {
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
  // CHECK-SINGLE-LABEL: func.func @test_double_for_not_conflict_in_vf(
  // CHECK-DOUBLE-LABEL: func.func @test_double_for_not_conflict_in_vf(
  // CHECK-DOUBLE-NOT: = hivm.hir.copy
  func.func @test_double_for_not_conflict_in_vf(%arg0: tensor<16x16xf32>, %arg1: memref<16x16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16x16xf32>
    %1 = call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16x16xf32>) -> tensor<16x16xf32>
    %2 = scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 iter_args(%arg3 = %1) -> (tensor<16x16xf32>)  : i32 {
      %3 = tensor.empty() : tensor<16x16xf32>
      %4 = tensor.empty() : tensor<16x16xf32>
      // CHECK-SINGLE: %[[CALL_RESULT:.*]] = func.call @test_double_for_vf
      %5 = func.call @test_double_for_vf(%arg3, %3, %4) {hivm.vector_function, no_inline} : (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xf32>) -> tensor<16x16xf32>
      // CHECK-SINGLE: scf.yield %[[CALL_RESULT]] : tensor<16x16xf32>
      scf.yield %5 : tensor<16x16xf32>
    }
    return
  }
}

// -----

// CHECK-SINGLE-LABEL: module {
// CHECK-DOUBLE-LABEL: module {
module {

  func.func @init_vf(%arg0: tensor<16xf32>) -> tensor<16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %c0 = arith.constant 0 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = vector.transfer_write %cst, %arg0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
    return %1 : tensor<16xf32>
  }

  func.func @test_vf(%arg0: tensor<16xf32>) -> tensor<16xf32> attributes {hivm.vector_function, no_inline} {
    %cst = arith.constant dense<1.000000e+00> : vector<64xf32>
    %cst_0 = arith.constant 0.000000e+00 : f32
    %c0 = arith.constant 0 : index
    %0 = vector.constant_mask [16] : vector<64xi1>
    %1 = vector.transfer_read %arg0[%c0], %cst_0, %0 {in_bounds = [true]} : tensor<16xf32>, vector<64xf32>
    %2 = arith.addf %1, %cst : vector<64xf32>
    %3 = vector.transfer_write %2, %arg0[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<16xf32>
    return %3 : tensor<16xf32>
  }
  // CHECK-SINGLE-LABEL: func.func @test_conflict_in_for(
  // CHECK-DOUBLE-LABEL: func.func @test_conflict_in_for(
  // CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
  // CHECK-DOUBLE-NOT: = hivm.hir.copy
  func.func @test_conflict_in_for(%arg0: tensor<16xf32>, %arg1: memref<16xf32>) {
    %c0_i32 = arith.constant 0 : i32
    %c8_i32 = arith.constant 8 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = tensor.empty() : tensor<16xf32>
    // CHECK-SINGLE: %[[CALL_RESULT:.*]] = call @init_vf
    %1 = func.call @init_vf(%0) {hivm.vector_function, no_inline} : (tensor<16xf32>) -> tensor<16xf32>
    scf.for %arg2 = %c0_i32 to %c8_i32 step %c1_i32 : i32 {
      // CHECK-SINGLE: %[[ALLOC:.*]] = hivm.hir.copy ins(%[[CALL_RESULT]] : tensor<16xf32>)
      %2 = func.call @test_vf(%1) {hivm.vector_function, no_inline} : (tensor<16xf32>) -> tensor<16xf32>
      hivm.hir.store ins(%2 : tensor<16xf32>) outs(%arg1 : memref<16xf32>)
    }
    return
  }
}

// -----

// Repeat the matching-slice update in an outer loop without iter_args.
// CHECK-SINGLE-LABEL: func.func @triple_nested_for_slice_fresh_dest(
// CHECK-DOUBLE-LABEL: func.func @triple_nested_for_slice_fresh_dest(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @triple_nested_for_slice_fresh_dest(%arg0: memref<16xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %cst = arith.constant 0.0 : f32
  scf.for %arg1 = %c0 to %c2 step %c1 {
    %0 = tensor.empty() : tensor<16xf32>
    %1 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
    // CHECK-SINGLE: %[[RESULT:.*]] = scf.for {{.*}} iter_args(
    %2 = scf.for %arg2 = %c0 to %c2 step %c1 iter_args(%arg3 = %1) -> tensor<16xf32> {
      %3 = tensor.empty() : tensor<16xf32>
      // CHECK-SINGLE: %[[INNER:.*]] = scf.for {{.*}} iter_args(
      %4 = scf.for %arg4 = %c0 to %c16 step %c4 iter_args(%arg5 = %3) -> tensor<16xf32> {
        %extracted_slice = tensor.extract_slice %arg3[%arg4] [4] [1] : tensor<16xf32> to tensor<4xf32>
        %extracted_slice_0 = tensor.extract_slice %arg5[%arg4] [4] [1] : tensor<16xf32> to tensor<4xf32>
        // CHECK-SINGLE: %[[ABS:.*]] = hivm.hir.vabs
        %5 = hivm.hir.vabs ins(%extracted_slice : tensor<4xf32>) outs(%extracted_slice_0 : tensor<4xf32>) -> tensor<4xf32>
        // CHECK-SINGLE-NEXT: %[[INSERT:.*]] = tensor.insert_slice %[[ABS]] into
        %inserted_slice = tensor.insert_slice %5 into %arg5[%arg4] [4] [1] : tensor<4xf32> into tensor<16xf32>
        // CHECK-SINGLE-NEXT: scf.yield %[[INSERT]] : tensor<16xf32>
        scf.yield %inserted_slice : tensor<16xf32>
      }
      // CHECK-SINGLE-NEXT: }
      // CHECK-SINGLE-NEXT: %[[ALLOC:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
      // CHECK-SINGLE-NEXT: %[[COPY:.*]] = hivm.hir.copy ins(%[[INNER]] : tensor<16xf32>) outs(%[[ALLOC]] : tensor<16xf32>)
      // CHECK-SINGLE-NEXT: scf.yield %[[COPY]] : tensor<16xf32>
      scf.yield %4 : tensor<16xf32>
    }
    // CHECK-SINGLE: hivm.hir.store ins(%[[RESULT]] : tensor<16xf32>)
    hivm.hir.store ins(%2 : tensor<16xf32>) outs(%arg0 : memref<16xf32>)
  }
  return
}
// -----

// Matching slices in the inner loop must be checked when yielding its result
// from the outer loop.
// CHECK-SINGLE-LABEL: func.func @nested_matching_slice_sources(
// CHECK-DOUBLE-LABEL: func.func @nested_matching_slice_sources(
// CHECK-DOUBLE-COUNT-1: = hivm.hir.copy
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @nested_matching_slice_sources(%arg0: memref<16xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %cst = arith.constant 0.0 : f32
  %0 = tensor.empty() : tensor<16xf32>
  %1 = hivm.hir.vbrc ins(%cst : f32) outs(%0 : tensor<16xf32>) -> tensor<16xf32>
  // CHECK-SINGLE: %[[RESULT:.*]] = scf.for {{.*}} iter_args(
  %2 = scf.for %arg1 = %c0 to %c2 step %c1 iter_args(%arg2 = %1) -> tensor<16xf32> {
    %3 = tensor.empty() : tensor<16xf32>
    // CHECK-SINGLE: %[[INNER:.*]] = scf.for {{.*}} iter_args(
    %4 = scf.for %arg3 = %c0 to %c16 step %c4 iter_args(%arg4 = %3) -> tensor<16xf32> {
      %extracted_slice = tensor.extract_slice %arg2[%arg3] [4] [1] : tensor<16xf32> to tensor<4xf32>
      %extracted_slice_0 = tensor.extract_slice %arg4[%arg3] [4] [1] : tensor<16xf32> to tensor<4xf32>
      // CHECK-SINGLE: %[[ABS:.*]] = hivm.hir.vabs
      %5 = hivm.hir.vabs ins(%extracted_slice : tensor<4xf32>) outs(%extracted_slice_0 : tensor<4xf32>) -> tensor<4xf32>
      // CHECK-SINGLE-NEXT: %[[INSERT:.*]] = tensor.insert_slice %[[ABS]] into
      %inserted_slice = tensor.insert_slice %5 into %arg4[%arg3] [4] [1] : tensor<4xf32> into tensor<16xf32>
      // CHECK-SINGLE-NEXT: scf.yield %[[INSERT]] : tensor<16xf32>
      scf.yield %inserted_slice : tensor<16xf32>
    }
    // CHECK-SINGLE-NEXT: }
    // CHECK-SINGLE-NEXT: %[[ALLOC:.*]] = bufferization.alloc_tensor() : tensor<16xf32>
    // CHECK-SINGLE-NEXT: %[[COPY:.*]] = hivm.hir.copy ins(%[[INNER]] : tensor<16xf32>) outs(%[[ALLOC]] : tensor<16xf32>)
    // CHECK-SINGLE-NEXT: scf.yield %[[COPY]] : tensor<16xf32>
    scf.yield %4 : tensor<16xf32>
  }
  // CHECK-SINGLE: hivm.hir.store ins(%[[RESULT]] : tensor<16xf32>)
  hivm.hir.store ins(%2 : tensor<16xf32>) outs(%arg0 : memref<16xf32>)
  return
}
// -----

// The insert overwrites the same subset in every iteration, so its
// destination operand can bufferize in place.
// CHECK-SINGLE-LABEL: func.func @loop_invariant_size(
// CHECK-DOUBLE-LABEL: func.func @loop_invariant_size(
// CHECK-DOUBLE-NOT: = hivm.hir.copy
func.func @loop_invariant_size(%arg0: index) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  // CHECK-SINGLE: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
  %cst = arith.constant 0.0 : f32
  %cst_0 = arith.constant 1.0 : f32
  %0 = tensor.empty(%arg0) : tensor<?xf32>
  %1 = hivm.hir.vbrc ins(%cst_0 : f32) outs(%0 : tensor<?xf32>) -> tensor<?xf32>
  %2 = tensor.empty() : tensor<8xf32>
  // CHECK-SINGLE: %[[DEST:.*]] = hivm.hir.vbrc ins(%[[ZERO]] : f32) {{.*}} -> tensor<8xf32>
  %3 = hivm.hir.vbrc ins(%cst : f32) outs(%2 : tensor<8xf32>) -> tensor<8xf32>
  // CHECK-SINGLE: scf.for
  // CHECK-SINGLE-NOT: = hivm.hir.copy
  %4 = scf.for %arg1 = %c0 to %c2 step %c1 iter_args(%arg2 = %cst) -> f32 {
    // CHECK-SINGLE: %[[INSERT:.*]] = tensor.insert_slice %{{.*}} into %[[DEST]][0] [%arg0] [1]
    %inserted_slice = tensor.insert_slice %1 into %3[0] [%arg0] [1] : tensor<?xf32> into tensor<8xf32>
    // CHECK-SINGLE-NEXT: tensor.extract %[[INSERT]][
    %extracted = tensor.extract %inserted_slice[%c0] : tensor<8xf32>
    %5 = arith.addf %arg2, %extracted : f32
    scf.yield %5 : f32
  }
  return %4 : f32
}
