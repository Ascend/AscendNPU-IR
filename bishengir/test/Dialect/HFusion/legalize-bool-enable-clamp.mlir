// RUN: bishengir-opt -hfusion-legalize-bool="enable-clamp=true" %s -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func.func @triton_pw_rdc5d
module attributes {hacc.target = #hacc.target<"Ascend950PR_957b">} {
  func.func @triton_pw_rdc5d(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi8> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xi8> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg4: memref<?xi8> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c0_i8 = arith.constant 0 : i8
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [9, 3, 2, 4, 17], strides: [408, 136, 68, 17, 1] : memref<?xi8> to memref<9x3x2x4x17xi8, strided<[408, 136, 68, 17, 1]>>
    %alloc = memref.alloc() : memref<9x3x2x4x17xi8>
    memref.copy %reinterpret_cast, %alloc {was_bool_to_int8 = true} : memref<9x3x2x4x17xi8, strided<[408, 136, 68, 17, 1]>> to memref<9x3x2x4x17xi8>
    %0 = bufferization.to_tensor %alloc restrict writable {was_bool_to_int8 = true} : memref<9x3x2x4x17xi8>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [9, 3, 2, 4, 17], strides: [408, 136, 68, 17, 1] : memref<?xi8> to memref<9x3x2x4x17xi8, strided<[408, 136, 68, 17, 1]>>
    %alloc_1 = memref.alloc() : memref<9x3x2x4x17xi8>
    memref.copy %reinterpret_cast_0, %alloc_1 {was_bool_to_int8 = true} : memref<9x3x2x4x17xi8, strided<[408, 136, 68, 17, 1]>> to memref<9x3x2x4x17xi8>
    %1 = bufferization.to_tensor %alloc_1 restrict writable {was_bool_to_int8 = true} : memref<9x3x2x4x17xi8>

    // CHECK: %[[TENSOR_0:.*]] = bufferization.to_tensor
    // CHECK: %[[TENSOR_1:.*]] = bufferization.to_tensor

    // Both operands are canonical pseudo-bools, so "add + clamp-to-nonzero"
    // collapses into a vor followed by a "& 1" canonicalization -- no extsi /
    // i32 fill / arith.cmpi.
    // CHECK: %[[OR:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vor>, is_clamped = true} ins(%[[TENSOR_0]], %[[TENSOR_1]] : tensor<9x3x2x4x17xi8>, tensor<9x3x2x4x17xi8>)
    // CHECK: %[[ONES:.*]] = linalg.fill ins(%c1_i8 : i8) outs(%{{.*}} : tensor<9x3x2x4x17xi8>) -> tensor<9x3x2x4x17xi8>
    // CHECK: %[[CLAMPED:.*]] = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vand>, was_bool_to_int8 = true} ins(%[[OR]], %[[ONES]] : tensor<9x3x2x4x17xi8>, tensor<9x3x2x4x17xi8>)
    // CHECK-NOT: arith.extsi
    // CHECK-NOT: arith.cmpi
    %2 = arith.addi %0, %1 : tensor<9x3x2x4x17xi8>

    %3 = tensor.empty() : tensor<9x3x2x4xi8>
    %4 = linalg.fill ins(%c0_i8 : i8) outs(%3 : tensor<9x3x2x4xi8>) -> tensor<9x3x2x4xi8>

    // CHECK: %[[REDUCED:.*]] = linalg.reduce ins(%[[CLAMPED]] : tensor<9x3x2x4x17xi8>)
    %reduced = linalg.reduce ins(%2 : tensor<9x3x2x4x17xi8>) outs(%4 : tensor<9x3x2x4xi8>) dimensions = [4]
      (%in: i8, %init: i8) {
        %5 = arith.xori %in, %init : i8
        linalg.yield %5 : i8
      }
    %expanded = tensor.expand_shape %reduced [[0], [1], [2], [3, 4]] output_shape [9, 3, 2, 4, 1] : tensor<9x3x2x4xi8> into tensor<9x3x2x4x1xi8>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [9, 3, 2, 4, 1], strides: [24, 8, 4, 1, 1] : memref<?xi8> to memref<9x3x2x4x1xi8, strided<[24, 8, 4, 1, 1]>>
    bufferization.materialize_in_destination %expanded in writable %reinterpret_cast_2 : (tensor<9x3x2x4x1xi8>, memref<9x3x2x4x1xi8, strided<[24, 8, 4, 1, 1]>>) -> ()
    return
  }
}

// -----

// CHECK-LABEL: func.func @triton_sum_bool_reduce
func.func @triton_sum_bool_reduce(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi8> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xi8> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
  %c0 = arith.constant 0 : index
  %c0_i8 = arith.constant 0 : i8
  %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [512], strides: [1] : memref<?xi8> to memref<512xi8, strided<[1]>>
  %alloc = memref.alloc() : memref<512xi8>
  memref.copy %reinterpret_cast, %alloc {was_bool_to_int8 = true} : memref<512xi8, strided<[1]>> to memref<512xi8>
  // CHECK: %[[SRC:.*]] = bufferization.to_tensor %alloc restrict writable {was_bool_to_int8 = true} : memref<512xi8>
  %0 = bufferization.to_tensor %alloc restrict writable {was_bool_to_int8 = true} : memref<512xi8>
  %1 = bufferization.alloc_tensor() : tensor<i8>
  %2 = linalg.fill ins(%c0_i8 : i8) outs(%1 : tensor<i8>) -> tensor<i8>
  %reduced = linalg.reduce ins(%0 : tensor<512xi8>) outs(%2 : tensor<i8>) dimensions = [0]
    (%in: i8, %init: i8) {
      // CHECK: %[[ADD:.*]] = arith.addi %in, %init : i8
      // CHECK: linalg.yield %[[ADD]] : i8
      %3 = arith.addi %in, %init : i8
      linalg.yield %3 : i8
    }
  %extracted = tensor.extract %reduced[] : tensor<i8>
  %3 = tensor.empty() : tensor<1xi8>
  %inserted = tensor.insert %extracted into %3[%c0] : tensor<1xi8>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1]>>
  bufferization.materialize_in_destination %inserted in writable %reinterpret_cast_0 : (tensor<1xi8>, memref<1xi8, strided<[1]>>) -> ()
  return
}

// -----

// CHECK-LABEL: func.func @triton_sum_bool_reduce_after_math_abs
func.func @triton_sum_bool_reduce_after_math_abs(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi8> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xi8> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
  %c0 = arith.constant 0 : index
  %c0_i8 = arith.constant 0 : i8
  %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [512], strides: [1] : memref<?xi8> to memref<512xi8, strided<[1]>>
  %alloc = memref.alloc() : memref<512xi8>
  memref.copy %reinterpret_cast, %alloc {was_bool_to_int8 = true} : memref<512xi8, strided<[1]>> to memref<512xi8>
  // CHECK: %[[MATH_SRC:.*]] = bufferization.to_tensor %alloc restrict writable {was_bool_to_int8 = true} : memref<512xi8>
  %0 = bufferization.to_tensor %alloc restrict writable {was_bool_to_int8 = true} : memref<512xi8>
  // CHECK: %[[MATH_ABS:.*]] = math.absi %[[MATH_SRC]] : tensor<512xi8>
  %1 = math.absi %0 : tensor<512xi8>
  %2 = bufferization.alloc_tensor() : tensor<i8>
  %3 = linalg.fill ins(%c0_i8 : i8) outs(%2 : tensor<i8>) -> tensor<i8>
  %reduced = linalg.reduce ins(%1 : tensor<512xi8>) outs(%3 : tensor<i8>) dimensions = [0]
    (%in: i8, %init: i8) {
      // CHECK: %[[MATH_ADD:.*]] = arith.addi %in, %init : i8
      // CHECK: linalg.yield %[[MATH_ADD]] : i8
      %4 = arith.addi %in, %init : i8
      linalg.yield %4 : i8
    }
  %extracted = tensor.extract %reduced[] : tensor<i8>
  %4 = tensor.empty() : tensor<1xi8>
  %inserted = tensor.insert %extracted into %4[%c0] : tensor<1xi8>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1]>>
  bufferization.materialize_in_destination %inserted in writable %reinterpret_cast_0 : (tensor<1xi8>, memref<1xi8, strided<[1]>>) -> ()
  return
}

// -----

// Pseudo-bool add followed by remsi: both operands of remsi are pseudo-bool,
// so the entire remainder folds to a zero constant (for a, b in {0,1},
// a % b is always 0).

// CHECK-LABEL: func.func @triton_bool_add_then_remsi
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @triton_bool_add_then_remsi(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xi8> {tt.tensor_kind = 1 : i32}, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [155], strides: [1] : memref<?xi8> to memref<155xi8, strided<[1]>>
    %alloc = memref.alloc() : memref<155xi8>
    memref.copy %reinterpret_cast, %alloc {was_bool_to_int8 = true} : memref<155xi8, strided<[1]>> to memref<155xi8>
    %0 = bufferization.to_tensor %alloc restrict writable {was_bool_to_int8 = true} : memref<155xi8>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [155], strides: [1] : memref<?xi8> to memref<155xi8, strided<[1]>>
    %alloc_1 = memref.alloc() : memref<155xi8>
    memref.copy %reinterpret_cast_0, %alloc_1 {was_bool_to_int8 = true} : memref<155xi8, strided<[1]>> to memref<155xi8>
    %1 = bufferization.to_tensor %alloc_1 restrict writable {was_bool_to_int8 = true} : memref<155xi8>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [155], strides: [1] : memref<?xi8> to memref<155xi8, strided<[1]>>
    %alloc_3 = memref.alloc() : memref<155xi8>
    memref.copy %reinterpret_cast_2, %alloc_3 {was_bool_to_int8 = true} : memref<155xi8, strided<[1]>> to memref<155xi8>
    %2 = bufferization.to_tensor %alloc_3 restrict writable {was_bool_to_int8 = true} : memref<155xi8>
    // addi on two pseudo-bools becomes vor + vand (clamp)
    %3 = arith.addi %0, %1 : tensor<155xi8>
    // remsi on two pseudo-bools (the clamped addi result + a pseudo-bool divisor)
    // should fold to zero constant
    // CHECK:     linalg.fill {was_bool_to_int8 = true} ins(%c0_i8 : i8)
    // CHECK-NOT: arith.remsi
    %4 = arith.remsi %3, %2 : tensor<155xi8>
    %reinterpret_cast_4 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [155], strides: [1] : memref<?xi8> to memref<155xi8, strided<[1]>>
    bufferization.materialize_in_destination %4 in writable %reinterpret_cast_4 : (tensor<155xi8>, memref<155xi8, strided<[1]>>) -> ()
    return
  }
}

// -----

// Pseudo-bool remsi where both operands are directly pseudo-bool (no add
// chain), verifying the pattern fires without relying on greedy rewrite order.

// CHECK-LABEL: func.func @triton_bool_direct_remsi
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @triton_bool_direct_remsi(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi8> {tt.tensor_kind = 1 : i32}, %arg5: i32, %arg6: i32, %arg7: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [128], strides: [1] : memref<?xi8> to memref<128xi8, strided<[1]>>
    %alloc = memref.alloc() : memref<128xi8>
    memref.copy %reinterpret_cast, %alloc {was_bool_to_int8 = true} : memref<128xi8, strided<[1]>> to memref<128xi8>
    %0 = bufferization.to_tensor %alloc restrict writable {was_bool_to_int8 = true} : memref<128xi8>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [128], strides: [1] : memref<?xi8> to memref<128xi8, strided<[1]>>
    %alloc_1 = memref.alloc() : memref<128xi8>
    memref.copy %reinterpret_cast_0, %alloc_1 {was_bool_to_int8 = true} : memref<128xi8, strided<[1]>> to memref<128xi8>
    %1 = bufferization.to_tensor %alloc_1 restrict writable {was_bool_to_int8 = true} : memref<128xi8>
    // CHECK:     linalg.fill {was_bool_to_int8 = true} ins(%c0_i8 : i8)
    // CHECK-NOT: arith.remsi
    %2 = arith.remsi %0, %1 : tensor<128xi8>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [128], strides: [1] : memref<?xi8> to memref<128xi8, strided<[1]>>
    bufferization.materialize_in_destination %2 in writable %reinterpret_cast_2 : (tensor<128xi8>, memref<128xi8, strided<[1]>>) -> ()
    return
  }
}

// -----

// Negative test: only the divisor is pseudo-bool, the dividend is plain i8.
// remsi must NOT be folded — the platform convention for int8 x % 0 is -1.

// CHECK-LABEL: func.func @triton_non_bool_dividend_remsi_preserved
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @triton_non_bool_dividend_remsi_preserved(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi8> {tt.tensor_kind = 1 : i32}, %arg5: i32, %arg6: i32, %arg7: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    // Non-bool dividend: no was_bool_to_int8 attribute
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [128], strides: [1] : memref<?xi8> to memref<128xi8, strided<[1]>>
    %alloc = memref.alloc() : memref<128xi8>
    memref.copy %reinterpret_cast, %alloc : memref<128xi8, strided<[1]>> to memref<128xi8>
    %0 = bufferization.to_tensor %alloc restrict writable : memref<128xi8>
    // Bool divisor
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [128], strides: [1] : memref<?xi8> to memref<128xi8, strided<[1]>>
    %alloc_1 = memref.alloc() : memref<128xi8>
    memref.copy %reinterpret_cast_0, %alloc_1 {was_bool_to_int8 = true} : memref<128xi8, strided<[1]>> to memref<128xi8>
    %1 = bufferization.to_tensor %alloc_1 restrict writable {was_bool_to_int8 = true} : memref<128xi8>
    // CHECK: arith.remsi
    %2 = arith.remsi %0, %1 : tensor<128xi8>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [128], strides: [1] : memref<?xi8> to memref<128xi8, strided<[1]>>
    bufferization.materialize_in_destination %2 in writable %reinterpret_cast_2 : (tensor<128xi8>, memref<128xi8, strided<[1]>>) -> ()
    return
  }
}

// -----

// CHECK-LABEL: func.func @triton_sum_bool_reduce_after_hfusion_abs
func.func @triton_sum_bool_reduce_after_hfusion_abs(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi8> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32}, %arg3: memref<?xi8> {tt.divisibility = 16 : i32, tt.tensor_kind = 1 : i32}, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
  %c0 = arith.constant 0 : index
  %c0_i8 = arith.constant 0 : i8
  %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [512], strides: [1] : memref<?xi8> to memref<512xi8, strided<[1]>>
  %alloc = memref.alloc() : memref<512xi8>
  memref.copy %reinterpret_cast, %alloc {was_bool_to_int8 = true} : memref<512xi8, strided<[1]>> to memref<512xi8>
  // CHECK: %[[HF_SRC:.*]] = bufferization.to_tensor %alloc restrict writable {was_bool_to_int8 = true} : memref<512xi8>
  %0 = bufferization.to_tensor %alloc restrict writable {was_bool_to_int8 = true} : memref<512xi8>
  %1 = bufferization.alloc_tensor() : tensor<512xi8>
  // CHECK: %[[HF_ABS:.*]] = hfusion.elemwise_unary {fun = #hfusion.unary_fn<absi>} ins(%[[HF_SRC]] : tensor<512xi8>) outs(%{{.*}} : tensor<512xi8>) -> tensor<512xi8>
  %2 = hfusion.elemwise_unary {fun = #hfusion.unary_fn<absi>} ins(%0 : tensor<512xi8>) outs(%1 : tensor<512xi8>) -> tensor<512xi8>
  %3 = bufferization.alloc_tensor() : tensor<i8>
  %4 = linalg.fill ins(%c0_i8 : i8) outs(%3 : tensor<i8>) -> tensor<i8>
  %reduced = linalg.reduce ins(%2 : tensor<512xi8>) outs(%4 : tensor<i8>) dimensions = [0]
    (%in: i8, %init: i8) {
      // CHECK: %[[HF_ADD:.*]] = arith.addi %in, %init : i8
      // CHECK: linalg.yield %[[HF_ADD]] : i8
      %5 = arith.addi %in, %init : i8
      linalg.yield %5 : i8
    }
  %extracted = tensor.extract %reduced[] : tensor<i8>
  %5 = tensor.empty() : tensor<1xi8>
  %inserted = tensor.insert %extracted into %5[%c0] : tensor<1xi8>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1]>>
  bufferization.materialize_in_destination %inserted in writable %reinterpret_cast_0 : (tensor<1xi8>, memref<1xi8, strided<[1]>>) -> ()
  return
}

// -----

// Regression test for prims.convert_element_type(bool, int8) followed by an
// ordinary integer addition. The operands still carry was_bool_to_int8 because
// the bool load is widened to i8, but the result is stored as a plain int8
// tensor and never consumed as a boolean. Such arithmetic must keep integer
// semantics (1 + 1 == 2) instead of being folded into a bitwise OR.

// CHECK-LABEL: func.func @triton_bool_to_int8_add
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @triton_bool_to_int8_add(%arg0: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg1: memref<?xi8> {tt.tensor_kind = 1 : i32}, %arg2: i32, %arg3: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [1009, 65], strides: [65, 1] : memref<?xi8> to memref<1009x65xi8, strided<[65, 1]>>
    %alloc = memref.alloc() : memref<1009x65xi8>
    memref.copy %reinterpret_cast, %alloc {was_bool_to_int8 = true} : memref<1009x65xi8, strided<[65, 1]>> to memref<1009x65xi8>
    %0 = bufferization.to_tensor %alloc restrict writable {was_bool_to_int8 = true} : memref<1009x65xi8>
    // CHECK: %[[ADD:.*]] = arith.addi %{{.*}}, %{{.*}} : tensor<1009x65xi8>
    %1 = arith.addi %0, %0 : tensor<1009x65xi8>
    // CHECK-NOT: hfusion.elemwise_binary
    %reinterpret_cast_1 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [1009, 65], strides: [65, 1] : memref<?xi8> to memref<1009x65xi8, strided<[65, 1]>>
    // CHECK: bufferization.materialize_in_destination %[[ADD]]
    bufferization.materialize_in_destination %1 in writable %reinterpret_cast_1 : (tensor<1009x65xi8>, memref<1009x65xi8, strided<[65, 1]>>) -> ()
    return
  }
}

// -----

// A chain of boolean additions that eventually feeds a logical reduction must
// still be clamped, even though each intermediate result is only used by
// another addition.

// CHECK-LABEL: func.func @triton_bool_add_chain_reduce
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @triton_bool_add_chain_reduce(%arg0: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg1: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg2: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi8> {tt.tensor_kind = 1 : i32}) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c0 = arith.constant 0 : index
    %c0_i8 = arith.constant 0 : i8
    %reinterpret_cast = memref.reinterpret_cast %arg0 to offset: [0], sizes: [512], strides: [1] : memref<?xi8> to memref<512xi8, strided<[1]>>
    %alloc = memref.alloc() : memref<512xi8>
    memref.copy %reinterpret_cast, %alloc {was_bool_to_int8 = true} : memref<512xi8, strided<[1]>> to memref<512xi8>
    %0 = bufferization.to_tensor %alloc restrict writable {was_bool_to_int8 = true} : memref<512xi8>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [512], strides: [1] : memref<?xi8> to memref<512xi8, strided<[1]>>
    %alloc_1 = memref.alloc() : memref<512xi8>
    memref.copy %reinterpret_cast_0, %alloc_1 {was_bool_to_int8 = true} : memref<512xi8, strided<[1]>> to memref<512xi8>
    %1 = bufferization.to_tensor %alloc_1 restrict writable {was_bool_to_int8 = true} : memref<512xi8>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg2 to offset: [0], sizes: [512], strides: [1] : memref<?xi8> to memref<512xi8, strided<[1]>>
    %alloc_3 = memref.alloc() : memref<512xi8>
    memref.copy %reinterpret_cast_2, %alloc_3 {was_bool_to_int8 = true} : memref<512xi8, strided<[1]>> to memref<512xi8>
    %2 = bufferization.to_tensor %alloc_3 restrict writable {was_bool_to_int8 = true} : memref<512xi8>
    // CHECK: hfusion.elemwise_binary {fun = #hfusion.binary_fn<vor>, is_clamped = true}
    %3 = arith.addi %0, %1 : tensor<512xi8>
    // CHECK: hfusion.elemwise_binary {fun = #hfusion.binary_fn<vor>, is_clamped = true}
    %4 = arith.addi %3, %2 : tensor<512xi8>
    %5 = tensor.empty() : tensor<i8>
    %6 = linalg.fill ins(%c0_i8 : i8) outs(%5 : tensor<i8>) -> tensor<i8>
    // CHECK: linalg.reduce
    %reduced = linalg.reduce ins(%4 : tensor<512xi8>) outs(%6 : tensor<i8>) dimensions = [0]
      (%in: i8, %init: i8) {
        %7 = arith.xori %in, %init : i8
        linalg.yield %7 : i8
      }
    %extracted = tensor.extract %reduced[] : tensor<i8>
    %8 = tensor.empty() : tensor<1xi8>
    %inserted = tensor.insert %extracted into %8[%c0] : tensor<1xi8>
    %reinterpret_cast_4 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1]>>
    bufferization.materialize_in_destination %inserted in writable %reinterpret_cast_4 : (tensor<1xi8>, memref<1xi8, strided<[1]>>) -> ()
    return
  }
}

// -----

// CHECK-LABEL: func.func @i1_arithmetic(
// CHECK: %[[SUM:.*]] = arith.xori %arg0, %arg1 : tensor<32xi1>
// CHECK: %[[MIN:.*]] = arith.andi %arg0, %arg1 : tensor<32xi1>
// CHECK: %[[MAX:.*]] = arith.ori %arg0, %arg1 : tensor<32xi1>
// CHECK: return %[[SUM]], %[[MIN]], %[[MAX]] : tensor<32xi1>, tensor<32xi1>, tensor<32xi1>
func.func @i1_arithmetic(%lhs: tensor<32xi1>, %rhs: tensor<32xi1>) -> (tensor<32xi1>, tensor<32xi1>, tensor<32xi1>) {
  %sum = arith.addi %lhs, %rhs : tensor<32xi1>
  %min = arith.minui %lhs, %rhs : tensor<32xi1>
  %max = arith.maxui %lhs, %rhs : tensor<32xi1>
  return %sum, %min, %max : tensor<32xi1>, tensor<32xi1>, tensor<32xi1>
}

// -----

// CHECK-LABEL: func.func @divrem_i1(
// CHECK: %[[ZERO:.*]] = arith.constant false
// CHECK: %[[REM:.*]] = linalg.fill ins(%[[ZERO]] : i1) {{.*}} -> tensor<32xi1>
// CHECK: %[[DENOM:.*]] = arith.extui %arg1 : tensor<32xi1> to tensor<32xi8>
// CHECK: %[[WIDE_Q:.*]] = arith.divui %arg2, %[[DENOM]] : tensor<32xi8>
// CHECK: %[[WIDE_R:.*]] = arith.remui %arg2, %[[DENOM]] : tensor<32xi8>
// CHECK: return %arg0, %[[REM]], %[[WIDE_Q]], %[[WIDE_R]]
func.func @divrem_i1(%lhs: tensor<32xi1>, %rhs: tensor<32xi1>, %wide: tensor<32xi8>) -> (tensor<32xi1>, tensor<32xi1>, tensor<32xi8>, tensor<32xi8>) {
  %quotient = arith.divui %lhs, %rhs : tensor<32xi1>
  %remainder = arith.remui %lhs, %rhs : tensor<32xi1>
  %denom = arith.extui %rhs : tensor<32xi1> to tensor<32xi8>
  %wide_q = arith.divui %wide, %denom : tensor<32xi8>
  %wide_r = arith.remui %wide, %denom : tensor<32xi8>
  return %quotient, %remainder, %wide_q, %wide_r : tensor<32xi1>, tensor<32xi1>, tensor<32xi8>, tensor<32xi8>
}
