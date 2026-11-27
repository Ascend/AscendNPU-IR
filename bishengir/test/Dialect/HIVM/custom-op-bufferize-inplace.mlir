// RUN: bishengir-opt %s -one-shot-bufferize -split-input-file | FileCheck %s

// -----

// CHECK-LABEL: func.func @custom_no_inplace_attr
// CHECK: memref.alloc
// CHECK: memref.copy
// CHECK: hivm.hir.custom
// CHECK-SAME: ins(%[[INS:[^)]+]] : memref<256xf32>)
// CHECK-SAME: outs(%[[OUT:[^)]+]] : memref<256xf32>)
// CHECK-NOT: outs(%[[INS]]
func.func @custom_no_inplace_attr(%arg0 : memref<256xf32>)
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %in = bufferization.to_tensor %arg0 restrict writable : memref<256xf32>
  %0 = hivm.hir.custom
      {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
       hivm.pipe = #hivm.pipe<PIPE_V>,
       hivm.vf_mode = #hivm.vf_mode<SIMD>,
       symbol = "k_no_inplace"}
      "user.no_inplace"
      ins(%in : tensor<256xf32>)
      outs(%in : tensor<256xf32>) -> tensor<256xf32>
  return
}

// -----

// CHECK-LABEL: func.func @custom_inplace_single_out
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: hivm.hir.custom
// CHECK-SAME: ins(%[[INS:[^)]+]] : memref<256xf32> {inplace_outs = 0 : i32})
// CHECK-SAME: outs(%[[INS]] : memref<256xf32>)
func.func @custom_inplace_single_out(%arg0 : memref<256xf32>)
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %in = bufferization.to_tensor %arg0 restrict writable : memref<256xf32>
  %0 = hivm.hir.custom
      {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
       hivm.pipe = #hivm.pipe<PIPE_V>,
       hivm.vf_mode = #hivm.vf_mode<SIMD>,
       symbol = "k_inplace"}
      "user.inplace"
      ins(%in : tensor<256xf32> {inplace_outs = 0 : i32})
      outs(%in : tensor<256xf32>) -> tensor<256xf32>
  return
}

// -----

// no_side_effect excludes hidden effects but does not make the declared DPS
// output read-only. Bufferization must still pass the destination as a writable
// output of the buffer-form CustomOp.
// CHECK-LABEL: func.func @custom_no_side_effect_output_write
// CHECK: hivm.hir.custom
// CHECK-SAME: no_side_effect
// CHECK-SAME: ins(%[[INPUT:[^)]+]] : memref<256xf32>)
// CHECK-SAME: outs(%[[OUTPUT:[^)]+]] : memref<256xf32>)
func.func @custom_no_side_effect_output_write(%arg0 : memref<256xf32>,
                                              %arg1 : memref<256xf32>)
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %input = bufferization.to_tensor %arg0 restrict : memref<256xf32>
  %output = bufferization.to_tensor %arg1 restrict writable : memref<256xf32>
  %0 = hivm.hir.custom
      {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
       hivm.pipe = #hivm.pipe<PIPE_V>,
       hivm.vf_mode = #hivm.vf_mode<SIMD>,
       no_side_effect,
       symbol = "k_no_side_effect"}
      "user.no_side_effect"
      ins(%input : tensor<256xf32>)
      outs(%output : tensor<256xf32>) -> tensor<256xf32>
  return
}

// -----

// CHECK-LABEL: func.func @custom_macro_inplace_single_out
// CHECK-NOT: memref.alloc
// CHECK-NOT: memref.copy
// CHECK: hivm.hir.custom_macro
// CHECK-SAME: ins(%[[INS:[^)]+]] : memref<256xf32> {inplace_outs = 0 : i32})
// CHECK-SAME: outs(%[[INS]] : memref<256xf32>)
func.func @custom_macro_inplace_single_out(%arg0 : memref<256xf32>)
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %in = bufferization.to_tensor %arg0 restrict writable : memref<256xf32>
  %0 = hivm.hir.custom_macro
      {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
       hivm.pipe_in = #hivm.pipe<PIPE_MTE2>,
       hivm.pipe_out = #hivm.pipe<PIPE_V>,
       hivm.vf_mode = #hivm.vf_mode<SIMD>,
       symbol = "k_macro_inplace"}
      "user.macro_inplace"
      ins(%in : tensor<256xf32> {inplace_outs = 0 : i32})
      outs(%in : tensor<256xf32>) -> tensor<256xf32>
  return
}

// -----

// CHECK-LABEL: func.func @custom_inplace_variadic
// CHECK-SAME: (%[[ARG0:.*]]: memref<128xf32>, %[[ARG1:.*]]: memref<128xf32>)
// CHECK: %[[ALLOC:.*]] = memref.alloc
// CHECK: hivm.hir.custom
// CHECK-SAME: ins(%[[ARG0]], %[[ARG1]] : memref<128xf32>, memref<128xf32> {inplace_outs = 0 : i32})
// CHECK-SAME: outs(%[[ARG1]], %[[ALLOC]] : memref<128xf32>, memref<128xf32>)
func.func @custom_inplace_variadic(%arg0 : memref<128xf32>,
                                   %arg1 : memref<128xf32>)
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %in0 = bufferization.to_tensor %arg0 restrict writable : memref<128xf32>
  %in1 = bufferization.to_tensor %arg1 restrict writable : memref<128xf32>
  %empty = tensor.empty() : tensor<128xf32>
  %0:2 = hivm.hir.custom
      {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
       hivm.pipe = #hivm.pipe<PIPE_V>,
       hivm.vf_mode = #hivm.vf_mode<SIMD>,
       symbol = "k_variadic_inplace"}
      "user.variadic_inplace"
      ins(%in0, %in1 : tensor<128xf32>, tensor<128xf32> {inplace_outs = 0 : i32})
      outs(%in1, %empty : tensor<128xf32>, tensor<128xf32>)
      -> (tensor<128xf32>, tensor<128xf32>)
  return
}

// -----

// Each iteration must read the original loop-invariant tensor. The copy must
// also be passed as the mapped destination to preserve the inplace binding.
// CHECK-LABEL: func.func @custom_inplace_loop_conflict
// CHECK-SAME: (%[[BASE:.*]]: memref<64xf32>,
// CHECK: scf.for
// CHECK: %[[COPY:.*]] = memref.alloc
// CHECK: memref.copy %[[BASE]], %[[COPY]]
// CHECK: hivm.hir.custom
// CHECK-SAME: ins(%[[COPY]] : memref<64xf32> {inplace_outs = 0 : i32})
// CHECK-SAME: outs(%[[COPY]] : memref<64xf32>)
func.func @custom_inplace_loop_conflict(%arg0: memref<64xf32>, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %in = bufferization.to_tensor %arg0 restrict writable : memref<64xf32>
  scf.for %i = %c0 to %n step %c1 {
    %r = hivm.hir.custom
        {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
         hivm.pipe = #hivm.pipe<PIPE_V>,
         hivm.vf_mode = #hivm.vf_mode<SIMD>,
         symbol = "k_loop_inplace"}
        "user.loop_inplace"
        ins(%in : tensor<64xf32> {inplace_outs = 0 : i32})
        outs(%in : tensor<64xf32>) -> tensor<64xf32>
  }
  return
}

// -----

// Both results are read after the second write, so their buffers must be
// distinct. The undefined input can be allocated out of place without a copy.
// CHECK-LABEL: func.func @custom_inplace_undefined_input
// CHECK: %[[SECOND:.*]] = memref.alloc
// CHECK: %[[FIRST:.*]] = memref.alloc
// CHECK-NOT: memref.copy
// CHECK: "user.first" ins(%[[FIRST]] : memref<64xf32> {inplace_outs = 0 : i32}) outs(%[[FIRST]] : memref<64xf32>)
// CHECK-NOT: memref.copy
// CHECK: "user.second" ins(%[[SECOND]] : memref<64xf32> {inplace_outs = 0 : i32}) outs(%[[SECOND]] : memref<64xf32>)
// CHECK: memref.load %[[FIRST]]
// CHECK: memref.load %[[SECOND]]
func.func @custom_inplace_undefined_input() -> (f32, f32) {
  %c0 = arith.constant 0 : index
  %in = bufferization.alloc_tensor() : tensor<64xf32>
  %first = hivm.hir.custom
      {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
       hivm.pipe = #hivm.pipe<PIPE_V>,
       hivm.vf_mode = #hivm.vf_mode<SIMD>,
       symbol = "k_first"}
      "user.first"
      ins(%in : tensor<64xf32> {inplace_outs = 0 : i32})
      outs(%in : tensor<64xf32>) -> tensor<64xf32>
  %second = hivm.hir.custom
      {hivm.tcore_type = #hivm.tcore_type<VECTOR>,
       hivm.pipe = #hivm.pipe<PIPE_V>,
       hivm.vf_mode = #hivm.vf_mode<SIMD>,
       symbol = "k_second"}
      "user.second"
      ins(%in : tensor<64xf32> {inplace_outs = 0 : i32})
      outs(%in : tensor<64xf32>) -> tensor<64xf32>
  %a = tensor.extract %first[%c0] : tensor<64xf32>
  %b = tensor.extract %second[%c0] : tensor<64xf32>
  return %a, %b : f32, f32
}
