// RUN: bishengir-opt %s -hivm-split-mix-kernel -split-input-file | FileCheck %s

// A `PIPE_ALL` barrier infers CUBE_OR_VECTOR, so the mix filter cannot tell
// which kernel it belongs to. When the whole block around it is VECTOR work
// (the atomic store/reload pair of an in-loop accumulate), SplitMixKernel must
// drop the barrier from the AIC clone together with that work. Keeping it
// leaves AIC draining pipes for work it no longer contains.

// CHECK-LABEL: func.func @barrier_in_vector_if_mix_aic(
// CHECK:         scf.if
// CHECK-NOT:       hivm.hir.pipe_barrier
// CHECK:         hivm.hir.mmadL1
// CHECK:         return

// CHECK-LABEL: func.func @barrier_in_vector_if_mix_aiv(
// CHECK-NOT:     hivm.hir.mmadL1
// CHECK:         hivm.hir.store
// CHECK-NEXT:    hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK:         hivm.hir.load
// CHECK:         return

module {
  func.func @barrier_in_vector_if(%a: tensor<32x32xf16>,
                                  %b: tensor<32x32xf16>,
                                  %src: memref<32xf32>,
                                  %dst: memref<32xf32>,
                                  %thr: f32) -> tensor<32x32xf32>
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>,
                  mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %cst = arith.constant 0.000000e+00 : f32
    %true = arith.constant true
    %acc = tensor.empty() : tensor<32x32xf32>
    %red_init = tensor.empty() : tensor<1x32xf32>
    %acc_v = hivm.hir.vbrc ins(%cst : f32) outs(%acc : tensor<32x32xf32>) -> tensor<32x32xf32>
    %red_v = hivm.hir.vbrc ins(%cst : f32) outs(%red_init : tensor<1x32xf32>) -> tensor<1x32xf32>
    %red = hivm.hir.vreduce <max> ins(%acc_v : tensor<32x32xf32>) outs(%red_v : tensor<1x32xf32>)
        reduce_dims = [0] -> tensor<1x32xf32>
    %max = tensor.extract %red[%c0, %c0] : tensor<1x32xf32>
    %cond = arith.cmpf oge, %max, %thr : f32
    // The yielded tensor keeps feeding the cube side, so the AIC clone keeps
    // the `scf.if` skeleton -- and used to keep the barrier inside it.
    %yielded = scf.if %cond -> (tensor<32x32xf32>) {
      %acc_t = bufferization.to_tensor %dst restrict writable : memref<32xf32>
      hivm.hir.store ins(%acc_t : tensor<32xf32>) outs(%dst : memref<32xf32>) atomic = <add>
      hivm.hir.pipe_barrier[<PIPE_ALL>]
      %ub = memref.alloc() : memref<32xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<32xf32>) outs(%ub : memref<32xf32, #hivm.address_space<ub>>)
          pad_mode = <PadValue> pad_value = %cst : f32 init_out_buffer = true core_type = <VECTOR>
      scf.yield %acc_v : tensor<32x32xf32>
    } else {
      scf.yield %acc_v : tensor<32x32xf32>
    } {hivm.keep_control_flow}
    %mm = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_already_inserted = true}
        ins(%a, %b, %true, %c32, %c32, %c32
            : tensor<32x32xf16>, tensor<32x32xf16>, i1, index, index, index)
        outs(%yielded : tensor<32x32xf32>) -> tensor<32x32xf32>
    return %mm : tensor<32x32xf32>
  }
}

// -----

// A barrier that still fences live work on the filtered core must survive: the
// cube-only `mmadL1` in the same block means the barrier is not dead on AIC.

// CHECK-LABEL: func.func @barrier_next_to_cube_op_mix_aic(
// CHECK:         hivm.hir.mmadL1
// CHECK:         hivm.hir.pipe_barrier[<PIPE_ALL>]

// CHECK-LABEL: func.func @barrier_next_to_cube_op_mix_aiv(
// CHECK-NOT:     hivm.hir.mmadL1
// CHECK:         hivm.hir.pipe_barrier[<PIPE_ALL>]

module {
  func.func @barrier_next_to_cube_op(%a: tensor<32x32xf16>,
                                     %b: tensor<32x32xf16>,
                                     %dst: memref<32xf32>) -> tensor<32x32xf32>
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>,
                  mix_mode = "mix"} {
    %c32 = arith.constant 32 : index
    %cst = arith.constant 0.000000e+00 : f32
    %true = arith.constant true
    %acc = tensor.empty() : tensor<32x32xf32>
    %mm = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_already_inserted = true}
        ins(%a, %b, %true, %c32, %c32, %c32
            : tensor<32x32xf16>, tensor<32x32xf16>, i1, index, index, index)
        outs(%acc : tensor<32x32xf32>) -> tensor<32x32xf32>
    hivm.hir.pipe_barrier[<PIPE_ALL>]
    %acc_t = bufferization.to_tensor %dst restrict writable : memref<32xf32>
    hivm.hir.store ins(%acc_t : tensor<32xf32>) outs(%dst : memref<32xf32>)
    return %mm : tensor<32x32xf32>
  }
}

// -----

// A `PIPE_ALL` barrier alone in an `scf.if` has no core-typed sibling. The
// yield does not count, so the barrier is ambiguous and stays in both clones.

// CHECK-LABEL: func.func @barrier_alone_in_if_mix_aic(
// CHECK:         scf.if
// CHECK-NEXT:    hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK:         hivm.hir.mmadL1
// CHECK-NOT:     hivm.hir.store

// CHECK-LABEL: func.func @barrier_alone_in_if_mix_aiv(
// CHECK:         scf.if
// CHECK-NEXT:    hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK:         hivm.hir.store
// CHECK-NOT:     hivm.hir.mmadL1

module {
  func.func @barrier_alone_in_if(%a: tensor<32x32xf16>,
                                 %b: tensor<32x32xf16>,
                                 %dst: memref<32xf32>,
                                 %cond: i1) -> tensor<32x32xf32>
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>,
                  mix_mode = "mix"} {
    %c32 = arith.constant 32 : index
    %true = arith.constant true
    %acc = tensor.empty() : tensor<32x32xf32>
    scf.if %cond {
      hivm.hir.pipe_barrier[<PIPE_ALL>]
    }
    %mm = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_already_inserted = true}
        ins(%a, %b, %true, %c32, %c32, %c32
            : tensor<32x32xf16>, tensor<32x32xf16>, i1, index, index, index)
        outs(%acc : tensor<32x32xf32>) -> tensor<32x32xf32>
    %acc_t = bufferization.to_tensor %dst restrict writable : memref<32xf32>
    hivm.hir.store ins(%acc_t : tensor<32xf32>) outs(%dst : memref<32xf32>)
    return %mm : tensor<32x32xf32>
  }
}

// -----

// Cube ops on both sides of a PIPE_ALL barrier, plus a vector op in the same
// `scf.if`. Each clone still has work beside the barrier, so both keep it.

// CHECK-LABEL: func.func @barrier_between_cube_ops_mix_aic(
// CHECK:         scf.if
// CHECK:           hivm.hir.mmadL1
// CHECK:           hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK:           hivm.hir.mmadL1
// CHECK-NOT:       hivm.hir.store

// CHECK-LABEL: func.func @barrier_between_cube_ops_mix_aiv(
// CHECK:         scf.if
// CHECK-NOT:       hivm.hir.mmadL1
// CHECK:           hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NOT:       hivm.hir.mmadL1
// CHECK:           hivm.hir.store

module {
  func.func @barrier_between_cube_ops(%a: tensor<32x32xf16>,
                                      %b: tensor<32x32xf16>,
                                      %dst: memref<32xf32>,
                                      %cond: i1) -> tensor<32x32xf32>
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>,
                  mix_mode = "mix"} {
    %c32 = arith.constant 32 : index
    %true = arith.constant true
    %acc = tensor.empty() : tensor<32x32xf32>
    %yielded = scf.if %cond -> (tensor<32x32xf32>) {
      %mm0 = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_already_inserted = true}
          ins(%a, %b, %true, %c32, %c32, %c32
              : tensor<32x32xf16>, tensor<32x32xf16>, i1, index, index, index)
          outs(%acc : tensor<32x32xf32>) -> tensor<32x32xf32>
      hivm.hir.pipe_barrier[<PIPE_ALL>]
      %mm1 = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_already_inserted = true}
          ins(%a, %b, %true, %c32, %c32, %c32
              : tensor<32x32xf16>, tensor<32x32xf16>, i1, index, index, index)
          outs(%mm0 : tensor<32x32xf32>) -> tensor<32x32xf32>
      %acc_t = bufferization.to_tensor %dst restrict writable : memref<32xf32>
      hivm.hir.store ins(%acc_t : tensor<32xf32>) outs(%dst : memref<32xf32>)
      scf.yield %mm1 : tensor<32x32xf32>
    } else {
      scf.yield %acc : tensor<32x32xf32>
    }
    return %yielded : tensor<32x32xf32>
  }
}
