// RUN: bishengir-opt -intra-stage-scheduling -split-input-file %s | FileCheck %s

// Reduced from intra-stage-scheduling-kernel.mlir. A vector scope prepares an
// L1 buffer for the next cube scope and also computes values that stay on the
// vector core. The cross-core copy and everything it depends on move into one
// `vf-scope` group at the top of the body, so the cube waits for that group
// instead of the whole scope.

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @hoist_cube_dependency() attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c4_i32 = arith.constant 4 : i32
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %true = arith.constant true
  %alloc = memref.alloc() : memref<128x128xf32>
  %0 = bufferization.to_tensor %alloc restrict writable : memref<128x128xf32>
  %1 = scf.for %arg0 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg1 = %0) -> (tensor<128x128xf32>)  : i32 {
    %2:2 = scope.scope : () -> (tensor<128x128xbf16>, tensor<128x128xf32>) {
      %3:3 = scope.scope : () -> (tensor<128x128xf32>, tensor<128x128xbf16>, tensor<8x8x16x16xbf16>) {
        // Stays behind: the cube scope reads nothing that depends on it.
        %alloc_0 = memref.alloc() : memref<128xf32>
        %6 = bufferization.to_tensor %alloc_0 restrict writable : memref<128xf32>
        %7 = tensor.empty() : tensor<128xf32>
        %8 = hivm.hir.vexp ins(%6 : tensor<128xf32>) outs(%7 : tensor<128xf32>) -> tensor<128xf32>
        %expanded = tensor.expand_shape %8 [[0, 1]] output_shape [128, 1] : tensor<128xf32> into tensor<128x1xf32>
        %9 = tensor.empty() : tensor<128x128xf32>
        %10 = hivm.hir.vmul ins(%arg1, %expanded : tensor<128x128xf32>, tensor<128x1xf32>) outs(%9 : tensor<128x128xf32>) broadcast = [1] -> tensor<128x128xf32>
        // Moves: the copy filling the L1 buffer, and its dependencies.
        %11 = tensor.empty() : tensor<128x128xbf16>
        %12 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%arg1 : tensor<128x128xf32>) outs(%11 : tensor<128x128xbf16>) -> tensor<128x128xbf16>
        %expanded_1 = tensor.expand_shape %12 [[0], [1, 2]] output_shape [128, 8, 16] : tensor<128x128xbf16> into tensor<128x8x16xbf16>
        %13 = tensor.empty() : tensor<8x128x16xbf16>
        %14 = hivm.hir.vtranspose ins(%expanded_1 : tensor<128x8x16xbf16>) outs(%13 : tensor<8x128x16xbf16>) permutation = [1, 0, 2] -> tensor<8x128x16xbf16>
        %expanded_2 = tensor.expand_shape %14 [[0], [1, 2], [3]] output_shape [8, 8, 16, 16] : tensor<8x128x16xbf16> into tensor<8x8x16x16xbf16>
        %alloc_3 = memref.alloc() : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>
        %15 = bufferization.to_tensor %alloc_3 restrict writable : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%expanded_2 : tensor<8x8x16x16xbf16>) outs(%alloc_3 : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>) {"hivm.inserted-copy"}
        scope.return %10, %12, %15 : tensor<128x128xf32>, tensor<128x128xbf16>, tensor<8x8x16x16xbf16>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
      %4 = scope.scope : () -> tensor<64x128xf32> {
        %alloc_0 = memref.alloc() : memref<8x4x16x16xbf16>
        %6 = bufferization.to_tensor %alloc_0 restrict writable : memref<8x4x16x16xbf16>
        %7 = tensor.empty() : tensor<8x4x16x16xf32>
        %8 = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%6, %3#2, %true, %c64, %c128, %c128 : tensor<8x4x16x16xbf16>, tensor<8x8x16x16xbf16>, i1, index, index, index) outs(%7 : tensor<8x4x16x16xf32>) -> tensor<8x4x16x16xf32>
        %alloc_1 = memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
        %memspacecast = memref.memory_space_cast %alloc_1 : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
        %9 = bufferization.to_tensor %memspacecast restrict writable : memref<64x128xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%8 : tensor<8x4x16x16xf32>) outs(%alloc_1 : memref<64x128xf32, #hivm.address_space<ub>>)
        scope.return %9 : tensor<64x128xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
      // Reads the vector result that stayed behind, so not every result of the
      // vector scope feeds the cube.
      %5 = scope.scope : () -> tensor<128x128xf32> {
        %6 = tensor.empty() : tensor<64x128xf32>
        %7 = hivm.hir.vexp ins(%4 : tensor<64x128xf32>) outs(%6 : tensor<64x128xf32>) -> tensor<64x128xf32>
        %8 = tensor.empty() : tensor<128x128xf32>
        %9 = hivm.hir.vexp ins(%3#0 : tensor<128x128xf32>) outs(%8 : tensor<128x128xf32>) -> tensor<128x128xf32>
        scope.return %9 : tensor<128x128xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
      scope.return %3#1, %5 : tensor<128x128xbf16>, tensor<128x128xf32>
    } {cv_merged_scope}
    // Returns nothing, so there is no dependency to hand to a cube scope.
    scope.scope : () -> () {
      hivm.hir.set_ctrl true at ctrl[60]
      scope.return
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    scf.yield %2#1 : tensor<128x128xf32>
  } {hivm.cv_pipelined_loop}
  return
}
}

// CHECK-LABEL: func.func @hoist_cube_dependency
// CHECK:         scope.scope : () -> (tensor<128x128xbf16>, tensor<128x128xf32>) {
// CHECK-NEXT:      %[[VF:.*]]:3 = scope.scope : () -> (tensor<128x128xf32>, tensor<128x128xbf16>, tensor<8x8x16x16xbf16>) {
// CHECK-NEXT:        %[[GROUP:.*]]:2 = scope.scope : () -> (tensor<128x128xbf16>, tensor<8x8x16x16xbf16>) {
// CHECK-NEXT:          %[[EMPTY0:.*]] = tensor.empty() : tensor<128x128xbf16>
// CHECK-NEXT:          %[[CAST:.*]] = hivm.hir.vcast {{.*}} outs(%[[EMPTY0]] : tensor<128x128xbf16>) -> tensor<128x128xbf16>
// CHECK-NEXT:          %[[EXP0:.*]] = tensor.expand_shape %[[CAST]] {{.*}} into tensor<128x8x16xbf16>
// CHECK-NEXT:          %[[EMPTY1:.*]] = tensor.empty() : tensor<8x128x16xbf16>
// CHECK-NEXT:          %[[TRANS:.*]] = hivm.hir.vtranspose ins(%[[EXP0]] {{.*}}) outs(%[[EMPTY1]] {{.*}}
// CHECK-NEXT:          %[[EXP1:.*]] = tensor.expand_shape %[[TRANS]] {{.*}} into tensor<8x8x16x16xbf16>
// CHECK-NEXT:          %[[ALLOC:.*]] = memref.alloc() : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>
// CHECK-NEXT:          %[[L1:.*]] = bufferization.to_tensor %[[ALLOC]]
// CHECK-NEXT:          hivm.hir.copy ins(%[[EXP1]] : tensor<8x8x16x16xbf16>) outs(%[[ALLOC]] :
// CHECK-NEXT:          scope.return %[[CAST]], %[[L1]] : tensor<128x128xbf16>, tensor<8x8x16x16xbf16>
// CHECK-NEXT:        } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, "vf-scope"}

// What is left of the vector scope runs after the group, and the values the
// group produced reach the terminator through its results.
// CHECK-NEXT:        %[[KEPT:.*]] = memref.alloc() : memref<128xf32>
// CHECK:             %[[VMUL:.*]] = hivm.hir.vmul {{.*}} broadcast = [1] -> tensor<128x128xf32>
// CHECK-NEXT:        scope.return %[[VMUL]], %[[GROUP]]#0, %[[GROUP]]#1 : tensor<128x128xf32>, tensor<128x128xbf16>, tensor<8x8x16x16xbf16>
// CHECK-NEXT:      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}

// The cube scope still reads the L1 tensor through the vector scope result.
// CHECK:           hivm.hir.mmadL1 {{.*}}, %[[VF]]#2,

// The final vector scope now computes its same-core result before the group
// waiting for the cube result. The consumer has no escaping result.
// CHECK:           %[[SAME_CORE:.*]] = hivm.hir.vexp ins(%[[VF]]#0
// CHECK-NEXT:      scope.scope : () -> () {
// CHECK-NEXT:        hivm.hir.vexp
// CHECK-NEXT:        scope.return
// CHECK-NEXT:      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, "vf-scope"}
// CHECK-NEXT:      scope.return %[[SAME_CORE]]

// CHECK:         scope.scope : () -> () {
// CHECK-NEXT:      hivm.hir.set_ctrl

// -----

// Every result of the vector scope feeds the next cube scope, so nothing is
// left to run after the group and the scope is untouched.

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @all_results_feed_cube() attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c4_i32 = arith.constant 4 : i32
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %true = arith.constant true
  %alloc = memref.alloc() : memref<128x128xf32>
  %0 = bufferization.to_tensor %alloc restrict writable : memref<128x128xf32>
  %1 = scf.for %arg0 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg1 = %0) -> (tensor<128x128xf32>)  : i32 {
    %2 = scope.scope : () -> tensor<128x128xf32> {
      %3:2 = scope.scope : () -> (tensor<8x8x16x16xbf16>, tensor<8x4x16x16xbf16>) {
        %6 = tensor.empty() : tensor<128x128xbf16>
        %7 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%arg1 : tensor<128x128xf32>) outs(%6 : tensor<128x128xbf16>) -> tensor<128x128xbf16>
        %expanded = tensor.expand_shape %7 [[0], [1, 2]] output_shape [128, 8, 16] : tensor<128x128xbf16> into tensor<128x8x16xbf16>
        %8 = tensor.empty() : tensor<8x128x16xbf16>
        %9 = hivm.hir.vtranspose ins(%expanded : tensor<128x8x16xbf16>) outs(%8 : tensor<8x128x16xbf16>) permutation = [1, 0, 2] -> tensor<8x128x16xbf16>
        %expanded_0 = tensor.expand_shape %9 [[0], [1, 2], [3]] output_shape [8, 8, 16, 16] : tensor<8x128x16xbf16> into tensor<8x8x16x16xbf16>
        %alloc_1 = memref.alloc() : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>
        %10 = bufferization.to_tensor %alloc_1 restrict writable : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%expanded_0 : tensor<8x8x16x16xbf16>) outs(%alloc_1 : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>) {"hivm.inserted-copy"}
        %alloc_2 = memref.alloc() : memref<8x4x16x16xbf16, #hivm.address_space<cbuf>>
        %11 = bufferization.to_tensor %alloc_2 restrict writable : memref<8x4x16x16xbf16, #hivm.address_space<cbuf>>
        scope.return %10, %11 : tensor<8x8x16x16xbf16>, tensor<8x4x16x16xbf16>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
      %4 = scope.scope : () -> tensor<64x128xf32> {
        %6 = tensor.empty() : tensor<8x4x16x16xf32>
        %7 = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%3#1, %3#0, %true, %c64, %c128, %c128 : tensor<8x4x16x16xbf16>, tensor<8x8x16x16xbf16>, i1, index, index, index) outs(%6 : tensor<8x4x16x16xf32>) -> tensor<8x4x16x16xf32>
        %alloc_1 = memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
        %memspacecast = memref.memory_space_cast %alloc_1 : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
        %8 = bufferization.to_tensor %memspacecast restrict writable : memref<64x128xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%7 : tensor<8x4x16x16xf32>) outs(%alloc_1 : memref<64x128xf32, #hivm.address_space<ub>>)
        scope.return %8 : tensor<64x128xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
      %5 = scope.scope : () -> tensor<128x128xf32> {
        %6 = tensor.empty() : tensor<64x128xf32>
        %7 = hivm.hir.vexp ins(%4 : tensor<64x128xf32>) outs(%6 : tensor<64x128xf32>) -> tensor<64x128xf32>
        %8 = tensor.empty() : tensor<128x128xf32>
        %9 = hivm.hir.vexp ins(%arg1 : tensor<128x128xf32>) outs(%8 : tensor<128x128xf32>) -> tensor<128x128xf32>
        scope.return %9 : tensor<128x128xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
      scope.return %5 : tensor<128x128xf32>
    } {cv_merged_scope}
    scf.yield %2 : tensor<128x128xf32>
  } {hivm.cv_pipelined_loop}
  return
}
}

// CHECK-LABEL: func.func @all_results_feed_cube
// CHECK:         scope.scope : () -> (tensor<8x8x16x16xbf16>, tensor<8x4x16x16xbf16>) {
// CHECK-NEXT:      tensor.empty() : tensor<128x128xbf16>

// -----

// The vector scope keeps a result on the vector core, but every one of its
// operations feeds the cube scope anyway, so there is nothing to hoist.

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @whole_body_feeds_cube() attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c4_i32 = arith.constant 4 : i32
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %true = arith.constant true
  %alloc = memref.alloc() : memref<128x128xf32>
  %0 = bufferization.to_tensor %alloc restrict writable : memref<128x128xf32>
  %1 = scf.for %arg0 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg1 = %0) -> (tensor<128x128xf32>)  : i32 {
    %2 = scope.scope : () -> tensor<128x128xf32> {
      %3:2 = scope.scope : () -> (tensor<128x128xbf16>, tensor<8x8x16x16xbf16>) {
        %6 = tensor.empty() : tensor<128x128xbf16>
        %7 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%arg1 : tensor<128x128xf32>) outs(%6 : tensor<128x128xbf16>) -> tensor<128x128xbf16>
        %expanded = tensor.expand_shape %7 [[0], [1, 2]] output_shape [128, 8, 16] : tensor<128x128xbf16> into tensor<128x8x16xbf16>
        %8 = tensor.empty() : tensor<8x128x16xbf16>
        %9 = hivm.hir.vtranspose ins(%expanded : tensor<128x8x16xbf16>) outs(%8 : tensor<8x128x16xbf16>) permutation = [1, 0, 2] -> tensor<8x128x16xbf16>
        %expanded_0 = tensor.expand_shape %9 [[0], [1, 2], [3]] output_shape [8, 8, 16, 16] : tensor<8x128x16xbf16> into tensor<8x8x16x16xbf16>
        %alloc_1 = memref.alloc() : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>
        %10 = bufferization.to_tensor %alloc_1 restrict writable : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%expanded_0 : tensor<8x8x16x16xbf16>) outs(%alloc_1 : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>) {"hivm.inserted-copy"}
        scope.return %7, %10 : tensor<128x128xbf16>, tensor<8x8x16x16xbf16>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
      %4 = scope.scope : () -> tensor<64x128xf32> {
        %alloc_1 = memref.alloc() : memref<8x4x16x16xbf16>
        %6 = bufferization.to_tensor %alloc_1 restrict writable : memref<8x4x16x16xbf16>
        %7 = tensor.empty() : tensor<8x4x16x16xf32>
        %8 = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%6, %3#1, %true, %c64, %c128, %c128 : tensor<8x4x16x16xbf16>, tensor<8x8x16x16xbf16>, i1, index, index, index) outs(%7 : tensor<8x4x16x16xf32>) -> tensor<8x4x16x16xf32>
        %alloc_2 = memref.alloc() : memref<64x128xf32, #hivm.address_space<ub>>
        %memspacecast = memref.memory_space_cast %alloc_2 : memref<64x128xf32, #hivm.address_space<ub>> to memref<64x128xf32>
        %9 = bufferization.to_tensor %memspacecast restrict writable : memref<64x128xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%8 : tensor<8x4x16x16xf32>) outs(%alloc_2 : memref<64x128xf32, #hivm.address_space<ub>>)
        scope.return %9 : tensor<64x128xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
      %5 = scope.scope : () -> tensor<128x128xf32> {
        %6 = tensor.empty() : tensor<128x128xf32>
        %7 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%3#0 : tensor<128x128xbf16>) outs(%6 : tensor<128x128xf32>) -> tensor<128x128xf32>
        %8 = tensor.empty() : tensor<64x128xf32>
        %9 = hivm.hir.vexp ins(%4 : tensor<64x128xf32>) outs(%8 : tensor<64x128xf32>) -> tensor<64x128xf32>
        scope.return %7 : tensor<128x128xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
      scope.return %5 : tensor<128x128xf32>
    } {cv_merged_scope}
    scf.yield %2 : tensor<128x128xf32>
  } {hivm.cv_pipelined_loop}
  return
}
}

// CHECK-LABEL: func.func @whole_body_feeds_cube
// CHECK:         scope.scope : () -> (tensor<128x128xbf16>, tensor<8x8x16x16xbf16>) {
// CHECK-NEXT:      tensor.empty() : tensor<128x128xbf16>

// -----

// No cube scope follows the vector scope in its block, so the stage has no
// cube dependency to hoist for.

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @no_following_cube_scope() attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %c4_i32 = arith.constant 4 : i32
  %alloc = memref.alloc() : memref<128x128xf32>
  %0 = bufferization.to_tensor %alloc restrict writable : memref<128x128xf32>
  %1 = scf.for %arg0 = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%arg1 = %0) -> (tensor<128x128xf32>)  : i32 {
    %2:2 = scope.scope : () -> (tensor<128x128xf32>, tensor<8x8x16x16xbf16>) {
      %4 = tensor.empty() : tensor<128x128xf32>
      %5 = hivm.hir.vexp ins(%arg1 : tensor<128x128xf32>) outs(%4 : tensor<128x128xf32>) -> tensor<128x128xf32>
      %6 = tensor.empty() : tensor<128x128xbf16>
      %7 = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%arg1 : tensor<128x128xf32>) outs(%6 : tensor<128x128xbf16>) -> tensor<128x128xbf16>
      %expanded = tensor.expand_shape %7 [[0], [1, 2]] output_shape [128, 8, 16] : tensor<128x128xbf16> into tensor<128x8x16xbf16>
      %8 = tensor.empty() : tensor<8x128x16xbf16>
      %9 = hivm.hir.vtranspose ins(%expanded : tensor<128x8x16xbf16>) outs(%8 : tensor<8x128x16xbf16>) permutation = [1, 0, 2] -> tensor<8x128x16xbf16>
      %expanded_0 = tensor.expand_shape %9 [[0], [1, 2], [3]] output_shape [8, 8, 16, 16] : tensor<8x128x16xbf16> into tensor<8x8x16x16xbf16>
      %alloc_1 = memref.alloc() : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>
      %10 = bufferization.to_tensor %alloc_1 restrict writable : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>
      hivm.hir.copy ins(%expanded_0 : tensor<8x8x16x16xbf16>) outs(%alloc_1 : memref<8x8x16x16xbf16, #hivm.address_space<cbuf>>) {"hivm.inserted-copy"}
      scope.return %5, %10 : tensor<128x128xf32>, tensor<8x8x16x16xbf16>
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    %3 = scope.scope : () -> tensor<128x128xf32> {
      %4 = tensor.empty() : tensor<128x128xf32>
      %5 = hivm.hir.vexp ins(%2#0 : tensor<128x128xf32>) outs(%4 : tensor<128x128xf32>) -> tensor<128x128xf32>
      scope.return %5 : tensor<128x128xf32>
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    scf.yield %3 : tensor<128x128xf32>
  } {hivm.cv_pipelined_loop}
  return
}
}

// CHECK-LABEL: func.func @no_following_cube_scope
// CHECK:         scope.scope : () -> (tensor<128x128xf32>, tensor<8x8x16x16xbf16>) {
// CHECK-NEXT:      tensor.empty() : tensor<128x128xf32>

// -----

// The fixpipe and its SSA producers move before the remaining cube work
// within the original scope. The following vector scope consumes the UB tensor.

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @fixpipe_ssa_producers(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>, %x: i32, %y: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %result = scf.for %i = %c0 to %c1 step %c1 iter_args(%iter = %x) -> (i32) {
      %stage = scope.scope : () -> i32 {
        %cube:2 = scope.scope : () -> (tensor<16x16xf32>, i32) {
          %other = arith.addi %iter, %y : i32
          %ub = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
          %ub_tensor = bufferization.to_tensor %ub restrict writable : memref<16x16xf32, #hivm.address_space<ub>>
          %empty = tensor.empty() : tensor<16x16xf32>
          %value = hivm.hir.vadd ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
          hivm.hir.fixpipe ins(%value : tensor<16x16xf32>) outs(%ub : memref<16x16xf32, #hivm.address_space<ub>>)
          scope.return %ub_tensor, %other : tensor<16x16xf32>, i32
        } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
        scope.scope : () -> () {
          %empty = tensor.empty() : tensor<16x16xf32>
          %value = hivm.hir.vexp ins(%cube#0 : tensor<16x16xf32>) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
          scope.return
        } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
        scope.return %cube#1 : i32
      } {cv_merged_scope}
      scf.yield %stage : i32
    } {hivm.cv_pipelined_loop}
    return %result : i32
  }
}

// CHECK-LABEL: func.func @fixpipe_ssa_producers(
// CHECK:         %[[CUBE:.*]]:2 = scope.scope : () -> (tensor<16x16xf32>, i32) {
// CHECK-NEXT:      %[[UB:.*]] = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
// CHECK-NEXT:      %[[UB_TENSOR:.*]] = bufferization.to_tensor %[[UB]]
// CHECK-NEXT:      %[[EMPTY:.*]] = tensor.empty() : tensor<16x16xf32>
// CHECK-NEXT:      %[[VALUE:.*]] = hivm.hir.vadd ins({{.*}}) outs(%[[EMPTY]] : tensor<16x16xf32>) -> tensor<16x16xf32>
// CHECK-NEXT:      hivm.hir.fixpipe ins(%[[VALUE]] : tensor<16x16xf32>) outs(%[[UB]] : memref<16x16xf32, #hivm.address_space<ub>>)
// CHECK-NEXT:      %[[OTHER:.*]] = arith.addi
// CHECK-NEXT:      scope.return %[[UB_TENSOR]], %[[OTHER]] : tensor<16x16xf32>, i32
// CHECK-NEXT:    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// CHECK-NEXT:    scope.scope : () -> () {
// CHECK:           hivm.hir.vexp ins(%[[CUBE]]#0 : tensor<16x16xf32>)
// CHECK:         } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}

// -----

// The if result and its condition move with the cross-core copy into a
// leading vector scope. The cube consumes the copied tensor, then a vector
// scope follows the cube.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @if_producer(%a: tensor<16xf16>, %b: tensor<16xf16>, %x: i32, %y: i32) -> i32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %result = scf.for %i = %c0 to %c1 step %c1 iter_args(%iter = %x) -> (i32) {
      %stage = scope.scope : () -> i32 {
        %vf:2 = scope.scope : () -> (tensor<16xf16>, i32) {
          %other = arith.addi %iter, %y : i32
          %cond = arith.cmpi slt, %iter, %y : i32
          %base_empty = tensor.empty() : tensor<16xf16>
          %base = hivm.hir.vmul ins(%a, %b : tensor<16xf16>, tensor<16xf16>) outs(%base_empty : tensor<16xf16>) -> tensor<16xf16>
          %chosen = scf.if %cond -> (tensor<16xf16>) {
            %empty = tensor.empty() : tensor<16xf16>
            %value = hivm.hir.vadd ins(%base, %b : tensor<16xf16>, tensor<16xf16>) outs(%empty : tensor<16xf16>) -> tensor<16xf16>
            scf.yield %value : tensor<16xf16>
          } else {
            scf.yield %base : tensor<16xf16>
          }
          %dst = memref.alloc() : memref<16xf16, #hivm.address_space<cbuf>>
          %dst_tensor = bufferization.to_tensor %dst restrict writable : memref<16xf16, #hivm.address_space<cbuf>>
          hivm.hir.copy ins(%chosen : tensor<16xf16>) outs(%dst : memref<16xf16, #hivm.address_space<cbuf>>)
          scope.return %dst_tensor, %other : tensor<16xf16>, i32
        } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
        %cube = scope.scope : () -> tensor<16xf16> {
          %empty = tensor.empty() : tensor<16xf16>
          %value = hivm.hir.vexp ins(%vf#0 : tensor<16xf16>) outs(%empty : tensor<16xf16>) -> tensor<16xf16>
          scope.return %value : tensor<16xf16>
        } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
        scope.scope : () -> () {
          %empty = tensor.empty() : tensor<16xf16>
          %value = hivm.hir.vexp ins(%cube : tensor<16xf16>) outs(%empty : tensor<16xf16>) -> tensor<16xf16>
          scope.return
        } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
        scope.return %vf#1 : i32
      } {cv_merged_scope}
      scf.yield %stage : i32
    } {hivm.cv_pipelined_loop}
    return %result : i32
  }
}

// CHECK-LABEL: func.func @if_producer(
// CHECK:         %[[VF:.*]]:2 = scope.scope : () -> (tensor<16xf16>, i32) {
// CHECK-NEXT:      %[[HOISTED:.*]] = scope.scope : () -> tensor<16xf16> {
// CHECK:           %[[COND:.*]] = arith.cmpi
// CHECK:           %[[BASE_EMPTY:.*]] = tensor.empty() : tensor<16xf16>
// CHECK:           %[[BASE:.*]] = hivm.hir.vmul ins({{.*}}) outs(%[[BASE_EMPTY]] : tensor<16xf16>) -> tensor<16xf16>
// CHECK:           %[[CHOSEN:.*]] = scf.if %[[COND]] -> (tensor<16xf16>) {
// CHECK:             hivm.hir.vadd ins(%[[BASE]],
// CHECK:           } else {
// CHECK:             scf.yield %[[BASE]] : tensor<16xf16>
// CHECK:           }
// CHECK:           %[[DST:.*]] = memref.alloc() : memref<16xf16, #hivm.address_space<cbuf>>
// CHECK:           %[[DST_TENSOR:.*]] = bufferization.to_tensor %[[DST]]
// CHECK:           hivm.hir.copy ins(%[[CHOSEN]] : tensor<16xf16>) outs(%[[DST]] : memref<16xf16, #hivm.address_space<cbuf>>)
// CHECK:           scope.return %[[DST_TENSOR]] : tensor<16xf16>
// CHECK:         } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, "vf-scope"}
// CHECK-NEXT:      %[[OTHER:.*]] = arith.addi
// CHECK-NEXT:      scope.return %[[HOISTED]], %[[OTHER]] : tensor<16xf16>, i32
// CHECK-NEXT:    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
// CHECK-NEXT:    %[[CUBE:.*]] = scope.scope : () -> tensor<16xf16> {
// CHECK:           hivm.hir.vexp ins(%[[VF]]#0 : tensor<16xf16>)
// CHECK:         } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// CHECK-NEXT:    scope.scope : () -> () {
// CHECK:           hivm.hir.vexp ins(%[[CUBE]] : tensor<16xf16>)
// CHECK:         } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}

// -----

// The next cube needs %nested. Adding %later, a user of %independent,
// expands the handoff to the whole body. SinkConsumer must still move the
// first cube's consumers, including the nested capture, after the local work.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @sink_vector_consumer(%arg: i32, %cond: i1) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %iv = %c0 to %c1 step %c1 iter_args(%iter = %arg) -> i32 {
    %producer = scope.scope : () -> i32 {
      %value = arith.addi %iter, %arg : i32
      scope.return %value : i32
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    %consumer:2 = scope.scope : () -> (i32, i32) {
      %dependent = arith.muli %producer, %arg : i32
      %independent = arith.addi %iter, %arg : i32
      %nested = scf.if %cond -> i32 {
        %value = arith.addi %dependent, %independent : i32
        scf.yield %value : i32
      } else {
        scf.yield %dependent : i32
      }
      %later = arith.muli %independent, %arg : i32
      scope.return %nested, %later : i32, i32
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    scope.scope : () -> () {
      %use = arith.addi %consumer#0, %arg : i32
      scope.return
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    scf.yield %consumer#1 : i32
  } {hivm.cv_pipelined_loop}
  return %result : i32
}
}

// CHECK-LABEL: func.func @sink_vector_consumer
// CHECK: %[[PRODUCER:.*]] = scope.scope
// CHECK: scope.scope : () -> (i32, i32) {
// CHECK-NEXT: %[[INDEPENDENT:.*]] = arith.addi
// CHECK-NEXT: %[[LATER:.*]] = arith.muli %[[INDEPENDENT]],
// CHECK-NEXT: %[[GROUP:.*]] = scope.scope : () -> i32 {
// CHECK-NEXT: %[[DEPENDENT:.*]] = arith.muli %[[PRODUCER]],
// CHECK-NEXT: %[[NESTED:.*]] = scf.if
// CHECK-NEXT: %[[VALUE:.*]] = arith.addi %[[DEPENDENT]], %[[INDEPENDENT]]
// CHECK-NEXT: scf.yield %[[VALUE]]
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield %[[DEPENDENT]]
// CHECK-NEXT: }
// CHECK-NEXT: scope.return %[[NESTED]] : i32
// CHECK-NEXT: } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, "vf-scope"}
// CHECK-NEXT: scope.return %[[GROUP]], %[[LATER]] : i32, i32

// -----

// Independent work moves before the cross-core consumer. Its transitive user
// captures the result in a nested region and must move with it.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @sink_cube_consumer(%arg: i32, %cond: i1) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %iv = %c0 to %c1 step %c1 iter_args(%iter = %arg) -> i32 {
    %producer = scope.scope : () -> i32 {
      %value = arith.addi %iter, %arg : i32
      scope.return %value : i32
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    %consumer:2 = scope.scope : () -> (i32, i32) {
      %dependent = arith.muli %producer, %arg : i32
      %independent = arith.addi %iter, %arg : i32
      %nested = scf.if %cond -> i32 {
        %value = arith.addi %dependent, %independent : i32
        scf.yield %value : i32
      } else {
        scf.yield %dependent : i32
      }
      %later = arith.muli %independent, %arg : i32
      scope.return %nested, %later : i32, i32
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    scf.yield %consumer#0 : i32
  } {hivm.cv_pipelined_loop}
  return %result : i32
}
}

// CHECK-LABEL: func.func @sink_cube_consumer
// CHECK: %[[PRODUCER:.*]] = scope.scope
// CHECK: scope.scope : () -> (i32, i32) {
// CHECK-NEXT: %[[INDEPENDENT:.*]] = arith.addi
// CHECK-NEXT: %[[LATER:.*]] = arith.muli %[[INDEPENDENT]],
// CHECK-NEXT: %[[GROUP:.*]] = scope.scope : () -> i32 {
// CHECK-NEXT: %[[DEPENDENT:.*]] = arith.muli %[[PRODUCER]],
// CHECK-NEXT: %[[NESTED:.*]] = scf.if
// CHECK-NEXT: %[[VALUE:.*]] = arith.addi %[[DEPENDENT]], %[[INDEPENDENT]]
// CHECK-NEXT: scf.yield %[[VALUE]]
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield %[[DEPENDENT]]
// CHECK-NEXT: }
// CHECK-NEXT: scope.return %[[NESTED]] : i32
// CHECK-NEXT: } {hivm.loop_core_type = #hivm.tcore_type<CUBE>, "vf-scope"}
// CHECK-NEXT: scope.return %[[GROUP]], %[[LATER]] : i32, i32

// -----

// A store consuming the other core's result and a following load through an
// alias stay ordered, even though the store has no SSA results. The allocation
// and independent arithmetic can stay before the trailing group.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @sink_memory_consumers(%arg: i32) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %iv = %c0 to %c1 step %c1 iter_args(%iter = %arg) -> i32 {
    %producer = scope.scope : () -> i32 {
      %value = arith.muli %iter, %arg : i32
      scope.return %value : i32
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    %consumer:3 = scope.scope : () -> (i32, i32, i32) {
      %buffer = memref.alloc() : memref<1xi32>
      %alias = memref.cast %buffer : memref<1xi32> to memref<?xi32>
      %tensor = bufferization.to_tensor %buffer restrict : memref<1xi32>
      memref.store %producer, %buffer[%c0] : memref<1xi32>
      %loaded = memref.load %alias[%c0] : memref<?xi32>
      %element = tensor.extract %tensor[%c0] : tensor<1xi32>
      %independent = arith.addi %iter, %arg : i32
      scope.return %loaded, %element, %independent : i32, i32, i32
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    scf.yield %consumer#0 : i32
  } {hivm.cv_pipelined_loop}
  return %result : i32
}
}

// CHECK-LABEL: func.func @sink_memory_consumers
// CHECK: scope.scope : () -> (i32, i32, i32) {
// CHECK-NEXT: %[[BUFFER:.*]] = memref.alloc
// CHECK-NEXT: %[[ALIAS:.*]] = memref.cast %[[BUFFER]]
// CHECK-NEXT: %[[TENSOR:.*]] = bufferization.to_tensor %[[BUFFER]]
// CHECK-NEXT: %[[INDEPENDENT:.*]] = arith.addi
// CHECK-NEXT: %[[GROUP:.*]]:2 = scope.scope : () -> (i32, i32) {
// CHECK-NEXT: memref.store {{.*}}, %[[BUFFER]]
// CHECK-NEXT: %[[LOADED:.*]] = memref.load %[[ALIAS]]
// CHECK-NEXT: %[[ELEMENT:.*]] = tensor.extract %[[TENSOR]]
// CHECK-NEXT: scope.return %[[LOADED]], %[[ELEMENT]] : i32, i32
// CHECK-NEXT: } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, "vf-scope"}
// CHECK-NEXT: scope.return %[[GROUP]]#0, %[[GROUP]]#1, %[[INDEPENDENT]] : i32, i32, i32

// -----

// Unknown side effects cannot be crossed. Once the call is included in the
// consumer slice, everything after it stays ordered as well: no move is legal.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func private @unknown_effect()
func.func @sink_unknown_effect(%arg: i32) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %iv = %c0 to %c1 step %c1 iter_args(%iter = %arg) -> i32 {
    %producer = scope.scope : () -> i32 {
      scope.return %iter : i32
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    %consumer:2 = scope.scope : () -> (i32, i32) {
      %dependent = arith.muli %producer, %arg : i32
      func.call @unknown_effect() : () -> ()
      %independent = arith.addi %iter, %arg : i32
      scope.return %dependent, %independent : i32, i32
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    scf.yield %consumer#0 : i32
  } {hivm.cv_pipelined_loop}
  return %result : i32
}
}

// CHECK-LABEL: func.func @sink_unknown_effect
// CHECK: scope.scope : () -> (i32, i32) {
// CHECK-NEXT: %[[DEPENDENT:.*]] = arith.muli
// CHECK-NEXT: call @unknown_effect()
// CHECK-NEXT: %[[INDEPENDENT:.*]] = arith.addi
// CHECK-NEXT: scope.return %[[DEPENDENT]], %[[INDEPENDENT]] : i32, i32

// -----

// Same-core inputs do not seed a consumer group. Cross-core consumers already
// at the end, including a whole body of consumers, do not need another scope.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @sink_no_change(%arg: i32) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %iv = %c0 to %c1 step %c1 iter_args(%iter = %arg) -> i32 {
    %producer = scope.scope : () -> i32 {
      scope.return %iter : i32
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    %same:2 = scope.scope : () -> (i32, i32) {
      %dependent = arith.muli %producer, %arg : i32
      %independent = arith.addi %iter, %arg : i32
      scope.return %dependent, %independent : i32, i32
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    %suffix:2 = scope.scope : () -> (i32, i32) {
      %independent = arith.addi %iter, %arg : i32
      %dependent = arith.muli %same#0, %arg : i32
      scope.return %dependent, %independent : i32, i32
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    %whole = scope.scope : () -> i32 {
      %dependent = arith.muli %suffix#0, %arg : i32
      %user = arith.addi %dependent, %arg : i32
      scope.return %user : i32
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    scf.yield %whole : i32
  } {hivm.cv_pipelined_loop}
  return %result : i32
}
}

// CHECK-LABEL: func.func @sink_no_change
// CHECK: scope.scope : () -> (i32, i32) {
// CHECK-NEXT: arith.muli
// CHECK-NEXT: arith.addi
// CHECK-NEXT: scope.return
// CHECK-NEXT: } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// CHECK-NEXT: {{.*}} = scope.scope : () -> (i32, i32) {
// CHECK-NEXT: arith.addi
// CHECK-NEXT: arith.muli
// CHECK-NEXT: scope.return
// CHECK-NEXT: } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
// CHECK-NEXT: {{.*}} = scope.scope : () -> i32 {
// CHECK-NEXT: arith.muli
// CHECK-NEXT: arith.addi
// CHECK-NEXT: scope.return

// -----

// A view between sibling scopes must not hide a cross-core dependency.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @sink_view_consumer(%arg: tensor<4xi32>, %scalar: i32) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %iv = %c0 to %c1 step %c1 iter_args(%iter = %scalar) -> i32 {
    %producer = scope.scope : () -> tensor<4xi32> {
      %value = arith.addi %arg, %arg : tensor<4xi32>
      scope.return %value : tensor<4xi32>
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    %view = tensor.expand_shape %producer [[0, 1]] output_shape [2, 2] : tensor<4xi32> into tensor<2x2xi32>
    %consumer:2 = scope.scope : () -> (i32, i32) {
      %dependent = tensor.extract %view[%c0, %c0] : tensor<2x2xi32>
      %independent = arith.addi %iter, %scalar : i32
      scope.return %dependent, %independent : i32, i32
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    scf.yield %consumer#0 : i32
  } {hivm.cv_pipelined_loop}
  return %result : i32
}
}

// CHECK-LABEL: func.func @sink_view_consumer
// CHECK: %[[VIEW:.*]] = tensor.expand_shape
// CHECK-NEXT: {{.*}} = scope.scope : () -> (i32, i32) {
// CHECK-NEXT: %[[INDEPENDENT:.*]] = arith.addi
// CHECK-NEXT: %[[GROUP:.*]] = scope.scope : () -> i32 {
// CHECK-NEXT: %[[DEPENDENT:.*]] = tensor.extract %[[VIEW]]
// CHECK-NEXT: scope.return %[[DEPENDENT]] : i32
// CHECK-NEXT: } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, "vf-scope"}
// CHECK-NEXT: scope.return %[[GROUP]], %[[INDEPENDENT]] : i32, i32

// -----

// A cube can perform an independent matmul before waiting for the vector
// scope's L1 operand. Check real tensor operations as well as scalar consumers.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @sink_cube_matmul(%lhs: tensor<8x8x16x16xbf16>, %rhs: tensor<8x8x16x16xbf16>) -> tensor<8x8x16x16xf32> attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c128 = arith.constant 128 : index
  %true = arith.constant true
  %init = tensor.empty() : tensor<8x8x16x16xf32>
  %result = scf.for %iv = %c0 to %c1 step %c1 iter_args(%iter = %init) -> tensor<8x8x16x16xf32> {
    %producer = scope.scope : () -> tensor<8x8x16x16xbf16> {
      %value = arith.negf %rhs : tensor<8x8x16x16xbf16>
      scope.return %value : tensor<8x8x16x16xbf16>
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    %consumer:2 = scope.scope : () -> (tensor<8x8x16x16xf32>, tensor<8x8x16x16xf32>) {
      %empty0 = tensor.empty() : tensor<8x8x16x16xf32>
      %dependent = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%lhs, %producer, %true, %c128, %c128, %c128 : tensor<8x8x16x16xbf16>, tensor<8x8x16x16xbf16>, i1, index, index, index) outs(%empty0 : tensor<8x8x16x16xf32>) -> tensor<8x8x16x16xf32>
      %empty1 = tensor.empty() : tensor<8x8x16x16xf32>
      %independent = hivm.hir.mmadL1 {already_set_real_mkn, fixpipe_for_result_already_inserted = true, normalized_in_L0C} ins(%lhs, %lhs, %true, %c128, %c128, %c128 : tensor<8x8x16x16xbf16>, tensor<8x8x16x16xbf16>, i1, index, index, index) outs(%empty1 : tensor<8x8x16x16xf32>) -> tensor<8x8x16x16xf32>
      scope.return %dependent, %independent : tensor<8x8x16x16xf32>, tensor<8x8x16x16xf32>
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    scf.yield %consumer#0 : tensor<8x8x16x16xf32>
  } {hivm.cv_pipelined_loop}
  return %result : tensor<8x8x16x16xf32>
}
}

// CHECK-LABEL: func.func @sink_cube_matmul
// CHECK: %[[PRODUCER:.*]] = scope.scope
// CHECK: scope.scope : () -> (tensor<8x8x16x16xf32>, tensor<8x8x16x16xf32>) {
// CHECK-NEXT: %[[EMPTY0:.*]] = tensor.empty
// CHECK-NEXT: %[[EMPTY1:.*]] = tensor.empty
// CHECK-NEXT: %[[INDEPENDENT:.*]] = hivm.hir.mmadL1 {{.*}} ins(%[[LHS:[^,]+]], %[[LHS]], {{.*}} outs(%[[EMPTY1]]
// CHECK-NEXT: %[[GROUP:.*]] = scope.scope : () -> tensor<8x8x16x16xf32> {
// CHECK-NEXT: %[[DEPENDENT:.*]] = hivm.hir.mmadL1 {{.*}} ins(%[[LHS]], %[[PRODUCER]], {{.*}} outs(%[[EMPTY0]]
// CHECK-NEXT: scope.return %[[DEPENDENT]] : tensor<8x8x16x16xf32>
// CHECK-NEXT: } {hivm.loop_core_type = #hivm.tcore_type<CUBE>, "vf-scope"}
// CHECK-NEXT: scope.return %[[GROUP]], %[[INDEPENDENT]] : tensor<8x8x16x16xf32>, tensor<8x8x16x16xf32>

// -----

// The cross-core input is captured only inside an if region, not passed as an
// operand of the if itself. Sink the entire if and preserve its result users.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @sink_nested_capture(%arg: i32, %cond: i1) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %iv = %c0 to %c1 step %c1 iter_args(%iter = %arg) -> i32 {
    %producer = scope.scope : () -> i32 {
      %value = arith.muli %iter, %arg : i32
      scope.return %value : i32
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    %consumer:2 = scope.scope : () -> (i32, i32) {
      %nested = scf.if %cond -> i32 {
        scf.yield %producer : i32
      } else {
        scf.yield %arg : i32
      }
      %user = arith.muli %nested, %arg : i32
      %independent = arith.addi %iter, %arg : i32
      scope.return %user, %independent : i32, i32
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    scf.yield %consumer#0 : i32
  } {hivm.cv_pipelined_loop}
  return %result : i32
}
}

// CHECK-LABEL: func.func @sink_nested_capture
// CHECK: %[[PRODUCER:.*]] = scope.scope
// CHECK: scope.scope : () -> (i32, i32) {
// CHECK-NEXT: %[[INDEPENDENT:.*]] = arith.addi
// CHECK-NEXT: %[[GROUP:.*]] = scope.scope : () -> i32 {
// CHECK-NEXT: %[[NESTED:.*]] = scf.if
// CHECK-NEXT: scf.yield %[[PRODUCER]] : i32
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield
// CHECK-NEXT: }
// CHECK-NEXT: %[[USER:.*]] = arith.muli %[[NESTED]],
// CHECK-NEXT: scope.return %[[USER]] : i32
// CHECK-NEXT: } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, "vf-scope"}
// CHECK-NEXT: scope.return %[[GROUP]], %[[INDEPENDENT]] : i32, i32

// -----

// Accesses to distinct local allocations may cross. Keep the store to A and
// its following load together, while letting the write and read of B run first.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @sink_disjoint_buffers(%arg: i32) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %iv = %c0 to %c1 step %c1 iter_args(%iter = %arg) -> i32 {
    %producer = scope.scope : () -> i32 {
      %value = arith.muli %iter, %arg : i32
      scope.return %value : i32
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    %consumer:2 = scope.scope : () -> (i32, i32) {
      %a = memref.alloc() : memref<1xi32>
      %b = memref.alloc() : memref<1xi32>
      memref.store %producer, %a[%c0] : memref<1xi32>
      memref.store %arg, %b[%c0] : memref<1xi32>
      %dependent = memref.load %a[%c0] : memref<1xi32>
      %independent = memref.load %b[%c0] : memref<1xi32>
      scope.return %dependent, %independent : i32, i32
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    scf.yield %consumer#0 : i32
  } {hivm.cv_pipelined_loop}
  return %result : i32
}
}

// CHECK-LABEL: func.func @sink_disjoint_buffers
// CHECK: %[[PRODUCER:.*]] = scope.scope
// CHECK: scope.scope : () -> (i32, i32) {
// CHECK-NEXT: %[[A:.*]] = memref.alloc
// CHECK-NEXT: %[[B:.*]] = memref.alloc
// CHECK-NEXT: memref.store {{.*}}, %[[B]]
// CHECK-NEXT: %[[INDEPENDENT:.*]] = memref.load %[[B]]
// CHECK-NEXT: %[[GROUP:.*]] = scope.scope : () -> i32 {
// CHECK-NEXT: memref.store %[[PRODUCER]], %[[A]]
// CHECK-NEXT: %[[DEPENDENT:.*]] = memref.load %[[A]]
// CHECK-NEXT: scope.return %[[DEPENDENT]] : i32
// CHECK-NEXT: } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, "vf-scope"}
// CHECK-NEXT: scope.return %[[GROUP]], %[[INDEPENDENT]] : i32, i32

// -----

// Distinct arguments may alias. Preserve the cross-core store before the load
// from the other argument, while still sinking both past independent work.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @sink_may_alias_buffers(%a: memref<1xi32>, %b: memref<1xi32>, %arg: i32) -> i32 attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %iv = %c0 to %c1 step %c1 iter_args(%iter = %arg) -> i32 {
    %producer = scope.scope : () -> i32 {
      %value = arith.muli %iter, %arg : i32
      scope.return %value : i32
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    %consumer:2 = scope.scope : () -> (i32, i32) {
      memref.store %producer, %a[%c0] : memref<1xi32>
      %loaded = memref.load %b[%c0] : memref<1xi32>
      %independent = arith.addi %iter, %arg : i32
      scope.return %loaded, %independent : i32, i32
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    scf.yield %consumer#0 : i32
  } {hivm.cv_pipelined_loop}
  return %result : i32
}
}

// CHECK-LABEL: func.func @sink_may_alias_buffers
// CHECK: %[[PRODUCER:.*]] = scope.scope
// CHECK: scope.scope : () -> (i32, i32) {
// CHECK-NEXT: %[[INDEPENDENT:.*]] = arith.addi
// CHECK-NEXT: %[[GROUP:.*]] = scope.scope : () -> i32 {
// CHECK-NEXT: memref.store %[[PRODUCER]],
// CHECK-NEXT: %[[LOADED:.*]] = memref.load
// CHECK-NEXT: scope.return %[[LOADED]] : i32
// CHECK-NEXT: } {hivm.loop_core_type = #hivm.tcore_type<CUBE>, "vf-scope"}
// CHECK-NEXT: scope.return %[[GROUP]], %[[INDEPENDENT]] : i32, i32

// -----

// Following the users of P adds the row sum and fills the whole body.
// HoistProducer must leave the copy before the row sum and add no wrapper.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @handoff_with_row_sum(%x: tensor<4x8xf32>, %zeros: tensor<4xf32>) -> tensor<4xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %result = scf.for %iv = %c0 to %c1 step %c1 iter_args(%prev = %zeros) -> tensor<4xf32> {
    %stage:2 = scope.scope : () -> (tensor<4x8xbf16>, tensor<4xf32>) {
      %tile = hivm.hir.vexp ins(%x : tensor<4x8xf32>) outs(%x : tensor<4x8xf32>) -> tensor<4x8xf32>
      %empty = tensor.empty() : tensor<4x8xbf16>
      %narrow = hivm.hir.vcast {enable_overflow = true, enable_saturate = false, hivm.unsigned_mode = #hivm.unsigned_mode<si2si>} ins(%tile : tensor<4x8xf32>) outs(%empty : tensor<4x8xbf16>) -> tensor<4x8xbf16>
      %dst = memref.alloc() : memref<4x8xbf16, #hivm.address_space<cbuf>>
      %transfer = bufferization.to_tensor %dst restrict writable : memref<4x8xbf16, #hivm.address_space<cbuf>>
      hivm.hir.copy ins(%narrow : tensor<4x8xbf16>) outs(%dst : memref<4x8xbf16, #hivm.address_space<cbuf>>)
      %init = tensor.expand_shape %prev [[0, 1]] output_shape [4, 1] : tensor<4xf32> into tensor<4x1xf32>
      %sum = hivm.hir.vreduce <sum> ins(%tile : tensor<4x8xf32>) outs(%init : tensor<4x1xf32>) reduce_dims = [1] -> tensor<4x1xf32>
      %rows = tensor.collapse_shape %sum [[0, 1]] : tensor<4x1xf32> into tensor<4xf32>
      %denom = hivm.hir.vadd ins(%prev, %rows : tensor<4xf32>, tensor<4xf32>) outs(%zeros : tensor<4xf32>) -> tensor<4xf32>
      scope.return %transfer, %denom : tensor<4x8xbf16>, tensor<4xf32>
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    scope.scope : () -> () {
      %use = tensor.extract %stage#0[%c0, %c0] : tensor<4x8xbf16>
      scope.return
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    scf.yield %stage#1 : tensor<4xf32>
  } {hivm.cv_pipelined_loop}
  return %result : tensor<4xf32>
}
}

// CHECK-LABEL: func.func @handoff_with_row_sum
// CHECK: scope.scope : () -> (tensor<4x8xbf16>, tensor<4xf32>) {
// CHECK-NEXT: %[[TILE:.*]] = hivm.hir.vexp
// CHECK-NEXT: tensor.empty
// CHECK-NEXT: %[[NARROW:.*]] = hivm.hir.vcast {{.*}} ins(%[[TILE]]
// CHECK-NEXT: %[[DST:.*]] = memref.alloc
// CHECK-NEXT: %[[TRANSFER:.*]] = bufferization.to_tensor %[[DST]]
// CHECK-NEXT: hivm.hir.copy ins(%[[NARROW]] {{.*}} outs(%[[DST]]
// CHECK-NEXT: tensor.expand_shape
// CHECK-NEXT: %[[SUM:.*]] = hivm.hir.vreduce <sum> ins(%[[TILE]]
// CHECK-NEXT: %[[ROWS:.*]] = tensor.collapse_shape %[[SUM]]
// CHECK-NEXT: %[[DENOM:.*]] = hivm.hir.vadd ins(%{{[^,]+}}, %[[ROWS]]
// CHECK-NEXT: scope.return %[[TRANSFER]], %[[DENOM]]
// CHECK-NEXT: } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
