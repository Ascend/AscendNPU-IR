// RUN: bishengir-opt -outline-cv-scopes -split-input-file %s | FileCheck %s

// An scf.if that merely encloses the loop is not nesting *inside* it, so the
// mixed loop must still be outlined. Regression test for the nested-if checks
// walking past the loop being outlined.

// CHECK-LABEL: func.func @enclosing_if_does_not_block_outlining
// CHECK: scf.if
// CHECK:   scf.for
// CHECK:     scope.scope
// CHECK:       hivm.hir.mmadL1
// CHECK:       scope.return
// CHECK:     {{.*}}tcore_type<CUBE>
// CHECK:     scope.scope
// CHECK:       hivm.hir.vadd
// CHECK:     {{.*}}tcore_type<VECTOR>
// CHECK:   {{.*}}hivm.cv_pipelined_loop
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @enclosing_if_does_not_block_outlining(%arg0: tensor<1x1x16x16xf16>, %arg1: tensor<1x1x16x16xf16>, %arg2: index, %arg3: i1, %arg4: memref<16x16xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %cst = arith.constant 0.000000e+00 : f32
    %true = arith.constant true
    %0 = tensor.empty() : tensor<16x16xf32>
    scf.if %arg3 {
      scf.for %arg5 = %c0 to %arg2 step %c1 {
        %1 = tensor.empty() : tensor<1x1x16x16xf32>
        %2 = hivm.hir.mmadL1 ins(%arg0, %arg1, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%1 : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
        %alloc = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
        %memspacecast = memref.memory_space_cast %alloc : memref<16x16xf32, #hivm.address_space<ub>> to memref<16x16xf32>
        %3 = bufferization.to_tensor %memspacecast restrict writable : memref<16x16xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%2 : tensor<1x1x16x16xf32>) outs(%alloc : memref<16x16xf32, #hivm.address_space<ub>>)
        %4 = tensor.empty() : tensor<16x16xf32>
        %5 = hivm.hir.vadd ins(%0, %3 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%4 : tensor<16x16xf32>) -> tensor<16x16xf32>
        hivm.hir.store ins(%5 : tensor<16x16xf32>) outs(%arg4 : memref<16x16xf32>)
        scf.if %arg3 {
          memref.store %cst, %arg4[%c0, %c0] : memref<16x16xf32>
        }
      }
    }
    return
  }
}

// -----

// Genuine nesting *inside* the loop must still be rejected.

// CHECK-LABEL: func.func @real_nested_if_still_rejected
// CHECK-NOT: scope.scope
// CHECK-NOT: hivm.cv_pipelined_loop
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @real_nested_if_still_rejected(%arg0: tensor<1x1x16x16xf16>, %arg1: tensor<1x1x16x16xf16>, %arg2: index, %arg3: i1, %arg4: memref<16x16xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix"} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %cst = arith.constant 0.000000e+00 : f32
    %true = arith.constant true
    %0 = tensor.empty() : tensor<16x16xf32>
    scf.for %arg5 = %c0 to %arg2 step %c1 {
      %1 = tensor.empty() : tensor<1x1x16x16xf32>
      %2 = hivm.hir.mmadL1 ins(%arg0, %arg1, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%1 : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
      %alloc = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
      %memspacecast = memref.memory_space_cast %alloc : memref<16x16xf32, #hivm.address_space<ub>> to memref<16x16xf32>
      %3 = bufferization.to_tensor %memspacecast restrict writable : memref<16x16xf32>
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%2 : tensor<1x1x16x16xf32>) outs(%alloc : memref<16x16xf32, #hivm.address_space<ub>>)
      %4 = tensor.empty() : tensor<16x16xf32>
      %5 = hivm.hir.vadd ins(%0, %3 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%4 : tensor<16x16xf32>) -> tensor<16x16xf32>
      hivm.hir.store ins(%5 : tensor<16x16xf32>) outs(%arg4 : memref<16x16xf32>)
      scf.if %arg3 {
        scf.if %arg3 {
          memref.store %cst, %arg4[%c0, %c0] : memref<16x16xf32>
        }
      }
    }
    return
  }
}
