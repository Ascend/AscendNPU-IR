// RUN: bishengir-opt -hivm-optimize-tensor-dma %s -split-input-file | FileCheck %s

// Two fixpipes of the same source into equivalent UB empties become one.
// CHECK-LABEL: func.func @cse_same_src_fixpipe(
// CHECK-SAME: %[[SRC:[[:alnum:]]+]]: tensor<16x16xf32>
// CHECK: %[[FP:.*]] = hivm.hir.fixpipe {{.*}} ins(%[[SRC]] : tensor<16x16xf32>)
// CHECK-NOT: hivm.hir.fixpipe
// CHECK: hivm.hir.store ins(%[[FP]] : tensor<16x16xf32>)
// CHECK: hivm.hir.store ins(%[[FP]] : tensor<16x16xf32>)
func.func @cse_same_src_fixpipe(%src: tensor<16x16xf32>, %out0: memref<16x16xf32>, %out1: memref<16x16xf32>) {
  %empty0 = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
  %fp0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, do_not_move_out_of_scffor = true, "hivm.inserted-fixpipe"} ins(%src : tensor<16x16xf32>) outs(%empty0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %empty1 = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
  %fp1 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, do_not_move_out_of_scffor = true, "hivm.inserted-fixpipe"} ins(%src : tensor<16x16xf32>) outs(%empty1 : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%fp0 : tensor<16x16xf32>) outs(%out0 : memref<16x16xf32>)
  hivm.hir.store ins(%fp1 : tensor<16x16xf32>) outs(%out1 : memref<16x16xf32>)
  return
}

// -----

// Two copies of the same source into equivalent cbuf empties become one.
// CHECK-LABEL: func.func @cse_same_src_copy(
// CHECK-SAME: %[[SRC:[[:alnum:]]+]]: tensor<16x16xbf16>
// CHECK: %[[COPIED:.*]] = hivm.hir.copy ins(%[[SRC]] : tensor<16x16xbf16>)
// CHECK-NOT: hivm.hir.copy
// CHECK: return %[[COPIED]], %[[COPIED]]
func.func @cse_same_src_copy(%src: tensor<16x16xbf16>) -> (tensor<16x16xbf16>, tensor<16x16xbf16>) {
  %empty0 = tensor.empty() {hivm.address_space = #hivm.address_space<cbuf>, "hivm.inserted-tensor"} : tensor<16x16xbf16>
  %copy0 = hivm.hir.copy ins(%src : tensor<16x16xbf16>) outs(%empty0 : tensor<16x16xbf16>) {"hivm.inserted-copy"} -> tensor<16x16xbf16>
  %empty1 = tensor.empty() {hivm.address_space = #hivm.address_space<cbuf>, "hivm.inserted-tensor"} : tensor<16x16xbf16>
  %copy1 = hivm.hir.copy ins(%src : tensor<16x16xbf16>) outs(%empty1 : tensor<16x16xbf16>) {"hivm.inserted-copy"} -> tensor<16x16xbf16>
  return %copy0, %copy1 : tensor<16x16xbf16>, tensor<16x16xbf16>
}

// -----

// A fixpipe before a loop dominates the same transfer inside the loop.
// CHECK-LABEL: func.func @cse_fixpipe_dominated_in_loop(
// CHECK-SAME: %[[SRC:[[:alnum:]]+]]: tensor<16x16xf32>
// CHECK: %[[FP:.*]] = hivm.hir.fixpipe {{.*}} ins(%[[SRC]] : tensor<16x16xf32>)
// CHECK-NOT: hivm.hir.fixpipe
// CHECK: scf.for
// CHECK: hivm.hir.store ins(%[[FP]] : tensor<16x16xf32>)
// CHECK: hivm.hir.store ins(%[[FP]] : tensor<16x16xf32>)
func.func @cse_fixpipe_dominated_in_loop(%src: tensor<16x16xf32>, %out: memref<16x16xf32>, %lb: index, %ub: index, %step: index) {
  %empty0 = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
  %fp0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, "hivm.inserted-fixpipe"} ins(%src : tensor<16x16xf32>) outs(%empty0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  scf.for %i = %lb to %ub step %step {
    %empty1 = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
    %fp1 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, "hivm.inserted-fixpipe"} ins(%src : tensor<16x16xf32>) outs(%empty1 : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%fp1 : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
  }
  hivm.hir.store ins(%fp0 : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
  return
}

// -----

// Different dma modes are different transfers. The default mode prints with
// no dma_mode attribute.
// CHECK-LABEL: func.func @keep_fixpipe_different_dma_mode
// CHECK: %[[NZ2ND:.*]] = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>
// CHECK: %[[NORMAL:.*]] = hivm.hir.fixpipe {"hivm.inserted-fixpipe"}
// CHECK: hivm.hir.store ins(%[[NZ2ND]]
// CHECK: hivm.hir.store ins(%[[NORMAL]]
func.func @keep_fixpipe_different_dma_mode(%src: tensor<16x16xf32>, %out0: memref<16x16xf32>, %out1: memref<16x16xf32>) {
  %empty0 = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
  %fp0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, "hivm.inserted-fixpipe"} ins(%src : tensor<16x16xf32>) outs(%empty0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %empty1 = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
  %fp1 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<normal>, "hivm.inserted-fixpipe"} ins(%src : tensor<16x16xf32>) outs(%empty1 : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%fp0 : tensor<16x16xf32>) outs(%out0 : memref<16x16xf32>)
  hivm.hir.store ins(%fp1 : tensor<16x16xf32>) outs(%out1 : memref<16x16xf32>)
  return
}

// -----

// UB and cbuf empties are not interchangeable destinations.
// CHECK-LABEL: func.func @keep_fixpipe_different_address_space
// CHECK: hivm.address_space<ub>
// CHECK: hivm.hir.fixpipe
// CHECK: hivm.address_space<cbuf>
// CHECK: hivm.hir.fixpipe
func.func @keep_fixpipe_different_address_space(%src: tensor<16x16xf32>, %out0: memref<16x16xf32>, %out1: memref<16x16xf32>) {
  %ub = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
  %fp0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, "hivm.inserted-fixpipe"} ins(%src : tensor<16x16xf32>) outs(%ub : tensor<16x16xf32>) -> tensor<16x16xf32>
  %cbuf = tensor.empty() {hivm.address_space = #hivm.address_space<cbuf>, "hivm.inserted-tensor"} : tensor<16x16xf32>
  %fp1 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, "hivm.inserted-fixpipe"} ins(%src : tensor<16x16xf32>) outs(%cbuf : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%fp0 : tensor<16x16xf32>) outs(%out0 : memref<16x16xf32>)
  hivm.hir.store ins(%fp1 : tensor<16x16xf32>) outs(%out1 : memref<16x16xf32>)
  return
}

// -----

// Neither branch dominates the other, so both fixpipes stay.
// CHECK-LABEL: func.func @keep_fixpipe_in_sibling_branches
// CHECK: scf.if
// CHECK: hivm.hir.fixpipe
// CHECK: else
// CHECK: hivm.hir.fixpipe
func.func @keep_fixpipe_in_sibling_branches(%src: tensor<16x16xf32>, %cond: i1, %out0: memref<16x16xf32>, %out1: memref<16x16xf32>) {
  scf.if %cond {
    %empty0 = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
    %fp0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, "hivm.inserted-fixpipe"} ins(%src : tensor<16x16xf32>) outs(%empty0 : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%fp0 : tensor<16x16xf32>) outs(%out0 : memref<16x16xf32>)
    scf.yield
  } else {
    %empty1 = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
    %fp1 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, "hivm.inserted-fixpipe"} ins(%src : tensor<16x16xf32>) outs(%empty1 : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%fp1 : tensor<16x16xf32>) outs(%out1 : memref<16x16xf32>)
    scf.yield
  }
  return
}

// -----

// A marker that changes later placement keeps the two fixpipes distinct.
// CHECK-LABEL: func.func @keep_fixpipe_different_marker
// CHECK: hivm.hir.fixpipe
// CHECK-SAME: do_not_move_out_of_scffor = true
// CHECK: hivm.hir.fixpipe
func.func @keep_fixpipe_different_marker(%src: tensor<16x16xf32>, %out0: memref<16x16xf32>, %out1: memref<16x16xf32>) {
  %empty0 = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
  %fp0 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, do_not_move_out_of_scffor = true, "hivm.inserted-fixpipe"} ins(%src : tensor<16x16xf32>) outs(%empty0 : tensor<16x16xf32>) -> tensor<16x16xf32>
  %empty1 = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<16x16xf32>
  %fp1 = hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, "hivm.inserted-fixpipe"} ins(%src : tensor<16x16xf32>) outs(%empty1 : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%fp0 : tensor<16x16xf32>) outs(%out0 : memref<16x16xf32>)
  hivm.hir.store ins(%fp1 : tensor<16x16xf32>) outs(%out1 : memref<16x16xf32>)
  return
}

// -----

// A tensor copy is not a cross-space move when arg_attrs places both
// operands in UB.
// CHECK-LABEL: func.func @fold_copy_ub_to_ub
// CHECK: %[[EXP:.*]] = hivm.hir.vexp
// CHECK-NOT: hivm.hir.copy
// CHECK: %[[SLICE:.*]] = tensor.extract_slice %[[EXP]][0, 0] [2, 4] [1, 1]
// CHECK: hivm.hir.store ins(%[[SLICE]]
func.func @fold_copy_ub_to_ub(%in: tensor<32x64xf32>, %out: memref<2x4xf32>) {
  %buf = tensor.empty() : tensor<32x64xf32>
  %exp = hivm.hir.vexp ins(%in : tensor<32x64xf32>) outs(%buf : tensor<32x64xf32>) -> tensor<32x64xf32>
  %ub = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<32x64xf32>
  %copied = hivm.hir.copy ins(%exp : tensor<32x64xf32>) outs(%ub : tensor<32x64xf32>) {arg_attrs = [{hivm.address_space = #hivm.address_space<ub>}, {hivm.address_space = #hivm.address_space<ub>}], "hivm.inserted-copy"} -> tensor<32x64xf32>
  %slice = tensor.extract_slice %copied[0, 0] [2, 4] [1, 1] : tensor<32x64xf32> to tensor<2x4xf32>
  hivm.hir.store ins(%slice : tensor<2x4xf32>) outs(%out : memref<2x4xf32>)
  return
}

// -----

// The producer is a vector op, but arg_attrs says the source is cbuf, so the
// copy into UB stays.
// CHECK-LABEL: func.func @keep_copy_cbuf_src_to_ub
// CHECK: %[[EXP:.*]] = hivm.hir.vexp
// CHECK: %[[COPIED:.*]] = hivm.hir.copy ins(%[[EXP]] : tensor<32x64xf32>)
// CHECK: hivm.hir.store ins(%[[COPIED]]
func.func @keep_copy_cbuf_src_to_ub(%in: tensor<32x64xf32>, %out: memref<32x64xf32>) {
  %buf = tensor.empty() : tensor<32x64xf32>
  %exp = hivm.hir.vexp ins(%in : tensor<32x64xf32>) outs(%buf : tensor<32x64xf32>) -> tensor<32x64xf32>
  %ub = tensor.empty() {hivm.address_space = #hivm.address_space<ub>, "hivm.inserted-tensor"} : tensor<32x64xf32>
  %copied = hivm.hir.copy ins(%exp : tensor<32x64xf32>) outs(%ub : tensor<32x64xf32>) {arg_attrs = [{hivm.address_space = #hivm.address_space<cbuf>}, {hivm.address_space = #hivm.address_space<ub>}], "hivm.inserted-copy"} -> tensor<32x64xf32>
  hivm.hir.store ins(%copied : tensor<32x64xf32>) outs(%out : memref<32x64xf32>)
  return
}

// -----

// The same copy into cbuf stays. It is the only copy, so CSE leaves it too.
// CHECK-LABEL: func.func @keep_copy_ub_to_cbuf
// CHECK: %[[EXP:.*]] = hivm.hir.vexp
// CHECK: %[[COPIED:.*]] = hivm.hir.copy ins(%[[EXP]] : tensor<32x64xf32>)
// CHECK: hivm.hir.store ins(%[[COPIED]] : tensor<32x64xf32>)
func.func @keep_copy_ub_to_cbuf(%in: tensor<32x64xf32>, %out: memref<32x64xf32>) {
  %buf = tensor.empty() : tensor<32x64xf32>
  %exp = hivm.hir.vexp ins(%in : tensor<32x64xf32>) outs(%buf : tensor<32x64xf32>) -> tensor<32x64xf32>
  %cbuf = tensor.empty() {hivm.address_space = #hivm.address_space<cbuf>, "hivm.inserted-tensor"} : tensor<32x64xf32>
  %copied = hivm.hir.copy ins(%exp : tensor<32x64xf32>) outs(%cbuf : tensor<32x64xf32>) {arg_attrs = [{hivm.address_space = #hivm.address_space<ub>}, {hivm.address_space = #hivm.address_space<cbuf>}], "hivm.inserted-copy"} -> tensor<32x64xf32>
  hivm.hir.store ins(%copied : tensor<32x64xf32>) outs(%out : memref<32x64xf32>)
  return
}
