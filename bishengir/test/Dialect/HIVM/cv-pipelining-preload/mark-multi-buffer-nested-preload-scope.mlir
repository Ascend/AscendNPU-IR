// RUN: bishengir-opt %s -hivm-mark-multi-buffer="enable-auto=false enable-preload=true" -split-input-file | FileCheck %s
// RUN: bishengir-opt %s -hivm-mark-multi-buffer="enable-auto=false enable-preload=false" -split-input-file | FileCheck %s --check-prefix=DISABLED

// Unnumbered inner scopes must retain the outer producer/consumer stages.
// CHECK-LABEL: func.func @nested_preload
// CHECK: %[[BUFFER:.*]] = memref.alloc
// CHECK-NEXT: annotation.mark %[[BUFFER]] {hivm.multi_buffer = 2 : i32, hivm.preload_local_buffer}
// DISABLED-LABEL: func.func @nested_preload
// DISABLED-NOT: hivm.multi_buffer
func.func @nested_preload(%input: memref<16xf32, #hivm.address_space<gm>>, %output: memref<16xf32, #hivm.address_space<gm>>) {
  %buffer = memref.alloc() : memref<16xf32, #hivm.address_space<ub>>
  annotation.mark %buffer {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16xf32, #hivm.address_space<ub>>
  scope.scope : () -> () {
    scope.scope : () -> () {
      hivm.hir.load ins(%input : memref<16xf32, #hivm.address_space<gm>>) outs(%buffer : memref<16xf32, #hivm.address_space<ub>>)
      scope.return
    } {no_inline}
    scope.return
  } {hivm.max_preload_num = 2 : i32, hivm.preload_num = 1 : i32}
  scope.scope : () -> () {
    scope.scope : () -> () {
      hivm.hir.store ins(%buffer : memref<16xf32, #hivm.address_space<ub>>) outs(%output : memref<16xf32, #hivm.address_space<gm>>)
      scope.return
    } {no_inline}
    scope.return
  } {hivm.max_preload_num = 2 : i32, hivm.preload_num = 0 : i32}
  return
}

// -----

// A stage scope returning a tensor view produced inside a nested scheduling
// scope (e.g. a vf-scope created by intra-stage scheduling) must still trace
// through the inner scope.return to the underlying allocation.
// CHECK-LABEL: func.func @nested_vf_scope_return_to_tensor_tcb
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<131072xi8, #hivm.address_space<ub>>
// CHECK-NEXT: annotation.mark %[[BUF]] {hivm.multi_buffer = 2 : i32, hivm.preload_local_buffer}
// DISABLED-LABEL: func.func @nested_vf_scope_return_to_tensor_tcb
// DISABLED-NOT: hivm.multi_buffer
func.func @nested_vf_scope_return_to_tensor_tcb(
    %src: tensor<32x1024xf32>,
    %dst: memref<32x1024xf32, #hivm.address_space<gm>>) {
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %c1024 = arith.constant 1024 : index
  %buf = memref.alloc() : memref<131072xi8, #hivm.address_space<ub>>
  annotation.mark %buf {effects = ["write", "read"], hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<131072xi8, #hivm.address_space<ub>>
  %stage1 = scope.scope : () -> tensor<?x?xf32> {
    %inner = scope.scope : () -> tensor<?x?xf32> {
      %view = memref.view %buf[%c0][%c32, %c1024] : memref<131072xi8, #hivm.address_space<ub>> to memref<?x?xf32, #hivm.address_space<ub>>
      %cast = memref.memory_space_cast %view : memref<?x?xf32, #hivm.address_space<ub>> to memref<?x?xf32>
      %tensor = bufferization.to_tensor %cast restrict writable : memref<?x?xf32>
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%src : tensor<32x1024xf32>) outs(%view : memref<?x?xf32, #hivm.address_space<ub>>)
      scope.return %tensor : tensor<?x?xf32>
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>, "vf-scope"}
    scope.return %inner : tensor<?x?xf32>
  } {hivm.loop_core_type = #hivm.tcore_type<CUBE>, hivm.max_preload_num = 3 : i32, hivm.preload_num = 1 : i32, no_inline}
  scope.scope : () -> () {
    hivm.hir.store ins(%stage1 : tensor<?x?xf32>) outs(%dst : memref<32x1024xf32, #hivm.address_space<gm>>)
    scope.return
  } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, hivm.max_preload_num = 3 : i32, hivm.preload_num = 0 : i32, no_inline}
  return
}

// -----

// Multi-level nested inner scopes returning a memref across a stage distance
// of two must also be traced through to mark 3 buffers.
// CHECK-LABEL: func.func @nested_scopes_return_memref
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<16xf32, #hivm.address_space<ub>>
// CHECK-NEXT: annotation.mark %[[ALLOC]] {hivm.multi_buffer = 3 : i32, hivm.preload_local_buffer}
// DISABLED-LABEL: func.func @nested_scopes_return_memref
// DISABLED-NOT: hivm.multi_buffer
func.func @nested_scopes_return_memref(
    %in: memref<16xf32, #hivm.address_space<gm>>,
    %out: memref<16xf32, #hivm.address_space<gm>>) {
  %stage2 = scope.scope : () -> memref<16xf32, #hivm.address_space<ub>> {
    %mid = scope.scope : () -> memref<16xf32, #hivm.address_space<ub>> {
      %leaf = scope.scope : () -> memref<16xf32, #hivm.address_space<ub>> {
        %alloc = memref.alloc() : memref<16xf32, #hivm.address_space<ub>>
        hivm.hir.load ins(%in : memref<16xf32, #hivm.address_space<gm>>) outs(%alloc : memref<16xf32, #hivm.address_space<ub>>)
        scope.return %alloc : memref<16xf32, #hivm.address_space<ub>>
      } {"vf-scope"}
      scope.return %leaf : memref<16xf32, #hivm.address_space<ub>>
    } {"vf-scope"}
    scope.return %mid : memref<16xf32, #hivm.address_space<ub>>
  } {hivm.max_preload_num = 3 : i32, hivm.preload_num = 2 : i32, no_inline}
  scope.scope : () -> () {
    hivm.hir.store ins(%stage2 : memref<16xf32, #hivm.address_space<ub>>) outs(%out : memref<16xf32, #hivm.address_space<gm>>)
    scope.return
  } {hivm.max_preload_num = 3 : i32, hivm.preload_num = 0 : i32, no_inline}
  return
}

// -----

// Stage 1 only forwards the buffer from stage 2. Follow that forwarded result
// to the stage 0 consumer, so the original producer's buffer needs 3 slots.
// Stage 1 must not trace backward into its sibling to claim the allocation.
// CHECK-LABEL: func.func @do_not_cross_sibling_staged_scope
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<16xf32, #hivm.address_space<ub>>
// CHECK-NEXT: annotation.mark %[[BUF]] {hivm.multi_buffer = 3 : i32, hivm.preload_local_buffer}
// DISABLED-LABEL: func.func @do_not_cross_sibling_staged_scope
// DISABLED-NOT: hivm.multi_buffer
func.func @do_not_cross_sibling_staged_scope(
    %in: memref<16xf32, #hivm.address_space<gm>>,
    %out: memref<16xf32, #hivm.address_space<gm>>) {
  %s2 = scope.scope : () -> memref<16xf32, #hivm.address_space<ub>> {
    %buf = memref.alloc() : memref<16xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%in : memref<16xf32, #hivm.address_space<gm>>) outs(%buf : memref<16xf32, #hivm.address_space<ub>>)
    scope.return %buf : memref<16xf32, #hivm.address_space<ub>>
  } {hivm.max_preload_num = 3 : i32, hivm.preload_num = 2 : i32, no_inline}
  %s1 = scope.scope : () -> memref<16xf32, #hivm.address_space<ub>> {
    scope.return %s2 : memref<16xf32, #hivm.address_space<ub>>
  } {hivm.max_preload_num = 3 : i32, hivm.preload_num = 1 : i32, no_inline}
  scope.scope : () -> () {
    hivm.hir.store ins(%s1 : memref<16xf32, #hivm.address_space<ub>>) outs(%out : memref<16xf32, #hivm.address_space<gm>>)
    scope.return
  } {hivm.max_preload_num = 3 : i32, hivm.preload_num = 0 : i32, no_inline}
  return
}

// -----

// A stage scope must NOT trace backward into a non-nested outer/sibling
// unnumbered scope (e.g. a loop-invariant scope outside the stage).
// CHECK-LABEL: func.func @do_not_cross_outer_unnumbered_scope
// CHECK: %[[INV:.*]] = memref.alloc() : memref<16xf32, #hivm.address_space<ub>>
// CHECK-NOT: hivm.multi_buffer
// DISABLED-LABEL: func.func @do_not_cross_outer_unnumbered_scope
// DISABLED-NOT: hivm.multi_buffer
func.func @do_not_cross_outer_unnumbered_scope(
    %in: memref<16xf32, #hivm.address_space<gm>>,
    %out: memref<16xf32, #hivm.address_space<gm>>) {
  %outer = scope.scope : () -> memref<16xf32, #hivm.address_space<ub>> {
    %inv = memref.alloc() : memref<16xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%in : memref<16xf32, #hivm.address_space<gm>>) outs(%inv : memref<16xf32, #hivm.address_space<ub>>)
    scope.return %inv : memref<16xf32, #hivm.address_space<ub>>
  } {no_inline}
  %s1 = scope.scope : () -> memref<16xf32, #hivm.address_space<ub>> {
    scope.return %outer : memref<16xf32, #hivm.address_space<ub>>
  } {hivm.max_preload_num = 2 : i32, hivm.preload_num = 1 : i32, no_inline}
  scope.scope : () -> () {
    hivm.hir.store ins(%s1 : memref<16xf32, #hivm.address_space<ub>>) outs(%out : memref<16xf32, #hivm.address_space<gm>>)
    scope.return
  } {hivm.max_preload_num = 2 : i32, hivm.preload_num = 0 : i32, no_inline}
  return
}
