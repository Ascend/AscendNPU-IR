// RUN: bishengir-opt %s -cv-pipelining="pipeline-mode=unroll set-depth-in-unroll-mode=2" | FileCheck %s
// RUN: bishengir-opt %s -cv-pipelining="pipeline-mode=unroll set-depth-in-unroll-mode=2 enable-lazy-loading=true" | FileCheck %s

// A counter-only clone of the second if must not capture the preceding nested
// loop's accumulator through its unused else yield. The cube stage keeps the
// real tensor results; communication to the vector stage uses the existing
// fixpipe/workspace/load path. Bounds and conditions are dynamic so the
// zero-iteration path and the counter's conditional update remain present.

// CHECK-LABEL: func.func @nested_accumulator
// CHECK: %[[WS:.*]] = memref_ext.alloc_workspace() from %{{.*}} : from memref<?xi8> to memref<2x16x16xf32>
// CHECK: scf.for {{.*}} {
// CHECK-NOT: tensor<2x16x16xf32>
// CHECK: %[[WORKSPACE:.*]] = bufferization.to_tensor %[[WS]] restrict writable
// CHECK: scf.for {{.*}} {
// CHECK: %[[SLOT:.*]] = memref.subview %[[WS]][%[[CIV:.*]], 0, 0]
// CHECK: %[[DST:.*]] = memref.collapse_shape %[[SLOT]]
// CHECK: %[[ACC:.*]] = scf.for {{.*}} iter_args({{.*}}) -> (tensor<16x16xf32>) {
// CHECK: hivm.hir.mmadL1
// CHECK: %[[RESULT:.*]] = scf.if {{.*}} -> (tensor<16x16xf32>) {
// CHECK: hivm.hir.mmadL1 {{.*}} outs(%[[ACC]] : tensor<16x16xf32>)
// CHECK: } else {
// CHECK: scf.yield %[[ACC]] : tensor<16x16xf32>
// CHECK: hivm.hir.fixpipe ins(%[[RESULT]] : tensor<16x16xf32>) outs(%[[DST]] : memref<16x16xf32, strided<[16, 1], offset: ?>>)
// CHECK: } {hivm.loop_core_type = #hivm.tcore_type<CUBE>
// CHECK: scf.for %[[VIV:.*]] = {{.*}} {
// CHECK-NOT: tensor.insert_slice
// CHECK-NOT: tensor.extract_slice %[[ACC]]
// CHECK: scf.if %{{.*}} {
// CHECK: %[[COUNT:.*]] = memref.load %[[COUNTER:.*]][]
// CHECK: %[[INC:.*]] = arith.addi %[[COUNT]], %{{.*}} : index
// CHECK: memref.store %[[INC]], %[[COUNTER]][]
// CHECK: } else {
// CHECK-NEXT: }
// CHECK: %[[READ:.*]] = tensor.extract_slice %[[WORKSPACE]][%[[VIV]], 0, 0]
// CHECK: hivm.hir.load ins(%[[READ]] : tensor<16x16xf32>)
// CHECK: scf.if
// CHECK: hivm.hir.vbrc
// CHECK: hivm.hir.store
// CHECK: } else {
// CHECK: hivm.hir.store
// CHECK: } {fallback_not_exec
// CHECK: } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>
// CHECK: return

module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @nested_accumulator(%ws: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %a: tensor<16x16xf16>, %out: memref<16x16xf32>, %n: index, %k: index, %cond: i1) attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    scf.for %i = %c0 to %n step %c1 {
      %counter = memref.alloca() {normalize_matmul_counter = 0 : i32} : memref<index>
      memref.store %c0, %counter[] {hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>} : memref<index>
      %empty = tensor.empty() : tensor<16x16xf32>
      %acc = scf.for %j = %c0 to %k step %c1 iter_args(%acc = %empty) -> tensor<16x16xf32> {
        %first = arith.cmpi eq, %j, %c0 : index
        %next = scf.if %cond -> tensor<16x16xf32> {
          %dot = hivm.hir.mmadL1 ins(%a, %a, %first, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
          scf.yield %dot : tensor<16x16xf32>
        } else {
          scf.yield %acc : tensor<16x16xf32>
        }
        scf.yield %next : tensor<16x16xf32>
      }
      %result = scf.if %cond -> tensor<16x16xf32> {
        %dot = hivm.hir.mmadL1 ins(%a, %a, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
        %old = memref.load %counter[] {hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>} : memref<index>
        %inc = arith.addi %old, %c1 : index
        memref.store %inc, %counter[] {hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>} : memref<index>
        scf.yield %dot : tensor<16x16xf32>
      } else {
        scf.yield %acc : tensor<16x16xf32>
      }
      %buf = memref_ext.alloc_workspace() from %ws : from memref<?xi8> to memref<16x16xf32>
      annotation.mark %buf {hivm.multi_buffer = 2 : i32} : memref<16x16xf32>
      %dst = bufferization.to_tensor %buf restrict writable : memref<16x16xf32>
      %fixed = hivm.hir.fixpipe ins(%result : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) -> tensor<16x16xf32>
      %loaded = hivm.hir.load ins(%fixed : tensor<16x16xf32>) outs(%empty : tensor<16x16xf32>) core_type = <VECTOR> -> tensor<16x16xf32>
      %count = memref.load %counter[] {hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>} : memref<index>
      %iszero = arith.cmpi eq, %count, %c0 : index
      scf.if %iszero {
        %zero = arith.constant 0.0 : f32
        %zeros = hivm.hir.vbrc ins(%zero : f32) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
        hivm.hir.store ins(%zeros : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
      } else {
        hivm.hir.store ins(%loaded : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
      } {fallback_not_exec}
    }
    return
  }
}
