// RUN: bishengir-opt %s -create-preload | FileCheck %s

// A CV loop yields a preload-local UB pointer_cast that is stored after the
// loop. CreatePreload rematerializes that buffer in the body; post-loop users
// must see a clone after the loop, not the in-loop definition.
// CHECK-LABEL: func.func @yield_preload_local_used_after
// CHECK-DAG: %[[ADDR0:.*]] = arith.constant 16384 : i64
// CHECK-DAG: %[[ADDR1:.*]] = arith.constant 65536 : i64
// CHECK-DAG: %[[OUT_ADDR:.*]] = arith.constant 49152 : i64
// CHECK: scf.for
// CHECK: } {hivm.max_preload_num = 2 : i32}
// CHECK-DAG: %[[OUT_CLONE:.*]] = hivm.hir.pointer_cast(%[[OUT_ADDR]])
// CHECK-DAG: %[[CLONE:.*]] = hivm.hir.pointer_cast(%[[ADDR0]], %[[ADDR1]])
// CHECK: %[[FLAT:.*]] = memref.collapse_shape %[[CLONE]]
// CHECK: hivm.hir.store ins(%[[FLAT]]
// CHECK: %[[OUT_FLAT:.*]] = memref.collapse_shape %[[OUT_CLONE]]
// CHECK: hivm.hir.store ins(%[[OUT_FLAT]]
func.func @yield_preload_local_used_after(
    %arg0: memref<?xf32, #hivm.address_space<gm>>,
    %arg1: memref<?xf32, #hivm.address_space<gm>>,
    %ub: i32) {
  %c16384 = arith.constant 16384 : i64
  %c65536 = arith.constant 65536 : i64
  %c32768 = arith.constant 32768 : i64
  %c81920 = arith.constant 81920 : i64
  %c49152 = arith.constant 49152 : i64
  %c0_i32 = arith.constant 0 : i32
  %c1_i32 = arith.constant 1 : i32
  %init_tcb = hivm.hir.pointer_cast(%c16384, %c65536)
      : memref<64x64xf32, #hivm.address_space<ub>>
  %init_out = hivm.hir.pointer_cast(%c49152)
      : memref<64x64xf32, #hivm.address_space<ub>>
  %gm_in = memref.reinterpret_cast %arg0 to offset: [0], sizes: [64, 64],
      strides: [64, 1]
      : memref<?xf32, #hivm.address_space<gm>>
      to memref<64x64xf32, strided<[64, 1]>, #hivm.address_space<gm>>
  %gm_out0 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [64, 64],
      strides: [64, 1]
      : memref<?xf32, #hivm.address_space<gm>>
      to memref<64x64xf32, strided<[64, 1]>, #hivm.address_space<gm>>
  %0:2 = scf.for %i = %c0_i32 to %ub step %c1_i32
      iter_args(%acc_tcb = %init_tcb, %acc_out = %init_out)
      -> (memref<64x64xf32, #hivm.address_space<ub>>,
          memref<64x64xf32, #hivm.address_space<ub>>) : i32 {
    %vec = hivm.hir.pointer_cast(%c32768, %c81920)
        : memref<64x64xf32, #hivm.address_space<ub>>
    annotation.mark %vec {hivm.multi_buffer = 2 : i32}
        : memref<64x64xf32, #hivm.address_space<ub>>
    %tcb = hivm.hir.pointer_cast(%c16384, %c65536)
        : memref<64x64xf32, #hivm.address_space<ub>>
    annotation.mark %tcb {hivm.multi_buffer = 2 : i32,
                          hivm.preload_local_buffer}
        : memref<64x64xf32, #hivm.address_space<ub>>
    scope.scope : () -> () {
      annotation.mark %tcb {effects = ["write", "read"],
          hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>}
          : memref<64x64xf32, #hivm.address_space<ub>>
      scope.return
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>,
       hivm.max_preload_num = 2 : i32, hivm.preload_num = 1 : i32, no_inline}
    %out = scope.scope : () -> memref<64x64xf32, #hivm.address_space<ub>> {
      %gm_flat = memref.collapse_shape %gm_in [[0, 1]]
          : memref<64x64xf32, strided<[64, 1]>, #hivm.address_space<gm>>
          into memref<4096xf32, strided<[1]>, #hivm.address_space<gm>>
      %vec_flat = memref.collapse_shape %vec [[0, 1]]
          : memref<64x64xf32, #hivm.address_space<ub>>
          into memref<4096xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%gm_flat : memref<4096xf32, strided<[1]>,
                                      #hivm.address_space<gm>>)
                   outs(%vec_flat : memref<4096xf32, #hivm.address_space<ub>>)
          eviction_policy = <EvictFirst> core_type = <VECTOR>
      %produced = hivm.hir.pointer_cast(%c49152)
          : memref<64x64xf32, #hivm.address_space<ub>>
      scope.return %produced : memref<64x64xf32, #hivm.address_space<ub>>
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>,
       hivm.max_preload_num = 2 : i32, hivm.preload_num = 0 : i32, no_inline}
    scf.yield %tcb, %out : memref<64x64xf32, #hivm.address_space<ub>>,
                           memref<64x64xf32, #hivm.address_space<ub>>
  } {hivm.cv_pipelined_loop}
  %tcb_flat = memref.collapse_shape %0#0 [[0, 1]]
      : memref<64x64xf32, #hivm.address_space<ub>>
      into memref<4096xf32, #hivm.address_space<ub>>
  %gm0_flat = memref.collapse_shape %gm_out0 [[0, 1]]
      : memref<64x64xf32, strided<[64, 1]>, #hivm.address_space<gm>>
      into memref<4096xf32, strided<[1]>, #hivm.address_space<gm>>
  hivm.hir.store ins(%tcb_flat : memref<4096xf32, #hivm.address_space<ub>>)
                outs(%gm0_flat : memref<4096xf32, strided<[1]>,
                                     #hivm.address_space<gm>>)
  %out_flat = memref.collapse_shape %0#1 [[0, 1]]
      : memref<64x64xf32, #hivm.address_space<ub>>
      into memref<4096xf32, #hivm.address_space<ub>>
  hivm.hir.store ins(%out_flat : memref<4096xf32, #hivm.address_space<ub>>)
                outs(%gm0_flat : memref<4096xf32, strided<[1]>,
                                     #hivm.address_space<gm>>)
  return
}

// The last drain tick skips stage 0. The final result must keep the view
// selected on the preceding tick, even though the buffer continues rotating.
// CHECK-LABEL: func.func @carry_preload_view(
// CHECK: %[[LOOP:.*]] = scf.for {{.*}} iter_args(%[[PREV:.*]] =
// CHECK: annotation.mark %[[ACTIVE:.*]] {hivm.preload_num = 0
// CHECK-NEXT: %[[NEXT:.*]] = scf.if %[[ACTIVE]]
// CHECK: %[[VIEW:.*]] = memref.expand_shape
// CHECK-NEXT: scf.yield %[[VIEW]]
// CHECK-NEXT: } else {
// CHECK-NEXT: scf.yield %[[PREV]]
// CHECK-NEXT: }
// CHECK-NEXT: scf.yield %[[NEXT]]
// CHECK: return %[[LOOP]]
func.func @carry_preload_view(%ub: index, %value: f32)
    -> memref<2x2xf32, #hivm.address_space<ub>> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %a = arith.constant 16384 : i64
  %b = arith.constant 49216 : i64
  %init = hivm.hir.pointer_cast(%a, %b) : memref<2x2xf32, #hivm.address_space<ub>>
  %out = scf.for %i = %c0 to %ub step %c1 iter_args(%prev = %init)
      -> memref<2x2xf32, #hivm.address_space<ub>> {
    %slots = hivm.hir.pointer_cast(%a, %b) : memref<4xf32, #hivm.address_space<ub>>
    annotation.mark %slots {hivm.multi_buffer = 2 : i32, hivm.preload_local_buffer}
        : memref<4xf32, #hivm.address_space<ub>>
    scope.scope : () -> () {
      memref.store %value, %slots[%c0] : memref<4xf32, #hivm.address_space<ub>>
      scope.return
    } {hivm.max_preload_num = 3 : i32, hivm.preload_num = 1 : i32, no_inline}
    %next = scope.scope : () -> memref<2x2xf32, #hivm.address_space<ub>> {
      %view = memref.expand_shape %slots [[0, 1]] output_shape [2, 2]
          : memref<4xf32, #hivm.address_space<ub>> into memref<2x2xf32, #hivm.address_space<ub>>
      scope.return %view : memref<2x2xf32, #hivm.address_space<ub>>
    } {hivm.max_preload_num = 3 : i32, hivm.preload_num = 0 : i32, no_inline}
    scf.yield %next : memref<2x2xf32, #hivm.address_space<ub>>
  } {hivm.cv_pipelined_loop}
  return %out : memref<2x2xf32, #hivm.address_space<ub>>
}
