// REQUIRES: hivmc
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-triton-kernel-compile=true --mlir-disable-threading --mlir-print-ir-after=hivm-align-atomic-store-src -o %t.o 2>&1 | FileCheck %s
// RUN: test -s %t.o
//
// An atomic store whose UB source is both misaligned and dynamically shaped.
// The alignment fix must not give memory planning an allocation it cannot
// size: planning requires static shapes and aborts with "Failed to obtain op
// buffer shape size which should be static" otherwise. Compiling this module
// to completion is the real assertion; the CHECKs pin down that the rewrite
// actually fired and that the allocation it introduced is static.
//
// CHECK-LABEL: func.func @atomic_store_dyn_unaligned(
// CHECK: %[[BUF:.*]] = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
// CHECK: %[[SRC:.*]] = memref.subview %[[BUF]][4]
// The clone keeps the root's static shape, so planning can size it, and the
// zero offset is what makes the result aligned.
// CHECK: %[[TMPROOT:.*]] = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
// CHECK: %[[TMP:.*]] = memref.subview %[[TMPROOT]][0]
// CHECK: hivm.hir.copy ins(%[[SRC]] : {{.*}}) outs(%[[TMP]]
// CHECK: hivm.hir.store ins(%[[TMP]]

module attributes {
  hivm.module_core_type = #hivm.module_core_type<AIV>
} {
  func.func @atomic_store_dyn_unaligned(
      %input: memref<64xf32, #hivm.address_space<gm>>,
      %output: memref<64xf32, #hivm.address_space<gm>>,
      %n: index,
      %gridX: i32, %gridY: i32, %gridZ: i32,
      %programIdX: i32, %programIdY: i32, %programIdZ: i32)
      attributes {
        global_kernel = "local",
        hivm.func_core_type = #hivm.func_core_type<AIV>,
        mix_mode = "aiv",
        parallel_mode = "simd"
      } {
    scope.scope : () -> () {
      %buffer = memref.alloc()
          : memref<64xf32, #hivm.address_space<ub>>
      annotation.mark %buffer {mem_unique}
          : memref<64xf32, #hivm.address_space<ub>>
      hivm.hir.load
          ins(%input : memref<64xf32, #hivm.address_space<gm>>)
          outs(%buffer : memref<64xf32, #hivm.address_space<ub>>)
          core_type = <VECTOR>
      hivm.hir.pipe_barrier[<PIPE_ALL>]
      // Offset 4 elements is 128 bit, not a multiple of 32 bytes for f32, so
      // the source is not provably aligned. The extent is dynamic, so the
      // temporary cannot simply take the source's shape.
      %src = memref.subview %buffer[4] [%n] [1]
          : memref<64xf32, #hivm.address_space<ub>>
         to memref<?xf32, strided<[1], offset: 4>, #hivm.address_space<ub>>
      %dst = memref.subview %output[4] [%n] [1]
          : memref<64xf32, #hivm.address_space<gm>>
         to memref<?xf32, strided<[1], offset: 4>, #hivm.address_space<gm>>
      hivm.hir.store
          ins(%src : memref<?xf32, strided<[1], offset: 4>, #hivm.address_space<ub>>)
          outs(%dst : memref<?xf32, strided<[1], offset: 4>, #hivm.address_space<gm>>)
          atomic = <add>
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
    return
  }
}
