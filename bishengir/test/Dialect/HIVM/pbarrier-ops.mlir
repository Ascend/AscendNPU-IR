// RUN: bishengir-opt %s | bishengir-opt | FileCheck %s

// CHECK-LABEL: func.func @pbarrier_round_trip
func.func @pbarrier_round_trip(%buf: memref<?xi8>, %n: index, %idx: index,
                               %dyn: i32) -> i1 {
  // CHECK: hivm.hir.create_pbarriers from %{{.*}}, %{{.*}} : from memref<?xi8> to memref<?xi32, strided<[32]>>
  %bars = hivm.hir.create_pbarriers from %buf, %n
            : from memref<?xi8> to memref<?xi32, strided<[32]>>

  // CHECK: hivm.hir.pbarrier_arrive %{{.*}}[%{{.*}}] : memref<?xi32, strided<[32]>>
  hivm.hir.pbarrier_arrive %bars[%idx] : memref<?xi32, strided<[32]>>

  // A static threshold folds to an immediate.
  // CHECK: hivm.hir.pbarrier_wait %{{.*}}[%{{.*}}], threshold = 16 : memref<?xi32, strided<[32]>>
  hivm.hir.pbarrier_wait %bars[%idx], threshold = 16
            : memref<?xi32, strided<[32]>>

  // A dynamic threshold covers the MoE case, where the arrival count per
  // expert is only known at run time.
  // CHECK: hivm.hir.pbarrier_wait %{{.*}}[%{{.*}}], threshold = %{{.*}} : memref<?xi32, strided<[32]>>
  hivm.hir.pbarrier_wait %bars[%idx], threshold = %dyn
            : memref<?xi32, strided<[32]>>

  // CHECK: hivm.hir.pbarrier_try_wait %{{.*}}[%{{.*}}], threshold = 16 : memref<?xi32, strided<[32]>> -> i1
  %ready = hivm.hir.pbarrier_try_wait %bars[%idx], threshold = 16
            : memref<?xi32, strided<[32]>> -> i1

  return %ready : i1
}
