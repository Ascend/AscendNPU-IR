// RUN: bishengir-opt %s -create-preload -verify-each | FileCheck %s

#extent = affine_map<()[s0, s1] -> (s0 - s1)>
func.func private @write(memref<?xf32>)
func.func private @read(memref<?xf32>)

// The returned view uses the active tile's index in the producer and the
// preceding tile's index in the consumer.
// CHECK-LABEL: func.func @return_partial_tile(
// CHECK-SAME: %[[BUFFER:[^:]+]]: memref<?xf32>, %[[LIMIT:[^:]+]]: index
// CHECK: scf.for %[[IV:.*]] =
// CHECK: %[[PREV:.*]] = arith.subi %[[IV]],
// CHECK: %[[PRODUCER_SIZE:.*]] = affine.apply {{.*}}[%[[LIMIT]], %[[IV]]]
// CHECK: %[[PRODUCER_VIEW:.*]] = memref.subview %[[BUFFER]][0] [%[[PRODUCER_SIZE]]] [1]
// CHECK: call @write(%[[PRODUCER_VIEW]])
// CHECK: %[[CONSUMER_SIZE:.*]] = affine.apply {{.*}}[%[[LIMIT]], %[[PREV]]]
// CHECK: %[[CONSUMER_VIEW:.*]] = memref.subview %[[BUFFER]][0] [%[[CONSUMER_SIZE]]] [1]
// CHECK: call @read(%[[CONSUMER_VIEW]])
func.func @return_partial_tile(%buffer: memref<?xf32>, %limit: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  scf.for %iv = %c0 to %limit step %c1 {
    %tile = scope.scope : () -> memref<?xf32> {
      %size = affine.apply #extent()[%limit, %iv]
      %view = memref.subview %buffer[0] [%size] [1]
        : memref<?xf32> to memref<?xf32>
      func.call @write(%view) : (memref<?xf32>) -> ()
      scope.return %view : memref<?xf32>
    } {no_inline, hivm.preload_num = 1 : i32, hivm.max_preload_num = 2 : i32}
    scope.scope : () -> () {
      func.call @read(%tile) : (memref<?xf32>) -> ()
      scope.return
    } {no_inline, hivm.preload_num = 0 : i32, hivm.max_preload_num = 2 : i32}
  }
  return
}

!flat = memref<1xf32, strided<[1], offset: ?>>
!tile = memref<1x1xf32, strided<[1, 1], offset: ?>>
func.func private @write_tile(!tile)
func.func private @read_tile(!flat)

// Rebuild views at iv, iv - 1 and iv - 2 without following the nested
// return back into the erased producer. The final stage also yields its IV.
// CHECK-LABEL: func.func @chained_views(
// CHECK-SAME: %[[BUFFER:[^:]+]]: memref<?xf32>
// CHECK-DAG: %[[TWO:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : index
// CHECK: scf.for %[[IV:[^ ]+]] =
// CHECK-SAME: iter_args(%[[LAST:[^ ]+]] =
// CHECK: %[[PREV:.*]] = arith.subi %[[IV]], %[[ONE]]
// CHECK: %[[PREV2:.*]] = arith.subi %[[IV]], %[[TWO]]
// CHECK: %[[TILE:.*]] = memref.subview %[[BUFFER]][%[[IV]]] [1] [1]
// CHECK: %[[EXPANDED:.*]] = memref.expand_shape %[[TILE]]
// CHECK: call @write_tile(%[[EXPANDED]])
// CHECK-DAG: %[[FIRST:.*]] = memref.subview %[[BUFFER]][%[[PREV]]] [1] [1]
// CHECK-DAG: %[[SECOND:.*]] = memref.subview %[[BUFFER]][%[[PREV2]]] [1] [1]
// CHECK: %[[VIEW:.*]] = memref.expand_shape %[[FIRST]]
// CHECK: %[[FWD:.*]] = scope.scope
// CHECK: scope.return %[[VIEW]]
// CHECK: %[[COLLAPSED:.*]] = memref.collapse_shape %[[FWD]]
// CHECK: call @read_tile(%[[COLLAPSED]])
// CHECK: call @read_tile(%[[SECOND]])
// CHECK: scf.yield %[[PREV2]] : index
// CHECK: scf.yield %[[LAST]] : index
func.func @chained_views(%buffer: memref<?xf32>, %limit: index) -> index {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %last = scf.for %iv = %c0 to %limit step %c1 iter_args(%prev = %c0) -> (index) {
    %expanded = scope.scope : () -> !tile {
      %slice = memref.subview %buffer[%iv] [1] [1] : memref<?xf32> to !flat
      %view = memref.expand_shape %slice [[0, 1]] output_shape [1, 1] : !flat into !tile
      func.call @write_tile(%view) : (!tile) -> ()
      scope.return %view : !tile
    } {no_inline, hivm.preload_num = 2 : i32, hivm.max_preload_num = 3 : i32}
    %collapsed = scope.scope : () -> !flat {
      %forwarded = scope.scope : () -> !tile {
        scope.return %expanded : !tile
      } {no_inline}
      %view = memref.collapse_shape %forwarded [[0, 1]] : !tile into !flat
      func.call @read_tile(%view) : (!flat) -> ()
      scope.return %view : !flat
    } {no_inline, hivm.preload_num = 1 : i32, hivm.max_preload_num = 3 : i32}
    %current = scope.scope : () -> index {
      func.call @read_tile(%collapsed) : (!flat) -> ()
      scope.return %iv : index
    } {no_inline, hivm.preload_num = 0 : i32, hivm.max_preload_num = 3 : i32}
    scf.yield %current : index
  }
  return %last : index
}
