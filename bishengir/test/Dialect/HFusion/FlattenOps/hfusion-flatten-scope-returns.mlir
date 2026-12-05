// RUN: bishengir-opt %s --hfusion-flatten-ops="flatten-mode=tidy register-based=true" | FileCheck %s
// RUN: bishengir-opt %s --hfusion-flatten-ops="flatten-mode=tidy register-based=true use-preorder-walk-traversal=false" | FileCheck %s

// The scope returns the old value with its original rank. An independent
// copy in the same scope can still flatten.
// CHECK-LABEL: func.func @return_old_value
// CHECK: %[[SCOPE:.*]] = scope.scope : () -> tensor<4x1xi32>
// CHECK: memref.copy {{.*}} : memref<6xi32> to memref<6xi32>
// CHECK: %[[OLD:.*]] = bufferization.to_tensor {{.*}} : memref<4x1xi32>
// CHECK: scope.return %[[OLD]] : tensor<4x1xi32>
// CHECK: tensor.collapse_shape %[[SCOPE]] {{.*}} : tensor<4x1xi32> into tensor<4xi32>
func.func @return_old_value(%src: memref<4x1xi32>, %work: memref<2x3xi32>,
                            %dst: memref<2x3xi32>) -> tensor<4xi32> {
  %res = scope.scope : () -> tensor<4x1xi32> {
    %alloc = memref.alloc() : memref<4x1xi32>
    memref.copy %src, %alloc : memref<4x1xi32> to memref<4x1xi32>
    memref.copy %work, %dst : memref<2x3xi32> to memref<2x3xi32>
    %old = bufferization.to_tensor %alloc restrict writable : memref<4x1xi32>
    scope.return %old : tensor<4x1xi32>
  } {hivm.allow_flatten}
  %flat = tensor.collapse_shape %res [[0, 1]] : tensor<4x1xi32> into tensor<4xi32>
  return %flat : tensor<4xi32>
}

// Indexed users need the scope result's dimensions even when they are
// the only consumers and the size is first computed inside the scope.
// CHECK-LABEL: func.func @read_dynamic_results
// CHECK: %[[SCOPE:.*]]:3 = scope.scope : () -> (index, tensor<?x4xi32>, memref<?x4xi32>)
// CHECK: scope.return {{.*}} : index, tensor<?x4xi32>, memref<?x4xi32>
// CHECK: tensor.extract %[[SCOPE]]#1[{{.*}}] : tensor<?x4xi32>
// CHECK: memref.load %[[SCOPE]]#2[{{.*}}] : memref<?x4xi32>
func.func @read_dynamic_results(%i: index, %j: index) -> (i32, i32, index) {
  %size, %t, %m = scope.scope : () -> (index, tensor<?x4xi32>, memref<?x4xi32>) {
    %n = arith.addi %i, %j : index
    %tensor = tensor.empty(%n) : tensor<?x4xi32>
    %memref = memref.alloc(%n) : memref<?x4xi32>
    scope.return %n, %tensor, %memref : index, tensor<?x4xi32>, memref<?x4xi32>
  } {hivm.allow_flatten}
  %a = tensor.extract %t[%i, %j] : tensor<?x4xi32>
  %b = memref.load %m[%i, %j] : memref<?x4xi32>
  return %a, %b, %size : i32, i32, index
}

#tile_layout = affine_map<(d0, d1) -> (d0 * 8 + d1)>

// The sources flatten, but the rebuilt slices retain their exact result types.
// CHECK-LABEL: func.func @return_slices
// CHECK-DAG: %[[M:.*]] = memref.collapse_shape {{.*}} into memref<2x8xi32>
// CHECK-DAG: %[[T:.*]] = tensor.collapse_shape {{.*}} into tensor<2x4xi32>
// CHECK: scope.scope : () -> (memref<2x4xi32, #[[LAYOUT:[a-zA-Z0-9_]+]]>, tensor<2x4xi32, "enc">)
// CHECK: %[[V:.*]] = memref.subview %[[M]]{{.*}} to memref<2x4xi32, #[[LAYOUT]]>
// CHECK: %[[S:.*]] = tensor.extract_slice %[[T]]{{.*}} to tensor<2x4xi32, "enc">
// CHECK: scope.return %[[V]], %[[S]] : memref<2x4xi32, #[[LAYOUT]]>, tensor<2x4xi32, "enc">
func.func @return_slices(%src: memref<1x1x2x8xi32>, %t: tensor<1x1x2x4xi32, "enc">)
    -> (memref<2x4xi32, #tile_layout>, tensor<2x4xi32, "enc">) {
  %a, %b = scope.scope : () -> (memref<2x4xi32, #tile_layout>, tensor<2x4xi32, "enc">) {
    %v = memref.subview %src[0, 0, 0, 0][1, 1, 2, 4][1, 1, 1, 1] : memref<1x1x2x8xi32> to memref<2x4xi32, #tile_layout>
    %s = tensor.extract_slice %t[0, 0, 0, 0][1, 1, 2, 4][1, 1, 1, 1] : tensor<1x1x2x4xi32, "enc"> to tensor<2x4xi32, "enc">
    scope.return %v, %s : memref<2x4xi32, #tile_layout>, tensor<2x4xi32, "enc">
  } {hivm.allow_flatten}
  return %a, %b : memref<2x4xi32, #tile_layout>, tensor<2x4xi32, "enc">
}

// Re-inferring the pad from its dynamic high value would lose the declared 8.
// CHECK-LABEL: func.func @return_static_pad
// CHECK: %[[SCOPE:.*]] = scope.scope : () -> tensor<8x4xi32>
// CHECK: scope.return {{.*}} : tensor<8x4xi32>
// CHECK: return %[[SCOPE]] : tensor<8x4xi32>
func.func @return_static_pad(%src: tensor<?x4xi32>, %high: index) -> tensor<8x4xi32> {
  %r = scope.scope : () -> tensor<8x4xi32> {
    %p = tensor.pad %src low[0, 0] high[%high, 0] {
    ^bb0(%i: index, %j: index):
      %zero = arith.constant 0 : i32
      tensor.yield %zero : i32
    } : tensor<?x4xi32> to tensor<8x4xi32>
    scope.return %p : tensor<8x4xi32>
  } {hivm.allow_flatten}
  return %r : tensor<8x4xi32>
}
