// RUN: bishengir-opt %s -hfusion-fold-unit-dims -cse -canonicalize \
// RUN:   -optimize-dps-op-with-yielded-insert-slice \
// RUN:   -one-shot-bufferize="bufferize-function-boundaries allow-unknown-ops" \
// RUN:   -cse -canonicalize | FileCheck %s --implicit-check-not=memref.alloc --implicit-check-not=memref.copy

// Unknown strides at the function boundary must survive dropping a unit axis.
// CHECK-LABEL: func.func @add_rows(
// CHECK-SAME: %[[LHS:[^: ]+]]: memref<1x?xf32, strided<[?, ?], offset: ?>>
// CHECK-SAME: %[[RHS:[^: ]+]]: memref<1x?xf32, strided<[?, ?], offset: ?>>
// CHECK-DAG: memref.subview %[[LHS]][0, 0] [1, %{{[^ ]+}}] [1, 1] : {{.*}} to memref<?xf32, strided<[?], offset: ?>>
// CHECK-DAG: memref.subview %[[RHS]][0, 0] [1, %{{[^ ]+}}] [1, 1] : {{.*}} to memref<?xf32, strided<[?], offset: ?>>
// CHECK: arith.addf {{.*}} : tensor<?xf32>
// CHECK: return
func.func @add_rows(%lhs: tensor<1x?xf32>, %rhs: tensor<1x?xf32>) -> tensor<1x?xf32> {
  %sum = arith.addf %lhs, %rhs : tensor<1x?xf32>
  return %sum : tensor<1x?xf32>
}

// Folding the insert should keep the destination view and only copy the
// insertion window.
// CHECK-LABEL: func.func @insert_into_strided_destination(
// CHECK-SAME: %[[SRC:[^: ]+]]: memref<2x1x2xf32, {{.*}}>, %[[DST:[^: ]+]]: memref<2x1x3xf32, strided<[?, ?, ?], offset: ?>>
// CHECK-DAG: %[[FLAT_DST:[^ ]+]] = memref.subview %[[DST]][0, 0, 0] [2, 1, 3] [1, 1, 1] : {{.*}} to memref<2x3xf32, strided<[?, ?], offset: ?>>
// CHECK-DAG: %[[FLAT_SRC:[^ ]+]] = memref.subview %[[SRC]][0, 0, 0] [2, 1, 2] [1, 1, 1] : {{.*}} to memref<2x2xf32, {{.*}}>
// CHECK: %[[WINDOW:[^ ]+]] = memref.subview %[[FLAT_DST]][0, 0] [2, 2] [1, 1]
// CHECK-NEXT: memref.copy %[[FLAT_SRC]], %[[WINDOW]]
// CHECK-NEXT: memref.load %[[FLAT_DST]]
// CHECK-NEXT: return
func.func @insert_into_strided_destination(
    %src: tensor<2x1x2xf32>,
    %dst: memref<2x1x3xf32, strided<[?, ?, ?], offset: ?>>) -> f32 {
  %tensor = bufferization.to_tensor %dst restrict writable
    : memref<2x1x3xf32, strided<[?, ?, ?], offset: ?>>
  %updated = tensor.insert_slice %src into %tensor[0, 0, 0] [2, 1, 2] [1, 1, 1]
    : tensor<2x1x2xf32> into tensor<2x1x3xf32>
  %view = tensor.collapse_shape %updated [[0], [1, 2]]
    : tensor<2x1x3xf32> into tensor<2x3xf32>
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %elem = tensor.extract %view[%c1, %c2] : tensor<2x3xf32>
  return %elem : f32
}

// Keep the original window and drop the unit axis in its result.
// CHECK-LABEL: func.func @extract_strided_tile(
// CHECK-SAME: %[[BASE:[^: ]+]]: memref<4x1x6xf32, strided<[?, ?, ?], offset: ?>>, %[[ROW:[^: ]+]]: index, %[[COL:[^: ]+]]: index
// CHECK: %[[TILE:[^ ]+]] = memref.subview %[[BASE]][%[[ROW]], 0, %[[COL]]] [2, 1, 3] [1, 1, 1] : {{.*}} to memref<2x3xf32, strided<[?, ?], offset: ?>>
// CHECK-NEXT: memref.load %[[TILE]]
func.func @extract_strided_tile(
    %src: memref<4x1x6xf32, strided<[?, ?, ?], offset: ?>>,
    %row: index, %col: index, %i: index, %j: index) -> f32 {
  %tensor = bufferization.to_tensor %src restrict
    : memref<4x1x6xf32, strided<[?, ?, ?], offset: ?>>
  %tile = tensor.extract_slice %tensor[%row, 0, %col] [2, 1, 3] [1, 1, 1]
    : tensor<4x1x6xf32> to tensor<2x1x3xf32>
  %flat = tensor.collapse_shape %tile [[0], [1, 2]]
    : tensor<2x1x3xf32> into tensor<2x3xf32>
  %elem = tensor.extract %flat[%i, %j] : tensor<2x3xf32>
  return %elem : f32
}

// The folded view keeps both varying strides and the runtime offset.
// CHECK-LABEL: func.func @collapse_strided_tensor(
// CHECK-SAME: %[[BASE:[^: ]+]]: memref<2x1x3xf32, strided<[?, ?, ?], offset: ?>>
// CHECK: %[[FLAT:[^ ]+]] = memref.subview %[[BASE]][0, 0, 0] [2, 1, 3] [1, 1, 1] : {{.*}} to memref<2x3xf32, strided<[?, ?], offset: ?>>
// CHECK-NEXT: memref.load %[[FLAT]]
func.func @collapse_strided_tensor(
    %src: memref<2x1x3xf32, strided<[?, ?, ?], offset: ?>>,
    %i: index, %j: index) -> f32 {
  %tensor = bufferization.to_tensor %src restrict
    : memref<2x1x3xf32, strided<[?, ?, ?], offset: ?>>
  %flat = tensor.collapse_shape %tensor [[0], [1, 2]]
    : tensor<2x1x3xf32> into tensor<2x3xf32>
  %elem = tensor.extract %flat[%i, %j] : tensor<2x3xf32>
  return %elem : f32
}

// The fill should write directly into the insertion window at the folded rank.
// CHECK-LABEL: func.func @produce_into_folded_window(
// CHECK-SAME: %[[DST:[^: ]+]]: memref<2x1x3xf32, {{.*}}>, %[[VALUE:[^: ]+]]: f32
// CHECK: %[[FLAT:[^ ]+]] = memref.subview %[[DST]][0, 0, 0] [2, 1, 3] [1, 1, 1]
// CHECK: %[[WINDOW:[^ ]+]] = memref.subview %[[FLAT]][0, 0] [2, 2] [1, 1]
// CHECK-NEXT: linalg.fill ins(%[[VALUE]] : f32) outs(%[[WINDOW]] : memref<2x2xf32,
// CHECK-NEXT: return %[[FLAT]]
func.func @produce_into_folded_window(%dst: tensor<2x1x3xf32>, %value: f32)
    -> tensor<2x3xf32> {
  %init = tensor.empty() : tensor<2x1x2xf32>
  %tile = linalg.fill ins(%value : f32) outs(%init : tensor<2x1x2xf32>)
    -> tensor<2x1x2xf32>
  %insert = tensor.insert_slice %tile into %dst[0, 0, 0] [2, 1, 2] [1, 1, 1]
    : tensor<2x1x2xf32> into tensor<2x1x3xf32>
  %flat = tensor.collapse_shape %insert [[0], [1, 2]]
    : tensor<2x1x3xf32> into tensor<2x3xf32>
  return %flat : tensor<2x3xf32>
}

// The original and rank-reduced windows may coexist without copying the tile.
// CHECK-LABEL: func.func @extract_strided_tile_mixed_ranks(
// CHECK-SAME: %[[BASE:[^: ]+]]: memref<4x1x6xf32, strided<[?, ?, ?], offset: ?>>, %[[ROW:[^: ]+]]: index, %[[COL:[^: ]+]]: index
// CHECK-DAG: %[[TILE:[^ ]+]] = memref.subview %[[BASE]][%[[ROW]], 0, %[[COL]]] [2, 1, 3] [1, 1, 1] : {{.*}} to memref<2x1x3xf32, strided<[?, ?, ?], offset: ?>>
// CHECK-DAG: %[[FLAT:[^ ]+]] = memref.subview %[[BASE]][%[[ROW]], 0, %[[COL]]] [2, 1, 3] [1, 1, 1] : {{.*}} to memref<2x3xf32, strided<[?, ?], offset: ?>>
// CHECK-DAG: memref.load %[[TILE]]
// CHECK-DAG: memref.load %[[FLAT]]
// CHECK: arith.addf
func.func @extract_strided_tile_mixed_ranks(
    %src: memref<4x1x6xf32, strided<[?, ?, ?], offset: ?>>,
    %row: index, %col: index, %i: index, %j: index) -> f32 {
  %c0 = arith.constant 0 : index
  %tensor = bufferization.to_tensor %src restrict
    : memref<4x1x6xf32, strided<[?, ?, ?], offset: ?>>
  %tile = tensor.extract_slice %tensor[%row, 0, %col] [2, 1, 3] [1, 1, 1]
    : tensor<4x1x6xf32> to tensor<2x1x3xf32>
  %flat = tensor.collapse_shape %tile [[0], [1, 2]]
    : tensor<2x1x3xf32> into tensor<2x3xf32>
  %a = tensor.extract %tile[%i, %c0, %j] : tensor<2x1x3xf32>
  %b = tensor.extract %flat[%i, %j] : tensor<2x3xf32>
  %sum = arith.addf %a, %b : f32
  return %sum : f32
}

// A standalone argument collapse can also be expressed as a full-window view.
// CHECK-LABEL: func.func @collapse_tensor_argument(
// CHECK-SAME: %[[BASE:[^: ]+]]: memref<2x1x3xf32, strided<[?, ?, ?], offset: ?>>
// CHECK: %[[FLAT:[^ ]+]] = memref.subview %[[BASE]][0, 0, 0] [2, 1, 3] [1, 1, 1] : {{.*}} to memref<2x3xf32, strided<[?, ?], offset: ?>>
// CHECK-NEXT: memref.load %[[FLAT]]
func.func @collapse_tensor_argument(%src: tensor<2x1x3xf32>,
                                    %i: index, %j: index) -> f32 {
  %flat = tensor.collapse_shape %src [[0], [1, 2]]
    : tensor<2x1x3xf32> into tensor<2x3xf32>
  %elem = tensor.extract %flat[%i, %j] : tensor<2x3xf32>
  return %elem : f32
}

// A scalar update of a folded loop argument can write directly to its view.
// CHECK-LABEL: func.func @update_strided_loop_argument(
// CHECK-SAME: %[[BASE:[^: ]+]]: memref<2x1x3xf32, strided<[?, ?, ?], offset: ?>>, %[[N:[^: ]+]]: index, %[[X:[^: ]+]]: f32
// CHECK: %[[FLAT:[^ ]+]] = memref.subview %[[BASE]][0, 0, 0] [2, 1, 3] [1, 1, 1] : {{.*}} to memref<2x3xf32, strided<[?, ?], offset: ?>>
// CHECK: scf.for %[[I:[^ ]+]] = {{.*}} to %[[N]]
// CHECK-NEXT: memref.store %[[X]], %[[FLAT]][%[[I]], %{{[^ ]+}}] : memref<2x3xf32, strided<[?, ?], offset: ?>>
// CHECK: memref.load
func.func @update_strided_loop_argument(
    %src: memref<2x1x3xf32, strided<[?, ?, ?], offset: ?>>,
    %n: index, %x: f32) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %tensor = bufferization.to_tensor %src restrict writable
    : memref<2x1x3xf32, strided<[?, ?, ?], offset: ?>>
  %result = scf.for %i = %c0 to %n step %c1 iter_args(%arg = %tensor)
      -> tensor<2x1x3xf32> {
    %updated = tensor.insert %x into %arg[%i, %c0, %c1] : tensor<2x1x3xf32>
    scf.yield %updated : tensor<2x1x3xf32>
  }
  %elem = tensor.extract %result[%c0, %c0, %c1] : tensor<2x1x3xf32>
  return %elem : f32
}
