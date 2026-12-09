// RUN: bishengir-opt %s -hfusion-fold-unit-dims -expand-strided-metadata -canonicalize | FileCheck %s

// An all-unit collapse retains the stride of its first axis.
// CHECK-LABEL: func.func @collapse_all_unit(
// CHECK-SAME: %{{[^:]+}}: memref<?xi32>, %[[OUTER:[^:]+]]: index,
// CHECK: return %[[OUTER]] : index
func.func @collapse_all_unit(%base: memref<?xi32>, %outer: index, %inner: index) -> index {
  %view = memref.reinterpret_cast %base to offset: [0], sizes: [1, 1], strides: [%outer, %inner]
      : memref<?xi32> to memref<1x1xi32, strided<[?, ?]>>
  %flat = memref.collapse_shape %view [[0, 1]]
      : memref<1x1xi32, strided<[?, ?]>> into memref<1xi32, strided<[?]>>
  %b, %o, %size, %stride = memref.extract_strided_metadata %flat
      : memref<1xi32, strided<[?]>> -> memref<i32>, index, index, index
  return %stride : index
}

// A caller may observe the singleton stride independently of its neighbors.
// CHECK-LABEL: func.func @observe_singleton_stride(
// CHECK-SAME: %{{[^:]+}}: memref<?xi32>, %[[A:[^:]+]]: index, %[[B:[^:]+]]: index, %[[C:[^:]+]]: index
// CHECK: return %[[A]], %[[B]], %[[C]] : index, index, index
func.func @observe_singleton_stride(%base: memref<?xi32>, %a: index, %b: index, %c: index) -> (index, index, index) {
  %view = memref.reinterpret_cast %base to offset: [0], sizes: [2, 1, 4], strides: [%a, %b, %c]
      : memref<?xi32> to memref<2x1x4xi32, strided<[?, ?, ?]>>
  %buf, %off, %sizes:3, %strides:3 = memref.extract_strided_metadata %view
      : memref<2x1x4xi32, strided<[?, ?, ?]>> -> memref<i32>, index, index, index, index, index, index, index
  return %strides#0, %strides#1, %strides#2 : index, index, index
}
