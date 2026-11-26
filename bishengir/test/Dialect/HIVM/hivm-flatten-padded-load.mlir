// RUN: bishengir-opt %s -hivm-flatten-ops | FileCheck %s --check-prefix=FLAT
// RUN: bishengir-opt %s -hivm-flatten-ops -convert-hivm-to-std | FileCheck %s --check-prefix=DMA

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // FLAT-LABEL: func.func @keep_row_axis(
  // FLAT-NOT: memref.collapse_shape
  // FLAT: hivm.hir.load
  // FLAT-SAME: memref<?x1xf32, strided<[1, 1]>, #hivm.address_space<gm>>
  // FLAT-SAME: memref<?x64xf32, strided<[64, 1]>, #hivm.address_space<ub>>
  // DMA-LABEL: func.func @keep_row_axis(
  // DMA: call @load_gm_to_ubuf_2d_float(
  func.func @keep_row_axis(%src: memref<?x1xf32, strided<[1, 1]>, #hivm.address_space<gm>>,
                           %dst: memref<?x64xf32, strided<[64, 1]>, #hivm.address_space<ub>>) {
    %zero = arith.constant 0.0 : f32
    hivm.hir.load ins(%src : memref<?x1xf32, strided<[1, 1]>, #hivm.address_space<gm>>)
        outs(%dst : memref<?x64xf32, strided<[64, 1]>, #hivm.address_space<ub>>)
        pad_mode = <PadValue> pad_value = %zero : f32
    return
  }

  // FLAT-LABEL: func.func @collapse_outer_axes(
  // FLAT: %[[SRC:.*]] = memref.collapse_shape {{.*}} {{\[}}[0, 1], [2]]
  // FLAT: %[[DST:.*]] = memref.collapse_shape {{.*}} {{\[}}[0, 1], [2]]
  // FLAT: hivm.hir.load ins(%[[SRC]] : memref<8x3xf32, #hivm.address_space<gm>>) outs(%[[DST]] : memref<8x8xf32, #hivm.address_space<ub>>)
  // DMA-LABEL: func.func @collapse_outer_axes(
  // DMA: call @load_gm_to_ubuf_2d_float(
  func.func @collapse_outer_axes(%src: memref<2x4x3xf32, #hivm.address_space<gm>>,
                                  %dst: memref<2x4x8xf32, #hivm.address_space<ub>>) {
    %zero = arith.constant 0.0 : f32
    hivm.hir.load ins(%src : memref<2x4x3xf32, #hivm.address_space<gm>>)
        outs(%dst : memref<2x4x8xf32, #hivm.address_space<ub>>)
        pad_mode = <PadValue> pad_value = %zero : f32
    return
  }

  // FLAT-LABEL: func.func @unproven_dynamic_widths(
  // FLAT-NOT: memref.collapse_shape
  // FLAT: hivm.hir.load
  // DMA-LABEL: func.func @unproven_dynamic_widths(
  // DMA: call @load_gm_to_ubuf_2d_float(
  func.func @unproven_dynamic_widths(%src: memref<4x?xf32, #hivm.address_space<gm>>,
                                      %dst: memref<4x?xf32, #hivm.address_space<ub>>) {
    %zero = arith.constant 0.0 : f32
    hivm.hir.load ins(%src : memref<4x?xf32, #hivm.address_space<gm>>)
        outs(%dst : memref<4x?xf32, #hivm.address_space<ub>>)
        pad_mode = <PadValue> pad_value = %zero : f32
    return
  }

  // FLAT-LABEL: func.func @equal_dynamic_widths(
  // FLAT: memref.collapse_shape
  // FLAT: hivm.hir.load
  // FLAT-SAME: memref<?xf32, #hivm.address_space<gm>>
  // FLAT-SAME: memref<?xf32, #hivm.address_space<ub>>
  // DMA-LABEL: func.func @equal_dynamic_widths(
  // DMA: call @load_gm_to_ubuf_1d_float(
  func.func @equal_dynamic_widths(%width: index) {
    %src = memref.alloc(%width) : memref<4x?xf32, #hivm.address_space<gm>>
    %dst = memref.alloc(%width) : memref<4x?xf32, #hivm.address_space<ub>>
    %zero = arith.constant 0.0 : f32
    hivm.hir.load ins(%src : memref<4x?xf32, #hivm.address_space<gm>>)
        outs(%dst : memref<4x?xf32, #hivm.address_space<ub>>)
        pad_mode = <PadValue> pad_value = %zero : f32
    return
  }
}
