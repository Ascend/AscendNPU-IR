// RUN: bishengir-opt %s -tile-cube-vector-loop="tile-mix-cube-loop=2" -split-input-file | FileCheck %s --check-prefix=CHECK-L1
// RUN: bishengir-opt %s -tile-cube-vector-loop="adaptive-tile-mix-loop=true" -split-input-file | FileCheck %s --check-prefix=CHECK-AUTO
// RUN: bishengir-opt %s -tile-cube-vector-loop="adaptive-tile-mix-loop=true" -split-input-file | FileCheck %s --check-prefix=CHECK-UB
// RUN: bishengir-opt %s -tile-cube-vector-loop="adaptive-tile-mix-loop=true" -split-input-file | FileCheck %s --check-prefix=CHECK-DYN-AUTO
// RUN: bishengir-opt %s -tile-cube-vector-loop="tile-mix-cube-loop=2" -split-input-file | FileCheck %s --check-prefix=CHECK-L5
// RUN: bishengir-opt %s -tile-cube-vector-loop="tile-mix-cube-loop=2" -split-input-file 2>/dev/null | FileCheck %s --check-prefix=CHECK-DYN



module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"L1_SIZE", 131072 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>>>} {
// L1 case: fixpipe dst (524288 bits) fits L0C (1048576), but the
// untiled body's L1 usage (32768 + 131072 = 163840 bits) exceeds
// L1_SIZE 131072. Default (adaptive off) keeps the legacy behavior
// (no split); with --adaptive-tile-mix-loop the pass tiles at trip 2,
// where L1 usage becomes 98304 <= 131072.
  func.func @test_l1_overflow(%lb: index, %ub: index, %gm_b: memref<?xf16>, %gm_offset: index, %gm_a: memref<?xf16>, %gm_c: memref<64x256xf32, strided<[256, 1], offset: ?>>) -> (memref<256x32xf16, strided<[?, ?], offset: ?>>) {
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    %c64 = arith.constant 64 : index
    %c32 = arith.constant 32 : index
    %true = arith.constant true

    %gm_a_tile = memref.reinterpret_cast %gm_a to offset: [%gm_offset], sizes: [64, 32], strides: [32, 1] : memref<?xf16> to memref<64x32xf16, strided<[32, 1], offset: ?>>
    %a = memref.alloc() : memref<64x32xf16>
    hivm.hir.load ins(%gm_a_tile : memref<64x32xf16, strided<[32, 1], offset: ?>>) outs(%a : memref<64x32xf16>) init_out_buffer = false
    %tensor_a = bufferization.to_tensor %a restrict writable : memref<64x32xf16>

    %gm_b_tile = memref.reinterpret_cast %gm_b to offset: [%gm_offset], sizes: [256, 32], strides: [32, 1] : memref<?xf16> to memref<256x32xf16, strided<[32, 1], offset: ?>>
    %gm_b_tile_cast = memref.cast %gm_b_tile : memref<256x32xf16, strided<[32, 1], offset: ?>> to memref<256x32xf16, strided<[?, ?], offset: ?>>

    %res = scf.for %arg0 = %lb to %ub step %c1 iter_args(%arg1 = %gm_b_tile_cast) -> (memref<256x32xf16, strided<[?, ?], offset: ?>>) {
      // CHECK-L1: scf.for
      // CHECK-L1-NOT: scf.for
      // CHECK-L1: test_ub_overflow
      // CHECK-AUTO: scf.for
      // CHECK-AUTO-NOT: hivm.hir.load
      // CHECK-AUTO: scf.for
      // CHECK-AUTO: hivm.hir.load
      %b = memref.alloc() : memref<256x32xf16>
      hivm.hir.load ins(%arg1 : memref<256x32xf16, strided<[?, ?], offset: ?>>) outs(%b : memref<256x32xf16>) init_out_buffer = false
      %tensor_b = bufferization.to_tensor %b restrict writable : memref<256x32xf16>

      %c = tensor.empty() : tensor<64x256xf32>
      %mmad_out = hivm.hir.mmadL1 {b_transpose} ins(%tensor_a, %tensor_b, %true, %c64, %c32, %c256 : tensor<64x32xf16>, tensor<256x32xf16>, i1, index, index, index) outs(%c : tensor<64x256xf32>) -> tensor<64x256xf32>
      hivm.hir.fixpipe {enable_nz2nd} ins(%mmad_out : tensor<64x256xf32>) outs(%gm_c : memref<64x256xf32, strided<[256, 1], offset: ?>>)

      %advance_b = memref.reinterpret_cast %gm_b to offset: [%gm_offset], sizes: [256, 32], strides: [32, 1] : memref<?xf16> to memref<256x32xf16, strided<[32, 1], offset: ?>>
      %advance_b_cast = memref.cast %advance_b : memref<256x32xf16, strided<[32, 1], offset: ?>> to memref<256x32xf16, strided<[?, ?], offset: ?>>
      scf.yield %advance_b_cast : memref<256x32xf16, strided<[?, ?], offset: ?>>
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}

    return %res : memref<256x32xf16, strided<[?, ?], offset: ?>>
  }
}




// -----

module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>>>} {
// UB case: load (128x256xf32) plus cast (128x256xf16) exceed
// UB_SIZE 1048576 at trip 1; adaptive selection must tile.
  func.func @test_ub_overflow(%lb: index, %ub: index, %gm_offset: index, %gm_src: tensor<4x128x256xf32>, %gm_dst: memref<4x128x256xf16>) -> (tensor<128xf32>) {
    %c1 = arith.constant 1 : index
    %accum = tensor.empty() : tensor<128xf32>
    %res = scf.for %arg0 = %lb to %ub step %c1 iter_args(%arg1 = %accum) -> (tensor<128xf32>) {
      // CHECK-UB-LABEL: @test_ub_overflow
      // CHECK-UB: scf.for
      // CHECK-UB-NOT: hivm.hir.load
      // CHECK-UB: scf.for
      // CHECK-UB: hivm.hir.load
      %empty = tensor.empty() : tensor<128x256xf32>
      %extracted_slice = tensor.extract_slice %gm_src[%gm_offset, 0, 0] [1, 128, 256] [1, 1, 1] : tensor<4x128x256xf32> to tensor<128x256xf32>
      %load = hivm.hir.load ins(%extracted_slice : tensor<128x256xf32>) outs(%empty : tensor<128x256xf32>) init_out_buffer = false -> tensor<128x256xf32>
      %empty1 = tensor.empty() : tensor<128x1xf32>
      %reduced = hivm.hir.vreduce <max> ins(%load : tensor<128x256xf32>) outs(%empty1 : tensor<128x1xf32>) reduce_dims = [1] -> tensor<128x1xf32>
      %collapsed = tensor.collapse_shape %reduced [[0, 1]] : tensor<128x1xf32> into tensor<128xf32>
      %empty2 = tensor.empty() : tensor<128x256xf16>
      %cast = hivm.hir.vcast ins(%load : tensor<128x256xf32>) outs(%empty2 : tensor<128x256xf16>) -> tensor<128x256xf16>
      %subview = memref.subview %gm_dst[%gm_offset, 0, 0] [1, 128, 256] [1, 1, 1] : memref<4x128x256xf16> to memref<1x128x256xf16, strided<[32768, 256, 1], offset: ?>>
      %collapse_shape = memref.collapse_shape %subview [[0, 1], [2]] : memref<1x128x256xf16, strided<[32768, 256, 1], offset: ?>> into memref<128x256xf16, strided<[256, 1], offset: ?>>
      hivm.hir.store ins(%cast : tensor<128x256xf16>) outs(%collapse_shape : memref<128x256xf16, strided<[256, 1], offset: ?>>)
      scf.yield %collapsed : tensor<128xf32>
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    return %res : tensor<128xf32>
  }
}



// -----

module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"L1_SIZE", 131072 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>>>} {
// L5: a non-constant MmadL1 accumulate flag (function argument i1)
// disables subtiling; correctness takes priority over capacity.
  func.func @test_accumulate_skip(%lb: index, %ub: index, %gm_b: memref<?xf16>, %gm_offset: index, %gm_a: memref<?xf16>, %gm_c: memref<64x256xf32, strided<[256, 1], offset: ?>>, %acc: i1) -> (memref<256x32xf16, strided<[?, ?], offset: ?>>) {
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    %c64 = arith.constant 64 : index
    %c32 = arith.constant 32 : index

    %gm_a_tile = memref.reinterpret_cast %gm_a to offset: [%gm_offset], sizes: [64, 32], strides: [32, 1] : memref<?xf16> to memref<64x32xf16, strided<[32, 1], offset: ?>>
    %a = memref.alloc() : memref<64x32xf16>
    hivm.hir.load ins(%gm_a_tile : memref<64x32xf16, strided<[32, 1], offset: ?>>) outs(%a : memref<64x32xf16>) init_out_buffer = false
    %tensor_a = bufferization.to_tensor %a restrict writable : memref<64x32xf16>

    %gm_b_tile = memref.reinterpret_cast %gm_b to offset: [%gm_offset], sizes: [256, 32], strides: [32, 1] : memref<?xf16> to memref<256x32xf16, strided<[32, 1], offset: ?>>
    %gm_b_tile_cast = memref.cast %gm_b_tile : memref<256x32xf16, strided<[32, 1], offset: ?>> to memref<256x32xf16, strided<[?, ?], offset: ?>>

    %res = scf.for %arg0 = %lb to %ub step %c1 iter_args(%arg1 = %gm_b_tile_cast) -> (memref<256x32xf16, strided<[?, ?], offset: ?>>) {
      // CHECK-L5-LABEL: @test_accumulate_skip
      // CHECK-L5: scf.for
      // CHECK-L5-NOT: scf.for
      // CHECK-L5: test_dynamic_dst
      %b = memref.alloc() : memref<256x32xf16>
      hivm.hir.load ins(%arg1 : memref<256x32xf16, strided<[?, ?], offset: ?>>) outs(%b : memref<256x32xf16>) init_out_buffer = false
      %tensor_b = bufferization.to_tensor %b restrict writable : memref<256x32xf16>

      %c = tensor.empty() : tensor<64x256xf32>
      %mmad_out = hivm.hir.mmadL1 {b_transpose} ins(%tensor_a, %tensor_b, %acc, %c64, %c32, %c256 : tensor<64x32xf16>, tensor<256x32xf16>, i1, index, index, index) outs(%c : tensor<64x256xf32>) -> tensor<64x256xf32>
      hivm.hir.fixpipe {enable_nz2nd} ins(%mmad_out : tensor<64x256xf32>) outs(%gm_c : memref<64x256xf32, strided<[256, 1], offset: ?>>)

      %advance_b = memref.reinterpret_cast %gm_b to offset: [%gm_offset], sizes: [256, 32], strides: [32, 1] : memref<?xf16> to memref<256x32xf16, strided<[32, 1], offset: ?>>
      %advance_b_cast = memref.cast %advance_b : memref<256x32xf16, strided<[32, 1], offset: ?>> to memref<256x32xf16, strided<[?, ?], offset: ?>>
      scf.yield %advance_b_cast : memref<256x32xf16, strided<[?, ?], offset: ?>>
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}

    return %res : memref<256x32xf16, strided<[?, ?], offset: ?>>
  }
}



// -----

module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"L1_SIZE", 131072 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>>>} {
// L7: dynamic fixpipe destination keeps the legacy behavior (no
// split). The pass currently reports an error but the tool exits 0.
  func.func @test_dynamic_dst(%lb: index, %ub: index, %gm_b: memref<?xf16>, %gm_offset: index, %gm_a: memref<?xf16>, %gm_c: memref<?x?xf32, strided<[?, 1], offset: ?>>) -> (memref<256x32xf16, strided<[?, ?], offset: ?>>) {
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    %c64 = arith.constant 64 : index
    %c32 = arith.constant 32 : index
    %true = arith.constant true

    %gm_a_tile = memref.reinterpret_cast %gm_a to offset: [%gm_offset], sizes: [64, 32], strides: [32, 1] : memref<?xf16> to memref<64x32xf16, strided<[32, 1], offset: ?>>
    %a = memref.alloc() : memref<64x32xf16>
    hivm.hir.load ins(%gm_a_tile : memref<64x32xf16, strided<[32, 1], offset: ?>>) outs(%a : memref<64x32xf16>) init_out_buffer = false
    %tensor_a = bufferization.to_tensor %a restrict writable : memref<64x32xf16>

    %gm_b_tile = memref.reinterpret_cast %gm_b to offset: [%gm_offset], sizes: [256, 32], strides: [32, 1] : memref<?xf16> to memref<256x32xf16, strided<[32, 1], offset: ?>>
    %gm_b_tile_cast = memref.cast %gm_b_tile : memref<256x32xf16, strided<[32, 1], offset: ?>> to memref<256x32xf16, strided<[?, ?], offset: ?>>

    %res = scf.for %arg0 = %lb to %ub step %c1 iter_args(%arg1 = %gm_b_tile_cast) -> (memref<256x32xf16, strided<[?, ?], offset: ?>>) {
      // CHECK-DYN-LABEL: @test_dynamic_dst
      // CHECK-DYN: scf.for
      // CHECK-DYN-NOT: scf.for
      // CHECK-DYN-AUTO-LABEL: @test_dynamic_dst
      // CHECK-DYN-AUTO: scf.for
      // CHECK-DYN-AUTO-NOT: scf.for
      %b = memref.alloc() : memref<256x32xf16>
      hivm.hir.load ins(%arg1 : memref<256x32xf16, strided<[?, ?], offset: ?>>) outs(%b : memref<256x32xf16>) init_out_buffer = false
      %tensor_b = bufferization.to_tensor %b restrict writable : memref<256x32xf16>

      %c = tensor.empty() : tensor<64x256xf32>
      %mmad_out = hivm.hir.mmadL1 {b_transpose} ins(%tensor_a, %tensor_b, %true, %c64, %c32, %c256 : tensor<64x32xf16>, tensor<256x32xf16>, i1, index, index, index) outs(%c : tensor<64x256xf32>) -> tensor<64x256xf32>
      hivm.hir.fixpipe {enable_nz2nd} ins(%mmad_out : tensor<64x256xf32>) outs(%gm_c : memref<?x?xf32, strided<[?, 1], offset: ?>>)

      %advance_b = memref.reinterpret_cast %gm_b to offset: [%gm_offset], sizes: [256, 32], strides: [32, 1] : memref<?xf16> to memref<256x32xf16, strided<[32, 1], offset: ?>>
      %advance_b_cast = memref.cast %advance_b : memref<256x32xf16, strided<[32, 1], offset: ?>> to memref<256x32xf16, strided<[?, ?], offset: ?>>
      scf.yield %advance_b_cast : memref<256x32xf16, strided<[?, ?], offset: ?>>
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}

    return %res : memref<256x32xf16, strided<[?, ?], offset: ?>>
  }
}
