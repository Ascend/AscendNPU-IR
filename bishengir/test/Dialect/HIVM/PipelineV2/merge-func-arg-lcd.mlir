// RUN: rm -rf %t.split && split-file %s %t.split
// RUN: bishengir-opt -merge-cv-scopes -verify-each -split-input-file %t.split/merge.mlir -o %t
// RUN: FileCheck %s < %t
// RUN: bishengir-opt -merge-cv-scopes -verify-each -split-input-file %t -o %t.twice
// RUN: diff %t %t.twice
// RUN: bishengir-opt -merge-cv-scopes -pipeline-staging -verify-each -split-input-file %t.split/merge.mlir | FileCheck %s --check-prefix=STAGE
// RUN: bishengir-opt -outline-cv-scopes -merge-cv-scopes -verify-each -split-input-file %t.split/outline_and_merge.mlir | FileCheck %s --check-prefix=E2E

//--- merge.mlir

// Verify that `hivm.hir.nd2nz` and `hivm.hir.fixpipe` accessing the same
// function argument memref (`%arg_h`) are treated as a loop-carried dependency
// and grouped inside `{cv_merged_scope}` along with an intervening VECTOR
// scope, while unrelated `%arg_k` work stays outside and stages ahead
// (`preload_num = 1` vs `0`).
//
// CHECK-LABEL: func.func @group_nd2nz_and_fixpipe_same_func_arg
// CHECK:         scf.for
// CHECK-NEXT:      %[[K:.*]] = scope.scope : () -> tensor<1x1x16x16xf16> {
// CHECK:             hivm.hir.nd2nz
// CHECK:           } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// CHECK-NEXT:      scope.scope : () -> () {
// CHECK-NEXT:        %[[H_NZ:.*]] = scope.scope : () -> tensor<1x1x16x16xf32> {
// CHECK:               hivm.hir.nd2nz
// CHECK:             } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// CHECK-NEXT:        %[[H_VEC:.*]] = scope.scope : () -> tensor<1x1x16x16xf16> {
// CHECK:               hivm.hir.vadd
// CHECK:               hivm.hir.copy
// CHECK:             } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
// CHECK-NEXT:        scope.scope : () -> () {
// CHECK:               hivm.hir.mmadL1
// CHECK:               hivm.hir.fixpipe
// CHECK:             } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// CHECK-NEXT:        scope.return
// CHECK-NEXT:      } {cv_merged_scope}
//
// STAGE-LABEL: func.func @group_nd2nz_and_fixpipe_same_func_arg
// STAGE:         hivm.loop_core_type = #hivm.tcore_type<CUBE>, hivm.max_preload_num = 2 : i32, hivm.preload_num = 1 : i32, no_inline
// STAGE:         {cv_merged_scope, hivm.max_preload_num = 2 : i32, hivm.preload_num = 0 : i32, no_inline}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @group_nd2nz_and_fixpipe_same_func_arg(
      %arg_k: memref<?xf16>,
      %arg_h: memref<?xf32>,
      %b: tensor<1x1x16x16xf16>,
      %ub: i32)
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix"} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    scf.for %i = %c0 to %ub step %c1 : i32 {
      %k_tile = scope.scope : () -> tensor<1x1x16x16xf16> {
        %off = arith.index_cast %i : i32 to index
        %rc_k = memref.reinterpret_cast %arg_k to offset: [%off], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1], offset: ?>>
        %k_alloc = memref.alloc() : memref<1x1x16x16xf16>
        hivm.hir.nd2nz {dst_continuous} ins(%rc_k : memref<16x16xf16, strided<[16, 1], offset: ?>>) outs(%k_alloc : memref<1x1x16x16xf16>)
        %k_t = bufferization.to_tensor %k_alloc restrict writable : memref<1x1x16x16xf16>
        scope.return %k_t : tensor<1x1x16x16xf16>
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}

      %h_nz = scope.scope : () -> tensor<1x1x16x16xf32> {
        %off = arith.index_cast %i : i32 to index
        %rc_h = memref.reinterpret_cast %arg_h to offset: [%off], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
        %sub_h = memref.subview %rc_h[0, 0] [16, 16] [1, 1] : memref<16x16xf32, strided<[16, 1], offset: ?>> to memref<16x16xf32, strided<[16, 1], offset: ?>>
        %alloc_f32 = memref.alloc() : memref<1x1x16x16xf32>
        hivm.hir.nd2nz {dst_continuous} ins(%sub_h : memref<16x16xf32, strided<[16, 1], offset: ?>>) outs(%alloc_f32 : memref<1x1x16x16xf32>)
        %t_f32 = bufferization.to_tensor %alloc_f32 restrict writable : memref<1x1x16x16xf32>
        scope.return %t_f32 : tensor<1x1x16x16xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}

      %h_vec = scope.scope : () -> tensor<1x1x16x16xf16> {
        %add_init = tensor.empty() : tensor<1x1x16x16xf32>
        %added = hivm.hir.vadd ins(%h_nz, %h_nz : tensor<1x1x16x16xf32>, tensor<1x1x16x16xf32>) outs(%add_init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
        %f16_init = tensor.empty() : tensor<1x1x16x16xf16>
        %f16 = hivm.hir.vcast ins(%added : tensor<1x1x16x16xf32>) outs(%f16_init : tensor<1x1x16x16xf16>) -> tensor<1x1x16x16xf16>
        %cbuf = memref.alloc() : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
        %t_cbuf = bufferization.to_tensor %cbuf restrict writable : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%f16 : tensor<1x1x16x16xf16>) outs(%cbuf : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>)
        scope.return %t_cbuf : tensor<1x1x16x16xf16>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}

      scope.scope : () -> () {
        %dot_init = tensor.empty() : tensor<1x1x16x16xf32>
        %dot = hivm.hir.mmadL1 ins(%k_tile, %h_vec, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%dot_init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
        %off = arith.index_cast %i : i32 to index
        %rc_out = memref.reinterpret_cast %arg_h to offset: [%off], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%dot : tensor<1x1x16x16xf32>) outs(%rc_out : memref<16x16xf32, strided<[16, 1], offset: ?>>)
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    } {hivm.cv_pipelined_loop}
    return
  }
}

// -----

// Modeled on the h_update pattern: two VECTOR scopes load from %h_gm and two
// CUBE scopes write back to %h_gm via `hivm.hir.fixpipe`, while unrelated %k_gm
// scopes remain outside `{cv_merged_scope}` and inner same-core scopes inside
// `{cv_merged_scope}` merge into one VECTOR scope + one CUBE scope.
//
// CHECK-LABEL: func.func @group_vector_load_and_cube_fixpipe_hupdate
// CHECK:         scf.for
// CHECK-NEXT:      %[[K_STAGE:.*]] = scope.scope : () -> tensor<1x1x16x16xf16> {
// CHECK:             hivm.hir.nd2nz
// CHECK:           } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// CHECK-NEXT:      scope.scope : () -> () {
// CHECK-NEXT:        %[[MERGED_LOAD:.*]]:2 = scope.scope : () -> (tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>) {
// CHECK:               hivm.hir.load ins(%{{.*}} : memref<16x16xf32, strided<[16, 1], offset: ?>>)
// CHECK:               hivm.hir.load ins(%{{.*}} : memref<16x16xf32, strided<[16, 1], offset: ?>>)
// CHECK:             } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
// CHECK-NEXT:        scope.scope : () -> () {
// CHECK:               hivm.hir.fixpipe
// CHECK:               hivm.hir.fixpipe
// CHECK:             } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// CHECK-NEXT:        scope.return
// CHECK-NEXT:      } {cv_merged_scope}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @group_vector_load_and_cube_fixpipe_hupdate(
      %k_gm: memref<?xf16>,
      %h_gm: memref<?xf32>,
      %ub: i32)
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix"} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c0_idx = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c256 = arith.constant 256 : index
    %true = arith.constant true
    scf.for %i = %c0 to %ub step %c1 : i32 {
      %h0 = scope.scope : () -> tensor<1x1x16x16xf16> {
        %rc = memref.reinterpret_cast %h_gm to offset: [%c0_idx], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
        %alloc = memref.alloc() : memref<16x16xf32>
        hivm.hir.load ins(%rc : memref<16x16xf32, strided<[16, 1], offset: ?>>) outs(%alloc : memref<16x16xf32>)
        %t = bufferization.to_tensor %alloc restrict writable : memref<16x16xf32>
        %f16_init = tensor.empty() : tensor<16x16xf16>
        %f16 = hivm.hir.vcast ins(%t : tensor<16x16xf32>) outs(%f16_init : tensor<16x16xf16>) -> tensor<16x16xf16>
        %exp = tensor.expand_shape %f16 [[0, 1, 2], [3]] output_shape [1, 1, 16, 16] : tensor<16x16xf16> into tensor<1x1x16x16xf16>
        %cbuf = memref.alloc() : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
        %t_cbuf = bufferization.to_tensor %cbuf restrict writable : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%exp : tensor<1x1x16x16xf16>) outs(%cbuf : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>)
        scope.return %t_cbuf : tensor<1x1x16x16xf16>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}

      %k0 = scope.scope : () -> tensor<1x1x16x16xf16> {
        %rc_k = memref.reinterpret_cast %k_gm to offset: [%c0_idx], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1], offset: ?>>
        %k_alloc = memref.alloc() : memref<1x1x16x16xf16>
        hivm.hir.nd2nz {dst_continuous} ins(%rc_k : memref<16x16xf16, strided<[16, 1], offset: ?>>) outs(%k_alloc : memref<1x1x16x16xf16>)
        %k_t = bufferization.to_tensor %k_alloc restrict writable : memref<1x1x16x16xf16>
        scope.return %k_t : tensor<1x1x16x16xf16>
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}

      %h1 = scope.scope : () -> tensor<1x1x16x16xf16> {
        %rc = memref.reinterpret_cast %h_gm to offset: [%c256], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
        %alloc = memref.alloc() : memref<16x16xf32>
        hivm.hir.load ins(%rc : memref<16x16xf32, strided<[16, 1], offset: ?>>) outs(%alloc : memref<16x16xf32>)
        %t = bufferization.to_tensor %alloc restrict writable : memref<16x16xf32>
        %f16_init = tensor.empty() : tensor<16x16xf16>
        %f16 = hivm.hir.vcast ins(%t : tensor<16x16xf32>) outs(%f16_init : tensor<16x16xf16>) -> tensor<16x16xf16>
        %exp = tensor.expand_shape %f16 [[0, 1, 2], [3]] output_shape [1, 1, 16, 16] : tensor<16x16xf16> into tensor<1x1x16x16xf16>
        %cbuf = memref.alloc() : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
        %t_cbuf = bufferization.to_tensor %cbuf restrict writable : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%exp : tensor<1x1x16x16xf16>) outs(%cbuf : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>)
        scope.return %t_cbuf : tensor<1x1x16x16xf16>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}

      scope.scope : () -> () {
        %dot_init = tensor.empty() : tensor<1x1x16x16xf32>
        %dot = hivm.hir.mmadL1 ins(%k0, %h0, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%dot_init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
        %rc_out = memref.reinterpret_cast %h_gm to offset: [%c256], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%dot : tensor<1x1x16x16xf32>) outs(%rc_out : memref<16x16xf32, strided<[16, 1], offset: ?>>)
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}

      scope.scope : () -> () {
        %dot_init = tensor.empty() : tensor<1x1x16x16xf32>
        %dot = hivm.hir.mmadL1 ins(%k0, %h1, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%dot_init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
        %rc_out = memref.reinterpret_cast %h_gm to offset: [%c256], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%dot : tensor<1x1x16x16xf32>) outs(%rc_out : memref<16x16xf32, strided<[16, 1], offset: ?>>)
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    } {hivm.cv_pipelined_loop}
    return
  }
}

// -----

// Same-core load-like + store-like accesses to the same function argument group
// and collapse `{cv_merged_scope}` into a single flat VECTOR scope.
//
// CHECK-LABEL: func.func @same_core_load_and_store_collapses_merged_scope
// CHECK:         scf.for
// CHECK-NEXT:      scope.scope : () -> () {
// CHECK-NEXT:        memref.alloc
// CHECK-NEXT:        hivm.hir.load
// CHECK:             hivm.hir.vexp
// CHECK:             hivm.hir.store
// CHECK-NEXT:        scope.return
// CHECK-NEXT:      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
// CHECK-NOT:       cv_merged_scope
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @same_core_load_and_store_collapses_merged_scope(
      %buf: memref<16x16xf32>,
      %ub: i32)
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix"} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    scf.for %i = %c0 to %ub step %c1 : i32 {
      %ld = scope.scope : () -> tensor<16x16xf32> {
        %alloc = memref.alloc() : memref<16x16xf32>
        hivm.hir.load ins(%buf : memref<16x16xf32>) outs(%alloc : memref<16x16xf32>)
        %t = bufferization.to_tensor %alloc restrict writable : memref<16x16xf32>
        scope.return %t : tensor<16x16xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}

      %mid = scope.scope : () -> tensor<16x16xf32> {
        %empty = tensor.empty() : tensor<16x16xf32>
        %e = hivm.hir.vexp ins(%ld : tensor<16x16xf32>) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
        scope.return %e : tensor<16x16xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}

      scope.scope : () -> () {
        hivm.hir.store ins(%mid : tensor<16x16xf32>) outs(%buf : memref<16x16xf32>)
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    } {hivm.cv_pipelined_loop}
    return
  }
}

// -----

// A small (< 3 CoreOps) VECTOR scope inside `{cv_merged_scope}` that accesses
// a loop-carried function argument must NOT be extracted outside
// `{cv_merged_scope}` into an external VECTOR scope by
// `applySmallVectorScopeMergeRule`.
//
// CHECK-LABEL: func.func @small_vector_lcd_scope_not_extracted_from_merged_scope
// CHECK:         scf.for
// CHECK-NEXT:      %[[W:.*]] = scope.scope : () -> tensor<16x16xf32> {
// CHECK-NEXT:        %[[SMALL_LCD:.*]] = scope.scope : () -> tensor<16x16xf32> {
// CHECK:               hivm.hir.load ins(%arg0 : memref<16x16xf32>)
// CHECK:               hivm.hir.vexp
// CHECK-NEXT:          scope.return
// CHECK-NEXT:        } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
// CHECK-NEXT:        scope.scope : () -> () {
// CHECK:               hivm.hir.fixpipe
// CHECK-NEXT:          scope.return
// CHECK-NEXT:        } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// CHECK-NEXT:        scope.return %[[SMALL_LCD]]
// CHECK-NEXT:      } {cv_merged_scope}
// CHECK-NEXT:      scope.scope : () -> () {
// CHECK:             hivm.hir.vrelu ins(%[[W]]
// CHECK:             hivm.hir.vabs
// CHECK:             hivm.hir.vexp
// CHECK:             scope.return
// CHECK-NEXT:      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @small_vector_lcd_scope_not_extracted_from_merged_scope(
      %h_gm: memref<16x16xf32>,
      %a: tensor<1x1x16x16xf16>,
      %b: tensor<1x1x16x16xf16>,
      %ub: i32)
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix"} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    scf.for %i = %c0 to %ub step %c1 : i32 {
      %small_ld = scope.scope : () -> tensor<16x16xf32> {
        %alloc = memref.alloc() : memref<16x16xf32>
        hivm.hir.load ins(%h_gm : memref<16x16xf32>) outs(%alloc : memref<16x16xf32>)
        %t = bufferization.to_tensor %alloc restrict writable : memref<16x16xf32>
        %empty = tensor.empty() : tensor<16x16xf32>
        %e = hivm.hir.vexp ins(%t : tensor<16x16xf32>) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
        scope.return %e : tensor<16x16xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}

      scope.scope : () -> () {
        %dot_init = tensor.empty() : tensor<1x1x16x16xf32>
        %dot = hivm.hir.mmadL1 ins(%a, %b, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%dot_init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%dot : tensor<1x1x16x16xf32>) outs(%h_gm : memref<16x16xf32>)
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}

      scope.scope : () -> () {
        %empty = tensor.empty() : tensor<16x16xf32>
        %r = hivm.hir.vrelu ins(%small_ld : tensor<16x16xf32>) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
        %abs = hivm.hir.vabs ins(%r : tensor<16x16xf32>) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
        %e2 = hivm.hir.vexp ins(%abs : tensor<16x16xf32>) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
    } {hivm.cv_pipelined_loop}
    return
  }
}

// -----

// Do not merge `{v0, v1}` in `mergeScopeGroup` when an intervening CUBE scope
// `c0` writes `%h_gm` via `hivm.hir.fixpipe` and `v1` subsequently loads from
// `%h_gm` (RAW/WAR hazards on `%h_gm`), even though `v1` depends on `v0` via SSA
// and has no SSA edge from `c0`.
//
// CHECK-LABEL: func.func @do_not_merge_scope_group_across_func_arg_raw_hazard
// CHECK:         scf.for
// CHECK-NEXT:      scope.scope : () -> () {
// CHECK-NEXT:        %[[V0:.*]]:2 = scope.scope : () -> (tensor<16x16xf32>, tensor<1x1x16x16xf16>) {
// CHECK:               hivm.hir.load
// CHECK:               hivm.hir.copy
// CHECK-NEXT:          scope.return
// CHECK-NEXT:        } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
// CHECK-NEXT:        scope.scope : () -> () {
// CHECK:               hivm.hir.mmadL1 ins(%{{.*}}, %[[V0]]#1
// CHECK:               hivm.hir.fixpipe
// CHECK-NEXT:          scope.return
// CHECK-NEXT:        } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// CHECK-NEXT:        %[[V1:.*]] = scope.scope : () -> tensor<1x1x16x16xf16> {
// CHECK:               hivm.hir.load
// CHECK:               hivm.hir.vadd ins(%{{.*}}, %[[V0]]#0
// CHECK:               hivm.hir.copy
// CHECK-NEXT:          scope.return
// CHECK-NEXT:        } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
// CHECK-NEXT:        scope.scope : () -> () {
// CHECK:               hivm.hir.mmadL1 ins(%{{.*}}, %[[V1]]
// CHECK:               hivm.hir.fixpipe
// CHECK-NEXT:          scope.return
// CHECK-NEXT:        } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// CHECK-NEXT:        scope.return
// CHECK-NEXT:      } {cv_merged_scope}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @do_not_merge_scope_group_across_func_arg_raw_hazard(
      %a: tensor<1x1x16x16xf16>,
      %h_gm: memref<?xf32>,
      %ub: i32)
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix"} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c0_idx = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    %true = arith.constant true
    scf.for %i = %c0 to %ub step %c1 : i32 {
      %v0:2 = scope.scope : () -> (tensor<16x16xf32>, tensor<1x1x16x16xf16>) {
        %rc0 = memref.reinterpret_cast %h_gm to offset: [%c0_idx], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
        %alloc0 = memref.alloc() : memref<16x16xf32>
        hivm.hir.load ins(%rc0 : memref<16x16xf32, strided<[16, 1], offset: ?>>) outs(%alloc0 : memref<16x16xf32>)
        %t0 = bufferization.to_tensor %alloc0 restrict writable : memref<16x16xf32>
        %f16_init = tensor.empty() : tensor<16x16xf16>
        %f16 = hivm.hir.vcast ins(%t0 : tensor<16x16xf32>) outs(%f16_init : tensor<16x16xf16>) -> tensor<16x16xf16>
        %exp = tensor.expand_shape %f16 [[0, 1, 2], [3]] output_shape [1, 1, 16, 16] : tensor<16x16xf16> into tensor<1x1x16x16xf16>
        %cbuf = memref.alloc() : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
        %t_cbuf = bufferization.to_tensor %cbuf restrict writable : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%exp : tensor<1x1x16x16xf16>) outs(%cbuf : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>)
        scope.return %t0, %t_cbuf : tensor<16x16xf32>, tensor<1x1x16x16xf16>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}

      scope.scope : () -> () {
        %dot_init = tensor.empty() : tensor<1x1x16x16xf32>
        %dot = hivm.hir.mmadL1 ins(%a, %v0#1, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%dot_init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
        %rc_out0 = memref.reinterpret_cast %h_gm to offset: [%c256], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%dot : tensor<1x1x16x16xf32>) outs(%rc_out0 : memref<16x16xf32, strided<[16, 1], offset: ?>>)
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}

      %v1 = scope.scope : () -> tensor<1x1x16x16xf16> {
        %rc1 = memref.reinterpret_cast %h_gm to offset: [%c256], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
        %alloc1 = memref.alloc() : memref<16x16xf32>
        hivm.hir.load ins(%rc1 : memref<16x16xf32, strided<[16, 1], offset: ?>>) outs(%alloc1 : memref<16x16xf32>)
        %t1 = bufferization.to_tensor %alloc1 restrict writable : memref<16x16xf32>
        %sum_init = tensor.empty() : tensor<16x16xf32>
        %sum = hivm.hir.vadd ins(%t1, %v0#0 : tensor<16x16xf32>, tensor<16x16xf32>) outs(%sum_init : tensor<16x16xf32>) -> tensor<16x16xf32>
        %f16_init = tensor.empty() : tensor<16x16xf16>
        %f16 = hivm.hir.vcast ins(%sum : tensor<16x16xf32>) outs(%f16_init : tensor<16x16xf16>) -> tensor<16x16xf16>
        %exp = tensor.expand_shape %f16 [[0, 1, 2], [3]] output_shape [1, 1, 16, 16] : tensor<16x16xf16> into tensor<1x1x16x16xf16>
        %cbuf = memref.alloc() : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
        %t_cbuf = bufferization.to_tensor %cbuf restrict writable : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
        hivm.hir.copy ins(%exp : tensor<1x1x16x16xf16>) outs(%cbuf : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>)
        scope.return %t_cbuf : tensor<1x1x16x16xf16>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}

      scope.scope : () -> () {
        %dot_init = tensor.empty() : tensor<1x1x16x16xf32>
        %dot = hivm.hir.mmadL1 ins(%a, %v1, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%dot_init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
        %rc_out1 = memref.reinterpret_cast %h_gm to offset: [%c512], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%dot : tensor<1x1x16x16xf32>) outs(%rc_out1 : memref<16x16xf32, strided<[16, 1], offset: ?>>)
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    } {hivm.cv_pipelined_loop}
    return
  }
}

// -----

// Do not merge `{c0, c1}` in `mergeScopeGroup` when an intervening VECTOR scope
// writes to `%out_gm` (potential aliasing store / WAW hazard with `c0`'s
// `fixpipe` to `%out_gm`), even without any SSA edge to or from the VECTOR
// scope; the store order `fixpipe(%out_gm) -> store(%out_gm)` must remain
// unchanged.
//
// CHECK-LABEL: func.func @do_not_merge_scope_group_across_aliasing_func_arg_stores
// CHECK:         scf.for
// CHECK-NEXT:      %[[C0:.*]] = scope.scope : () -> tensor<1x1x16x16xf16> {
// CHECK:             hivm.hir.nd2nz
// CHECK:             hivm.hir.fixpipe {{.*}} outs(%{{.*}} : memref<16x16xf32, strided<[16, 1], offset: ?>>)
// CHECK-NEXT:        scope.return
// CHECK-NEXT:      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// CHECK-NEXT:      scope.scope : () -> () {
// CHECK:             hivm.hir.store {{.*}} outs(%{{.*}} : memref<16x16xf32, strided<[16, 1], offset: ?>>)
// CHECK-NEXT:        scope.return
// CHECK-NEXT:      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
// CHECK-NEXT:      %[[C1:.*]] = scope.scope : () -> tensor<16x16xf32> {
// CHECK:             hivm.hir.mmadL1 ins(%[[C0]]
// CHECK:             hivm.hir.fixpipe {{.*}} outs(%{{.*}} : memref<16x16xf32, #hivm.address_space<ub>>)
// CHECK-NEXT:        scope.return
// CHECK-NEXT:      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @do_not_merge_scope_group_across_aliasing_func_arg_stores(
      %k_gm: memref<16x16xf16>,
      %b: tensor<1x1x16x16xf16>,
      %vec_val: tensor<16x16xf32>,
      %out_gm: memref<?xf32>,
      %ub: i32)
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix"} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c0_idx = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c256 = arith.constant 256 : index
    %true = arith.constant true
    scf.for %i = %c0 to %ub step %c1 : i32 {
      %c0_res = scope.scope : () -> tensor<1x1x16x16xf16> {
        %k_alloc = memref.alloc() : memref<1x1x16x16xf16>
        hivm.hir.nd2nz {dst_continuous} ins(%k_gm : memref<16x16xf16>) outs(%k_alloc : memref<1x1x16x16xf16>)
        %k_t = bufferization.to_tensor %k_alloc restrict writable : memref<1x1x16x16xf16>
        %dot_init = tensor.empty() : tensor<1x1x16x16xf32>
        %dot = hivm.hir.mmadL1 ins(%k_t, %b, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%dot_init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
        %rc0 = memref.reinterpret_cast %out_gm to offset: [%c0_idx], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%dot : tensor<1x1x16x16xf32>) outs(%rc0 : memref<16x16xf32, strided<[16, 1], offset: ?>>)
        scope.return %k_t : tensor<1x1x16x16xf16>
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}

      scope.scope : () -> () {
        %rc1 = memref.reinterpret_cast %out_gm to offset: [%c256], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
        hivm.hir.store ins(%vec_val : tensor<16x16xf32>) outs(%rc1 : memref<16x16xf32, strided<[16, 1], offset: ?>>)
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}

      %c1_res = scope.scope : () -> tensor<16x16xf32> {
        %dot_init = tensor.empty() : tensor<1x1x16x16xf32>
        %dot = hivm.hir.mmadL1 ins(%c0_res, %b, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%dot_init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
        %ub_alloc = memref.alloc() : memref<16x16xf32, #hivm.address_space<ub>>
        %ub_cast = memref.memory_space_cast %ub_alloc : memref<16x16xf32, #hivm.address_space<ub>> to memref<16x16xf32>
        %t_ub = bufferization.to_tensor %ub_cast restrict writable : memref<16x16xf32>
        hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%dot : tensor<1x1x16x16xf32>) outs(%ub_alloc : memref<16x16xf32, #hivm.address_space<ub>>)
        scope.return %t_ub : tensor<16x16xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    } {hivm.cv_pipelined_loop}
    return
  }
}

//--- outline_and_merge.mlir

// End-to-end `-outline-cv-scopes -merge-cv-scopes` on an unrolled 2-chunk
// `h_update` loop (`load h[t] -> fixpipe h[t+1] -> load h[t+1] -> fixpipe h[t+2]`):
// `OutlineCVScopes` must NOT hoist the second `%h_gm` load above the first
// `%h_gm` `fixpipe`, and `MergeCVScopes` must keep the exact `VECTOR(load #1) ->
// CUBE(fixpipe #1) -> VECTOR(load #2) -> CUBE(fixpipe #2)` order inside
// `{cv_merged_scope}` while keeping `%k_gm` `nd2nz` work outside.
//
// E2E-LABEL: func.func @outline_and_merge_preserves_unrolled_hupdate_order
// E2E:         scf.for
// E2E-NEXT:      %[[K:.*]] = scope.scope : () -> tensor<1x1x16x16xf16> {
// E2E:             hivm.hir.nd2nz
// E2E-NEXT:        bufferization.to_tensor
// E2E-NEXT:        scope.return
// E2E-NEXT:      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// E2E-NEXT:      scope.scope : () -> () {
// E2E-NEXT:        %[[H0:.*]] = scope.scope : () -> tensor<1x1x16x16xf16> {
// E2E:               memref.reinterpret_cast %arg1 to offset: [%c0]
// E2E:               hivm.hir.load
// E2E:               hivm.hir.copy
// E2E-NEXT:          scope.return
// E2E-NEXT:        } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
// E2E-NEXT:        scope.scope : () -> () {
// E2E:               hivm.hir.mmadL1 ins(%[[K]], %[[H0]]
// E2E:               memref.reinterpret_cast %arg1 to offset: [%c256]
// E2E:               hivm.hir.fixpipe
// E2E-NEXT:          scope.return
// E2E-NEXT:        } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// E2E-NEXT:        %[[H1:.*]] = scope.scope : () -> tensor<1x1x16x16xf16> {
// E2E:               memref.reinterpret_cast %arg1 to offset: [%c256]
// E2E:               hivm.hir.load
// E2E:               hivm.hir.copy
// E2E-NEXT:          scope.return
// E2E-NEXT:        } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
// E2E-NEXT:        scope.scope : () -> () {
// E2E:               hivm.hir.mmadL1 ins(%[[K]], %[[H1]]
// E2E:               memref.reinterpret_cast %arg1 to offset: [%c512]
// E2E:               hivm.hir.fixpipe
// E2E-NEXT:          scope.return
// E2E-NEXT:        } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
// E2E-NEXT:        scope.return
// E2E-NEXT:      } {cv_merged_scope}
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @outline_and_merge_preserves_unrolled_hupdate_order(
      %k_gm: memref<?xf16>,
      %h_gm: memref<?xf32>,
      %ub: i32)
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix"} {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c0_idx = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c256 = arith.constant 256 : index
    %c512 = arith.constant 512 : index
    %true = arith.constant true
    scf.for %i = %c0 to %ub step %c1 : i32 {
      %rc_k0 = memref.reinterpret_cast %k_gm to offset: [%c0_idx], sizes: [16, 16], strides: [16, 1] : memref<?xf16> to memref<16x16xf16, strided<[16, 1], offset: ?>>
      %k0_alloc = memref.alloc() : memref<1x1x16x16xf16>
      hivm.hir.nd2nz {dst_continuous} ins(%rc_k0 : memref<16x16xf16, strided<[16, 1], offset: ?>>) outs(%k0_alloc : memref<1x1x16x16xf16>)
      %k0 = bufferization.to_tensor %k0_alloc restrict writable : memref<1x1x16x16xf16>

      // Chunk 0
      %rc_h0 = memref.reinterpret_cast %h_gm to offset: [%c0_idx], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
      %h0_alloc = memref.alloc() : memref<16x16xf32>
      hivm.hir.load ins(%rc_h0 : memref<16x16xf32, strided<[16, 1], offset: ?>>) outs(%h0_alloc : memref<16x16xf32>)
      %h0_t = bufferization.to_tensor %h0_alloc restrict writable : memref<16x16xf32>
      %h0_f16_init = tensor.empty() : tensor<16x16xf16>
      %h0_f16 = hivm.hir.vcast ins(%h0_t : tensor<16x16xf32>) outs(%h0_f16_init : tensor<16x16xf16>) -> tensor<16x16xf16>
      %h0_4d = tensor.expand_shape %h0_f16 [[0, 1, 2], [3]] output_shape [1, 1, 16, 16] : tensor<16x16xf16> into tensor<1x1x16x16xf16>
      %cbuf0 = memref.alloc() : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
      %h0_cbuf = bufferization.to_tensor %cbuf0 restrict writable : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
      hivm.hir.copy ins(%h0_4d : tensor<1x1x16x16xf16>) outs(%cbuf0 : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>)

      %dot0_init = tensor.empty() : tensor<1x1x16x16xf32>
      %dot0 = hivm.hir.mmadL1 ins(%k0, %h0_cbuf, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%dot0_init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
      %rc_out0 = memref.reinterpret_cast %h_gm to offset: [%c256], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%dot0 : tensor<1x1x16x16xf32>) outs(%rc_out0 : memref<16x16xf32, strided<[16, 1], offset: ?>>)

      // Chunk 1 (reads %h_gm[256] written by Chunk 0's fixpipe above)
      %rc_h1 = memref.reinterpret_cast %h_gm to offset: [%c256], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
      %h1_alloc = memref.alloc() : memref<16x16xf32>
      hivm.hir.load ins(%rc_h1 : memref<16x16xf32, strided<[16, 1], offset: ?>>) outs(%h1_alloc : memref<16x16xf32>)
      %h1_t = bufferization.to_tensor %h1_alloc restrict writable : memref<16x16xf32>
      %h1_f16_init = tensor.empty() : tensor<16x16xf16>
      %h1_f16 = hivm.hir.vcast ins(%h1_t : tensor<16x16xf32>) outs(%h1_f16_init : tensor<16x16xf16>) -> tensor<16x16xf16>
      %h1_4d = tensor.expand_shape %h1_f16 [[0, 1, 2], [3]] output_shape [1, 1, 16, 16] : tensor<16x16xf16> into tensor<1x1x16x16xf16>
      %cbuf1 = memref.alloc() : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
      %h1_cbuf = bufferization.to_tensor %cbuf1 restrict writable : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>
      hivm.hir.copy ins(%h1_4d : tensor<1x1x16x16xf16>) outs(%cbuf1 : memref<1x1x16x16xf16, #hivm.address_space<cbuf>>)

      %dot1_init = tensor.empty() : tensor<1x1x16x16xf32>
      %dot1 = hivm.hir.mmadL1 ins(%k0, %h1_cbuf, %true, %c16, %c16, %c16 : tensor<1x1x16x16xf16>, tensor<1x1x16x16xf16>, i1, index, index, index) outs(%dot1_init : tensor<1x1x16x16xf32>) -> tensor<1x1x16x16xf32>
      %rc_out1 = memref.reinterpret_cast %h_gm to offset: [%c512], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
      hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%dot1 : tensor<1x1x16x16xf32>) outs(%rc_out1 : memref<16x16xf32, strided<[16, 1], offset: ?>>)
    }
    return
  }
}
