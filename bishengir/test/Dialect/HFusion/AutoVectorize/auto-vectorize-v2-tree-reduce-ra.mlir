// RUN: bishengir-opt %s -hfusion-auto-vectorize-v2="emit-transform-sequence=true tree-reduce=true" -hfusion-auto-vectorize-interpreter -split-input-file | FileCheck %s
// RUN: bishengir-opt %s --hfusion-auto-vectorize-v2="tree-reduce=true" -outline-vector-function --hfusion-auto-vectorize-verifier -split-input-file | FileCheck %s --check-prefix=OUTLINE
// RUN: bishengir-opt %s -hfusion-auto-vectorize-v2="emit-transform-sequence=true tree-reduce=true" -split-input-file | FileCheck %s --check-prefixes=TRANSFORM,LEGACY

// The RA tree-reduce puts the tree inside the loops the plan
// tiled: a batched reduction gets its reduction axis tree-ified inside both
// the outer batch loop and the inner column-split loop, with no linalg.reduce
// left behind.  Two candidates in one node share the fused sibling loops and
// are outlined into one vector function together — the RA op takes part in
// the horizontal VF fusion instead of being skipped by it.

// CHECK-LABEL: func.func @ra_tree_nested_loops
// CHECK-NOT: linalg.reduce
// CHECK: scf.for {{.*}} to %{{.*}} step %{{.*}} iter_args({{.*}}) -> (tensor<16x256xf32>) {
// CHECK: tensor.extract_slice {{.*}} tensor<16x256xf32> to tensor<1x64xf32>
// CHECK: scf.for {{.*}} to %{{.*}} step %{{.*}} iter_args({{.*}}) -> (tensor<16x256xf32>) {
// CHECK: vector.transfer_read {{.*}} tensor<1x128x64xf32>, vector<64xf32>
// CHECK: vector.transfer_write
// CHECK: vector.transfer_read {{.*}} tensor<1x64xf32>, vector<64xf32>
// CHECK: arith.addf {{.*}} vector<64xf32>
// CHECK: vector.transfer_write {{.*}} tensor<1x64xf32>
// CHECK: tensor.insert_slice {{.*}} tensor<1x64xf32> into tensor<16x256xf32>
module {
  func.func @ra_tree_nested_loops(%arg0: tensor<16x128x256xf32>) -> tensor<16x256xf32>
      attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<16x256xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<16x256xf32>)
        -> tensor<16x256xf32>
    %reduced = linalg.reduce ins(%arg0 : tensor<16x128x256xf32>)
        outs(%init : tensor<16x256xf32>) dimensions = [1]
      (%in: f32, %out: f32) {
        %sum = arith.addf %in, %out : f32
        linalg.yield %sum : f32
      }
    return %reduced : tensor<16x256xf32>
  }
}

// -----

// Two transform-route candidates in one node: the sequence emits both
// three-step plans and fuses the sibling loops, so one labeled payload loop
// hosts both trees.  That fused loop outlines as outlined_vf_1; the shared
// fill hosts the remaining vector work and outlines separately as vf_0.
// CHECK-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.two_ra_trees_one_vf
// CHECK: transform.structured.tile_using_for {{.*}} tile_sizes [1, 0, 64]
// CHECK: transform.structured.tree_reduce_ra {{.*}}
// CHECK: transform.structured.tile_using_for {{.*}} tile_sizes [1, 0, 64]
// CHECK: transform.structured.tree_reduce_ra {{.*}}
// CHECK: transform.loop.fuse_sibling
// CHECK: transform.loop.fuse_nested_siblings {{.*}} {recursive = true}

// OUTLINE-LABEL: func.func @two_ra_trees_one_vf_outlined_vf_0
// OUTLINE-LABEL: func.func @two_ra_trees_one_vf_outlined_vf_1
// OUTLINE: hivm.vector_function
// OUTLINE: scf.for {{.*}} to %{{.*}} step %{{.*}} iter_args({{.*}}) -> (tensor<16x256xf32>, tensor<16x256xf32>) {
// OUTLINE: scf.for {{.*}} to %{{.*}} step %{{.*}} iter_args({{.*}}) -> (tensor<16x256xf32>, tensor<16x256xf32>) {
// OUTLINE: vector.transfer_read {{.*}} tensor<1x128x64xf32>, vector<64xf32>
// OUTLINE: arith.addf {{.*}} vector<64xf32>
module {
  func.func @two_ra_trees_one_vf(%arg0: tensor<16x128x256xf32>,
                                 %arg1: tensor<16x128x256xf32>)
      -> (tensor<16x256xf32>, tensor<16x256xf32>)
      attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %zero = arith.constant 0.0 : f32
    %empty0 = tensor.empty() : tensor<16x256xf32>
    %empty1 = tensor.empty() : tensor<16x256xf32>
    %init0 = linalg.fill ins(%zero : f32)
        outs(%empty0 : tensor<16x256xf32>) -> tensor<16x256xf32>
    %init1 = linalg.fill ins(%zero : f32)
        outs(%empty1 : tensor<16x256xf32>) -> tensor<16x256xf32>
    %sum0 = linalg.reduce ins(%arg0 : tensor<16x128x256xf32>)
        outs(%init0 : tensor<16x256xf32>) dimensions = [1]
      (%in: f32, %out: f32) {
        %sum = arith.addf %in, %out : f32
        linalg.yield %sum : f32
      }
    %sum1 = linalg.reduce ins(%arg1 : tensor<16x128x256xf32>)
        outs(%init1 : tensor<16x256xf32>) dimensions = [1]
      (%in: f32, %out: f32) {
        %sum = arith.addf %in, %out : f32
        linalg.yield %sum : f32
      }
    return %sum0, %sum1 : tensor<16x256xf32>, tensor<16x256xf32>
  }
}

// -----

// After column promotion, the RA vector function reads a static column slice.
// OUTLINE-LABEL: func.func @ra_batched_small_inner_compiles_outlined_vf_{{[0-9]+}}({{[^)]*}}tensor<16x128x6xf32>
// OUTLINE-NOT: AutoVectorizeV2 failed
// OUTLINE-NOT: unexpected vector operation outside vector function
// OUTLINE: scf.for {{.*}} to %{{.*}} step %{{.*}} iter_args({{.*}}) -> (tensor<16x6xf32>) {
// OUTLINE: vector.transfer_read {{.*}} tensor<1x128x6xf32>, vector<64xf32>
// OUTLINE: arith.addf {{.*}} vector<64xf32>
module {
  func.func @ra_batched_small_inner_compiles(
      %arg0: tensor<16x128x6xf32>) -> tensor<16x6xf32>
      attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<16x6xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<16x6xf32>)
        -> tensor<16x6xf32>
    %reduced = linalg.reduce ins(%arg0 : tensor<16x128x6xf32>)
        outs(%init : tensor<16x6xf32>) dimensions = [1]
      (%in: f32, %out: f32) {
        %sum = arith.addf %in, %out : f32
        linalg.yield %sum : f32
      }
    return %reduced : tensor<16x6xf32>
  }
}


// -----

// The RA tree and a plain sibling have different loop ranks but expose the
// same batch host (0..7, step 1). The non-RA sibling is allowed to share it.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_and_plain_share_batch
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [1, 0, 64]
// TRANSFORM: transform.structured.tree_reduce_ra
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [1, 64]
// TRANSFORM: transform.loop.fuse_sibling
// CHECK-LABEL: func.func @ra_and_plain_share_batch
// CHECK: scf.for {{.*}} -> (tensor<7x128xf32>, tensor<7x128xf32>) {
module attributes {hfusion.regular_tree_reduction_scope} {
  func.func @ra_and_plain_share_batch(%data: tensor<7x8x128xf32>,
                                      %other: tensor<7x128xf32>,
                                      %sum_init: tensor<7x128xf32>,
                                      %mul_init: tensor<7x128xf32>)
      -> (tensor<7x128xf32>, tensor<7x128xf32>) attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %sum = linalg.reduce ins(%data : tensor<7x8x128xf32>)
        outs(%sum_init : tensor<7x128xf32>) dimensions = [1]
      (%in: f32, %acc: f32) {
        %next = arith.addf %in, %acc : f32
        linalg.yield %next : f32
      }
    %mul = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
        ins(%other, %other : tensor<7x128xf32>, tensor<7x128xf32>)
        outs(%mul_init : tensor<7x128xf32>) -> tensor<7x128xf32>
    return %sum, %mul : tensor<7x128xf32>, tensor<7x128xf32>
  }
}

// -----

// A unit batch axis still gets a host loop, so the RA and plain sibling share it.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_unit_batch_and_plain
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [1, 0, 64]
// TRANSFORM: transform.structured.tree_reduce_ra
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [1, 64]
// TRANSFORM: transform.loop.fuse_sibling
// TRANSFORM: transform.structured.vectorize
// CHECK-LABEL: func.func @ra_unit_batch_and_plain
// CHECK-NOT: linalg.reduce
// CHECK: return
module attributes {hfusion.regular_tree_reduction_scope} {
  func.func @ra_unit_batch_and_plain(%data: tensor<1x8x128xf32>,
                                      %other: tensor<1x128xf32>,
                                      %sum_init: tensor<1x128xf32>,
                                      %mul_init: tensor<1x128xf32>)
      -> (tensor<1x128xf32>, tensor<1x128xf32>) attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %sum = linalg.reduce ins(%data : tensor<1x8x128xf32>)
        outs(%sum_init : tensor<1x128xf32>) dimensions = [1]
      (%in: f32, %acc: f32) {
        %next = arith.addf %in, %acc : f32
        linalg.yield %next : f32
      }
    %mul = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
        ins(%other, %other : tensor<1x128xf32>, tensor<1x128xf32>)
        outs(%mul_init : tensor<1x128xf32>) -> tensor<1x128xf32>
    return %sum, %mul : tensor<1x128xf32>, tensor<1x128xf32>
  }
}

// -----

// A unit first batch axis still gets a host loop; the later batch and column
// loops nest inside it and fuse with the plain sibling.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_unit_first_batch_and_plain
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [1, 1, 0, 64]
// TRANSFORM: transform.structured.tree_reduce_ra
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [1, 1, 64]
// TRANSFORM: transform.loop.fuse_sibling
// TRANSFORM: transform.structured.vectorize
// CHECK-LABEL: func.func @ra_unit_first_batch_and_plain
module attributes {hfusion.regular_tree_reduction_scope} {
  func.func @ra_unit_first_batch_and_plain(%data: tensor<1x7x8x128xf32>,
                                           %other: tensor<1x7x128xf32>,
                                           %sum_init: tensor<1x7x128xf32>,
                                           %mul_init: tensor<1x7x128xf32>)
      -> (tensor<1x7x128xf32>, tensor<1x7x128xf32>) attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %sum = linalg.reduce ins(%data : tensor<1x7x8x128xf32>)
        outs(%sum_init : tensor<1x7x128xf32>) dimensions = [2]
      (%in: f32, %acc: f32) {
        %next = arith.addf %in, %acc : f32
        linalg.yield %next : f32
      }
    %mul = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
        ins(%other, %other : tensor<1x7x128xf32>, tensor<1x7x128xf32>)
        outs(%mul_init : tensor<1x7x128xf32>) -> tensor<1x7x128xf32>
    return %sum, %mul : tensor<1x7x128xf32>, tensor<1x7x128xf32>
  }
}

// -----

// RA f32 folds set the width floor for the shared batch loop.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_and_plain_f16
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [1, 0, 64]
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} vector_length = 64
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [1, 64]
// TRANSFORM: transform.loop.fuse_sibling
// TRANSFORM: transform.structured.vectorize {{.*}} vector_sizes [1, 1, 64]
// TRANSFORM: transform.structured.vectorize {{.*}} vector_sizes [1, 64]
// CHECK-LABEL: func.func @ra_and_plain_f16
// CHECK: arith.addf {{.*}} : vector<64xf32>
// CHECK: arith.mulf {{.*}} : vector<{{(1x)?}}64xf16>
module attributes {hfusion.regular_tree_reduction_scope} {
  func.func @ra_and_plain_f16(%data: tensor<7x8x128xf16>,
                              %other: tensor<7x128xf16>,
                              %sum_init: tensor<7x128xf16>,
                              %mul_init: tensor<7x128xf16>)
      -> (tensor<7x128xf16>, tensor<7x128xf16>) attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %sum = linalg.reduce ins(%data : tensor<7x8x128xf16>)
        outs(%sum_init : tensor<7x128xf16>) dimensions = [1]
      (%in: f16, %acc: f16) {
        %next = arith.addf %in, %acc : f16
        linalg.yield %next : f16
      }
    %mul = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
        ins(%other, %other : tensor<7x128xf16>, tensor<7x128xf16>)
        outs(%mul_init : tensor<7x128xf16>) -> tensor<7x128xf16>
    return %sum, %mul : tensor<7x128xf16>, tensor<7x128xf16>
  }
}

// -----

// Both ops qualify for the RA route and have the same iteration shape. But
// the first tiles axis 0 and the second tiles axis 1. Their bounds match,
// but the two batch hosts have different axes.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_different_outer_batch
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [1, 0, 64]
// TRANSFORM: transform.structured.tree_reduce_ra
// TRANSFORM-NOT: transform.loop.fuse_sibling
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [0, 1, 64]
// TRANSFORM-NOT: transform.loop.fuse_sibling
// TRANSFORM: transform.structured.tree_reduce_ra
// TRANSFORM-NOT: transform.loop.fuse_sibling
// TRANSFORM: transform.structured.vectorize
// CHECK-LABEL: func.func @ra_different_outer_batch
// CHECK: scf.for {{.*}} -> (tensor<4x128xf32>) {
// CHECK: scf.for {{.*}} -> (tensor<4x128xf32>) {
module attributes {hfusion.regular_tree_reduction_scope} {
  func.func @ra_different_outer_batch(%x: tensor<4x4x128xf32>,
                                      %y: tensor<4x4x128xf32>,
                                      %x_init: tensor<4x128xf32>,
                                      %y_init: tensor<4x128xf32>)
      -> (tensor<4x128xf32>, tensor<4x128xf32>) attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %a = linalg.reduce ins(%x : tensor<4x4x128xf32>)
        outs(%x_init : tensor<4x128xf32>) dimensions = [1]
      (%in: f32, %acc: f32) {
        %next = arith.addf %in, %acc : f32
        linalg.yield %next : f32
      }
    %b = linalg.reduce ins(%y : tensor<4x4x128xf32>)
        outs(%y_init : tensor<4x128xf32>) dimensions = [0]
      (%in: f32, %acc: f32) {
        %next = arith.addf %in, %acc : f32
        linalg.yield %next : f32
      }
    return %a, %b : tensor<4x128xf32>, tensor<4x128xf32>
  }
}

// -----

// Plan-level contract (payload only, no interpreter): the three-step plan
// each RA shape gets — an outer parallel tile over the batch dims, a column
// split of the innermost parallel dim into vector-length chunks, and the
// structured.tree_reduce_ra op for the reduction axis.

// redDim = 0 with an inner extent wider than one vector chunk: no outer tile
// (no batch dims), a column split into VL chunks, then the custom op.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_column_split
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [0, 64]
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} vector_length = 64
module {
  func.func @ra_column_split(%arg0: tensor<64x256xf32>) -> tensor<256xf32>
      attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<256xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<256xf32>)
        -> tensor<256xf32>
    %reduced = linalg.reduce ins(%arg0 : tensor<64x256xf32>)
        outs(%init : tensor<256xf32>) dimensions = [0]
      (%in: f32, %out: f32) {
        %sum = arith.addf %in, %out : f32
        linalg.yield %sum : f32
      }
    return %reduced : tensor<256xf32>
  }
}

// -----

// A batched reduction (redDim = 1): the batch dim becomes the outer loop, the
// innermost dim is column-split, and the tree_reduce_ra op materializes the tree
// inside both.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_batched
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [1, 0, 64]
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} vector_length = 64
module {
  func.func @ra_batched(%arg0: tensor<16x128x256xf32>) -> tensor<16x256xf32>
      attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<16x256xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<16x256xf32>)
        -> tensor<16x256xf32>
    %reduced = linalg.reduce ins(%arg0 : tensor<16x128x256xf32>)
        outs(%init : tensor<16x256xf32>) dimensions = [1]
      (%in: f32, %out: f32) {
        %sum = arith.addf %in, %out : f32
        linalg.yield %sum : f32
      }
    return %reduced : tensor<16x256xf32>
  }
}

// -----

// redDim = 0 with the whole inner extent inside one vector chunk:
// the tree-reduce route applies unconditionally — the column split makes a
// single-trip loop that keeps the mask bound to a loop-dependent extent, so
// a constant-mask escape cannot happen.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_small_inner
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [0, 64]
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} vector_length = 64
// The regular-scope marker keeps the canonical [32,32] shape off the legacy
// register lane, which would otherwise preempt the AV2 lane.
module attributes {hfusion.regular_tree_reduction_scope} {
  func.func @ra_small_inner(%arg0: tensor<32x32xf32>) -> tensor<32xf32>
      attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<32xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<32xf32>)
        -> tensor<32xf32>
    %reduced = linalg.reduce ins(%arg0 : tensor<32x32xf32>)
        outs(%init : tensor<32xf32>) dimensions = [0]
      (%in: f32, %out: f32) {
        %sum = arith.addf %in, %out : f32
        linalg.yield %sum : f32
      }
    return %reduced : tensor<32xf32>
  }
}

// -----

// Promote the short column loop before emitting the tree in the batch loop.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_batched_small_inner
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [1, 0, 64]
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} vector_length = 64
module {
  func.func @ra_batched_small_inner(%arg0: tensor<16x128x6xf32>)
      -> tensor<16x6xf32>
      attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<16x6xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<16x6xf32>)
        -> tensor<16x6xf32>
    %reduced = linalg.reduce ins(%arg0 : tensor<16x128x6xf32>)
        outs(%init : tensor<16x6xf32>) dimensions = [1]
      (%in: f32, %out: f32) {
        %sum = arith.addf %in, %out : f32
        linalg.yield %sum : f32
      }
    return %reduced : tensor<16x6xf32>
  }
}

// -----

// The shared bias feeds two axis-zero reductions. Each RA tree keeps its own
// column loop when sibling fusion requires a leading batch tile.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.shared_bias_two_reduces_fused_0
// TRANSFORM: %{{[^,]+}}, %[[COL0:[^ ]+]] = transform.structured.tile_using_for {{.*}} tile_sizes [0, 64]
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} vector_length = 64
// TRANSFORM: %{{[^,]+}}, %[[COL1:[^ ]+]] = transform.structured.tile_using_for {{.*}} tile_sizes [0, 64]
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} vector_length = 64
// TRANSFORM-NOT: transform.loop.fuse_sibling %[[COL0]] into %[[COL1]]
// TRANSFORM: transform.structured.vectorize
// CHECK-LABEL: func.func private @shared_bias_two_reduces_fused_0
// CHECK-NOT: linalg.reduce
// CHECK: scf.for {{.*}} iter_args({{.*}}) -> (tensor<128xf32>) {
// CHECK: arith.addf {{.*}} vector<64xf32>
// CHECK: scf.for {{.*}} iter_args({{.*}}) -> (tensor<128xf32>) {
// CHECK: arith.addf {{.*}} vector<64xf32>
// CHECK: return
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950PR_9579">, hfusion.regular_tree_reduction_scope, hfusion.tree_reduction_selection_frozen, ssbuffer.insertionOptimization} {
  func.func private @shared_bias_two_reduces_fused_0(%arg0: tensor<128xf32>, %arg1: tensor<128x128xf32>, %arg2: tensor<128x128xf32>, %arg3: tensor<128x128xf32>, %arg4: f32, %arg5: tensor<128xf32>) -> (tensor<128xf32>, tensor<128xf32>) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %broadcasted = linalg.broadcast ins(%arg0 : tensor<128xf32>) outs(%arg1 : tensor<128x128xf32>) dimensions = [0]
    %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%arg2, %broadcasted : tensor<128x128xf32>, tensor<128x128xf32>) outs(%arg1 : tensor<128x128xf32>) -> tensor<128x128xf32>
    %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%arg3, %broadcasted : tensor<128x128xf32>, tensor<128x128xf32>) outs(%arg1 : tensor<128x128xf32>) -> tensor<128x128xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%arg5 : tensor<128xf32>) -> tensor<128xf32>
    %reduced = linalg.reduce ins(%0 : tensor<128x128xf32>) outs(%2 : tensor<128xf32>) dimensions = [0]  {hfusion.regular_tree_reduction_selected}
      (%in: f32, %init: f32) {
        %3 = arith.addf %in, %init : f32
        linalg.yield %3 : f32
      }
    %reduced_0 = linalg.reduce ins(%1 : tensor<128x128xf32>) outs(%2 : tensor<128xf32>) dimensions = [0]  {hfusion.regular_tree_reduction_selected}
      (%in: f32, %init: f32) {
        %3 = arith.addf %in, %init : f32
        linalg.yield %3 : f32
      }
    return %reduced, %reduced_0 : tensor<128xf32>, tensor<128xf32>
  }
}

// -----

// redDim = 0 with the inner extent inside one chunk, in a function that also
// has an elementwise producer feeding the reduce.  The producer-fusion
// direction (reduce → elemwise consumer) requires the consumer to share the
// producer's iteration space; a 1-D consumer — the only possible shape for a
// redDim=0 output — never fuses (measured: findBestFusedNodeForProducer
// rejects it for [32] and [64] consumers), so this topology cannot reach the
// fuseProducersIntoConsumers function-wide eliminate-single-iteration step
// that could unwind the single-trip column loop and strand the tree outside
// every labeled loop.  The reduce keeps its own labeled single-trip column
// loop and outlines as its own vector function; outline and verifier pass.
// The mask stays loop-dependent regardless of the static shape: the tiling
// materializes the column slice extent as affine.min over the loop induction
// variable, so create_mask binds a runtime tensor.dim — a constant-mask
// escape cannot happen here.
// OUTLINE-COUNT-3: func.func @prod_fused_small_inner_outlined_vf_
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.prod_fused_small_inner
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [0, 64]
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} vector_length = 64
#identity = affine_map<(d0, d1) -> (d0, d1)>
#project_first = affine_map<(d0, d1) -> (d1)>
// The regular-scope marker keeps the canonical [32,32] shape off the legacy
// register lane, which would otherwise preempt the AV2 lane.
module attributes {hfusion.regular_tree_reduction_scope} {
  func.func @prod_fused_small_inner(%arg0: tensor<32x32xf32>,
                                    %arg1: tensor<32x32xf32>)
      -> tensor<32xf32>
      attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %zero = arith.constant 0.0 : f32
    %empty2d = tensor.empty() : tensor<32x32xf32>
    %prod = linalg.generic {
        indexing_maps = [#identity, #identity],
        iterator_types = ["parallel", "parallel"]
      } ins(%arg0 : tensor<32x32xf32>) outs(%empty2d : tensor<32x32xf32>) {
      ^bb0(%in: f32, %out: f32):
        %s = arith.addf %in, %out : f32
        linalg.yield %s : f32
      } -> tensor<32x32xf32>
    %empty1d = tensor.empty() : tensor<32xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty1d : tensor<32xf32>)
        -> tensor<32xf32>
    %reduced = linalg.generic {
        indexing_maps = [#identity, #project_first],
        iterator_types = ["reduction", "parallel"]
      } ins(%prod : tensor<32x32xf32>) outs(%init : tensor<32xf32>) {
      ^bb0(%in: f32, %out: f32):
        %s = arith.addf %in, %out : f32
        linalg.yield %s : f32
      } -> tensor<32xf32>
    return %reduced : tensor<32xf32>
  }
}

// -----

// Promote the short column loop before building the buffered RA tree. The
// independent AR-to-add fusion exercises the late single-trip sweep while
// the unit batch loop must survive as the RA outline host.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_unit_short_with_ar_producer
// TRANSFORM: %[[RA:[^ ]+]] = transform.structured.match attributes {"[[RA_TAG:hfusion-auto-vectorize-target-[0-9]+]]"}
// TRANSFORM: %{{[^,]+}}, %[[RA_LOOPS:[^:]+]]:2 = transform.structured.tile_using_for %[[RA]] tile_sizes [1, 0, 64]
// TRANSFORM: transform.loop.promote_if_one_iteration %[[RA_LOOPS]]#1
// TRANSFORM: apply_patterns to %[[RA_LOOPS]]#0
// TRANSFORM: transform.apply_patterns.canonicalization
// TRANSFORM: disable_patterns = ["SimplifyTrivialLoops"]
// TRANSFORM: %[[RA_MATCH:[^ ]+]] = transform.structured.match attributes {"[[RA_TAG]]"} in %[[RA_LOOPS]]#0
// TRANSFORM: transform.structured.tree_reduce_ra %[[RA_MATCH]] vector_length = 64
// TRANSFORM: annotate %[[RA_LOOPS]]#0 "outlined-loop-target-{{[0-9]+}}"
// TRANSFORM: transform.structured.fuse_into_containing_op
// TRANSFORM: transform.structured.tile_reduction_using_for {{.*}} by tile_sizes = [0, 0, 64]
// TRANSFORM: transform.hfusion.eliminate_single_iteration_scf_for
// CHECK-LABEL: func.func @ra_unit_short_with_ar_producer(
// CHECK: scf.for {{.*}} -> (tensor<1x6xf32>) {
// CHECK: vector.transfer_write {{.*}} vector<64xf32>, tensor<1x6xf32>
// OUTLINE-LABEL: func.func @ra_unit_short_with_ar_producer_outlined_vf_0(
// OUTLINE-SAME: -> tensor<1x6xf32> attributes {hivm.vector_function
// OUTLINE: %[[RA_MASK:[^ ]+]] = vector.constant_mask [6] : vector<64xi1>
// OUTLINE: vector.mask %[[RA_MASK]] { vector.transfer_read {{.*}} tensor<1x24x6xf32>, vector<64xf32>
// OUTLINE: vector.transfer_write {{.*}} vector<64xf32>, tensor<16x64xf32>
// OUTLINE: vector.mask %[[RA_MASK]] { vector.transfer_write {{.*}} vector<64xf32>, tensor<1x6xf32>
// OUTLINE-LABEL: func.func @ra_unit_short_with_ar_producer(
// OUTLINE: func.call @ra_unit_short_with_ar_producer_outlined_vf_0({{.*}} -> tensor<1x6xf32>
module {
  func.func @ra_unit_short_with_ar_producer(
      %ra_input: tensor<1x24x6xf32>, %ra_init: tensor<1x6xf32>,
      %ar_input: tensor<4x128x64xf32>, %ar_init: tensor<4x128xf32>,
      %bias: tensor<4x128xf32>) -> (tensor<1x6xf32>, tensor<4x128xf32>)
      attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %ra = linalg.reduce ins(%ra_input : tensor<1x24x6xf32>)
        outs(%ra_init : tensor<1x6xf32>) dimensions = [1]
      (%in: f32, %acc: f32) {
        %sum = arith.addf %in, %acc : f32
        linalg.yield %sum : f32
      }
    %empty = tensor.empty() : tensor<4x128xf32>
    %ar = linalg.reduce ins(%ar_input : tensor<4x128x64xf32>)
        outs(%ar_init : tensor<4x128xf32>) dimensions = [2]
      (%in: f32, %acc: f32) {
        %sum = arith.addf %in, %acc : f32
        linalg.yield %sum : f32
      }
    %add = linalg.add ins(%ar, %bias : tensor<4x128xf32>, tensor<4x128xf32>)
        outs(%empty : tensor<4x128xf32>) -> tensor<4x128xf32>
    return %ra, %add : tensor<1x6xf32>, tensor<4x128xf32>
  }
}

// -----

// The shared host exposes the RA mask to the AR producer's slice-merging LICM.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_short_shared_input
// TRANSFORM: transform.loop.promote_if_one_iteration
// TRANSFORM: transform.structured.tree_reduce_ra
// TRANSFORM: transform.loop.fuse_sibling
// TRANSFORM: transform.loop.merge_producer_extract_uses
// OUTLINE-LABEL: func.func @ra_short_shared_input_outlined_vf_1(
// OUTLINE: %[[MASK:[^ ]+]] = vector.constant_mask [32] : vector<64xi1>
// OUTLINE: vector.mask %[[MASK]] { vector.transfer_read {{.*}} tensor<1x32x32xf32>, vector<64xf32>
module {
  func.func @ra_short_shared_input(%input: tensor<1x32x32xf32>,
                                   %bias: tensor<1x32xf32>)
      -> (tensor<1x32xf32>, tensor<1x32xf32>) attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<1x32xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x32xf32>)
        -> tensor<1x32xf32>
    %ra = linalg.reduce ins(%input : tensor<1x32x32xf32>)
        outs(%init : tensor<1x32xf32>) dimensions = [1]
      (%in: f32, %acc: f32) {
        %sum = arith.addf %in, %acc : f32
        linalg.yield %sum : f32
      }
    %ar = linalg.reduce ins(%input : tensor<1x32x32xf32>)
        outs(%empty : tensor<1x32xf32>) dimensions = [2]
      (%in: f32, %acc: f32) {
        %sum = arith.addf %in, %acc : f32
        linalg.yield %sum : f32
      }
    %add = linalg.add ins(%ar, %bias : tensor<1x32xf32>, tensor<1x32xf32>)
        outs(%empty : tensor<1x32xf32>) -> tensor<1x32xf32>
    return %ra, %add : tensor<1x32xf32>, tensor<1x32xf32>
  }
}

// -----

// In-place attestation (A): the input root is an argument of a private,
// non-entry function.  Inside the function the caller's uses are invisible,
// but VFFusion attested — before outlining, when every consumer of the
// input's memory was visible — that none exists; the attestation travels on
// the reduce op (hfusion.tree_input_reusable) and the plan emits the
// in-place tree.
// TRANSFORM-LABEL: func.func private @attested_arg_input_fused_0
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} vector_length = 64 {in_place = true}
// CHECK-LABEL: func.func private @attested_arg_input_fused_0
// CHECK-NOT: linalg.reduce
// CHECK-NOT: tensor.empty
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950PR_9579">, hfusion.regular_tree_reduction_scope, hfusion.tree_reduction_selection_frozen, ssbuffer.insertionOptimization} {
  func.func private @attested_arg_input_fused_0(%arg0: tensor<128x128xf32>, %arg1: tensor<128xf32>) -> tensor<128xf32> attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = linalg.fill ins(%cst : f32) outs(%arg1 : tensor<128xf32>) -> tensor<128xf32>
    %reduced = linalg.reduce ins(%arg0 : tensor<128x128xf32>) outs(%0 : tensor<128xf32>) dimensions = [0]  {hfusion.regular_tree_reduction_selected, hfusion.tree_input_reusable}
      (%in: f32, %init: f32) {
        %1 = arith.addf %in, %init : f32
        linalg.yield %1 : f32
      }
    return %reduced : tensor<128xf32>
  }
}

// -----

// Unattested argument root (B): same shape as (A) without the attestation.
// The caller's uses are invisible from inside the outlined function, so
// without VFFusion's word the tree keeps the buffered route: the flag stays
// at its default and the working tensor is materialized.
// TRANSFORM-LABEL: func.func private @unattested_arg_input_fused_0
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} vector_length = 64
// TRANSFORM-NOT: {{in_place}}
// CHECK-LABEL: func.func private @unattested_arg_input_fused_0
// CHECK-NOT: linalg.reduce
// CHECK: tensor.empty
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950PR_9579">, hfusion.regular_tree_reduction_scope, hfusion.tree_reduction_selection_frozen, ssbuffer.insertionOptimization} {
  func.func private @unattested_arg_input_fused_0(%arg0: tensor<128x128xf32>, %arg1: tensor<128xf32>) -> tensor<128xf32> attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = linalg.fill ins(%cst : f32) outs(%arg1 : tensor<128xf32>) -> tensor<128xf32>
    %reduced = linalg.reduce ins(%arg0 : tensor<128x128xf32>) outs(%0 : tensor<128xf32>) dimensions = [0]  {hfusion.regular_tree_reduction_selected}
      (%in: f32, %init: f32) {
        %1 = arith.addf %in, %init : f32
        linalg.yield %1 : f32
      }
    return %reduced : tensor<128xf32>
  }
}

// -----

// Entry-kernel argument root (C): host-visible input, never reusable — the
// attestation is rejected even when present, because VFFusion never issues
// one for argument roots and a hand-written one must not open the door.
// TRANSFORM-LABEL: func.func @entry_arg_input
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} vector_length = 64
// TRANSFORM-NOT: {{in_place}}
// CHECK-LABEL: func.func @entry_arg_input
// CHECK-NOT: linalg.reduce
// CHECK: tensor.empty
module {
  func.func @entry_arg_input(%arg0: tensor<128x128xf32>) -> tensor<128xf32>
      attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %zero = arith.constant 0.0 : f32
    %empty = tensor.empty() : tensor<128xf32>
    %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<128xf32>)
        -> tensor<128xf32>
    %reduced = linalg.reduce ins(%arg0 : tensor<128x128xf32>)
        outs(%init : tensor<128xf32>) dimensions = [0]  {hfusion.regular_tree_reduction_selected, hfusion.tree_input_reusable}
      (%in: f32, %acc: f32) {
        %sum = arith.addf %in, %acc : f32
        linalg.yield %sum : f32
      }
    return %reduced : tensor<128xf32>
  }
}

// -----

// Shared op-produced input (D): two reduces consume the same elementwise
// result inside one function — the user walk sees the sibling reduce outside
// its own chain and keeps both trees buffered, attestation or not.
// TRANSFORM-LABEL: func.func private @shared_input_two_reduces_fused_0
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} vector_length = 64
// TRANSFORM-NOT: {{in_place}}
// CHECK-LABEL: func.func private @shared_input_two_reduces_fused_0
// CHECK-NOT: linalg.reduce
// CHECK: tensor.empty
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 2031616 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-c310">>>, hacc.target = #hacc.target<"Ascend950PR_9579">, hfusion.regular_tree_reduction_scope, hfusion.tree_reduction_selection_frozen, ssbuffer.insertionOptimization} {
  func.func private @shared_input_two_reduces_fused_0(%arg0: tensor<128x128xf32>, %arg1: tensor<128x128xf32>, %arg2: tensor<128xf32>, %arg3: tensor<128xf32>) -> (tensor<128xf32>, tensor<128xf32>) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %t = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%arg0, %arg0 : tensor<128x128xf32>, tensor<128x128xf32>) outs(%arg1 : tensor<128x128xf32>) -> tensor<128x128xf32>
    %f0 = linalg.fill ins(%cst : f32) outs(%arg2 : tensor<128xf32>) -> tensor<128xf32>
    %f1 = linalg.fill ins(%cst : f32) outs(%arg3 : tensor<128xf32>) -> tensor<128xf32>
    %reduced = linalg.reduce ins(%t : tensor<128x128xf32>) outs(%f0 : tensor<128xf32>) dimensions = [0]  {hfusion.regular_tree_reduction_selected, hfusion.tree_input_reusable}
      (%in: f32, %init: f32) {
        %0 = arith.addf %in, %init : f32
        linalg.yield %0 : f32
      }
    %reduced_0 = linalg.reduce ins(%t : tensor<128x128xf32>) outs(%f1 : tensor<128xf32>) dimensions = [0]  {hfusion.regular_tree_reduction_selected, hfusion.tree_input_reusable}
      (%in: f32, %init: f32) {
        %0 = arith.addf %in, %init : f32
        linalg.yield %0 : f32
      }
    return %reduced, %reduced_0 : tensor<128xf32>, tensor<128xf32>
  }
}

// -----

// Narrow (f16) attested argument root (E): the in-place decision alone would
// accept this candidate (exclusive chain + VFFusion attestation), but the
// in-place route folds f32 partials back into the input rows, which a narrow
// row cannot hold -- so a narrow candidate keeps the buffered route (a
// private f32 working tensor).  The accumulator side still reads f16, merges
// in f32 and truncates on write.
// TRANSFORM-LABEL: func.func private @attested_f16_arg_input_fused_0
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [0, 64]
// TRANSFORM: transform.structured.tree_reduce_ra {{.*}} vector_length = 64
// TRANSFORM-NOT: {{in_place}}
// CHECK-LABEL: func.func private @attested_f16_arg_input_fused_0
// CHECK-NOT: linalg.reduce
// CHECK: tensor.empty
module {
  func.func private @attested_f16_arg_input_fused_0(%arg0: tensor<32x64xf16>, %arg1: tensor<64xf16>) -> tensor<64xf16> attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f16
    %0 = linalg.fill ins(%cst : f16) outs(%arg1 : tensor<64xf16>) -> tensor<64xf16>
    %reduced = linalg.reduce ins(%arg0 : tensor<32x64xf16>) outs(%0 : tensor<64xf16>) dimensions = [0]  {hfusion.regular_tree_reduction_selected, hfusion.tree_input_reusable}
      (%in: f16, %init: f16) {
        %1 = arith.addf %in, %init : f16
        linalg.yield %1 : f16
      }
    return %reduced : tensor<64xf16>
  }
}

// -----

// A selected RA and an axis-zero legacy split expose different outer axes.
// LEGACY-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_with_legacy_split
// LEGACY: transform.structured.tree_reduce_ra
// LEGACY: transform.structured.split_reduction
// LEGACY-NOT: transform.loop.fuse_sibling
// LEGACY: transform.structured.vectorize
module {
  func.func @ra_with_legacy_split(%data: tensor<7x24x128xf32>,
                                  %ra_init: tensor<7x128xf32>,
                                  %split_init: tensor<24x128xf32>)
      -> (tensor<7x128xf32>, tensor<24x128xf32>) attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %ra = linalg.reduce ins(%data : tensor<7x24x128xf32>)
        outs(%ra_init : tensor<7x128xf32>) dimensions = [1]
      (%value: f32, %acc: f32) {
        %next = arith.addf %value, %acc : f32
        linalg.yield %next : f32
      }
    %split = linalg.reduce ins(%data : tensor<7x24x128xf32>)
        outs(%split_init : tensor<24x128xf32>) dimensions = [0]
      (%value: f32, %acc: f32) {
        %next = arith.addf %value, %acc : f32
        linalg.yield %next : f32
      }
    return %ra, %split : tensor<7x128xf32>, tensor<24x128xf32>
  }
}

// -----

// VSSTB's multi-axis tile must not enlarge a selected RA's batch slice.
// TRANSFORM-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_with_vsstb
// TRANSFORM: transform.structured.tile_using_for {{.*}} tile_sizes [1, 0, 1, 64]
// TRANSFORM: transform.structured.tree_reduce_ra
// TRANSFORM: annotate {{.*}} "unroll_for_vsstb"
// TRANSFORM-NOT: transform.loop.fuse_sibling
// TRANSFORM: transform.structured.vectorize
module attributes {hfusion.regular_tree_reduction_scope} {
  func.func @ra_with_vsstb(%data: tensor<7x3x80x8xf32>,
                          %transpose_input: tensor<7x16x8xf32>,
                          %ra_init: tensor<7x80x8xf32>,
                          %transpose_init: tensor<16x7x8xf32>)
      -> (tensor<7x80x8xf32>, tensor<16x7x8xf32>) attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %ra = linalg.reduce ins(%data : tensor<7x3x80x8xf32>)
        outs(%ra_init : tensor<7x80x8xf32>) dimensions = [1]
      (%value: f32, %acc: f32) {
        %next = arith.addf %value, %acc : f32
        linalg.yield %next : f32
      }
    %transpose = linalg.transpose ins(%transpose_input : tensor<7x16x8xf32>)
        outs(%transpose_init : tensor<16x7x8xf32>) permutation = [1, 0, 2]
    return %ra, %transpose : tensor<7x80x8xf32>, tensor<16x7x8xf32>
  }
}

// -----

// The two tree producers feed an ordinary add through identity maps. After the
// first producer joins the node, the second tree must keep its own loop.
// LEGACY-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_producer_into_split_node
// LEGACY-NOT: transform.structured.fuse_into_containing_op
// LEGACY: transform.structured.tree_reduce_ra
// LEGACY: transform.structured.fuse_into_containing_op
// LEGACY-NOT: transform.structured.fuse_into_containing_op
// LEGACY: transform.structured.split_reduction
// LEGACY-NOT: transform.structured.fuse_into_containing_op
module {
  func.func @ra_producer_into_split_node(%split_input: tensor<4x8x64xf32>,
                                        %ra_input: tensor<4x32x64xf32>,
                                        %split_init: tensor<4x64xf32>,
                                        %ra_init: tensor<4x64xf32>,
                                        %out: tensor<4x64xf32>)
      -> tensor<4x64xf32> attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %split = linalg.reduce ins(%split_input : tensor<4x8x64xf32>)
        outs(%split_init : tensor<4x64xf32>) dimensions = [1]
      (%value: f32, %acc: f32) {
        %next = arith.addf %value, %acc : f32
        linalg.yield %next : f32
      }
    %ra = linalg.reduce ins(%ra_input : tensor<4x32x64xf32>)
        outs(%ra_init : tensor<4x64xf32>) dimensions = [1]
      (%value: f32, %acc: f32) {
        %next = arith.addf %value, %acc : f32
        linalg.yield %next : f32
      }
    %sum = linalg.add ins(%split, %ra : tensor<4x64xf32>, tensor<4x64xf32>)
        outs(%out : tensor<4x64xf32>) -> tensor<4x64xf32>
    return %sum : tensor<4x64xf32>
  }
}

// -----

// LEGACY-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.split_producer_into_ra_node
// LEGACY-NOT: transform.structured.fuse_into_containing_op
// LEGACY: transform.structured.split_reduction
// LEGACY: transform.structured.fuse_into_containing_op
// LEGACY-NOT: transform.structured.fuse_into_containing_op
// LEGACY: transform.structured.tree_reduce_ra
// LEGACY-NOT: transform.structured.fuse_into_containing_op
module {
  func.func @split_producer_into_ra_node(%ra_input: tensor<4x32x64xf32>,
                                        %split_input: tensor<4x8x64xf32>,
                                        %ra_init: tensor<4x64xf32>,
                                        %split_init: tensor<4x64xf32>,
                                        %out: tensor<4x64xf32>)
      -> tensor<4x64xf32> attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %ra = linalg.reduce ins(%ra_input : tensor<4x32x64xf32>)
        outs(%ra_init : tensor<4x64xf32>) dimensions = [1]
      (%value: f32, %acc: f32) {
        %next = arith.addf %value, %acc : f32
        linalg.yield %next : f32
      }
    %split = linalg.reduce ins(%split_input : tensor<4x8x64xf32>)
        outs(%split_init : tensor<4x64xf32>) dimensions = [1]
      (%value: f32, %acc: f32) {
        %next = arith.addf %value, %acc : f32
        linalg.yield %next : f32
      }
    %sum = linalg.add ins(%ra, %split : tensor<4x64xf32>, tensor<4x64xf32>)
        outs(%out : tensor<4x64xf32>) -> tensor<4x64xf32>
    return %sum : tensor<4x64xf32>
  }
}

// -----

// LEGACY-LABEL: transform.sequence {{.*}}auto_vectorize_v2.transform.ra_producer_into_ra_node
// LEGACY-NOT: transform.structured.fuse_into_containing_op
// LEGACY: transform.structured.tree_reduce_ra
// LEGACY: transform.structured.fuse_into_containing_op
// LEGACY-NOT: transform.structured.fuse_into_containing_op
// LEGACY: transform.structured.tree_reduce_ra
// LEGACY-NOT: transform.structured.fuse_into_containing_op
module {
  func.func @ra_producer_into_ra_node(%lhs: tensor<4x32x64xf32>,
                                     %rhs: tensor<4x24x64xf32>,
                                     %lhs_init: tensor<4x64xf32>,
                                     %rhs_init: tensor<4x64xf32>,
                                     %out: tensor<4x64xf32>)
      -> tensor<4x64xf32> attributes {
        hacc.entry,
        hacc.function_kind = #hacc.function_kind<DEVICE>,
        hfusion.fusion_kind = #hfusion.fusion_kind<ANY_PBR>
      } {
    %ra0 = linalg.reduce ins(%lhs : tensor<4x32x64xf32>)
        outs(%lhs_init : tensor<4x64xf32>) dimensions = [1]
      (%value: f32, %acc: f32) {
        %next = arith.addf %value, %acc : f32
        linalg.yield %next : f32
      }
    %ra1 = linalg.reduce ins(%rhs : tensor<4x24x64xf32>)
        outs(%rhs_init : tensor<4x64xf32>) dimensions = [1]
      (%value: f32, %acc: f32) {
        %next = arith.addf %value, %acc : f32
        linalg.yield %next : f32
      }
    %sum = linalg.add ins(%ra0, %ra1 : tensor<4x64xf32>, tensor<4x64xf32>)
        outs(%out : tensor<4x64xf32>) -> tensor<4x64xf32>
    return %sum : tensor<4x64xf32>
  }
}
