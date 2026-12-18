// RUN: bishengir-opt %s --split-input-file --verify-diagnostics

func.func @valid(%src: memref<16xf32>, %dst: memref<16xf32>) {
  hivm.hir.vabs ins(%src : memref<16xf32>) outs(%dst : memref<16xf32>)
  hivm.hir.vabs {hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%src : memref<16xf32>) outs(%dst : memref<16xf32>)
  %either = hivm.hir.get_block_idx {hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>} -> i64
  %c = hivm.hir.get_block_idx {hivm.tcore_type = #hivm.tcore_type<CUBE>} -> i64
  %v = hivm.hir.get_block_idx {hivm.tcore_type = #hivm.tcore_type<VECTOR>} -> i64
  return
}

// -----

func.func @vector_marked_either(%src: memref<16xf32>, %dst: memref<16xf32>) {
  // expected-error @+1 {{requires VECTOR execution but hivm.tcore_type specifies CUBE_OR_VECTOR}}
  hivm.hir.vabs {hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>} ins(%src : memref<16xf32>) outs(%dst : memref<16xf32>)
  return
}

// -----

func.func @vector_marked_cube(%src: memref<16xf32>, %dst: memref<16xf32>) {
  // expected-error @+1 {{requires VECTOR execution but hivm.tcore_type specifies CUBE}}
  hivm.hir.vabs {hivm.tcore_type = #hivm.tcore_type<CUBE>} ins(%src : memref<16xf32>) outs(%dst : memref<16xf32>)
  return
}

// -----

func.func @vector_marked_both(%src: memref<16xf32>, %dst: memref<16xf32>) {
  // expected-error @+1 {{requires VECTOR execution but hivm.tcore_type specifies CUBE_AND_VECTOR}}
  hivm.hir.vabs {hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>} ins(%src : memref<16xf32>) outs(%dst : memref<16xf32>)
  return
}

// -----

func.func @invalid_annotation(%src: memref<16xf32>, %dst: memref<16xf32>) {
  // expected-error @+1 {{expected #hivm.tcore_type for 'hivm.tcore_type'}}
  hivm.hir.vabs {hivm.tcore_type = "VECTOR"} ins(%src : memref<16xf32>) outs(%dst : memref<16xf32>)
  return
}

// -----

!acc = memref<8x1x16x16xf32, #hivm.address_space<cc>>
!ub = memref<8x128xf32, #hivm.address_space<ub>>

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // Writing UB does not change the execution core of fixpipe.
  func.func @cube_to_ub(%acc: !acc, %dst: !ub) {
    hivm.hir.fixpipe {c0_pad_en = true, dma_mode = #hivm.dma_mode<nz2nd>, hivm.tcore_type = #hivm.tcore_type<CUBE>} ins(%acc : !acc) outs(%dst : !ub) dual_dst_mode = <ROW_SPLIT>
    return
  }

  func.func @cube_marked_vector(%acc: !acc, %dst: !ub) {
    // expected-error @+1 {{requires CUBE execution but hivm.tcore_type specifies VECTOR}}
    hivm.hir.fixpipe {c0_pad_en = true, dma_mode = #hivm.dma_mode<nz2nd>, hivm.tcore_type = #hivm.tcore_type<VECTOR>} ins(%acc : !acc) outs(%dst : !ub) dual_dst_mode = <ROW_SPLIT>
    return
  }
}
