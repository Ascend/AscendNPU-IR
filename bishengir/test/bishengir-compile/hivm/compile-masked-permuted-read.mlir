// REQUIRES: hivmc
// RUN: bishengir-compile %s --target=Ascend950PR_9579 \
// RUN:   --enable-hfusion-compile=false --enable-hivm-compile=true -o %t.o
// RUN: test -s %t.o

// Compile a masked permuted read through the native HIVM pipeline, bypassing
// Mask lowering, with inner padding 7 and a runtime outer passthru.
#ub = #hivm.address_space<ub>
#gm = #hivm.address_space<gm>

module {
  func.func @masked_read_passthru(%src: memref<4096xi8, #ub>, %dst: memref<256xi8, #ub>)
      attributes {hivm.vector_function, no_inline} {
    %c0 = arith.constant 0 : index
    %padding = arith.constant 7 : i8
    %view = memref.reinterpret_cast %src to offset: [0], sizes: [200, 1], strides: [16, 1]
        : memref<4096xi8, #ub>
          to memref<200x1xi8, strided<[16, 1]>, #ub>
    %mask = vector.constant_mask [200, 1] : vector<256x1xi1>
    %inner = vector.constant_mask [199, 1] : vector<256x1xi1>
    %passthru_data = vector.load %src[%c0] : memref<4096xi8, #ub>, vector<256xi8>
    %passthru = vector.shape_cast %passthru_data : vector<256xi8> to vector<1x256xi8>
    %result = vector.mask %mask, %passthru {
      vector.transfer_read %view[%c0, %c0], %padding, %inner
          {in_bounds = [true, true], permutation_map = affine_map<(d0, d1) -> (d1, d0)>}
          : memref<200x1xi8, strided<[16, 1]>, #ub>, vector<1x256xi8>
    } : vector<256x1xi1> -> vector<1x256xi8>
    %flat = vector.shape_cast %result : vector<1x256xi8> to vector<256xi8>
    vector.store %flat, %dst[%c0] : memref<256xi8, #ub>, vector<256xi8>
    return
  }

  func.func @kernel(%input: memref<4096xi8, #gm>, %output: memref<256xi8, #gm>)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %src = memref.alloc() : memref<4096xi8, #ub>
    %dst = memref.alloc() : memref<256xi8, #ub>
    hivm.hir.load ins(%input : memref<4096xi8, #gm>)
        outs(%src : memref<4096xi8, #ub>)
    func.call @masked_read_passthru(%src, %dst) {hivm.vector_function, no_inline}
        : (memref<4096xi8, #ub>, memref<256xi8, #ub>) -> ()
    hivm.hir.store ins(%dst : memref<256xi8, #ub>)
        outs(%output : memref<256xi8, #gm>)
    return
  }
}
