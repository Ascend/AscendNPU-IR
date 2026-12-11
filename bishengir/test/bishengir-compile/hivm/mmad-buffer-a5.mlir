// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-auto-multi-buffer=false --disable-hivm-auto-inject-sync=true --enable-triton-kernel-compile=true --enable-hivm-compile=true --disable-hivm-tensor-compile=true --only-run-hivm-pipeline=true -o %t.mlir
// RUN: FileCheck %s --input-file=%t.mlir

// Issue #911: buffer-form matmul must survive the A5 tensor optimization
// pipeline. Include the six grid arguments required by Triton kernel mode.
// Unlike the crash-only reproducer, initialize A/B and write C back to GM so
// memory planning can verify the complete pipeline. Stop before device codegen
// so this test does not require the CANN toolchain or an NPU.
// CHECK-LABEL: llvm.func @main(
// CHECK: llvm.call @nd2nz_half(
// CHECK: llvm.call @nd2nz_half(
// CHECK: llvm.call @mma_tile_half_to_float_tb(
// CHECK: llvm.call @mma_tile_half_to_float_tb(
// CHECK: llvm.call @fixpipe_nz2nd_float_to_float_4d_to_2d_gm(
// CHECK: llvm.return
module attributes {
  hivm.module_core_type = #hivm.module_core_type<AIC>, memref.memref_as_ptr
} {
  func.func @main(
      %arg3: memref<128x32xf16, #hivm.address_space<gm>>,
      %arg4: memref<64x32xf16, #hivm.address_space<gm>>,
      %arg5: memref<128x64xf32, #hivm.address_space<gm>>,
      %nx: i32, %ny: i32, %nz: i32, %px: i32, %py: i32, %pz: i32)
      attributes {hacc.entry,
                  hacc.function_kind = #hacc.function_kind<DEVICE>,
                  hivm.func_core_type = #hivm.func_core_type<AIC>,
                  mix_mode = "aic"} {
    %c64 = arith.constant 64 : index
    %c32 = arith.constant 32 : index
    %c128 = arith.constant 128 : index
    %true = arith.constant true
    %false = arith.constant false
    %a = memref.alloc() : memref<128x32xf16, strided<[32, 1]>, #hivm.address_space<cbuf>>
    %b = memref.alloc() : memref<64x32xf16, strided<[32, 1]>, #hivm.address_space<cbuf>>
    %c = memref.alloc() : memref<128x64xf32, strided<[64, 1]>, #hivm.address_space<cc>>
    hivm.hir.load
      ins(%arg3 : memref<128x32xf16, #hivm.address_space<gm>>)
      outs(%a : memref<128x32xf16, strided<[32, 1]>, #hivm.address_space<cbuf>>)
    hivm.hir.load
      ins(%arg4 : memref<64x32xf16, #hivm.address_space<gm>>)
      outs(%b : memref<64x32xf16, strided<[32, 1]>, #hivm.address_space<cbuf>>)
    hivm.hir.mmadL1 {b_transpose}
      ins(%a, %b, %true, %c128, %c32, %c64 :
          memref<128x32xf16, strided<[32, 1]>, #hivm.address_space<cbuf>>,
          memref<64x32xf16, strided<[32, 1]>, #hivm.address_space<cbuf>>,
          i1, index, index, index)
      outs(%c : memref<128x64xf32, strided<[64, 1]>, #hivm.address_space<cc>>)
    // Accumulation must also survive NormalizeMatmul's tensor-only rewrites.
    hivm.hir.mmadL1 {b_transpose}
      ins(%a, %b, %false, %c128, %c32, %c64 :
          memref<128x32xf16, strided<[32, 1]>, #hivm.address_space<cbuf>>,
          memref<64x32xf16, strided<[32, 1]>, #hivm.address_space<cbuf>>,
          i1, index, index, index)
      outs(%c : memref<128x64xf32, strided<[64, 1]>, #hivm.address_space<cc>>)
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%c : memref<128x64xf32, strided<[64, 1]>, #hivm.address_space<cc>>)
      outs(%arg5 : memref<128x64xf32, #hivm.address_space<gm>>)
    return
  }
}
