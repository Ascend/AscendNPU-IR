// REQUIRES: hivmc
// RUN: bishengir-compile %s --target=Ascend950PR_9579 --enable-triton-kernel-compile=true \
// RUN:   --enable-tla-mode=true --disable-hivm-auto-inject-sync=true --disable-auto-inject-block-sync=true \
// RUN:   --mlir-disable-threading --mlir-print-ir-before=hivm-plan-memory --mlir-print-ir-after=hivm-plan-memory \
// RUN:   --save-temps=%t.saved -o %t.o > %t.log 2>&1
// RUN: FileCheck %s --check-prefix=LAYOUT --input-file=%t.log
// RUN: FileCheck %s --check-prefix=PLAN --input-file=%t.log
// RUN: FileCheck %s --check-prefix=LOWER --input-file=%t.saved/module.hivm.opt.mlir
// RUN: test -s %t.o

#gm = #hivm.address_space<gm>
#l1 = #hivm.address_space<cbuf>
#ca = #hivm.address_space<ca>
#cb = #hivm.address_space<cb>
#cc = #hivm.address_space<cc>

module attributes {hacc.mode = "tla", hivm.module_core_type = #hivm.module_core_type<AIC>} {
  func.func @logical_copies(%gm: memref<64x96xf16, #gm>, %gm_t: memref<32x48xf16, #gm>,
      %gm_bf: memref<32x48xbf16, #gm>, %gm_f: memref<48x32xf32, #gm>,
      %gx: i32, %gy: i32, %gz: i32, %px: i32, %py: i32, %pz: i32)
      attributes {global_kernel = "local", parallel_mode = "simd", mix_mode = "mix",
                  hivm.func_core_type = #hivm.func_core_type<AIC>} {
    scope.scope : () -> () {
      // Parent pitches and tile origins differ on the two sides of this copy.
      // LAYOUT: IR Dump Before PlanMemory
      // LAYOUT-LABEL: func.func @logical_copies
      // LAYOUT: hivm.hir.nd2nz
      // LAYOUT-SAME: outs(%{{.*}} : memref<6x4x16x16xf16, #hivm.address_space<cbuf>>)
      // LAYOUT: hivm.hir.l12l0
      // LAYOUT-SAME: memref<2x3x16x16xf16, strided<[1024, 256, 16, 1], offset: 2304>, #hivm.address_space<cbuf>>
      // LAYOUT-SAME: memref<2x3x16x16xf16, strided<[1536, 256, 16, 1], offset: 2048>, #hivm.address_space<ca>>
      // PLAN: IR Dump After PlanMemory
      // PLAN-DAG: hivm.hir.pointer_cast({{.*}}) : memref<6x4x16x16xf16, #hivm.address_space<cbuf>>
      // PLAN-DAG: hivm.hir.pointer_cast({{.*}}) : memref<4x6x16x16xf16, #hivm.address_space<ca>>
      // LOWER-LABEL: func.func @logical_copies
      // LOWER: call @nd2nz_half(
      // LOWER: hivm.hir.pipe_barrier[<PIPE_ALL>]
      // LOWER: call @l12l0_cbuf_to_ca_half(
      %s = memref.alloc() : memref<64x96xf16, #l1>
      %d = memref.alloc() : memref<96x64xf16, #ca>
      memref.copy %gm, %s : memref<64x96xf16, #gm> to memref<64x96xf16, #l1>
      %sv = memref.subview %s[16, 32] [48, 32] [1, 1] : memref<64x96xf16, #l1> to memref<48x32xf16, strided<[96, 1], offset: 1568>, #l1>
      %dv = memref.subview %d[32, 16] [48, 32] [1, 1] : memref<96x64xf16, #ca> to memref<48x32xf16, strided<[64, 1], offset: 2064>, #ca>
      hivm.hir.pipe_barrier[<PIPE_ALL>]
      hivm.hir.l12l0 ins(%sv : memref<48x32xf16, strided<[96, 1], offset: 1568>, #l1>)
        outs(%dv : memref<48x32xf16, strided<[64, 1], offset: 2064>, #ca>)
        {k_part_idx = 0, k_part = 32, k_part_ceil = 32, k_part_loop = 1, k_part_actual = 32, m = 48}
      hivm.hir.pipe_barrier[<PIPE_ALL>]

      // A matching hint describes L1 as [M,K], while GM supplies [K,M].
      // LAYOUT: hivm.hir.nd2nz
      // LAYOUT-SAME: l2_cache_mode = 2
      // LAYOUT-SAME: memref<32x48xf16, #hivm.address_space<gm>>
      // LAYOUT-SAME: memref<3x2x16x16xf16, #hivm.address_space<cbuf>>
      // LAYOUT: hivm.hir.l12l0
      // LAYOUT-SAME: memref<3x2x16x16xf16, #hivm.address_space<cbuf>>
      // LAYOUT-SAME: memref<2x3x16x16xf16, #hivm.address_space<ca>>
      // LOWER: call @l12l0_cbuf_to_ca_half_transpose(
      %hint = memref.alloc() {hivm.fractal_layout = "nZ"} : memref<48x32xf16, #l1>
      %ha = memref.alloc() : memref<48x32xf16, #ca>
      hivm.hir.nd2nz {dst_continuous, l2_cache_mode = 2 : i32}
        ins(%gm_t : memref<32x48xf16, #gm>) outs(%hint : memref<48x32xf16, #l1>)
      hivm.hir.pipe_barrier[<PIPE_ALL>]
      hivm.hir.l12l0 ins(%hint : memref<48x32xf16, #l1>) outs(%ha : memref<48x32xf16, #ca>)
        {k_part_idx = 0, k_part = 32, k_part_ceil = 32, k_part_loop = 1, k_part_actual = 32, m = 48, is_transposed = true}
      hivm.hir.pipe_barrier[<PIPE_ALL>]

      // The same unhinted L1 can feed A transposed and B plain. MMAD must see
      // both rewritten L0 operands, along with the original physical L0C.
      // LAYOUT: hivm.hir.l12l0
      // LAYOUT-SAME: memref<3x2x16x16xbf16, #hivm.address_space<cbuf>>
      // LAYOUT-SAME: memref<2x3x16x16xbf16, #hivm.address_space<ca>>
      // LAYOUT: hivm.hir.l12l0
      // LAYOUT-SAME: memref<3x2x16x16xbf16, #hivm.address_space<cbuf>>
      // LAYOUT-SAME: memref<2x3x16x16xbf16, #hivm.address_space<cb>>
      // LOWER: call @l12l0_cbuf_to_ca_bfloat16_t_transpose(
      // LOWER: call @l12l0_cbuf_to_cb_bfloat16_t(
      // LOWER: call @mmadl0_a5_bfloat16_t_to_float(
      %bs = memref.alloc() : memref<32x48xbf16, #l1>
      %ba = memref.alloc() : memref<48x32xbf16, #ca>
      %bb = memref.alloc() : memref<32x48xbf16, #cb>
      %acc = memref.alloc() : memref<3x3x16x16xf32, #cc>
      hivm.hir.nd2nz {dst_continuous} ins(%gm_bf : memref<32x48xbf16, #gm>) outs(%bs : memref<32x48xbf16, #l1>)
      hivm.hir.pipe_barrier[<PIPE_ALL>]
      hivm.hir.l12l0 ins(%bs : memref<32x48xbf16, #l1>) outs(%ba : memref<48x32xbf16, #ca>)
        {k_part_idx = 0, k_part = 32, k_part_ceil = 32, k_part_loop = 1, k_part_actual = 32, m = 48, is_transposed = true}
      hivm.hir.l12l0 ins(%bs : memref<32x48xbf16, #l1>) outs(%bb : memref<32x48xbf16, #cb>)
        {k_part_idx = 0, k_part = 32, k_part_ceil = 32, k_part_loop = 1, k_part_actual = 32, m = 48}
      hivm.hir.pipe_barrier[<PIPE_ALL>]
      %mn = arith.constant 48 : index
      %k = arith.constant 32 : index
      %false = arith.constant false
      %true = arith.constant true
      hivm.hir.mmadL0 ins(%ba, %bb, %mn, %k, %mn, %false, %false, %true :
        memref<48x32xbf16, #ca>, memref<32x48xbf16, #cb>, index, index, index, i1, i1, i1)
        outs(%acc : memref<3x3x16x16xf32, #cc>)
      hivm.hir.pipe_barrier[<PIPE_ALL>]

      // Unhinted [N,K] transposed to B, with 8 floats per C0.
      // LAYOUT: hivm.hir.l12l0
      // LAYOUT-SAME: memref<4x3x16x8xf32, #hivm.address_space<cbuf>>
      // LAYOUT-SAME: memref<4x3x16x8xf32, #hivm.address_space<cb>>
      // LOWER: call @l12l0_cbuf_to_cb_float_transpose(
      %fs = memref.alloc() : memref<48x32xf32, #l1>
      %fb = memref.alloc() : memref<32x48xf32, #cb>
      hivm.hir.nd2nz {dst_continuous} ins(%gm_f : memref<48x32xf32, #gm>) outs(%fs : memref<48x32xf32, #l1>)
      hivm.hir.pipe_barrier[<PIPE_ALL>]
      hivm.hir.l12l0 ins(%fs : memref<48x32xf32, #l1>) outs(%fb : memref<32x48xf32, #cb>)
        {k_part_idx = 0, k_part = 32, k_part_ceil = 32, k_part_loop = 1, k_part_actual = 32, m = 48, is_transposed = true}
      hivm.hir.pipe_barrier[<PIPE_ALL>]

      // Existing physical operands in the same function keep their descriptors.
      // LAYOUT: hivm.hir.l12l0
      // LAYOUT-SAME: memref<4x3x16x8xf32, #hivm.address_space<cbuf>>
      // LAYOUT-SAME: memref<4x3x16x8xf32, #hivm.address_space<ca>>
      // LOWER: call @l12l0_cbuf_to_ca_float(
      %ps = memref.alloc() : memref<4x3x16x8xf32, #l1>
      %pa = memref.alloc() : memref<4x3x16x8xf32, #ca>
      hivm.hir.nd2nz {dst_continuous} ins(%gm_f : memref<48x32xf32, #gm>) outs(%ps : memref<4x3x16x8xf32, #l1>)
      hivm.hir.pipe_barrier[<PIPE_ALL>]
      hivm.hir.l12l0 ins(%ps : memref<4x3x16x8xf32, #l1>) outs(%pa : memref<4x3x16x8xf32, #ca>)
        {k_part_idx = 0, k_part = 32, k_part_ceil = 32, k_part_loop = 1, k_part_actual = 32, m = 48}
      hivm.hir.pipe_barrier[<PIPE_ALL>]
      scope.return
    } {hivm.tcore_type = #hivm.tcore_type<CUBE>}
    return
  }
}
