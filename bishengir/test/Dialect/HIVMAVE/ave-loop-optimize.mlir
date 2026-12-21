// RUN: bishengir-opt -ave-loop-optimize %s -o %t.mlir
// RUN: cat %t.mlir | FileCheck %s

// CHECK-LABEL: func.func @causal_conv1d_update_kernel_bdt_fwd_outlined_vf_3
// The merge is rejected because the source rows are not contiguous. Keep the
// original pass behavior and unroll the widening loop without merging loads.
// CHECK: scf.for {{.*}} = %c0 to %c256 step %c128
// CHECK-COUNT-2: ave.hir.vload <NORM> {{.*}} {ave.unaligned_ub_access = #ave.unaligned_ub_access} : {{.*}} into vector<64xf16>
// CHECK-NOT: vector<128xf16>
// CHECK-NOT: ave.hir.vintlv
func.func @causal_conv1d_update_kernel_bdt_fwd_outlined_vf_3(
    %arg0: memref<32x4xf16, #hivm.address_space<ub>>,
    %arg1: index,
    %arg2: memref<32x256xf32, #hivm.address_space<ub>>,
    %arg3: memref<32x259xf16, #hivm.address_space<ub>>,
    %arg4: memref<32x256xf32, #hivm.address_space<ub>>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %c64 = arith.constant 64 : index
  %c256 = arith.constant 256 : index
  %c0 = arith.constant 0 : index
  scf.for %arg5 = %c0 to %c32 step %c1 {
    %subview = memref.subview %arg0[%arg5, %arg1] [1, 1] [1, 1] : memref<32x4xf16, #hivm.address_space<ub>> to memref<1xf16, strided<[4], offset: ?>, #hivm.address_space<ub>>
    scf.for %arg6 = %c0 to %c256 step %c64 {
      %subview_0 = memref.subview %arg2[%arg5, %arg6] [1, 64] [1, 1] : memref<32x256xf32, #hivm.address_space<ub>> to memref<1x64xf32, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>
      %0 = affine.apply affine_map<()[s0, s1] -> (s0 + s1)>()[%arg6, %arg1]
      %subview_1 = memref.subview %arg3[%arg5, %0] [1, 64] [1, 1] : memref<32x259xf16, #hivm.address_space<ub>> to memref<1x64xf16, strided<[259, 1], offset: ?>, #hivm.address_space<ub>>
      %subview_2 = memref.subview %arg4[%arg5, %arg6] [1, 64] [1, 1] : memref<32x256xf32, #hivm.address_space<ub>> to memref<1x64xf32, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>
      %subview_3 = memref.subview %subview_0[0, 0] [1, 64] [1, 1] : memref<1x64xf32, strided<[256, 1], offset: ?>, #hivm.address_space<ub>> to memref<64xf32, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>>
      %res = ave.hir.vload <NORM> %subview_3[%c0] : memref<64xf32, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>> into vector<64xf32>
      %subview_4 = memref.subview %subview_1[0, 0] [1, 64] [1, 1] : memref<1x64xf16, strided<[259, 1], offset: ?>, #hivm.address_space<ub>> to memref<64xf16, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>>
      %res_5 = ave.hir.vload <NORM> %subview_4[%c0] {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<64xf16, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>> into vector<64xf16>
      %res_6 = ave.hir.vload <BRC_B16> %subview[%c0] {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<1xf16, strided<[4], offset: ?>, #hivm.address_space<ub>> into vector<64xf16>
      %1 = ave.hir.pge <ALL> : vector<64xi1>
      %2 = ave.hir.vextf %res_6, <part_even>, %1 : vector<64xf16>, vector<64xf32>, vector<64xi1>
      %3 = ave.hir.pge <ALL> : vector<64xi1>
      %4 = ave.hir.vextf %res_5, <part_even>, %3 : vector<64xf16>, vector<64xf32>, vector<64xi1>
      %5 = ave.hir.pge <ALL> : vector<64xi1>
      %6 = ave.hir.vmul %4, %2, %5 : vector<64xf32>, vector<64xi1>
      %7 = ave.hir.pge <ALL> : vector<64xi1>
      %8 = ave.hir.vadd %res, %6, %7 : vector<64xf32>, vector<64xi1>
      %subview_7 = memref.subview %subview_2[0, 0] [1, 64] [1, 1] : memref<1x64xf32, strided<[256, 1], offset: ?>, #hivm.address_space<ub>> to memref<64xf32, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>>
      %9 = ave.hir.pge <ALL> : vector<64xi1>
      ave.hir.masked_store <NORM_B32> %subview_7[%c0], %9, %8 {hivm.is_continuous} : memref<64xf32, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
    }
  }
  return
}

// -----

// CHECK-LABEL: func.func @peel_epilogue_canon_test
// CHECK-DAG: %[[C128:.*]] = arith.constant 128 : index
// CHECK-DAG: %[[C192:.*]] = arith.constant 192 : index
// CHECK-DAG: %[[C256:.*]] = arith.constant 256 : index
// CHECK-NOT: scf.for
// CHECK: %[[PACKED_LOAD:.*]] = ave.hir.vload <NORM> {{.*}} into vector<128xf16>
// CHECK-NEXT: %[[PEEL_EVEN:.*]], %[[PEEL_ODD:.*]] = ave.hir.vintlv %[[PACKED_LOAD]], %[[PACKED_LOAD]]
// The source address is iv + 64: c192 is the full factor tail at iv=128,
// while c256 is the peeled partial iteration at iv=192.
// CHECK: memref.subview %{{.*}}[0, %[[C192]]] [1, 64]
// CHECK: ave.hir.vload <NORM> {{.*}} into vector<64xf16>
// CHECK: memref.subview %{{.*}}[0, %[[C256]]] [1, 64]
// CHECK: ave.hir.vload <NORM> {{.*}} into vector<64xf16>
func.func @peel_epilogue_canon_test(
    %arg0: memref<32x320xf16, #hivm.address_space<ub>>,
    %arg1: memref<32x320xf32, #hivm.address_space<ub>>,
    %arg2: memref<32x320xf32, #hivm.address_space<ub>>,
    %arg3: memref<32x320xf32, #hivm.address_space<ub>>,
    %arg4: memref<32x320xf32, #hivm.address_space<ub>>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c200 = arith.constant 200 : index
  scf.for %iv = %c0 to %c200 step %c64 {
    %offset = affine.apply affine_map<()[s0] -> (s0 + 64)>()[%iv]
    %sub = memref.subview %arg0[0, %offset] [1, 64] [1, 1] : memref<32x320xf16, #hivm.address_space<ub>> to memref<1x64xf16, strided<[320, 1], offset: ?>, #hivm.address_space<ub>>
    %sub_flat = memref.subview %sub[0, 0] [1, 64] [1, 1] : memref<1x64xf16, strided<[320, 1], offset: ?>, #hivm.address_space<ub>> to memref<64xf16, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>>
    %vload = ave.hir.vload <NORM> %sub_flat[%c0] : memref<64xf16, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>> into vector<64xf16>
    %pge = ave.hir.pge <ALL> : vector<64xi1>
    %vextf = ave.hir.vextf %vload, <part_even>, %pge : vector<64xf16>, vector<64xf32>, vector<64xi1>
    %sub_dst = memref.subview %arg1[0, %iv] [1, 64] [1, 1] : memref<32x320xf32, #hivm.address_space<ub>> to memref<1x64xf32, strided<[320, 1], offset: ?>, #hivm.address_space<ub>>
    %sub_dst_flat = memref.subview %sub_dst[0, 0] [1, 64] [1, 1] : memref<1x64xf32, strided<[320, 1], offset: ?>, #hivm.address_space<ub>> to memref<64xf32, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>>
    ave.hir.masked_store <NORM_B32> %sub_dst_flat[%c0], %pge, %vextf {hivm.is_continuous} : memref<64xf32, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
    %aux0 = ave.hir.vload <NORM> %arg2[%c0, %iv] : memref<32x320xf32, #hivm.address_space<ub>> into vector<64xf32>
    %aux1 = ave.hir.vload <NORM> %arg3[%c0, %iv] : memref<32x320xf32, #hivm.address_space<ub>> into vector<64xf32>
    %auxSum = ave.hir.vadd %aux0, %aux1, %pge : vector<64xf32>, vector<64xi1>
    ave.hir.masked_store <NORM_B32> %arg4[%c0, %iv], %pge, %auxSum : memref<32x320xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
  }
  return
}

// -----

// This loop contains only complete data iterations, so the pre-peel stage does
// not change it. The combined plan is rejected, but its narrowing-store
// subset is profitable; the last iteration remains as a scalar tail.
// CHECK-LABEL: func.func @factor_tail_full_chain
// CHECK: scf.for {{.*}} = %c0 to %c256 step %c128
// CHECK: ave.hir.vload <NORM> {{.*}} into vector<64xf16>
// CHECK-NOT: ave.hir.vintlv
// CHECK: ave.hir.vdintlv {{.*}} : vector<64xf16>, vector<128xf16>
// CHECK: ave.hir.masked_store <NORM_B16> {{.*}} vector<128xi1>, vector<128xf16>
// CHECK: ave.hir.vload <NORM> {{.*}}[%c256] {{.*}} into vector<64xf16>
// CHECK: ave.hir.masked_store <NORM_B16> {{.*}} vector<64xi1>, vector<64xf16>
func.func @factor_tail_full_chain(
    %src: memref<320xf16, #hivm.address_space<ub>>,
    %dst: memref<320xf16, #hivm.address_space<ub>>)
    attributes {
      hivm.func_core_type = #hivm.func_core_type<AIV>,
      hivm.vector_function,
      no_inline
    } {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c320 = arith.constant 320 : index
  scf.for %iv = %c0 to %c320 step %c64 {
    %loaded = ave.hir.vload <NORM> %src[%iv]
        : memref<320xf16, #hivm.address_space<ub>> into vector<64xf16>
    %mask = ave.hir.pge <ALL> : vector<64xi1>
    %wide = ave.hir.vextf %loaded, <part_even>, %mask
        : vector<64xf16>, vector<64xf32>, vector<64xi1>
    %narrow = ave.hir.vtruncf %wide, <rint>, false, <part_even>, %mask
        : vector<64xf32>, vector<64xf16>, vector<64xi1>
    %abs0 = ave.hir.vabs %narrow, %mask
        : vector<64xf16>, vector<64xi1>
    %abs1 = ave.hir.vabs %abs0, %mask
        : vector<64xf16>, vector<64xi1>
    ave.hir.masked_store <NORM_B16> %dst[%iv], %mask, %abs1
        : memref<320xf16, #hivm.address_space<ub>>,
          vector<64xi1>, vector<64xf16>
  }
  return
}

// -----

// The partial data iteration is peeled before profitability analysis. It stays
// peeled even when the cost model rejects the small-width merge.
// CHECK-LABEL: func.func @unprofitable_partial_tail
// CHECK: %[[C192:.*]] = arith.constant 192 : index
// CHECK: scf.for {{.*}} = %{{.*}} to %[[C192]] step %{{.*}}
// CHECK: ave.hir.vload <NORM> {{.*}} into vector<64xf16>
// CHECK-NOT: vector<128xf16>
// CHECK-NOT: ave.hir.vintlv
// CHECK-NOT: ave.hir.vdintlv
// CHECK: ave.hir.masked_store <NORM_B16> {{.*}} vector<64xi1>, vector<64xf16>
// CHECK: ave.hir.vload <NORM> {{.*}}[%[[C192]]] {{.*}} into vector<64xf16>
// CHECK: ave.hir.masked_store <NORM_B16> {{.*}}[%[[C192]]]{{.*}} vector<64xi1>, vector<64xf16>
func.func @unprofitable_partial_tail(
    %src: memref<256xf16, #hivm.address_space<ub>>,
    %dst: memref<256xf16, #hivm.address_space<ub>>)
    attributes {
      hivm.func_core_type = #hivm.func_core_type<AIV>,
      hivm.vector_function,
      no_inline
    } {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c200 = arith.constant 200 : index
  scf.for %iv = %c0 to %c200 step %c64 {
    %loaded = ave.hir.vload <NORM> %src[%iv]
        : memref<256xf16, #hivm.address_space<ub>> into vector<64xf16>
    %mask = ave.hir.pge <ALL> : vector<64xi1>
    %wide = ave.hir.vextf %loaded, <part_even>, %mask
        : vector<64xf16>, vector<64xf32>, vector<64xi1>
    %narrow = ave.hir.vtruncf %wide, <rint>, false, <part_even>, %mask
        : vector<64xf32>, vector<64xf16>, vector<64xi1>
    ave.hir.masked_store <NORM_B16> %dst[%iv], %mask, %narrow
        : memref<256xf16, #hivm.address_space<ub>>,
          vector<64xi1>, vector<64xf16>
  }
  return
}

// -----

// Peel the partial data iteration at iv=256 first. The remaining 0..256 main
// loop is then eligible for the legacy factor-2 widening unroll.
// CHECK-LABEL: func.func @fallback_unroll_after_prepeel
// CHECK-DAG: %[[C128:.*]] = arith.constant 128 : index
// CHECK-DAG: %[[C256:.*]] = arith.constant 256 : index
// CHECK: scf.for {{.*}} = %{{.*}} to %[[C256]] step %[[C128]]
// CHECK-COUNT-2: ave.hir.vload <NORM> {{.*}} into vector<64xf16>
// CHECK-NOT: vector<128xf16>
// CHECK-NOT: ave.hir.vintlv
// CHECK: ave.hir.vload <NORM> {{.*}}[%[[C256]]] {{.*}} into vector<64xf16>
func.func @fallback_unroll_after_prepeel(
    %src: memref<320xf16, #hivm.address_space<ub>>,
    %dst: memref<320xf32, #hivm.address_space<ub>>)
    attributes {
      hivm.func_core_type = #hivm.func_core_type<AIV>,
      hivm.vector_function,
      no_inline
    } {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c264 = arith.constant 264 : index
  scf.for %iv = %c0 to %c264 step %c64 {
    %loaded = ave.hir.vload <NORM> %src[%iv]
        : memref<320xf16, #hivm.address_space<ub>> into vector<64xf16>
    %mask = ave.hir.pge <ALL> : vector<64xi1>
    %wide = ave.hir.vextf %loaded, <part_even>, %mask
        : vector<64xf16>, vector<64xf32>, vector<64xi1>
    ave.hir.masked_store <NORM_B32> %dst[%iv], %mask, %wide
        : memref<320xf32, #hivm.address_space<ub>>,
          vector<64xi1>, vector<64xf32>
  }
  return
}

// The carried narrow operand makes the maximal load -> add region ineligible.
// A load-only proper prefix is not a candidate. This two-iteration loop is too
// short for the legacy widening fallback, so it remains completely unchanged.
// CHECK-LABEL: func.func @reject_proper_load_prefix
// CHECK: scf.for {{.*}} step %c64
// CHECK-COUNT-1: ave.hir.vload <NORM> {{.*}} into vector<64xf16>
// CHECK-COUNT-1: ave.hir.vadd {{.*}} : vector<64xf16>, vector<64xi1>
// CHECK-NOT: ave.hir.vintlv
// CHECK-NOT: ave.hir.vload <NORM> {{.*}} into vector<128xf16>
func.func @reject_proper_load_prefix(
    %src: memref<128xf16, #hivm.address_space<ub>>,
    %init: vector<64xf16>,
    %aux0: memref<128xf32, #hivm.address_space<ub>>,
    %aux1: memref<128xf32, #hivm.address_space<ub>>,
    %aux2: memref<128xf32, #hivm.address_space<ub>>,
    %aux3: memref<128xf32, #hivm.address_space<ub>>,
    %dst0: memref<128xf32, #hivm.address_space<ub>>,
    %dst1: memref<128xf32, #hivm.address_space<ub>>,
    %dst2: memref<128xf32, #hivm.address_space<ub>>,
    %dst3: memref<128xf32, #hivm.address_space<ub>>)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %result = scf.for %iv = %c0 to %c128 step %c64
      iter_args(%carry = %init) -> vector<64xf16> {
    %loaded = ave.hir.vload <NORM> %src[%iv]
        : memref<128xf16, #hivm.address_space<ub>> into vector<64xf16>
    %mask = ave.hir.pge <ALL> : vector<64xi1>
    %added = ave.hir.vadd %loaded, %carry, %mask
        : vector<64xf16>, vector<64xi1>
    %wide = ave.hir.vextf %added, <part_even>, %mask
        : vector<64xf16>, vector<64xf32>, vector<64xi1>
    %x0 = ave.hir.vload <NORM> %aux0[%iv]
        : memref<128xf32, #hivm.address_space<ub>> into vector<64xf32>
    %x1 = ave.hir.vload <NORM> %aux1[%iv]
        : memref<128xf32, #hivm.address_space<ub>> into vector<64xf32>
    %x2 = ave.hir.vload <NORM> %aux2[%iv]
        : memref<128xf32, #hivm.address_space<ub>> into vector<64xf32>
    %x3 = ave.hir.vload <NORM> %aux3[%iv]
        : memref<128xf32, #hivm.address_space<ub>> into vector<64xf32>
    %sum = ave.hir.vadd %wide, %x0, %mask : vector<64xf32>, vector<64xi1>
    ave.hir.masked_store <NORM_B32> %dst0[%iv], %mask, %sum
        : memref<128xf32, #hivm.address_space<ub>>,
          vector<64xi1>, vector<64xf32>
    ave.hir.masked_store <NORM_B32> %dst1[%iv], %mask, %x1
        : memref<128xf32, #hivm.address_space<ub>>,
          vector<64xi1>, vector<64xf32>
    ave.hir.masked_store <NORM_B32> %dst2[%iv], %mask, %x2
        : memref<128xf32, #hivm.address_space<ub>>,
          vector<64xi1>, vector<64xf32>
    ave.hir.masked_store <NORM_B32> %dst3[%iv], %mask, %x3
        : memref<128xf32, #hivm.address_space<ub>>,
          vector<64xi1>, vector<64xf32>
    scf.yield %carry : vector<64xf16>
  }
  return
}
