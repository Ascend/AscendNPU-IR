// RUN: bishengir-opt -ave-loop-optimize="max-small-width-merge-factor=4" %s --split-input-file | FileCheck %s
// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend910_9589 -ave-loop-optimize="max-small-width-merge-factor=4" %s --split-input-file | FileCheck %s
// RUN: bishengir-opt -ave-process-vsstb -ave-loop-optimize="max-small-width-merge-factor=4" -hacc-append-device-spec=target=Ascend910_9589 -analyze-vector-layout -canonicalize -ave-normalize-ops -remove-vector-layout-attr -convert-hivmave-to-ave-intrin %s --split-input-file | FileCheck %s --check-prefix=LOWER

// Only the whole add -> exp -> store region is a candidate. It is profitable
// despite packing the external narrow input and vector operand separately.
// CHECK-LABEL: func.func @merge_whole_exp_region
// CHECK-NOT: ave.hir.vadd {{.*}} : vector<64xf16>, vector<64xi1>
// CHECK-COUNT-2: ave.hir.vdintlv {{.*}} : vector<64xf16>, vector<128xf16>
// CHECK: ave.hir.vadd {{.*}} : vector<128xf16>, vector<128xi1>
// CHECK: ave.hir.vexp {{.*}} : vector<128xf16>, vector<128xi1>
// CHECK: ave.hir.masked_store <NORM_B16> {{.*}} vector<128xi1>, vector<128xf16>
func.func @merge_whole_exp_region(
    %src: memref<128xf32, #hivm.address_space<ub>>,
    %rhs: memref<128xf16, #hivm.address_space<ub>>,
    %dst: memref<128xf16, #hivm.address_space<ub>>)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  scf.for %iv = %c0 to %c128 step %c64 {
    %wide = ave.hir.vload <NORM> %src[%iv]
        : memref<128xf32, #hivm.address_space<ub>> into vector<64xf32>
    %other = ave.hir.vload <NORM> %rhs[%iv]
        : memref<128xf16, #hivm.address_space<ub>> into vector<64xf16>
    %mask = ave.hir.pge <ALL> : vector<64xi1>
    %narrow = ave.hir.vtruncf %wide, <rint>, false, <part_even>, %mask
        : vector<64xf32>, vector<64xf16>, vector<64xi1>
    %sum = ave.hir.vadd %narrow, %other, %mask
        : vector<64xf16>, vector<64xi1>
    %exp = ave.hir.vexp %sum, %mask : vector<64xf16>, vector<64xi1>
    ave.hir.masked_store <NORM_B16> %dst[%iv], %mask, %exp
        : memref<128xf16, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf16>
  }
  return
}

// -----

// A load-starting region merges the scalar add and splits only its result.
// CHECK-LABEL: func.func @merge_load_region
// CHECK: ave.hir.vload <NORM> {{.*}} into vector<128xf16>
// CHECK: ave.hir.vadds {{.*}} : vector<128xf16>, f16, vector<128xi1>
// CHECK-COUNT-1: ave.hir.vintlv {{.*}} : vector<128xf16>, vector<64xf16>
// CHECK-COUNT-2: ave.hir.vextf {{.*}} : vector<64xf16>, vector<64xf32>, vector<64xi1>
// LOWER-LABEL: func.func @merge_load_region
// LOWER: hivm_regbaseintrins.intr.hivm.vintlv
func.func @merge_load_region(
    %src: memref<128xf16, #hivm.address_space<ub>>,
    %aux0: memref<128xf32, #hivm.address_space<ub>>,
    %aux1: memref<128xf32, #hivm.address_space<ub>>,
    %aux2: memref<128xf32, #hivm.address_space<ub>>,
    %aux3: memref<128xf32, #hivm.address_space<ub>>,
    %dst0: memref<128xf32, #hivm.address_space<ub>>,
    %dst1: memref<128xf32, #hivm.address_space<ub>>,
    %dst2: memref<128xf32, #hivm.address_space<ub>>,
    %dst3: memref<128xf32, #hivm.address_space<ub>>,
    %scalar16: f16)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  scf.for %iv = %c0 to %c128 step %c64 {
    %loaded = ave.hir.vload <NORM> %src[%iv]
        : memref<128xf16, #hivm.address_space<ub>> into vector<64xf16>
    %mask = ave.hir.pge <ALL> : vector<64xi1>
    %added = ave.hir.vadds %loaded, %scalar16, %mask
        : vector<64xf16>, f16, vector<64xi1>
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
        : memref<128xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
    ave.hir.masked_store <NORM_B32> %dst1[%iv], %mask, %x1
        : memref<128xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
    ave.hir.masked_store <NORM_B32> %dst2[%iv], %mask, %x2
        : memref<128xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
    ave.hir.masked_store <NORM_B32> %dst3[%iv], %mask, %x3
        : memref<128xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
  }
  return
}

// -----

// A store-ending region packs the independent trunc results and merges addC.
// CHECK-LABEL: func.func @merge_store_region
// CHECK-COUNT-2: ave.hir.vtruncf {{.*}} vector<64xf32>, vector<64xf16>, vector<64xi1>
// CHECK-COUNT-1: ave.hir.vdintlv {{.*}} : vector<64xf16>, vector<128xf16>
// CHECK: ave.hir.vadds {{.*}} : vector<128xf16>, f16, vector<128xi1>
// CHECK: ave.hir.masked_store <NORM_B16> {{.*}} vector<128xi1>, vector<128xf16>
// LOWER-LABEL: func.func @merge_store_region
// LOWER: hivm_regbaseintrins.intr.hivm.vdintlv
func.func @merge_store_region(
    %src: memref<128xf32, #hivm.address_space<ub>>,
    %dst: memref<128xf16, #hivm.address_space<ub>>,
    %aux0: memref<128xf32, #hivm.address_space<ub>>,
    %aux1: memref<128xf32, #hivm.address_space<ub>>,
    %aux2: memref<128xf32, #hivm.address_space<ub>>,
    %auxdst0: memref<128xf32, #hivm.address_space<ub>>,
    %auxdst1: memref<128xf32, #hivm.address_space<ub>>,
    %auxdst2: memref<128xf32, #hivm.address_space<ub>>,
    %scalar16: f16)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  scf.for %iv = %c0 to %c128 step %c64 {
    %loaded = ave.hir.vload <NORM> %src[%iv]
        : memref<128xf32, #hivm.address_space<ub>> into vector<64xf32>
    %mask = ave.hir.pge <ALL> : vector<64xi1>
    %narrow = ave.hir.vtruncf %loaded, <rint>, false, <part_even>, %mask
        : vector<64xf32>, vector<64xf16>, vector<64xi1>
    %added = ave.hir.vadds %narrow, %scalar16, %mask
        : vector<64xf16>, f16, vector<64xi1>
    ave.hir.masked_store <NORM_B16> %dst[%iv], %mask, %added
        : memref<128xf16, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf16>
    %x0 = ave.hir.vload <NORM> %aux0[%iv] : memref<128xf32, #hivm.address_space<ub>> into vector<64xf32>
    ave.hir.masked_store <NORM_B32> %auxdst0[%iv], %mask, %x0 : memref<128xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
    %x1 = ave.hir.vload <NORM> %aux1[%iv] : memref<128xf32, #hivm.address_space<ub>> into vector<64xf32>
    ave.hir.masked_store <NORM_B32> %auxdst1[%iv], %mask, %x1 : memref<128xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
    %x2 = ave.hir.vload <NORM> %aux2[%iv] : memref<128xf32, #hivm.address_space<ub>> into vector<64xf32>
    ave.hir.masked_store <NORM_B32> %auxdst2[%iv], %mask, %x2 : memref<128xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
  }
  return
}

// -----

// The best plan merges both narrow regions while the full-width add remains
// independent in each original iteration.
// CHECK-LABEL: func.func @merge_load_and_store_regions
// CHECK: ave.hir.vload <NORM> {{.*}} into vector<128xf16>
// CHECK: ave.hir.vadds {{.*}} : vector<128xf16>, f16, vector<128xi1>
// CHECK-COUNT-1: ave.hir.vintlv {{.*}} : vector<128xf16>, vector<64xf16>
// CHECK: ave.hir.vextf {{.*}} : vector<64xf16>, vector<64xf32>, vector<64xi1>
// CHECK: ave.hir.vadds {{.*}} : vector<64xf32>, f32, vector<64xi1>
// CHECK: ave.hir.vtruncf {{.*}} vector<64xf32>, vector<64xf16>, vector<64xi1>
// CHECK: ave.hir.vextf {{.*}} : vector<64xf16>, vector<64xf32>, vector<64xi1>
// CHECK: ave.hir.vadds {{.*}} : vector<64xf32>, f32, vector<64xi1>
// CHECK: ave.hir.vtruncf {{.*}} vector<64xf32>, vector<64xf16>, vector<64xi1>
// CHECK-COUNT-1: ave.hir.vdintlv {{.*}} : vector<64xf16>, vector<128xf16>
// CHECK: ave.hir.vadds {{.*}} : vector<128xf16>, f16, vector<128xi1>
// CHECK: ave.hir.masked_store <NORM_B16> {{.*}} vector<128xi1>, vector<128xf16>
// CHECK-NOT: __ave_small_width
// LOWER-LABEL: func.func @merge_load_and_store_regions
// LOWER: hivm_regbaseintrins.intr.hivm.vintlv
// LOWER: hivm_regbaseintrins.intr.hivm.vdintlv
func.func @merge_load_and_store_regions(
    %src: memref<128xf16, #hivm.address_space<ub>>,
    %dst: memref<128xf16, #hivm.address_space<ub>>,
    %aux0: memref<128xf32, #hivm.address_space<ub>>,
    %aux1: memref<128xf32, #hivm.address_space<ub>>,
    %aux2: memref<128xf32, #hivm.address_space<ub>>,
    %aux3: memref<128xf32, #hivm.address_space<ub>>,
    %auxdst0: memref<128xf32, #hivm.address_space<ub>>,
    %auxdst1: memref<128xf32, #hivm.address_space<ub>>,
    %auxdst2: memref<128xf32, #hivm.address_space<ub>>,
    %auxdst3: memref<128xf32, #hivm.address_space<ub>>,
    %scalar16: f16, %scalar32: f32)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  scf.for %iv = %c0 to %c128 step %c64 {
    %loaded = ave.hir.vload <NORM> %src[%iv]
        : memref<128xf16, #hivm.address_space<ub>> into vector<64xf16>
    %mask = ave.hir.pge <ALL> : vector<64xi1>
    %addA = ave.hir.vadds %loaded, %scalar16, %mask
        : vector<64xf16>, f16, vector<64xi1>
    %wide = ave.hir.vextf %addA, <part_even>, %mask
        : vector<64xf16>, vector<64xf32>, vector<64xi1>
    %addB = ave.hir.vadds %wide, %scalar32, %mask
        : vector<64xf32>, f32, vector<64xi1>
    %narrow = ave.hir.vtruncf %addB, <rint>, false, <part_even>, %mask
        : vector<64xf32>, vector<64xf16>, vector<64xi1>
    %addC = ave.hir.vadds %narrow, %scalar16, %mask
        : vector<64xf16>, f16, vector<64xi1>
    ave.hir.masked_store <NORM_B16> %dst[%iv], %mask, %addC
        : memref<128xf16, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf16>
    %x0 = ave.hir.vload <NORM> %aux0[%iv] : memref<128xf32, #hivm.address_space<ub>> into vector<64xf32>
    ave.hir.masked_store <NORM_B32> %auxdst0[%iv], %mask, %x0 : memref<128xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
    %x1 = ave.hir.vload <NORM> %aux1[%iv] : memref<128xf32, #hivm.address_space<ub>> into vector<64xf32>
    ave.hir.masked_store <NORM_B32> %auxdst1[%iv], %mask, %x1 : memref<128xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
    %x2 = ave.hir.vload <NORM> %aux2[%iv] : memref<128xf32, #hivm.address_space<ub>> into vector<64xf32>
    ave.hir.masked_store <NORM_B32> %auxdst2[%iv], %mask, %x2 : memref<128xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
    %x3 = ave.hir.vload <NORM> %aux3[%iv] : memref<128xf32, #hivm.address_space<ub>> into vector<64xf32>
    ave.hir.masked_store <NORM_B32> %auxdst3[%iv], %mask, %x3 : memref<128xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
  }
  return
}

// -----

// Each store writes the first 32 lanes of its own 64-lane slice. A packed
// store with a 64-lane prefix would write to different addresses.
// CHECK-LABEL: func.func @reject_partial_store_mask
// CHECK-NOT: ave.hir.vdintlv
// CHECK: %[[MASK:.*]] = ave.hir.pge <VL32> : vector<64xi1>
// CHECK: ave.hir.masked_store <NORM_B16> {{.*}}, %[[MASK]], {{.*}} vector<64xi1>, vector<64xf16>
// CHECK-NOT: ave.hir.masked_store <NORM_B16> {{.*}} vector<128xi1>, vector<128xf16>
func.func @reject_partial_store_mask(
    %src: memref<256xf32, #hivm.address_space<ub>>,
    %dst: memref<256xf16, #hivm.address_space<ub>>)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c256 = arith.constant 256 : index
  scf.for %iv = %c0 to %c256 step %c64 {
    %wide = ave.hir.vload <NORM> %src[%iv]
        : memref<256xf32, #hivm.address_space<ub>> into vector<64xf32>
    %full = ave.hir.pge <ALL> : vector<64xi1>
    %tail = ave.hir.pge <VL32> : vector<64xi1>
    %narrow = ave.hir.vtruncf %wide, <rint>, false, <part_even>, %full
        : vector<64xf32>, vector<64xf16>, vector<64xi1>
    %abs0 = ave.hir.vabs %narrow, %full : vector<64xf16>, vector<64xi1>
    %abs1 = ave.hir.vabs %abs0, %full : vector<64xf16>, vector<64xi1>
    ave.hir.masked_store <NORM_B16> %dst[%iv], %tail, %abs1
        : memref<256xf16, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf16>
  }
  return
}

// -----

// The packed load would read the next slice before the previous iteration's
// shifted store. Reject the load-starting group solely because both accesses
// use the same base Value; no alias analysis is involved.
// CHECK-LABEL: func.func @reject_load_merge_with_shifted_same_buffer_store
// CHECK: scf.for {{.*}} step %c128
// CHECK-NOT: into vector<128xf16>
// CHECK-COUNT-2: ave.hir.vload <NORM> %arg0[{{.*}}] {{.*}} into vector<64xf16>
// CHECK-NOT: ave.hir.vintlv
// CHECK-NOT: into vector<128xf16>
func.func @reject_load_merge_with_shifted_same_buffer_store(
    %buf: memref<256xf16, #hivm.address_space<ub>>,
    %other: memref<256xf16, #hivm.address_space<ub>>,
    %aux0: memref<256xf32, #hivm.address_space<ub>>,
    %aux1: memref<256xf32, #hivm.address_space<ub>>,
    %aux2: memref<256xf32, #hivm.address_space<ub>>,
    %aux3: memref<256xf32, #hivm.address_space<ub>>,
    %dst0: memref<256xf32, #hivm.address_space<ub>>,
    %dst1: memref<256xf32, #hivm.address_space<ub>>,
    %dst2: memref<256xf32, #hivm.address_space<ub>>,
    %dst3: memref<256xf32, #hivm.address_space<ub>>,
    %scalar16: f16)
    attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c256 = arith.constant 256 : index
  scf.for %iv = %c0 to %c256 step %c64 {
    %loaded = ave.hir.vload <NORM> %buf[%iv]
        : memref<256xf16, #hivm.address_space<ub>> into vector<64xf16>
    %mask = ave.hir.pge <ALL> : vector<64xi1>
    %added = ave.hir.vadds %loaded, %scalar16, %mask
        : vector<64xf16>, f16, vector<64xi1>
    %wide = ave.hir.vextf %added, <part_even>, %mask
        : vector<64xf16>, vector<64xf32>, vector<64xi1>
    %otherValue = ave.hir.vload <NORM> %other[%iv]
        : memref<256xf16, #hivm.address_space<ub>> into vector<64xf16>
    %next = arith.addi %iv, %c64 : index
    ave.hir.masked_store <NORM_B16> %buf[%next], %mask, %otherValue
        : memref<256xf16, #hivm.address_space<ub>>,
          vector<64xi1>, vector<64xf16>
    %x0 = ave.hir.vload <NORM> %aux0[%iv]
        : memref<256xf32, #hivm.address_space<ub>> into vector<64xf32>
    %x1 = ave.hir.vload <NORM> %aux1[%iv]
        : memref<256xf32, #hivm.address_space<ub>> into vector<64xf32>
    %x2 = ave.hir.vload <NORM> %aux2[%iv]
        : memref<256xf32, #hivm.address_space<ub>> into vector<64xf32>
    %x3 = ave.hir.vload <NORM> %aux3[%iv]
        : memref<256xf32, #hivm.address_space<ub>> into vector<64xf32>
    %sum = ave.hir.vadd %wide, %x0, %mask : vector<64xf32>, vector<64xi1>
    ave.hir.masked_store <NORM_B32> %dst0[%iv], %mask, %sum
        : memref<256xf32, #hivm.address_space<ub>>,
          vector<64xi1>, vector<64xf32>
    ave.hir.masked_store <NORM_B32> %dst1[%iv], %mask, %x1
        : memref<256xf32, #hivm.address_space<ub>>,
          vector<64xi1>, vector<64xf32>
    ave.hir.masked_store <NORM_B32> %dst2[%iv], %mask, %x2
        : memref<256xf32, #hivm.address_space<ub>>,
          vector<64xi1>, vector<64xf32>
    ave.hir.masked_store <NORM_B32> %dst3[%iv], %mask, %x3
        : memref<256xf32, #hivm.address_space<ub>>,
          vector<64xi1>, vector<64xf32>
  }
  return
}

// -----

// Iteration i - 1 stores exactly the slice that iteration i loads. Delaying
// the stores into one packed store would lose the accumulated values.
// CHECK-LABEL: func.func @reject_store_merge_with_shifted_same_buffer_load
// CHECK: scf.for {{.*}} step %c64
// CHECK-NOT: ave.hir.vdintlv
// CHECK-COUNT-1: ave.hir.vload <NORM> %arg1[{{.*}}] {{.*}} into vector<64xi8>
// CHECK-COUNT-1: ave.hir.masked_store <NORM_B8> {{.*}} vector<64xi1>, vector<64xi8>
// CHECK-NOT: ave.hir.vdintlv
func.func @reject_store_merge_with_shifted_same_buffer_load(
    %src: memref<256xi32, #hivm.address_space<ub>>,
    %dst: memref<320xi8, #hivm.address_space<ub>>)
    attributes {hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %c64 = arith.constant 64 : index
  %c256 = arith.constant 256 : index
  scf.for %iv = %c0 to %c256 step %c64 {
    %wide = ave.hir.vload <NORM> %src[%iv]
        : memref<256xi32, #hivm.address_space<ub>> into vector<64xi32>
    %old = ave.hir.vload <NORM> %dst[%iv]
        : memref<320xi8, #hivm.address_space<ub>> into vector<64xi8>
    %mask = ave.hir.pge <ALL> : vector<64xi1>
    %narrow = ave.hir.vtrunci %wide, false, %mask
        {pp = #ave.vcvt_pp_type<pp0>}
        : vector<64xi32>, vector<64xi8>, vector<64xi1>
    %sum = ave.hir.vadd %narrow, %old, %mask : vector<64xi8>, vector<64xi1>
    %out = ave.hir.vabs %sum, %mask : vector<64xi8>, vector<64xi1>
    %next = arith.addi %iv, %c64 : index
    ave.hir.masked_store <NORM_B8> %dst[%next], %mask, %out
        : memref<320xi8, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi8>
  }
  return
}
