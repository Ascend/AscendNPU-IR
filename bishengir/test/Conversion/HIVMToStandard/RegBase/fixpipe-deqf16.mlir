// RUN: bishengir-opt %s -hivm-verify-capability -convert-hivm-to-std -cse | FileCheck %s
// RUN: sed 's/ attributes {hacc.target = #hacc.target<"Ascend950PR_9579">}//' %s | bishengir-opt -hivm-verify-capability 2>&1 | FileCheck %s --check-prefix=MISSING
// RUN: sed 's/Ascend950PR_9579/Ascend960/g' %s | bishengir-opt -hivm-verify-capability 2>&1 | FileCheck %s --check-prefix=TARGET
// RUN: sed 's/address_space<gm>/address_space<ub>/g' %s | bishengir-opt -hivm-verify-capability 2>&1 | FileCheck %s --check-prefix=PROFILE
// RUN: sed 's/<nz2nd>/<nz2dn>/g' %s | bishengir-opt -hivm-verify-capability 2>&1 | FileCheck %s --check-prefix=PROFILE
// RUN: sed 's/{dma_mode =/{pre_relu = #hivm.fixpipe_pre_relu_mode<NORMAL_RELU>, dma_mode =/g' %s | bishengir-opt -hivm-verify-capability 2>&1 | FileCheck %s --check-prefix=PROFILE
// RUN: sed 's/{dma_mode =/{channel_split = true, dma_mode =/g' %s | bishengir-opt -hivm-verify-capability 2>&1 | FileCheck %s --check-prefix=PROFILE
// RUN: sed 's/<NO_DUAL>/<ROW_SPLIT>/g' %s | bishengir-opt -hivm-verify-capability 2>&1 | FileCheck %s --check-prefix=PROFILE
// RUN: sed 's/, #hivm.address_space<cc>//g' %s | bishengir-opt -hivm-verify-capability 2>&1 | FileCheck %s --check-prefix=SPACE
// RUN: sed 's/ quant_scale = .*//g' %s | not bishengir-opt 2>&1 | FileCheck %s --check-prefix=SCALE-TYPE
// RUN: sed 's/<DEQF16>/<NO_QUANT>/g' %s | not bishengir-opt 2>&1 | FileCheck %s --check-prefix=IMPLICIT
// RUN: sed 's/2x2x16x16xi32/32x32xi32/g' %s | bishengir-opt | not bishengir-opt -convert-hivm-to-std 2>&1 | FileCheck %s --check-prefix=RANK
// RUN: sed 's/32x32xf16/2x2x16x16xf16/g' %s | bishengir-opt | not bishengir-opt -convert-hivm-to-std 2>&1 | FileCheck %s --check-prefix=RANK
// RUN: sed 's/f32/f64/g' %s | not bishengir-opt 2>&1 | FileCheck %s --check-prefix=SCALE-TYPE
// MISSING: error: 'hivm.hir.fixpipe' op no #hacc.target on this operation or an enclosing module
// TARGET: error: 'hivm.hir.fixpipe' op result is unknown; target is Ascend960
// TARGET-SAME: DEQF16
// PROFILE: error: 'hivm.hir.fixpipe' op result is unknown; target is Ascend950PR_9579
// PROFILE-SAME: DEQF16
// SPACE: error: 'hivm.hir.fixpipe' op result is unknown; src or dst memory scope is not on this operation
// IMPLICIT: scaled i32-to-f16 requires explicit DEQF16
// RANK: DEQF16 library call requires 4D-to-2D buffers
// SCALE-TYPE: DEQF16 requires an f16, bf16 or f32 quant_scale

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // CHECK-LABEL: func.func @scaled
  // CHECK-SAME: %[[SCALE:[^:]+]]: f32
  func.func @scaled(%src: memref<2x2x16x16xi32, #hivm.address_space<cc>>, %dst: memref<32x32xf16, #hivm.address_space<gm>>, %scale: f32) {
    // CHECK: %[[MODE:.*]] = arith.constant 11 : i64
    // CHECK: call @fixpipe_nz2nd_int32_t_to_half_4d_to_2d_gm({{.*}}, %[[MODE]], %[[SCALE]], {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,)]+}})
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<DEQF16>}
      ins(%src : memref<2x2x16x16xi32, #hivm.address_space<cc>>)
      outs(%dst : memref<32x32xf16, #hivm.address_space<gm>>) quant_scale = %scale : f32
    // CHECK: call @fixpipe_nz2nd_int32_t_to_half_4d_to_2d_gm({{.*}}, %[[MODE]], %[[SCALE]], {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,]+}}, {{[^,)]+}})
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>, pre_quant = #hivm.fixpipe_pre_quant_mode<DEQF16>}
      ins(%src : memref<2x2x16x16xi32, #hivm.address_space<cc>>)
      outs(%dst : memref<32x32xf16, #hivm.address_space<gm>>) quant_scale = %scale : f32 dual_dst_mode = <NO_DUAL>
    return
  }

  // CHECK-LABEL: func.func @unscaled
  func.func @unscaled(%src: memref<2x2x16x16xi32, #hivm.address_space<cc>>, %dst: memref<32x32xf16, #hivm.address_space<gm>>) {
    // CHECK: %[[NONE:.*]] = arith.constant 0 : i64
    // CHECK: call @fixpipe_nz2nd_int32_t_to_half_4d_to_2d_gm({{[^,]+}}, {{[^,]+}}, %[[NONE]],
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>}
      ins(%src : memref<2x2x16x16xi32, #hivm.address_space<cc>>)
      outs(%dst : memref<32x32xf16, #hivm.address_space<gm>>)
    return
  }
}
