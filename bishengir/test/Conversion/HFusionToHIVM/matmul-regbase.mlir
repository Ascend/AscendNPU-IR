// RUN: bishengir-opt -convert-hfusion-to-hivm="mm-map-mode=macro_instr" -canonicalize-ext %s -split-input-file -verify-diagnostics | FileCheck %s

// On reg-based arches this conversion does not absorb a linalg.transpose into
// the mmad transpose flags; it emits a hivm.hir.vtranspose and NormalizeMatmul
// folds it later. See normalize-matmul.mlir for the folding itself.

// CHECK-LABEL: func.func @test_batchMmadL1_with_transpose
// CHECK: hivm.hir.vtranspose
// CHECK: hivm.hir.batchMmadL1 ins(
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @test_batchMmadL1_with_transpose(%mb: tensor<2x128x256xf16>) -> tensor<2x256x256xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %mc = tensor.empty() : tensor<2x256x256xf32>
  %mc_fill = linalg.fill ins(%cst : f32) outs(%mc : tensor<2x256x256xf32>) -> tensor<2x256x256xf32>
  %ma = tensor.empty() : tensor<2x128x256xf16>
  %ma_transpose_init = tensor.empty() : tensor<2x256x128xf16>
  %ma_transpose_res = linalg.transpose ins(%ma : tensor<2x128x256xf16>)
                                       outs(%ma_transpose_init : tensor<2x256x128xf16>) permutation = [0, 2, 1]
  %ret = linalg.batch_matmul ins(%ma_transpose_res, %mb : tensor<2x256x128xf16>, tensor<2x128x256xf16>)
                             outs(%mc_fill: tensor<2x256x256xf32>) -> tensor<2x256x256xf32>
  return %ret : tensor<2x256x256xf32>
}
}

// -----

// MMAD enable_I4 is gated on target MMAD capability (dav-c220 supports it;
// dav-c310 and dav-920r1 do not). The enable_i4 annotation mark is removed in
// all cases.
// CHECK-LABEL: func.func @test_mmad_enable_i4_c220
// CHECK: hivm.hir.mmadL1 {enable_I4}
// CHECK-NOT: annotation.mark
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910_9391">} {
func.func @test_mmad_enable_i4_c220(%a: tensor<16x32xi8>, %b: tensor<32x16xi8>,
                                    %c: tensor<16x16xi32>) -> tensor<16x16xi32> {
  %ret = linalg.matmul ins(%a, %b : tensor<16x32xi8>, tensor<32x16xi8>)
                       outs(%c : tensor<16x16xi32>) -> tensor<16x16xi32>
  annotation.mark %ret {enable_i4} : tensor<16x16xi32>
  return %ret : tensor<16x16xi32>
}
}

// -----

// CHECK-LABEL: func.func @test_mmad_enable_i4_c310
// CHECK-NOT: enable_I4
// CHECK: hivm.hir.mmadL1 ins(
// CHECK-NOT: annotation.mark
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @test_mmad_enable_i4_c310(%a: tensor<16x32xi8>, %b: tensor<32x16xi8>,
                                    %c: tensor<16x16xi32>) -> tensor<16x16xi32> {
  %ret = linalg.matmul ins(%a, %b : tensor<16x32xi8>, tensor<32x16xi8>)
                       outs(%c : tensor<16x16xi32>) -> tensor<16x16xi32>
  annotation.mark %ret {enable_i4} : tensor<16x16xi32>
  return %ret : tensor<16x16xi32>
}
}

// -----

// CHECK-LABEL: func.func @test_mmad_enable_i4_920r1
// CHECK-NOT: enable_I4
// CHECK: hivm.hir.mmadL1 ins(
// CHECK-NOT: annotation.mark
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend960">} {
func.func @test_mmad_enable_i4_920r1(%a: tensor<16x32xi8>, %b: tensor<32x16xi8>,
                                     %c: tensor<16x16xi32>) -> tensor<16x16xi32> {
  %ret = linalg.matmul ins(%a, %b : tensor<16x32xi8>, tensor<32x16xi8>)
                       outs(%c : tensor<16x16xi32>) -> tensor<16x16xi32>
  annotation.mark %ret {enable_i4} : tensor<16x16xi32>
  return %ret : tensor<16x16xi32>
}
}

// -----

// hfusion.matmul_mx is only lowered on targets with native MMADMX capability.
// Both dav-c220 (mem-based) and dav-m300 (reg-based without MMADMX) keep the op
// untouched.
// CHECK-LABEL: func.func @test_matmul_mx_untouched_c220
// CHECK-NOT: hivm.hir.mmadmxL1
// CHECK: %[[RES:.*]] = hfusion.matmul_mx
// CHECK-NOT: hivm.hir.mmadmxL1
// CHECK: return %[[RES]]
module attributes {hacc.target = #hacc.target<"Ascend910_9391">} {
func.func @test_matmul_mx_untouched_c220(
    %a: tensor<4x8xf8E5M2>, %b: tensor<8x16xf8E5M2>,
    %sa: tensor<4x1xi8>, %sb: tensor<16x1xi8>,
    %acc: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %res = hfusion.matmul_mx
    ins(%a, %b, %sa, %sb :
        tensor<4x8xf8E5M2>, tensor<8x16xf8E5M2>,
        tensor<4x1xi8>, tensor<16x1xi8>)
    outs(%acc : tensor<4x16xf32>) -> tensor<4x16xf32>
  return %res : tensor<4x16xf32>
}
}

// -----

// CHECK-LABEL: func.func @test_matmul_mx_untouched_m300
// CHECK-NOT: hivm.hir.mmadmxL1
// CHECK: %[[RES:.*]] = hfusion.matmul_mx
// CHECK-NOT: hivm.hir.mmadmxL1
// CHECK: return %[[RES]]
module attributes {hacc.target = #hacc.target<"Ascend310B1">} {
func.func @test_matmul_mx_untouched_m300(
    %a: tensor<4x8xf8E5M2>, %b: tensor<8x16xf8E5M2>,
    %sa: tensor<4x1xi8>, %sb: tensor<16x1xi8>,
    %acc: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %res = hfusion.matmul_mx
    ins(%a, %b, %sa, %sb :
        tensor<4x8xf8E5M2>, tensor<8x16xf8E5M2>,
        tensor<4x1xi8>, tensor<16x1xi8>)
    outs(%acc : tensor<4x16xf32>) -> tensor<4x16xf32>
  return %res : tensor<4x16xf32>
}
}

// -----

// Typed #hfusion.input_precision<hf32> / <ieee> controls enable_HF32.
// CHECK-LABEL: func.func @test_mmad_typed_input_precision_hf32
// CHECK: hivm.hir.mmadL1 {enable_HF32}
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @test_mmad_typed_input_precision_hf32(%a: tensor<16x32xf32>,
                                                %b: tensor<32x16xf32>,
                                                %c: tensor<16x16xf32>)
    -> tensor<16x16xf32> {
  %ret = linalg.matmul {hfusion.input_precision = #hfusion.input_precision<hf32>}
      ins(%a, %b : tensor<16x32xf32>, tensor<32x16xf32>)
      outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %ret : tensor<16x16xf32>
}
}

// -----

// CHECK-LABEL: func.func @test_mmad_typed_input_precision_ieee
// CHECK-NOT: enable_HF32
// CHECK: hivm.hir.mmadL1 ins(
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
func.func @test_mmad_typed_input_precision_ieee(%a: tensor<16x32xf32>,
                                                %b: tensor<32x16xf32>,
                                                %c: tensor<16x16xf32>)
    -> tensor<16x16xf32> {
  %ret = linalg.matmul {hfusion.input_precision = #hfusion.input_precision<ieee>}
      ins(%a, %b : tensor<16x32xf32>, tensor<32x16xf32>)
      outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %ret : tensor<16x16xf32>
}
}

// -----

// Nested modules use their owning module's target capability for matmul_mx.
// CHECK-LABEL: func.func @test_matmul_mx_nested_c310
// CHECK: hivm.hir.mmadmxL1
// CHECK-NOT: hfusion.matmul_mx
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend310B1">} {
  module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
    func.func @test_matmul_mx_nested_c310(
        %a: tensor<4x64xf8E5M2>, %b: tensor<64x16xf8E5M2>,
        %sa: tensor<4x2xi8>, %sb: tensor<16x2xi8>,
        %acc: tensor<4x16xf32>) -> tensor<4x16xf32> {
      %res = hfusion.matmul_mx
        ins(%a, %b, %sa, %sb :
            tensor<4x64xf8E5M2>, tensor<64x16xf8E5M2>,
            tensor<4x2xi8>, tensor<16x2xi8>)
        outs(%acc : tensor<4x16xf32>) -> tensor<4x16xf32>
      return %res : tensor<4x16xf32>
    }
  }
}

// -----

// On dav-m300 (reg-based without MMADMX), the conversion
// must not fold i8->fp8 bitcasts into hfusion.matmul_mx either.
// CHECK-LABEL: func.func @test_matmul_mx_bitcast_untouched_m300
// CHECK: %[[A:.*]] = hivm.hir.bitcast
// CHECK: %[[B:.*]] = hivm.hir.bitcast
// CHECK-NOT: hivm.hir.mmadmxL1
// CHECK: %[[RES:.*]] = hfusion.matmul_mx
// CHECK-SAME: ins(%[[A]], %[[B]],
// CHECK-NOT: hivm.hir.mmadmxL1
// CHECK: return %[[RES]]
module attributes {hacc.target = #hacc.target<"Ascend310B1">} {
func.func @test_matmul_mx_bitcast_untouched_m300(
    %arg0: tensor<4x8xi8>, %arg1: tensor<8x16xi8>,
    %sa: tensor<4x1xi8>, %sb: tensor<16x1xi8>,
    %acc: tensor<4x16xf32>) -> tensor<4x16xf32> {
  %a_empty = tensor.empty() : tensor<4x8xf8E5M2>
  %a_fp8 = hfusion.bitcast ins(%arg0 : tensor<4x8xi8>)
    outs(%a_empty : tensor<4x8xf8E5M2>) -> tensor<4x8xf8E5M2>
  %b_empty = tensor.empty() : tensor<8x16xf8E5M2>
  %b_fp8 = hfusion.bitcast ins(%arg1 : tensor<8x16xi8>)
    outs(%b_empty : tensor<8x16xf8E5M2>) -> tensor<8x16xf8E5M2>
  %res = hfusion.matmul_mx {lhsFormat = 1 : i32, rhsFormat = 1 : i32}
    ins(%a_fp8, %b_fp8, %sa, %sb :
        tensor<4x8xf8E5M2>, tensor<8x16xf8E5M2>,
        tensor<4x1xi8>, tensor<16x1xi8>)
    outs(%acc : tensor<4x16xf32>) -> tensor<4x16xf32>
  return %res : tensor<4x16xf32>
}
}

// -----

// The closest enclosing target wins even if the inner module omits it.
// CHECK-LABEL: func.func @inherited_target_packed_fp4
// CHECK: hivm.hir.mmadmxL1 {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
// CHECK-SAME: tensor<16x32xi8>, tensor<32x16xi8>
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  module {
    func.func @inherited_target_packed_fp4(%a: tensor<16x32xi8>, %b: tensor<32x16xi8>,
                                           %s: tensor<16x2xi8>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
      %r = hfusion.matmul_mx {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
          ins(%a, %b, %s, %s : tensor<16x32xi8>, tensor<32x16xi8>, tensor<16x2xi8>, tensor<16x2xi8>)
          outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
      return %r : tensor<16x16xf32>
    }
  }
}

// -----

// The legacy mark must never select the i4 template for floating-point inputs.
// CHECK-LABEL: func.func @legacy_mark_wrong_types
// CHECK: hivm.hir.mmadL1 ins(
// CHECK-NOT: annotation.mark
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @legacy_mark_wrong_types(%a: tensor<16x32xf16>, %b: tensor<32x16xf16>,
                                      %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %r = linalg.matmul ins(%a, %b : tensor<16x32xf16>, tensor<32x16xf16>)
                       outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
    annotation.mark %r {enable_i4} : tensor<16x16xf32>
    return %r : tensor<16x16xf32>
  }
}
