// RUN: bishengir-opt -hfusion-decompose -hfusion-normalize-ops -convert-hfusion-to-hivm="mm-map-mode=macro_instr" %s -split-input-file -verify-diagnostics | FileCheck %s

// Check typed inputs and native eligibility after the FP8 software fallback.

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  // A matching storage type cannot hide contradictory FP8 formats.
  func.func @test_matmulscale_format_element_mismatch(
      %arg0: tensor<4x64xi8>, %arg1: tensor<64x16xi8>,
      %arg2: tensor<4x2xi8>, %arg3: tensor<16x2xi8>)
      -> tensor<4x16xf32> {
    %a_empty = tensor.empty() : tensor<4x64xf8E5M2>
    %a_fp8 = hfusion.bitcast ins(%arg0 : tensor<4x64xi8>)
      outs(%a_empty : tensor<4x64xf8E5M2>) -> tensor<4x64xf8E5M2>
    %b_empty = tensor.empty() : tensor<64x16xf8E5M2>
    %b_fp8 = hfusion.bitcast ins(%arg1 : tensor<64x16xi8>)
      outs(%b_empty : tensor<64x16xf8E5M2>) -> tensor<64x16xf8E5M2>
    %acc = tensor.empty() : tensor<4x16xf32>
    // expected-error@+1 {{format attributes must match typed FP8 inputs}}
    %res = hfusion.matmul_mx {lhsFormat = 2 : i32, rhsFormat = 2 : i32}
      ins(%a_fp8, %b_fp8, %arg2, %arg3 :
          tensor<4x64xf8E5M2>, tensor<64x16xf8E5M2>,
          tensor<4x2xi8>, tensor<16x2xi8>)
      outs(%acc : tensor<4x16xf32>) -> tensor<4x16xf32>
    return %res : tensor<4x16xf32>
  }
}

// -----
module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  // CHECK-LABEL: func.func @test_matmulscale_format_without_bitcast
  // Format set but inputs are plain fp8 (no i8 bitcast) -> do not inline.
  // CHECK: hivm.hir.mmadmxL1
  // CHECK-SAME: f8E5M2
  func.func @test_matmulscale_format_without_bitcast(
      %arg0: tensor<4x64xf8E5M2>, %arg1: tensor<64x16xf8E5M2>,
      %arg2: tensor<4x2xi8>, %arg3: tensor<16x2xi8>)
      -> tensor<4x16xf32> {
    %acc = tensor.empty() : tensor<4x16xf32>
    %res = hfusion.matmul_mx {lhsFormat = 1 : i32, rhsFormat = 1 : i32}
      ins(%arg0, %arg1, %arg2, %arg3 :
          tensor<4x64xf8E5M2>, tensor<64x16xf8E5M2>,
          tensor<4x2xi8>, tensor<16x2xi8>)
      outs(%acc : tensor<4x16xf32>) -> tensor<4x16xf32>
    return %res : tensor<4x16xf32>
  }
}

// -----

// An unrealized cast can change the element type. The native query and the
// emitted MMAD MX must both use its typed FP8 result.
// CHECK-LABEL: func.func @fp8_unrealized_cast(
// CHECK: %[[A:.*]] = builtin.unrealized_conversion_cast {{.*}} : tensor<16x64xi8> to tensor<16x64xf8E5M2>
// CHECK: hivm.hir.mmadmxL1 ins(%[[A]],
// CHECK-SAME: : tensor<16x64xf8E5M2>, tensor<64x16xf8E5M2>,
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @fp8_unrealized_cast(%raw: tensor<16x64xi8>, %b: tensor<64x16xf8E5M2>,
      %s: tensor<16x2xi8>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %a = builtin.unrealized_conversion_cast %raw : tensor<16x64xi8> to tensor<16x64xf8E5M2>
    %r = hfusion.matmul_mx
        ins(%a, %b, %s, %s : tensor<16x64xf8E5M2>, tensor<64x16xf8E5M2>,
            tensor<16x2xi8>, tensor<16x2xi8>)
        outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %r : tensor<16x16xf32>
  }
}

// -----

// 32 storage bytes represent K=64 for packed FP4 but K=32 for FP8.
// CHECK-LABEL: func.func @packed_fp4_k64
// CHECK: hivm.hir.mmadmxL1 {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
// CHECK: return
// CHECK-LABEL: func.func @fp8_k32
// CHECK-NOT: hivm.hir.mmadmxL1
// CHECK: hivm.hir.mmadL1
// CHECK-SAME: tensor<16x32xf32>, tensor<32x16xf32>
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @packed_fp4_k64(%a: tensor<16x32xi8>, %b: tensor<32x16xi8>,
                             %s: tensor<16x2xi8>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %r = hfusion.matmul_mx {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
        ins(%a, %b, %s, %s : tensor<16x32xi8>, tensor<32x16xi8>, tensor<16x2xi8>, tensor<16x2xi8>)
        outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %r : tensor<16x16xf32>
  }

  func.func @fp8_k32(%a: tensor<16x32xf8E4M3FN>, %b: tensor<32x16xf8E4M3FN>,
                     %s: tensor<16x1xi8>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    %r = hfusion.matmul_mx
        ins(%a, %b, %s, %s : tensor<16x32xf8E4M3FN>, tensor<32x16xf8E4M3FN>, tensor<16x1xi8>, tensor<16x1xi8>)
        outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %r : tensor<16x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @packed_fp4_k32(%a: tensor<16x16xi8>, %b: tensor<16x16xi8>,
      %s: tensor<16x1xi8>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    // expected-error@+2 {{no native MMAD MX}}
    // expected-error@+1 {{failed to legalize operation 'hfusion.matmul_mx'}}
    %r = hfusion.matmul_mx {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
        ins(%a, %b, %s, %s : tensor<16x16xi8>, tensor<16x16xi8>,
            tensor<16x1xi8>, tensor<16x1xi8>)
        outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %r : tensor<16x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @packed_fp4_k96(%a: tensor<16x48xi8>, %b: tensor<48x16xi8>,
      %s: tensor<16x3xi8>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    // expected-error@+2 {{no native MMAD MX}}
    // expected-error@+1 {{failed to legalize operation 'hfusion.matmul_mx'}}
    %r = hfusion.matmul_mx {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
        ins(%a, %b, %s, %s : tensor<16x48xi8>, tensor<48x16xi8>,
            tensor<16x3xi8>, tensor<16x3xi8>)
        outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %r : tensor<16x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @packed_fp4_k64_fp16(%a: tensor<16x32xi8>, %b: tensor<32x16xi8>,
      %s: tensor<16x2xi8>, %c: tensor<16x16xf16>) -> tensor<16x16xf16> {
    // expected-error@+2 {{no native MMAD MX}}
    // expected-error@+1 {{failed to legalize operation 'hfusion.matmul_mx'}}
    %r = hfusion.matmul_mx {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
        ins(%a, %b, %s, %s : tensor<16x32xi8>, tensor<32x16xi8>,
            tensor<16x2xi8>, tensor<16x2xi8>)
        outs(%c : tensor<16x16xf16>) -> tensor<16x16xf16>
    return %r : tensor<16x16xf16>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @fp8_dynamic_k(%a: tensor<16x?xf8E5M2>, %b: tensor<?x16xf8E5M2>,
      %s: tensor<16x?xi8>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    // expected-error@+2 {{no native MMAD MX}}
    // expected-error@+1 {{failed to legalize operation 'hfusion.matmul_mx'}}
    %r = hfusion.matmul_mx
        ins(%a, %b, %s, %s : tensor<16x?xf8E5M2>, tensor<?x16xf8E5M2>,
            tensor<16x?xi8>, tensor<16x?xi8>)
        outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %r : tensor<16x16xf32>
  }
}

// -----

// Even with aligned K, dynamic dimensions cannot be used as constant tile
// sizes by the MX layout conversion.
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @fp8_dynamic_m(%a: tensor<?x64xf8E5M2>, %b: tensor<64x16xf8E5M2>,
      %sa: tensor<?x2xi8>, %sb: tensor<16x2xi8>, %c: tensor<?x16xf32>) -> tensor<?x16xf32> {
    // expected-error@+2 {{no native MMAD MX}}
    // expected-error@+1 {{failed to legalize operation 'hfusion.matmul_mx'}}
    %r = hfusion.matmul_mx
        ins(%a, %b, %sa, %sb : tensor<?x64xf8E5M2>, tensor<64x16xf8E5M2>,
            tensor<?x2xi8>, tensor<16x2xi8>)
        outs(%c : tensor<?x16xf32>) -> tensor<?x16xf32>
    return %r : tensor<?x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @fp8_dynamic_scale_groups(%a: tensor<16x64xf8E5M2>, %b: tensor<64x16xf8E5M2>,
      %sa: tensor<16x2xi8>, %sb: tensor<16x?xi8>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    // expected-error@+2 {{no native MMAD MX}}
    // expected-error@+1 {{failed to legalize operation 'hfusion.matmul_mx'}}
    %r = hfusion.matmul_mx
        ins(%a, %b, %sa, %sb : tensor<16x64xf8E5M2>, tensor<64x16xf8E5M2>,
            tensor<16x2xi8>, tensor<16x?xi8>)
        outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %r : tensor<16x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @fp8_incomplete_scale(%a: tensor<16x32xf8E5M2>, %b: tensor<32x16xf8E5M2>,
      %s: tensor<16x2xi8>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    // expected-error@+2 {{no native MMAD MX}}
    // expected-error@+1 {{failed to legalize operation 'hfusion.matmul_mx'}}
    %r = hfusion.matmul_mx
        ins(%a, %b, %s, %s : tensor<16x32xf8E5M2>, tensor<32x16xf8E5M2>,
            tensor<16x2xi8>, tensor<16x2xi8>)
        outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %r : tensor<16x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @packed_fp4_incomplete_scale(%a: tensor<16x32xi8>, %b: tensor<32x16xi8>,
      %s: tensor<16x1xi8>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    // expected-error@+2 {{no native MMAD MX}}
    // expected-error@+1 {{failed to legalize operation 'hfusion.matmul_mx'}}
    %r = hfusion.matmul_mx {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
        ins(%a, %b, %s, %s : tensor<16x32xi8>, tensor<32x16xi8>,
            tensor<16x1xi8>, tensor<16x1xi8>)
        outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %r : tensor<16x16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @partial_profile_miss(%a: tensor<16x16xi8>, %b: tensor<16x16xi8>,
      %s: tensor<16x1xi8>, %c: tensor<16x16xf32>) -> tensor<16x16xf32> {
    // expected-error@+2 {{no native MMAD MX}}
    // expected-error@+1 {{failed to legalize operation 'hfusion.matmul_mx'}}
    %r = hfusion.matmul_mx {lhsFormat = 3 : i32, rhsFormat = 3 : i32}
        ins(%a, %b, %s, %s : tensor<16x16xi8>, tensor<16x16xi8>,
            tensor<16x1xi8>, tensor<16x1xi8>)
        outs(%c : tensor<16x16xf32>) -> tensor<16x16xf32>
    return %r : tensor<16x16xf32>
  }
}

// -----

// Typed FP8 with a non-f32 accumulator cannot use ordinary FP32 MMAD either.
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @fp8_k32_bf16_acc(%a: tensor<16x32xf8E5M2>, %b: tensor<32x16xf8E5M2>,
      %s: tensor<16x1xi8>, %c: tensor<16x16xbf16>) -> tensor<16x16xbf16> {
    // expected-error@+2 {{no native MMAD MX}}
    // expected-error@+1 {{failed to legalize operation 'hfusion.matmul_mx'}}
    %r = hfusion.matmul_mx
        ins(%a, %b, %s, %s : tensor<16x32xf8E5M2>, tensor<32x16xf8E5M2>,
            tensor<16x1xi8>, tensor<16x1xi8>)
        outs(%c : tensor<16x16xbf16>) -> tensor<16x16xbf16>
    return %r : tensor<16x16xbf16>
  }
}
