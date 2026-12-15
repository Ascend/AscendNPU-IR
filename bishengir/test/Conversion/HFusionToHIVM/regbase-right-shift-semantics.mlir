// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9579 -convert-hfusion-to-hivm -hivm-vectorize | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend960DT_968B7 -convert-hfusion-to-hivm -hivm-vectorize | FileCheck %s

// An arithmetic shift keeps the sign bit. For -3 >> 1 the result is -2.
func.func @signed_shift(%input: tensor<64xi32>, %amount: i32,
                        %init: tensor<64xi32>) -> tensor<64xi32> {
  %result = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrsi>}
      ins(%input, %amount : tensor<64xi32>, i32) outs(%init : tensor<64xi32>)
      -> tensor<64xi32>
  return %result : tensor<64xi32>
}

// CHECK-LABEL: func.func private @signed_shift_fused
// CHECK: arith.shrsi {{.*}} : vector<64xi32>

// A logical shift fills with zeroes. For 0xfffd >> 1 the result is 0x7ffe.
func.func @unsigned_shift(%input: tensor<64xi16>, %amount: i16,
                          %init: tensor<64xi16>) -> tensor<64xi16> {
  %result = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrui>}
      ins(%input, %amount : tensor<64xi16>, i16) outs(%init : tensor<64xi16>)
      -> tensor<64xi16>
  return %result : tensor<64xi16>
}

// CHECK-LABEL: func.func private @unsigned_shift_fused
// CHECK: arith.shrui {{.*}} : vector<64xi16>

// Keep the signed i64 shift available for scalar lowering after bufferization.
func.func @signed_i64(%input: tensor<64xi64>, %amount: i64,
                      %init: tensor<64xi64>) -> tensor<64xi64> {
  %result = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrsi>}
      ins(%input, %amount : tensor<64xi64>, i64) outs(%init : tensor<64xi64>)
      -> tensor<64xi64>
  return %result : tensor<64xi64>
}

// CHECK-LABEL: func.func @signed_i64(
// CHECK: hivm.hir.vshr
// CHECK-SAME: round : false
// CHECK-NOT: is_signed : false
// CHECK: return

// The register-pair implementation supports logical shifts of i64 values.
func.func @unsigned_i64(%input: tensor<64xi64>, %amount: i64,
                        %init: tensor<64xi64>) -> tensor<64xi64> {
  %result = hfusion.elemwise_binary {fun = #hfusion.binary_fn<shrui>}
      ins(%input, %amount : tensor<64xi64>, i64) outs(%init : tensor<64xi64>)
      -> tensor<64xi64>
  return %result : tensor<64xi64>
}

// CHECK-LABEL: func.func private @unsigned_i64_fused
// CHECK: arith.shrui {{.*}} : vector<{{[0-9]+}}xi64>

// HIVM also has a rounded form, which the tensor vectorizer leaves intact.
func.func @rounded_shift(%input: tensor<64xi32>, %amount: i32,
                         %init: tensor<64xi32>) -> tensor<64xi32> {
  %result = hivm.hir.vshr ins(%input, %amount : tensor<64xi32>, i32)
      outs(%init : tensor<64xi32>) round : true -> tensor<64xi32>
  return %result : tensor<64xi32>
}

// CHECK-LABEL: func.func @rounded_shift(
// CHECK: hivm.hir.vshr
// CHECK-NOT: round : false
// CHECK: return
