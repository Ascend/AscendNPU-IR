// RUN: bishengir-opt %s -legalize-f16-for-triton -cse -sccp -canonicalize | FileCheck %s

// CHECK-LABEL: tt.func @f16_add_then_extend
tt.func @f16_add_then_extend(%lhs: tensor<16xf16>, %rhs: tensor<16xf16>) -> tensor<16xf32> {
  // CHECK: %[[SUM:.*]] = arith.addf {{.*}} : tensor<16xf32>
  // CHECK-NEXT: %[[ROUNDED:.*]] = arith.truncf %[[SUM]] : tensor<16xf32> to tensor<16xf16>
  // CHECK-NEXT: %[[EXTENDED:.*]] = arith.extf %[[ROUNDED]] : tensor<16xf16> to tensor<16xf32>
  // CHECK-NEXT: tt.return %[[EXTENDED]] : tensor<16xf32>
  %sum = arith.addf %lhs, %rhs : tensor<16xf16>
  %extended = arith.extf %sum : tensor<16xf16> to tensor<16xf32>
  tt.return %extended : tensor<16xf32>
}

// CHECK-LABEL: tt.func @bf16_mul_then_extend
tt.func @bf16_mul_then_extend(%lhs: tensor<16xbf16>, %rhs: tensor<16xbf16>) -> tensor<16xf32> {
  // CHECK: %[[PRODUCT:.*]] = arith.mulf {{.*}} : tensor<16xf32>
  // CHECK-NEXT: %[[ROUNDED:.*]] = arith.truncf %[[PRODUCT]] : tensor<16xf32> to tensor<16xbf16>
  // CHECK-NEXT: %[[EXTENDED:.*]] = arith.extf %[[ROUNDED]] : tensor<16xbf16> to tensor<16xf32>
  // CHECK-NEXT: tt.return %[[EXTENDED]] : tensor<16xf32>
  %product = arith.mulf %lhs, %rhs : tensor<16xbf16>
  %extended = arith.extf %product : tensor<16xbf16> to tensor<16xf32>
  tt.return %extended : tensor<16xf32>
}
