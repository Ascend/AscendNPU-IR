// RUN: bishengir-opt %s -hfusion-auto-vectorize-v2="emit-transform-sequence=true tree-reduce=false" -mlir-disable-threading -mlir-print-ir-before=canonicalize -mlir-print-ir-module-scope -o %t 2> %t.before
// RUN: FileCheck %s --check-prefix=BEFORE --implicit-check-not=_fused_ < %t.before
// RUN: FileCheck %s < %t

// The intermediate caller inlines two calls and is then inlined itself.
// Only the surviving caller needs cleanup, with both selects still visible.
// BEFORE: IR Dump Before {{.*}} (canonicalize)
// BEFORE: func.func @large_caller(
// BEFORE-COUNT-2: arith.select
// BEFORE-NOT: (canonicalize)

// The condition is known only in the caller. Check the input seen by AV2
// before interpretation, when no transform has had a chance to fold it.
// CHECK-NOT: func.func private @large_caller_fused_
// CHECK-LABEL: func.func @large_caller(
// CHECK-SAME: %[[INPUT:[^:]+]]: tensor<3x70x64xf32>
// CHECK-NOT: func.call
// CHECK-NOT: arith.select
// CHECK: linalg.reduce ins(%[[INPUT]] : tensor<3x70x64xf32>)
module {
  func.func private @large_caller_fused_0(%cond: i1, %a: tensor<3x70x64xf32>, %b: tensor<3x70x64xf32>) -> tensor<3x70x64xf32>
      attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, parallel_mode = "simd"} {
    %result = arith.select %cond, %a, %b : tensor<3x70x64xf32>
    return %result : tensor<3x70x64xf32>
  }

  func.func private @large_caller_fused_1(%cond: i1, %a: tensor<3x70x64xf32>, %b: tensor<3x70x64xf32>) -> tensor<3x70x64xf32>
      attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, parallel_mode = "simd"} {
    %first = func.call @large_caller_fused_0(%cond, %a, %b) : (i1, tensor<3x70x64xf32>, tensor<3x70x64xf32>) -> tensor<3x70x64xf32>
    %second = func.call @large_caller_fused_0(%cond, %first, %b) : (i1, tensor<3x70x64xf32>, tensor<3x70x64xf32>) -> tensor<3x70x64xf32>
    return %second : tensor<3x70x64xf32>
  }

  func.func @large_caller(%a: tensor<3x70x64xf32>, %b: tensor<3x70x64xf32>, %init: tensor<3x64xf32>) -> tensor<3x64xf32>
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, parallel_mode = "simd"} {
    %true = arith.constant true
    %input = func.call @large_caller_fused_1(%true, %a, %b) : (i1, tensor<3x70x64xf32>, tensor<3x70x64xf32>) -> tensor<3x70x64xf32>
    %result = linalg.reduce ins(%input : tensor<3x70x64xf32>) outs(%init : tensor<3x64xf32>) dimensions = [1]
      (%value: f32, %acc: f32) {
        %sum = arith.addf %value, %acc : f32
        linalg.yield %sum : f32
      }
    return %result : tensor<3x64xf32>
  }
}
