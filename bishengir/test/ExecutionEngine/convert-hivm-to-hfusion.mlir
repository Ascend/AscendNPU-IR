// REQUIRES: execution-engine
// RUN: bishengir-opt --convert-hivm-to-hfusion="convert-to-named-op=true" %s | FileCheck %s --check-prefixes=COMMON
// RUN: bishengir-opt --convert-hivm-to-hfusion="convert-to-named-op=false" %s | FileCheck %s --check-prefixes=COMMON

// COMMON-LABEL: func.func @integer_tensor_bitwise_named_lowering
module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  func.func @integer_tensor_bitwise_named_lowering(%a: tensor<16xi32>, %b: tensor<16xi32>, %dst: tensor<16xi32>) -> tensor<16xi32> {
      // COMMON: %[[AND:.*]] = linalg.map { arith.andi }
      %0 = hivm.hir.vand ins(%a, %b : tensor<16xi32>, tensor<16xi32>) outs(%dst : tensor<16xi32>) -> tensor<16xi32>

      // COMMON: %[[OR:.*]] = linalg.map { arith.ori }
      %1 = hivm.hir.vor ins(%0, %b : tensor<16xi32>, tensor<16xi32>) outs(%dst : tensor<16xi32>) -> tensor<16xi32>

      // COMMON: %[[XOR:.*]] = linalg.map { arith.xori }
      %2 = hivm.hir.vxor ins(%1, %b : tensor<16xi32>, tensor<16xi32>) outs(%dst : tensor<16xi32>) -> tensor<16xi32>

      func.return %2 : tensor<16xi32>
  }
}

// -----

// Multi-function module: the host entry and the AIC (cube) function must be
// skipped, while every collected AIV function must be rewritten with the same
// pattern set. @aiv_second is the regression guard: the pattern set must not
// be moved-from by the first greedy application, otherwise the second
// function would keep its hivm.hir.vadd.

module attributes {hacc.target = #hacc.target<"Ascend910_9589">} {
  // COMMON-LABEL: func.func @host_entry
  // COMMON-NOT: linalg.add
  // COMMON: hivm.hir.vadd
  func.func @host_entry(%a: tensor<16xf32>, %b: tensor<16xf32>, %dst: tensor<16xf32>) -> tensor<16xf32> attributes {hacc.function_kind = #hacc.function_kind<HOST>, hacc.host_func_type = #hacc.host_func_type<host_entry>} {
    %0 = hivm.hir.vadd ins(%a, %b : tensor<16xf32>, tensor<16xf32>) outs(%dst : tensor<16xf32>) -> tensor<16xf32>
    return %0 : tensor<16xf32>
  }

  // COMMON-LABEL: func.func @aic_func
  // COMMON-NOT: linalg.add
  // COMMON: hivm.hir.vadd
  func.func @aic_func(%a: tensor<16xf32>, %b: tensor<16xf32>, %dst: tensor<16xf32>) -> tensor<16xf32> attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %0 = hivm.hir.vadd ins(%a, %b : tensor<16xf32>, tensor<16xf32>) outs(%dst : tensor<16xf32>) -> tensor<16xf32>
    return %0 : tensor<16xf32>
  }

  // COMMON-LABEL: func.func @aiv_first
  // COMMON: linalg.add
  func.func @aiv_first(%a: tensor<16xf32>, %b: tensor<16xf32>, %dst: tensor<16xf32>) -> tensor<16xf32> attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %0 = hivm.hir.vadd ins(%a, %b : tensor<16xf32>, tensor<16xf32>) outs(%dst : tensor<16xf32>) -> tensor<16xf32>
    return %0 : tensor<16xf32>
  }

  // COMMON-LABEL: func.func @aiv_second
  // COMMON: linalg.add
  func.func @aiv_second(%a: tensor<16xf32>, %b: tensor<16xf32>, %dst: tensor<16xf32>) -> tensor<16xf32> attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %0 = hivm.hir.vadd ins(%a, %b : tensor<16xf32>, tensor<16xf32>) outs(%dst : tensor<16xf32>) -> tensor<16xf32>
    return %0 : tensor<16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // COMMON-LABEL: func.func @cast_unsigned_mode_si2ui
  func.func @cast_unsigned_mode_si2ui(%src: tensor<16xi32>, %dst: tensor<16xi8>) -> tensor<16xi8> {
    // COMMON: %[[CAST:.*]] = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<trunc>, unsigned_mode = #hfusion.unsigned_mode<si2ui>}
    %0 = hivm.hir.vcast {hivm.unsigned_mode = #hivm.unsigned_mode<si2ui>} ins(%src : tensor<16xi32>) outs(%dst : tensor<16xi8>) round_mode = <trunc> cast = <cast_unsigned> -> tensor<16xi8>
    // COMMON: return %[[CAST]] : tensor<16xi8>
    return %0 : tensor<16xi8>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  // COMMON-LABEL: func.func @vsub_zero_minuend_scalar
  func.func @vsub_zero_minuend_scalar(%src: tensor<16xf32>, %dst: tensor<16xf32>) -> tensor<16xf32> {
    // COMMON-NOT: linalg.fill
    // COMMON: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
    %z = arith.constant 0.000000e+00 : f32
    // COMMON: %[[SUB:.*]] = linalg.sub ins(%[[ZERO]], %arg0 : f32, tensor<16xf32>) outs(%arg1 : tensor<16xf32>) -> tensor<16xf32>
    %0 = hivm.hir.vsub ins(%z, %src : f32, tensor<16xf32>) outs(%dst : tensor<16xf32>) -> tensor<16xf32>
    return %0 : tensor<16xf32>
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  // COMMON-LABEL: func.func @vsub_zero_minuend_broadcast_910b
  func.func @vsub_zero_minuend_broadcast_910b(%src: tensor<16xf32>, %dst: tensor<16xf32>) -> tensor<16xf32> {
    // COMMON: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
    %z = arith.constant 0.000000e+00 : f32
    // COMMON: %[[EMPTY:.*]] = tensor.empty() : tensor<16xf32>
    // COMMON: %[[FILL:.*]] = linalg.fill ins(%[[ZERO]] : f32) outs(%[[EMPTY]] : tensor<16xf32>) -> tensor<16xf32>
    // COMMON: linalg.sub ins(%[[FILL]], %arg0 : tensor<16xf32>, tensor<16xf32>) outs(%arg1 : tensor<16xf32>) -> tensor<16xf32>
    %0 = hivm.hir.vsub ins(%z, %src : f32, tensor<16xf32>) outs(%dst : tensor<16xf32>) -> tensor<16xf32>
    return %0 : tensor<16xf32>
  }
}
