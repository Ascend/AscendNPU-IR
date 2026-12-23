// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 %s --hfusion-simplify-ops -split-input-file | FileCheck %s

// CHECK-LABEL: @unusedCast
// CHECK-SAME: (%[[arg0:.*]]: tensor<bf16>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<bf16>

func.func @unusedCast(%arg0 : tensor<bf16>) -> tensor<bf16> {
  %empty = tensor.empty() : tensor<f32>
  %0 = hfusion.cast ins(%arg0 : tensor<bf16>) outs(%empty : tensor<f32>) -> tensor<f32>
  return %arg0 : tensor<bf16>
}

// -----

// CHECK-LABEL: @sameTypes
// CHECK-SAME: (%[[arg0:.*]]: tensor<bf16>)
// CHECK: hfusion.cast
// CHECK-NOT: return %[[arg0]]

func.func @sameTypes(%arg0: tensor<bf16>) -> tensor<bf16> {
    %empty = tensor.empty() : tensor<bf16>
    %0 = hfusion.cast ins(%arg0 : tensor<bf16>) outs(%empty: tensor<bf16>) -> tensor<bf16>
    return %0 : tensor<bf16>
}

// -----

// CHECK-LABEL: @pair
// CHECK-SAME: (%[[arg0:.*]]: tensor<bf16>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<bf16>

func.func @pair(%arg0: tensor<bf16>) -> tensor<bf16> {
    %empty_f32 = tensor.empty() : tensor<f32>
    %empty_bf16 = tensor.empty() : tensor<bf16>
    %0 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%arg0 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    %1 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%0 : tensor<f32>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    return %1 : tensor<bf16>
}

// -----

// CHECK-LABEL: @pairNoFastmathUpcast
// CHECK-SAME: (%[[arg0:.*]]: tensor<bf16>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<bf16>

func.func @pairNoFastmathUpcast(%arg0: tensor<bf16>) -> tensor<bf16> {
    %empty_f32 = tensor.empty() : tensor<f32>
    %empty_bf16 = tensor.empty() : tensor<bf16>
    %0 = hfusion.cast ins(%arg0 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    %1 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%0 : tensor<f32>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    return %1 : tensor<bf16>
}

// -----

// CHECK-LABEL: @castChainThroughExpandShape
// CHECK-NOT: hfusion.cast
// CHECK: tensor.expand_shape %[[arg0:.*]]
// CHECK-NOT: hfusion.cast
// CHECK: return
func.func @castChainThroughExpandShape(%arg0: tensor<8xf32>) -> tensor<1x8xf32> {
    %empty_bf16 = tensor.empty() : tensor<8xbf16>
    %down = hfusion.cast {arith.fastmath = #arith.fastmath<contract>}
        ins(%arg0 : tensor<8xf32>) outs(%empty_bf16 : tensor<8xbf16>)
        -> tensor<8xbf16>
    %expanded = tensor.expand_shape %down [[0, 1]] output_shape [1, 8]
        : tensor<8xbf16> into tensor<1x8xbf16>
    %empty_f32 = tensor.empty() : tensor<1x8xf32>
    %up = hfusion.cast
        ins(%expanded : tensor<1x8xbf16>) outs(%empty_f32 : tensor<1x8xf32>)
        -> tensor<1x8xf32>
    return %up : tensor<1x8xf32>
}

// -----

// CHECK-LABEL: @castChainThroughCollapseShape
// CHECK-NOT: hfusion.cast
// CHECK: tensor.collapse_shape %[[arg0:.*]]
// CHECK-NOT: hfusion.cast
// CHECK: return
func.func @castChainThroughCollapseShape(%arg0: tensor<1x8xf32>) -> tensor<8xf32> {
    %empty_bf16 = tensor.empty() : tensor<1x8xbf16>
    %down = hfusion.cast {arith.fastmath = #arith.fastmath<contract>}
        ins(%arg0 : tensor<1x8xf32>) outs(%empty_bf16 : tensor<1x8xbf16>)
        -> tensor<1x8xbf16>
    %collapsed = tensor.collapse_shape %down [[0, 1]]
        : tensor<1x8xbf16> into tensor<8xbf16>
    %empty_f32 = tensor.empty() : tensor<8xf32>
    %up = hfusion.cast
        ins(%collapsed : tensor<8xbf16>) outs(%empty_f32 : tensor<8xf32>)
        -> tensor<8xf32>
    return %up : tensor<8xf32>
}

// -----

// CHECK-LABEL: @castChainThroughReshape
// CHECK-NOT: hfusion.cast
// CHECK: tensor.reshape %[[arg0:.*]]
// CHECK-NOT: hfusion.cast
// CHECK: return
func.func @castChainThroughReshape(%arg0: tensor<8xf32>, %shape: tensor<2xi64>)
    -> tensor<1x8xf32> {
    %empty_bf16 = tensor.empty() : tensor<8xbf16>
    %down = hfusion.cast {arith.fastmath = #arith.fastmath<contract>}
        ins(%arg0 : tensor<8xf32>) outs(%empty_bf16 : tensor<8xbf16>)
        -> tensor<8xbf16>
    %reshaped = tensor.reshape %down(%shape)
        : (tensor<8xbf16>, tensor<2xi64>) -> tensor<1x8xbf16>
    %empty_f32 = tensor.empty() : tensor<1x8xf32>
    %up = hfusion.cast
        ins(%reshaped : tensor<1x8xbf16>) outs(%empty_f32 : tensor<1x8xf32>)
        -> tensor<1x8xf32>
    return %up : tensor<1x8xf32>
}

// -----

// CHECK-LABEL: @symmetricChain
// CHECK-SAME: (%[[arg0:.*]]: tensor<bf16>)
// CHECK-COUNT-4: hfusion.cast
// CHECK-NOT: return %[[arg0]]
// CHECK: return {{.*}} : tensor<bf16>

func.func @symmetricChain(%arg0: tensor<bf16>) -> tensor<bf16> {
    %empty_f32 = tensor.empty() : tensor<f32>
    %empty_i1 = tensor.empty() : tensor<i1>
    %empty_bf16 = tensor.empty() : tensor<bf16>
    %0 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%arg0 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    %1 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%0 : tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
    %2 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%1 : tensor<i1>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    %3 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%2 : tensor<f32>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    return %3 : tensor<bf16>
}

// -----

// CHECK-LABEL: @asymmetricChain
// CHECK-3: hfusion.cast

func.func @asymmetricChain(%arg0: tensor<bf16>) -> tensor<bf16> {
    %empty_f32 = tensor.empty() : tensor<f32>
    %empty_i1 = tensor.empty() : tensor<i1>
    %empty_bf16 = tensor.empty() : tensor<bf16>
    %0 = hfusion.cast ins(%arg0 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    %1 = hfusion.cast ins(%0 : tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
    %2 = hfusion.cast ins(%1 : tensor<i1>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    return %2 : tensor<bf16>
}

// -----

// CHECK-LABEL: @unusedChain
// CHECK-SAME: (%[[arg0:.*]]: tensor<bf16>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<bf16>

func.func @unusedChain(%arg0: tensor<bf16>) -> tensor<bf16> {
    %empty_f32 = tensor.empty() : tensor<f32>
    %empty_bf16 = tensor.empty() : tensor<bf16>
    %0 = hfusion.cast ins(%arg0 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    %1 = hfusion.cast ins(%0 : tensor<f32>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    return %arg0 : tensor<bf16>
}

// -----

// CHECK-LABEL: @bifurcation
// CHECK-SAME: (%[[arg0:.*]]: tensor<bf16>)
// CHECK-4: hfusion.cast

func.func @bifurcation(%arg0: tensor<bf16>) -> tensor<bf16> {
    %empty_f32 = tensor.empty() : tensor<f32>
    %empty_i1 = tensor.empty() : tensor<i1>
    %empty_bf16 = tensor.empty() : tensor<bf16>
    %0 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%arg0 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    %1 = hfusion.cast ins(%0 : tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
    %2 = hfusion.cast ins(%1 : tensor<i1>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    %3 = hfusion.cast ins(%1 : tensor<i1>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    %4 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%3 : tensor<f32>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    %add_res = linalg.elemwise_binary { add, fun = #linalg.binary_fn<add> } ins(%2, %4 : tensor<bf16>, tensor<bf16>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    return %add_res : tensor<bf16>
}

// -----

// CHECK-LABEL: @bifurcationMultiOuts
// CHECK-SAME: (%[[arg0:.*]]: tensor<bf16>)
// CHECK: %[[cast0:.*]] = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%[[arg0]] : tensor<bf16>)
// CHECK: return %[[cast0]], %[[arg0]] : tensor<f32>, tensor<bf16>
func.func @bifurcationMultiOuts(%arg0: tensor<bf16>) -> (tensor<f32>, tensor<bf16>) {
    %empty_f32 = tensor.empty() : tensor<f32>
    %empty_bf16 = tensor.empty() : tensor<bf16>
    %0 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%arg0 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    %1 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%0 : tensor<f32>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    return %0, %1 : tensor<f32>, tensor<bf16>
}

// -----

// CHECK-LABEL: @unusedBifurcation
// CHECK-SAME: (%[[arg0:.*]]: tensor<bf16>)
// CHECK-NOT: hfusion.cast
// CHECK: %[[result:.*]] = linalg.elemwise_binary
// CHECK: %[[arg0]], %[[arg0]] : tensor<bf16>, tensor<bf16>
// CHECK-NOT: hfusion.cast
// CHECK: return %[[result]] : tensor<bf16>

func.func @unusedBifurcation(%arg0: tensor<bf16>) -> tensor<bf16> {
    %empty_f32 = tensor.empty() : tensor<f32>
    %empty_i1 = tensor.empty() : tensor<i1>
    %empty_bf16 = tensor.empty() : tensor<bf16>
    %0 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%arg0 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    %1 = hfusion.cast ins(%0 : tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
    %2 = hfusion.cast ins(%1 : tensor<i1>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    %3 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%0 : tensor<f32>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    %add_res = linalg.elemwise_binary { add, fun = #linalg.binary_fn<add> } ins(%arg0, %3 : tensor<bf16>, tensor<bf16>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    return %add_res : tensor<bf16>
}

// -----

// CHECK-LABEL: @liveSingleCast
// CHECK-SAME: (%[[arg0:.*]]: tensor<bf16>)
// CHECK: %[[liveCast:.*]] = hfusion.cast ins(%[[arg0]]
// CHECK: return %[[liveCast]] : tensor<f32>

func.func @liveSingleCast(%arg0: tensor<bf16>) -> tensor<f32> {
    %empty_f32 = tensor.empty() : tensor<f32>
    %0 = hfusion.cast ins(%arg0 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    return %0 : tensor<f32>
}

// -----

// CHECK-LABEL: @liveChain
// CHECK-SAME: (%[[arg0:.*]]: tensor<bf16>)
// CHECK: %[[cast0:.*]] = hfusion.cast ins(%[[arg0]]
// CHECK: %[[cast1:.*]] = hfusion.cast ins(%[[cast0]]
// CHECK: return %[[cast1]] : tensor<f32>

func.func @liveChain(%arg0: tensor<bf16>) -> tensor<f32> {
    %empty_i1 = tensor.empty() : tensor<i1>
    %empty_f32 = tensor.empty() : tensor<f32>
    %0 = hfusion.cast ins(%arg0 : tensor<bf16>) outs(%empty_i1 :tensor<i1>) -> tensor<i1>
    %1 = hfusion.cast ins(%0 : tensor<i1>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    return %1 : tensor<f32>
}

// -----

// CHECK-LABEL: @liveBifurcation
// CHECK-SAME: (%[[arg0:.*]]: tensor<bf16>)
// CHECK: %[[cast0:.*]] = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%[[arg0]]
// CHECK-NOT: hfusion.cast
// CHECK: %[[result:.*]] = linalg.elemwise_binary
// CHECK: ins(%[[cast0]], %[[cast0]]
// CHECK: return %[[result]] : tensor<f32>

func.func @liveBifurcation(%arg0: tensor<bf16>) -> tensor<f32> {
    %empty_bf16 = tensor.empty() : tensor<bf16>
    %empty_f32 = tensor.empty() : tensor<f32>
    %0 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%arg0 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    %1 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%0 : tensor<f32>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    %2 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%1 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    %add_res = linalg.elemwise_binary { add, fun = #linalg.binary_fn<add> } ins(%0, %2 : tensor<f32>, tensor<f32>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    return %add_res : tensor<f32>
}

// -----

// CHECK-LABEL: @floorAndCeilCastF32
// CHECK-SAME: (%[[arg0:.*]]: tensor<f32>)
// CHECK: %[[floor:.*]] = hfusion.cast {round_mode = #hfusion.round_mode<floor>} ins(%[[arg0]]
// CHECK: %[[ceil:.*]] = hfusion.cast {round_mode = #hfusion.round_mode<ceil>} ins(%[[arg0]]

func.func @floorAndCeilCastF32(%arg0: tensor<f32>) -> (tensor<f32>, tensor<f32>) {
    %empty_floor = tensor.empty() : tensor<f32>
    %empty_ceil = tensor.empty() : tensor<f32>
    %0 = hfusion.cast {round_mode = #hfusion.round_mode<floor>} ins(%arg0 : tensor<f32>) outs(%empty_floor : tensor<f32>) -> tensor<f32>
    %1 = hfusion.cast {round_mode = #hfusion.round_mode<ceil>} ins(%arg0 : tensor<f32>) outs(%empty_ceil : tensor<f32>) -> tensor<f32>
    return %0, %1 : tensor<f32>, tensor<f32>
}

// -----

// CHECK-LABEL: @castBetweenSameType
// CHECK: hfusion.cast
// CHECK: hfusion.cast
// CHECK: hfusion.cast

func.func @castBetweenSameType(%arg0: tensor<f16>) -> tensor<f16>{
    %empty_0 = tensor.empty() : tensor<f32>
    %empty_1 = tensor.empty() : tensor<f32>
    %empty_2 = tensor.empty() : tensor<f16>
    %0 = hfusion.cast ins(%arg0 : tensor<f16>) outs(%empty_0 : tensor<f32>) -> tensor<f32>
    %1 = hfusion.cast ins(%0 : tensor<f32>) outs(%empty_1 : tensor<f32>) -> tensor<f32>
    %2 = hfusion.cast ins(%1 : tensor<f32>) outs(%empty_2 : tensor<f16>) -> tensor<f16>
    return %2 : tensor<f16>
}

// -----

// Check not to remove live transpose (memref)
// CHECK-LABEL: func @liveTransposeMemref
// CHECK: linalg.transpose
func.func @liveTransposeMemref(%arg0: memref<1x16xf32>, %arg1: memref<16x1xf32>) {
  linalg.transpose ins(%arg0 : memref<1x16xf32>) outs(%arg1 : memref<16x1xf32>) permutation = [1, 0]
  return
}

// -----

// A live 1xA tensor transpose is a packed copy.
// CHECK-LABEL: func @liveTransposeTensor
// CHECK-SAME: %[[ARG0:.*]]: tensor<1x16xf32>
// CHECK-NOT: linalg.transpose
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[ARG0]] {{\[\[}}0, 1{{\]\]}} : tensor<1x16xf32> into tensor<16xf32>
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<16xf32>
// CHECK: %[[COPIED:.*]] = linalg.copy ins(%[[FLAT]] : tensor<16xf32>) outs(%[[EMPTY]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[OUT:.*]] = tensor.expand_shape %[[COPIED]] {{\[\[}}0, 1{{\]\]}} output_shape [16, 1] : tensor<16xf32> into tensor<16x1xf32>
// CHECK: return %[[OUT]]
func.func @liveTransposeTensor(%arg0: tensor<1x16xf32>) -> tensor<16x1xf32> {
  %empty = tensor.empty() : tensor<16x1xf32>
  %0 = linalg.transpose ins(%arg0 : tensor<1x16xf32>) outs(%empty : tensor<16x1xf32>) permutation = [1, 0]
  return %0 : tensor<16x1xf32>
}

// -----

// CHECK-LABEL: func @unusedTranspose
// CHECK-NOT: linalg.transpose
func.func @unusedTranspose(%arg0 : tensor<1x16xf32>) -> tensor<1x16xf32> {
  %empty = tensor.empty() : tensor<16x1xf32>
  %0 = linalg.transpose ins(%arg0 : tensor<1x16xf32>) outs(%empty : tensor<16x1xf32>) permutation = [1, 0]
  return %arg0 : tensor<1x16xf32>
}

// -----

// CHECK-LABEL: func @TransposeChain0
// CHECK: (%[[arg0:.*]]: tensor<1x16xf32>)
// CHECK-NOT: linalg.transpose
// CHECK: return %[[arg0]]
func.func @TransposeChain0(%arg0: tensor<1x16xf32>) -> tensor<1x16xf32> {
  %empty = tensor.empty() : tensor<16x1xf32>
  %empty_transpose = tensor.empty() : tensor<1x16xf32>
  %0 = linalg.transpose ins(%arg0 : tensor<1x16xf32>) outs(%empty : tensor<16x1xf32>) permutation = [1, 0]
  %1 = linalg.transpose ins(%0 : tensor<16x1xf32>) outs(%empty_transpose : tensor<1x16xf32>) permutation = [1, 0]
  return %1 : tensor<1x16xf32>
}

// -----

// The chain folds to one 1xA -> Ax1 transpose, which is then a packed copy.
// CHECK-LABEL: func @TransposeChain1
// CHECK: (%[[arg0:.*]]: tensor<1x16xf32>)
// CHECK-NOT: linalg.transpose
// CHECK: %[[FLAT:.*]] = tensor.collapse_shape %[[arg0]] {{\[\[}}0, 1{{\]\]}} : tensor<1x16xf32> into tensor<16xf32>
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<16xf32>
// CHECK: %[[COPIED:.*]] = linalg.copy ins(%[[FLAT]] : tensor<16xf32>) outs(%[[EMPTY]] : tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[OUT:.*]] = tensor.expand_shape %[[COPIED]] {{\[\[}}0, 1{{\]\]}} output_shape [16, 1] : tensor<16xf32> into tensor<16x1xf32>
// CHECK: return %[[OUT]]
func.func @TransposeChain1(%arg0: tensor<1x16xf32>) -> tensor<16x1xf32> {
  %empty = tensor.empty() : tensor<16x1xf32>
  %empty_transpose = tensor.empty() : tensor<1x16xf32>
  %0 = linalg.transpose ins(%arg0 : tensor<1x16xf32>) outs(%empty : tensor<16x1xf32>) permutation = [1, 0]
  %1 = linalg.transpose ins(%0 : tensor<16x1xf32>) outs(%empty_transpose : tensor<1x16xf32>) permutation = [1, 0]
  %2 = linalg.transpose ins(%1 : tensor<1x16xf32>) outs(%empty : tensor<16x1xf32>) permutation = [1, 0]
  return %2 : tensor<16x1xf32>
}

// -----

// CHECK-LABEL: func @TransposeChain2
// CHECK: (%[[arg0:.*]]: tensor<1x16xf32>)
// CHECK-NOT: linalg.transpose
// CHECK: return %[[arg0]]
func.func @TransposeChain2(%arg0: tensor<1x16xf32>) -> tensor<1x16xf32> {
  %empty = tensor.empty() : tensor<16x1xf32>
  %empty_transpose = tensor.empty() : tensor<1x16xf32>
  %0 = linalg.transpose ins(%arg0 : tensor<1x16xf32>) outs(%empty : tensor<16x1xf32>) permutation = [1, 0]
  %1 = linalg.transpose ins(%0 : tensor<16x1xf32>) outs(%empty_transpose : tensor<1x16xf32>) permutation = [1, 0]
  %2 = linalg.transpose ins(%1 : tensor<1x16xf32>) outs(%empty : tensor<16x1xf32>) permutation = [1, 0]
  %3 = linalg.transpose ins(%2 : tensor<16x1xf32>) outs(%empty_transpose : tensor<1x16xf32>) permutation = [1, 0]
  return %3 : tensor<1x16xf32>
}

// -----

// CHECK-LABEL: func @TransposeChain3
// CHECK: (%[[arg0:.*]]: tensor<1x16x8xf32>)
// CHECK-NOT: linalg.transpose
// CHECK: return %[[arg0]]
func.func @TransposeChain3(%arg0: tensor<1x16x8xf32>) -> tensor<1x16x8xf32> {
  %empty0 = tensor.empty() : tensor<16x1x8xf32>
  %empty1 = tensor.empty() : tensor<8x1x16xf32>
  %empty2 = tensor.empty() : tensor<1x8x16xf32>
  %empty3 = tensor.empty() : tensor<1x16x8xf32>
  %0 = linalg.transpose ins(%arg0 : tensor<1x16x8xf32>) outs(%empty0 : tensor<16x1x8xf32>) permutation = [1, 0, 2]
  %1 = linalg.transpose ins(%0 : tensor<16x1x8xf32>) outs(%empty1 : tensor<8x1x16xf32>) permutation = [2, 1, 0]
  %2 = linalg.transpose ins(%1 : tensor<8x1x16xf32>) outs(%empty2 : tensor<1x8x16xf32>) permutation = [1, 0, 2]
  %3 = linalg.transpose ins(%2 : tensor<1x8x16xf32>) outs(%empty3 : tensor<1x16x8xf32>) permutation = [0, 2, 1]
  return %3 : tensor<1x16x8xf32>
}

// -----
// The loop carries bf16 around an f32 body. Hoisting the cast pair would
// drop the per-iteration rounding to bf16 on the back edge and drift against
// the per-iteration-bf16 reference, so the casts must stay inside the loop.
//
// CHECK-LABEL:   func.func @castInLoop(
// CHECK-SAME:                            %[[VAL_0:.*]]: tensor<1x1x12xbf16>,
// CHECK-SAME:                            %[[VAL_1:.*]]: tensor<1x1x12xbf16>) -> tensor<1x1x12xbf16> {
func.func @castInLoop(%arg0: tensor<1x1x12xbf16>, %arg1: tensor<1x1x12xbf16>) -> tensor<1x1x12xbf16> {
  // CHECK:           %[[VAL_2:.*]] = arith.constant 1 : i32
  // CHECK:           %[[VAL_3:.*]] = arith.constant 4 : i32
  // CHECK:           %[[VAL_4:.*]] = tensor.empty
  // CHECK:           %[[VAL_5:.*]] = tensor.empty
  // CHECK:           %[[VAL_6:.*]] = hfusion.cast
  // CHECK:           %[[VAL_7:.*]] = hfusion.cast
  %c1_i32 = arith.constant 1 : i32
  %c4_i32 = arith.constant 4 : i32
  %0 = tensor.empty() : tensor<1x1x12xbf16>
  %1 = tensor.empty() : tensor<1x1x12xf32>
  %2 = hfusion.cast {enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<1x1x12xbf16>) outs(%1 : tensor<1x1x12xf32>) -> tensor<1x1x12xf32>
  %4 = hfusion.cast {enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%0 : tensor<1x1x12xbf16>) outs(%1 : tensor<1x1x12xf32>) -> tensor<1x1x12xf32>

  // CHECK:           %[[VAL_10:.*]] = scf.for %[[VAL_11:.*]] = %[[VAL_2]] to %[[VAL_3]] step %[[VAL_2]] iter_args(%[[VAL_12:.*]] = %[[VAL_1]]) -> (tensor<1x1x12xbf16>)  : i32 {
  // CHECK:             %[[VAL_13:.*]] = hfusion.cast {{.*}} ins(%[[VAL_12]] : tensor<1x1x12xbf16>) outs(%[[VAL_5]] : tensor<1x1x12xf32>) -> tensor<1x1x12xf32>
  // CHECK:             %[[VAL_14:.*]] = linalg.elemwise_binary {{.*}} ins(%[[VAL_13]], %[[VAL_6]] : tensor<1x1x12xf32>, tensor<1x1x12xf32>) outs(%[[VAL_7]] : tensor<1x1x12xf32>) -> tensor<1x1x12xf32>
  // CHECK:             %[[VAL_15:.*]] = hfusion.cast {{.*}} ins(%[[VAL_14]] : tensor<1x1x12xf32>) outs(%[[VAL_4]] : tensor<1x1x12xbf16>) -> tensor<1x1x12xbf16>
  // CHECK:             scf.yield %[[VAL_15]] : tensor<1x1x12xbf16>
  // CHECK:           }
  // CHECK:           return %[[VAL_10]] : tensor<1x1x12xbf16>
  %7 = scf.for %arg2 = %c1_i32 to %c4_i32 step %c1_i32 iter_args(%arg3 = %arg1) -> (tensor<1x1x12xbf16>)  : i32 {
    %8 = hfusion.cast {enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg3 : tensor<1x1x12xbf16>) outs(%1 : tensor<1x1x12xf32>) -> tensor<1x1x12xf32>
    %9 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%8, %2 : tensor<1x1x12xf32>, tensor<1x1x12xf32>) outs(%4 : tensor<1x1x12xf32>) -> tensor<1x1x12xf32>
    %10 = hfusion.cast {enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%9 : tensor<1x1x12xf32>) outs(%0 : tensor<1x1x12xbf16>) -> tensor<1x1x12xbf16>
    scf.yield %10 : tensor<1x1x12xbf16>
  }
  return %7 : tensor<1x1x12xbf16>
}

// -----
// CHECK-LABEL: func.func @triton_not_8d
func.func @triton_not_8d(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi64>, %arg3: memref<?xi64>) {
  %c-1_i64 = arith.constant -1 : i64
  %0 = tensor.empty() : tensor<2x2x2x2x2x2x2x2xi64>
  %1 = linalg.fill ins(%c-1_i64 : i64) outs(%0 : tensor<2x2x2x2x2x2x2x2xi64>) -> tensor<2x2x2x2x2x2x2x2xi64>
  %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [2, 2, 2, 2, 2, 2, 2, 2], strides: [128, 64, 32, 16, 8, 4, 2, 1] : memref<?xi64> to memref<2x2x2x2x2x2x2x2xi64, strided<[128, 64, 32, 16, 8, 4, 2, 1]>>
  %alloc = memref.alloc() : memref<2x2x2x2x2x2x2x2xi64>
  memref.copy %reinterpret_cast, %alloc : memref<2x2x2x2x2x2x2x2xi64, strided<[128, 64, 32, 16, 8, 4, 2, 1]>> to memref<2x2x2x2x2x2x2x2xi64>
  %2 = bufferization.to_tensor %alloc restrict writable : memref<2x2x2x2x2x2x2x2xi64>
  // CHECK:  %[[VAL_2:.*]] = hfusion.elemwise_unary {fun = #hfusion.unary_fn<vnot>}
  // CHECK-NOT: hfusion.binary_fn<vxor>
  // CHECK-NOT: hfusion.binary_fn<vor>
  // CHECK-NOT: hfusion.binary_fn<vand>
  %3 = hfusion.elemwise_binary {fun = #hfusion.binary_fn<vxor>} ins(%2, %1 : tensor<2x2x2x2x2x2x2x2xi64>, tensor<2x2x2x2x2x2x2x2xi64>) outs(%0 : tensor<2x2x2x2x2x2x2x2xi64>) -> tensor<2x2x2x2x2x2x2x2xi64>
  %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [0], sizes: [2, 2, 2, 2, 2, 2, 2, 2], strides: [128, 64, 32, 16, 8, 4, 2, 1] : memref<?xi64> to memref<2x2x2x2x2x2x2x2xi64, strided<[128, 64, 32, 16, 8, 4, 2, 1]>>
  bufferization.materialize_in_destination %3 in writable %reinterpret_cast_0 : (tensor<2x2x2x2x2x2x2x2xi64>,  memref<2x2x2x2x2x2x2x2xi64, strided<[128, 64, 32, 16, 8, 4, 2, 1]>>) -> ()
  return
}

// -----

// CHECK-LABEL: @reserve_cast
// CHECK: hfusion.cast
// CHECK: %[[VAL:.*]] = hfusion.cast
// CHECK-SAME: -> tensor<f32>
// CHECK: return %[[VAL]] : tensor<f32>

func.func @reserve_cast(%arg0: tensor<f32>) -> tensor<f32> {
    %empty_f32 = tensor.empty() : tensor<f32>
    %empty_bf16 = tensor.empty() : tensor<bf16>
    %0 = hfusion.cast ins(%arg0 : tensor<f32>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    %1 = hfusion.cast ins(%0 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    return %1 : tensor<f32>
}

// -----

// CHECK-LABEL: @still_eliminate_cast
// CHECK-SAME: (%[[arg0:.*]]: tensor<f32>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<f32>

func.func @still_eliminate_cast(%arg0: tensor<f32>) -> tensor<f32> {
    %empty_f32 = tensor.empty() : tensor<f32>
    %empty_bf16 = tensor.empty() : tensor<bf16>
    %0 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%arg0 : tensor<f32>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
    %1 = hfusion.cast ins(%0 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
    return %1 : tensor<f32>
}

// -----

// CHECK-LABEL: func @castInLoopWithInnerUse
// CHECK: scf.for
// CHECK: hfusion.cast
// CHECK: tensor.extract_slice
// CHECK: scf.yield
func.func @castInLoopWithInnerUse(%arg0: tensor<16x32xf16>, %arg1: tensor<16x32xf16>) -> (tensor<16x32xf16>, tensor<1x32xf16>) {
  %c1_i32 = arith.constant 1 : i32
  %c4_i32 = arith.constant 4 : i32
  %empty_f32 = tensor.empty() : tensor<16x32xf32>
  %empty_f16 = tensor.empty() : tensor<16x32xf16>
  %init_slice = tensor.empty() : tensor<1x32xf16>
  %0 = hfusion.cast ins(%arg0 : tensor<16x32xf16>) outs(%empty_f32 : tensor<16x32xf32>) -> tensor<16x32xf32>
  %1:2 = scf.for %i = %c1_i32 to %c4_i32 step %c1_i32 iter_args(%arg = %arg1, %arg_slice = %init_slice) -> (tensor<16x32xf16>, tensor<1x32xf16>) : i32 {
    %2 = hfusion.cast ins(%arg : tensor<16x32xf16>) outs(%empty_f32 : tensor<16x32xf32>) -> tensor<16x32xf32>
    %3 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%2, %0 : tensor<16x32xf32>, tensor<16x32xf32>) outs(%empty_f32 : tensor<16x32xf32>) -> tensor<16x32xf32>
    %4 = hfusion.cast ins(%3 : tensor<16x32xf32>) outs(%empty_f16 : tensor<16x32xf16>) -> tensor<16x32xf16>
    %extracted_slice = tensor.extract_slice %4[0, 0] [1, 32] [1, 1] : tensor<16x32xf16> to tensor<1x32xf16>
    scf.yield %4, %extracted_slice : tensor<16x32xf16>, tensor<1x32xf16>
  }
  return %1#0, %1#1 : tensor<16x32xf16>, tensor<1x32xf16>
}

// -----
// CHECK-LABEL: func.func @collapse_chain
// CHECK:         %[[C:.*]] = arith.constant dense<4> : tensor<32xi32>
// CHECK:         %[[M:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%arg0, %[[C]]
// CHECK:         linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[M]], %arg1
// CHECK-NOT:     binary_fn<add>
func.func @collapse_chain(%inv: tensor<32xi32>, %b: tensor<32xi32>, %e: tensor<32xi32>) -> tensor<32xi32> {
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%inv, %b : tensor<32xi32>, tensor<32xi32>) outs(%e : tensor<32xi32>) -> tensor<32xi32>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%inv, %0 : tensor<32xi32>, tensor<32xi32>) outs(%e : tensor<32xi32>) -> tensor<32xi32>
  %2 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%inv, %1 : tensor<32xi32>, tensor<32xi32>) outs(%e : tensor<32xi32>) -> tensor<32xi32>
  %3 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%inv, %2 : tensor<32xi32>, tensor<32xi32>) outs(%e : tensor<32xi32>) -> tensor<32xi32>
  return %3 : tensor<32xi32>
}

// -----
// CHECK-LABEL: func.func @collapse_multi_operand
// CHECK:         arith.constant dense<2>
// CHECK-COUNT-2: binary_fn<mul>
// CHECK:         binary_fn<add>
// CHECK-NOT:     binary_fn<add>
// CHECK:         return
func.func @collapse_multi_operand(%a: tensor<8xi32>, %b: tensor<8xi32>, %e: tensor<8xi32>) -> tensor<8xi32> {
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%a, %b : tensor<8xi32>, tensor<8xi32>) outs(%e : tensor<8xi32>) -> tensor<8xi32>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%0, %a : tensor<8xi32>, tensor<8xi32>) outs(%e : tensor<8xi32>) -> tensor<8xi32>
  %2 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%1, %b : tensor<8xi32>, tensor<8xi32>) outs(%e : tensor<8xi32>) -> tensor<8xi32>
  return %2 : tensor<8xi32>
}

// -----
// CHECK-LABEL: func.func @collapse_self_add
// CHECK:         %[[C:.*]] = arith.constant dense<2> : tensor<4xi32>
// CHECK:         %[[M:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%arg0, %[[C]]
// CHECK:         return %[[M]]
// CHECK-NOT:     binary_fn<add>
func.func @collapse_self_add(%a: tensor<4xi32>, %e: tensor<4xi32>) -> tensor<4xi32> {
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%a, %a : tensor<4xi32>, tensor<4xi32>) outs(%e : tensor<4xi32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// -----
// CHECK-LABEL: func.func @collapse_multiuse
// CHECK:         %[[C:.*]] = arith.constant dense<2> : tensor<4xi32>
// CHECK:         %[[K:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%arg0, %arg1
// CHECK:         %[[M:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%arg0, %[[C]]
// CHECK:         %[[R:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[M]], %[[K]]
// CHECK:         return %[[R]], %[[K]]
func.func @collapse_multiuse(%inv: tensor<4xi32>, %b: tensor<4xi32>, %e: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%inv, %b : tensor<4xi32>, tensor<4xi32>) outs(%e : tensor<4xi32>) -> tensor<4xi32>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%inv, %0 : tensor<4xi32>, tensor<4xi32>) outs(%e : tensor<4xi32>) -> tensor<4xi32>
  %2 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%inv, %1 : tensor<4xi32>, tensor<4xi32>) outs(%e : tensor<4xi32>) -> tensor<4xi32>
  return %2, %0 : tensor<4xi32>, tensor<4xi32>
}

// -----
// CHECK-LABEL: func.func @no_collapse_float
// CHECK-COUNT-2: binary_fn<add>
// CHECK-NOT:     binary_fn<mul>
func.func @no_collapse_float(%inv: tensor<4xf32>, %b: tensor<4xf32>, %e: tensor<4xf32>) -> tensor<4xf32> {
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%inv, %b : tensor<4xf32>, tensor<4xf32>) outs(%e : tensor<4xf32>) -> tensor<4xf32>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%inv, %0 : tensor<4xf32>, tensor<4xf32>) outs(%e : tensor<4xf32>) -> tensor<4xf32>
  return %1 : tensor<4xf32>
}

// -----
// CHECK-LABEL: func.func @no_collapse_distinct
// CHECK-COUNT-2: binary_fn<add>
// CHECK-NOT:     binary_fn<mul>
func.func @no_collapse_distinct(%a: tensor<4xi32>, %b: tensor<4xi32>, %c: tensor<4xi32>, %e: tensor<4xi32>) -> tensor<4xi32> {
  %0 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%a, %b : tensor<4xi32>, tensor<4xi32>) outs(%e : tensor<4xi32>) -> tensor<4xi32>
  %1 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%0, %c : tensor<4xi32>, tensor<4xi32>) outs(%e : tensor<4xi32>) -> tensor<4xi32>
  return %1 : tensor<4xi32>
}

// -----
// Test: hoist negation through two consecutive matmuls to the final output
// The pattern moves both negations forward: matmul1 result negation hoists through matmul2,
// and matmul2 result negation becomes the final negation
// CHECK-LABEL: func.func @hoist_negation_two_matmuls
// CHECK-SAME: (%[[A:.*]]: tensor<4x8xf32>, %[[B:.*]]: tensor<8x4xf32>, %[[C:.*]]: tensor<4x4xf32>)
// CHECK-DAG: %[[NEG_ONE:.*]] = arith.constant -1.000000e+00 : f32
// CHECK: %[[MATMUL1:.*]] = linalg.matmul ins(%[[A]], %[[B]] : tensor<4x8xf32>, tensor<8x4xf32>)
// CHECK: %[[MATMUL2:.*]] = linalg.matmul ins(%[[MATMUL1]], %[[C]] : tensor<4x4xf32>, tensor<4x4xf32>)
// CHECK: %[[NEG2:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[MATMUL2]], %[[NEG_ONE]]
// CHECK: %[[NEG_FINAL:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[NEG2]], %[[NEG_ONE]]
// CHECK: return %[[NEG_FINAL]]
func.func @hoist_negation_two_matmuls(%a: tensor<4x8xf32>, %b: tensor<8x4xf32>, %c: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %init1 = tensor.empty() : tensor<4x4xf32>
  %cst_zero = arith.constant 0.000000e+00 : f32
  %fill1 = linalg.fill ins(%cst_zero : f32) outs(%init1 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul1 = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x4xf32>) outs(%fill1 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %cst_neg1 = arith.constant -1.000000e+00 : f32
  %out1 = tensor.empty() : tensor<4x4xf32>
  %neg1 = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%matmul1, %cst_neg1 : tensor<4x4xf32>, f32) outs(%out1 : tensor<4x4xf32>) -> tensor<4x4xf32>

  %init2 = tensor.empty() : tensor<4x4xf32>
  %fill2 = linalg.fill ins(%cst_zero : f32) outs(%init2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul2 = linalg.matmul ins(%neg1, %c : tensor<4x4xf32>, tensor<4x4xf32>) outs(%fill2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %out2 = tensor.empty() : tensor<4x4xf32>
  %neg2 = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%matmul2, %cst_neg1 : tensor<4x4xf32>, f32) outs(%out2 : tensor<4x4xf32>) -> tensor<4x4xf32>

  return %neg2 : tensor<4x4xf32>
}

// -----
// Test: negation NOT hoisted when scaling op has multiple uses (not just one consumer matmul)
// CHECK-LABEL: func.func @no_hoist_multi_use
// CHECK: %[[MATMUL1:.*]] = linalg.matmul ins(%arg0, %arg1
// CHECK: %[[NEG:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[MATMUL1]],
// CHECK: %[[MATMUL2:.*]] = linalg.matmul ins(%[[NEG]], %arg2
// CHECK: %[[ADD:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[NEG]], %[[NEG]]
// CHECK: return %[[MATMUL2]], %[[ADD]]
func.func @no_hoist_multi_use(%a: tensor<4x8xf32>, %b: tensor<8x4xf32>, %c: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %init = tensor.empty() : tensor<4x4xf32>
  %cst_zero = arith.constant 0.000000e+00 : f32
  %fill = linalg.fill ins(%cst_zero : f32) outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul1 = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x4xf32>) outs(%fill : tensor<4x4xf32>) -> tensor<4x4xf32>
  %cst_neg1 = arith.constant -1.000000e+00 : f32
  %out = tensor.empty() : tensor<4x4xf32>
  %neg = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%matmul1, %cst_neg1 : tensor<4x4xf32>, f32) outs(%out : tensor<4x4xf32>) -> tensor<4x4xf32>
  %fill2 = linalg.fill ins(%cst_zero : f32) outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul2 = linalg.matmul ins(%neg, %c : tensor<4x4xf32>, tensor<4x4xf32>) outs(%fill2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %out2 = tensor.empty() : tensor<4x4xf32>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%neg, %neg : tensor<4x4xf32>, tensor<4x4xf32>) outs(%out2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  return %matmul2, %add : tensor<4x4xf32>, tensor<4x4xf32>
}

// -----
// Test: sub(0, matmul) NOT hoisted when scaling op has multiple uses (not just one consumer matmul)
// CHECK-LABEL: func.func @no_hoist_sub_zero_multi_use_matmul
// CHECK: %[[MATMUL1:.*]] = linalg.matmul ins(%arg0, %arg1
// CHECK: %[[NEG:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%{{.*}}, %[[MATMUL1]]
// CHECK: %[[MATMUL2:.*]] = linalg.matmul ins(%[[NEG]], %arg2
// CHECK: %[[ADD:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[NEG]], %[[NEG]]
// CHECK: return %[[MATMUL2]], %[[ADD]]
func.func @no_hoist_sub_zero_multi_use_matmul(%a: tensor<4x8xf32>, %b: tensor<8x4xf32>, %c: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %init = tensor.empty() : tensor<4x4xf32>
  %cst_zero = arith.constant 0.000000e+00 : f32
  %fill = linalg.fill ins(%cst_zero : f32) outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul1 = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x4xf32>) outs(%fill : tensor<4x4xf32>) -> tensor<4x4xf32>

  %out1 = tensor.empty() : tensor<4x4xf32>
  %neg = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%cst_zero, %matmul1 : f32, tensor<4x4xf32>) outs(%out1 : tensor<4x4xf32>) -> tensor<4x4xf32>

  %fill2 = linalg.fill ins(%cst_zero : f32) outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul2 = linalg.matmul ins(%neg, %c : tensor<4x4xf32>, tensor<4x4xf32>) outs(%fill2 : tensor<4x4xf32>) -> tensor<4x4xf32>

  %out2 = tensor.empty() : tensor<4x4xf32>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%neg, %neg : tensor<4x4xf32>, tensor<4x4xf32>) outs(%out2 : tensor<4x4xf32>) -> tensor<4x4xf32>

  return %matmul2, %add : tensor<4x4xf32>, tensor<4x4xf32>
}

// -----
// Test: preserve sub(+0.0, x) through consecutive matmuls.
// Floating-point zero subtraction is not equivalent to multiplication by -1.0
// when signed zero must be preserved.
// CHECK-LABEL: func.func @preserve_sub_pos_zero_two_matmuls
// CHECK-SAME: (%[[A:.*]]: tensor<4x8xf32>, %[[B:.*]]: tensor<8x4xf32>, %[[C:.*]]: tensor<4x4xf32>)
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[MATMUL1:.*]] = linalg.matmul ins(%[[A]], %[[B]] : tensor<4x8xf32>, tensor<8x4xf32>)
// CHECK: %[[NEG1:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%[[ZERO]], %[[MATMUL1]]
// CHECK: %[[MATMUL2:.*]] = linalg.matmul ins(%[[NEG1]], %[[C]] : tensor<4x4xf32>, tensor<4x4xf32>)
// CHECK: %[[NEG2:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%[[ZERO]], %[[MATMUL2]]
// CHECK: return %[[NEG2]]
func.func @preserve_sub_pos_zero_two_matmuls(%a: tensor<4x8xf32>, %b: tensor<8x4xf32>, %c: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %init1 = tensor.empty() : tensor<4x4xf32>
  %cst_zero = arith.constant 0.000000e+00 : f32
  %fill1 = linalg.fill ins(%cst_zero : f32) outs(%init1 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul1 = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x4xf32>) outs(%fill1 : tensor<4x4xf32>) -> tensor<4x4xf32>

  %out1 = tensor.empty() : tensor<4x4xf32>
  %neg1 = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%cst_zero, %matmul1 : f32, tensor<4x4xf32>) outs(%out1 : tensor<4x4xf32>) -> tensor<4x4xf32>

  %init2 = tensor.empty() : tensor<4x4xf32>
  %fill2 = linalg.fill ins(%cst_zero : f32) outs(%init2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul2 = linalg.matmul ins(%neg1, %c : tensor<4x4xf32>, tensor<4x4xf32>) outs(%fill2 : tensor<4x4xf32>) -> tensor<4x4xf32>

  %out2 = tensor.empty() : tensor<4x4xf32>
  %neg2 = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%cst_zero, %matmul2 : f32, tensor<4x4xf32>) outs(%out2 : tensor<4x4xf32>) -> tensor<4x4xf32>

  return %neg2 : tensor<4x4xf32>
}

// -----
// Test: preserve sub(-0.0, x) through consecutive matmuls.
// CHECK-LABEL: func.func @preserve_sub_neg_zero_two_matmuls
// CHECK: %[[NEG_ZERO:.*]] = arith.constant -0.000000e+00 : f32
// CHECK: %[[MATMUL1:.*]] = linalg.matmul
// CHECK: %[[NEG1:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%[[NEG_ZERO]], %[[MATMUL1]]
// CHECK: %[[MATMUL2:.*]] = linalg.matmul ins(%[[NEG1]],
// CHECK: %[[NEG2:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%[[NEG_ZERO]], %[[MATMUL2]]
// CHECK: return %[[NEG2]]
func.func @preserve_sub_neg_zero_two_matmuls(%a: tensor<4x8xf32>, %b: tensor<8x4xf32>, %c: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %init1 = tensor.empty() : tensor<4x4xf32>
  %cst_zero = arith.constant 0.000000e+00 : f32
  %cst_neg_zero = arith.constant -0.000000e+00 : f32
  %fill1 = linalg.fill ins(%cst_zero : f32) outs(%init1 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul1 = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x4xf32>) outs(%fill1 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %out1 = tensor.empty() : tensor<4x4xf32>
  %neg1 = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%cst_neg_zero, %matmul1 : f32, tensor<4x4xf32>) outs(%out1 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %init2 = tensor.empty() : tensor<4x4xf32>
  %fill2 = linalg.fill ins(%cst_zero : f32) outs(%init2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul2 = linalg.matmul ins(%neg1, %c : tensor<4x4xf32>, tensor<4x4xf32>) outs(%fill2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %out2 = tensor.empty() : tensor<4x4xf32>
  %neg2 = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%cst_neg_zero, %matmul2 : f32, tensor<4x4xf32>) outs(%out2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  return %neg2 : tensor<4x4xf32>
}

// -----
// Test: an integer source behind a cast does not make a floating sub integer.
// CHECK-LABEL: func.func @preserve_sub_cast_integer_zero_two_matmuls
// CHECK: %[[FILL:.*]] = linalg.fill ins(%{{.*}} : i32)
// CHECK: %[[CAST:.*]] = hfusion.cast ins(%[[FILL]] : tensor<4x4xi32>)
// CHECK: %[[MATMUL1:.*]] = linalg.matmul
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%[[CAST]], %[[MATMUL1]]
// CHECK: %[[MATMUL2:.*]] = linalg.matmul ins(%[[SUB]],
// CHECK-NOT: linalg.elemwise_binary
// CHECK: return %[[MATMUL2]]
func.func @preserve_sub_cast_integer_zero_two_matmuls(%a: tensor<4x8xf32>, %b: tensor<8x4xf32>, %c: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %c0_i32 = arith.constant 0 : i32
  %c0_f32 = arith.constant 0.000000e+00 : f32
  %empty_i32 = tensor.empty() : tensor<4x4xi32>
  %zero_i32 = linalg.fill ins(%c0_i32 : i32) outs(%empty_i32 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %empty_cast = tensor.empty() : tensor<4x4xf32>
  %zero_f32 = hfusion.cast ins(%zero_i32 : tensor<4x4xi32>) outs(%empty_cast : tensor<4x4xf32>) -> tensor<4x4xf32>
  %empty1 = tensor.empty() : tensor<4x4xf32>
  %init1 = linalg.fill ins(%c0_f32 : f32) outs(%empty1 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul1 = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x4xf32>) outs(%init1 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %empty_sub = tensor.empty() : tensor<4x4xf32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%zero_f32, %matmul1 : tensor<4x4xf32>, tensor<4x4xf32>) outs(%empty_sub : tensor<4x4xf32>) -> tensor<4x4xf32>
  %empty2 = tensor.empty() : tensor<4x4xf32>
  %init2 = linalg.fill ins(%c0_f32 : f32) outs(%empty2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul2 = linalg.matmul ins(%sub, %c : tensor<4x4xf32>, tensor<4x4xf32>) outs(%init2 : tensor<4x4xf32>) -> tensor<4x4xf32>
  return %matmul2 : tensor<4x4xf32>
}

// -----
// Test: genuine integer zero subtraction still hoists through matmul.
// CHECK-LABEL: func.func @hoist_sub_integer_zero_two_matmuls
// CHECK: %[[NEG_ONE:.*]] = arith.constant -1 : i32
// CHECK: %[[MATMUL1:.*]] = linalg.matmul
// CHECK-NOT: linalg.elemwise_binary
// CHECK: %[[MATMUL2:.*]] = linalg.matmul ins(%[[MATMUL1]],
// CHECK: %[[MUL:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[MATMUL2]], %[[NEG_ONE]]
// CHECK: return %[[MUL]]
func.func @hoist_sub_integer_zero_two_matmuls(%a: tensor<4x8xi32>, %b: tensor<8x4xi32>, %c: tensor<4x4xi32>) -> tensor<4x4xi32> {
  %c0 = arith.constant 0 : i32
  %empty1 = tensor.empty() : tensor<4x4xi32>
  %init1 = linalg.fill ins(%c0 : i32) outs(%empty1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %matmul1 = linalg.matmul ins(%a, %b : tensor<4x8xi32>, tensor<8x4xi32>) outs(%init1 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %empty_sub = tensor.empty() : tensor<4x4xi32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%c0, %matmul1 : i32, tensor<4x4xi32>) outs(%empty_sub : tensor<4x4xi32>) -> tensor<4x4xi32>
  %empty2 = tensor.empty() : tensor<4x4xi32>
  %init2 = linalg.fill ins(%c0 : i32) outs(%empty2 : tensor<4x4xi32>) -> tensor<4x4xi32>
  %matmul2 = linalg.matmul ins(%sub, %c : tensor<4x4xi32>, tensor<4x4xi32>) outs(%init2 : tensor<4x4xi32>) -> tensor<4x4xi32>
  return %matmul2 : tensor<4x4xi32>
}

// -----
// Test: negation NOT hoisted when matmul accumulates onto a non-zero bias.
// The forward hoisting would give s*(A*B + bias) but we can't move the scale
// through a consumer if the producer has bias, so the mul stays on the result.
// CHECK-LABEL: func.func @no_hoist_negation_bias_matmul
// CHECK: %[[MATMUL1:.*]] = linalg.matmul ins(%arg0, %arg1{{.*}}outs(%arg2
// CHECK: %[[NEG:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[MATMUL1]],
// CHECK: %[[MATMUL2:.*]] = linalg.matmul ins(%[[NEG]], %arg3
// CHECK: return
func.func @no_hoist_negation_bias_matmul(%a: tensor<4x8xf32>, %b: tensor<8x4xf32>, %bias: tensor<4x4xf32>, %c: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %matmul = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x4xf32>) outs(%bias : tensor<4x4xf32>) -> tensor<4x4xf32>
  %cst_neg1 = arith.constant -1.000000e+00 : f32
  %out = tensor.empty() : tensor<4x4xf32>
  %neg = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%matmul, %cst_neg1 : tensor<4x4xf32>, f32) outs(%out : tensor<4x4xf32>) -> tensor<4x4xf32>
  %init = tensor.empty() : tensor<4x4xf32>
  %cst_zero = arith.constant 0.000000e+00 : f32
  %fill = linalg.fill ins(%cst_zero : f32) outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul2 = linalg.matmul ins(%neg, %c : tensor<4x4xf32>, tensor<4x4xf32>) outs(%fill : tensor<4x4xf32>) -> tensor<4x4xf32>
  return %matmul2 : tensor<4x4xf32>
}

// -----
// Test: scalar mul NOT hoisted when consumer matmul accumulates onto a non-zero bias.
// CHECK-LABEL: func.func @no_hoist_scale_bias_matmul
// CHECK: %[[MATMUL1:.*]] = linalg.matmul ins(%arg0, %arg1
// CHECK: %[[SCALE:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[MATMUL1]],
// CHECK: %[[MATMUL2:.*]] = linalg.matmul ins(%[[SCALE]], %arg2{{.*}}outs(%arg3
// CHECK: return
func.func @no_hoist_scale_bias_matmul(%a: tensor<4x8xf32>, %b: tensor<8x4xf32>, %c: tensor<4x4xf32>, %bias: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %init = tensor.empty() : tensor<4x4xf32>
  %cst_zero = arith.constant 0.000000e+00 : f32
  %fill = linalg.fill ins(%cst_zero : f32) outs(%init : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul = linalg.matmul ins(%a, %b : tensor<4x8xf32>, tensor<8x4xf32>) outs(%fill : tensor<4x4xf32>) -> tensor<4x4xf32>
  %cst_scale = arith.constant 2.000000e+00 : f32
  %out = tensor.empty() : tensor<4x4xf32>
  %scaled = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%matmul, %cst_scale : tensor<4x4xf32>, f32) outs(%out : tensor<4x4xf32>) -> tensor<4x4xf32>
  %matmul2 = linalg.matmul ins(%scaled, %c : tensor<4x4xf32>, tensor<4x4xf32>) outs(%bias : tensor<4x4xf32>) -> tensor<4x4xf32>
  return %matmul2 : tensor<4x4xf32>
}

// -----
// Test: hoist mul but preserve strict float sub through a matmul chain.
// Pattern: matmul1 -> mul(result, -1) -> matmul2 -> sub(0, result) -> matmul3
// The mul may move past matmul2, but cannot cross the preserved subtraction.
// CHECK-LABEL: func.func @hoist_mul_preserve_sub_matmul_chain
// CHECK-SAME: (%[[A:.*]]: tensor<128x17xbf16>, %[[B:.*]]: tensor<17x19xbf16>, %[[C:.*]]: tensor<19x23xf32>, %[[D:.*]]: tensor<23x128xf32>)
// CHECK-DAG: %[[NEG_ONE:.*]] = arith.constant -1.000000e+00 : f32
// CHECK-DAG: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[MATMUL1:.*]] = linalg.matmul {{.*}} ins(%[[A]], %[[B]]
// CHECK: %[[MATMUL2:.*]] = linalg.matmul {{.*}} ins(%[[MATMUL1]], %[[C]]
// CHECK: %[[MUL:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%[[MATMUL2]], %[[NEG_ONE]]
// CHECK: %[[SUB:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%{{.*}}, %[[MUL]]
// CHECK: %[[MATMUL3:.*]] = linalg.matmul {{.*}} ins(%[[SUB]], %[[D]]
// CHECK: return %[[MATMUL3]]
func.func @hoist_mul_preserve_sub_matmul_chain(%a: tensor<128x17xbf16>, %b: tensor<17x19xbf16>, %c: tensor<19x23xf32>, %d: tensor<23x128xf32>) -> tensor<128x128xf32> {
  %cst = arith.constant -1.000000e+00 : f32
  %cst_0 = arith.constant 0.000000e+00 : f32
  %empty1 = tensor.empty() : tensor<128x19xf32>
  %init1 = linalg.fill ins(%cst_0 : f32) outs(%empty1 : tensor<128x19xf32>) -> tensor<128x19xf32>
  %scale = linalg.fill ins(%cst : f32) outs(%empty1 : tensor<128x19xf32>) -> tensor<128x19xf32>
  %empty2 = tensor.empty() : tensor<128x23xf32>
  %init2 = linalg.fill ins(%cst_0 : f32) outs(%empty2 : tensor<128x23xf32>) -> tensor<128x23xf32>
  %empty3 = tensor.empty() : tensor<128x128xf32>
  %init3 = linalg.fill ins(%cst_0 : f32) outs(%empty3 : tensor<128x128xf32>) -> tensor<128x128xf32>

  %matmul1 = linalg.matmul {input_precision = "ieee"} ins(%a, %b : tensor<128x17xbf16>, tensor<17x19xbf16>) outs(%init1 : tensor<128x19xf32>) -> tensor<128x19xf32>
  %mul = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>} ins(%matmul1, %scale : tensor<128x19xf32>, tensor<128x19xf32>) outs(%empty1 : tensor<128x19xf32>) -> tensor<128x19xf32>
  %matmul2 = linalg.matmul {input_precision = "ieee"} ins(%mul, %c : tensor<128x19xf32>, tensor<19x23xf32>) outs(%init2 : tensor<128x23xf32>) -> tensor<128x23xf32>
  %sub = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>} ins(%init2, %matmul2 : tensor<128x23xf32>, tensor<128x23xf32>) outs(%empty2 : tensor<128x23xf32>) -> tensor<128x23xf32>
  %matmul3 = linalg.matmul {input_precision = "ieee"} ins(%sub, %d : tensor<128x23xf32>, tensor<23x128xf32>) outs(%init3 : tensor<128x128xf32>) -> tensor<128x128xf32>
  return %matmul3 : tensor<128x128xf32>
}


// -----
// Test: an integer narrowing cast followed by a widening cast must NOT be
// folded away. Unlike floats, the narrowing step drops the high bits, so
// `i16 -> i8 -> i16` is not an identity. This is semantically required: e.g.
// `remui i8` is widened to i16 for codegen and returns 0xFFFF for a zero
// divisor, which must be truncated back to 0xFF before the next op consumes it.
// CHECK-LABEL: func.func @keepIntegerNarrowThenWiden
// CHECK: hfusion.cast {{.*}} ins(%{{.*}} : tensor<4xi16>) outs(%{{.*}} : tensor<4xi8>)
// CHECK: hfusion.cast {{.*}} ins(%{{.*}} : tensor<4xi8>) outs(%{{.*}} : tensor<4xi16>)
// CHECK: return
func.func @keepIntegerNarrowThenWiden(%arg0: tensor<4xi16>) -> tensor<4xi16> {
  %e0 = tensor.empty() : tensor<4xi8>
  %e1 = tensor.empty() : tensor<4xi16>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%arg0 : tensor<4xi16>) outs(%e0 : tensor<4xi8>) -> tensor<4xi8>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%t0 : tensor<4xi8>) outs(%e1 : tensor<4xi16>) -> tensor<4xi16>
  return %t1 : tensor<4xi16>
}

// -----
// Test: the lossless integer round trip (widen then narrow) is still folded.
// CHECK-LABEL: func.func @foldIntegerWidenThenNarrow
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xi8>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<4xi8>
func.func @foldIntegerWidenThenNarrow(%arg0: tensor<4xi8>) -> tensor<4xi8> {
  %e0 = tensor.empty() : tensor<4xi16>
  %e1 = tensor.empty() : tensor<4xi8>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi8>) outs(%e0 : tensor<4xi16>) -> tensor<4xi16>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t0 : tensor<4xi16>) outs(%e1 : tensor<4xi8>) -> tensor<4xi8>
  return %t1 : tensor<4xi8>
}

// -----
// Test: a widening phase followed by a narrowing phase is value preserving and
// is folded. The `i64 -> i32` step narrows, but only back towards the original
// `i16`, so every intermediate value keeps the original 16 bits.
// CHECK-LABEL: func.func @foldWidenThenMultiStepNarrow
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xi16>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<4xi16>
func.func @foldWidenThenMultiStepNarrow(%arg0: tensor<4xi16>) -> tensor<4xi16> {
  %e0 = tensor.empty() : tensor<4xi64>
  %e1 = tensor.empty() : tensor<4xi32>
  %e2 = tensor.empty() : tensor<4xi16>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi16>) outs(%e0 : tensor<4xi64>) -> tensor<4xi64>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t0 : tensor<4xi64>) outs(%e1 : tensor<4xi32>) -> tensor<4xi32>
  %t2 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t1 : tensor<4xi32>) outs(%e2 : tensor<4xi16>) -> tensor<4xi16>
  return %t2 : tensor<4xi16>
}

// -----
// Test: the width test is a source-width test, not a phase test. This chain
// narrows to `i32` and widens again, which the previous phase-based rule kept,
// but it never drops below the `i16` source width, so every intermediate value
// still holds the original 16 bits and the chain is an identity.
// CHECK-LABEL: func.func @foldRepeatedWidenNarrowAboveSourceWidth
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xi16>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<4xi16>
func.func @foldRepeatedWidenNarrowAboveSourceWidth(%arg0: tensor<4xi16>) -> tensor<4xi16> {
  %e0 = tensor.empty() : tensor<4xi64>
  %e1 = tensor.empty() : tensor<4xi32>
  %e2 = tensor.empty() : tensor<4xi64>
  %e3 = tensor.empty() : tensor<4xi16>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi16>) outs(%e0 : tensor<4xi64>) -> tensor<4xi64>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t0 : tensor<4xi64>) outs(%e1 : tensor<4xi32>) -> tensor<4xi32>
  %t2 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%t1 : tensor<4xi32>) outs(%e2 : tensor<4xi64>) -> tensor<4xi64>
  %t3 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t2 : tensor<4xi64>) outs(%e3 : tensor<4xi16>) -> tensor<4xi16>
  return %t3 : tensor<4xi16>
}

// -----
// Test: same shape as above, but one step drops below the `i16` source width,
// so the high bits are lost and the chain must be kept.
// CHECK-LABEL: func.func @keepNarrowBelowSourceWidth
// CHECK: hfusion.cast {{.*}} ins(%{{.*}} : tensor<4xi32>) outs(%{{.*}} : tensor<4xi8>)
// CHECK: hfusion.cast {{.*}} ins(%{{.*}} : tensor<4xi8>) outs(%{{.*}} : tensor<4xi32>)
// CHECK: hfusion.cast {{.*}} ins(%{{.*}} : tensor<4xi32>) outs(%{{.*}} : tensor<4xi16>)
// CHECK: return
func.func @keepNarrowBelowSourceWidth(%arg0: tensor<4xi16>) -> tensor<4xi16> {
  %e0 = tensor.empty() : tensor<4xi32>
  %e1 = tensor.empty() : tensor<4xi8>
  %e2 = tensor.empty() : tensor<4xi32>
  %e3 = tensor.empty() : tensor<4xi16>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi16>) outs(%e0 : tensor<4xi32>) -> tensor<4xi32>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t0 : tensor<4xi32>) outs(%e1 : tensor<4xi8>) -> tensor<4xi8>
  %t2 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%t1 : tensor<4xi8>) outs(%e2 : tensor<4xi32>) -> tensor<4xi32>
  %t3 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t2 : tensor<4xi32>) outs(%e3 : tensor<4xi16>) -> tensor<4xi16>
  return %t3 : tensor<4xi16>
}

// -----
// Mixed integer/float chains are guarded by the same capacity test when the
// chain source is an integer: a float hop may only hold the integers its
// mantissa covers.
// Test: `f16` (11-bit mantissa) cannot hold all `i16` values and the `i8`
// truncation behind it is semantically required (A5 int8 `cdiv` zero divisor
// saturates to 127 in i8, not 32767 in i16), so the chain must be kept.
// CHECK-LABEL: func.func @keepMixedIntEndpointNarrow
// CHECK-COUNT-3: hfusion.cast
// CHECK: return
func.func @keepMixedIntEndpointNarrow(%arg0: tensor<4xi16>) -> tensor<4xi16> {
  %e0 = tensor.empty() : tensor<4xf16>
  %e1 = tensor.empty() : tensor<4xi8>
  %e2 = tensor.empty() : tensor<4xi16>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi16>) outs(%e0 : tensor<4xf16>) -> tensor<4xf16>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<trunc>} ins(%t0 : tensor<4xf16>) outs(%e1 : tensor<4xi8>) -> tensor<4xi8>
  %t2 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%t1 : tensor<4xi8>) outs(%e2 : tensor<4xi16>) -> tensor<4xi16>
  return %t2 : tensor<4xi16>
}

// -----
// Test: the float hop is wide enough (f32) but the integer hop truncates below
// the source width, so the high bits are still lost and the chain is kept.
// CHECK-LABEL: func.func @keepMixedIntEndpointInnerNarrow
// CHECK-COUNT-3: hfusion.cast
// CHECK: return
func.func @keepMixedIntEndpointInnerNarrow(%arg0: tensor<4xi16>) -> tensor<4xi16> {
  %e0 = tensor.empty() : tensor<4xf32>
  %e1 = tensor.empty() : tensor<4xi8>
  %e2 = tensor.empty() : tensor<4xi16>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi16>) outs(%e0 : tensor<4xf32>) -> tensor<4xf32>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t0 : tensor<4xf32>) outs(%e1 : tensor<4xi8>) -> tensor<4xi8>
  %t2 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%t1 : tensor<4xi8>) outs(%e2 : tensor<4xi16>) -> tensor<4xi16>
  return %t2 : tensor<4xi16>
}

// -----
// Test: `f16` mantissa (11) is narrower than the `i16` source, so even without
// an inner integer truncation the chain is lossy and must be kept.
// CHECK-LABEL: func.func @keepMixedNarrowFloatHop
// CHECK-COUNT-3: hfusion.cast
// CHECK: return
func.func @keepMixedNarrowFloatHop(%arg0: tensor<4xi16>) -> tensor<4xi16> {
  %e0 = tensor.empty() : tensor<4xf16>
  %e1 = tensor.empty() : tensor<4xi32>
  %e2 = tensor.empty() : tensor<4xi16>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi16>) outs(%e0 : tensor<4xf16>) -> tensor<4xf16>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<trunc>} ins(%t0 : tensor<4xf16>) outs(%e1 : tensor<4xi32>) -> tensor<4xi32>
  %t2 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t1 : tensor<4xi32>) outs(%e2 : tensor<4xi16>) -> tensor<4xi16>
  return %t2 : tensor<4xi16>
}

// -----
// Test: an `i8` source fits the `f16` mantissa (11 >= 8) and no hop narrows
// below it, so the mixed chain is an exact round trip and may be folded.
// CHECK-LABEL: func.func @foldMixedF16HopWithinSourceWidth
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xi8>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<4xi8>
func.func @foldMixedF16HopWithinSourceWidth(%arg0: tensor<4xi8>) -> tensor<4xi8> {
  %e0 = tensor.empty() : tensor<4xf16>
  %e1 = tensor.empty() : tensor<4xi16>
  %e2 = tensor.empty() : tensor<4xi8>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi8>) outs(%e0 : tensor<4xf16>) -> tensor<4xf16>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%t0 : tensor<4xf16>) outs(%e1 : tensor<4xi16>) -> tensor<4xi16>
  %t2 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t1 : tensor<4xi16>) outs(%e2 : tensor<4xi8>) -> tensor<4xi8>
  return %t2 : tensor<4xi8>
}

// -----
// Test: a `f32` hop holds every `i16` value and no hop narrows, so the mixed
// chain is exact and may be folded.
// CHECK-LABEL: func.func @foldMixedF32Hop
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xi16>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<4xi16>
func.func @foldMixedF32Hop(%arg0: tensor<4xi16>) -> tensor<4xi16> {
  %e0 = tensor.empty() : tensor<4xf32>
  %e1 = tensor.empty() : tensor<4xi32>
  %e2 = tensor.empty() : tensor<4xi16>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi16>) outs(%e0 : tensor<4xf32>) -> tensor<4xf32>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<trunc>} ins(%t0 : tensor<4xf32>) outs(%e1 : tensor<4xi32>) -> tensor<4xi32>
  %t2 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t1 : tensor<4xi32>) outs(%e2 : tensor<4xi16>) -> tensor<4xi16>
  return %t2 : tensor<4xi16>
}

// -----
// Test: consecutive wide hops are exact for an `i8` source, so the chain folds.
// CHECK-LABEL: func.func @foldMixedWideHops
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xi8>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<4xi8>
func.func @foldMixedWideHops(%arg0: tensor<4xi8>) -> tensor<4xi8> {
  %e0 = tensor.empty() : tensor<4xf32>
  %e1 = tensor.empty() : tensor<4xi64>
  %e2 = tensor.empty() : tensor<4xi8>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi8>) outs(%e0 : tensor<4xf32>) -> tensor<4xf32>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<trunc>} ins(%t0 : tensor<4xf32>) outs(%e1 : tensor<4xi64>) -> tensor<4xi64>
  %t2 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t1 : tensor<4xi64>) outs(%e2 : tensor<4xi8>) -> tensor<4xi8>
  return %t2 : tensor<4xi8>
}

// -----
// Test: a floating point source cannot be judged by the capacity test. Here the
// chain detours through `i32`/`i8`/`f16`, which truncates the fraction and the
// i8 range, so it is not the identity and must be kept (A3 i8 elementwise).
// CHECK-LABEL: func.func @keepFloatEndpointIntDetour
// CHECK-COUNT-4: hfusion.cast
// CHECK: return
func.func @keepFloatEndpointIntDetour(%arg0: tensor<4xf32>) -> tensor<4xf32> {
  %e0 = tensor.empty() : tensor<4xi32>
  %e1 = tensor.empty() : tensor<4xi8>
  %e2 = tensor.empty() : tensor<4xf16>
  %e3 = tensor.empty() : tensor<4xf32>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<trunc>} ins(%arg0 : tensor<4xf32>) outs(%e0 : tensor<4xi32>) -> tensor<4xi32>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t0 : tensor<4xi32>) outs(%e1 : tensor<4xi8>) -> tensor<4xi8>
  %t2 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%t1 : tensor<4xi8>) outs(%e2 : tensor<4xf16>) -> tensor<4xf16>
  %t3 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%t2 : tensor<4xf16>) outs(%e3 : tensor<4xf32>) -> tensor<4xf32>
  return %t3 : tensor<4xf32>
}

// -----
// Test: pure floating point chains keep the pre-existing policy; an all-upcast
// round trip such as `f16 -> f32 -> f16` is exact and may be folded.
// CHECK-LABEL: func.func @foldFloatEndpointPure
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xf16>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<4xf16>
func.func @foldFloatEndpointPure(%arg0: tensor<4xf16>) -> tensor<4xf16> {
  %e0 = tensor.empty() : tensor<4xf32>
  %e1 = tensor.empty() : tensor<4xf16>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xf16>) outs(%e0 : tensor<4xf32>) -> tensor<4xf32>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%t0 : tensor<4xf32>) outs(%e1 : tensor<4xf16>) -> tensor<4xf16>
  return %t1 : tensor<4xf16>
}

// -----
// Test: a saturating narrow whose incoming range crosses signedness clamps
// values (zero-extended 200 becomes 127 instead of 0xC8), so it must be kept.
// CHECK-LABEL: func.func @keepWidenThenSaturateCross
// CHECK-COUNT-2: hfusion.cast
// CHECK: return
func.func @keepWidenThenSaturateCross(%arg0: tensor<4xi8>) -> tensor<4xi8> {
  %e0 = tensor.empty() : tensor<4xi16>
  %e1 = tensor.empty() : tensor<4xi8>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi8>) outs(%e0 : tensor<4xi16>) -> tensor<4xi16>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, enable_saturate = true, round_mode = #hfusion.round_mode<truncwithoverflow>, unsigned_mode = #hfusion.unsigned_mode<ui2si>} ins(%t0 : tensor<4xi16>) outs(%e1 : tensor<4xi8>) -> tensor<4xi8>
  return %t1 : tensor<4xi8>
}

// -----
// Test: the same saturating narrow with a matching signedness keeps the value
// range inside the result domain, so it is the exact inverse of the extension.
// CHECK-LABEL: func.func @foldWidenThenSaturateMatch
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xi8>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<4xi8>
func.func @foldWidenThenSaturateMatch(%arg0: tensor<4xi8>) -> tensor<4xi8> {
  %e0 = tensor.empty() : tensor<4xi16>
  %e1 = tensor.empty() : tensor<4xi8>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, enable_overflow = true, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi8>) outs(%e0 : tensor<4xi16>) -> tensor<4xi16>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, enable_overflow = true, enable_saturate = true, round_mode = #hfusion.round_mode<truncwithoverflow>, unsigned_mode = #hfusion.unsigned_mode<ui2ui>} ins(%t0 : tensor<4xi16>) outs(%e1 : tensor<4xi8>) -> tensor<4xi8>
  return %t1 : tensor<4xi8>
}

// -----
// Test: a `float -> int` step that changes signedness clamps negative values,
// so the round trip is not an identity even though every hop is wide enough.
// CHECK-LABEL: func.func @keepSignednessCrossingFloatToInt
// CHECK-COUNT-3: hfusion.cast
// CHECK: return
func.func @keepSignednessCrossingFloatToInt(%arg0: tensor<4xi8>) -> tensor<4xi8> {
  %e0 = tensor.empty() : tensor<4xf16>
  %e1 = tensor.empty() : tensor<4xi16>
  %e2 = tensor.empty() : tensor<4xi8>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi8>) outs(%e0 : tensor<4xf16>) -> tensor<4xf16>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<trunc>, unsigned_mode = #hfusion.unsigned_mode<ui2ui>} ins(%t0 : tensor<4xf16>) outs(%e1 : tensor<4xi16>) -> tensor<4xi16>
  %t2 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t1 : tensor<4xi16>) outs(%e2 : tensor<4xi8>) -> tensor<4xi8>
  return %t2 : tensor<4xi8>
}

// -----
// Test: the same chain with matching signedness is an exact round trip.
// CHECK-LABEL: func.func @foldSignednessMatchFloatToInt
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xi8>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<4xi8>
func.func @foldSignednessMatchFloatToInt(%arg0: tensor<4xi8>) -> tensor<4xi8> {
  %e0 = tensor.empty() : tensor<4xf16>
  %e1 = tensor.empty() : tensor<4xi16>
  %e2 = tensor.empty() : tensor<4xi8>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi8>) outs(%e0 : tensor<4xf16>) -> tensor<4xf16>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<trunc>, unsigned_mode = #hfusion.unsigned_mode<si2si>} ins(%t0 : tensor<4xf16>) outs(%e1 : tensor<4xi16>) -> tensor<4xi16>
  %t2 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t1 : tensor<4xi16>) outs(%e2 : tensor<4xi8>) -> tensor<4xi8>
  return %t2 : tensor<4xi8>
}

// -----
// Test: 2-cast mixed chain enters the rules after removing the outer
// cross-domain blacklist. i8 fits f16's exact integer range, so it folds.
// CHECK-LABEL: func.func @foldTwoCastMixedI8F16
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xi8>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<4xi8>
func.func @foldTwoCastMixedI8F16(%arg0: tensor<4xi8>) -> tensor<4xi8> {
  %e0 = tensor.empty() : tensor<4xf16>
  %e1 = tensor.empty() : tensor<4xi8>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi8>) outs(%e0 : tensor<4xf16>) -> tensor<4xf16>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t0 : tensor<4xf16>) outs(%e1 : tensor<4xi8>) -> tensor<4xi8>
  return %t1 : tensor<4xi8>
}

// -----
// Test: u8 also fits f16's exact integer range; unsigned->unsigned sign match.
// CHECK-LABEL: func.func @foldTwoCastMixedU8F16
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xi8>)
// CHECK-NOT: hfusion.cast
// CHECK: return %[[arg0]] : tensor<4xi8>
func.func @foldTwoCastMixedU8F16(%arg0: tensor<4xi8>) -> tensor<4xi8> {
  %e0 = tensor.empty() : tensor<4xf16>
  %e1 = tensor.empty() : tensor<4xi8>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi8>) outs(%e0 : tensor<4xf16>) -> tensor<4xf16>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<trunc>, unsigned_mode = #hfusion.unsigned_mode<ui2ui>} ins(%t0 : tensor<4xf16>) outs(%e1 : tensor<4xi8>) -> tensor<4xi8>
  return %t1 : tensor<4xi8>
}

// -----
// Test: i16 cannot fit f16's exact integer range; keep both casts.
// CHECK-LABEL: func.func @keepTwoCastMixedI16F16
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xi16>)
// CHECK-COUNT-2: hfusion.cast
// CHECK: return
func.func @keepTwoCastMixedI16F16(%arg0: tensor<4xi16>) -> tensor<4xi16> {
  %e0 = tensor.empty() : tensor<4xf16>
  %e1 = tensor.empty() : tensor<4xi16>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi16>) outs(%e0 : tensor<4xf16>) -> tensor<4xf16>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>} ins(%t0 : tensor<4xf16>) outs(%e1 : tensor<4xi16>) -> tensor<4xi16>
  return %t1 : tensor<4xi16>
}

// -----
// Test: a sign-extending i8->i16 followed by an unsigned i16->f32
// reinterpretation changes the value (-1 becomes 65535.0); keep the chain even
// though every output type's range contains i8.
// CHECK-LABEL: func.func @keepSignednessReinterpretedThroughF32
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xi8>)
// CHECK-COUNT-3: hfusion.cast
// CHECK: return
func.func @keepSignednessReinterpretedThroughF32(%arg0: tensor<4xi8>) -> tensor<4xi8> {
  %e0 = tensor.empty() : tensor<4xi16>
  %e1 = tensor.empty() : tensor<4xf32>
  %e2 = tensor.empty() : tensor<4xi8>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>, unsigned_mode = #hfusion.unsigned_mode<si2si>} ins(%arg0 : tensor<4xi8>) outs(%e0 : tensor<4xi16>) -> tensor<4xi16>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>} ins(%t0 : tensor<4xi16>) outs(%e1 : tensor<4xf32>) -> tensor<4xf32>
  %t2 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<truncwithoverflow>, unsigned_mode = #hfusion.unsigned_mode<si2si>} ins(%t1 : tensor<4xf32>) outs(%e2 : tensor<4xi8>) -> tensor<4xi8>
  return %t2 : tensor<4xi8>
}

// -----
// Test: non-saturating f16->u8 sign crossing still clamps negatives; keep.
// CHECK-LABEL: func.func @keepTwoCastMixedNegToUnsigned
// CHECK-SAME: (%[[arg0:.*]]: tensor<4xi8>)
// CHECK-COUNT-2: hfusion.cast
// CHECK: return
func.func @keepTwoCastMixedNegToUnsigned(%arg0: tensor<4xi8>) -> tensor<4xi8> {
  %e0 = tensor.empty() : tensor<4xf16>
  %e1 = tensor.empty() : tensor<4xi8>
  %t0 = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, round_mode = #hfusion.round_mode<rint>} ins(%arg0 : tensor<4xi8>) outs(%e0 : tensor<4xf16>) -> tensor<4xf16>
  %t1 = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<trunc>, unsigned_mode = #hfusion.unsigned_mode<ui2ui>} ins(%t0 : tensor<4xf16>) outs(%e1 : tensor<4xi8>) -> tensor<4xi8>
  return %t1 : tensor<4xi8>
}

// -----

// A lossy f32 -> f16 -> f32 chain fed by a matmul must not be folded away:
// folding it would drop the f16 rounding and change the result.
// CHECK-LABEL: func.func @matmulNoFastmathCastChain
// CHECK: %[[MATMUL:.*]] = linalg.matmul {{.*}} -> tensor<16x16xf32>
// CHECK: %[[DOWN:.*]] = hfusion.cast ins(%[[MATMUL]] : tensor<16x16xf32>) outs(%{{.*}} : tensor<16x16xf16>) -> tensor<16x16xf16>
// CHECK: %[[UP:.*]] = hfusion.cast ins(%[[DOWN]] : tensor<16x16xf16>) outs(%{{.*}} : tensor<16x16xf32>) -> tensor<16x16xf32>
// CHECK: return %[[UP]] : tensor<16x16xf32>
func.func @matmulNoFastmathCastChain(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %init = tensor.empty() : tensor<16x16xf32>
  %h = tensor.empty() : tensor<16x16xf16>
  %o = tensor.empty() : tensor<16x16xf32>
  %mm = linalg.matmul ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %down = hfusion.cast ins(%mm : tensor<16x16xf32>) outs(%h : tensor<16x16xf16>) -> tensor<16x16xf16>
  %up = hfusion.cast ins(%down : tensor<16x16xf16>) outs(%o : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %up : tensor<16x16xf32>
}

// -----

// With a fastmath contract on the down-cast the chain is still folded.
// CHECK-LABEL: func.func @matmulFastmathCastChain
// CHECK: %[[MATMUL:.*]] = linalg.matmul {{.*}} -> tensor<16x16xf32>
// CHECK-NOT: hfusion.cast
// CHECK: return %[[MATMUL]] : tensor<16x16xf32>
func.func @matmulFastmathCastChain(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %init = tensor.empty() : tensor<16x16xf32>
  %h = tensor.empty() : tensor<16x16xf16>
  %o = tensor.empty() : tensor<16x16xf32>
  %mm = linalg.matmul ins(%a, %b : tensor<16x16xf32>, tensor<16x16xf32>) outs(%init : tensor<16x16xf32>) -> tensor<16x16xf32>
  %down = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%mm : tensor<16x16xf32>) outs(%h : tensor<16x16xf16>) -> tensor<16x16xf16>
  %up = hfusion.cast ins(%down : tensor<16x16xf16>) outs(%o : tensor<16x16xf32>) -> tensor<16x16xf32>
  return %up : tensor<16x16xf32>
}

// -----

// CHECK-LABEL: @fp8RoundTripFeedingCompareKept
// CHECK: %[[DOWN:.*]] = hfusion.cast ins(%[[ARG0:.*]] : tensor<f32>) outs(%{{.*}} : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
// CHECK: %[[UP:.*]] = hfusion.cast ins(%[[DOWN]] : tensor<f8E4M3FN>) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%[[UP]], %{{.*}} : tensor<f32>, tensor<f32>)
func.func @fp8RoundTripFeedingCompareKept(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<i1> {
  %empty_f8 = tensor.empty() : tensor<f8E4M3FN>
  %empty_f32 = tensor.empty() : tensor<f32>
  %empty_i1 = tensor.empty() : tensor<i1>
  %0 = hfusion.cast ins(%arg0 : tensor<f32>) outs(%empty_f8 : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
  %1 = hfusion.cast ins(%0 : tensor<f8E4M3FN>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
  %2 = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%1, %arg1 : tensor<f32>, tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
  return %2 : tensor<i1>
}

// -----

// CHECK-LABEL: @fp8E5M2RoundTripFeedingCompareKept
// CHECK: %[[DOWN:.*]] = hfusion.cast ins(%[[ARG0:.*]] : tensor<f32>) outs(%{{.*}} : tensor<f8E5M2>) -> tensor<f8E5M2>
// CHECK: %[[UP:.*]] = hfusion.cast ins(%[[DOWN]] : tensor<f8E5M2>) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%[[UP]], %{{.*}} : tensor<f32>, tensor<f32>)
func.func @fp8E5M2RoundTripFeedingCompareKept(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<i1> {
  %empty_f8 = tensor.empty() : tensor<f8E5M2>
  %empty_f32 = tensor.empty() : tensor<f32>
  %empty_i1 = tensor.empty() : tensor<i1>
  %0 = hfusion.cast ins(%arg0 : tensor<f32>) outs(%empty_f8 : tensor<f8E5M2>) -> tensor<f8E5M2>
  %1 = hfusion.cast ins(%0 : tensor<f8E5M2>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
  %2 = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%1, %arg1 : tensor<f32>, tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
  return %2 : tensor<i1>
}

// -----

// CHECK-LABEL: @fp8E4M3FNUZRoundTripFeedingCompareKept
// CHECK: %[[DOWN:.*]] = hfusion.cast ins(%[[ARG0:.*]] : tensor<f32>) outs(%{{.*}} : tensor<f8E4M3FNUZ>) -> tensor<f8E4M3FNUZ>
// CHECK: %[[UP:.*]] = hfusion.cast ins(%[[DOWN]] : tensor<f8E4M3FNUZ>) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%[[UP]], %{{.*}} : tensor<f32>, tensor<f32>)
func.func @fp8E4M3FNUZRoundTripFeedingCompareKept(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<i1> {
  %empty_f8 = tensor.empty() : tensor<f8E4M3FNUZ>
  %empty_f32 = tensor.empty() : tensor<f32>
  %empty_i1 = tensor.empty() : tensor<i1>
  %0 = hfusion.cast ins(%arg0 : tensor<f32>) outs(%empty_f8 : tensor<f8E4M3FNUZ>) -> tensor<f8E4M3FNUZ>
  %1 = hfusion.cast ins(%0 : tensor<f8E4M3FNUZ>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
  %2 = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%1, %arg1 : tensor<f32>, tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
  return %2 : tensor<i1>
}

// -----

// CHECK-LABEL: @fp8ThenBf16RoundTripFeedingCompareKept
// CHECK: %[[FP8:.*]] = hfusion.cast ins(%[[ARG0:.*]] : tensor<f32>) outs(%{{.*}} : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
// CHECK: %[[BF16:.*]] = hfusion.cast ins(%[[FP8]] : tensor<f8E4M3FN>) outs(%{{.*}} : tensor<bf16>) -> tensor<bf16>
// CHECK: %[[F32:.*]] = hfusion.cast ins(%[[BF16]] : tensor<bf16>) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%[[F32]], %{{.*}} : tensor<f32>, tensor<f32>)
func.func @fp8ThenBf16RoundTripFeedingCompareKept(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<i1> {
  %empty_f8 = tensor.empty() : tensor<f8E4M3FN>
  %empty_bf16 = tensor.empty() : tensor<bf16>
  %empty_f32 = tensor.empty() : tensor<f32>
  %empty_i1 = tensor.empty() : tensor<i1>
  %0 = hfusion.cast ins(%arg0 : tensor<f32>) outs(%empty_f8 : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
  %1 = hfusion.cast ins(%0 : tensor<f8E4M3FN>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
  %2 = hfusion.cast ins(%1 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
  %3 = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%2, %arg1 : tensor<f32>, tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
  return %3 : tensor<i1>
}

// -----

// CHECK-LABEL: @fp8RoundTripNotFeedingCompareKept
// CHECK: %[[DOWN:.*]] = hfusion.cast ins(%{{.*}} : tensor<f32>) outs(%{{.*}} : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
// CHECK: %[[UP:.*]] = hfusion.cast ins(%[[DOWN]] : tensor<f8E4M3FN>) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// CHECK: return %[[UP]] : tensor<f32>
func.func @fp8RoundTripNotFeedingCompareKept(%arg0: tensor<f32>) -> tensor<f32> {
  %empty_f8 = tensor.empty() : tensor<f8E4M3FN>
  %empty_f32 = tensor.empty() : tensor<f32>
  %0 = hfusion.cast ins(%arg0 : tensor<f32>) outs(%empty_f8 : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
  %1 = hfusion.cast ins(%0 : tensor<f8E4M3FN>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
  return %1 : tensor<f32>
}

// -----

// CHECK-LABEL: @contractFP8RoundTripFeedingCompareFolds
// CHECK-NOT: hfusion.cast
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%[[ARG0:.*]], %{{.*}} : tensor<f32>, tensor<f32>)
func.func @contractFP8RoundTripFeedingCompareFolds(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<i1> {
  %empty_f8 = tensor.empty() : tensor<f8E4M3FN>
  %empty_f32 = tensor.empty() : tensor<f32>
  %empty_i1 = tensor.empty() : tensor<i1>
  %0 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%arg0 : tensor<f32>) outs(%empty_f8 : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
  %1 = hfusion.cast ins(%0 : tensor<f8E4M3FN>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
  %2 = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%1, %arg1 : tensor<f32>, tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
  return %2 : tensor<i1>
}

// -----

// CHECK-LABEL: @fp8RoundTripTwoCompareUsesKept
// CHECK: %[[DOWN:.*]] = hfusion.cast ins(%[[ARG0:.*]] : tensor<f32>) outs(%{{.*}} : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
// CHECK: %[[UP:.*]] = hfusion.cast ins(%[[DOWN]] : tensor<f8E4M3FN>) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%[[UP]], %{{.*}} : tensor<f32>, tensor<f32>)
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%[[UP]], %{{.*}} : tensor<f32>, tensor<f32>)
func.func @fp8RoundTripTwoCompareUsesKept(%arg0: tensor<f32>, %arg1: tensor<f32>) -> (tensor<i1>, tensor<i1>) {
  %empty_f8 = tensor.empty() : tensor<f8E4M3FN>
  %empty_f32 = tensor.empty() : tensor<f32>
  %empty_i1 = tensor.empty() : tensor<i1>
  %0 = hfusion.cast ins(%arg0 : tensor<f32>) outs(%empty_f8 : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
  %1 = hfusion.cast ins(%0 : tensor<f8E4M3FN>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
  %2 = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%1, %arg1 : tensor<f32>, tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
  %3 = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%1, %arg1 : tensor<f32>, tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
  return %2, %3 : tensor<i1>, tensor<i1>
}

// -----

// CHECK-LABEL: @bf16RoundTripFeedingCompareKept
// CHECK: %[[DOWN:.*]] = hfusion.cast ins(%[[ARG0:.*]] : tensor<f32>) outs(%{{.*}} : tensor<bf16>) -> tensor<bf16>
// CHECK: %[[UP:.*]] = hfusion.cast ins(%[[DOWN]] : tensor<bf16>) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%[[UP]], %{{.*}} : tensor<f32>, tensor<f32>)
func.func @bf16RoundTripFeedingCompareKept(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<i1> {
  %empty_bf16 = tensor.empty() : tensor<bf16>
  %empty_f32 = tensor.empty() : tensor<f32>
  %empty_i1 = tensor.empty() : tensor<i1>
  %0 = hfusion.cast ins(%arg0 : tensor<f32>) outs(%empty_bf16 : tensor<bf16>) -> tensor<bf16>
  %1 = hfusion.cast ins(%0 : tensor<bf16>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
  %2 = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%1, %arg1 : tensor<f32>, tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
  return %2 : tensor<i1>
}

// -----

// CHECK-LABEL: @fp8AddChainFeedingCompareKept
// CHECK: %[[ADD0:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[ARG0:.*]], %{{.*}} : tensor<f32>, tensor<f32>) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// CHECK: %[[NARROW0:.*]] = hfusion.cast ins(%[[ADD0]] : tensor<f32>) outs(%{{.*}} : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
// CHECK: %[[WIDEN0:.*]] = hfusion.cast ins(%[[NARROW0]] : tensor<f8E4M3FN>) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// CHECK: %[[ADD1:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%[[WIDEN0]], %{{.*}} : tensor<f32>, tensor<f32>) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// CHECK: %[[NARROW1:.*]] = hfusion.cast ins(%[[ADD1]] : tensor<f32>) outs(%{{.*}} : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
// CHECK: %[[WIDEN1:.*]] = hfusion.cast ins(%[[NARROW1]] : tensor<f8E4M3FN>) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vge>} ins(%[[WIDEN1]], %{{.*}} : tensor<f32>, tensor<f32>)
func.func @fp8AddChainFeedingCompareKept(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<f32>, %arg3: tensor<f32>) -> tensor<i1> {
  %empty_f32_0 = tensor.empty() : tensor<f32>
  %add0 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%arg0, %arg1 : tensor<f32>, tensor<f32>) outs(%empty_f32_0 : tensor<f32>) -> tensor<f32>
  %empty_f8_0 = tensor.empty() : tensor<f8E4M3FN>
  %narrow0 = hfusion.cast ins(%add0 : tensor<f32>) outs(%empty_f8_0 : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
  %empty_f32_1 = tensor.empty() : tensor<f32>
  %widen0 = hfusion.cast ins(%narrow0 : tensor<f8E4M3FN>) outs(%empty_f32_1 : tensor<f32>) -> tensor<f32>
  %empty_f32_2 = tensor.empty() : tensor<f32>
  %add1 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%widen0, %arg2 : tensor<f32>, tensor<f32>) outs(%empty_f32_2 : tensor<f32>) -> tensor<f32>
  %empty_f8_1 = tensor.empty() : tensor<f8E4M3FN>
  %narrow1 = hfusion.cast ins(%add1 : tensor<f32>) outs(%empty_f8_1 : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
  %empty_f32_3 = tensor.empty() : tensor<f32>
  %widen1 = hfusion.cast ins(%narrow1 : tensor<f8E4M3FN>) outs(%empty_f32_3 : tensor<f32>) -> tensor<f32>
  %empty_i1 = tensor.empty() : tensor<i1>
  %cmp = hfusion.compare {compare_fn = #hfusion.compare_fn<vge>} ins(%widen1, %arg3 : tensor<f32>, tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
  return %cmp : tensor<i1>
}

// -----

// CHECK-LABEL: @fp8RoundTripFeedingNonCompareFolds
// CHECK: hfusion.cast ins(%[[ARG0:.*]] : tensor<f32>) outs(%{{.*}} : tensor<f64>) -> tensor<f64>
// CHECK: return
func.func @fp8RoundTripFeedingNonCompareFolds(%arg0: tensor<f32>) -> tensor<f64> {
  %empty_f8 = tensor.empty() : tensor<f8E4M3FN>
  %empty_f32 = tensor.empty() : tensor<f32>
  %empty_f64 = tensor.empty() : tensor<f64>
  %0 = hfusion.cast ins(%arg0 : tensor<f32>) outs(%empty_f8 : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
  %1 = hfusion.cast ins(%0 : tensor<f8E4M3FN>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
  %2 = hfusion.cast ins(%1 : tensor<f32>) outs(%empty_f64 : tensor<f64>) -> tensor<f64>
  return %2 : tensor<f64>
}

// -----

// CHECK-LABEL: @contractUpcastFP8RoundTripFeedingCompareKept
// CHECK: %[[DOWN:.*]] = hfusion.cast ins(%{{.*}} : tensor<f32>) outs(%{{.*}} : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
// CHECK: %[[UP:.*]] = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%[[DOWN]] : tensor<f8E4M3FN>) outs(%{{.*}} : tensor<f32>) -> tensor<f32>
// CHECK: hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%[[UP]], %{{.*}} : tensor<f32>, tensor<f32>)
func.func @contractUpcastFP8RoundTripFeedingCompareKept(%arg0: tensor<f32>, %arg1: tensor<f32>) -> tensor<i1> {
  %empty_f8 = tensor.empty() : tensor<f8E4M3FN>
  %empty_f32 = tensor.empty() : tensor<f32>
  %empty_i1 = tensor.empty() : tensor<i1>
  %0 = hfusion.cast ins(%arg0 : tensor<f32>) outs(%empty_f8 : tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
  %1 = hfusion.cast {arith.fastmath = #arith.fastmath<contract>} ins(%0 : tensor<f8E4M3FN>) outs(%empty_f32 : tensor<f32>) -> tensor<f32>
  %2 = hfusion.compare {compare_fn = #hfusion.compare_fn<vlt>} ins(%1, %arg1 : tensor<f32>, tensor<f32>) outs(%empty_i1 : tensor<i1>) -> tensor<i1>
  return %2 : tensor<i1>
}

// -----
// Zero folding on add only removes true additive identities: a floating-point
// -0.0 folds, but +0.0, a signed zero behind an integer cast, and a promoted
// integer zero must stay explicit on Ascend950.
// CHECK-LABEL: func.func @add_float_neg_zero_folds
// CHECK-NOT: linalg.elemwise_binary
// CHECK: return %arg0
func.func @add_float_neg_zero_folds(%x: tensor<4xf32>) -> tensor<4xf32> {
  %z = arith.constant -0.000000e+00 : f32
  %out = tensor.empty() : tensor<4xf32>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%x, %z : tensor<4xf32>, f32) outs(%out : tensor<4xf32>) -> tensor<4xf32>
  return %add : tensor<4xf32>
}

// -----
// CHECK-LABEL: func.func @add_float_tensor_zero_kept
// CHECK: %[[ADD:.*]] = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
// CHECK: return %[[ADD]]
func.func @add_float_tensor_zero_kept(%x: tensor<4xf32>) -> tensor<4xf32> {
  %z = arith.constant 0.000000e+00 : f32
  %out = tensor.empty() : tensor<4xf32>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%x, %z : tensor<4xf32>, f32) outs(%out : tensor<4xf32>) -> tensor<4xf32>
  return %add : tensor<4xf32>
}

// -----
// CHECK-LABEL: func.func @add_integer_tensor_scalar_zero_folds
// CHECK-NOT: linalg.elemwise_binary
// CHECK: return %arg0
func.func @add_integer_tensor_scalar_zero_folds(%x: tensor<4xi32>) -> tensor<4xi32> {
  %z = arith.constant 0 : i32
  %out = tensor.empty() : tensor<4xi32>
  %add = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%x, %z : tensor<4xi32>, i32) outs(%out : tensor<4xi32>) -> tensor<4xi32>
  return %add : tensor<4xi32>
}
