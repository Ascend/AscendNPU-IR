// RUN: bishengir-opt %s -transform-interpreter -verify-diagnostics -split-input-file | FileCheck %s

#id = affine_map<(r, c) -> (r, c)>
#out = affine_map<(r, c) -> (c)>
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %target = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.tree_reduce_ra %target vector_length = 64 {in_place = true} : !transform.any_op
    transform.yield
  }

  // The contribution is the second input row; the first input is unused, so
  // the tree reads that input and keeps its partials in a separate f32 tensor.
  // CHECK-LABEL: func.func @ra_direct_second_tensor
  // CHECK-NOT: vector.transfer_read %arg0
  // CHECK: tensor.empty() : tensor<2x64xf32>
  // CHECK: vector.transfer_read %arg1
  // CHECK: vector.transfer_read %arg2
  // CHECK-NOT: vector.transfer_read %arg0
  func.func @ra_direct_second_tensor(%x: tensor<3x?xf32>, %y: tensor<3x?xf32>,
                                     %init: tensor<?xf32>) -> tensor<?xf32> {
    %reduced = linalg.generic {
        indexing_maps = [#id, #id, #out],
        iterator_types = ["reduction", "parallel"]
      } ins(%x, %y : tensor<3x?xf32>, tensor<3x?xf32>)
        outs(%init : tensor<?xf32>) {
    ^bb0(%xi: f32, %yi: f32, %acc: f32):
      %sum = arith.addf %acc, %yi : f32
      linalg.yield %sum : f32
    } -> tensor<?xf32>
    return %reduced : tensor<?xf32>
  }

  // Narrow input rows cannot store f32 partials. The buffered fold widens
  // the direct input rows even though the payload is only an addf.
  // CHECK-LABEL: func.func @ra_narrow_in_place_request
  // CHECK: tensor.empty() : tensor<2x64xf32>
  // CHECK: vector.transfer_read %arg0{{.*}} tensor<3x?xf16>, vector<64xf16>
  // CHECK: arith.extf {{.*}} : vector<64xf16> to vector<64xf32>
  // CHECK: vector.transfer_write {{.*}} tensor<2x64xf32>
  func.func @ra_narrow_in_place_request(%input: tensor<3x?xf16>,
                                       %init: tensor<?xf16>) -> tensor<?xf16> {
    %reduced = linalg.generic {
        indexing_maps = [#id, #out],
        iterator_types = ["reduction", "parallel"]
      } ins(%input : tensor<3x?xf16>) outs(%init : tensor<?xf16>) {
    ^bb0(%in: f16, %acc: f16):
      %sum = arith.addf %acc, %in : f16
      linalg.yield %sum : f16
    } -> tensor<?xf16>
    return %reduced : tensor<?xf16>
  }

  // The first identity-mapped f32 input remains eligible for in-place folds,
  // even if the generic declares another unused operand.
  // CHECK-LABEL: func.func @ra_first_input_reusable
  // CHECK-NOT: tensor.empty
  // CHECK: scf.for {{.*}} iter_args(%[[BUF:[^ ]+]] = %arg0)
  // CHECK: vector.transfer_write {{.*}}, %[[BUF]]
  // CHECK-NOT: vector.transfer_read %arg1
  func.func @ra_first_input_reusable(%x: tensor<3x?xf32>, %y: tensor<3x?xf32>,
                                     %init: tensor<?xf32>) -> tensor<?xf32> {
    %reduced = linalg.generic {
        indexing_maps = [#id, #id, #out],
        iterator_types = ["reduction", "parallel"]
      } ins(%x, %y : tensor<3x?xf32>, tensor<3x?xf32>)
        outs(%init : tensor<?xf32>) {
    ^bb0(%xi: f32, %yi: f32, %acc: f32):
      %sum = arith.addf %acc, %xi : f32
      linalg.yield %sum : f32
    } -> tensor<?xf32>
    return %reduced : tensor<?xf32>
  }
}

// -----

#col = affine_map<(b, r, c) -> (c)>
#row = affine_map<(b, r, c) -> (r, 0)>
#data = affine_map<(b, r, c) -> (c, r)>
#out = affine_map<(b, r, c) -> (b, c)>
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %target = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.tree_reduce_ra %target vector_length = 64 {in_place = true} : !transform.any_op
    transform.yield
  }

  // The contribution reads transposed data and upcasts it. None of the tensor
  // inputs spans the whole iteration domain. The tail fold uses row and row+2.
  // CHECK-LABEL: func.func @ra_projected_extf
  // CHECK: %[[ZERO:[^ ]+]] = arith.constant 0 : index
  // CHECK: %[[CHUNK:[^ ]+]] = tensor.dim %arg3,
  // CHECK: %[[WIDTH:[^ ]+]] = arith.minsi {{.*}}, %[[CHUNK]] : index
  // CHECK: %[[PARTIALS:[^ ]+]] = scf.for %[[ROW:[^ ]+]] = {{.*}} -> (tensor<2x64xf32>) {
  // CHECK: %[[DATA:[^ ]+]] = tensor.extract_slice %arg2[0, %[[ROW]]] [%[[WIDTH]], 1] [1, 1] : tensor<?x3xf16> to tensor<?xf16>
  // CHECK: linalg.generic {{.*}} iterator_types = ["parallel"]
  // CHECK-SAME: ins(%[[DATA]] : tensor<?xf16>)
  // CHECK-SAME: hfusion.ra_tree_leaf = array<i64: 64>
  // CHECK: ^bb0(%[[ELEM:[^ ]+]]: f16, %{{.*}}: f32):
  // CHECK-NEXT: %[[WIDE:[^ ]+]] = arith.extf %[[ELEM]] : f16 to f32
  // CHECK-NEXT: linalg.yield %[[WIDE]] : f32
  // CHECK: %[[TWO:[^ ]+]] = arith.constant 2 : index
  // CHECK: %[[TAIL:[^ ]+]] = arith.addi %[[ROW]], %[[TWO]] : index
  // CHECK: tensor.extract_slice %arg2[0, %[[TAIL]]] [%[[WIDTH]], 1] [1, 1]
  // CHECK: vector.transfer_read %[[PARTIALS]][
  func.func @ra_projected_extf(%col: tensor<?xf32>, %row: tensor<?x1xf32>,
                              %data: tensor<?x3xf16>, %init: tensor<1x?xf32>)
      -> tensor<1x?xf32> {
    %reduced = linalg.generic {
        indexing_maps = [#col, #row, #data, #out],
        iterator_types = ["parallel", "reduction", "parallel"]
      } ins(%col, %row, %data : tensor<?xf32>, tensor<?x1xf32>, tensor<?x3xf16>)
        outs(%init : tensor<1x?xf32>) {
    ^bb0(%ci: f32, %ri: f32, %xi: f16, %acc: f32):
      %wide = arith.extf %xi : f16 to f32
      %sum = arith.addf %acc, %wide : f32
      linalg.yield %sum : f32
    } -> tensor<1x?xf32>
    return %reduced : tensor<1x?xf32>
  }
}

// -----

module attributes {transform.with_named_sequence} {
  func.func @reject_scalar_result(%input: tensor<2xf32>, %init: tensor<f32>) -> tensor<f32> {
    // expected-error @+1 {{tree_reduce_ra target is not an RA reduction with the expected tiled shape}}
    %result = linalg.generic {indexing_maps = [affine_map<(r) -> (r)>, affine_map<(r) -> ()>], iterator_types = ["reduction"]}
        ins(%input : tensor<2xf32>) outs(%init : tensor<f32>) {
    ^bb0(%in: f32, %acc: f32):
      %sum = arith.addf %in, %acc : f32
      linalg.yield %sum : f32
    } -> tensor<f32>
    return %result : tensor<f32>
  }
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %target = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.tree_reduce_ra %target vector_length = 64 : !transform.any_op
    transform.yield
  }
}

// -----

module attributes {transform.with_named_sequence} {
  func.func @reject_effectful_body(%input: tensor<2x4xf32>, %init: tensor<4xf32>, %side: memref<1xf32>) -> tensor<4xf32> {
    // expected-error @+1 {{tree_reduce_ra target is not an RA reduction with the expected tiled shape}}
    %result = linalg.generic {indexing_maps = [affine_map<(r, c) -> (r, c)>, affine_map<(r, c) -> (c)>], iterator_types = ["reduction", "parallel"]}
        ins(%input : tensor<2x4xf32>) outs(%init : tensor<4xf32>) {
    ^bb0(%in: f32, %acc: f32):
      %c0 = arith.constant 0 : index
      memref.store %in, %side[%c0] : memref<1xf32>
      %sum = arith.addf %in, %acc : f32
      linalg.yield %sum : f32
    } -> tensor<4xf32>
    return %result : tensor<4xf32>
  }
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %target = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.tree_reduce_ra %target vector_length = 64 : !transform.any_op
    transform.yield
  }
}

// -----

module attributes {transform.with_named_sequence} {
  func.func @reject_multiple_accumulators(%input: tensor<2x4xf32>,
                                          %a: tensor<4xf32>, %b: tensor<4xf32>)
      -> (tensor<4xf32>, tensor<4xf32>) {
    // expected-error @+1 {{tree_reduce_ra target is not an RA reduction with the expected tiled shape}}
    %result:2 = linalg.generic {
        indexing_maps = [affine_map<(r, c) -> (r, c)>, affine_map<(r, c) -> (c)>, affine_map<(r, c) -> (c)>],
        iterator_types = ["reduction", "parallel"]}
        ins(%input : tensor<2x4xf32>) outs(%a, %b : tensor<4xf32>, tensor<4xf32>) {
    ^bb0(%in: f32, %acc0: f32, %acc1: f32):
      %sum0 = arith.addf %in, %acc0 : f32
      %sum1 = arith.addf %in, %acc1 : f32
      linalg.yield %sum0, %sum1 : f32, f32
    } -> (tensor<4xf32>, tensor<4xf32>)
    return %result#0, %result#1 : tensor<4xf32>, tensor<4xf32>
  }
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %target = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.tree_reduce_ra %target vector_length = 64 : !transform.any_op
    transform.yield
  }
}

// -----

// `vector_length` is an upper bound: the emitted lane width is capped at the
// static column extent of the tiled slice.  A 7-wide row must fold with
// vector<7xf32>; a 64-lane vector would cover several rows and rely on the
// mask alone.
#id7 = affine_map<(r, c) -> (r, c)>
#out7 = affine_map<(r, c) -> (c)>
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %target = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.tree_reduce_ra %target vector_length = 64 : !transform.any_op
    transform.yield
  }

  // CHECK-LABEL: func.func @ra_narrow_lane
  // CHECK-NOT: vector<64xf32>
  // CHECK: vector<7xf32>
  func.func @ra_narrow_lane(%input: tensor<5x7xf32>, %init: tensor<7xf32>) -> tensor<7xf32> {
    %0 = linalg.generic {
        indexing_maps = [#id7, #out7],
        iterator_types = ["reduction", "parallel"]
      } ins(%input : tensor<5x7xf32>) outs(%init : tensor<7xf32>) {
    ^bb0(%in: f32, %acc: f32):
      %sum = arith.addf %in, %acc : f32
      linalg.yield %sum : f32
    } -> tensor<7xf32>
    return %0 : tensor<7xf32>
  }
}
