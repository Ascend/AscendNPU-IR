// RUN: split-file %s %t
// RUN: bishengir-opt %t/wide.mlir --hivm-vectorize --verify-each | FileCheck %s
// RUN: bishengir-opt %t/splats.mlir -transform-interpreter="debug-payload-root-tag=payload" \
// RUN:   --verify-each | FileCheck %s --check-prefix=SPLAT

//--- wide.mlir

// The vectorize stage chooses row widths from the register budget: f32
// elementwise computation runs on 64-lane rows, and a wider tensor is split
// into rows of that width.

module {
  func.func @wide(%a: tensor<128xf32>, %b: tensor<128xf32>,
                  %init: tensor<128xf32>) -> tensor<128xf32> {
    %sum = hivm.hir.vadd ins(%a, %b : tensor<128xf32>, tensor<128xf32>)
        outs(%init : tensor<128xf32>) -> tensor<128xf32>
    return %sum : tensor<128xf32>
  }
}

// CHECK-LABEL: func.func private @wide_fused_0(
// CHECK: %[[STEP:.*]] = arith.constant 64 : index
// CHECK: scf.for {{.*}} step %[[STEP]]
// CHECK: vector.transfer_read {{.*}} : tensor<64xf32>, vector<64xf32>
// CHECK: arith.addf {{.*}} : vector<64xf32>
// CHECK: vector.transfer_write {{.*}} : vector<64xf32>, tensor<64xf32>
// CHECK-NOT: hivm.hir.vadd
// CHECK-LABEL: func.func @wide(
// CHECK: call @wide_fused_0

//--- splats.mlir

#id = affine_map<(i) -> (i)>
module attributes {transform.target_tag = "payload"} {
  // Fold the splat in the subtraction and return the original tensor.
  // SPLAT-LABEL: func.func @shared_splat(
  // SPLAT-DAG: %[[V:.*]] = arith.constant dense<3.000000e+00> : vector<4xf16>
  // SPLAT-DAG: %[[T:.*]] = arith.constant dense<3.000000e+00> : tensor<4xf16>
  // SPLAT: %[[READ:.*]] = vector.transfer_read
  // SPLAT: arith.subf %[[V]], %[[READ]] : vector<4xf16>
  // SPLAT: return {{.*}}, %[[T]] : tensor<4xf16>, tensor<4xf16>
  func.func @shared_splat(%init: tensor<4xf16>) -> (tensor<4xf16>, tensor<4xf16>) {
    %splat = arith.constant dense<3.0> : tensor<4xf16>
    %values = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf16>
    %res = linalg.generic {
      indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]
    } ins(%splat, %values : tensor<4xf16>, tensor<4xf16>) outs(%init : tensor<4xf16>) {
    ^bb0(%x: f16, %y: f16, %out: f16):
      %diff = arith.subf %x, %y : f16
      linalg.yield %diff : f16
    } -> tensor<4xf16>
    return %res, %splat : tensor<4xf16>, tensor<4xf16>
  }

  // Fold the rank-zero splat into a vector constant for XOR.
  // SPLAT-LABEL: func.func @rank_zero(
  // SPLAT: %[[TRUE:.*]] = arith.constant dense<true> : vector<64xi1>
  // SPLAT: arith.xori {{.*}}, %[[TRUE]] : vector<64xi1>
  func.func @rank_zero(%arg: tensor<8xi1>, %init: tensor<8xi1>) -> tensor<8xi1> {
    %true = arith.constant dense<true> : tensor<i1>
    %res = linalg.generic {
      indexing_maps = [#id, affine_map<(i) -> ()>, #id], iterator_types = ["parallel"]
    } ins(%arg, %true : tensor<8xi1>, tensor<i1>) outs(%init : tensor<8xi1>) {
    ^bb0(%x: i1, %y: i1, %out: i1):
      %inverted = arith.xori %x, %y : i1
      linalg.yield %inverted : i1
    } -> tensor<8xi1>
    return %res : tensor<8xi1>
  }

  // Keep the splat because only its shape gives the reduction length.
  // SPLAT-LABEL: func.func @keep_extent(
  // SPLAT: %[[INPUT:.*]] = arith.constant dense<2.000000e+00> : tensor<1x8xf32>
  // SPLAT: vector.transfer_read %[[INPUT]]
  // SPLAT: vector.reduction <add>
  func.func @keep_extent(%init: tensor<4xf32>) -> tensor<4xf32> {
    %cst = arith.constant dense<2.0> : tensor<4x8xf32>
    %res = linalg.generic {
      indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i)>],
      iterator_types = ["parallel", "reduction"]
    } ins(%cst : tensor<4x8xf32>) outs(%init : tensor<4xf32>) {
    ^bb0(%x: f32, %acc: f32):
      %sum = arith.addf %acc, %x : f32
      linalg.yield %sum : f32
    } -> tensor<4xf32>
    return %res : tensor<4xf32>
  }

  // Fold the first splat and keep the second to bound the reduction.
  // SPLAT-LABEL: func.func @shared_extent(
  // SPLAT-DAG: %[[FOLDED:.*]] = arith.constant dense<2.000000e+00> : vector<8xf32>
  // SPLAT-DAG: %[[KEPT:.*]] = arith.constant dense<3.000000e+00> : tensor<1x8xf32>
  // SPLAT: vector.transfer_read %[[KEPT]]
  // SPLAT: %[[DIFF:.*]] = arith.subf %[[FOLDED]], {{.*}} : vector<8xf32>
  // SPLAT: vector.reduction <add>, %[[DIFF]]
  func.func @shared_extent(%init: tensor<4xf32>) -> tensor<4xf32> {
    %a = arith.constant dense<2.0> : tensor<4x8xf32>
    %b = arith.constant dense<3.0> : tensor<4x8xf32>
    %res = linalg.generic {
      indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (i, j)>,
                       affine_map<(i, j) -> (i)>],
      iterator_types = ["parallel", "reduction"]
    } ins(%a, %b : tensor<4x8xf32>, tensor<4x8xf32>) outs(%init : tensor<4xf32>) {
    ^bb0(%x: f32, %y: f32, %acc: f32):
      %diff = arith.subf %x, %y : f32
      %sum = arith.addf %acc, %diff : f32
      linalg.yield %sum : f32
    } -> tensor<4xf32>
    return %res : tensor<4xf32>
  }
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op) {
    %vfs = transform.structured.match ops{["func.func"]} in %root
        : (!transform.any_op) -> !transform.any_op
    %v = transform.hivm.vectorize %vfs {vector_length = 256}
        : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
