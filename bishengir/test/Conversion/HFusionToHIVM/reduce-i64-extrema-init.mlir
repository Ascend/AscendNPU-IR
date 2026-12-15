// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend960DT_968B7 --convert-hfusion-to-hivm | FileCheck %s
// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend950PR_9589 --convert-hfusion-to-hivm | FileCheck %s

module {
  // CHECK-LABEL: func.func @maximum(
  // CHECK-SAME: %[[INPUT:.*]]: tensor<64xi64>, %[[INIT:.*]]: tensor<i64>
  // CHECK: %[[REDUCED:.*]] = hivm.hir.vreduce <max>
  // CHECK: %[[RESULT:.*]] = tensor.collapse_shape %[[REDUCED]]
  // CHECK: %[[SEED:.*]] = tensor.extract %[[INIT]][]
  // CHECK: %[[VALUE:.*]] = tensor.extract %[[RESULT]][]
  // CHECK: %[[MAX:.*]] = arith.maxui %[[VALUE]], %[[SEED]]
  // CHECK: tensor.from_elements %[[MAX]]
  func.func @maximum(%input: tensor<64xi64>, %init: tensor<i64>) -> tensor<i64> {
    %r = linalg.reduce ins(%input : tensor<64xi64>) outs(%init : tensor<i64>) dimensions = [0]
      (%x: i64, %acc: i64) {
        %v = arith.maxui %x, %acc : i64
        linalg.yield %v : i64
      }
    return %r : tensor<i64>
  }

  // CHECK-LABEL: func.func @neutral(
  // CHECK: %[[REDUCED:.*]] = hivm.hir.vreduce <max>
  // CHECK: %[[RESULT:.*]] = tensor.collapse_shape %[[REDUCED]]
  // CHECK-NEXT: return %[[RESULT]]
  func.func @neutral(%input: tensor<64xi64>, %out: tensor<i64>) -> tensor<i64> {
    %zero = arith.constant 0 : i64
    %init = linalg.fill ins(%zero : i64) outs(%out : tensor<i64>) -> tensor<i64>
    %r = linalg.reduce ins(%input : tensor<64xi64>) outs(%init : tensor<i64>) dimensions = [0]
      (%x: i64, %acc: i64) {
        %v = arith.maxui %x, %acc : i64
        linalg.yield %v : i64
      }
    return %r : tensor<i64>
  }

  // CHECK-LABEL: func.func @absorbing(
  // CHECK: %[[SEED:.*]] = hivm.hir.vbrc
  // CHECK-NEXT: return %[[SEED]]
  func.func @absorbing(%input: tensor<8xi64>, %out: tensor<i64>) -> tensor<i64> {
    %zero = arith.constant 0 : i64
    %init = linalg.fill ins(%zero : i64) outs(%out : tensor<i64>) -> tensor<i64>
    %r = linalg.reduce ins(%input : tensor<8xi64>) outs(%init : tensor<i64>) dimensions = [0]
      (%x: i64, %acc: i64) {
        %v = arith.minui %acc, %x : i64
        linalg.yield %v : i64
      }
    return %r : tensor<i64>
  }

  // CHECK-LABEL: func.func @empty(
  // CHECK-SAME: %{{.*}}: tensor<0xi64>, %[[INIT:.*]]: tensor<i64>
  // CHECK-NEXT: return %[[INIT]]
  func.func @empty(%input: tensor<0xi64>, %init: tensor<i64>) -> tensor<i64> {
    %r = linalg.reduce ins(%input : tensor<0xi64>) outs(%init : tensor<i64>) dimensions = [0]
      (%x: i64, %acc: i64) {
        %v = arith.minsi %acc, %x : i64
        linalg.yield %v : i64
      }
    return %r : tensor<i64>
  }
}
