// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 --hfusion-normalize-ops %s | FileCheck %s
// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend910B1 --hfusion-normalize-ops %s | FileCheck %s --check-prefix=OTHER

// CHECK-LABEL: @flip_bool(
// CHECK: %[[BYTE:.*]] = hfusion.cast {{.*}}cast_unsigned
// CHECK-NOT: hfusion.prevent_full_i1_collapse
// CHECK-SAME: -> tensor<?x16xi8>
// CHECK: %[[FLIP:.*]] = hfusion.flip %[[BYTE]] {tag = "keep"} : tensor<?x16xi8> flip_axis = 1 -> tensor<?x16xi8>
// CHECK: %[[BOOL:.*]] = hfusion.compare {{.*}}<vne>{{.*}}ins(%[[FLIP]], {{.*}} -> tensor<?x16xi1>
// CHECK: return %[[BOOL]], %[[BOOL]]
// OTHER-LABEL: @flip_bool(
// OTHER: hfusion.flip {{.*}} : tensor<?x16xi1> flip_axis = 1 -> tensor<?x16xi1>
func.func @flip_bool(%input: tensor<?x16xi1>) -> (tensor<?x16xi1>, tensor<?x16xi1>) {
  %result = hfusion.flip %input {tag = "keep"} : tensor<?x16xi1> flip_axis = 1 -> tensor<?x16xi1>
  return %result, %result : tensor<?x16xi1>, tensor<?x16xi1>
}

// CHECK-LABEL: @flip_nonzero(
// CHECK: %[[NORMAL:.*]] = hfusion.cast {{.*}}cast_unsigned{{.*}}hfusion.prevent_full_i1_collapse{{.*}} -> tensor<13x13xi8>
// CHECK: %[[RAW:.*]] = hfusion.flip %[[NORMAL]] : tensor<13x13xi8> flip_axis = 0 -> tensor<13x13xi8>
// CHECK: %[[MASK:.*]] = hfusion.compare {{.*}}<vne>{{.*}}ins(%[[RAW]], {{.*}} -> tensor<13x13xi1>
// CHECK: return %[[MASK]]
func.func @flip_nonzero(%input: tensor<13x13xi8>) -> tensor<13x13xi1> {
  %zero = arith.constant 0 : i8
  %empty = tensor.empty() : tensor<13x13xi8>
  %zeros = linalg.fill ins(%zero : i8) outs(%empty : tensor<13x13xi8>) -> tensor<13x13xi8>
  %out = tensor.empty() : tensor<13x13xi1>
  %bool = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%input, %zeros : tensor<13x13xi8>, tensor<13x13xi8>) outs(%out : tensor<13x13xi1>) -> tensor<13x13xi1>
  %result = hfusion.flip %bool : tensor<13x13xi1> flip_axis = 0 -> tensor<13x13xi1>
  return %result : tensor<13x13xi1>
}

// CHECK-LABEL: @flip_byte(
// CHECK-NOT: hfusion.cast
// CHECK: %[[RESULT:.*]] = hfusion.flip %arg0 : tensor<16xi8> flip_axis = 0 -> tensor<16xi8>
// CHECK: return %[[RESULT]]
func.func @flip_byte(%input: tensor<16xi8>) -> tensor<16xi8> {
  %result = hfusion.flip %input : tensor<16xi8> flip_axis = 0 -> tensor<16xi8>
  return %result : tensor<16xi8>
}

// CHECK-LABEL: @flip_rows(
// CHECK: tensor.dim
// CHECK: hfusion.cast {{.*}}hfusion.prevent_full_i1_collapse{{.*}} -> tensor<?x13xi8>
// CHECK: hfusion.flip {{.*}} flip_axis = 0 -> tensor<?x13xi8>
// CHECK: hfusion.compare {{.*}}<vne>{{.*}} -> tensor<?x13xi1>
func.func @flip_rows(%input: tensor<?x13xi1>) -> tensor<?x13xi1> {
  %result = hfusion.flip %input : tensor<?x13xi1> flip_axis = 0 -> tensor<?x13xi1>
  return %result : tensor<?x13xi1>
}

// CHECK-LABEL: @flip_cols(
// CHECK: tensor.dim
// CHECK: hfusion.cast {{.*}}hfusion.prevent_full_i1_collapse{{.*}} -> tensor<13x?xi8>
// CHECK: hfusion.flip {{.*}} flip_axis = 0 -> tensor<13x?xi8>
// CHECK: hfusion.compare {{.*}}<vne>{{.*}} -> tensor<13x?xi1>
func.func @flip_cols(%input: tensor<13x?xi1>) -> tensor<13x?xi1> {
  %result = hfusion.flip %input : tensor<13x?xi1> flip_axis = 0 -> tensor<13x?xi1>
  return %result : tensor<13x?xi1>
}

// CHECK-LABEL: @flip_both(
// CHECK: tensor.dim
// CHECK: hfusion.cast {{.*}}hfusion.prevent_full_i1_collapse{{.*}} -> tensor<?x?xi8>
// CHECK: hfusion.flip {{.*}} flip_axis = 0 -> tensor<?x?xi8>
// CHECK: hfusion.compare {{.*}}<vne>{{.*}} -> tensor<?x?xi1>
func.func @flip_both(%input: tensor<?x?xi1>) -> tensor<?x?xi1> {
  %result = hfusion.flip %input : tensor<?x?xi1> flip_axis = 0 -> tensor<?x?xi1>
  return %result : tensor<?x?xi1>
}

// CHECK-LABEL: @flip_rank3(
// CHECK: tensor.dim
// CHECK: hfusion.cast {{.*}}hfusion.prevent_full_i1_collapse{{.*}} -> tensor<2x?x16xi8>
// CHECK: hfusion.flip {{.*}} flip_axis = 0 -> tensor<2x?x16xi8>
// CHECK: hfusion.compare {{.*}}<vne>{{.*}} -> tensor<2x?x16xi1>
func.func @flip_rank3(%input: tensor<2x?x16xi1>) -> tensor<2x?x16xi1> {
  %result = hfusion.flip %input : tensor<2x?x16xi1> flip_axis = 0 -> tensor<2x?x16xi1>
  return %result : tensor<2x?x16xi1>
}
