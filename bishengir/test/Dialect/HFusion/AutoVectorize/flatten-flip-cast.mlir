// RUN: bishengir-opt %s --hfusion-flatten-ops="flatten-mode=tidy register-based=true" | FileCheck %s
// RUN: bishengir-opt %s --hfusion-flatten-ops="flatten-mode=tidy register-based=false" | FileCheck %s --check-prefix=MEM
// MEM-LABEL: @byte_aligned(
// MEM: hfusion.cast {{.*}} -> tensor<256xi8>

// CHECK-LABEL: @subbyte(
// CHECK: hfusion.compare {{.*}} -> tensor<13x13xi1>
// CHECK: hfusion.cast {{.*}} -> tensor<13x13xi8>
func.func private @subbyte(%src: tensor<13x13xi8>, %zero: i8, %mask: tensor<13x13xi1>, %dst: tensor<13x13xi8>) -> tensor<13x13xi8> {
  %cmp = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%src, %zero : tensor<13x13xi8>, i8) outs(%mask : tensor<13x13xi1>) -> tensor<13x13xi1>
  %bytes = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, hfusion.prevent_full_i1_collapse, round_mode = #hfusion.round_mode<rint>} ins(%cmp : tensor<13x13xi1>) outs(%dst : tensor<13x13xi8>) -> tensor<13x13xi8>
  return %bytes : tensor<13x13xi8>
}

// CHECK-LABEL: @byte_aligned(
// CHECK: hfusion.compare {{.*}} -> tensor<16x16xi1>
// CHECK: hfusion.cast {{.*}} -> tensor<16x16xi8>
func.func private @byte_aligned(%src: tensor<16x16xi8>, %zero: i8, %mask: tensor<16x16xi1>, %dst: tensor<16x16xi8>) -> tensor<16x16xi8> {
  %cmp = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%src, %zero : tensor<16x16xi8>, i8) outs(%mask : tensor<16x16xi1>) -> tensor<16x16xi1>
  %bytes = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, hfusion.prevent_full_i1_collapse, round_mode = #hfusion.round_mode<rint>} ins(%cmp : tensor<16x16xi1>) outs(%dst : tensor<16x16xi8>) -> tensor<16x16xi8>
  return %bytes : tensor<16x16xi8>
}

// CHECK-LABEL: @unmarked(
// CHECK: hfusion.compare {{.*}} -> tensor<169xi1>
// CHECK: hfusion.cast {{.*}} -> tensor<169xi8>
func.func private @unmarked(%src: tensor<13x13xi8>, %zero: i8, %mask: tensor<13x13xi1>, %dst: tensor<13x13xi8>) -> tensor<13x13xi8> {
  %cmp = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%src, %zero : tensor<13x13xi8>, i8) outs(%mask : tensor<13x13xi1>) -> tensor<13x13xi1>
  %bytes = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, round_mode = #hfusion.round_mode<rint>} ins(%cmp : tensor<13x13xi1>) outs(%dst : tensor<13x13xi8>) -> tensor<13x13xi8>
  return %bytes : tensor<13x13xi8>
}

// CHECK-LABEL: @signed(
// CHECK: hfusion.compare {{.*}} -> tensor<16x16xi1>
// CHECK: hfusion.cast {{.*}} -> tensor<16x16xi8>
func.func private @signed(%src: tensor<16x16xi8>, %zero: i8, %mask: tensor<16x16xi1>, %dst: tensor<16x16xi8>) -> tensor<16x16xi8> {
  %cmp = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%src, %zero : tensor<16x16xi8>, i8) outs(%mask : tensor<16x16xi1>) -> tensor<16x16xi1>
  %bytes = hfusion.cast {cast = #hfusion.type_fn<cast_signed>, hfusion.prevent_full_i1_collapse, round_mode = #hfusion.round_mode<rint>} ins(%cmp : tensor<16x16xi1>) outs(%dst : tensor<16x16xi8>) -> tensor<16x16xi8>
  return %bytes : tensor<16x16xi8>
}

// CHECK-LABEL: @outer(
// CHECK: hfusion.compare {{.*}} -> tensor<6x13xi1>
// CHECK: hfusion.cast {{.*}} -> tensor<6x13xi8>
func.func private @outer(%src: tensor<2x3x13xi8>, %zero: i8, %mask: tensor<2x3x13xi1>, %dst: tensor<2x3x13xi8>) -> tensor<2x3x13xi8> {
  %cmp = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%src, %zero : tensor<2x3x13xi8>, i8) outs(%mask : tensor<2x3x13xi1>) -> tensor<2x3x13xi1>
  %bytes = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, hfusion.prevent_full_i1_collapse, round_mode = #hfusion.round_mode<rint>} ins(%cmp : tensor<2x3x13xi1>) outs(%dst : tensor<2x3x13xi8>) -> tensor<2x3x13xi8>
  return %bytes : tensor<2x3x13xi8>
}

// CHECK-LABEL: @dynamic_rows(
// CHECK: hfusion.compare {{.*}} -> tensor<?x13xi1>
// CHECK: hfusion.cast {{.*}} -> tensor<?x13xi8>
func.func private @dynamic_rows(%src: tensor<?x13xi8>, %zero: i8, %mask: tensor<?x13xi1>, %dst: tensor<?x13xi8>) -> tensor<?x13xi8> {
  %cmp = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%src, %zero : tensor<?x13xi8>, i8) outs(%mask : tensor<?x13xi1>) -> tensor<?x13xi1>
  %bytes = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, hfusion.prevent_full_i1_collapse, round_mode = #hfusion.round_mode<rint>} ins(%cmp : tensor<?x13xi1>) outs(%dst : tensor<?x13xi8>) -> tensor<?x13xi8>
  return %bytes : tensor<?x13xi8>
}

// CHECK-LABEL: @dynamic_cols(
// CHECK: hfusion.compare {{.*}} -> tensor<13x?xi1>
// CHECK: hfusion.cast {{.*}} -> tensor<13x?xi8>
func.func private @dynamic_cols(%src: tensor<13x?xi8>, %zero: i8, %mask: tensor<13x?xi1>, %dst: tensor<13x?xi8>) -> tensor<13x?xi8> {
  %cmp = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%src, %zero : tensor<13x?xi8>, i8) outs(%mask : tensor<13x?xi1>) -> tensor<13x?xi1>
  %bytes = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, hfusion.prevent_full_i1_collapse, round_mode = #hfusion.round_mode<rint>} ins(%cmp : tensor<13x?xi1>) outs(%dst : tensor<13x?xi8>) -> tensor<13x?xi8>
  return %bytes : tensor<13x?xi8>
}

// CHECK-LABEL: @dynamic_both(
// CHECK: hfusion.compare {{.*}} -> tensor<?x?xi1>
// CHECK: hfusion.cast {{.*}} -> tensor<?x?xi8>
func.func private @dynamic_both(%src: tensor<?x?xi8>, %zero: i8, %mask: tensor<?x?xi1>, %dst: tensor<?x?xi8>) -> tensor<?x?xi8> {
  %cmp = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%src, %zero : tensor<?x?xi8>, i8) outs(%mask : tensor<?x?xi1>) -> tensor<?x?xi1>
  %bytes = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, hfusion.prevent_full_i1_collapse, round_mode = #hfusion.round_mode<rint>} ins(%cmp : tensor<?x?xi1>) outs(%dst : tensor<?x?xi8>) -> tensor<?x?xi8>
  return %bytes : tensor<?x?xi8>
}

// CHECK-LABEL: @other_width(
// CHECK: hfusion.compare {{.*}} -> tensor<16x16xi1>
// CHECK: hfusion.cast {{.*}} -> tensor<16x16xi16>
func.func private @other_width(%src: tensor<16x16xi16>, %zero: i16, %mask: tensor<16x16xi1>, %dst: tensor<16x16xi16>) -> tensor<16x16xi16> {
  %cmp = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%src, %zero : tensor<16x16xi16>, i16) outs(%mask : tensor<16x16xi1>) -> tensor<16x16xi1>
  %bytes = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, hfusion.prevent_full_i1_collapse, round_mode = #hfusion.round_mode<rint>} ins(%cmp : tensor<16x16xi1>) outs(%dst : tensor<16x16xi16>) -> tensor<16x16xi16>
  return %bytes : tensor<16x16xi16>
}

// CHECK-LABEL: @marked_and_returned(
// CHECK: hfusion.compare {{.*}} -> tensor<2x3x13xi1>
// CHECK: hfusion.cast {{.*}} -> tensor<2x3x13xi8>
func.func private @marked_and_returned(%src: tensor<2x3x13xi8>, %zero: i8, %mask: tensor<2x3x13xi1>, %dst: tensor<2x3x13xi8>) -> (tensor<2x3x13xi1>, tensor<2x3x13xi8>) {
  %cmp = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%src, %zero : tensor<2x3x13xi8>, i8) outs(%mask : tensor<2x3x13xi1>) -> tensor<2x3x13xi1>
  %bytes = hfusion.cast {cast = #hfusion.type_fn<cast_unsigned>, hfusion.prevent_full_i1_collapse, round_mode = #hfusion.round_mode<rint>} ins(%cmp : tensor<2x3x13xi1>) outs(%dst : tensor<2x3x13xi8>) -> tensor<2x3x13xi8>
  return %cmp, %bytes : tensor<2x3x13xi1>, tensor<2x3x13xi8>
}

// CHECK-LABEL: @return_i1_directly(
// CHECK: hfusion.compare {{.*}} -> tensor<13x13xi1>
// CHECK-NEXT: return {{.*}} : tensor<13x13xi1>
func.func private @return_i1_directly(%src: tensor<13x13xi8>, %zero: i8, %mask: tensor<13x13xi1>) -> tensor<13x13xi1> {
  %cmp = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%src, %zero : tensor<13x13xi8>, i8) outs(%mask : tensor<13x13xi1>) -> tensor<13x13xi1>
  return %cmp : tensor<13x13xi1>
}

// CHECK-LABEL: @return_aligned_i1_directly(
// CHECK: hfusion.compare {{.*}} -> tensor<256xi1>
// CHECK: tensor.expand_shape {{.*}} into tensor<16x16xi1>
func.func private @return_aligned_i1_directly(%src: tensor<16x16xi8>, %zero: i8, %mask: tensor<16x16xi1>) -> tensor<16x16xi1> {
  %cmp = hfusion.compare {compare_fn = #hfusion.compare_fn<vne>} ins(%src, %zero : tensor<16x16xi8>, i8) outs(%mask : tensor<16x16xi1>) -> tensor<16x16xi1>
  return %cmp : tensor<16x16xi1>
}
