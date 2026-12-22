// RUN: bishengir-opt %s -propagate-reshape="for-regbased=true" -split-input-file | FileCheck %s --check-prefix=REGBASE

// A collapse that only drops unit dimensions must not be propagated into
// insert_slice on RegBase. The expanded source is rank-preserving in that case,
// so the handler would materialise an identity expand and recreate the very
// collapse it matched: the greedy driver then keeps reporting success without
// changing the IR and the pass never terminates (issue #527).

// REGBASE-LABEL: func.func @deinterleave_collapse_to_scalar_insert_slice(
// REGBASE: %[[DEINT:.*]] = hfusion.deinterleave %arg0 channel<0> : tensor<2xi32> -> tensor<1xi32>
// REGBASE: %[[COLLAPSED:.*]] = tensor.collapse_shape %[[DEINT]] [] : tensor<1xi32> into tensor<i32>
// REGBASE: %[[INSERTED:.*]] = tensor.insert_slice %[[COLLAPSED]] into %arg1[0] [1] [1] : tensor<i32> into tensor<2xi32>
// REGBASE: return %[[INSERTED]] : tensor<2xi32>
func.func @deinterleave_collapse_to_scalar_insert_slice(
    %src: tensor<2xi32>, %dest: tensor<2xi32>) -> tensor<2xi32> {
  %deinterleaved = hfusion.deinterleave %src channel<0> :
      tensor<2xi32> -> tensor<1xi32>
  %collapsed = tensor.collapse_shape %deinterleaved [] :
      tensor<1xi32> into tensor<i32>
  %inserted = tensor.insert_slice %collapsed into %dest[0] [1] [1] :
      tensor<i32> into tensor<2xi32>
  return %inserted : tensor<2xi32>
}
