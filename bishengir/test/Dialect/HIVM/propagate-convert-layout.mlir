// RUN: bishengir-opt --hivm-propagate-convert-layout="allow-agnostic-ops=true enable-elementwise-propagate=true" --canonicalize -split-input-file %s | FileCheck %s

// CHECK-LABEL:   func.func @propagate_up_from_for_result(
// CHECK-SAME:                                            %[[VAL_0:.*]]: tensor<16x16xf16>,
// CHECK:           %[[CONVERT_LAYOUT:.*]] = hivm.hir.convert_layout %[[VAL_0]] output_shape [1, 1, 16, 16]
// CHECK-SAME:      (tensor<16x16xf16>) -> tensor<1x1x16x16xf16>
// CHECK:           %[[FOR_RETURN:.*]] = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[ITER_ARG:.*]] = %[[CONVERT_LAYOUT]]) -> (tensor<1x1x16x16xf16>) {
// CHECK:             %[[VAL_9:.*]] = hivm.hir.vexp ins(%[[ITER_ARG]] : tensor<1x1x16x16xf16>)
// CHECK:             scf.yield %[[VAL_9]] : tensor<1x1x16x16xf16>
// CHECK:           }
// CHECK:           return %[[FOR_RETURN]] : tensor<1x1x16x16xf16>
func.func @propagate_up_from_for_result(
  %init: tensor<16x16xf16>, %lb: index, %ub: index, %step: index
) -> tensor<1x1x16x16xf16> {
  %r = scf.for %iv = %lb to %ub step %step
      iter_args(%arg = %init) -> (tensor<16x16xf16>) {
    %tmp = tensor.empty() : tensor<16x16xf16>
    %mid = hivm.hir.vexp ins(%arg : tensor<16x16xf16>) outs(%tmp : tensor<16x16xf16>) -> tensor<16x16xf16>
    scf.yield %mid : tensor<16x16xf16>
  }

  %r_up = hivm.hir.convert_layout %r output_shape [1, 1, 16, 16]
    {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
     srcLayout = #hivm.data_layout<ND>}
    : (tensor<16x16xf16>) -> tensor<1x1x16x16xf16>

  return %r_up : tensor<1x1x16x16xf16>
}

// -----

// CHECK-LABEL:   func.func @propagate_down_from_for_init(
// CHECK:           %[[VAL_4:.*]] = scf.for
// CHECK-SAME:      -> (tensor<1x1x16x16xf16>) {
// CHECK:           %[[VAL_8:.*]] = hivm.hir.vexp
// CHECK-SAME:      -> tensor<1x1x16x16xf16>
// CHECK:           scf.yield %[[VAL_8]] : tensor<1x1x16x16xf16>
// CHECK:           %[[VAL_9:.*]] = hivm.hir.convert_layout %[[VAL_4]]
// CHECK-SAME:      output_shape [16, 16]
// CHECK:           return %[[VAL_9]] : tensor<16x16xf16>

func.func @propagate_down_from_for_init(
  %init_up: tensor<1x1x16x16xf16>, %lb: index, %ub: index, %step: index
) -> tensor<16x16xf16> {
  %init_down = hivm.hir.convert_layout %init_up output_shape [16, 16]
    {dstLayout = #hivm.data_layout<ND>,
     srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
    : (tensor<1x1x16x16xf16>) -> tensor<16x16xf16>

  %r = scf.for %iv = %lb to %ub step %step
      iter_args(%arg = %init_down) -> (tensor<16x16xf16>) {
    %tmp = tensor.empty() : tensor<16x16xf16>
    %mid = hivm.hir.vexp ins(%arg : tensor<16x16xf16>) outs(%tmp : tensor<16x16xf16>) -> tensor<16x16xf16>
    scf.yield %mid : tensor<16x16xf16>
  }

  return %r : tensor<16x16xf16>
}

// -----

// CHECK-LABEL: func.func @propagate_up_from_for_body_iter_arg(
// CHECK:      hivm.hir.convert_layout %{{.*}} output_shape [1, 1, 16, 16]
// CHECK:      %[[VAL_5:.*]] = scf.for %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (tensor<1x1x16x16xf16>)
// CHECK:      %[[VAL_9:.*]] = hivm.hir.vexp ins(%{{.*}} : tensor<1x1x16x16xf16>)
// CHECK:      scf.yield %[[VAL_9]] : tensor<1x1x16x16xf16>
// CHECK:      %[[VAL_10:.*]] = hivm.hir.convert_layout %[[VAL_5]] output_shape [16, 16]
// CHECK:      return %[[VAL_10]] : tensor<16x16xf16>

func.func @propagate_up_from_for_body_iter_arg(
  %init: tensor<16x16xf16>, %lb: index, %ub: index, %step: index
) -> tensor<16x16xf16> {
  %r = scf.for %iv = %lb to %ub step %step
      iter_args(%arg = %init) -> (tensor<16x16xf16>) {
    %up = hivm.hir.convert_layout %arg output_shape [1, 1, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<16x16xf16>) -> tensor<1x1x16x16xf16>

    %tmp0 = tensor.empty() : tensor<1x1x16x16xf16>
    %mid_up = hivm.hir.vexp ins(%up : tensor<1x1x16x16xf16>) outs(%tmp0 : tensor<1x1x16x16xf16>) -> tensor<1x1x16x16xf16>

    %down = hivm.hir.convert_layout %mid_up output_shape [16, 16]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<1x1x16x16xf16>) -> tensor<16x16xf16>

    scf.yield %down : tensor<16x16xf16>
  }
  return %r : tensor<16x16xf16>
}

// -----

// CHECK-LABEL: func.func @propagate_down_from_for_yield(
// CHECK:      hivm.hir.convert_layout %{{.*}} output_shape [1, 1, 16, 16]
// CHECK:      %[[VAL_5:.*]] = scf.for %{{.*}} iter_args(%{{.*}} = %{{.*}}) -> (tensor<1x1x16x16xf16>)
// CHECK:      tensor.expand_shape %{{.*}} {{.*}} output_shape [1, 1, 16, 16]
// CHECK:      %[[VAL_11:.*]] = hivm.hir.vexp ins(%{{.*}} : tensor<1x1x16x16xf16>)
// CHECK:      scf.yield %[[VAL_11]] : tensor<1x1x16x16xf16>
// CHECK:      %[[VAL_12:.*]] = hivm.hir.convert_layout %[[VAL_5]] output_shape [16, 16]
// CHECK:      return %{{.*}} : tensor<16x16xf16>
func.func @propagate_down_from_for_yield(
  %init: tensor<16x16xf16>, %lb: index, %ub: index, %step: index
) -> tensor<16x16xf16> {
  %r = scf.for %iv = %lb to %ub step %step
      iter_args(%arg = %init) -> (tensor<16x16xf16>) {

    %arg2 = tensor.expand_shape %arg [[0, 1, 2], [3]] output_shape [1, 1, 16, 16]
        : tensor<16x16xf16> into tensor<1x1x16x16xf16>

    %tmp = tensor.empty() : tensor<1x1x16x16xf16>
    %mid = hivm.hir.vexp ins(%arg2 : tensor<1x1x16x16xf16>) outs(%tmp : tensor<1x1x16x16xf16>) -> tensor<1x1x16x16xf16>

    %down = hivm.hir.convert_layout %mid output_shape [16, 16]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<1x1x16x16xf16>) -> tensor<16x16xf16>

    scf.yield %down : tensor<16x16xf16>
  }

  return %r : tensor<16x16xf16>
}

// -----

// Preserve a yielded conversion for its side users while propagating the
// loop-carried value in the source layout.
// CHECK-LABEL: func.func @propagate_multi_use_for_yield(
// CHECK:         %[[INIT_UP:.*]] = hivm.hir.convert_layout %{{[^ ]+}}
// CHECK-SAME:      -> tensor<1x1x16x16xf16>
// CHECK:         %[[R:.*]]:2 = scf.for
// CHECK-SAME:      iter_args(%{{.*}} = %[[INIT_UP]]
// CHECK-SAME:      -> (tensor<1x1x16x16xf16>, f16)
// CHECK:           %[[EXPANDED:.*]] = tensor.expand_shape
// CHECK:           %[[SIDE_DOWN:.*]] = hivm.hir.convert_layout %[[EXPANDED]]
// CHECK-SAME:        -> tensor<16x16xf16>
// CHECK:           %[[ELEM:.*]] = tensor.extract %[[SIDE_DOWN]]
// CHECK:           scf.yield %[[EXPANDED]], %[[ELEM]] : tensor<1x1x16x16xf16>, f16
// CHECK:         %[[RESULT_DOWN:.*]] = hivm.hir.convert_layout %[[R]]#0
// CHECK-SAME:      -> tensor<16x16xf16>
// CHECK:         return %[[RESULT_DOWN]], %[[R]]#1
func.func @propagate_multi_use_for_yield(
  %init: tensor<16x16xf16>, %init_elem: f16,
  %lb: index, %ub: index, %step: index
) -> (tensor<16x16xf16>, f16) {
  %c0 = arith.constant 0 : index
  %r:2 = scf.for %iv = %lb to %ub step %step
      iter_args(%arg = %init, %elem = %init_elem)
      -> (tensor<16x16xf16>, f16) {
    %arg2 = tensor.expand_shape %arg [[0, 1, 2], [3]]
        output_shape [1, 1, 16, 16]
        : tensor<16x16xf16> into tensor<1x1x16x16xf16>
    %down = hivm.hir.convert_layout %arg2 output_shape [16, 16]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<1x1x16x16xf16>) -> tensor<16x16xf16>
    %next_elem = tensor.extract %down[%c0, %c0] : tensor<16x16xf16>
    scf.yield %down, %next_elem : tensor<16x16xf16>, f16
  }
  return %r#0, %r#1 : tensor<16x16xf16>, f16
}

// -----

// CHECK-LABEL: func.func @propagate_down_from_if_yields(
// CHECK-SAME: %[[C:.*]]: i1
// CHECK:      %[[IFR:.*]] = scf.if %[[C]] -> (tensor<1x1x16x16xf16>)
// CHECK:        %{{.*}} = hivm.hir.vexp ins(%{{.*}} : tensor<1x1x16x16xf16>)
// CHECK:        scf.yield %{{.*}} : tensor<1x1x16x16xf16>
// CHECK:      } else {
// CHECK:        %{{.*}} = hivm.hir.vabs ins(%{{.*}} : tensor<1x1x16x16xf16>)
// CHECK:        scf.yield %{{.*}} : tensor<1x1x16x16xf16>
// CHECK:      }
// CHECK:      %[[DOWN:.*]] = hivm.hir.convert_layout %[[IFR]] output_shape [16, 16]
// CHECK:      return %[[DOWN]] : tensor<16x16xf16>
func.func @propagate_down_from_if_yields(
    %cond: i1,
    %a_fr: tensor<1x1x16x16xf16>,
    %b_fr: tensor<1x1x16x16xf16>) -> tensor<16x16xf16> {
  %r = scf.if %cond -> (tensor<16x16xf16>) {
    %a_nd = hivm.hir.convert_layout %a_fr output_shape [16, 16]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<1x1x16x16xf16>) -> tensor<16x16xf16>

    %tmp = tensor.empty() : tensor<16x16xf16>
    %vexp_a = hivm.hir.vexp ins(%a_nd : tensor<16x16xf16>) outs(%tmp : tensor<16x16xf16>) -> tensor<16x16xf16>

    scf.yield %vexp_a : tensor<16x16xf16>
  } else {
    %b_nd = hivm.hir.convert_layout %b_fr output_shape [16, 16]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<1x1x16x16xf16>) -> tensor<16x16xf16>
    %tmp_b = tensor.empty() : tensor<16x16xf16>
    %vexp_b = hivm.hir.vabs ins(%b_nd : tensor<16x16xf16>) outs(%tmp_b : tensor<16x16xf16>) -> tensor<16x16xf16>

    scf.yield %vexp_b : tensor<16x16xf16>
  }
  return %r : tensor<16x16xf16>
}

// -----

// CHECK-LABEL: func.func @propagate_up_from_if_result_with_raw_user(
// CHECK-SAME: %[[C:.*]]: i1
// CHECK:      %{{.*}} = hivm.hir.convert_layout %{{.*}} output_shape [1, 1, 16, 16]
// CHECK:      %{{.*}} = hivm.hir.convert_layout %{{.*}} output_shape [1, 1, 16, 16]
// CHECK:      %[[IFR:.*]] = scf.if %[[C]] -> (tensor<1x1x16x16xf16>)
// CHECK:        %{{.*}} = hivm.hir.vexp ins(%{{.*}} : tensor<1x1x16x16xf16>)
// CHECK:        scf.yield %{{.*}} : tensor<1x1x16x16xf16>
// CHECK:      } else {
// CHECK:        %{{.*}} = hivm.hir.vabs ins(%{{.*}} : tensor<1x1x16x16xf16>)
// CHECK:        scf.yield %{{.*}} : tensor<1x1x16x16xf16>
// CHECK:      }
// CHECK:      %{{.*}} = hivm.hir.vexp ins(%[[IFR]] : tensor<1x1x16x16xf16>)
// CHECK:      %[[RAW:.*]] = hivm.hir.convert_layout %{{.*}} output_shape [16, 16]
// CHECK:      return %[[RAW]], %[[IFR]] : tensor<16x16xf16>, tensor<1x1x16x16xf16>
func.func @propagate_up_from_if_result_with_raw_user(
    %cond: i1,
    %a: tensor<16x16xf16>,
    %b: tensor<16x16xf16>) -> (tensor<16x16xf16>, tensor<1x1x16x16xf16>) {
  %tmp = tensor.empty() : tensor<16x16xf16>

  %r = scf.if %cond -> (tensor<16x16xf16>) {
    %modified_a = hivm.hir.vexp ins(%a : tensor<16x16xf16>) outs(%tmp : tensor<16x16xf16>) -> tensor<16x16xf16>
    scf.yield %modified_a : tensor<16x16xf16>
  } else {

    %modified_b = hivm.hir.vabs ins(%b : tensor<16x16xf16>) outs(%tmp : tensor<16x16xf16>) -> tensor<16x16xf16>
    scf.yield %modified_b : tensor<16x16xf16>
  }

  %r_up = hivm.hir.convert_layout %r output_shape [1, 1, 16, 16]
    {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
     srcLayout = #hivm.data_layout<ND>}
    : (tensor<16x16xf16>) -> tensor<1x1x16x16xf16>

  %raw_user = hivm.hir.vexp ins(%r : tensor<16x16xf16>) outs(%tmp : tensor<16x16xf16>) -> tensor<16x16xf16>

  return %raw_user, %r_up : tensor<16x16xf16>, tensor<1x1x16x16xf16>
}

// -----

// CHECK-LABEL: func.func @propagate_up_from_while_result_with_raw_user(
// CHECK-SAME: %{{.*}}: tensor<16x16xf16>, %{{.*}}: i1
// CHECK:      %[[UP:.*]] = hivm.hir.convert_layout %{{.*}} output_shape [1, 1, 16, 16]
// CHECK:      %[[W:.*]] = scf.while (%[[S:.*]] = %[[UP]]) : (tensor<1x1x16x16xf16>) -> {{.*}}
// CHECK:        scf.condition(%{{.*}}) %[[S]] : tensor<1x1x16x16xf16>
// CHECK:      } do {
// CHECK:      ^bb0(%[[A:.*]]: tensor<1x1x16x16xf16>):
// CHECK:        %{{.*}} = hivm.hir.vexp ins(%[[A]] : tensor<1x1x16x16xf16>)
// CHECK:        scf.yield %{{.*}} : tensor<1x1x16x16xf16>
// CHECK:      }
// CHECK:      %{{.*}} = hivm.hir.vabs ins(%[[W]] : tensor<1x1x16x16xf16>)
// CHECK:      %[[RAW:.*]] = hivm.hir.convert_layout %{{.*}} output_shape [16, 16]
// CHECK:      return %[[RAW]], %[[W]] : tensor<16x16xf16>, tensor<1x1x16x16xf16>
func.func @propagate_up_from_while_result_with_raw_user(
  %init: tensor<16x16xf16>, %cond: i1
) -> (tensor<16x16xf16>, tensor<1x1x16x16xf16>) {
  %w = scf.while (%s = %init) : (tensor<16x16xf16>) -> (tensor<16x16xf16>) {
    scf.condition(%cond) %s : tensor<16x16xf16>
  } do {
  ^bb0(%arg: tensor<16x16xf16>):
    %tmp = tensor.empty() : tensor<16x16xf16>
    %mid = hivm.hir.vexp ins(%arg : tensor<16x16xf16>) outs(%tmp : tensor<16x16xf16>) -> tensor<16x16xf16>
    scf.yield %mid : tensor<16x16xf16>
  }

  %w_up = hivm.hir.convert_layout %w output_shape [1, 1, 16, 16]
    {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
     srcLayout = #hivm.data_layout<ND>}
    : (tensor<16x16xf16>) -> tensor<1x1x16x16xf16>

  %tmp2 = tensor.empty() : tensor<16x16xf16>
  %raw_user = hivm.hir.vabs ins(%w : tensor<16x16xf16>) outs(%tmp2 : tensor<16x16xf16>) -> tensor<16x16xf16>

  return %raw_user, %w_up : tensor<16x16xf16>, tensor<1x1x16x16xf16>
}

// -----

// CHECK-LABEL: func.func @propagate_up_through_scalar_vbrc(
// CHECK-SAME:      %[[SCALAR:.*]]: bf16
// CHECK:           %[[EMPTY:.*]] = tensor.empty() : tensor<8x8x16x16xbf16>
// CHECK:           %[[VBRC:.*]] = hivm.hir.vbrc ins(%[[SCALAR]] : bf16) outs(%[[EMPTY]] : tensor<8x8x16x16xbf16>) -> tensor<8x8x16x16xbf16>
// CHECK:           return %[[VBRC]] : tensor<8x8x16x16xbf16>
func.func @propagate_up_through_scalar_vbrc(%cst: bf16) -> tensor<8x8x16x16xbf16> {
  %empty = tensor.empty() : tensor<128x128xbf16>
  %brc = hivm.hir.vbrc ins(%cst : bf16) outs(%empty : tensor<128x128xbf16>)
      -> tensor<128x128xbf16>
  %fractal = hivm.hir.convert_layout %brc output_shape [8, 8, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<128x128xbf16>) -> tensor<8x8x16x16xbf16>
  return %fractal : tensor<8x8x16x16xbf16>
}

// -----

// CHECK-LABEL: func.func @propagate_up_through_insert_slice(
// CHECK-SAME:      %[[DEST:.*]]: tensor<128x128xbf16>, %[[SRC:.*]]: tensor<32x128xbf16>
// CHECK:           %[[DEST_FR:.*]] = hivm.hir.convert_layout %[[DEST]] output_shape [8, 8, 16, 16]
// CHECK-SAME:      (tensor<128x128xbf16>) -> tensor<8x8x16x16xbf16>
// CHECK:           %[[SRC_FR:.*]] = hivm.hir.convert_layout %[[SRC]] output_shape [8, 2, 16, 16]
// CHECK-SAME:      (tensor<32x128xbf16>) -> tensor<8x2x16x16xbf16>
// CHECK:           %[[INSERTED:.*]] = tensor.insert_slice %[[SRC_FR]] into %[[DEST_FR]][0, 2, 0, 0] [8, 2, 16, 16] [1, 1, 1, 1]
// CHECK:           return %[[INSERTED]] : tensor<8x8x16x16xbf16>
func.func @propagate_up_through_insert_slice(
    %dest: tensor<128x128xbf16>, %source: tensor<32x128xbf16>
) -> tensor<8x8x16x16xbf16> {
  %inserted = tensor.insert_slice %source into %dest[32, 0] [32, 128] [1, 1]
      : tensor<32x128xbf16> into tensor<128x128xbf16>
  %fractal = hivm.hir.convert_layout %inserted output_shape [8, 8, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<128x128xbf16>) -> tensor<8x8x16x16xbf16>
  return %fractal : tensor<8x8x16x16xbf16>
}

// -----

// CHECK-LABEL: func.func @propagate_insert_slice_both_offsets_nonzero(
// CHECK-SAME:      %[[DEST:.*]]: tensor<128x128xbf16>, %[[SRC:.*]]: tensor<32x64xbf16>
// CHECK:           %[[DEST_FR:.*]] = hivm.hir.convert_layout %[[DEST]] output_shape [8, 8, 16, 16]
// CHECK-SAME:      (tensor<128x128xbf16>) -> tensor<8x8x16x16xbf16>
// CHECK:           %[[SRC_FR:.*]] = hivm.hir.convert_layout %[[SRC]] output_shape [4, 2, 16, 16]
// CHECK-SAME:      (tensor<32x64xbf16>) -> tensor<4x2x16x16xbf16>
// CHECK:           %[[INSERTED:.*]] = tensor.insert_slice %[[SRC_FR]] into %[[DEST_FR]][1, 2, 0, 0] [4, 2, 16, 16] [1, 1, 1, 1]
// CHECK:           return %[[INSERTED]] : tensor<8x8x16x16xbf16>
func.func @propagate_insert_slice_both_offsets_nonzero(
    %dest: tensor<128x128xbf16>, %source: tensor<32x64xbf16>
) -> tensor<8x8x16x16xbf16> {
  %inserted = tensor.insert_slice %source into %dest[32, 16] [32, 64] [1, 1]
      : tensor<32x64xbf16> into tensor<128x128xbf16>
  %fractal = hivm.hir.convert_layout %inserted output_shape [8, 8, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<128x128xbf16>) -> tensor<8x8x16x16xbf16>
  return %fractal : tensor<8x8x16x16xbf16>
}

// -----

// CHECK-LABEL: func.func @propagate_rank_three_insert_slice(
// CHECK-SAME:      %[[DEST:.*]]: tensor<4x128x128xbf16>, %[[SRC:.*]]: tensor<2x32x64xbf16>
// CHECK:           %[[DEST_FR:.*]] = hivm.hir.convert_layout %[[DEST]] output_shape [4, 8, 8, 16, 16]
// CHECK-SAME:      (tensor<4x128x128xbf16>) -> tensor<4x8x8x16x16xbf16>
// CHECK:           %[[SRC_FR:.*]] = hivm.hir.convert_layout %[[SRC]] output_shape [2, 4, 2, 16, 16]
// CHECK-SAME:      (tensor<2x32x64xbf16>) -> tensor<2x4x2x16x16xbf16>
// CHECK:           %[[INSERTED:.*]] = tensor.insert_slice %[[SRC_FR]] into %[[DEST_FR]][1, 1, 2, 0, 0] [2, 4, 2, 16, 16] [1, 1, 1, 1, 1]
// CHECK:           return %[[INSERTED]] : tensor<4x8x8x16x16xbf16>
func.func @propagate_rank_three_insert_slice(
    %dest: tensor<4x128x128xbf16>, %source: tensor<2x32x64xbf16>
) -> tensor<4x8x8x16x16xbf16> {
  %inserted = tensor.insert_slice %source into %dest[1, 32, 16] [2, 32, 64] [1, 1, 1]
      : tensor<2x32x64xbf16> into tensor<4x128x128xbf16>
  %fractal = hivm.hir.convert_layout %inserted output_shape [4, 8, 8, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<4x128x128xbf16>) -> tensor<4x8x8x16x16xbf16>
  return %fractal : tensor<4x8x8x16x16xbf16>
}

// -----

// An unaligned offset cannot be represented by one fractal insert_slice. For
// example, converting offset 1 to [0, 0, 1, 0] and inserting a complete 16-row
// inner tile would exceed that dimension.
// CHECK-LABEL: func.func @do_not_propagate_insert_slice_unaligned_offset(
// CHECK:           %[[INSERTED:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[1, 0] [32, 128] [1, 1]
// CHECK:           %[[FRACTAL:.*]] = hivm.hir.convert_layout %[[INSERTED]] output_shape [8, 8, 16, 16]
// CHECK:           return %[[FRACTAL]] : tensor<8x8x16x16xbf16>
func.func @do_not_propagate_insert_slice_unaligned_offset(
    %dest: tensor<128x128xbf16>, %source: tensor<32x128xbf16>
) -> tensor<8x8x16x16xbf16> {
  %inserted = tensor.insert_slice %source into %dest[1, 0] [32, 128] [1, 1]
      : tensor<32x128xbf16> into tensor<128x128xbf16>
  %fractal = hivm.hir.convert_layout %inserted output_shape [8, 8, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<128x128xbf16>) -> tensor<8x8x16x16xbf16>
  return %fractal : tensor<8x8x16x16xbf16>
}

// -----

// CHECK-LABEL: func.func @do_not_propagate_insert_slice_unaligned_nonzero_column_offset(
// CHECK:           %[[INSERTED:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[32, 1] [32, 64] [1, 1]
// CHECK:           %[[FRACTAL:.*]] = hivm.hir.convert_layout %[[INSERTED]] output_shape [8, 8, 16, 16]
// CHECK:           return %[[FRACTAL]] : tensor<8x8x16x16xbf16>
func.func @do_not_propagate_insert_slice_unaligned_nonzero_column_offset(
    %dest: tensor<128x128xbf16>, %source: tensor<32x64xbf16>
) -> tensor<8x8x16x16xbf16> {
  %inserted = tensor.insert_slice %source into %dest[32, 1] [32, 64] [1, 1]
      : tensor<32x64xbf16> into tensor<128x128xbf16>
  %fractal = hivm.hir.convert_layout %inserted output_shape [8, 8, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<128x128xbf16>) -> tensor<8x8x16x16xbf16>
  return %fractal : tensor<8x8x16x16xbf16>
}

// -----

// Rounding an interior slice size up to a complete tile would overwrite values
// in the destination which are outside the original ND slice.
// CHECK-LABEL: func.func @do_not_propagate_insert_slice_unaligned_size(
// CHECK:           %[[INSERTED:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[32, 0] [17, 128] [1, 1]
// CHECK:           %[[FRACTAL:.*]] = hivm.hir.convert_layout %[[INSERTED]] output_shape [8, 8, 16, 16]
// CHECK:           return %[[FRACTAL]] : tensor<8x8x16x16xbf16>
func.func @do_not_propagate_insert_slice_unaligned_size(
    %dest: tensor<128x128xbf16>, %source: tensor<17x128xbf16>
) -> tensor<8x8x16x16xbf16> {
  %inserted = tensor.insert_slice %source into %dest[32, 0] [17, 128] [1, 1]
      : tensor<17x128xbf16> into tensor<128x128xbf16>
  %fractal = hivm.hir.convert_layout %inserted output_shape [8, 8, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<128x128xbf16>) -> tensor<8x8x16x16xbf16>
  return %fractal : tensor<8x8x16x16xbf16>
}

// -----

// Unproven dynamic offsets cannot be assumed tile-aligned.
// CHECK-LABEL: func.func @do_not_propagate_insert_slice_dynamic_offset(
// CHECK-SAME:      %[[OFFSET:.*]]: index
// CHECK:           %[[INSERTED:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[%[[OFFSET]], 0] [32, 128] [1, 1]
// CHECK:           %[[FRACTAL:.*]] = hivm.hir.convert_layout %[[INSERTED]] output_shape [8, 8, 16, 16]
// CHECK:           return %[[FRACTAL]] : tensor<8x8x16x16xbf16>
func.func @do_not_propagate_insert_slice_dynamic_offset(
    %offset: index, %dest: tensor<128x128xbf16>,
    %source: tensor<32x128xbf16>
) -> tensor<8x8x16x16xbf16> {
  %inserted = tensor.insert_slice %source into %dest[%offset, 0] [32, 128] [1, 1]
      : tensor<32x128xbf16> into tensor<128x128xbf16>
  %fractal = hivm.hir.convert_layout %inserted output_shape [8, 8, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<128x128xbf16>) -> tensor<8x8x16x16xbf16>
  return %fractal : tensor<8x8x16x16xbf16>
}

// -----

// A rank-reduced source cannot independently be converted with the same
// rank-two ND-to-fractal layout conversion.
// CHECK-LABEL: func.func @do_not_propagate_rank_reduced_insert_slice(
// CHECK:           %[[INSERTED:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[0, 0] [1, 128] [1, 1]
// CHECK:           %[[FRACTAL:.*]] = hivm.hir.convert_layout %[[INSERTED]] output_shape [8, 8, 16, 16]
// CHECK:           return %[[FRACTAL]] : tensor<8x8x16x16xbf16>
func.func @do_not_propagate_rank_reduced_insert_slice(
    %dest: tensor<128x128xbf16>, %source: tensor<128xbf16>
) -> tensor<8x8x16x16xbf16> {
  %inserted = tensor.insert_slice %source into %dest[0, 0] [1, 128] [1, 1]
      : tensor<128xbf16> into tensor<128x128xbf16>
  %fractal = hivm.hir.convert_layout %inserted output_shape [8, 8, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<128x128xbf16>) -> tensor<8x8x16x16xbf16>
  return %fractal : tensor<8x8x16x16xbf16>
}

// -----

// Non-unit strides are not supported by the fractal rewrite.
// CHECK-LABEL: func.func @do_not_propagate_insert_slice_non_unit_stride(
// CHECK:           %[[INSERTED:.*]] = tensor.insert_slice %{{.*}} into %{{.*}}[0, 0] [32, 64] [1, 2]
// CHECK:           %[[FRACTAL:.*]] = hivm.hir.convert_layout %[[INSERTED]] output_shape [8, 8, 16, 16]
// CHECK:           return %[[FRACTAL]] : tensor<8x8x16x16xbf16>
func.func @do_not_propagate_insert_slice_non_unit_stride(
    %dest: tensor<128x128xbf16>, %source: tensor<32x64xbf16>
) -> tensor<8x8x16x16xbf16> {
  %inserted = tensor.insert_slice %source into %dest[0, 0] [32, 64] [1, 2]
      : tensor<32x64xbf16> into tensor<128x128xbf16>
  %fractal = hivm.hir.convert_layout %inserted output_shape [8, 8, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<128x128xbf16>) -> tensor<8x8x16x16xbf16>
  return %fractal : tensor<8x8x16x16xbf16>
}

// -----

// CHECK-LABEL: func.func @propagate_down_through_insert_slice(
// CHECK-SAME:      %[[DEST_FR:.*]]: tensor<8x8x16x16xbf16>, %[[SRC:.*]]: tensor<32x128xbf16>
// CHECK:           %[[SRC_FR:.*]] = hivm.hir.convert_layout %[[SRC]] output_shape [8, 2, 16, 16]
// CHECK-SAME:      (tensor<32x128xbf16>) -> tensor<8x2x16x16xbf16>
// CHECK:           %[[INSERTED:.*]] = tensor.insert_slice %[[SRC_FR]] into %[[DEST_FR]][0, 2, 0, 0] [8, 2, 16, 16] [1, 1, 1, 1]
// CHECK:           %[[DOWN:.*]] = hivm.hir.convert_layout %[[INSERTED]] output_shape [128, 128]
// CHECK-SAME:      (tensor<8x8x16x16xbf16>) -> tensor<128x128xbf16>
// CHECK:           return %[[DOWN]] : tensor<128x128xbf16>
func.func @propagate_down_through_insert_slice(
    %dest_fr: tensor<8x8x16x16xbf16>, %source: tensor<32x128xbf16>
) -> tensor<128x128xbf16> {
  %dest = hivm.hir.convert_layout %dest_fr output_shape [128, 128]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<8x8x16x16xbf16>) -> tensor<128x128xbf16>
  %inserted = tensor.insert_slice %source into %dest[32, 0] [32, 128] [1, 1]
      : tensor<32x128xbf16> into tensor<128x128xbf16>
  return %inserted : tensor<128x128xbf16>
}

// -----

// A loop-carried offset `iv * 32` is a multiple of the 16-row fractal tile,
// so the down-conversion on the insert_slice dest can pass through the user.
// CHECK-LABEL: func.func @propagate_down_through_insert_slice_dynamic_aligned_offset(
// CHECK-SAME:      %[[DEST_FR:.*]]: tensor<16x8x16x8xbf16>, %[[SRC:.*]]: tensor<32x128xbf16>, %[[IV:.*]]: index
// CHECK:           %[[SRC_FR:.*]] = hivm.hir.convert_layout %[[SRC]] output_shape [16, 2, 16, 8]
// CHECK-SAME:      (tensor<32x128xbf16>) -> tensor<16x2x16x8xbf16>
// CHECK:           %[[INSERTED:.*]] = tensor.insert_slice %[[SRC_FR]] into %[[DEST_FR]][0, %{{.*}}, 0, 0] [16, 2, 16, 8] [1, 1, 1, 1]
// CHECK:           %[[DOWN:.*]] = hivm.hir.convert_layout %[[INSERTED]] output_shape [128, 128]
// CHECK-SAME:      (tensor<16x8x16x8xbf16>) -> tensor<128x128xbf16>
// CHECK:           return %[[DOWN]] : tensor<128x128xbf16>
func.func @propagate_down_through_insert_slice_dynamic_aligned_offset(
    %dest_fr: tensor<16x8x16x8xbf16>, %source: tensor<32x128xbf16>, %iv: index
) -> tensor<128x128xbf16> {
  %c32 = arith.constant 32 : i32
  %iv_i32 = arith.index_cast %iv : index to i32
  %off_i32 = arith.muli %iv_i32, %c32 : i32
  %offset = arith.index_cast %off_i32 : i32 to index
  %dest = hivm.hir.convert_layout %dest_fr output_shape [128, 128]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 8]>}
      : (tensor<16x8x16x8xbf16>) -> tensor<128x128xbf16>
  %inserted = tensor.insert_slice %source into %dest[%offset, 0] [32, 128] [1, 1]
      : tensor<32x128xbf16> into tensor<128x128xbf16>
  return %inserted : tensor<128x128xbf16>
}

// -----

// CHECK-LABEL: func.func @do_not_propagate_down_insert_slice_unproven_dynamic_offset(
// CHECK:           %[[DEST_ND:.*]] = hivm.hir.convert_layout %{{.*}} output_shape [128, 128]
// CHECK:           %[[INSERTED:.*]] = tensor.insert_slice %{{.*}} into %[[DEST_ND]][%{{.*}}, 0] [32, 128] [1, 1]
// CHECK:           return %[[INSERTED]] : tensor<128x128xbf16>
func.func @do_not_propagate_down_insert_slice_unproven_dynamic_offset(
    %offset: index, %dest_fr: tensor<8x8x16x16xbf16>,
    %source: tensor<32x128xbf16>
) -> tensor<128x128xbf16> {
  %dest = hivm.hir.convert_layout %dest_fr output_shape [128, 128]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<8x8x16x16xbf16>) -> tensor<128x128xbf16>
  %inserted = tensor.insert_slice %source into %dest[%offset, 0] [32, 128] [1, 1]
      : tensor<32x128xbf16> into tensor<128x128xbf16>
  return %inserted : tensor<128x128xbf16>
}

// -----

// Matching the leftover loop body after scf.for propagation: a down-conversion
// of the fractal iter_arg feeding insert_slice, followed by an up-conversion
// of the insert result. Both conversions cancel once insert_slice is rewritten
// in fractal space.
// CHECK-LABEL: func.func @propagate_insert_slice_through_for_iter_arg(
// CHECK:           %[[SRC_FR:.*]] = hivm.hir.convert_layout %{{.*}} output_shape [16, 2, 16, 8]
// CHECK:           %[[INIT_FR:.*]] = hivm.hir.convert_layout %{{.*}} output_shape [16, 8, 16, 8]
// CHECK:           %[[FOR:.*]] = scf.for %{{.*}} iter_args(%[[ARG:.*]] = %[[INIT_FR]]) -> (tensor<16x8x16x8xbf16>)
// CHECK:             %[[INSERTED:.*]] = tensor.insert_slice %[[SRC_FR]] into %[[ARG]][0, %{{.*}}, 0, 0] [16, 2, 16, 8] [1, 1, 1, 1]
// CHECK:             scf.yield %[[INSERTED]] : tensor<16x8x16x8xbf16>
// CHECK:           return %[[FOR]] : tensor<16x8x16x8xbf16>
func.func @propagate_insert_slice_through_for_iter_arg(
    %init: tensor<128x128xbf16>, %source: tensor<32x128xbf16>
) -> tensor<16x8x16x8xbf16> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %r = scf.for %iv = %c0 to %c4 step %c1
      iter_args(%arg = %init) -> (tensor<128x128xbf16>) {
    %offset = arith.muli %iv, %c32 : index
    %inserted = tensor.insert_slice %source into %arg[%offset, 0] [32, 128] [1, 1]
        : tensor<32x128xbf16> into tensor<128x128xbf16>
    scf.yield %inserted : tensor<128x128xbf16>
  }
  %fractal = hivm.hir.convert_layout %r output_shape [16, 8, 16, 8]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 8]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<128x128xbf16>) -> tensor<16x8x16x8xbf16>
  return %fractal : tensor<16x8x16x8xbf16>
}

// -----

// sap: 8x192 into 32x192 at iv*8. convert src to live [12,1,8,16], insert at a0.
// CHECK-LABEL: func.func @propagate_down_insert_slice_intra_tile(
// CHECK-SAME:      %[[DEST_FR:.*]]: tensor<12x2x16x16xbf16>, %[[SRC:.*]]: tensor<8x192xbf16>
// CHECK:           %[[SRC_FR:.*]] = hivm.hir.convert_layout %[[SRC]] output_shape [12, 1, 8, 16]
// CHECK:           %[[INS:.*]] = tensor.insert_slice %[[SRC_FR]] into %[[DEST_FR]][0, %{{.*}}, %{{.*}}, 0] [12, 1, 8, 16]
// CHECK-NOT:       tensor.extract_slice
// CHECK-NOT:       output_shape [16, 192]
// CHECK:           %[[DOWN:.*]] = hivm.hir.convert_layout %[[INS]] output_shape [32, 192]
// CHECK:           return %[[DOWN]] : tensor<32x192xbf16>
func.func @propagate_down_insert_slice_intra_tile(
    %dest_fr: tensor<12x2x16x16xbf16>, %source: tensor<8x192xbf16>, %iv: i32
) -> tensor<32x192xbf16> {
  %c8 = arith.constant 8 : i32
  %off_i32 = arith.muli %iv, %c8 : i32
  %offset = arith.index_cast %off_i32 : i32 to index
  %dest = hivm.hir.convert_layout %dest_fr output_shape [32, 192]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<12x2x16x16xbf16>) -> tensor<32x192xbf16>
  %inserted = tensor.insert_slice %source into %dest[%offset, 0] [8, 192] [1, 1]
      : tensor<8x192xbf16> into tensor<32x192xbf16>
  return %inserted : tensor<32x192xbf16>
}

// -----

// CHECK-LABEL: func.func @propagate_down_insert_slice_intra_tile_const_offset_8(
// CHECK-SAME:      %[[DEST_FR:.*]]: tensor<12x2x16x16xbf16>, %[[SRC:.*]]: tensor<8x192xbf16>
// CHECK:           %[[SRC_FR:.*]] = hivm.hir.convert_layout %[[SRC]] output_shape [12, 1, 8, 16]
// CHECK:           %[[INS:.*]] = tensor.insert_slice %[[SRC_FR]] into %[[DEST_FR]][0, 0, 8, 0] [12, 1, 8, 16]
// CHECK-NOT:       tensor.extract_slice
// CHECK-NOT:       output_shape [16, 192]
// CHECK:           %[[DOWN:.*]] = hivm.hir.convert_layout %[[INS]] output_shape [32, 192]
// CHECK:           return %[[DOWN]] : tensor<32x192xbf16>
func.func @propagate_down_insert_slice_intra_tile_const_offset_8(
    %dest_fr: tensor<12x2x16x16xbf16>, %source: tensor<8x192xbf16>
) -> tensor<32x192xbf16> {
  %dest = hivm.hir.convert_layout %dest_fr output_shape [32, 192]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<12x2x16x16xbf16>) -> tensor<32x192xbf16>
  %inserted = tensor.insert_slice %source into %dest[8, 0] [8, 192] [1, 1]
      : tensor<8x192xbf16> into tensor<32x192xbf16>
  return %inserted : tensor<32x192xbf16>
}

// -----

// CHECK-LABEL: func.func @propagate_up_insert_slice_intra_tile(
// CHECK-SAME:      %[[DEST:.*]]: tensor<32x192xbf16>, %[[SRC:.*]]: tensor<8x192xbf16>
// CHECK:           %[[DEST_FR:.*]] = hivm.hir.convert_layout %[[DEST]] output_shape [12, 2, 16, 16]
// CHECK:           %[[SRC_FR:.*]] = hivm.hir.convert_layout %[[SRC]] output_shape [12, 1, 8, 16]
// CHECK:           %[[INS:.*]] = tensor.insert_slice %[[SRC_FR]] into %[[DEST_FR]][0, 0, 0, 0] [12, 1, 8, 16]
// CHECK-NOT:       tensor.extract_slice
// CHECK-NOT:       output_shape [16, 192]
// CHECK:           return %[[INS]] : tensor<12x2x16x16xbf16>
func.func @propagate_up_insert_slice_intra_tile(
    %dest: tensor<32x192xbf16>, %source: tensor<8x192xbf16>
) -> tensor<12x2x16x16xbf16> {
  %inserted = tensor.insert_slice %source into %dest[0, 0] [8, 192] [1, 1]
      : tensor<8x192xbf16> into tensor<32x192xbf16>
  %fractal = hivm.hir.convert_layout %inserted output_shape [12, 2, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<32x192xbf16>) -> tensor<12x2x16x16xbf16>
  return %fractal : tensor<12x2x16x16xbf16>
}

// -----

// Dest is already one 16-row tile. Leave the ND insert. Do not recurse.
// CHECK-LABEL: func.func @do_not_propagate_down_insert_slice_single_tile_dest(
// CHECK:           %[[DEST_ND:.*]] = hivm.hir.convert_layout %{{.*}} output_shape [16, 192]
// CHECK:           %[[INSERTED:.*]] = tensor.insert_slice %{{.*}} into %[[DEST_ND]][0, 0] [8, 192]
// CHECK:           return %[[INSERTED]] : tensor<16x192xbf16>
func.func @do_not_propagate_down_insert_slice_single_tile_dest(
    %dest_fr: tensor<12x1x16x16xbf16>, %source: tensor<8x192xbf16>
) -> tensor<16x192xbf16> {
  %dest = hivm.hir.convert_layout %dest_fr output_shape [16, 192]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<12x1x16x16xbf16>) -> tensor<16x192xbf16>
  %inserted = tensor.insert_slice %source into %dest[0, 0] [8, 192] [1, 1]
      : tensor<8x192xbf16> into tensor<16x192xbf16>
  return %inserted : tensor<16x192xbf16>
}

// -----

// CHECK-LABEL: func.func @propagate_insert_slice_intra_tile_through_for(
// CHECK:           %[[SRC_FR:.*]] = hivm.hir.convert_layout %{{.*}} output_shape [12, 1, 8, 16]
// CHECK:           %[[INIT_FR:.*]] = hivm.hir.convert_layout %{{.*}} output_shape [12, 2, 16, 16]
// CHECK:           %[[FOR:.*]] = scf.for %{{.*}} iter_args(%[[ARG:.*]] = %[[INIT_FR]]) -> (tensor<12x2x16x16xbf16>)
// CHECK:             %[[INS:.*]] = tensor.insert_slice %[[SRC_FR]] into %[[ARG]][0, %{{.*}}, %{{.*}}, 0] [12, 1, 8, 16]
// CHECK-NOT:         tensor.extract_slice
// CHECK-NOT:         output_shape [16, 192]
// CHECK:             scf.yield %[[INS]] : tensor<12x2x16x16xbf16>
// CHECK:           return %[[FOR]] : tensor<12x2x16x16xbf16>
func.func @propagate_insert_slice_intra_tile_through_for(
    %init: tensor<32x192xbf16>, %source: tensor<8x192xbf16>
) -> tensor<12x2x16x16xbf16> {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %r = scf.for %iv = %c0 to %c4 step %c1
      iter_args(%arg = %init) -> (tensor<32x192xbf16>) {
    %offset = arith.muli %iv, %c8 : index
    %inserted = tensor.insert_slice %source into %arg[%offset, 0] [8, 192] [1, 1]
        : tensor<8x192xbf16> into tensor<32x192xbf16>
    scf.yield %inserted : tensor<32x192xbf16>
  }
  %fractal = hivm.hir.convert_layout %r output_shape [12, 2, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<32x192xbf16>) -> tensor<12x2x16x16xbf16>
  return %fractal : tensor<12x2x16x16xbf16>
}

// -----

// Recreating scf.for must keep discardable attrs (e.g. hivm.multi_buffer).
// CHECK-LABEL:   func.func @propagate_up_from_for_result_keeps_attrs(
// CHECK:           %[[FOR_RETURN:.*]] = scf.for
// CHECK:             scf.yield
// CHECK:           } {hivm.multi_buffer = 2 : i32}
// CHECK:           return %[[FOR_RETURN]] : tensor<1x1x16x16xf16>
func.func @propagate_up_from_for_result_keeps_attrs(
  %init: tensor<16x16xf16>, %lb: index, %ub: index, %step: index
) -> tensor<1x1x16x16xf16> {
  %r = scf.for %iv = %lb to %ub step %step
      iter_args(%arg = %init) -> (tensor<16x16xf16>) {
    %tmp = tensor.empty() : tensor<16x16xf16>
    %mid = hivm.hir.vexp ins(%arg : tensor<16x16xf16>) outs(%tmp : tensor<16x16xf16>) -> tensor<16x16xf16>
    scf.yield %mid : tensor<16x16xf16>
  } {hivm.multi_buffer = 2 : i32}

  %r_up = hivm.hir.convert_layout %r output_shape [1, 1, 16, 16]
    {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
     srcLayout = #hivm.data_layout<ND>}
    : (tensor<16x16xf16>) -> tensor<1x1x16x16xf16>

  return %r_up : tensor<1x1x16x16xf16>
}

// -----

// CHECK-LABEL: func.func @propagate_down_from_if_yields_keeps_attrs(
// CHECK:      %[[IFR:.*]] = scf.if
// CHECK:        scf.yield
// CHECK:      } else {
// CHECK:        scf.yield
// CHECK:      } {hivm.multi_buffer = 2 : i32}
// CHECK:      %[[DOWN:.*]] = hivm.hir.convert_layout %[[IFR]] output_shape [16, 16]
// CHECK:      return %[[DOWN]] : tensor<16x16xf16>
func.func @propagate_down_from_if_yields_keeps_attrs(
    %cond: i1,
    %a_fr: tensor<1x1x16x16xf16>,
    %b_fr: tensor<1x1x16x16xf16>) -> tensor<16x16xf16> {
  %r = scf.if %cond -> (tensor<16x16xf16>) {
    %a_nd = hivm.hir.convert_layout %a_fr output_shape [16, 16]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<1x1x16x16xf16>) -> tensor<16x16xf16>

    %tmp = tensor.empty() : tensor<16x16xf16>
    %vexp_a = hivm.hir.vexp ins(%a_nd : tensor<16x16xf16>) outs(%tmp : tensor<16x16xf16>) -> tensor<16x16xf16>
    scf.yield %vexp_a : tensor<16x16xf16>
  } else {
    %b_nd = hivm.hir.convert_layout %b_fr output_shape [16, 16]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<1x1x16x16xf16>) -> tensor<16x16xf16>

    %tmp = tensor.empty() : tensor<16x16xf16>
    %vabs_b = hivm.hir.vabs ins(%b_nd : tensor<16x16xf16>) outs(%tmp : tensor<16x16xf16>) -> tensor<16x16xf16>
    scf.yield %vabs_b : tensor<16x16xf16>
  } {hivm.multi_buffer = 2 : i32}
  return %r : tensor<16x16xf16>
}

// -----

// CHECK-LABEL: func.func @propagate_up_from_while_result_keeps_attrs(
// CHECK:      %[[W:.*]] = scf.while
// CHECK:      attributes {hivm.multi_buffer = 2 : i32}
// CHECK:      %[[RAW:.*]] = hivm.hir.convert_layout
// CHECK:      return %[[RAW]], %[[W]] : tensor<16x16xf16>, tensor<1x1x16x16xf16>
func.func @propagate_up_from_while_result_keeps_attrs(
  %init: tensor<16x16xf16>, %cond: i1
) -> (tensor<16x16xf16>, tensor<1x1x16x16xf16>) {
  %w = scf.while (%s = %init) : (tensor<16x16xf16>) -> (tensor<16x16xf16>) {
    scf.condition(%cond) %s : tensor<16x16xf16>
  } do {
  ^bb0(%arg: tensor<16x16xf16>):
    %tmp = tensor.empty() : tensor<16x16xf16>
    %mid = hivm.hir.vexp ins(%arg : tensor<16x16xf16>) outs(%tmp : tensor<16x16xf16>) -> tensor<16x16xf16>
    scf.yield %mid : tensor<16x16xf16>
  } attributes {hivm.multi_buffer = 2 : i32}

  %w_up = hivm.hir.convert_layout %w output_shape [1, 1, 16, 16]
    {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
     srcLayout = #hivm.data_layout<ND>}
    : (tensor<16x16xf16>) -> tensor<1x1x16x16xf16>

  %tmp2 = tensor.empty() : tensor<16x16xf16>
  %raw_user = hivm.hir.vabs ins(%w : tensor<16x16xf16>) outs(%tmp2 : tensor<16x16xf16>) -> tensor<16x16xf16>

  return %raw_user, %w_up : tensor<16x16xf16>, tensor<1x1x16x16xf16>
}

// -----

// NZ2NZ fixpipe already stores fractal data into the rank-2 L1 buffer.
// The ND->Fractal convert after to_tensor only materializes the rank-4 type,
// so it passes through to_tensor and the buffer is retyped.
// CHECK-LABEL: func.func @propagate_convert_layout_through_to_tensor
// CHECK-SAME: %[[SRC:.*]]: tensor<4x4x16x16xf32>
// CHECK-NOT: hivm.hir.convert_layout
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>
// CHECK: %[[TENSOR:.*]] = bufferization.to_tensor %[[ALLOC]] restrict writable
// CHECK: hivm.hir.fixpipe {{.*}}pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>{{.*}}ins(%[[SRC]] : tensor<4x4x16x16xf32>) outs(%[[ALLOC]] : memref<4x4x16x16xf16, #hivm.address_space<cbuf>>)
// CHECK: return %[[TENSOR]] : tensor<4x4x16x16xf16>
func.func @propagate_convert_layout_through_to_tensor(
    %src: tensor<4x4x16x16xf32>) -> tensor<4x4x16x16xf16> {
  %alloc = memref.alloc() : memref<64x64xf16, #hivm.address_space<cbuf>>
  %nd = bufferization.to_tensor %alloc restrict writable
      : memref<64x64xf16, #hivm.address_space<cbuf>>
  %fractal = hivm.hir.convert_layout %nd output_shape [4, 4, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<64x64xf16>) -> tensor<4x4x16x16xf16>
  hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
      ins(%src : tensor<4x4x16x16xf32>)
      outs(%alloc : memref<64x64xf16, #hivm.address_space<cbuf>>)
  return %fractal : tensor<4x4x16x16xf16>
}

// -----

// nz2nd really materializes ND. Do not retype that buffer as fractal.
// CHECK-LABEL: func.func @no_propagate_nz2nd_through_to_tensor
// CHECK: hivm.hir.convert_layout
// CHECK: hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>
func.func @no_propagate_nz2nd_through_to_tensor(
    %src: tensor<4x4x16x16xf32>) -> tensor<4x4x16x16xf16> {
  %alloc = memref.alloc() : memref<64x64xf16, #hivm.address_space<cbuf>>
  %nd = bufferization.to_tensor %alloc restrict writable
      : memref<64x64xf16, #hivm.address_space<cbuf>>
  %fractal = hivm.hir.convert_layout %nd output_shape [4, 4, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<64x64xf16>) -> tensor<4x4x16x16xf16>
  hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>,
                    pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
      ins(%src : tensor<4x4x16x16xf32>)
      outs(%alloc : memref<64x64xf16, #hivm.address_space<cbuf>>)
  return %fractal : tensor<4x4x16x16xf16>
}

// -----

// Two mmads share one UB->CBuf copy. Move the layout conversion before that
// copy, retarget the copy at the fractal buffer, and materialize to_tensor
// after the copy so both mmads read the written destination.
// CHECK-LABEL: func.func @move_shared_cbuf_convert_before_copy
// CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
// CHECK: %[[CONV:.*]] = hivm.hir.convert_layout %arg0
// CHECK-SAME: not_to_propagate_up
// CHECK-SAME: (tensor<32x128xf32>) -> tensor<16x2x16x8xf32>
// CHECK: hivm.hir.copy ins(%[[CONV]] : tensor<16x2x16x8xf32>) outs(%[[ALLOC]] : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>)
// CHECK: %[[TENSOR:.*]] = bufferization.to_tensor %[[ALLOC]] restrict writable : memref<16x2x16x8xf32, #hivm.address_space<cbuf>>
// CHECK: hivm.hir.mmadL1 {{.*}}ins(%{{.*}}, %[[TENSOR]],
// CHECK: hivm.hir.mmadL1 {{.*}}ins(%{{.*}}, %[[TENSOR]],
// CHECK-NOT: memref<32x128xf32, #hivm.address_space<cbuf>>
func.func @move_shared_cbuf_convert_before_copy(
    %src: tensor<32x128xf32>, %a: tensor<32x32xf32>,
    %init1: tensor<32x128xf32>, %init2: tensor<32x128xf32>)
    -> (tensor<32x128xf32>, tensor<32x128xf32>) {
  %true = arith.constant true
  %c32 = arith.constant 32 : index
  %c128 = arith.constant 128 : index
  %alloc = memref.alloc() : memref<32x128xf32, #hivm.address_space<cbuf>>
  %tt = bufferization.to_tensor %alloc restrict writable
      : memref<32x128xf32, #hivm.address_space<cbuf>>
  hivm.hir.copy ins(%src : tensor<32x128xf32>)
      outs(%alloc : memref<32x128xf32, #hivm.address_space<cbuf>>)
  %lhs = hivm.hir.convert_layout %a output_shape [4, 2, 16, 8]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 8]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<32x32xf32>) -> tensor<4x2x16x8xf32>
  %rhs0 = hivm.hir.convert_layout %tt output_shape [16, 2, 16, 8]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 8]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<32x128xf32>) -> tensor<16x2x16x8xf32>
  %out0 = hivm.hir.convert_layout %init1 output_shape [8, 2, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<32x128xf32>) -> tensor<8x2x16x16xf32>
  %mm0 = hivm.hir.mmadL1
      ins(%lhs, %rhs0, %true, %c32, %c32, %c128
          : tensor<4x2x16x8xf32>, tensor<16x2x16x8xf32>, i1, index, index, index)
      outs(%out0 : tensor<8x2x16x16xf32>) -> tensor<8x2x16x16xf32>
  %rhs1 = hivm.hir.convert_layout %tt output_shape [16, 2, 16, 8]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 8]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<32x128xf32>) -> tensor<16x2x16x8xf32>
  %out1 = hivm.hir.convert_layout %init2 output_shape [8, 2, 16, 16]
      {dstLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>,
       srcLayout = #hivm.data_layout<ND>}
      : (tensor<32x128xf32>) -> tensor<8x2x16x16xf32>
  %mm1 = hivm.hir.mmadL1
      ins(%lhs, %rhs1, %true, %c32, %c32, %c128
          : tensor<4x2x16x8xf32>, tensor<16x2x16x8xf32>, i1, index, index, index)
      outs(%out1 : tensor<8x2x16x16xf32>) -> tensor<8x2x16x16xf32>
  %nd0 = hivm.hir.convert_layout %mm0 output_shape [32, 128]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<8x2x16x16xf32>) -> tensor<32x128xf32>
  %nd1 = hivm.hir.convert_layout %mm1 output_shape [32, 128]
      {dstLayout = #hivm.data_layout<ND>,
       srcLayout = #hivm.data_layout<Fractal, fractalSizes = [16, 16]>}
      : (tensor<8x2x16x16xf32>) -> tensor<32x128xf32>
  return %nd0, %nd1 : tensor<32x128xf32>, tensor<32x128xf32>
}
