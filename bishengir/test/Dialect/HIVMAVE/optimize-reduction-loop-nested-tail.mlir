// RUN: bishengir-opt -optimize-reduction-loop -split-input-file %s | FileCheck %s

// A reduction loop nested inside another reduction loop. Both loops reduce
// 327 elements with a vector length of 64, so both have a tail of 7 lanes
// whose out-of-range lanes are masked back to the reduction identity by an
// `ave.hir.vsel` right in front of the reduction op.
//
// Truncating the outer loop makes the tail select of the *outer* accumulator
// redundant, but it must not touch the inner loop: the inner reduction keeps
// processing a partial block, both inside its own truncated loop and in the
// straight-line tail copy that its own truncation left behind in the outer
// body. Dropping those selects would feed the lanes past 327 (read by the
// full-width vload of the 7 element tail) into the reduction, and dropping
// them twice replaces the loaded data with the identity constant altogether,
// which turns the inner main loop into a no-op.

// CHECK-LABEL: @nested_reduction_tail_select(
func.func @nested_reduction_tail_select(%arg0: memref<1x327xf32, #hivm.address_space<ub>>, %arg1: memref<1xf32, #hivm.address_space<ub>>, %arg2: memref<1xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c64 = arith.constant 64 : index
  %c327 = arith.constant 327 : index
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.000000e+00 : f32
  %cst_0 = arith.constant 0xFF800000 : f32
  %0 = ave.hir.pge <ALL> : vector<64xi1>
  // CHECK: %[[NEG_INF:.*]] = ave.hir.broadcast %cst_0
  %1 = ave.hir.broadcast %cst_0, %0 : f32, vector<64xi1> -> vector<64xf32>
  %2 = ave.hir.pge <ALL> : vector<64xi1>
  %3 = ave.hir.broadcast %cst, %2 : f32, vector<64xi1> -> vector<64xf32>
  %4 = scf.for %arg3 = %c0 to %c327 step %c64 iter_args(%arg4 = %3) -> (vector<64xf32>) {
    %10 = affine.min affine_map<(d0) -> (-d0 + 327, 64)>(%arg3)
    %subview = memref.subview %arg0[0, %arg3] [1, %10] [1, 1] : memref<1x327xf32, #hivm.address_space<ub>> to memref<1x?xf32, strided<[327, 1], offset: ?>, #hivm.address_space<ub>>
    // The inner split loops still load and reduce the data of their blocks.
    // CHECK: scf.for %{{.*}} = %c64 to %c128 step %c64 iter_args(%[[ACC0:.*]] = %{{.*}}, %[[ACC1:.*]] = %{{.*}})
    // CHECK:   %[[LOAD0:.*]] = ave.hir.vload <NORM>
    // CHECK:   %[[NAN0:.*]] = ave.hir.vsel %{{.*}}, %[[NEG_INF]], %[[LOAD0]]
    // CHECK:   ave.hir.vmax %[[NAN0]], %[[ACC0]], %{{.*}} {reductionOp}
    // CHECK:   %[[LOAD1:.*]] = ave.hir.vload <NORM>
    // CHECK:   %[[NAN1:.*]] = ave.hir.vsel %{{.*}}, %[[NEG_INF]], %[[LOAD1]]
    // CHECK:   ave.hir.vmax %[[NAN1]], %[[ACC1]], %{{.*}} {reductionOp}
    // CHECK: } {splitDepth = 1 : i64}
    %11 = scf.for %arg5 = %c0 to %c327 step %c64 iter_args(%arg6 = %1) -> (vector<64xf32>) {
      %20 = affine.min affine_map<(d0) -> (-d0 + 327, 64)>(%arg5)
      %subview_4 = memref.subview %arg0[0, %arg5] [1, %20] [1, 1] : memref<1x327xf32, #hivm.address_space<ub>> to memref<1x?xf32, strided<[327, 1], offset: ?>, #hivm.address_space<ub>>
      %res_5, %new_true_shape_6 = ave.hir.plt %20 : vector<64xi1>, index
      %subview_7 = memref.subview %subview_4[0, 0] [1, %20] [1, 1] : memref<1x?xf32, strided<[327, 1], offset: ?>, #hivm.address_space<ub>> to memref<?xf32, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>>
      %res_8 = ave.hir.vload <NORM> %subview_7[%c0] : memref<?xf32, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>> into vector<64xf32>
      %21 = ave.hir.pge <ALL> : vector<64xi1>
      %22 = ave.hir.vcmp <NE> %res_8, %res_8, %21 : vector<64xf32>, vector<64xi1> -> vector<64xi1>
      // NaN guard: carries data semantics, never a tail select.
      %23 = ave.hir.vsel %22, %1, %res_8 : vector<64xi1>, vector<64xf32>
      // Tail select: out-of-range lanes get the reduction identity.
      %24 = ave.hir.vsel %res_5, %23, %1 : vector<64xi1>, vector<64xf32>
      %25 = ave.hir.pge <ALL> : vector<64xi1>
      %26 = ave.hir.vmax %24, %arg6, %25 {reductionOp} : vector<64xf32>, vector<64xi1>
      scf.yield %26 : vector<64xf32>
    } {reductionLoop}
    // The tail copy of the inner loop keeps its tail select.
    // CHECK: ave.hir.plt %c7
    // CHECK: %[[TAIL_LOAD:.*]] = ave.hir.vload <NORM>
    // CHECK: %[[TAIL_NAN:.*]] = ave.hir.vsel %{{.*}}, %[[NEG_INF]], %[[TAIL_LOAD]]
    // CHECK: %[[TAIL_SEL:.*]] = ave.hir.vsel %{{.*}}, %[[TAIL_NAN]], %[[NEG_INF]]
    // CHECK: ave.hir.vmax %[[TAIL_SEL]], %{{.*}}, %{{.*}} {reductionOp}
    %12 = ave.hir.pge <ALL> : vector<64xi1>
    %13 = ave.hir.reduction <max>, %11, %12 : vector<64xf32>, vector<64xi1> -> vector<64xf32>
    %14 = builtin.unrealized_conversion_cast %13 : vector<64xf32> to vector<1xf32>
    %subview_0 = memref.subview %arg1[0] [1] [1] : memref<1xf32, #hivm.address_space<ub>> to memref<f32, #hivm.address_space<ub>>
    %15 = ave.hir.pge <ALL> : vector<1xi1>
    ave.hir.masked_store <ONEPT_B32> %subview_0[], %15, %14 : memref<f32, #hivm.address_space<ub>>, vector<1xi1>, vector<1xf32>
    %res, %new_true_shape = ave.hir.plt %10 : vector<64xi1>, index
    %subview_1 = memref.subview %subview[0, 0] [1, %10] [1, 1] : memref<1x?xf32, strided<[327, 1], offset: ?>, #hivm.address_space<ub>> to memref<?xf32, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>>
    %res_2 = ave.hir.vload <NORM> %subview_1[%c0] : memref<?xf32, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>> into vector<64xf32>
    %res_3 = ave.hir.vload <BRC_B32> %arg1[%c0] : memref<1xf32, #hivm.address_space<ub>> into vector<64xf32>
    %16 = ave.hir.pge <ALL> : vector<64xi1>
    %17 = ave.hir.vsub %res_2, %res_3, %16 : vector<64xf32>, vector<64xi1>
    %18 = ave.hir.vsel %res, %17, %3 : vector<64xi1>, vector<64xf32>
    %19 = ave.hir.pge <ALL> : vector<64xi1>
    %27 = ave.hir.vadd %18, %arg4, %19 {reductionOp} : vector<64xf32>, vector<64xi1>
    scf.yield %27 : vector<64xf32>
  } {reductionLoop}
  %5 = ave.hir.pge <ALL> : vector<64xi1>
  %6 = ave.hir.reduction <add>, %4, %5 : vector<64xf32>, vector<64xi1> -> vector<64xf32>
  %7 = builtin.unrealized_conversion_cast %6 : vector<64xf32> to vector<1xf32>
  %subview = memref.subview %arg2[0] [1] [1] : memref<1xf32, #hivm.address_space<ub>> to memref<f32, #hivm.address_space<ub>>
  %8 = ave.hir.pge <ALL> : vector<1xi1>
  ave.hir.masked_store <ONEPT_B32> %subview[], %8, %7 : memref<f32, #hivm.address_space<ub>>, vector<1xi1>, vector<1xf32>
  return
}
