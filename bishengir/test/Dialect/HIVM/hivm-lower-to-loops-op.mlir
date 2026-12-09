// RUN: bishengir-opt %s -hivm-lower-to-loops -split-input-file | FileCheck %s

// -----
func.func @mlir_fused_bitwise_not_clone_mul_sub_14(%arg0: memref<1x16384xi64, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<input>, hacc.input_idx = #hacc.input_idx<0>}, %arg1: memref<16384x1xi8, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<input>, hacc.input_idx = #hacc.input_idx<1>}, %arg2: memref<16384x1xi64, #hivm.address_space<gm>> {hacc.arg_type = #hacc.arg_type<output>, hacc.output_idx = #hacc.output_idx<0>}) attributes {enable_auto_mark_buffer_size, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hacc.get_tiling_struct_size_function = #hacc.get_tiling_struct_size_function<@mlir_fused_bitwise_not_clone_mul_sub_14_get_tiling_struct_size_function>, hacc.block_dim = 1 : i64, hfusion.fusion_kind = #hfusion.fusion_kind<PURE_ELEMWISE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c80256_i64 = arith.constant 80256 : i64
  %c79040_i64 = arith.constant 79040 : i64
  %c155648_i64 = arith.constant 155648 : i64
  %c77824_i64 = arith.constant 77824 : i64
  %c0_i64 = arith.constant 0 : i64
  %cst = arith.constant 0.000000e+00 : f16
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  hivm.hir.set_mask_norm
  %collapse_shape = memref.collapse_shape %arg0 [[0, 1]] : memref<1x16384xi64, #hivm.address_space<gm>> into memref<16384xi64, #hivm.address_space<gm>>
  %collapse_shape_0 = memref.collapse_shape %arg1 [[0, 1]] : memref<16384x1xi8, #hivm.address_space<gm>> into memref<16384xi8, #hivm.address_space<gm>>
  %collapse_shape_1 = memref.collapse_shape %arg2 [[0, 1]] : memref<16384x1xi64, #hivm.address_space<gm>> into memref<16384xi64, #hivm.address_space<gm>>
  // CHECK: scf.for
  scf.for %arg3 = %c0 to %c2 step %c1 {
    %0 = affine.apply affine_map<()[s0] -> (s0 * 9728)>()[%arg3]
    %1 = affine.min affine_map<()[s0] -> (s0 * -9728 + 16384, 9728)>()[%arg3]
    %subview = memref.subview %collapse_shape[%0] [%1] [1] : memref<16384xi64, #hivm.address_space<gm>> to memref<?xi64, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %2 = hivm.hir.pointer_cast(%c0_i64) : memref<77824xi8, #hivm.address_space<ub>>
    %view = memref.view %2[%c0][%1] : memref<77824xi8, #hivm.address_space<ub>> to memref<?xi64, #hivm.address_space<ub>>
    hivm.hir.load ins(%subview : memref<?xi64, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%view : memref<?xi64, #hivm.address_space<ub>>)
    %subview_2 = memref.subview %collapse_shape_0[%0] [%1] [1] : memref<16384xi8, #hivm.address_space<gm>> to memref<?xi8, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %3 = hivm.hir.pointer_cast(%c77824_i64) : memref<9728xi8, #hivm.address_space<ub>>
    %view_3 = memref.view %3[%c0][%1] : memref<9728xi8, #hivm.address_space<ub>> to memref<?xi8, #hivm.address_space<ub>>
    hivm.hir.load ins(%subview_2 : memref<?xi8, strided<[1], offset: ?>, #hivm.address_space<gm>>) outs(%view_3 : memref<?xi8, #hivm.address_space<ub>>)
    %subview_4 = memref.subview %collapse_shape_1[%0] [%1] [1] : memref<16384xi64, #hivm.address_space<gm>> to memref<?xi64, strided<[1], offset: ?>, #hivm.address_space<gm>>
    %4 = hivm.hir.pointer_cast(%c155648_i64) : memref<19456xi8, #hivm.address_space<ub>>
    %view_5 = memref.view %4[%c0][%1] : memref<19456xi8, #hivm.address_space<ub>> to memref<?xf16, #hivm.address_space<ub>>
    hivm.hir.vcast ins(%view_3 : memref<?xi8, #hivm.address_space<ub>>) outs(%view_5 : memref<?xf16, #hivm.address_space<ub>>)
    %5 = hivm.hir.pointer_cast(%c77824_i64) : memref<1216xi8, #hivm.address_space<ub>>
    %view_6 = memref.view %5[%c0][%1] : memref<1216xi8, #hivm.address_space<ub>> to memref<?xi1, #hivm.address_space<ub>>
    hivm.hir.vcmp ins(%view_5, %cst : memref<?xf16, #hivm.address_space<ub>>, f16) outs(%view_6 : memref<?xi1, #hivm.address_space<ub>>) compare_mode = <ne>
    %6 = hivm.hir.pointer_cast(%c79040_i64) : memref<1216xi8, #hivm.address_space<ub>>
    %view_7 = memref.view %6[%c0][%1] : memref<1216xi8, #hivm.address_space<ub>> to memref<?xi1, #hivm.address_space<ub>>
    hivm.hir.vnot ins(%view_6 : memref<?xi1, #hivm.address_space<ub>>) outs(%view_7 : memref<?xi1, #hivm.address_space<ub>>)
    %7 = hivm.hir.pointer_cast(%c80256_i64) : memref<19456xi8, #hivm.address_space<ub>>
    %view_8 = memref.view %7[%c0][%1] : memref<19456xi8, #hivm.address_space<ub>> to memref<?xf16, #hivm.address_space<ub>>
    %8 = hivm.hir.pointer_cast(%c77824_i64) : memref<48xf16, #hivm.address_space<ub>>
    hivm.hir.vcast ins(%view_7 : memref<?xi1, #hivm.address_space<ub>>) outs(%view_8 : memref<?xf16, #hivm.address_space<ub>>) temp_buffer(%8 : memref<48xf16, #hivm.address_space<ub>>) round_mode = <trunc>
    %9 = hivm.hir.pointer_cast(%c155648_i64) : memref<38912xi8, #hivm.address_space<ub>>
    %view_9 = memref.view %9[%c0][%1] : memref<38912xi8, #hivm.address_space<ub>> to memref<?xf32, #hivm.address_space<ub>>
    hivm.hir.vcast ins(%view_8 : memref<?xf16, #hivm.address_space<ub>>) outs(%view_9 : memref<?xf32, #hivm.address_space<ub>>)
    %10 = hivm.hir.pointer_cast(%c77824_i64) : memref<77824xi8, #hivm.address_space<ub>>
    %view_10 = memref.view %10[%c0][%1] : memref<77824xi8, #hivm.address_space<ub>> to memref<?xi64, #hivm.address_space<ub>>
    hivm.hir.vcast ins(%view_9 : memref<?xf32, #hivm.address_space<ub>>) outs(%view_10 : memref<?xi64, #hivm.address_space<ub>>) round_mode = <trunc>
    %11 = hivm.hir.pointer_cast(%c77824_i64) : memref<77824xi8, #hivm.address_space<ub>>
    %view_11 = memref.view %11[%c0][%1] : memref<77824xi8, #hivm.address_space<ub>> to memref<?xi64, #hivm.address_space<ub>>
    // CHECK: scf.for %[[arg4:.*]] = {{.*}} to {{.*}} step {{.*}}
    // CHECK: %[[src0:.*]] = memref.load {{.*}}{{\[}}%[[arg4]]] : memref<?xi64, #hivm.address_space<ub>>
    // CHECK: %[[src1:.*]] = memref.load {{.*}}{{\[}}%[[arg4]]] : memref<?xi64, #hivm.address_space<ub>>
    // CHECK: %[[mul:.*]] = arith.muli %[[src0]], %[[src1]] : i64
    // CHECK: memref.store %[[mul]],  {{.*}}{{\[}}%[[arg4]]] : memref<?xi64, #hivm.address_space<ub>>
    hivm.hir.vmul ins(%view, %view_10 : memref<?xi64, #hivm.address_space<ub>>, memref<?xi64, #hivm.address_space<ub>>) outs(%view_11 : memref<?xi64, #hivm.address_space<ub>>)
    hivm.hir.store ins(%view_11 : memref<?xi64, #hivm.address_space<ub>>) outs(%subview_4 : memref<?xi64, strided<[1], offset: ?>, #hivm.address_space<gm>>) atomic = <none>
  } {__tiled_for___2}
  return
}

//===----------------------------------------------------------------------===//
// Test VMulHiOp Decompose MemRef(I32)
//===----------------------------------------------------------------------===//
// -----
func.func @test_vmulhi_op_memref_i32() {
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 6 : index
  // CHECK: %[[VAL_4:.*]] = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  // CHECK: %[[VAL_5:.*]] = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  // CHECK: %[[VAL_7:.*]] = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_2]] to %[[VAL_3]] step %[[VAL_1]] {
  // CHECK:   %[[VAL_9:.*]] = memref.load %[[VAL_4]]{{\[}}%[[VAL_8]]] : memref<6xi32>
  // CHECK:   %[[VAL_10:.*]] = memref.load %[[VAL_5]]{{\[}}%[[VAL_8]]] : memref<6xi32>
  // CHECK:   %[[LOW:.*]], %[[HIGH:.*]] = arith.mulsi_extended {{.*}}, {{.*}} : i32
  // CHECK:   memref.store %[[LOW]], %[[VAL_6]]{{\[}}%[[VAL_8]]] : memref<6xi32>
  // CHECK:   memref.store %[[HIGH]], %[[VAL_7]]{{\[}}%[[VAL_8]]] : memref<6xi32>
  // CHECK: }

  %lhs = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  %rhs = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  %alloc = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  hivm.hir.vmulext ins(%lhs, %rhs : memref<6xi32>, memref<6xi32>) outs(%alloc, %alloc_0 : memref<6xi32>, memref<6xi32>)
  return
}

//===----------------------------------------------------------------------===//
// Test VMulHiOp Decompose MemRef(I32)
//===----------------------------------------------------------------------===//
// -----
func.func @test_vmuluihi_op_memref_i32() {
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 6 : index
  // CHECK: %[[VAL_4:.*]] = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  // CHECK: %[[VAL_5:.*]] = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  // CHECK: %[[VAL_7:.*]] = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_2]] to %[[VAL_3]] step %[[VAL_1]] {
  // CHECK:   %[[VAL_9:.*]] = memref.load %[[VAL_4]]{{\[}}%[[VAL_8]]] : memref<6xi32>
  // CHECK:   %[[VAL_10:.*]] = memref.load %[[VAL_5]]{{\[}}%[[VAL_8]]] : memref<6xi32>
  // CHECK:   %[[LOW:.*]], %[[HIGH:.*]] = arith.mului_extended {{.*}}, {{.*}} : i32
  // CHECK:   memref.store %[[LOW]], %[[VAL_6]]{{\[}}%[[VAL_8]]] : memref<6xi32>
  // CHECK:   memref.store %[[HIGH]], %[[VAL_7]]{{\[}}%[[VAL_8]]] : memref<6xi32>
  // CHECK: }

  %lhs = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  %rhs = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  %alloc = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<6xi32>
  hivm.hir.vmulextui ins(%lhs, %rhs : memref<6xi32>, memref<6xi32>) outs(%alloc, %alloc_0 : memref<6xi32>, memref<6xi32>)
  return
}

//===----------------------------------------------------------------------===//
// Test VMul Decompose MemRef
//===----------------------------------------------------------------------===//
// -----
func.func @test_vmul_b64() {
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 8 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 64 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<64x8xi64>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<64x8xi64>
  // CHECK: %[[ALLOC_DST:.*]] = memref.alloc() : memref<64x8xi64>
   %allocIn0 = memref.alloc() : memref<64x8xi64>
   %allocIn1 = memref.alloc() : memref<64x8xi64>
   %allocOut = memref.alloc() : memref<64x8xi64>
   // CHECK: scf.for %[[arg0:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]]
   // CHECK: scf.for %[[arg1:.*]] = %[[VAL_3]] to %[[VAL_1]] step %[[VAL_2]]
   // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]], %[[arg1]]] : memref<64x8xi64>
   // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]], %[[arg1]]] : memref<64x8xi64>
   // CHECK: %[[dst:.*]] = arith.muli %[[src0]], %[[src1]] : i64
   // CHECK: memref.store %[[dst]], %[[ALLOC_DST]][%[[arg0]], %[[arg1]]] : memref<64x8xi64>
   hivm.hir.vmul ins(%allocIn0, %allocIn1 : memref<64x8xi64>, memref<64x8xi64>) outs(%allocOut : memref<64x8xi64>)
   return
}

//===----------------------------------------------------------------------===//
// Test VSub Decompose MemRef
//===----------------------------------------------------------------------===//
// -----
func.func @test_vsub_b64() {
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 8 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 64 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<64x8xi64>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<64x8xi64>
  // CHECK: %[[ALLOC_DST:.*]] = memref.alloc() : memref<64x8xi64>
   %allocIn0 = memref.alloc() : memref<64x8xi64>
   %allocIn1 = memref.alloc() : memref<64x8xi64>
   %allocOut = memref.alloc() : memref<64x8xi64>
   // CHECK: scf.for %[[arg0:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]]
   // CHECK: scf.for %[[arg1:.*]] = %[[VAL_3]] to %[[VAL_1]] step %[[VAL_2]]
   // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]], %[[arg1]]] : memref<64x8xi64>
   // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]], %[[arg1]]] : memref<64x8xi64>
   // CHECK: %[[dst:.*]] = arith.subi %[[src0]], %[[src1]] : i64
   // CHECK: memref.store %[[dst]], %[[ALLOC_DST]][%[[arg0]], %[[arg1]]] : memref<64x8xi64>
   hivm.hir.vsub ins(%allocIn0, %allocIn1 : memref<64x8xi64>, memref<64x8xi64>) outs(%allocOut : memref<64x8xi64>)
   return
}

//===----------------------------------------------------------------------===//
// Test VAdd Decompose MemRef
//===----------------------------------------------------------------------===//
// -----
func.func @test_vadd_b64() {
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 8 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 64 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<64x8xi64>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<64x8xi64>
  // CHECK: %[[ALLOC_DST:.*]] = memref.alloc() : memref<64x8xi64>
   %allocIn0 = memref.alloc() : memref<64x8xi64>
   %allocIn1 = memref.alloc() : memref<64x8xi64>
   %allocOut = memref.alloc() : memref<64x8xi64>
   // CHECK: scf.for %[[arg0:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]]
   // CHECK: scf.for %[[arg1:.*]] = %[[VAL_3]] to %[[VAL_1]] step %[[VAL_2]]
   // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]], %[[arg1]]] : memref<64x8xi64>
   // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]], %[[arg1]]] : memref<64x8xi64>
   // CHECK: %[[dst:.*]] = arith.addi %[[src0]], %[[src1]] : i64
   // CHECK: memref.store %[[dst]], %[[ALLOC_DST]][%[[arg0]], %[[arg1]]] : memref<64x8xi64>
   hivm.hir.vadd ins(%allocIn0, %allocIn1 : memref<64x8xi64>, memref<64x8xi64>) outs(%allocOut : memref<64x8xi64>)
   return
}

//===----------------------------------------------------------------------===//
// Test VAbs Decompose MemRef
//===----------------------------------------------------------------------===//
// -----
func.func @test_vabs_b64() {
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 8 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 64 : index
  // CHECK: %[[ALLOC_SRC:.*]] = memref.alloc() : memref<64x8xi64>
  // CHECK: %[[ALLOC_DST:.*]] = memref.alloc() : memref<64x8xi64>
   %allocIn0 = memref.alloc() : memref<64x8xi64>
   %allocOut = memref.alloc() : memref<64x8xi64>
   // CHECK: scf.for %[[arg0:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]]
   // CHECK: scf.for %[[arg1:.*]] = %[[VAL_3]] to %[[VAL_1]] step %[[VAL_2]]
   // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC]][%[[arg0]], %[[arg1]]] : memref<64x8xi64>
   // CHECK: %[[dst:.*]] = math.absi %[[src0]] : i64
   // CHECK: memref.store %[[dst]], %[[ALLOC_DST]][%[[arg0]], %[[arg1]]] : memref<64x8xi64>
   hivm.hir.vabs ins(%allocIn0 : memref<64x8xi64>) outs(%allocOut : memref<64x8xi64>)
   return
}

//===----------------------------------------------------------------------===//
// Test VCmp Decompose MemRef
//===----------------------------------------------------------------------===//

// -----
func.func @test_vcmp_b32_lt() {
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 8 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 64 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<64x8xi32>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<64x8xi32>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<64x8xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<64x8xi32>
  %alloc_0 = memref.alloc() : memref<64x8xi32>
  %alloc_1 = memref.alloc() : memref<64x8xi1>
  %alloc_2 = memref.alloc() : memref<64x8xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]]
  // CHECK: scf.for %[[arg1:.*]] = %[[VAL_3]] to %[[VAL_1]] step %[[VAL_2]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]], %[[arg1]]] : memref<64x8xi32>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]], %[[arg1]]] : memref<64x8xi32>
  // CHECK: %[[dst:.*]] = arith.cmpi slt, %[[src0]], %[[src1]] : i32
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]], %[[arg1]]] : memref<64x8xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<64x8xi32>, memref<64x8xi32>) outs(%alloc_2 : memref<64x8xi8>) compare_mode = <lt>
  %alloc_3 = memref.alloc() : memref<64x8xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<64x8xi8>) outs(%alloc_3 : memref<64x8xf16>)
  %alloc_4 = memref.alloc() : memref<64x8xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<64x8xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<64x8xf16>, memref<64x8xf16>) outs(%alloc_1 : memref<64x8xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b32_gt() {
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 8 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 64 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<64x8xi32>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<64x8xi32>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<64x8xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<64x8xi32>
  %alloc_0 = memref.alloc() : memref<64x8xi32>
  %alloc_1 = memref.alloc() : memref<64x8xi1>
  %alloc_2 = memref.alloc() : memref<64x8xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]]
  // CHECK: scf.for %[[arg1:.*]] = %[[VAL_3]] to %[[VAL_1]] step %[[VAL_2]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]], %[[arg1]]] : memref<64x8xi32>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]], %[[arg1]]] : memref<64x8xi32>
  // CHECK: %[[dst:.*]] = arith.cmpi sgt, %[[src0]], %[[src1]] : i32
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]], %[[arg1]]] : memref<64x8xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<64x8xi32>, memref<64x8xi32>) outs(%alloc_2 : memref<64x8xi8>) compare_mode = <gt>
  %alloc_3 = memref.alloc() : memref<64x8xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<64x8xi8>) outs(%alloc_3 : memref<64x8xf16>)
  %alloc_4 = memref.alloc() : memref<64x8xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<64x8xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<64x8xf16>, memref<64x8xf16>) outs(%alloc_1 : memref<64x8xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b32_le() {
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 8 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 64 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<64x8xi32>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<64x8xi32>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<64x8xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<64x8xi32>
  %alloc_0 = memref.alloc() : memref<64x8xi32>
  %alloc_1 = memref.alloc() : memref<64x8xi1>
  %alloc_2 = memref.alloc() : memref<64x8xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]]
  // CHECK: scf.for %[[arg1:.*]] = %[[VAL_3]] to %[[VAL_1]] step %[[VAL_2]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]], %[[arg1]]] : memref<64x8xi32>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]], %[[arg1]]] : memref<64x8xi32>
  // CHECK: %[[dst:.*]] = arith.cmpi sle, %[[src0]], %[[src1]] : i32
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]], %[[arg1]]] : memref<64x8xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<64x8xi32>, memref<64x8xi32>) outs(%alloc_2 : memref<64x8xi8>) compare_mode = <le>
  %alloc_3 = memref.alloc() : memref<64x8xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<64x8xi8>) outs(%alloc_3 : memref<64x8xf16>)
  %alloc_4 = memref.alloc() : memref<64x8xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<64x8xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<64x8xf16>, memref<64x8xf16>) outs(%alloc_1 : memref<64x8xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b32_ge() {
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 8 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 64 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<64x8xi32>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<64x8xi32>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<64x8xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<64x8xi32>
  %alloc_0 = memref.alloc() : memref<64x8xi32>
  %alloc_1 = memref.alloc() : memref<64x8xi1>
  %alloc_2 = memref.alloc() : memref<64x8xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]]
  // CHECK: scf.for %[[arg1:.*]] = %[[VAL_3]] to %[[VAL_1]] step %[[VAL_2]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]], %[[arg1]]] : memref<64x8xi32>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]], %[[arg1]]] : memref<64x8xi32>
  // CHECK: %[[dst:.*]] = arith.cmpi sge, %[[src0]], %[[src1]] : i32
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]], %[[arg1]]] : memref<64x8xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<64x8xi32>, memref<64x8xi32>) outs(%alloc_2 : memref<64x8xi8>) compare_mode = <ge>
  %alloc_3 = memref.alloc() : memref<64x8xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<64x8xi8>) outs(%alloc_3 : memref<64x8xf16>)
  %alloc_4 = memref.alloc() : memref<64x8xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<64x8xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<64x8xf16>, memref<64x8xf16>) outs(%alloc_1 : memref<64x8xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b32_eq() {
   %allocIn0 = memref.alloc() : memref<64x8xi32>
   %allocIn1 = memref.alloc() : memref<64x8xi32>
   %allocOut = memref.alloc() : memref<64x8xi1>
   // CHECK: hivm.hir.vcmp ins(%[[ARG0:.*]], %[[ARG1:.*]] : memref<64x8xi32>, memref<64x8xi32>) outs(%[[ALLOC:.*]] : memref<64x8xi1>)
   hivm.hir.vcmp ins(%allocIn0, %allocIn1 : memref<64x8xi32>, memref<64x8xi32>)
                 outs(%allocOut : memref<64x8xi1>)
                 compare_mode = #hivm.compare_mode<eq>
   return
}

// -----
func.func @test_vcmp_b32_ne() {
   %allocIn0 = memref.alloc() : memref<64x8xi32>
   %allocIn1 = memref.alloc() : memref<64x8xi32>
   %allocOut = memref.alloc() : memref<64x8xi1>

   // CHECK: hivm.hir.vcmp ins(%[[ARG0:.*]], %[[ARG1:.*]] : memref<64x8xi32>, memref<64x8xi32>) outs(%[[ALLOC:.*]] : memref<64x8xi1>) compare_mode = <ne>
   hivm.hir.vcmp ins(%allocIn0, %allocIn1 : memref<64x8xi32>, memref<64x8xi32>)
                 outs(%allocOut : memref<64x8xi1>)
                 compare_mode = #hivm.compare_mode<ne>
   return
}

// -----
func.func @test_vcmp_b16_lt() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1024 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<1024xi16>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<1024xi16>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<1024xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<1024xi16>
  %alloc_0 = memref.alloc() : memref<1024xi16>
  %alloc_1 = memref.alloc() : memref<1024xi1>
  %alloc_2 = memref.alloc() : memref<1024xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_1]] to %[[VAL_2]] step %[[VAL_0]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]]] : memref<1024xi16>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]]] : memref<1024xi16>
  // CHECK: %[[dst:.*]] = arith.cmpi slt, %[[src0]], %[[src1]] : i16
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]]] : memref<1024xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<1024xi16>, memref<1024xi16>) outs(%alloc_2 : memref<1024xi8>) compare_mode = <lt>
  %alloc_3 = memref.alloc() : memref<1024xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<1024xi8>) outs(%alloc_3 : memref<1024xf16>)
  %alloc_4 = memref.alloc() : memref<1024xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<1024xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<1024xf16>, memref<1024xf16>) outs(%alloc_1 : memref<1024xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b16_gt() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1024 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<1024xi16>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<1024xi16>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<1024xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<1024xi16>
  %alloc_0 = memref.alloc() : memref<1024xi16>
  %alloc_1 = memref.alloc() : memref<1024xi1>
  %alloc_2 = memref.alloc() : memref<1024xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_1]] to %[[VAL_2]] step %[[VAL_0]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]]] : memref<1024xi16>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]]] : memref<1024xi16>
  // CHECK: %[[dst:.*]] = arith.cmpi sgt, %[[src0]], %[[src1]] : i16
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]]] : memref<1024xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<1024xi16>, memref<1024xi16>) outs(%alloc_2 : memref<1024xi8>) compare_mode = <gt>
  %alloc_3 = memref.alloc() : memref<1024xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<1024xi8>) outs(%alloc_3 : memref<1024xf16>)
  %alloc_4 = memref.alloc() : memref<1024xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<1024xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<1024xf16>, memref<1024xf16>) outs(%alloc_1 : memref<1024xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b16_le() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1024 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<1024xi16>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<1024xi16>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<1024xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<1024xi16>
  %alloc_0 = memref.alloc() : memref<1024xi16>
  %alloc_1 = memref.alloc() : memref<1024xi1>
  %alloc_2 = memref.alloc() : memref<1024xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_1]] to %[[VAL_2]] step %[[VAL_0]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]]] : memref<1024xi16>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]]] : memref<1024xi16>
  // CHECK: %[[dst:.*]] = arith.cmpi sle, %[[src0]], %[[src1]] : i16
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]]] : memref<1024xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<1024xi16>, memref<1024xi16>) outs(%alloc_2 : memref<1024xi8>) compare_mode = <le>
  %alloc_3 = memref.alloc() : memref<1024xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<1024xi8>) outs(%alloc_3 : memref<1024xf16>)
  %alloc_4 = memref.alloc() : memref<1024xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<1024xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<1024xf16>, memref<1024xf16>) outs(%alloc_1 : memref<1024xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b16_ge() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1024 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<1024xi16>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<1024xi16>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<1024xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<1024xi16>
  %alloc_0 = memref.alloc() : memref<1024xi16>
  %alloc_1 = memref.alloc() : memref<1024xi1>
  %alloc_2 = memref.alloc() : memref<1024xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_1]] to %[[VAL_2]] step %[[VAL_0]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]]] : memref<1024xi16>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]]] : memref<1024xi16>
  // CHECK: %[[dst:.*]] = arith.cmpi sge, %[[src0]], %[[src1]] : i16
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]]] : memref<1024xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<1024xi16>, memref<1024xi16>) outs(%alloc_2 : memref<1024xi8>) compare_mode = <ge>
  %alloc_3 = memref.alloc() : memref<1024xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<1024xi8>) outs(%alloc_3 : memref<1024xf16>)
  %alloc_4 = memref.alloc() : memref<1024xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<1024xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<1024xf16>, memref<1024xf16>) outs(%alloc_1 : memref<1024xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b16_eq() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1024 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<1024xi16>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<1024xi16>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<1024xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<1024xi16>
  %alloc_0 = memref.alloc() : memref<1024xi16>
  %alloc_1 = memref.alloc() : memref<1024xi1>
  %alloc_2 = memref.alloc() : memref<1024xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_1]] to %[[VAL_2]] step %[[VAL_0]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]]] : memref<1024xi16>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]]] : memref<1024xi16>
  // CHECK: %[[dst:.*]] = arith.cmpi eq, %[[src0]], %[[src1]] : i16
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]]] : memref<1024xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<1024xi16>, memref<1024xi16>) outs(%alloc_2 : memref<1024xi8>)
  %alloc_3 = memref.alloc() : memref<1024xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<1024xi8>) outs(%alloc_3 : memref<1024xf16>)
  %alloc_4 = memref.alloc() : memref<1024xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<1024xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<1024xf16>, memref<1024xf16>) outs(%alloc_1 : memref<1024xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b16_ne() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1024 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<1024xi16>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<1024xi16>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<1024xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<1024xi16>
  %alloc_0 = memref.alloc() : memref<1024xi16>
  %alloc_1 = memref.alloc() : memref<1024xi1>
  %alloc_2 = memref.alloc() : memref<1024xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_1]] to %[[VAL_2]] step %[[VAL_0]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]]] : memref<1024xi16>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]]] : memref<1024xi16>
  // CHECK: %[[dst:.*]] = arith.cmpi ne, %[[src0]], %[[src1]] : i16
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]]] : memref<1024xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<1024xi16>, memref<1024xi16>) outs(%alloc_2 : memref<1024xi8>) compare_mode = <ne>
  %alloc_3 = memref.alloc() : memref<1024xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<1024xi8>) outs(%alloc_3 : memref<1024xf16>)
  %alloc_4 = memref.alloc() : memref<1024xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<1024xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<1024xf16>, memref<1024xf16>) outs(%alloc_1 : memref<1024xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b64_lt() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1024 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<1024xi64>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<1024xi64>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<1024xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<1024xi64>
  %alloc_0 = memref.alloc() : memref<1024xi64>
  %alloc_1 = memref.alloc() : memref<1024xi1>
  %alloc_2 = memref.alloc() : memref<1024xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_1]] to %[[VAL_2]] step %[[VAL_0]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]]] : memref<1024xi64>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]]] : memref<1024xi64>
  // CHECK: %[[dst:.*]] = arith.cmpi slt, %[[src0]], %[[src1]] : i64
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]]] : memref<1024xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<1024xi64>, memref<1024xi64>) outs(%alloc_2 : memref<1024xi8>) compare_mode = <lt>
  %alloc_3 = memref.alloc() : memref<1024xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<1024xi8>) outs(%alloc_3 : memref<1024xf16>)
  %alloc_4 = memref.alloc() : memref<1024xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<1024xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<1024xf16>, memref<1024xf16>) outs(%alloc_1 : memref<1024xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b64_gt() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1024 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<1024xi64>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<1024xi64>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<1024xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<1024xi64>
  %alloc_0 = memref.alloc() : memref<1024xi64>
  %alloc_1 = memref.alloc() : memref<1024xi1>
  %alloc_2 = memref.alloc() : memref<1024xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_1]] to %[[VAL_2]] step %[[VAL_0]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]]] : memref<1024xi64>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]]] : memref<1024xi64>
  // CHECK: %[[dst:.*]] = arith.cmpi sgt, %[[src0]], %[[src1]] : i64
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]]] : memref<1024xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<1024xi64>, memref<1024xi64>) outs(%alloc_2 : memref<1024xi8>) compare_mode = <gt>
  %alloc_3 = memref.alloc() : memref<1024xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<1024xi8>) outs(%alloc_3 : memref<1024xf16>)
  %alloc_4 = memref.alloc() : memref<1024xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<1024xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<1024xf16>, memref<1024xf16>) outs(%alloc_1 : memref<1024xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b64_le() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1024 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<1024xi64>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<1024xi64>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<1024xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<1024xi64>
  %alloc_0 = memref.alloc() : memref<1024xi64>
  %alloc_1 = memref.alloc() : memref<1024xi1>
  %alloc_2 = memref.alloc() : memref<1024xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_1]] to %[[VAL_2]] step %[[VAL_0]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]]] : memref<1024xi64>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]]] : memref<1024xi64>
  // CHECK: %[[dst:.*]] = arith.cmpi sle, %[[src0]], %[[src1]] : i64
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]]] : memref<1024xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<1024xi64>, memref<1024xi64>) outs(%alloc_2 : memref<1024xi8>) compare_mode = <le>
  %alloc_3 = memref.alloc() : memref<1024xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<1024xi8>) outs(%alloc_3 : memref<1024xf16>)
  %alloc_4 = memref.alloc() : memref<1024xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<1024xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<1024xf16>, memref<1024xf16>) outs(%alloc_1 : memref<1024xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b64_ge() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1024 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<1024xi64>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<1024xi64>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<1024xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<1024xi64>
  %alloc_0 = memref.alloc() : memref<1024xi64>
  %alloc_1 = memref.alloc() : memref<1024xi1>
  %alloc_2 = memref.alloc() : memref<1024xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_1]] to %[[VAL_2]] step %[[VAL_0]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]]] : memref<1024xi64>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]]] : memref<1024xi64>
  // CHECK: %[[dst:.*]] = arith.cmpi sge, %[[src0]], %[[src1]] : i64
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]]] : memref<1024xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<1024xi64>, memref<1024xi64>) outs(%alloc_2 : memref<1024xi8>) compare_mode = <ge>
  %alloc_3 = memref.alloc() : memref<1024xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<1024xi8>) outs(%alloc_3 : memref<1024xf16>)
  %alloc_4 = memref.alloc() : memref<1024xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<1024xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<1024xf16>, memref<1024xf16>) outs(%alloc_1 : memref<1024xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b64_eq() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1024 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<1024xi64>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<1024xi64>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<1024xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<1024xi64>
  %alloc_0 = memref.alloc() : memref<1024xi64>
  %alloc_1 = memref.alloc() : memref<1024xi1>
  %alloc_2 = memref.alloc() : memref<1024xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_1]] to %[[VAL_2]] step %[[VAL_0]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]]] : memref<1024xi64>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]]] : memref<1024xi64>
  // CHECK: %[[dst:.*]] = arith.cmpi eq, %[[src0]], %[[src1]] : i64
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]]] : memref<1024xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<1024xi64>, memref<1024xi64>) outs(%alloc_2 : memref<1024xi8>)
  %alloc_3 = memref.alloc() : memref<1024xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<1024xi8>) outs(%alloc_3 : memref<1024xf16>)
  %alloc_4 = memref.alloc() : memref<1024xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<1024xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<1024xf16>, memref<1024xf16>) outs(%alloc_1 : memref<1024xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b64_ne() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1024 : index
  // CHECK: %[[ALLOC_SRC0:.*]] = memref.alloc() : memref<1024xi64>
  // CHECK: %[[ALLOC_SRC1:.*]] = memref.alloc() : memref<1024xi64>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<1024xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %alloc = memref.alloc() : memref<1024xi64>
  %alloc_0 = memref.alloc() : memref<1024xi64>
  %alloc_1 = memref.alloc() : memref<1024xi1>
  %alloc_2 = memref.alloc() : memref<1024xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_1]] to %[[VAL_2]] step %[[VAL_0]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC0]][%[[arg0]]] : memref<1024xi64>
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_SRC1]][%[[arg0]]] : memref<1024xi64>
  // CHECK: %[[dst:.*]] = arith.cmpi ne, %[[src0]], %[[src1]] : i64
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]]] : memref<1024xi8>
  hivm.hir.vcmp ins(%alloc, %alloc_0 : memref<1024xi64>, memref<1024xi64>) outs(%alloc_2 : memref<1024xi8>) compare_mode = <ne>
  %alloc_3 = memref.alloc() : memref<1024xf16>
  hivm.hir.vcast ins(%alloc_2 : memref<1024xi8>) outs(%alloc_3 : memref<1024xf16>)
  %alloc_4 = memref.alloc() : memref<1024xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_4 : memref<1024xf16>)
  hivm.hir.vcmp ins(%alloc_3, %alloc_4 : memref<1024xf16>, memref<1024xf16>) outs(%alloc_1 : memref<1024xi1>) compare_mode = <ne>
  return
}

// -----
func.func @test_vcmp_b64_eq_vs() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 2 : i64
  // CHECK: %[[ALLOC_SRC:.*]] = memref.alloc() : memref<1xi64>
  // CHECK: %[[ALLOC_DST1:.*]] = memref.alloc() : memref<1xi8>
  %cst = arith.constant 0.000000e+00 : f16
  %c2_i64 = arith.constant 2 : i64
  %alloc = memref.alloc() : memref<1xi64>
  %alloc_0 = memref.alloc() : memref<1xi1>
  %alloc_1 = memref.alloc() : memref<1xi8>
  // CHECK: scf.for %[[arg0:.*]] = %[[VAL_0]] to %[[VAL_1]] step %[[VAL_1]]
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC_SRC]][%[[arg0]]] : memref<1xi64>
  // CHECK: %[[dst:.*]] = arith.cmpi eq, %[[src0]], %[[VAL_2]] : i64
  // CHECK: %[[dst1:.*]] = arith.extui %[[dst]] : i1 to i8
  // CHECK: memref.store %[[dst1]], %[[ALLOC_DST1]][%[[arg0]]] : memref<1xi8>
  hivm.hir.vcmp ins(%alloc, %c2_i64 : memref<1xi64>, i64) outs(%alloc_1 : memref<1xi8>)
  %alloc_2 = memref.alloc() : memref<1xf16>
  hivm.hir.vcast ins(%alloc_1 : memref<1xi8>) outs(%alloc_2 : memref<1xf16>)
  %alloc_3 = memref.alloc() : memref<1xf16>
  hivm.hir.vbrc ins(%cst : f16) outs(%alloc_3 : memref<1xf16>)
  hivm.hir.vcmp ins(%alloc_2, %alloc_3 : memref<1xf16>, memref<1xf16>) outs(%alloc_0 : memref<1xi1>) compare_mode = <ne>
  return
}

//===----------------------------------------------------------------------===//
// Test VShl Decompose MemRef
//===----------------------------------------------------------------------===//
// -----
func.func @test_vshl_b64() {
   %allocIn0 = memref.alloc() : memref<64x8xi64>
   %allocOut = memref.alloc() : memref<64x8xi64>
   %cst = arith.constant 2 : i64
   // CHECK-DAG: %[[cst:.*]] = arith.constant 2 : i64
   // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
   // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
   // CHECK: %[[src0:.*]] = memref.load {{.*}}[%[[arg0]], %[[arg1]]]
   // CHECK: %[[dst:.*]] = arith.shli %[[src0]], %[[cst:.*]] : i64
   // CHECK: memref.store %[[dst]],{{.*}}[%[[arg0]], %[[arg1]]] : memref<64x8xi64>
   hivm.hir.vshl ins(%allocIn0, %cst : memref<64x8xi64>, i64) outs(%allocOut : memref<64x8xi64>)
   return
}

//===----------------------------------------------------------------------===//
// Test VShr Decompose MemRef
//===----------------------------------------------------------------------===//
// -----
func.func @test_vshr_b64() {
   %allocIn0 = memref.alloc() : memref<64x8xi64>
   %allocOut = memref.alloc() : memref<64x8xi64>
   %cst = arith.constant 2 : i64
   // CHECK-DAG: %[[cst:.*]] = arith.constant 2 : i64
   // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
   // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
   // CHECK: %[[src0:.*]] = memref.load {{.*}}[%[[arg0]], %[[arg1]]]
   // CHECK: %[[dst:.*]] = arith.shrsi %[[src0]], %[[cst:.*]] : i64
   // CHECK: memref.store %[[dst]],{{.*}}[%[[arg0]], %[[arg1]]] : memref<64x8xi64>
   hivm.hir.vshr ins(%allocIn0, %cst : memref<64x8xi64>, i64) outs(%allocOut : memref<64x8xi64>)
   return
}

//===----------------------------------------------------------------------===//
// Test Vmin Decompose MemRef
//===----------------------------------------------------------------------===//
// -----
func.func @test_vmin_b64() {
   %allocIn0 = memref.alloc() : memref<64xi64>
   %allocIn1 = memref.alloc() : memref<64xi64>
   %allocOut = memref.alloc() : memref<64xi64>
   // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
   // CHECK: %[[src0:.*]] = memref.load {{.*}}[%[[arg0]]]
   // CHECK: %[[src1:.*]] = memref.load {{.*}}[%[[arg0]]]
   // CHECK: %[[dst:.*]] = arith.minsi %[[src0]], %[[src1]] : i64
   // CHECK: memref.store %[[dst]],{{.*}}[%[[arg0]]] : memref<64xi64>
   hivm.hir.vmin ins(%allocIn0, %allocIn1 : memref<64xi64>, memref<64xi64>) outs(%allocOut : memref<64xi64>)
   return
}

//===----------------------------------------------------------------------===//
// Test Vmax Decompose MemRef
//===----------------------------------------------------------------------===//
// -----
func.func @test_vmax_b64() {
   %allocIn0 = memref.alloc() : memref<64xi64>
   %allocIn1 = memref.alloc() : memref<64xi64>
   %allocOut = memref.alloc() : memref<64xi64>
   // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
   // CHECK: %[[src0:.*]] = memref.load {{.*}}[%[[arg0]]]
   // CHECK: %[[src1:.*]] = memref.load {{.*}}[%[[arg0]]]
   // CHECK: %[[dst:.*]] = arith.maxsi %[[src0]], %[[src1]] : i64
   // CHECK: memref.store %[[dst]],{{.*}}[%[[arg0]]] : memref<64xi64>
   hivm.hir.vmax ins(%allocIn0, %allocIn1 : memref<64xi64>, memref<64xi64>) outs(%allocOut : memref<64xi64>)
   return
}

//===----------------------------------------------------------------------===//
// Test VReduce Decompose MemRef
//===----------------------------------------------------------------------===//
// -----
func.func @test_reduce_sum_ar_b64() {
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant 0 : i64
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<24x32xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<24x1xi64>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]] : memref<24x32xi64>
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg1]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[arg0]], %[[CST0]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[arg0]], %[[CST0]]] : memref<24x1xi64>
  // CHECK: %[[dst:.*]] = arith.addi %[[src0]], %[[src1]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]], %[[CST0]]] : memref<24x1xi64>
  %src = memref.alloc() : memref<24x32xi64>
  %dst = memref.alloc() : memref<24x1xi64>
  hivm.hir.vreduce <sum> ins(%src : memref<24x32xi64>) outs(%dst : memref<24x1xi64>) reduce_dims = [1]
  return
}

// -----
func.func @test_reduce_min_ar_b64() {
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant 9223372036854775807 : i64
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<24x32xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<24x1xi64>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]] : memref<24x32xi64>
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg1]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[arg0]], %[[CST0]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[arg0]], %[[CST0]]] : memref<24x1xi64>
  // CHECK: %[[dst:.*]] = arith.minsi %[[src0]], %[[src1]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]], %[[CST0]]] : memref<24x1xi64>
  %src = memref.alloc() : memref<24x32xi64>
  %dst = memref.alloc() : memref<24x1xi64>
  hivm.hir.vreduce <min> ins(%src : memref<24x32xi64>) outs(%dst : memref<24x1xi64>) reduce_dims = [1]
  return
}

// -----
func.func @test_reduce_max_ar_b64() {
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant -9223372036854775808 : i64
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<24x32xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<24x1xi64>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]] : memref<24x32xi64>
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg1]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[arg0]], %[[CST0]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[arg0]], %[[CST0]]] : memref<24x1xi64>
  // CHECK: %[[dst:.*]] = arith.maxsi %[[src0]], %[[src1]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]], %[[CST0]]] : memref<24x1xi64>
  %src = memref.alloc() : memref<24x32xi64>
  %dst = memref.alloc() : memref<24x1xi64>
  hivm.hir.vreduce <max> ins(%src : memref<24x32xi64>) outs(%dst : memref<24x1xi64>) reduce_dims = [1]
  return
}

// -----
func.func @test_reduce_min_with_index_int64() {
  // CHECK-DAG: %[[CST_INDEX_INIT:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant 9223372036854775807 : i64
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x2xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x2xi64>
  // CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: memref.store %[[CST_INDEX_INIT]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[src2:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst0:.*]] = arith.cmpi sgt, %[[src1]], %[[src0]] : i64
  // CHECK: %[[dst1:.*]] = arith.index_cast %[[arg0]] : index to i32
  // CHECK: %[[dst2:.*]] = arith.select %[[dst0]], %[[dst1]], %[[src2]] : i32
  // CHECK: %[[dst3:.*]] = arith.minsi %[[src0]], %[[src1]] : i64
  // CHECK: memref.store %[[dst3]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x2xi64>
  // CHECK: memref.store %[[dst2]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi64>
  %dst1 = memref.alloc() : memref<1x2xi64>
  %dst2 = memref.alloc() : memref<1x2xi32>
  hivm.hir.vreduce <min_with_index_left> ins(%src : memref<2x2xi64>) outs(%dst1, %dst2 : memref<1x2xi64>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_min_with_index_int32() {
  // CHECK-DAG: %[[CST_INDEX_INIT:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant 2147483647 : i32
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x2xi32>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: memref.store %[[CST_INDEX_INIT]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[src2:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst0:.*]] = arith.cmpi sgt, %[[src1]], %[[src0]] : i32
  // CHECK: %[[dst1:.*]] = arith.index_cast %[[arg0]] : index to i32
  // CHECK: %[[dst2:.*]] = arith.select %[[dst0]], %[[dst1]], %[[src2]] : i32
  // CHECK: %[[dst3:.*]] = arith.minsi %[[src0]], %[[src1]] : i32
  // CHECK: memref.store %[[dst3]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  // CHECK: memref.store %[[dst2]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi32>
  %dst1 = memref.alloc() : memref<1x2xi32>
  %dst2 = memref.alloc() : memref<1x2xi32>
  hivm.hir.vreduce <min_with_index_left> ins(%src : memref<2x2xi32>) outs(%dst1, %dst2 : memref<1x2xi32>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_min_with_index_int16() {
  // CHECK-DAG: %[[CST_INDEX_INIT:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant 32767 : i16
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x2xi16>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x2xi16>
  // CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: memref.store %[[CST_INDEX_INIT]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[src2:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst0:.*]] = arith.cmpi sgt, %[[src1]], %[[src0]] : i16
  // CHECK: %[[dst1:.*]] = arith.index_cast %[[arg0]] : index to i32
  // CHECK: %[[dst2:.*]] = arith.select %[[dst0]], %[[dst1]], %[[src2]] : i32
  // CHECK: %[[dst3:.*]] = arith.minsi %[[src0]], %[[src1]] : i16
  // CHECK: memref.store %[[dst3]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x2xi16>
  // CHECK: memref.store %[[dst2]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi16>
  %dst1 = memref.alloc() : memref<1x2xi16>
  %dst2 = memref.alloc() : memref<1x2xi32>
  hivm.hir.vreduce <min_with_index_left> ins(%src : memref<2x2xi16>) outs(%dst1, %dst2 : memref<1x2xi16>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_index_int64() {
  // CHECK-DAG: %[[CST_INDEX_INIT:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant -9223372036854775808 : i64
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x2xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x2xi64>
  // CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: memref.store %[[CST_INDEX_INIT]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[src2:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst0:.*]] = arith.cmpi slt, %[[src1]], %[[src0]] : i64
  // CHECK: %[[dst1:.*]] = arith.index_cast %[[arg0]] : index to i32
  // CHECK: %[[dst2:.*]] = arith.select %[[dst0]], %[[dst1]], %[[src2]] : i32
  // CHECK: %[[dst3:.*]] = arith.maxsi %[[src0]], %[[src1]] : i64
  // CHECK: memref.store %[[dst3]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x2xi64>
  // CHECK: memref.store %[[dst2]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi64>
  %dst1 = memref.alloc() : memref<1x2xi64>
  %dst2 = memref.alloc() : memref<1x2xi32>
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x2xi64>) outs(%dst1, %dst2 : memref<1x2xi64>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_index_int32() {
  // CHECK-DAG: %[[CST_INDEX_INIT:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant -2147483648 : i32
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x2xi32>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: memref.store %[[CST_INDEX_INIT]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[src2:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst0:.*]] = arith.cmpi slt, %[[src1]], %[[src0]] : i32
  // CHECK: %[[dst1:.*]] = arith.index_cast %[[arg0]] : index to i32
  // CHECK: %[[dst2:.*]] = arith.select %[[dst0]], %[[dst1]], %[[src2]] : i32
  // CHECK: %[[dst3:.*]] = arith.maxsi %[[src0]], %[[src1]] : i32
  // CHECK: memref.store %[[dst3]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  // CHECK: memref.store %[[dst2]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi32>
  %dst1 = memref.alloc() : memref<1x2xi32>
  %dst2 = memref.alloc() : memref<1x2xi32>
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x2xi32>) outs(%dst1, %dst2 : memref<1x2xi32>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_index_int16() {
  // CHECK-DAG: %[[CST_INDEX_INIT:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant -32768 : i16
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x2xi16>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x2xi16>
  // CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: memref.store %[[CST_INDEX_INIT]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[src2:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst0:.*]] = arith.cmpi slt, %[[src1]], %[[src0]] : i16
  // CHECK: %[[dst1:.*]] = arith.index_cast %[[arg0]] : index to i32
  // CHECK: %[[dst2:.*]] = arith.select %[[dst0]], %[[dst1]], %[[src2]] : i32
  // CHECK: %[[dst3:.*]] = arith.maxsi %[[src0]], %[[src1]] : i16
  // CHECK: memref.store %[[dst3]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x2xi16>
  // CHECK: memref.store %[[dst2]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi16>
  %dst1 = memref.alloc() : memref<1x2xi16>
  %dst2 = memref.alloc() : memref<1x2xi32>
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x2xi16>) outs(%dst1, %dst2 : memref<1x2xi16>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_min_with_index_int64_with_index_input() {
  // CHECK-DAG: %[[CST_INDEX_INIT:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant 9223372036854775807 : i64
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x2xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x2xi64>
  // CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: memref.store %[[CST_INDEX_INIT]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[src2:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst0:.*]] = arith.cmpi sgt, %[[src1]], %[[src0]] : i64
  // CHECK: %[[dst1:.*]] = arith.index_cast %[[arg0]] : index to i32
  // CHECK: %[[dst2:.*]] = arith.select %[[dst0]], %[[dst1]], %[[src2]] : i32
  // CHECK: %[[dst3:.*]] = arith.minsi %[[src0]], %[[src1]] : i64
  // CHECK: memref.store %[[dst3]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x2xi64>
  // CHECK: memref.store %[[dst2]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  // CHECK: scf.for %[[arg2:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[idx:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg2]]] : memref<1x2xi32>
  // CHECK: %[[idx0:.*]] = arith.index_cast %[[idx]] : i32 to index
  // CHECK: %[[idx1:.*]] = memref.load %[[ALLOC_IDX:.*]][%[[idx0]], %[[arg2]]] : memref<2x2xi32>
  // CHECK: memref.store %[[idx1]], %[[ALLOC_1]][%[[CST0]], %[[arg2]]] : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi64>
  %idx = memref.alloc() : memref<2x2xi32>
  %dst1 = memref.alloc() : memref<1x2xi64>
  %dst2 = memref.alloc() : memref<1x2xi32>
  hivm.hir.vreduce <min_with_index_left> ins(%src : memref<2x2xi64>) indices(%idx : memref<2x2xi32>) outs(%dst1, %dst2 : memref<1x2xi64>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_min_with_index_int32_with_index_input() {
  // CHECK-DAG: %[[CST_INDEX_INIT:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant 2147483647 : i32
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x2xi32>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: memref.store %[[CST_INDEX_INIT]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[src2:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst0:.*]] = arith.cmpi sgt, %[[src1]], %[[src0]] : i32
  // CHECK: %[[dst1:.*]] = arith.index_cast %[[arg0]] : index to i32
  // CHECK: %[[dst2:.*]] = arith.select %[[dst0]], %[[dst1]], %[[src2]] : i32
  // CHECK: %[[dst3:.*]] = arith.minsi %[[src0]], %[[src1]] : i32
  // CHECK: memref.store %[[dst3]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  // CHECK: memref.store %[[dst2]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  // CHECK: scf.for %[[arg2:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[idx:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg2]]] : memref<1x2xi32>
  // CHECK: %[[idx0:.*]] = arith.index_cast %[[idx]] : i32 to index
  // CHECK: %[[idx1:.*]] = memref.load %[[ALLOC_IDX:.*]][%[[idx0]], %[[arg2]]] : memref<2x2xi32>
  // CHECK: memref.store %[[idx1]], %[[ALLOC_1]][%[[CST0]], %[[arg2]]] : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi32>
  %idx = memref.alloc() : memref<2x2xi32>
  %dst1 = memref.alloc() : memref<1x2xi32>
  %dst2 = memref.alloc() : memref<1x2xi32>
  hivm.hir.vreduce <min_with_index_left> ins(%src : memref<2x2xi32>) indices(%idx : memref<2x2xi32>) outs(%dst1, %dst2 : memref<1x2xi32>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_min_with_index_int16_with_index_input() {
  // CHECK-DAG: %[[CST_INDEX_INIT:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant 32767 : i16
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x2xi16>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x2xi16>
  // CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: memref.store %[[CST_INDEX_INIT]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[src2:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst0:.*]] = arith.cmpi sgt, %[[src1]], %[[src0]] : i16
  // CHECK: %[[dst1:.*]] = arith.index_cast %[[arg0]] : index to i32
  // CHECK: %[[dst2:.*]] = arith.select %[[dst0]], %[[dst1]], %[[src2]] : i32
  // CHECK: %[[dst3:.*]] = arith.minsi %[[src0]], %[[src1]] : i16
  // CHECK: memref.store %[[dst3]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x2xi16>
  // CHECK: memref.store %[[dst2]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  // CHECK: scf.for %[[arg2:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[idx:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg2]]] : memref<1x2xi32>
  // CHECK: %[[idx0:.*]] = arith.index_cast %[[idx]] : i32 to index
  // CHECK: %[[idx1:.*]] = memref.load %[[ALLOC_IDX:.*]][%[[idx0]], %[[arg2]]] : memref<2x2xi32>
  // CHECK: memref.store %[[idx1]], %[[ALLOC_1]][%[[CST0]], %[[arg2]]] : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi16>
  %idx = memref.alloc() : memref<2x2xi32>
  %dst1 = memref.alloc() : memref<1x2xi16>
  %dst2 = memref.alloc() : memref<1x2xi32>
  hivm.hir.vreduce <min_with_index_left> ins(%src : memref<2x2xi16>) indices(%idx : memref<2x2xi32>) outs(%dst1, %dst2 : memref<1x2xi16>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_index_int64_with_index_input() {
  // CHECK-DAG: %[[CST_INDEX_INIT:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant -9223372036854775808 : i64
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x2xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x2xi64>
  // CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: memref.store %[[CST_INDEX_INIT]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[src2:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst0:.*]] = arith.cmpi slt, %[[src1]], %[[src0]] : i64
  // CHECK: %[[dst1:.*]] = arith.index_cast %[[arg0]] : index to i32
  // CHECK: %[[dst2:.*]] = arith.select %[[dst0]], %[[dst1]], %[[src2]] : i32
  // CHECK: %[[dst3:.*]] = arith.maxsi %[[src0]], %[[src1]] : i64
  // CHECK: memref.store %[[dst3]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x2xi64>
  // CHECK: memref.store %[[dst2]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  // CHECK: scf.for %[[arg2:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[idx:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg2]]] : memref<1x2xi32>
  // CHECK: %[[idx0:.*]] = arith.index_cast %[[idx]] : i32 to index
  // CHECK: %[[idx1:.*]] = memref.load %[[ALLOC_IDX:.*]][%[[idx0]], %[[arg2]]] : memref<2x2xi32>
  // CHECK: memref.store %[[idx1]], %[[ALLOC_1]][%[[CST0]], %[[arg2]]] : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi64>
  %idx = memref.alloc() : memref<2x2xi32>
  %dst1 = memref.alloc() : memref<1x2xi64>
  %dst2 = memref.alloc() : memref<1x2xi32>
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x2xi64>) indices(%idx : memref<2x2xi32>) outs(%dst1, %dst2 : memref<1x2xi64>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_index_int32_with_index_input() {
  // CHECK-DAG: %[[CST_INDEX_INIT:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant -2147483648 : i32
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x2xi32>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: memref.store %[[CST_INDEX_INIT]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[src2:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst0:.*]] = arith.cmpi slt, %[[src1]], %[[src0]] : i32
  // CHECK: %[[dst1:.*]] = arith.index_cast %[[arg0]] : index to i32
  // CHECK: %[[dst2:.*]] = arith.select %[[dst0]], %[[dst1]], %[[src2]] : i32
  // CHECK: %[[dst3:.*]] = arith.maxsi %[[src0]], %[[src1]] : i32
  // CHECK: memref.store %[[dst3]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  // CHECK: memref.store %[[dst2]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  // CHECK: scf.for %[[arg2:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[idx:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg2]]] : memref<1x2xi32>
  // CHECK: %[[idx0:.*]] = arith.index_cast %[[idx]] : i32 to index
  // CHECK: %[[idx1:.*]] = memref.load %[[ALLOC_IDX:.*]][%[[idx0]], %[[arg2]]] : memref<2x2xi32>
  // CHECK: memref.store %[[idx1]], %[[ALLOC_1]][%[[CST0]], %[[arg2]]] : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi32>
  %idx = memref.alloc() : memref<2x2xi32>
  %dst1 = memref.alloc() : memref<1x2xi32>
  %dst2 = memref.alloc() : memref<1x2xi32>
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x2xi32>) indices(%idx : memref<2x2xi32>) outs(%dst1, %dst2 : memref<1x2xi32>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_index_int16_with_index_input() {
  // CHECK-DAG: %[[CST_INDEX_INIT:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant -32768 : i16
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x2xi16>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x2xi16>
  // CHECK: %[[ALLOC_1:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: memref.store %[[CST_INDEX_INIT]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[src2:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst0:.*]] = arith.cmpi slt, %[[src1]], %[[src0]] : i16
  // CHECK: %[[dst1:.*]] = arith.index_cast %[[arg0]] : index to i32
  // CHECK: %[[dst2:.*]] = arith.select %[[dst0]], %[[dst1]], %[[src2]] : i32
  // CHECK: %[[dst3:.*]] = arith.maxsi %[[src0]], %[[src1]] : i16
  // CHECK: memref.store %[[dst3]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x2xi16>
  // CHECK: memref.store %[[dst2]], %[[ALLOC_1]][%[[CST0]], %[[arg1]]] : memref<1x2xi32>
  // CHECK: scf.for %[[arg2:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[idx:.*]] = memref.load %[[ALLOC_1]][%[[CST0]], %[[arg2]]] : memref<1x2xi32>
  // CHECK: %[[idx0:.*]] = arith.index_cast %[[idx]] : i32 to index
  // CHECK: %[[idx1:.*]] = memref.load %[[ALLOC_IDX:.*]][%[[idx0]], %[[arg2]]] : memref<2x2xi32>
  // CHECK: memref.store %[[idx1]], %[[ALLOC_1]][%[[CST0]], %[[arg2]]] : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi16>
  %idx = memref.alloc() : memref<2x2xi32>
  %dst1 = memref.alloc() : memref<1x2xi16>
  %dst2 = memref.alloc() : memref<1x2xi32>
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x2xi16>) indices(%idx : memref<2x2xi32>) outs(%dst1, %dst2 : memref<1x2xi16>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_sum_ra_b64() {
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant 0 : i64
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<24x32xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x32xi64>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst:.*]] = arith.addi %[[src0]], %[[src1]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x32xi64>
  %src = memref.alloc() : memref<24x32xi64>
  %dst = memref.alloc() : memref<1x32xi64>
  hivm.hir.vreduce <sum> ins(%src : memref<24x32xi64>) outs(%dst : memref<1x32xi64>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_min_ra_b64() {
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant 9223372036854775807 : i64
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<24x32xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x32xi64>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst:.*]] = arith.minsi %[[src0]], %[[src1]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x32xi64>
  %src = memref.alloc() : memref<24x32xi64>
  %dst = memref.alloc() : memref<1x32xi64>
  hivm.hir.vreduce <min> ins(%src : memref<24x32xi64>) outs(%dst : memref<1x32xi64>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_ra_b64() {
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant -9223372036854775808 : i64
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<24x32xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1x32xi64>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: scf.for %[[arg1:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]], %[[arg1]]]
  // CHECK: %[[dst:.*]] = arith.maxsi %[[src0]], %[[src1]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[CST0]], %[[arg1]]] : memref<1x32xi64>
  %src = memref.alloc() : memref<24x32xi64>
  %dst = memref.alloc() : memref<1x32xi64>
  hivm.hir.vreduce <max> ins(%src : memref<24x32xi64>) outs(%dst : memref<1x32xi64>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_sum_r_b64() {
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant 0 : i64
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<32xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1xi64>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]]]
  // CHECK: %[[dst:.*]] = arith.addi %[[src0]], %[[src1]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[CST0]]] : memref<1xi64>
  %src = memref.alloc() : memref<32xi64>
  %dst = memref.alloc() : memref<1xi64>
  hivm.hir.vreduce <sum> ins(%src : memref<32xi64>) outs(%dst : memref<1xi64>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_min_r_b64() {
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant 9223372036854775807 : i64
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<32xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1xi64>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]]]
  // CHECK: %[[dst:.*]] = arith.minsi %[[src0]], %[[src1]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[CST0]]] : memref<1xi64>
  %src = memref.alloc() : memref<32xi64>
  %dst = memref.alloc() : memref<1xi64>
  hivm.hir.vreduce <min> ins(%src : memref<32xi64>) outs(%dst : memref<1xi64>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_r_b64() {
  // CHECK-DAG: %[[CST_VALUE_INIT:.*]] = arith.constant -9223372036854775808 : i64
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<32xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<1xi64>
  // CHECK: scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}}
  // CHECK: %[[src0:.*]] = memref.load %[[ALLOC]][%[[arg0]]]
  // CHECK: %[[isFirst:.*]] = arith.cmpi eq, %[[arg0]], %[[CST0]]
  // CHECK: scf.if %[[isFirst]] {
  // CHECK: memref.store %[[CST_VALUE_INIT]], %[[ALLOC_0]][%[[CST0]]]
  // CHECK: }
  // CHECK: %[[src1:.*]] = memref.load %[[ALLOC_0]][%[[CST0]]]
  // CHECK: %[[dst:.*]] = arith.maxsi %[[src0]], %[[src1]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[CST0]]] : memref<1xi64>
  %src = memref.alloc() : memref<32xi64>
  %dst = memref.alloc() : memref<1xi64>
  hivm.hir.vreduce <max> ins(%src : memref<32xi64>) outs(%dst : memref<1xi64>) reduce_dims = [0]
  return
}

//===----------------------------------------------------------------------===//
// Test VMod Decompose MemRef
//===----------------------------------------------------------------------===//
// -----
func.func @test_vmod_b64() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 8 : index
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 64 : index
  // CHECK: %[[VAL_4:.*]] = memref.alloc() : memref<64x8xi64>
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<64x8xi64>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<64x8xi64>
   %allocIn0 = memref.alloc() : memref<64x8xi64>
   %allocIn1 = memref.alloc() : memref<64x8xi64>
   %allocOut = memref.alloc() : memref<64x8xi64>
  // CHECK: scf.for %[[VAL_7:.*]] = %[[VAL_2]] to %[[VAL_3]] step %[[VAL_1]] {
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_2]] to %[[VAL_0]] step %[[VAL_1]] {
  // CHECK: %[[VAL_9:.*]] = memref.load %[[VAL_4]]{{\[}}%[[VAL_7]], %[[VAL_8]]] : memref<64x8xi64>
  // CHECK: %[[VAL_10:.*]] = memref.load %[[VAL_5]]{{\[}}%[[VAL_7]], %[[VAL_8]]] : memref<64x8xi64>
  // CHECK: %[[VAL_11:.*]] = arith.remsi %[[VAL_9]], %[[VAL_10]] : i64
  // CHECK: memref.store %[[VAL_11]], %[[VAL_6]]{{\[}}%[[VAL_7]], %[[VAL_8]]] : memref<64x8xi64>
    hivm.hir.vmod ins(%allocIn0, %allocIn1 : memref<64x8xi64>, memref<64x8xi64>) outs(%allocOut : memref<64x8xi64>)
   return
}

//===----------------------------------------------------------------------===//
// Test VInterleave Decompose MemRef
//===----------------------------------------------------------------------===//

// -----
// CHECK-LABEL:   func.func @test_decompose_vinterleave_b64(
// CHECK-SAME:              %[[SRC_0:.*]]: memref<16xi64>, %[[SRC_1:.*]]: memref<16xi64>, %[[DST:.*]]: memref<32xi64>) {
// CHECK-DAG:           %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:           %[[C1:.*]] = arith.constant 1 : index
// CHECK:           scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}} {
// CHECK:             %[[VAL_0:.*]] = memref.load {{.*}}[%[[arg0]]] : memref<16xi64>
// CHECK:             %[[VAL_1:.*]] = memref.load {{.*}}[%[[arg0]]] : memref<16xi64>
// CHECK:             %[[arg1:.*]] = arith.muli %[[arg0]], %[[C2]] : index
// CHECK:             %[[arg2:.*]] = arith.addi %[[arg1]], %[[C1]] : index
// CHECK:             memref.store %[[VAL_0]], %[[DST]][%[[arg1]]] : memref<32xi64>
// CHECK:             memref.store %[[VAL_1]], %[[DST]][%[[arg2]]] : memref<32xi64>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_decompose_vinterleave_b64(%src0: memref<16xi64>,
                                          %src1: memref<16xi64>,
                                          %dst: memref<32xi64>) {
  hivm.hir.vinterleave ins(%src0, %src1: memref<16xi64>, memref<16xi64>)
                       outs(%dst: memref<32xi64>)
                       interleave_channel_nums = 2

  return
}

//===----------------------------------------------------------------------===//
// Test VDeinterleave Decompose MemRef
//===----------------------------------------------------------------------===//

// -----
// CHECK-LABEL:   func.func @test_decompose_vdeinterleave_b64(
// CHECK-SAME:              %[[SRC:.*]]: memref<32xi64>, %[[EVEN:.*]]: memref<16xi64>, %[[ODD:.*]]: memref<16xi64>) {
// CHECK-DAG:           %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG:           %[[C1:.*]] = arith.constant 1 : index
// CHECK:           scf.for %[[arg0:.*]] = {{.*}} to {{.*}} step {{.*}} {
// CHECK:             %[[arg1:.*]] = arith.muli %[[arg0]], %[[C2]] : index
// CHECK:             %[[VAL_0:.*]] = memref.load {{.*}}[%[[arg1]]] : memref<32xi64>
// CHECK:             memref.store %[[VAL_0]], %[[EVEN]][%[[arg0]]] : memref<16xi64>
// CHECK:             %[[arg2:.*]] = arith.addi %[[arg:.*]], %[[C1]] : index
// CHECK:             %[[VAL_1:.*]] = memref.load {{.*}}[%[[arg2]]] : memref<32xi64>
// CHECK:             memref.store %[[VAL_1]], %[[ODD]][%[[arg0]]] : memref<16xi64>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_decompose_vdeinterleave_b64(%src: memref<32xi64>, %dst_even: memref<16xi64>,
                                            %dst_odd: memref<16xi64>) {
  hivm.hir.vdeinterleave ins(%src: memref<32xi64>)
                         outs(%dst_even, %dst_odd: memref<16xi64>, memref<16xi64>)
                         index_mode = <ALL_CHANNELS>

  return
}

// -----
// CHECK-LABEL:   func.func @test_decompose_vdeinterleave_single_f16(
// CHECK-SAME:                                       %[[SRC:.*]]: memref<32xf16>,
// CHECK-SAME:                                       %[[EVEN:.*]]: memref<16xf16>,
// CHECK-SAME:                                       %[[ODD:.*]]: memref<16xf16>) {
// CHECK:           hivm.hir.vdeinterleave ins(%[[SRC]] : memref<32xf16>) outs(%[[EVEN]] : memref<16xf16>) index_mode = <CHANNEL_0>
// CHECK:           hivm.hir.vdeinterleave ins(%[[SRC]] : memref<32xf16>) outs(%[[ODD]] : memref<16xf16>) index_mode = <CHANNEL_1>
// CHECK:           return
// CHECK:         }
func.func @test_decompose_vdeinterleave_single_f16(%src: memref<32xf16>, %even_dst: memref<16xf16>,
                                                   %odd_dst: memref<16xf16>) {
  hivm.hir.vdeinterleave ins(%src: memref<32xf16>)
                             outs(%even_dst : memref<16xf16>)
                             channel_num = 2
                             index_mode = <CHANNEL_0>

  hivm.hir.vdeinterleave ins(%src: memref<32xf16>)
                             outs(%odd_dst: memref<16xf16>)
                             channel_num = 2
                             index_mode = <CHANNEL_1>

  return
}

// -----

// CHECK: scf.for
// CHECK: scf.for
// CHECK: scf.for
// CHECK: memref.load
// CHECK: memref.load
// CHECK: memref.load
// CHECK: arith.cmpf
// CHECK: arith.index_cast
// CHECK: arith.select
// CHECK: arith.minimumf
// CHECK: memref.store
// CHECK: memref.store
func.func @test_decompose_argmin_float(%src: memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xf16>
  hivm.hir.vreduce <min_with_index_left> ins(%src : memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xf16>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

//===----------------------------------------------------------------------===//
// Test VCumsum Decompose MemRef
//===----------------------------------------------------------------------===//
// -----
func.func @test_cumsum_1d_i16() {
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST16:.*]] = arith.constant 16 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<16xi16>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<16xi16>
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC]][%[[CST0]]] : memref<16xi16>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[CST0]]] : memref<16xi16>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST1]] to %[[CST16]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]]] : memref<16xi16>
  // CHECK: %[[arg1:.*]] = arith.subi %[[arg0]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg1]]] : memref<16xi16>
  // CHECK: %[[dst:.*]] = arith.addi %[[input]], %[[cum]] : i16
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]]] : memref<16xi16>
  %src = memref.alloc() : memref<16xi16>
  %dst = memref.alloc() : memref<16xi16>
  hivm.hir.vcumsum ins(%src : memref<16xi16>) outs(%dst : memref<16xi16>) cum_dims = [0] reverse = false
  return
}

// -----
func.func @test_cumsum_2d_i16() {
  // CHECK-DAG: %[[CST16:.*]] = arith.constant 16 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x16xi16>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<2x16xi16>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[CST2]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[CST0]]] : memref<2x16xi16>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[arg0]], %[[CST0]]] : memref<2x16xi16>
  // CHECK: scf.for %[[arg1:.*]] = %[[CST1]] to %[[CST16]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]] : memref<2x16xi16>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg1]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg0]], %[[pre]]] : memref<2x16xi16>
  // CHECK: %[[dst:.*]] = arith.addi %[[input]], %[[cum]] : i16
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]], %[[arg1]]] : memref<2x16xi16>
  %src = memref.alloc() : memref<2x16xi16>
  %dst = memref.alloc() : memref<2x16xi16>
  hivm.hir.vcumsum ins(%src : memref<2x16xi16>) outs(%dst : memref<2x16xi16>) cum_dims = [1] reverse = false
  return
}

// -----
func.func @test_cumsum_3d_f16() {
  // CHECK-DAG: %[[CST16:.*]] = arith.constant 16 : index
  // CHECK-DAG: %[[CST24:.*]] = arith.constant 24 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x24x16xf16>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<2x24x16xf16>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[CST2]] step %[[CST1]]
  // CHECK: scf.for %[[arg1:.*]] = %[[CST0]] to %[[CST24]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]], %[[CST0]]] : memref<2x24x16xf16>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[arg0]], %[[arg1]], %[[CST0]]] : memref<2x24x16xf16>
  // CHECK: scf.for %[[arg2:.*]] = %[[CST1]] to %[[CST16]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]], %[[arg2]]] : memref<2x24x16xf16>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg2]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg0]], %[[arg1]], %[[pre]]] : memref<2x24x16xf16>
  // CHECK: %[[dst:.*]] = arith.addf %[[input]], %[[cum]] : f16
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]], %[[arg1]], %[[arg2]]] : memref<2x24x16xf16>
  %src = memref.alloc() : memref<2x24x16xf16>
  %dst = memref.alloc() : memref<2x24x16xf16>
  hivm.hir.vcumsum ins(%src : memref<2x24x16xf16>) outs(%dst : memref<2x24x16xf16>) cum_dims = [2] reverse = false
  return
}

// -----
func.func @test_cumsum_1d_i64() {
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST16:.*]] = arith.constant 16 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<16xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<16xi64>
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC]][%[[CST0]]] : memref<16xi64>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[CST0]]] : memref<16xi64>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST1]] to %[[CST16]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]]] : memref<16xi64>
  // CHECK: %[[arg1:.*]] = arith.subi %[[arg0]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg1]]] : memref<16xi64>
  // CHECK: %[[dst:.*]] = arith.addi %[[input]], %[[cum]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]]] : memref<16xi64>
  %src = memref.alloc() : memref<16xi64>
  %dst = memref.alloc() : memref<16xi64>
  hivm.hir.vcumsum ins(%src : memref<16xi64>) outs(%dst : memref<16xi64>) cum_dims = [0] reverse = false
  return
}

// -----
func.func @test_cumsum_2d_i64() {
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST16:.*]] = arith.constant 16 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x16xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<2x16xi64>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[CST16]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC]][%[[CST0]], %[[arg0]]] : memref<2x16xi64>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[CST0]], %[[arg0]]] : memref<2x16xi64>
  // CHECK: scf.for %[[arg1:.*]] = %[[CST1]] to %[[CST2]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg1]], %[[arg0]]] : memref<2x16xi64>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg1]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[pre]], %[[arg0]]] : memref<2x16xi64>
  // CHECK: %[[dst:.*]] = arith.addi %[[input]], %[[cum]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg1]], %[[arg0]]] : memref<2x16xi64>
  %src = memref.alloc() : memref<2x16xi64>
  %dst = memref.alloc() : memref<2x16xi64>
  hivm.hir.vcumsum ins(%src : memref<2x16xi64>) outs(%dst : memref<2x16xi64>) cum_dims = [0] reverse = false
  return
}

// -----
func.func @test_cumsum_3d_i64() {
  // CHECK-DAG: %[[CST24:.*]] = arith.constant 24 : index
  // CHECK-DAG: %[[CST16:.*]] = arith.constant 16 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x24x16xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<2x24x16xi64>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[CST2]] step %[[CST1]]
  // CHECK: scf.for %[[arg1:.*]] = %[[CST0]] to %[[CST16]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[CST0]], %[[arg1]]] : memref<2x24x16xi64>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[arg0]], %[[CST0]], %[[arg1]]] : memref<2x24x16xi64>
  // CHECK: scf.for %[[arg2:.*]] = %[[CST1]] to %[[CST24]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg2]], %[[arg1]]] : memref<2x24x16xi64>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg2]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg0]], %[[pre]], %[[arg1]]] : memref<2x24x16xi64>
  // CHECK: %[[dst:.*]] = arith.addi %[[input]], %[[cum]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]], %[[arg2]], %[[arg1]]] : memref<2x24x16xi64>
  %src = memref.alloc() : memref<2x24x16xi64>
  %dst = memref.alloc() : memref<2x24x16xi64>
  hivm.hir.vcumsum ins(%src : memref<2x24x16xi64>) outs(%dst : memref<2x24x16xi64>) cum_dims = [1] reverse = false
  return
}

// -----
func.func @test_cumsum_1d_dynshape_lastdim(%src : memref<?xi32>, %dst : memref<?xi32>) {
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC:.*]][%[[CST0]]] : memref<?xi32>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0:.*]][%[[CST0]]] : memref<?xi32>
  // CHECK: %[[dyndim:.*]] = memref.dim %[[ALLOC_0]], %[[CST0]] : memref<?xi32>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST1]] to %[[dyndim]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]]] : memref<?xi32>
  // CHECK: %[[arg1:.*]] = arith.subi %[[arg0]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg1]]] : memref<?xi32>
  // CHECK: %[[dst:.*]] = arith.addi %[[input]], %[[cum]] : i32
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]]] : memref<?xi32>
  hivm.hir.vcumsum ins(%src : memref<?xi32>) outs(%dst : memref<?xi32>) cum_dims = [0] reverse = false
  return
}

// -----
func.func @test_cumsum_2d_dynshape_highdim(%src : memref<?x?xi64>, %dst : memref<?x?xi64>) {
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK: %[[dyndim1:.*]] = memref.dim %[[ALLOC_0:.*]], %[[CST1]] : memref<?x?xi64>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[dyndim1]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC:.*]][%[[CST0]], %[[arg0]]] : memref<?x?xi64>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[CST0]], %[[arg0]]] : memref<?x?xi64>
  // CHECK: %[[dyndim0:.*]] = memref.dim %[[ALLOC_0]], %[[CST0]] : memref<?x?xi64>
  // CHECK: scf.for %[[arg1:.*]] = %[[CST1]] to %[[dyndim0]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg1]], %[[arg0]]] : memref<?x?xi64>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg1]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[pre]], %[[arg0]]] : memref<?x?xi64>
  // CHECK: %[[dst:.*]] = arith.addi %[[input]], %[[cum]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg1]], %[[arg0]]] : memref<?x?xi64>
  hivm.hir.vcumsum ins(%src : memref<?x?xi64>) outs(%dst : memref<?x?xi64>) cum_dims = [0] reverse = false
  return
}

// -----
func.func @test_cumsum_3d_dynshape_i64_highdim(%src : memref<?x?x?xi64>, %dst : memref<?x?x?xi64>) {
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[dyndim0:.*]] = memref.dim %[[ALLOC_0:.*]], %[[CST0]] : memref<?x?x?xi64>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[dyndim0]] step %[[CST1]]
  // CHECK: %[[dyndim2:.*]] = memref.dim %[[ALLOC_0]], %[[CST2]] : memref<?x?x?xi64>
  // CHECK: scf.for %[[arg1:.*]] = %[[CST0]] to %[[dyndim2]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC:.*]][%[[arg0]], %[[CST0]], %[[arg1]]] : memref<?x?x?xi64>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[arg0]], %[[CST0]], %[[arg1]]] : memref<?x?x?xi64>
  // CHECK: %[[dyndim1:.*]] = memref.dim %[[ALLOC_0]], %[[CST1]] : memref<?x?x?xi64>
  // CHECK: scf.for %[[arg2:.*]] = %[[CST1]] to %[[dyndim1]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg2]], %[[arg1]]] : memref<?x?x?xi64>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg2]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg0]], %[[pre]], %[[arg1]]] : memref<?x?x?xi64>
  // CHECK: %[[dst:.*]] = arith.addi %[[input]], %[[cum]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]], %[[arg2]], %[[arg1]]] : memref<?x?x?xi64>
  hivm.hir.vcumsum ins(%src : memref<?x?x?xi64>) outs(%dst : memref<?x?x?xi64>) cum_dims = [1] reverse = false
  return
}

// -----
func.func @test_cumsum_3d_synshape_f32_lastdim(%src : memref<?x?x?xf32>, %dst : memref<?x?x?xf32>) {
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[dyndim0:.*]] = memref.dim %[[ALLOC_0:.*]], %[[CST0]] : memref<?x?x?xf32>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[dyndim0]] step %[[CST1]]
  // CHECK: %[[dyndim1:.*]] = memref.dim %[[ALLOC_0]], %[[CST1]] : memref<?x?x?xf32>
  // CHECK: scf.for %[[arg1:.*]] = %[[CST0]] to %[[dyndim1]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC:.*]][%[[arg0]], %[[arg1]], %[[CST0]]] : memref<?x?x?xf32>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[arg0]], %[[arg1]], %[[CST0]]] : memref<?x?x?xf32>
  // CHECK: %[[dyndim2:.*]] = memref.dim %[[ALLOC_0]], %[[CST2]] : memref<?x?x?xf32>
  // CHECK: scf.for %[[arg2:.*]] = %[[CST1]] to %[[dyndim2]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]], %[[arg2]]] : memref<?x?x?xf32>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg2]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg0]], %[[arg1]], %[[pre]]] : memref<?x?x?xf32>
  // CHECK: %[[dst:.*]] = arith.addf %[[input]], %[[cum]] : f32
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]], %[[arg1]], %[[arg2]]] : memref<?x?x?xf32>
  hivm.hir.vcumsum ins(%src : memref<?x?x?xf32>) outs(%dst : memref<?x?x?xf32>) cum_dims = [2] reverse = false
  return
}

//===----------------------------------------------------------------------===//
// Test VCumprod Decompose MemRef
//===----------------------------------------------------------------------===//
// -----
func.func @test_cumprod_1d_i16() {
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST16:.*]] = arith.constant 16 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<16xi16>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<16xi16>
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC]][%[[CST0]]] : memref<16xi16>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[CST0]]] : memref<16xi16>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST1]] to %[[CST16]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]]] : memref<16xi16>
  // CHECK: %[[arg1:.*]] = arith.subi %[[arg0]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg1]]] : memref<16xi16>
  // CHECK: %[[dst:.*]] = arith.muli %[[input]], %[[cum]] : i16
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]]] : memref<16xi16>
  %src = memref.alloc() : memref<16xi16>
  %dst = memref.alloc() : memref<16xi16>
  hivm.hir.vcumprod ins(%src : memref<16xi16>) outs(%dst : memref<16xi16>) cum_dims = [0] reverse = false
  return
}

// -----
func.func @test_cumprod_2d_i16() {
  // CHECK-DAG: %[[CST16:.*]] = arith.constant 16 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x16xi16>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<2x16xi16>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[CST2]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[CST0]]] : memref<2x16xi16>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[arg0]], %[[CST0]]] : memref<2x16xi16>
  // CHECK: scf.for %[[arg1:.*]] = %[[CST1]] to %[[CST16]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]]] : memref<2x16xi16>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg1]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg0]], %[[pre]]] : memref<2x16xi16>
  // CHECK: %[[dst:.*]] = arith.muli %[[input]], %[[cum]] : i16
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]], %[[arg1]]] : memref<2x16xi16>
  %src = memref.alloc() : memref<2x16xi16>
  %dst = memref.alloc() : memref<2x16xi16>
  hivm.hir.vcumprod ins(%src : memref<2x16xi16>) outs(%dst : memref<2x16xi16>) cum_dims = [1] reverse = false
  return
}

// -----
func.func @test_cumprod_3d_f16() {
  // CHECK-DAG: %[[CST16:.*]] = arith.constant 16 : index
  // CHECK-DAG: %[[CST24:.*]] = arith.constant 24 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x24x16xf16>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<2x24x16xf16>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[CST2]] step %[[CST1]]
  // CHECK: scf.for %[[arg1:.*]] = %[[CST0]] to %[[CST24]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]], %[[CST0]]] : memref<2x24x16xf16>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[arg0]], %[[arg1]], %[[CST0]]] : memref<2x24x16xf16>
  // CHECK: scf.for %[[arg2:.*]] = %[[CST1]] to %[[CST16]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]], %[[arg2]]] : memref<2x24x16xf16>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg2]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg0]], %[[arg1]], %[[pre]]] : memref<2x24x16xf16>
  // CHECK: %[[dst:.*]] = arith.mulf %[[input]], %[[cum]] : f16
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]], %[[arg1]], %[[arg2]]] : memref<2x24x16xf16>
  %src = memref.alloc() : memref<2x24x16xf16>
  %dst = memref.alloc() : memref<2x24x16xf16>
  hivm.hir.vcumprod ins(%src : memref<2x24x16xf16>) outs(%dst : memref<2x24x16xf16>) cum_dims = [2] reverse = false
  return
}

// -----
func.func @test_cumprod_1d_i64() {
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST16:.*]] = arith.constant 16 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<16xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<16xi64>
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC]][%[[CST0]]] : memref<16xi64>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[CST0]]] : memref<16xi64>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST1]] to %[[CST16]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]]] : memref<16xi64>
  // CHECK: %[[arg1:.*]] = arith.subi %[[arg0]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg1]]] : memref<16xi64>
  // CHECK: %[[dst:.*]] = arith.muli %[[input]], %[[cum]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]]] : memref<16xi64>
  %src = memref.alloc() : memref<16xi64>
  %dst = memref.alloc() : memref<16xi64>
  hivm.hir.vcumprod ins(%src : memref<16xi64>) outs(%dst : memref<16xi64>) cum_dims = [0] reverse = false
  return
}

// -----
func.func @test_cumprod_2d_i64() {
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST16:.*]] = arith.constant 16 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x16xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<2x16xi64>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[CST16]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC]][%[[CST0]], %[[arg0]]] : memref<2x16xi64>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[CST0]], %[[arg0]]] : memref<2x16xi64>
  // CHECK: scf.for %[[arg1:.*]] = %[[CST1]] to %[[CST2]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg1]], %[[arg0]]] : memref<2x16xi64>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg1]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[pre]], %[[arg0]]] : memref<2x16xi64>
  // CHECK: %[[dst:.*]] = arith.muli %[[input]], %[[cum]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg1]], %[[arg0]]] : memref<2x16xi64>
  %src = memref.alloc() : memref<2x16xi64>
  %dst = memref.alloc() : memref<2x16xi64>
  hivm.hir.vcumprod ins(%src : memref<2x16xi64>) outs(%dst : memref<2x16xi64>) cum_dims = [0] reverse = false
  return
}

// -----
func.func @test_cumprod_3d_i64() {
  // CHECK-DAG: %[[CST24:.*]] = arith.constant 24 : index
  // CHECK-DAG: %[[CST16:.*]] = arith.constant 16 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK: %[[ALLOC:.*]] = memref.alloc() : memref<2x24x16xi64>
  // CHECK: %[[ALLOC_0:.*]] = memref.alloc() : memref<2x24x16xi64>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[CST2]] step %[[CST1]]
  // CHECK: scf.for %[[arg1:.*]] = %[[CST0]] to %[[CST16]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[CST0]], %[[arg1]]] : memref<2x24x16xi64>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[arg0]], %[[CST0]], %[[arg1]]] : memref<2x24x16xi64>
  // CHECK: scf.for %[[arg2:.*]] = %[[CST1]] to %[[CST24]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg2]], %[[arg1]]] : memref<2x24x16xi64>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg2]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg0]], %[[pre]], %[[arg1]]] : memref<2x24x16xi64>
  // CHECK: %[[dst:.*]] = arith.muli %[[input]], %[[cum]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]], %[[arg2]], %[[arg1]]] : memref<2x24x16xi64>
  %src = memref.alloc() : memref<2x24x16xi64>
  %dst = memref.alloc() : memref<2x24x16xi64>
  hivm.hir.vcumprod ins(%src : memref<2x24x16xi64>) outs(%dst : memref<2x24x16xi64>) cum_dims = [1] reverse = false
  return
}

// -----
func.func @test_cumprod_1d_dynshape_lastdim(%src : memref<?xi32>, %dst : memref<?xi32>) {
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC:.*]][%[[CST0]]] : memref<?xi32>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0:.*]][%[[CST0]]] : memref<?xi32>
  // CHECK: %[[dyndim:.*]] = memref.dim %[[ALLOC_0]], %[[CST0]] : memref<?xi32>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST1]] to %[[dyndim]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]]] : memref<?xi32>
  // CHECK: %[[arg1:.*]] = arith.subi %[[arg0]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg1]]] : memref<?xi32>
  // CHECK: %[[dst:.*]] = arith.muli %[[input]], %[[cum]] : i32
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]]] : memref<?xi32>
  hivm.hir.vcumprod ins(%src : memref<?xi32>) outs(%dst : memref<?xi32>) cum_dims = [0] reverse = false
  return
}

// -----
func.func @test_cumprod_2d_dynshape_highdim(%src : memref<?x?xi64>, %dst : memref<?x?xi64>) {
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK: %[[dyndim1:.*]] = memref.dim %[[ALLOC_0:.*]], %[[CST1]] : memref<?x?xi64>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[dyndim1]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC:.*]][%[[CST0]], %[[arg0]]] : memref<?x?xi64>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[CST0]], %[[arg0]]] : memref<?x?xi64>
  // CHECK: %[[dyndim0:.*]] = memref.dim %[[ALLOC_0]], %[[CST0]] : memref<?x?xi64>
  // CHECK: scf.for %[[arg1:.*]] = %[[CST1]] to %[[dyndim0]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg1]], %[[arg0]]] : memref<?x?xi64>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg1]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[pre]], %[[arg0]]] : memref<?x?xi64>
  // CHECK: %[[dst:.*]] = arith.muli %[[input]], %[[cum]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg1]], %[[arg0]]] : memref<?x?xi64>
  hivm.hir.vcumprod ins(%src : memref<?x?xi64>) outs(%dst : memref<?x?xi64>) cum_dims = [0] reverse = false
  return
}

// -----
func.func @test_cumprod_3d_dynshape_i64_highdim(%src : memref<?x?x?xi64>, %dst : memref<?x?x?xi64>) {
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[dyndim0:.*]] = memref.dim %[[ALLOC_0:.*]], %[[CST0]] : memref<?x?x?xi64>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[dyndim0]] step %[[CST1]]
  // CHECK: %[[dyndim2:.*]] = memref.dim %[[ALLOC_0]], %[[CST2]] : memref<?x?x?xi64>
  // CHECK: scf.for %[[arg1:.*]] = %[[CST0]] to %[[dyndim2]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC:.*]][%[[arg0]], %[[CST0]], %[[arg1]]] : memref<?x?x?xi64>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[arg0]], %[[CST0]], %[[arg1]]] : memref<?x?x?xi64>
  // CHECK: %[[dyndim1:.*]] = memref.dim %[[ALLOC_0]], %[[CST1]] : memref<?x?x?xi64>
  // CHECK: scf.for %[[arg2:.*]] = %[[CST1]] to %[[dyndim1]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg2]], %[[arg1]]] : memref<?x?x?xi64>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg2]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg0]], %[[pre]], %[[arg1]]] : memref<?x?x?xi64>
  // CHECK: %[[dst:.*]] = arith.muli %[[input]], %[[cum]] : i64
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]], %[[arg2]], %[[arg1]]] : memref<?x?x?xi64>
  hivm.hir.vcumprod ins(%src : memref<?x?x?xi64>) outs(%dst : memref<?x?x?xi64>) cum_dims = [1] reverse = false
  return
}

// -----
func.func @test_cumprod_3d_synshape_f32_lastdim(%src : memref<?x?x?xf32>, %dst : memref<?x?x?xf32>) {
  // CHECK-DAG: %[[CST2:.*]] = arith.constant 2 : index
  // CHECK-DAG: %[[CST1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[CST0:.*]] = arith.constant 0 : index
  // CHECK: %[[dyndim0:.*]] = memref.dim %[[ALLOC_0:.*]], %[[CST0]] : memref<?x?x?xf32>
  // CHECK: scf.for %[[arg0:.*]] = %[[CST0]] to %[[dyndim0]] step %[[CST1]]
  // CHECK: %[[dyndim1:.*]] = memref.dim %[[ALLOC_0]], %[[CST1]] : memref<?x?x?xf32>
  // CHECK: scf.for %[[arg1:.*]] = %[[CST0]] to %[[dyndim1]] step %[[CST1]]
  // CHECK: %[[input0:.*]] = memref.load %[[ALLOC:.*]][%[[arg0]], %[[arg1]], %[[CST0]]] : memref<?x?x?xf32>
  // CHECK: memref.store %[[input0]], %[[ALLOC_0]][%[[arg0]], %[[arg1]], %[[CST0]]] : memref<?x?x?xf32>
  // CHECK: %[[dyndim2:.*]] = memref.dim %[[ALLOC_0]], %[[CST2]] : memref<?x?x?xf32>
  // CHECK: scf.for %[[arg2:.*]] = %[[CST1]] to %[[dyndim2]] step %[[CST1]]
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC]][%[[arg0]], %[[arg1]], %[[arg2]]] : memref<?x?x?xf32>
  // CHECK: %[[pre:.*]] = arith.subi %[[arg2]], %[[CST1]] : index
  // CHECK: %[[cum:.*]] = memref.load %[[ALLOC_0]][%[[arg0]], %[[arg1]], %[[pre]]] : memref<?x?x?xf32>
  // CHECK: %[[dst:.*]] = arith.mulf %[[input]], %[[cum]] : f32
  // CHECK: memref.store %[[dst]], %[[ALLOC_0]][%[[arg0]], %[[arg1]], %[[arg2]]] : memref<?x?x?xf32>
  hivm.hir.vcumprod ins(%src : memref<?x?x?xf32>) outs(%dst : memref<?x?x?xf32>) cum_dims = [2] reverse = false
  return
}

func.func @test_vshr_vv1() {
  // CHECK: scf.for
  // CHECK:   scf.for
  // CHECK:     arith.shrsi
  // CHECK:     memref.store
   %allocIn0 = memref.alloc() : memref<64x8xi64>
   %allocIn1 = memref.alloc() : memref<64x8xi64>
   %allocOut = memref.alloc() : memref<64x8xi64>
   hivm.hir.vshr ins(%allocIn0, %allocIn1 : memref<64x8xi64>, memref<64x8xi64>) outs(%allocOut : memref<64x8xi64>)
   return
}

func.func @test_vshl_vv1() {
  // CHECK: scf.for
  // CHECK:   scf.for
  // CHECK:     arith.shli
  // CHECK:     memref.store
   %allocIn0 = memref.alloc() : memref<64x8xi64>
   %allocIn1 = memref.alloc() : memref<64x8xi64>
   %allocOut = memref.alloc() : memref<64x8xi64>
   hivm.hir.vshl ins(%allocIn0, %allocIn1 : memref<64x8xi64>, memref<64x8xi64>) outs(%allocOut : memref<64x8xi64>)
   return
}

func.func @test_vshr_vv_inline_brc_dim1() {
  // CHECK: %[[cst0:.*]] = arith.constant 0 : index
  // CHECK: scf.for
  // CHECK:   scf.for
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC:.*]][%[[arg0:.*]], %[[cst0]]] : memref<64x1xi64>
  // CHECK:     arith.shrsi
  // CHECK:     memref.store
   %allocIn0 = memref.alloc() : memref<64x8xi64>
   %allocIn1 = memref.alloc() : memref<64x1xi64>
   %allocOut = memref.alloc() : memref<64x8xi64>
   hivm.hir.vshr {broadcast = array<i64: 1>} ins(%allocIn0, %allocIn1 : memref<64x8xi64>, memref<64x1xi64>) outs(%allocOut : memref<64x8xi64>)
   return
}

func.func @test_vshr_vv_inline_brc_dim0() {
  // CHECK: %[[cst0:.*]] = arith.constant 0 : index
  // CHECK: scf.for
  // CHECK:   scf.for
  // CHECK: %[[input:.*]] = memref.load %[[ALLOC:.*]][%[[cst0]], %[[arg1:.*]]] : memref<1x8xi64>
  // CHECK:     arith.shrsi
  // CHECK:     memref.store
   %allocIn0 = memref.alloc() : memref<1x8xi64>
   %allocIn1 = memref.alloc() : memref<64x8xi64>
   %allocOut = memref.alloc() : memref<64x8xi64>
   hivm.hir.vshr {broadcast = array<i64: 0>} ins(%allocIn0, %allocIn1 : memref<1x8xi64>, memref<64x8xi64>) outs(%allocOut : memref<64x8xi64>)
   return
}

// CHECK-LABEL: func.func @triton_floordiv_gen
// CHECK: %[[VAL_3:.*]] = arith.constant 1 : i64
// CHECK: %[[VAL_4:.*]] = arith.constant 0 : i64
// CHECK: %[[VAL_5:.*]] = arith.constant 8192 : index
// CHECK: %[[VAL_6:.*]] = arith.constant 0 : index
// CHECK: %[[VAL_7:.*]] = arith.constant 1 : index
// CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_6]] to %[[VAL_5]] step %[[VAL_7]] {
// CHECK:   %[[VAL_9:.*]] = memref.load %[[VAL_0:.*]]{{\[}}%[[VAL_8]]] : memref<8192xi64, #hivm.address_space<ub>>
// CHECK:   %[[VAL_10:.*]] = memref.load %[[VAL_1:.*]]{{\[}}%[[VAL_8]]] : memref<8192xi64, #hivm.address_space<ub>>
// CHECK:   %[[VAL_11:.*]] = arith.cmpi eq, %[[VAL_9]], %[[VAL_4]] : i64
// CHECK:   %[[VAL_12:.*]] = arith.select %[[VAL_11]], %[[VAL_3]], %[[VAL_10]] : i64
// CHECK:   %[[VAL_13:.*]] = arith.divsi %[[VAL_9]], %[[VAL_12]] : i64
// CHECK:   memref.store %[[VAL_13]], %[[VAL_2:.*]]{{\[}}%[[VAL_8]]] : memref<8192xi64, #hivm.address_space<ub>>

func.func @triton_floordiv_gen(%arg0: memref<8192xi64, #hivm.address_space<ub>>, %arg1:memref<8192xi64, #hivm.address_space<ub>>, %arg2:memref<8192xi64, #hivm.address_space<ub>>){
  hivm.hir.vdiv ins(%arg0, %arg1 : memref<8192xi64, #hivm.address_space<ub>>, memref<8192xi64, #hivm.address_space<ub>>) outs(%arg2 : memref<8192xi64, #hivm.address_space<ub>>)
  return
}

// -----
func.func @test_reduce_prod_ar_b64() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : i64
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 32 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 24 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<24x32xi64>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<24x1xi64>
  %src = memref.alloc() : memref<24x32xi64>
  %dst = memref.alloc() : memref<24x1xi64>
  // CHECK: scf.for %[[VAL_7:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_1]] step %[[VAL_2]] {
  // CHECK: %[[VAL_9:.*]] = memref.load %[[VAL_5]][%[[VAL_7]], %[[VAL_8]]] : memref<24x32xi64>
  // CHECK: %[[VAL_10:.*]] = arith.cmpi eq, %[[VAL_8]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_10]] {
  // CHECK: memref.store %[[VAL_0]], %[[VAL_6]][%[[VAL_7]], %[[VAL_3]]] : memref<24x1xi64>
  // CHECK: }
  // CHECK: %[[VAL_11:.*]] = memref.load %[[VAL_6]][%[[VAL_7]], %[[VAL_3]]] : memref<24x1xi64>
  // CHECK: %[[VAL_12:.*]] = arith.muli %[[VAL_9]], %[[VAL_11]] : i64
  // CHECK: memref.store %[[VAL_12]], %[[VAL_6]][%[[VAL_7]], %[[VAL_3]]] : memref<24x1xi64>
  hivm.hir.vreduce <prod> ins(%src : memref<24x32xi64>) outs(%dst : memref<24x1xi64>) reduce_dims = [1]
  return
}

// -----
func.func @test_reduce_xori_ar_b64() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : i64
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 32 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 24 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<24x32xi64>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<24x1xi64>
  %src = memref.alloc() : memref<24x32xi64>
  %dst = memref.alloc() : memref<24x1xi64>
  // CHECK: scf.for %[[VAL_7:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]]
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_1]] step %[[VAL_2]]
  // CHECK: %[[VAL_9:.*]] = memref.load %[[VAL_5]][%[[VAL_7]], %[[VAL_8]]] : memref<24x32xi64>
  // CHECK: %[[VAL_10:.*]] = arith.cmpi eq, %[[VAL_8]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_10]]
  // CHECK: memref.store %[[VAL_0]], %[[VAL_6]][%[[VAL_7]], %[[VAL_3]]] : memref<24x1xi64>
  // CHECK: %[[VAL_11:.*]] = memref.load %[[VAL_6]][%[[VAL_7]], %[[VAL_3]]] : memref<24x1xi64>
  // CHECK: %[[VAL_12:.*]] = arith.xori %[[VAL_9]], %[[VAL_11]] : i64
  // CHECK: memref.store %[[VAL_12]], %[[VAL_6]][%[[VAL_7]], %[[VAL_3]]] : memref<24x1xi64>
  hivm.hir.vreduce <xori> ins(%src : memref<24x32xi64>) outs(%dst : memref<24x1xi64>) reduce_dims = [1]
  return
}

// -----
func.func @test_reduce_prod_ra_b64() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : i64
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 32 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 24 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<24x32xi64>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<1x32xi64>
  %src = memref.alloc() : memref<24x32xi64>
  %dst = memref.alloc() : memref<1x32xi64>
  // CHECK: scf.for %[[VAL_7:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_1]] step %[[VAL_2]] {
  // CHECK: %[[VAL_9:.*]] = memref.load %[[VAL_5]][%[[VAL_7]], %[[VAL_8]]] : memref<24x32xi64>
  // CHECK: %[[VAL_10:.*]] = arith.cmpi eq, %[[VAL_7]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_10]] {
  // CHECK: memref.store %[[VAL_0]], %[[VAL_6]][%[[VAL_3]], %[[VAL_8]]] : memref<1x32xi64>
  // CHECK: }
  // CHECK: %[[VAL_11:.*]] = memref.load %[[VAL_6]][%[[VAL_3]], %[[VAL_8]]] : memref<1x32xi64>
  // CHECK: %[[VAL_12:.*]] = arith.muli %[[VAL_9]], %[[VAL_11]] : i64
  // CHECK: memref.store %[[VAL_12]], %[[VAL_6]][%[[VAL_3]], %[[VAL_8]]] : memref<1x32xi64>
  hivm.hir.vreduce <prod> ins(%src : memref<24x32xi64>) outs(%dst : memref<1x32xi64>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_xori_ra_b64() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : i64
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 32 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 24 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<24x32xi64>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<1x32xi64>
  %src = memref.alloc() : memref<24x32xi64>
  %dst = memref.alloc() : memref<1x32xi64>
  // CHECK: scf.for %[[VAL_7:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_1]] step %[[VAL_2]] {
  // CHECK: %[[VAL_9:.*]] = memref.load %[[VAL_5]][%[[VAL_7]], %[[VAL_8]]] : memref<24x32xi64>
  // CHECK: %[[VAL_10:.*]] = arith.cmpi eq, %[[VAL_7]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_10]] {
  // CHECK: memref.store %[[VAL_0]], %[[VAL_6]][%[[VAL_3]], %[[VAL_8]]] : memref<1x32xi64>
  // CHECK: }
  // CHECK: %[[VAL_11:.*]] = memref.load %[[VAL_6]][%[[VAL_3]], %[[VAL_8]]] : memref<1x32xi64>
  // CHECK: %[[VAL_12:.*]] = arith.xori %[[VAL_9]], %[[VAL_11]] : i64
  // CHECK: memref.store %[[VAL_12]], %[[VAL_6]][%[[VAL_3]], %[[VAL_8]]] : memref<1x32xi64>
  hivm.hir.vreduce <xori> ins(%src : memref<24x32xi64>) outs(%dst : memref<1x32xi64>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_prod_r_b64() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 1 : i64
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 32 : index
  // CHECK: %[[VAL_4:.*]] = memref.alloc() : memref<32xi64>
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<1xi64>
  %src = memref.alloc() : memref<32xi64>
  %dst = memref.alloc() : memref<1xi64>
  // CHECK: scf.for %[[VAL_6:.*]] = %[[VAL_2]] to %[[VAL_3]] step %[[VAL_1]] {
  // CHECK: %[[VAL_7:.*]] = memref.load %[[VAL_4]][%[[VAL_6]]] : memref<32xi64>
  // CHECK: %[[VAL_8:.*]] = arith.cmpi eq, %[[VAL_6]], %[[VAL_2]] : index
  // CHECK: scf.if %[[VAL_8]] {
  // CHECK: memref.store %[[VAL_0]], %[[VAL_5]][%[[VAL_2]]] : memref<1xi64>
  // CHECK: }
  // CHECK: %[[VAL_9:.*]] = memref.load %[[VAL_5]][%[[VAL_2]]] : memref<1xi64>
  // CHECK: %[[VAL_10:.*]] = arith.muli %[[VAL_7]], %[[VAL_9]] : i64
  // CHECK: memref.store %[[VAL_10]], %[[VAL_5]][%[[VAL_2]]] : memref<1xi64>
  hivm.hir.vreduce <prod> ins(%src : memref<32xi64>) outs(%dst : memref<1xi64>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_xori_r_b64() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : i64
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 32 : index
  // CHECK: %[[VAL_4:.*]] = memref.alloc() : memref<32xi64>
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<1xi64>
  %src = memref.alloc() : memref<32xi64>
  %dst = memref.alloc() : memref<1xi64>
  // CHECK: scf.for %[[VAL_6:.*]] = %[[VAL_2]] to %[[VAL_3]] step %[[VAL_1]] {
  // CHECK: %[[VAL_7:.*]] = memref.load %[[VAL_4]][%[[VAL_6]]] : memref<32xi64>
  // CHECK: %[[VAL_8:.*]] = arith.cmpi eq, %[[VAL_6]], %[[VAL_2]] : index
  // CHECK: scf.if %[[VAL_8]] {
  // CHECK: memref.store %[[VAL_0]], %[[VAL_5]][%[[VAL_2]]] : memref<1xi64>
  // CHECK: }
  // CHECK: %[[VAL_9:.*]] = memref.load %[[VAL_5]][%[[VAL_2]]] : memref<1xi64>
  // CHECK: %[[VAL_10:.*]] = arith.xori %[[VAL_7]], %[[VAL_9]] : i64
  // CHECK: memref.store %[[VAL_10]], %[[VAL_5]][%[[VAL_2]]] : memref<1xi64>
  hivm.hir.vreduce <xori> ins(%src : memref<32xi64>) outs(%dst : memref<1xi64>) reduce_dims = [0]
  return
}

// -----
// CHECK-LABEL: func.func @test_decompose_argmin_float16(
// CHECK-SAME: %[[VAL_0:.*]]: memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>,
// CHECK-SAME: %[[VAL_1:.*]]: memref<1x5x7xi32>) {
// CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0x7C00 : f16
// CHECK-DAG: %[[VAL_4:.*]] = arith.constant 7 : index
// CHECK-DAG: %[[VAL_5:.*]] = arith.constant 5 : index
// CHECK-DAG: %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[VAL_7:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[VAL_8:.*]] = arith.constant 2 : index
// CHECK: %[[VAL_9:.*]] = memref.alloc() : memref<1x5x7xf16>
// CHECK: scf.for %[[VAL_10:.*]] = %[[VAL_7]] to %[[VAL_8]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_11:.*]] = %[[VAL_7]] to %[[VAL_5]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_12:.*]] = %[[VAL_7]] to %[[VAL_4]] step %[[VAL_6]] {
// CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_0]][%[[VAL_10]], %[[VAL_11]], %[[VAL_12]]] : memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>
// CHECK: %[[VAL_14:.*]] = arith.cmpi eq, %[[VAL_10]], %[[VAL_7]] : index
// CHECK: scf.if %[[VAL_14]] {
// CHECK: memref.store %[[VAL_3]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf16>
// CHECK: memref.store %[[VAL_2]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: }
// CHECK: %[[VAL_15:.*]] = memref.load %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf16>
// CHECK: %[[VAL_16:.*]] = memref.load %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: %[[VAL_17:.*]] = arith.cmpf ogt, %[[VAL_15]], %[[VAL_13]] : f16
// CHECK: %[[VAL_18:.*]] = arith.index_cast %[[VAL_10]] : index to i32
// CHECK: %[[VAL_19:.*]] = arith.select %[[VAL_17]], %[[VAL_18]], %[[VAL_16]] : i32
// CHECK: %[[VAL_20:.*]] = arith.minimumf %[[VAL_13]], %[[VAL_15]] : f16
// CHECK: memref.store %[[VAL_20]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf16>
// CHECK: memref.store %[[VAL_19]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
func.func @test_decompose_argmin_float16(%src: memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xf16>
  hivm.hir.vreduce <min_with_index_left> ins(%src : memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xf16>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// -----
// CHECK-LABEL: func.func @test_decompose_argmin_float32(
// CHECK-SAME: %[[VAL_0:.*]]: memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>,
// CHECK-SAME: %[[VAL_1:.*]]: memref<1x5x7xi32>) {
// CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0x7F800000 : f32
// CHECK-DAG: %[[VAL_4:.*]] = arith.constant 7 : index
// CHECK-DAG: %[[VAL_5:.*]] = arith.constant 5 : index
// CHECK-DAG: %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[VAL_7:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[VAL_8:.*]] = arith.constant 2 : index
// CHECK: %[[VAL_9:.*]] = memref.alloc() : memref<1x5x7xf32>
// CHECK: scf.for %[[VAL_10:.*]] = %[[VAL_7]] to %[[VAL_8]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_11:.*]] = %[[VAL_7]] to %[[VAL_5]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_12:.*]] = %[[VAL_7]] to %[[VAL_4]] step %[[VAL_6]] {
// CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_0]][%[[VAL_10]], %[[VAL_11]], %[[VAL_12]]] : memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>
// CHECK: %[[VAL_14:.*]] = arith.cmpi eq, %[[VAL_10]], %[[VAL_7]] : index
// CHECK: scf.if %[[VAL_14]] {
// CHECK: memref.store %[[VAL_3]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf32>
// CHECK: memref.store %[[VAL_2]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: }
// CHECK: %[[VAL_15:.*]] = memref.load %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf32>
// CHECK: %[[VAL_16:.*]] = memref.load %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: %[[VAL_17:.*]] = arith.cmpf ogt, %[[VAL_15]], %[[VAL_13]] : f32
// CHECK: %[[VAL_18:.*]] = arith.index_cast %[[VAL_10]] : index to i32
// CHECK: %[[VAL_19:.*]] = arith.select %[[VAL_17]], %[[VAL_18]], %[[VAL_16]] : i32
// CHECK: %[[VAL_20:.*]] = arith.minimumf %[[VAL_13]], %[[VAL_15]] : f32
// CHECK: memref.store %[[VAL_20]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf32>
// CHECK: memref.store %[[VAL_19]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
func.func @test_decompose_argmin_float32(%src: memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xf32>
  hivm.hir.vreduce <min_with_index_left> ins(%src : memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xf32>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// -----
// CHECK-LABEL: func.func @test_decompose_argmax_float16(
// CHECK-SAME: %[[VAL_0:.*]]: memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>,
// CHECK-SAME: %[[VAL_1:.*]]: memref<1x5x7xi32>) {
// CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0xFC00 : f16
// CHECK-DAG: %[[VAL_4:.*]] = arith.constant 7 : index
// CHECK-DAG: %[[VAL_5:.*]] = arith.constant 5 : index
// CHECK-DAG: %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[VAL_7:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[VAL_8:.*]] = arith.constant 2 : index
// CHECK: %[[VAL_9:.*]] = memref.alloc() : memref<1x5x7xf16>
// CHECK: scf.for %[[VAL_10:.*]] = %[[VAL_7]] to %[[VAL_8]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_11:.*]] = %[[VAL_7]] to %[[VAL_5]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_12:.*]] = %[[VAL_7]] to %[[VAL_4]] step %[[VAL_6]] {
// CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_0]][%[[VAL_10]], %[[VAL_11]], %[[VAL_12]]] : memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>
// CHECK: %[[VAL_14:.*]] = arith.cmpi eq, %[[VAL_10]], %[[VAL_7]] : index
// CHECK: scf.if %[[VAL_14]] {
// CHECK: memref.store %[[VAL_3]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf16>
// CHECK: memref.store %[[VAL_2]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: }
// CHECK: %[[VAL_15:.*]] = memref.load %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf16>
// CHECK: %[[VAL_16:.*]] = memref.load %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: %[[VAL_17:.*]] = arith.cmpf olt, %[[VAL_15]], %[[VAL_13]] : f16
// CHECK: %[[VAL_18:.*]] = arith.index_cast %[[VAL_10]] : index to i32
// CHECK: %[[VAL_19:.*]] = arith.select %[[VAL_17]], %[[VAL_18]], %[[VAL_16]] : i32
// CHECK: %[[VAL_20:.*]] = arith.maximumf %[[VAL_13]], %[[VAL_15]] : f16
// CHECK: memref.store %[[VAL_20]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf16>
// CHECK: memref.store %[[VAL_19]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
func.func @test_decompose_argmax_float16(%src: memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xf16>
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xf16>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// -----
// CHECK-LABEL: func.func @test_decompose_argmax_float32(
// CHECK-SAME: %[[VAL_0:.*]]: memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>,
// CHECK-SAME: %[[VAL_1:.*]]: memref<1x5x7xi32>) {
// CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0xFF800000 : f32
// CHECK-DAG: %[[VAL_4:.*]] = arith.constant 7 : index
// CHECK-DAG: %[[VAL_5:.*]] = arith.constant 5 : index
// CHECK-DAG: %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[VAL_7:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[VAL_8:.*]] = arith.constant 2 : index
// CHECK: %[[VAL_9:.*]] = memref.alloc() : memref<1x5x7xf32>
// CHECK: scf.for %[[VAL_10:.*]] = %[[VAL_7]] to %[[VAL_8]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_11:.*]] = %[[VAL_7]] to %[[VAL_5]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_12:.*]] = %[[VAL_7]] to %[[VAL_4]] step %[[VAL_6]] {
// CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_0]][%[[VAL_10]], %[[VAL_11]], %[[VAL_12]]] : memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>
// CHECK: %[[VAL_14:.*]] = arith.cmpi eq, %[[VAL_10]], %[[VAL_7]] : index
// CHECK: scf.if %[[VAL_14]] {
// CHECK: memref.store %[[VAL_3]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf32>
// CHECK: memref.store %[[VAL_2]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: }
// CHECK: %[[VAL_15:.*]] = memref.load %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf32>
// CHECK: %[[VAL_16:.*]] = memref.load %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: %[[VAL_17:.*]] = arith.cmpf olt, %[[VAL_15]], %[[VAL_13]] : f32
// CHECK: %[[VAL_18:.*]] = arith.index_cast %[[VAL_10]] : index to i32
// CHECK: %[[VAL_19:.*]] = arith.select %[[VAL_17]], %[[VAL_18]], %[[VAL_16]] : i32
// CHECK: %[[VAL_20:.*]] = arith.maximumf %[[VAL_13]], %[[VAL_15]] : f32
// CHECK: memref.store %[[VAL_20]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf32>
// CHECK: memref.store %[[VAL_19]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
func.func @test_decompose_argmax_float32(%src: memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xf32>
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xf32>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_min_with_r_index_int64() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 9223372036854775807 : i64
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 2 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<2x2xi64>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<1x2xi64>
  // CHECK: %[[VAL_7:.*]] = memref.alloc() : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi64>
  %dst1 = memref.alloc() : memref<1x2xi64>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: scf.for %[[VAL_9:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: %[[VAL_10:.*]] = memref.load %[[VAL_5]][%[[VAL_8]], %[[VAL_9]]] : memref<2x2xi64>
  // CHECK: %[[VAL_11:.*]] = arith.cmpi eq, %[[VAL_8]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_11]] {
  // CHECK: memref.store %[[VAL_1]], %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi64>
  // CHECK: memref.store %[[VAL_0]], %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: }
  // CHECK: %[[VAL_12:.*]] = memref.load %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi64>
  // CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: %[[VAL_14:.*]] = arith.cmpi sge, %[[VAL_12]], %[[VAL_10]] : i64
  // CHECK: %[[VAL_15:.*]] = arith.index_cast %[[VAL_8]] : index to i32
  // CHECK: %[[VAL_16:.*]] = arith.select %[[VAL_14]], %[[VAL_15]], %[[VAL_13]] : i32
  // CHECK: %[[VAL_17:.*]] = arith.minsi %[[VAL_10]], %[[VAL_12]] : i64
  // CHECK: memref.store %[[VAL_17]], %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi64>
  // CHECK: memref.store %[[VAL_16]], %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  hivm.hir.vreduce <min_with_index_right> ins(%src : memref<2x2xi64>) outs(%dst1, %dst2 : memref<1x2xi64>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_min_with_r_index_int32() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 2147483647 : i32
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 2 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<2x2xi32>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: %[[VAL_7:.*]] = memref.alloc() : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi32>
  %dst1 = memref.alloc() : memref<1x2xi32>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: scf.for %[[VAL_9:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: %[[VAL_10:.*]] = memref.load %[[VAL_5]][%[[VAL_8]], %[[VAL_9]]] : memref<2x2xi32>
  // CHECK: %[[VAL_11:.*]] = arith.cmpi eq, %[[VAL_8]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_11]] {
  // CHECK: memref.store %[[VAL_1]], %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: memref.store %[[VAL_0]], %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: }
  // CHECK: %[[VAL_12:.*]] = memref.load %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: %[[VAL_14:.*]] = arith.cmpi sge, %[[VAL_12]], %[[VAL_10]] : i32
  // CHECK: %[[VAL_15:.*]] = arith.index_cast %[[VAL_8]] : index to i32
  // CHECK: %[[VAL_16:.*]] = arith.select %[[VAL_14]], %[[VAL_15]], %[[VAL_13]] : i32
  // CHECK: %[[VAL_17:.*]] = arith.minsi %[[VAL_10]], %[[VAL_12]] : i32
  // CHECK: memref.store %[[VAL_17]], %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: memref.store %[[VAL_16]], %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  hivm.hir.vreduce <min_with_index_right> ins(%src : memref<2x2xi32>) outs(%dst1, %dst2 : memref<1x2xi32>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_min_with_r_index_int16() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 32767 : i16
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 2 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<2x2xi16>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<1x2xi16>
  // CHECK: %[[VAL_7:.*]] = memref.alloc() : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi16>
  %dst1 = memref.alloc() : memref<1x2xi16>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: scf.for %[[VAL_9:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: %[[VAL_10:.*]] = memref.load %[[VAL_5]][%[[VAL_8]], %[[VAL_9]]] : memref<2x2xi16>
  // CHECK: %[[VAL_11:.*]] = arith.cmpi eq, %[[VAL_8]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_11]] {
  // CHECK: memref.store %[[VAL_1]], %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi16>
  // CHECK: memref.store %[[VAL_0]], %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: }
  // CHECK: %[[VAL_12:.*]] = memref.load %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi16>
  // CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: %[[VAL_14:.*]] = arith.cmpi sge, %[[VAL_12]], %[[VAL_10]] : i16
  // CHECK: %[[VAL_15:.*]] = arith.index_cast %[[VAL_8]] : index to i32
  // CHECK: %[[VAL_16:.*]] = arith.select %[[VAL_14]], %[[VAL_15]], %[[VAL_13]] : i32
  // CHECK: %[[VAL_17:.*]] = arith.minsi %[[VAL_10]], %[[VAL_12]] : i16
  // CHECK: memref.store %[[VAL_17]], %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi16>
  // CHECK: memref.store %[[VAL_16]], %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  hivm.hir.vreduce <min_with_index_right> ins(%src : memref<2x2xi16>) outs(%dst1, %dst2 : memref<1x2xi16>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_min_with_r_index_float32() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0x7F800000 : f32
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 32 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<32xf32>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<1xf32>
  // CHECK: %[[VAL_7:.*]] = memref.alloc() : memref<1xi32>
  %src = memref.alloc() : memref<32xf32>
  %dst1 = memref.alloc() : memref<1xf32>
  %dst2 = memref.alloc() : memref<1xi32>
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: %[[VAL_9:.*]] = memref.load %[[VAL_5]][%[[VAL_8]]] : memref<32xf32>
  // CHECK: %[[VAL_10:.*]] = arith.cmpi eq, %[[VAL_8]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_10]] {
  // CHECK: memref.store %[[VAL_1]], %[[VAL_6]][%[[VAL_3]]] : memref<1xf32>
  // CHECK: memref.store %[[VAL_0]], %[[VAL_7]][%[[VAL_3]]] : memref<1xi32>
  // CHECK: }
  // CHECK: %[[VAL_11:.*]] = memref.load %[[VAL_6]][%[[VAL_3]]] : memref<1xf32>
  // CHECK: %[[VAL_12:.*]] = memref.load %[[VAL_7]][%[[VAL_3]]] : memref<1xi32>
  // CHECK: %[[VAL_13:.*]] = arith.cmpf oge, %[[VAL_11]], %[[VAL_9]] : f32
  // CHECK: %[[VAL_14:.*]] = arith.index_cast %[[VAL_8]] : index to i32
  // CHECK: %[[VAL_15:.*]] = arith.select %[[VAL_13]], %[[VAL_14]], %[[VAL_12]] : i32
  // CHECK: %[[VAL_16:.*]] = arith.minimumf %[[VAL_9]], %[[VAL_11]] : f32
  // CHECK: memref.store %[[VAL_16]], %[[VAL_6]][%[[VAL_3]]] : memref<1xf32>
  // CHECK: memref.store %[[VAL_15]], %[[VAL_7]][%[[VAL_3]]] : memref<1xi32>
  hivm.hir.vreduce <min_with_index_right> ins(%src : memref<32xf32>) outs(%dst1, %dst2 : memref<1xf32>, memref<1xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_min_with_r_index_float16() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0x7C00 : f16
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 32 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<32xf16>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<1xf16>
  // CHECK: %[[VAL_7:.*]] = memref.alloc() : memref<1xi32>
  %src = memref.alloc() : memref<32xf16>
  %dst1 = memref.alloc() : memref<1xf16>
  %dst2 = memref.alloc() : memref<1xi32>
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: %[[VAL_9:.*]] = memref.load %[[VAL_5]][%[[VAL_8]]] : memref<32xf16>
  // CHECK: %[[VAL_10:.*]] = arith.cmpi eq, %[[VAL_8]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_10]] {
  // CHECK: memref.store %[[VAL_1]], %[[VAL_6]][%[[VAL_3]]] : memref<1xf16>
  // CHECK: memref.store %[[VAL_0]], %[[VAL_7]][%[[VAL_3]]] : memref<1xi32>
  // CHECK: }
  // CHECK: %[[VAL_11:.*]] = memref.load %[[VAL_6]][%[[VAL_3]]] : memref<1xf16>
  // CHECK: %[[VAL_12:.*]] = memref.load %[[VAL_7]][%[[VAL_3]]] : memref<1xi32>
  // CHECK: %[[VAL_13:.*]] = arith.cmpf oge, %[[VAL_11]], %[[VAL_9]] : f16
  // CHECK: %[[VAL_14:.*]] = arith.index_cast %[[VAL_8]] : index to i32
  // CHECK: %[[VAL_15:.*]] = arith.select %[[VAL_13]], %[[VAL_14]], %[[VAL_12]] : i32
  // CHECK: %[[VAL_16:.*]] = arith.minimumf %[[VAL_9]], %[[VAL_11]] : f16
  // CHECK: memref.store %[[VAL_16]], %[[VAL_6]][%[[VAL_3]]] : memref<1xf16>
  // CHECK: memref.store %[[VAL_15]], %[[VAL_7]][%[[VAL_3]]] : memref<1xi32>
  hivm.hir.vreduce <min_with_index_right> ins(%src : memref<32xf16>) outs(%dst1, %dst2 : memref<1xf16>, memref<1xi32>) reduce_dims = [0]
  return
}

// -----
// CHECK-LABEL: func.func @test_decompose_r_argmin_float16(
// CHECK-SAME: %[[VAL_0:.*]]: memref<2x5x7xf16, strided<[35, 7, 1], offset: ?>>,
// CHECK-SAME: %[[VAL_1:.*]]: memref<2x5x1xi32>) {
// CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0x7C00 : f16
// CHECK-DAG: %[[VAL_4:.*]] = arith.constant 7 : index
// CHECK-DAG: %[[VAL_5:.*]] = arith.constant 5 : index
// CHECK-DAG: %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[VAL_7:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[VAL_8:.*]] = arith.constant 2 : index
// CHECK: %[[VAL_9:.*]] = memref.alloc() : memref<2x5x1xf16>
// CHECK: scf.for %[[VAL_10:.*]] = %[[VAL_7]] to %[[VAL_8]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_11:.*]] = %[[VAL_7]] to %[[VAL_5]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_12:.*]] = %[[VAL_7]] to %[[VAL_4]] step %[[VAL_6]] {
// CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_0]][%[[VAL_10]], %[[VAL_11]], %[[VAL_12]]] : memref<2x5x7xf16, strided<[35, 7, 1], offset: ?>>
// CHECK: %[[VAL_14:.*]] = arith.cmpi eq, %[[VAL_12]], %[[VAL_7]] : index
// CHECK: scf.if %[[VAL_14]] {
// CHECK: memref.store %[[VAL_3]], %[[VAL_9]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xf16>
// CHECK: memref.store %[[VAL_2]], %[[VAL_1]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xi32>
// CHECK: }
// CHECK: %[[VAL_15:.*]] = memref.load %[[VAL_9]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xf16>
// CHECK: %[[VAL_16:.*]] = memref.load %[[VAL_1]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xi32>
// CHECK: %[[VAL_17:.*]] = arith.cmpf oge, %[[VAL_15]], %[[VAL_13]] : f16
// CHECK: %[[VAL_18:.*]] = arith.index_cast %[[VAL_12]] : index to i32
// CHECK: %[[VAL_19:.*]] = arith.select %[[VAL_17]], %[[VAL_18]], %[[VAL_16]] : i32
// CHECK: %[[VAL_20:.*]] = arith.minimumf %[[VAL_13]], %[[VAL_15]] : f16
// CHECK: memref.store %[[VAL_20]], %[[VAL_9]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xf16>
// CHECK: memref.store %[[VAL_19]], %[[VAL_1]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xi32>
func.func @test_decompose_r_argmin_float16(%src: memref<2x5x7xf16, strided<[35, 7, 1], offset: ?>>, %idx: memref<2x5x1xi32>) {
  %dst = memref.alloc() : memref<2x5x1xf16>
  hivm.hir.vreduce <min_with_index_right> ins(%src : memref<2x5x7xf16, strided<[35, 7, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<2x5x1xf16>, memref<2x5x1xi32>) reduce_dims = [2]
  return
}

// -----
// CHECK-LABEL: func.func @test_decompose_r_argmin_float32(
// CHECK-SAME: %[[VAL_0:.*]]: memref<2x5x7xf32, strided<[35, 7, 1], offset: ?>>,
// CHECK-SAME: %[[VAL_1:.*]]: memref<2x5x1xi32>) {
// CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0x7F800000 : f32
// CHECK-DAG: %[[VAL_4:.*]] = arith.constant 7 : index
// CHECK-DAG: %[[VAL_5:.*]] = arith.constant 5 : index
// CHECK-DAG: %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[VAL_7:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[VAL_8:.*]] = arith.constant 2 : index
// CHECK: %[[VAL_9:.*]] = memref.alloc() : memref<2x5x1xf32>
// CHECK: scf.for %[[VAL_10:.*]] = %[[VAL_7]] to %[[VAL_8]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_11:.*]] = %[[VAL_7]] to %[[VAL_5]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_12:.*]] = %[[VAL_7]] to %[[VAL_4]] step %[[VAL_6]] {
// CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_0]][%[[VAL_10]], %[[VAL_11]], %[[VAL_12]]] : memref<2x5x7xf32, strided<[35, 7, 1], offset: ?>>
// CHECK: %[[VAL_14:.*]] = arith.cmpi eq, %[[VAL_12]], %[[VAL_7]] : index
// CHECK: scf.if %[[VAL_14]] {
// CHECK: memref.store %[[VAL_3]], %[[VAL_9]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xf32>
// CHECK: memref.store %[[VAL_2]], %[[VAL_1]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xi32>
// CHECK: }
// CHECK: %[[VAL_15:.*]] = memref.load %[[VAL_9]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xf32>
// CHECK: %[[VAL_16:.*]] = memref.load %[[VAL_1]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xi32>
// CHECK: %[[VAL_17:.*]] = arith.cmpf oge, %[[VAL_15]], %[[VAL_13]] : f32
// CHECK: %[[VAL_18:.*]] = arith.index_cast %[[VAL_12]] : index to i32
// CHECK: %[[VAL_19:.*]] = arith.select %[[VAL_17]], %[[VAL_18]], %[[VAL_16]] : i32
// CHECK: %[[VAL_20:.*]] = arith.minimumf %[[VAL_13]], %[[VAL_15]] : f32
// CHECK: memref.store %[[VAL_20]], %[[VAL_9]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xf32>
// CHECK: memref.store %[[VAL_19]], %[[VAL_1]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xi32>
func.func @test_decompose_r_argmin_float32(%src: memref<2x5x7xf32, strided<[35, 7, 1], offset: ?>>, %idx: memref<2x5x1xi32>) {
  %dst = memref.alloc() : memref<2x5x1xf32>
  hivm.hir.vreduce <min_with_index_right> ins(%src : memref<2x5x7xf32, strided<[35, 7, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<2x5x1xf32>, memref<2x5x1xi32>) reduce_dims = [2]
  return
}


// -----
// CHECK-LABEL: func.func @test_decomposer_r_argmin_float16_notflatten(
// CHECK-SAME: %[[VAL_0:.*]]: memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>,
// CHECK-SAME: %[[VAL_1:.*]]: memref<1x5x7xi32>) {
// CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0x7C00 : f16
// CHECK-DAG: %[[VAL_4:.*]] = arith.constant 7 : index
// CHECK-DAG: %[[VAL_5:.*]] = arith.constant 5 : index
// CHECK-DAG: %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[VAL_7:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[VAL_8:.*]] = arith.constant 2 : index
// CHECK: %[[VAL_9:.*]] = memref.alloc() : memref<1x5x7xf16>
// CHECK: scf.for %[[VAL_10:.*]] = %[[VAL_7]] to %[[VAL_8]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_11:.*]] = %[[VAL_7]] to %[[VAL_5]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_12:.*]] = %[[VAL_7]] to %[[VAL_4]] step %[[VAL_6]] {
// CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_0]][%[[VAL_10]], %[[VAL_11]], %[[VAL_12]]] : memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>
// CHECK: %[[VAL_14:.*]] = arith.cmpi eq, %[[VAL_10]], %[[VAL_7]] : index
// CHECK: scf.if %[[VAL_14]] {
// CHECK: memref.store %[[VAL_3]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf16>
// CHECK: memref.store %[[VAL_2]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: }
// CHECK: %[[VAL_15:.*]] = memref.load %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf16>
// CHECK: %[[VAL_16:.*]] = memref.load %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: %[[VAL_17:.*]] = arith.cmpf oge, %[[VAL_15]], %[[VAL_13]] : f16
// CHECK: %[[VAL_18:.*]] = arith.index_cast %[[VAL_10]] : index to i32
// CHECK: %[[VAL_19:.*]] = arith.select %[[VAL_17]], %[[VAL_18]], %[[VAL_16]] : i32
// CHECK: %[[VAL_20:.*]] = arith.minimumf %[[VAL_13]], %[[VAL_15]] : f16
// CHECK: memref.store %[[VAL_20]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf16>
// CHECK: memref.store %[[VAL_19]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
func.func @test_decomposer_r_argmin_float16_notflatten(%src: memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xf16>
  hivm.hir.vreduce <min_with_index_right> ins(%src : memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xf16>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// -----
// CHECK-LABEL: func.func @test_decompose_r_argmin_float32_notflatten(
// CHECK-SAME: %[[VAL_0:.*]]: memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>,
// CHECK-SAME: %[[VAL_1:.*]]: memref<1x5x7xi32>) {
// CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0x7F800000 : f32
// CHECK-DAG: %[[VAL_4:.*]] = arith.constant 7 : index
// CHECK-DAG: %[[VAL_5:.*]] = arith.constant 5 : index
// CHECK-DAG: %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[VAL_7:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[VAL_8:.*]] = arith.constant 2 : index
// CHECK: %[[VAL_9:.*]] = memref.alloc() : memref<1x5x7xf32>
// CHECK: scf.for %[[VAL_10:.*]] = %[[VAL_7]] to %[[VAL_8]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_11:.*]] = %[[VAL_7]] to %[[VAL_5]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_12:.*]] = %[[VAL_7]] to %[[VAL_4]] step %[[VAL_6]] {
// CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_0]][%[[VAL_10]], %[[VAL_11]], %[[VAL_12]]] : memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>
// CHECK: %[[VAL_14:.*]] = arith.cmpi eq, %[[VAL_10]], %[[VAL_7]] : index
// CHECK: scf.if %[[VAL_14]] {
// CHECK: memref.store %[[VAL_3]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf32>
// CHECK: memref.store %[[VAL_2]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: }
// CHECK: %[[VAL_15:.*]] = memref.load %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf32>
// CHECK: %[[VAL_16:.*]] = memref.load %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: %[[VAL_17:.*]] = arith.cmpf oge, %[[VAL_15]], %[[VAL_13]] : f32
// CHECK: %[[VAL_18:.*]] = arith.index_cast %[[VAL_10]] : index to i32
// CHECK: %[[VAL_19:.*]] = arith.select %[[VAL_17]], %[[VAL_18]], %[[VAL_16]] : i32
// CHECK: %[[VAL_20:.*]] = arith.minimumf %[[VAL_13]], %[[VAL_15]] : f32
// CHECK: memref.store %[[VAL_20]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf32>
// CHECK: memref.store %[[VAL_19]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
func.func @test_decompose_r_argmin_float32_notflatten(%src: memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xf32>
  hivm.hir.vreduce <min_with_index_right> ins(%src : memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xf32>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_r_index_int64() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant -9223372036854775808 : i64
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 2 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<2x2xi64>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<1x2xi64>
  // CHECK: %[[VAL_7:.*]] = memref.alloc() : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi64>
  %dst1 = memref.alloc() : memref<1x2xi64>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: scf.for %[[VAL_9:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: %[[VAL_10:.*]] = memref.load %[[VAL_5]][%[[VAL_8]], %[[VAL_9]]] : memref<2x2xi64>
  // CHECK: %[[VAL_11:.*]] = arith.cmpi eq, %[[VAL_8]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_11]] {
  // CHECK: memref.store %[[VAL_1]], %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi64>
  // CHECK: memref.store %[[VAL_0]], %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: }
  // CHECK: %[[VAL_12:.*]] = memref.load %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi64>
  // CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: %[[VAL_14:.*]] = arith.cmpi sle, %[[VAL_12]], %[[VAL_10]] : i64
  // CHECK: %[[VAL_15:.*]] = arith.index_cast %[[VAL_8]] : index to i32
  // CHECK: %[[VAL_16:.*]] = arith.select %[[VAL_14]], %[[VAL_15]], %[[VAL_13]] : i32
  // CHECK: %[[VAL_17:.*]] = arith.maxsi %[[VAL_10]], %[[VAL_12]] : i64
  // CHECK: memref.store %[[VAL_17]], %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi64>
  // CHECK: memref.store %[[VAL_16]], %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x2xi64>) outs(%dst1, %dst2 : memref<1x2xi64>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_r_index_int32() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant -2147483648 : i32
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 2 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<2x2xi32>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<1x2xi32>
  // CHECK: %[[VAL_7:.*]] = memref.alloc() : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi32>
  %dst1 = memref.alloc() : memref<1x2xi32>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: scf.for %[[VAL_9:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: %[[VAL_10:.*]] = memref.load %[[VAL_5]][%[[VAL_8]], %[[VAL_9]]] : memref<2x2xi32>
  // CHECK: %[[VAL_11:.*]] = arith.cmpi eq, %[[VAL_8]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_11]] {
  // CHECK: memref.store %[[VAL_1]], %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: memref.store %[[VAL_0]], %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: }
  // CHECK: %[[VAL_12:.*]] = memref.load %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: %[[VAL_14:.*]] = arith.cmpi sle, %[[VAL_12]], %[[VAL_10]] : i32
  // CHECK: %[[VAL_15:.*]] = arith.index_cast %[[VAL_8]] : index to i32
  // CHECK: %[[VAL_16:.*]] = arith.select %[[VAL_14]], %[[VAL_15]], %[[VAL_13]] : i32
  // CHECK: %[[VAL_17:.*]] = arith.maxsi %[[VAL_10]], %[[VAL_12]] : i32
  // CHECK: memref.store %[[VAL_17]], %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: memref.store %[[VAL_16]], %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x2xi32>) outs(%dst1, %dst2 : memref<1x2xi32>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_r_index_int16() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant -32768 : i16
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 2 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<2x2xi16>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<1x2xi16>
  // CHECK: %[[VAL_7:.*]] = memref.alloc() : memref<1x2xi32>
  %src = memref.alloc() : memref<2x2xi16>
  %dst1 = memref.alloc() : memref<1x2xi16>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: scf.for %[[VAL_9:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: %[[VAL_10:.*]] = memref.load %[[VAL_5]][%[[VAL_8]], %[[VAL_9]]] : memref<2x2xi16>
  // CHECK: %[[VAL_11:.*]] = arith.cmpi eq, %[[VAL_8]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_11]] {
  // CHECK: memref.store %[[VAL_1]], %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi16>
  // CHECK: memref.store %[[VAL_0]], %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: }
  // CHECK: %[[VAL_12:.*]] = memref.load %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi16>
  // CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  // CHECK: %[[VAL_14:.*]] = arith.cmpi sle, %[[VAL_12]], %[[VAL_10]] : i16
  // CHECK: %[[VAL_15:.*]] = arith.index_cast %[[VAL_8]] : index to i32
  // CHECK: %[[VAL_16:.*]] = arith.select %[[VAL_14]], %[[VAL_15]], %[[VAL_13]] : i32
  // CHECK: %[[VAL_17:.*]] = arith.maxsi %[[VAL_10]], %[[VAL_12]] : i16
  // CHECK: memref.store %[[VAL_17]], %[[VAL_6]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi16>
  // CHECK: memref.store %[[VAL_16]], %[[VAL_7]][%[[VAL_3]], %[[VAL_9]]] : memref<1x2xi32>
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x2xi16>) outs(%dst1, %dst2 : memref<1x2xi16>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_r_index_float32() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0xFF800000 : f32
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 32 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<32xf32>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<1xf32>
  // CHECK: %[[VAL_7:.*]] = memref.alloc() : memref<1xi32>
  %src = memref.alloc() : memref<32xf32>
  %dst1 = memref.alloc() : memref<1xf32>
  %dst2 = memref.alloc() : memref<1xi32>
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: %[[VAL_9:.*]] = memref.load %[[VAL_5]][%[[VAL_8]]] : memref<32xf32>
  // CHECK: %[[VAL_10:.*]] = arith.cmpi eq, %[[VAL_8]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_10]] {
  // CHECK: memref.store %[[VAL_1]], %[[VAL_6]][%[[VAL_3]]] : memref<1xf32>
  // CHECK: memref.store %[[VAL_0]], %[[VAL_7]][%[[VAL_3]]] : memref<1xi32>
  // CHECK: }
  // CHECK: %[[VAL_11:.*]] = memref.load %[[VAL_6]][%[[VAL_3]]] : memref<1xf32>
  // CHECK: %[[VAL_12:.*]] = memref.load %[[VAL_7]][%[[VAL_3]]] : memref<1xi32>
  // CHECK: %[[VAL_13:.*]] = arith.cmpf ole, %[[VAL_11]], %[[VAL_9]] : f32
  // CHECK: %[[VAL_14:.*]] = arith.index_cast %[[VAL_8]] : index to i32
  // CHECK: %[[VAL_15:.*]] = arith.select %[[VAL_13]], %[[VAL_14]], %[[VAL_12]] : i32
  // CHECK: %[[VAL_16:.*]] = arith.maximumf %[[VAL_9]], %[[VAL_11]] : f32
  // CHECK: memref.store %[[VAL_16]], %[[VAL_6]][%[[VAL_3]]] : memref<1xf32>
  // CHECK: memref.store %[[VAL_15]], %[[VAL_7]][%[[VAL_3]]] : memref<1xi32>
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<32xf32>) outs(%dst1, %dst2 : memref<1xf32>, memref<1xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_r_index_float16() {
  // CHECK-DAG: %[[VAL_0:.*]] = arith.constant 0 : i32
  // CHECK-DAG: %[[VAL_1:.*]] = arith.constant 0xFC00 : f16
  // CHECK-DAG: %[[VAL_2:.*]] = arith.constant 1 : index
  // CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0 : index
  // CHECK-DAG: %[[VAL_4:.*]] = arith.constant 32 : index
  // CHECK: %[[VAL_5:.*]] = memref.alloc() : memref<32xf16>
  // CHECK: %[[VAL_6:.*]] = memref.alloc() : memref<1xf16>
  // CHECK: %[[VAL_7:.*]] = memref.alloc() : memref<1xi32>
  %src = memref.alloc() : memref<32xf16>
  %dst1 = memref.alloc() : memref<1xf16>
  %dst2 = memref.alloc() : memref<1xi32>
  // CHECK: scf.for %[[VAL_8:.*]] = %[[VAL_3]] to %[[VAL_4]] step %[[VAL_2]] {
  // CHECK: %[[VAL_9:.*]] = memref.load %[[VAL_5]][%[[VAL_8]]] : memref<32xf16>
  // CHECK: %[[VAL_10:.*]] = arith.cmpi eq, %[[VAL_8]], %[[VAL_3]] : index
  // CHECK: scf.if %[[VAL_10]] {
  // CHECK: memref.store %[[VAL_1]], %[[VAL_6]][%[[VAL_3]]] : memref<1xf16>
  // CHECK: memref.store %[[VAL_0]], %[[VAL_7]][%[[VAL_3]]] : memref<1xi32>
  // CHECK: }
  // CHECK: %[[VAL_11:.*]] = memref.load %[[VAL_6]][%[[VAL_3]]] : memref<1xf16>
  // CHECK: %[[VAL_12:.*]] = memref.load %[[VAL_7]][%[[VAL_3]]] : memref<1xi32>
  // CHECK: %[[VAL_13:.*]] = arith.cmpf ole, %[[VAL_11]], %[[VAL_9]] : f16
  // CHECK: %[[VAL_14:.*]] = arith.index_cast %[[VAL_8]] : index to i32
  // CHECK: %[[VAL_15:.*]] = arith.select %[[VAL_13]], %[[VAL_14]], %[[VAL_12]] : i32
  // CHECK: %[[VAL_16:.*]] = arith.maximumf %[[VAL_9]], %[[VAL_11]] : f16
  // CHECK: memref.store %[[VAL_16]], %[[VAL_6]][%[[VAL_3]]] : memref<1xf16>
  // CHECK: memref.store %[[VAL_15]], %[[VAL_7]][%[[VAL_3]]] : memref<1xi32>
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<32xf16>) outs(%dst1, %dst2 : memref<1xf16>, memref<1xi32>) reduce_dims = [0]
  return
}

// -----
// CHECK-LABEL: func.func @test_decompose_r_argmax_float16(
// CHECK-SAME: %[[VAL_0:.*]]: memref<2x5x7xf16, strided<[35, 7, 1], offset: ?>>,
// CHECK-SAME: %[[VAL_1:.*]]: memref<2x5x1xi32>) {
// CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0xFC00 : f16
// CHECK-DAG: %[[VAL_4:.*]] = arith.constant 7 : index
// CHECK-DAG: %[[VAL_5:.*]] = arith.constant 5 : index
// CHECK-DAG: %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[VAL_7:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[VAL_8:.*]] = arith.constant 2 : index
// CHECK: %[[VAL_9:.*]] = memref.alloc() : memref<2x5x1xf16>
// CHECK: scf.for %[[VAL_10:.*]] = %[[VAL_7]] to %[[VAL_8]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_11:.*]] = %[[VAL_7]] to %[[VAL_5]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_12:.*]] = %[[VAL_7]] to %[[VAL_4]] step %[[VAL_6]] {
// CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_0]][%[[VAL_10]], %[[VAL_11]], %[[VAL_12]]] : memref<2x5x7xf16, strided<[35, 7, 1], offset: ?>>
// CHECK: %[[VAL_14:.*]] = arith.cmpi eq, %[[VAL_12]], %[[VAL_7]] : index
// CHECK: scf.if %[[VAL_14]] {
// CHECK: memref.store %[[VAL_3]], %[[VAL_9]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xf16>
// CHECK: memref.store %[[VAL_2]], %[[VAL_1]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xi32>
// CHECK: }
// CHECK: %[[VAL_15:.*]] = memref.load %[[VAL_9]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xf16>
// CHECK: %[[VAL_16:.*]] = memref.load %[[VAL_1]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xi32>
// CHECK: %[[VAL_17:.*]] = arith.cmpf ole, %[[VAL_15]], %[[VAL_13]] : f16
// CHECK: %[[VAL_18:.*]] = arith.index_cast %[[VAL_12]] : index to i32
// CHECK: %[[VAL_19:.*]] = arith.select %[[VAL_17]], %[[VAL_18]], %[[VAL_16]] : i32
// CHECK: %[[VAL_20:.*]] = arith.maximumf %[[VAL_13]], %[[VAL_15]] : f16
// CHECK: memref.store %[[VAL_20]], %[[VAL_9]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xf16>
// CHECK: memref.store %[[VAL_19]], %[[VAL_1]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xi32>
func.func @test_decompose_r_argmax_float16(%src: memref<2x5x7xf16, strided<[35, 7, 1], offset: ?>>, %idx: memref<2x5x1xi32>) {
  %dst = memref.alloc() : memref<2x5x1xf16>
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x5x7xf16, strided<[35, 7, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<2x5x1xf16>, memref<2x5x1xi32>) reduce_dims = [2]
  return
}

// -----
// CHECK-LABEL: func.func @test_decompose_r_argmax_float32(
// CHECK-SAME: %[[VAL_0:.*]]: memref<2x5x7xf32, strided<[35, 7, 1], offset: ?>>,
// CHECK-SAME: %[[VAL_1:.*]]: memref<2x5x1xi32>) {
// CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0xFF800000 : f32
// CHECK-DAG: %[[VAL_4:.*]] = arith.constant 7 : index
// CHECK-DAG: %[[VAL_5:.*]] = arith.constant 5 : index
// CHECK-DAG: %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[VAL_7:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[VAL_8:.*]] = arith.constant 2 : index
// CHECK: %[[VAL_9:.*]] = memref.alloc() : memref<2x5x1xf32>
// CHECK: scf.for %[[VAL_10:.*]] = %[[VAL_7]] to %[[VAL_8]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_11:.*]] = %[[VAL_7]] to %[[VAL_5]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_12:.*]] = %[[VAL_7]] to %[[VAL_4]] step %[[VAL_6]] {
// CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_0]][%[[VAL_10]], %[[VAL_11]], %[[VAL_12]]] : memref<2x5x7xf32, strided<[35, 7, 1], offset: ?>>
// CHECK: %[[VAL_14:.*]] = arith.cmpi eq, %[[VAL_12]], %[[VAL_7]] : index
// CHECK: scf.if %[[VAL_14]] {
// CHECK: memref.store %[[VAL_3]], %[[VAL_9]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xf32>
// CHECK: memref.store %[[VAL_2]], %[[VAL_1]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xi32>
// CHECK: }
// CHECK: %[[VAL_15:.*]] = memref.load %[[VAL_9]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xf32>
// CHECK: %[[VAL_16:.*]] = memref.load %[[VAL_1]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xi32>
// CHECK: %[[VAL_17:.*]] = arith.cmpf ole, %[[VAL_15]], %[[VAL_13]] : f32
// CHECK: %[[VAL_18:.*]] = arith.index_cast %[[VAL_12]] : index to i32
// CHECK: %[[VAL_19:.*]] = arith.select %[[VAL_17]], %[[VAL_18]], %[[VAL_16]] : i32
// CHECK: %[[VAL_20:.*]] = arith.maximumf %[[VAL_13]], %[[VAL_15]] : f32
// CHECK: memref.store %[[VAL_20]], %[[VAL_9]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xf32>
// CHECK: memref.store %[[VAL_19]], %[[VAL_1]][%[[VAL_10]], %[[VAL_11]], %[[VAL_7]]] : memref<2x5x1xi32>
func.func @test_decompose_r_argmax_float32(%src: memref<2x5x7xf32, strided<[35, 7, 1], offset: ?>>, %idx: memref<2x5x1xi32>) {
  %dst = memref.alloc() : memref<2x5x1xf32>
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x5x7xf32, strided<[35, 7, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<2x5x1xf32>, memref<2x5x1xi32>) reduce_dims = [2]
  return
}

// -----
// CHECK-LABEL: func.func @test_decomposer_r_argmax_float16_notflatten(
// CHECK-SAME: %[[VAL_0:.*]]: memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>,
// CHECK-SAME: %[[VAL_1:.*]]: memref<1x5x7xi32>) {
// CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0xFC00 : f16
// CHECK-DAG: %[[VAL_4:.*]] = arith.constant 7 : index
// CHECK-DAG: %[[VAL_5:.*]] = arith.constant 5 : index
// CHECK-DAG: %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[VAL_7:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[VAL_8:.*]] = arith.constant 2 : index
// CHECK: %[[VAL_9:.*]] = memref.alloc() : memref<1x5x7xf16>
// CHECK: scf.for %[[VAL_10:.*]] = %[[VAL_7]] to %[[VAL_8]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_11:.*]] = %[[VAL_7]] to %[[VAL_5]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_12:.*]] = %[[VAL_7]] to %[[VAL_4]] step %[[VAL_6]] {
// CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_0]][%[[VAL_10]], %[[VAL_11]], %[[VAL_12]]] : memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>
// CHECK: %[[VAL_14:.*]] = arith.cmpi eq, %[[VAL_10]], %[[VAL_7]] : index
// CHECK: scf.if %[[VAL_14]] {
// CHECK: memref.store %[[VAL_3]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf16>
// CHECK: memref.store %[[VAL_2]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: }
// CHECK: %[[VAL_15:.*]] = memref.load %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf16>
// CHECK: %[[VAL_16:.*]] = memref.load %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: %[[VAL_17:.*]] = arith.cmpf ole, %[[VAL_15]], %[[VAL_13]] : f16
// CHECK: %[[VAL_18:.*]] = arith.index_cast %[[VAL_10]] : index to i32
// CHECK: %[[VAL_19:.*]] = arith.select %[[VAL_17]], %[[VAL_18]], %[[VAL_16]] : i32
// CHECK: %[[VAL_20:.*]] = arith.maximumf %[[VAL_13]], %[[VAL_15]] : f16
// CHECK: memref.store %[[VAL_20]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf16>
// CHECK: memref.store %[[VAL_19]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
func.func @test_decomposer_r_argmax_float16_notflatten(%src: memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xf16>
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x5x7xf16, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xf16>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// -----
// CHECK-LABEL: func.func @test_decompose_r_argmax_float32_notflatten(
// CHECK-SAME: %[[VAL_0:.*]]: memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>,
// CHECK-SAME: %[[VAL_1:.*]]: memref<1x5x7xi32>) {
// CHECK-DAG: %[[VAL_2:.*]] = arith.constant 0 : i32
// CHECK-DAG: %[[VAL_3:.*]] = arith.constant 0xFF800000 : f32
// CHECK-DAG: %[[VAL_4:.*]] = arith.constant 7 : index
// CHECK-DAG: %[[VAL_5:.*]] = arith.constant 5 : index
// CHECK-DAG: %[[VAL_6:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[VAL_7:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[VAL_8:.*]] = arith.constant 2 : index
// CHECK: %[[VAL_9:.*]] = memref.alloc() : memref<1x5x7xf32>
// CHECK: scf.for %[[VAL_10:.*]] = %[[VAL_7]] to %[[VAL_8]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_11:.*]] = %[[VAL_7]] to %[[VAL_5]] step %[[VAL_6]] {
// CHECK: scf.for %[[VAL_12:.*]] = %[[VAL_7]] to %[[VAL_4]] step %[[VAL_6]] {
// CHECK: %[[VAL_13:.*]] = memref.load %[[VAL_0]][%[[VAL_10]], %[[VAL_11]], %[[VAL_12]]] : memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>
// CHECK: %[[VAL_14:.*]] = arith.cmpi eq, %[[VAL_10]], %[[VAL_7]] : index
// CHECK: scf.if %[[VAL_14]] {
// CHECK: memref.store %[[VAL_3]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf32>
// CHECK: memref.store %[[VAL_2]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: }
// CHECK: %[[VAL_15:.*]] = memref.load %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf32>
// CHECK: %[[VAL_16:.*]] = memref.load %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
// CHECK: %[[VAL_17:.*]] = arith.cmpf ole, %[[VAL_15]], %[[VAL_13]] : f32
// CHECK: %[[VAL_18:.*]] = arith.index_cast %[[VAL_10]] : index to i32
// CHECK: %[[VAL_19:.*]] = arith.select %[[VAL_17]], %[[VAL_18]], %[[VAL_16]] : i32
// CHECK: %[[VAL_20:.*]] = arith.maximumf %[[VAL_13]], %[[VAL_15]] : f32
// CHECK: memref.store %[[VAL_20]], %[[VAL_9]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xf32>
// CHECK: memref.store %[[VAL_19]], %[[VAL_1]][%[[VAL_7]], %[[VAL_11]], %[[VAL_12]]] : memref<1x5x7xi32>
func.func @test_decompose_r_argmax_float32_notflatten(%src: memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xf32>
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x5x7xf32, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xf32>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_ar_i1() {
  %src = memref.alloc() : memref<24x32xi1>
  %dst = memref.alloc() : memref<24x1xi1>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xi1>) outs(%dst : memref<24x1xi1>) reduce_dims = [1]
  return
}

// -----
func.func @test_reduce_max_ar_i8() {
  %src = memref.alloc() : memref<24x32xi8>
  %dst = memref.alloc() : memref<24x1xi8>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xi8>) outs(%dst : memref<24x1xi8>) reduce_dims = [1]
  return
}

// -----
func.func @test_reduce_max_ar_ui8() {
  %src = memref.alloc() : memref<24x32xui8>
  %dst = memref.alloc() : memref<24x1xui8>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xui8>) outs(%dst : memref<24x1xui8>) reduce_dims = [1]
  return
}

// -----
func.func @test_reduce_max_ar_i16() {
  %src = memref.alloc() : memref<24x32xi16>
  %dst = memref.alloc() : memref<24x1xi16>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xi16>) outs(%dst : memref<24x1xi16>) reduce_dims = [1]
  return
}

// -----
func.func @test_reduce_max_ar_ui16() {
  %src = memref.alloc() : memref<24x32xui16>
  %dst = memref.alloc() : memref<24x1xui16>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xui16>) outs(%dst : memref<24x1xui16>) reduce_dims = [1]
  return
}

// -----
func.func @test_reduce_max_ar_i32() {
  %src = memref.alloc() : memref<24x32xi32>
  %dst = memref.alloc() : memref<24x1xi32>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xi32>) outs(%dst : memref<24x1xi32>) reduce_dims = [1]
  return
}

// -----
func.func @test_reduce_max_ar_ui32() {
  %src = memref.alloc() : memref<24x32xui32>
  %dst = memref.alloc() : memref<24x1xui32>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xui32>) outs(%dst : memref<24x1xui32>) reduce_dims = [1]
  return
}

// -----
func.func @test_reduce_max_ra_i1() {
  %src = memref.alloc() : memref<24x32xi1>
  %dst = memref.alloc() : memref<1x32xi1>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xi1>) outs(%dst : memref<1x32xi1>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_ra_i8() {
  %src = memref.alloc() : memref<24x32xi8>
  %dst = memref.alloc() : memref<1x32xi8>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xi8>) outs(%dst : memref<1x32xi8>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_ra_ui8() {
  %src = memref.alloc() : memref<24x32xui8>
  %dst = memref.alloc() : memref<1x32xui8>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xui8>) outs(%dst : memref<1x32xui8>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_ra_i16() {
  %src = memref.alloc() : memref<24x32xi16>
  %dst = memref.alloc() : memref<1x32xi16>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xi16>) outs(%dst : memref<1x32xi16>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_ra_ui16() {
  %src = memref.alloc() : memref<24x32xui16>
  %dst = memref.alloc() : memref<1x32xui16>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xui16>) outs(%dst : memref<1x32xui16>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_ra_i32() {
  %src = memref.alloc() : memref<24x32xi32>
  %dst = memref.alloc() : memref<1x32xi32>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xi32>) outs(%dst : memref<1x32xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_ra_ui32() {
  %src = memref.alloc() : memref<24x32xui32>
  %dst = memref.alloc() : memref<1x32xui32>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xui32>) outs(%dst : memref<1x32xui32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_ra_f16() {
  %src = memref.alloc() : memref<24x32xf16>
  %dst = memref.alloc() : memref<1x32xf16>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xf16>) outs(%dst : memref<1x32xf16>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_ra_f32() {
  %src = memref.alloc() : memref<24x32xf32>
  %dst = memref.alloc() : memref<1x32xf32>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<24x32xf32>) outs(%dst : memref<1x32xf32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_r_i1() {
  %src = memref.alloc() : memref<32xi1>
  %dst = memref.alloc() : memref<1xi1>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<32xi1>) outs(%dst : memref<1xi1>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_r_i8() {
  %src = memref.alloc() : memref<32xi8>
  %dst = memref.alloc() : memref<1xi8>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<32xi8>) outs(%dst : memref<1xi8>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_r_ui8() {
  %src = memref.alloc() : memref<32xui8>
  %dst = memref.alloc() : memref<1xui8>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<32xui8>) outs(%dst : memref<1xui8>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_r_i16() {
  %src = memref.alloc() : memref<32xi16>
  %dst = memref.alloc() : memref<1xi16>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<32xi16>) outs(%dst : memref<1xi16>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_r_ui16() {
  %src = memref.alloc() : memref<32xui16>
  %dst = memref.alloc() : memref<1xui16>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<32xui16>) outs(%dst : memref<1xui16>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_r_i32() {
  %src = memref.alloc() : memref<32xi32>
  %dst = memref.alloc() : memref<1xi32>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<32xi32>) outs(%dst : memref<1xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_r_ui32() {
  %src = memref.alloc() : memref<32xui32>
  %dst = memref.alloc() : memref<1xui32>
  // CHECK: hivm.hir.vreduce <max>
  // CHECK-NOT: for
  hivm.hir.vreduce <max> ins(%src : memref<32xui32>) outs(%dst : memref<1xui32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_index_i1() {
  %src = memref.alloc() : memref<2x2xi1>
  %dst1 = memref.alloc() : memref<1x2xi1>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: hivm.hir.vreduce <max_with_index_left>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x2xi1>) outs(%dst1, %dst2 : memref<1x2xi1>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_index_i8() {
  %src = memref.alloc() : memref<2x2xi8>
  %dst1 = memref.alloc() : memref<1x2xi8>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: hivm.hir.vreduce <max_with_index_left>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x2xi8>) outs(%dst1, %dst2 : memref<1x2xi8>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_index_ui8() {
  %src = memref.alloc() : memref<2x2xui8>
  %dst1 = memref.alloc() : memref<1x2xui8>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: hivm.hir.vreduce <max_with_index_left>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x2xui8>) outs(%dst1, %dst2 : memref<1x2xui8>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_index_f16() {
  %src = memref.alloc() : memref<2x2xf16>
  %dst1 = memref.alloc() : memref<1x2xf16>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: hivm.hir.vreduce <max_with_index_left>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x2xf16>) outs(%dst1, %dst2 : memref<1x2xf16>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_index_f32() {
  %src = memref.alloc() : memref<2x2xf32>
  %dst1 = memref.alloc() : memref<1x2xf32>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: hivm.hir.vreduce <max_with_index_left>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x2xf32>) outs(%dst1, %dst2 : memref<1x2xf32>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_decompose_argmax_i1(%src: memref<2x5x7xi1, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xi1>
  // CHECK: hivm.hir.vreduce <max_with_index_left>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x5x7xi1, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xi1>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_decompose_argmax_i8(%src: memref<2x5x7xi8, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xi8>
  // CHECK: hivm.hir.vreduce <max_with_index_left>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x5x7xi8, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xi8>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_decompose_argmax_ui8(%src: memref<2x5x7xui8, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xui8>
  // CHECK: hivm.hir.vreduce <max_with_index_left>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_left> ins(%src : memref<2x5x7xui8, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xui8>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_r_index_i1() {
  %src = memref.alloc() : memref<2x2xi1>
  %dst1 = memref.alloc() : memref<1x2xi1>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x2xi1>) outs(%dst1, %dst2 : memref<1x2xi1>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_r_index_i8() {
  %src = memref.alloc() : memref<2x2xi8>
  %dst1 = memref.alloc() : memref<1x2xi8>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x2xi8>) outs(%dst1, %dst2 : memref<1x2xi8>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_r_index_ui8() {
  %src = memref.alloc() : memref<2x2xui8>
  %dst1 = memref.alloc() : memref<1x2xui8>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x2xui8>) outs(%dst1, %dst2 : memref<1x2xui8>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_r_index_f16() {
  %src = memref.alloc() : memref<2x2xf16>
  %dst1 = memref.alloc() : memref<1x2xf16>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x2xf16>) outs(%dst1, %dst2 : memref<1x2xf16>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_r_index_f32() {
  %src = memref.alloc() : memref<2x2xf32>
  %dst1 = memref.alloc() : memref<1x2xf32>
  %dst2 = memref.alloc() : memref<1x2xi32>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x2xf32>) outs(%dst1, %dst2 : memref<1x2xf32>, memref<1x2xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_r_index_dim0_I1() {
  %src = memref.alloc() : memref<32xi1>
  %dst1 = memref.alloc() : memref<1xi1>
  %dst2 = memref.alloc() : memref<1xi32>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<32xi1>) outs(%dst1, %dst2 : memref<1xi1>, memref<1xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_r_index_dim0_I8() {
  %src = memref.alloc() : memref<32xi8>
  %dst1 = memref.alloc() : memref<1xi8>
  %dst2 = memref.alloc() : memref<1xi32>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<32xi8>) outs(%dst1, %dst2 : memref<1xi8>, memref<1xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_reduce_max_with_r_index_dim0_UI8() {
  %src = memref.alloc() : memref<32xui8>
  %dst1 = memref.alloc() : memref<1xui8>
  %dst2 = memref.alloc() : memref<1xi32>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<32xui8>) outs(%dst1, %dst2 : memref<1xui8>, memref<1xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_decompose_r_argmax_I1(%src: memref<2x5x7xi1, strided<[35, 7, 1], offset: ?>>, %idx: memref<2x5x1xi32>) {
  %dst = memref.alloc() : memref<2x5x1xi1>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x5x7xi1, strided<[35, 7, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<2x5x1xi1>, memref<2x5x1xi32>) reduce_dims = [2]
  return
}

// -----
func.func @test_decompose_r_argmax_I8(%src: memref<2x5x7xi8, strided<[35, 7, 1], offset: ?>>, %idx: memref<2x5x1xi32>) {
  %dst = memref.alloc() : memref<2x5x1xi8>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x5x7xi8, strided<[35, 7, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<2x5x1xi8>, memref<2x5x1xi32>) reduce_dims = [2]
  return
}

// -----
func.func @test_decompose_r_argmax_UI8(%src: memref<2x5x7xui8, strided<[35, 7, 1], offset: ?>>, %idx: memref<2x5x1xi32>) {
  %dst = memref.alloc() : memref<2x5x1xui8>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x5x7xui8, strided<[35, 7, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<2x5x1xui8>, memref<2x5x1xi32>) reduce_dims = [2]
  return
}

// -----
func.func @test_decomposer_r_argmax_I1_notflatten(%src: memref<2x5x7xi1, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xi1>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x5x7xi1, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xi1>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_decomposer_r_argmax_I8_notflatten(%src: memref<2x5x7xi8, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xi8>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x5x7xi8, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xi8>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// -----
func.func @test_decomposer_r_argmax_UI8_notflatten(%src: memref<2x5x7xui8, strided<[96, 16, 1], offset: ?>>, %idx: memref<1x5x7xi32>) {
  %dst = memref.alloc() : memref<1x5x7xui8>
  // CHECK: hivm.hir.vreduce <max_with_index_right>
  // CHECK-NOT: for
  hivm.hir.vreduce <max_with_index_right> ins(%src : memref<2x5x7xui8, strided<[96, 16, 1], offset: ?>>)
                                    outs(%dst, %idx : memref<1x5x7xui8>, memref<1x5x7xi32>) reduce_dims = [0]
  return
}

// CHECK-LABEL:   func.func @test_vabs_1d() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 256 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<1xi64>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<256xi64>
// CHECK:           scf.for %[[VAL_5:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_6:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi64>
// CHECK:             %[[VAL_7:.*]] = math.absi %[[VAL_6:.*]] : i64
// CHECK:             memref.store %[[VAL_7:.*]], %[[VAL_4:.*]]{{\[}}%[[VAL_5:.*]]] : memref<256xi64>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vabs_1d() {
  %src = memref.alloc() : memref<1xi64>
  %dst = memref.alloc() : memref<256xi64>
  hivm.hir.vabs ins(%src : memref<1xi64>)
               outs(%dst : memref<256xi64>) broadcast = [0]

  return
}

// -----
// CHECK-LABEL:   func.func @test_vabs_2d() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 256 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<256x1xi64>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<256x256xi64>
// CHECK:           scf.for %[[VAL_5:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:               %[[VAL_7:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_5:.*]], %[[VAL_1:.*]]] : memref<256x1xi64>
// CHECK:               %[[VAL_8:.*]] = math.absi %[[VAL_7:.*]] : i64
// CHECK:               memref.store %[[VAL_8:.*]], %[[VAL_4:.*]]{{\[}}%[[VAL_5:.*]], %[[VAL_6:.*]]] : memref<256x256xi64>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vabs_2d() {
  %src = memref.alloc() : memref<256x1xi64>
  %dst = memref.alloc() : memref<256x256xi64>
  hivm.hir.vabs ins(%src : memref<256x1xi64>)
               outs(%dst : memref<256x256xi64>) broadcast = [1]

  return
}

// -----
// CHECK-LABEL:   func.func @test_vshr_1d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 8 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<8xi64>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<8xi64>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<1xi64>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_7:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_6:.*]]] : memref<8xi64>
// CHECK:             %[[VAL_8:.*]] = memref.load %[[VAL_5:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi64>
// CHECK:             %[[VAL_9:.*]] = arith.shrsi %[[VAL_7:.*]], %[[VAL_8:.*]] : i64
// CHECK:             memref.store %[[VAL_9:.*]], %[[VAL_4:.*]]{{\[}}%[[VAL_6:.*]]] : memref<8xi64>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vshr_1d_i64() {
   %allocIn0 = memref.alloc() : memref<8xi64>
   %allocOut = memref.alloc() : memref<8xi64>
   %cst = memref.alloc() : memref<1xi64>
   hivm.hir.vshr ins(%allocIn0, %cst : memref<8xi64>, memref<1xi64>) outs(%allocOut : memref<8xi64>) broadcast = [0]
   return
}

// -----
// CHECK-LABEL:   func.func @test_vshr_2d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 8 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_3:.*]] = arith.constant 64 : index
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<64x8xi64>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<64x8xi64>
// CHECK:           %[[VAL_6:.*]] = memref.alloc() : memref<64x1xi64>
// CHECK:           scf.for %[[VAL_7:.*]] = %[[VAL_2:.*]] to %[[VAL_3:.*]] step %[[VAL_1:.*]] {
// CHECK:             scf.for %[[VAL_8:.*]] = %[[VAL_2:.*]] to %[[VAL_0:.*]] step %[[VAL_1:.*]] {
// CHECK:               %[[VAL_9:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x8xi64>
// CHECK:               %[[VAL_10:.*]] = memref.load %[[VAL_6:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_2:.*]]] : memref<64x1xi64>
// CHECK:               %[[VAL_11:.*]] = arith.shrsi %[[VAL_9:.*]], %[[VAL_10:.*]] : i64
// CHECK:               memref.store %[[VAL_11:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x8xi64>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vshr_2d_i64() {
   %allocIn0 = memref.alloc() : memref<64x8xi64>
   %allocOut = memref.alloc() : memref<64x8xi64>
   %cst = memref.alloc() : memref<64x1xi64>
   hivm.hir.vshr ins(%allocIn0, %cst : memref<64x8xi64>, memref<64x1xi64>) outs(%allocOut : memref<64x8xi64>) broadcast = [1]
   return
}

// -----
// Mem-based default (no hacc.target / Ascend910B*): shaped i16/i32 shift amounts
// lower to scalar loops. Reg-based Ascend950 keeps HIVM (see test below).
// CHECK-LABEL:   func.func @test_vshr_1d_i32() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 8 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<8xi32>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<8xi32>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<1xi32>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_7:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_6:.*]]] : memref<8xi32>
// CHECK:             %[[VAL_8:.*]] = memref.load %[[VAL_5:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi32>
// CHECK:             %[[VAL_9:.*]] = arith.shrsi %[[VAL_7:.*]], %[[VAL_8:.*]] : i32
// CHECK:             memref.store %[[VAL_9:.*]], %[[VAL_4:.*]]{{\[}}%[[VAL_6:.*]]] : memref<8xi32>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vshr_1d_i32() {
   %allocIn0 = memref.alloc() : memref<8xi32>
   %allocOut = memref.alloc() : memref<8xi32>
   %cst = memref.alloc() : memref<1xi32>
   hivm.hir.vshr ins(%allocIn0, %cst : memref<8xi32>, memref<1xi32>) outs(%allocOut : memref<8xi32>) broadcast = [0]
   return
}

// -----
// CHECK-LABEL:   func.func @test_vshr_1d_i16() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 8 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<8xi16>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<8xi16>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<1xi16>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_7:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_6:.*]]] : memref<8xi16>
// CHECK:             %[[VAL_8:.*]] = memref.load %[[VAL_5:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi16>
// CHECK:             %[[VAL_9:.*]] = arith.shrsi %[[VAL_7:.*]], %[[VAL_8:.*]] : i16
// CHECK:             memref.store %[[VAL_9:.*]], %[[VAL_4:.*]]{{\[}}%[[VAL_6:.*]]] : memref<8xi16>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vshr_1d_i16() {
   %allocIn0 = memref.alloc() : memref<8xi16>
   %allocOut = memref.alloc() : memref<8xi16>
   %cst = memref.alloc() : memref<1xi16>
   hivm.hir.vshr ins(%allocIn0, %cst : memref<8xi16>, memref<1xi16>) outs(%allocOut : memref<8xi16>) broadcast = [0]
   return
}


// -----
// CHECK-LABEL:   func.func @test_vshr_2d_i32() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 8 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_3:.*]] = arith.constant 64 : index
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<64x8xi32>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<64x8xi32>
// CHECK:           %[[VAL_6:.*]] = memref.alloc() : memref<64x1xi32>
// CHECK:           scf.for %[[VAL_7:.*]] = %[[VAL_2:.*]] to %[[VAL_3:.*]] step %[[VAL_1:.*]] {
// CHECK:             scf.for %[[VAL_8:.*]] = %[[VAL_2:.*]] to %[[VAL_0:.*]] step %[[VAL_1:.*]] {
// CHECK:               %[[VAL_9:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x8xi32>
// CHECK:               %[[VAL_10:.*]] = memref.load %[[VAL_6:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_2:.*]]] : memref<64x1xi32>
// CHECK:               %[[VAL_11:.*]] = arith.shrsi %[[VAL_9:.*]], %[[VAL_10:.*]] : i32
// CHECK:               memref.store %[[VAL_11:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x8xi32>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vshr_2d_i32() {
   %allocIn0 = memref.alloc() : memref<64x8xi32>
   %allocOut = memref.alloc() : memref<64x8xi32>
   %cst = memref.alloc() : memref<64x1xi32>
   hivm.hir.vshr ins(%allocIn0, %cst : memref<64x8xi32>, memref<64x1xi32>) outs(%allocOut : memref<64x8xi32>) broadcast = [1]
   return
}

// -----
// CHECK-LABEL:   func.func @test_vshr_2d_i16() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 8 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_3:.*]] = arith.constant 64 : index
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<64x8xi16>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<64x8xi16>
// CHECK:           %[[VAL_6:.*]] = memref.alloc() : memref<64x1xi16>
// CHECK:           scf.for %[[VAL_7:.*]] = %[[VAL_2:.*]] to %[[VAL_3:.*]] step %[[VAL_1:.*]] {
// CHECK:             scf.for %[[VAL_8:.*]] = %[[VAL_2:.*]] to %[[VAL_0:.*]] step %[[VAL_1:.*]] {
// CHECK:               %[[VAL_9:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x8xi16>
// CHECK:               %[[VAL_10:.*]] = memref.load %[[VAL_6:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_2:.*]]] : memref<64x1xi16>
// CHECK:               %[[VAL_11:.*]] = arith.shrsi %[[VAL_9:.*]], %[[VAL_10:.*]] : i16
// CHECK:               memref.store %[[VAL_11:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x8xi16>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vshr_2d_i16() {
   %allocIn0 = memref.alloc() : memref<64x8xi16>
   %allocOut = memref.alloc() : memref<64x8xi16>
   %cst = memref.alloc() : memref<64x1xi16>
   hivm.hir.vshr ins(%allocIn0, %cst : memref<64x8xi16>, memref<64x1xi16>) outs(%allocOut : memref<64x8xi16>) broadcast = [1]
   return
}

// -----
// Reg-based Ascend950: shaped i32 shift amount stays as HIVM (AVE / template path).
// CHECK-LABEL:   func.func @test_vshr_2d_i32_regbase_keeps_hivm() {
// CHECK:           %[[VAL_0:.*]] = memref.alloc() : memref<64x8xi32>
// CHECK:           %[[VAL_1:.*]] = memref.alloc() : memref<64x8xi32>
// CHECK:           %[[VAL_2:.*]] = memref.alloc() : memref<64x1xi32>
// CHECK:           hivm.hir.vshr ins(%[[VAL_0]], %[[VAL_2]] : memref<64x8xi32>, memref<64x1xi32>) outs(%[[VAL_1]] : memref<64x8xi32>) broadcast = [1]
// CHECK:           return
// CHECK:         }
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @test_vshr_2d_i32_regbase_keeps_hivm() {
   %allocIn0 = memref.alloc() : memref<64x8xi32>
   %allocOut = memref.alloc() : memref<64x8xi32>
   %cst = memref.alloc() : memref<64x1xi32>
   hivm.hir.vshr ins(%allocIn0, %cst : memref<64x8xi32>, memref<64x1xi32>) outs(%allocOut : memref<64x8xi32>) broadcast = [1]
   return
}
}

// -----
// CHECK-LABEL:   func.func @test_vshl_1d_i32() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 8 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<8xi32>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<8xi32>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<1xi32>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_7:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_6:.*]]] : memref<8xi32>
// CHECK:             %[[VAL_8:.*]] = memref.load %[[VAL_5:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi32>
// CHECK:             %[[VAL_9:.*]] = arith.shli %[[VAL_7:.*]], %[[VAL_8:.*]] : i32
// CHECK:             memref.store %[[VAL_9:.*]], %[[VAL_4:.*]]{{\[}}%[[VAL_6:.*]]] : memref<8xi32>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vshl_1d_i32() {
   %allocIn0 = memref.alloc() : memref<8xi32>
   %allocOut = memref.alloc() : memref<8xi32>
   %cst = memref.alloc() : memref<1xi32>
   hivm.hir.vshl ins(%allocIn0, %cst : memref<8xi32>, memref<1xi32>) outs(%allocOut : memref<8xi32>) broadcast = [0]
   return
}

// -----
// CHECK-LABEL:   func.func @test_vshl_1d_i16() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 8 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<8xi16>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<8xi16>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<1xi16>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_7:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_6:.*]]] : memref<8xi16>
// CHECK:             %[[VAL_8:.*]] = memref.load %[[VAL_5:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi16>
// CHECK:             %[[VAL_9:.*]] = arith.shli %[[VAL_7:.*]], %[[VAL_8:.*]] : i16
// CHECK:             memref.store %[[VAL_9:.*]], %[[VAL_4:.*]]{{\[}}%[[VAL_6:.*]]] : memref<8xi16>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vshl_1d_i16() {
   %allocIn0 = memref.alloc() : memref<8xi16>
   %allocOut = memref.alloc() : memref<8xi16>
   %cst = memref.alloc() : memref<1xi16>
   hivm.hir.vshl ins(%allocIn0, %cst : memref<8xi16>, memref<1xi16>) outs(%allocOut : memref<8xi16>) broadcast = [0]
   return
}

// -----
// CHECK-LABEL:   func.func @test_vshl_2d_i32() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 8 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_3:.*]] = arith.constant 64 : index
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<64x8xi32>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<64x8xi32>
// CHECK:           %[[VAL_6:.*]] = memref.alloc() : memref<64x1xi32>
// CHECK:           scf.for %[[VAL_7:.*]] = %[[VAL_2:.*]] to %[[VAL_3:.*]] step %[[VAL_1:.*]] {
// CHECK:             scf.for %[[VAL_8:.*]] = %[[VAL_2:.*]] to %[[VAL_0:.*]] step %[[VAL_1:.*]] {
// CHECK:               %[[VAL_9:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x8xi32>
// CHECK:               %[[VAL_10:.*]] = memref.load %[[VAL_6:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_2:.*]]] : memref<64x1xi32>
// CHECK:               %[[VAL_11:.*]] = arith.shli %[[VAL_9:.*]], %[[VAL_10:.*]] : i32
// CHECK:               memref.store %[[VAL_11:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x8xi32>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vshl_2d_i32() {
   %allocIn0 = memref.alloc() : memref<64x8xi32>
   %allocOut = memref.alloc() : memref<64x8xi32>
   %cst = memref.alloc() : memref<64x1xi32>
   hivm.hir.vshl ins(%allocIn0, %cst : memref<64x8xi32>, memref<64x1xi32>) outs(%allocOut : memref<64x8xi32>) broadcast = [1]
   return
}

// -----
// CHECK-LABEL:   func.func @test_vshl_2d_i16() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 8 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_3:.*]] = arith.constant 64 : index
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<64x8xi16>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<64x8xi16>
// CHECK:           %[[VAL_6:.*]] = memref.alloc() : memref<64x1xi16>
// CHECK:           scf.for %[[VAL_7:.*]] = %[[VAL_2:.*]] to %[[VAL_3:.*]] step %[[VAL_1:.*]] {
// CHECK:             scf.for %[[VAL_8:.*]] = %[[VAL_2:.*]] to %[[VAL_0:.*]] step %[[VAL_1:.*]] {
// CHECK:               %[[VAL_9:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x8xi16>
// CHECK:               %[[VAL_10:.*]] = memref.load %[[VAL_6:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_2:.*]]] : memref<64x1xi16>
// CHECK:               %[[VAL_11:.*]] = arith.shli %[[VAL_9:.*]], %[[VAL_10:.*]] : i16
// CHECK:               memref.store %[[VAL_11:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x8xi16>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vshl_2d_i16() {
   %allocIn0 = memref.alloc() : memref<64x8xi16>
   %allocOut = memref.alloc() : memref<64x8xi16>
   %cst = memref.alloc() : memref<64x1xi16>
   hivm.hir.vshl ins(%allocIn0, %cst : memref<64x8xi16>, memref<64x1xi16>) outs(%allocOut : memref<64x8xi16>) broadcast = [1]
   return
}

// -----
// CHECK-LABEL:   func.func @test_vshl_2d_i32_regbase_keeps_hivm() {
// CHECK:           %[[VAL_0:.*]] = memref.alloc() : memref<64x8xi32>
// CHECK:           %[[VAL_1:.*]] = memref.alloc() : memref<64x8xi32>
// CHECK:           %[[VAL_2:.*]] = memref.alloc() : memref<64x1xi32>
// CHECK:           hivm.hir.vshl ins(%[[VAL_0]], %[[VAL_2]] : memref<64x8xi32>, memref<64x1xi32>) outs(%[[VAL_1]] : memref<64x8xi32>) broadcast = [1]
// CHECK:           return
// CHECK:         }
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @test_vshl_2d_i32_regbase_keeps_hivm() {
   %allocIn0 = memref.alloc() : memref<64x8xi32>
   %allocOut = memref.alloc() : memref<64x8xi32>
   %cst = memref.alloc() : memref<64x1xi32>
   hivm.hir.vshl ins(%allocIn0, %cst : memref<64x8xi32>, memref<64x1xi32>) outs(%allocOut : memref<64x8xi32>) broadcast = [1]
   return
}
}

// -----
// CHECK-LABEL:   func.func @test_vshl_1d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 8 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<8xi64>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<8xi64>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<1xi64>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_7:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_6:.*]]] : memref<8xi64>
// CHECK:             %[[VAL_8:.*]] = memref.load %[[VAL_5:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi64>
// CHECK:             %[[VAL_9:.*]] = arith.shli %[[VAL_7:.*]], %[[VAL_8:.*]] : i64
// CHECK:             memref.store %[[VAL_9:.*]], %[[VAL_4:.*]]{{\[}}%[[VAL_6:.*]]] : memref<8xi64>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vshl_1d_i64() {
   %allocIn0 = memref.alloc() : memref<8xi64>
   %allocOut = memref.alloc() : memref<8xi64>
   %cst = memref.alloc() : memref<1xi64>
   hivm.hir.vshl ins(%allocIn0, %cst : memref<8xi64>, memref<1xi64>) outs(%allocOut : memref<8xi64>) broadcast = [0]
   return
}

// -----
// CHECK-LABEL:   func.func @test_vshl_2d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 8 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_3:.*]] = arith.constant 64 : index
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<64x8xi64>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<64x8xi64>
// CHECK:           %[[VAL_6:.*]] = memref.alloc() : memref<64x1xi64>
// CHECK:           scf.for %[[VAL_7:.*]] = %[[VAL_2:.*]] to %[[VAL_3:.*]] step %[[VAL_1:.*]] {
// CHECK:             scf.for %[[VAL_8:.*]] = %[[VAL_2:.*]] to %[[VAL_0:.*]] step %[[VAL_1:.*]] {
// CHECK:               %[[VAL_9:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x8xi64>
// CHECK:               %[[VAL_10:.*]] = memref.load %[[VAL_6:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_2:.*]]] : memref<64x1xi64>
// CHECK:               %[[VAL_11:.*]] = arith.shli %[[VAL_9:.*]], %[[VAL_10:.*]] : i64
// CHECK:               memref.store %[[VAL_11:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x8xi64>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vshl_2d_i64() {
   %allocIn0 = memref.alloc() : memref<64x8xi64>
   %allocOut = memref.alloc() : memref<64x8xi64>
   %cst = memref.alloc() : memref<64x1xi64>
   hivm.hir.vshl ins(%allocIn0, %cst : memref<64x8xi64>, memref<64x1xi64>) outs(%allocOut : memref<64x8xi64>) broadcast = [1]
   return
}

// -----
// CHECK-LABEL:   func.func @test_vdiv_1d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 24 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<24xi64>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<1xi64>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<24xi64>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_7:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_6:.*]]] : memref<24xi64>
// CHECK:             %[[VAL_8:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi64>
// CHECK:             %[[VAL_9:.*]] = arith.divsi %[[VAL_7:.*]], %[[VAL_8:.*]] : i64
// CHECK:             memref.store %[[VAL_9:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_6:.*]]] : memref<24xi64>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vdiv_1d_i64() {
  %lhs = memref.alloc() : memref<24xi64>
  %rhs = memref.alloc() : memref<1xi64>
  %dst = memref.alloc() : memref<24xi64>
  hivm.hir.vdiv ins(%lhs, %rhs : memref<24xi64>, memref<1xi64>)
               outs(%dst : memref<24xi64>) broadcast = [0]

  return
}

// -----
// CHECK-LABEL:   func.func @test_vdiv_2d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 24 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_3:.*]] = arith.constant 64 : index
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<64x24xi64>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<64x1xi64>
// CHECK:           %[[VAL_6:.*]] = memref.alloc() : memref<64x24xi64>
// CHECK:           scf.for %[[VAL_7:.*]] = %[[VAL_2:.*]] to %[[VAL_3:.*]] step %[[VAL_1:.*]] {
// CHECK:             scf.for %[[VAL_8:.*]] = %[[VAL_2:.*]] to %[[VAL_0:.*]] step %[[VAL_1:.*]] {
// CHECK:               %[[VAL_9:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x24xi64>
// CHECK:               %[[VAL_10:.*]] = memref.load %[[VAL_5:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_2:.*]]] : memref<64x1xi64>
// CHECK:               %[[VAL_11:.*]] = arith.divsi %[[VAL_9:.*]], %[[VAL_10:.*]] : i64
// CHECK:               memref.store %[[VAL_11:.*]], %[[VAL_6:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x24xi64>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vdiv_2d_i64() {
  %lhs = memref.alloc() : memref<64x24xi64>
  %rhs = memref.alloc() : memref<64x1xi64>
  %dst = memref.alloc() : memref<64x24xi64>
  hivm.hir.vdiv ins(%lhs, %rhs : memref<64x24xi64>, memref<64x1xi64>)
               outs(%dst : memref<64x24xi64>) broadcast = [1]

  return
}

// -----
// CHECK-LABEL:   func.func @test_vsub_1d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 32 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<32xi64>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<1xi64>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<32xi64>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_7:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_6:.*]]] : memref<32xi64>
// CHECK:             %[[VAL_8:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi64>
// CHECK:             %[[VAL_9:.*]] = arith.subi %[[VAL_7:.*]], %[[VAL_8:.*]] : i64
// CHECK:             memref.store %[[VAL_9:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_6:.*]]] : memref<32xi64>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vsub_1d_i64() {
  %lhs = memref.alloc() : memref<32xi64>
  %rhs = memref.alloc() : memref<1xi64>
  %dst = memref.alloc() : memref<32xi64>
  hivm.hir.vsub ins(%lhs, %rhs : memref<32xi64>, memref<1xi64>)
               outs(%dst : memref<32xi64>) broadcast = [0]

  return
}

// -----
// CHECK-LABEL:   func.func @test_vsub_2d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 32 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_3:.*]] = arith.constant 64 : index
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<64x32xi64>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<64x1xi64>
// CHECK:           %[[VAL_6:.*]] = memref.alloc() : memref<64x32xi64>
// CHECK:           scf.for %[[VAL_7:.*]] = %[[VAL_2:.*]] to %[[VAL_3:.*]] step %[[VAL_1:.*]] {
// CHECK:             scf.for %[[VAL_8:.*]] = %[[VAL_2:.*]] to %[[VAL_0:.*]] step %[[VAL_1:.*]] {
// CHECK:               %[[VAL_9:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x32xi64>
// CHECK:               %[[VAL_10:.*]] = memref.load %[[VAL_5:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_2:.*]]] : memref<64x1xi64>
// CHECK:               %[[VAL_11:.*]] = arith.subi %[[VAL_9:.*]], %[[VAL_10:.*]] : i64
// CHECK:               memref.store %[[VAL_11:.*]], %[[VAL_6:.*]]{{\[}}%[[VAL_7:.*]], %[[VAL_8:.*]]] : memref<64x32xi64>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vsub_2d_i64() {
  %lhs = memref.alloc() : memref<64x32xi64>
  %rhs = memref.alloc() : memref<64x1xi64>
  %dst = memref.alloc() : memref<64x32xi64>
  hivm.hir.vsub ins(%lhs, %rhs : memref<64x32xi64>, memref<64x1xi64>)
               outs(%dst : memref<64x32xi64>) broadcast = [1]

  return
}

// -----
// CHECK-LABEL:   func.func @test_vmin_1d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 8 : index
// CHECK-DAG:           %[[VAL_3:.*]] = arith.constant 8 : i64
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<1xi64, #hivm.address_space<ub>>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<8xi64, #hivm.address_space<ub>>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_7:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi64, #hivm.address_space<ub>>
// CHECK:             %[[VAL_8:.*]] = arith.minsi %[[VAL_7:.*]], %[[VAL_3:.*]] : i64
// CHECK:             memref.store %[[VAL_8:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_6:.*]]] : memref<8xi64, #hivm.address_space<ub>>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vmin_1d_i64() {
  %src0 = memref.alloc() : memref<8xi64, #hivm.address_space<ub>>
  %src0_last_inline_brc = memref.alloc() : memref<1xi64, #hivm.address_space<ub>>
  %c8 = arith.constant 8 : i64
  %dst = memref.alloc() : memref<8xi64, #hivm.address_space<ub>>
  hivm.hir.vmin ins(%src0_last_inline_brc, %c8 : memref<1xi64, #hivm.address_space<ub>>, i64)
                outs(%dst : memref<8xi64, #hivm.address_space<ub>>) broadcast = [0]
  return
}

// -----
// CHECK-LABEL:   func.func @test_vmin_2d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 8 : index
// CHECK-DAG:           %[[VAL_3:.*]] = arith.constant 8 : i64
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<8x1xi64, #hivm.address_space<ub>>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             scf.for %[[VAL_7:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:               %[[VAL_8:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_6:.*]], %[[VAL_1:.*]]] : memref<8x1xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_9:.*]] = arith.minsi %[[VAL_8:.*]], %[[VAL_3:.*]] : i64
// CHECK:               memref.store %[[VAL_9:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_6:.*]], %[[VAL_7:.*]]] : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vmin_2d_i64() {
  %src0 = memref.alloc() : memref<8x8xi64, #hivm.address_space<ub>>
  %src0_last_inline_brc = memref.alloc() : memref<8x1xi64, #hivm.address_space<ub>>
  %c8 = arith.constant 8 : i64
  %dst = memref.alloc() : memref<8x8xi64, #hivm.address_space<ub>>
  hivm.hir.vmin ins(%src0_last_inline_brc, %c8 : memref<8x1xi64, #hivm.address_space<ub>>, i64)
                outs(%dst : memref<8x8xi64, #hivm.address_space<ub>>) broadcast = [1]
  return
}

// -----
// CHECK-LABEL:   func.func @test_vmax_1d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 64 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<64xi64>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<1xi64>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<64xi64>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_7:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_6:.*]]] : memref<64xi64>
// CHECK:             %[[VAL_8:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi64>
// CHECK:             %[[VAL_9:.*]] = arith.maxsi %[[VAL_7:.*]], %[[VAL_8:.*]] : i64
// CHECK:             memref.store %[[VAL_9:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_6:.*]]] : memref<64xi64>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vmax_1d_i64() {
  %lhs = memref.alloc() : memref<64xi64>
  %rhs = memref.alloc() : memref<1xi64>
  %dst = memref.alloc() : memref<64xi64>
  hivm.hir.vmax ins(%lhs, %rhs : memref<64xi64>, memref<1xi64>)
               outs(%dst : memref<64xi64>) broadcast = [0]

  return
}

// -----
// CHECK-LABEL:   func.func @test_vmax_2d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 64 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<64x64xi64>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<64x1xi64>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<64x64xi64>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             scf.for %[[VAL_7:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:               %[[VAL_8:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_6:.*]], %[[VAL_7:.*]]] : memref<64x64xi64>
// CHECK:               %[[VAL_9:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_6:.*]], %[[VAL_1:.*]]] : memref<64x1xi64>
// CHECK:               %[[VAL_10:.*]] = arith.maxsi %[[VAL_8:.*]], %[[VAL_9:.*]] : i64
// CHECK:               memref.store %[[VAL_10:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_6:.*]], %[[VAL_7:.*]]] : memref<64x64xi64>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vmax_2d_i64() {
  %lhs = memref.alloc() : memref<64x64xi64>
  %rhs = memref.alloc() : memref<64x1xi64>
  %dst = memref.alloc() : memref<64x64xi64>
  hivm.hir.vmax ins(%lhs, %rhs : memref<64x64xi64>, memref<64x1xi64>)
               outs(%dst : memref<64x64xi64>) broadcast = [1]

  return
}

// -----
// CHECK-LABEL:   func.func @test_vmul_1d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 64 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<64xi64>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<1xi64>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<64xi64>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_7:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_6:.*]]] : memref<64xi64>
// CHECK:             %[[VAL_8:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi64>
// CHECK:             %[[VAL_9:.*]] = arith.muli %[[VAL_7:.*]], %[[VAL_8:.*]] : i64
// CHECK:             memref.store %[[VAL_9:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_6:.*]]] : memref<64xi64>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vmul_1d_i64() {
  %src = memref.alloc() : memref<64xi64>
  %scalar_mem = memref.alloc() : memref<1xi64>
  %dst = memref.alloc() : memref<64xi64>
  hivm.hir.vmul ins(%src, %scalar_mem : memref<64xi64>, memref<1xi64>)
               outs(%dst : memref<64xi64>) broadcast = [0]

  return
}

// -----
// CHECK-LABEL:   func.func @test_vmul_2d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 64 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<64x64xi64>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<64x1xi64>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<64x64xi64>
// CHECK:           scf.for %[[VAL_6:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             scf.for %[[VAL_7:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:               %[[VAL_8:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_6:.*]], %[[VAL_7:.*]]] : memref<64x64xi64>
// CHECK:               %[[VAL_9:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_6:.*]], %[[VAL_1:.*]]] : memref<64x1xi64>
// CHECK:               %[[VAL_10:.*]] = arith.muli %[[VAL_8:.*]], %[[VAL_9:.*]] : i64
// CHECK:               memref.store %[[VAL_10:.*]], %[[VAL_5:.*]]{{\[}}%[[VAL_6:.*]], %[[VAL_7:.*]]] : memref<64x64xi64>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vmul_2d_i64() {
  %src = memref.alloc() : memref<64x64xi64>
  %scalar_mem = memref.alloc() : memref<64x1xi64>
  %dst = memref.alloc() : memref<64x64xi64>
  hivm.hir.vmul ins(%src, %scalar_mem : memref<64x64xi64>, memref<64x1xi64>)
               outs(%dst : memref<64x64xi64>) broadcast = [1]

  return
}

// -----
// CHECK-LABEL:   func.func @test_vadd_1d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 8 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<8xi64, #hivm.address_space<ub>>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<1xi64, #hivm.address_space<ub>>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<8xi64, #hivm.address_space<ub>>
// CHECK:           %[[VAL_6:.*]] = memref.alloc() : memref<1xi64, #hivm.address_space<ub>>
// CHECK:           %[[VAL_7:.*]] = memref.alloc() : memref<8xi64, #hivm.address_space<ub>>
// CHECK:           scf.for %[[VAL_8:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_9:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi64, #hivm.address_space<ub>>
// CHECK:             %[[VAL_10:.*]] = memref.load %[[VAL_5:.*]]{{\[}}%[[VAL_8:.*]]] : memref<8xi64, #hivm.address_space<ub>>
// CHECK:             %[[VAL_11:.*]] = arith.addi %[[VAL_9:.*]], %[[VAL_10:.*]] : i64
// CHECK:             memref.store %[[VAL_11:.*]], %[[VAL_7:.*]]{{\[}}%[[VAL_8:.*]]] : memref<8xi64, #hivm.address_space<ub>>
// CHECK:           }
// CHECK:           scf.for %[[VAL_12:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_13:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_12:.*]]] : memref<8xi64, #hivm.address_space<ub>>
// CHECK:             %[[VAL_14:.*]] = memref.load %[[VAL_6:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi64, #hivm.address_space<ub>>
// CHECK:             %[[VAL_15:.*]] = arith.addi %[[VAL_13:.*]], %[[VAL_14:.*]] : i64
// CHECK:             memref.store %[[VAL_15:.*]], %[[VAL_7:.*]]{{\[}}%[[VAL_12:.*]]] : memref<8xi64, #hivm.address_space<ub>>
// CHECK:           }
// CHECK:           scf.for %[[VAL_16:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             %[[VAL_17:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi64, #hivm.address_space<ub>>
// CHECK:             %[[VAL_18:.*]] = memref.load %[[VAL_6:.*]]{{\[}}%[[VAL_1:.*]]] : memref<1xi64, #hivm.address_space<ub>>
// CHECK:             %[[VAL_19:.*]] = arith.addi %[[VAL_17:.*]], %[[VAL_18:.*]] : i64
// CHECK:             memref.store %[[VAL_19:.*]], %[[VAL_7:.*]]{{\[}}%[[VAL_16:.*]]] : memref<8xi64, #hivm.address_space<ub>>
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vadd_1d_i64() {
  %src0 = memref.alloc() : memref<8xi64, #hivm.address_space<ub>>
  %src0_inline_brc = memref.alloc() : memref<1xi64, #hivm.address_space<ub>>
  %src1 = memref.alloc() : memref<8xi64, #hivm.address_space<ub>>
  %src1_inline_brc = memref.alloc() : memref<1xi64, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<8xi64, #hivm.address_space<ub>>

  hivm.hir.vadd ins(%src0_inline_brc, %src1 : memref<1xi64, #hivm.address_space<ub>>, memref<8xi64, #hivm.address_space<ub>>)
                outs(%dst : memref<8xi64, #hivm.address_space<ub>>) broadcast = [0]

  hivm.hir.vadd ins(%src0, %src1_inline_brc : memref<8xi64, #hivm.address_space<ub>>, memref<1xi64, #hivm.address_space<ub>>)
                outs(%dst : memref<8xi64, #hivm.address_space<ub>>) broadcast = [0]

  hivm.hir.vadd ins(%src0_inline_brc, %src1_inline_brc : memref<1xi64, #hivm.address_space<ub>>, memref<1xi64, #hivm.address_space<ub>>)
                outs(%dst : memref<8xi64, #hivm.address_space<ub>>) broadcast = [0]
  return
}

// -----
// CHECK-LABEL:   func.func @test_vadd_2d_i64() {
// CHECK-DAG:           %[[VAL_0:.*]] = arith.constant 1 : index
// CHECK-DAG:           %[[VAL_1:.*]] = arith.constant 0 : index
// CHECK-DAG:           %[[VAL_2:.*]] = arith.constant 8 : index
// CHECK:           %[[VAL_3:.*]] = memref.alloc() : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:           %[[VAL_4:.*]] = memref.alloc() : memref<8x1xi64, #hivm.address_space<ub>>
// CHECK:           %[[VAL_5:.*]] = memref.alloc() : memref<1x1xi64, #hivm.address_space<ub>>
// CHECK:           %[[VAL_6:.*]] = memref.alloc() : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:           %[[VAL_7:.*]] = memref.alloc() : memref<8x1xi64, #hivm.address_space<ub>>
// CHECK:           %[[VAL_8:.*]] = memref.alloc() : memref<1x1xi64, #hivm.address_space<ub>>
// CHECK:           %[[VAL_9:.*]] = memref.alloc() : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:           scf.for %[[VAL_10:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             scf.for %[[VAL_11:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:               %[[VAL_12:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_10:.*]], %[[VAL_11:.*]]] : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_13:.*]] = memref.load %[[VAL_7:.*]]{{\[}}%[[VAL_10:.*]], %[[VAL_1:.*]]] : memref<8x1xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_14:.*]] = arith.addi %[[VAL_12:.*]], %[[VAL_13:.*]] : i64
// CHECK:               memref.store %[[VAL_14:.*]], %[[VAL_9:.*]]{{\[}}%[[VAL_10:.*]], %[[VAL_11:.*]]] : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:             }
// CHECK:           }
// CHECK:           scf.for %[[VAL_15:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             scf.for %[[VAL_16:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:               %[[VAL_17:.*]] = memref.load %[[VAL_3:.*]]{{\[}}%[[VAL_15:.*]], %[[VAL_16:.*]]] : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_18:.*]] = memref.load %[[VAL_8:.*]]{{\[}}%[[VAL_1:.*]], %[[VAL_1:.*]]] : memref<1x1xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_19:.*]] = arith.addi %[[VAL_17:.*]], %[[VAL_18:.*]] : i64
// CHECK:               memref.store %[[VAL_19:.*]], %[[VAL_9:.*]]{{\[}}%[[VAL_15:.*]], %[[VAL_16:.*]]] : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:             }
// CHECK:           }
// CHECK:           scf.for %[[VAL_20:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             scf.for %[[VAL_21:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:               %[[VAL_22:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_20:.*]], %[[VAL_1:.*]]] : memref<8x1xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_23:.*]] = memref.load %[[VAL_6:.*]]{{\[}}%[[VAL_20:.*]], %[[VAL_21:.*]]] : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_24:.*]] = arith.addi %[[VAL_22:.*]], %[[VAL_23:.*]] : i64
// CHECK:               memref.store %[[VAL_24:.*]], %[[VAL_9:.*]]{{\[}}%[[VAL_20:.*]], %[[VAL_21:.*]]] : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:             }
// CHECK:           }
// CHECK:           scf.for %[[VAL_25:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             scf.for %[[VAL_26:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:               %[[VAL_27:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_25:.*]], %[[VAL_1:.*]]] : memref<8x1xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_28:.*]] = memref.load %[[VAL_7:.*]]{{\[}}%[[VAL_25:.*]], %[[VAL_1:.*]]] : memref<8x1xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_29:.*]] = arith.addi %[[VAL_27:.*]], %[[VAL_28:.*]] : i64
// CHECK:               memref.store %[[VAL_29:.*]], %[[VAL_9:.*]]{{\[}}%[[VAL_25:.*]], %[[VAL_26:.*]]] : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:             }
// CHECK:           }
// CHECK:           scf.for %[[VAL_30:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             scf.for %[[VAL_31:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:               %[[VAL_32:.*]] = memref.load %[[VAL_4:.*]]{{\[}}%[[VAL_30:.*]], %[[VAL_1:.*]]] : memref<8x1xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_33:.*]] = memref.load %[[VAL_8:.*]]{{\[}}%[[VAL_1:.*]], %[[VAL_1:.*]]] : memref<1x1xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_34:.*]] = arith.addi %[[VAL_32:.*]], %[[VAL_33:.*]] : i64
// CHECK:               memref.store %[[VAL_34:.*]], %[[VAL_9:.*]]{{\[}}%[[VAL_30:.*]], %[[VAL_31:.*]]] : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:             }
// CHECK:           }
// CHECK:           scf.for %[[VAL_35:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             scf.for %[[VAL_36:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:               %[[VAL_37:.*]] = memref.load %[[VAL_5:.*]]{{\[}}%[[VAL_1:.*]], %[[VAL_1:.*]]] : memref<1x1xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_38:.*]] = memref.load %[[VAL_6:.*]]{{\[}}%[[VAL_35:.*]], %[[VAL_36:.*]]] : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_39:.*]] = arith.addi %[[VAL_37:.*]], %[[VAL_38:.*]] : i64
// CHECK:               memref.store %[[VAL_39:.*]], %[[VAL_9:.*]]{{\[}}%[[VAL_35:.*]], %[[VAL_36:.*]]] : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:             }
// CHECK:           }
// CHECK:           scf.for %[[VAL_40:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             scf.for %[[VAL_41:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:               %[[VAL_42:.*]] = memref.load %[[VAL_5:.*]]{{\[}}%[[VAL_1:.*]], %[[VAL_1:.*]]] : memref<1x1xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_43:.*]] = memref.load %[[VAL_7:.*]]{{\[}}%[[VAL_40:.*]], %[[VAL_1:.*]]] : memref<8x1xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_44:.*]] = arith.addi %[[VAL_42:.*]], %[[VAL_43:.*]] : i64
// CHECK:               memref.store %[[VAL_44:.*]], %[[VAL_9:.*]]{{\[}}%[[VAL_40:.*]], %[[VAL_41:.*]]] : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:             }
// CHECK:           }
// CHECK:           scf.for %[[VAL_45:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:             scf.for %[[VAL_46:.*]] = %[[VAL_1:.*]] to %[[VAL_2:.*]] step %[[VAL_0:.*]] {
// CHECK:               %[[VAL_47:.*]] = memref.load %[[VAL_5:.*]]{{\[}}%[[VAL_1:.*]], %[[VAL_1:.*]]] : memref<1x1xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_48:.*]] = memref.load %[[VAL_8:.*]]{{\[}}%[[VAL_1:.*]], %[[VAL_1:.*]]] : memref<1x1xi64, #hivm.address_space<ub>>
// CHECK:               %[[VAL_49:.*]] = arith.addi %[[VAL_47:.*]], %[[VAL_48:.*]] : i64
// CHECK:               memref.store %[[VAL_49:.*]], %[[VAL_9:.*]]{{\[}}%[[VAL_45:.*]], %[[VAL_46:.*]]] : memref<8x8xi64, #hivm.address_space<ub>>
// CHECK:             }
// CHECK:           }
// CHECK:           return
// CHECK:         }
func.func @test_vadd_2d_i64() {
  %src0 = memref.alloc() : memref<8x8xi64, #hivm.address_space<ub>>
  %src0_last_inline_brc = memref.alloc() : memref<8x1xi64, #hivm.address_space<ub>>
  %src0_last_first_inline_brc = memref.alloc() : memref<1x1xi64, #hivm.address_space<ub>>
  %src1 = memref.alloc() : memref<8x8xi64, #hivm.address_space<ub>>
  %src1_last_inline_brc = memref.alloc() : memref<8x1xi64, #hivm.address_space<ub>>
  %src1_last_first_inline_brc = memref.alloc() : memref<1x1xi64, #hivm.address_space<ub>>
  %dst = memref.alloc() : memref<8x8xi64, #hivm.address_space<ub>>

  hivm.hir.vadd ins(%src0, %src1_last_inline_brc : memref<8x8xi64, #hivm.address_space<ub>>, memref<8x1xi64, #hivm.address_space<ub>>)
                outs(%dst : memref<8x8xi64, #hivm.address_space<ub>>) broadcast = [1]

  hivm.hir.vadd ins(%src0, %src1_last_first_inline_brc : memref<8x8xi64, #hivm.address_space<ub>>, memref<1x1xi64, #hivm.address_space<ub>>)
                outs(%dst : memref<8x8xi64, #hivm.address_space<ub>>) broadcast = [0, 1]

  hivm.hir.vadd ins(%src0_last_inline_brc, %src1 : memref<8x1xi64, #hivm.address_space<ub>>, memref<8x8xi64, #hivm.address_space<ub>>)
                outs(%dst : memref<8x8xi64, #hivm.address_space<ub>>) broadcast = [1]

  hivm.hir.vadd ins(%src0_last_inline_brc, %src1_last_inline_brc : memref<8x1xi64, #hivm.address_space<ub>>, memref<8x1xi64, #hivm.address_space<ub>>)
                outs(%dst : memref<8x8xi64, #hivm.address_space<ub>>) broadcast = [1]

  hivm.hir.vadd ins(%src0_last_inline_brc, %src1_last_first_inline_brc : memref<8x1xi64, #hivm.address_space<ub>>, memref<1x1xi64, #hivm.address_space<ub>>)
                outs(%dst : memref<8x8xi64, #hivm.address_space<ub>>) broadcast = [0, 1]

  hivm.hir.vadd ins(%src0_last_first_inline_brc, %src1 : memref<1x1xi64, #hivm.address_space<ub>>, memref<8x8xi64, #hivm.address_space<ub>>)
                outs(%dst : memref<8x8xi64, #hivm.address_space<ub>>) broadcast = [0, 1]

  hivm.hir.vadd ins(%src0_last_first_inline_brc, %src1_last_inline_brc : memref<1x1xi64, #hivm.address_space<ub>>, memref<8x1xi64, #hivm.address_space<ub>>)
                outs(%dst : memref<8x8xi64, #hivm.address_space<ub>>) broadcast = [0, 1]

  hivm.hir.vadd ins(%src0_last_first_inline_brc, %src1_last_first_inline_brc : memref<1x1xi64, #hivm.address_space<ub>>, memref<1x1xi64, #hivm.address_space<ub>>)
                outs(%dst : memref<8x8xi64, #hivm.address_space<ub>>) broadcast = [0, 1]
  return
}
// -----
// SIMT VF forces scalar-loop lowering even for f32 elementwise ops, and tags
// nested scf.for with map_for_to_forall.
// CHECK-LABEL: func.func @test_simt_vf_vadd_f32_map_for_to_forall
func.func @test_simt_vf_vadd_f32_map_for_to_forall(%arg0: memref<8xf32>, %arg1: memref<8xf32>, %arg2: memref<8xf32>) {
  // CHECK: scf.for
  // CHECK: arith.addf
  // CHECK: } {map_for_to_forall}
  hivm.hir.vadd {hivm.vf_mode = #hivm.vf_mode<SIMT>}
      ins(%arg0, %arg1 : memref<8xf32>, memref<8xf32>)
      outs(%arg2 : memref<8xf32>)
  return
}

// -----

//===----------------------------------------------------------------------===//
// Test VCumsum SIMT-library dispatch gate
//===----------------------------------------------------------------------===//
// i64 vector registers are unsupported on hardware; on reg-based targets the
// 1D dim0 path is routed to the SIMT Sklansky library call by
// VCumsumOp::shouldLowerToScalarLoops. The bc template only instantiates
// (src,dst) in {(i64,i64), (i32,i64)}, so the gate only leaves the op for the
// library call on those two pairs. Other i64-dst mixes (i1/i8/i16/u8/u16/u32
// src) fall through to the scalar-loop fallback. Production i16->i64 cumsum is
// rewritten upstream by Triton's promote pass (i16->i32) + cast_signed
// (i32->i64) and lands on the supported (i32,i64) case below.
// The gate is reg-based only, hence the hacc.target attribute here; the
// same-op tests above have no target attribute and keep the scalar loops.

// Same-type i64 1D dim0: dispatched to the SIMT library (symbol exists).
// CHECK-LABEL: func @test_cumsum_1d_i64_dispatched_to_simt
// CHECK-NOT: scf.for
// CHECK: hivm.hir.vcumsum
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @test_cumsum_1d_i64_dispatched_to_simt(%src: memref<16xi64>, %dst: memref<16xi64>) attributes {hacc.entry} {
    hivm.hir.vcumsum ins(%src : memref<16xi64>) outs(%dst : memref<16xi64>) cum_dims = [0] reverse = false
    return
  }
}

// -----

// Mixed i32 -> i64 1D dim0: dispatched to the SIMT library (folded cast symbol).
// CHECK-LABEL: func @test_cumsum_1d_i32_to_i64_dispatched_to_simt
// CHECK-NOT: scf.for
// CHECK: hivm.hir.vcumsum
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @test_cumsum_1d_i32_to_i64_dispatched_to_simt(%src: memref<16xi32>, %dst: memref<16xi64>) attributes {hacc.entry} {
    hivm.hir.vcumsum ins(%src : memref<16xi32>) outs(%dst : memref<16xi64>) cum_dims = [0] reverse = false
    return
  }
}
