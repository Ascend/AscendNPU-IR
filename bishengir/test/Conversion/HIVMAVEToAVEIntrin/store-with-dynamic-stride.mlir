// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9579 \
// RUN: -convert-hivmave-to-ave-intrin -verify-each \
// RUN: | FileCheck %s --implicit-check-not=ave.hir.store_with_stride

// The explicit stride may differ from the static row stride of 1040 elements.
// Use the operand to build the BF16 block-stride field.
// CHECK-LABEL: func.func @store_with_runtime_stride_static_layout(
// CHECK-SAME: %{{[^:]+}}: memref<4x16xbf16, strided<[1040, 1]>, #hivm.address_space<ub>>,
// CHECK-SAME: %[[STRIDE:[^:]+]]: index, %[[DATA:[^:]+]]: vector<128xbf16>
// CHECK: %[[STRIDE_I64:.*]] = builtin.unrealized_conversion_cast %[[STRIDE]] : index to i64
// CHECK: %[[ELEMENTS_PER_BLOCK:.*]] = llvm.mlir.constant(16 : i32)
// CHECK: %[[BLOCK_STRIDE_OFFSET:.*]] = llvm.mlir.constant(16 : i32)
// CHECK: %[[STRIDE_I32:.*]] = llvm.trunc %[[STRIDE_I64]] : i64 to i32
// CHECK: %[[BLOCK_STRIDE:.*]] = llvm.sdiv %[[STRIDE_I32]], %[[ELEMENTS_PER_BLOCK]] : i32
// CHECK: %[[CONFIG:.*]] = llvm.shl %[[BLOCK_STRIDE]], %[[BLOCK_STRIDE_OFFSET]] : i32
// CHECK: "hivm_regbaseintrins.intr.hivm.vsstb.v128bf16"(%[[DATA]], %{{[^,]+}}, %[[CONFIG]],
// CHECK: return
func.func @store_with_runtime_stride_static_layout(
    %dst: memref<4x16xbf16, strided<[1040, 1]>, #hivm.address_space<ub>>,
    %stride: index, %data: vector<128xbf16>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <VL64> : vector<128xi1>
  ave.hir.store_with_stride %dst[%c0, %c0], %stride, %mask, %data
      : memref<4x16xbf16, strided<[1040, 1]>, #hivm.address_space<ub>>,
        vector<128xi1>, vector<128xbf16>
  return
}

// The destination layout has an unknown row stride. The explicit stride
// argument must still supply the VSSTB configuration.
// CHECK-LABEL: func.func @store_with_runtime_stride_dynamic_layout(
// CHECK-SAME: %{{[^:]+}}: memref<4x16xbf16, strided<[?, 1]>, #hivm.address_space<ub>>,
// CHECK-SAME: %[[STRIDE:[^:]+]]: index, %[[DATA:[^:]+]]: vector<128xbf16>
// CHECK: %[[STRIDE_I64:.*]] = builtin.unrealized_conversion_cast %[[STRIDE]] : index to i64
// CHECK: %[[ELEMENTS_PER_BLOCK:.*]] = llvm.mlir.constant(16 : i32)
// CHECK: %[[BLOCK_STRIDE_OFFSET:.*]] = llvm.mlir.constant(16 : i32)
// CHECK: %[[STRIDE_I32:.*]] = llvm.trunc %[[STRIDE_I64]] : i64 to i32
// CHECK: %[[BLOCK_STRIDE:.*]] = llvm.sdiv %[[STRIDE_I32]], %[[ELEMENTS_PER_BLOCK]] : i32
// CHECK: %[[CONFIG:.*]] = llvm.shl %[[BLOCK_STRIDE]], %[[BLOCK_STRIDE_OFFSET]] : i32
// CHECK: "hivm_regbaseintrins.intr.hivm.vsstb.v128bf16"(%[[DATA]], %{{[^,]+}}, %[[CONFIG]],
// CHECK: return
func.func @store_with_runtime_stride_dynamic_layout(
    %dst: memref<4x16xbf16, strided<[?, 1]>, #hivm.address_space<ub>>,
    %stride: index, %data: vector<128xbf16>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <VL64> : vector<128xi1>
  ave.hir.store_with_stride %dst[%c0, %c0], %stride, %mask, %data
      : memref<4x16xbf16, strided<[?, 1]>, #hivm.address_space<ub>>,
        vector<128xi1>, vector<128xbf16>
  return
}
