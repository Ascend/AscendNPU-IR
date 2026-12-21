// RUN: bishengir-opt %s -ave-i1op-soft-impl -canonicalize -cse \
// RUN:   -remove-vector-layout-attr -convert-hivmave-to-ave-intrin \
// RUN:   -expand-strided-metadata -finalize-memref-to-llvm \
// RUN:   -convert-arith-to-llvm -convert-func-to-llvm -reconcile-unrealized-casts \
// RUN:   | bishengir-translate -mlir-to-llvmir | FileCheck %s

// Lower a singleton Boolean store through the soft implementation, register
// intrinsics, and LLVM IR. PSEL selects the new comparison value at the one-hot
// destination bit and preserves the rest of the loaded block.
// CHECK-LABEL: define {{.*}}@singleton_i1_store(
// CHECK: %[[OLD:.*]] = call <256 x i1> @llvm.hivm.plds.b8(
// CHECK: %[[ONE_HOT:.*]] = call <256 x i1> @llvm.hivm.pxor.z(
// CHECK: %[[VALUE:.*]] = call <256 x i1> @llvm.hivm.vcmp.ne.s.z{{.*}}(
// CHECK: %[[UPDATED:.*]] = call <256 x i1> @llvm.hivm.psel(<256 x i1> %[[VALUE]], <256 x i1> %[[OLD]], <256 x i1> %[[ONE_HOT]])
// CHECK: call void @llvm.hivm.psts.b8(<256 x i1> %[[UPDATED]],
// CHECK: ret void
func.func @singleton_i1_store(%output: memref<512xi1, 6>, %index: index,
                             %lhs: vector<64xf32>, %rhs: vector<64xf32>)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %all = ave.hir.pge <ALL> : vector<64xi1>
  %vl1 = ave.hir.pge <VL1> : vector<64xi1>
  %cmp = ave.hir.vcmp <EQ> %lhs, %rhs, %all : vector<64xf32>, vector<64xi1> -> vector<64xi1>
  %dst = memref.subview %output[%index] [1] [1] : memref<512xi1, 6> to memref<1xi1, strided<[1], offset: ?>, 6>
  ave.hir.masked_store <NORM_B8> %dst[%c0], %vl1, %cmp
      {ave.unaligned_ub_access = #ave.unaligned_ub_access}
      : memref<1xi1, strided<[1], offset: ?>, 6>, vector<64xi1>, vector<64xi1>
  return
}
