// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9579 -convert-hivmave-to-ave-intrin | FileCheck %s --implicit-check-not=llvm.call
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9579 -convert-hivmave-to-ave-intrin -convert-hivm-to-llvm -reconcile-unrealized-casts | bishengir-translate -mlir-to-llvmir | FileCheck %s --check-prefix=LLVM

// CHECK-LABEL: func.func @histv2(
// CHECK: %[[ZERO:.*]] = llvm.mlir.constant(0 : i32)
// CHECK: %[[D0:.*]] = "hivm_regbaseintrins.intr.hivm.dhistv2.m"(%arg0, %arg1, %arg2, %[[ZERO]])
// CHECK: %[[ONE:.*]] = llvm.mlir.constant(1 : i32)
// CHECK: %[[D1:.*]] = "hivm_regbaseintrins.intr.hivm.dhistv2.m"(%arg0, %arg1, %arg2, %[[ONE]])
// CHECK: "hivm_regbaseintrins.intr.hivm.chistv2.m"(%[[D0]], %arg1, %arg2,
// CHECK: "hivm_regbaseintrins.intr.hivm.chistv2.m"(%[[D1]], %arg1, %arg2,
// LLVM-LABEL: @histv2(
// LLVM: %[[LO:.*]] = call <128 x i16> @llvm.hivm.dhistv2.m({{.*}}, i32 0)
// LLVM: %[[HI:.*]] = call <128 x i16> @llvm.hivm.dhistv2.m({{.*}}, i32 1)
// LLVM: call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %[[LO]], {{.*}}, i32 0)
// LLVM: call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %[[HI]], {{.*}}, i32 1)
func.func @histv2(%acc: vector<128xi16>, %src: vector<256xi8>, %mask: vector<256xi1>)
    -> (vector<128xi16>, vector<128xi16>) {
  %d0 = ave.hir.dhistv2 %acc, %src, %mask, 0 : vector<128xi16>, vector<256xi8>, vector<256xi1>
  %d1 = ave.hir.dhistv2 %acc, %src, %mask, 1 : vector<128xi16>, vector<256xi8>, vector<256xi1>
  %c0 = ave.hir.chistv2 %d0, %src, %mask, 0 : vector<128xi16>, vector<256xi8>, vector<256xi1>
  %c1 = ave.hir.chistv2 %d1, %src, %mask, 1 : vector<128xi16>, vector<256xi8>, vector<256xi1>
  return %c0, %c1 : vector<128xi16>, vector<128xi16>
}

// LLVM-DAG: declare <128 x i16> @llvm.hivm.dhistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)
// LLVM-DAG: declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)
