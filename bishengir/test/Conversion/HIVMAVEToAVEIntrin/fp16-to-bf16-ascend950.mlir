// RUN: split-file %s %t
// RUN: bishengir-opt %t/invalid.mlir --split-input-file --verify-diagnostics
// RUN: not bishengir-opt %t/valid.mlir -hacc-append-device-spec=target=Ascend960DT_968B7 -convert-hivmave-to-ave-intrin 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: bishengir-opt %t/valid.mlir -hacc-append-device-spec=target=Ascend950PR_9579 -convert-hivmave-to-ave-intrin | FileCheck %s

//--- valid.mlir
// REJECT: FP16 to BF16 conversion requires Ascend950
// CHECK-LABEL: func.func @fp16_to_bf16
// CHECK: %[[MASK:[0-9]+]] = builtin.unrealized_conversion_cast {{.*}} : vector<128xi1> to vector<256xi1>
// CHECK-NEXT: %[[RINT:[0-9]+]] = llvm.mlir.constant(0 : i32) : i32
// CHECK-NEXT: "hivm_regbaseintrins.intr.hivm.vcvtff.f162bf16.x"({{.*}}, %[[MASK]], %[[RINT]])
// CHECK-SAME: (vector<128xf16>, vector<256xi1>, i32) -> vector<128xbf16>
func.func @fp16_to_bf16(%src: vector<128xf16>, %mask: vector<128xi1>) -> vector<128xbf16> {
  %value = ave.hir.vextf %src, <part_even>, %mask : vector<128xf16>, vector<128xbf16>, vector<128xi1>
  return %value : vector<128xbf16>
}

//--- invalid.mlir
func.func @odd(%src: vector<128xf16>, %mask: vector<128xi1>) {
  // expected-error@+1 {{FP16 to BF16 conversion requires part_even}}
  %value = ave.hir.vextf %src, <part_odd>, %mask : vector<128xf16>, vector<128xbf16>, vector<128xi1>
  return
}
// -----
func.func @short_result(%src: vector<128xf16>, %mask: vector<128xi1>) {
  // expected-error@+1 {{FP16 to BF16 conversion requires 128 lanes}}
  %value = ave.hir.vextf %src, <part_even>, %mask : vector<128xf16>, vector<64xbf16>, vector<128xi1>
  return
}
// -----
func.func @short_mask(%src: vector<128xf16>, %mask: vector<64xi1>) {
  // expected-error@+1 {{mask must have the source logical lane count}}
  %value = ave.hir.vextf %src, <part_even>, %mask : vector<128xf16>, vector<128xbf16>, vector<64xi1>
  return
}
