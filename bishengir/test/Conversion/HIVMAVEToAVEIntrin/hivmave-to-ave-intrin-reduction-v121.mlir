// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend960 -convert-hivmave-to-ave-intrin | FileCheck %s --implicit-check-not=hivm.vcgaddv2.v256s8.x --implicit-check-not=hivm.vcgaddv2.v256u8.x

// CHECK-LABEL: func.func @reduce_s8
// CHECK: %[[S8_EVEN_PART:.*]] = llvm.mlir.constant(0 : i32) : i32
// CHECK: %[[S8_EVEN:.*]] = "hivm_regbaseintrins.intr.hivm.vcvtii.s82s16.x"({{.*}}, {{.*}}, %[[S8_EVEN_PART]])
// CHECK: %[[S8_ODD_PART:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK: %[[S8_ODD:.*]] = "hivm_regbaseintrins.intr.hivm.vcvtii.s82s16.x"({{.*}}, {{.*}}, %[[S8_ODD_PART]])
// CHECK: %[[S8_B16_MASK:.*]] = "hivm_regbaseintrins.intr.hivm.pge.b16"
// CHECK: %[[S8_WIDENED:.*]] = "hivm_regbaseintrins.intr.hivm.vadd.s.x"(%[[S8_EVEN]], %[[S8_ODD]], %[[S8_B16_MASK]])
// CHECK-COUNT-1: "hivm_regbaseintrins.intr.hivm.vcgaddv2.v128s16.x"(%[[S8_WIDENED]], %[[S8_B16_MASK]])
// CHECK: "hivm_regbaseintrins.intr.hivm.vcaddv2.v64s32.x"
func.func @reduce_s8(%src: vector<256xi8>, %mask: vector<256xi1>) -> vector<256xi8> {
  %result = ave.hir.reduction <add>, %src, %mask : vector<256xi8>, vector<256xi1> -> vector<256xi8>
  return %result : vector<256xi8>
}

// CHECK-LABEL: func.func @reduce_u8
// CHECK: %[[U8_EVEN_PART:.*]] = llvm.mlir.constant(0 : i32) : i32
// CHECK: %[[U8_EVEN:.*]] = "hivm_regbaseintrins.intr.hivm.vcvtii.u82u16.x"({{.*}}, {{.*}}, %[[U8_EVEN_PART]])
// CHECK: %[[U8_ODD_PART:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK: %[[U8_ODD:.*]] = "hivm_regbaseintrins.intr.hivm.vcvtii.u82u16.x"({{.*}}, {{.*}}, %[[U8_ODD_PART]])
// CHECK: %[[U8_B16_MASK:.*]] = "hivm_regbaseintrins.intr.hivm.pge.b16"
// CHECK: %[[U8_WIDENED:.*]] = "hivm_regbaseintrins.intr.hivm.vadd.u.x"(%[[U8_EVEN]], %[[U8_ODD]], %[[U8_B16_MASK]])
// CHECK-COUNT-1: "hivm_regbaseintrins.intr.hivm.vcgaddv2.v128u16.x"(%[[U8_WIDENED]], %[[U8_B16_MASK]])
// CHECK: "hivm_regbaseintrins.intr.hivm.vcaddv2.v64u32.x"
func.func @reduce_u8(%src: vector<256xui8>, %mask: vector<256xi1>) -> vector<256xui8> {
  %result = ave.hir.reduction <add>, %src, %mask : vector<256xui8>, vector<256xi1> -> vector<256xui8>
  return %result : vector<256xui8>
}
