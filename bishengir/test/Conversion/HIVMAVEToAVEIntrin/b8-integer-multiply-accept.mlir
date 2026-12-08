// RUN: bishengir-opt %s -split-input-file -convert-hivmave-to-ave-intrin \
// RUN:   | FileCheck %s

/// B8 multiplication is expanded separately. Operations with native
/// instructions and the f32 form produced by HFusion Normalize keep their
/// existing lowering.

/// The B8 adder is native.

// CHECK-LABEL: func.func @vadd_i8
// CHECK: "hivm_regbaseintrins.intr.hivm.vadd.s.x"
func.func @vadd_i8(%a: vector<256xi8>, %b: vector<256xi8>,
                   %mask: vector<256xi1>) -> vector<256xi8> {
  %res = ave.hir.vadd %a, %b, %mask : vector<256xi8>, vector<256xi1>
  return %res : vector<256xi8>
}

// -----

/// Wider integer lanes have a native multiplier.

// CHECK-LABEL: func.func @vmul_i16
// CHECK: "hivm_regbaseintrins.intr.hivm.vmul.s.x"
func.func @vmul_i16(%a: vector<128xi16>, %b: vector<128xi16>,
                    %mask: vector<256xi1>) -> vector<128xi16> {
  %res = ave.hir.vmul %a, %b, %mask : vector<128xi16>, vector<256xi1>
  return %res : vector<128xi16>
}

// -----

// CHECK-LABEL: func.func @vmuls_i32
// CHECK: "hivm_regbaseintrins.intr.hivm.vmuls.s.x"
func.func @vmuls_i32(%a: vector<64xi32>, %scalar: i32,
                     %mask: vector<256xi1>) -> vector<64xi32> {
  %res = ave.hir.vmuls %a, %scalar, %mask : vector<64xi32>, i32,
      vector<256xi1>
  return %res : vector<64xi32>
}

// -----

/// HFusion Normalize still uses f32 for 8-bit integer multiplication. This
/// test exercises the widening and multiplication portion of that path.

// CHECK-LABEL: func.func @i8_multiply_widened_to_f32
// CHECK: "hivm_regbaseintrins.intr.hivm.vcvtif.s82f16.x"
// CHECK: "hivm_regbaseintrins.intr.hivm.vcvtff.f162f32.x"
// CHECK: "hivm_regbaseintrins.intr.hivm.vmul.s.x"(%{{.*}}, %{{.*}}, %{{.*}}) : (vector<64xf32>, vector<64xf32>, vector<256xi1>) -> vector<64xf32>
// CHECK-NOT: vector<256xi8>, vector<256xi8>, vector<256xi1>) -> vector<256xi8>
func.func @i8_multiply_widened_to_f32(%a: vector<256xi8>, %b: vector<256xi8>,
                                      %mask: vector<256xi1>)
    -> vector<64xf32> {
  %ah = ave.hir.vsitofp %a, %mask {part = #ave.vcvt_part_type<part_even>}
      : vector<256xi8>, vector<256xi1>, vector<128xf16>
  %bh = ave.hir.vsitofp %b, %mask {part = #ave.vcvt_part_type<part_even>}
      : vector<256xi8>, vector<256xi1>, vector<128xf16>
  %narrow = ave.hir.pge <ALL> : vector<64xi1>
  %af = ave.hir.vextf %ah, <part_even>, %narrow
      : vector<128xf16>, vector<64xf32>, vector<64xi1>
  %bf = ave.hir.vextf %bh, <part_even>, %narrow
      : vector<128xf16>, vector<64xf32>, vector<64xi1>
  %res = ave.hir.vmul %af, %bf, %narrow : vector<64xf32>, vector<64xi1>
  return %res : vector<64xf32>
}
