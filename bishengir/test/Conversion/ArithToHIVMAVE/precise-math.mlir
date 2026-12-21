// RUN: bishengir-opt --convert-arith-to-hivmave %s -split-input-file -o - | FileCheck %s

// mathExt.sqrtfhp on vectors is converted to the hivmave op that maps to
// _mlir_ciface_vsqrtfhp_float.
func.func @sqrtfhp_vec(%arg0: vector<64xf32>) -> vector<64xf32> attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %0 = mathExt.sqrtfhp %arg0 : vector<64xf32>
  return %0 : vector<64xf32>
}

// CHECK-LABEL: func.func @sqrtfhp_vec
// CHECK: ave.hir.vsqrtfhp {{.*}}, {{.*}} : vector<64xf32>, vector<64xi1>
// CHECK-NOT: mathExt.sqrtfhp

// -----

// mathExt.divfhp keeps its existing hivmave lowering.
func.func @divfhp_vec(%arg0: vector<64xf32>, %arg1: vector<64xf32>) -> vector<64xf32> attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %0 = mathExt.divfhp %arg0, %arg1 : vector<64xf32>
  return %0 : vector<64xf32>
}

// CHECK-LABEL: func.func @divfhp_vec
// CHECK: ave.hir.vdivfhp {{.*}}, {{.*}}, {{.*}} : vector<64xf32>, vector<64xi1>
// CHECK-NOT: mathExt.divfhp
