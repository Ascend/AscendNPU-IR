// RUN: bishengir-opt -hivm-convert-and-verify-copy -split-input-file -verify-diagnostics %s | FileCheck %s

// CHECK-LABEL: func.func @aiv_copy
// CHECK: scf.if
// CHECK-NEXT: hivm.hir.copy ins(%arg0 : memref<4xf32>) outs(%arg1 : memref<4xf32>)
func.func @aiv_copy(%arg0: memref<4xf32>, %arg1: memref<4xf32>, %cond: i1) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  scf.if %cond {
    memref.copy %arg0, %arg1 : memref<4xf32> to memref<4xf32>
  }
  return
}

// CHECK-LABEL: func.func @aic_no_copy
func.func @aic_no_copy() attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
  return
}

// CHECK-LABEL: func.func private @vf_declaration
func.func private @vf_declaration(memref<4xf32>) attributes {hivm.vector_function}

// CHECK-LABEL: func.func @unannotated_copy
// CHECK: scf.if
// CHECK-NEXT: hivm.hir.copy ins(%arg0 : memref<4xf32>) outs(%arg1 : memref<4xf32>)
func.func @unannotated_copy(%arg0: memref<4xf32>, %arg1: memref<4xf32>, %cond: i1) {
  scf.if %cond {
    memref.copy %arg0, %arg1 : memref<4xf32> to memref<4xf32>
  }
  return
}

// -----

func.func @vf_copy(%arg0: memref<4xf32>, %arg1: memref<4xf32>) attributes {hivm.vector_function, hivm.func_core_type = #hivm.func_core_type<AIV>} {
  // expected-error @below {{'hivm.hir.copy' op may cause compilation errors or performance degradation in a vector function}}
  memref.copy %arg0, %arg1 : memref<4xf32> to memref<4xf32>
  // expected-error @below {{'hivm.hir.copy' op may cause compilation errors or performance degradation in a vector function}}
  hivm.hir.copy ins(%arg0 : memref<4xf32>) outs(%arg1 : memref<4xf32>)
  return
}

// -----

func.func @aic_copy(%arg0: memref<4xf32>, %arg1: memref<4xf32>) attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
  // expected-error @below {{'hivm.hir.copy' op is not supported in an AIC function}}
  memref.copy %arg0, %arg1 : memref<4xf32> to memref<4xf32>
  return
}
