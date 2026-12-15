// REQUIRES: asserts
// RUN: bishengir-opt %s -mlir-disable-threading -hivm-buf-intra-core-gss=buf-solver-version=v1 -debug-only=hivm-buf-intra-core-gss -o /dev/null 2>&1 | FileCheck %s --check-prefix=V1
// RUN: bishengir-opt %s -mlir-disable-threading -hivm-buf-intra-core-gss -debug-only=hivm-buf-intra-core-gss -o /dev/null 2>&1 | FileCheck %s --check-prefix=V2

module attributes {hacc.target = #hacc.target<"Ascend950PR_950z">} {
  func.func @mmadl1() attributes {hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %zero = arith.constant 0 : i64
    %offset = arith.constant 16384 : i64
    %init = arith.constant true
    %m = arith.constant 32 : index
    %k = arith.constant 256 : index
    %a = hivm.hir.pointer_cast(%zero) : memref<16x2x16x16xf16, #hivm.address_space<cbuf>>
    %b = hivm.hir.pointer_cast(%offset) : memref<16x16x16x16xf16, #hivm.address_space<cbuf>>
    %c = hivm.hir.pointer_cast(%zero) : memref<16x2x16x16xf32, #hivm.address_space<cc>>

    // Check the translated Sync IR before either solver adds synchronization.
    // V1-LABEL: before:
    // V1-NOT: MmadLoop
    // V1-NOT: LoadMmadL0
    // V1: hivm.hir.mmadL1
    // V1-LABEL: after:
    // V2-LABEL: before:
    // V2: MmadLoop
    // V2: LoadMmadL0AOp
    // V2: LoadMmadL0BOp
    // V2: hivm.hir.mmadL1
    // V2-LABEL: after:
    hivm.hir.mmadL1
        ins(%a, %b, %init, %m, %k, %k :
            memref<16x2x16x16xf16, #hivm.address_space<cbuf>>,
            memref<16x16x16x16xf16, #hivm.address_space<cbuf>>,
            i1, index, index, index)
        outs(%c : memref<16x2x16x16xf32, #hivm.address_space<cc>>)
    return
  }
}
