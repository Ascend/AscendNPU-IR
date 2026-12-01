// RUN: not bishengir-opt %s -convert-bmu-to-llvm 2>&1 | FileCheck %s

// BMU is an A6 feature: the pass must refuse to lower it when the module is
// compiled for another generation. `hacc.target` is what bishengir-compile
// fills in from its `--target` option, so this is the A5 case.
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @alloc_reg(%size : i64) -> memref<8xf32, #hivm.address_space<ub>> {
    // CHECK: the bmu dialect is an A6 feature
    // CHECK-SAME: 'Ascend910B1'
    // CHECK-SAME: not an A6 (Ascend960) target
    %addr = bmu.alloc_reg(%size) {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_S>, seg = 0 : i64} : i64 -> memref<8xf32, #hivm.address_space<ub>>
    return %addr : memref<8xf32, #hivm.address_space<ub>>
  }
}
