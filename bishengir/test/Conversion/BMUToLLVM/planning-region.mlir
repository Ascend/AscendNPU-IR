// RUN: not bishengir-opt %s -convert-bmu-to-llvm 2>&1 | FileCheck %s

// The planning form of a region is not lowered by this pass: the offsets and
// the fences are solved on the token form, and `-hivm-bmu-materialize` turns a
// member into `bmu.alloc_region_imm` plus offset. A module that still carries
// the planning form has to be told which step is missing instead of failing
// with a generic "failed to legalize operation".

module {
  // CHECK: error: the BMU region is still in its planning form
  // CHECK-SAME: -hivm-bmu-materialize
  func.func @planning_region() -> i64 {
    %region = bmu.region_alloc {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_S>, seg = 0 : i64, size = 3 : i64} : () -> !bmu.region
    %addr = bmu.region_addr(%region) {offset = 0 : i64} : !bmu.region -> i64
    bmu.region_free(%region) {pipe = #bmu.pipe<PIPE_S>} : !bmu.region
    return %addr : i64
  }
}
