// RUN: not --crash bishengir-opt %s -hacc-append-device-spec=target=Ascend960 -hivm-plan-memory 2>&1 | FileCheck %s

// design: bmu#s.3.3.9

// A `pointer_cast` of a hard-coded address is not an address the BMU ring
// produced. The static planner must not skip it: it cannot see which range the
// fixed address covers, so placing another buffer by its own bookkeeping could
// hand out an overlapping address. The cast therefore stays an unknown
// operation that touches a local buffer and the planner refuses the function.
//
// This case has its own file because the refusal ends the tool; sharing a
// `-split-input-file` run with the cases that must pass would cut their output
// off.
// CHECK: PlanMemory Fail : Unrecognized type of Operation touches local buffer!
module {
  func.func @fixed_address(%src : memref<256xf32, #hivm.address_space<gm>>,
                           %dst : memref<256xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c0 = arith.constant 0 : i64
    %fixed = hivm.hir.pointer_cast(%c0) : memref<256xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%src : memref<256xf32, #hivm.address_space<gm>>)
                  outs(%fixed : memref<256xf32, #hivm.address_space<ub>>)
    %ub = memref.alloc() : memref<256xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%src : memref<256xf32, #hivm.address_space<gm>>)
                  outs(%ub : memref<256xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%ub : memref<256xf32, #hivm.address_space<ub>>)
                   outs(%dst : memref<256xf32, #hivm.address_space<gm>>)
    return
  }
}
