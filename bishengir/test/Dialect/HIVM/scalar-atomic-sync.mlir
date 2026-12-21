// RUN: bishengir-opt %s -hivm-graph-sync-solver=solver-version=v1 | FileCheck %s
// RUN: bishengir-opt %s -hivm-graph-sync-solver=solver-version=v2 | FileCheck %s
// RUN: %if asserts %{ bishengir-opt %s -hivm-graph-sync-solver=solver-version=v1 -debug-only=gss-print-unrolled-sync-ir -o /dev/null 2>&1 | FileCheck %s --check-prefix=RMW %}
// A write-only model can produce the same flags. Check both accesses to %gm.
// RMW: hivm.hir.scalar_atomic_add
// RMW-NEXT: read: {{.*}}FuncArgInfo(sync, 0)
// RMW-NEXT: write: {{.*}}FuncArgInfo(sync, 0)
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
func.func @sync(%gm: memref<16xi32, #hivm.address_space<gm>>,
                %ub: memref<16xi32, #hivm.address_space<ub>>, %v: i32)
    attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
  %c0 = arith.constant 0 : index
  // CHECK: hivm.hir.store
  hivm.hir.store ins(%ub : memref<16xi32, #hivm.address_space<ub>>)
                 outs(%gm : memref<16xi32, #hivm.address_space<gm>>)
  // CHECK: hivm.hir.set_flag[<PIPE_MTE3>, <PIPE_S>,
  // CHECK: hivm.hir.wait_flag[<PIPE_MTE3>, <PIPE_S>,
  // CHECK: hivm.hir.scalar_atomic_add
  // CHECK: hivm.hir.set_flag[<PIPE_S>, <PIPE_MTE2>,
  // CHECK: hivm.hir.wait_flag[<PIPE_S>, <PIPE_MTE2>,
  %old = hivm.hir.scalar_atomic_add %gm[%c0], %v : memref<16xi32, #hivm.address_space<gm>>, i32
  hivm.hir.load ins(%gm : memref<16xi32, #hivm.address_space<gm>>)
                outs(%ub : memref<16xi32, #hivm.address_space<ub>>)
  return
}
}
