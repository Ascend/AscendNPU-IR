// The last MTE2 read in a nested loop must be ordered before a later MTE3
// write even on paths that skip the rest of the loop.
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v2 allow-id-sharing=false num-runs=71 seed=7204 num-ops=50 num-ptrs=20 enable-multibuffer=true enable-preload=true' > /dev/null

// A loop-carried dependency can be covered through the sibling branch only
// when that branch also executes the corresponding GET/RLS bracket.
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v2 num-runs=4 seed=7223 num-ops=50 num-ptrs=20 enable-multibuffer=true' > /dev/null

// The kernel that exhausts all 32 IDs varies with the standard library.
// With sharing disabled, check that the solver falls back to a barrier
// without retrying the same dependency with flags.
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v2 allow-id-sharing=false num-runs=5 seed=9101 num-ops=240 num-ptrs=50 enable-multibuffer=true' | FileCheck %s
// CHECK-DAG: RlsBufOp {{.*}}(BUF_ID31)
// CHECK-DAG: BarrierOp [<PIPE_ALL>]
// CHECK: succeeded

// Multiple persistent barriers are needed before the remaining IDs suffice.
// The third kernel can take more than 99 rounds across distinct barrier sites.
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v2 allow-id-sharing=false num-runs=3 seed=9101 num-ops=480 num-ptrs=50 enable-multibuffer=true' | FileCheck %s --check-prefix=RETRY
// RETRY: BarrierOp [<PIPE_ALL>]
// RETRY: succeeded
module {}
