// REQUIRES: sync-tester

// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v1 num-runs=10 seed=0 num-ops=5 num-ptrs=5 enable-multibuffer=false' | FileCheck %s
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v1 num-runs=10 seed=0 num-ops=10 num-ptrs=5 enable-multibuffer=false' | FileCheck %s
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v2 num-runs=10 seed=0 num-ops=20 num-ptrs=8 enable-multibuffer=true' | FileCheck %s
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v2 num-runs=10 seed=0 num-ops=30 num-ptrs=10 enable-multibuffer=true' | FileCheck %s
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v1 num-runs=10 seed=0 num-ops=5 num-ptrs=5 enable-multibuffer=true' | FileCheck %s
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v1 num-runs=10 seed=0 num-ops=10 num-ptrs=5 enable-multibuffer=true' | FileCheck %s
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v1 num-runs=10 seed=0 num-ops=20 num-ptrs=5 enable-multibuffer=true' | FileCheck %s
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v1 num-runs=10 seed=0 num-ops=20 num-ptrs=20 enable-multibuffer=true' | FileCheck %s
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v1 num-runs=10 seed=0 num-ops=40 num-ptrs=5 enable-multibuffer=true' | FileCheck %s
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v1 num-runs=10 seed=0 num-ops=40 num-ptrs=20 enable-multibuffer=true' | FileCheck %s
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v1 num-runs=10 seed=0 num-ops=50 num-ptrs=5 enable-multibuffer=true' | FileCheck %s
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v1 num-runs=10 seed=0 num-ops=50 num-ptrs=20 enable-multibuffer=true' | FileCheck %s

// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v1 num-runs=10 seed=42 num-ops=20 num-ptrs=8 enable-preload=true' | FileCheck %s --check-prefix=PRELOAD
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='num-runs=10 seed=42 num-ops=20 num-ptrs=8 enable-preload=true' | FileCheck %s --check-prefix=PRELOAD

// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v1 merge-buffer-brackets=true num-runs=10 seed=0 num-ops=30 num-ptrs=5 enable-multibuffer=true' | FileCheck %s
// RUN: bishengir-opt %s -hivm-buf-intra-core-gss-tester='buf-solver-version=v2 merge-buffer-brackets=true num-runs=10 seed=0 num-ops=30 num-ptrs=5 enable-multibuffer=true' | FileCheck %s

// PRELOAD: preload-num=
// PRELOAD: succeeded
// CHECK: succeeded
// CHECK-NOT: failed
module {}
