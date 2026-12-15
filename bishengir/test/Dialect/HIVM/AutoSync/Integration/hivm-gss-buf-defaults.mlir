// RUN: bishengir-opt %s --lower-hivm-pipeline="target=Ascend950PR_9579" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=EVENT --implicit-check-not=hivm-buf-intra-core-gss
// RUN: bishengir-opt %s --lower-hivm-pipeline="target=Ascend950PR_9579 enable-hivm-buf-intra-core-gss=true" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=V2 --implicit-check-not=hivm-graph-sync-solver
// RUN: bishengir-opt %s --lower-hivm-pipeline="target=Ascend950PR_9579 enable-hivm-buf-intra-core-gss=true hivm-buf-solver-version=v1" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=V1 --implicit-check-not=hivm-graph-sync-solver

// EVENT: hivm-graph-sync-solver
// V2: hivm-buf-intra-core-gss{{[^}]*}}buf-solver-version=v2
// V1: hivm-buf-intra-core-gss{{[^}]*}}buf-solver-version=v1
module {}
