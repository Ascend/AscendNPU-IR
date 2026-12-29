// RUN: bishengir-opt %s --pass-pipeline="builtin.module(hivm-v2-pipeline{target=Ascend960 simt-vf-dynamic-size=288})" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=EXPLICIT
// RUN: bishengir-opt %s --pass-pipeline="builtin.module(hivm-v2-pipeline{target=Ascend960})" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=DEFAULT
// RUN: bishengir-opt %s --pass-pipeline="builtin.module(hivm-v2-pipeline{target=Ascend960 simt-vf-dynamic-size=216})" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=SIZE216
// RUN: bishengir-opt %s --pass-pipeline="builtin.module(hivm-v2-pipeline{target=Ascend960 simt-vf-dynamic-size=255})" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=INVALID
// RUN: bishengir-opt %s --pass-pipeline="builtin.module(hivm-v2-pipeline{target=Ascend950PR_9579})" --dump-pass-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=SIZE216

// EXPLICIT: hivm-plan-memory{{[{][^}]*}}mem-plan-mode=global-work-space-plan{{[^}]*}}simt-vf-dynamic-size=288
// EXPLICIT-SAME: hivm-plan-memory{{[{][^}]*}}mem-plan-mode=local-mem-plan{{[^}]*}}simt-vf-dynamic-size=288

// DEFAULT: hivm-plan-memory{{[{][^}]*}}mem-plan-mode=global-work-space-plan{{[^}]*}}simt-vf-dynamic-size=344
// DEFAULT-SAME: hivm-plan-memory{{[{][^}]*}}mem-plan-mode=local-mem-plan{{[^}]*}}simt-vf-dynamic-size=344

// INVALID: hivm-plan-memory{{[{][^}]*}}mem-plan-mode=global-work-space-plan{{[^}]*}}simt-vf-dynamic-size=255
// INVALID-SAME: hivm-plan-memory{{[{][^}]*}}mem-plan-mode=local-mem-plan{{[^}]*}}simt-vf-dynamic-size=255

// SIZE216: hivm-plan-memory{{[{][^}]*}}mem-plan-mode=global-work-space-plan{{[^}]*}}simt-vf-dynamic-size=216
// SIZE216-SAME: hivm-plan-memory{{[{][^}]*}}mem-plan-mode=local-mem-plan{{[^}]*}}simt-vf-dynamic-size=216

module {}
