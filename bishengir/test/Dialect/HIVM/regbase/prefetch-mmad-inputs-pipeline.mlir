// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend950PR_9579 --lower-hivm-pipeline="target=Ascend950PR_9579 enable-mixed-cv=true set-cv-pipeline-mode=skew set-workspace-multibuffer=2 enable-preload=true use-pipelinev2=false" --mlir-disable-threading --mlir-print-ir-before=hivm-prefetch-mmad-inputs -o /dev/null 2>&1 | FileCheck %s --check-prefix=ENABLED
// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend950PR_9579 --lower-hivm-pipeline="target=Ascend950PR_9579 enable-mixed-cv=true set-cv-pipeline-mode=skew set-workspace-multibuffer=2 enable-preload=true use-pipelinev2=true" --mlir-disable-threading --mlir-print-ir-before=hivm-prefetch-mmad-inputs -o /dev/null 2>&1 | FileCheck %s --check-prefix=ENABLED
// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend950PR_9579 --lower-hivm-pipeline="target=Ascend950PR_9579 enable-mixed-cv=true set-cv-pipeline-mode=skew set-workspace-multibuffer=2 enable-preload=false use-pipelinev2=false" --mlir-disable-threading --mlir-print-ir-before=hivm-prefetch-mmad-inputs -o /dev/null 2>&1 | FileCheck %s --check-prefix=DISABLED --allow-empty
// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend950PR_9579 --lower-hivm-pipeline="target=Ascend950PR_9579 enable-mixed-cv=true set-cv-pipeline-mode=skew set-workspace-multibuffer=2 enable-preload=false use-pipelinev2=true" --mlir-disable-threading --mlir-print-ir-before=hivm-prefetch-mmad-inputs -o /dev/null 2>&1 | FileCheck %s --check-prefix=DISABLED --allow-empty
// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend950PR_9579 --lower-hivm-pipeline="target=Ascend950PR_9579 enable-mixed-cv=true set-cv-pipeline-mode=skew set-workspace-multibuffer=0 enable-preload=true use-pipelinev2=false" --mlir-disable-threading --mlir-print-ir-before=hivm-prefetch-mmad-inputs -o /dev/null 2>&1 | FileCheck %s --check-prefix=DISABLED --allow-empty
// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend950PR_9579 --lower-hivm-pipeline="target=Ascend950PR_9579 enable-mixed-cv=true set-cv-pipeline-mode=skew set-workspace-multibuffer=0 enable-preload=true use-pipelinev2=true" --mlir-disable-threading --mlir-print-ir-before=hivm-prefetch-mmad-inputs -o /dev/null 2>&1 | FileCheck %s --check-prefix=DISABLED --allow-empty

// MMAD input prefetch is shared by both CV pipeline routes and follows the
// preload option and nonzero workspace multibuffering, independently of the
// kernel registry's route selection.
// ENABLED: IR Dump Before {{.*}}(hivm-prefetch-mmad-inputs)
// ENABLED: func.func @prefetch_pipeline
// DISABLED-NOT: hivm-prefetch-mmad-inputs

module {
  func.func @prefetch_pipeline() attributes {hacc.entry} {
    return
  }
}
