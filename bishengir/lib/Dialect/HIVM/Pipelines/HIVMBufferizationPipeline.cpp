//===- HIVMBufferizationPipeline.cpp - HIVM bufferization pipeline --------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/Pipelines/HIVMBufferizationPipeline.h"

#include "bishengir/Dialect/Arith/Transforms/Passes.h"
#include "bishengir/Dialect/Bufferization/Transforms/Passes.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/RegbaseUtils.h"
#include "bishengir/Dialect/Scope/Transforms/Passes.h"
#include "bishengir/Dialect/SCF/Transforms/Passes.h"
#include "bishengir/Dialect/Tensor/Transforms/Passes.h"

#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir::bufferization;

namespace mlir {
namespace hivm {

void bufferizationPipelineBase(OpPassManager &pm, bool isRegBased) {
  if (isRegBased) {
    // Promote temporary tensors that are read-modify-written inside a nested
    // scf.for into the enclosing loop's iter_args, so that FoldSliceIntoScfFor
    // can handle it, helping one-shot-bufferize bufferize them in place without
    // inserting memref.copy.
    pm.nest<func::FuncOp>().addPass(
        tensor::createMergeConsecutiveInsertExtractSlicePass());
    pm.nest<func::FuncOp>().addPass(hivm::createNormalizeTmpBufferInVfPass());
  }
  // Fold extract_slice/insert_slice pairs around scf.for loops into the loop
  // body, merge the consecutive slice chains this creates and CSE away the
  // duplicated slices, so fold-extract-insert-pair can fold the redundant
  // slice round trips.
  pm.nest<func::FuncOp>().addPass(tensor::createFoldSliceIntoScfForPass());
  pm.nest<func::FuncOp>().addPass(
      tensor::createMergeConsecutiveInsertExtractSlicePass());
  pm.nest<func::FuncOp>().addPass(createCSEPass());
  pm.nest<func::FuncOp>().addPass(tensor::createFoldExtractInsertPairPass());
  // CSE merges identical tensor.empty ops; need to run clone-tensor-empty
  pm.nest<func::FuncOp>().addPass(createCloneTensorEmptyPass());
  // TODO: support process toTensorOp in one-shot-bufferize.
  // Expose memref-level writes (e.g., hivm.hir.load) to tensor-level analysis
  // by inserting an `alloc_tensor(copy...)` for each writable to_tensor.
  pm.nest<func::FuncOp>().addPass(
      bishengir::bufferization::createNormalizeToTensorOpPass());
  OneShotBufferizationOptions oneShotOptions;
  oneShotOptions.bufferizeFunctionBoundaries = true;
  oneShotOptions.setFunctionBoundaryTypeConversion(
      LayoutMapOption::IdentityLayoutMap);
  oneShotOptions.allowReturnAllocsFromLoops = true;
  oneShotOptions.allowUnknownOps = true;
  // We don't expect dynamic shape.
  oneShotOptions.unknownTypeConverterFn =
      [=](Value value, Attribute memorySpace,
          const BufferizationOptions &options) {
        auto tensorType = cast<TensorType>(value.getType());
        return getMemRefTypeWithStaticIdentityLayout(tensorType, memorySpace);
      };
  oneShotOptions.analysisHeuristic =
      OneShotBufferizationOptions::AnalysisHeuristic::TopDown;
  pm.nest<func::FuncOp>().addPass(createDecomposeAllocTensorCopyPass());
  // Analyze only after normalization and copy decomposition have exposed
  // memref-level writes as tensor operations. Reuse destination subsets with
  // the same analysis options as the following tensor copy insertion.
  pm.addPass(bishengir::bufferization::createEmptyTensorEliminationPass(
      oneShotOptions));
  // Expose mutually exclusive tensor aliases immediately before analysis.
  pm.nest<func::FuncOp>().addPass(arith::createConvertTensorSelectToIfPass());
  // Copy loop inits once, before the first tensor-copy-insertion. The
  // snapshot does not alias its source, so that analysis ties a yield to the
  // copy. tensor-copy-insertion still runs twice: decompose turns the first
  // copies into aliasing ops, and the second run copies a swapped iter arg.
  // Remove loop-carried values whose results are dead before snapshot copies
  // are inserted. After the MIX split one core can leave a carried tensor
  // unused while the loop body still reads it, which makes bufferization copy
  // uninitialized data and, on AIC, emits an L1-to-L1 copy with no pipe.
  pm.nest<func::FuncOp>().addPass(
      scf::createCanonicalizeIterArgPass(
          /*onlyRemoveDeadIterArgBackward=*/true));
  pm.addPass(
      bishengir::bufferization::createInsertLoopInitCopiesPass(oneShotOptions));
  pm.nest<func::FuncOp>().addPass(createDecomposeAllocTensorCopyPass());
  pm.addPass(
      bishengir::bufferization::createTensorCopyInsertionPass(oneShotOptions));
  pm.nest<func::FuncOp>().addPass(createDecomposeAllocTensorCopyPass());
  pm.addPass(
      bishengir::bufferization::createTensorCopyInsertionPass(oneShotOptions));
  // one-shot-bufferize is split into tensor copy insertion and module
  // bufferization so that other passes can run in between. In particular, once
  // vector functions are inlined into their callers, running tensor copy
  // insertion after the inlining would place the copies at unexpected
  // locations, so it must run before the inlining while the bufferization
  // itself runs after it.
  if (isRegBased) {
    // Inline VFs so bufferization can infer precise layouts at call sites.
    pm.addPass(scope::createInlineFuncToScopePass(hivm::isVF));
  }
  pm.addPass(
      bishengir::bufferization::createBufferizeModuleOpPass(oneShotOptions));
  if (isRegBased) {
    // Restore only the inlined VFs with their inferred buffer layouts.
    pm.addPass(scope::createOutlineScopePass(
        OutlineScopeOptions{/*outlineMarkedScopesOnly*/ true}));
  }
}

void bufferizationPipeline(OpPassManager &pm,
                           const HIVMPipelineOptions &hivmPipelineOptions) {
  const bool isRegBased =
      hacc::utils::isRegBasedArch(hivmPipelineOptions.target);
  if (hivmPipelineOptions.enableTritonKernelCompile) {
    pm.nest<func::FuncOp>().addPass(
        tensor::createOptimizeDpsOpWithYieldedInsertSlicePass());
  }
  if (isRegBased ? hivmPipelineOptions.enableTritonKernelCompile
                 : hivmPipelineOptions.enableUbufSaving) {
    pm.nest<func::FuncOp>().addPass(createSinkOpToConsumerInLoopPass());
  }
  if (isRegBased) {
    if (hivmPipelineOptions.enableVfMergeLevel == 1) {
      MergeVecScopeOptions vfMergeOpsOpt;
      vfMergeOpsOpt.mergeLevel = 1;
      pm.addPass(hfusion::createMergeVecScopePass(vfMergeOpsOpt));
    }
    pm.addPass(hfusion::createSimplifyVFArgsPass());
  }
  bufferizationPipelineBase(pm, isRegBased);
  if (isRegBased && hivmPipelineOptions.enableVfMergeLevel == 2) {
    MergeVecScopeOptions vfMergeOpsOpt;
    vfMergeOpsOpt.mergeLevel = 2;
    pm.addPass(hfusion::createMergeVecScopePass(vfMergeOpsOpt));
  }
  canonicalizationHIVMPipeline(pm);
  pm.addPass(bufferization::createDropEquivalentBufferResultsPass());
  pm.addPass(createConvertToHIVMOpPass());
  canonicalizationHIVMPipeline(pm);
  pm.addPass(createDropEquivalentBufferResultsPass());
}

} // namespace hivm
} // namespace mlir
