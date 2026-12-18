//===------ BufIntraCoreGSSTester.cpp - Buffer Sync Tester Pass ----------===//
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
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/IntraCoreBufGSS/SyncSolverBufBase.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/IntraCoreBufGSS/SyncSolverBufTester.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverCodeGen.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverIRTranslator.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
#define GEN_PASS_DEF_BUFINTRACOREGSSTESTER
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace hivm::syncsolver;

#define DEBUG_TYPE "hivm-buf-intra-core-gss-tester"

namespace {

struct BufIntraCoreGSSTesterPass
    : public impl::BufIntraCoreGSSTesterBase<BufIntraCoreGSSTesterPass> {
  void runOnOperation() override;
};

} // namespace

void BufIntraCoreGSSTesterPass::runOnOperation() {
  if (numRuns <= 0 || numOperations <= 0 || numPointers <= 0) {
    getOperation().emitError("num-runs, num-ops and num-ptrs must be positive");
    return signalPassFailure();
  }

  llvm::outs() << "buf-tester-options: seed(" << seed.getValue() << ")"
               << " num_ops(" << numOperations.getValue() << ")"
               << " num_ptrs(" << numPointers.getValue() << ")"
               << " multibuffer(" << enableMultiBuffer.getValue() << ")"
               << " preload(" << enablePreload.getValue() << ")\n";

  SyncSolverOptions options(SyncMode::TEST_INTRA_CORE_MODE,
                            /*isMemBasedArch=*/false, /*isRegBasedArch=*/false);
  options.bufSolverVersion = parseBufSolverVersion(bufSolverVersion);
  options.decomposeMmadl1Op = options.bufSolverVersion == BufSolverVersion::V2;
  options.allowIdSharing = allowIdSharing;
  options.mergeBufferBrackets = mergeBufferBrackets;
  options.enableCVPatterns = true;

  BufSyncTester tester(numOperations.getValue(), numPointers.getValue(),
                       enableMultiBuffer.getValue(), seed.getValue(),
                       enablePreload.getValue());
  for (int64_t run = 0; run < numRuns; ++run) {
    std::unique_ptr<OperationBase> resultFuncIr;
    {
      auto funcIr = tester.getGeneratedRandomTest();
      auto irTranslator =
          std::make_unique<IRTranslator>(std::move(funcIr), options);
      LLVM_DEBUG({
        llvm::dbgs() << "before:\n"
                     << irTranslator->funcIr->str(0, true) << '\n';
      });
      auto solver = createBufSyncSolver(std::move(irTranslator));

      solver->solveBuf();
      CodeGenerator codegen(std::move(solver));
      codegen.generateFuncIrResultOps();
      LLVM_DEBUG({
        llvm::dbgs() << "after:\n" << codegen.funcIr->str(0, true) << '\n';
      });
      resultFuncIr = std::move(codegen.funcIr);
    }

    if (mergeBufferBrackets) {
      if (failed(tester.checkMergedBrackets(resultFuncIr.get()))) {
        getOperation().emitError()
            << "unpaired merged buffer bracket on generated kernel " << run
            << " (initial seed " << seed.getValue() << ')';
        return signalPassFailure();
      }
    } else if (failed(tester.checkEmptyBrackets(resultFuncIr.get()))) {
      getOperation().emitError()
          << "unpaired buffer synchronization on generated kernel " << run
          << " (initial seed " << seed.getValue() << ')';
      return signalPassFailure();
    }
    if (failed(tester.simulate(resultFuncIr.get()))) {
      getOperation().emitError()
          << "buffer GSS tester failed on generated kernel " << run
          << " (initial seed " << seed.getValue() << ')';
      return signalPassFailure();
    }
  }
  llvm::outs() << "succeeded\n";
}

std::unique_ptr<Pass> mlir::hivm::createBufIntraCoreGSSTesterPass() {
  return std::make_unique<BufIntraCoreGSSTesterPass>();
}
