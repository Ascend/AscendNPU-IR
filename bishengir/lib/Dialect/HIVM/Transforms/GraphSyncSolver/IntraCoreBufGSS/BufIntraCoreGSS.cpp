//===--------- BufIntraCoreGSS.cpp ---- Buffer Intra-Core GSS ------------===//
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

// Translate the kernel, invoke the shared buffer solver and emit its result.

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/IntraCoreBufGSS/SyncSolverBufBase.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverCodeGen.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverIRTranslator.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/Support/Debug.h"

namespace mlir {
#define GEN_PASS_DEF_BUFINTRACOREGSS
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

#define DEBUG_TYPE "hivm-buf-intra-core-gss"

using namespace mlir;
using namespace hivm::syncsolver;
namespace syncsolver = mlir::hivm::syncsolver;

namespace {

struct BufIntraCoreGSSPass
    : public impl::BufIntraCoreGSSBase<BufIntraCoreGSSPass> {
  explicit BufIntraCoreGSSPass(const BufIntraCoreGSSOptions &options)
      : BufIntraCoreGSSBase(options) {}

  void runOnOperation() override;
};

} // namespace

void BufIntraCoreGSSPass::runOnOperation() {
  auto funcOp = getOperation();
  if (hacc::utils::isHost(funcOp))
    return;
  if (funcOp->hasAttr(hivm::VectorFunctionAttr::name))
    return;

  auto moduleOp = funcOp->getParentOfType<ModuleOp>();
  if (hacc::utils::hasTargetAttr(moduleOp) &&
      !hacc::utils::isRegBasedArch(moduleOp)) {
    funcOp->emitError()
        << "hivm-buf-intra-core-gss requires a register-based target. "
           "Use hivm-graph-sync-solver for this target";
    return signalPassFailure();
  }

  // Use register-based conflict rules for unspecified targets too.
  constexpr bool isMemBasedArch = false;
  constexpr bool isRegBasedArch = true;

  syncsolver::SyncSolverOptions options(syncsolver::SyncMode::INTRA_CORE_SYNC,
                                        isMemBasedArch, isRegBasedArch);
  options.bufSolverVersion = parseBufSolverVersion(bufSolverVersion);
  // Decompose MMAD for V2 so its template can receive internal flag operands.
  options.decomposeMmadl1Op = options.bufSolverVersion == BufSolverVersion::V2;
  options.allowIdSharing = allowIdSharing;
  options.mergeBufferBrackets = mergeBufferBrackets;

  auto irTranslator =
      std::make_unique<syncsolver::IRTranslator>(funcOp, options);
  LLVM_DEBUG({
    llvm::dbgs() << "before:\n" << irTranslator->funcIr->str(0, true) << '\n';
  });

  auto solver = syncsolver::createBufSyncSolver(std::move(irTranslator));

  solver->solveBuf();
  if (solver->hasCustomMacroEventIdConflict()) {
    funcOp.emitError() << solver->getCustomMacroEventIdConflictMsg();
    return signalPassFailure();
  }

  syncsolver::CodeGenerator codegen(std::move(solver));
  codegen.generateResultOps();

  LLVM_DEBUG({
    codegen.generateFuncIrResultOps();
    llvm::dbgs() << "after:\n" << codegen.funcIr->str(0, true) << '\n';
  });
}

std::unique_ptr<Pass>
mlir::hivm::createBufIntraCoreGSSPass(const BufIntraCoreGSSOptions &options) {
  return std::make_unique<BufIntraCoreGSSPass>(options);
}
