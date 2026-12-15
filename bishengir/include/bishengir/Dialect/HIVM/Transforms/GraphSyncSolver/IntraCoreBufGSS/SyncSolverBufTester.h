//===------- SyncSolverBufTester.h ---- Buffer Sync Solver Tester ---------===//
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
//
// Randomized tester for the buffer-sync solver. Generates Sync IR, checks
// the resulting brackets, and simulates accesses with the scheduling rules
// in runSimulation.
//
//===----------------------------------------------------------------------===//
#ifndef BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_INTRACOREBUFGSS_SYNCSOLVERBUFTESTER_H
#define BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_INTRACOREBUFGSS_SYNCSOLVERBUFTESTER_H

#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverTester.h"

namespace mlir::hivm::syncsolver {

class BufSyncTester : protected SyncTester {
public:
  BufSyncTester(int numOperations, int numPointers, bool enableMultiBuffer,
                std::optional<int64_t> seed = {}, bool enablePreload = false)
      : SyncTester(numOperations, numPointers, enableMultiBuffer,
                   /*enableCrossCoreMode=*/false,
                   SyncSolverOptions(SyncMode::TEST_INTRA_CORE_MODE,
                                     /*isMemBasedArch=*/false,
                                     /*isRegBasedArch=*/false),
                   seed, /*performanceOnly=*/false, preload_shape_single,
                   enablePreload) {}

  using SyncTester::getGeneratedRandomTest;
  using SyncTester::simulate;

  // Merged brackets must pair within one scope but may span several anchors.
  static llvm::LogicalResult checkMergedBrackets(OperationBase *op);

  // Before merging, each GET must be followed by its matching RLS.
  static llvm::LogicalResult checkEmptyBrackets(OperationBase *funcIr);

protected:
  // Extend pipeline filling to enqueue GET_BUF/RLS_BUF bracket ops.
  void fillPipelines(OperationBase *op, Scope *counterScope = nullptr) override;

  // Simulate with buffer-release semantics on top of the base memory checks.
  llvm::LogicalResult runSimulation(int runId,
                                    bool debugPrint = false) override;

private:
  // Proxy sync nodes owned by the tester (kept alive for the pipeline queues).
  std::vector<std::unique_ptr<SyncOp>> ownedProxies;
};

} // namespace mlir::hivm::syncsolver

#endif // BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_INTRACOREBUFGSS_SYNCSOLVERBUFTESTER_H
