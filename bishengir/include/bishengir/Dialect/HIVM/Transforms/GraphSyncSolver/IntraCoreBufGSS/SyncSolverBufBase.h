//===--------- SyncSolverBufBase.h ---- Buffer Sync Solver ----------------===//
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
#ifndef BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_INTRACOREBUFGSS_SYNCSOLVERBUFBASE_H
#define BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_INTRACOREBUFGSS_SYNCSOLVERBUFBASE_H

#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolver.h"

#include "llvm/ADT/SmallVector.h"
#include <memory>

namespace mlir::hivm::syncsolver {

class SyncSolverBufBase : public SyncSolverV1 {
public:
  using SyncSolverV1::SyncSolverV1;

  virtual void solveBuf() = 0;

  // Fold compatible generated GET/RLS brackets in the solved sync maps.
  void mergeBufferBrackets(SyncBeforeAfterMap &syncMaps);

protected:
  void reset(bool resetEventIdRanOutOpts) override;

  // Attach a node for IDs already allocated from the buffer bank.
  void assignBufferIds(ConflictPair &pair,
                       const llvm::SmallVector<int64_t> &ids);

private:
  llvm::SmallVector<std::unique_ptr<EventIdNode>> bufferIdNodes;
};

BufSolverVersion parseBufSolverVersion(llvm::StringRef value);

// Select the buffer solver used by both the production and tester passes.
std::unique_ptr<SyncSolverBufBase>
createBufSyncSolver(std::unique_ptr<IRTranslator> irTranslator);

std::unique_ptr<SyncSolverBufBase>
createBufSyncSolverV1(std::unique_ptr<IRTranslator> irTranslator);

std::unique_ptr<SyncSolverBufBase>
createBufSyncSolverV2(std::unique_ptr<IRTranslator> irTranslator);

} // namespace mlir::hivm::syncsolver

#endif // BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_INTRACOREBUFGSS_SYNCSOLVERBUFBASE_H
