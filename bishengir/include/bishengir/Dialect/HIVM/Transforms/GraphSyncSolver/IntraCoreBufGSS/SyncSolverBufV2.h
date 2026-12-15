//===--------- SyncSolverBufV2.h ---- Buffer Sync Solver
//--------------------===//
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
#ifndef BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_INTRACOREBUFGSS_SYNCSOLVERBUFV2_H
#define BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_INTRACOREBUFGSS_SYNCSOLVERBUFV2_H

#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/IntraCoreBufGSS/SyncSolverBufBase.h"

namespace mlir::hivm::syncsolver {

class SyncSolverBufV2 : public SyncSolverBufBase {
public:
  using SyncSolverBufBase::SyncSolverBufBase;

  void solveBuf() override;

private:
  bool needsEventProtocol(RWOperation *rwOp) const;

  ConflictPair *tryHandleBufferConflict(Occurrence *occ1, Occurrence *occ2,
                                        CorePipeInfo corePipeSrc,
                                        CorePipeInfo corePipeDst,
                                        const EventIdInfo &eventIdInfo,
                                        const SetWaitPairInfo &setWaitPairInfo,
                                        bool isUseless) override;
};

} // namespace mlir::hivm::syncsolver

#endif // BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_INTRACOREBUFGSS_SYNCSOLVERBUFV2_H
