//===--------- SyncSolverBufBase.cpp ---- Buffer Sync Solver ------------===//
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

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"
#include <array>

using namespace mlir;
using namespace hivm::syncsolver;

BufSolverVersion
mlir::hivm::syncsolver::parseBufSolverVersion(llvm::StringRef value) {
  if (value.equals_insensitive("v1"))
    return BufSolverVersion::V1;
  if (value.equals_insensitive("v2"))
    return BufSolverVersion::V2;
  llvm::report_fatal_error("unknown buffer solver version '" + value + "'");
}

std::unique_ptr<SyncSolverBufBase> mlir::hivm::syncsolver::createBufSyncSolver(
    std::unique_ptr<IRTranslator> irTranslator) {
  switch (irTranslator->options.bufSolverVersion) {
  case BufSolverVersion::V1:
    return createBufSyncSolverV1(std::move(irTranslator));
  case BufSolverVersion::V2:
    return createBufSyncSolverV2(std::move(irTranslator));
  }
  llvm::report_fatal_error("unsupported buffer solver version");
}

void SyncSolverBufBase::reset(bool resetEventIdRanOutOpts) {
  SyncSolverV1::reset(resetEventIdRanOutOpts);
  bufferIdNodes.clear();
}

void SyncSolverBufBase::assignBufferIds(ConflictPair &pair,
                                        const llvm::SmallVector<int64_t> &ids) {
  auto node = std::make_unique<EventIdNode>(
      &pair, pair.eventIdInfo.getEventIdNum(), /*reversePriority=*/false);
  node->setEventIds(ids);
  pair.eventIdNode = node.get();
  bufferIdNodes.push_back(std::move(node));
}

// Only complete brackets on one straight-line path can be joined. Both
// endpoints must select the same ID on every visit to that path.
static void findRedundantEndpoints(Scope *scope, const SyncBeforeAfterMap &maps,
                                   bool hasMlir,
                                   llvm::DenseSet<SyncOp *> &redundant) {
  // A release can complete GET A, RLS A, GET B, RLS B. Track the last
  // three endpoints per physical ID so disjoint streams can interleave.
  llvm::DenseMap<int64_t, std::array<BufSyncOp *, 3>> history;
  auto visit = [&](const SyncMap &map, OperationBase *anchor) {
    auto it = map.find(anchor);
    if (it == map.end())
      return;
    for (const auto &sync : it->second) {
      auto *op = dyn_cast<BufSyncOp>(sync.get());
      if (!op)
        continue;
      auto prior = history.lookup(op->bufIds.front());
      if (isa<RlsBufOpNode>(op) && isa_and_present<GetBufOpNode>(prior[0]) &&
          isa_and_present<RlsBufOpNode>(prior[1]) &&
          isa_and_present<GetBufOpNode>(prior[2]) &&
          llvm::all_of(
              prior,
              [&](BufSyncOp *p) { return p->hasSameBufferStream(*op); }) &&
          llvm::all_of(op->bufIds, [&](int64_t id) {
            return history.lookup(id) == prior;
          })) {
        redundant.insert(prior[1]);
        redundant.insert(prior[2]);
      }
      for (int64_t id : op->bufIds) {
        auto &last = history[id];
        last = {last[1], last[2], op};
      }
    }
  };

  Operation *previous = nullptr;
  for (const auto &child : scope->body) {
    auto *anchor = child.get();
    auto *op = anchor->op;
    if (!isa<RWOperation>(anchor) ||
        (hasMlir &&
         (!op || op->getNumRegions() ||
          isa<hivm::CustomOp, hivm::CustomMacroOp, func::CallOp>(op)))) {
      history.clear();
      previous = nullptr;
      if (auto *nested = dyn_cast<Scope>(anchor))
        findRedundantEndpoints(nested, maps, hasMlir, redundant);
      continue;
    }
    // The translator can omit authored synchronization and entire regions.
    // Never carry a bracket across a gap between its original MLIR anchors.
    if (previous && previous->getNextNode() != op)
      history.clear();
    visit(maps.first, anchor);
    visit(maps.second, anchor);
    previous = op;
  }
}

void SyncSolverBufBase::mergeBufferBrackets(SyncBeforeAfterMap &syncMaps) {
  llvm::DenseSet<SyncOp *> redundant;
  findRedundantEndpoints(cast<Scope>(funcIr.get()), syncMaps, bool(funcOp),
                         redundant);
  for (SyncMap *map : {&syncMaps.first, &syncMaps.second})
    for (auto &entry : *map)
      llvm::erase_if(entry.second, [&](const auto &op) {
        return redundant.contains(op.get());
      });
}
