//===--------- SyncSolver.cpp ------- Graph Sync Solver -------------------===//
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

#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/CustomMacroSync.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/MemInfo.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolver.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverIR.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/Utility.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <tuple>
#include <utility>

#define DEBUG_TYPE "hivm-gss-solver"

using namespace mlir;
using namespace hivm::syncsolver;

SyncSolverVersion
mlir::hivm::syncsolver::parseSyncSolverVersion(llvm::StringRef value) {
  if (value.empty() || value.equals_insensitive("v1")) {
    return SyncSolverVersion::V1;
  }
  if (value.equals_insensitive("v2")) {
    return SyncSolverVersion::V2;
  }
  llvm_unreachable("unknown SyncSolver version");
}

std::unique_ptr<SyncSolverBase> mlir::hivm::syncsolver::createSolver(
    std::unique_ptr<IRTranslator> irTranslator) {
  switch (irTranslator->options.solverVersion) {
  case SyncSolverVersion::V1:
    return std::make_unique<SyncSolverV1>(std::move(irTranslator));
  case SyncSolverVersion::V2:
    return std::make_unique<SyncSolverV2>(std::move(irTranslator));
  }
  llvm_unreachable("unsupported SyncSolver version");
}

LogicalResult SyncSolverBase::preparePoolSlotSync() {
  poolSlotSyncFailed = false;
  poolSlotReservedEventIds.clear();
  if (!options.enablePoolSlotSync || !funcOp)
    return success();

  // Avoid the user's pre-existing static MTE2/MTE1 events so slot events
  // do not overwrite their sync points.
  WalkResult walkResult = funcOp->walk([&](Operation *op) -> WalkResult {
    if (!isa<hivm::SetFlagOp, hivm::WaitFlagOp>(op))
      return WalkResult::advance();
    auto srcAttr = op->getAttrOfType<hivm::PipeAttr>("set_pipe");
    auto dstAttr = op->getAttrOfType<hivm::PipeAttr>("wait_pipe");
    if (!srcAttr || !dstAttr)
      return WalkResult::advance();
    hivm::PIPE src = srcAttr.getPipe();
    hivm::PIPE dst = dstAttr.getPipe();
    if (!((src == hivm::PIPE::PIPE_MTE2 && dst == hivm::PIPE::PIPE_MTE1) ||
          (src == hivm::PIPE::PIPE_MTE1 && dst == hivm::PIPE::PIPE_MTE2)))
      return WalkResult::advance();

    auto event = op->getAttrOfType<hivm::EventAttr>("static_event_id");
    if (!event) {
      op->emitError("pool-slot GSS cannot reserve a dynamic MTE2/MTE1 event");
      poolSlotSyncFailed = true;
      return WalkResult::interrupt();
    }
    auto &ids = poolSlotReservedEventIds[{src, dst}];
    int64_t id = static_cast<int64_t>(event.getEvent());
    if (!llvm::is_contained(ids, id))
      ids.push_back(id);
    return WalkResult::advance();
  });
  return failure(walkResult.wasInterrupted());
}

void SyncSolverBase::reset(bool resetEventIdRanOutOpts) {
  if (resetEventIdRanOutOpts) {
    reusePairs.clear();
    disabledMultiEventIdPairs.clear();
    backwardSyncEventsAfterMerge.clear();
    moveBackwardSyncPairsToOutmostLoop = false;
    dontMoveBackwardSyncPairsToOutmostLoop = false;
    enableSaveCVPreloadingEventIdsOpt = false;
  }
  syncedPairs.clear();
  chosenConflictedPairs.clear();
  erasedChosenConflictedPairs.clear();
  erasedPersistentChosenConflictedPairs.clear();
  scopeOccChosenConflicts.clear();
  scopeOccPairChosenConflicts.clear();
  tempInsertedConflictPairs.clear();
  backwardSyncEvents.clear();
  replacedWithReusableSyncedPairs.clear();
  reusedPairs.clear();
  barrierAllPairs.clear();
  insertedBarrierAllBefore.clear();
  eventIdSolver.clear();
  resetUnitFlag();
  customMacroSync.applyReservedEventIds(
      [&](hivm::PIPE pipeSrc,
          hivm::PIPE pipeDst) -> std::unique_ptr<EventIdSolver> & {
        return getEventIdSolverRef(pipeSrc, pipeDst);
      });
  poolSlotEventIdNodes.clear();
  poolSlotSyncedPairs.clear();
  for (const auto &[pipes, ids] : poolSlotReservedEventIds)
    for (int64_t id : ids)
      getEventIdSolverRef(std::get<0>(pipes), std::get<1>(pipes))
          ->reserveEventId(id);
}

void SyncSolverBase::resetUnitFlag() {
  for (auto *rwOp : unitFlagFeaturedOps) {
    rwOp->mergedUnitFlagInfo.reset();
    for (auto *occ : opAllOccurrences[rwOp]) {
      occ->unitFlagInfo.reset();
    }
  }
}

bool SyncSolverBase::isBackwardSync(Occurrence *occ1, Occurrence *occ2) {
  if (occ1->op->preOrderIndex >= occ2->op->preOrderIndex) {
    return true;
  }
  assert(occ1 != nullptr && occ2 != nullptr);
  assert(occ1->op != nullptr && occ2->op != nullptr);
  auto [parOcc1, parOcc2] = Occurrence::getLCAPair(occ1, occ2);
  auto [parOp1, parOp2] = OperationBase::getLCAPair(occ1->op, occ2->op);
  return parOcc1->parentOcc->op != parOp1->parentOp;
}

Occurrence *SyncSolverBase::tryGetBeforePlaceHolderOcc(Occurrence *occ) {
  assert(occ != nullptr);
  assert(llvm::isa_and_present<Scope>(occ->op));
  int index = occ->syncIrIndex - 1;
  Occurrence *placeHolderOcc = nullptr;
  if (0 <= index && index < static_cast<int>(syncIr.size())) {
    placeHolderOcc = syncIr[index].get();
    auto *placeHolderOp =
        llvm::dyn_cast_or_null<PlaceHolder>(placeHolderOcc->op);
    if (placeHolderOp == nullptr || placeHolderOp->beforeOp != occ->op)
      placeHolderOcc = nullptr;
  }
  assert(placeHolderOcc != nullptr || !llvm::isa_and_present<Loop>(occ->op));
  return placeHolderOcc;
}

Occurrence *SyncSolverBase::tryGetAfterPlaceHolderOcc(Occurrence *occ) {
  assert(occ != nullptr);
  assert(llvm::isa_and_present<Scope>(occ->op));
  int index = occ->syncIrEndIndex;
  Occurrence *placeHolderOcc = nullptr;
  if (0 <= index && index < static_cast<int>(syncIr.size())) {
    placeHolderOcc = syncIr[index].get();
    auto *placeHolderOp =
        llvm::dyn_cast_or_null<PlaceHolder>(placeHolderOcc->op);
    if (placeHolderOp == nullptr || placeHolderOp->afterOp != occ->op)
      placeHolderOcc = nullptr;
  }
  assert(placeHolderOcc != nullptr || !llvm::isa_and_present<Loop>(occ->op));
  return placeHolderOcc;
}

Occurrence *SyncSolverBase::getScopeBeginPlaceHolderOcc(Occurrence *occ) {
  assert(occ != nullptr);
  assert(llvm::isa_and_present<Scope>(occ->op));
  int index = occ->syncIrIndex + 1;
  assert(0 <= index && index < static_cast<int>(syncIr.size()));
  auto *placeHolderOcc = syncIr[index].get();
#ifndef NDEBUG
  auto *placeHolderOp = llvm::dyn_cast<PlaceHolder>(placeHolderOcc->op);
  assert(placeHolderOp != nullptr);
  assert(placeHolderOp->scopeBegin == occ->op);
#endif
  return placeHolderOcc;
}

Occurrence *SyncSolverBase::getScopeEndPlaceHolderOcc(Occurrence *occ) {
  assert(occ != nullptr);
  assert(llvm::isa_and_present<Scope>(occ->op));
  int index = occ->syncIrEndIndex - 1;
  assert(0 <= index && index < static_cast<int>(syncIr.size()));
  auto *placeHolderOcc = syncIr[index].get();
#ifndef NDEBUG
  auto *placeHolderOp = llvm::dyn_cast<PlaceHolder>(placeHolderOcc->op);
  assert(placeHolderOp != nullptr);
  assert(placeHolderOp->scopeEnd == occ->op);
#endif
  return placeHolderOcc;
}

Occurrence *SyncSolverBase::getSiblingBranchOcc(Occurrence *ifOcc,
                                                Occurrence *occ, bool isSet) {
  assert(ifOcc != nullptr && occ != nullptr);
  auto *condition = cast<Condition>(ifOcc->op);
  if (!condition->hasFalseScope())
    return nullptr;

  for (auto *branchOcc : ifOcc->childOccs) {
    if (branchOcc->op != condition->getTrueScope() &&
        branchOcc->op != condition->getFalseScope()) {
      continue;
    }
    if (branchOcc->isProperAncestor(occ))
      continue;
    return isSet ? getScopeEndPlaceHolderOcc(branchOcc)
                 : getScopeBeginPlaceHolderOcc(branchOcc);
  }
  return nullptr;
}

llvm::SmallVector<SyncSolverBase::ExtraConflictOccPair, 5>
SyncSolverBase::buildSiblingIfExtraConflictOccs(
    const SetWaitPairInfo &setWaitPairInfo, ConflictPair &conflictPair,
    Occurrence *setOcc, Occurrence *waitOcc) {
  assert(setWaitPairInfo.setWaitInside);
  auto collectBranchOccs = [&](Occurrence *occ, Occurrence *ifOcc, bool isSet) {
    llvm::SmallVector<Occurrence *, 2> branchOccs{occ};
    if (ifOcc != nullptr) {
      if (auto *mirrorOcc = getSiblingBranchOcc(ifOcc, occ, isSet))
        branchOccs.push_back(mirrorOcc);
    }
    return branchOccs;
  };

  auto setOccs =
      collectBranchOccs(setOcc, setWaitPairInfo.setIfOcc, /*isSet=*/true);
  auto waitOccs =
      collectBranchOccs(waitOcc, setWaitPairInfo.waitIfOcc, /*isSet=*/false);
  conflictPair.mirrorSetIfOcc = setOccs.size() > 1 ? setOccs.back() : nullptr;
  conflictPair.mirrorWaitIfOcc =
      waitOccs.size() > 1 ? waitOccs.back() : nullptr;

  llvm::SmallVector<ExtraConflictOccPair, 5> extraOccPairs;
  for (auto *extraSetOcc : setOccs)
    for (auto *extraWaitOcc : waitOccs)
      extraOccPairs.push_back({extraSetOcc, extraWaitOcc,
                               extraSetOcc->parentOcc, extraWaitOcc->parentOcc,
                               setWaitPairInfo.isCVPreloading});

  if (!setWaitPairInfo.isCVPreloading) {
    auto *setParentOcc = setWaitPairInfo.setIfOcc != nullptr
                             ? setWaitPairInfo.setIfOcc->parentOcc
                             : setOcc->parentOcc;
    auto *waitParentOcc = setWaitPairInfo.waitIfOcc != nullptr
                              ? setWaitPairInfo.waitIfOcc->parentOcc
                              : waitOcc->parentOcc;
    assert(setParentOcc != nullptr && waitParentOcc != nullptr);
    extraOccPairs.push_back(
        {setOcc, waitOcc, setParentOcc, waitParentOcc, /*couldNotRun=*/false});
  }
  return extraOccPairs;
}

std::pair<Occurrence *, Occurrence *>
SyncSolverBase::getSetWaitLCAPairOcc(Occurrence *occ1, Occurrence *occ2) {
  assert(occ1 != nullptr && occ2 != nullptr);

  auto [grandParOcc1, grandParOcc2] = Occurrence::getLCAPair(occ1, occ2);
  assert(grandParOcc1 != nullptr && grandParOcc2 != nullptr);
  assert(grandParOcc1->parentOcc != nullptr &&
         grandParOcc2->parentOcc != nullptr);

  auto [parOp1, parOp2] = OperationBase::getLCAPair(occ1->op, occ2->op);
  assert(parOp1 != nullptr && parOp2 != nullptr);
  assert(parOp1->parentOp != nullptr && parOp2->parentOp != nullptr);
  assert(parOp1->parentOp == parOp2->parentOp);

  auto *parOcc1 = occ1->getParentWithOp(parOp1->parentOp);
  auto *parOcc2 = occ2->getParentWithOp(parOp2->parentOp);
  assert(parOcc1 != nullptr && parOcc2 != nullptr);
  assert(parOcc1 != occ1 && parOcc2 != occ2);

  auto *setOcc = occ1->getNthParent(occ1->depth - parOcc1->depth - 1);
  auto *waitOcc = occ2->getNthParent(occ2->depth - parOcc2->depth - 1);
  assert(setOcc != nullptr && waitOcc != nullptr);
  assert(parOcc1->isProperAncestor(setOcc));
  assert(parOcc2->isProperAncestor(waitOcc));

  auto *parLoop = Occurrence::getParentloop(setOcc);
  while (parLoop != nullptr && grandParOcc1->isProperAncestor(parLoop)) {
    setOcc = parLoop;
    waitOcc = Occurrence::getParentloop(waitOcc);
    parLoop = Occurrence::getParentloop(setOcc);
  }
  return std::make_pair(setOcc, waitOcc);
}

bool SyncSolverBase::isFirstIterOcc(Occurrence *occ, Occurrence *loopOcc) {
  for (auto *scopeOcc : loopOcc->getLoopFirstIterOccs()) {
    if (scopeOcc->isAncestor(occ)) {
      return true;
    }
  }
  return false;
}

bool SyncSolverBase::isLastIterOcc(Occurrence *occ, Occurrence *loopOcc) {
  for (auto *scopeOcc : loopOcc->getLoopSecondIterOccs()) {
    if (scopeOcc->isAncestor(occ)) {
      return true;
    }
  }
  return false;
}

// Map a child index of `fromOcc` onto `toOcc`, another occurrence of the same
// op.
static size_t getCounterpartChildIndex(Occurrence *fromOcc, Occurrence *toOcc,
                                       size_t index, bool lastIter) {
  // Scope / Condition: both sides have the same children.
  auto *loopOp = dyn_cast<Loop>(fromOcc->op);
  if (loopOp == nullptr) {
    assert(fromOcc->childOccs.size() == toOcc->childOccs.size());
    return index;
  }

  // Loop: children are the body regions, copied once or twice.
  size_t bodyNum = loopOp->body.size();
  size_t regionIndex = index % bodyNum;

  // Linearized loop: the single body copy.
  if (toOcc->loopSplitIndex == -1) {
    assert(toOcc->childOccs.size() == bodyNum);
    return regionIndex;
  }

  // Split loop: the first or the last body copy.
  assert(toOcc->childOccs.size() == 2 * bodyNum);
  return lastIter ? bodyNum + regionIndex : regionIndex;
}

// Find the occurrence of `occ`'s op under `toLoopOcc`, given `occ` under
// `fromLoopOcc`, two occurrences of one loop. Descends through the first or
// the last body copy of every split loop on the way.
static Occurrence *getCounterpartOcc(Occurrence *occ, Occurrence *fromLoopOcc,
                                     Occurrence *toLoopOcc, bool lastIter) {
  assert(fromLoopOcc->isAncestor(occ));
  assert(fromLoopOcc->op == toLoopOcc->op);
  Occurrence *fromOcc = fromLoopOcc;
  Occurrence *toOcc = toLoopOcc;
  while (fromOcc != occ) {
    [[maybe_unused]] bool found = false;
    for (auto [index, childOcc] : llvm::enumerate(fromOcc->childOccs)) {
      if (childOcc->isAncestor(occ)) {
        found = true;
        toOcc = toOcc->childOccs[getCounterpartChildIndex(fromOcc, toOcc, index,
                                                          lastIter)];
        fromOcc = childOcc;
        assert(fromOcc->op == toOcc->op);
        break;
      }
    }
    assert(found);
  }
  return toOcc;
}

Occurrence *SyncSolverBase::getFirstIterOcc(Occurrence *occ,
                                            Occurrence *loopOcc) {
  return getCounterpartOcc(occ, loopOcc, loopOcc, /*lastIter=*/false);
}

Occurrence *SyncSolverBase::getLastIterOcc(Occurrence *occ,
                                           Occurrence *loopOcc) {
  return getCounterpartOcc(occ, loopOcc, loopOcc, /*lastIter=*/true);
}

std::pair<CorePipeInfo, CorePipeInfo>
SyncSolverBase::getFixedCorePipeInfoPair(CorePipeInfo corePipeSrc,
                                         CorePipeInfo corePipeDst) {
  if (options.isCrossCoreMode()) {
    assert(corePipeSrc.coreType != corePipeDst.coreType);
    if (corePipeSrc.coreType == TCoreType::CUBE_AND_VECTOR) {
      corePipeSrc.coreType = getOppositeCoreType(corePipeDst.coreType);
    }
    assert(corePipeSrc.coreType == hivm::TCoreType::VECTOR ||
           corePipeSrc.coreType == hivm::TCoreType::CUBE);
    if (corePipeDst.coreType == TCoreType::CUBE_AND_VECTOR) {
      corePipeDst.coreType = getOppositeCoreType(corePipeSrc.coreType);
    }
    assert(corePipeDst.coreType == hivm::TCoreType::VECTOR ||
           corePipeDst.coreType == hivm::TCoreType::CUBE);
    if (options.alwaysUsePipeSAsWaitingPipe) {
      corePipeDst.pipe = hivm::PIPE::PIPE_S;
    }
  }
  return std::make_pair(corePipeSrc, corePipeDst);
}

bool SyncSolverBase::checkSkipIntraCorePair(hivm::PIPE pipeSrc,
                                            hivm::PIPE pipeDst) {
  if (!options.isIntraCoreMode()) {
    return false;
  }
  if (pipeSrc == pipeDst) {
    if (pipeSrc == hivm::PIPE::PIPE_S) {
      return true;
    }
    if (options.isRegBasedArch) {
      if (pipeSrc == hivm::PIPE::PIPE_V) {
        return true;
      }
    }
  }
  return false;
}

bool SyncSolverBase::checkSkipCrossCorePair(hivm::TCoreType coreTypeSrc,
                                            hivm::TCoreType coreTypeDst) {
  if (!options.isCrossCoreMode()) {
    return false;
  }
  assert(coreTypeSrc != hivm::TCoreType::CUBE_OR_VECTOR);
  assert(coreTypeDst != hivm::TCoreType::CUBE_OR_VECTOR);
  if (coreTypeSrc == coreTypeDst) {
    return true;
  }
  if (coreTypeSrc == hivm::TCoreType::CUBE_AND_VECTOR) {
    return true;
  }
  return false;
}

bool SyncSolverBase::checkSkipCrossCorePair(Occurrence *occ1,
                                            Occurrence *occ2) {
  if (!options.isCrossCoreMode()) {
    return false;
  }
  auto *rwOp1 = llvm::dyn_cast<RWOperation>(occ1->op);
  auto *rwOp2 = llvm::dyn_cast<RWOperation>(occ2->op);
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  return checkSkipCrossCorePair(rwOp1->coreType, rwOp2->coreType);
}

Loop *SyncSolverBase::getBackwardLCALoop(Occurrence *occ1, Occurrence *occ2) {
  if (!isBackwardSync(occ1, occ2)) {
    return nullptr;
  }
  auto [parOcc1, parOcc2] = Occurrence::getLCAPair(occ1, occ2);
  assert(parOcc1 != nullptr && parOcc2 != nullptr);
  auto *parentLCALoopOcc = Occurrence::getParentloop(parOcc1);
  assert(parentLCALoopOcc != nullptr);
  return llvm::cast<Loop>(parentLCALoopOcc->op);
}

bool SyncSolverBase::checkSkipParallelLoop(Occurrence *occ1, Occurrence *occ2) {
  auto *parentLCALoopOp = getBackwardLCALoop(occ1, occ2);
  return parentLCALoopOp != nullptr && parentLCALoopOp->isParallel;
}

bool SyncSolverBase::checkSkipAutoBlockifyDMAPair(Occurrence *occ1,
                                                  Occurrence *occ2) {
  // Two different ops may still write the same GM.
  auto *rwOp = llvm::dyn_cast<RWOperation>(occ1->op);
  if (rwOp == nullptr || occ1->op != occ2->op || !rwOp->isAutoBlockifyDMA) {
    return false;
  }
  auto *parentLCALoopOp = getBackwardLCALoop(occ1, occ2);
  if (parentLCALoopOp == nullptr || !parentLCALoopOp->isAutoBlockifyLoop) {
    return false;
  }
  // Only the block-indexed GM write is disjoint across iterations, so every
  // conflict has to be between GM writes, that is a kernel argument that the
  // op writes.
  auto memConflicts = getMemInfoConflict(rwOp, rwOp);
  auto writeMemInfos = llvm::make_pointer_range(rwOp->writeMemInfo);
  auto isGMWrite = [&](const MemInfo *memInfo) {
    return memInfo->funcArgInfo.has_value() &&
           llvm::is_contained(writeMemInfos, memInfo);
  };
  return !memConflicts.empty() &&
         llvm::all_of(memConflicts, [&](const auto &memConflict) {
           return isGMWrite(memConflict.first) && isGMWrite(memConflict.second);
         });
}

// Check whether occurrences belong to impossible (if-else) pairing.
bool SyncSolverBase::checkImpossibleOccPair(Occurrence *occ1,
                                            Occurrence *occ2) {
  assert(occ1 != nullptr && occ2 != nullptr);
  if (occ1->op == occ2->op) {
    return false;
  }
  auto [parOcc1, parOcc2] = Occurrence::getLCAPair(occ1, occ2);
  assert(parOcc1 != nullptr && parOcc2 != nullptr);
  bool isIfElseSituation =
      parOcc1->parentOcc != nullptr &&
      parOcc1->parentOcc == parOcc2->parentOcc &&
      llvm::isa_and_present<Condition>(parOcc1->parentOcc->op);
  return isIfElseSituation;
}

// Detect whether occ1 and occ2 have already been covered by an earlier sync.
bool SyncSolverBase::checkAlreadySynced(Occurrence *occ1, Occurrence *occ2) {
  assert(occ1 != nullptr && occ2 != nullptr);
  assert(occ1->op != nullptr && occ2->op != nullptr);

  auto [parOcc1, parOcc2] = Occurrence::getLCAPair(occ1, occ2);
  assert(parOcc1 != nullptr && parOcc2 != nullptr);
  assert(parOcc1->parentOcc != nullptr && parOcc2->parentOcc != nullptr);

  auto [parOp1, parOp2] = OperationBase::getLCAPair(occ1->op, occ2->op);
  assert(parOp1 != nullptr && parOp2 != nullptr);
  assert(parOp1->parentOp != nullptr && parOp2->parentOp != nullptr);

  auto *parentLoop = OperationBase::getParentloop(parOcc1->op);
  auto *curLoop = OperationBase::getParentloop(parOp1);
  if (parentLoop == nullptr || parentLoop == curLoop) {
    return false;
  }

  assert(curLoop != nullptr);
  assert(parentLoop->isProperAncestor(curLoop));
  while (curLoop != parentLoop) {
    if (!llvm::cast<Loop>(curLoop)->isParallel) {
      return true;
    }
    curLoop = OperationBase::getParentloop(curLoop);
    assert(curLoop != nullptr);
  }
  return false;
}

bool SyncSolverBase::checkAlreadySyncedWithUnitFlag(Occurrence *occ1,
                                                    Occurrence *occ2) {
  assert(occ1 != nullptr && occ2 != nullptr);
  if (!options.enableUnitFlagFeature) {
    return false;
  }
  if (!occ1->hasUnitFlagFeat || !occ2->hasUnitFlagFeat) {
    return false;
  }
  llvm::DenseSet<Occurrence *> visited;
  DEBUG_WITH_TYPE("gss-sync-solver-check-unit-flag", {
    llvm::dbgs() << "unit-flag-step: " << occ1->syncIrIndex << ' '
                 << occ1->op->str(0, false) << "\n";
  });
  Occurrence *curOcc = occ1->unitFlagInfo.linkedElementAsSet;
  while (curOcc != nullptr) {
    DEBUG_WITH_TYPE("gss-sync-solver-check-unit-flag", {
      llvm::dbgs() << "unit-flag-step: " << curOcc->syncIrIndex << ' '
                   << curOcc->op->str(0, false) << "\n";
    });
    auto [it, isInserted] = visited.insert(curOcc);
    if (!isInserted) {
      break;
    }
    if (curOcc == occ2) {
      return true;
    }
    curOcc = curOcc->unitFlagInfo.linkedElementAsSet;
  }
  return false;
}

bool SyncSolverBase::checkIntraCoreIntersect(ConflictPair *conflictPair1,
                                             ConflictPair *conflictPair2) {
  if (conflictPair1->setCorePipeInfo != conflictPair2->setCorePipeInfo ||
      conflictPair1->waitCorePipeInfo != conflictPair2->waitCorePipeInfo) {
    return false;
  }
  return conflictPair1->endIndex >= conflictPair2->startIndex &&
         conflictPair2->endIndex >= conflictPair1->startIndex;
}

bool SyncSolverBase::checkIntersect(ConflictPair *conflictPair1,
                                    ConflictPair *conflictPair2) {
  assert(conflictPair1 != nullptr && conflictPair2 != nullptr);
  if (conflictPair1 == conflictPair2) {
    return false;
  }
  if (conflictPair1->isBarrier() || conflictPair2->isBarrier()) {
    return false;
  }
  if (conflictPair1->dontCheckForConflict ||
      conflictPair2->dontCheckForConflict) {
    return false;
  }
  if (options.isIntraCoreMode()) {
    return checkIntraCoreIntersect(conflictPair1, conflictPair2);
  } else if (options.isCrossCoreMode()) {
    return checkCrossCoreIntersect(conflictPair1, conflictPair2);
  }
  return false;
}

bool SyncSolverBase::skipMMad1DecomposedLoopOpt(Occurrence *occ1,
                                                Occurrence *occ2) {
  auto *parentLoopOp1 = OperationBase::getParentloop(occ1->op);
  auto *parentLoopOp2 = OperationBase::getParentloop(occ2->op);
  if (parentLoopOp1 != nullptr && parentLoopOp2 != nullptr) {
    if (parentLoopOp1 != parentLoopOp2) {
      // Skip pairs where both occurrences belong to different decomposed Mmad
      // inner loops — same type (MmadL1↔MmadL1, MmadMxL1↔MmadMxL1) or
      // cross-type (MmadL1↔MmadMxL1).  Dependencies between different
      // MmadL1Op/MmadMxL1Op are already covered by M→MTE1 sync.
      auto isMmadDecomposedLoop = [](OperationBase *op) -> bool {
        return isa<MmadL1LoopOp, MmadMxL1LoopOp>(op);
      };
      if (isMmadDecomposedLoop(parentLoopOp1) &&
          isMmadDecomposedLoop(parentLoopOp2)) {
        return true;
      }
    }
  }
  return false;
}

std::optional<UnitFlagInfo>
SyncSolverBase::checkUnitFlagPatterns(Occurrence *occ1, Occurrence *occ2) {
  if (!options.enableUnitFlagFeature) {
    return {};
  }
  assert(occ1 != nullptr && occ1->op != nullptr);
  assert(occ2 != nullptr && occ2->op != nullptr);
  auto *rwOp1 = llvm::dyn_cast<RWOperation>(occ1->op);
  auto *rwOp2 = llvm::dyn_cast<RWOperation>(occ2->op);
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  if (!rwOp1->hasUnitFlagFeat || !rwOp2->hasUnitFlagFeat) {
    return {};
  }
  if (!occ1->unitFlagInfo.disabledAsSet() ||
      !occ2->unitFlagInfo.disabledAsWait()) {
    return {};
  }
  if (checkMemoryConflictBetweenOccExclusive(occ1, occ2, [](RWOperation *rwOp) {
        return isa_and_present<hivm::MmadL1Op, hivm::BatchMmadL1Op,
                               hivm::FixpipeOp>(rwOp->op);
      })) {
    return {};
  }
  scf::ForOp backwardSyncLoop;
  if (isBackwardSync(occ1, occ2)) {
    auto [parOcc1, parOcc2] = Occurrence::getLCAPair(occ1, occ2);
    assert(parOcc1 != nullptr && parOcc2 != nullptr);
    auto *parentLCALoopOcc = Occurrence::getParentloop(parOcc1);
    assert(parentLCALoopOcc != nullptr);
    assert(rwOp1->op != nullptr && rwOp2->op != nullptr);
    if (!(backwardSyncLoop =
              llvm::dyn_cast<scf::ForOp>(parentLCALoopOcc->op->op))) {
      return {};
    }
    if (rwOp1->op->getParentOp() != parentLCALoopOcc->op->op ||
        rwOp2->op->getParentOp() != parentLCALoopOcc->op->op) {
      return {};
    }
  } else {
    // For forward sync: reject UF when both ops are inside the same ForOp
    // but not direct children (e.g. ForOp{If{M,F}}). The backward sync
    // cross-iteration pairs would still require SetWait, which conflicts
    // with the invisibility of UF edges in the graph search.
    auto loop1 = rwOp1->op->getParentOfType<scf::ForOp>();
    auto loop2 = rwOp2->op->getParentOfType<scf::ForOp>();
    if (loop1 && loop1 == loop2) {
      if (rwOp1->op->getParentOp() != loop1 ||
          rwOp2->op->getParentOp() != loop1) {
        return {};
      }
    }
  }
  if (auto unitFlagInfo = checkUnitFlagSameBlockPattern(
          occ1->op->op, occ2->op->op, rwOp1->mergedUnitFlagInfo,
          rwOp2->mergedUnitFlagInfo, backwardSyncLoop)) {
    return std::optional<UnitFlagInfo>(unitFlagInfo);
  }
  if (auto unitFlagInfo = checkUnitFlagOpLoopOpPattern(
          occ1->op->op, occ2->op->op, rwOp1->mergedUnitFlagInfo,
          rwOp2->mergedUnitFlagInfo, backwardSyncLoop)) {
    return std::optional<UnitFlagInfo>(unitFlagInfo);
  }
  return {};
}

// Different dynamic allocations may reuse the same UB pool slots. Pool
// alloc/release reclaim entries in AIV0 feedback order and enqueue FIX waits
// for both AIVs' V-to-FIX completion notifications before recycling slots/IDs.
// These notifications follow the consumers' last buffer accesses; feedback
// alone does not imply completion. Subsequent FIX writes follow the enqueued
// waits on PIPE_FIX, so the pool protocol orders writes to recycled slots.
// Skip only pairs whose entire conflict set consists of these destination
// WAWs; FIX source accesses and other memory still require normal analysis.
bool SyncSolverBase::checkSkipPoolManagedFixPair(Occurrence *occ1,
                                                 Occurrence *occ2) {
  if (!options.isIntraCoreMode())
    return false;
  auto *rwOp1 = dyn_cast<RWOperation>(occ1->op);
  auto *rwOp2 = dyn_cast<RWOperation>(occ2->op);
  if (!rwOp1 || !rwOp2 || !isa_and_present<hivm::FixpipeOp>(rwOp1->op) ||
      !isa_and_present<hivm::FixpipeOp>(rwOp2->op))
    return false;
  auto conflicts = getMemInfoConflict(rwOp1, rwOp2);
  auto writes1 = llvm::make_pointer_range(rwOp1->writeMemInfo);
  auto writes2 = llvm::make_pointer_range(rwOp2->writeMemInfo);
  return !conflicts.empty() && llvm::all_of(conflicts, [&](const auto &pair) {
    const MemInfo *first = pair.first;
    const MemInfo *second = pair.second;
    if (!llvm::is_contained(writes1, first) ||
        !llvm::is_contained(writes2, second) || !first->poolInfo ||
        !second->poolInfo)
      return false;
    auto alloc1 =
        first->poolInfo->address.getDefiningOp<hivm::TcbPoolAllocOp>();
    auto alloc2 =
        second->poolInfo->address.getDefiningOp<hivm::TcbPoolAllocOp>();
    if (!alloc1 || !alloc2 || alloc1.getPool() != alloc2.getPool() ||
        alloc1.getMetadata() != alloc2.getMetadata())
      return false;
    if (alloc1 != alloc2)
      return true;
    // Two writes using the same allocation are not ordered by reclamation.
    // Across iterations, the allocation must execute again in the LCA loop.
    auto *loop = getBackwardLCALoop(occ1, occ2);
    auto allocationLoop = alloc1->getParentOfType<LoopLikeOpInterface>();
    return loop && allocationLoop && loop->op == allocationLoop.getOperation();
  });
}

bool SyncSolverBase::checkMemInfoConflict(
    RWOperation *rwOp1, RWOperation *rwOp2, const MemInfo &memInfo1,
    const MemInfo &memInfo2, std::optional<int64_t> lcmLen,
    std::optional<int64_t> eventIdNum,
    std::optional<std::pair<int64_t, int64_t>> offsetPair) {
  return MemInfo::checkConflict(memInfo1, memInfo2, lcmLen, eventIdNum,
                                offsetPair,
                                options.enableSubviewConflictRefinement);
}

bool SyncSolverBase::checkMemInfoConflict(
    RWOperation *rwOp1, RWOperation *rwOp2,
    const llvm::SmallVector<MemInfo, 0> &memInfoList1,
    const llvm::SmallVector<MemInfo, 0> &memInfoList2,
    std::optional<int64_t> lcmLen, std::optional<int64_t> eventIdNum,
    std::optional<std::pair<int64_t, int64_t>> offsetPair) {
  for (auto &memInfo1 : memInfoList1) {
    for (auto &memInfo2 : memInfoList2) {
      if (checkMemInfoConflict(rwOp1, rwOp2, memInfo1, memInfo2, lcmLen,
                               eventIdNum, offsetPair)) {
        return true;
      }
    }
  }
  return false;
}

bool SyncSolverBase::checkMemoryConflicts(
    RWOperation *rwOp1, RWOperation *rwOp2, std::optional<int64_t> lcmLen,
    std::optional<int64_t> eventIdNum,
    std::optional<std::pair<int64_t, int64_t>> offsetPair) {
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  auto [it, isInserted] = checkMemoryConflictsMem.insert({{rwOp1, rwOp2}, {}});
  if (!isInserted) {
    return !it->second.empty();
  }
  if (checkMemInfoConflict(rwOp1, rwOp2, rwOp1->readMemInfo,
                           rwOp2->writeMemInfo, lcmLen, eventIdNum,
                           offsetPair) ||
      checkMemInfoConflict(rwOp1, rwOp2, rwOp1->writeMemInfo,
                           rwOp2->readMemInfo, lcmLen, eventIdNum,
                           offsetPair) ||
      checkMemInfoConflict(rwOp1, rwOp2, rwOp1->writeMemInfo,
                           rwOp2->writeMemInfo, lcmLen, eventIdNum,
                           offsetPair)) {
    return true;
  }
  return false;
}

llvm::SmallVector<std::pair<const MemInfo *, const MemInfo *>>
SyncSolverBase::getMemInfoConflict(
    RWOperation *rwOp1, RWOperation *rwOp2,
    const llvm::SmallVector<MemInfo, 0> &memInfoList1,
    const llvm::SmallVector<MemInfo, 0> &memInfoList2,
    std::optional<int64_t> lcmLen, std::optional<int64_t> eventIdNum,
    std::optional<std::pair<int64_t, int64_t>> offsetPair) {
  llvm::SetVector<std::pair<const MemInfo *, const MemInfo *>>
      collectedConflicts;
  for (const auto &memInfo1 : memInfoList1) {
    for (const auto &memInfo2 : memInfoList2) {
      if (checkMemInfoConflict(rwOp1, rwOp2, memInfo1, memInfo2, lcmLen,
                               eventIdNum, offsetPair)) {
        collectedConflicts.insert({&memInfo1, &memInfo2});
      }
    }
  }
  return collectedConflicts.takeVector();
}

llvm::SmallVector<std::pair<const MemInfo *, const MemInfo *>>
SyncSolverBase::getMemInfoConflict(
    RWOperation *rwOp1, RWOperation *rwOp2, std::optional<int64_t> lcmLen,
    std::optional<int64_t> eventIdNum,
    std::optional<std::pair<int64_t, int64_t>> offsetPair) {
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  llvm::SmallVector<std::pair<const MemInfo *, const MemInfo *>>
      collectedMemConflicts;
  auto collectedMemConflictsRW =
      getMemInfoConflict(rwOp1, rwOp2, rwOp1->readMemInfo, rwOp2->writeMemInfo,
                         lcmLen, eventIdNum, offsetPair);
  auto collectedMemConflictsWR =
      getMemInfoConflict(rwOp1, rwOp2, rwOp1->writeMemInfo, rwOp2->readMemInfo,
                         lcmLen, eventIdNum, offsetPair);
  auto collectedMemConflictsWW =
      getMemInfoConflict(rwOp1, rwOp2, rwOp1->writeMemInfo, rwOp2->writeMemInfo,
                         lcmLen, eventIdNum, offsetPair);
  llvm::append_range(collectedMemConflicts, collectedMemConflictsRW);
  llvm::append_range(collectedMemConflicts, collectedMemConflictsWR);
  llvm::append_range(collectedMemConflicts, collectedMemConflictsWW);
  return collectedMemConflicts;
}

bool SyncSolverBase::checkCVPipeliningMemConflict(RWOperation *rwOp1,
                                                  RWOperation *rwOp2) {
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  auto memConflicts = getMemInfoConflict(rwOp1, rwOp2);
  assert(!memConflicts.empty());
  for (auto [memInfo1, memInfo2] : memConflicts) {
    if (memInfo1->value == memInfo2->value) {
      if (memInfo1->allocLikeInfo && memInfo2->allocLikeInfo) {
        continue;
      }
    }
    if (!memInfo1->pointerLikeInfo || !memInfo2->pointerLikeInfo) {
      return false;
    }
    if (memInfo1->pointerLikeInfo->addresses !=
        memInfo2->pointerLikeInfo->addresses) {
      return false;
    }
    if (memInfo1->pointerLikeInfo->allocateSize !=
        memInfo2->pointerLikeInfo->allocateSize) {
      return false;
    }
    if (memInfo1->pointerLikeInfo->addressSpace !=
        memInfo2->pointerLikeInfo->addressSpace) {
      return false;
    }
  }
  return true;
}

bool SyncSolverBase::checkCVPreloadingMemConflict(RWOperation *rwOp1,
                                                  RWOperation *rwOp2,
                                                  int64_t eventIdNum) {
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  auto memConflicts = getMemInfoConflict(rwOp1, rwOp2);
  assert(!memConflicts.empty());
  for (auto [memInfo1, memInfo2] : memConflicts) {
    if (memInfo1->funcArgInfo != memInfo2->funcArgInfo ||
        memInfo1->allocLikeInfo != memInfo2->allocLikeInfo) {
      return false;
    }
    if (memInfo1->pointerLikeInfo.has_value() ||
        memInfo2->pointerLikeInfo.has_value()) {
      if (!memInfo1->pointerLikeInfo.has_value() ||
          !memInfo2->pointerLikeInfo.has_value()) {
        return false;
      }
      if (!memInfo1->pointerLikeInfo->isWorkSpace ||
          !memInfo2->pointerLikeInfo->isWorkSpace) {
        return false;
      }
      if (memInfo1->pointerLikeInfo->addresses !=
          memInfo2->pointerLikeInfo->addresses) {
        return false;
      }
      if (memInfo1->pointerLikeInfo->allocateSize !=
          memInfo2->pointerLikeInfo->allocateSize) {
        return false;
      }
    }
  }
  return true;
}

llvm::SmallVector<std::pair<CorePipeInfo, CorePipeInfo>>
SyncSolverBase::getMemoryConflicts(RWOperation *rwOp1, RWOperation *rwOp2) {
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  auto [it, isInserted] = checkMemoryConflictsMem.insert({{rwOp1, rwOp2}, {}});
  if (!isInserted) {
    return it->second;
  }
  llvm::SetVector<std::pair<CorePipeInfo, CorePipeInfo>> collectedConflictsSet;
  auto collectConflicts = [&](const llvm::SmallVector<MemInfo, 0> &memInfos1,
                              const llvm::SmallVector<MemInfo, 0> &memInfos2,
                              PIPE pipe1, PIPE pipe2) {
    for (auto [memInfo1, memInfo2] :
         getMemInfoConflict(rwOp1, rwOp2, memInfos1, memInfos2)) {
      auto pipeSrc = memInfo1->pipe.value_or(pipe1);
      auto pipeDst = memInfo2->pipe.value_or(pipe2);
      auto coreTypeSrc = memInfo1->coreType.value_or(rwOp1->coreType);
      auto coreTypeDst = memInfo2->coreType.value_or(rwOp2->coreType);
      collectedConflictsSet.insert({CorePipeInfo(coreTypeSrc, pipeSrc),
                                    CorePipeInfo(coreTypeDst, pipeDst)});
    }
  };
  collectConflicts(rwOp1->readMemInfo, rwOp2->writeMemInfo, rwOp1->pipeRead,
                   rwOp2->pipeWrite);
  collectConflicts(rwOp1->writeMemInfo, rwOp2->readMemInfo, rwOp1->pipeWrite,
                   rwOp2->pipeRead);
  collectConflicts(rwOp1->writeMemInfo, rwOp2->writeMemInfo, rwOp1->pipeWrite,
                   rwOp2->pipeWrite);
  llvm::SmallVector<std::pair<CorePipeInfo, CorePipeInfo>> collectedConflicts(
      collectedConflictsSet.begin(), collectedConflictsSet.end());
  return it->second = collectedConflicts;
}

std::optional<std::pair<const MemInfo *, const MemInfo *>>
SyncSolverBase::getPoolSlotMemInfoPair(RWOperation *rwOp1, RWOperation *rwOp2,
                                       CorePipeInfo corePipeSrc,
                                       CorePipeInfo corePipeDst) {
  if (!options.enablePoolSlotSync) {
    return {};
  }
  assert(rwOp1 != nullptr && rwOp2 != nullptr);

  // Collect the specific MemInfo conflict endpoints behind this pipe edge,
  // mirroring the pipe attribution of getMemoryConflicts.
  llvm::SmallVector<std::pair<const MemInfo *, const MemInfo *>> conflicts;
  auto collectConflicts = [&](const llvm::SmallVector<MemInfo, 0> &memInfos1,
                              const llvm::SmallVector<MemInfo, 0> &memInfos2,
                              PIPE pipe1, PIPE pipe2) {
    for (auto [memInfo1, memInfo2] :
         getMemInfoConflict(rwOp1, rwOp2, memInfos1, memInfos2)) {
      auto pipeSrc = memInfo1->pipe.value_or(pipe1);
      auto pipeDst = memInfo2->pipe.value_or(pipe2);
      auto coreTypeSrc = memInfo1->coreType.value_or(rwOp1->coreType);
      auto coreTypeDst = memInfo2->coreType.value_or(rwOp2->coreType);
      if (CorePipeInfo(coreTypeSrc, pipeSrc) == corePipeSrc &&
          CorePipeInfo(coreTypeDst, pipeDst) == corePipeDst) {
        conflicts.push_back({memInfo1, memInfo2});
      }
    }
  };
  collectConflicts(rwOp1->readMemInfo, rwOp2->writeMemInfo, rwOp1->pipeRead,
                   rwOp2->pipeWrite);
  collectConflicts(rwOp1->writeMemInfo, rwOp2->readMemInfo, rwOp1->pipeWrite,
                   rwOp2->pipeRead);
  collectConflicts(rwOp1->writeMemInfo, rwOp2->writeMemInfo, rwOp1->pipeWrite,
                   rwOp2->pipeWrite);
  if (conflicts.empty()) {
    return {};
  }

  // Conservative check as for preloading: every conflict on this edge must be
  // attributable to the same pool and the same slot pair before the edge may
  // enter pool-slot specialization. Mixed or unattributable conflicts keep the
  // normal GSS handling.
  const PoolSlotInfo *setSlotInfo = nullptr;
  const PoolSlotInfo *waitSlotInfo = nullptr;
  auto checkSamePool = [](const PoolSlotInfo &slotInfo1,
                          const PoolSlotInfo &slotInfo2) -> bool {
    if (slotInfo1.poolId.has_value() != slotInfo2.poolId.has_value()) {
      return false;
    }
    if (slotInfo1.poolId) {
      return slotInfo1.poolId == slotInfo2.poolId;
    }
    return slotInfo1.root == slotInfo2.root;
  };
  for (auto [memInfo1, memInfo2] : conflicts) {
    if (!memInfo1->poolSlotInfo || !memInfo2->poolSlotInfo) {
      return {};
    }
    const auto &slotInfo1 = *memInfo1->poolSlotInfo;
    const auto &slotInfo2 = *memInfo2->poolSlotInfo;
    if (!checkSamePool(slotInfo1, slotInfo2)) {
      return {};
    }
    if (setSlotInfo == nullptr) {
      setSlotInfo = &slotInfo1;
      waitSlotInfo = &slotInfo2;
    } else if (slotInfo1 != *setSlotInfo || slotInfo2 != *waitSlotInfo) {
      return {};
    }
  }
  return conflicts.front();
}

bool SyncSolverBase::checkCCUnitFlagConflict(RWOperation *rwOp,
                                             RWOperation *otherOp) {
  if (isa_and_present<hivm::MmadL1Op>(rwOp->op)) {
    if (isa_and_present<hivm::MmadL1Op>(otherOp->op))
      return checkMemInfoConflict(rwOp, otherOp, rwOp->writeMemInfo,
                                  otherOp->writeMemInfo);
    if (isa_and_present<hivm::FixpipeOp>(otherOp->op))
      return checkMemInfoConflict(rwOp, otherOp, rwOp->writeMemInfo,
                                  otherOp->readMemInfo);
  } else if (isa_and_present<hivm::FixpipeOp>(rwOp->op)) {
    if (isa_and_present<hivm::MmadL1Op>(otherOp->op))
      return checkMemInfoConflict(rwOp, otherOp, rwOp->readMemInfo,
                                  otherOp->writeMemInfo);
    // Fixpipe × Fixpipe: RAR on CC — no conflict relevant to unit-flag
  }
  return false;
}

bool SyncSolverBase::checkMemoryConflictBetweenOccExclusive(
    Occurrence *occ1, Occurrence *occ2,
    std::function<bool(RWOperation *)> filter,
    std::function<bool(RWOperation *, RWOperation *)> checkConflict) {
  assert(occ1 != nullptr && occ2 != nullptr);
  auto *rwOp1 = llvm::dyn_cast_if_present<RWOperation>(occ1->op);
  auto *rwOp2 = llvm::dyn_cast_if_present<RWOperation>(occ2->op);
  assert(rwOp1 != nullptr && rwOp2 != nullptr);

  // Default: check all RAW/WAR/WAW combinations between the two ops.
  if (!checkConflict) {
    checkConflict = [this](RWOperation *rwOp, RWOperation *otherOp) {
      return checkMemoryConflicts(rwOp, otherOp);
    };
  }

  for (int i = occ1->syncIrEndIndex; i < occ2->syncIrIndex; i++) {
    if (auto *otherOp = llvm::dyn_cast_if_present<RWOperation>(syncIr[i]->op)) {
      if (!filter(otherOp))
        continue;
      if (checkConflict(rwOp1, otherOp) || checkConflict(rwOp2, otherOp))
        return true;
    }
  }
  return false;
}

std::optional<Scope *> SyncSolverBase::getMultiBufferScope(
    RWOperation *rwOp1, RWOperation *rwOp2,
    const llvm::SmallVector<MemInfo, 0> &memInfoList1,
    const llvm::SmallVector<MemInfo, 0> &memInfoList2) {
  std::optional<Scope *> multibufferScope;
  for (auto &memInfo1 : memInfoList1) {
    for (auto &memInfo2 : memInfoList2) {
      if (checkMemInfoConflict(rwOp1, rwOp2, memInfo1, memInfo2)) {
        if (!memInfo1.pointerLikeInfo.has_value() ||
            !memInfo2.pointerLikeInfo.has_value()) {
          return {};
        }

        OperationBase *parentOp1{nullptr};
        OperationBase *parentOp2{nullptr};
        if (options.isTestMode()) {
          parentOp1 = memInfo1.pointerLikeInfo->parentCounterScope;
          parentOp2 = memInfo2.pointerLikeInfo->parentCounterScope;
          assert(!parentOp1 || parentOp1->isProperAncestor(rwOp1));
          assert(!parentOp2 || parentOp2->isProperAncestor(rwOp2));
        } else {
          auto multibufferLoop1 = memInfo1.pointerLikeInfo->parentLoop;
          auto multibufferLoop2 = memInfo2.pointerLikeInfo->parentLoop;
          if (multibufferLoop1 == nullptr || multibufferLoop2 == nullptr) {
            return {};
          }
          parentOp1 =
              rwOp1->getParentWithOp(multibufferLoop1, /*assertExists=*/false);
          parentOp2 =
              rwOp2->getParentWithOp(multibufferLoop2, /*assertExists=*/false);
        }
        if (!parentOp1 || parentOp1 != parentOp2) {
          return {};
        }

        auto *parentScope = dyn_cast<Scope>(parentOp1);
        assert(parentScope != nullptr);
        if (multibufferScope.has_value() &&
            multibufferScope.value() != parentScope) {
          return {};
        }
        multibufferScope = parentScope;
      }
    }
  }
  return multibufferScope;
}

std::optional<Scope *> SyncSolverBase::getMultiBufferScope(RWOperation *rwOp1,
                                                           RWOperation *rwOp2) {
  std::optional<Scope *> multibufferScope;
  if (checkMemInfoConflict(rwOp1, rwOp2, rwOp1->readMemInfo,
                           rwOp2->writeMemInfo)) {
    auto curMultibufferScope = getMultiBufferScope(
        rwOp1, rwOp2, rwOp1->readMemInfo, rwOp2->writeMemInfo);
    if (multibufferScope.has_value() &&
        multibufferScope.value() != curMultibufferScope) {
      return {};
    }
    multibufferScope = curMultibufferScope;
  }
  if (checkMemInfoConflict(rwOp1, rwOp2, rwOp1->writeMemInfo,
                           rwOp2->readMemInfo)) {
    auto curMultibufferScope = getMultiBufferScope(
        rwOp1, rwOp2, rwOp1->writeMemInfo, rwOp2->readMemInfo);
    if (multibufferScope.has_value() &&
        multibufferScope.value() != curMultibufferScope) {
      return {};
    }
    multibufferScope = curMultibufferScope;
  }
  if (checkMemInfoConflict(rwOp1, rwOp2, rwOp1->writeMemInfo,
                           rwOp2->writeMemInfo)) {
    auto curMultibufferScope = getMultiBufferScope(
        rwOp1, rwOp2, rwOp1->writeMemInfo, rwOp2->writeMemInfo);
    if (multibufferScope.has_value() &&
        multibufferScope.value() != curMultibufferScope) {
      return {};
    }
    multibufferScope = curMultibufferScope;
  }
  return multibufferScope;
}

std::optional<int64_t> SyncSolverBase::getMultiBufferEventIdNum(
    RWOperation *rwOp1, RWOperation *rwOp2,
    std::optional<std::pair<int64_t, int64_t>> offsetPair) {
  int64_t lcm = 1;
  int64_t minWriteSize = LONG_MAX;
  for (auto &memInfo1 : rwOp1->readMemInfo) {
    for (auto &memInfo2 : rwOp2->writeMemInfo) {
      if (checkMemInfoConflict(rwOp1, rwOp2, memInfo1, memInfo2)) {
        int64_t curLcm = std::lcm(memInfo1.getSz(), memInfo2.getSz());
        lcm = std::lcm(lcm, curLcm);
        minWriteSize = std::min(minWriteSize, memInfo2.getSz());
      }
    }
  }
  for (auto &memInfo1 : rwOp1->writeMemInfo) {
    for (auto &memInfo2 : rwOp2->readMemInfo) {
      if (checkMemInfoConflict(rwOp1, rwOp2, memInfo1, memInfo2)) {
        int64_t curLcm = std::lcm(memInfo1.getSz(), memInfo2.getSz());
        lcm = std::lcm(lcm, curLcm);
        minWriteSize = std::min(minWriteSize, memInfo1.getSz());
      }
    }
  }
  for (auto &memInfo1 : rwOp1->writeMemInfo) {
    for (auto &memInfo2 : rwOp2->writeMemInfo) {
      if (checkMemInfoConflict(rwOp1, rwOp2, memInfo1, memInfo2)) {
        int64_t curLcm = std::lcm(memInfo1.getSz(), memInfo2.getSz());
        lcm = std::lcm(lcm, curLcm);
        minWriteSize = std::min(minWriteSize, memInfo1.getSz());
        minWriteSize = std::min(minWriteSize, memInfo2.getSz());
      }
    }
  }

  // In case no write sizes were positive.
  if (minWriteSize == LONG_MAX) {
    minWriteSize = 1;
    return {};
  }

  int64_t eventIdNum = minWriteSize;
  for (; eventIdNum >= 1; eventIdNum--) {
    int64_t curLcm = std::lcm(lcm, eventIdNum);
    bool okRW = !checkMemInfoConflict(rwOp1, rwOp2, rwOp1->readMemInfo,
                                      rwOp2->writeMemInfo, curLcm, eventIdNum,
                                      offsetPair);
    bool okWR = !checkMemInfoConflict(rwOp1, rwOp2, rwOp1->writeMemInfo,
                                      rwOp2->readMemInfo, curLcm, eventIdNum,
                                      offsetPair);
    bool okWW = !checkMemInfoConflict(rwOp1, rwOp2, rwOp1->writeMemInfo,
                                      rwOp2->writeMemInfo, curLcm, eventIdNum,
                                      offsetPair);
    if (okRW && okWR && okWW) {
      break;
    }
  }
  if (eventIdNum <= 1) {
    return {};
  }
  return eventIdNum;
}

/// Buffers of the conflicting MemInfo pairs of \p rwOp1 / \p rwOp2, i.e. the
/// buffers this handshake rotates.
///
/// The multi-buffer mark is not consulted here.
/// An operand that takes no part in the conflict is not rotated with it
/// => counting it would pull the consumer block above the guard
/// => the pair would lose the counter it is entitled to.
static SmallVector<Value> collectMultiBufferBuffers(
    ArrayRef<std::pair<const MemInfo *, const MemInfo *>> conflicts) {
  // PointerLikeInfo is set only for a pointer_cast or a workspace alloc
  // (MemInfo.cpp). A function argument or reinterpret cast never reaches this
  // loop: such a value is shared across guards and would coarsen every block.
  SmallVector<Value> buffers;
  for (auto [memInfo1, memInfo2] : conflicts) {
    for (const MemInfo *memInfo : {memInfo1, memInfo2}) {
      if (!memInfo->pointerLikeInfo || !memInfo->pointerLikeInfo->op)
        continue;
      Value buffer = memInfo->pointerLikeInfo->op->getResult(0);
      if (llvm::is_contained(buffers, buffer))
        continue;
      buffers.push_back(buffer);
    }
  }
  return buffers;
}

std::optional<EventIdInfo> SyncSolverBase::getMultiBufferEventIdInfo(
    Occurrence *occ1, Occurrence *occ2, RWOperation *rwOp1, RWOperation *rwOp2,
    std::optional<std::pair<int64_t, int64_t>> offsetPair) {
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  auto tryMultibufferScope = getMultiBufferScope(rwOp1, rwOp2);
  if (!tryMultibufferScope.has_value() || !tryMultibufferScope.value()) {
    return {};
  }

  auto *multibufferScope = tryMultibufferScope.value();
  if (!multibufferScope->isProperAncestor(rwOp1) ||
      !multibufferScope->isProperAncestor(rwOp2)) {
    return {};
  }

  auto eventIdNum = getMultiBufferEventIdNum(rwOp1, rwOp2, offsetPair);
  if (!eventIdNum.has_value()) {
    return {};
  }

  auto [setOcc, waitOcc] = getSetWaitLCAPairOcc(occ1, occ2);
  assert(setOcc != nullptr && waitOcc != nullptr);
  if (setOcc->op->getParentOfType<Loop>() != multibufferScope) {
    return {};
  }
  if (waitOcc->op->getParentOfType<Loop>() != multibufferScope) {
    return {};
  }

  EventIdInfo eventIdInfo;
  eventIdInfo.eventIdNum = eventIdNum.value();
  // The pair travels with the id set: counterBlock comes from its consumers,
  // and EnableMultiBuffer derives the slot from the same value.
  eventIdInfo.multiBufferInfo = MultiBufferInfo(
      multibufferScope,
      collectMultiBufferBuffers(getMemInfoConflict(rwOp1, rwOp2)));
  return eventIdInfo;
}

bool SyncSolverBase::checkAllParentLoopsAreForLoopsCached(Operation *op) {
  auto it = allParentLoopsAreForLoopsCache.find(op);
  if (it != allParentLoopsAreForLoopsCache.end()) {
    return it->second;
  }
  bool result = checkAllParentLoopsAreForLoops(op);
  allParentLoopsAreForLoopsCache[op] = result;
  return result;
}

std::optional<EventIdInfo>
SyncSolverBase::checkMultiBufferEventIdInfo(Occurrence *occ1, Occurrence *occ2,
                                            RWOperation *rwOp1,
                                            RWOperation *rwOp2) {
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  if (!isBackwardSync(occ1, occ2)) {
    return {};
  }
  if (!options.isTestMode()) {
    if (!checkAllParentLoopsAreForLoopsCached(rwOp1->op) ||
        !checkAllParentLoopsAreForLoopsCached(rwOp2->op)) {
      return {};
    }
  }
  if (auto eventIdInfo = getMultiBufferEventIdInfo(occ1, occ2, rwOp1, rwOp2)) {
    return eventIdInfo;
  }
  return {};
}

std::optional<EventIdInfo>
SyncSolverBase::checkCVPipeliningEventIdInfo(Occurrence *occ1, Occurrence *occ2,
                                             RWOperation *rwOp1,
                                             RWOperation *rwOp2) {
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  if (!options.isCrossCoreMode() || !options.enableCVPatterns) {
    return {};
  }
  if (!checkCVPipeliningMemConflict(rwOp1, rwOp2)) {
    return {};
  }
  auto *parentLoop1 = rwOp1->getParentOfType<Loop>();
  auto *parentLoop2 = rwOp2->getParentOfType<Loop>();
  while (parentLoop1 != nullptr && !parentLoop1->multibufferUnrollNum) {
    parentLoop1 = parentLoop1->getParentOfType<Loop>();
  }
  while (parentLoop2 != nullptr && !parentLoop2->multibufferUnrollNum) {
    parentLoop2 = parentLoop2->getParentOfType<Loop>();
  }
  if (!parentLoop1 || !parentLoop2) {
    return {};
  }
  if (auto *parCond1 = rwOp1->getParentOfType<Condition>()) {
    if (!parCond1->isProperAncestor(rwOp2)) {
      return {};
    }
  }
  if (auto *parCond2 = rwOp2->getParentOfType<Condition>()) {
    if (!parCond2->isProperAncestor(rwOp1)) {
      return {};
    }
  }
  auto *parentCVUnrolledLoop1 = parentLoop1->getParentOfType<Loop>();
  auto *parentCVUnrolledLoop2 = parentLoop2->getParentOfType<Loop>();
  if (parentCVUnrolledLoop1 == nullptr ||
      parentCVUnrolledLoop1 != parentCVUnrolledLoop2) {
    return {};
  }
  if (!parentCVUnrolledLoop1->isCVUnrolledLoop) {
    return {};
  }

  assert(parentLoop1->multibufferUnrollNum.has_value() &&
         parentLoop2->multibufferUnrollNum.has_value());
  assert(parentLoop1->multibufferUnrollNum.value() ==
         parentLoop2->multibufferUnrollNum.value());

  // dynamic loop: eventId -> attr, disable repeat flag id
  // constant loop: eventId -> loop trip count
  bool hasStaticLoopCount =
      parentLoop1->staticLoopCount.has_value() &&
      parentLoop1->staticLoopCount == parentLoop2->staticLoopCount;
  int64_t eventIdNum = parentLoop1->multibufferUnrollNum.value();
  if (hasStaticLoopCount) {
    eventIdNum = std::min(eventIdNum, parentLoop1->staticLoopCount.value());
  }

  EventIdInfo eventIdInfo(eventIdNum);
  eventIdInfo.cvPipeliningInfo = CVPipeliningInfo(parentLoop1, parentLoop2);
  eventIdInfo.cannotRepeatFlagId = !hasStaticLoopCount;
  return eventIdInfo;
}

std::optional<EventIdInfo>
SyncSolverBase::checkCVPreloadingEventIdInfo(Occurrence *occ1, Occurrence *occ2,
                                             RWOperation *rwOp1,
                                             RWOperation *rwOp2) {
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  auto *parentScope1 = rwOp1->getParentOfType<Scope>();
  auto *parentScope2 = rwOp2->getParentOfType<Scope>();
  while (parentScope1 != nullptr && !parentScope1->preloadNum.has_value()) {
    parentScope1 = parentScope1->getParentOfType<Scope>();
  }
  while (parentScope2 != nullptr && !parentScope2->preloadNum.has_value()) {
    parentScope2 = parentScope2->getParentOfType<Scope>();
  }
  if (!parentScope1 || !parentScope2) {
    return {};
  }

  auto *parentCVPipeliningLoop1 = parentScope1->getParentOfType<Loop>();
  auto *parentCVPipeliningLoop2 = parentScope2->getParentOfType<Loop>();
  if (parentCVPipeliningLoop1 == nullptr ||
      parentCVPipeliningLoop1 != parentCVPipeliningLoop2) {
    return {};
  }

  assert(parentScope1->preloadNum.has_value());
  assert(parentScope2->preloadNum.has_value());
  assert(parentScope1->maxPreloadNum.value() ==
         parentScope2->maxPreloadNum.value());
  assert(options.isTestMode() ||
         isa_and_present<scf::ForOp>(parentCVPipeliningLoop1->op));

  int64_t preloadOffset1 = parentScope1->maxPreloadNum.value() -
                           parentScope1->preloadNum.value() - 1;
  int64_t preloadOffset2 = parentScope2->maxPreloadNum.value() -
                           parentScope2->preloadNum.value() - 1;
  auto offsetPair = std::make_pair(preloadOffset1, preloadOffset2);

  int64_t preloadDiff = std::abs(parentScope1->preloadNum.value() -
                                 parentScope2->preloadNum.value());
  int64_t eventIdNum = preloadDiff + 1;

  if (options.enableCVPatterns) {
    if (checkCVPreloadingMemConflict(rwOp1, rwOp2, eventIdNum)) {
      EventIdInfo eventIdInfo(eventIdNum);
      eventIdInfo.cvPreloadingInfo =
          CVPreloadingInfo(parentCVPipeliningLoop1, parentScope1, parentScope2,
                           preloadOffset1, preloadOffset2);
      return eventIdInfo;
    }

    auto tryMultiBufferEventIdInfo =
        getMultiBufferEventIdInfo(occ1, occ2, rwOp1, rwOp2);
    int64_t multibufferNum = tryMultiBufferEventIdInfo.has_value()
                                 ? tryMultiBufferEventIdInfo->eventIdNum
                                 : 1;

    if (options.isCrossCoreMode()) {
      if (multibufferNum >= eventIdNum) {
        EventIdInfo eventIdInfo(multibufferNum);
        eventIdInfo.cvPreloadingInfo =
            CVPreloadingInfo(parentCVPipeliningLoop1, parentScope1,
                             parentScope2, preloadOffset1, preloadOffset2);
        return eventIdInfo;
      }
    } else {
      assert(preloadDiff % 2 == 0);
      if (multibufferNum >= eventIdNum) {
        EventIdInfo eventIdInfo(eventIdNum);
        eventIdInfo.cvPreloadingInfo =
            CVPreloadingInfo(parentCVPipeliningLoop1, parentScope1,
                             parentScope2, preloadOffset1, preloadOffset2);
        return eventIdInfo;
      }
      if (multibufferNum == 1) {
        // instead of inserting outside of the scopes, use the unlikely trick
        EventIdInfo eventIdInfo(1);
        eventIdInfo.cvPreloadingInfo =
            CVPreloadingInfo(parentCVPipeliningLoop1, parentScope1,
                             parentScope2, preloadOffset1, preloadOffset2);
        eventIdInfo.cvPreloadingInfo->useUnlikely = true;
        return eventIdInfo;
      }
    }
  }

  // Could be caused by memory reuse, fallback to insert set/wait pair
  // outside of the scope.
  auto tryMultiBufferEventIdInfoShiftedAddrs =
      getMultiBufferEventIdInfo(occ1, occ2, rwOp1, rwOp2, offsetPair);
  auto defaultEventIdInfo = tryMultiBufferEventIdInfoShiftedAddrs.has_value()
                                ? tryMultiBufferEventIdInfoShiftedAddrs.value()
                                : EventIdInfo(1);
  return defaultEventIdInfo;
}

std::tuple<EventIdInfo, SetWaitPairInfo>
SyncSolverBase::getEventIdSetWaitPairInfo(
    Occurrence *occ1, Occurrence *occ2, RWOperation *rwOp1, RWOperation *rwOp2,
    CorePipeInfo corePipeSrc, CorePipeInfo corePipeDst, const MemInfo *memInfo1,
    const MemInfo *memInfo2) {
  assert(occ1 != nullptr && occ2 != nullptr);
  assert(rwOp1 != nullptr && rwOp2 != nullptr);

  EventIdInfo ret(1);
  if (options.enablePoolSlotSync && memInfo1 && memInfo2) {
    if (auto poolSlotInfo =
            getPoolSlotSyncInfo(occ1, occ2, rwOp1, rwOp2, corePipeSrc,
                                corePipeDst, memInfo1, memInfo2)) {
      ret.setEventIdNum(poolSlotInfo->slotCount);
      ret.cannotRepeatFlagId = true;
      ret.poolSlotSyncInfo = *poolSlotInfo;
    }
  }
  if (ret.poolSlotSyncInfo) {
    // On a pool-slot match, keep the generic multibuffer/preload rules from
    // overriding the slot event count.
  } else if (auto tryEventIdInfo =
                 checkCVPipeliningEventIdInfo(occ1, occ2, rwOp1, rwOp2)) {
    ret = tryEventIdInfo.value();
  } else if (auto eventIdInfo =
                 checkCVPreloadingEventIdInfo(occ1, occ2, rwOp1, rwOp2)) {
    ret = eventIdInfo.value();
  } else if (auto eventIdInfo =
                 checkMultiBufferEventIdInfo(occ1, occ2, rwOp1, rwOp2)) {
    ret = eventIdInfo.value();
  }

  auto setWaitPairInfo = getSetWaitOcc(occ1, occ2, ret);
  if (ret.poolSlotSyncInfo) {
    setWaitPairInfo.isOpForwardPair = ret.poolSlotSyncInfo->ready;
    setWaitPairInfo.isSetWaitBackwardPair = !ret.poolSlotSyncInfo->ready;
    // Anchor the handshake at the actual accesses: the Set follows the
    // set-side access and the Wait precedes the wait-side access. The
    // ordinary LCA placement can lift the endpoints out of the branches that
    // guard the accesses, where the slot SSA does not dominate.
    //
    // Endpoint sinking (mirroring the legacy sinkIntoPoolScope): the
    // boundary is the level of the slot definition block. When exactly one
    // scf.if with an else region is nested between the access and that
    // boundary, the endpoint stays at the access and is mirrored into the
    // sibling branch so the handshake follows the executed branch; deeper
    // nesting (e.g. the MMAD virtual loop) is lifted to the nearest
    // loop/condition level.
    // Match the resource for sibling branches and the binding for Free.
    auto subtreeHasSlotAccess = [&](auto &&visit, Occurrence *node,
                                    Operation *binding, bool write) -> bool {
      if (auto *rw = dyn_cast_if_present<RWOperation>(node->op)) {
        const auto &memInfos = write ? rw->writeMemInfo : rw->readMemInfo;
        for (const MemInfo &info : memInfos)
          if (info.poolSlotInfo &&
              (binding ? info.poolSlotInfo->bindingOp == binding
                       : info.poolSlotInfo->root == ret.poolSlotSyncInfo->root))
            return true;
      }
      for (auto *child : node->childOccs)
        if (visit(visit, child, binding, write))
          return true;
      return false;
    };
    auto sinkIntoPoolScope = [&](Occurrence *occ, Operation *binding,
                                 bool isSetEnd, Occurrence *&mirrorIfOcc) {
      mirrorIfOcc = nullptr;
      // Same boundary as the legacy implementation: walk the access op up
      // to the level of the pool_slot binding op's block and take its parent
      // Scope. When the binding and the access share one branch, the
      // boundary is that branch scope and the condition lies outside it, so
      // no mirror is emitted (a skipped branch must not consume or issue
      // handshakes, or the event accounting breaks); when the binding is
      // outside the branch (e.g. in the loop body), the condition counts
      // and is mirrored.
      Block *bindingBlk = binding ? binding->getBlock() : nullptr;
      Occurrence *top = occ;
      for (; top; top = top->parentOcc)
        if (top->op->op && bindingBlk && top->op->op->getBlock() == bindingBlk)
          break;
      Occurrence *scopeOcc = top ? top->parentOcc : nullptr;
      if (!scopeOcc)
        return occ;
      Occurrence *nestingOcc = nullptr;
      unsigned nestingNum = 0;
      for (auto *cur = occ; cur->parentOcc != scopeOcc; cur = cur->parentOcc) {
        if (isa<Loop, Condition>(cur->parentOcc->op)) {
          nestingOcc = cur->parentOcc;
          ++nestingNum;
        }
      }
      if (!nestingOcc)
        return occ;
      auto *condition = dyn_cast<Condition>(nestingOcc->op);
      auto ifOp =
          dyn_cast_or_null<scf::IfOp>(condition ? condition->op : nullptr);
      if (nestingNum == 1 && ifOp && !ifOp.getElseRegion().empty() &&
          condition->hasFalseScope()) {
        // Mirror into the sibling branch only when that branch performs the
        // matching access of the same pool resource: a Set may only mirror
        // behind a sibling that issues the event (a write for Ready, a read
        // for Free) and a Wait may only mirror before a sibling that
        // consumes it (a read for Ready, a write for Free). A branch without
        // the access must not receive mirrored events, or the event
        // accounting breaks.
        Occurrence *branchOcc = occ;
        while (branchOcc->parentOcc != nestingOcc)
          branchOcc = branchOcc->parentOcc;
        Occurrence *siblingOcc = nullptr;
        for (auto *child : nestingOcc->childOccs)
          if (child != branchOcc)
            siblingOcc = child;
        bool write = ret.poolSlotSyncInfo->ready == isSetEnd;
        if (siblingOcc && subtreeHasSlotAccess(subtreeHasSlotAccess, siblingOcc,
                                               /*binding=*/nullptr, write)) {
          mirrorIfOcc = nestingOcc;
          return occ;
        }
      }
      return nestingOcc;
    };
    setWaitPairInfo.setOcc =
        sinkIntoPoolScope(occ1, ret.poolSlotSyncInfo->setBinding,
                          /*isSetEnd=*/true, setWaitPairInfo.setIfOcc);
    setWaitPairInfo.waitOcc =
        sinkIntoPoolScope(occ2, ret.poolSlotSyncInfo->waitBinding,
                          /*isSetEnd=*/false, setWaitPairInfo.waitIfOcc);
    // Wait for the slot before the first write of this submission, including
    // padding in a preceding branch.
    if (!ret.poolSlotSyncInfo->ready) {
      Occurrence *parent = setWaitPairInfo.waitOcc->parentOcc;
      Operation *binding = ret.poolSlotSyncInfo->waitBinding;
      if (parent) {
        for (auto *child : parent->childOccs) {
          if (child == setWaitPairInfo.waitOcc)
            break;
          if (subtreeHasSlotAccess(subtreeHasSlotAccess, child, binding,
                                   /*write=*/true)) {
            setWaitPairInfo.waitOcc = child;
            setWaitPairInfo.waitIfOcc = nullptr;
            break;
          }
        }
      }
    }
    setWaitPairInfo.setWaitInside = true;
  }

  if (corePipeSrc != corePipeDst) {
    EventIdInfo singleEventId(1);
    if (ret.cvPipeliningInfo) {
      if (!setWaitPairInfo.isCVPipelining) {
        ret = singleEventId;
      }
    }
    if (ret.cvPreloadingInfo) {
      if (!setWaitPairInfo.isCVPreloading) {
        ret = singleEventId;
      }
    }
  }

  return std::make_tuple(ret, setWaitPairInfo);
}

std::optional<PoolSlotSyncInfo> SyncSolverBase::getPoolSlotSyncInfo(
    Occurrence *occ1, Occurrence *occ2, RWOperation *rwOp1, RWOperation *rwOp2,
    CorePipeInfo corePipeSrc, CorePipeInfo corePipeDst, const MemInfo *memInfo1,
    const MemInfo *memInfo2) {
  if (!options.enablePoolSlotSync || !memInfo1 || !memInfo2 ||
      !memInfo1->poolSlotInfo || !memInfo2->poolSlotInfo)
    return {};

  bool ready = corePipeSrc.pipe == hivm::PIPE::PIPE_MTE2 &&
               corePipeDst.pipe == hivm::PIPE::PIPE_MTE1;
  bool free = corePipeSrc.pipe == hivm::PIPE::PIPE_MTE1 &&
              corePipeDst.pipe == hivm::PIPE::PIPE_MTE2;
  if (!ready && !free)
    return {};

  RWOperation *mte2Op = ready ? rwOp1 : rwOp2;
  RWOperation *mte1Op = ready ? rwOp2 : rwOp1;
  const MemInfo *mte2Info = ready ? memInfo1 : memInfo2;
  const MemInfo *mte1Info = ready ? memInfo2 : memInfo1;
  const PoolSlotInfo &mte2Slot = *mte2Info->poolSlotInfo;
  const PoolSlotInfo &mte1Slot = *mte1Info->poolSlotInfo;

  if (!isa<hivm::LoadOp, hivm::ND2NZOp>(mte2Op->op) ||
      !isa<LoadL0AOp, LoadL0BOp>(mte1Op) ||
      !llvm::is_contained(mte2Op->writeMemInfo, *mte2Info) ||
      !llvm::is_contained(mte1Op->readMemInfo, *mte1Info))
    return {};

  bool hasGMSource = llvm::any_of(mte2Op->readMemInfo, [](const MemInfo &info) {
    return info.value && hivm::getOptionalHIVMAddressSpace(
                             info.value.getType()) == hivm::AddressSpace::GM;
  });
  if (!hasGMSource ||
      hivm::getOptionalHIVMAddressSpace(mte2Slot.root.getType()) !=
          hivm::AddressSpace::L1 ||
      hivm::getOptionalHIVMAddressSpace(mte1Slot.root.getType()) !=
          hivm::AddressSpace::L1 ||
      mte2Slot.slotCount < 1 || mte2Slot.slotCount > 8 ||
      mte2Slot.slotCount != mte1Slot.slotCount)
    return {};

  // One root represents one resource: both ends must bind the same address
  // table to pair up. Multiple roots sharing a planned resource are merged
  // into one event group by poolId, but dependencies between them keep the
  // ordinary alias-conflict path to avoid duplicated handshakes for one
  // slot across root combinations.
  if (mte2Slot.root != mte1Slot.root) {
    return {};
  }
  if (mte2Slot.poolId && mte1Slot.poolId && mte2Slot.poolId != mte1Slot.poolId)
    return {};

  // Use the nearest common loop of the two ends as the event-group scope,
  // covering the Load and Compute sub-loops generated within one schedule
  // loop.
  llvm::DenseSet<Loop *> loops;
  for (Occurrence *cur = occ1; cur; cur = cur->parentOcc)
    if (auto *loop = dyn_cast_if_present<Loop>(cur->op))
      loops.insert(loop);
  Loop *commonLoop = nullptr;
  for (Occurrence *cur = occ2; cur; cur = cur->parentOcc) {
    auto *loop = dyn_cast_if_present<Loop>(cur->op);
    if (loop && loops.contains(loop)) {
      commonLoop = loop;
      break;
    }
  }
  if (!commonLoop)
    return {};

  PoolSlotSyncInfo info;
  info.loop = commonLoop;
  info.hasPoolId = mte2Slot.poolId.has_value();
  info.poolId = mte2Slot.poolId.value_or(-1);
  // Event groups are shared by poolId; pairing dedup is per root so each
  // root keeps its own handshake.
  info.resource = info.hasPoolId ? Value() : mte2Slot.root;
  info.root = mte2Slot.root;
  info.slotCount = mte2Slot.slotCount;
  info.ready = ready;
  info.setSlot = ready ? mte2Slot.slot : mte1Slot.slot;
  info.waitSlot = ready ? mte1Slot.slot : mte2Slot.slot;
  info.setBinding = ready ? mte2Slot.bindingOp : mte1Slot.bindingOp;
  info.waitBinding = ready ? mte1Slot.bindingOp : mte2Slot.bindingOp;
  return info;
}

EventIdNode *
SyncSolverBase::getOldEventIdNodeIfExists(ConflictPair *conflictPair) {
  assert(conflictPair != nullptr);
  if (const auto &pool = conflictPair->eventIdInfo.poolSlotSyncInfo) {
    return getPoolSlotEventIdNode(*pool);
  }
  auto oldConflictPairs = getMemorizedSyncedPairs(conflictPair);
  if (oldConflictPairs.empty()) {
    return {};
  }
  ConflictPair *oldConflictPair = *oldConflictPairs.begin();
  assert(oldConflictPair != nullptr && oldConflictPair->eventIdNode != nullptr);
  return oldConflictPair->eventIdNode;
}

EventIdNode *
SyncSolverBase::getPoolSlotEventIdNode(const PoolSlotSyncInfo &pool) const {
  auto key = std::make_tuple(pool.loop, pool.resource, pool.poolId,
                             static_cast<int>(pool.hasPoolId),
                             static_cast<int>(pool.ready));
  return poolSlotEventIdNodes.lookup(key);
}

bool SyncSolverBase::hasPoolSlotPair(const PoolSlotSyncInfo &pool) const {
  return poolSlotSyncedPairs.contains(
      std::make_tuple(pool.loop, pool.root, static_cast<int>(pool.ready)));
}

void SyncSolverBase::memorizePoolSlotPair(const PoolSlotSyncInfo &pool) {
  poolSlotSyncedPairs.insert(
      std::make_tuple(pool.loop, pool.root, static_cast<int>(pool.ready)));
}

void SyncSolverBase::memorizePoolSlotPair(ConflictPair *conflictPair) {
  // Useless candidates only occupy event numbers and emit no sync; they
  // must not block later candidates that actually emit sync.
  if (conflictPair->isUseless || !conflictPair->eventIdInfo.poolSlotSyncInfo)
    return;
  memorizePoolSlotPair(*conflictPair->eventIdInfo.poolSlotSyncInfo);
}

llvm::DenseSet<ConflictPair *>
SyncSolverBase::getMemorizedSyncedPairs(ConflictPair *conflictPair) {
  auto key = std::make_tuple(
      conflictPair->backwardSyncLoopOp, conflictPair->op1, conflictPair->op2,
      conflictPair->setCorePipeInfo, conflictPair->waitCorePipeInfo);
  return syncedPairs[key];
}

void SyncSolverBase::memorizeSyncedPair(ConflictPair *conflictPair) {
  if (const auto &pool = conflictPair->eventIdInfo.poolSlotSyncInfo) {
    auto key = std::make_tuple(pool->loop, pool->resource, pool->poolId,
                               static_cast<int>(pool->hasPoolId),
                               static_cast<int>(pool->ready));
    auto &node = poolSlotEventIdNodes[key];
    assert(!node || node == conflictPair->eventIdNode);
    node = conflictPair->eventIdNode;
    memorizePoolSlotPair(conflictPair);
    return;
  }
  auto key = std::make_tuple(
      conflictPair->backwardSyncLoopOp, conflictPair->op1, conflictPair->op2,
      conflictPair->setCorePipeInfo, conflictPair->waitCorePipeInfo);
  syncedPairs[key].insert(conflictPair);
#ifndef NDEBUG
  for (auto *oldConflictPair : syncedPairs[key]) {
    assert(oldConflictPair->eventIdNode == conflictPair->eventIdNode);
  }
#endif
}

void SyncSolverBase::memorizeReusedSyncedPair(
    ConflictPair *conflictPair, ConflictPair *reusedConflictPair) {
  assert(conflictPair != nullptr);
  auto key = std::make_tuple(
      conflictPair->backwardSyncLoopOp, conflictPair->op1, conflictPair->op2,
      conflictPair->setCorePipeInfo, conflictPair->waitCorePipeInfo);
  replacedWithReusableSyncedPairs[key] = reusedConflictPair;
}

static int getNestingNum(Occurrence *occ, Occurrence *scopeOcc,
                         Occurrence *&nestingOcc) {
  nestingOcc = nullptr;
  int nestingNum = 0;
  for (auto *curOcc = occ; curOcc->parentOcc != scopeOcc;
       curOcc = curOcc->parentOcc) {
    auto *parOcc = curOcc->parentOcc;
    assert((llvm::isa_and_present<Scope, Loop, Condition>(parOcc->op)));
    if (!llvm::isa_and_present<Loop, Condition>(parOcc->op)) {
      continue;
    }
    nestingOcc = parOcc;
    ++nestingNum;
  }
  return nestingNum;
}

Occurrence *SyncSolverBase::sinkIntoPreloadScope(Occurrence *occ,
                                                 Occurrence *scopeOcc,
                                                 bool isSet,
                                                 Occurrence *&mirrorIfOcc) {
  mirrorIfOcc = nullptr;
  assert(occ != nullptr && scopeOcc != nullptr);
  assert(scopeOcc->isProperAncestor(occ));

  Occurrence *nestingOcc = nullptr;
  int nestingNum = getNestingNum(occ, scopeOcc, nestingOcc);
  if (nestingNum == 0) {
    return occ;
  }
  auto *condition = llvm::dyn_cast_if_present<Condition>(nestingOcc->op);
  if (nestingNum == 1 && condition != nullptr &&
      !condition->isFalseScopeSynthetic &&
      getSiblingBranchOcc(nestingOcc, occ, isSet)) {
    mirrorIfOcc = nestingOcc;
    return occ;
  }
  return nestingOcc;
}

SetWaitPairInfo
SyncSolverBase::getFixedSetWaitOcc(Occurrence *occ1, Occurrence *occ2,
                                   std::optional<EventIdInfo> eventIdInfo) {
  SetWaitPairInfo ret;
  // - get setOcc waitOcc where:
  // setOcc->op->parent = waitOcc->op->parent = lca(occ1, occ2)->op
  std::tie(ret.setOcc, ret.waitOcc) = getSetWaitLCAPairOcc(occ1, occ2);

  // - for the case of cv-pipelining:
  // loop(){
  //   op1
  // } {unroll=x}
  // setOcc
  // waitOcc
  // loop(){
  //   op2
  // } {unroll=x}
  // - and fix it to be:
  // loop(){
  //   op1
  //   setOcc
  // } {unroll=x}
  // loop(){
  //   waitOcc
  //   op2
  // } {unroll=x}
  if (eventIdInfo.has_value() && eventIdInfo->cvPipeliningInfo.has_value()) {
    assert(ret.setOcc->op != nullptr && ret.waitOcc->op != nullptr);
    auto *loopOp1 = llvm::dyn_cast_if_present<Loop>(ret.setOcc->op);
    auto *loopOp2 = llvm::dyn_cast_if_present<Loop>(ret.waitOcc->op);
    if (loopOp1 != nullptr && loopOp2 != nullptr) {
      if (eventIdInfo->cvPipeliningInfo->cvPipeliningLoop1 == loopOp1 &&
          eventIdInfo->cvPipeliningInfo->cvPipeliningLoop2 == loopOp2) {
        ret.setOcc = occ1->getNthParent(occ1->depth - ret.setOcc->depth - 2);
        ret.waitOcc = occ2->getNthParent(occ2->depth - ret.waitOcc->depth - 2);
        ret.isCVPipelining = true;
      }
    }
  }

  // - for the case of cv-preloading:
  // scope(){
  //   op1
  // } {preload=x}
  // setOcc
  // waitOcc
  // scope(){
  //   op2
  // } {preload=x}
  // - and fix it to be:
  // scope(){
  //   op1
  //   setOcc
  // } {preload=x}
  // scope(){
  //   waitOcc
  //   op2
  // } {preload=x}
  if (eventIdInfo.has_value() && eventIdInfo->cvPreloadingInfo.has_value()) {
    assert(ret.setOcc->op != nullptr && ret.waitOcc->op != nullptr);
    auto *scopeOp1 = llvm::dyn_cast_if_present<Scope>(ret.setOcc->op);
    auto *scopeOp2 = llvm::dyn_cast_if_present<Scope>(ret.waitOcc->op);
    if (scopeOp1 != nullptr && scopeOp2 != nullptr) {
      auto *scopeOcc1 = ret.setOcc;
      auto *scopeOcc2 = ret.waitOcc;
      if (eventIdInfo->cvPreloadingInfo->preloadScope1 == scopeOp1 &&
          eventIdInfo->cvPreloadingInfo->preloadScope2 == scopeOp2) {
        ret.setPreloadScopeOcc = scopeOcc1;
        ret.waitPreloadScopeOcc = scopeOcc2;
        if (eventIdInfo->cvPreloadingInfo->useUnlikely) {
          if (scopeOp1->preloadNum > scopeOp2->preloadNum) {
            occ1 = getScopeBeginPlaceHolderOcc(
                occ2->getNthParent(occ2->depth - scopeOcc2->depth - 1));
            std::tie(ret.setOcc, ret.waitOcc) =
                getSetWaitLCAPairOcc(occ1, occ2);
          } else {
            occ2 = getScopeEndPlaceHolderOcc(
                occ1->getNthParent(occ1->depth - scopeOcc1->depth - 1));
            std::tie(ret.setOcc, ret.waitOcc) =
                getSetWaitLCAPairOcc(occ1, occ2);
          }
        } else if (enableSaveCVPreloadingEventIdsOpt) {
          assert(scopeOp1->maxPreloadNum == scopeOp2->maxPreloadNum);
          ret.setOcc = getScopeEndPlaceHolderOcc(
              occ1->getNthParent(occ1->depth - scopeOcc1->depth - 1));
          ret.waitOcc = getScopeBeginPlaceHolderOcc(
              occ2->getNthParent(occ2->depth - scopeOcc2->depth - 1));
          ret.isCVPreloading = true;
        } else {
          assert(scopeOp1->maxPreloadNum == scopeOp2->maxPreloadNum);
          Occurrence *setMirrorIfOcc = nullptr;
          Occurrence *waitMirrorIfOcc = nullptr;
          ret.setOcc = sinkIntoPreloadScope(occ1, scopeOcc1, /*isSet=*/true,
                                            setMirrorIfOcc);
          ret.waitOcc = sinkIntoPreloadScope(occ2, scopeOcc2, /*isSet=*/false,
                                             waitMirrorIfOcc);
          assert(ret.setOcc->depth - scopeOcc1->depth -
                     (setMirrorIfOcc != nullptr ? 2 : 0) ==
                 ret.waitOcc->depth - scopeOcc2->depth -
                     (waitMirrorIfOcc != nullptr ? 2 : 0));
          if (setMirrorIfOcc != nullptr || waitMirrorIfOcc != nullptr) {
            ret.setWaitInside = true;
            ret.setIfOcc = setMirrorIfOcc;
            ret.waitIfOcc = waitMirrorIfOcc;
          }
          ret.isCVPreloading = true;
        }
      }
    }
  }

  // - check if it's the case of while loop:
  // while{
  //  before{
  //    occ1
  //  }
  //  setOcc;
  //  waitOcc;
  //  after{
  //    occ2
  //  }
  // }
  // - and fix it to be:
  // while{
  //  before{
  //    occ1
  //    setOcc;
  //    ...
  //    waitOcc;
  //    placeHolder
  //  }
  //  after{
  //    occ2
  //  }
  // }
  if (ret.setOcc->op != ret.waitOcc->op) {
    if (auto *parLoopOp =
            llvm::dyn_cast_if_present<Loop>(ret.setOcc->parentOcc->op)) {
      if (parLoopOp->body.size() > 1 && !isa<PlaceHolder>(ret.waitOcc->op)) {
        auto *placeHolderOcc = getScopeEndPlaceHolderOcc(ret.setOcc);
        std::tie(ret.setOcc, ret.waitOcc) =
            getSetWaitLCAPairOcc(occ1, placeHolderOcc);
      }
    }
  }

  // - check if it's the case of:
  // loop(iter-1){
  //   condition{
  //     true-scope{}
  //     setOcc(1)
  //     false-scope{}
  //     setOcc(2)
  //   }
  // }
  // loop(iter-2){
  //   condition{
  //     waitOcc(2)
  //     true-scope{}
  //     waitOcc(1)
  //     false-scope{}
  //   }
  // }
  // - and fix it to be:
  // loop(iter-1){
  //   condition{
  //     true-scope{
  //       setOcc(1)
  //       waitOcc(1)
  //     }
  //     false-scope{
  //       setOcc(2)
  //       waitOcc(2)
  //     }
  //   }
  // }
  // loop(iter-2){
  //   condition{
  //     true-scope{}
  //     false-scope{}
  //   }
  // }
  if (!eventIdInfo.has_value() || eventIdInfo->getEventIdNum() < 2) {
    if (ret.setOcc->parentOcc != nullptr) {
      if (isBackwardSync(ret.setOcc, ret.waitOcc)) {
        if (options.isCrossCoreMode()) {
          // Cross-core keeps a true-scope pair at the set-scope end, and
          // moves an else-scope pair to the wait-scope begin.
          if (auto *conditionOp =
                  dyn_cast<Condition>(ret.setOcc->parentOcc->op)) {
            if (conditionOp->trueScope == ret.setOcc->op) {
              occ2 = getScopeEndPlaceHolderOcc(ret.setOcc);
            } else {
              occ1 = getScopeBeginPlaceHolderOcc(ret.waitOcc);
            }
            std::tie(ret.setOcc, ret.waitOcc) =
                getSetWaitLCAPairOcc(occ1, occ2);
          }
        } else if (options.isIntraCoreMode()) {
          if (llvm::isa_and_present<Condition>(ret.setOcc->parentOcc->op)) {
            occ2 = getScopeEndPlaceHolderOcc(ret.setOcc);
            std::tie(ret.setOcc, ret.waitOcc) =
                getSetWaitLCAPairOcc(occ1, occ2);
          }
        }
      }
    }
  }

  // - check if it's the case of:
  // loop(iter-1){
  //   condition{
  //     true-scope{}
  //     setOcc()
  //     false-scope{}
  //   }
  // }
  // loop(iter-2){
  //   condition{
  //     true-scope{}
  //     waitOcc()
  //     false-scope{}
  //   }
  // }
  // - and fix it to be:
  // loop(iter-1){
  //   condition{
  //     true-scope{}
  //     false-scope{}
  //   }
  //   setOcc()
  // }
  // loop(iter-2){
  //   waitOcc()
  //   condition{
  //     true-scope{}
  //     false-scope{}
  //   }
  // }
  if (isBackwardSync(ret.setOcc, ret.waitOcc)) {
    if (ret.setOcc->parentOcc != nullptr) {
      if (llvm::isa_and_present<Condition>(ret.setOcc->parentOcc->op)) {
        ret.setOcc = ret.setOcc->parentOcc;
      }
    }
    if (ret.waitOcc->parentOcc != nullptr) {
      if (llvm::isa_and_present<Condition>(ret.waitOcc->parentOcc->op)) {
        ret.waitOcc = ret.waitOcc->parentOcc;
      }
    }
  }

  // - check if it's the case of:
  // {
  //   op1
  //   setOcc
  //   ...
  //   waitOcc
  //   loop(){}
  //   setOcc
  //   ...
  //   waitOcc
  //   op2
  // }
  // - and fix it to be:
  // {
  //   op1
  //   setOcc
  //   ...
  //   waitOcc
  //   placeHolder
  //   loop(){}
  //   placeHolder
  //   setOcc
  //   ...
  //   waitOcc
  //   op2
  // }
  if (llvm::isa_and_present<Scope>(ret.setOcc->op)) {
    if (auto *placeHolderOcc = tryGetAfterPlaceHolderOcc(ret.setOcc))
      ret.setOcc = placeHolderOcc;
  }
  if (llvm::isa_and_present<Scope>(ret.waitOcc->op)) {
    if (auto *placeHolderOcc = tryGetBeforePlaceHolderOcc(ret.waitOcc))
      ret.waitOcc = placeHolderOcc;
  }

  // - check if it's the case of:
  // loop(iter-1){
  //   condition1{
  //     true-scope{
  //       occ1
  //     }
  //     false-scope{
  //       ...
  //     }
  //   }
  // }
  // loop(iter-2){
  //   condition2{
  //     true-scope{
  //       occ2
  //     }
  //     false-scope{
  //       ...
  //     }
  //   }
  // }
  // - and fix it to be:
  // loop(iter-1){
  //   condition1{
  //     true-scope{
  //       occ1
  //       setOcc
  //     }
  //     false-scope{
  //       ...
  //       setOcc
  //     }
  //   }
  // }
  // loop(iter-2){
  //   condition2{
  //     true-scope{
  //       waitOcc
  //       occ2
  //     }
  //     false-scope{
  //       waitOcc
  //       ...
  //     }
  //   }
  // }
  if (options.isSiblingIfSyncEnabled() && isBackwardSync(occ1, occ2)) {
    auto *setBranchOcc = occ1->parentOcc;
    auto *setIfOcc =
        setBranchOcc != nullptr ? setBranchOcc->parentOcc : nullptr;
    auto *setCondition = dyn_cast_if_present<Condition>(
        setIfOcc != nullptr ? setIfOcc->op : nullptr);
    if (setCondition == nullptr ||
        setBranchOcc->op != setCondition->getTrueScope())
      setIfOcc = nullptr;

    auto *waitBranchOcc = occ2->parentOcc;
    auto *waitIfOcc =
        waitBranchOcc != nullptr ? waitBranchOcc->parentOcc : nullptr;
    auto *waitCondition = dyn_cast_if_present<Condition>(
        waitIfOcc != nullptr ? waitIfOcc->op : nullptr);
    if (waitCondition == nullptr ||
        waitBranchOcc->op != waitCondition->getTrueScope())
      waitIfOcc = nullptr;
    auto [setLCAOp, waitLCAOp] = OperationBase::getLCAPair(occ1->op, occ2->op);

    auto *expectedSetLCA = setIfOcc != nullptr ? setIfOcc->op : occ1->op;
    auto *expectedWaitLCA = waitIfOcc != nullptr ? waitIfOcc->op : occ2->op;
    bool bothEndpointsInIf = setIfOcc != nullptr && waitIfOcc != nullptr;
    bool areDifferentIfs = bothEndpointsInIf && setIfOcc->op != waitIfOcc->op;
    bool lcaMatchesEndpoints =
        setLCAOp == expectedSetLCA && waitLCAOp == expectedWaitLCA;
    if (bothEndpointsInIf && areDifferentIfs && lcaMatchesEndpoints) {
      ret.setOcc = occ1;
      ret.waitOcc = occ2;
      ret.setWaitInside = true;
      ret.setIfOcc = setIfOcc;
      ret.waitIfOcc = waitIfOcc;
    }
  }

  assert(ret.setOcc->op != nullptr && ret.waitOcc->op != nullptr);
  ret.isOpForwardPair =
      ret.setOcc->op->preOrderIndex < ret.waitOcc->op->preOrderIndex;
  ret.isSetWaitBackwardPair = isBackwardSync(ret.setOcc, ret.waitOcc);
  return ret;
}

std::optional<std::pair<Occurrence *, Occurrence *>>
SyncSolverBase::getFunctionBlockSetWaitOcc(Occurrence *occ1, Occurrence *occ2) {
  assert(occ1 != nullptr && occ2 != nullptr);
  auto *parFunctionBlock1 = occ1->getParentOfType<FunctionBlock>();
  auto *parFunctionBlock2 = occ2->getParentOfType<FunctionBlock>();
  if (parFunctionBlock1 == parFunctionBlock2) {
    return {};
  }
  auto *placeHolderOcc = getScopeBeginPlaceHolderOcc(parFunctionBlock2);
  return std::make_pair(placeHolderOcc, occ2);
}

std::optional<std::pair<Occurrence *, Occurrence *>>
SyncSolverBase::getUnlikelyCondSetWaitOcc(Occurrence *occ1, Occurrence *occ2) {
  assert(occ1 != nullptr && occ2 != nullptr);
  if (auto *unlikelyParCondOcc1 =
          Occurrence::getUnlikelyParentCondition(occ1)) {
    if (!unlikelyParCondOcc1->isProperAncestor(occ2)) {
      auto *parentLoopOcc = Occurrence::getParentloop(unlikelyParCondOcc1);
      if (parentLoopOcc == nullptr || parentLoopOcc->isProperAncestor(occ2)) {
        auto *placeHolderOcc = getScopeEndPlaceHolderOcc(
            occ1->getNthParent(occ1->depth - unlikelyParCondOcc1->depth - 1));
        return std::make_pair(occ1, placeHolderOcc);
      }
    }
  }
  if (auto *unlikelyParCondOcc2 =
          Occurrence::getUnlikelyParentCondition(occ2)) {
    if (!unlikelyParCondOcc2->isProperAncestor(occ1)) {
      auto *parentLoopOcc = Occurrence::getParentloop(unlikelyParCondOcc2);
      if (parentLoopOcc == nullptr || parentLoopOcc->isProperAncestor(occ1)) {
        auto *placeHolderOcc = getScopeBeginPlaceHolderOcc(
            occ2->getNthParent(occ2->depth - unlikelyParCondOcc2->depth - 1));
        return std::make_pair(placeHolderOcc, occ2);
      }
    }
  }
  return {};
}

SetWaitPairInfo
SyncSolverBase::getSetWaitOcc(Occurrence *occ1, Occurrence *occ2,
                              std::optional<EventIdInfo> eventIdInfo) {
  if (auto functionBlockOpt = getFunctionBlockSetWaitOcc(occ1, occ2)) {
    std::tie(occ1, occ2) = functionBlockOpt.value();
  }
  if (auto unlikelyOpt = getUnlikelyCondSetWaitOcc(occ1, occ2)) {
    std::tie(occ1, occ2) = unlikelyOpt.value();
  }
  return getFixedSetWaitOcc(occ1, occ2, eventIdInfo);
}

Occurrence *
SyncSolverBase::getBarrierWaitOcc(Occurrence *occ1, Occurrence *occ2,
                                  std::optional<EventIdInfo> eventIdInfo) {
  auto setWaitPairInfo = getSetWaitOcc(occ1, occ2, eventIdInfo);
  auto [setOcc, waitOcc] =
      std::tie(setWaitPairInfo.setOcc, setWaitPairInfo.waitOcc);
  if (!waitOcc->isProperAncestor(occ2)) {
    return waitOcc;
  }
  auto allParents = occ2->getAllParents();
  while (!allParents.empty() && allParents.back()->isProperAncestor(waitOcc)) {
    allParents.pop_back();
  }
  while (allParents.size() >= 2 &&
         llvm::isa_and_present<Condition>(allParents.back()->op)) {
    allParents.pop_back();
    assert(llvm::isa_and_present<Scope>(allParents.back()->op));
    allParents.pop_back();
  }
  waitOcc = !allParents.empty() ? allParents.back() : occ2;
  return waitOcc;
}

void SyncSolverBase::insertBarrierAllBeforeOcc(Occurrence *occ, bool isUseless,
                                               bool isPersistent) {
  assert(occ != nullptr && occ->op != nullptr);
  auto conflictPair = std::make_unique<ConflictPair>(
      nullptr, nullptr, occ->op, occ->op, occ, occ,
      CorePipeInfo(hivm::TCoreType::CUBE_OR_VECTOR, hivm::PIPE::PIPE_ALL),
      CorePipeInfo(hivm::TCoreType::CUBE_OR_VECTOR, hivm::PIPE::PIPE_ALL),
      occ->startIndex, occ->startIndex);
  conflictPair->isUseless = isUseless;
  conflictPair->isPersistent = isPersistent;
  LLVM_DEBUG(llvm::dbgs() << (isPersistent ? "is-persistent " : "")
                          << occ->op->str(0, false) << ' '
                          << conflictPair->str() << '\n';);
  if (!isPersistent) {
    insertedBarrierAllBefore[occ->op].insert({occ, isUseless});
  }
  insertConflictPair(std::move(conflictPair));
}

void SyncSolverBase::insertBarrierAllBeforeOp(OperationBase *op, bool isUseless,
                                              bool isPersistent) {
  assert(op != nullptr);
  for (auto *occ : opAllOccurrences[op]) {
    insertBarrierAllBeforeOcc(occ, isUseless, isPersistent);
    isUseless = true;
  }
}

void SyncSolverBase::pickAndInsertABarrierAll() {
  assert(!insertedBarrierAllBefore.empty());
  OperationBase *chosenOp = nullptr;
  for (auto &[op, vec] : insertedBarrierAllBefore) {
    if (vec.empty()) {
      continue;
    }
    if (chosenOp == nullptr || chosenOp->preOrderIndex > op->preOrderIndex) {
      chosenOp = op;
    }
  }
  assert(chosenOp != nullptr);
  insertBarrierAllBeforeOp(chosenOp, /*isUseless=*/false,
                           /*isPersistent=*/true);
}

std::unique_ptr<EventIdSolver> &
SyncSolverBase::getEventIdSolverRef(hivm::PIPE pipeSrc, hivm::PIPE pipeDst) {
  if (options.isCrossCoreMode()) {
    pipeSrc = hivm::PIPE::PIPE_UNASSIGNED;
    pipeDst = hivm::PIPE::PIPE_UNASSIGNED;
  }
  auto key = std::make_tuple(pipeSrc, pipeDst);
  if (!eventIdSolver.contains(key)) {
    int64_t eventIdNumMax =
        getHWAvailableEventIdNum(options.syncMode, pipeSrc, pipeDst);
    eventIdSolver[key] = std::make_unique<EventIdSolver>(
        eventIdNumMax, options.roundRobinEventIds);
  }
  return eventIdSolver[key];
}

std::optional<std::pair<Occurrence *, Occurrence *>>
SyncSolverBase::checkAndApplyMmadl0LoopOpt(ConflictPair *conflictPair,
                                           Occurrence *occ1, Occurrence *occ2,
                                           Occurrence *parOcc1,
                                           Occurrence *parOcc2) {
  if (!options.decomposeMmadl1Op) {
    return {};
  }

  // Check if occ->op is an MTE1 load sub-operation of a decomposed Mmad
  auto isMmadL0LoadOp = [](OperationBase *op) -> bool {
    return llvm::isa_and_present<LoadL0AOp, LoadL0BOp, LoadL0AMxOp,
                                 LoadL0BMxOp>(op);
  };

  auto isChildOfMmadLoopOp = [](Occurrence *occ) -> bool {
    return occ->depth >= 2 &&
           llvm::isa_and_present<MmadL1LoopOp, MmadMxL1LoopOp>(
               occ->getNthParent(2)->op);
  };

  if (conflictPair->setCorePipeInfo.pipe == PIPE::PIPE_MTE1 &&
      conflictPair->waitCorePipeInfo.pipe == PIPE::PIPE_MTE2) {
    if (occ1->depth >= 3 && occ1->getNthParent(3) == parOcc1 &&
        isMmadL0LoadOp(occ1->op) && isChildOfMmadLoopOp(occ1)) {
      conflictPair->setOnLastIterOnly = true;
      return std::make_pair(occ1, parOcc2);
    }
  }
  if (conflictPair->setCorePipeInfo.pipe == PIPE::PIPE_MTE2 &&
      conflictPair->waitCorePipeInfo.pipe == PIPE::PIPE_MTE1) {
    if (!conflictPair->isInnerBackwardPair && occ2->depth >= 3 &&
        occ2->getNthParent(3) == parOcc2 && isMmadL0LoadOp(occ2->op) &&
        isChildOfMmadLoopOp(occ2)) {
      conflictPair->waitOnFirstIterOnly = true;
      return std::make_pair(parOcc1, occ2);
    }
  }
  return {};
}

bool SyncSolverBase::reuseCmp(ConflictPair *conflictPair1,
                              ConflictPair *conflictPair2) {
  assert(conflictPair1 != nullptr && conflictPair2 != nullptr);
  assert(conflictPair1->op1 != nullptr && conflictPair1->op2 != nullptr);
  assert(conflictPair2->op1 != nullptr && conflictPair2->op2 != nullptr);
  if (conflictPair1->startIndex != conflictPair2->startIndex) {
    return conflictPair1->startIndex < conflictPair2->startIndex;
  }
  if (conflictPair1->endIndex != conflictPair2->endIndex) {
    return conflictPair1->endIndex > conflictPair2->endIndex;
  }
  if (conflictPair1->op1 != conflictPair2->op1) {
    return conflictPair1->op1->preOrderIndex >
           conflictPair2->op1->preOrderIndex;
  }
  if (conflictPair1->op2 != conflictPair2->op2) {
    return conflictPair1->op2->preOrderIndex >
           conflictPair2->op2->preOrderIndex;
  }
  return false;
}

ConflictPair *SyncSolverBase::getReusableConflictPair(
    ConflictPair *conflictPair,
    const llvm::DenseSet<ConflictPair *> &conflictPairsSet) {
  assert(conflictPair != nullptr);
  ConflictPair *ret = nullptr;
  for (auto *curConflictPair : conflictPairsSet) {
    if (curConflictPair->isBarrier() || curConflictPair->dontReuse) {
      continue;
    }
    if (!checkIntersect(conflictPair, curConflictPair)) {
      continue;
    }
    if (curConflictPair->startIndex >= conflictPair->startIndex) {
      continue;
    }
    if (conflictPair->eventIdInfo.eventIdNum <
        curConflictPair->eventIdInfo.eventIdNum) {
      continue;
    }
    if (conflictPair->eventIdInfo.eventIdNum >
        curConflictPair->eventIdInfo.eventIdNum) {
      if (conflictPair->eventIdInfo.eventIdNum %
          curConflictPair->eventIdInfo.eventIdNum) {
        continue;
      }
    }
    assert(conflictPair->startIndex <= curConflictPair->endIndex);
    assert(curConflictPair->endIndex <= conflictPair->endIndex);
    if (ret == nullptr || reuseCmp(ret, curConflictPair)) {
      ret = curConflictPair;
    }
  }
  return ret;
}

bool SyncSolverBase::reuseConflictPair(ConflictPair *conflictPair,
                                       Occurrence *scopeOcc1,
                                       Occurrence *scopeOcc2) {
  if (conflictPair->eventIdInfo.poolSlotSyncInfo)
    return false;
  if (!options.reuseSyncPairToSaveEventIds) {
    return false;
  }
  if (conflictPair->isBarrier()) {
    return false;
  }
  if (!barrierAllPairs.empty()) {
    return false;
  }

  ConflictPair *oldReusedConflictPair = nullptr;
  if (conflictPair->isUseless) {
    auto it = replacedWithReusableSyncedPairs.find(
        {conflictPair->backwardSyncLoopOp, conflictPair->op1, conflictPair->op2,
         conflictPair->setCorePipeInfo, conflictPair->waitCorePipeInfo});
    if (it != replacedWithReusableSyncedPairs.end()) {
      oldReusedConflictPair = it->second;
    }
  }

#ifndef NDEBUG
  if (!conflictPair->isUseless) {
    auto key = std::make_tuple(
        conflictPair->backwardSyncLoopOp, conflictPair->op1, conflictPair->op2,
        conflictPair->setCorePipeInfo, conflictPair->waitCorePipeInfo);
    assert(!replacedWithReusableSyncedPairs.contains(key));
  }
#endif

  if (conflictPair->isUseless && oldReusedConflictPair == nullptr) {
    return false;
  }

  auto corePipeSrc = conflictPair->setCorePipeInfo;
  auto corePipeDst = conflictPair->waitCorePipeInfo;

  if (oldReusedConflictPair == nullptr) {
    if (!reusePairs.contains({corePipeSrc, corePipeDst}) ||
        reusePairs[{corePipeSrc, corePipeDst}] <=
            reusedPairs[{corePipeSrc, corePipeDst}]) {
      return false;
    }
  }

  assert(reusePairs.contains(std::make_tuple(corePipeSrc, corePipeDst)));
  assert(reusePairs[std::make_tuple(corePipeSrc, corePipeDst)] >=
         reusedPairs[std::make_tuple(corePipeSrc, corePipeDst)]);

  ConflictPair *opt1 = nullptr;
  ConflictPair *opt2 = nullptr;
  ConflictPair *opt3 = nullptr;
  ConflictPair *opt4 = nullptr;
  ConflictPair *opt5 = nullptr;
  ConflictPair *opt6 = nullptr;

  auto it1 = scopeOccChosenConflicts.find(scopeOcc1);
  auto it2 = scopeOccChosenConflicts.find(scopeOcc2);
  auto it3 = scopeOccPairChosenConflicts.find({scopeOcc1, scopeOcc2});
  auto it4 = persistentScopeOccChosenConflicts.find(scopeOcc1);
  auto it5 = persistentScopeOccChosenConflicts.find(scopeOcc2);
  auto it6 = persistentScopeOccPairChosenConflicts.find({scopeOcc1, scopeOcc2});

  if (it1 != scopeOccChosenConflicts.end()) {
    opt1 = getReusableConflictPair(conflictPair, it1->second);
  }
  if (it2 != scopeOccChosenConflicts.end()) {
    opt2 = getReusableConflictPair(conflictPair, it2->second);
  }
  if (it3 != scopeOccPairChosenConflicts.end()) {
    opt3 = getReusableConflictPair(conflictPair, it3->second);
  }
  if (it4 != persistentScopeOccChosenConflicts.end()) {
    opt4 = getReusableConflictPair(conflictPair, it4->second);
  }
  if (it5 != persistentScopeOccChosenConflicts.end()) {
    opt5 = getReusableConflictPair(conflictPair, it5->second);
  }
  if (it6 != persistentScopeOccPairChosenConflicts.end()) {
    opt6 = getReusableConflictPair(conflictPair, it6->second);
  }

  ConflictPair *reusableConflictPair = nullptr;
  for (auto *opt : {opt1, opt2, opt3, opt4, opt5, opt6}) {
    if (opt != nullptr) {
      if (reusableConflictPair == nullptr ||
          reuseCmp(reusableConflictPair, opt)) {
        reusableConflictPair = opt;
      }
    }
  }

  if (reusableConflictPair == nullptr) {
    return false;
  }

  DEBUG_WITH_TYPE("gss-sync-solver-reuse", {
    llvm::dbgs() << "reuse: " << conflictPair->str() << '\n';
    llvm::dbgs() << "with: " << reusableConflictPair->str() << '\n';
  });

  assert(reusableConflictPair->startIndex < conflictPair->startIndex);
  assert(reusableConflictPair->endIndex <= conflictPair->endIndex);
  auto clonedConflictPair = reusableConflictPair->clone();
  clonedConflictPair->setOp = conflictPair->setOp;
  clonedConflictPair->setOcc = conflictPair->setOcc;
  clonedConflictPair->startIndex = conflictPair->startIndex;
  clonedConflictPair->setOnLastIterOnly = false;

  if (!conflictPair->isUseless) {
    memorizeReusedSyncedPair(conflictPair, clonedConflictPair.get());
  }

  DEBUG_WITH_TYPE("gss-sync-solver-reuse", {
    if (oldReusedConflictPair != nullptr) {
      llvm::dbgs() << "old-reuse: " << oldReusedConflictPair->str() << '\n';
    }
  });

  if (oldReusedConflictPair != nullptr) {
    assert(oldReusedConflictPair->op1 == clonedConflictPair->op1);
    assert(oldReusedConflictPair->op2 == clonedConflictPair->op2);
    assert(oldReusedConflictPair->waitOp == clonedConflictPair->waitOp);
  }

  if (!conflictPair->isUseless) {
    reusedPairs[{corePipeSrc, corePipeDst}] += 1;
  }

  eraseConflictPair(reusableConflictPair);
  insertConflictPair(std::move(clonedConflictPair));
  return true;
}

bool SyncSolverBase::checkRepeatMultiBufferFlagId(ConflictPair *conflictPair) {
  if (!options.enableRepeatFlagIdFeat) {
    return false;
  }
  if (conflictPair->eventIdInfo.cannotRepeatFlagId) {
    return false;
  }
  if (!conflictPair->isSetWaitBackwardPair ||
      conflictPair->eventIdInfo.eventIdNum <= 1 ||
      conflictPair->eventIdInfo.eventIdRepeatNum > 1 ||
      conflictPair->movedToOuterLoop) {
    return false;
  }
  auto [setOcc, waitOcc] =
      std::tie(conflictPair->setOcc, conflictPair->waitOcc);
  auto *backwardSyncLoopOcc = conflictPair->backwardSyncLoopOcc;
  assert(backwardSyncLoopOcc != nullptr);
  if (auto *parCondOcc1 = setOcc->getParentOfType<Condition>()) {
    if (!parCondOcc1->isProperAncestor(backwardSyncLoopOcc)) {
      return false;
    }
  }
  if (auto *parCondOcc2 = waitOcc->getParentOfType<Condition>()) {
    if (!parCondOcc2->isProperAncestor(backwardSyncLoopOcc)) {
      return false;
    }
  }
  return true;
}

bool SyncSolverBase::checkSkipCVPreloadingPair(Occurrence *occ1,
                                               Occurrence *occ2) {
  assert(occ1 != nullptr && occ2 != nullptr);
  assert(occ1->op != nullptr && occ2->op != nullptr);
  if (isBackwardSync(occ1, occ2)) {
    return false;
  }
  auto [parOcc1, parOcc2] = Occurrence::getLCAPair(occ1, occ2);
  assert(parOcc1 != nullptr && parOcc2 != nullptr);
  auto *scopeOp1 = dyn_cast<Scope>(parOcc1->op);
  auto *scopeOp2 = dyn_cast<Scope>(parOcc2->op);
  if (scopeOp1 != nullptr && scopeOp2 != nullptr) {
    if (scopeOp1->preloadNum.has_value() && scopeOp2->preloadNum.has_value()) {
      assert(scopeOp1 != scopeOp2);
      // A preload stage may be split across multiple scopes. Dependencies
      // between those scopes still need synchronization within the stage.
      return *scopeOp1->preloadNum != *scopeOp2->preloadNum;
    }
  }
  return false;
}

bool SyncSolverBase::checkPoolSlotCoveredConflict(RWOperation *rwOp1,
                                                  RWOperation *rwOp2,
                                                  CorePipeInfo corePipeSrc,
                                                  CorePipeInfo corePipeDst) {
  if (!options.enablePoolSlotSync)
    return false;
  auto hasPoolSlotAccess = [](RWOperation *op) {
    return llvm::any_of(op->readMemInfo,
                        [](const MemInfo &info) {
                          return info.poolSlotInfo.has_value();
                        }) ||
           llvm::any_of(op->writeMemInfo, [](const MemInfo &info) {
             return info.poolSlotInfo.has_value();
           });
  };
  if (!hasPoolSlotAccess(rwOp1) || !hasPoolSlotAccess(rwOp2))
    return false;
  auto getPipeInfo = [](RWOperation *op, const MemInfo *info) {
    bool write = llvm::any_of(
        op->writeMemInfo, [&](const MemInfo &entry) { return &entry == info; });
    return CorePipeInfo(
        info->coreType.value_or(op->coreType),
        info->pipe.value_or(write ? op->pipeWrite : op->pipeRead));
  };
  auto samePool = [](const PoolSlotInfo &info1, const PoolSlotInfo &info2) {
    if (info1.poolId.has_value() && info2.poolId.has_value())
      return info1.poolId == info2.poolId;
    return info1.root == info2.root;
  };
  return llvm::all_of(getMemInfoConflict(rwOp1, rwOp2), [&](auto conflict) {
    auto pipes = getFixedCorePipeInfoPair(getPipeInfo(rwOp1, conflict.first),
                                          getPipeInfo(rwOp2, conflict.second));
    // Conflicts on other pipe edges are unaffected by the slot-protocol
    // coverage check.
    if (pipes != std::make_pair(corePipeSrc, corePipeDst))
      return true;
    if (!conflict.first->poolSlotInfo || !conflict.second->poolSlotInfo ||
        !samePool(*conflict.first->poolSlotInfo,
                  *conflict.second->poolSlotInfo))
      return false;
    // L1 padding writes keep ordinary GSS protection and are not covered by
    // the slot protocol (only the consumer-read -> next-round padding
    // rewrite direction keeps ordinary sync; the Ready following a padding
    // write is covered by the DMA's Ready-set).
    RWOperation *mte2Side =
        pipes.first.pipe == hivm::PIPE::PIPE_MTE2 ? rwOp1 : rwOp2;
    if (isa<hivm::VBrcOp>(mte2Side->op) && mte2Side == rwOp2)
      return false;
    return true;
  });
}

// TODO: refactor handleSetWaitConflict and split it into 3 cases (intra-core,
// cross-core, cv).
ConflictPair *SyncSolverBase::handleSetWaitConflict(
    Occurrence *occ1, Occurrence *occ2, CorePipeInfo corePipeSrc,
    CorePipeInfo corePipeDst, EventIdInfo eventIdInfo,
    SetWaitPairInfo setWaitPairInfo, bool isUseless) {
  assert(occ1 != nullptr && occ2 != nullptr);
  auto *rwOp1 = llvm::dyn_cast_if_present<RWOperation>(occ1->op);
  auto *rwOp2 = llvm::dyn_cast_if_present<RWOperation>(occ2->op);
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  // The slot protocol already covers dependencies between accesses of one
  // pool group: such ordinary candidates no longer emit their own sync,
  // avoiding ID contention with Ready/Free events (the legacy
  // BufferPoolSync::covers equivalent).
  if (!eventIdInfo.poolSlotSyncInfo &&
      checkPoolSlotCoveredConflict(rwOp1, rwOp2, corePipeSrc, corePipeDst))
    return nullptr;
  assert(corePipeSrc != corePipeDst);
  assert(tempInsertedConflictPairs.empty());

  auto [setOcc, waitOcc] =
      std::tie(setWaitPairInfo.setOcc, setWaitPairInfo.waitOcc);
  if (setWaitPairInfo.isCVPreloading) {
    if (checkSkipCVPreloadingPair(occ1, occ2)) {
      return nullptr;
    }
  }

  assert((!setWaitPairInfo.isOpForwardPair ||
          !setWaitPairInfo.isSetWaitBackwardPair) ||
         setWaitPairInfo.isCVPipelining || setWaitPairInfo.isCVPreloading ||
         setWaitPairInfo.setWaitInside || options.enableUnitFlagFeature);

  bool movedToOuterLoop{false};
  Loop *parentLCALoopOp{nullptr};
  Occurrence *parentLCALoopOcc{nullptr};
  Occurrence *parentLCALoopBeforePHOcc{nullptr};
  Occurrence *parentLCALoopAfterPHOcc{nullptr};

  // calc norm scope occs
  Occurrence *parOcc1 = setOcc->parentOcc;
  Occurrence *parOcc2 = waitOcc->parentOcc;
  if (setWaitPairInfo.isCVPipelining) {
    parOcc1 = setOcc->getNthParent(3);
    parOcc2 = waitOcc->getNthParent(3);
  } else if (setWaitPairInfo.isCVPreloading) {
    parOcc1 = setWaitPairInfo.setPreloadScopeOcc;
    parOcc2 = setWaitPairInfo.waitPreloadScopeOcc;
    assert(parOcc1 != nullptr && parOcc2 != nullptr);
    assert(cast<Scope>(parOcc1->op)->preloadNum.has_value() &&
           cast<Scope>(parOcc2->op)->preloadNum.has_value());
  }
  assert(parOcc1->op == parOcc2->op || setWaitPairInfo.isCVPreloading ||
         setWaitPairInfo.setWaitInside);

  // create set/wait conflict-pair
  auto conflictPair = std::make_unique<ConflictPair>(
      rwOp1, rwOp2, setOcc->op, waitOcc->op, setOcc, waitOcc, corePipeSrc,
      corePipeDst, setOcc->endIndex, waitOcc->startIndex);
  auto *newConflictPair = conflictPair.get();
  assert(conflictPair->startIndex <= conflictPair->endIndex);
  conflictPair->isOccBackwardPair = isBackwardSync(occ1, occ2);
  conflictPair->isSetWaitBackwardPair = setWaitPairInfo.isSetWaitBackwardPair;
  conflictPair->isInnerBackwardPair =
      !setWaitPairInfo.isOpForwardPair && setWaitPairInfo.isSetWaitBackwardPair;
  conflictPair->isUseless = isUseless;
  conflictPair->eventIdInfo = eventIdInfo;
  // Slot events cover only exact pool-slot conflicts; they must not be
  // reused or used to prune other memory conflicts.
  conflictPair->couldNotRun = eventIdInfo.poolSlotSyncInfo.has_value();
  conflictPair->dontReuse = eventIdInfo.poolSlotSyncInfo.has_value();
  conflictPair->setWaitPairInfo = setWaitPairInfo;
  conflictPair->parOcc1 = parOcc1;
  conflictPair->parOcc2 = parOcc2;
  conflictPair->setWaitPairInside = setWaitPairInfo.setWaitInside;
  conflictPair->setIfOcc = setWaitPairInfo.setIfOcc;
  conflictPair->waitIfOcc = setWaitPairInfo.waitIfOcc;

  // TODO: refactor this so it doesn't need to take conflict-pair as input.
  applyCustomMacroPinnedEventId(*conflictPair, rwOp1, rwOp2, corePipeSrc.pipe,
                                corePipeDst.pipe);
  if (conflictPair->pinnedEventId &&
      conflictPair->eventIdInfo.eventIdNum != 1) {
    conflictPair->eventIdInfo = EventIdInfo(1);
  }

  // calc parent-loop occ (for backward pairs)
  if (conflictPair->isOccBackwardPair || eventIdInfo.poolSlotSyncInfo) {
    auto [parOcc1, parOcc2] = Occurrence::getLCAPair(occ1, occ2);
    assert(parOcc1 != nullptr && parOcc2 != nullptr);

    parentLCALoopOcc =
        eventIdInfo.poolSlotSyncInfo
            ? occ1->getParentWithOp(eventIdInfo.poolSlotSyncInfo->loop)
            : parOcc1->getParentOfType<Loop>();
    if (moveBackwardSyncPairsToOutmostLoop && !eventIdInfo.poolSlotSyncInfo) {
      while (auto *grandParentLoopOcc =
                 parentLCALoopOcc->getParentOfType<Loop>()) {
        movedToOuterLoop = true;
        parentLCALoopOcc = grandParentLoopOcc;
      }
    }
    assert(parentLCALoopOcc != nullptr);

    parentLCALoopOp = llvm::dyn_cast<Loop>(parentLCALoopOcc->op);
    assert(parentLCALoopOp != nullptr);

    parentLCALoopBeforePHOcc = tryGetBeforePlaceHolderOcc(parentLCALoopOcc);
    assert(parentLCALoopBeforePHOcc != nullptr);
    parentLCALoopAfterPHOcc = tryGetAfterPlaceHolderOcc(parentLCALoopOcc);
    assert(parentLCALoopAfterPHOcc != nullptr);
  }
  if (conflictPair->isSetWaitBackwardPair) {
    conflictPair->movedToOuterLoop = movedToOuterLoop;
    conflictPair->backwardSyncLoopOcc = parentLCALoopOcc;
    conflictPair->backwardSyncLoopOp = parentLCALoopOp;
  }

  // modify set/wait pairs for mmadl opt
  if (auto setWaitOccs = checkAndApplyMmadl0LoopOpt(conflictPair.get(), occ1,
                                                    occ2, setOcc, waitOcc)) {
    std::tie(setOcc, waitOcc) = setWaitOccs.value();
    conflictPair->updateSetWaitOccs(setOcc, waitOcc);
  }

  bool keepMultiEventId =
      conflictPair->eventIdInfo.cvPipeliningInfo.has_value() ||
      conflictPair->eventIdInfo.cvPreloadingInfo.has_value() ||
      conflictPair->eventIdInfo.poolSlotSyncInfo.has_value();
  if (!conflictPair->eventIdInfo.poolSlotSyncInfo &&
      (!conflictPair->isInnerBackwardPair ||
       (!keepMultiEventId &&
        disabledMultiEventIdPairs.contains({corePipeSrc, corePipeDst})))) {
    conflictPair->eventIdInfo = EventIdInfo(1);
  }
  if (checkRepeatMultiBufferFlagId(conflictPair.get())) {
    conflictPair->eventIdInfo.repeatEventId();
  }

  // try reusing existing conflict-pair
  if (reuseConflictPair(conflictPair.get(), parOcc1, parOcc2)) {
    return nullptr;
  }

  // get event-id-solver
  auto &curEventIdSolver = getEventIdSolverRef(
      conflictPair->setCorePipeInfo.pipe, conflictPair->waitCorePipeInfo.pipe);
  curEventIdSolver->pushActionNone();

  // get event-id-node
  if (auto *oldEventIdNode = getOldEventIdNodeIfExists(conflictPair.get())) {
    conflictPair->eventIdNode = oldEventIdNode;
    curEventIdSolver->insertConflictPair(oldEventIdNode, conflictPair.get());
  } else {
    bool reversedPriority = false;
    // Pool nodes do not reverse ID selection, keeping the same low-to-high
    // allocation as ordinary forward nodes.
    if (conflictPair->isInnerBackwardPair &&
        !conflictPair->eventIdInfo.poolSlotSyncInfo) {
      // Reverse the default ordering only when both occurrences are direct
      // children of the LCA loop occurrence; this identifies an intra-loop
      // backward relation at the same nesting level.
      if (Occurrence::getParentloop(occ1) == parentLCALoopOcc &&
          Occurrence::getParentloop(occ2) == parentLCALoopOcc) {
        reversedPriority = true;
      }
    }
    conflictPair->eventIdNode = curEventIdSolver->createNode(
        conflictPair.get(), conflictPair->eventIdInfo.eventIdNum,
        reversedPriority);
  }
  assert(conflictPair->eventIdNode != nullptr);

  auto checkColorable = [&]() -> bool {
    if (curEventIdSolver->isColorable()) {
      return true;
    }
    if (conflictPair->eventIdInfo.poolSlotSyncInfo) {
      poolSlotSyncFailed = true;
      conflictPair->eventIdInfo.poolSlotSyncInfo->loop->op->emitError(
          "insufficient event IDs for buffer pool of size ")
          << conflictPair->eventIdInfo.eventIdNum;
      tempInsertedConflictPairs.clear();
      curEventIdSolver->undoActions();
      return false;
    }
    LLVM_DEBUG(llvm::dbgs() << "will-be-converted-to-barrier-all "
                            << conflictPair->str() << '\n';);
    auto *waitOcc = getBarrierWaitOcc(occ1, occ2);
    insertBarrierAllBeforeOp(waitOcc->op, conflictPair->isUseless,
                             /*isPersistent=*/false);
    barrierAllPairs.insert({corePipeSrc, corePipeDst});
    tempInsertedConflictPairs.clear();
    curEventIdSolver->undoActions();
    return false;
  };

  // add conflict-pair to event-id-solver
  insertTempConflictPair(conflictPair.get());
  auto intersectingEventIdNodes =
      getIntersectingEventIdNodes(conflictPair.get());
  curEventIdSolver->addConflicts(conflictPair->eventIdNode,
                                 intersectingEventIdNodes);
  if (!checkColorable()) {
    return nullptr;
  }

  LLVM_DEBUG({
    llvm::dbgs() << conflictPair->str() << '\n';
    if (parentLCALoopOcc != nullptr) {
      llvm::dbgs() << parentLCALoopOcc->op->str(0, false) << '\n';
    }
  });

  // add extra conflict-pairs to cover liveliness ranges for ids (for backward
  // pairs)
  llvm::SmallVector<std::unique_ptr<ConflictPair>> extraConflictPairs;
  auto insertExtraConflictPairOnScopes =
      [&](Occurrence *setOcc, Occurrence *waitOcc, Occurrence *setParentScope,
          Occurrence *waitParentScope, bool couldNotRun) -> bool {
    assert(setOcc != nullptr && waitOcc != nullptr);
    assert(setParentScope != nullptr && waitParentScope != nullptr);
    auto extraConflictPair = conflictPair->clone(setOcc, waitOcc);
    extraConflictPair->parOcc1 = setParentScope;
    extraConflictPair->parOcc2 = waitParentScope;
    extraConflictPair->isUseless = true;
    extraConflictPair->dontReuse = true;
    extraConflictPair->couldNotRun =
        couldNotRun || eventIdInfo.poolSlotSyncInfo.has_value();
    LLVM_DEBUG({
      llvm::dbgs() << "extra-conflict-pair: " << extraConflictPair->str()
                   << "\n";
    });
    curEventIdSolver->insertConflictPair(conflictPair->eventIdNode,
                                         extraConflictPair.get());
    insertTempConflictPair(extraConflictPair.get());
    auto intersectingEventIdNodes =
        getIntersectingEventIdNodes(extraConflictPair.get());
    curEventIdSolver->addConflicts(extraConflictPair->eventIdNode,
                                   intersectingEventIdNodes);
    if (!checkColorable()) {
      return false;
    }
    extraConflictPairs.push_back(std::move(extraConflictPair));
    return true;
  };
  auto insertExtraConflictPair = [&](Occurrence *setOcc, Occurrence *waitOcc,
                                     Occurrence *parentScope,
                                     bool couldNotRun) -> bool {
    return insertExtraConflictPairOnScopes(setOcc, waitOcc, parentScope,
                                           parentScope, couldNotRun);
  };
  // A linearized copy of the parent loop never yields this pair as backward,
  // so every reservation below is repeated on each of them.
  llvm::ArrayRef<Occurrence *> linearLoopOccs;
  if (parentLCALoopOcc != nullptr) {
    linearLoopOccs = parentLCALoopOcc->linearizedLoopOccs;
  }
  // A null endpoint means the copy's before or after placeholder, any other
  // one is mapped into the copy.
  auto reserveOnLinearCopies = [&](Occurrence *setEnd, Occurrence *waitEnd,
                                   bool couldNotRun) -> bool {
    for (auto *linearLoopOcc : linearLoopOccs) {
      auto toLinear = [&](Occurrence *occ) {
        return getCounterpartOcc(occ, parentLCALoopOcc, linearLoopOcc,
                                 /*lastIter=*/false);
      };
      // Both placeholders sit outside the loop, so a range between them lives
      // in its parent scope; any other range has an end inside the loop.
      if (!insertExtraConflictPair(
              setEnd != nullptr ? toLinear(setEnd)
                                : tryGetBeforePlaceHolderOcc(linearLoopOcc),
              waitEnd != nullptr ? toLinear(waitEnd)
                                 : tryGetAfterPlaceHolderOcc(linearLoopOcc),
              setEnd == nullptr && waitEnd == nullptr ? linearLoopOcc->parentOcc
                                                      : linearLoopOcc,
              couldNotRun)) {
        return false;
      }
    }
    return true;
  };
  if (conflictPair->isOccBackwardPair && !conflictPair->isSetWaitBackwardPair) {
    // Occurrence conflict is backward, but the inserted set/wait pair is
    // forward because it sits in the first or last iteration (e.g. unlikely
    // conditions). Insert a useless conflict pair on the opposite iteration so
    // the event id stays live across the wrap-around.
    if (isFirstIterOcc(setOcc, parentLCALoopOcc)) {
      auto *setOccLastIter = getLastIterOcc(setOcc, parentLCALoopOcc);
      auto *waitOccLastIter = getLastIterOcc(waitOcc, parentLCALoopOcc);
      if (!insertExtraConflictPair(setOccLastIter, waitOccLastIter,
                                   parentLCALoopOcc,
                                   /*couldNotRun=*/true)) {
        return nullptr;
      }
    }
    if (isLastIterOcc(setOcc, parentLCALoopOcc)) {
      auto *setOccFirstIter = getFirstIterOcc(setOcc, parentLCALoopOcc);
      auto *waitOccFirstIter = getFirstIterOcc(waitOcc, parentLCALoopOcc);
      if (!insertExtraConflictPair(setOccFirstIter, waitOccFirstIter,
                                   parentLCALoopOcc,
                                   /*couldNotRun=*/true)) {
        return nullptr;
      }
    }
    if (isFirstIterOcc(setOcc, parentLCALoopOcc) ||
        isLastIterOcc(setOcc, parentLCALoopOcc)) {
      if (!reserveOnLinearCopies(setOcc, waitOcc, /*couldNotRun=*/true)) {
        return nullptr;
      }
    }
  }
  if (conflictPair->isSetWaitBackwardPair || eventIdInfo.poolSlotSyncInfo) {
    bool insertOuterBwdConflictPair = eventIdInfo.poolSlotSyncInfo.has_value();
    if (conflictPair->eventIdInfo.getEventIdNum() > 1) {
      insertOuterBwdConflictPair = true;
    } else if (options.isCrossCoreMode()) {
      if (setOcc->parentOcc == nullptr ||
          setOcc->parentOcc->parentOcc == nullptr ||
          setOcc->parentOcc->parentOcc->op != parentLCALoopOp) {
        insertOuterBwdConflictPair = true;
      } else if (waitOcc->parentOcc == nullptr ||
                 waitOcc->parentOcc->parentOcc == nullptr ||
                 waitOcc->parentOcc->parentOcc->op != parentLCALoopOp) {
        insertOuterBwdConflictPair = true;
      }
    }
    if (insertOuterBwdConflictPair) {
      // Reserve the entire scheduling loop for both pool banks. Ready can
      // remain signaled across iterations when the consumer is delayed.
      if (!insertExtraConflictPair(parentLCALoopBeforePHOcc,
                                   parentLCALoopAfterPHOcc,
                                   parentLCALoopOcc->parentOcc,
                                   options.moveOutAndMergeBackwardSyncPairs)) {
        return nullptr;
      }
      if (!reserveOnLinearCopies(/*setEnd=*/nullptr, /*waitEnd=*/nullptr,
                                 options.moveOutAndMergeBackwardSyncPairs)) {
        return nullptr;
      }
    }
  }
  if (conflictPair->isInnerBackwardPair) {
    // insert header/footer useless conflictPairs to reserve the eventIds.
    auto *loopOpOcc1 = getFirstIterOcc(waitOcc, parentLCALoopOcc);
    auto *loopOpOcc2 = getLastIterOcc(setOcc, parentLCALoopOcc);
    if (!insertExtraConflictPair(parentLCALoopBeforePHOcc, loopOpOcc1,
                                 parentLCALoopOcc, /*couldNotRun=*/true)) {
      return nullptr;
    }
    if (!insertExtraConflictPair(loopOpOcc2, parentLCALoopAfterPHOcc,
                                 parentLCALoopOcc, /*couldNotRun=*/true)) {
      return nullptr;
    }
    if (!reserveOnLinearCopies(/*setEnd=*/nullptr, waitOcc,
                               /*couldNotRun=*/true) ||
        !reserveOnLinearCopies(setOcc, /*waitEnd=*/nullptr,
                               /*couldNotRun=*/true)) {
      return nullptr;
    }
  }
  if (setWaitPairInfo.setWaitInside) {
    for (auto [extraSetOcc, extraWaitOcc, setParentOcc, waitParentOcc,
               couldNotRun] :
         buildSiblingIfExtraConflictOccs(setWaitPairInfo, *conflictPair, setOcc,
                                         waitOcc)) {
      if (!insertExtraConflictPairOnScopes(extraSetOcc, extraWaitOcc,
                                           setParentOcc, waitParentOcc,
                                           couldNotRun)) {
        return nullptr;
      }
    }
  }
  // memorize conflict-pair for future reuse of event-id-node
  memorizeSyncedPair(conflictPair.get());

  // clear event-id-solver action-stack
  tempInsertedConflictPairs.clear();
  curEventIdSolver->clearActionStack();

  // add created conflict-pairs to the list of chosen-conflicts
  insertConflictPair(std::move(conflictPair));
  for (auto &extraConflictPair : extraConflictPairs) {
    insertConflictPair(std::move(extraConflictPair));
  }
  return newConflictPair;
}

ConflictPair *SyncSolverBase::handleBarrierConflict(
    Occurrence *occ1, Occurrence *occ2, CorePipeInfo corePipeSrc,
    CorePipeInfo corePipeDst, EventIdInfo eventIdInfo, bool isUseless) {
  assert(occ1 != nullptr && occ2 != nullptr);
  auto *rwOp1 = llvm::dyn_cast_if_present<RWOperation>(occ1->op);
  auto *rwOp2 = llvm::dyn_cast_if_present<RWOperation>(occ2->op);
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  // Barriers between accesses of one pool group are likewise covered by
  // the slot protocol.
  if (checkPoolSlotCoveredConflict(rwOp1, rwOp2, corePipeSrc, corePipeDst))
    return nullptr;

  assert(corePipeSrc == corePipeDst);
  if (corePipeSrc.pipe == hivm::PIPE::PIPE_S) {
    return nullptr;
  }
  if (options.isRegBasedArch) {
    if (corePipeSrc.pipe == hivm::PIPE::PIPE_V) {
      return nullptr;
    }
  }
  if (corePipeSrc.pipe == hivm::PIPE::PIPE_M) {
    isUseless = true;
  }

  eventIdInfo.setEventIdNum(1);
  auto *waitOcc = getBarrierWaitOcc(occ1, occ2, eventIdInfo);

  auto conflictPair = std::make_unique<ConflictPair>(
      rwOp1, rwOp2, waitOcc->op, waitOcc->op, waitOcc, waitOcc, corePipeSrc,
      corePipeDst, waitOcc->startIndex, waitOcc->startIndex);
  auto *newConflictPair = conflictPair.get();
  conflictPair->isUseless = isUseless;
  conflictPair->isOccBackwardPair = isBackwardSync(occ1, occ2);
  assert(conflictPair->startIndex <= conflictPair->endIndex);

  LLVM_DEBUG({ llvm::dbgs() << conflictPair->str() << '\n'; });

  // calc the loop occ whose body copies this barrier is mirrored into
  Occurrence *parentLCALoopOcc{nullptr};
  if (occ1 != occ2) {
    auto [parOcc1, parOcc2] = Occurrence::getLCAPair(occ1, occ2);
    assert(parOcc1 != nullptr && parOcc2 != nullptr);

    parentLCALoopOcc = parOcc1->getParentOfType<Loop>();
  }
  if (conflictPair->isOccBackwardPair) {
    assert(parentLCALoopOcc != nullptr);
    assert(llvm::isa_and_present<Loop>(parentLCALoopOcc->op));
  }

  auto insertExtraConflictPair = [&](Occurrence *waitOcc) {
    assert(waitOcc != nullptr);
    auto extraConflictPair = conflictPair->cloneBarrier(waitOcc);
    extraConflictPair->isUseless = true;
    LLVM_DEBUG({
      llvm::dbgs() << "extra-conflict-pair: " << extraConflictPair->str()
                   << "\n";
    });
    insertConflictPair(std::move(extraConflictPair));
  };
  if (conflictPair->isOccBackwardPair) {
    if (isFirstIterOcc(waitOcc, parentLCALoopOcc)) {
      insertExtraConflictPair(getLastIterOcc(waitOcc, parentLCALoopOcc));
    }
    if (isLastIterOcc(waitOcc, parentLCALoopOcc)) {
      insertExtraConflictPair(getFirstIterOcc(waitOcc, parentLCALoopOcc));
    }
  }
  // Every linearized copy runs this barrier too, so give it one as well. The
  // copy has to carry the same barriers as the split loop: a copy short of one
  // both invites redundant sync and lets a later useless barrier claim a pipe
  // the real body never drains.
  if (parentLCALoopOcc != nullptr && parentLCALoopOcc->isAncestor(waitOcc)) {
    for (auto *linearLoopOcc : parentLCALoopOcc->linearizedLoopOccs) {
      insertExtraConflictPair(getCounterpartOcc(waitOcc, parentLCALoopOcc,
                                                linearLoopOcc,
                                                /*lastIter=*/false));
    }
  }

  insertConflictPair(std::move(conflictPair));
  return newConflictPair;
}

ConflictPair *SyncSolverBase::handleUnitFlagConflict(
    Occurrence *occ1, Occurrence *occ2, CorePipeInfo corePipeSrc,
    CorePipeInfo corePipeDst, UnitFlagInfo unitFlagInfo, bool isUseless) {
  assert(occ1 != nullptr && occ2 != nullptr);
  auto *rwOp1 = llvm::dyn_cast_if_present<RWOperation>(occ1->op);
  auto *rwOp2 = llvm::dyn_cast_if_present<RWOperation>(occ2->op);
  assert(rwOp1 != nullptr && rwOp2 != nullptr);
  if (checkPoolSlotCoveredConflict(rwOp1, rwOp2, corePipeSrc, corePipeDst))
    return nullptr;
  assert(corePipeSrc != corePipeDst);

  auto *setOcc = occ1;
  auto *waitOcc = occ2;
  Occurrence *parOcc1 = setOcc->parentOcc;
  Occurrence *parOcc2 = waitOcc->parentOcc;
  if (isa<MmadL0Operation>(setOcc->op)) {
    parOcc1 = parOcc1->getNthParent(3);
    parOcc1 = parOcc1->parentOcc;
  }
  if (isa<MmadL0Operation>(waitOcc->op)) {
    parOcc2 = parOcc2->getNthParent(3);
    parOcc2 = parOcc2->parentOcc;
  }

  auto conflictPair = std::make_unique<ConflictPair>(
      rwOp1, rwOp2, setOcc->op, waitOcc->op, setOcc, waitOcc, corePipeSrc,
      corePipeDst, setOcc->endIndex, waitOcc->startIndex);
  auto *newConflictPair = conflictPair.get();
  assert(conflictPair->startIndex <= conflictPair->endIndex);

  conflictPair->isUseless = true;
  conflictPair->dontReuse = true;
  conflictPair->replacedWithUnitFlag = true;
  conflictPair->dontCheckForConflict = true;
  conflictPair->isInnerBackwardPair = isBackwardSync(setOcc, waitOcc);
  conflictPair->parOcc1 = parOcc1;
  conflictPair->parOcc2 = parOcc2;

#ifndef NDEBUG
  Occurrence *parentLCALoopOcc{nullptr};
  if (conflictPair->isInnerBackwardPair) {
    auto [parOcc1, parOcc2] = Occurrence::getLCAPair(occ1, occ2);
    assert(parOcc1 != nullptr && parOcc2 != nullptr);
    parentLCALoopOcc = Occurrence::getParentloop(parOcc1);
    assert(parentLCALoopOcc != nullptr);
  }

  LLVM_DEBUG({
    llvm::dbgs() << conflictPair->str() << '\n';
    if (parentLCALoopOcc != nullptr) {
      llvm::dbgs() << parentLCALoopOcc->op->str(0, false) << '\n';
    }
  });
#endif

  occ1->unitFlagInfo.conflictPairIdAsSet = conflictPair->id;
  occ2->unitFlagInfo.conflictPairIdAsWait = conflictPair->id;

  occ1->unitFlagInfo.merge(unitFlagInfo, occ1, occ2,
                           /*asSet=*/true, /*asWait=*/false);
  occ2->unitFlagInfo.merge(unitFlagInfo, occ1, occ2,
                           /*asSet=*/false, /*asWait=*/true);
  if (!isUseless) {
    rwOp1->mergedUnitFlagInfo.merge(unitFlagInfo, /*asSet=*/true,
                                    /*asWait=*/false);
    rwOp2->mergedUnitFlagInfo.merge(unitFlagInfo, /*asSet=*/false,
                                    /*asWait=*/true);
  }

  insertConflictPair(std::move(conflictPair));
  return newConflictPair;
}

std::vector<ConflictPair *> SyncSolverBase::getAllChosenConflictPairs() {
  std::vector<ConflictPair *> conflictPairs;
  for (auto &conflictPair : chosenConflictedPairs) {
    conflictPairs.push_back(conflictPair.get());
  }
  for (auto &conflictPair : persistentChosenConflictedPairs) {
    conflictPairs.push_back(conflictPair.get());
  }
  return conflictPairs;
}

void SyncSolverBase::collectBackwardSyncEventIds() {
  LLVM_DEBUG(llvm::dbgs() << "collectBackwardSyncEventIds\n";);
  for (auto &conflictPair : chosenConflictedPairs) {
    if (!conflictPair->isUseless && conflictPair->isInnerBackwardPair &&
        conflictPair->eventIdNode != nullptr) {
      LLVM_DEBUG(llvm::dbgs() << "  " << conflictPair->str() << "\n";);
      for (auto eventId : conflictPair->eventIdNode->getEventIds()) {
        auto &e = backwardSyncEvents[conflictPair->backwardSyncLoopOp]
                                    [{conflictPair->setCorePipeInfo,
                                      conflictPair->waitCorePipeInfo}][eventId];
        e = std::max(e, conflictPair->eventIdInfo.eventIdRepeatNum);
      }
    }
  }
}

void SyncSolverBase::collectUnitFlagGroupIds() {
  auto conflictPairs = getAllChosenConflictPairs();
  UnionFind<RWOperation *> unionFind;
  // Use a SetVector to deduplicate while preserving insertion order, then sort
  // by the stable OperationBase::id so that group-id assignment is independent
  // of DenseSet pointer hashing and reproducible across compiler runs.
  llvm::SetVector<RWOperation *> unitFlagOpsSet;
  for (auto *conflictPair : conflictPairs) {
    if (!conflictPair->replacedWithUnitFlag) {
      continue;
    }
    assert(conflictPair->op1 != nullptr && conflictPair->op2 != nullptr);
    unitFlagOpsSet.insert(conflictPair->op1);
    unitFlagOpsSet.insert(conflictPair->op2);
    auto *op1 = unionFind.find(conflictPair->op1);
    auto *op2 = unionFind.find(conflictPair->op2);
    unionFind.join(op1, op2);
  }
  SmallVector<RWOperation *, 16> unitFlagOps(unitFlagOpsSet.begin(),
                                             unitFlagOpsSet.end());
  std::sort(unitFlagOps.begin(), unitFlagOps.end(),
            [](RWOperation *a, RWOperation *b) { return a->id < b->id; });

  int64_t globalUnitFlagGroupIndex = 0;
  for (auto *rwOp : unitFlagOps) {
    if (unionFind.find(rwOp) == rwOp) {
      rwOp->mergedUnitFlagInfo.unitFlagGroupId = globalUnitFlagGroupIndex++;
    }
  }
  for (auto *rwOp : unitFlagOps) {
    auto *parentOp = unionFind.find(rwOp);
    assert(parentOp->mergedUnitFlagInfo.unitFlagGroupId != -1);
    if (unionFind.find(rwOp) != rwOp) {
      rwOp->mergedUnitFlagInfo.unitFlagGroupId =
          parentOp->mergedUnitFlagInfo.unitFlagGroupId;
    }
  }
}
std::set<std::pair<int64_t, SetWaitOp *>> &
SyncSolverBase::getSetWaitOpsIndexRef(hivm::PIPE pipeSrc, hivm::PIPE pipeDst,
                                      int64_t eventId) {
  auto key = std::make_tuple(pipeSrc, pipeDst, eventId);
  return setWaitFlagOpsIndex[key];
}

void SyncSolverBase::collectSetWaitOpsIndexes(OperationBase *op,
                                              const SyncMap &syncMapBefore,
                                              const SyncMap &syncMapAfter) {
  assert(op != nullptr);
  setWaitStartIndexInclusive[op] = globalSetWaitIndex++;
  if (syncMapBefore.count(op)) {
    auto *it = syncMapBefore.find(op);
    assert(it != syncMapBefore.end());
    for (auto &syncOp : it->second) {
      if (auto *setWaitOp = llvm::dyn_cast<SetWaitOp>(syncOp.get())) {
        for (auto eventId : setWaitOp->eventIds) {
          auto &index = getSetWaitOpsIndexRef(setWaitOp->pipeSrc,
                                              setWaitOp->pipeDst, eventId);
          index.insert({globalSetWaitIndex++, setWaitOp});
        }
      }
    }
  }
  setWaitStartIndex[op] = globalSetWaitIndex++;
  if (auto *scopeOp = llvm::dyn_cast<Scope>(op)) {
    for (auto &childOp : scopeOp->body) {
      collectSetWaitOpsIndexes(childOp.get(), syncMapBefore, syncMapAfter);
    }
  }
  setWaitEndIndex[op] = globalSetWaitIndex++;
  if (syncMapAfter.count(op)) {
    auto *it = syncMapAfter.find(op);
    assert(it != syncMapAfter.end());
    for (auto &syncOp : it->second) {
      if (auto *setWaitOp = llvm::dyn_cast<SetWaitOp>(syncOp.get())) {
        for (auto eventId : setWaitOp->eventIds) {
          auto &index = getSetWaitOpsIndexRef(setWaitOp->pipeSrc,
                                              setWaitOp->pipeDst, eventId);
          index.insert({globalSetWaitIndex++, setWaitOp});
        }
      }
    }
  }
  setWaitEndIndexInclusive[op] = globalSetWaitIndex++;
}

bool SyncSolverBase::checkBackwardSyncEventsContains(OperationBase *op,
                                                     CorePipeInfo corePipeSrc,
                                                     CorePipeInfo corePipeDst,
                                                     int64_t eventId) {
  auto *it1 = backwardSyncEvents.find(op);
  if (it1 == backwardSyncEvents.end()) {
    return false;
  }
  auto it2 = it1->second.find({corePipeSrc, corePipeDst});
  if (it2 == it1->second.end()) {
    return false;
  }
  return it2->second.contains(eventId);
}

bool SyncSolverBase::checkBackwardSyncEventsContainsAfterMerge(
    OperationBase *op, CorePipeInfo corePipeSrc, CorePipeInfo corePipeDst) {
  auto *it1 = backwardSyncEventsAfterMerge.find(op);
  if (it1 == backwardSyncEventsAfterMerge.end()) {
    return false;
  }
  return it1->second.contains({corePipeSrc, corePipeDst});
}

bool SyncSolverBase::checkMergeable(Scope *scopeOp, CorePipeInfo corePipeSrc,
                                    CorePipeInfo corePipeDst, int64_t eventId,
                                    bool shouldBeUsedAtleastOnce) {
  auto &index =
      getSetWaitOpsIndexRef(corePipeSrc.pipe, corePipeDst.pipe, eventId);

  if (shouldBeUsedAtleastOnce) {
    auto it = index.lower_bound({setWaitStartIndexInclusive[scopeOp], nullptr});
    bool usedAtleastOnce =
        it != index.end() && it->first < setWaitEndIndexInclusive[scopeOp];
    if (!usedAtleastOnce) {
      return false;
    }
  }
  {
    auto it1 =
        index.lower_bound({setWaitStartIndexInclusive[scopeOp], nullptr});
    auto it2 = index.lower_bound({setWaitEndIndex[scopeOp], nullptr});
    bool usedBefore =
        it1 != index.end() && it1->first < setWaitStartIndex[scopeOp];
    bool usedAfter =
        it2 != index.end() && it2->first < setWaitEndIndexInclusive[scopeOp];
    if (usedBefore || usedAfter) {
      return false;
    }
  }
  if (auto *conditionOp = llvm::dyn_cast<Condition>(scopeOp)) {
    return checkMergeable(conditionOp->getTrueScope(), corePipeSrc, corePipeDst,
                          eventId, true) &&
           checkMergeable(conditionOp->getFalseScope(), corePipeSrc,
                          corePipeDst, eventId, true);
  }
  if (auto *loopOp = llvm::dyn_cast<Loop>(scopeOp)) {
    for (auto &childOp : loopOp->body) {
      if (auto *childScopeOp = llvm::dyn_cast<Scope>(childOp.get())) {
        if (!checkMergeable(childScopeOp, corePipeSrc, corePipeDst, eventId,
                            false)) {
          return false;
        }
      }
    }
    for (auto &childOp : loopOp->body) {
      if (auto *childScopeOp = llvm::dyn_cast<Scope>(childOp.get())) {
        if (checkMergeable(childScopeOp, corePipeSrc, corePipeDst, eventId,
                           true)) {
          return true;
        }
      }
    }
    return false;
  }
  for (auto &childOp : scopeOp->body) {
    auto it1 =
        index.lower_bound({setWaitStartIndexInclusive[childOp.get()], nullptr});
    auto it2 = index.lower_bound({setWaitEndIndex[childOp.get()], nullptr});
    bool usedAtleastOnce = it1 != index.end() &&
                           it1->first < setWaitEndIndexInclusive[childOp.get()];
    if (!usedAtleastOnce) {
      continue;
    }
    bool before =
        it1 != index.end() && it1->first < setWaitStartIndex[childOp.get()];
    bool after = it2 != index.end() &&
                 it2->first < setWaitEndIndexInclusive[childOp.get()];
    if (before || after) {
      return false;
    }
    if (!checkBackwardSyncEventsContains(childOp.get(), corePipeSrc,
                                         corePipeDst, eventId)) {
      return false;
    }
    if (checkBackwardSyncEventsContainsAfterMerge(childOp.get(), corePipeSrc,
                                                  corePipeDst)) {
      return false;
    }
  }
  return true;
}

void SyncSolverBase::resetAndBuildSetWaitOpIndex(const SyncMap &syncMapBefore,
                                                 const SyncMap &syncMapAfter) {
  globalSetWaitIndex = 0;
  setWaitStartIndex.clear();
  setWaitEndIndex.clear();
  setWaitStartIndexInclusive.clear();
  setWaitEndIndexInclusive.clear();
  setWaitFlagOpsIndex.clear();
  collectSetWaitOpsIndexes(funcIr.get(), syncMapBefore, syncMapAfter);
}

void SyncSolverBase::mergeBackwardSyncEventIds(OperationBase *op) {
  auto *scopeOp = llvm::dyn_cast_if_present<Scope>(op);
  if (scopeOp == nullptr) {
    return;
  }
  for (auto &op : scopeOp->body) {
    mergeBackwardSyncEventIds(op.get());
  }

  if (llvm::isa_and_present<FunctionBlock>(op)) {
    return;
  }
  if (llvm::isa_and_present<Condition, Loop>(op->parentOp)) {
    return;
  }

  auto *conditionOp = llvm::dyn_cast<Condition>(op);
  if (conditionOp != nullptr) {
    if (!conditionOp->hasFalseScope()) {
      return;
    }
  }

  llvm::DenseSet<std::tuple<CorePipeInfo, CorePipeInfo, int64_t>> toBeErased;

  llvm::SmallVector<hivm::TCoreType> coreTypes;
  if (options.isCrossCoreMode()) {
    coreTypes = {hivm::TCoreType::VECTOR, hivm::TCoreType::CUBE};
  } else {
    coreTypes = {hivm::TCoreType::CUBE_OR_VECTOR};
  }
  size_t pipeNumMax = static_cast<size_t>(hivm::PIPE::PIPE_NUM);
  size_t eventIdMax =
      static_cast<size_t>(getHWAvailableEventIdNum(options.syncMode));

  for (size_t eventId = 0; eventId < eventIdMax; eventId++) {
    for (auto coreSrc : coreTypes) {
      for (auto coreDst : coreTypes) {
        for (size_t pipeSrcInt = 0; pipeSrcInt < pipeNumMax; pipeSrcInt++) {
          for (size_t pipeDstInt = 0; pipeDstInt < pipeNumMax; pipeDstInt++) {
            auto pipeSrc = static_cast<hivm::PIPE>(pipeSrcInt);
            auto pipeDst = static_cast<hivm::PIPE>(pipeDstInt);
            auto corePipeSrc = CorePipeInfo(coreSrc, pipeSrc);
            auto corePipeDst = CorePipeInfo(coreDst, pipeDst);
            if (checkBackwardSyncEventsContains(scopeOp, corePipeSrc,
                                                corePipeDst, eventId)) {
              continue;
            }
            if (checkMergeable(scopeOp, corePipeSrc, corePipeDst, eventId)) {
              toBeErased.insert({corePipeSrc, corePipeDst, eventId});
              backwardSyncEvents[scopeOp][{corePipeSrc, corePipeDst}].insert(
                  {eventId, 1});
            }
          }
        }
      }
    }
  }

  if (isa<Condition, Loop>(scopeOp)) {
    for (auto &op : scopeOp->body) {
      if (auto *block = llvm::dyn_cast<Scope>(op.get())) {
        for (auto &childOp : block->body) {
          if (auto *childScopeOp = llvm::dyn_cast<Scope>(childOp.get())) {
            for (auto [corePipeSrc, corePipeDst, eventId] : toBeErased) {
              if (checkBackwardSyncEventsContains(childScopeOp, corePipeSrc,
                                                  corePipeDst, eventId)) {
                auto key = std::make_tuple(corePipeSrc, corePipeDst);
                backwardSyncEvents[childScopeOp][key].erase(eventId);
                if (backwardSyncEvents[childScopeOp][key].empty()) {
                  backwardSyncEvents[childScopeOp].erase(key);
                }
              }
            }
          }
        }
      }
    }
  } else {
    for (auto &childOp : scopeOp->body) {
      if (auto *childScopeOp = llvm::dyn_cast<Scope>(childOp.get())) {
        for (auto [corePipeSrc, corePipeDst, eventId] : toBeErased) {
          if (checkBackwardSyncEventsContains(childScopeOp, corePipeSrc,
                                              corePipeDst, eventId)) {
            auto key = std::make_tuple(corePipeSrc, corePipeDst);
            backwardSyncEvents[childScopeOp][key].erase(eventId);
            if (backwardSyncEvents[childScopeOp][key].empty()) {
              backwardSyncEvents[childScopeOp].erase(key);
            }
          }
        }
      }
    }
  }
}

void SyncSolverBase::mergeBackwardSyncPairs(SyncMap &syncMapBefore,
                                            SyncMap &syncMapAfter) {
  if (!options.moveOutAndMergeBackwardSyncPairs) {
    return;
  }
  if (options.isIntraCoreMode()) {
    resetAndBuildSetWaitOpIndex(syncMapBefore, syncMapAfter);
    auto *scopeOp = llvm::dyn_cast<Scope>(funcIr.get());
    assert(scopeOp != nullptr && scopeOp->body.front() != nullptr);
    mergeBackwardSyncEventIds(scopeOp->body.front().get());
  }
}

void SyncSolverBase::calcAllEventIds() {
  for (auto &[pipes, eventIdSolver] : eventIdSolver) {
    assert(eventIdSolver != nullptr);
    // Pool-slot banks may have reserved static IDs. Keep their full range so
    // shrinkEventIdMaxToEventIdNum cannot repack IDs over the reserved holes.
    if (poolSlotReservedEventIds.contains(pipes)) {
      eventIdSolver->calcEventIds();
      eventIdSolver->clearActionStack();
      assert(eventIdSolver->isColorable());
      continue;
    }
    [[maybe_unused]] auto result =
        eventIdSolver->shrinkEventIdMaxToEventIdNum();
    assert(llvm::succeeded(result));
    assert(eventIdSolver->isColorable());
  }
  customMacroSync.validatePinnedAssignments(chosenConflictedPairs);
}

SyncBeforeAfterMap SyncSolverBase::getBeforeAfterSyncMaps() {
  calcAllEventIds();
  collectUnitFlagGroupIds();
  SyncMap syncMapBefore, syncMapAfter;
  for (auto *conflictPair : getAllChosenConflictPairs()) {
    if (conflictPair->isUseless) {
      continue;
    }
    if (conflictPair->replacedWithUnitFlag) {
      continue;
    }
    assert(conflictPair->setOp != nullptr && conflictPair->waitOp != nullptr);
    if (conflictPair->isBarrier()) {
      auto barrierOp = std::make_unique<BarrierOp>(
          conflictPair->waitOp->op, conflictPair->waitOp->parentOp,
          conflictPair->waitCorePipeInfo.pipe);
      LLVM_DEBUG(barrierOp->debugId = conflictPair->id);
      syncMapBefore[conflictPair->waitOp].push_back(std::move(barrierOp));
    } else {
      assert(conflictPair->eventIdNode != nullptr);
      auto setOp = std::make_unique<SetFlagOp>(
          conflictPair->setOp->op, conflictPair->setOp->parentOp,
          conflictPair->eventIdNode->getEventIds(),
          conflictPair->setCorePipeInfo.pipe,
          conflictPair->waitCorePipeInfo.pipe);
      auto waitOp = std::make_unique<WaitFlagOp>(
          conflictPair->waitOp->op, conflictPair->waitOp->parentOp,
          conflictPair->eventIdNode->getEventIds(),
          conflictPair->setCorePipeInfo.pipe,
          conflictPair->waitCorePipeInfo.pipe);
      if (options.isCrossCoreMode()) {
        setOp->coreType = conflictPair->setCorePipeInfo.coreType;
        waitOp->coreType = conflictPair->waitCorePipeInfo.coreType;
      }
      setOp->eventIdInfo = conflictPair->eventIdInfo;
      waitOp->eventIdInfo = conflictPair->eventIdInfo;
      setOp->checkLastIter = conflictPair->setOnLastIterOnly;
      waitOp->checkFirstIter = conflictPair->waitOnFirstIterOnly;
      LLVM_DEBUG({
        setOp->debugId = conflictPair->id;
        waitOp->debugId = conflictPair->id;
      });
      assert(setOp != nullptr && waitOp != nullptr);
      if (conflictPair->mirrorSetIfOcc != nullptr) {
        auto setMirror =
            setOp->clone(conflictPair->mirrorSetIfOcc->op->op,
                         conflictPair->mirrorSetIfOcc->op->parentOp);
        syncMapAfter[conflictPair->mirrorSetIfOcc->op].push_back(
            std::move(setMirror));
      }
      if (conflictPair->mirrorWaitIfOcc != nullptr) {
        auto waitMirror =
            waitOp->clone(conflictPair->mirrorWaitIfOcc->op->op,
                          conflictPair->mirrorWaitIfOcc->op->parentOp);
        syncMapBefore[conflictPair->mirrorWaitIfOcc->op].push_front(
            std::move(waitMirror));
      }

      syncMapAfter[conflictPair->setOp].push_back(std::move(setOp));
      syncMapBefore[conflictPair->waitOp].push_front(std::move(waitOp));
    }
  }

  collectBackwardSyncEventIds();
  mergeBackwardSyncPairs(syncMapBefore, syncMapAfter);

  for (auto &[op, mp] : backwardSyncEvents) {
    if (mp.empty()) {
      continue;
    }
    auto *scopeOp = llvm::dyn_cast<Scope>(op);
    assert(scopeOp != nullptr);
    for (auto [setWaitCorePipes, eventIdsMp] : mp) {
      if (eventIdsMp.empty()) {
        continue;
      }
      llvm::SmallVector<int64_t> eventIds;
      for (auto [eventId, repeatNum] : eventIdsMp) {
        llvm::SmallVector<int64_t> curEventIds(repeatNum, eventId);
        llvm::append_range(eventIds, curEventIds);
      }
      llvm::sort(eventIds);
      auto [corePipeSrc, corePipeDst] = setWaitCorePipes;
      auto setOp =
          std::make_unique<SetFlagOp>(scopeOp->op, scopeOp->parentOp, eventIds,
                                      corePipeSrc.pipe, corePipeDst.pipe);
      auto waitOp =
          std::make_unique<WaitFlagOp>(scopeOp->op, scopeOp->parentOp, eventIds,
                                       corePipeSrc.pipe, corePipeDst.pipe);
      setOp->allAtOnce = true;
      waitOp->allAtOnce = true;
      if (options.isCrossCoreMode()) {
        setOp->coreType = corePipeSrc.coreType;
        waitOp->coreType = corePipeDst.coreType;
      }
      assert(setOp != nullptr && waitOp != nullptr);
      syncMapBefore[scopeOp].push_back(std::move(setOp));
      syncMapAfter[scopeOp].push_front(std::move(waitOp));
    }
  }
  customMacroSync.injectBoundarySync(
      syncMapBefore, syncMapAfter, funcOp, funcIr.get(), options,
      [&](hivm::PIPE pipeSrc,
          hivm::PIPE pipeDst) -> std::unique_ptr<EventIdSolver> & {
        return getEventIdSolverRef(pipeSrc, pipeDst);
      });
  return std::make_pair(std::move(syncMapBefore), std::move(syncMapAfter));
}

void SyncSolverBase::insertMergedBackwardSyncPairs() {
  for (auto &[scopeOp, st] : backwardSyncEventsAfterMerge) {
    for (auto &corePipeInfoPair : st) {
      auto [corePipeSrc, corePipeDst] = corePipeInfoPair;
      for (auto *scopeOcc : opAllOccurrences[scopeOp]) {
        auto *parentScopeOcc = scopeOcc->parentOcc;
        assert(parentScopeOcc != nullptr);
        Occurrence *setOcc = nullptr;
        Occurrence *waitOcc = nullptr;
        auto startIndex = scopeOcc->startIndex;
        auto endIndex = scopeOcc->endIndex;
        if (isa<Loop>(scopeOp)) {
          setOcc = tryGetBeforePlaceHolderOcc(scopeOcc);
          waitOcc = tryGetAfterPlaceHolderOcc(scopeOcc);
          startIndex = setOcc->endIndex;
          endIndex = waitOcc->startIndex;
        }
        auto conflictPair = std::make_unique<ConflictPair>(
            nullptr, nullptr, nullptr, nullptr, setOcc, waitOcc, corePipeSrc,
            corePipeDst, startIndex, endIndex);
        assert(conflictPair->startIndex <= conflictPair->endIndex);
        conflictPair->isUseless = true;
        conflictPair->dontReuse = true;
        conflictPair->dontCheckForConflict = true;
        conflictPair->couldNotRun = false; // notice this
        LLVM_DEBUG({
          llvm::dbgs() << "consider-merged-backward-pair: "
                       << scopeOp->str(0, false) << ' ' << conflictPair->str()
                       << "\n";
        });
        insertConflictPair(std::move(conflictPair), parentScopeOcc);
      }
    }
  }
}

llvm::LogicalResult SyncSolverBase::considerOuterBackwardSyncPairs() {
  if (!options.considerOuterBackwardSyncPairs) {
    return llvm::failure();
  }
  bool backwardPairsPositionChanged = false;
  for (auto &[scopeOp, st] : backwardSyncEventsAfterMerge) {
    SmallVector<std::tuple<CorePipeInfo, CorePipeInfo>> toBeErased;
    for (auto &corePipeInfoPair : st) {
      if (!backwardSyncEvents.contains(scopeOp) ||
          !backwardSyncEvents[scopeOp].contains(corePipeInfoPair)) {
        toBeErased.push_back(corePipeInfoPair);
      }
    }
    if (!toBeErased.empty()) {
      backwardPairsPositionChanged = true;
      for (auto &corePipeInfoPair : toBeErased) {
        st.erase(corePipeInfoPair);
      }
    }
  }
  int chosenOpsDepth = -1;
  SmallVector<OperationBase *> chosenOps;
  for (auto &[scopeOp, mp] : backwardSyncEvents) {
    if (backwardSyncEventsAfterMerge.contains(scopeOp)) {
      continue;
    }
    int scopeOpDepth = scopeOp->getDepth();
    if (chosenOpsDepth == scopeOpDepth) {
      chosenOps.push_back(scopeOp);
    } else if (chosenOpsDepth == -1 || chosenOpsDepth < scopeOpDepth) {
      chosenOps.clear();
      chosenOps.push_back(scopeOp);
      chosenOpsDepth = scopeOpDepth;
    }
  }
  if (chosenOps.empty()) {
    return llvm::failure();
  }
  bool newPairIsInserted = false;
  for (auto *chosenOp : chosenOps) {
    for (auto &[corePipeInfoPair, eventIdsMp] : backwardSyncEvents[chosenOp]) {
      assert(!eventIdsMp.empty());
      if (!eventIdsMp.empty()) {
        auto [it, isInserted] =
            backwardSyncEventsAfterMerge[chosenOp].insert(corePipeInfoPair);
        newPairIsInserted |= isInserted;
      }
    }
  }
  return llvm::success(backwardPairsPositionChanged || newPairIsInserted);
}

llvm::LogicalResult SyncSolverBase::reuseSyncPairToSaveEventIds() {
  if (!options.reuseSyncPairToSaveEventIds || barrierAllPairs.empty()) {
    return llvm::failure();
  }
  bool limitReached = true;
  for (auto [corePipeSrc, corePipeDst] : barrierAllPairs) {
    if (reusePairs[{corePipeSrc, corePipeDst}] < maxReuseNum) {
      if (reusePairs[{corePipeSrc, corePipeDst}] <=
          reusedPairs[{corePipeSrc, corePipeDst}]) {
        reusePairs[{corePipeSrc, corePipeDst}] += 1;
        limitReached = false;
      }
    }
  }
  DEBUG_WITH_TYPE("gss-sync-solver-reuse", {
    llvm::dbgs() << "reusePairs: \n";
    for (auto [pipeCorePairs, cnt] : reusePairs) {
      llvm::dbgs() << get<0>(pipeCorePairs).pipe << ' '
                   << get<1>(pipeCorePairs).pipe << ' ' << cnt << '\n';
    }
  });
  return llvm::success(!limitReached);
}

llvm::LogicalResult SyncSolverBase::saveCVPreloadingEventIdsOpt() {
  if (options.enableCVPatterns) {
    if (!enableSaveCVPreloadingEventIdsOpt) {
      enableSaveCVPreloadingEventIdsOpt = true;
      return llvm::success();
    }
  }
  return llvm::failure();
}

llvm::LogicalResult SyncSolverBase::disableMultiEventIdForBarrierAllPairs() {
  if (!options.disableMultiEventIdForBarrierAllPairs ||
      barrierAllPairs.empty()) {
    return llvm::failure();
  }
  bool newPairIsInserted = false;
  for (auto corePipeInfoPair : barrierAllPairs) {
    auto [it, isInserted] = disabledMultiEventIdPairs.insert(corePipeInfoPair);
    newPairIsInserted |= isInserted;
  }
  LLVM_DEBUG({
    if (newPairIsInserted) {
      llvm::dbgs() << "disabled-multi-event-id-pairs: \n";
      for (auto &[corePipeSrc, corePipeDst] : disabledMultiEventIdPairs) {
        llvm::dbgs() << corePipeSrc.coreType << ' ' << corePipeSrc.pipe << ' '
                     << corePipeDst.coreType << ' ' << corePipeDst.pipe << '\n';
      }
    }
  });
  return llvm::success(newPairIsInserted);
}

llvm::LogicalResult
SyncSolverBase::tryMovingOutBackwardSyncPairsToOuterLoops() {
  if (!options.moveOutAndMergeBackwardSyncPairs || !options.isCrossCoreMode() ||
      dontMoveBackwardSyncPairsToOutmostLoop) {
    return llvm::failure();
  }
  if (!moveBackwardSyncPairsToOutmostLoop) {
    moveBackwardSyncPairsToOutmostLoop = true;
    return llvm::success();
  }
  if (!barrierAllPairs.empty()) {
    moveBackwardSyncPairsToOutmostLoop = false;
    dontMoveBackwardSyncPairsToOutmostLoop = true;
    return llvm::success();
  }
  return llvm::failure();
}

llvm::LogicalResult SyncSolverBase::runSolver(bool enableOpts1,
                                              bool enableOpts2) {
  reset(/*resetEventIdRanOutOpts=*/true);

  int64_t runNum = 0;
  while (runNum++ < maxRunNum) {
    LLVM_DEBUG(llvm::dbgs() << "runNum: " << runNum << '\n');

    reset();
    insertMergedBackwardSyncPairs();
    processOrders();

    if (llvm::succeeded(tryMovingOutBackwardSyncPairsToOuterLoops())) {
      continue;
    }

    if (enableOpts1) {
      if (options.considerOuterBackwardSyncPairs) {
        getBeforeAfterSyncMaps();
        if (llvm::succeeded(considerOuterBackwardSyncPairs())) {
          continue;
        }
        if (!barrierAllPairs.empty()) {
          backwardSyncEventsAfterMerge.clear();
        }
      }
    }

    if (enableOpts2) {
      if (!barrierAllPairs.empty()) {
        if (llvm::succeeded(reuseSyncPairToSaveEventIds())) {
          continue;
        }
        if (llvm::succeeded(saveCVPreloadingEventIdsOpt())) {
          continue;
        }
        if (llvm::succeeded(disableMultiEventIdForBarrierAllPairs())) {
          continue;
        }
      }
    }

    if (!barrierAllPairs.empty()) {
      pickAndInsertABarrierAll();
      reset(/*resetEventIdRanOutOpts=*/true);
      continue;
    }
    break;
  }

  reset();
  insertMergedBackwardSyncPairs();
  processOrders();

  return llvm::success(runNum < maxRunNum);
}

void SyncSolverBase::solveBlockAllMode() {
  reset(/*resetEventIdRanOutOpts=*/true);
  for (auto &[op, occs] : opAllOccurrences) {
    if (auto *rwOp = dyn_cast<RWOperation>(op)) {
      insertBarrierAllBeforeOp(rwOp, /*isUseless=*/false,
                               /*isPersistent=*/true);
    }
  }
}

void SyncSolverBase::solve() {
  if (customMacroSync.hasConflict())
    return;

  if (options.enableBlockAllMode) {
    solveBlockAllMode();
    return;
  }
  // A pool-slot failure (insufficient event IDs) already emitted its
  // diagnostic; the retries below cannot change the slot count, so return
  // to the pass's graceful failure path instead of aborting.
  if (llvm::succeeded(runSolver()) || poolSlotSyncFailed) {
    return;
  }
  if (!options.isTestMode()) {
    if (llvm::succeeded(runSolver(/*enableOpts1=*/false)) ||
        poolSlotSyncFailed) {
      return;
    }
    if (llvm::succeeded(runSolver(/*enableOpts1=*/false,
                                  /*enableOpts2=*/false)) ||
        poolSlotSyncFailed) {
      return;
    }
  }
  llvm::report_fatal_error("GSS: runSolver() failed.");
}
