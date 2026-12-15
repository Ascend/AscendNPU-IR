//===--------- SyncSolverBufV2.cpp ---- Buffer Sync Solver ------------===//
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

#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/IntraCoreBufGSS/SyncSolverBufV2.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "hivm-gss-solver"

using namespace mlir;
using namespace hivm::syncsolver;

// Custom macro slots and staged preload notifications consume event IDs.
bool SyncSolverBufV2::needsEventProtocol(RWOperation *rwOp) const {
  if (auto macro = dyn_cast_if_present<hivm::CustomMacroOp>(rwOp->op))
    if (!macro.getSyncEventSlots().empty())
      return true;
  for (auto *parent = rwOp->parentOp; parent; parent = parent->parentOp) {
    if (auto *loop = dyn_cast<Loop>(parent))
      if (loop->isCVPreloadingLoop || loop->isCVUnrolledLoop)
        return true;
  }
  return false;
}

ConflictPair *SyncSolverBufV2::tryHandleBufferConflict(
    Occurrence *occ1, Occurrence *occ2, CorePipeInfo corePipeSrc,
    CorePipeInfo corePipeDst, const EventIdInfo &eventIdInfo,
    const SetWaitPairInfo &setWaitPairInfo, bool isUseless) {

  assert(occ1 != nullptr && occ2 != nullptr);
  auto *rwOp1 = llvm::dyn_cast_if_present<RWOperation>(occ1->op);
  auto *rwOp2 = llvm::dyn_cast_if_present<RWOperation>(occ2->op);
  assert(rwOp1 != nullptr && rwOp2 != nullptr);

  if (!isBackwardSync(occ1, occ2) || needsEventProtocol(rwOp1) ||
      needsEventProtocol(rwOp2)) {
    return nullptr;
  }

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

  auto [setOcc, waitOcc] =
      std::tie(setWaitPairInfo.setOcc, setWaitPairInfo.waitOcc);
  auto [parOcc1, parOcc2] = getParOccs(setWaitPairInfo);

  // create set/wait conflict-pair
  auto conflictPair = std::make_unique<ConflictPair>(
      rwOp1, rwOp2, setOcc->op, waitOcc->op, setOcc, waitOcc, corePipeSrc,
      corePipeDst, setOcc->endIndex, waitOcc->startIndex);
  auto *newConflictPair = conflictPair.get();
  assert(conflictPair->startIndex <= conflictPair->endIndex);

  conflictPair->parOcc1 = parOcc1;
  conflictPair->parOcc2 = parOcc2;

  conflictPair->isUseless = isUseless;
  conflictPair->idKind = SyncIdKind::Buffer;
  conflictPair->eventIdInfo = eventIdInfo;
  conflictPair->setWaitPairInfo = setWaitPairInfo;

  conflictPair->isOccBackwardPair = isBackwardSync(occ1, occ2);
  conflictPair->isSetWaitBackwardPair = setWaitPairInfo.isSetWaitBackwardPair;
  conflictPair->isInnerBackwardPair =
      !setWaitPairInfo.isOpForwardPair && setWaitPairInfo.isSetWaitBackwardPair;

  conflictPair->setIfOcc = setWaitPairInfo.setIfOcc;
  conflictPair->waitIfOcc = setWaitPairInfo.waitIfOcc;
  conflictPair->setWaitPairInside = setWaitPairInfo.setWaitInside;

  // calc parent-loop occ (for backward pairs)
  if (conflictPair->isOccBackwardPair) {
    auto [parOcc1, parOcc2] = Occurrence::getLCAPair(occ1, occ2);
    assert(parOcc1 != nullptr && parOcc2 != nullptr);

    parentLCALoopOcc = parOcc1->getParentOfType<Loop>();
    if (!parentLCALoopOcc)
      llvm::report_fatal_error(
          "GSS: missing parent loop occurrence for set/wait pair.");
    if (moveBackwardSyncPairsToOutmostLoop) {
      while (auto *grandParentLoopOcc =
                 parentLCALoopOcc->getParentOfType<Loop>()) {
        movedToOuterLoop = true;
        parentLCALoopOcc = grandParentLoopOcc;
      }
    }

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

  // A set or wait moved to an internal L0 load needs an MMAD event operand.
  if (checkAndApplyMmadl0LoopOpt(conflictPair.get(), occ1, occ2, setOcc,
                                 waitOcc))
    return nullptr;

  bool keepMultiEventId =
      conflictPair->eventIdInfo.cvPipeliningInfo.has_value() ||
      conflictPair->eventIdInfo.cvPreloadingInfo.has_value();
  if (!conflictPair->isInnerBackwardPair ||
      (!keepMultiEventId &&
       disabledMultiEventIdPairs.contains({corePipeSrc, corePipeDst}))) {
    conflictPair->eventIdInfo = EventIdInfo(1);
  }

  // Buffer IDs are shared by coloring disjoint ranges. The flag reuse
  // optimization moves an endpoint and assumes intersecting pairs share pipes.
  auto &curEventIdSolver = getEventIdSolverRef(
      conflictPair->idKind, conflictPair->setCorePipeInfo.pipe,
      conflictPair->waitCorePipeInfo.pipe);
  curEventIdSolver->pushActionNone();

  // get event-id-node
  if (auto *oldEventIdNode = getOldEventIdNodeIfExists(conflictPair.get())) {
    conflictPair->eventIdNode = oldEventIdNode;
    curEventIdSolver->insertConflictPair(oldEventIdNode, conflictPair.get());
  } else {
    conflictPair->eventIdNode = curEventIdSolver->createNode(
        conflictPair.get(), conflictPair->eventIdInfo.eventIdNum);
  }
  assert(conflictPair->eventIdNode != nullptr);

  ConflictPair *barrierPair = nullptr;
  auto checkColorable = [&]() -> bool {
    if (curEventIdSolver->isColorable()) {
      return true;
    }
    LLVM_DEBUG(llvm::dbgs() << "will-be-converted-to-barrier-all "
                            << conflictPair->str() << '\n';);
    auto *waitOcc = getBarrierWaitOcc(occ1, occ2);
    auto firstBarrier = chosenConflictedPairs.size();
    insertBarrierAllBeforeOp(waitOcc->op, conflictPair->isUseless,
                             /*isPersistent=*/false);
    barrierPair = chosenConflictedPairs[firstBarrier].get();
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
    return barrierPair;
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
    extraConflictPair->couldNotRun = couldNotRun;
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
        return barrierPair;
      }
    }
    if (isLastIterOcc(setOcc, parentLCALoopOcc)) {
      auto *setOccFirstIter = getFirstIterOcc(setOcc, parentLCALoopOcc);
      auto *waitOccFirstIter = getFirstIterOcc(waitOcc, parentLCALoopOcc);
      if (!insertExtraConflictPair(setOccFirstIter, waitOccFirstIter,
                                   parentLCALoopOcc,
                                   /*couldNotRun=*/true)) {
        return barrierPair;
      }
    }
    if (isFirstIterOcc(setOcc, parentLCALoopOcc) ||
        isLastIterOcc(setOcc, parentLCALoopOcc)) {
      if (!reserveOnLinearCopies(setOcc, waitOcc, /*couldNotRun=*/true)) {
        return barrierPair;
      }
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
        return barrierPair;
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

void SyncSolverBufV2::solveBuf() {
  if (hasCustomMacroEventIdConflict())
    return;

  solve();
}

std::unique_ptr<SyncSolverBufBase>
mlir::hivm::syncsolver::createBufSyncSolverV2(
    std::unique_ptr<IRTranslator> irTranslator) {
  return std::make_unique<SyncSolverBufV2>(std::move(irTranslator));
}
