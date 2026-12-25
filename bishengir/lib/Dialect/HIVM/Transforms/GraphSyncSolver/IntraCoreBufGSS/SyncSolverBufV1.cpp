//===--------- SyncSolverBufV1.cpp ---- Buffer Sync Solver ------------===//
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

// Buffer-sync hazard analysis, ID allocation and conflict pair selection.

#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/IntraCoreBufGSS/SyncSolverBufV1.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/Utility.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Debug.h"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <tuple>

#define DEBUG_TYPE "hivm-gss-solver"

using namespace mlir;
using namespace hivm::syncsolver;

// Clear the per-function hazard groups, ID allocation, and chosen pairs.
void SyncSolverBufV1::reset(bool resetEventIdRanOutOpts) {
  SyncSolverBufBase::reset(resetEventIdRanOutOpts);
  bufIdSolver.reset();
  bufGroups.clear();
  bufGroupIndex.clear();
  numBrackets = 0;
  emittedBarriers.clear();
}

// Return the keys used to group a conflicting pair of memory accesses.
// Prefer an IR identity. Fall back to addresses or return no keys if
// neither access supplies an identity or an address.
llvm::SmallVector<const void *>
SyncSolverBufV1::getBufferKeys(const MemInfo *memInfo1,
                               const MemInfo *memInfo2) {
  // Prefer the underlying pointer or allocation over a view's SSA value.
  auto identityOf = [](const MemInfo *memInfo) -> const void * {
    if (memInfo == nullptr)
      return nullptr;
    if (memInfo->pointerLikeInfo && memInfo->pointerLikeInfo->op)
      return memInfo->pointerLikeInfo->op;
    if (memInfo->allocLikeInfo && memInfo->allocLikeInfo->op)
      return memInfo->allocLikeInfo->op;
    if (memInfo->funcArgInfo && memInfo->funcArgInfo->funcArg)
      return memInfo->funcArgInfo->funcArg.getAsOpaquePointer();
    if (memInfo->value)
      return memInfo->value.getAsOpaquePointer();
    return nullptr;
  };
  if (const void *key = identityOf(memInfo1))
    return {key};
  if (const void *key = identityOf(memInfo2))
    return {key};
  // With address-only metadata, use every exact address shared by the two
  // accesses. Offset address keys by one to give address zero a non-null key.
  llvm::SmallVector<const void *> keys;
  if (memInfo1 != nullptr && memInfo2 != nullptr && memInfo1->pointerLikeInfo &&
      memInfo2->pointerLikeInfo) {
    for (int64_t a1 : memInfo1->pointerLikeInfo->addresses) {
      if (a1 == ShapedType::kDynamic)
        continue;
      if (llvm::is_contained(memInfo2->pointerLikeInfo->addresses, a1))
        keys.push_back(
            reinterpret_cast<const void *>(static_cast<uintptr_t>(a1) + 1));
    }
  }
  if (!keys.empty())
    return keys;
  // When there is no shared concrete address, use the first available
  // address as a fallback key.
  for (auto *memInfo : {memInfo1, memInfo2}) {
    if (memInfo != nullptr && memInfo->pointerLikeInfo &&
        !memInfo->pointerLikeInfo->addresses.empty())
      return {reinterpret_cast<const void *>(
          static_cast<uintptr_t>(memInfo->pointerLikeInfo->addresses.front()) +
          1)};
  }
  return {};
}

// Return the hazard group for this buffer key, creating it if needed.
BufGroup *SyncSolverBufV1::getOrCreateGroup(const void *key) {
  auto [it, inserted] =
      bufGroupIndex.try_emplace(key, static_cast<int64_t>(bufGroups.size()));
  if (inserted) {
    auto group = std::make_unique<BufGroup>();
    group->bufferKey = key;
    bufGroups.push_back(std::move(group));
  }
  return bufGroups[it->second].get();
}

// Estimate the rotation period from the shared loop and address counts.
// Return one slot when the two accesses have no common loop counter.
int64_t SyncSolverBufV1::candidateSlotNum(RWOperation *rwOp1,
                                          RWOperation *rwOp2,
                                          const MemInfo *memInfo1,
                                          const MemInfo *memInfo2,
                                          Loop *&mbLoop) {
  auto scope = getMultiBufferScope(rwOp1, rwOp2);
  mbLoop = scope ? dyn_cast_if_present<Loop>(*scope) : nullptr;
  if (!mbLoop)
    return 1;
  int64_t slotNum = 1;
  if (mbLoop->multibufferUnrollNum.has_value())
    slotNum = std::max<int64_t>(slotNum, mbLoop->multibufferUnrollNum.value());
  for (auto *memInfo : {memInfo1, memInfo2}) {
    if (memInfo == nullptr || !memInfo->pointerLikeInfo)
      continue;
    slotNum =
        std::max<int64_t>(slotNum, memInfo->pointerLikeInfo->addresses.size());
  }
  return slotNum;
}

// Check candidate periods in descending order and return the first with no
// cross-slot conflict. Keep the candidate if an address list is unavailable.
int64_t SyncSolverBufV1::validateSlotNum(RWOperation *rwOp1, RWOperation *rwOp2,
                                         const MemInfo *memInfo1,
                                         const MemInfo *memInfo2,
                                         int64_t candidate) {
  if (candidate <= 1 || memInfo1 == nullptr || memInfo2 == nullptr ||
      !memInfo1->pointerLikeInfo || !memInfo2->pointerLikeInfo ||
      memInfo1->pointerLikeInfo->addresses.empty() ||
      memInfo2->pointerLikeInfo->addresses.empty())
    return candidate;
  int64_t lcm = std::lcm(memInfo1->pointerLikeInfo->addresses.size(),
                         memInfo2->pointerLikeInfo->addresses.size());
  for (int64_t n = candidate; n >= 2; --n) {
    // Conflicting iterations must select the same slot to share a release
    // chain. Check a full period of both address sequences and the rotation.
    if (!checkMemInfoConflict(rwOp1, rwOp2, *memInfo1, *memInfo2,
                              std::lcm(lcm, n), n, std::nullopt))
      return n;
  }
  return 1;
}

// Mark groups that need to order reuse across iterations and combine the
// rotation limits of their loop-carried hazards.
void SyncSolverBufV1::markLoopCarried(RWOperation *rwOp1, RWOperation *rwOp2) {
  for (auto [memInfo1, memInfo2] : getMemInfoConflict(rwOp1, rwOp2)) {
    Loop *mbLoop = nullptr;
    int64_t cand = candidateSlotNum(rwOp1, rwOp2, memInfo1, memInfo2, mbLoop);
    int64_t limit = validateSlotNum(rwOp1, rwOp2, memInfo1, memInfo2, cand);
    LLVM_DEBUG(llvm::dbgs() << "buf-sync: loop-carried cand=" << cand
                            << " limit=" << limit << " " << rwOp1->str(0, false)
                            << " -> " << rwOp2->str(0, false) << "\n");
    for (const void *key : getBufferKeys(memInfo1, memInfo2)) {
      BufGroup *group = getOrCreateGroup(key);
      group->loopCarried = true;
      // Use the first validated period to replace the unconstrained sentinel.
      group->slotLimit = group->slotLimit == INT64_MAX
                             ? limit
                             : std::gcd(group->slotLimit, limit);
    }
  }
}

// Record a cross-pipe dependence in each affected buffer group and combine
// rotation constraints when several views describe the same dependence.
void SyncSolverBufV1::recordHazard(Occurrence *occ1, Occurrence *occ2,
                                   RWOperation *rwOp1, RWOperation *rwOp2,
                                   CorePipeInfo corePipeSrc,
                                   CorePipeInfo corePipeDst, bool isBackward) {
  // For a loop-carried dependence, the consumer waits on a release from
  // an earlier iteration that selects the same slot.
  auto conflicts = getMemInfoConflict(rwOp1, rwOp2);
  for (auto [memInfo1, memInfo2] : conflicts) {
    Loop *mbLoop = nullptr;
    int64_t cand = candidateSlotNum(rwOp1, rwOp2, memInfo1, memInfo2, mbLoop);
    int64_t slots = validateSlotNum(rwOp1, rwOp2, memInfo1, memInfo2, cand);
    LLVM_DEBUG(llvm::dbgs()
               << "buf-sync: slots cand=" << cand << " validated=" << slots
               << " backward=" << isBackward << " " << rwOp1->str(0, false)
               << " -> " << rwOp2->str(0, false) << "\n");
    Loop *loop = slots > 1 ? mbLoop : nullptr;
    for (const void *key : getBufferKeys(memInfo1, memInfo2)) {
      BufGroup *group = getOrCreateGroup(key);
      BufHazard hazard{occ1,  occ2, corePipeSrc.pipe,        corePipeDst.pipe,
                       slots, loop, /*mode0Producer=*/false, isBackward};
      auto existing = llvm::find_if(group->hazards, [&](const BufHazard &h) {
        return h.prodOcc == hazard.prodOcc && h.consOcc == hazard.consOcc &&
               h.prodPipe == hazard.prodPipe && h.consPipe == hazard.consPipe;
      });
      if (existing == group->hazards.end()) {
        group->hazards.push_back(hazard);
      } else {
        existing->slotNum = existing->multibufferLoop == loop
                                ? std::gcd(existing->slotNum, slots)
                                : 1;
        if (existing->slotNum == 1)
          existing->multibufferLoop = nullptr;
      }
    }
  }
}

// Queue one barrier before the anchor for the given pipe. Occurrences of
// the same anchor share this barrier.
void SyncSolverBufV1::emitPipeBarrier(Occurrence *beforeOcc, hivm::PIPE pipe,
                                      hivm::TCoreType coreType) {
  OperationBase *anchor = beforeOcc->op;
  if (!emittedBarriers.insert({anchor, pipe}).second)
    return;
  CorePipeInfo corePipe(coreType, pipe);
  auto pair = std::make_unique<ConflictPair>(
      nullptr, nullptr, anchor, anchor, beforeOcc, beforeOcc, corePipe,
      corePipe, beforeOcc->startIndex, beforeOcc->startIndex);
  chosenConflictedPairs.push_back(std::move(pair));
}

// Record buffer hazards and barriers for one occurrence pair selected by GSS
// V1.
void SyncSolverBufV1::processConflict(Occurrence *occ1, Occurrence *occ2,
                                      RWOperation *rwOp1, RWOperation *rwOp2,
                                      bool isUseless) {
  auto memConflicts = getMemoryConflicts(rwOp1, rwOp2);
  LLVM_DEBUG(if (!memConflicts.empty()) {
    llvm::dbgs() << "buf-sync: conflict occ" << occ1->syncIrIndex << " "
                 << rwOp1->str(0, false) << " -> occ" << occ2->syncIrIndex
                 << " " << rwOp2->str(0, false) << " (" << memConflicts.size()
                 << " edges)\n";
  });
  for (auto [corePipeSrc, corePipeDst] : memConflicts) {
    // Skip conflicts already ordered by the pipe's execution rules.
    if (checkSkipIntraCorePair(corePipeSrc.pipe, corePipeDst.pipe))
      continue;
    auto [fixedSrc, fixedDst] =
        getFixedCorePipeInfoPair(corePipeSrc, corePipeDst);
    if (fixedSrc == fixedDst) {
      emitPipeBarrier(occ2, fixedSrc.pipe, rwOp2->coreType);
      continue;
    }
    if (rwOp1 == rwOp2) {
      // Both accesses belong to one operation, so there is no insertion
      // point between them. Fence the pipes before the operation.
      emitPipeBarrier(occ2, PIPE::PIPE_ALL, rwOp2->coreType);
      continue;
    }
    // Mark the affected groups so producers wait before reusing a slot
    // that a previous iteration may still be accessing.
    bool backward = isBackwardSync(occ1, occ2);
    if (backward)
      markLoopCarried(rwOp1, rwOp2);
    recordHazard(occ1, occ2, rwOp1, rwOp2, fixedSrc, fixedDst, backward);
  }
}

// Reduce redundant hazards, group brackets that must share IDs, and
// record conflict pairs. Return false if any component runs out of IDs.
bool SyncSolverBufV1::allocateBufferPairs() {
  // Mode here only identifies sides that can share IDs. The map builder
  // derives the instruction modes from the set and wait roles.
  // The group's rotation period must divide every validated hazard period
  // so accesses that collide still select the same slot.
  for (auto &groupPtr : bufGroups) {
    // Start the GCD at zero when there is no loop-carried constraint.
    int64_t groupLimit = 0;
    if (groupPtr->slotLimit != INT64_MAX)
      groupLimit = groupPtr->slotLimit;
    for (auto &hz : groupPtr->hazards)
      groupLimit = std::gcd(groupLimit, hz.slotNum);
    if (groupLimit == 0)
      groupLimit = 1;
    LLVM_DEBUG(llvm::dbgs()
               << "buf-sync: group slotLimit=" << groupPtr->slotLimit
               << " loopCarried=" << groupPtr->loopCarried
               << " groupLimit=" << groupLimit << "\n");
    for (auto &hz : groupPtr->hazards) {
      if (groupPtr->loopCarried)
        hz.mode0Producer = true;
      hz.slotNum = groupLimit;
      if (groupLimit <= 1)
        hz.multibufferLoop = nullptr;
    }
  }
  LLVM_DEBUG(llvm::dbgs() << "buf-sync: " << bufGroups.size()
                          << " buffer groups\n";);
  // Each canonical bracket is keyed by anchor, pipe, and mode. Union-find
  // groups brackets whose hazards require a shared ID list.
  struct SideInfo {
    OperationBase *anchor;
    int64_t point;
    llvm::SmallVector<const BufHazard *> hazards;
  };
  llvm::SmallVector<SideInfo> sides;
  llvm::DenseMap<std::tuple<OperationBase *, hivm::PIPE, BufSyncMode>, int64_t>
      sideIndex;
  llvm::SmallVector<int64_t> sideSlotNum;
  llvm::SmallVector<Loop *> sideLoop;
  // A producer can reuse a consumer bracket for the same buffer group.
  llvm::DenseMap<const BufHazard *, int64_t> hazardGroup;
  UnionFind<int64_t> uf;
  // Keep the members of each component so a union can detect two
  // brackets that would share an ID at the same anchor.
  llvm::DenseMap<int64_t, llvm::SmallVector<int64_t>> compSides;

  auto makeSide = [&](Occurrence *occ, const BufHazard &hz) -> int64_t {
    int64_t idx = static_cast<int64_t>(sides.size());
    sides.push_back({occ->op, occ->syncIrIndex, {}});
    sideSlotNum.push_back(hz.slotNum);
    sideLoop.push_back(hz.multibufferLoop);
    uf.find(idx);
    compSides[idx].push_back(idx);
    return idx;
  };

  auto getSide = [&](Occurrence *occ, hivm::PIPE pipe, BufSyncMode mode,
                     const BufHazard &hz) -> int64_t {
    auto key = std::make_tuple(occ->op, pipe, mode);
    auto it = sideIndex.find(key);
    if (it != sideIndex.end()) {
      // A side shared by several hazards must use a rotation period that
      // every one of them tolerates.
      int64_t idx = it->second;
      sideSlotNum[idx] = sideLoop[idx] == hz.multibufferLoop
                             ? std::gcd(sideSlotNum[idx], hz.slotNum)
                             : 1;
      if (sideSlotNum[idx] == 1)
        sideLoop[idx] = nullptr;
      return idx;
    }
    int64_t idx = makeSide(occ, hz);
    sideIndex[key] = idx;
    return idx;
  };

  // Keep distinct sides at the same anchor in separate components.
  auto componentsCollide = [&](int64_t rootA, int64_t rootB) {
    for (int64_t i : compSides[rootA])
      for (int64_t j : compSides[rootB])
        if (sides[i].anchor == sides[j].anchor)
          return true;
    return false;
  };

  // Reduce forward hazards using dynamic occurrences so repeated executions
  // of one anchor remain distinct. Collapse parallel hazards to one graph
  // edge so a direct edge cannot prove itself redundant. Keep loop-carried
  // hazards out of the graph to preserve their iteration distance.
  llvm::SmallVector<const BufHazard *> allHazards;
  llvm::DenseMap<Occurrence *, llvm::SmallVector<Occurrence *>> hazardEdges;
  llvm::DenseSet<std::pair<Occurrence *, Occurrence *>> uniqueEdges;
  int64_t groupIdx = 0;
  for (auto &groupPtr : bufGroups) {
    for (auto &hz : groupPtr->hazards) {
      hazardGroup[&hz] = groupIdx;
      allHazards.push_back(&hz);
      if (hz.isBackward)
        continue;
      if (uniqueEdges.insert({hz.prodOcc, hz.consOcc}).second)
        hazardEdges[hz.prodOcc].push_back(hz.consOcc);
    }
    ++groupIdx;
  }
  // A relay must execute whenever both endpoints execute. Require each
  // optional region enclosing the relay to contain at least one endpoint.
  auto isAncestorOcc = [](Occurrence *anc, Occurrence *occ) {
    for (auto *p = occ; p != nullptr; p = p->parentOcc)
      if (p == anc)
        return true;
    return false;
  };
  auto isOptionalRegionOcc = [](Occurrence *occ) {
    OperationBase *op = occ->op;
    if (isa_and_nonnull<FunctionBlock>(op) || isa_and_nonnull<Loop>(op))
      return true;
    if (auto *scopeOp = dyn_cast<Scope>(op))
      return isa_and_nonnull<Condition>(scopeOp->parentOp) ||
             scopeOp->preloadNum.has_value();
    return false;
  };
  auto isGuaranteedRelay = [&](Occurrence *x, Occurrence *p, Occurrence *c) {
    for (auto *a = x->parentOcc; a != nullptr; a = a->parentOcc) {
      if (!isOptionalRegionOcc(a))
        continue;
      if (!isAncestorOcc(a, p) && !isAncestorOcc(a, c))
        return false;
    }
    return true;
  };
  auto hasSinglePipe = [](Occurrence *occ) {
    auto *rwOp = cast<RWOperation>(occ->op);
    return rwOp->pipeRead == rwOp->pipeWrite;
  };
  auto isCovered = [&](Occurrence *from, Occurrence *to) {
    // A multi-pipe operation needs pipe-specific edges to prove ordering.
    // The occurrence graph only supports single-pipe endpoints and relays.
    if (!hasSinglePipe(from) || !hasSinglePipe(to))
      return false;
    // Exclude the direct edge. A covering path needs at least one relay
    // that is guaranteed to execute.
    llvm::SmallVector<Occurrence *> worklist;
    llvm::DenseSet<Occurrence *> visited{from};
    for (Occurrence *next : hazardEdges[from]) {
      if (next == to)
        continue;
      if (hasSinglePipe(next) && visited.insert(next).second &&
          isGuaranteedRelay(next, from, to))
        worklist.push_back(next);
    }
    while (!worklist.empty()) {
      Occurrence *cur = worklist.pop_back_val();
      for (Occurrence *dst : hazardEdges[cur]) {
        if (dst == to)
          return true;
        if (hasSinglePipe(dst) && visited.insert(dst).second &&
            isGuaranteedRelay(dst, from, to))
          worklist.push_back(dst);
      }
    }
    return false;
  };
  llvm::DenseSet<std::pair<Occurrence *, Occurrence *>> coveredPairs;
  for (auto [prodOcc, consOcc] : uniqueEdges)
    if (isCovered(prodOcc, consOcc))
      coveredPairs.insert({prodOcc, consOcc});
  llvm::SmallVector<const BufHazard *> keptHazards;
  for (auto *hz : allHazards) {
    if (!hz->isBackward && coveredPairs.contains({hz->prodOcc, hz->consOcc})) {
      LLVM_DEBUG(llvm::dbgs()
                 << "buf-sync: drop transitively covered hazard occ"
                 << hz->prodOcc->syncIrIndex << " "
                 << hz->prodOcc->op->str(0, false) << " -> occ"
                 << hz->consOcc->syncIrIndex << " "
                 << hz->consOcc->op->str(0, false) << "\n");
      continue;
    }
    keptHazards.push_back(hz);
  }

  // Collect mode 0 consumers before the union loop so producer coalescing
  // is independent of hazard visitation order.
  llvm::DenseMap<std::pair<OperationBase *, hivm::PIPE>,
                 llvm::SmallVector<int64_t>>
      consumerGroups;
  for (const BufHazard *hz : keptHazards) {
    auto &groups = consumerGroups[{hz->consOcc->op, hz->consPipe}];
    int64_t group = hazardGroup.lookup(hz);
    if (!llvm::is_contained(groups, group))
      groups.push_back(group);
  }
  auto hasCoincidentConsumerSide = [&](OperationBase *anchor, hivm::PIPE pipe,
                                       int64_t group) {
    auto it = consumerGroups.find({anchor, pipe});
    return it != consumerGroups.end() && llvm::is_contained(it->second, group);
  };

  // Look up an existing bracket without changing the component state.
  auto lookupSide = [&](Occurrence *occ, hivm::PIPE pipe,
                        BufSyncMode mode) -> int64_t {
    auto it = sideIndex.find(std::make_tuple(occ->op, pipe, mode));
    return it == sideIndex.end() ? -1 : it->second;
  };
  // Detect whether a prospective bracket would duplicate an anchor in a
  // component.
  auto anchorInComponent = [&](OperationBase *anchor, int64_t root) {
    if (root < 0)
      return false;
    return llvm::any_of(compSides[root],
                        [&](int64_t i) { return sides[i].anchor == anchor; });
  };

  // Multiple unrolled occurrences can describe the same static dependency.
  llvm::DenseSet<std::pair<int64_t, int64_t>> recordedPairs;
  auto recordPair = [&](int64_t prodSide, int64_t consSide,
                        const BufHazard &hz) {
    if (recordedPairs.insert({prodSide, consSide}).second)
      sides[prodSide].hazards.push_back(&hz);
  };

  for (auto *hzPtr : keptHazards) {
    const BufHazard &hz = *hzPtr;
    {
      BufSyncMode prodMode =
          hz.mode0Producer ? BufSyncMode::MODE0 : BufSyncMode::MODE1;
      // Share an allocation side for coincident producers and consumers
      // in the same buffer group.
      bool demoted = false;
      if (prodMode == BufSyncMode::MODE1 &&
          hasCoincidentConsumerSide(hz.prodOcc->op, hz.prodPipe,
                                    hazardGroup.lookup(&hz))) {
        prodMode = BufSyncMode::MODE0;
        demoted = true;
      }
      auto announceCoalesce = [&]() {
        LLVM_DEBUG(llvm::dbgs()
                   << "buf-sync: share producer and consumer IDs at occ "
                   << hz.prodOcc->syncIrIndex << "\n");
      };
      // Check a prospective union before creating sides so a rejected union
      // cannot leave an unused bracket behind.
      int64_t prodSide = lookupSide(hz.prodOcc, hz.prodPipe, prodMode);
      int64_t consSide =
          lookupSide(hz.consOcc, hz.consPipe, BufSyncMode::MODE0);
      int64_t rootA = prodSide >= 0 ? uf.find(prodSide) : -1;
      int64_t rootB = consSide >= 0 ? uf.find(consSide) : -1;
      if (rootA >= 0 && rootA == rootB) {
        // Both sides already share an ID list. Fold in this hazard's
        // rotation constraints before proceeding.
        getSide(hz.prodOcc, hz.prodPipe, prodMode, hz);
        getSide(hz.consOcc, hz.consPipe, BufSyncMode::MODE0, hz);
        recordPair(prodSide, consSide, hz);
        if (demoted)
          announceCoalesce();
        continue;
      }
      bool collides =
          hz.prodOcc->op == hz.consOcc->op ||
          anchorInComponent(hz.prodOcc->op, rootB) ||
          anchorInComponent(hz.consOcc->op, rootA) ||
          (rootA >= 0 && rootB >= 0 && componentsCollide(rootA, rootB));
      if (collides) {
        // Keep separate sides when the union would duplicate an anchor.
        prodSide = makeSide(hz.prodOcc, hz);
        consSide = makeSide(hz.consOcc, hz);
      } else {
        if (demoted)
          announceCoalesce();
        prodSide = getSide(hz.prodOcc, hz.prodPipe, prodMode, hz);
        consSide = getSide(hz.consOcc, hz.consPipe, BufSyncMode::MODE0, hz);
      }
      recordPair(prodSide, consSide, hz);
      rootA = uf.find(prodSide);
      rootB = uf.find(consSide);
      uf.join(rootA, rootB);
      int64_t newRoot = uf.find(rootA);
      int64_t oldRoot = newRoot == rootA ? rootB : rootA;
      auto &merged = compSides[newRoot];
      auto &other = compSides[oldRoot];
      merged.append(other.begin(), other.end());
      compSides.erase(oldRoot);
    }
  }

  // Collect the anchors and rotation constraints for each ID list.
  struct CompInfo {
    llvm::SmallVector<int64_t> sideIdxs;
    int64_t minPoint{INT64_MAX};
    int64_t slotNum{1};
    Loop *multibufferLoop{nullptr};
    llvm::SmallVector<int64_t> bufIds;
  };
  llvm::SmallVector<CompInfo> comps;
  for (auto &[root, idxs] : compSides) {
    CompInfo comp;
    comp.sideIdxs = idxs;
    comp.slotNum = sideSlotNum[idxs.front()];
    comp.multibufferLoop = sideLoop[idxs.front()];
    for (int64_t i : idxs) {
      comp.minPoint = std::min(comp.minPoint, sides[i].point);
      // Rotation requires one loop counter and a period supported by every
      // bracket in the component.
      comp.slotNum = comp.multibufferLoop == sideLoop[i]
                         ? std::gcd(comp.slotNum, sideSlotNum[i])
                         : 1;
    }
    if (comp.slotNum <= 1)
      comp.multibufferLoop = nullptr;
    // Use a static ID if any anchor lies outside the selector's loop body.
    if (comp.multibufferLoop && llvm::any_of(comp.sideIdxs, [&](int64_t i) {
          return !comp.multibufferLoop->isProperAncestor(sides[i].anchor);
        })) {
      comp.slotNum = 1;
      comp.multibufferLoop = nullptr;
    }
    llvm::sort(comp.sideIdxs, [&](int64_t x, int64_t y) {
      return sides[x].point < sides[y].point;
    });
    comps.push_back(std::move(comp));
  }
  // Allocate in occurrence order with side indices as the tie-breaker.
  llvm::sort(comps, [](const CompInfo &a, const CompInfo &b) {
    return std::tie(a.minPoint, a.sideIdxs) < std::tie(b.minPoint, b.sideIdxs);
  });

  // Assign distinct IDs to components that share an anchor.
  for (auto &comp : comps) {
    llvm::SmallVector<OperationBase *> anchors;
    for (int64_t i : comp.sideIdxs)
      anchors.push_back(sides[i].anchor);
    for (int64_t slot = 0; slot < comp.slotNum; ++slot) {
      auto bufId =
          bufIdSolver.allocateForAnchors(anchors, options.allowIdSharing);
      if (!bufId.has_value())
        return false;
      comp.bufIds.push_back(bufId.value());
    }
  }

  // Give both endpoints the same ID list and rotation metadata.
  for (auto &comp : comps) {
    EventIdInfo eventIdInfo(static_cast<int64_t>(comp.bufIds.size()));
    if (comp.multibufferLoop && comp.bufIds.size() > 1)
      eventIdInfo.multiBufferInfo.emplace(comp.multibufferLoop);
    for (int64_t i : comp.sideIdxs) {
      for (const auto *hz : sides[i].hazards) {
        auto *producer = cast<RWOperation>(hz->prodOcc->op);
        auto *consumer = cast<RWOperation>(hz->consOcc->op);
        auto pair = std::make_unique<ConflictPair>(
            producer, consumer, producer, consumer, hz->prodOcc, hz->consOcc,
            CorePipeInfo(producer->coreType, hz->prodPipe),
            CorePipeInfo(consumer->coreType, hz->consPipe),
            hz->prodOcc->endIndex, hz->consOcc->startIndex);
        pair->idKind = SyncIdKind::Buffer;
        pair->eventIdInfo = eventIdInfo;
        assignBufferIds(*pair, comp.bufIds);
        LLVM_DEBUG({
          llvm::dbgs() << "buf-sync: set occ" << hz->prodOcc->syncIrIndex << " "
                       << stringifyPIPE(hz->prodPipe) << " mode1 "
                       << producer->str(0, false) << " -> wait occ"
                       << hz->consOcc->syncIrIndex << " "
                       << stringifyPIPE(hz->consPipe) << " mode0 "
                       << consumer->str(0, false) << " ids=";
          llvm::interleaveComma(comp.bufIds, llvm::dbgs());
          llvm::dbgs() << "\n";
        });
        chosenConflictedPairs.push_back(std::move(pair));
        numBrackets += 2;
      }
    }
  }
  return true;
}

// Select conflict pairs, falling back to all-pipe barriers on ID exhaustion.
void SyncSolverBufV1::solveBuf() {
  processOrders();
  if (!allocateBufferPairs()) {
    // Sync IR without a backing MLIR function has no diagnostic anchor.
    if (funcOp)
      funcOp->emitWarning()
          << "buf-sync: buffer-id pool exhausted ("
          << bufIdSolver.getMaxBufIds() << " ids) in function '"
          << funcOp.getSymName()
          << "'; falling back to pipe_barrier[<PIPE_ALL>] before every "
             "read/write op";
    LLVM_DEBUG(llvm::dbgs() << "buf-sync solver ran out of buffer ids; "
                               "emitting barrier-all fallback\n");
    chosenConflictedPairs.clear();
    emittedBarriers.clear();
    numBrackets = 0;
    // A static anchor can appear in many unrolled occurrences. Emit one
    // fallback barrier per anchor.
    for (auto &occ : syncIr) {
      if (isa_and_nonnull<RWOperation>(occ->op))
        emitPipeBarrier(occ.get(), hivm::PIPE::PIPE_ALL,
                        hivm::TCoreType::CUBE_OR_VECTOR);
    }
  }
}

std::unique_ptr<SyncSolverBufBase>
mlir::hivm::syncsolver::createBufSyncSolverV1(
    std::unique_ptr<IRTranslator> irTranslator) {
  return std::make_unique<SyncSolverBufV1>(std::move(irTranslator));
}
