//===------- SyncSolverBufTester.cpp ---- Buffer Sync Solver Tester -------===//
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
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/IntraCoreBufGSS/SyncSolverBufTester.h"

#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"

#include <map>

#define DEBUG_TYPE "hivm-buf-sync-tester"

using namespace mlir;
using namespace hivm::syncsolver;

llvm::LogicalResult BufSyncTester::checkMergedBrackets(OperationBase *op) {
  auto *scope = dyn_cast<Scope>(op);
  if (!scope)
    return llvm::success();
  SmallVector<BufSyncOp *> open;
  for (const auto &child : scope->body) {
    if (auto *get = dyn_cast<GetBufOpNode>(child.get())) {
      open.push_back(get);
    } else if (auto *release = dyn_cast<RlsBufOpNode>(child.get())) {
      auto it = llvm::find_if(open, [&](BufSyncOp *get) {
        return get->hasSameBufferStream(*release);
      });
      if (it == open.end())
        return llvm::failure();
      open.erase(it);
    } else if (isa<Scope>(child.get()) &&
               (!open.empty() || failed(checkMergedBrackets(child.get())))) {
      return llvm::failure();
    }
  }
  return llvm::success(open.empty());
}

llvm::LogicalResult BufSyncTester::checkEmptyBrackets(OperationBase *op) {
  auto *scope = dyn_cast<Scope>(op);
  if (!scope)
    return llvm::success();
  for (auto it = scope->body.begin(); it != scope->body.end(); ++it) {
    if (auto *get = dyn_cast<GetBufOpNode>(it->get())) {
      if (++it == scope->body.end())
        return llvm::failure();
      auto *release = dyn_cast<RlsBufOpNode>(it->get());
      if (!release || !get->hasSameBufferStream(*release))
        return llvm::failure();
    } else if (isa<RlsBufOpNode>(it->get()) ||
               llvm::failed(checkEmptyBrackets(it->get()))) {
      return llvm::failure();
    }
  }
  return llvm::success();
}

void BufSyncTester::fillPipelines(OperationBase *op, Scope *counterScope) {
  assert(op != nullptr);
  if (auto *bufSyncOp = dyn_cast<BufSyncOp>(op)) {
    CorePipeInfo corePipe(bufSyncOp->coreType, bufSyncOp->pipe);
    auto *rotationLoop = bufSyncOp->getMultibufferLoop();
    int rotationIdx = rotationLoop ? countersMap.lookup(rotationLoop) : 0;
    pipelineQue[corePipe].push_back({{idx++, getRand()}, {op, rotationIdx}});
    return;
  }

  // A rotating flag selects its event from the counter of the owning loop.
  if (auto *flag = dyn_cast<SetWaitOp>(op);
      flag && !flag->allAtOnce && flag->eventIds.size() > 1) {
    Scope *scope = counterScope;
    int64_t offset = 0;
    if (auto preload = flag->eventIdInfo.cvPreloadingInfo) {
      scope = preload->cvPreloadingLoop;
      offset = isa<SetFlagOp>(flag) ? preload->preloadOffset1
                                    : preload->preloadOffset2;
    } else if (auto multi = flag->eventIdInfo.multiBufferInfo) {
      scope = multi->multibufferScope;
    }
    int64_t count = flag->eventIds.size();
    int64_t slot = countersMap.lookup(scope) % count;
    // The two-slot selector chooses its first event when the low bit is set.
    if (count == 2)
      slot = 1 - slot;
    slot = ((slot - offset) % count + count) % count;
    auto pipe = isa<SetFlagOp>(flag) ? flag->pipeSrc : flag->pipeDst;
    pipelineQue[{flag->coreType, pipe}].push_back(
        {{idx++, getRand()}, {op, static_cast<int>(slot)}});
    return;
  }

  // Unroll every serial loop, including when multibuffering is off, so a
  // loop-carried reuse is simulated. Preload loops stay on the base path.
  if (auto *loopOp = dyn_cast<Loop>(op)) {
    if (!loopOp->isCVPreloadingLoop) {
      assert(loopOp->haveCounter);
      int numIter = loopOp->isParallel ? 1 : loop_unrolling_num;
      if (isTrueWithProbability(dead_loop_prob_a, dead_loop_prob_b))
        numIter = 0;
      // Each region owns a slot counter, as in LowerMultiBufferCounter.
      auto visitRegion = [&](Scope *region) {
        countersMap[loopOp] = countersMap.lookup(region);
        fillPipelines(region, loopOp);
        ++countersMap[region];
      };
      for (int i = 0; i < numIter; ++i) {
        for (auto &bodyOp : loopOp->body)
          visitRegion(cast<Scope>(bodyOp.get()));
      }
      // A while loop evaluates the condition once more on exit, even when
      // its body never runs.
      if (loopOp->body.size() == 2)
        visitRegion(cast<Scope>(loopOp->body.front().get()));
      return;
    }
  }

  // The base traversal dispatches back here for child operations.
  SyncTester::fillPipelines(op, counterScope);
}

// Issue younger work before retiring releases so a missing acquire can expose
// an overlapping access even when its pipe has already issued a release.
llvm::LogicalResult BufSyncTester::runSimulation(int runId, bool debugPrint) {
  auto effId = [](BufSyncOp *bufSyncOp, int rotationIdx) -> int64_t {
    const auto &ids = bufSyncOp->bufIds;
    assert(!ids.empty());
    if (ids.size() == 1 || !bufSyncOp->getMultibufferLoop())
      return ids.front();
    size_t slot = rotationIdx % ids.size();
    // Match the two-slot select in CodeGenerator.
    return ids[ids.size() == 2 ? 1 - slot : slot];
  };
  auto addrOf = [](RWOperation *rwOp, int loopIdx,
                   bool isWrite) -> llvm::SmallVector<int64_t> {
    llvm::SmallVector<int64_t> ret;
    auto &list = isWrite ? rwOp->writeMemInfo : rwOp->readMemInfo;
    for (auto &memInfo : list) {
      if (!memInfo.pointerLikeInfo)
        continue;
      auto &addrs = memInfo.pointerLikeInfo->addresses;
      if (addrs.empty())
        continue;
      ret.push_back(addrs[loopIdx % static_cast<int>(addrs.size())]);
    }
    return ret;
  };

  // Each SET publishes one event for its directed pipe pair. Flag IDs and
  // buffer IDs are independent even when their integer values coincide.
  llvm::DenseMap<std::pair<hivm::PIPE, hivm::PIPE>, std::multiset<int64_t>>
      triggeredFlags;
  auto flagId = [](SetWaitOp *op, int loopIndex) {
    assert(!op->eventIds.empty());
    return op->eventIds[loopIndex % op->eventIds.size()];
  };

  struct Release {
    CorePipeInfo pipe;
    int64_t id;
    BufSyncMode mode;
    int schedulePriority;
    bool issued = false;
  };
  // Include unissued releases: a GET may reach the head of its pipe before
  // an earlier RLS on another pipe has even issued.
  std::map<int, Release> releases;
  for (const auto &[pipe, queue] : pipelineQue)
    for (const auto &entry : queue)
      if (auto *op = dyn_cast<RlsBufOpNode>(entry.second.first))
        releases.emplace(entry.first.first,
                         Release{pipe, effId(op, entry.second.second), op->mode,
                                 entry.first.second});

  auto earlierRelease = [&](int index, auto matches) {
    return std::any_of(
        releases.begin(), releases.lower_bound(index),
        [&](const auto &entry) { return matches(entry.second); });
  };

  // Keep accesses until they retire. A conflicting access must wait for
  // earlier accesses even when the scheduler has yet to issue them.
  llvm::DenseMap<int64_t, std::set<int>> pendingReads, pendingWrites;
  llvm::DenseMap<CorePipeInfo, llvm::SmallVector<int>> runningOps;
  struct Access {
    RWOperation *op = nullptr;
    llvm::SmallVector<int64_t> reads;
    llvm::SmallVector<int64_t> writes;
  };
  std::vector<Access> accesses(idx);
  for (const auto &[corePipe, pipeQue] : pipelineQue) {
    for (const auto &entry : pipeQue) {
      auto [op, loopIdx] = entry.second;
      auto *rwOp = dyn_cast<RWOperation>(op);
      if (rwOp == nullptr)
        continue;
      int programIndex = entry.first.first;
      auto &access = accesses[programIndex];
      access = {rwOp, addrOf(rwOp, loopIdx, false),
                addrOf(rwOp, loopIdx, true)};
      for (auto address : access.reads)
        pendingReads[address].insert(programIndex);
      for (auto address : access.writes)
        pendingWrites[address].insert(programIndex);
    }
  }
  std::set<int> allIndexes;
  for (int i = 0; i < idx; i++) {
    allIndexes.insert(i);
  }
  auto corePipeAll =
      CorePipeInfo(hivm::TCoreType::CUBE_OR_VECTOR, hivm::PIPE::PIPE_ALL);
  auto &pipeAllQue = pipelineQue[corePipeAll];

  auto findConflict = [&](int programIndex) -> std::optional<int> {
    auto earlierAccess = [&](const auto &pending,
                             int64_t address) -> std::optional<int> {
      auto it = pending.find(address);
      if (it != pending.end() && !it->second.empty() &&
          *it->second.begin() < programIndex)
        return *it->second.begin();
      return std::nullopt;
    };
    for (auto address : accesses[programIndex].reads) {
      if (auto conflict = earlierAccess(pendingWrites, address))
        return conflict;
    }
    for (auto address : accesses[programIndex].writes) {
      if (auto conflict = earlierAccess(pendingWrites, address))
        return conflict;
      if (auto conflict = earlierAccess(pendingReads, address))
        return conflict;
    }
    return std::nullopt;
  };
  auto drainPipeBefore = [&](const CorePipeInfo &corePipe, int limit) {
    auto &running = runningOps[corePipe];
    auto end = llvm::lower_bound(running, limit);
    for (int programIndex : llvm::make_range(running.begin(), end)) {
      for (auto address : accesses[programIndex].reads)
        pendingReads[address].erase(programIndex);
      for (auto address : accesses[programIndex].writes)
        pendingWrites[address].erase(programIndex);
    }
    running.erase(running.begin(), end);
  };

  // Runnable pipe set ordered by head: RW first (aggressive overlap), then
  // signals, then barriers, then waits; ties by random tag, then program
  // order. Stalled pipes stay out of the set.
  auto opRank = [](OperationBase *op) {
    if (isa<RWOperation>(op))
      return 0;
    if (isa<RlsBufOpNode, SetFlagOp>(op))
      return 1;
    if (isa<BarrierOp>(op))
      return 2;
    return 3;
  };
  auto compairPipelines = [&](const CorePipeInfo &corePipe1,
                              const CorePipeInfo &corePipe2) {
    auto &pipeQue1 = pipelineQue[corePipe1];
    auto &pipeQue2 = pipelineQue[corePipe2];
    assert(!pipeQue1.empty() || !pipeQue2.empty());
    if (pipeQue1.empty() || pipeQue2.empty()) {
      return pipeQue1.empty();
    }
    auto &[idx1, _op1] = pipeQue1.front();
    auto &[idx2, _op2] = pipeQue2.front();
    auto &op1 = _op1.first;
    auto &op2 = _op2.first;
    int rank1 = opRank(op1), rank2 = opRank(op2);
    if (rank1 != rank2) {
      return rank1 < rank2;
    }
    if (idx1.second != idx2.second) {
      return idx1.second < idx2.second;
    }
    return idx1.first < idx2.first;
  };

  std::set<CorePipeInfo, decltype(compairPipelines)> mainQue(compairPipelines);

  // Pop retired gets (they only gate their own pipe) and re-admit pipes
  // whose head became runnable; leave stalled pipes out of mainQue.
  auto refreshPipeQue = [&](const CorePipeInfo &corePipe) {
    if (corePipe == corePipeAll)
      return;
    mainQue.erase(corePipe);
    auto &pipeQue = pipelineQue[corePipe];
    while (!pipeQue.empty()) {
      auto *getOp = dyn_cast<GetBufOpNode>(pipeQue.front().second.first);
      if (getOp == nullptr)
        break;
      int64_t id = effId(getOp, pipeQue.front().second.second);
      if (getOp->mode == BufSyncMode::MODE0 &&
          earlierRelease(pipeQue.front().first.first, [&](const Release &r) {
            return r.pipe.pipe != corePipe.pipe && r.id == id;
          }))
        return; // mode 0 get still waiting for its release chain
      allIndexes.erase(pipeQue.front().first.first);
      pipeQue.pop_front();
    }
    if (pipeQue.empty())
      return;
    auto [head, loopIndex] = pipeQue.front().second;
    if (auto *wait = dyn_cast<WaitFlagOp>(head)) {
      auto &events = triggeredFlags[{wait->pipeSrc, wait->pipeDst}];
      if (!events.count(flagId(wait, loopIndex)))
        return;
    }
    if (isa<SetFlagOp, BarrierOp>(head) &&
        earlierRelease(pipeQue.front().first.first,
                       [&](const Release &r) { return r.pipe == corePipe; }))
      return;
    mainQue.insert(corePipe);
  };

  for (auto &[corePipe, pipeQue] : pipelineQue)
    refreshPipeQue(corePipe);

  LLVM_DEBUG(if (debugPrint) {
    llvm::dbgs() << "[run " << runId << "] initial queues:\n";
    for (auto &[corePipe, pipeQue] : pipelineQue) {
      if (pipeQue.empty())
        continue;
      llvm::dbgs() << "  " << corePipe.pipe << ":";
      for (auto &e : pipeQue)
        llvm::dbgs() << " (" << e.first.first << ") "
                     << e.second.first->str(0, false);
      llvm::dbgs() << "\n";
    }
  });

  auto checkPipeAll = [&]() {
    if (pipeAllQue.empty()) {
      return false;
    }
    if (!allIndexes.empty() &&
        *allIndexes.begin() < pipeAllQue.front().first.first) {
      return false;
    }
    return true;
  };

  auto getCurCorePipe = [&]() -> std::optional<CorePipeInfo> {
    if (checkPipeAll()) {
      return corePipeAll;
    }
    std::optional<CorePipeInfo> retCorePipe;
    for (auto corePipe : mainQue) {
      if (pipeAllQue.empty() || (pipelineQue[corePipe].front().first.first <
                                 pipeAllQue.front().first.first)) {
        retCorePipe = corePipe;
        break;
      }
    }
    if (retCorePipe.has_value()) {
      mainQue.erase(retCorePipe.value());
    }
    return retCorePipe;
  };

  while (!allIndexes.empty()) {
    auto curCorePipe = getCurCorePipe();
    if (!curCorePipe.has_value()) {
      // Retire one eligible release, then retry issue. Only accesses older
      // than that release have completed. Younger accesses remain in flight.
      // Independent releases may retire out of program order. Reuse the
      // schedule's random tags so an unrelated release cannot always mask
      // a missing mode 1 dependency by retiring first.
      auto ready = releases.end();
      for (auto it = releases.begin(); it != releases.end(); ++it) {
        const Release &r = it->second;
        if (!r.issued || (ready != releases.end() &&
                          ready->second.schedulePriority <= r.schedulePriority))
          continue;
        if (!earlierRelease(it->first, [&](const Release &prior) {
              return prior.pipe == r.pipe ||
                     (r.mode == BufSyncMode::MODE1 && prior.id == r.id);
            }))
          ready = it;
      }
      if (ready != releases.end()) {
        drainPipeBefore(ready->second.pipe, ready->first);
        allIndexes.erase(ready->first);
        releases.erase(ready);
        for (const auto &entry : pipelineQue)
          refreshPipeQue(entry.first);
        continue;
      }
      LLVM_DEBUG({
        llvm::dbgs() << "buf-tester deadlock at run " << runId
                     << ": stalled heads:\n";
        for (auto &[corePipe, pipeQue] : pipelineQue) {
          if (!pipeQue.empty())
            llvm::dbgs() << "  " << corePipe.coreType << ' ' << corePipe.pipe
                         << ": " << pipeQue.front().second.first->str(0, false)
                         << "\n";
        }
      });
      return llvm::failure();
    }
    auto curPipe = curCorePipe.value();
    auto &pipeQue = pipelineQue[curPipe];
    assert(!pipeQue.empty());
    auto [curOp, curLoopIdx] = pipeQue.front().second;
    int programIndex = pipeQue.front().first.first;
    if (!isa<RlsBufOpNode>(curOp))
      allIndexes.erase(programIndex);
    pipeQue.pop_front();

    LLVM_DEBUG(if (debugPrint) {
      llvm::dbgs() << "[run " << runId << " idx " << programIndex << "] "
                   << curPipe.coreType << ' ' << curPipe.pipe << ": "
                   << curOp->str(0, false);
      if (auto *rwOp = dyn_cast<RWOperation>(curOp)) {
        llvm::dbgs() << " r=[";
        llvm::interleaveComma(addrOf(rwOp, curLoopIdx, false), llvm::dbgs());
        llvm::dbgs() << "] w=[";
        llvm::interleaveComma(addrOf(rwOp, curLoopIdx, true), llvm::dbgs());
        llvm::dbgs() << "]";
      }
      llvm::dbgs() << '\n';
    });

    if (isa<RWOperation>(curOp)) {
      if (auto conflict = findConflict(programIndex)) {
        LLVM_DEBUG({
          llvm::dbgs() << "buf-tester conflict at run " << runId << ": access "
                       << programIndex << " issued before conflicting access "
                       << *conflict << " retired\n"
                       << curOp->str(2, true) << '\n'
                       << accesses[*conflict].op->str(2, true) << '\n';
        });
        return llvm::failure();
      }
      runningOps[curPipe].push_back(programIndex);
    } else if (auto *set = dyn_cast<SetFlagOp>(curOp)) {
      drainPipeBefore(curPipe, programIndex);
      triggeredFlags[{set->pipeSrc, set->pipeDst}].insert(
          flagId(set, curLoopIdx));
      CorePipeInfo dst(set->coreType, set->pipeDst);
      if (pipelineQue.count(dst))
        refreshPipeQue(dst);
    } else if (auto *wait = dyn_cast<WaitFlagOp>(curOp)) {
      auto &events = triggeredFlags[{wait->pipeSrc, wait->pipeDst}];
      events.erase(events.find(flagId(wait, curLoopIdx)));
    } else if (isa<RlsBufOpNode>(curOp)) {
      releases.at(programIndex).issued = true;
    } else if (auto *barrierOp = dyn_cast<BarrierOp>(curOp)) {
      if (barrierOp->pipe == hivm::PIPE::PIPE_ALL) {
        for (auto &[corePipe, ops] : runningOps)
          drainPipeBefore(corePipe, programIndex);
      } else {
        drainPipeBefore(curPipe, programIndex);
      }
    } else {
      llvm::report_fatal_error("Unexpected op in buffer tester pipeline");
    }
    refreshPipeQue(curPipe);
  }
  return llvm::success();
}
