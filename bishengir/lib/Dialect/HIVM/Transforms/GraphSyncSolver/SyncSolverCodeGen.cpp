//===--------- SyncSolverCodeGen.cpp ---- Graph Sync Solver ---------------===//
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

#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverCodeGen.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/SCF/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include <cassert>
#include <deque>
#include <memory>
#include <tuple>
#include <utility>

#define DEBUG_TYPE "hivm-gss-code-gen"

using namespace mlir;
using namespace hivm::syncsolver;

// Landing block of \p opBase from its own state, creating nothing.
// A scope-end place holder whose result-less scf.if still lacks an else block
// names no block yet: that one returns null, and setProperInsertionPoint
// creates the block before asking again.
static Block *findAnchorBlock(OperationBase *opBase) {
  if (auto *placeHolderOp = dyn_cast<PlaceHolder>(opBase)) {
    if (placeHolderOp->block != nullptr)
      return placeHolderOp->block;
    for (OperationBase *linked :
         {placeHolderOp->beforeOp, placeHolderOp->afterOp})
      if (linked != nullptr && linked->op != nullptr)
        return linked->op->getBlock();
    return nullptr;
  }
  return opBase->op != nullptr ? opBase->op->getBlock() : nullptr;
}

// Choose where to insert generated sync ops (handles function-scope,
// placeholder, blocks, op-based insertion).
void CodeGenerator::setProperInsertionPoint(IRRewriter &rewriter,
                                            OperationBase *opBase,
                                            bool insertAfterOp) {
  if (opBase->parentOp == funcIr.get()) {
    if (insertAfterOp) {
      auto returnOp = utils::getAssumedUniqueReturnOp(funcOp);
      rewriter.setInsertionPoint(returnOp);
    } else {
      if (!resultFuncIrWasGenerated) {
        auto *scopeOp = dyn_cast<Scope>(opBase);
        const auto &it = llvm::find_if(
            scopeOp->body, [](const std::unique_ptr<OperationBase> &opBase) {
              return opBase->op != nullptr;
            });
        assert(it != scopeOp->body.end());
        auto *frontOp = (*it)->op;
        assert(frontOp != nullptr);
        rewriter.setInsertionPoint(frontOp);
      } else {
        rewriter.setInsertionPointToStart(
            &dyn_cast<func::FuncOp>(funcIr->op).getBody().front());
      }
    }
  } else if (auto *placeHolderOp = dyn_cast<PlaceHolder>(opBase)) {
    if (placeHolderOp->block == nullptr &&
        (placeHolderOp->scopeBegin != nullptr ||
         placeHolderOp->scopeEnd != nullptr)) {
      auto *branchScope = dyn_cast<Scope>(placeHolderOp->parentOp);
      if (branchScope != nullptr) {
        auto *condition = dyn_cast<Condition>(branchScope->parentOp);
        if (condition != nullptr && condition->op != nullptr) {
          auto ifOp = dyn_cast<scf::IfOp>(condition->op);
          if (ifOp != nullptr) {
            if (ifOp.getElseRegion().empty()) {
              assert(!ifOp.getNumResults() &&
                     "result-ful scf.if must have a concrete else block");
              Block *elseBlock = rewriter.createBlock(&ifOp.getElseRegion());
              rewriter.setInsertionPointToEnd(elseBlock);
              rewriter.create<scf::YieldOp>(ifOp.getLoc());
            }
            placeHolderOp->block = &ifOp.getElseRegion().front();
          }
        }
      }
    }
    // The block comes from findAnchorBlock; only the position inside it is
    // this function's own.
    Block *anchorBlock = findAnchorBlock(opBase);
    if (anchorBlock == nullptr) {
      llvm::report_fatal_error(
          "setProperInsertionPoint: unhandled place-holder op case.");
    }
    if (placeHolderOp->block != nullptr) {
      if (placeHolderOp->scopeBegin) {
        rewriter.setInsertionPointToStart(anchorBlock);
      } else if (!anchorBlock->empty() &&
                 anchorBlock->back().hasTrait<mlir::OpTrait::IsTerminator>()) {
        rewriter.setInsertionPoint(&anchorBlock->back());
      } else {
        rewriter.setInsertionPointToEnd(anchorBlock);
      }
    } else {
      assert(placeHolderOp->beforeOp == nullptr ||
             placeHolderOp->afterOp == nullptr);
      OperationBase *linkedOpBase = placeHolderOp->beforeOp != nullptr
                                        ? placeHolderOp->beforeOp
                                        : placeHolderOp->afterOp;
      assert(linkedOpBase != nullptr);
      assert(linkedOpBase->op != nullptr);
      if (insertAfterOp) {
        rewriter.setInsertionPointAfter(linkedOpBase->op);
      } else {
        rewriter.setInsertionPoint(linkedOpBase->op);
      }
    }
  } else {
    assert(opBase->op != nullptr);
    if (insertAfterOp) {
      rewriter.setInsertionPointAfter(opBase->op);
    } else {
      rewriter.setInsertionPoint(opBase->op);
    }
  }
}

// Determine a proper Location for newly generated ops based on opBase context.
Location CodeGenerator::getProperLoc(OperationBase *opBase) {
  assert(opBase != nullptr);
  if (auto *placeHolderOp = dyn_cast<PlaceHolder>(opBase)) {
    if (placeHolderOp->block != nullptr) {
      assert(placeHolderOp->block->getParentOp() != nullptr);
      return placeHolderOp->block->getParentOp()->getLoc();
    } else if (placeHolderOp->beforeOp != nullptr) {
      assert(placeHolderOp->afterOp == nullptr);
      assert(placeHolderOp->beforeOp->op != nullptr);
      return placeHolderOp->beforeOp->op->getLoc();
    } else if (placeHolderOp->afterOp != nullptr) {
      assert(placeHolderOp->beforeOp == nullptr);
      assert(placeHolderOp->afterOp->op != nullptr);
      return placeHolderOp->afterOp->op->getLoc();
    } else if (placeHolderOp->scopeBegin != nullptr ||
               placeHolderOp->scopeEnd != nullptr) {
      // Empty-falseScope placeholder (no block, no before/after links):
      // fall back to the enclosing Condition's scf.if location.
      if (opBase->parentOp != nullptr) {
        auto *condition =
            dyn_cast_or_null<Condition>(opBase->parentOp->parentOp);
        if (condition != nullptr && condition->op != nullptr) {
          return condition->op->getLoc();
        }
        return getProperLoc(opBase->parentOp);
      }
    } else {
      llvm::report_fatal_error("getProperLoc: unhandled place-holder op case.");
    }
  }
  if (opBase->op == nullptr && opBase->parentOp != nullptr) {
    return getProperLoc(opBase->parentOp);
  }
  assert(opBase->op != nullptr);
  return opBase->op->getLoc();
}

void CodeGenerator::insertBlockAllOp(IRRewriter &rewriter,
                                     OperationBase *opBase,
                                     BarrierOp *barrierOp, bool insertAfterOp) {
  assert(opBase != nullptr && barrierOp != nullptr);
  if (barrierOp->pipe != PIPE::PIPE_ALL) {
    llvm::report_fatal_error(
        "barriers in cross-core sync are expected to be of type "
        "barrier-all only.");
  }

  PatternRewriter::InsertionGuard guard(rewriter);
  setProperInsertionPoint(rewriter, opBase, insertAfterOp);

  auto *ctx = funcOp->getContext();
  Location loc = getProperLoc(opBase);
  auto cubeCoreAttr = hivm::TCoreTypeAttr::get(ctx, TCoreType::CUBE);
  auto vectorCoreAttr = hivm::TCoreTypeAttr::get(ctx, TCoreType::VECTOR);

  const auto intraBlockSyncFlagIdAttr1 =
      rewriter.getI64IntegerAttr(blockAllIntraSyncFlagId1);
  const auto intraBlockSyncFlagIdAttr2 =
      rewriter.getI64IntegerAttr(blockAllIntraSyncFlagId2);

  auto pipeSAttr = PipeAttr::get(ctx, PIPE::PIPE_S);
  auto pipeAllAttr = PipeAttr::get(ctx, PIPE::PIPE_ALL);

  rewriter.create<PipeBarrierOp>(loc, pipeAllAttr);
  if (!barrierOp->coreType.has_value() ||
      barrierOp->coreType == TCoreType::VECTOR) {
    rewriter.create<hivm::SyncBlockSetOp>(loc, vectorCoreAttr, pipeSAttr,
                                          pipeSAttr, intraBlockSyncFlagIdAttr1);
    rewriter.create<hivm::SyncBlockWaitOp>(
        loc, vectorCoreAttr, pipeSAttr, pipeSAttr, intraBlockSyncFlagIdAttr2);
  }
  if (!barrierOp->coreType.has_value() ||
      barrierOp->coreType == TCoreType::CUBE) {
    rewriter.create<hivm::SyncBlockWaitOp>(
        loc, cubeCoreAttr, pipeSAttr, pipeSAttr, intraBlockSyncFlagIdAttr1);
    rewriter.create<hivm::SyncBlockSetOp>(loc, cubeCoreAttr, pipeSAttr,
                                          pipeSAttr, intraBlockSyncFlagIdAttr2);
  }
}

// Insert a PipeBarrierOp at the resolved insertion point and location.
void CodeGenerator::insertBarrierOp(IRRewriter &rewriter, OperationBase *opBase,
                                    BarrierOp *barrierOp, bool insertAfterOp) {
  assert(opBase != nullptr && barrierOp != nullptr);
  if (options.isCrossCoreMode()) {
    insertBlockAllOp(rewriter, opBase, barrierOp, insertAfterOp);
    return;
  }
  setProperInsertionPoint(rewriter, opBase, insertAfterOp);
  Location loc = getProperLoc(opBase);
  auto pipe = PipeAttr::get(funcOp->getContext(), barrierOp->pipe);
  rewriter.create<PipeBarrierOp>(loc, pipe);
}

// Insert SetFlagOp(s) handling multi-buffer and conditional (first/last iter)
// wrapping.
void CodeGenerator::insertSetFlagOp(IRRewriter &rewriter, OperationBase *opBase,
                                    SetFlagOp *setFlagOp, bool insertAfterOp) {
  assert(opBase != nullptr && setFlagOp != nullptr);
  if (options.isCrossCoreMode()) {
    insertSetBlockFlagOp(rewriter, opBase, setFlagOp, insertAfterOp);
    return;
  }
  if (llvm::succeeded(handleMmadL1SyncOps(rewriter, opBase, setFlagOp))) {
    return;
  }
  if (llvm::succeeded(handleMmadMxL1SyncOps(rewriter, opBase, setFlagOp))) {
    return;
  }
  customMacroCodegen.recordBoundaryArgIfNeeded(
      opBase, setFlagOp, rewriter, [&](SetWaitOp *setWaitOp, Location loc) {
        return getEventIdValue(rewriter, setWaitOp, loc);
      });
  setProperInsertionPoint(rewriter, opBase, insertAfterOp);
  auto *ctx = funcOp->getContext();
  Location loc = getProperLoc(opBase);
  assert(!setFlagOp->checkFirstIter);
  if (setFlagOp->checkLastIter) {
    auto *parentLoop = OperationBase::getParentloop(setFlagOp);
    auto forOp = dyn_cast<scf::ForOp>(parentLoop->op);
    // checkLastIter is a backward-sync optimization that requires a static
    // last-iteration predicate. Upstream analysis (see SyncAnalysis.cpp ~
    // line 1006) only sets it for scf.for parents; if we ever land here
    // with an scf.while parent, the analysis is broken and silently
    // dropping the conditional would deadlock the kernel.
    assert(forOp != nullptr &&
           "checkLastIter must only be set on scf.for parents");
    Value cond = getIsLastIterationValue(forOp, loc, rewriter);
    auto ifOp = rewriter.create<scf::IfOp>(loc, cond);
    rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
  }
  auto setPipe = PipeAttr::get(ctx, setFlagOp->pipeSrc);
  auto waitPipe = PipeAttr::get(ctx, setFlagOp->pipeDst);
  if (!setFlagOp->allAtOnce && setFlagOp->eventIds.size() > 1) {
    auto selectedBuffer = setFlagOp->eventIdInfo.poolSlotSyncInfo
                              ? getPoolSlotSelectOp(rewriter, setFlagOp, loc)
                              : getMultiBufferSelectOp(rewriter, setFlagOp);
    rewriter.create<hivm::SetFlagOp>(loc, setPipe, waitPipe, EventAttr{},
                                     selectedBuffer);
  } else {
    for (auto eventId : setFlagOp->eventIds) {
      auto eventIdAttr = EventAttr::get(ctx, static_cast<hivm::EVENT>(eventId));
      rewriter.create<hivm::SetFlagOp>(loc, setPipe, waitPipe, eventIdAttr,
                                       Value{});
    }
  }
}

// Insert WaitFlagOp(s) handling multi-buffer and conditional wrapping.
void CodeGenerator::insertWaitFlagOp(IRRewriter &rewriter,
                                     OperationBase *opBase,
                                     WaitFlagOp *waitFlagOp,
                                     bool insertAfterOp) {
  assert(opBase != nullptr && waitFlagOp != nullptr);
  if (options.isCrossCoreMode()) {
    insertWaitBlockFlagOp(rewriter, opBase, waitFlagOp, insertAfterOp);
    return;
  }
  if (llvm::succeeded(handleMmadL1SyncOps(rewriter, opBase, waitFlagOp))) {
    return;
  }
  if (llvm::succeeded(handleMmadMxL1SyncOps(rewriter, opBase, waitFlagOp))) {
    return;
  }
  customMacroCodegen.recordBoundaryArgIfNeeded(
      opBase, waitFlagOp, rewriter, [&](SetWaitOp *setWaitOp, Location loc) {
        return getEventIdValue(rewriter, setWaitOp, loc);
      });
  setProperInsertionPoint(rewriter, opBase, insertAfterOp);
  auto *ctx = funcOp->getContext();
  Location loc = getProperLoc(opBase);
  assert(!waitFlagOp->checkLastIter);
  if (waitFlagOp->checkFirstIter) {
    auto *parentLoop = OperationBase::getParentloop(waitFlagOp);
    auto forOp = dyn_cast<scf::ForOp>(parentLoop->op);
    // Symmetric to checkLastIter above: this is a backward-sync prologue
    // optimization gated on the dynamic first-iteration predicate; only
    // valid for scf.for parents.
    assert(forOp != nullptr &&
           "checkFirstIter must only be set on scf.for parents");
    Value cond = getIsFirstIterationValue(forOp, loc, rewriter);
    auto ifOp = rewriter.create<scf::IfOp>(loc, cond);
    rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
  }
  auto setPipe = PipeAttr::get(ctx, waitFlagOp->pipeSrc);
  auto waitPipe = PipeAttr::get(ctx, waitFlagOp->pipeDst);
  if (!waitFlagOp->allAtOnce && waitFlagOp->eventIds.size() > 1) {
    auto selectedBuffer = waitFlagOp->eventIdInfo.poolSlotSyncInfo
                              ? getPoolSlotSelectOp(rewriter, waitFlagOp, loc)
                              : getMultiBufferSelectOp(rewriter, waitFlagOp);
    rewriter.create<hivm::WaitFlagOp>(loc, setPipe, waitPipe, EventAttr{},
                                      selectedBuffer);
  } else {
    for (auto eventId : waitFlagOp->eventIds) {
      auto eventIdAttr = EventAttr::get(ctx, static_cast<hivm::EVENT>(eventId));
      rewriter.create<hivm::WaitFlagOp>(loc, setPipe, waitPipe, eventIdAttr,
                                        Value{});
    }
  }
}

// Insert SetBlockFlagOp(s) handling multi-buffer and conditional (first/last
// iter) wrapping.
void CodeGenerator::insertSetBlockFlagOp(IRRewriter &rewriter,
                                         OperationBase *opBase,
                                         SetFlagOp *setFlagOp,
                                         bool insertAfterOp) {
  assert(opBase != nullptr && setFlagOp != nullptr);
  setProperInsertionPoint(rewriter, opBase, insertAfterOp);
  auto *ctx = funcOp->getContext();
  Location loc = getProperLoc(opBase);
  assert(setFlagOp->coreType == hivm::TCoreType::VECTOR ||
         setFlagOp->coreType == hivm::TCoreType::CUBE);
  auto coreTypeAttr = hivm::TCoreTypeAttr::get(ctx, setFlagOp->coreType);
  assert(!setFlagOp->checkLastIter);
  auto setPipe = PipeAttr::get(ctx, setFlagOp->pipeSrc);
  auto waitPipe = PipeAttr::get(ctx, setFlagOp->pipeDst);
  if (!setFlagOp->allAtOnce && setFlagOp->eventIds.size() > 1) {
    auto selectedBuffer = getMultiBufferBlockSelectOp(rewriter, setFlagOp);
    rewriter.create<hivm::SyncBlockSetOp>(loc, coreTypeAttr, setPipe, waitPipe,
                                          selectedBuffer);
  } else {
    for (auto eventId : setFlagOp->eventIds) {
      rewriter.create<hivm::SyncBlockSetOp>(
          loc, coreTypeAttr, setPipe, waitPipe,
          rewriter.getI64IntegerAttr(eventId));
    }
  }
}

// Insert WaitBlockFlagOp(s) handling multi-buffer and conditional wrapping.
void CodeGenerator::insertWaitBlockFlagOp(IRRewriter &rewriter,
                                          OperationBase *opBase,
                                          WaitFlagOp *waitFlagOp,
                                          bool insertAfterOp) {
  assert(opBase != nullptr && waitFlagOp != nullptr);
  setProperInsertionPoint(rewriter, opBase, insertAfterOp);
  auto *ctx = funcOp->getContext();
  Location loc = getProperLoc(opBase);
  assert(waitFlagOp->coreType == hivm::TCoreType::VECTOR ||
         waitFlagOp->coreType == hivm::TCoreType::CUBE);
  auto coreTypeAttr = hivm::TCoreTypeAttr::get(ctx, waitFlagOp->coreType);
  assert(!waitFlagOp->checkFirstIter);
  auto setPipe = PipeAttr::get(ctx, waitFlagOp->pipeSrc);
  auto waitPipe = PipeAttr::get(ctx, waitFlagOp->pipeDst);
  if (!waitFlagOp->allAtOnce && waitFlagOp->eventIds.size() > 1) {
    auto selectedBuffer = getMultiBufferBlockSelectOp(rewriter, waitFlagOp);
    rewriter.create<hivm::SyncBlockWaitOp>(loc, coreTypeAttr, setPipe, waitPipe,
                                           selectedBuffer);
  } else {
    for (auto eventId : waitFlagOp->eventIds) {
      rewriter.create<hivm::SyncBlockWaitOp>(
          loc, coreTypeAttr, setPipe, waitPipe,
          rewriter.getI64IntegerAttr(eventId));
    }
  }
}

static int64_t add_modular(int64_t a, int64_t b, int64_t mod) {
  return ((a % mod + b % mod) % mod + mod) % mod;
}

llvm::SmallVector<int64_t>
CodeGenerator::getEventIdsWithOffset(const llvm::SmallVector<int64_t> &eventIds,
                                     int64_t offset) {
  if (!offset) {
    return eventIds;
  }

  int64_t eventIdsSize = eventIds.size();
  llvm::SmallVector<int64_t> newEventIds(eventIdsSize);
  for (auto [i, eventId] : llvm::enumerate(eventIds)) {
    // newEventIds[i] = oldEventIds[(i-offset)%num];
    // newEventIds[(i+offset)%num] = oldEventIds[i];
    int64_t newIdx = add_modular(i, offset, eventIdsSize);
    newEventIds[newIdx] = eventId;
  }
  return newEventIds;
}

// Landing block of \p opBase, or null when its state names none yet.
// A place holder never climbs: an enclosing block is not where its flag goes.
Block *CodeGenerator::getFlagLandingBlock(OperationBase *opBase) {
  if (!opBase)
    return nullptr;
  if (opBase->parentOp == funcIr.get())
    return &funcOp.getBody().front();
  if (isa<PlaceHolder>(opBase))
    return findAnchorBlock(opBase);
  if (opBase->op)
    return opBase->op->getBlock();
  // A synthesized op has no MLIR op: the template performs the real one.
  // => its landing block is the innermost enclosing op's block.
  // The MTE1 -> MTE2 set inside mmadL1 relies on that: without a landing
  // block its handshake keeps the loop counter while the slot moves into
  // the block.
  for (OperationBase *cur = opBase->parentOp; cur != nullptr;
       cur = cur->parentOp)
    if (cur->op)
      return cur->op->getBlock();
  return nullptr;
}
/// Collect, per multi-buffer handshake, the block whose counter drives it.
/// key := (consumer block, id set)
/// One id set resolved to two blocks stays split: each rotates on its own.
/// The rotation follows the consuming block's execution count.
/// The trip count equals it only while that block runs every iteration.
/// A guard is what skips an iteration => the counter belongs to that block.
/// The block comes from the pair's consumers, the same query
/// EnableMultiBuffer asks, so slot select and ids read one counter.
/// The sync maps hold their final flag positions when this runs. No such
/// block, or a flag outside the consumed block, keeps the loop counter.
void CodeGenerator::collectCounterAnchors() {
  // Record one handshake's counter block, or that its set keeps the loop
  // counter.
  auto record = [&](OperationBase *opBase, SyncOp *syncOp) {
    auto *setWaitOp = dyn_cast<SetWaitOp>(syncOp);
    // allAtOnce -> a static id sequence; eventIds.size() < 2 -> no dynamic id
    // read
    // => neither consumes a counter.
    if (!setWaitOp || setWaitOp->allAtOnce || setWaitOp->eventIds.size() < 2)
      return;
    // preload pair => keyed on its cv-pipelining loop and per-end offset
    // => never matches an id set collected from the multi-buffer scope
    if (!setWaitOp->eventIdInfo.multiBufferInfo)
      return;
    auto *multibufferScope = dyn_cast<Loop>(
        setWaitOp->eventIdInfo.multiBufferInfo->multibufferScope);
    if (!multibufferScope || !opBase)
      return;
    auto multibufferLoop = dyn_cast<LoopLikeOpInterface>(multibufferScope->op);
    if (!multibufferLoop)
      return;
    // The counter lives where the pair's consumers live.
    Block *counterBlock = getMultiBufferConsumerBlock(
        setWaitOp->eventIdInfo.multiBufferInfo->buffers);
    if (!counterBlock)
      return;
    // Several handshakes may share one id set, and one decision must not
    // overwrite another's.
    auto &perLoop = multiBufferIdAnchors[multibufferLoop];
    auto [it, inserted] =
        perLoop.try_emplace(std::make_pair(counterBlock, setWaitOp->eventIds));
    if (!inserted)
      return;
    // The flag must land inside that block, or that id could not read it.
    // A branch scope's place holder carries the then/else block, while
    // opBase->op may sit in the loop body: take the place holder's block.
    Block *landingBlock = getFlagLandingBlock(opBase);
    it->second = (landingBlock && blockEncloses(counterBlock, landingBlock))
                     ? counterBlock
                     : nullptr;
  };
  for (auto &[opBase, syncOps] : syncMapBefore)
    for (auto &syncOp : syncOps)
      record(opBase, syncOp.get());
  for (auto &[opBase, syncOps] : syncMapAfter)
    for (auto &syncOp : syncOps)
      record(opBase, syncOp.get());
}

Block *CodeGenerator::getMultiBufferIdAnchor(LoopLikeOpInterface loop,
                                             Block *candidate,
                                             llvm::ArrayRef<int64_t> ids) {
  // The key's first field is this handshake's consumer block.
  // The allocator hands one id set to handshakes it never separated, and each
  // of them rotates on its own block.
  // One shared value would tie the ids to the wrong counter.
  if (!candidate)
    return nullptr;
  auto loopIt = multiBufferIdAnchors.find(loop);
  if (loopIt == multiBufferIdAnchors.end())
    return nullptr;
  auto it = loopIt->second.find(std::make_pair(
      candidate, llvm::SmallVector<int64_t>(ids.begin(), ids.end())));
  if (it == loopIt->second.end())
    return nullptr;
  return it->second;
}

// Build/select a runtime i64 value that picks which buffer/event to use for
// multi-buffer sync.
Value CodeGenerator::getNestedIndexModular(IRRewriter &rewriter,
                                           LoopLikeOpInterface multibufferLoop,
                                           int64_t mod, int64_t offset,
                                           Block *counterBlock) {
  Value modularIndex;
  PatternRewriter::InsertionGuard guard(rewriter);
  {
    auto key =
        std::make_tuple(multibufferLoop, mod, /*offset=*/0, counterBlock);
    auto [it, isInserted] = nestedIndexModularMem.insert({key, Value{}});
    if (isInserted) {
      it->second = createNestedIndexModular(rewriter, multibufferLoop, mod,
                                            counterBlock);
    }
    modularIndex = it->second;
  }
  if (offset) {
    auto key = std::make_tuple(multibufferLoop, mod, offset, counterBlock);
    auto [it, isInserted] = nestedIndexModularMem.insert({key, Value{}});
    if (isInserted) {
      auto loc = multibufferLoop->getLoc();
      PatternRewriter::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointAfter(modularIndex.getDefiningOp());
      Value eventIdNumVal =
          rewriter.create<arith::ConstantOp>(loc, rewriter.getIndexAttr(mod));
      Value preloadOffsetVal = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getIndexAttr(add_modular(0, -offset, mod)));
      Value newIndex = rewriter.create<arith::AddIOp>(
          multibufferLoop->getLoc(), modularIndex, preloadOffsetVal);
      it->second = rewriter.create<arith::RemSIOp>(multibufferLoop->getLoc(),
                                                   newIndex, eventIdNumVal);
    }
    modularIndex = it->second;
  }
  return modularIndex;
}

Value CodeGenerator::getMultiBufferSelectOpConsecutive(IRRewriter &rewriter,
                                                       SetWaitOp *syncOp) {
  assert(syncOp != nullptr);
  for (size_t i = 1; i < syncOp->eventIds.size(); i++) {
    if (syncOp->eventIds[i - 1] + 1 != syncOp->eventIds[i]) {
      return nullptr;
    }
  }

  int64_t preloadOffset = 0;
  Loop *multibufferLoopOp{nullptr};
  if (auto cvPreloadingInfo = syncOp->eventIdInfo.cvPreloadingInfo) {
    preloadOffset = isa<SetFlagOp>(syncOp) ? cvPreloadingInfo->preloadOffset1
                                           : cvPreloadingInfo->preloadOffset2;
    multibufferLoopOp = cvPreloadingInfo->cvPreloadingLoop;
  } else if (auto multiBufferInfo = syncOp->eventIdInfo.multiBufferInfo) {
    multibufferLoopOp = dyn_cast<Loop>(multiBufferInfo->multibufferScope);
    assert(multibufferLoopOp != nullptr);
  } else {
    return nullptr;
  }

  auto multibufferLoop = dyn_cast<LoopLikeOpInterface>(multibufferLoopOp->op);
  assert(multibufferLoop != nullptr);
  // Counter block of this id set, or null for the loop counter.
  // Look it up with the same (consumer block, id set) key record() writes.
  Block *candidate = nullptr;
  if (auto multiBufferInfo = syncOp->eventIdInfo.multiBufferInfo)
    candidate = getMultiBufferConsumerBlock(multiBufferInfo->buffers);
  Block *counterBlock =
      getMultiBufferIdAnchor(multibufferLoop, candidate, syncOp->eventIds);

  auto key = std::make_tuple(multibufferLoop, preloadOffset);
  auto [it, isInserted] = bufferSelectedMem[key].insert(
      {std::make_pair(counterBlock, syncOp->eventIds), Value{}});
  if (!isInserted) {
    return it->second;
  }

  int64_t eventIdNum = static_cast<int64_t>(syncOp->eventIds.size());
  Value counter = getNestedIndexModular(rewriter, multibufferLoop, eventIdNum,
                                        preloadOffset, counterBlock);

  PatternRewriter::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointAfter(counter.getDefiningOp());
  auto loc = counter.getLoc();
  auto eventIdAttr =
      rewriter.getIntegerAttr(rewriter.getIndexType(), syncOp->eventIds[0]);
  auto eventIdValue = rewriter.create<arith::ConstantOp>(loc, eventIdAttr);
  Value eventId = rewriter.create<arith::AddIOp>(loc, rewriter.getIndexType(),
                                                 counter, eventIdValue);
  return it->second = getValueOrCreateCastToI64(rewriter, loc, eventId);
}

Value CodeGenerator::getMultiBufferSelectOp(IRRewriter &rewriter,
                                            SetWaitOp *syncOp) {
  assert(syncOp != nullptr);

  int64_t preloadOffset = 0;
  Loop *multibufferLoopOp{nullptr};
  if (auto cvPreloadingInfo = syncOp->eventIdInfo.cvPreloadingInfo) {
    preloadOffset = isa<SetFlagOp>(syncOp) ? cvPreloadingInfo->preloadOffset1
                                           : cvPreloadingInfo->preloadOffset2;
    multibufferLoopOp = cvPreloadingInfo->cvPreloadingLoop;
  } else if (auto multiBufferInfo = syncOp->eventIdInfo.multiBufferInfo) {
    multibufferLoopOp = dyn_cast<Loop>(multiBufferInfo->multibufferScope);
    assert(multibufferLoopOp != nullptr);
  } else {
    return nullptr;
  }

  auto multibufferLoop = dyn_cast<LoopLikeOpInterface>(multibufferLoopOp->op);
  assert(multibufferLoop != nullptr);
  // Consumers in one conditional block => that block's own counter.
  // Anything else => the loop counter.
  Block *candidate = nullptr;
  if (auto multiBufferInfo = syncOp->eventIdInfo.multiBufferInfo)
    candidate = getMultiBufferConsumerBlock(multiBufferInfo->buffers);
  Block *counterBlock =
      getMultiBufferIdAnchor(multibufferLoop, candidate, syncOp->eventIds);

  llvm::SmallVector<int64_t> eventIds =
      getEventIdsWithOffset(syncOp->eventIds, preloadOffset);

  auto key = std::make_tuple(multibufferLoop, 0);
  auto [it, isInserted] = bufferSelectedMem[key].insert(
      {std::make_pair(counterBlock, eventIds), Value{}});
  if (!isInserted) {
    return it->second;
  }

  int64_t eventIdNum = static_cast<int64_t>(eventIds.size());
  Value counter = getNestedIndexModular(rewriter, multibufferLoop, eventIdNum,
                                        0, counterBlock);

  PatternRewriter::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointAfter(counter.getDefiningOp());
  auto loc = counter.getLoc();

  Value bufferSelected;
  if (eventIds.size() == 2) {
    counter = rewriter.create<arith::IndexCastOp>(
        counter.getLoc(), rewriter.getI1Type(), counter);
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
    Value firstID = rewriter.create<arith::ConstantIntOp>(
        loc, eventIds[0], rewriter.getI64Type());
    Value secondID = rewriter.create<arith::ConstantIntOp>(
        loc, eventIds[1], rewriter.getI64Type());
#else
    Value firstID = rewriter.create<arith::ConstantIntOp>(
        loc, rewriter.getI64Type(), eventIds[0]);
    Value secondID = rewriter.create<arith::ConstantIntOp>(
        loc, rewriter.getI64Type(), eventIds[1]);
#endif
    bufferSelected = rewriter.create<arith::SelectOp>(
        loc, rewriter.getI64Type(), counter, firstID, secondID);
  } else {
    Value selectedValue{nullptr};
    for (auto [i, eventId] : llvm::enumerate(eventIds)) {
      auto eventIdAttr =
          rewriter.getIntegerAttr(rewriter.getI64Type(), eventIds[i]);
      Value eventIdValue = rewriter.create<arith::ConstantOp>(loc, eventIdAttr);
      if (!selectedValue) {
        selectedValue = eventIdValue;
        continue;
      }
      Value iVal = rewriter.create<arith::ConstantIndexOp>(loc, i);
      Value cmpEqOp = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq, counter, iVal);
      selectedValue = rewriter.create<arith::SelectOp>(
          loc, rewriter.getI64Type(), cmpEqOp, eventIdValue, selectedValue);
    }
    bufferSelected = selectedValue;
  }

  return it->second = bufferSelected;
}

Value CodeGenerator::getPoolSlotSelectOp(IRRewriter &rewriter,
                                         SetWaitOp *syncOp, Location loc) {
  assert(syncOp && syncOp->eventIdInfo.poolSlotSyncInfo);
  assert(syncOp->eventIds.size() ==
         static_cast<size_t>(syncOp->eventIdInfo.poolSlotSyncInfo->slotCount));
  Value slot = isa<SetFlagOp>(syncOp)
                   ? syncOp->eventIdInfo.poolSlotSyncInfo->setSlot
                   : syncOp->eventIdInfo.poolSlotSyncInfo->waitSlot;
  assert(slot && slot.getType().isIndex());
  Value &cached = explicitBufferSelectedMem[slot][syncOp->eventIds];
  if (cached)
    return cached;

  // Materialize the selection at the slot index definition: sync points of
  // one slot reuse the same selection result, which stays available at any
  // insertion point.
  PatternRewriter::InsertionGuard guard(rewriter);
  if (Operation *def = slot.getDefiningOp())
    rewriter.setInsertionPointAfter(def);
  else
    rewriter.setInsertionPointToStart(cast<BlockArgument>(slot).getOwner());

  // Event IDs come from EventIdSolver and are neither assumed consecutive
  // nor equal to slot numbers. Consecutive IDs select via base + slot;
  // otherwise select eventIds[k] when slot == k.
  bool consecutive = true;
  for (size_t i = 1; i < syncOp->eventIds.size(); ++i)
    consecutive &= syncOp->eventIds[i - 1] + 1 == syncOp->eventIds[i];
  if (consecutive) {
    Value eventId = slot;
    if (int64_t base = syncOp->eventIds.front())
      eventId = rewriter.create<arith::AddIOp>(
          loc, slot, rewriter.create<arith::ConstantIndexOp>(loc, base));
    return cached = rewriter.createOrFold<arith::IndexCastOp>(
               loc, rewriter.getI64Type(), eventId);
  }

  Value selected;
  for (auto [index, eventId] : llvm::enumerate(syncOp->eventIds)) {
    Value value = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI64IntegerAttr(eventId));
    if (!selected) {
      selected = value;
      continue;
    }
    Value slotIndex = rewriter.create<arith::ConstantIndexOp>(loc, index);
    Value matches = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::eq, slot, slotIndex);
    selected = rewriter.create<arith::SelectOp>(loc, rewriter.getI64Type(),
                                                matches, value, selected);
  }
  return cached = selected;
}

Value CodeGenerator::getCVPipeliningSelectOpConsecutive(IRRewriter &rewriter,
                                                        SetWaitOp *syncOp) {
  assert(syncOp != nullptr);
  for (size_t i = 1; i < syncOp->eventIds.size(); i++) {
    if (syncOp->eventIds[i - 1] + 1 != syncOp->eventIds[i]) {
      return nullptr;
    }
  }

  if (!syncOp->eventIdInfo.cvPipeliningInfo.has_value()) {
    return nullptr;
  }
  auto multibufferLoopOp =
      isa<SetFlagOp>(syncOp)
          ? syncOp->eventIdInfo.cvPipeliningInfo->cvPipeliningLoop1
          : syncOp->eventIdInfo.cvPipeliningInfo->cvPipeliningLoop2;

  auto multibufferLoop = dyn_cast<LoopLikeOpInterface>(multibufferLoopOp->op);
  auto forOp = dyn_cast<scf::ForOp>(multibufferLoop.getOperation());
  assert(forOp && forOp->hasAttr(kMultibufferUnrollAttrName));
  assert(scf::utils::isNormalized(forOp));

  auto loc = forOp->getLoc();
  PatternRewriter::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(forOp.getBody());
  Value loopIndVar = forOp.getInductionVar();
  auto eventIdAttr =
      rewriter.getIntegerAttr(rewriter.getIndexType(), syncOp->eventIds[0]);
  auto eventIdValue = rewriter.create<arith::ConstantOp>(loc, eventIdAttr);
  Value eventId = rewriter.create<arith::AddIOp>(loc, rewriter.getIndexType(),
                                                 loopIndVar, eventIdValue);
  return getValueOrCreateCastToI64(rewriter, loc, eventId);
}

Value CodeGenerator::getCVPipeliningSelectOp(IRRewriter &rewriter,
                                             SetWaitOp *syncOp) {
  assert(syncOp != nullptr);
  if (!syncOp->eventIdInfo.cvPipeliningInfo.has_value()) {
    return nullptr;
  }
  auto multibufferLoopOp =
      isa<SetFlagOp>(syncOp)
          ? syncOp->eventIdInfo.cvPipeliningInfo->cvPipeliningLoop1
          : syncOp->eventIdInfo.cvPipeliningInfo->cvPipeliningLoop2;

  auto multibufferLoop = dyn_cast<LoopLikeOpInterface>(multibufferLoopOp->op);
  auto forOp = dyn_cast<scf::ForOp>(multibufferLoop.getOperation());
  assert(forOp && forOp->hasAttr(kMultibufferUnrollAttrName));
  assert(scf::utils::isNormalized(forOp));

  auto loc = forOp->getLoc();
  PatternRewriter::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(forOp.getBody());
  Value loopIndVar = forOp.getInductionVar();
  Value selectedValue{nullptr};
  for (auto [i, eventId] : llvm::enumerate(syncOp->eventIds)) {
    auto eventIdAttr =
        rewriter.getIntegerAttr(rewriter.getI64Type(), syncOp->eventIds[i]);
    Value eventIdValue = rewriter.create<arith::ConstantOp>(loc, eventIdAttr);
    if (!selectedValue) {
      selectedValue = eventIdValue;
      continue;
    }
    Value iVal = rewriter.create<arith::ConstantIndexOp>(loc, i);
    Value cmpEqOp = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::eq, loopIndVar, iVal);
    selectedValue = rewriter.create<arith::SelectOp>(
        loc, rewriter.getI64Type(), cmpEqOp, eventIdValue, selectedValue);
  }
  return selectedValue;
}

Value CodeGenerator::getMultiBufferBlockSelectOp(IRRewriter &rewriter,
                                                 SetWaitOp *syncOp) {
  assert(syncOp != nullptr);
  if (auto selectOp = getMultiBufferSelectOpConsecutive(rewriter, syncOp)) {
    return selectOp;
  }
  if (auto selectOp = getMultiBufferSelectOp(rewriter, syncOp)) {
    return selectOp;
  }
  if (auto selectOp = getCVPipeliningSelectOpConsecutive(rewriter, syncOp)) {
    return selectOp;
  }
  if (auto selectOp = getCVPipeliningSelectOp(rewriter, syncOp)) {
    return selectOp;
  }
  llvm::report_fatal_error(
      "unhandled cross-core sync case with multibuffer enabled.");
}

// Get an event id Value for a given SetWaitOp (creates constant or uses
// select).
Value CodeGenerator::getEventIdValue(IRRewriter &rewriter, SetWaitOp *setWaitOp,
                                     Location loc) {
  assert(setWaitOp != nullptr);
  assert(!setWaitOp->eventIds.empty());
  if (setWaitOp->eventIds.size() > 1) {
    if (setWaitOp->eventIdInfo.poolSlotSyncInfo)
      return getPoolSlotSelectOp(rewriter, setWaitOp, loc);
    return getMultiBufferSelectOp(rewriter, setWaitOp);
  }
  rewriter.setInsertionPointToStart(&funcOp.getBody().front());
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
  return rewriter.create<arith::ConstantIntOp>(loc, setWaitOp->eventIds[0],
                                               rewriter.getI64Type());
#else
  return rewriter.create<arith::ConstantIntOp>(loc, rewriter.getI64Type(),
                                               setWaitOp->eventIds[0]);
#endif
}

static void emitMmadReleaseAfterOp(IRRewriter &rewriter, Operation *mmad,
                                   const SetFlagOp &release, Value event) {
  IRRewriter::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointAfter(mmad);
  MLIRContext *ctx = rewriter.getContext();
  rewriter.create<hivm::SetFlagOp>(
      mmad->getLoc(), hivm::PipeAttr::get(ctx, release.pipeSrc),
      hivm::PipeAttr::get(ctx, release.pipeDst), hivm::EventAttr{}, event);
}

bool CodeGenerator::emitExtraMmadRelease(IRRewriter &rewriter,
                                         OperationBase *load, Operation *mmad,
                                         SetFlagOp *release) {
  if (!options.enablePoolSlotSync || release->eventIdInfo.poolSlotSyncInfo)
    return false;
  auto it = syncMapAfter.find(load);
  if (it == syncMapAfter.end() ||
      !llvm::any_of(it->second, [](const auto &sync) {
        auto *set = dyn_cast<SetFlagOp>(sync.get());
        return set && set->eventIdInfo.poolSlotSyncInfo.has_value();
      }))
    return false;

  // The virtual load has one release operand. Use it for the slot's Free
  // event and emit the ordinary release after all reads issued by the macro.
  IRRewriter::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(mmad);
  Value event = getEventIdValue(rewriter, release, mmad->getLoc());
  emitMmadReleaseAfterOp(rewriter, mmad, *release, event);
  return true;
}

// Attempt to attach sync args to MmadL1 ops by recognizing special load L0 / L1
// patterns.
llvm::LogicalResult CodeGenerator::handleMmadL1SyncOps(IRRewriter &rewriter,
                                                       OperationBase *opBase,
                                                       SyncOp *syncOp) {
  if (opBase->parentOp == nullptr || opBase->parentOp->parentOp == nullptr) {
    return llvm::failure();
  }
  Operation *mmadl1Op = nullptr;
  if (auto *mmadL1Loop = dyn_cast<MmadL1LoopOp>(opBase->parentOp->parentOp)) {
    mmadl1Op = mmadL1Loop->op;
    assert((isa<hivm::MmadL1Op, hivm::BatchMmadL1Op>(mmadl1Op)));
  }
  if (mmadl1Op == nullptr) {
    return llvm::failure();
  }
  assert(isa<LoadL0AOp>(opBase) || isa<LoadL0BOp>(opBase));
  assert(isa<SetFlagOp>(syncOp) || isa<WaitFlagOp>(syncOp));
  auto getEventId = [&](SetWaitOp *setWaitOp) {
    PatternRewriter::InsertionGuard guard(rewriter);
    // Pool-slot events are selected by the slot SSA of this macro's L1 input.
    // Materialize the selection right before the macro so the slot dominates.
    if (setWaitOp->eventIdInfo.poolSlotSyncInfo)
      rewriter.setInsertionPoint(mmadl1Op);
    return getEventIdValue(rewriter, setWaitOp, mmadl1Op->getLoc());
  };
  if (auto *setFlagOp = dyn_cast<SetFlagOp>(syncOp)) {
    if (emitExtraMmadRelease(rewriter, opBase, mmadl1Op, setFlagOp))
      return success();
    auto recordSetEvent = [&](Value &eventSlot) {
      Value newEvent = getEventId(setFlagOp);
      if (eventSlot && isa<hivm::BatchMmadL1Op>(mmadl1Op)) {
        // BatchMmadL1 has only one MTE1->MTE2 event operand for each of A
        // and B. Buffer reuse can nevertheless create multiple release
        // edges from the same internal L0 load (for example, one edge to
        // the next K stage and one edge to the next persistent task). Do
        // not silently overwrite the first edge: materialize it right
        // after the macro on PIPE_MTE1, where all of this macro's L1 reads
        // have been issued. Keep the newest edge in the macro operand so
        // the existing intra-task placement is unchanged.
        emitMmadReleaseAfterOp(rewriter, mmadl1Op, *setFlagOp, eventSlot);
      }
      eventSlot = newEvent;
    };
    if (isa<LoadL0AOp>(opBase)) {
      recordSetEvent(mmadl1SyncArgsMap[mmadl1Op].l1AWaitL0Event);
    } else if (isa<LoadL0BOp>(opBase)) {
      recordSetEvent(mmadl1SyncArgsMap[mmadl1Op].l1BWaitL0Event);
    }
  } else if (auto *waitFlagOp = dyn_cast<WaitFlagOp>(syncOp)) {
    if (isa<LoadL0AOp>(opBase)) {
      mmadl1SyncArgsMap[mmadl1Op].l0WaitL1AEvent = getEventId(waitFlagOp);
    } else if (isa<LoadL0BOp>(opBase)) {
      mmadl1SyncArgsMap[mmadl1Op].l0WaitL1BEvent = getEventId(waitFlagOp);
    }
  }
  return llvm::success();
}

// Attempt to attach sync args to MmadMxL1 ops by recognizing special load
// L0 / L1 patterns for A, B, ScaleA, ScaleB independently.
llvm::LogicalResult CodeGenerator::handleMmadMxL1SyncOps(IRRewriter &rewriter,
                                                         OperationBase *opBase,
                                                         SyncOp *syncOp) {
  if (opBase->parentOp == nullptr || opBase->parentOp->parentOp == nullptr) {
    return llvm::failure();
  }
  hivm::MmadMxL1Op mmadMxL1Op;
  if (auto *mmadMxL1Loop =
          dyn_cast<MmadMxL1LoopOp>(opBase->parentOp->parentOp)) {
    mmadMxL1Op = llvm::dyn_cast<hivm::MmadMxL1Op>(mmadMxL1Loop->op);
    assert(mmadMxL1Op != nullptr);
  }
  if (mmadMxL1Op == nullptr) {
    return llvm::failure();
  }
  assert(isa<LoadL0AOp>(opBase) || isa<LoadL0BOp>(opBase) ||
         isa<LoadL0AMxOp>(opBase) || isa<LoadL0BMxOp>(opBase));
  assert(isa<SetFlagOp>(syncOp) || isa<WaitFlagOp>(syncOp));
  if (auto *setFlagOp = dyn_cast<SetFlagOp>(syncOp)) {
    if (emitExtraMmadRelease(rewriter, opBase, mmadMxL1Op, setFlagOp))
      return success();
    if (isa<LoadL0AOp>(opBase))
      mmadMxL1SyncArgsMap[mmadMxL1Op].l1AWaitL0Event =
          getEventIdValue(rewriter, setFlagOp, mmadMxL1Op->getLoc());
    else if (isa<LoadL0AMxOp>(opBase))
      mmadMxL1SyncArgsMap[mmadMxL1Op].l1ScaleAWaitL0Event =
          getEventIdValue(rewriter, setFlagOp, mmadMxL1Op->getLoc());
    else if (isa<LoadL0BOp>(opBase))
      mmadMxL1SyncArgsMap[mmadMxL1Op].l1BWaitL0Event =
          getEventIdValue(rewriter, setFlagOp, mmadMxL1Op->getLoc());
    else if (isa<LoadL0BMxOp>(opBase))
      mmadMxL1SyncArgsMap[mmadMxL1Op].l1ScaleBWaitL0Event =
          getEventIdValue(rewriter, setFlagOp, mmadMxL1Op->getLoc());
  } else if (auto *waitFlagOp = dyn_cast<WaitFlagOp>(syncOp)) {
    if (isa<LoadL0AOp>(opBase))
      mmadMxL1SyncArgsMap[mmadMxL1Op].l0WaitL1AEvent =
          getEventIdValue(rewriter, waitFlagOp, mmadMxL1Op->getLoc());
    else if (isa<LoadL0AMxOp>(opBase))
      mmadMxL1SyncArgsMap[mmadMxL1Op].l0WaitL1ScaleAEvent =
          getEventIdValue(rewriter, waitFlagOp, mmadMxL1Op->getLoc());
    else if (isa<LoadL0BOp>(opBase))
      mmadMxL1SyncArgsMap[mmadMxL1Op].l0WaitL1BEvent =
          getEventIdValue(rewriter, waitFlagOp, mmadMxL1Op->getLoc());
    else if (isa<LoadL0BMxOp>(opBase))
      mmadMxL1SyncArgsMap[mmadMxL1Op].l0WaitL1ScaleBEvent =
          getEventIdValue(rewriter, waitFlagOp, mmadMxL1Op->getLoc());
  }
  return llvm::success();
}

Value CodeGenerator::getLoopDBCond(IRRewriter &rewriter, Operation *op) {
  if (!checkAllParentLoopsAreForLoops(op)) {
    return nullptr;
  }
  auto parentLoop = op->getParentOfType<LoopLikeOpInterface>();
  if (!parentLoop) {
    return nullptr;
  }
  if (loopDBCondMap.contains(parentLoop)) {
    return loopDBCondMap[parentLoop];
  }
  Value moduleIndex = createNestedIndexForOp(rewriter, op);
  Value moduleIdx = rewriter.create<arith::IndexCastOp>(
      moduleIndex.getLoc(), rewriter.getI64Type(), moduleIndex);
  return loopDBCondMap[parentLoop] = moduleIdx;
}

void CodeGenerator::insertPipeMPipeMte1OuterBwdPairs(IRRewriter &rewriter) {
  // Find the first and last Mmad-type op without a full tree traversal.
  auto firstLastMmadOps =
      getFirstLastOpOfTypes<hivm::MmadL1Op, hivm::BatchMmadL1Op,
                            hivm::MmadMxL1Op>(funcOp);
  if (failed(firstLastMmadOps)) {
    return;
  }

  auto [firstOp, lastOp] = firstLastMmadOps.value();

  auto loc = funcOp->getLoc();
  auto ctx = funcOp->getContext();
  auto *funcRegion = &funcOp.getFunctionBody();
  rewriter.setInsertionPoint(funcRegion->findAncestorOpInRegion(*firstOp));
  auto eventId0Attr = EventAttr::get(ctx, hivm::EVENT::EVENT_ID0);
  auto eventId1Attr = EventAttr::get(ctx, hivm::EVENT::EVENT_ID1);
  auto setPipe = PipeAttr::get(ctx, hivm::PIPE::PIPE_M);
  auto waitPipe = PipeAttr::get(ctx, hivm::PIPE::PIPE_MTE1);
  rewriter.create<hivm::SetFlagOp>(loc, setPipe, waitPipe, eventId0Attr,
                                   Value{});
  rewriter.create<hivm::SetFlagOp>(loc, setPipe, waitPipe, eventId1Attr,
                                   Value{});
  rewriter.setInsertionPointAfter(funcRegion->findAncestorOpInRegion(*lastOp));
  rewriter.create<hivm::WaitFlagOp>(loc, setPipe, waitPipe, eventId0Attr,
                                    Value{});
  rewriter.create<hivm::WaitFlagOp>(loc, setPipe, waitPipe, eventId1Attr,
                                    Value{});
}

// Create and propagate sync args into MmadL1 op arguments.
void CodeGenerator::insertMmadL1SyncArgs(IRRewriter &rewriter) {
  for (auto &[mmadL1Op, syncArgs] : mmadl1SyncArgsMap) {
    rewriter.setInsertionPoint(mmadL1Op);
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
    auto defaultValue = rewriter.create<arith::ConstantIntOp>(
        mmadL1Op->getLoc(), -1, rewriter.getI64Type());
#else
    auto defaultValue = rewriter.create<arith::ConstantIntOp>(
        mmadL1Op->getLoc(), rewriter.getI64Type(), -1);
#endif
    if (options.isMemBasedArch) {
      syncArgs.kLoopDBCond = getLoopDBCond(rewriter, mmadL1Op);
      syncArgs.bwdPipeMPipeMTE1Event0 = rewriter.create<arith::ConstantIntOp>(
          mmadL1Op->getLoc(), static_cast<int64_t>(EVENT::EVENT_ID0),
          static_cast<unsigned>(64));
      syncArgs.bwdPipeMPipeMTE1Event1 = rewriter.create<arith::ConstantIntOp>(
          mmadL1Op->getLoc(), static_cast<int64_t>(EVENT::EVENT_ID1),
          static_cast<unsigned>(64));
    }
    SmallVector<Value> newArgs;
    newArgs.push_back(syncArgs.l0WaitL1AEvent);
    newArgs.push_back(syncArgs.l0WaitL1BEvent);
    newArgs.push_back(syncArgs.l1AWaitL0Event);
    newArgs.push_back(syncArgs.l1BWaitL0Event);
    newArgs.push_back(syncArgs.kLoopDBCond);
    newArgs.push_back(syncArgs.bwdPipeMPipeMTE1Event0);
    newArgs.push_back(syncArgs.bwdPipeMPipeMTE1Event1);
    for (auto &val : newArgs) {
      if (!val || val == Value{}) {
        val = defaultValue;
      }
    }
    if (auto mmol = dyn_cast<hivm::MmadL1Op>(mmadL1Op)) {
      mmol.getSyncRelatedArgsMutable().assign(newArgs);
    } else {
      cast<hivm::BatchMmadL1Op>(mmadL1Op).getSyncRelatedArgsMutable().assign(
          newArgs);
    }
  }
}

// Create the function-scoped L0 ping-pong signal and attach it to MMAD ops.
void CodeGenerator::insertPingPongSignal(IRRewriter &rewriter) {
  if (funcOp.isExternal() || funcOp.getBody().empty())
    return;

  SmallVector<hivm::LocalMatmulLikeOpInterface> mmads;
  funcOp.walk(
      [&](hivm::LocalMatmulLikeOpInterface op) { mmads.push_back(op); });
  if (mmads.empty())
    return;

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(&funcOp.getBody().front());
  Location loc = funcOp.getLoc();
  auto memTy = MemRefType::get({}, rewriter.getI32Type());
  auto alloca = rewriter.create<memref::AllocaOp>(loc, memTy);
  alloca->setAttr(PingPongSignalAttr::name, rewriter.getUnitAttr());
  Value zero = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
  rewriter.create<memref::StoreOp>(loc, zero, alloca.getResult(), ValueRange{});
  Value signal = alloca.getResult();

  for (hivm::LocalMatmulLikeOpInterface op : mmads)
    op.setPingPongSignal(signal);
}

// Create and propagate sync args into MmadMxL1 op arguments.
void CodeGenerator::insertMmadMxL1SyncArgs(IRRewriter &rewriter) {
  for (auto &[mmadMxL1Op, syncArgs] : mmadMxL1SyncArgsMap) {
    rewriter.setInsertionPoint(mmadMxL1Op);
    auto defaultValue = rewriter.create<arith::ConstantIntOp>(
        mmadMxL1Op->getLoc(), rewriter.getI64Type(), -1);
    SmallVector<Value> newArgs;
    newArgs.push_back(syncArgs.l0WaitL1AEvent);      // [0]
    newArgs.push_back(syncArgs.l0WaitL1ScaleAEvent); // [1]
    newArgs.push_back(syncArgs.l0WaitL1BEvent);      // [2]
    newArgs.push_back(syncArgs.l0WaitL1ScaleBEvent); // [3]
    newArgs.push_back(syncArgs.l1AWaitL0Event);      // [4]
    newArgs.push_back(syncArgs.l1ScaleAWaitL0Event); // [5]
    newArgs.push_back(syncArgs.l1BWaitL0Event);      // [6]
    newArgs.push_back(syncArgs.l1ScaleBWaitL0Event); // [7]
    for (auto &val : newArgs) {
      if (!val || val == Value{}) {
        val = defaultValue;
      }
    }
    mmadMxL1Op.getSyncRelatedArgsMutable().assign(newArgs);
  }
}

void CodeGenerator::handleUnitFlagEnabledOps(IRRewriter &rewriter) {
  for (auto *rwOp : unitFlagFeaturedOps) {
    auto unitFlagInfo = rwOp->mergedUnitFlagInfo;
    auto unitFlagEnabledOp =
        llvm::dyn_cast_if_present<UnitFlagEnabledInterface>(rwOp->op);
    assert(unitFlagEnabledOp != nullptr);
    if (auto unitFlagArgsOpt =
            unitFlagInfo.getUnitFlagArgs(unitFlagEnabledOp, rewriter)) {
      auto [unitFlagModes, unitFlagConds, unitFlagGroupId] =
          unitFlagArgsOpt.value();
      assert(unitFlagModes.size() <= 1 ||
             unitFlagModes.size() == unitFlagConds.size());
      assert(unitFlagGroupId != -1);
      if (!unitFlagModes.empty()) {
        unitFlagEnabledOp.setUnitFlagModes(unitFlagModes);
        unitFlagEnabledOp.setUnitFlagConditions(unitFlagConds);
        unitFlagEnabledOp.setUnitFlagGroupIndex(unitFlagGroupId);
      }
    }
  }
}

// Insert a PIPE_ALL barrier before function return.
void CodeGenerator::insertBarrierAllBeforeReturn(IRRewriter &rewriter) {
  if (!hacc::utils::isDeviceEntry(funcOp)) {
    return;
  }
  auto returnOp = utils::getAssumedUniqueReturnOp(funcOp);
  assert(returnOp != nullptr);
  rewriter.setInsertionPoint(returnOp);
  Location loc = returnOp->getLoc();
  auto pipe = PipeAttr::get(funcOp->getContext(), hivm::PIPE::PIPE_ALL);
  rewriter.create<hivm::PipeBarrierOp>(loc, pipe);
}

void CodeGenerator::erasePoolSlotBoundaries() {
  if (!options.enablePoolSlotSync)
    return;
  // Legacy ready/release marks are consumed by the slot protocol; erase
  // them before address lowering, otherwise EnableMultiBuffer::
  // lowerPoolSlots errors out (see design doc 4.4).
  funcOp->walk([&](Operation *op) {
    if (op->hasAttr(hivm::ExperimentalPoolReadyAttr::name) ||
        op->hasAttr(hivm::ExperimentalPoolReleaseAttr::name))
      op->erase();
  });
}

// Generate MLIR ops from computed sync maps (inserting via rewriter).
void CodeGenerator::generateResultOps() {
  IRRewriter rewriter(funcOp->getContext());
  collectCounterAnchors();
  for (auto &[op, syncOps] : syncMapAfter) {
    if (auto *placeHolder = dyn_cast<PlaceHolder>(op)) {
      if (placeHolder->scopeBegin != nullptr ||
          placeHolder->scopeEnd != nullptr) {
        auto &syncMapBeforeRef = syncMapBefore[op];
        for (auto &syncOp : syncOps) {
          syncMapBeforeRef.emplace_back(std::move(syncOp));
        }
        syncOps.clear();
      }
    }
  }
  for (auto &[op, syncOps] : syncMapBefore) {
    assert(op != nullptr);
    for (auto &syncOp : syncOps) {
      if (auto *barrierOp = dyn_cast<BarrierOp>(syncOp.get())) {
        insertBarrierOp(rewriter, op, barrierOp, false);
      } else if (auto *setFlagOp = dyn_cast<SetFlagOp>(syncOp.get())) {
        insertSetFlagOp(rewriter, op, setFlagOp, false);
      } else if (auto *waitFlagOp = dyn_cast<WaitFlagOp>(syncOp.get())) {
        insertWaitFlagOp(rewriter, op, waitFlagOp, false);
      }
    }
  }
  for (auto &[op, syncOps] : syncMapAfter) {
    assert(op != nullptr);
    for (auto &syncOp : llvm::reverse(syncOps)) {
      if (auto *barrierOp = dyn_cast<BarrierOp>(syncOp.get())) {
        insertBarrierOp(rewriter, op, barrierOp, true);
      } else if (auto *setFlagOp = dyn_cast<SetFlagOp>(syncOp.get())) {
        insertSetFlagOp(rewriter, op, setFlagOp, true);
      } else if (auto *waitFlagOp = dyn_cast<WaitFlagOp>(syncOp.get())) {
        insertWaitFlagOp(rewriter, op, waitFlagOp, true);
      }
    }
  }

  if (options.isIntraCoreMode()) {
    insertMmadL1SyncArgs(rewriter);
    insertMmadMxL1SyncArgs(rewriter);
    insertPingPongSignal(rewriter);
    customMacroCodegen.populateSyncRelatedArgs(funcOp, rewriter);
    erasePoolSlotBoundaries();
    insertPipeMPipeMte1OuterBwdPairs(rewriter);
    handleUnitFlagEnabledOps(rewriter);
    insertBarrierAllBeforeReturn(rewriter);
  }
}

// Insert generated sync ops into funcIr (in-memory IR) for testing/inspection.
void CodeGenerator::generateFuncIrResultOps() {
  for (auto &e : syncMapBefore) {
    auto *op = e.first;
    assert(op != nullptr);
    auto &syncOps = e.second;
    if (syncOps.empty()) {
      continue;
    }
    auto *parentScopeOp = llvm::dyn_cast_if_present<Scope>(op->parentOp);
    assert(parentScopeOp != nullptr);
    auto it = std::find_if(
        parentScopeOp->body.begin(), parentScopeOp->body.end(),
        [&](const std::unique_ptr<OperationBase> &o) { return o.get() == op; });
    assert(it != parentScopeOp->body.end());
    for (auto &syncOp : syncOps) {
      it = parentScopeOp->body.insert(it, std::move(syncOp));
      ++it;
    }
  }
  for (auto &e : syncMapAfter) {
    auto *op = e.first;
    assert(op != nullptr);
    auto &syncOps = e.second;
    if (syncOps.empty()) {
      continue;
    }
    auto *parentScopeOp = llvm::dyn_cast_if_present<Scope>(op->parentOp);
    assert(parentScopeOp != nullptr);
    auto it = std::find_if(
        parentScopeOp->body.begin(), parentScopeOp->body.end(),
        [&](const std::unique_ptr<OperationBase> &o) { return o.get() == op; });
    assert(it != parentScopeOp->body.end());
    ++it;
    for (auto &syncOp : syncOps) {
      it = parentScopeOp->body.insert(it, std::move(syncOp));
      ++it;
    }
  }
  resultFuncIrWasGenerated = true;
}
