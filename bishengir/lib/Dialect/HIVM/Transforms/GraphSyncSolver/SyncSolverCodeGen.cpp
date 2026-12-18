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
#include "mlir/Interfaces/SideEffectInterfaces.h"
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
    if (placeHolderOp->block != nullptr) {
      if (placeHolderOp->scopeBegin) {
        rewriter.setInsertionPointToStart(placeHolderOp->block);
      } else {
        if (!placeHolderOp->block->empty() &&
            placeHolderOp->block->back()
                .hasTrait<mlir::OpTrait::IsTerminator>()) {
          rewriter.setInsertionPoint(&placeHolderOp->block->back());
        } else {
          rewriter.setInsertionPointToEnd(placeHolderOp->block);
        }
      }
    } else if (placeHolderOp->beforeOp != nullptr ||
               placeHolderOp->afterOp != nullptr) {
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
    } else {
      llvm::report_fatal_error(
          "setProperInsertionPoint: unhandled place-holder op case.");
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
    auto selectedBuffer = getMultiBufferSelectOp(rewriter, setFlagOp);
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
    auto selectedBuffer = getMultiBufferSelectOp(rewriter, waitFlagOp);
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

// Insert a GET_BUF/RLS_BUF bracket at the anchor.
void CodeGenerator::insertBufSyncOp(IRRewriter &rewriter, OperationBase *opBase,
                                    BufSyncOp *bufSyncOp, bool insertAfterOp) {
  assert(opBase != nullptr && bufSyncOp != nullptr);
  assert(!bufSyncOp->bufIds.empty());
  setProperInsertionPoint(rewriter, opBase, insertAfterOp);
  auto *ctx = funcOp->getContext();
  Location loc = getProperLoc(opBase);
  auto pipeAttr = PipeAttr::get(ctx, bufSyncOp->pipe);
  auto modeAttr = BoolAttr::get(ctx, static_cast<bool>(bufSyncOp->mode));

  OpFoldResult bufId = rewriter.getI64IntegerAttr(bufSyncOp->bufIds.front());
  if (bufSyncOp->bufIds.size() > 1) {
    Value dynamicId = getBufMultiBufferSelectOp(rewriter, bufSyncOp);
    assert(dynamicId && "multibuffer select must succeed when more than one "
                        "buffer id is allocated");
    bufId = dynamicId;
  }

  if (isa<GetBufOpNode>(bufSyncOp))
    rewriter.create<hivm::GetBufOp>(loc, pipeAttr, bufId, modeAttr);
  else
    rewriter.create<hivm::RlsBufOp>(loc, pipeAttr, bufId, modeAttr);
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

Block *
CodeGenerator::getModularCounterBody(IRRewriter &rewriter,
                                     LoopLikeOpInterface multibufferLoop) {
  Operation *loopOp = multibufferLoop.getOperation();
  if (auto forOp = dyn_cast<scf::ForOp>(loopOp))
    return forOp.getBody();

  auto whileOp = cast<scf::WhileOp>(loopOp);
  Block *insertionBlock = rewriter.getInsertionBlock();
  if (insertionBlock &&
      whileOp.getBefore().findAncestorBlockInRegion(*insertionBlock))
    return whileOp.getBeforeBody();
  return whileOp.getAfterBody();
}

// Build/select a runtime i64 value that picks which buffer/event to use for
// multi-buffer sync.
Value CodeGenerator::getNestedIndexModular(IRRewriter &rewriter,
                                           LoopLikeOpInterface multibufferLoop,
                                           int64_t mod, int64_t offset) {
  Value modularIndex;
  PatternRewriter::InsertionGuard guard(rewriter);
  Block *counterBody = getModularCounterBody(rewriter, multibufferLoop);
  {
    auto key = std::make_tuple(counterBody, mod, /*offset=*/0);
    auto [it, isInserted] = nestedIndexModularMem.insert({key, Value{}});
    if (isInserted) {
      it->second = createNestedIndexModular(rewriter, multibufferLoop, mod);
    }
    modularIndex = it->second;
  }
  if (offset) {
    auto key = std::make_tuple(counterBody, mod, offset);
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

Value CodeGenerator::getPoolSlotEventId(IRRewriter &rewriter,
                                        SetWaitOp *syncOp) {
  Value slot = syncOp->eventIdInfo.bufferSlot;
  Value &cached = explicitBufferSelectedMem[slot][syncOp->eventIds];
  if (cached)
    return cached;
  PatternRewriter::InsertionGuard guard(rewriter);
  if (Operation *def = slot.getDefiningOp())
    rewriter.setInsertionPointAfter(def);
  else
    rewriter.setInsertionPointToStart(cast<BlockArgument>(slot).getOwner());

  bool consecutive = true;
  for (size_t i = 1; i < syncOp->eventIds.size(); ++i)
    consecutive &= syncOp->eventIds[i - 1] + 1 == syncOp->eventIds[i];
  if (!consecutive) {
    Value selected;
    for (auto [i, eventId] : llvm::enumerate(syncOp->eventIds)) {
      Value value = rewriter.create<arith::ConstantOp>(
          slot.getLoc(), rewriter.getI64IntegerAttr(eventId));
      if (!selected) {
        selected = value;
        continue;
      }
      Value index = rewriter.create<arith::ConstantIndexOp>(slot.getLoc(), i);
      Value matches = rewriter.create<arith::CmpIOp>(
          slot.getLoc(), arith::CmpIPredicate::eq, slot, index);
      selected = rewriter.create<arith::SelectOp>(slot.getLoc(), matches, value,
                                                  selected);
    }
    return cached = selected;
  }

  Value eventId = slot;
  if (int64_t base = syncOp->eventIds.front())
    eventId = rewriter.create<arith::AddIOp>(
        slot.getLoc(), slot,
        rewriter.create<arith::ConstantIndexOp>(slot.getLoc(), base));
  return cached = rewriter.createOrFold<arith::IndexCastOp>(
             slot.getLoc(), rewriter.getI64Type(), eventId);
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

  auto key = std::make_tuple(multibufferLoop, preloadOffset);
  auto [it, isInserted] =
      eventIdSelectorCache[key].insert({syncOp->eventIds, Value{}});
  if (!isInserted) {
    return it->second;
  }

  int64_t eventIdNum = static_cast<int64_t>(syncOp->eventIds.size());
  Value counter = getNestedIndexModular(rewriter, multibufferLoop, eventIdNum,
                                        preloadOffset);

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
  if (syncOp->eventIdInfo.bufferSlot)
    return getPoolSlotEventId(rewriter, syncOp);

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

  llvm::SmallVector<int64_t> eventIds =
      getEventIdsWithOffset(syncOp->eventIds, preloadOffset);

  auto key = std::make_tuple(multibufferLoop, 0);
  auto [it, isInserted] = eventIdSelectorCache[key].insert({eventIds, Value{}});
  if (!isInserted) {
    return it->second;
  }

  int64_t eventIdNum = static_cast<int64_t>(eventIds.size());
  Value counter = getNestedIndexModular(rewriter, multibufferLoop, eventIdNum);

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

Value CodeGenerator::getBufMultiBufferSelectOp(IRRewriter &rewriter,
                                               BufSyncOp *bufSyncOp) {
  assert(bufSyncOp != nullptr);

  auto *loop = bufSyncOp->getMultibufferLoop();
  assert(loop != nullptr);
  auto multibufferLoop = dyn_cast_if_present<LoopLikeOpInterface>(loop->op);
  assert(multibufferLoop != nullptr);

  const auto &bufIds = bufSyncOp->bufIds;
  int64_t slotNum = static_cast<int64_t>(bufIds.size());
  Value counter = getNestedIndexModular(rewriter, multibufferLoop, slotNum);

  auto [it, isInserted] =
      bufferIdSelectorCache[counter].insert({bufIds, Value{}});
  if (!isInserted) {
    return it->second;
  }

  PatternRewriter::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointAfter(counter.getDefiningOp());
  auto loc = counter.getLoc();

  Value bufferSelected;
  if (bufIds.size() == 2) {
    Value counterI1 = rewriter.create<arith::IndexCastOp>(
        counter.getLoc(), rewriter.getI1Type(), counter);
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
    Value firstID = rewriter.create<arith::ConstantIntOp>(
        loc, bufIds[0], rewriter.getI64Type());
    Value secondID = rewriter.create<arith::ConstantIntOp>(
        loc, bufIds[1], rewriter.getI64Type());
#else
    Value firstID = rewriter.create<arith::ConstantIntOp>(
        loc, rewriter.getI64Type(), bufIds[0]);
    Value secondID = rewriter.create<arith::ConstantIntOp>(
        loc, rewriter.getI64Type(), bufIds[1]);
#endif
    bufferSelected = rewriter.create<arith::SelectOp>(
        loc, rewriter.getI64Type(), counterI1, firstID, secondID);
  } else {
    Value selectedValue{nullptr};
    for (auto [i, bufId] : llvm::enumerate(bufIds)) {
      auto bufIdAttr = rewriter.getIntegerAttr(rewriter.getI64Type(), bufId);
      Value bufIdValue = rewriter.create<arith::ConstantOp>(loc, bufIdAttr);
      if (!selectedValue) {
        selectedValue = bufIdValue;
        continue;
      }
      Value iVal = rewriter.create<arith::ConstantIndexOp>(loc, i);
      Value cmpEqOp = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::eq, counter, iVal);
      selectedValue = rewriter.create<arith::SelectOp>(
          loc, rewriter.getI64Type(), cmpEqOp, bufIdValue, selectedValue);
    }
    bufferSelected = selectedValue;
  }
  return it->second = bufferSelected;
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
  if (auto *setFlagOp = dyn_cast<SetFlagOp>(syncOp)) {
    auto recordSetEvent = [&](Value &eventSlot) {
      Value newEvent = getEventIdValue(rewriter, setFlagOp, mmadl1Op->getLoc());
      if (eventSlot && isa<hivm::BatchMmadL1Op>(mmadl1Op)) {
        // BatchMmadL1 has only one MTE1->MTE2 event operand for each of A
        // and B. Buffer reuse can nevertheless create multiple release
        // edges from the same internal L0 load (for example, one edge to
        // the next K stage and one edge to the next persistent task). Do
        // not silently overwrite the first edge: materialize it right
        // after the macro on PIPE_MTE1, where all of this macro's L1 reads
        // have been issued. Keep the newest edge in the macro operand so
        // the existing intra-task placement is unchanged.
        PatternRewriter::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointAfter(mmadl1Op);
        auto *ctx = funcOp->getContext();
        auto setPipe = PipeAttr::get(ctx, setFlagOp->pipeSrc);
        auto waitPipe = PipeAttr::get(ctx, setFlagOp->pipeDst);
        rewriter.create<hivm::SetFlagOp>(mmadl1Op->getLoc(), setPipe, waitPipe,
                                         EventAttr{}, eventSlot);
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
      mmadl1SyncArgsMap[mmadl1Op].l0WaitL1AEvent =
          getEventIdValue(rewriter, waitFlagOp, mmadl1Op->getLoc());
    } else if (isa<LoadL0BOp>(opBase)) {
      mmadl1SyncArgsMap[mmadl1Op].l0WaitL1BEvent =
          getEventIdValue(rewriter, waitFlagOp, mmadl1Op->getLoc());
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
  SmallVector<Operation *> mmadOps;
  funcOp.walk([&](Operation *op) {
    if (isa<hivm::MmadL1Op, hivm::BatchMmadL1Op>(op))
      mmadOps.push_back(op);
  });
  if (mmadOps.empty())
    return;

  // Shared -1 default for every arg the solver did not record.
  rewriter.setInsertionPointToStart(&funcOp.getBody().front());
  auto defaultValue = rewriter.create<arith::ConstantIntOp>(
      funcOp->getLoc(), rewriter.getI64Type(), -1);

  for (Operation *mmadL1Op : mmadOps) {
    // Rewrite all seven args on every MmadL1/BatchMmadL1: recorded ids where
    // available, -1 otherwise, plus the M->MTE1 ids below. Keeping a stale -1
    // would make the template set those events a second time.
    auto recorded = mmadl1SyncArgsMap.find(mmadL1Op);
    MmadL1SyncArgs syncArgs;
    if (recorded != mmadl1SyncArgsMap.end())
      syncArgs = recorded->second;

    rewriter.setInsertionPoint(mmadL1Op);
    if (options.isMemBasedArch) {
      // Only ops with recorded edges read kLoopDBCond; computing it otherwise
      // just creates an unused loop counter.
      if (recorded != mmadl1SyncArgsMap.end())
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
  // Ascend960 hands the kernel tail off through the early-start task queue, so
  // a barrier-all before the return would serialize the next kernel's start.
  if (hacc::utils::isAscend960(funcOp->getParentOfType<ModuleOp>())) {
    return;
  }
  auto returnOp = utils::getAssumedUniqueReturnOp(funcOp);
  assert(returnOp != nullptr);
  rewriter.setInsertionPoint(returnOp);
  Location loc = returnOp->getLoc();
  auto pipe = PipeAttr::get(funcOp->getContext(), hivm::PIPE::PIPE_ALL);
  rewriter.create<hivm::PipeBarrierOp>(loc, pipe);
}

// Generate MLIR ops from computed sync maps (inserting via rewriter).
void CodeGenerator::generateResultOps() {
  IRRewriter rewriter(funcOp->getContext());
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
    auto insertBefore = [&, op = op](const auto &syncOp) {
      if (auto *barrierOp = dyn_cast<BarrierOp>(syncOp.get())) {
        insertBarrierOp(rewriter, op, barrierOp, false);
      } else if (auto *bufSyncOp = dyn_cast<BufSyncOp>(syncOp.get())) {
        insertBufSyncOp(rewriter, op, bufSyncOp, false);
      } else if (auto *setFlagOp = dyn_cast<SetFlagOp>(syncOp.get())) {
        insertSetFlagOp(rewriter, op, setFlagOp, false);
      } else if (auto *waitFlagOp = dyn_cast<WaitFlagOp>(syncOp.get())) {
        insertWaitFlagOp(rewriter, op, waitFlagOp, false);
      }
    };
    // Repeated insertion at the start of a block prepends each instruction.
    // Traverse in reverse to preserve the order in the sync map.
    auto *placeHolder = dyn_cast<PlaceHolder>(op);
    if (placeHolder && placeHolder->scopeBegin) {
      llvm::for_each(llvm::reverse(syncOps), insertBefore);
    } else {
      llvm::for_each(syncOps, insertBefore);
    }
  }
  for (auto &[op, syncOps] : syncMapAfter) {
    assert(op != nullptr);
    for (auto &syncOp : llvm::reverse(syncOps)) {
      if (auto *barrierOp = dyn_cast<BarrierOp>(syncOp.get())) {
        insertBarrierOp(rewriter, op, barrierOp, true);
      } else if (auto *bufSyncOp = dyn_cast<BufSyncOp>(syncOp.get())) {
        insertBufSyncOp(rewriter, op, bufSyncOp, true);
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
    bufferPoolSync.eraseBoundaries();
    insertPipeMPipeMte1OuterBwdPairs(rewriter);
    handleUnitFlagEnabledOps(rewriter);
    insertBarrierAllBeforeReturn(rewriter);
  }

  // Every slot value exists now, so a stage counter can take over the reads
  // made inside it.
  retargetStageCounters();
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
