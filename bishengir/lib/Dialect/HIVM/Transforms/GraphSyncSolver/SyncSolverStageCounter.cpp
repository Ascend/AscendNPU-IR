//===---- SyncSolverStageCounter.cpp --- Graph Sync Solver ---------------===//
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
// The per-stage counters a software-pipelined loop body needs, and the records
// EnableMultiBuffer reads back from them.
//
// This lives in its own translation unit because it is the only part of the
// code generator that no upstream pass owns: keeping it out of
// SyncSolverCodeGen.cpp keeps upstream churn on that file away from it.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverCodeGen.h"
#include "bishengir/Dialect/HIVM/Utils/MultiBufferLoopAdapter.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include <optional>
#include <utility>

using namespace mlir;
using namespace hivm::syncsolver;

namespace {

/// The block \p op runs once per iteration, or null when \p op is not a loop
/// whose body repeats.
/// A `scf.while` repeats its `after` region; the `before` region only computes
/// the condition.
Block *loopBodyOf(Operation *op) {
  if (auto forOp = dyn_cast_or_null<scf::ForOp>(op))
    return forOp.getBody();
  if (auto whileOp = dyn_cast_or_null<scf::WhileOp>(op))
    return whileOp.getAfterBody();
  return nullptr;
}

/// True when \p block itself, and not an op nested under it, holds a set or
/// wait flag whose event id is chosen at run time.
/// A chosen id means the handshake rotates over several ids, so the id it
/// reports names the iteration the sync sits in.
bool holdsRotatingFlag(Block *block) {
  for (Operation &op : block->without_terminator()) {
    if (auto setFlag = dyn_cast<hivm::SetFlagOp>(&op))
      if (setFlag.getDynamicEventId())
        return true;
    if (auto waitFlag = dyn_cast<hivm::WaitFlagOp>(&op))
      if (waitFlag.getDynamicEventId())
        return true;
  }
  return false;
}

/// Collects stages from software-pipelined loops without direct rotating flags.
///
/// One stage of such a loop is entered once per rotation of the buffers its
/// transfers use, which is not once per loop iteration. A loop body qualifies
/// when one of its direct children carries `kSsbufferIfAttr`.
/// The then- and else-region blocks of every direct `scf.if` child are then
/// stages: a rewrite that rebuilds an `scf.if` drops attributes it does not
/// know.
static llvm::SmallVector<Block *> collectSsbufferStages(Operation *root) {
  llvm::SmallVector<Block *> stages;
  if (!root)
    return stages;
  root->walk([&](LoopLikeOpInterface loop) {
    Block *body = loopBodyOf(loop.getOperation());
    if (!body || body->empty())
      return;
    bool pipelined =
        llvm::any_of(body->without_terminator(), [](Operation &op) {
          return op.hasAttr(hivm::kSsbufferIfAttr);
        });
    // Keep every stage on the original path when this body rotates event ids.
    if (!pipelined || holdsRotatingFlag(body))
      return;
    for (Operation &op : body->without_terminator()) {
      auto guard = dyn_cast<scf::IfOp>(&op);
      if (!guard)
        continue;
      for (Region *region : {&guard.getThenRegion(), &guard.getElseRegion()})
        if (!region->empty())
          stages.push_back(&region->front());
    }
  });
  return stages;
}

/// True when \p cast has a use other than a mark inside \p block.
bool hasUseIn(Block *block, hivm::PointerCastOp cast) {
  return llvm::any_of(cast->getUsers(), [&](Operation *user) {
    return !isa<annotation::MarkOp>(user) &&
           block->findAncestorOpInBlock(*user);
  });
}

/// The counter op at the head of \p block, created when it has none.
Value ensureBlockCounter(IRRewriter &rewriter, Block *block) {
  if (Value counter = hivm::MultiBufferLoopAdapter::findCounterValue(block))
    return counter;
  rewriter.setInsertionPointToStart(block);
  return rewriter
      .create<hivm::MultiBufferCounterOp>(block->getParentOp()->getLoc(),
                                          rewriter.getI64Type())
      .getResult();
}

/// The id already recorded for \p cast in \p block, or nullopt.
/// Keyed on the pair, so codegen running twice over one function keeps the
/// records it made the first time.
std::optional<int64_t> recordedIdIn(Block *block, Value cast) {
  for (Operation *user : cast.getUsers())
    if (auto mark = dyn_cast<annotation::MarkOp>(user))
      if (mark->getBlock() == block)
        if (auto id =
                mark->getAttrOfType<IntegerAttr>(hivm::kMultiBufferIdAttr))
          return id.getInt();
  return std::nullopt;
}

/// Leaves \p cast recorded on \p block and returns the id it was given.
/// The mark sits where the cast is visible, so a block records only the casts
/// it defines or, for a stage, the ones defined ahead of it.
int64_t recordCast(IRRewriter &rewriter, Operation *insertPoint,
                   hivm::PointerCastOp cast, int64_t &nextId) {
  rewriter.setInsertionPointAfter(insertPoint);
  int64_t id = nextId++;
  auto mark =
      rewriter.create<annotation::MarkOp>(cast.getLoc(), cast.getResult());
  mark->setAttr(hivm::kMultiBufferIdAttr, rewriter.getI64IntegerAttr(id));
  return id;
}

/// Adds \p id to the record ids \p counter serves, keeping the ones it has.
void appendRecordId(IRRewriter &rewriter, Value counter, int64_t id) {
  llvm::SmallVector<int64_t> ids;
  Operation *def = counter.getDefiningOp();
  if (auto listed =
          def->getAttrOfType<DenseI64ArrayAttr>(hivm::kMultiBufferIdsAttr))
    llvm::append_range(ids, listed.asArrayRef());
  if (llvm::is_contained(ids, id))
    return;
  ids.push_back(id);
  def->setAttr(hivm::kMultiBufferIdsAttr,
               DenseI64ArrayAttr::get(rewriter.getContext(), ids));
}

/// The loop body \p stage slices: a stage block sits in a guard region, so the
/// block holding its parent `scf.if` is that body.
Block *stageLoopBody(Block *stage) { return stage->getParentOp()->getBlock(); }

/// The casts \p stage rotates: used inside it, and with `getParentLoop`
/// resolving to the loop the stage slices.
///
/// For a cast it holds no record for, EnableMultiBuffer reads the index of
/// `getParentLoop(cast)`.
/// So this list is exactly the casts whose index the stage counter replaces.
/// A cast `getParentLoop` resolves to another loop keeps that loop's chain.
/// A cast `getParentLoop` resolves to no loop keeps its own.
llvm::SmallVector<hivm::PointerCastOp>
collectStageRecords(Block *stage, llvm::ArrayRef<hivm::PointerCastOp> casts) {
  Operation *stageLoop = stageLoopBody(stage)->getParentOp();
  llvm::SmallVector<hivm::PointerCastOp> records;
  for (hivm::PointerCastOp cast : casts) {
    if (!hasUseIn(stage, cast))
      continue;
    LoopLikeOpInterface castLoop = hivm::getParentLoop(cast.getResult());
    if (castLoop && castLoop.getOperation() == stageLoop)
      records.push_back(cast);
  }
  return records;
}

/// True when \p value reads, directly or through its operands, a counter op in
/// the block holding \p stage.
/// Such a counter advances once per iteration of the loop the stage slices,
/// just as the stage's own counter does.
/// A counter in any other block advances on that block instead.
bool readsStageLoopCounter(Value value, Block *stage,
                           llvm::DenseMap<Value, bool> &memo) {
  auto it = memo.find(value);
  if (it != memo.end())
    return it->second;
  // Recorded first so a loop-carried operand cannot recurse forever.
  memo[value] = false;
  bool inStageLoop = false;
  if (Operation *def = value.getDefiningOp()) {
    if (isa<hivm::MultiBufferCounterOp>(def))
      inStageLoop = def->getBlock() == stageLoopBody(stage);
    else
      inStageLoop = llvm::any_of(def->getOperands(), [&](Value operand) {
        return readsStageLoopCounter(operand, stage, memo);
      });
  }
  memo[value] = inStageLoop;
  return inStageLoop;
}

} // namespace

llvm::SmallVector<Value> CodeGenerator::collectedSlotValues() const {
  llvm::SmallVector<Value> slots;
  for (const auto &entry : nestedIndexModularMem)
    slots.push_back(entry.second);
  for (const auto &entry : bufferIdSelectorCache)
    for (const auto &select : entry.second)
      slots.push_back(select.second);
  for (const auto &entry : eventIdSelectorCache)
    for (const auto &select : entry.second)
      slots.push_back(select.second);
  for (const auto &entry : explicitBufferSelectedMem)
    for (const auto &select : entry.second)
      slots.push_back(select.second);
  return slots;
}

Value CodeGenerator::cloneSlotIntoStage(
    IRRewriter &rewriter, Value slot, Block *stage, Value stageCounter,
    llvm::DenseMap<Value, bool> &readsLoopCounter,
    llvm::DenseMap<Value, Value> &cloned) {
  if (auto it = cloned.find(slot); it != cloned.end())
    return it->second;
  Operation *def = slot.getDefiningOp();
  // A block argument (the loop IV, a value hoisted before the loop) is defined
  // ahead of the stage and needs no rebuild.
  if (!def)
    return slot;
  if (isa<hivm::MultiBufferCounterOp>(def))
    return def->getBlock() == stageLoopBody(stage) ? stageCounter : slot;
  if (!readsStageLoopCounter(slot, stage, readsLoopCounter))
    return slot;
  // A step that changes an operand has to be re-created, and only a pure step
  // can be: a stateful one (an allocation, a handshake) has no meaning twice.
  if (!isMemoryEffectFree(def)) {
    def->emitError(
        "multi-buffer slot step reads the counter of the stage's loop "
        "and is not pure, so it cannot be rebuilt in the stage");
    return nullptr;
  }
  // Operands first: the clones must precede the op that consumes them.
  IRMapping mapping;
  for (Value operand : def->getOperands()) {
    Value rebuilt = cloneSlotIntoStage(rewriter, operand, stage, stageCounter,
                                       readsLoopCounter, cloned);
    if (!rebuilt)
      return nullptr;
    mapping.map(operand, rebuilt);
  }
  Operation *copy = rewriter.clone(*def, mapping);
  for (auto [from, to] : llvm::zip_equal(def->getResults(), copy->getResults()))
    cloned[from] = to;
  rewriter.setInsertionPointAfter(copy);
  return cloned.lookup(slot);
}

void CodeGenerator::retargetStageCounters() {
  // Stage entries count logical iterations rather than polling-loop ticks.
  // The collector excludes loop bodies with direct rotating flags.
  // Other loops retain their own counter chains.
  llvm::SmallVector<Block *> stages = collectSsbufferStages(funcOp);
  if (stages.empty())
    return;

  // The casts a stage can rotate: the same set EnableMultiBuffer expands.
  llvm::SmallVector<hivm::PointerCastOp> casts;
  funcOp->walk([&](hivm::PointerCastOp cast) {
    if (cast.getAddrs().size() > 1 && !util::isGMPointerCastOp(cast))
      casts.push_back(cast);
  });

  llvm::SmallVector<Value> slots = collectedSlotValues();

  IRRewriter rewriter(funcOp->getContext());
  // Continues after the ids a previous run over this function left, so a new
  // record never reuses one.
  int64_t nextId = 0;
  funcOp->walk([&](annotation::MarkOp mark) {
    if (auto id = mark->getAttrOfType<IntegerAttr>(hivm::kMultiBufferIdAttr))
      nextId = std::max<int64_t>(nextId, id.getInt() + 1);
  });
  for (Block *stage : stages)
    retargetStage(rewriter, stage, casts, slots, nextId);
}

void CodeGenerator::retargetStage(IRRewriter &rewriter, Block *stage,
                                  llvm::ArrayRef<hivm::PointerCastOp> casts,
                                  llvm::ArrayRef<Value> slots,
                                  int64_t &nextId) {
  // The casts this stage rotates, and the only ones it records (see
  // `collectStageRecords`).
  llvm::SmallVector<hivm::PointerCastOp> records =
      collectStageRecords(stage, casts);

  // Uses in this stage whose slot reads the counter of the loop the stage
  // slices. The stage rebuilds those chains on its own counter, which advances
  // once per entry and so yields the same index.
  // A slot reading a counter of any other block keeps its chain.
  llvm::DenseMap<Value, bool> readsLoopCounter;
  llvm::SmallVector<OpOperand *> foreignUses;
  for (Value slot : slots)
    for (OpOperand &use : slot.getUses())
      if (stage->findAncestorOpInBlock(*use.getOwner()) &&
          readsStageLoopCounter(use.get(), stage, readsLoopCounter))
        foreignUses.push_back(&use);
  // A stage with neither cast records nor slot uses needs no counter.
  if (records.empty() && foreignUses.empty())
    return;

  Value counter = ensureBlockCounter(rewriter, stage);
  // One chain per stage: two stages read different counters, and a stage may
  // reuse the chain a sibling already rebuilt.
  llvm::DenseMap<Value, Value> cloned;
  rewriter.setInsertionPointAfter(counter.getDefiningOp());
  for (OpOperand *use : foreignUses) {
    Value rebuilt = cloneSlotIntoStage(rewriter, use->get(), stage, counter,
                                       readsLoopCounter, cloned);
    if (!rebuilt)
      llvm::report_fatal_error("multi-buffer slot cannot be rebuilt on the "
                               "counter of the stage that reads it");
    if (rebuilt != use->get())
      use->set(rebuilt);
  }

  writeStageRecords(rewriter, stage, counter, records, nextId);
}

void CodeGenerator::writeStageRecords(
    IRRewriter &rewriter, Block *stage, Value counter,
    llvm::ArrayRef<hivm::PointerCastOp> records, int64_t &nextId) {
  for (hivm::PointerCastOp cast : records) {
    // A cast defined outside the stage is marked at the stage head.
    // A cast inside the stage is marked right after the cast.
    bool nested = stage->findAncestorOpInBlock(*cast) != nullptr;
    Operation *insertPoint =
        nested ? cast.getOperation() : counter.getDefiningOp();
    if (std::optional<int64_t> id =
            recordedIdIn(insertPoint->getBlock(), cast)) {
      appendRecordId(rewriter, counter, *id);
      continue;
    }
    appendRecordId(rewriter, counter,
                   recordCast(rewriter, insertPoint, cast, nextId));
  }
}
