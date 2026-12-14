//===- Schedule.cpp - Schedule dialect ------------------------------------===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
//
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
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Schedule/IR/Schedule.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"

using namespace mlir;
using namespace mlir::sched;

#include "bishengir/Dialect/Schedule/IR/ScheduleDialect.cpp.inc"

#define GET_OP_CLASSES
#include "bishengir/Dialect/Schedule/IR/ScheduleOps.cpp.inc"

void ScheduleDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "bishengir/Dialect/Schedule/IR/ScheduleOps.cpp.inc"
      >();
}

SmallVector<Region *> PipelineOp::getLoopRegions() { return {&getBody()}; }

std::optional<SmallVector<Value>> PipelineOp::getLoopInductionVars() {
  if (getBody().empty() || getBody().front().getNumArguments() != 1)
    return std::nullopt;
  return SmallVector<Value>{getBody().front().getArgument(0)};
}

std::optional<SmallVector<OpFoldResult>> PipelineOp::getLoopLowerBounds() {
  return SmallVector<OpFoldResult>{Builder(getContext()).getIndexAttr(0)};
}

std::optional<SmallVector<OpFoldResult>> PipelineOp::getLoopUpperBounds() {
  return SmallVector<OpFoldResult>{getTripCount()};
}

std::optional<SmallVector<OpFoldResult>> PipelineOp::getLoopSteps() {
  return SmallVector<OpFoldResult>{Builder(getContext()).getIndexAttr(1)};
}

LogicalResult PipelineOp::verify() {
  if (getBody().empty() || getBody().front().getNumArguments() != 1 ||
      !getBody().front().getArgument(0).getType().isIndex())
    return emitOpError("requires one index block argument for the logical IV");
  return success();
}

static bool haveCommonBuffer(ValueRange lhs, ValueRange rhs) {
  return llvm::any_of(
      lhs, [&](Value value) { return llvm::is_contained(rhs, value); });
}

LogicalResult PipelineOp::verifyRegions() {
  SmallVector<StageOp> stages;
  for (Operation &op : getBody().getOps()) {
    auto stage = dyn_cast<StageOp>(op);
    if (!stage)
      return emitOpError("body may contain only sched.stage operations");
    stages.push_back(stage);
  }
  if (stages.empty())
    return emitOpError("requires at least one stage");

  bool timed = stages.front().getOffset().has_value();
  bool ordered = stages.front().getIssueOrder().has_value();
  llvm::SmallDenseSet<uint64_t> ranks;
  for (auto [index, stage] : llvm::enumerate(stages)) {
    if (stage.getOffset().has_value() != timed)
      return stage.emitOpError(
          "cannot mix timed and untimed stages in a pipeline");
    if (stage.getIssueOrder().has_value() != ordered)
      return stage.emitOpError("specify issue_order on every stage or none");
    if (!ordered)
      continue;
    if (!timed)
      return stage.emitOpError("issue_order requires a timed pipeline");
    uint64_t rank = *stage.getIssueOrder();
    if (rank >= stages.size())
      return stage.emitOpError("issue_order must be in [0, ")
             << stages.size() << "), got " << rank;
    if (!ranks.insert(rank).second)
      return stage.emitOpError("issue_order must be unique in the pipeline");
    for (StageOp prior : ArrayRef(stages).take_front(index)) {
      if (*prior.getIssueOrder() <= rank)
        continue;
      if (haveCommonBuffer(prior.getWrites(), stage.getReads()) ||
          haveCommonBuffer(prior.getReads(), stage.getWrites()) ||
          haveCommonBuffer(prior.getWrites(), stage.getWrites()))
        return stage.emitOpError("issue_order reverses conflicting accesses to "
                                 "the same buffer");
    }
  }
  return success();
}

void StageOp::getAsmBlockArgumentNames(Region &region,
                                       OpAsmSetValueNameFn setNameFn) {
  if (region.empty() || region.getNumArguments() != getNumOperands() + 1)
    return;
  setNameFn(region.getArgument(0), "iv");
  unsigned nextArg = 1;
  auto namePorts = [&](StringRef prefix, unsigned count) {
    for (unsigned i = 0; i < count; ++i)
      setNameFn(region.getArgument(nextArg++), (prefix + Twine(i)).str());
  };
  namePorts("i", getInputs().size());
  namePorts("r", getReads().size());
  namePorts("w", getWrites().size());
}

LogicalResult StageOp::verify() {
  llvm::SmallDenseSet<Value> readPorts(getReads().begin(), getReads().end());
  llvm::SmallDenseSet<Value> writePorts(getWrites().begin(), getWrites().end());
  if (readPorts.size() != getReads().size() ||
      writePorts.size() != getWrites().size())
    return emitOpError(
        "requires distinct ports within each read or write list");

  SmallVector<Type> expected{IndexType::get(getContext())};
  llvm::append_range(expected, getOperandTypes());
  if (getBody().empty() ||
      !llvm::equal(getBody().front().getArgumentTypes(), expected))
    return emitOpError(
        "region arguments must match the index, inputs, reads and writes");
  return success();
}

/// A nested stage has already verified its own ports. Use its declarations
/// when checking the enclosing stage, without walking the nested body again.
static WalkResult getStagePayloadEffects(
    Operation *op, SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  if (auto nested = dyn_cast<StageOp>(op)) {
    for (OpOperand &port : nested.getReadsMutable())
      effects.emplace_back(MemoryEffects::Read::get(), &port);
    for (OpOperand &port : nested.getWritesMutable())
      effects.emplace_back(MemoryEffects::Write::get(), &port);
    return WalkResult::skip();
  }
  if (auto interface = dyn_cast<MemoryEffectOpInterface>(op)) {
    interface.getEffects(effects);
  } else if (!op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() &&
             llvm::any_of(op->getOperandTypes(), [](Type type) {
               return isa<BaseMemRefType>(type);
             })) {
    return op->emitOpError("cannot verify accesses to its memref operands "
                           "without a memory effects model");
  }
  // An isolated region with no memref operands cannot capture a stage port.
  if (op->hasTrait<OpTrait::IsIsolatedFromAbove>() &&
      llvm::none_of(op->getOperandTypes(),
                    [](Type type) { return isa<BaseMemRefType>(type); }))
    return WalkResult::skip();
  return WalkResult::advance();
}

static LogicalResult
checkStageBufferOrigin(StageOp stage, Operation *op, Value buffer,
                       const MemoryEffects::EffectInstance &effect,
                       llvm::SmallDenseSet<Value> &observedReads,
                       llvm::SmallDenseSet<Value> &observedWrites) {
  if (Operation *def = buffer.getDefiningOp())
    if (stage->isProperAncestor(def) &&
        hasEffect<MemoryEffects::Allocate>(def, buffer))
      return success();

  auto arg = dyn_cast<BlockArgument>(buffer);
  if (!arg || arg.getOwner() != &stage.getBody().front())
    return op->emitOpError("cannot verify which stage port or local allocation "
                           "the accessed memref belongs to");

  // The leading block argument is the IV. Read and write ports for the same
  // operand refer to the same buffer, including for read-modify-write ops.
  Value port = stage.getOperand(arg.getArgNumber() - 1);
  bool read = isa<MemoryEffects::Read>(effect.getEffect());
  if (!read && !isa<MemoryEffects::Write>(effect.getEffect()))
    return op->emitOpError("cannot allocate or free a stage buffer port");
  if (!llvm::is_contained(read ? stage.getReads() : stage.getWrites(), port))
    return op->emitOpError()
           << "access to stage block argument #" << arg.getArgNumber()
           << " requires a " << (read ? "reads" : "writes") << " declaration";
  (read ? observedReads : observedWrites).insert(port);
  return success();
}

static LogicalResult
checkStageBufferEffect(StageOp stage, Operation *op,
                       const MemoryEffects::EffectInstance &effect,
                       llvm::SmallDenseSet<Value> &observedReads,
                       llvm::SmallDenseSet<Value> &observedWrites) {
  Value buffer = effect.getValue();
  if (!buffer) {
    if (effect.getResource() == SideEffects::DefaultResource::get())
      return op->emitOpError("cannot verify a memory effect without a buffer");
    return success();
  }
  if (!isa<BaseMemRefType>(buffer.getType()))
    return success();

  // Both arms of a select may be accessed. Check shared sources once, and
  // reject a cycle if a source is revisited before its inputs are finished.
  llvm::SmallDenseMap<Value, bool> finished;
  SmallVector<std::pair<Value, bool>> worklist{{buffer, false}};
  while (!worklist.empty()) {
    auto [value, exiting] = worklist.pop_back_val();
    if (exiting) {
      finished[value] = true;
      continue;
    }
    auto [it, inserted] = finished.try_emplace(value, false);
    if (!inserted) {
      if (!it->second)
        return op->emitOpError("cannot resolve a cyclic memref origin");
      continue;
    }
    worklist.emplace_back(value, true);
    if (auto view = value.getDefiningOp<ViewLikeOpInterface>()) {
      worklist.emplace_back(view.getViewSource(), false);
    } else if (auto select = value.getDefiningOp<arith::SelectOp>()) {
      worklist.emplace_back(select.getFalseValue(), false);
      worklist.emplace_back(select.getTrueValue(), false);
    } else if (failed(checkStageBufferOrigin(stage, op, value, effect,
                                             observedReads, observedWrites))) {
      return failure();
    }
  }
  return success();
}

static LogicalResult verifyStageBufferEffects(StageOp stage) {
  llvm::SmallDenseSet<Value> observedReads, observedWrites;
  WalkResult walk = stage.getBody().walk<WalkOrder::PreOrder>(
      [&](Operation *op) -> WalkResult {
        SmallVector<MemoryEffects::EffectInstance> effects;
        WalkResult next = getStagePayloadEffects(op, effects);
        if (next.wasInterrupted())
          return next;
        for (const auto &effect : effects)
          if (failed(checkStageBufferEffect(stage, op, effect, observedReads,
                                            observedWrites)))
            return WalkResult::interrupt();
        return next;
      });
  if (walk.wasInterrupted())
    return failure();
  for (auto [index, port] : llvm::enumerate(stage.getReads()))
    if (!observedReads.contains(port))
      return stage.emitOpError() << "reads operand #" << index
                                 << " has no Read effect in the stage body";
  for (auto [index, port] : llvm::enumerate(stage.getWrites()))
    if (!observedWrites.contains(port))
      return stage.emitOpError() << "writes operand #" << index
                                 << " has no Write effect in the stage body";
  return success();
}

LogicalResult StageOp::verifyRegions() {
  for (Operation &op : getBody().getOps())
    if (op.hasTrait<OpTrait::IsTerminator>())
      return emitOpError("stage body must not have an explicit terminator");
  return verifyStageBufferEffects(*this);
}
