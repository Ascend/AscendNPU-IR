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

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::sched;

#include "bishengir/Dialect/Schedule/IR/ScheduleDialect.cpp.inc"

// Keep the operand segments in their original order regardless of spelling.
static ParseResult
parseStagePorts(OpAsmParser &parser,
                SmallVectorImpl<OpAsmParser::UnresolvedOperand> &reads,
                SmallVectorImpl<Type> &readTypes,
                SmallVectorImpl<OpAsmParser::UnresolvedOperand> &writes,
                SmallVectorImpl<Type> &writeTypes,
                SmallVectorImpl<OpAsmParser::UnresolvedOperand> &inputs,
                SmallVectorImpl<Type> &inputTypes) {
  auto parseList = [&](auto &values, auto &types) -> ParseResult {
    if (parser.parseLParen() || parser.parseOperandList(values))
      return failure();
    if (!values.empty() && parser.parseColonTypeList(types))
      return failure();
    return parser.parseRParen();
  };

  bool inputsFirst = succeeded(parser.parseOptionalKeyword("inputs"));
  if (inputsFirst && parseList(inputs, inputTypes))
    return failure();
  if (parser.parseKeyword("reads") || parseList(reads, readTypes) ||
      parser.parseKeyword("writes") || parseList(writes, writeTypes))
    return failure();
  if (!inputsFirst &&
      (parser.parseKeyword("inputs") || parseList(inputs, inputTypes)))
    return failure();
  return success();
}

static void printStagePorts(OpAsmPrinter &p, StageOp, OperandRange reads,
                            TypeRange readTypes, OperandRange writes,
                            TypeRange writeTypes, OperandRange inputs,
                            TypeRange inputTypes) {
  auto printList = [&](StringRef name, OperandRange values, TypeRange types) {
    p.printNewline();
    p << "  " << name << '(';
    if (!values.empty())
      p << values << " : " << types;
    p << ')';
  };
  printList("reads", reads, readTypes);
  printList("writes", writes, writeTypes);
  printList("inputs", inputs, inputTypes);
}

static ParseResult parseStageAttrs(OpAsmParser &parser, NamedAttrList &attrs) {
  return parser.parseOptionalAttrDictWithKeyword(attrs);
}

static void printStageAttrs(OpAsmPrinter &p, StageOp stage, DictionaryAttr) {
  // Timing is printed in the header. Operand segments are implicit in the
  // port lists. Only the remaining attributes need a continuation line.
  auto attrs = stage->getDiscardableAttrDictionary();
  if (attrs.empty())
    return;
  p.printNewline();
  p << "  attributes";
  p.printOptionalAttrDict(attrs.getValue());
}

// The enclosing pipeline parser binds the IV and ports once all SSA
// references, including multi-result operands, have been resolved.
static ParseResult parseStageBody(OpAsmParser &parser, Region &body) {
  return parser.parseRegion(body);
}

static void printStageBody(OpAsmPrinter &p, StageOp stage, Region &body) {
  // Direct syntax resolves repeated names to the first slot. Keep explicit
  // arguments if a later slot is used, e.g. after CSE or in a nested stage.
  auto bindings = stage.getBodyBindings();
  llvm::SmallDenseSet<Value> seen;
  for (auto [value, arg] : llvm::zip_equal(bindings, body.getArguments())) {
    if (!seen.insert(value).second && !arg.use_empty()) {
      p.printRegion(body);
      return;
    }
  }
  p.shadowRegionArgs(body, bindings);
  p.printRegion(body, /*printEntryBlockArgs=*/false);
}

#define GET_OP_CLASSES
#include "bishengir/Dialect/Schedule/IR/ScheduleOps.cpp.inc"

void ScheduleDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "bishengir/Dialect/Schedule/IR/ScheduleOps.cpp.inc"
      >();
}

SmallVector<Value> StageOp::getBodyBindings() {
  SmallVector<Value> bindings{(*this)->getBlock()->getArgument(0)};
  // Operand identities can change during CSE. Never infer the region
  // signature from the number of distinct SSA values.
  llvm::append_range(bindings, getOperands());
  return bindings;
}

// Keep the stage isolated. Only uses of the IV and declared operands are
// rebound. The isolation verifier diagnoses any remaining implicit captures.
static void bindStageArguments(StageOp stage) {
  // A malformed generic stage has not yet passed structural verification.
  if (stage->getNumRegions() != 1)
    return;
  Region &body = stage.getBody();
  if (body.empty())
    body.emplaceBlock();
  if (body.getNumArguments())
    return; // Explicit entry block.

  llvm::SmallDenseMap<Value, Value> arguments;
  // A direct reference to a repeated operand binds to its first slot.
  for (Value value : stage.getBodyBindings()) {
    auto arg = body.addArgument(value.getType(), stage.getLoc());
    arguments.try_emplace(value, arg);
  }

  body.walk<WalkOrder::PreOrder>([&](Operation *op) {
    for (OpOperand &operand : op->getOpOperands())
      if (Value arg = arguments.lookup(operand.get()))
        operand.set(arg);
    return op->hasTrait<OpTrait::IsIsolatedFromAbove>() ? WalkResult::skip()
                                                        : WalkResult::advance();
  });
}

ParseResult PipelineOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand count;
  if (parser.parseOperand(count))
    return failure();

  Type index = parser.getBuilder().getIndexType();
  SmallVector<OpAsmParser::Argument> args;
  SmallVector<OpAsmParser::UnresolvedOperand> inits;
  // The legacy form starts with the trip count and defines the IV in ^bb0.
  if (succeeded(parser.parseOptionalKeyword("in"))) {
    auto &iv = args.emplace_back();
    iv.ssaName = count;
    iv.type = index;
    if (parser.parseOperand(count))
      return failure();
    if (succeeded(parser.parseOptionalKeyword("iter_args"))) {
      if (parser.parseAssignmentList(args, inits) ||
          parser.parseArrowTypeList(result.types))
        return failure();
      if (inits.size() != result.types.size())
        return parser.emitError(parser.getNameLoc(),
                                "expected one result type per iter_arg");
      for (auto [arg, type] :
           llvm::zip_equal(llvm::drop_begin(args), result.types))
        arg.type = type;
    }
  }
  if (parser.resolveOperand(count, index, result.operands) ||
      parser.resolveOperands(inits, result.types, parser.getNameLoc(),
                             result.operands) ||
      parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();
  Region &body = *result.addRegion();
  if (parser.parseRegion(body, args))
    return failure();
  if (llvm::hasSingleElement(body) && body.getNumArguments())
    for (StageOp stage : body.front().getOps<StageOp>())
      bindStageArguments(stage);
  return success();
}

void PipelineOp::print(OpAsmPrinter &p) {
  p << ' ' << getBody().getArgument(0) << " in " << getTripCount();
  if (!getInitArgs().empty()) {
    p << " iter_args(";
    llvm::interleaveComma(
        llvm::zip_equal(getRegionIterArgs(), getInitArgs()), p, [&](auto pair) {
          p << std::get<0>(pair) << " = " << std::get<1>(pair);
        });
    p << ") -> (" << getResultTypes() << ')';
  }
  p.printOptionalAttrDictWithKeyword((*this)->getAttrs());
  p << ' ';
  p.printRegion(getBody(), /*printEntryBlockArgs=*/false);
}

MutableArrayRef<OpOperand> PipelineOp::getInitsMutable() {
  return getInitArgsMutable();
}

Block::BlockArgListType PipelineOp::getRegionIterArgs() {
  return getBody().getArguments().drop_front();
}

std::optional<MutableArrayRef<OpOperand>>
PipelineOp::getYieldedValuesMutable() {
  Block &body = getBody().front();
  if (!body.empty())
    if (auto yield = dyn_cast<YieldOp>(body.back()))
      return yield.getValuesMutable();
  return std::nullopt;
}

std::optional<ResultRange> PipelineOp::getLoopResults() { return getResults(); }

SmallVector<Region *> PipelineOp::getLoopRegions() { return {&getBody()}; }

std::optional<SmallVector<Value>> PipelineOp::getLoopInductionVars() {
  if (getBody().empty() || getBody().front().getNumArguments() == 0)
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
  if (getBody().empty() ||
      getBody().front().getNumArguments() != 1 + getInitArgs().size() ||
      !getBody().front().getArgument(0).getType().isIndex())
    return emitOpError("requires one index block argument for the logical IV "
                       "followed by one argument per init");
  return success();
}

static bool haveCommonBuffer(ValueRange lhs, ValueRange rhs) {
  return llvm::any_of(
      lhs, [&](Value value) { return llvm::is_contained(rhs, value); });
}

// Result-free bodies keep their implicit fallthrough. An explicit terminator
// must return exactly the declared scalar results, including for zero results.
static LogicalResult verifyYield(Operation *op, Block &body) {
  if (body.empty() || !body.back().hasTrait<OpTrait::IsTerminator>()) {
    if (op->getNumResults())
      return op->emitOpError("requires sched.yield for scalar results");
    return success();
  }
  auto yield = dyn_cast<YieldOp>(body.back());
  if (!yield)
    return op->emitOpError("only sched.yield is allowed as a terminator");
  if (yield.getOperandTypes() != op->getResultTypes())
    return yield.emitOpError("operands must match the parent result types");
  return success();
}

StageOp StageOp::getScalarProducer(Value input) {
  Block *block = (*this)->getBlock();
  // An iter_arg permutation may cycle without reaching a stage result.
  llvm::SmallDenseSet<Value> visited;
  while (auto arg = dyn_cast<BlockArgument>(input)) {
    if (arg.getOwner() != block || arg.getArgNumber() == 0 ||
        !visited.insert(arg).second)
      return {};
    // Dialect attributes may query dependencies before region verification.
    auto yield = dyn_cast<YieldOp>(block->back());
    unsigned index = arg.getArgNumber() - 1;
    if (!yield || index >= yield->getNumOperands())
      return {};
    input = yield->getOperand(index);
    if (!input)
      return {};
  }
  auto producer = input.getDefiningOp<StageOp>();
  if (!producer || producer->getBlock() != block)
    return {};
  return producer;
}

static LogicalResult verifyScalarInputs(StageOp consumer) {
  for (Value input : consumer.getInputs()) {
    auto producer = consumer.getScalarProducer(input);
    if (!producer)
      continue;

    if (producer.getOffset() != consumer.getOffset())
      return consumer.emitOpError("scalar transfer across offsets requires "
                                  "a buffer in writes and reads");
    // SSA dominance enforces textual order. Explicit ranks may reverse
    // that order, but cannot reverse an edge from a previous iteration.
    if (!isa<BlockArgument>(input) &&
        producer.getIssueOrder() > consumer.getIssueOrder())
      return consumer.emitOpError("issue_order reverses a scalar dependency");
  }
  return success();
}

LogicalResult PipelineOp::verifyRegions() {
  if (failed(verifyYield(*this, getBody().front())))
    return failure();

  SmallVector<StageOp> stages;
  for (Operation &op : getBody().getOps()) {
    if (isa<YieldOp>(op))
      continue;
    if (auto alloc = dyn_cast<memref::AllocOp>(op)) {
      if (alloc->getNumOperands())
        return alloc.emitOpError("pipeline-local storage must be static");
      continue;
    }
    if (auto ws = dyn_cast<bishengir::memref_ext::AllocWorkspaceOp>(op)) {
      // The base and address offset do not determine the allocation size.
      if (!ws.getDynamicSize().empty())
        return ws.emitOpError(
            "pipeline-local workspace requires a static shape");
      continue;
    }
    if (auto mark = dyn_cast<annotation::MarkOp>(op)) {
      if (!isa<BaseMemRefType>(mark.getSrc().getType()) ||
          !mark.getValues().empty())
        return mark.emitOpError("expected a static mark on a memref");
      continue;
    }
    auto stage = dyn_cast<StageOp>(op);
    if (!stage)
      return emitOpError(
          "body may contain only sched.stage operations, local "
          "storage declarations, annotation.mark and sched.yield");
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
    if (failed(verifyScalarInputs(stage)))
      return failure();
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

LogicalResult StageOp::verify() {
  llvm::SmallDenseSet<Value> readPorts(getReads().begin(), getReads().end());
  llvm::SmallDenseSet<Value> writePorts(getWrites().begin(), getWrites().end());
  if (readPorts.size() != getReads().size() ||
      writePorts.size() != getWrites().size())
    return emitOpError(
        "requires distinct ports within each read or write list");

  if (!(*this)->getBlock() || !(*this)->getBlock()->getNumArguments())
    return emitOpError("requires a pipeline induction variable");
  auto bindings = getBodyBindings();
  if (getBody().empty() ||
      !llvm::equal(getBody().front().getArgumentTypes(), TypeRange(bindings)))
    return emitOpError(
        "region arguments must match the index, inputs, reads and writes");
  return success();
}

// A nested stage declares all of its buffer effects at its boundary.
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
checkStageBufferOrigin(StageOp stage, ValueRange bindings, Operation *op,
                       Value buffer,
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

  Value port = bindings[arg.getArgNumber()];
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
checkStageBufferEffect(StageOp stage, ValueRange bindings, Operation *op,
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
    } else if (failed(checkStageBufferOrigin(stage, bindings, op, value, effect,
                                             observedReads, observedWrites))) {
      return failure();
    }
  }
  return success();
}

static LogicalResult
collectStageBufferEffects(StageOp stage,
                          llvm::SmallDenseSet<Value> &observedReads,
                          llvm::SmallDenseSet<Value> &observedWrites) {
  auto bindings = stage.getBodyBindings();
  WalkResult walk = stage.getBody().walk<WalkOrder::PreOrder>(
      [&](Operation *op) -> WalkResult {
        SmallVector<MemoryEffects::EffectInstance> effects;
        WalkResult next = getStagePayloadEffects(op, effects);
        if (next.wasInterrupted())
          return next;
        for (const auto &effect : effects)
          if (failed(checkStageBufferEffect(stage, bindings, op, effect,
                                            observedReads, observedWrites)))
            return WalkResult::interrupt();
        return next;
      });
  return failure(walk.wasInterrupted());
}

static LogicalResult verifyStageBufferEffects(StageOp stage) {
  llvm::SmallDenseSet<Value> observedReads, observedWrites;
  if (failed(collectStageBufferEffects(stage, observedReads, observedWrites)))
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
  if (failed(verifyYield(*this, getBody().front())))
    return failure();
  return verifyStageBufferEffects(*this);
}

// Folding the body can remove the last access of just one kind, e.g. the
// load from a read-modify-write buffer. Preserve uses of its other port.
LogicalResult StageOp::canonicalize(StageOp stage, PatternRewriter &rewriter) {
  llvm::SmallDenseSet<Value> reads, writes;
  if (failed(collectStageBufferEffects(stage, reads, writes)))
    return failure();

  Block &body = stage.getBody().front();
  unsigned firstRead = 1 + stage.getInputs().size();
  unsigned firstWrite = firstRead + stage.getReads().size();
  SmallVector<unsigned> remove;
  llvm::SmallDenseMap<Value, BlockArgument> live;
  for (auto [i, port] : llvm::enumerate(stage.getReads())) {
    if (reads.contains(port))
      live[port] = body.getArgument(firstRead + i);
    else
      remove.push_back(firstRead + i);
  }
  for (auto [i, port] : llvm::enumerate(stage.getWrites())) {
    if (writes.contains(port))
      live[port] = body.getArgument(firstWrite + i);
    else
      remove.push_back(firstWrite + i);
  }
  if (remove.empty())
    return failure();

  // Metadata-only uses cannot be disconnected from their source.
  for (unsigned i : remove)
    if (!body.getArgument(i).use_empty() &&
        !live.contains(stage->getOperand(i - 1)))
      return failure();

  rewriter.modifyOpInPlace(stage, [&] {
    for (unsigned i : llvm::reverse(remove)) {
      auto arg = body.getArgument(i);
      if (!arg.use_empty())
        rewriter.replaceAllUsesWith(arg, live.lookup(stage->getOperand(i - 1)));
      body.eraseArgument(i);
      if (i >= firstWrite)
        stage.getWritesMutable().erase(i - firstWrite);
      else
        stage.getReadsMutable().erase(i - firstRead);
    }
  });
  return success();
}
