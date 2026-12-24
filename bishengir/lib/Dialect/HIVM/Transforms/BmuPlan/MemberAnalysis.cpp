//===- MemberAnalysis.cpp - UB member eligibility and access order ------===//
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

#include "MemberAnalysis.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/PlanMemory/PlanMemory.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::hivm::bmu_plan {

namespace {
/// Follow only views whose memref results have known aliases.
bool isMemRefView(Operation *op) {
  auto aliases = getOperationAliasInfo(op);
  bool found = false;
  for (Value result : op->getResults()) {
    if (!isa<BaseMemRefType>(result.getType()))
      continue;
    if (!llvm::any_of(aliases, [&](auto pair) { return pair.first == result; }))
      return false;
    found = true;
  }
  return found;
}

/// Collect the operations that actually access `alloc`, looking through the
/// memory-free views in between. Returns false when an operation
/// of the user graph escapes the allocating block or is a terminator, which is
/// the structural claim criterion: allocate and free then execute the same
/// number of times and the released region cannot be consumed afterwards.
bool collectRootAccessSites(memref::AllocOp alloc,
                            SmallVectorImpl<OpOperand *> &sites) {
  Block *allocBlock = alloc->getBlock();
  SmallVector<Value> worklist{alloc.getResult()};
  DenseSet<Operation *> visitedViews;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      // An annotation is metadata, not an access (multi-buffer marking, ...).
      if (isa<annotation::MarkOp>(user))
        continue;
      // The use must stay inside the allocating block: allocate and free are
      // then executed the same number of times. It must not escape through a
      // terminator either (return, yield, branch operands), since the region is
      // released in front of that terminator.
      if (!allocBlock->findAncestorOpInBlock(*user) ||
          user->hasTrait<OpTrait::IsTerminator>())
        return false;
      if (!isMemRefView(user)) {
        sites.push_back(&use);
        continue;
      }
      if (!visitedViews.insert(user).second)
        continue;
      for (Value result : user->getResults())
        if (isa<BaseMemRefType>(result.getType()))
          worklist.push_back(result);
    }
  }
  return true;
}

/// Combine declared effects with body accesses once per VF. An unknown
/// effect cannot prove that a slot is initialized before its first read.
std::optional<SmallVector<ArgumentAccess>>
getVFArgumentAccesses(func::FuncOp callee) {
  if (!callee->hasAttr(hivm::VectorFunctionAttr::name) &&
      !hivm::util::isSIMTVF(callee))
    return std::nullopt;

  SmallVector<ArgumentAccess> accesses(callee.getNumArguments());
  for (auto [i, type] : llvm::enumerate(callee.getArgumentTypes())) {
    auto attr = callee.getArgAttrOfType<hivm::MemoryEffectAttr>(
        i, hivm::MemoryEffectAttr::name);
    if (attr) {
      accesses[i].reads = attr.getEffect() != MemoryEffect::WRITE;
      accesses[i].writes = attr.getEffect() != MemoryEffect::READ;
    } else if (callee.isExternal() && isa<BaseMemRefType>(type)) {
      return std::nullopt;
    }
  }

  for (Operation &op : callee.getBody().getOps()) {
    auto effects = getEffectsRecursively(&op);
    if (!effects)
      return std::nullopt;
    for (const auto &effect : *effects) {
      bool read = isa<MemoryEffects::Read>(effect.getEffect());
      bool write = isa<MemoryEffects::Write>(effect.getEffect());
      if (!read && !write)
        continue;
      // Unbound effects and lowered pointers cannot be mapped to formals.
      Value value = effect.getValue();
      if (!value || !isa<BaseMemRefType>(value.getType()))
        return std::nullopt;
      for (Value root : mlir::utils::tracebackMemRefVec(value)) {
        if (root.getDefiningOp<memref::AllocOp>())
          continue;
        auto arg = dyn_cast<BlockArgument>(root);
        if (!arg || arg.getOwner() != &callee.front())
          return std::nullopt;
        auto &access = accesses[arg.getArgNumber()];
        access.reads |= read;
        access.writes |= write;
      }
    }
  }
  return accesses;
}

/// Whether `op` writes `root` through the inits of a destination-style
/// operation: a view of `root` handed to the op as an init is the memory the op
/// defines.
bool writesRootThroughInits(Operation *op, Value root) {
  auto dstStyleOp = dyn_cast<DestinationStyleOpInterface>(op);
  if (!dstStyleOp)
    return false;
  for (Value init : dstStyleOp.getDpsInits())
    for (Value traced : mlir::utils::tracebackMemRefVec(init))
      if (traced == root)
        return true;
  return false;
}

/// Whether a destination-style operation reads `root` through its inputs: a
/// view of `root` handed to the op as an input is read by the op.
bool readsRootThroughInputs(Operation *op, Value root) {
  auto dstStyleOp = dyn_cast<DestinationStyleOpInterface>(op);
  if (!dstStyleOp)
    return false;
  for (Value input : dstStyleOp.getDpsInputs())
    for (Value traced : mlir::utils::tracebackMemRefVec(input))
      if (traced == root)
        return true;
  return false;
}

/// The pipe an operation runs on, when the operation states one.
///
/// The dialect exposes this through `OpPipeInterface`, the same interface the
/// synchronization analyses use, which answers `PIPE_UNASSIGNED` for operations
/// that do not run on one pipe. `outputSide` selects the producing side of a
/// macro operation, which writes its result on the output pipe, instead of the
/// consuming side.
std::optional<BmuPipe> getOpPipe(Operation *op, bool outputSide) {
  auto pipeOp = dyn_cast<hivm::OpPipeInterface>(op);
  if (!pipeOp)
    return std::nullopt;
  hivm::PIPE pipe = pipeOp.getPipe();
  if (pipeOp.isMacroOp())
    pipe = outputSide ? pipeOp.getOutPipe() : pipeOp.getInPipe();
  // `PIPE_ALL` is a synchronization placeholder rather than a queue to order
  // an allocation on.
  if (pipe == hivm::PIPE::PIPE_UNASSIGNED || pipe == hivm::PIPE::PIPE_ALL)
    return std::nullopt;
  return static_cast<BmuPipe>(pipe);
}

/// Fold only when every reader is dominated by a writer in the same iteration.
/// Ring rotation then replaces multi-buffer slot rotation. Trace through views
/// and require known VF argument effects; direct users alone cannot prove this.
bool isFoldableMultiBuffer(memref::AllocOp alloc, DominanceInfo &dominance,
                           ArrayRef<Operation *> writers,
                           ArrayRef<Operation *> readers) {
  Value buffer = alloc.getResult();
  // Veto signals: a value carried by a terminator (yield / iter_args) or read
  // in the condition region of a while loop spans iterations.
  for (Operation *user : buffer.getUsers()) {
    if (user->hasTrait<OpTrait::IsTerminator>() &&
        llvm::is_contained(user->getOperands(), buffer))
      return false;
    if (auto forOp = dyn_cast<scf::ForOp>(user))
      if (llvm::is_contained(forOp.getInitArgs(), buffer))
        return false;
    if (auto whileOp = dyn_cast<scf::WhileOp>(user))
      if (llvm::is_contained(whileOp.getInits(), buffer))
        return false;
    Region *region = user->getParentRegion();
    Operation *parent = region ? region->getParentOp() : nullptr;
    if (parent && isa<scf::WhileOp>(parent) && region->getRegionNumber() == 0)
      return false;
  }
  if (writers.empty())
    return false;
  // Every reader must be preceded by a write of the same iteration: an access
  // before the first write would read the previous slot and cannot be folded. A
  // write behind a conditional does not dominate what follows the conditional,
  // so it is never enough on its own; the unconditional write that later
  // overwrites the buffer is part of the writer set.
  for (Operation *reader : readers) {
    if (!llvm::any_of(writers, [&](Operation *writer) {
          return writer != reader && dominance.dominates(writer, reader);
        }))
      return false;
  }
  return true;
}

struct Writer {
  Operation *op;
  BmuPipe pipe;
};

/// Check each enclosing branch once, up to the allocation block.
bool hasBranchPipeConflict(Block *anchor, ArrayRef<Writer> accesses,
                           DominanceInfo &dominance) {
  // A writer in an earlier conditional may not run. Only a dominating
  // writer can anchor both arms when the branch writes on different pipes.
  DenseSet<Operation *> checked;
  for (const Writer &access : accesses) {
    for (Operation *parent = access.op->getParentOp();
         parent && parent != anchor->getParentOp();
         parent = parent->getParentOp()) {
      auto branch = dyn_cast<scf::IfOp>(parent);
      if (!branch || !branch.elseBlock() || !checked.insert(parent).second)
        continue;
      if (llvm::any_of(accesses, [&](const Writer &writer) {
            return dominance.dominates(writer.op, parent);
          }))
        continue;
      bool thenWrites = false, elseWrites = false, mixed = false;
      for (const Writer &other : accesses) {
        Region *region = other.op->getParentRegion();
        if (branch.getThenRegion().isAncestor(region))
          thenWrites = true;
        else if (branch.getElseRegion().isAncestor(region))
          elseWrites = true;
        else
          continue;
        mixed |= other.pipe != access.pipe;
      }
      if (thenWrites && elseWrites && mixed)
        return true;
    }
  }
  return false;
}

} // namespace

MemberAnalyzer::MemberAnalyzer(MemLivenessAnalysis &liveness,
                               DominanceInfo &dominance)
    : liveness(liveness), dominance(dominance) {
  // Control flow can have several markers. Keep the first linear position.
  for (auto &info : liveness.linearOperation)
    opInfo.try_emplace(info->operation, info.get());
}

/// Keep each use separate: the same allocation can supply both a read
/// and a write argument, including through distinct views.
std::optional<ArgumentAccess> MemberAnalyzer::getCallAccess(OpOperand &use) {
  auto call = cast<func::CallOp>(use.getOwner());
  auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      call, call.getCalleeAttr());
  if (!callee || use.getOperandNumber() >= callee.getNumArguments())
    return std::nullopt;
  auto [it, inserted] = vfAccesses.try_emplace(callee.getOperation());
  if (inserted)
    it->second = getVFArgumentAccesses(callee);
  if (!it->second)
    return std::nullopt;
  return (*it->second)[use.getOperandNumber()];
}

/// A write recorded on a view also writes its root allocation.
bool MemberAnalyzer::isRecordedWriter(Operation *op, Value root) const {
  auto *info = opInfo.lookup(op);
  if (!info)
    return false;
  auto entry = liveness.genKillMap.find(info);
  if (entry == liveness.genKillMap.end())
    return false;
  return llvm::any_of(entry->second.gen, [&](Value gen) {
    return gen == root ||
           llvm::is_contained(mlir::utils::tracebackMemRefVec(gen), root);
  });
}

/// Track both the earliest writer and the first unconditional writer.
/// Opposite branch pipes need an earlier writer to order allocation.
std::optional<MemberAnalyzer::AllocationBoundary>
MemberAnalyzer::analyzeAllocationBoundary(Block *anchor,
                                          ArrayRef<Operation *> writers,
                                          RejectReason &reason) {
  auto pipeOfWriter = [](Operation *writer) -> std::optional<BmuPipe> {
    if (isa<func::CallOp>(writer))
      return BmuPipe::PIPE_V;
    return getOpPipe(writer, /*outputSide=*/true);
  };
  SmallVector<Writer> accesses;
  std::optional<std::pair<int64_t, BmuPipe>> first;
  std::optional<std::pair<int64_t, BmuPipe>> unconditional;
  bool vectorOnly = true;
  for (Operation *writer : writers) {
    auto *info = opInfo.lookup(writer);
    auto pipe = pipeOfWriter(writer);
    if (!info || !pipe) {
      reason = info && isa<hivm::OpPipeInterface>(writer)
                   ? RejectReason::UnlocatableWriterPipe
                   : RejectReason::UnpipedWriter;
      return std::nullopt;
    }
    accesses.push_back({writer, *pipe});
    vectorOnly &= *pipe == BmuPipe::PIPE_V;
    if (!first || info->index < first->first)
      first.emplace(info->index, *pipe);
    if (writer->getBlock() == anchor &&
        (!unconditional || info->index < unconditional->first))
      unconditional.emplace(info->index, *pipe);
  }

  if (hasBranchPipeConflict(anchor, accesses, dominance)) {
    reason = RejectReason::BranchPipeConflict;
    return std::nullopt;
  }
  return AllocationBoundary{first->first, first->second, vectorOnly,
                            unconditional};
}

/// Validate every reader and select the last reader for release.
std::optional<MemberAnalyzer::ReleaseBoundary>
MemberAnalyzer::analyzeReleaseBoundary(ArrayRef<Operation *> readers,
                                       RejectReason &reason) {
  auto pipeOfReader = [](Operation *reader) -> std::optional<BmuPipe> {
    if (isa<func::CallOp>(reader))
      return BmuPipe::PIPE_V;
    return getOpPipe(reader, /*outputSide=*/false);
  };
  ReleaseBoundary last{-1, BmuPipe::PIPE_V, true, false};
  for (Operation *reader : readers) {
    auto *info = opInfo.lookup(reader);
    auto pipe = pipeOfReader(reader);
    if (!info || !pipe) {
      reason = RejectReason::UnlocatableReaderPipe;
      return std::nullopt;
    }
    last.hasStoreReader |= *pipe == BmuPipe::PIPE_MTE3;
    last.vectorOnly &= *pipe == BmuPipe::PIPE_V;
    if (info->index > last.lastAccess) {
      last.lastAccess = info->index;
      last.pipe = *pipe;
    }
  }
  return last;
}

/// Classify accesses once for both slot folding and pipe selection.
std::optional<MemberAccess>
MemberAnalyzer::analyzeAccesses(memref::AllocOp alloc,
                                ArrayRef<OpOperand *> accessSites,
                                RejectReason &reason) {
  Value bufferValue = alloc.getResult();
  bool multi = liveness.buffer2MultiNum.contains(bufferValue);
  if (liveness.preloadBuffers.contains(bufferValue)) {
    reason = multi ? RejectReason::MultiBufferVeto : RejectReason::Preload;
    return std::nullopt;
  }

  // Classify the leaf access sites instead of the liveness markers. The
  // analysis records a buffer that is only written or read inside a nested
  // `scf.if` / `scf.for` on the region op itself, and a region op carries
  // no pipe; ordering the allocation on it is what rejected these buffers
  // (UnpipedWriter / UnlocatableReaderPipe). The leaves are ordered by the
  // planner's linear operation order, which does contain them.
  SmallVector<Operation *> writers;
  SmallVector<Operation *> readers;
  for (OpOperand *use : accessSites) {
    Operation *site = use->getOwner();
    if (isa<func::CallOp>(site)) {
      auto access = getCallAccess(*use);
      if (!access) {
        reason =
            multi ? RejectReason::MultiBufferVeto : RejectReason::UnpipedWriter;
        return std::nullopt;
      }
      if (access->writes)
        writers.push_back(site);
      if (access->reads)
        readers.push_back(site);
      continue;
    }
    bool writes = writesRootThroughInits(site, bufferValue) ||
                  isRecordedWriter(site, bufferValue);
    if (writes)
      writers.push_back(site);
    if (readsRootThroughInputs(site, bufferValue) || !writes)
      readers.push_back(site);
  }
  if (multi && !isFoldableMultiBuffer(alloc, dominance, writers, readers)) {
    reason = RejectReason::MultiBufferVeto;
    return std::nullopt;
  }
  if (writers.empty()) {
    reason = RejectReason::NoProducer;
    return std::nullopt;
  }
  if (readers.empty()) {
    reason = RejectReason::NoReader;
    return std::nullopt;
  }
  auto allocation =
      analyzeAllocationBoundary(alloc->getBlock(), writers, reason);
  if (!allocation)
    return std::nullopt;
  auto release = analyzeReleaseBoundary(readers, reason);
  if (!release)
    return std::nullopt;
  return MemberAccess{alloc,
                      allocation->pipe,
                      release->pipe,
                      allocation->firstAccess,
                      release->lastAccess,
                      allocation->vectorOnly && release->vectorOnly,
                      release->hasStoreReader,
                      allocation->unconditionalWriter};
}

/// Screen one UB allocation and resolve its accesses.
std::optional<MemberAccess> MemberAnalyzer::analyze(memref::AllocOp alloc,
                                                    RejectReason &reason) {
  // Allocation and release share a block, so uses must stay within it.
  SmallVector<OpOperand *> accessSites;
  if (!collectRootAccessSites(alloc, accessSites)) {
    reason = RejectReason::Structural;
    return std::nullopt;
  }
  return analyzeAccesses(alloc, accessSites, reason);
}

} // namespace mlir::hivm::bmu_plan
