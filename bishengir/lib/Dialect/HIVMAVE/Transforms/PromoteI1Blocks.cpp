//===- PromoteI1Blocks.cpp - Promote invariant predicate blocks -*- C++ -*-===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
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
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "I1BlockUtils.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Utils/HIVMAliasAnalysis.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h"
#include "bishengir/Dialect/HIVMAVE/Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/CheckedArithmetic.h"

namespace mlir {
#define GEN_PASS_DEF_PROMOTEI1BLOCKS
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;
using namespace mlir::hivmave;
using namespace mlir::hivmave::detail;

namespace {
/// A singleton i1 bit address as `constBits + sum(coeff * value)`, where each
/// value is an SSA value. Subsequent promotion analysis checks how these values
/// relate to enclosing loop induction variables. The constant includes the root
/// descriptor offset, so addresses are relative to its base pointer.
///
/// Analysis only: building this emits no operations, so a rejected candidate
/// cannot leave speculative arithmetic or views behind.
struct AffineBitAddress {
  Value rootMemref;
  int64_t constBits = 0;
  SmallVector<std::pair<Value, int64_t>> ivTerms;
};

} // namespace

/// Accumulates an address contribution without signed integer overflow.
static LogicalResult addScaledOffset(int64_t &sum, int64_t value,
                                     int64_t coefficient) {
  auto result = llvm::checkedMulAdd(value, coefficient, sum);
  if (!result)
    return failure();
  sum = *result;
  return success();
}

/// Initializes an absolute address and validates the non-view root layout.
static FailureOr<AffineBitAddress> tryGetI1RootAddress(Value root) {
  auto rootTy = dyn_cast<MemRefType>(root.getType());
  if (!rootTy || !rootTy.hasStaticShape() ||
      !rootTy.getElementType().isInteger(1))
    return failure();
  // Keep the alias question tractable: the root is a block argument or an
  // allocation, never the result of a view operation.
  if (Operation *defOp = root.getDefiningOp())
    if (!isa<memref::AllocOp, memref::AllocaOp>(defOp))
      return failure();

  FailureOr<std::pair<SmallVector<int64_t>, int64_t>> layout =
      getStaticStridesAndOffset(rootTy);
  // Record absolute bit positions relative to the descriptor base pointer.
  if (failed(layout) || layout->second < 0 ||
      llvm::any_of(layout->first, [](int64_t stride) { return stride < 0; }))
    return failure();
  AffineBitAddress addr;
  addr.rootMemref = root;
  addr.constBits = layout->second;
  return addr;
}

/// Accumulates each SSA value once, discarding zero contributions.
static LogicalResult addAddressTerm(AffineBitAddress &addr, Value value,
                                    int64_t coefficient) {
  if (coefficient == 0)
    return success();
  auto term = llvm::find_if(
      addr.ivTerms, [value](const auto &term) { return term.first == value; });
  if (term == addr.ivTerms.end()) {
    addr.ivTerms.emplace_back(value, coefficient);
    return success();
  }
  auto combined = llvm::checkedAdd(term->second, coefficient);
  if (!combined)
    return failure();
  if (*combined == 0)
    addr.ivTerms.erase(term);
  else
    term->second = *combined;
  return success();
}

/// Describes direct indexing of a root. The caller establishes singleton
/// operation semantics independently of the root buffer shape.
static FailureOr<AffineBitAddress> tryGetDirectI1Address(Value root,
                                                         ValueRange indices) {
  auto addr = tryGetI1RootAddress(root);
  if (failed(addr))
    return failure();
  auto layout = getStaticStridesAndOffset(cast<MemRefType>(root.getType()));
  if (indices.size() != layout->first.size())
    return failure();
  for (auto [index, stride] : llvm::zip(indices, layout->first)) {
    if (auto constant = getConstantIntValue(index)) {
      if (failed(addScaledOffset(addr->constBits, *constant, stride)))
        return failure();
    } else if (failed(addAddressTerm(*addr, index, stride)))
      return failure();
  }
  return *addr;
}

/// Describes a singleton subview, including slicing strides and rank reduction.
static FailureOr<AffineBitAddress>
tryGetSubviewI1Address(memref::SubViewOp subView, ValueRange indices) {
  SmallVector<int64_t> slicingStrides;
  for (OpFoldResult stride : subView.getMixedStrides()) {
    auto constant = getConstantIntValue(stride);
    if (!constant || *constant <= 0)
      return failure();
    slicingStrides.push_back(*constant);
  }
  Value root = subView.getSource();
  auto rootAddr = tryGetI1RootAddress(root);
  if (failed(rootAddr))
    return failure();
  auto layout = getStaticStridesAndOffset(cast<MemRefType>(root.getType()));
  ArrayRef<int64_t> strides = layout->first;
  SmallVector<OpFoldResult> offsets = subView.getMixedOffsets();
  if (offsets.size() != strides.size())
    return failure();

  AffineBitAddress addr = *rootAddr;
  for (auto [offset, stride] : llvm::zip(offsets, strides)) {
    if (ShapedType::isDynamic(stride))
      return failure();
    if (std::optional<int64_t> constOffset = getConstantIntValue(offset)) {
      if (failed(addScaledOffset(addr.constBits, *constOffset, stride)))
        return failure();
      continue;
    }
    auto offsetValue = dyn_cast<Value>(offset);
    if (!offsetValue)
      return failure();
    if (failed(addAddressTerm(addr, offsetValue, stride)))
      return failure();
  }

  // Map local indices through the subview to source dimensions. Dropped
  // dimensions have no local index. Scale by the static slicing stride.
  llvm::SmallBitVector droppedDims = subView.getDroppedDims();
  unsigned localDim = 0;
  for (auto [sourceDim, stride] : llvm::enumerate(strides)) {
    if (droppedDims[sourceDim])
      continue;
    auto coefficient = llvm::checkedMul(stride, slicingStrides[sourceDim]);
    if (!coefficient)
      return failure();
    Value index = indices[localDim++];
    if (auto constant = getConstantIntValue(index)) {
      if (failed(addScaledOffset(addr.constBits, *constant, *coefficient)))
        return failure();
      continue;
    }
    if (failed(addAddressTerm(addr, index, *coefficient)))
      return failure();
  }
  return addr;
}

/// Dispatches address analysis after checking the accessed memref shape.
/// Larger direct roots require singleton semantics established by the caller.
static FailureOr<AffineBitAddress>
tryGetSingletonI1Address(Value base, ValueRange indices,
                         bool allowDirectStore = false) {
  auto ty = dyn_cast<MemRefType>(base.getType());
  if (!ty || !ty.hasStaticShape() || !ty.getElementType().isInteger(1) ||
      indices.size() != static_cast<size_t>(ty.getRank()))
    return failure();
  if (auto subView = base.getDefiningOp<memref::SubViewOp>()) {
    if (ty.getNumElements() != 1)
      return failure();
    return tryGetSubviewI1Address(subView, indices);
  }
  if (!allowDirectStore && ty.getNumElements() != 1)
    return failure();
  return tryGetDirectI1Address(base, indices);
}

/// Only NORM_B8 stores with a known single active lane may use a larger root.
static FailureOr<AffineBitAddress>
tryGetSingletonI1StoreAddress(hivmave::VFMaskedStoreOp store) {
  bool singleton = store.getPattern() == StoreDist::NORM_B8 &&
                   isSingletonStoreMask(store.getMask());
  return tryGetSingletonI1Address(store.getBase(), store.getIndices(),
                                  singleton);
}

/// Describes the bit address of a singleton i1 load or store.
static FailureOr<AffineBitAddress> tryGetAccessAddress(Operation *op) {
  if (auto store = dyn_cast<hivmave::VFMaskedStoreOp>(op))
    return tryGetSingletonI1StoreAddress(store);
  if (auto load = dyn_cast<hivmave::VFLoadOp>(op))
    return tryGetSingletonI1Address(load.getBase(), load.getIndices());
  return failure();
}

/// Returns the enclosing scf.for loops of `op`, innermost first.
static SmallVector<scf::ForOp> getEnclosingForLoops(Operation *op) {
  SmallVector<scf::ForOp> loops;
  // Only directly nested loops. An intervening region - an scf.if, say - means
  // the inner loop runs conditionally, so hoisting out of the outer one would
  // make the block accesses unconditional and would thread a result through a
  // yield it does not dominate.
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    auto forOp = dyn_cast<scf::ForOp>(parent);
    if (!forOp)
      break;
    loops.push_back(forOp);
  }
  return loops;
}

/// Returns the largest induction-variable value of a constant-bounds loop.
/// Fails for unknown bounds and for loops that may run zero times, so a
/// promoted nest always executes the hoisted load and the final store.
static FailureOr<int64_t> getMaxInductionValue(scf::ForOp forOp) {
  std::optional<int64_t> lb = getConstantIntValue(forOp.getLowerBound());
  std::optional<int64_t> ub = getConstantIntValue(forOp.getUpperBound());
  std::optional<int64_t> step = getConstantIntValue(forOp.getStep());
  if (!lb || !ub || !step || *step <= 0 || *lb < 0 || *ub <= *lb)
    return failure();
  return *lb + ((*ub - *lb - 1) / *step) * *step;
}

/// Infers loop-bound ranges while accounting for possible integer overflow.
static ConstantIntRanges
inferBoundRange(Value value, DenseMap<Value, ConstantIntRanges> &cache,
                unsigned depth = 0) {
  auto found = cache.find(value);
  if (found != cache.end())
    return found->second;
  unsigned width = ConstantIntRanges::getStorageBitwidth(value.getType());
  auto range = ConstantIntRanges::maxRange(width);
  if (auto constant = getConstantIntValue(value))
    range = ConstantIntRanges::constant(APInt(width, *constant, true));
  else if (depth < 16) {
    if (auto interface =
            dyn_cast_or_null<InferIntRangeInterface>(value.getDefiningOp())) {
      SmallVector<ConstantIntRanges> operands;
      for (Value operand : interface->getOperands())
        operands.push_back(inferBoundRange(operand, cache, depth + 1));
      interface.inferResultRanges(
          operands, [&](Value result, const ConstantIntRanges &inferred) {
            if (result == value)
              range = inferred;
          });
    }
  }
  cache.try_emplace(value, range);
  return range;
}

/// Proves signed-loop nonemptiness using wraparound-aware bound intervals.
static bool isKnownNonEmptyLoop(scf::ForOp loop) {
  auto step = getConstantIntValue(loop.getStep());
  if (!step || *step <= 0 || loop->hasAttr("unsignedCmp"))
    return false;
  DenseMap<Value, ConstantIntRanges> ranges;
  auto lb = inferBoundRange(loop.getLowerBound(), ranges);
  auto ub = inferBoundRange(loop.getUpperBound(), ranges);
  return lb.smax().slt(ub.smin());
}

struct RootStorageBounds {
  int64_t offset;
  int64_t end;
};

static FailureOr<RootStorageBounds> getRootStorageBounds(Value root) {
  auto rootTy = cast<MemRefType>(root.getType());
  auto layout = getStaticStridesAndOffset(rootTy);
  if (failed(layout))
    return failure();
  int64_t span = 1;
  for (auto [size, stride] : llvm::zip(rootTy.getShape(), layout->first)) {
    auto extent = llvm::checkedSub(size, int64_t{1});
    if (!extent || failed(addScaledOffset(span, *extent, stride)))
      return failure();
  }
  auto end = llvm::checkedAdd(layout->second, span);
  if (!end)
    return failure();
  return RootStorageBounds{layout->second, *end};
}

/// Proves that `addr` names one fixed predicate block throughout the innermost
/// `depth` loops of `loops`, i.e. that `bitAddress = VL * B + lane` with `B`
/// invariant and `0 <= lane < VL` over the whole iteration domain.
///
/// Contributions from the promoted loops form the lane and must stay inside one
/// block. Contributions from outside form `B`; they may select a different
/// block per outer iteration, but only in whole blocks, so they cannot move the
/// boundary underneath the lane.
static bool isBlockInvariantAtDepth(const AffineBitAddress &addr,
                                    ArrayRef<scf::ForOp> loops, unsigned depth,
                                    const RootStorageBounds &rootBounds) {
  DenseMap<Value, scf::ForOp> promotedIvs;
  for (scf::ForOp forOp : loops.take_front(depth)) {
    if (!isKnownNonEmptyLoop(forOp))
      return false;
    promotedIvs[forOp.getInductionVar()] = forOp;
  }

  if (addr.constBits < 0)
    return false;
  int64_t maxLaneBits = addr.constBits % util::VL;
  for (auto [iv, coeff] : addr.ivTerms) {
    auto it = promotedIvs.find(iv);
    if (it == promotedIvs.end()) {
      // Invariant inside the promoted loops; must not move the block.
      if (coeff % util::VL != 0)
        return false;
      continue;
    }
    if (coeff < 0)
      return false;
    if (coeff == 0)
      continue;
    auto maxIv = getMaxInductionValue(it->second);
    if (failed(maxIv))
      return false;
    if (failed(addScaledOffset(maxLaneBits, *maxIv, coeff)))
      return false;
  }
  if (maxLaneBits >= util::VL)
    return false;

  // Require the complete block to fit in the proven root storage span.
  int64_t firstBlock = addr.constBits / util::VL * util::VL;
  int64_t lastBlock = firstBlock;
  for (auto [iv, coeff] : addr.ivTerms) {
    if (promotedIvs.contains(iv))
      continue;
    auto arg = dyn_cast<BlockArgument>(iv);
    auto loop = arg ? dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp())
                    : scf::ForOp();
    if (!loop || loop.getInductionVar() != iv || coeff < 0 ||
        failed(getMaxInductionValue(loop)))
      return false;
    if (failed(addScaledOffset(
            firstBlock, *getConstantIntValue(loop.getLowerBound()), coeff)) ||
        failed(addScaledOffset(lastBlock, *getMaxInductionValue(loop), coeff)))
      return false;
  }
  auto blockEnd = llvm::checkedAdd(lastBlock, int64_t{util::VL});
  if (!blockEnd || firstBlock < rootBounds.offset || *blockEnd > rootBounds.end)
    return false;

  return true;
}

/// Returns how many of the innermost enclosing loops can carry the predicate
/// block of `addr` in a register, counting outward from `loops.front()`.
static unsigned getPromotableLoopDepth(const AffineBitAddress &addr,
                                       ArrayRef<scf::ForOp> loops,
                                       const RootStorageBounds &rootBounds) {
  for (unsigned depth = loops.size(); depth > 0; --depth)
    if (isBlockInvariantAtDepth(addr, loops, depth, rootBounds))
      return depth;
  return 0;
}

/// Splits `addr` into the part that selects the block (invariant inside the
/// promoted loops) and the part that selects the lane inside it.
static void
splitBlockAndLaneTerms(const AffineBitAddress &addr,
                       const DenseSet<Value> &promotedIvs,
                       SmallVectorImpl<std::pair<Value, int64_t>> &blockTerms,
                       SmallVectorImpl<std::pair<Value, int64_t>> &laneTerms) {
  for (auto [iv, coeff] : addr.ivTerms) {
    if (promotedIvs.contains(iv))
      laneTerms.emplace_back(iv, coeff);
    else
      blockTerms.emplace_back(iv, coeff);
  }
}

/// Materializes `constPart + sum(coeff * iv)`, each term divided by `divisor`.
/// Every coefficient must be an exact multiple of `divisor`.
static Value buildTermSum(OpBuilder &builder, Location loc, int64_t constPart,
                          ArrayRef<std::pair<Value, int64_t>> terms,
                          int64_t divisor) {
  Value sum = builder.create<arith::ConstantIndexOp>(loc, constPart / divisor);
  for (auto [iv, coeff] : terms) {
    Value scale = builder.create<arith::ConstantIndexOp>(loc, coeff / divisor);
    Value term = builder.createOrFold<arith::MulIOp>(loc, iv, scale);
    sum = builder.createOrFold<arith::AddIOp>(loc, sum, term);
  }
  return sum;
}

/// True when `op` may touch storage aliasing `root`, ignoring `allowed`.
///
/// While a block is promoted its copy in memory is stale, so an unmatched read
/// is as harmful as an unmatched write, and a wider view of the same storage
/// observes the same bits. Every memref the operation touches must therefore be
/// proven disjoint, whatever its element type. Anything whose effects cannot be
/// enumerated - a call, a synchronisation op, a lifetime change - blocks
/// promotion outright, since it may observe or order the stale copy.
static bool
mayInterfereWithBlock(Operation *op, Value root,
                      const DenseSet<Operation *> &allowed,
                      mlir::utils::HIVMAliasAnalysis &aliasAnalysis) {
  if (allowed.contains(op) || isMemoryEffectFree(op))
    return false;
  // Loops and other region holders carry their bodies' effects. Walking covers
  // those bodies, so judging the container on its own operands would reject
  // every nest.
  if (op->hasTrait<OpTrait::HasRecursiveMemoryEffects>())
    return false;
  // Effects we cannot enumerate cannot be shown disjoint.
  if (!isa<MemoryEffectOpInterface>(op))
    return true;

  bool touchesMemref = false;
  for (Value operand : op->getOperands()) {
    if (isa<UnrankedMemRefType>(operand.getType()))
      return true;
    if (!isa<MemRefType>(operand.getType()))
      continue;
    touchesMemref = true;
    if (aliasAnalysis.alias(root, operand, op) != AliasResult::NoAlias)
      return true;
  }
  // Side effects not attributable to any memref operand.
  return !touchesMemref;
}

/// Promotes one loop-invariant predicate block into a loop-carried register:
/// one block load before the promoted nest, PSEL updates inside it, and one
/// block store after it.
static LogicalResult promoteBlockInLoopNest(
    IRRewriter &rewriter, ArrayRef<scf::ForOp> loops, unsigned depth,
    ArrayRef<Operation *> accesses, const AffineBitAddress &blockAddr,
    const DenseSet<Value> &promotedIvs, scf::ForOp &promotedOuterLoop) {
  scf::ForOp outermost = loops[depth - 1];
  Location loc = outermost.getLoc();
  VectorType pregTy = VectorType::get({util::VL}, rewriter.getI1Type());

  SmallVector<std::pair<Value, int64_t>> blockTerms, unusedLaneTerms;
  splitBlockAndLaneTerms(blockAddr, promotedIvs, blockTerms, unusedLaneTerms);

  // Prepare addresses before mutation; loop replacement only remaps their IVs.
  SmallVector<AffineBitAddress> accessAddresses;
  for (Operation *access : accesses) {
    auto addr = tryGetAccessAddress(access);
    if (failed(addr))
      return failure();
    accessAddresses.push_back(*addr);
  }

  // Load the block once, immediately before the promoted nest.
  rewriter.setInsertionPoint(outermost);
  FailureOr<Value> linearView =
      buildRawLinearI1View(rewriter, loc, blockAddr.rootMemref, std::nullopt,
                           /*useStorageOrigin=*/true);
  if (failed(linearView))
    return failure();
  // A6 uses bit indices; legacy targets use byte offsets. Block alignment
  // makes conversion exact without emitting a division operation.
  Value baseIndex = buildTermSum(
      rewriter, loc, blockAddr.constBits / util::VL * util::VL, blockTerms,
      hacc::utils::isAscend960(outermost->getParentOfType<ModuleOp>())
          ? 1
          : util::BITS_PER_BYTE);
  Value allMask = rewriter.create<hivmave::VFPgeOp>(
      loc, pregTy, PgePatternAttr::get(rewriter.getContext(), PgePattern::ALL));
  auto blockLoad = rewriter.create<hivmave::VFLoadOp>(loc, pregTy, *linearView,
                                                      ValueRange{baseIndex});
  blockLoad->setAttr(i1ProcessedAttr, rewriter.getUnitAttr());

  // Thread the block through every promoted loop, outermost first. The yielded
  // value is a placeholder until the body has been rewritten below.
  Value init = blockLoad->getResult(0);
  SmallVector<scf::ForOp> newLoops(depth);
  for (int level = static_cast<int>(depth) - 1; level >= 0; --level) {
    NewYieldValuesFn keepCarried = [](OpBuilder &, Location,
                                      ArrayRef<BlockArgument> newBBArgs) {
      return SmallVector<Value>{newBBArgs.front()};
    };
    scf::ForOp loopToReplace = loops[level];
    Value oldIv = loopToReplace.getInductionVar();
    FailureOr<LoopLikeOpInterface> replaced =
        loopToReplace.replaceWithAdditionalYields(
            rewriter, init, /*replaceInitOperandUsesInLoop=*/false,
            keepCarried);
    // scf.for's implementation always succeeds. Do not treat a violated
    // contract as a rejected candidate after mutation has started.
    if (failed(replaced))
      llvm::report_fatal_error(
          "scf.for block-state threading unexpectedly failed");
    auto newFor = cast<scf::ForOp>(replaced->getOperation());
    for (AffineBitAddress &addr : accessAddresses)
      for (auto &term : addr.ivTerms)
        if (term.first == oldIv)
          term.first = newFor.getInductionVar();
    newLoops[level] = newFor;
    init = newFor.getRegionIterArgs().back();
  }
  promotedOuterLoop = newLoops[depth - 1];

  // Rewrite the body in program order so each access sees the current block.
  // Prepared addresses now refer to the replacement loops' induction variables.
  DenseSet<Value> newPromotedIvs;
  for (scf::ForOp forOp : newLoops)
    newPromotedIvs.insert(forOp.getInductionVar());

  Value running = newLoops[0].getRegionIterArgs().back();
  for (auto [access, movedAddr] : llvm::zip(accesses, accessAddresses)) {
    SmallVector<std::pair<Value, int64_t>> unusedBlockTerms, laneTerms;
    splitBlockAndLaneTerms(movedAddr, newPromotedIvs, unusedBlockTerms,
                           laneTerms);
    rewriter.setInsertionPoint(access);
    Location accessLoc = access->getLoc();
    // The lane offset is a bit position, not a byte offset.
    Value laneOffset = buildTermSum(rewriter, accessLoc,
                                    movedAddr.constBits % util::VL, laneTerms,
                                    /*divisor=*/1);

    if (auto store = dyn_cast<hivmave::VFMaskedStoreOp>(access)) {
      running = buildPredicateBlockUpdate(rewriter, accessLoc, running,
                                          store.getVal(), laneOffset, allMask);
      rewriter.eraseOp(store);
      continue;
    }

    // A readback needs the selected bit in its original shape and predicate
    // layout, which is what convertI1ToPreg() produces; the running block on
    // its own is not a substitute.
    auto load = cast<hivmave::VFLoadOp>(access);
    Value newPreg = convertI1ToPreg(load.getVectorType(), running, laneOffset,
                                    rewriter, accessLoc);
    rewriter.replaceAllUsesWith(load.getResult(0), newPreg);
    rewriter.eraseOp(load);
  }

  // Yield the updated block out of every promoted loop.
  auto innerYield = cast<scf::YieldOp>(newLoops[0].getBody()->getTerminator());
  innerYield->setOperand(innerYield->getNumOperands() - 1, running);
  for (unsigned level = 0; level + 1 < depth; ++level) {
    auto yield =
        cast<scf::YieldOp>(newLoops[level + 1].getBody()->getTerminator());
    yield->setOperand(yield->getNumOperands() - 1,
                      newLoops[level]->getResults().back());
  }

  // Commit the block once, right after the promoted nest.
  rewriter.setInsertionPointAfter(promotedOuterLoop);
  auto blockStore = rewriter.create<hivmave::VFMaskedStoreOp>(
      loc, hivmave::StoreDist::NORM_B8, *linearView, ValueRange{baseIndex},
      allMask, promotedOuterLoop->getResults().back());
  blockStore->setAttr(i1ProcessedAttr, rewriter.getUnitAttr());
  return success();
}

/// Keeps a single predicate block in a register across a loop nest instead of
/// reloading and restoring it on every iteration.
///
/// Runs before the per-store expansion patterns, while bit addresses are still
/// plain affine arithmetic. A separate traversal groups accesses across a loop
/// nest and promotes at most one block per nest before per-access rewrites.
static void promoteLoopInvariantI1Blocks(func::FuncOp funcOp) {
  IRRewriter rewriter(funcOp.getContext());
  mlir::utils::HIVMAliasAnalysis aliasAnalysis(funcOp);

  // Collect first: promotion replaces loop operations, so walking and mutating
  // at the same time is not safe.
  SmallVector<hivmave::VFMaskedStoreOp> candidates;
  funcOp.walk([&](hivmave::VFMaskedStoreOp store) {
    if (store->hasAttr(UnalignedAttr::name) && !store->hasAttr(i1ProcessedAttr))
      candidates.push_back(store);
  });

  DenseSet<Operation *> consumed;
  DenseSet<Operation *> promotedLoops;
  for (hivmave::VFMaskedStoreOp store : candidates) {
    if (consumed.contains(store.getOperation()))
      continue;
    VectorType valueTy = store.getVectorType();
    if (!valueTy.getElementType().isInteger(1) || valueTy.getRank() != 1 ||
        !isSingletonStoreMask(store.getMask()))
      continue;

    FailureOr<AffineBitAddress> storeAddr =
        tryGetSingletonI1StoreAddress(store);
    if (failed(storeAddr))
      continue;

    SmallVector<scf::ForOp> loops = getEnclosingForLoops(store);
    if (loops.empty())
      continue;
    // shortcut: one promoted block per nest. This bounds the extra state each
    // nest carries; it is a scope restriction, not a register-pressure policy.
    if (llvm::any_of(loops, [&](scf::ForOp forOp) {
          return promotedLoops.contains(forOp.getOperation());
        }))
      continue;

    auto rootBounds = getRootStorageBounds(storeAddr->rootMemref);
    if (failed(rootBounds))
      continue;
    unsigned depth = getPromotableLoopDepth(*storeAddr, loops, *rootBounds);
    if (depth == 0)
      continue;

    DenseSet<Value> promotedIvs;
    for (scf::ForOp forOp : ArrayRef<scf::ForOp>(loops).take_front(depth))
      promotedIvs.insert(forOp.getInductionVar());

    SmallVector<std::pair<Value, int64_t>> blockTerms, laneTerms;
    splitBlockAndLaneTerms(*storeAddr, promotedIvs, blockTerms, laneTerms);

    // Same block means same root, same block-selecting terms, and a lane that
    // provably stays inside that block. Comparing only the block terms is not
    // enough: buffer[0, i] and buffer[i, 0] both have no block term, yet the
    // second advances a whole block per iteration.
    auto sameBlock = [&](const AffineBitAddress &addr) {
      if (addr.rootMemref != storeAddr->rootMemref ||
          addr.constBits / util::VL != storeAddr->constBits / util::VL)
        return false;
      if (!isBlockInvariantAtDepth(addr, loops, depth, *rootBounds))
        return false;
      SmallVector<std::pair<Value, int64_t>> lhsBlock, lhsLane;
      splitBlockAndLaneTerms(addr, promotedIvs, lhsBlock, lhsLane);
      return lhsBlock.size() == blockTerms.size() &&
             llvm::all_of(lhsBlock, [&](const auto &term) {
               return llvm::is_contained(blockTerms, term);
             });
    };

    // Collect the accesses to promote, in program order.
    SmallVector<Operation *> accesses;
    DenseSet<Operation *> allowed;
    for (Operation &op : loops[0].getBody()->without_terminator()) {
      FailureOr<AffineBitAddress> addr = failure();
      if (auto candidate = dyn_cast<hivmave::VFMaskedStoreOp>(&op)) {
        if (candidate->hasAttr(i1ProcessedAttr) ||
            !isSingletonStoreMask(candidate.getMask()))
          continue;
        addr = tryGetSingletonI1StoreAddress(candidate);
      } else if (auto candidate = dyn_cast<hivmave::VFLoadOp>(&op)) {
        if (candidate->hasAttr(i1ProcessedAttr) ||
            candidate.getNumResults() != 1 ||
            !candidate.getVectorType().getElementType().isInteger(1))
          continue;
        addr = tryGetSingletonI1Address(candidate.getBase(),
                                        candidate.getIndices());
      } else {
        continue;
      }
      if (failed(addr) || !sameBlock(*addr))
        continue;
      accesses.push_back(&op);
      allowed.insert(&op);
    }
    if (accesses.empty())
      continue;

    // Nothing else in the promoted nest may touch the block.
    bool interference = false;
    loops[depth - 1].walk([&](Operation *op) {
      if (interference || op == loops[depth - 1].getOperation())
        return;
      if (mayInterfereWithBlock(op, storeAddr->rootMemref, allowed,
                                aliasAnalysis))
        interference = true;
    });
    if (interference)
      continue;

    // The hoisted load computes the block address before the promoted nest;
    // the final store reuses it after the nest. The root and every
    // block-selecting term must therefore be available before the nest.
    scf::ForOp outermost = loops[depth - 1];
    auto availableBeforeNest = [&](Value value) {
      return !outermost->isAncestor(value.getParentRegion()->getParentOp());
    };
    if (!availableBeforeNest(storeAddr->rootMemref) ||
        !llvm::all_of(blockTerms, [&](const std::pair<Value, int64_t> &term) {
          return availableBeforeNest(term.first);
        }))
      continue;

    scf::ForOp promotedOuterLoop;
    if (failed(promoteBlockInLoopNest(rewriter, loops, depth, accesses,
                                      *storeAddr, promotedIvs,
                                      promotedOuterLoop)))
      continue;

    promotedLoops.insert(promotedOuterLoop.getOperation());
    for (Operation *access : accesses)
      consumed.insert(access);
  }
}

namespace {
struct PromoteI1BlocksPass
    : public impl::PromoteI1BlocksBase<PromoteI1BlocksPass> {
  using Base::Base;
  void runOnOperation() override {
    promoteLoopInvariantI1Blocks(getOperation());
  }
};
} // namespace

std::unique_ptr<Pass> mlir::hivmave::createPromoteI1BlocksPass() {
  return std::make_unique<PromoteI1BlocksPass>();
}
