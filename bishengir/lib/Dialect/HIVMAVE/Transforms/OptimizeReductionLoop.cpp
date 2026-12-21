//===--------------------- OptimizeReductionLoop.cpp ----------------------===//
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
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/MapVector.h"

#define DEBUG_TYPE "optimize-reduction-loop"
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")

namespace mlir {
#define GEN_PASS_DEF_OPTIMIZEREDUCTIONLOOPHIVMAVE
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivmave;

constexpr auto REDUCTION_LOOP_ATTR = "reductionLoop";
constexpr auto REDUCTION_OP_ATTR = "reductionOp";

namespace {

// Trace supported views to their source buffers. This check only compares
// pointer_cast base addresses; it does not account for view offsets or extents.
// Unsupported view operations remain unknown.
static Value getBufferRoot(Value value) {
  while (Operation *op = value.getDefiningOp()) {
    if (auto subview = dyn_cast<memref::SubViewOp>(op))
      value = subview.getSource();
    else if (auto cast = dyn_cast<memref::CastOp>(op))
      value = cast.getSource();
    else if (auto collapse = dyn_cast<memref::CollapseShapeOp>(op))
      value = collapse.getSrc();
    else if (auto expand = dyn_cast<memref::ExpandShapeOp>(op))
      value = expand.getSrc();
    else if (auto bitcast = dyn_cast<hivm::BitcastOp>(op)) {
      if (!isa<MemRefType>(bitcast.getSrc().getType()))
        break;
      value = bitcast.getSrc();
    } else
      break;
  }
  return value;
}

static bool haveDisjointAddressSpaces(Value lhs, Value rhs) {
  auto lhsType = cast<MemRefType>(lhs.getType());
  auto rhsType = cast<MemRefType>(rhs.getType());
  auto lhsSpace =
      dyn_cast_or_null<hivm::AddressSpaceAttr>(lhsType.getMemorySpace());
  auto rhsSpace =
      dyn_cast_or_null<hivm::AddressSpaceAttr>(rhsType.getMemorySpace());
  return lhsSpace && rhsSpace && lhsSpace != rhsSpace;
}

// Check address equality only, not overlap of the described memory ranges.
// Different casts can reuse the same address despite having different types.
static bool haveDifferentBaseAddresses(Value lhs, Value rhs) {
  if (haveDisjointAddressSpaces(lhs, rhs))
    return true;
  auto lhsCast = lhs.getDefiningOp<hivm::PointerCastOp>();
  auto rhsCast = rhs.getDefiningOp<hivm::PointerCastOp>();
  if (!lhsCast || !rhsCast)
    return false;
  // Check every multi-buffer address, not only the first or matching slots.
  for (Value lhsAddress : lhsCast.getAddrs()) {
    auto lhsConstant = getConstantIntValue(lhsAddress);
    for (Value rhsAddress : rhsCast.getAddrs()) {
      auto rhsConstant = getConstantIntValue(rhsAddress);
      if (lhsAddress == rhsAddress || !lhsConstant || !rhsConstant ||
          *lhsConstant == *rhsConstant)
        return false;
    }
  }
  return true;
}

// Compare actual arguments within the kernel. Only views and selects are
// followed; kernel arguments and other unknown sources remain conservative.
static bool mayShareBaseAddressInCaller(Value lhs, Value rhs) {
  lhs = getBufferRoot(lhs);
  rhs = getBufferRoot(rhs);
  if (lhs == rhs)
    return true;
  if (haveDifferentBaseAddresses(lhs, rhs))
    return false;
  // Multi-buffer lowering turns the address list into selects before this
  // pass. Their results are fixed for one VF invocation, so a shared condition
  // selects only true/true or false/false, never a cross-branch pair.
  auto lhsSelect = lhs.getDefiningOp<arith::SelectOp>();
  auto rhsSelect = rhs.getDefiningOp<arith::SelectOp>();
  if (lhsSelect && rhsSelect &&
      lhsSelect.getCondition() == rhsSelect.getCondition())
    return mayShareBaseAddressInCaller(lhsSelect.getTrueValue(),
                                       rhsSelect.getTrueValue()) ||
           mayShareBaseAddressInCaller(lhsSelect.getFalseValue(),
                                       rhsSelect.getFalseValue());
  if (lhsSelect)
    return mayShareBaseAddressInCaller(lhsSelect.getTrueValue(), rhs) ||
           mayShareBaseAddressInCaller(lhsSelect.getFalseValue(), rhs);
  if (rhsSelect)
    return mayShareBaseAddressInCaller(lhs, rhsSelect.getTrueValue()) ||
           mayShareBaseAddressInCaller(lhs, rhsSelect.getFalseValue());
  return true;
}

// An outlined VF is called directly by one kernel, possibly at multiple sites.
static SmallVector<func::CallOp> getVFCallSites(func::FuncOp func,
                                                ModuleOp module) {
  auto uses = SymbolTable::getSymbolUses(func, module);
  if (!uses)
    return {};
  SmallVector<func::CallOp> calls;
  [[maybe_unused]] func::FuncOp caller;
  for (const SymbolTable::SymbolUse &use : *uses) {
    auto call = cast<func::CallOp>(use.getUser());
    assert(SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
               call, call.getCalleeAttr()) == func &&
           "expected a direct call to the VF");
    auto parent = call->getParentOfType<func::FuncOp>();
    assert(parent && parent != func &&
           !parent->hasAttr("hivm.vector_function") &&
           "expected the VF to be called directly from a kernel");
    assert((!caller || caller == parent) &&
           "expected all VF call sites to belong to one caller function");
    caller = parent;
    calls.push_back(call);
  }
  return calls;
}

// Compute before rewriting any functions: greedy rewriting may replace call
// sites and their operands. Function arguments remain stable during this pass.
struct CallerBufferAddressInfo {
public:
  explicit CallerBufferAddressInfo(ModuleOp module) {
    module.walk([&](func::FuncOp func) {
      if (func.isExternal() || !func->hasAttr("hivm.vector_function"))
        return;
      auto calls = getVFCallSites(func, module);
      // Standalone VF test inputs can omit the caller; keep addresses unknown.
      if (calls.empty())
        return;
      for (auto [i, lhs] : llvm::enumerate(func.getArguments())) {
        if (!isa<MemRefType>(lhs.getType()))
          continue;
        for (BlockArgument rhs : func.getArguments().drop_front(i + 1)) {
          if (!isa<MemRefType>(rhs.getType()))
            continue;
          bool alias = llvm::any_of(
              calls,
              [lhsIndex = i, rhsIndex = rhs.getArgNumber()](func::CallOp call) {
                return mayShareBaseAddressInCaller(call.getOperand(lhsIndex),
                                                   call.getOperand(rhsIndex));
              });
          aliases[{lhs, rhs}] = alias;
          aliases[{rhs, lhs}] = alias;
        }
      }
    });
  }

  bool mayShareBaseAddress(Value lhs, Value rhs) const {
    auto it = aliases.find({lhs, rhs});
    if (it != aliases.end())
      return it->second;
    // VF-local selects may change between reordered loop iterations. Only
    // caller operands have the invocation-invariant selection used above.
    return !haveDifferentBaseAddresses(lhs, rhs);
  }

private:
  using BufferPair = std::pair<Value, Value>;
  DenseMap<BufferPair, bool> aliases;
};

// Reject conflicts between buffers with different element types whose base
// addresses may have been reused by memory planning. Same-element-type aliases
// retain the existing split behavior. This is not a general loop-carried
// dependence or reduction-use analysis.
static bool
hasConflictingBufferAddresses(scf::ForOp loop,
                              const CallerBufferAddressInfo &aliases) {
  llvm::MapVector<Value, bool> buffers;
  for (Operation &op : loop.getBody()->without_terminator()) {
    auto effects = getEffectsRecursively(&op);
    if (!effects)
      return true;
    for (const auto &effect : *effects) {
      if (!isa<MemoryEffects::Read, MemoryEffects::Write>(effect.getEffect()))
        return true;
      Value value = effect.getValue();
      if (!value || !isa<MemRefType>(value.getType()) ||
          effect.getResource() != SideEffects::DefaultResource::get())
        return true;
      buffers[getBufferRoot(value)] |=
          isa<MemoryEffects::Write>(effect.getEffect());
    }
  }
  for (auto [i, lhs] : llvm::enumerate(buffers))
    for (auto rhs : llvm::drop_begin(buffers, i + 1))
      if ((lhs.second || rhs.second) &&
          // FIXME: Replace the element-type heuristic with a PartialAlias
          // check. Allow splitting for MustAlias and NoAlias.
          cast<MemRefType>(lhs.first.getType()).getElementType() !=
              cast<MemRefType>(rhs.first.getType()).getElementType() &&
          aliases.mayShareBaseAddress(lhs.first, rhs.first))
        return true;
  return false;
}

} // namespace

/// Remove Redunant vsel in loop
/// clang-format off
/// Before transform:
/// ```mlir
/// %init = scf.for %arg1 = %c0 to %c80 step %c64
///   iter_args(%arg2 = %1) -> (vector<1xf32>) {
///   ...
///   %res_4 = ave.hir.vload <NORM> %subview_3[%c0] : ...
///   %14 = ave.hir.pge <ALL> : vector<64xi1>
///   %15 = ave.hir.vextf %res_4, <part_even>, %14 :
///     vector<64xf16>, vector<64xf32>, vector<64xi1>
///   %16 = ave.hir.vsel %13, %15, %1 :
///     vector<64xi1>, vector<64xf32>
///   %17 = ave.hir.pge <ALL> : vector<64xi1>
///   %18 = ave.hir.vadd %16, %arg5, %17 {reductionOp} :
///     vector<64xf32>, vector<64xi1>
///   ...
/// }
///
/// ```
/// After transform:
/// ```mlir
/// %init = scf.for %arg1 = %c0 to %c64 step %c64 iter_args(%arg2 = %1) ->
/// (vector<1xf32>) {
///   ...
///   %res_4 = ave.hir.vload <NORM> %subview_3[%c0] : ...
///   %14 = ave.hir.pge <ALL> : vector<64xi1>
///   %15 = ave.hir.vextf %res_4, <part_even>, %14 :
///     vector<64xf16>, vector<64xf32>, vector<64xi1>
///   %17 = ave.hir.pge <ALL> : vector<64xi1>
///   %18 = ave.hir.vadd %16, %arg5, %17 {reductionOp} :
///     vector<64xf32>, vector<64xi1>
///   ...
/// }
/// %subview_1 = memref.subview %arg1[%arg3, %c64] [1, %c16] [1, 1] : ...
/// %10 = ave.hir.pltm %c64, %c80 : vector<64xi1>
/// %subview_2 = memref.subview %subview_1[0, 0] [1, %c16] [1, 1] : ...
/// %res_3 = ave.hir.vload <NORM> %subview_2[%c0] : ...
/// %11 = ave.hir.pge <ALL> : vector<64xi1>
/// %12 = ave.hir.vextf %res_3, <part_even>, %11 :
///   vector<64xf16>, vector<64xf32>, vector<64xi1>
/// %13 = ave.hir.vsel %10, %12, %1 :
///   vector<64xi1>, vector<64xf32>
/// %14 = ave.hir.pge <ALL> : vector<64xi1>
/// %15 = ave.hir.vadd %13, %9, %14 {reductionOp} :
///   vector<64xf32>, vector<64xi1>
/// ```
/// clang-format on
struct RemoveRedundantVselPattern : public OpRewritePattern<scf::ForOp> {
  RemoveRedundantVselPattern(MLIRContext *context)
      : OpRewritePattern<scf::ForOp>(context) {}

  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const override {
    if (!(forOp->hasAttr(REDUCTION_LOOP_ATTR))) {
      return failure();
    }
    Operation *reductionOp = nullptr;
    for (auto &op : forOp.getBody()->getOperations()) {
      if (op.hasAttr(REDUCTION_OP_ATTR)) {
        reductionOp = &op;
      }
    }
    if (!reductionOp) {
      return failure();
    }
    Location loc = forOp.getLoc();
    Value lowerBound = forOp.getLowerBound();
    Value upperBound = forOp.getUpperBound();
    Value step = forOp.getStep();
    auto lbCst = getConstantIntValue(lowerBound);
    auto ubCst = getConstantIntValue(upperBound);
    auto stepCst = getConstantIntValue(step);
    if (!lbCst || !ubCst || !stepCst)
      return failure();
    bool hasTail = (*ubCst - *lbCst) % *stepCst != 0;
    if (!(hasTail)) {
      return failure();
    }
    // set truncated loop upperbound
    int64_t tripCount = (*ubCst - *lbCst) / *stepCst;
    int64_t newUpperBoundInt = *lbCst + (tripCount * *stepCst);
    Value newUpperBound =
        rewriter.create<arith::ConstantIndexOp>(loc, newUpperBoundInt);
    forOp.setUpperBound(newUpperBound);

    // handle tail block
    rewriter.setInsertionPointAfter(forOp);
    SmallPtrSet<Operation *, 8> tailOps;
    IRMapping mapper;
    mapper.map(forOp.getInductionVar(), newUpperBound);
    for (auto it : llvm::zip(forOp.getRegionIterArgs(), forOp.getResults())) {
      mapper.map(std::get<0>(it), std::get<1>(it));
    }
    for (auto &op : forOp.getBody()->without_terminator()) {
      Operation *clonedOp = rewriter.clone(op, mapper);
      // The new mask operation does not use the old maskOpIdx to prevent mask
      // reuse error.
      if (op.hasAttr(utils::maskOpIdx))
        clonedOp->removeAttr(utils::maskOpIdx);
      tailOps.insert(clonedOp);
    }
    auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
    SmallVector<Value> finalResults;
    for (Value result : yieldOp.getOperands()) {
      finalResults.push_back(mapper.lookup(result));
    }

    // Remove the now redundant tail select in the truncated loop. Only this
    // loop's own reduction ops qualify, that is the ops defining the yielded
    // accumulators. Tagged ops in nested regions, and the straight-line tail
    // copies another reduction loop left behind when it was truncated, still
    // process a partial block: dropping their select would feed out-of-range
    // lanes into the reduction.
    for (auto it : llvm::zip(forOp.getInitArgs(), yieldOp.getOperands())) {
      Value init = std::get<0>(it);
      Operation *accumulatorOp = std::get<1>(it).getDefiningOp();
      if (!accumulatorOp || accumulatorOp->getBlock() != forOp.getBody() ||
          !accumulatorOp->hasAttr(REDUCTION_OP_ATTR))
        continue;
      auto vselOp =
          accumulatorOp->getOperand(0).getDefiningOp<hivmave::VFSelectOp>();
      // The tail select is the one that replaces the out-of-range lanes with
      // the reduction identity, which is this accumulator's init value. A
      // select with any other false value, the NaN handling select for
      // example, carries data semantics and has to be kept.
      if (!vselOp || vselOp.getFalseValue() != init)
        continue;
      accumulatorOp->setOperand(0, vselOp.getTrueValue());
    }

    // combine results
    for (auto it : llvm::zip(forOp.getResults(), finalResults)) {
      Value forOpRes = std::get<0>(it);
      Value tailRes = std::get<1>(it);

      forOpRes.replaceUsesWithIf(tailRes, [&](OpOperand &use) {
        Operation *user = use.getOwner();
        return tailOps.find(user) == tailOps.end();
      });
    }

    return success();
  }
};

/// Fold an `affine.min` inside an scf.for into a constant (or one of its
/// operands) when the loop bounds make that value provably the minimum.
///
/// Correctness: delegated to scf::canonicalizeMinMaxOpInLoop, which builds a
/// FlatAffineValueConstraints that models the discrete IV range
/// (`iv = lb + step*q`, `iv <= lastIV`) and rewrites the min only when it can
/// *prove* one result is <= all the others. Sound for mod/floordiv; it refuses
/// when it cannot prove.
struct FoldAffineMinToStepPattern
    : public OpRewritePattern<affine::AffineMinOp> {
  using OpRewritePattern<affine::AffineMinOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(affine::AffineMinOp op,
                                PatternRewriter &rewriter) const override {
    return scf::canonicalizeMinMaxOpInLoop(rewriter, op, scf::matchForLikeLoop);
  }
};

static LogicalResult
collectReductionOps(scf::ForOp forOp, PatternRewriter &rewriter,
                    SmallVectorImpl<Operation *> &reductionOps) {
  auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  for (Value yielded : yieldOp.getOperands()) {
    Operation *reductionOp = yielded.getDefiningOp();
    // It is not always the case that all operands in yieldOp are tagged.
    // TODO: Instead of giving up on the opt, we can try split the tagged acc
    // and keep others as single running value.
    if (!reductionOp || reductionOp->getBlock() != forOp.getBody() ||
        !reductionOp->hasAttr(REDUCTION_OP_ATTR))
      return rewriter.notifyMatchFailure(
          forOp, "expected a tagged reduction for every loop result");
    reductionOps.push_back(reductionOp);
  }
  return success();
}

struct ReductionSplitBounds {
  OpFoldResult mainUpperBound;
  OpFoldResult halfSpan;
  OpFoldResult remainderLowerBound;
  bool isStatic;
  bool hasRemainder;
};

/// Compute the bounds that split a reduction loop into two interleaved halves.
/// The split loop runs over the first half, with the body cloned a second time
/// at `iv + halfSpan`.
///
///   fullCount = (ub - lb) / step
///   halfCount = fullCount / 2
///   halfSpan  = halfCount * step
///
///   [lb,                lb + halfSpan)      <- first half
///   [lb + halfSpan,     lb + 2 * halfSpan)  <- second half
///   [lb + 2 * halfSpan, ub)                 <- remainder
static ReductionSplitBounds
computeSplitBounds(scf::ForOp forOp, PatternRewriter &rewriter,
                   std::optional<int64_t> staticTripCount) {
  if (staticTripCount) {
    int64_t lowerBound = *getConstantIntValue(forOp.getLowerBound());
    int64_t step = *getConstantIntValue(forOp.getStep());
    int64_t halfCount = *staticTripCount / 2;
    int64_t offset = halfCount * step;
    bool hasRemainder = *staticTripCount % 2 != 0;
    return {rewriter.getIndexAttr(lowerBound + offset),
            rewriter.getIndexAttr(offset),
            rewriter.getIndexAttr(lowerBound + 2 * offset),
            /*isStatic=*/true, hasRemainder};
  }

  Location loc = forOp.getLoc();
  Value lowerBound = forOp.getLowerBound();
  Value upperBound = forOp.getUpperBound();
  Value step = forOp.getStep();
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value two = rewriter.create<arith::ConstantIndexOp>(loc, 2);
  Value nonEmpty = rewriter.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::sgt, upperBound, lowerBound);
  Value distance = rewriter.create<arith::SubIOp>(loc, upperBound, lowerBound);
  distance = rewriter.create<arith::SelectOp>(loc, nonEmpty, distance, zero);
  Value fullCount = rewriter.create<arith::DivUIOp>(loc, distance, step);
  Value halfCount = rewriter.create<arith::DivUIOp>(loc, fullCount, two);
  Value offset = rewriter.create<arith::MulIOp>(loc, halfCount, step);
  Value mainUpperBound =
      rewriter.create<arith::AddIOp>(loc, lowerBound, offset);
  Value remainderLowerBound =
      rewriter.create<arith::AddIOp>(loc, mainUpperBound, offset);

  return {mainUpperBound, offset, remainderLowerBound, /*isStatic=*/false,
          /*hasRemainder=*/true};
}

static SmallVector<Value> cloneReductionBody(scf::ForOp forOp,
                                             Value inductionVar,
                                             ValueRange accumulators,
                                             PatternRewriter &rewriter) {
  IRMapping mapper;
  mapper.map(forOp.getInductionVar(), inductionVar);
  mapper.map(forOp.getRegionIterArgs(), accumulators);
  for (Operation &op : forOp.getBody()->without_terminator())
    rewriter.clone(op, mapper);

  SmallVector<Value> yieldValues;
  for (Value operand : forOp.getBody()->getTerminator()->getOperands())
    yieldValues.push_back(mapper.lookup(operand));
  return yieldValues;
}

static void combineLoopResults(scf::ForOp oldForOp, scf::ForOp &newForOp,
                               PatternRewriter &rewriter, Location loc,
                               ArrayRef<Operation *> reductionOps,
                               SmallVector<Value> &finalCombinedValues) {
  for (unsigned k = 0; k < oldForOp.getRegionIterArgs().size(); ++k) {
    Operation *reductionOp = reductionOps[k];
    llvm::StringRef opName = reductionOp->getName().getStringRef();
    Value resLow = newForOp.getResult(2 * k);
    Value resHigh = newForOp.getResult(2 * k + 1);
    SmallVector<Value, 4> newOperands;
    newOperands.push_back(resLow);
    newOperands.push_back(resHigh);
    IRMapping operandMapper;
    for (unsigned i = 2; i < reductionOp->getNumOperands(); ++i) {
      Value opd = reductionOp->getOperand(i);
      if (oldForOp.getRegion().isAncestor(opd.getParentRegion())) {
        Operation *defOp = opd.getDefiningOp();
        if (defOp) {
          Operation *clonedOp = rewriter.clone(*defOp, operandMapper);
          newOperands.push_back(clonedOp->getResult(0));
        }
      } else {
        newOperands.push_back(opd);
      }
    }
    OperationState state(loc, opName);
    state.addOperands(newOperands);
    state.addTypes(resLow.getType());
    Operation *combineOp = rewriter.create(state);
    auto combined = combineOp->getResult(0);
    finalCombinedValues.push_back(combined);
  }
}

/// Split reductionLoop
/// clang-format off
/// redcutionLoop Before transform:
/// ```mlir
/// %init = scf.for %arg1 = %c0 to %c768 step %c64 iter_args(%arg2 = %1) ->
/// (vector<1xf32>) {
///   ...
///   %res = ave.hir.vadd %17, %18, %19 {reductionOp} : vector<64xf32>,
///   vector<64xi1>
///   ...
///   scf.yield %23 : vector<1xf32>
/// } {reductionLoop}
///
/// ```
/// redcutionLoop After transform:
/// ```mlir
/// %init1, %init2 = scf.for %arg1 = %c0 to %c384 step %c64 iter_args(%arg2 =
/// %1, %arg3 = %2) -> (vector<1xf32>) {
///   ...
///   %res1 = ave.hir.vadd %17, %18, %19 {reductionOp} : vector<64xf32>,
///   vector<64xi1>
///   ...
///   %res2 = ave.hir.vadd %25, %26, %27 {reductionOp} : vector<64xf32>,
///   vector<64xi1>
///   ...
///   scf.yield %23, %31 : vector<1xf32>, vector<1xf32>
/// } {reductionLoop}
/// %res = ave.hir.vadd %init1, %init2, %mask : vector<1xf32>, vector<1xi1>
/// ```
/// clang-format on
struct ReduceSplitPattern : public OpRewritePattern<scf::ForOp> {
  static constexpr auto SPLIT_DEPTH_ATTR = "splitDepth";

  int maxSplitThreshold;
  const CallerBufferAddressInfo &aliases;

  ReduceSplitPattern(MLIRContext *context, int maxSplit,
                     const CallerBufferAddressInfo &aliases)
      : OpRewritePattern<scf::ForOp>(context), maxSplitThreshold(maxSplit),
        aliases(aliases) {}

  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const override {
    if (!(forOp->hasAttr(REDUCTION_LOOP_ATTR))) {
      return failure();
    }
    int currentDepth = 0;
    if (auto attr = forOp->getAttrOfType<IntegerAttr>(SPLIT_DEPTH_ATTR)) {
      currentDepth = attr.getInt();
    }
    if (currentDepth >= maxSplitThreshold)
      return failure();
    if (hasConflictingBufferAddresses(forOp, aliases))
      return rewriter.notifyMatchFailure(forOp,
                                         "potentially identical caller buffer "
                                         "addresses have memory conflicts");

    Location loc = forOp.getLoc();
    Value lowerBound = forOp.getLowerBound();
    Value upperBound = forOp.getUpperBound();
    Value step = forOp.getStep();
    auto lbCst = getConstantIntValue(lowerBound);
    auto ubCst = getConstantIntValue(upperBound);
    auto stepCst = getConstantIntValue(step);
    bool allBoundsConstant = lbCst && ubCst && stepCst;
    std::optional<int64_t> staticTripCount;
    if (allBoundsConstant) {
      staticTripCount = (*ubCst - *lbCst) / *stepCst;
      // no need to reduce if trip count < 4
      if (*staticTripCount < 4)
        return failure();
    } else if (!stepCst) {
      return rewriter.notifyMatchFailure(forOp, "expected a constant step");
    }

    // In reductionLoop with no inits case, exists ub vl/st ops. Thus, split
    // loops can not be executed in parallel, so no need to split.
    ValueRange currentInits = forOp.getInitArgs();
    if (currentInits.empty())
      return failure();

    SmallVector<Operation *, 4> reductionOps;
    if (failed(collectReductionOps(forOp, rewriter, reductionOps)))
      return failure();

    auto bounds = computeSplitBounds(forOp, rewriter, staticTripCount);

    // create new forOp
    SmallVector<Value, 4> newInits;
    for (Value init : currentInits) {
      newInits.push_back(init);
      newInits.push_back(init);
    }

    Value mainUpperBound =
        getValueOrCreateConstantIndexOp(rewriter, loc, bounds.mainUpperBound);
    auto newForOp = rewriter.create<scf::ForOp>(loc, lowerBound, mainUpperBound,
                                                step, newInits);
    newForOp->setAttr(SPLIT_DEPTH_ATTR,
                      rewriter.getI64IntegerAttr(currentDepth + 1));
    newForOp->setAttr(REDUCTION_LOOP_ATTR, rewriter.getUnitAttr());
    rewriter.setInsertionPointToStart(newForOp.getBody());

    Value offset =
        getValueOrCreateConstantIndexOp(rewriter, loc, bounds.halfSpan);
    Value iv = newForOp.getInductionVar();
    Value secondIV = rewriter.create<arith::AddIOp>(loc, iv, offset);
    SmallVector<Value> firstAccumulators;
    SmallVector<Value> secondAccumulators;
    ValueRange regionArgs = newForOp.getRegionIterArgs();
    for (unsigned k = 0; k < forOp.getNumRegionIterArgs(); ++k) {
      firstAccumulators.push_back(regionArgs[2 * k]);
      secondAccumulators.push_back(regionArgs[2 * k + 1]);
    }
    SmallVector<Value> firstResults =
        cloneReductionBody(forOp, iv, firstAccumulators, rewriter);
    SmallVector<Value> secondResults =
        cloneReductionBody(forOp, secondIV, secondAccumulators, rewriter);
    SmallVector<Value, 4> yieldValues;
    for (auto [first, second] : llvm::zip(firstResults, secondResults)) {
      yieldValues.push_back(first);
      yieldValues.push_back(second);
    }
    rewriter.create<scf::YieldOp>(loc, yieldValues);

    // combine result
    rewriter.setInsertionPointAfter(newForOp);
    SmallVector<Value> finalCombinedValues;
    combineLoopResults(forOp, newForOp, rewriter, loc, reductionOps,
                       finalCombinedValues);

    if (bounds.hasRemainder) {
      Value remainderLowerBound = getValueOrCreateConstantIndexOp(
          rewriter, loc, bounds.remainderLowerBound);
      if (bounds.isStatic) {
        // Preserve the direct body clone for the static odd iteration.
        finalCombinedValues = cloneReductionBody(forOp, remainderLowerBound,
                                                 finalCombinedValues, rewriter);
      } else {
        // Dynamic bounds can leave an odd full block and a partial tail block.
        // Keep the original body, including its masks, for both.
        // The loop stays untagged because a reductionLoop tag with no
        // splitDepth would reset the depth and split the remainder forever.
        auto remainderLoop = rewriter.create<scf::ForOp>(
            loc, remainderLowerBound, upperBound, step, finalCombinedValues);
        rewriter.setInsertionPointToStart(remainderLoop.getBody());
        SmallVector<Value> remainderResults =
            cloneReductionBody(forOp, remainderLoop.getInductionVar(),
                               remainderLoop.getRegionIterArgs(), rewriter);
        rewriter.create<scf::YieldOp>(loc, remainderResults);
        rewriter.setInsertionPointAfter(remainderLoop);
        finalCombinedValues.assign(remainderLoop.getResults().begin(),
                                   remainderLoop.getResults().end());
      }
    }
    rewriter.replaceOp(forOp, finalCombinedValues);
    return success();
  }
};

bool isFromRegionArg(Value v, Block &regionBlock) {
  // if trivial
  for (auto arg : regionBlock.getArguments()) {
    if (v == arg) {
      return true;
    }
  }

  // find def
  if (auto defOp = v.getDefiningOp()) {
    if (defOp->getNumOperands() == 1 && defOp->getNumResults() == 1) {
      return isFromRegionArg(defOp->getOperand(0), regionBlock);
    }
  }

  return false;
}

struct EliminateReductionLoopInitPattern : public OpRewritePattern<scf::ForOp> {
  EliminateReductionLoopInitPattern(MLIRContext *context)
      : OpRewritePattern<scf::ForOp>(context) {}

  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const override {
    // stage-1: peel first iteration
    if (!forOp->hasAttr(REDUCTION_LOOP_ATTR)) {
      return failure();
    }
    // The current peeling helper executes the first iteration unconditionally.
    // A loop with dynamic bounds may be empty.
    auto lbCst = getConstantIntValue(forOp.getLowerBound());
    auto ubCst = getConstantIntValue(forOp.getUpperBound());
    auto stepCst = getConstantIntValue(forOp.getStep());
    if (!lbCst || !ubCst || !stepCst)
      return failure();
    scf::ForOp firstIteration;
    if (failed(
            scf::peelForLoopFirstIteration(rewriter, forOp, firstIteration))) {
      return failure();
    }
    forOp->removeAttr(REDUCTION_LOOP_ATTR);
    firstIteration->removeAttr(REDUCTION_LOOP_ATTR);

    // stage-2: remove the operand of which come from for-loop argument
    firstIteration.walk([&](Operation *op) {
      if (op->hasAttr(REDUCTION_OP_ATTR)) {
        Value lhs = op->getOperand(0);
        Value rhs = op->getOperand(1);
        Block &body = firstIteration.getRegion().front();
        bool isLhsFromArg = isFromRegionArg(lhs, body);
        bool isRhsFromArg = isFromRegionArg(rhs, body);
        if (!isLhsFromArg && isRhsFromArg) {
          rewriter.replaceOp(op, lhs);
        } else if (isLhsFromArg && !isRhsFromArg) {
          rewriter.replaceOp(op, rhs);
        }
      }
    });
    return success();
  }
};

namespace {
struct OptimizeReductionLoopHIVMAVEPass
    : public impl::OptimizeReductionLoopHIVMAVEBase<
          OptimizeReductionLoopHIVMAVEPass> {
  using OptimizeReductionLoopHIVMAVEBase<
      OptimizeReductionLoopHIVMAVEPass>::OptimizeReductionLoopHIVMAVEBase;

public:
  void runOnOperation() override {
    CallerBufferAddressInfo aliases(getOperation());
    RewritePatternSet patterns(&getContext());
    patterns.add<RemoveRedundantVselPattern>(patterns.getContext());
    patterns.add<FoldAffineMinToStepPattern>(patterns.getContext());
    patterns.add<ReduceSplitPattern>(patterns.getContext(), this->maxSplit,
                                     aliases);
    patterns.add<EliminateReductionLoopInitPattern>(patterns.getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<Pass> hivmave::createOptimizeReductionLoopHIVMAVEPass(
    const OptimizeReductionLoopHIVMAVEOptions &options) {
  return std::make_unique<OptimizeReductionLoopHIVMAVEPass>(options);
}
