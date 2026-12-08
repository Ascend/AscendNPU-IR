//===------------------------ EnableMultiBuffer.cpp -----------------------===//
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
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/MultiBufferLoopAdapter.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "hivm-enable-multi-buffer"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define DBGSNL() (llvm::dbgs() << "\n")

namespace mlir {
#define GEN_PASS_DEF_ENABLEMULTIBUFFER
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

//===----------------------------------------------------------------------===//
// MultiBufferHelper
//===----------------------------------------------------------------------===//

/// Index of yielded value where is alias of targetVal.
std::optional<int> getYieldValueIdx(Value targetVal, ValueRange yieldedValues) {
  auto it = std::find(yieldedValues.begin(), yieldedValues.end(), targetVal);
  if (it != yieldedValues.end()) {
    return it - yieldedValues.begin();
  }

  return std::nullopt;
}

/// The records the sync pass left on a cast: each maps a block whose uses it
/// covers to the counter those uses read.
using SlotRecords = llvm::DenseMap<std::pair<Block *, Operation *>, Value>;

/// The counter \p cast reads inside \p block, and the block that names it.
///
/// A record covers its own block and every block below it, so the innermost
/// record is the one a use belongs to.
///
/// \returns a null counter when no record keyed on \p block names \p cast.
static std::pair<Value, Block *>
coveringCounter(const SlotRecords &records, Block *block, Operation *cast) {
  for (Block *enclosing = block; enclosing;) {
    auto it = records.find({enclosing, cast});
    if (it != records.end())
      return {it->second, enclosing};
    Operation *parentOp = enclosing->getParentOp();
    enclosing = parentOp ? parentOp->getBlock() : nullptr;
  }
  return {Value(), nullptr};
}

/// Reads the records the sync pass left in \p function into \p records and
/// retires them.
///
/// A record is a mark naming an id, and the id names the counter.
/// The block the mark sits in says which uses it covers.
static LogicalResult collectSlotRecords(func::FuncOp function,
                                        SlotRecords &records) {
  llvm::DenseMap<int64_t, Value> idToCounter;
  function->walk([&](hivm::MultiBufferCounterOp counter) {
    if (auto ids =
            counter->getAttrOfType<DenseI64ArrayAttr>(kMultiBufferIdsAttr))
      for (int64_t id : ids.asArrayRef())
        idToCounter[id] = counter.getResult();
    counter->removeAttr(kMultiBufferIdsAttr);
  });

  SmallVector<Operation *> retired;
  WalkResult status =
      function->walk([&](annotation::MarkOp mark) -> WalkResult {
        auto id = mark->getAttrOfType<IntegerAttr>(kMultiBufferIdAttr);
        if (!id)
          return WalkResult::advance();
        auto it = idToCounter.find(id.getInt());
        if (it == idToCounter.end()) {
          mark.emitError() << "multi-buffer record names id " << id.getInt()
                           << ", which no multi_buffer_counter lists";
          return WalkResult::interrupt();
        }
        Operation *cast = mark.getSrc().getDefiningOp();
        if (!cast) {
          mark.emitError() << "multi-buffer record names id " << id.getInt()
                           << " on a value no op defines";
          return WalkResult::interrupt();
        }
        records.insert({{mark->getBlock(), cast}, it->second});
        retired.push_back(mark.getOperation());
        return WalkResult::advance();
      });
  for (Operation *mark : retired) {
    // The record is the id, not the op.
    // EML's own `hivm.multi_buffer` annotation can ride the same mark, and
    // `createMarkOp` re-issues it per new cast, so only an emptied mark goes.
    mark->removeAttr(kMultiBufferIdAttr);
    if (mark->getDiscardableAttrDictionary().empty())
      mark->erase();
  }
  return success(!status.wasInterrupted());
}

class MultiBufferHelper {
public:
  explicit MultiBufferHelper(hivm::PointerCastOp &ptrCastOp,
                             const SlotRecords &records)
      : ptrCastOp_(ptrCastOp), records_(records) {}

  /// Transformation to do multi-buffering/array expansion to remove
  /// dependencies on the temporary pointerCastOp between consecutive loop
  /// iterations. It returns the new pointerCastOp if the original
  /// pointerCastOp was multi-buffered and returns failure() otherwise.
  /// Example (scf.for; scf.while is analogous for the region that owns the
  /// pointer_cast — after or before — via MultiBufferLoopAdapter's anchor):
  /// ```
  /// scf.for %iv = %c0 to %c16 step %c4 {
  ///   %0 = hivm.hir.pointer_cast(addr1, addr2) [] : memref<4x128xf32>
  ///   annotation.mark %0 {hivm.multi_buffer = 2 : i32}
  ///   "some_use"(%0) : (memref<4x128xf32>) -> ()
  /// }
  /// ```
  /// into (unified alloca-based counter, see MultiBufferLoopAdapter):
  /// ```
  /// %counter = memref.alloca() : memref<1xi64>
  /// memref.store %c0_i64, %counter[%c0]
  /// %0 = hivm.hir.pointer_cast(addr1) [] : memref<4x128xf32>
  /// %1 = hivm.hir.pointer_cast(addr2) [] : memref<4x128xf32>
  /// scf.for %iv = %c0 to %c16 step %c4 {
  ///   %loaded = memref.load %counter[%c0] : memref<1xi64>
  ///   %idx    = arith.remui %loaded, %c2_i64 : i64
  ///   %cond   = arith.cmpi eq, %idx, %c1_i64 : i64
  ///   %sel    = arith.select %cond, %1, %0 : memref<4x128xf32>
  ///   "some_use"(%sel) : (memref<4x128xf32>) -> ()
  ///   %next   = arith.addi %loaded, %c1_i64 : i64
  ///   memref.store %next, %counter[%c0]
  /// }
  /// ```
  LogicalResult extMultiBuffer() {
    LLVM_DEBUG(DBGS() << "Try multi buffer: " << ptrCastOp_ << "\n");
    LLVM_DEBUG(DBGS() << "Enable multi-buffer in split buffer mode\n");

    assert(ptrCastOp_ && "ptrCastOp can't be null.");
    if (!ptrCastOp_->getParentOfType<LoopLikeOpInterface>()) {
      LLVM_DEBUG(DBGS() << " ptrCastOp has no parent loop!\n");
      return failure();
    }

    OpBuilder builder(ptrCastOp_);
    auto newPtrCastOps = createPtrCastOps(builder);
    // Multi-buffer factor = number of physical buffers (one per addr)
    const unsigned factor = newPtrCastOps.size();
    if (factor < 2) {
      LLVM_DEBUG(DBGS() << "multi-buffer factor < 2, skip\n");
      return failure();
    }
    createMarkOp(builder, newPtrCastOps);

    // One selection per counter a record names.
    // Every use the record covers reads that counter's index.
    // So uses split over several recorded blocks share one select.
    // A use no record names keeps master's anchor and the index of the loop it
    // sits in.
    // Safe because the counter sits in a block enclosing every use its record
    // covers.
    // A conflict crossing two such blocks keeps its sync at the block holding
    // both, which is stronger than either block's own sync.
    Block *legacyAnchor = getSingleConsumerBlock();
    SmallVector<Value> selectedCounters;
    SmallVector<Block *> selectedAt;
    SmallVector<SmallVector<Operation *>> grouped;
    for (Operation *user : ptrCastOp_->getUsers()) {
      // createMarkOp re-issued every mark on the new casts and erased the old
      // ones, so a mark here is neither a rotation owner nor a consumer.
      if (isa<annotation::MarkOp>(user))
        continue;
      auto [counter, namedAt] = coveringCounter(records_, user->getBlock(),
                                                ptrCastOp_.getOperation());
      Block *anchor = namedAt ? namedAt : legacyAnchor;
      auto slot = llvm::find(selectedCounters, counter);
      if (slot == selectedCounters.end()) {
        selectedCounters.push_back(counter);
        selectedAt.push_back(anchor);
        grouped.emplace_back();
        slot = std::prev(selectedCounters.end());
      }
      grouped[std::distance(selectedCounters.begin(), slot)].push_back(user);
    }

    Location loc = ptrCastOp_->getLoc();
    auto idxType = builder.getI64Type();
    for (auto [counter, anchor, users] :
         llvm::zip_equal(selectedCounters, selectedAt, grouped)) {
      Value modularIndex;
      if (counter) {
        // The record names the counter, so the index is read there: the counter
        // heads a block enclosing every use the record covers, so the select
        // below it dominates them all.
        builder.setInsertionPointAfter(counter.getDefiningOp());
        modularIndex =
            MultiBufferLoopAdapter::modularIndex(builder, counter, factor, loc);
      } else {
        modularIndex = createNestedIndexModular(
            builder, ptrCastOp_.getOperation(), factor);
        // Restore selection locality: building the index may have moved the
        // insertion point to the counter's block, so put it back at the anchor,
        // where the users are.
        if (anchor && modularIndex.getParentBlock() != anchor)
          builder.setInsertionPointToStart(anchor);
      }
      Value modularIdx =
          builder.create<arith::IndexCastOp>(loc, idxType, modularIndex);

      // Build N-way selection:
      //   selected = buf0;
      //   for i in 1..factor-1:
      //     if (idx == i) selected = bufi else keep previous
      Value selectedBuffer = newPtrCastOps[0];
      for (unsigned i = 1; i < factor; ++i) {
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
        Value iVal = builder.create<arith::ConstantIntOp>(
            loc, static_cast<int64_t>(i), idxType);
#else
        Value iVal = builder.create<arith::ConstantIntOp>(
            loc, idxType, static_cast<int64_t>(i));
#endif
        Value cond = builder.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::eq, modularIdx, iVal);
        selectedBuffer = builder.create<arith::SelectOp>(
            loc, ptrCastOp_.getType(), cond, newPtrCastOps[i], selectedBuffer);
      }
      for (Operation *user : users)
        user->replaceUsesOfWith(ptrCastOp_.getResult(), selectedBuffer);
    }

    assert(ptrCastOp_->use_empty() && "a multi-buffer user kept the old cast");
    ptrCastOp_.erase();
    return success();
  }

private:
  /// Find guarded consumer.
  Block *getSingleConsumerBlock() const {
    Block *consumerBlock = nullptr;
    for (Operation *user : ptrCastOp_->getUsers()) {
      if (isa<annotation::MarkOp>(user))
        continue;
      if (!consumerBlock) {
        consumerBlock = user->getBlock();
        continue;
      }
      if (consumerBlock != user->getBlock())
        return nullptr;
    }

    Block *definitionBlock = ptrCastOp_->getBlock();
    if (!consumerBlock || consumerBlock == definitionBlock)
      return nullptr;

    Operation *ancestor = consumerBlock->getParentOp();
    while (ancestor && ancestor->getBlock() != definitionBlock) {
      if (!isa<scf::IfOp>(ancestor))
        return nullptr;
      ancestor = ancestor->getParentOp();
    }
    if (!isa_and_nonnull<scf::IfOp>(ancestor))
      return nullptr;
    return consumerBlock;
  }

  bool isPtrAddrsConstantIntOp() {
    auto addrs = ptrCastOp_.getAddrs();
    for (auto addr : addrs) {
      if (!isa<arith::ConstantIntOp>(addr.getDefiningOp())) {
        return false;
      }
    }

    return true;
  }

  SmallVector<hivm::PointerCastOp, 2> createPtrCastOps(OpBuilder &builder) {
    // Set insert point to the beginning of func body
    auto funcOp = ptrCastOp_->getParentOfType<FunctionOpInterface>();
    assert(funcOp && "no funcOp found!");
    auto &frontOpInFunc = funcOp->getRegions().front().front();
    builder.setInsertionPointToStart(&frontOpInFunc);

    // Insert point cast addrs
    assert(isPtrAddrsConstantIntOp() &&
           "ptrCastOp's addrs should be constantIntOp.");

    // Insert new point cast ops
    SmallVector<hivm::PointerCastOp, 2> newPtrCastOps;
    for (const auto &addr : ptrCastOp_.getAddrs()) {
      auto newPointCastOp = builder.create<hivm::PointerCastOp>(
          ptrCastOp_->getLoc(), ptrCastOp_.getType(), addr,
          ptrCastOp_.getDynamicSizes());
      newPtrCastOps.push_back(newPointCastOp);
    }

    // No need to move ptrCastOp. But need to hoist addrs of ptrCastOp,
    // otherwise new ptrCastOps can't find them.
    hoistPtrCastOpAddrs(frontOpInFunc);
    return newPtrCastOps;
  }

  void createMarkOp(OpBuilder &builder,
                    const SmallVector<hivm::PointerCastOp, 2> &newPtrCastOps) {
    // Find markOp which marks ptrCastOp.
    // Note that ptrCastOp may have more than one markOp users.
    auto ptrUsers = ptrCastOp_->getUsers();
    std::vector<annotation::MarkOp> markOps;
    for (auto user : ptrUsers) {
      if (isa<annotation::MarkOp>(user)) {
        markOps.push_back(cast<annotation::MarkOp>(user));
      }
    }

    // Create new markOp
    for (auto markOp : markOps) {
      for (auto newPtrCastOp : newPtrCastOps) {
        builder.setInsertionPointAfter(newPtrCastOp);
        auto newMarkOp = builder.create<annotation::MarkOp>(
            ptrCastOp_->getLoc(), markOp->getResultTypes(),
            newPtrCastOp->getResult(0));
        newMarkOp->setAttrs(markOp->getAttrDictionary());
      }

      markOp.erase();
    }
  }

  void hoistPtrCastOpAddrs(Block &frontOpInFunc) {
    auto addrs = ptrCastOp_.getAddrs();

    for (int i = (int)addrs.size() - 1; i >= 0; --i) {
      auto addr = addrs[i];
      auto *addrDefOp = addr.getDefiningOp();
      if (!addrDefOp)
        llvm::report_fatal_error("definingOp of addr shouldn't be null!");
      addrDefOp->moveBefore(&frontOpInFunc, frontOpInFunc.begin());
    }
  }

  hivm::PointerCastOp &ptrCastOp_;
  const SlotRecords &records_;
};

//===----------------------------------------------------------------------===//
// EnableMultiBufferPass
//===----------------------------------------------------------------------===//
namespace {

/// This pass enable multi buffer
struct EnableMultiBufferPass
    : public impl::EnableMultiBufferBase<EnableMultiBufferPass> {
  using EnableMultiBufferBase<EnableMultiBufferPass>::EnableMultiBufferBase;

public:
  void runOnOperation() override;
};
} // end anonymous namespace

struct MultiBufferPattern : public OpRewritePattern<hivm::PointerCastOp> {
  using OpRewritePattern<hivm::PointerCastOp>::OpRewritePattern;

  explicit MultiBufferPattern(MLIRContext *ctx, const SlotRecords &records)
      : OpRewritePattern<hivm::PointerCastOp>(ctx), records(records) {}

  LogicalResult matchAndRewrite(hivm::PointerCastOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getAddrs().size() <= 1 || util::isGMPointerCastOp(op)) {
      return failure();
    }

    LoopLikeOpInterface loopOp = getParentLoop(op.getResult());
    /// When the outmost loopOp of PointerCastOp is null ptr, it means multi
    /// buffer can not be enabled directly. CopyOp is needed to copy yield value
    /// (which is also the result of PointerCastOp) to iter_arg of
    /// PointerCastOp's parent loop to enable multi buffer.
    if (!loopOp) {
      LoopLikeOpInterface parentLoop =
          op->getParentOfType<LoopLikeOpInterface>();
      if (!isa_and_nonnull<scf::ForOp>(parentLoop)) {
        LLVM_DEBUG(DBGS() << " PointerCastOp op has no parent for loop!\n");
        return failure();
      }
      auto yieldIndex = GetParentLoopYieldIndex(parentLoop, op.getResult());
      assert(yieldIndex.has_value());
      InsertCopyBeforeLoopYield(rewriter, parentLoop, yieldIndex.value());
    }
    while (loopOp) {
      // scf.for and scf.while are both supported (while via alloca-based
      // counter in MultiBufferLoopAdapter); other LoopLike ops bail out.
      if (!isa<scf::ForOp, scf::WhileOp>(loopOp))
        return failure();
      loopOp = loopOp->getParentOfType<LoopLikeOpInterface>();
    }
    return OptMultiBuffer(op);
  }

private:
  LogicalResult OptMultiBuffer(hivm::PointerCastOp op) const;
  std::optional<size_t> GetParentLoopYieldIndex(LoopLikeOpInterface parentLoop,
                                                Value val) const;
  void InsertCopyBeforeLoopYield(PatternRewriter &rewriter,
                                 LoopLikeOpInterface parentLoopOp,
                                 size_t yieldIndex) const;

  // The records the sync pass left.
  const SlotRecords &records;
};

std::optional<size_t>
MultiBufferPattern::GetParentLoopYieldIndex(LoopLikeOpInterface parentLoop,
                                            Value val) const {
  auto *valDefOp = val.getDefiningOp();
  if (!valDefOp)
    llvm::report_fatal_error("val should have defining op.");

  // Need to determine whether val is yielded by the loop.
  auto yieldedValues = parentLoop.getYieldedValues();
  if (yieldedValues.empty())
    return std::nullopt;

  auto idxLoopRes = getYieldValueIdx(val, yieldedValues);
  if (idxLoopRes.has_value()) {
    return idxLoopRes.value();
  }

  // Need to determine whether val is yielded by if/else.
  auto parentIf = valDefOp->getParentOfType<scf::IfOp>();
  if (!parentIf || parentIf.getResults().empty())
    return std::nullopt;

  auto thenYieldOp = parentIf.thenYield();
  auto thenYieldOpers = thenYieldOp.getOperands();

  auto idxThenYielded = getYieldValueIdx(val, thenYieldOpers);
  if (idxThenYielded.has_value()) {
    // The val is yielded by ifOp, need to find yield index of ifOp's result
    auto res = parentIf.getResults()[*idxThenYielded];
    return GetParentLoopYieldIndex(parentLoop, res);
  }

  auto elseYieldOp = parentIf.elseYield();
  auto elseYieldOpers = elseYieldOp.getOperands();
  auto idxElseYielded = getYieldValueIdx(val, elseYieldOpers);
  if (idxElseYielded.has_value()) {
    auto res = parentIf.getResults()[*idxElseYielded];
    return GetParentLoopYieldIndex(parentLoop, res);
  }

  return std::nullopt;
}

void MultiBufferPattern::InsertCopyBeforeLoopYield(
    PatternRewriter &rewriter, LoopLikeOpInterface parentLoopOp,
    size_t yieldIndex) const {
  rewriter.setInsertionPoint(
      parentLoopOp.getLoopRegions()[0]->front().getTerminator());
  auto iterArgs = parentLoopOp.getRegionIterArgs();
  auto yieldVals = parentLoopOp.getYieldedValues();
  assert(yieldIndex < iterArgs.size() && iterArgs.size() == yieldVals.size());
  Value iterArg = iterArgs[yieldIndex];
  Value originYield = yieldVals[yieldIndex];
  rewriter.create<hivm::CopyOp>(parentLoopOp->getLoc(), TypeRange{},
                                /*src*/ originYield, /*dst*/ iterArg);
  assert(parentLoopOp.getYieldedValuesMutable().has_value());
  rewriter.modifyOpInPlace(parentLoopOp, [&]() {
    parentLoopOp.getYieldedValuesMutable().value()[yieldIndex].assign(iterArg);
  });
}

LogicalResult MultiBufferPattern::OptMultiBuffer(hivm::PointerCastOp op) const {
  LogicalResult status = MultiBufferHelper(op, records).extMultiBuffer();
  if (failed(status)) {
    op.emitError("failed to multibuffer");
    return failure();
  }

  return success();
}

/// Explicit access bindings are lowered before the legacy root-wide pattern.
/// Validate every new root first so a missing binding cannot silently select
/// addresses using the old loop counter.
static LogicalResult lowerPoolSlots(func::FuncOp function) {
  auto pending = function.walk([](annotation::MarkOp mark) -> WalkResult {
    if (!mark->hasAttr(ExperimentalPoolReadyAttr::name) &&
        !mark->hasAttr(ExperimentalPoolReleaseAttr::name))
      return WalkResult::advance();
    mark.emitError(
        "buffer protocol must be synchronized by GSS before address lowering");
    return WalkResult::interrupt();
  });
  if (pending.wasInterrupted())
    return failure();
  llvm::SetVector<Operation *> roots;
  function.walk([&](hivm::PoolSlotOp slot) {
    roots.insert(slot.getSource().getDefiningOp());
  });
  function.walk([&](hivm::PointerCastOp root) {
    if (root->hasAttr(ExperimentalBufferSlotsAttr::name) ||
        utils::getAnnotateOpWithAttr(root.getResult(), MemPoolSizeAttr::name))
      roots.insert(root);
  });
  for (Operation *operation : roots) {
    auto root = dyn_cast<hivm::PointerCastOp>(operation);
    if (!root)
      return operation->emitError(
          "experimental.pool_slot requires a pointer_cast root");
    if (auto mark = utils::getAnnotateOpWithAttr(root, MemPoolSizeAttr::name)) {
      auto size = (*mark)->getAttrOfType<IntegerAttr>(MemPoolSizeAttr::name);
      if (!size || size.getInt() != int64_t(root.getAddrs().size()))
        return root.emitError(
            "buffer pool size differs from its address count");
    }
    for (Operation *user : root->getUsers())
      if (!isa<hivm::PoolSlotOp, annotation::MarkOp, memref::DimOp>(user))
        return user->emitError(
            "independent buffer access is missing experimental.pool_slot");
  }
  for (Operation *operation : roots) {
    auto root = cast<hivm::PointerCastOp>(operation);
    OpBuilder builder(root);
    SmallVector<Value> addresses;
    for (Value address : root.getAddrs())
      addresses.push_back(builder.create<hivm::PointerCastOp>(
          root.getLoc(), root.getType(), address, root.getDynamicSizes()));
    SmallVector<Operation *> users(root->getUsers());
    for (Operation *user : users) {
      builder.setInsertionPoint(user);
      if (auto mark = dyn_cast<annotation::MarkOp>(user)) {
        for (Value address : addresses) {
          IRMapping mapping;
          mapping.map(root.getResult(), address);
          Operation *copy = builder.clone(*mark, mapping);
          for (StringRef key : {StringRef(MemPoolIdAttr::name),
                                StringRef(MemPoolSizeAttr::name),
                                StringRef(MultiBufferAttr::name),
                                StringRef(PreloadLocalBufferAttr::name),
                                StringRef(ExperimentalBufferSlotsAttr::name)})
            copy->removeAttr(key);
        }
        mark.erase();
        continue;
      }
      if (auto dim = dyn_cast<memref::DimOp>(user)) {
        dim.getSourceMutable().assign(addresses.front());
        continue;
      }
      auto slot = cast<hivm::PoolSlotOp>(user);
      Value selected = addresses.front();
      for (auto [i, address] : llvm::enumerate(addresses)) {
        if (i == 0)
          continue;
        Value index = builder.create<arith::ConstantIndexOp>(slot.getLoc(), i);
        Value matches = builder.create<arith::CmpIOp>(
            slot.getLoc(), arith::CmpIPredicate::eq, slot.getSlot(), index);
        selected = builder.create<arith::SelectOp>(slot.getLoc(), matches,
                                                   address, selected);
      }
      slot.replaceAllUsesWith(selected);
      slot.erase();
    }
    root.erase();
  }
  return success();
}

void EnableMultiBufferPass::runOnOperation() {
  auto funcOp = getOperation();
  if (hacc::utils::isHost(funcOp))
    return;

  if (failed(lowerPoolSlots(funcOp)))
    return signalPassFailure();

  // Read the ids the sync pass listed on the counters, together with the
  // records that name them, and retire both: the helper rewriting a cast needs
  // the counter, and a record left in place would be re-issued onto casts built
  // by another pass.
  SlotRecords records;
  if (failed(collectSlotRecords(funcOp, records)))
    return signalPassFailure();

  RewritePatternSet patterns(&getContext());
  patterns.insert<MultiBufferPattern>(patterns.getContext(), records);
  if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
    signalPassFailure();
  }
}

std::unique_ptr<Pass> mlir::hivm::createEnableMultiBufferPass() {
  return std::make_unique<EnableMultiBufferPass>();
}
