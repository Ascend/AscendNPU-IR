//===- FuseTransposeIntoLoad.cpp - Fuse transpose into hivm load ---------===//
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
//
// Fuse linalg.transpose into hivm.hir.load via DMA on-the-fly transpose by
// rewriting the load dest view to the transposed layout and dropping the
// explicit transpose. Pad fills move to the new dest unless the fused load
// overwrites the entire destination tile read by `to_tensor`. Legacy pad_mode
// does not pad `[size, rootLast)` (NDDMA with `left_padding_num == 0` pads
// nothing, and zero-sized loads are no-ops), so partial last-dim tiles keep
// their fill (preserving any dominating `scf.if` guard) without expanding dest
// or adding an `offset != 0` gate. GLA prefix still expands the last dim when
// that offset is 0 while keeping the fill.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/ComposeSubView.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/NDDMA/ComposeUnitStrideSubview.h"
#include "bishengir/Dialect/HIVM/Transforms/NDDMA/TileView.h"
#include "bishengir/Dialect/HIVM/Transforms/NDDMA/ViewPermutator.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"

namespace mlir {
#define GEN_PASS_DEF_FUSETRANSPOSEINTOLOAD
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

#define DEBUG_TYPE "hivm-fuse-transpose-into-load"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
using namespace mlir::hivm::nddma;

namespace {

struct LoadUses {
  hivm::LoadOp load;
  SmallVector<linalg::FillOp> fills;
};

/// Walk the alias tree rooted at the allocation and accept only users that this
/// transform can reason about.
///
/// Example shape of the alias tree:
///
///   %root = memref.alloc()
///   ├─ %read = memref.subview %root[...]      // view-like, recurse
///   │  └─ bufferization.to_tensor %read       // matched tensor read
///   ├─ %dst = memref.subview %root[...]       // view-like, recurse
///   │  └─ hivm.hir.load outs(%dst)            // the single load to rewrite
///   ├─ linalg.fill outs(%root)                // transferred to the new dest
///   └─ other users                            // return failure
LogicalResult inspectLoadUses(Value root, LoadUses &uses,
                              bufferization::ToTensorOp read,
                              const TileView &permTile,
                              llvm::DenseSet<Value> &visited,
                              Builder &builder) {
  if (!visited.insert(root).second) {
    return success();
  }

  for (Operation *user : root.getUsers()) {

    if (user == read.getOperation())
      continue;

    if (auto fill = dyn_cast<linalg::FillOp>(user)) {
      // Whole-buffer fills are invariant under permutation. A fill of an
      // alias would need its own permuted view and offset proof.
      if (root != permTile.root || !root.getDefiningOp<memref::AllocOp>())
        return failure();
      uses.fills.push_back(fill);
      continue;
    }

    if (isa<annotation::MarkOp>(user)) {
      // Accept any annotation.mark on the alloc; they will be transferred
      // to the new alloc by transferAnnotationMarks.
      continue;
    }

    if (auto curLoadOp = dyn_cast<hivm::LoadOp>(user)) {
      auto loadTile = TileView::fromMemRef(curLoadOp.getDst(), builder);
      if (failed(loadTile) ||
          failed(verifyLoadTileCompatibleWithPermTile(*loadTile, permTile))) {
        return failure();
      }

      if (uses.load && uses.load != curLoadOp) {
        // there should be only one load
        return failure();
      }

      uses.load = curLoadOp;
      continue;
    }

    if (auto viewLike = dyn_cast<ViewLikeOpInterface>(user)) {
      for (Value result : user->getResults()) {
        if (failed(inspectLoadUses(result, uses, read, permTile, visited,
                                   builder))) {
          return failure();
        }
      }
      continue;
    }

    // failure for unhandled users
    return failure();
  }

  // all users are verified
  return success();
}

/// Transfer annotation.mark ops from the old alloc to the new alloc created
/// by permuteRoot(). Only AllocOp roots are handled; reinterpret_cast roots
/// (which target block arguments) are left untouched.
static void transferAnnotationMarks(Value oldAlloc, Value newAlloc,
                                    PatternRewriter &rewriter) {
  if (!isa<memref::AllocOp>(oldAlloc.getDefiningOp()))
    return;
  SmallVector<annotation::MarkOp> marks;
  for (Operation *user : oldAlloc.getUsers()) {
    if (auto markOp = dyn_cast<annotation::MarkOp>(user))
      marks.push_back(markOp);
  }
  if (marks.empty())
    return;
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointAfter(newAlloc.getDefiningOp());
  for (auto markOp : marks) {
    auto *newMarkOp = rewriter.clone(*markOp.getOperation());
    newMarkOp->setOperand(0, newAlloc);
  }
  for (auto markOp : marks)
    rewriter.eraseOp(markOp);
}

static void eraseFillOps(ArrayRef<linalg::FillOp> fills,
                         PatternRewriter &rewriter) {
  llvm::SmallPtrSet<Operation *, 4> maybeDeadIfs;
  for (linalg::FillOp fillOp : fills) {
    if (isa<scf::IfOp>(fillOp->getParentOp()))
      maybeDeadIfs.insert(fillOp->getParentOp());
    rewriter.eraseOp(fillOp);
  }
  for (Operation *op : maybeDeadIfs) {
    auto ifOp = cast<scf::IfOp>(op);
    Block *thenBlock = ifOp.thenBlock();
    if (thenBlock && thenBlock->without_terminator().empty() &&
        ifOp.getElseRegion().empty() && ifOp.getNumResults() == 0)
      rewriter.eraseOp(ifOp);
  }
}

static bool loadCanPadLastDim(hivm::LoadOp loadOp) {
  auto padMode = loadOp.getPadMode();
  return padMode && padMode->getPadmode() != hivm::PadMode::PadNull;
}

static bool hasEqualKeptSizes(const TileView &src, const TileView &dst) {
  SmallVector<OpFoldResult> srcKept, dstKept;
  for (unsigned d = 0, e = src.sizes.size(); d < e; ++d) {
    if (d >= src.droppedDims.size() || !src.droppedDims.test(d))
      srcKept.push_back(src.sizes[d]);
  }
  for (unsigned d = 0, e = dst.sizes.size(); d < e; ++d) {
    if (d >= dst.droppedDims.size() || !dst.droppedDims.test(d))
      dstKept.push_back(dst.sizes[d]);
  }
  if (srcKept.size() != dstKept.size())
    return false;
  for (auto [s, d] : llvm::zip(srcKept, dstKept)) {
    if (!isEqualConstantIntOrValue(s, d))
      return false;
  }
  return true;
}

static bool droppedDimsMatch(const TileView &lhs, const TileView &rhs) {
  if (lhs.droppedDims != rhs.droppedDims)
    return false;
  for (unsigned d = 0, e = lhs.droppedDims.size(); d < e; ++d) {
    if (!lhs.droppedDims.test(d))
      continue;
    if (!isEqualConstantIntOrValue(lhs.offsets[d], rhs.offsets[d]) ||
        !isEqualConstantIntOrValue(lhs.sizes[d], rhs.sizes[d]))
      return false;
  }
  return true;
}

/// True only when the fused load overwrites every element of the destination
/// tile read by `to_tensor`, making prior pad fills dead.
static bool loadOverwritesFullDestTile(const TileView &newSrc,
                                       const TileView &newDst,
                                       const TileView &oldDst,
                                       const TileView &permTile) {
  return newDst.allKeptDimsCoverRoot() && hasEqualKeptSizes(newSrc, newDst) &&
         droppedDimsMatch(oldDst, permTile);
}

enum class PadFillPolicy {
  EraseFill,         // load overwrites full dest tile: no expand, drop fill
  TransferFill,      // partial tile: no expand, keep fill (and its if-guard)
  ExpandAndTransfer, // GLA prefix + offset 0: expand last dim, keep fill
};

static PadFillPolicy decidePadFillPolicy(const TileView &newSrc,
                                         const TileView &newDst,
                                         const TileView &oldDst,
                                         const TileView &permTile,
                                         hivm::LoadOp loadOp) {
  if (loadOverwritesFullDestTile(newSrc, newDst, oldDst, permTile))
    return PadFillPolicy::EraseFill;
  if (!loadCanPadLastDim(loadOp))
    return PadFillPolicy::TransferFill;
  if (newDst.nonLastKeptDimsCoverRoot())
    return PadFillPolicy::TransferFill;
  return newDst.lastKeptDimOffsetIsZero() ? PadFillPolicy::ExpandAndTransfer
                                          : PadFillPolicy::TransferFill;
}

/// Keep every fill in its original region and order. Only the allocation
/// moves, so branch-local scalars and predicates retain their dominance.
static void transferFillOps(ArrayRef<linalg::FillOp> fills, Value newAlloc,
                            Operation *firstFill, PatternRewriter &rewriter) {
  if (fills.empty())
    return;
  rewriter.moveOpBefore(newAlloc.getDefiningOp(), firstFill);
  for (linalg::FillOp fill : fills)
    rewriter.modifyOpInPlace(fill,
                             [&] { fill.setDpsInitOperand(0, newAlloc); });
}

/// Field widths of the NDDMA descriptor (nddma_desc in
/// __clang_cce_aicore_functions.h: loop0 .. loop4, each with a 20-bit size and
/// a 40-bit source stride).
///
/// Only the source-side widths are needed here; the destination stride and the
/// padding are checked by the template at run time.
struct NddmaDescLimits {
  static constexpr int64_t kLoops = 5;
  static constexpr int64_t kSizeBits = 20;
  static constexpr int64_t kSrcStrideBits = 40;
};

/// Whether the transpose can be represented by an NDDMA load permutation:
/// any non-identity permutation with rank in [2, NddmaDescLimits::kLoops].
static bool isSupportedNDDMAPermutation(ArrayRef<int64_t> permutation) {
  const int64_t rank = static_cast<int64_t>(permutation.size());
  if (rank < 2 || rank > NddmaDescLimits::kLoops)
    return false;
  // Reject entries that are not dimension indices first: the shared helper
  // asserts non-negativity and only checks uniqueness, not the range.
  if (llvm::any_of(permutation,
                   [rank](int64_t dim) { return dim < 0 || dim >= rank; }))
    return false;
  if (!isPermutationVector(permutation))
    return false;
  // An identity permutation has nothing to fuse.
  for (int64_t dim = 0; dim < rank; ++dim) {
    if (permutation[dim] != dim)
      return true;
  }
  return false;
}

/// Whether the permutation leaves the last (innermost) axis in place.
static bool permutationKeepsLastAxis(ArrayRef<int64_t> permutation) {
  const int64_t rank = static_cast<int64_t>(permutation.size());
  return rank > 0 && permutation[rank - 1] == rank - 1;
}

/// How a fused permutation reaches the DMA templates. A6 adds one class on top
/// of the historical last-two-dim swap; other targets accept only that one.
/// The template cannot tell the two tail classes apart - only the strides
/// matter - and both leave the fused source without a unit-stride innermost
/// axis, so NDDMA is their only engine. Only InnerAxisSwap leaves the template
/// a choice; the pass keeps the tail classes apart because admission, rank cap
/// and the descriptor check differ.
///
///   LastTwoDim    [1,0], [0,2,1], [0,1,3,2], [0,1,2,4,3]
///                 the tail axis is moved one place down
///   InnerAxisSwap [1,0,2], [0,2,1,3], [0,1,3,2,4]
///                 the tail axis stays in place, so rows stay contiguous:
///                 block DMA for 32B-aligned rows, else NDDMA
///   TailSplit     [2,1,0], [0,3,2,1], [4,1,2,3,0]
///                 the tail axis is moved further out, not into the rank-2
///                 slot; NDDMA-only, and its descriptor bounds are checked
///                 before fusing
///
/// All classes: a single load in the alias tree, no padding on the load, a
/// contiguous tile, and the load dominating to_tensor. Rank <= 5 applies to the
/// two A6-only classes; the last-two-dim swap keeps its historical rank.
enum class PermutationKind { LastTwoDim, InnerAxisSwap, TailSplit };

/// Classify `perm` for the target described by `module`; std::nullopt means the
/// permutation must stay as a linalg.transpose.
///
/// This is the only place that knows which generation accepts what: adding a
/// target means extending the gate below, nothing else.
static std::optional<PermutationKind>
classifyPermutation(ModuleOp module, ArrayRef<int64_t> perm) {
  if (isLastTwoDimTranspose(perm))
    return PermutationKind::LastTwoDim;

  // ---- generation gate: extend here for new targets ----
  if (!module || !hacc::utils::isAscend960(module))
    return std::nullopt;

  if (!isSupportedNDDMAPermutation(perm))
    return std::nullopt;
  return permutationKeepsLastAxis(perm) ? PermutationKind::InnerAxisSwap
                                        : PermutationKind::TailSplit;
}

/// Source-side descriptor check for the tail-split scenario
/// (PermutationKind::TailSplit). A tail split leaves NDDMA as the only engine,
/// and an unrepresentable tile would have its descriptor fields truncated
/// silently, so such a transpose must not be fused. The destination needs no
/// check (fresh contiguous tile); the template's canFitNddmaDescriptor covers
/// it, plus padding.
static bool canPermutedSourceFitNddma(const TileView &srcTile,
                                      ArrayRef<int64_t> srcPerm,
                                      unsigned elementBytes) {
  // No 64-bit NDDMA instantiation.
  constexpr int64_t kMaxSize = (int64_t{1} << NddmaDescLimits::kSizeBits) - 1;
  constexpr int64_t kMaxSrcStride =
      (int64_t{1} << NddmaDescLimits::kSrcStrideBits) - 1;
  if (elementBytes == 0 || elementBytes > 4)
    return false;
  MemRefType type = srcTile.viewType;
  if (type.getRank() != static_cast<int64_t>(srcPerm.size()))
    return false;
  SmallVector<int64_t> strides;
  int64_t offset = 0;
  if (failed(getStridesAndOffset(type, strides, offset)))
    return false;
  for (int64_t dim : srcPerm) {
    if (type.isDynamicDim(dim) || type.getShape()[dim] > kMaxSize)
      return false;
    const int64_t stride = strides[dim];
    if (ShapedType::isDynamic(stride) || stride < 0 || stride > kMaxSrcStride)
      return false;
  }
  return true;
}

struct FuseTransposeIntoLoadPattern
    : public OpRewritePattern<linalg::TransposeOp> {
  using OpRewritePattern<linalg::TransposeOp>::OpRewritePattern;

  /// Match `to_tensor -> linalg.transpose` and rewrite the producer load to
  /// write directly in the transposed result layout.
  LogicalResult matchAndRewrite(linalg::TransposeOp transposeOp,
                                PatternRewriter &rewriter) const override {
    ArrayRef<int64_t> perm = transposeOp.getPermutation();
    auto moduleOp = transposeOp->getParentOfType<ModuleOp>();
    // Which permutation classes this target fuses is decided in one place; the
    // rest of the pattern only switches on the resulting kind.
    const auto kind = classifyPermutation(moduleOp, perm);
    if (!kind) {
      return rewriter.notifyMatchFailure(transposeOp,
                                         "unsupported transpose permutation");
    }

    Value input = transposeOp.getDpsInputOperand(0)->get();
    auto toTensorOp = input.getDefiningOp<bufferization::ToTensorOp>();
    if (!toTensorOp || !toTensorOp->getResult(0).hasOneUse()) {
      return rewriter.notifyMatchFailure(
          transposeOp, "expected transpose to be the only to_tensor user");
    }

    auto permTile = TileView::fromMemRef(toTensorOp.getMemref(), rewriter);
    if (failed(permTile)) {
      return rewriter.notifyMatchFailure(transposeOp,
                                         "unsupported to_tensor memref");
    }
    LDBG("permTile: " << *permTile);

    if (!permTile->isContiguous()) {
      return rewriter.notifyMatchFailure(
          transposeOp, "expected contiguous layout to permute");
    }

    LoadUses uses;
    llvm::DenseSet<Value> visited;
    if (failed(inspectLoadUses(permTile->root, uses, toTensorOp, *permTile,
                               visited, rewriter)) ||
        !uses.load)
      return rewriter.notifyMatchFailure(
          transposeOp, "unsupported load to fuse with transpose");

    hivm::LoadOp loadOp = uses.load;
    if (loadOp.getLeftPaddingNum() || loadOp.getRightPaddingNum()) {
      return rewriter.notifyMatchFailure(transposeOp,
                                         "load with padding is not supported");
    }

    // the memory write must dominate the memory read.
    DominanceInfo dominance(transposeOp->getParentOfType<func::FuncOp>());
    if (!dominance.properlyDominates(loadOp.getOperation(),
                                     toTensorOp.getOperation())) {
      return rewriter.notifyMatchFailure(transposeOp,
                                         "load does not dominate to_tensor");
    }

    // Compare each fill and load in their nearest common block. For a
    // guarded fill before a loop this compares the scf.if with the scf.for.
    // All accepted fill anchors dominate the load, so placing the permuted
    // alloc before the earliest one preserves loop-carried partial tiles.
    Operation *firstFill = loadOp;
    for (linalg::FillOp fill : uses.fills) {
      Block *common = dominance.findNearestCommonDominator(fill->getBlock(),
                                                           loadOp->getBlock());
      Operation *fillAnchor =
          common ? common->findAncestorOpInBlock(*fill) : nullptr;
      Operation *loadAnchor =
          common ? common->findAncestorOpInBlock(*loadOp) : nullptr;
      if (!fillAnchor || !loadAnchor ||
          !fillAnchor->isBeforeInBlock(loadAnchor))
        return rewriter.notifyMatchFailure(
            transposeOp, "cannot prove initialization precedes load");
      if (dominance.properlyDominates(fillAnchor, firstFill))
        firstFill = fillAnchor;
    }

    auto loadSrcTile = TileView::fromMemRef(loadOp.getSrc(), rewriter);
    auto loadDstTile = TileView::fromMemRef(loadOp.getDst(), rewriter);
    if (failed(loadSrcTile) || failed(loadDstTile)) {
      return rewriter.notifyMatchFailure(transposeOp,
                                         "unsupported tile views on load");
    }
    LDBG("loadSrcTile: " << *loadSrcTile);
    LDBG("loadDstTile: " << *loadDstTile);

    // Tail-split loads have no block-DMA path, so an unrepresentable tile would
    // fall back to scalar; refuse the fusion instead.
    if (*kind == PermutationKind::TailSplit) {
      const Type elementType = loadSrcTile->rootType.getElementType();
      const unsigned elementBytes =
          elementType.isIntOrFloat() ? elementType.getIntOrFloatBitWidth() / 8
                                     : 0;
      if (!canPermutedSourceFitNddma(*loadSrcTile, perm, elementBytes)) {
        return rewriter.notifyMatchFailure(
            transposeOp, "NDDMA cannot represent the permuted load");
      }
    }

    rewriter.setInsertionPoint(loadOp);

    // Replay the permutation on a tile view. The historical last-two-dim path
    // swaps the last two dims of the view, which adapts to rank-reduced views;
    // the permutations that only A6 fuses are replayed verbatim, which is valid
    // because LoadOp requires src and dst to share a rank and
    // verifyLoadTileCompatibleWithPermTile pins the load tile to the transpose
    // rank.
    auto tilePermutation = [&](const TileView &tile) {
      if (*kind == PermutationKind::LastTwoDim)
        return getLastTwoDimPermutation(tile.viewType.getRank());
      return SmallVector<int64_t>(perm.begin(), perm.end());
    };
    auto srcPerm = tilePermutation(*loadSrcTile);
    auto dstPerm = tilePermutation(*loadDstTile);

    ViewPermutator srcPermutator(*loadSrcTile, srcPerm);
    ViewPermutator dstPermutator(*loadDstTile, dstPerm);
    if (!srcPermutator.canPermute() || !dstPermutator.canPermute()) {
      return rewriter.notifyMatchFailure(transposeOp,
                                         "failed to permute load tiles");
    }

    TileView newLoadSrcTile = srcPermutator.permute(rewriter);
    TileView newLoadDstTile = dstPermutator.permute(rewriter);

    loadOp.setOperand(0, newLoadSrcTile.view);

    auto newMemref = newLoadDstTile.root;
    auto toTensorSrc = toTensorOp.getMemref();
    if (auto subview = toTensorSrc.getDefiningOp<memref::SubViewOp>()) {
      TileView subviewTile{subview};
      auto subviewPerm = tilePermutation(subviewTile);
      TileView newSubviewTile =
          ViewPermutator(subviewTile, subviewPerm).permute(rewriter);
      TileView::unifyRoot(newSubviewTile, newLoadDstTile, rewriter);
      newMemref = newSubviewTile.view;
    }

    const PadFillPolicy policy = decidePadFillPolicy(
        newLoadSrcTile, newLoadDstTile, *loadDstTile, *permTile, loadOp);
    if (policy == PadFillPolicy::ExpandAndTransfer)
      newLoadDstTile.expandLastKeptDimToRoot(rewriter);
    loadOp.setOperand(1, newLoadDstTile.view);

    transferAnnotationMarks(permTile->root, newLoadDstTile.root, rewriter);
    if (policy == PadFillPolicy::EraseFill)
      eraseFillOps(uses.fills, rewriter);
    else
      transferFillOps(uses.fills, newLoadDstTile.root, firstFill, rewriter);

    auto newToTensorOp = rewriter.create<bufferization::ToTensorOp>(
        toTensorOp.getLoc(), transposeOp->getResult(0).getType(), newMemref,
        toTensorOp.getRestrict(), toTensorOp.getWritable());
    rewriter.replaceOp(transposeOp, newToTensorOp.getResult());
    return success();
  }
};

struct FuseTransposeIntoLoadPass
    : public impl::FuseTransposeIntoLoadBase<FuseTransposeIntoLoadPass> {
  void runOnOperation() override {
    auto func = getOperation();
    MLIRContext *ctx = func.getContext();

    LDBG("First, compose subviews (unit-stride or static sizes)");
    {
      RewritePatternSet subviewPatterns(ctx);
      memref::populateComposeSubViewPatterns(subviewPatterns, ctx);
      populateComposeUnitStrideSubviewPatterns(subviewPatterns, ctx);
      if (failed(applyPatternsGreedily(func, std::move(subviewPatterns)))) {
        signalPassFailure();
        return;
      }
    }

    LDBG("Second, fuse transpose into load");
    RewritePatternSet patterns(ctx);
    patterns.add<FuseTransposeIntoLoadPattern>(ctx);

    if (failed(applyPatternsGreedily(func, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace

std::unique_ptr<Pass> mlir::hivm::createFuseTransposeIntoLoadPass() {
  return std::make_unique<FuseTransposeIntoLoadPass>();
}
