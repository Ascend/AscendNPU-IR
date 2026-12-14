//===------------- AveLoopOptimize.cpp - optimize AVE loops -------------===//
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
// This pass merges under-filled small-width vector work across loop
// iterations. The supported conversion widths and merge factors are:
//
//   factor 2: f16/bf16 <-> f32, i16 <-> i32, i8 <-> i16
//   factor 4: f8E4M3FN/f8E5M2 <-> f32, i8 <-> i32
//
//   16 <-> 32: 64 lanes per iteration, 128 narrow lanes after packing
//    8 <-> 16: 128 lanes per iteration, 256 narrow lanes after packing
//    8 <-> 32: 64 lanes per iteration, 256 narrow lanes after packing
//
// Widening example (f16 -> f32, factor 2):
//
//   Before:
//     n0 = vload 64xf16
//     w0 = vextf n0 : 64xf16 -> 64xf32
//     wide_op w0
//     n1 = vload 64xf16
//     w1 = vextf n1 : 64xf16 -> 64xf32
//     wide_op w1
//
//   After:
//     packed = vload 128xf16
//     n0, n1 = vintlv <SPARSE> packed, packed
//     w0 = vextf n0 : 64xf16 -> 64xf32
//     w1 = vextf n1 : 64xf16 -> 64xf32
//     wide_op w0
//     wide_op w1
//
// The load is merged, but each full-width conversion and computation remains
// independent. Factor-4 widening uses a vintlv tree to recover four inputs.
//
// Narrowing example (f32 -> f16, factor 2):
//
//   Before:
//     n0 = vtruncf w0 : 64xf32 -> 64xf16
//     r0 = narrow_op n0
//     masked_store r0
//     n1 = vtruncf w1 : 64xf32 -> 64xf16
//     r1 = narrow_op n1
//     masked_store r1
//
//   After:
//     n0 = vtruncf w0 : 64xf32 -> 64xf16
//     n1 = vtruncf w1 : 64xf32 -> 64xf16
//     packed = vdintlv <DENSE> n0, n1
//     result = narrow_op packed
//     masked_store result : 128xf16
//
// The conversions remain independent because every wide value already fills
// one vector register. The narrow elementwise chain and masked store are
// merged. Factor-4 narrowing uses a vdintlv tree to pack four results.
//
// Integer conversions use vextsi/vextui/vtrunci in the same shapes. Rewriting
// still requires adjacent accesses, equivalent masks/scalars and a supported
// one-to-one narrow elementwise chain.
//
// Before unrolling, a shared AVE cost model estimates load, execute and store
// pressure for the complete loop. The pass applies the candidate load,
// elementwise and store deltas and skips plans that would raise the largest
// pipeline cost.

#include "bishengir/Dialect/HIVM/Utils/RegbaseUtils.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/HIVMAVE/CostModelInfo/AVECostModel.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h"
#include "bishengir/Dialect/HIVMAVE/Utils/AveLoopAnalysis.h"
#include "bishengir/Dialect/HIVMAVE/Utils/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include <cassert>
#include <optional>

namespace mlir {
#define GEN_PASS_DEF_AVELOOPOPTIMIZE
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;
using namespace mlir::hivmave;

namespace {

constexpr llvm::StringLiteral kGroupAttr = "__ave_small_width_group_id";
constexpr llvm::StringLiteral kNodeAttr = "__ave_small_width_node_id";
constexpr llvm::StringLiteral kCloneAttr = "__ave_small_width_clone_index";
constexpr llvm::StringLiteral kLegacyFallbackAttr =
    "__ave_loop_optimize_legacy_fallback";
constexpr llvm::StringLiteral kPeeledLoopAttr = "__peeled_loop__";
constexpr llvm::StringLiteral kContinuousAttr = "hivm.is_continuous";

enum class GroupKind {
  Load,
  NarrowStore,
};

struct ConversionInfo {
  Value src;
  Value result;
  VectorType dstType;
  unsigned factor;
  bool widening;
};

struct SmallWidthGroup {
  int64_t id;
  unsigned factor;
  GroupKind kind;
  SmallVector<Operation *, 8> nodes;
};

struct SmallWidthMergePlan {
  unsigned unrollFactor;
  SmallVector<SmallWidthGroup, 8> groups;
};

struct PackedAccess {
  Value base;
  SmallVector<Value, 1> indices;
};

using GroupInstances = SmallVector<SmallVector<Operation *, 4>, 8>;

static bool isFloat8(Type type) {
  return isa<Float8E4M3FNType, Float8E5M2Type>(type);
}

static bool isSupportedConversion(Operation &op, Type srcElementType,
                                  Type dstElementType) {
  if (isa<VFExtFOp>(&op)) {
    return ((srcElementType.isF16() || srcElementType.isBF16()) &&
            dstElementType.isF32()) ||
           (isFloat8(srcElementType) && dstElementType.isF32());
  }
  if (isa<VFTruncFOp>(&op)) {
    return (srcElementType.isF32() &&
            (dstElementType.isF16() || dstElementType.isBF16())) ||
           (srcElementType.isF32() && isFloat8(dstElementType));
  }
  if (isa<VFExtSIOp, VFExtUIOp>(&op)) {
    return (srcElementType.isSignlessInteger(8) &&
            (dstElementType.isSignlessInteger(16) ||
             dstElementType.isSignlessInteger(32))) ||
           (srcElementType.isSignlessInteger(16) &&
            dstElementType.isSignlessInteger(32));
  }
  if (isa<VFTruncIOp>(&op)) {
    return ((srcElementType.isSignlessInteger(16) ||
             srcElementType.isSignlessInteger(32)) &&
            dstElementType.isSignlessInteger(8)) ||
           (srcElementType.isSignlessInteger(32) &&
            dstElementType.isSignlessInteger(16));
  }
  return false;
}

static std::optional<ConversionInfo>
getConversionInfo(Operation &op, unsigned maxMergeFactor) {
  Value src;
  Value result;
  if (auto castOp = dyn_cast<VFExtFOp>(&op)) {
    src = castOp.getSrc();
    result = castOp.getRes();
  } else if (auto castOp = dyn_cast<VFTruncFOp>(&op)) {
    src = castOp.getSrc();
    result = castOp.getRes();
  } else if (auto castOp = dyn_cast<VFExtSIOp>(&op)) {
    src = castOp.getSrc();
    result = castOp.getRes();
  } else if (auto castOp = dyn_cast<VFExtUIOp>(&op)) {
    src = castOp.getSrc();
    result = castOp.getRes();
  } else if (auto castOp = dyn_cast<VFTruncIOp>(&op)) {
    src = castOp.getSrc();
    result = castOp.getRes();
  } else {
    return std::nullopt;
  }

  auto srcType = dyn_cast<VectorType>(src.getType());
  auto dstType = dyn_cast<VectorType>(result.getType());
  if (!srcType || !dstType || srcType.getRank() != 1 ||
      dstType.getRank() != 1 ||
      srcType.getNumElements() != dstType.getNumElements())
    return std::nullopt;

  Type srcElementType = srcType.getElementType();
  Type dstElementType = dstType.getElementType();
  if (!isSupportedConversion(op, srcElementType, dstElementType))
    return std::nullopt;

  unsigned srcBits = srcElementType.getIntOrFloatBitWidth();
  unsigned dstBits = dstElementType.getIntOrFloatBitWidth();
  unsigned smallBits = std::min(srcBits, dstBits);
  unsigned wideBits = std::max(srcBits, dstBits);
  if (smallBits == 0 || wideBits % smallBits != 0)
    return std::nullopt;

  unsigned factor = wideBits / smallBits;
  if ((factor != 2 && factor != 4) || factor > maxMergeFactor)
    return std::nullopt;

  // Both sides keep the same lane count, so using wideBits here proves that
  // the wide side of each conversion occupies exactly one physical vector.
  if (dstType.getNumElements() * static_cast<int64_t>(wideBits) !=
      static_cast<int64_t>(util::VL_BITS))
    return std::nullopt;

  return ConversionInfo{src, result, dstType, factor, srcBits < dstBits};
}

static bool isSupportedNarrowElementwise(Operation &op, VectorType narrowType) {
  if (op.getNumRegions() != 0 || op.getNumResults() != 1 ||
      op.getResult(0).getType() != narrowType)
    return false;

  return isa<AVEElementwiseOp>(&op);
}

static bool isPgeMask(Value value, int64_t expectedLanes) {
  auto maskType = dyn_cast<VectorType>(value.getType());
  auto pgeOp = value.getDefiningOp<VFPgeOp>();
  return maskType && maskType.getRank() == 1 &&
         maskType.getElementType().isInteger(1) &&
         maskType.getNumElements() == expectedLanes && pgeOp;
}

static bool hasSupportedOperands(Operation &op, VectorType narrowType) {
  for (Value operand : op.getOperands()) {
    auto vectorType = dyn_cast<VectorType>(operand.getType());
    if (!vectorType)
      continue;
    if (vectorType == narrowType)
      continue;
    if (vectorType.getElementType().isInteger(1) &&
        vectorType.getNumElements() == narrowType.getNumElements() &&
        isPgeMask(operand, narrowType.getNumElements()))
      continue;
    return false;
  }
  return true;
}

static std::optional<SmallVector<Operation *, 8>>
findNarrowStoreChain(const ConversionInfo &conversion) {
  if (conversion.widening)
    return std::nullopt;

  Operation *conversionOp = conversion.result.getDefiningOp();
  if (!conversionOp)
    return std::nullopt;

  VectorType narrowType = conversion.dstType;
  Value current = conversion.result;
  SmallVector<Operation *, 8> nodes{conversionOp};
  // Only a single-use, lane-wise chain can become one packed computation.
  // Reductions, gathers, branches and side users stop the search.
  while (current.hasOneUse()) {
    Operation *user = *current.getUsers().begin();
    if (auto store = dyn_cast<VFMaskedStoreOp>(user);
        store && store.getVal() == current) {
      Value mask = store.getMask();
      if (!isPgeMask(mask, narrowType.getNumElements()))
        return std::nullopt;
      nodes.push_back(store);
      return nodes;
    }
    if (!isSupportedNarrowElementwise(*user, narrowType) ||
        !hasSupportedOperands(*user, narrowType))
      return std::nullopt;
    nodes.push_back(user);
    current = user->getResult(0);
  }
  return std::nullopt;
}

static bool isInnermostLoop(scf::ForOp forOp) {
  bool hasInnerLoop = false;
  forOp.walk([&](scf::ForOp inner) {
    if (inner == forOp)
      return WalkResult::advance();
    hasInnerLoop = true;
    return WalkResult::interrupt();
  });
  return !hasInnerLoop;
}

static bool isOnePointStore(StoreDist pattern) {
  switch (pattern) {
  case StoreDist::ONEPT_B8:
  case StoreDist::ONEPT_B16:
  case StoreDist::ONEPT_B32:
  case StoreDist::ONEPT_B64:
    return true;
  default:
    return false;
  }
}

static bool hasContinuousOnePointStore(scf::ForOp forOp) {
  bool found = false;
  forOp.walk([&](VFMaskedStoreOp store) {
    if (store->hasAttr(kContinuousAttr) &&
        isOnePointStore(store.getPattern())) {
      found = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

static bool hasLegacyWideningCast(scf::ForOp forOp) {
  bool found = false;
  forOp.walk([&found](VFExtFOp extf) {
    auto srcType = cast<VectorType>(extf.getSrc().getType());
    auto dstType = cast<VectorType>(extf.getRes().getType());
    if (srcType.getElementTypeBitWidth() != 16 ||
        dstType.getElementTypeBitWidth() != 32)
      return WalkResult::advance();
    found = true;
    return WalkResult::interrupt();
  });
  return found;
}

static bool shouldRunLegacyUnroll(scf::ForOp forOp) {
  if (!forOp->hasAttr(kLegacyFallbackAttr) || !isInnermostLoop(forOp))
    return false;

  auto lowerBound = hivmave::getConstantIntValue(forOp.getLowerBound());
  auto upperBound = hivmave::getConstantIntValue(forOp.getUpperBound());
  auto step = hivmave::getConstantIntValue(forOp.getStep());
  if (!lowerBound || !upperBound || !step || *step != 64)
    return false;

  int64_t range = *upperBound - *lowerBound;
  return range > 128 && range % 128 == 0 && hasLegacyWideningCast(forOp);
}

/// Preserve the pass's original factor-2 widening unroll when no small-width
/// merge plan is selected. This fallback intentionally does not merge data.
struct LegacyWideVextfUnrollPattern : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const override {
    if (!shouldRunLegacyUnroll(forOp))
      return failure();
    return succeeded(loopUnrollByFactor(forOp, /*unrollFactor=*/2,
                                        /*annotateFn=*/nullptr))
               ? success()
               : failure();
  }
};

/// Peel a partial data iteration before analyzing either the small-width merge
/// or the legacy fallback. The marker prevents the generated tail loop from
/// being peeled again by the greedy rewrite driver.
struct PeelEpiloguePattern : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const override {
    if (forOp->hasAttr(kPeeledLoopAttr))
      return failure();
    scf::ForOp partialIteration;
    if (failed(scf::peelForLoopAndSimplifyBounds(rewriter, forOp,
                                                 partialIteration)))
      return failure();
    partialIteration->setAttr(kPeeledLoopAttr, rewriter.getUnitAttr());
    return success();
  }
};

static bool canUnrollLoop(scf::ForOp forOp, unsigned factor) {
  auto lowerBound = hivmave::getConstantIntValue(forOp.getLowerBound());
  auto upperBound = hivmave::getConstantIntValue(forOp.getUpperBound());
  auto step = hivmave::getConstantIntValue(forOp.getStep());
  if (!lowerBound || !upperBound || !step)
    return false;
  if (*step <= 0 || *upperBound <= *lowerBound)
    return false;
  int64_t range = *upperBound - *lowerBound;
  int64_t fullTripCount = range / *step;
  const int64_t factorAsInt64 = static_cast<int64_t>(factor);
  // Partial data iterations have already been peeled. The unroller owns any
  // remaining complete iteration that cannot fill a factor-sized group.
  return fullTripCount >= factorAsInt64;
}

static bool isTemporaryAttr(StringRef name) {
  return name == kGroupAttr || name == kNodeAttr || name == kCloneAttr ||
         name == kLegacyFallbackAttr || name == kPeeledLoopAttr;
}

static void copyNonTemporaryAttrs(Operation &from, Operation &to) {
  for (NamedAttribute attr : from.getAttrs()) {
    if (!isTemporaryAttr(attr.getName().strref()))
      to.setAttr(attr.getName(), attr.getValue());
  }
}

static void removeTemporaryAttrs(Operation &root) {
  root.removeAttr(kGroupAttr);
  root.removeAttr(kNodeAttr);
  root.removeAttr(kCloneAttr);
  root.removeAttr(kLegacyFallbackAttr);
  for (Region &region : root.getRegions())
    for (Block &block : region)
      for (Operation &operation : block)
        removeTemporaryAttrs(operation);
}

static SmallVector<Value, 4> splitPackedValue(Value packed, unsigned factor,
                                              Location loc,
                                              PatternRewriter &rewriter) {
  if (factor == 1)
    return {packed};

  auto packedType = cast<VectorType>(packed.getType());
  VectorType resultType = VectorType::get({packedType.getNumElements() / 2},
                                          packedType.getElementType());
  auto split = rewriter.create<VFInterleaveOp>(
      loc, resultType, resultType, packed, packed, Layout_Change::SPARSE);
  // Each vintlv level divides one dense value into its even/odd sparse halves.
  // Recursing builds the two- or four-leaf layout required by the conversions.
  SmallVector<Value, 4> leaves;
  SmallVector<Value, 4> left =
      splitPackedValue(split.getRes1(), factor / 2, loc, rewriter);
  SmallVector<Value, 4> right =
      splitPackedValue(split.getRes2(), factor / 2, loc, rewriter);
  leaves.append(left);
  leaves.append(right);
  return leaves;
}

static Value packValues(ArrayRef<Value> values, VectorType leafType,
                        Location loc, PatternRewriter &rewriter) {
  SmallVector<Value, 4> level(values);
  int64_t lanes = leafType.getNumElements();
  // Pairwise vdintlv keeps clone order while building one dense 2VL/4VL value.
  while (level.size() > 1) {
    SmallVector<Value, 4> next;
    lanes *= 2;
    VectorType resultType = VectorType::get({lanes}, leafType.getElementType());
    for (size_t i = 0; i < level.size(); i += 2) {
      auto packed = rewriter.create<VFDeInterleaveOp>(
          loc, resultType, resultType, level[i], level[i + 1],
          Layout_Change::DENSE);
      next.push_back(packed.getRes1());
    }
    level = std::move(next);
  }
  return level.front();
}

static bool areEquivalentScalarValues(ArrayRef<Value> values) {
  if (values.empty())
    return false;
  if (llvm::all_of(values,
                   [&](Value value) { return value == values.front(); }))
    return true;

  Attribute firstConstant;
  if (!matchPattern(values.front(), m_Constant(&firstConstant)))
    return false;
  return llvm::all_of(values.drop_front(), [&](Value value) {
    Attribute constant;
    return matchPattern(value, m_Constant(&constant)) &&
           constant == firstConstant;
  });
}

static bool areEquivalentPgeMasks(ArrayRef<Value> values,
                                  int64_t expectedLanes) {
  if (values.empty())
    return false;
  auto first = values.front().getDefiningOp<VFPgeOp>();
  if (!first || !isPgeMask(values.front(), expectedLanes))
    return false;
  return llvm::all_of(values.drop_front(), [&](Value value) {
    auto pge = value.getDefiningOp<VFPgeOp>();
    return pge && isPgeMask(value, expectedLanes) &&
           pge.getPatternAttr() == first.getPatternAttr();
  });
}

static Value buildMergedMask(ArrayRef<Value> masks, unsigned factor,
                             VectorType narrowType, Location loc,
                             PatternRewriter &rewriter) {
  auto pge = masks.front().getDefiningOp<VFPgeOp>();
  // Validation requires equivalent PGE masks, so concatenating F clones simply
  // multiplies the active-lane count and the mask width by F.
  uint32_t trueShape = getNumfromPgePattern(pge) * factor;
  VectorType maskType = VectorType::get({narrowType.getNumElements() * factor},
                                        rewriter.getI1Type());
  auto pattern =
      hivmave::getPgePatternAttr(
          rewriter, trueShape, static_cast<uint32_t>(maskType.getNumElements()))
          .value();
  return rewriter.create<VFPgeOp>(loc, maskType, pattern);
}

static bool canBuildPackedAccess(MemRefType memrefType, ValueRange indices) {
  SmallVector<int64_t> strides;
  int64_t offset = 0;
  return succeeded(getStridesAndOffset(memrefType, strides, offset)) &&
         strides.size() == indices.size();
}

static PackedAccess buildPackedAccess(Value base, ValueRange indices,
                                      MemRefType sourceType,
                                      int64_t packedElements, Location loc,
                                      PatternRewriter &rewriter) {
  // Rebuild a contiguous view from the first narrow access's physical offset.
  auto metadata = rewriter.create<memref::ExtractStridedMetadataOp>(loc, base);
  Value linearOffset = metadata.getOffset();
  for (auto [index, stride] : llvm::zip(indices, metadata.getStrides())) {
    Value scaledIndex = rewriter.create<arith::MulIOp>(loc, index, stride);
    linearOffset =
        rewriter.create<arith::AddIOp>(loc, linearOffset, scaledIndex);
  }

  auto packedType = MemRefType::get(
      {packedElements}, sourceType.getElementType(),
      StridedLayoutAttr::get(rewriter.getContext(), ShapedType::kDynamic, {1}),
      sourceType.getMemorySpace());
  auto packedView = rewriter.create<memref::ReinterpretCastOp>(
      loc, packedType, metadata.getBaseBuffer(),
      getAsOpFoldResult(linearOffset),
      SmallVector<OpFoldResult>{rewriter.getIndexAttr(packedElements)},
      SmallVector<OpFoldResult>{rewriter.getIndexAttr(1)});
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  return {packedView.getResult(), {zero}};
}

static bool validateLoadBatch(ArrayRef<Operation *> operations,
                              unsigned factor) {
  if (operations.size() != factor)
    return false;
  auto first = dyn_cast_or_null<VFLoadOp>(operations.front());
  if (!first || first.getPattern() != LoadDist::NORM || first.getRes1())
    return false;
  VectorType type = first.getVectorType();
  for (Operation *operation : operations) {
    auto load = dyn_cast_or_null<VFLoadOp>(operation);
    if (!load || load.getPattern() != LoadDist::NORM || load.getRes1() ||
        load.getVectorType() != type || !load->hasOneUse())
      return false;
  }
  return true;
}

static bool rewriteLoadBatch(ArrayRef<Operation *> operations, unsigned factor,
                             PatternRewriter &rewriter) {
  if (!validateLoadBatch(operations, factor))
    return false;

  auto first = cast<VFLoadOp>(operations.front());
  VectorType narrowType = first.getVectorType();
  VectorType packedType = VectorType::get(
      {narrowType.getNumElements() * factor}, narrowType.getElementType());

  rewriter.setInsertionPoint(first);
  PackedAccess access = buildPackedAccess(
      first.getBase(), first.getIndices(), first.getMemRefType(),
      packedType.getNumElements(), first.getLoc(), rewriter);
  auto packedLoad = rewriter.create<VFLoadOp>(first.getLoc(), packedType,
                                              access.base, access.indices);
  copyNonTemporaryAttrs(*first.getOperation(), *packedLoad.getOperation());
  SmallVector<Value, 4> leaves =
      splitPackedValue(packedLoad.getRes(), factor, first.getLoc(), rewriter);
  if (leaves.size() != operations.size())
    return false;

  for (auto [operation, leaf] : llvm::zip(operations, leaves))
    cast<VFLoadOp>(operation).getRes().replaceAllUsesWith(leaf);
  for (size_t index = operations.size(); index > 0; --index)
    rewriter.eraseOp(operations[index - 1]);
  return true;
}

static bool
validateNarrowBatch(ArrayRef<SmallVector<Operation *, 4>> nodesByClone,
                    unsigned factor, VectorType narrowType) {
  if (nodesByClone.size() != factor || nodesByClone.empty())
    return false;
  size_t nodeCount = nodesByClone.front().size();
  if (nodeCount < 2)
    return false;
  for (ArrayRef<Operation *> nodes : nodesByClone) {
    if (nodes.size() != nodeCount)
      return false;
  }

  // One packed op can replace the clones only when their op sequence and
  // operand roles match at every position.
  for (size_t node = 0; node < nodeCount; ++node) {
    Operation *first = nodesByClone.front()[node];
    if (!first)
      return false;
    for (unsigned clone = 1; clone < factor; ++clone) {
      Operation *other = nodesByClone[clone][node];
      if (!other || other->getName() != first->getName() ||
          other->getNumOperands() != first->getNumOperands() ||
          other->getNumResults() != first->getNumResults())
        return false;
    }
  }

  for (size_t node = 1; node + 1 < nodeCount; ++node) {
    Operation *first = nodesByClone.front()[node];
    if (!isSupportedNarrowElementwise(*first, narrowType))
      return false;
    for (unsigned operandIndex = 0; operandIndex < first->getNumOperands();
         ++operandIndex) {
      SmallVector<Value, 4> values;
      for (unsigned clone = 0; clone < factor; ++clone)
        values.push_back(nodesByClone[clone][node]->getOperand(operandIndex));
      auto vectorType = dyn_cast<VectorType>(values.front().getType());
      if (!vectorType) {
        if (!areEquivalentScalarValues(values))
          return false;
        continue;
      }
      if (vectorType == narrowType)
        continue;
      if (vectorType.getElementType().isInteger(1) &&
          vectorType.getNumElements() == narrowType.getNumElements() &&
          areEquivalentPgeMasks(values, narrowType.getNumElements()))
        continue;
      return false;
    }
  }

  Operation *firstStore = nodesByClone.front().back();
  if (!isa<VFMaskedStoreOp>(firstStore))
    return false;
  SmallVector<Value, 4> storeMasks;
  for (unsigned clone = 0; clone < factor; ++clone) {
    auto store = cast<VFMaskedStoreOp>(nodesByClone[clone].back());
    storeMasks.push_back(store.getMask());
  }
  return areEquivalentPgeMasks(storeMasks, narrowType.getNumElements());
}

static bool
rewriteNarrowBatch(ArrayRef<SmallVector<Operation *, 4>> nodesByClone,
                   unsigned factor, PatternRewriter &rewriter) {
  Operation *firstConversion = nodesByClone.front().front();
  auto conversionResultType =
      dyn_cast<VectorType>(firstConversion->getResult(0).getType());
  if (!conversionResultType ||
      !validateNarrowBatch(nodesByClone, factor, conversionResultType))
    return false;

  VectorType narrowType = conversionResultType;
  VectorType packedType = VectorType::get(
      {narrowType.getNumElements() * factor}, narrowType.getElementType());
  Operation *insertionAnchor = nodesByClone.back().back();
  rewriter.setInsertionPoint(insertionAnchor);

  SmallVector<Value, 4> conversionResults;
  for (unsigned clone = 0; clone < factor; ++clone)
    conversionResults.push_back(nodesByClone[clone].front()->getResult(0));
  Value mergedValue = packValues(conversionResults, narrowType,
                                 firstConversion->getLoc(), rewriter);

  DenseMap<Value, Value> oldToMerged;
  for (Value result : conversionResults)
    oldToMerged[result] = mergedValue;

  size_t nodeCount = nodesByClone.front().size();
  for (size_t node = 1; node + 1 < nodeCount; ++node) {
    Operation *first = nodesByClone.front()[node];
    IRMapping mapping;
    for (unsigned operandIndex = 0; operandIndex < first->getNumOperands();
         ++operandIndex) {
      SmallVector<Value, 4> values;
      for (unsigned clone = 0; clone < factor; ++clone)
        values.push_back(nodesByClone[clone][node]->getOperand(operandIndex));

      Value replacement;
      auto vectorType = dyn_cast<VectorType>(values.front().getType());
      if (!vectorType) {
        replacement = values.front();
      } else if (vectorType == narrowType) {
        auto mapped = oldToMerged.find(values.front());
        bool allMapped = mapped != oldToMerged.end();
        if (allMapped) {
          replacement = mapped->second;
          for (Value value : ArrayRef<Value>(values).drop_front()) {
            auto other = oldToMerged.find(value);
            if (other == oldToMerged.end() || other->second != replacement) {
              allMapped = false;
              break;
            }
          }
        }
        if (!allMapped)
          replacement =
              packValues(values, narrowType, first->getLoc(), rewriter);
      } else {
        replacement = buildMergedMask(values, factor, narrowType,
                                      first->getLoc(), rewriter);
      }
      mapping.map(first->getOperand(operandIndex), replacement);
    }

    Operation *mergedOp = rewriter.clone(*first, mapping);
    mergedOp->getResult(0).setType(packedType);
    removeTemporaryAttrs(*mergedOp);
    mergedValue = mergedOp->getResult(0);
    for (unsigned clone = 0; clone < factor; ++clone)
      oldToMerged[nodesByClone[clone][node]->getResult(0)] = mergedValue;
  }

  SmallVector<Value, 4> storeMasks;
  for (unsigned clone = 0; clone < factor; ++clone) {
    auto store = cast<VFMaskedStoreOp>(nodesByClone[clone].back());
    storeMasks.push_back(store.getMask());
  }
  Value mergedMask =
      buildMergedMask(storeMasks, factor, narrowType,
                      nodesByClone.front().back()->getLoc(), rewriter);

  Operation *firstStore = nodesByClone.front().back();
  auto maskedStore = cast<VFMaskedStoreOp>(firstStore);
  PackedAccess access = buildPackedAccess(
      maskedStore.getBase(), maskedStore.getIndices(),
      maskedStore.getMemRefType(), packedType.getNumElements(),
      maskedStore.getLoc(), rewriter);
  Operation *newStore =
      rewriter.create<VFMaskedStoreOp>(maskedStore.getLoc(), access.base,
                                       access.indices, mergedMask, mergedValue);
  copyNonTemporaryAttrs(*firstStore, *newStore);

  for (unsigned clone = 0; clone < factor; ++clone)
    rewriter.eraseOp(nodesByClone[clone].back());
  for (size_t node = nodeCount - 1; node > 1; --node) {
    for (unsigned clone = 0; clone < factor; ++clone)
      rewriter.eraseOp(nodesByClone[clone][node - 1]);
  }
  return true;
}

static void collectGroupInstance(Operation &op, const SmallWidthGroup &group,
                                 unsigned unrollFactor, GroupInstances &byNode,
                                 bool &duplicate) {
  auto groupAttr = op.getAttrOfType<IntegerAttr>(kGroupAttr);
  if (groupAttr && groupAttr.getInt() == group.id) {
    auto nodeAttr = op.getAttrOfType<IntegerAttr>(kNodeAttr);
    auto cloneAttr = op.getAttrOfType<IntegerAttr>(kCloneAttr);
    if (nodeAttr && cloneAttr) {
      int64_t node = nodeAttr.getInt();
      int64_t clone = cloneAttr.getInt();
      if (node >= 0 && node < static_cast<int64_t>(byNode.size()) &&
          clone >= 0 && clone < static_cast<int64_t>(unrollFactor)) {
        if (byNode[node][clone])
          duplicate = true;
        byNode[node][clone] = &op;
      }
    }
  }

  for (Region &region : op.getRegions())
    for (Block &block : region)
      for (Operation &nestedOp : block)
        collectGroupInstance(nestedOp, group, unrollFactor, byNode, duplicate);
}

static std::optional<GroupInstances>
collectGroupInstances(Block &block, const SmallWidthGroup &group,
                      unsigned unrollFactor) {
  GroupInstances byNode(group.nodes.size(),
                        SmallVector<Operation *, 4>(unrollFactor, nullptr));
  bool duplicate = false;
  for (Operation &op : block)
    collectGroupInstance(op, group, unrollFactor, byNode, duplicate);
  if (duplicate)
    return std::nullopt;
  for (ArrayRef<Operation *> clones : byNode) {
    for (Operation *op : clones)
      if (!op)
        return std::nullopt;
  }
  return byNode;
}

static SmallVector<SmallWidthGroup, 8>
buildGroups(scf::ForOp forOp, unsigned maxMergeFactor, int64_t &nextGroupId) {
  SmallVector<SmallWidthGroup, 8> groups;
  AveLoopAnalysis loopAnalysis(forOp);
  // Widening conversions contribute adjacent narrow loads. Narrowing
  // conversions contribute a conversion -> narrow elementwise -> store chain.
  for (Operation &operation : forOp.getBody()->without_terminator()) {
    auto conversion = getConversionInfo(operation, maxMergeFactor);
    if (!conversion)
      continue;

    if (conversion->widening) {
      auto load = conversion->src.getDefiningOp<VFLoadOp>();
      if (!load || load->getBlock() != forOp.getBody() ||
          load.getPattern() != LoadDist::NORM || load.getRes1() ||
          !load->hasOneUse() ||
          !canBuildPackedAccess(load.getMemRefType(), load.getIndices()) ||
          loopAnalysis.analyzeAccessContinuity(
              load.getBase(), load.getIndices(), load.getMemRefType(),
              load.getVectorType()) != LoopAccessContinuity::Contiguous)
        continue;
      groups.push_back(
          {nextGroupId++, conversion->factor, GroupKind::Load, {load}});
      continue;
    }

    auto nodes = findNarrowStoreChain(*conversion);
    if (!nodes)
      continue;
    auto store = cast<VFMaskedStoreOp>(nodes->back());
    if (!canBuildPackedAccess(store.getMemRefType(), store.getIndices()) ||
        loopAnalysis.analyzeAccessContinuity(
            store.getBase(), store.getIndices(), store.getMemRefType(),
            cast<VectorType>(store.getVal().getType())) !=
            LoopAccessContinuity::Contiguous)
      continue;
    groups.push_back({nextGroupId++, conversion->factor, GroupKind::NarrowStore,
                      std::move(*nodes)});
  }
  return groups;
}

static bool hasCloneEquivalentScalars(const SmallWidthGroup &group,
                                      scf::ForOp forOp) {
  if (group.kind != GroupKind::NarrowStore)
    return true;

  // One packed op has only one scalar operand. A scalar computed from the IV
  // would differ between clones, so only loop-invariant values or constants
  // that can be proven equivalent after unrolling are accepted.
  for (Operation *operation :
       ArrayRef<Operation *>(group.nodes).drop_front().drop_back()) {
    for (Value operand : operation->getOperands()) {
      if (isa<VectorType>(operand.getType()) ||
          forOp.isDefinedOutsideOfLoop(operand))
        continue;
      Attribute constant;
      if (!matchPattern(operand, m_Constant(&constant)))
        return false;
    }
  }
  return true;
}

static AVEPipelineCost estimateGroupDelta(const SmallWidthGroup &group,
                                          unsigned unrollFactor,
                                          const AVECostModel &costModel) {
  assert(unrollFactor % group.factor == 0 &&
         "group factor must divide the loop unroll factor");

  AVEPipelineCost delta;
  int64_t eliminated = static_cast<int64_t>(group.factor - 1);
  if (group.kind == GroupKind::Load) {
    delta +=
        costModel.estimateOperation(*group.nodes.front()).scaled(-eliminated);
    delta.addExecution(costModel.getInterleaveCost(
                           group.nodes.front()->getResult(0).getType()),
                       eliminated);
  } else {
    assert(group.nodes.size() >= 2 && "narrow group must end in a store");
    unsigned packTreeCount = 1;
    llvm::DenseSet<Value> packedResults;
    packedResults.insert(group.nodes.front()->getResult(0));

    for (Operation *op :
         ArrayRef<Operation *>(group.nodes).drop_front().drop_back()) {
      delta += costModel.estimateOperation(*op).scaled(-eliminated);

      // The conversion results share the first vdintlv tree. Each independent
      // narrow vector operand needs another tree because rewriteNarrowBatch
      // packs that operand separately.
      for (Value operand : op->getOperands()) {
        if (operand.getType() == op->getResult(0).getType() &&
            !packedResults.contains(operand))
          ++packTreeCount;
      }
      packedResults.insert(op->getResult(0));
    }
    delta.addExecution(costModel.getDeInterleaveCost(
                           group.nodes.front()->getResult(0).getType()),
                       eliminated * static_cast<int64_t>(packTreeCount));
    delta +=
        costModel.estimateOperation(*group.nodes.back()).scaled(-eliminated);
  }

  unsigned batchCount = unrollFactor / group.factor;
  return delta.scaled(static_cast<int64_t>(batchCount));
}

static std::optional<SmallWidthMergePlan>
buildMergePlan(scf::ForOp forOp, unsigned maxMergeFactor,
               int64_t &nextGroupId) {
  SmallVector<SmallWidthGroup, 8> candidates =
      buildGroups(forOp, maxMergeFactor, nextGroupId);
  SmallWidthMergePlan plan{0, {}};
  llvm::DenseSet<Operation *> plannedOperations;
  for (SmallWidthGroup &group : candidates) {
    if (!hasCloneEquivalentScalars(group, forOp))
      continue;

    // Tree reduction can produce multiple narrowing roots that share one
    // elementwise/store tail. Select that tail once: otherwise it is rewritten
    // and subtracted from the cost model more than once.
    if (llvm::any_of(group.nodes,
                     [&plannedOperations](Operation *const &operation) {
                       return plannedOperations.contains(operation);
                     }))
      continue;
    plannedOperations.insert(group.nodes.begin(), group.nodes.end());

    plan.unrollFactor = std::max(plan.unrollFactor, group.factor);
    plan.groups.push_back(std::move(group));
  }

  if (plan.groups.empty() || !canUnrollLoop(forOp, plan.unrollFactor))
    return std::nullopt;

  AVECostModel costModel(*forOp.getOperation());
  // Throughput compares the same factor-iteration window before and after.
  // Issue-queue parallelism keeps the original one-iteration body separate,
  // because the unrolled body exposes fewer independent loop iterations.
  AVEPipelineCost originalIteration = costModel.estimateLoop(forOp);
  AVEPipelineCost before =
      originalIteration.scaled(static_cast<int64_t>(plan.unrollFactor));
  AVEPipelineCost delta;
  for (const SmallWidthGroup &group : plan.groups)
    delta += estimateGroupDelta(group, plan.unrollFactor, costModel);
  AVEPipelineCost after = before;
  after += delta;
  if (!costModel.isProfitable(originalIteration, before, after))
    return std::nullopt;
  return plan;
}

static void annotateGroups(ArrayRef<SmallWidthGroup> groups,
                           OpBuilder &builder) {
  // group/node identify the original chain. The unroll callback adds clone,
  // allowing collection by (group, node, clone) instead of operation order.
  for (const SmallWidthGroup &group : groups) {
    for (auto [node, op] : llvm::enumerate(group.nodes)) {
      op->setAttr(kGroupAttr, builder.getI64IntegerAttr(group.id));
      op->setAttr(kNodeAttr, builder.getI64IntegerAttr(node));
    }
  }
}

static LogicalResult optimizeLoop(scf::ForOp forOp, unsigned maxMergeFactor,
                                  int64_t &nextGroupId,
                                  PatternRewriter &rewriter) {
  std::optional<SmallWidthMergePlan> plan =
      buildMergePlan(forOp, maxMergeFactor, nextGroupId);
  if (!plan)
    return failure();

  unsigned unrollFactor = plan->unrollFactor;
  annotateGroups(plan->groups, rewriter);
  Block *originalParentBlock = forOp->getBlock();
  auto annotateClone = [](unsigned cloneIndex, Operation *const &operation,
                          OpBuilder builder) {
    Operation &op = *operation;
    if (op.hasAttr(kGroupAttr))
      op.setAttr(kCloneAttr, builder.getI64IntegerAttr(cloneIndex));
  };
  auto unrollResult = loopUnrollByFactor(forOp, unrollFactor, annotateClone);
  if (failed(unrollResult))
    return failure();

  Block *unrolledBody = originalParentBlock;
  if (unrollResult->mainLoopOp)
    unrolledBody = unrollResult->mainLoopOp->getBody();

  // Load groups are rewritten first so their users retain the original
  // conversion and wide-compute structure.
  [[maybe_unused]] unsigned successfulMerges = 0;
  for (GroupKind kind : {GroupKind::Load, GroupKind::NarrowStore}) {
    for (const SmallWidthGroup &group : plan->groups) {
      if (group.kind != kind)
        continue;
      auto instances =
          collectGroupInstances(*unrolledBody, group, unrollFactor);
      if (!instances)
        continue;
      // A factor-4 unroll can contain factor-2 groups. Process those as clone
      // pairs [0, 1] and [2, 3], preserving each group's natural width.
      for (unsigned batchStart = 0; batchStart < unrollFactor;
           batchStart += group.factor) {
        if (group.kind == GroupKind::Load) {
          SmallVector<Operation *, 4> loads;
          for (unsigned clone = batchStart; clone < batchStart + group.factor;
               ++clone)
            loads.push_back((*instances)[0][clone]);
          bool rewritten = rewriteLoadBatch(loads, group.factor, rewriter);
          assert(rewritten && "prevalidated load merge must succeed");
          successfulMerges += rewritten;
          continue;
        }

        SmallVector<SmallVector<Operation *, 4>, 4> nodesByClone;
        for (unsigned clone = batchStart; clone < batchStart + group.factor;
             ++clone) {
          SmallVector<Operation *, 4> nodes;
          for (ArrayRef<Operation *> nodeInstances : *instances)
            nodes.push_back(nodeInstances[clone]);
          nodesByClone.push_back(std::move(nodes));
        }
        bool rewritten =
            rewriteNarrowBatch(nodesByClone, group.factor, rewriter);
        assert(rewritten && "prevalidated narrow merge must succeed");
        successfulMerges += rewritten;
      }
    }
  }
  assert(successfulMerges != 0 && "merge plan must produce at least one merge");
  return success();
}

struct aveLoopOptimizePass
    : public impl::AveLoopOptimizeBase<aveLoopOptimizePass> {
  using Base::Base;

  void runOnOperation() override {
    // Supported shapes:
    //   narrow load -> widening conversion
    //   narrowing conversion -> supported narrow elementwise ops ->
    //   masked_store
    // The first path merges loads and keeps wide computation independent; the
    // second packs the narrow computation and its final store.
    // The pass only rewrites innermost VF loops with provably adjacent accesses
    // and complete clone groups. Dynamic/nonlinear addresses, cross-lane
    // chains, unsupported masks/types and continuous ONEPT stores remain
    // unchanged.
    if (maxSmallWidthMergeFactor != 2 && maxSmallWidthMergeFactor != 4) {
      getOperation().emitError()
          << "max-small-width-merge-factor must be 2 or 4";
      return signalPassFailure();
    }

    auto funcOp = getOperation();
    if (!hivm::isVF(funcOp))
      return;

    // Normalize partial data tails first. Both the small-width merge and the
    // legacy fallback then analyze the same complete-iteration main loop.
    RewritePatternSet peelPatterns(&getContext());
    peelPatterns.add<PeelEpiloguePattern>(&getContext());
    if (failed(applyPatternsGreedily(funcOp, std::move(peelPatterns))))
      return signalPassFailure();

    SmallVector<scf::ForOp, 8> loops;
    funcOp.walk([&](scf::ForOp forOp) {
      if (isInnermostLoop(forOp))
        loops.push_back(forOp);
    });

    PatternRewriter rewriter(&getContext());
    int64_t nextGroupId = 0;
    for (scf::ForOp forOp : loops) {
      if (!forOp || !forOp->getBlock())
        continue;

      // HoistVstas cannot yet carry one continuous ONEPT stream across unrolled
      // clones. Preserve the original loop until that state can be shared.
      // The loop can't be unrolled both in original and fallback cases if this
      // check fires so skip such forOp's
      if (hasContinuousOnePointStore(forOp))
        continue;

      if (failed(optimizeLoop(forOp, maxSmallWidthMergeFactor, nextGroupId,
                              rewriter))) {
        removeTemporaryAttrs(*forOp.getOperation());
        forOp->setAttr(kLegacyFallbackAttr, rewriter.getUnitAttr());
      }
    }

    // The cost model controls only the new merge. If it rejects a plan, retain
    // the pass's pre-existing widening-unroll behavior on the peeled main loop.
    RewritePatternSet fallbackPatterns(&getContext());
    fallbackPatterns.add<LegacyWideVextfUnrollPattern>(&getContext());
    if (failed(applyPatternsGreedily(funcOp, std::move(fallbackPatterns))))
      return signalPassFailure();

    removeTemporaryAttrs(*funcOp.getOperation());

    RewritePatternSet canonicalizationPatterns(&getContext());
    scf::ForOp::getCanonicalizationPatterns(canonicalizationPatterns,
                                            &getContext());
    affine::AffineApplyOp::getCanonicalizationPatterns(canonicalizationPatterns,
                                                       &getContext());
    if (failed(
            applyPatternsGreedily(funcOp, std::move(canonicalizationPatterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> hivmave::createAveLoopOptimizePass() {
  return std::make_unique<aveLoopOptimizePass>();
}
