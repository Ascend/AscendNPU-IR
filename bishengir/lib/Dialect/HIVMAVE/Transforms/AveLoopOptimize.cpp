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
// The load and any selected narrow elementwise operations are merged. Each
// full-width conversion and computation remains independent. Factor-4
// widening uses a vintlv tree to recover four inputs.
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
// elementwise, layout and store deltas, then ranks profitable plans by their
// pipeline cost per original iteration.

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
#include <algorithm>
#include <cassert>
#include <functional>
#include <optional>
#include <tuple>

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
  VectorType narrowType;
  // Exactly the operations replaced by one packed batch. Values produced
  // outside this list are region inputs; users outside it are region outputs.
  SmallVector<Operation *, 8> nodes;
};

struct SmallWidthMergePlan {
  unsigned unrollFactor = 0;
  SmallVector<SmallWidthGroup, 8> groups;

  void addGroup(const SmallWidthGroup &group) {
    unrollFactor = std::max(unrollFactor, group.factor);
    groups.push_back(group);
  }
};

struct PackedAccess {
  Value base;
  SmallVector<Value, 1> indices;
};

using GroupInstances = SmallVector<SmallVector<Operation *, 4>, 8>;

static bool canBuildPackedAccess(MemRefType memrefType, ValueRange indices);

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

static bool canPackMask(Value value, int64_t lanes) {
  if (!isPgeMask(value, lanes))
    return false;
  // Each clone contributes a full slice of lanes. A partial prefix in each
  // slice cannot be represented as one longer prefix in the packed value.
  switch (value.getDefiningOp<VFPgeOp>().getPattern()) {
  case PgePattern::ALL:
  case PgePattern::ALLF:
    return true;
  case PgePattern::VL64:
    return lanes == 64;
  case PgePattern::VL128:
    return lanes == 128;
  default:
    return false;
  }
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

// Reject only explicit same-base accesses. This intentionally performs no
// alias analysis: distinct base SSA values are not compared further.
static bool hasLoadFromSameBase(scf::ForOp forOp, Value base) {
  bool found = false;
  forOp.walk([&](Operation *op) {
    Value loadBase;
    if (auto load = dyn_cast<VFLoadOp>(op))
      loadBase = load.getBase();
    else if (auto load = dyn_cast<memref::LoadOp>(op))
      loadBase = load.getMemRef();
    if (loadBase == base) {
      found = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

static bool hasStoreToSameBase(scf::ForOp forOp, Value base,
                               Operation *excluded = nullptr) {
  bool found = false;
  forOp.walk([&](Operation *op) {
    if (op == excluded)
      return WalkResult::advance();
    Value storeBase;
    if (auto store = dyn_cast<VFMaskedStoreOp>(op))
      storeBase = store.getBase();
    else if (auto store = dyn_cast<VFStoreWithStrideOp>(op))
      storeBase = store.getBase();
    else if (auto store = dyn_cast<VFUnalignedMaskedStoreOp>(op))
      storeBase = store.getBase();
    else if (auto store = dyn_cast<memref::StoreOp>(op))
      storeBase = store.getMemRef();
    if (storeBase == base) {
      found = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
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
    if (user->getBlock() != conversionOp->getBlock())
      return std::nullopt;
    if (auto store = dyn_cast<VFMaskedStoreOp>(user);
        store && store.getVal() == current) {
      if (!canPackMask(store.getMask(), narrowType.getNumElements()))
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

static std::optional<SmallVector<Operation *, 8>>
findNarrowLoadChain(const ConversionInfo &conversion, scf::ForOp forOp,
                    AveLoopAnalysis &loopAnalysis) {
  if (!conversion.widening)
    return std::nullopt;

  auto narrowType = dyn_cast<VectorType>(conversion.src.getType());
  if (!narrowType)
    return std::nullopt;

  SmallVector<Operation *, 8> nodes;
  Value current = conversion.src;
  while (true) {
    // Erasing a region operation is safe only when its result stays in the
    // single-use chain that ends at the widening conversion.
    if (!current.hasOneUse())
      return std::nullopt;
    Operation *operation = current.getDefiningOp();
    if (!operation || operation->getBlock() != forOp.getBody())
      return std::nullopt;

    if (auto load = dyn_cast<VFLoadOp>(operation)) {
      if (load.getPattern() != LoadDist::NORM || load.getRes1() ||
          !canBuildPackedAccess(load.getMemRefType(), load.getIndices()) ||
          loopAnalysis.analyzeAccessContinuity(
              load.getBase(), load.getIndices(), load.getMemRefType(),
              load.getVectorType()) != LoopAccessContinuity::Contiguous ||
          hasStoreToSameBase(forOp, load.getBase()))
        return std::nullopt;
      nodes.push_back(load);
      std::reverse(nodes.begin(), nodes.end());
      return nodes;
    }

    if (!isSupportedNarrowElementwise(*operation, narrowType) ||
        !hasSupportedOperands(*operation, narrowType))
      return std::nullopt;
    nodes.push_back(operation);

    // Follow the unique in-loop narrow dataflow predecessor. Other narrow
    // vector operands remain region inputs and are packed independently.
    Operation *predecessor = nullptr;
    for (Value operand : operation->getOperands()) {
      if (operand.getType() != narrowType)
        continue;
      Operation *candidate = operand.getDefiningOp();
      if (!candidate || candidate->getBlock() != forOp.getBody() ||
          (!isa<VFLoadOp>(candidate) &&
           !isSupportedNarrowElementwise(*candidate, narrowType)))
        continue;
      if (predecessor && predecessor != candidate)
        return std::nullopt;
      predecessor = candidate;
    }
    if (!predecessor)
      return std::nullopt;
    current = predecessor->getResult(0);
  }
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
  if (!first || !canPackMask(values.front(), expectedLanes))
    return false;
  return llvm::all_of(values.drop_front(), [&](Value value) {
    auto pge = value.getDefiningOp<VFPgeOp>();
    return pge && canPackMask(value, expectedLanes) &&
           pge.getPatternAttr() == first.getPatternAttr();
  });
}

static Value buildMergedMask(Value mask, unsigned factor, VectorType narrowType,
                             Location loc, PatternRewriter &rewriter) {
  auto pge = mask.getDefiningOp<VFPgeOp>();
  PgePattern pattern =
      pge.getPattern() == PgePattern::ALLF ? PgePattern::ALLF : PgePattern::ALL;
  VectorType maskType = VectorType::get({narrowType.getNumElements() * factor},
                                        rewriter.getI1Type());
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

static Value buildMergedOperand(ArrayRef<Value> values, VectorType narrowType,
                                unsigned factor,
                                DenseMap<Value, Value> &oldToMerged,
                                Location loc, PatternRewriter &rewriter) {
  auto vectorType = dyn_cast<VectorType>(values.front().getType());
  if (!vectorType)
    return values.front();

  if (vectorType == narrowType) {
    Value replacement = oldToMerged.lookup(values.front());
    bool allMapped = static_cast<bool>(replacement);
    for (Value value : values.drop_front()) {
      Value other = oldToMerged.lookup(value);
      if (!other || other != replacement) {
        allMapped = false;
        break;
      }
    }
    if (allMapped)
      return replacement;
    return packValues(values, narrowType, loc, rewriter);
  }

  assert(vectorType.getElementType().isInteger(1) &&
         "only narrow data and PGE masks are valid merged operands");
  return buildMergedMask(values.front(), factor, narrowType, loc, rewriter);
}

static bool
validateRegionBatch(ArrayRef<SmallVector<Operation *, 4>> nodesByClone,
                    unsigned factor, VectorType narrowType) {
  if (nodesByClone.size() != factor || nodesByClone.empty())
    return false;
  size_t nodeCount = nodesByClone.front().size();
  if (!nodeCount)
    return false;
  if (!isa<VFMaskedStoreOp>(nodesByClone.front().back()) &&
      !isa<VFLoadOp>(nodesByClone.front().front()))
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

  for (size_t node = 0; node < nodeCount; ++node) {
    Operation *first = nodesByClone.front()[node];
    if (isa<VFLoadOp>(first)) {
      if (node != 0 || cast<VFLoadOp>(first).getVectorType() != narrowType)
        return false;
      SmallVector<Operation *, 4> loads;
      for (unsigned clone = 0; clone < factor; ++clone)
        loads.push_back(nodesByClone[clone][node]);
      if (!validateLoadBatch(loads, factor))
        return false;
      continue;
    }

    if (auto store = dyn_cast<VFMaskedStoreOp>(first)) {
      if (node + 1 != nodeCount || store.getVal().getType() != narrowType)
        return false;
      SmallVector<Value, 4> storeMasks;
      for (unsigned clone = 0; clone < factor; ++clone) {
        auto otherStore = cast<VFMaskedStoreOp>(nodesByClone[clone][node]);
        if (otherStore.getVal().getType() != narrowType)
          return false;
        storeMasks.push_back(otherStore.getMask());
      }
      if (!areEquivalentPgeMasks(storeMasks, narrowType.getNumElements()))
        return false;
      continue;
    }

    if (!isSupportedNarrowElementwise(*first, narrowType) ||
        !hasSupportedOperands(*first, narrowType))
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
  return true;
}

static bool
rewriteRegionBatch(ArrayRef<SmallVector<Operation *, 4>> nodesByClone,
                   unsigned factor, VectorType narrowType,
                   PatternRewriter &rewriter) {
  if (!validateRegionBatch(nodesByClone, factor, narrowType))
    return false;

  VectorType packedType = VectorType::get(
      {narrowType.getNumElements() * factor}, narrowType.getElementType());
  DenseMap<Value, Value> oldToMerged;
  Value mergedValue;

  Operation *firstOperation = nodesByClone.front().front();
  bool hasPackedLoad = isa<VFLoadOp>(firstOperation);
  if (hasPackedLoad) {
    auto firstLoad = cast<VFLoadOp>(firstOperation);
    rewriter.setInsertionPoint(firstLoad);
    PackedAccess access = buildPackedAccess(
        firstLoad.getBase(), firstLoad.getIndices(), firstLoad.getMemRefType(),
        packedType.getNumElements(), firstLoad.getLoc(), rewriter);
    auto packedLoad = rewriter.create<VFLoadOp>(firstLoad.getLoc(), packedType,
                                                access.base, access.indices);
    copyNonTemporaryAttrs(*firstLoad.getOperation(),
                          *packedLoad.getOperation());
    mergedValue = packedLoad.getRes();
    for (unsigned clone = 0; clone < factor; ++clone) {
      auto load = cast<VFLoadOp>(nodesByClone[clone].front());
      oldToMerged[load.getRes()] = mergedValue;
    }
  }

  // Store-ending regions wait until every clone operand is available. Other
  // regions start with a wide load and are emitted before the first clone's
  // users, so their split results dominate every original use.
  bool storeEnding = isa<VFMaskedStoreOp>(nodesByClone.front().back());
  Operation *insertionAnchor =
      storeEnding ? nodesByClone.back().back() : nodesByClone.front().back();
  rewriter.setInsertionPoint(insertionAnchor);
  size_t nodeCount = nodesByClone.front().size();
  for (size_t node = hasPackedLoad ? 1 : 0; node < nodeCount; ++node) {
    Operation *first = nodesByClone.front()[node];
    if (isa<VFMaskedStoreOp>(first))
      break;

    IRMapping mapping;
    for (unsigned operandIndex = 0; operandIndex < first->getNumOperands();
         ++operandIndex) {
      SmallVector<Value, 4> values;
      for (unsigned clone = 0; clone < factor; ++clone)
        values.push_back(nodesByClone[clone][node]->getOperand(operandIndex));
      Value replacement = buildMergedOperand(
          values, narrowType, factor, oldToMerged, first->getLoc(), rewriter);
      mapping.map(first->getOperand(operandIndex), replacement);
    }

    Operation *mergedOp = rewriter.clone(*first, mapping);
    mergedOp->getResult(0).setType(packedType);
    removeTemporaryAttrs(*mergedOp);
    mergedValue = mergedOp->getResult(0);
    for (unsigned clone = 0; clone < factor; ++clone)
      oldToMerged[nodesByClone[clone][node]->getResult(0)] = mergedValue;
  }

  if (auto firstStore =
          dyn_cast<VFMaskedStoreOp>(nodesByClone.front().back())) {
    SmallVector<Value, 4> storeValues;
    for (unsigned clone = 0; clone < factor; ++clone) {
      auto store = cast<VFMaskedStoreOp>(nodesByClone[clone].back());
      storeValues.push_back(store.getVal());
    }
    mergedValue =
        buildMergedOperand(storeValues, narrowType, factor, oldToMerged,
                           firstStore.getLoc(), rewriter);
    Value mergedMask = buildMergedMask(firstStore.getMask(), factor, narrowType,
                                       firstStore.getLoc(), rewriter);
    PackedAccess access = buildPackedAccess(
        firstStore.getBase(), firstStore.getIndices(),
        firstStore.getMemRefType(), packedType.getNumElements(),
        firstStore.getLoc(), rewriter);
    Operation *newStore = rewriter.create<VFMaskedStoreOp>(
        firstStore.getLoc(), access.base, access.indices, mergedMask,
        mergedValue);
    copyNonTemporaryAttrs(*firstStore.getOperation(), *newStore);
  } else {
    if (!mergedValue)
      return false;
    SmallVector<Value, 4> leaves = splitPackedValue(
        mergedValue, factor, nodesByClone.front().back()->getLoc(), rewriter);
    if (leaves.size() != factor)
      return false;
    for (unsigned clone = 0; clone < factor; ++clone) {
      Value result = nodesByClone[clone].back()->getResult(0);
      result.replaceAllUsesWith(leaves[clone]);
    }
  }

  // Remove original operations from region outputs back to region inputs so
  // their remaining intra-region uses disappear before their producers.
  for (size_t node = nodeCount; node-- > 0;) {
    for (unsigned clone = 0; clone < factor; ++clone)
      rewriter.eraseOp(nodesByClone[clone][node]);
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
  for (Operation &operation : forOp.getBody()->without_terminator()) {
    auto conversion = getConversionInfo(operation, maxMergeFactor);
    if (!conversion)
      continue;

    if (conversion->widening) {
      auto nodes = findNarrowLoadChain(*conversion, forOp, loopAnalysis);
      if (!nodes)
        continue;
      groups.push_back({nextGroupId++, conversion->factor,
                        cast<VectorType>(conversion->src.getType()),
                        SmallVector<Operation *, 8>(*nodes)});
      continue;
    }

    auto chain = findNarrowStoreChain(*conversion);
    if (!chain)
      continue;
    auto store = cast<VFMaskedStoreOp>(chain->back());
    if ((store.getPattern() != StoreDist::NORM_B8 &&
         store.getPattern() != StoreDist::NORM_B16) ||
        hasLoadFromSameBase(forOp, store.getBase()) ||
        hasStoreToSameBase(forOp, store.getBase(), store) ||
        !canBuildPackedAccess(store.getMemRefType(), store.getIndices()) ||
        loopAnalysis.analyzeAccessContinuity(
            store.getBase(), store.getIndices(), store.getMemRefType(),
            cast<VectorType>(store.getVal().getType())) !=
            LoopAccessContinuity::Contiguous)
      continue;

    // The narrowing conversion stays full-width work. Every following narrow
    // operation, including the store, can belong to a packed region.
    ArrayRef<Operation *> nodes = ArrayRef<Operation *>(*chain).drop_front();
    groups.push_back({nextGroupId++, conversion->factor, conversion->dstType,
                      SmallVector<Operation *, 8>(nodes)});
  }
  return groups;
}

static bool hasSupportedRegionOperands(const SmallWidthGroup &group,
                                       scf::ForOp forOp) {
  bool storeEnding = isa<VFMaskedStoreOp>(group.nodes.back());
  llvm::DenseSet<Value> regionResults;
  for (Operation *operation : group.nodes)
    for (Value result : operation->getResults())
      regionResults.insert(result);

  for (Operation *operation : group.nodes) {
    if (!isa<AVEElementwiseOp>(operation))
      continue;
    for (Value operand : operation->getOperands()) {
      if (isa<VectorType>(operand.getType())) {
        if (operand.getType() != group.narrowType &&
            !canPackMask(operand, group.narrowType.getNumElements()))
          return false;
        // A non-store region is emitted before the first clone's users. Only
        // loop-invariant external vectors are available at that point in every
        // clone. Store-ending regions pack at their last clone instead.
        if (!storeEnding && operand.getType() == group.narrowType &&
            !regionResults.contains(operand) &&
            !forOp.isDefinedOutsideOfLoop(operand))
          return false;
        continue;
      }

      // One packed op has only one scalar operand. A scalar computed from the
      // IV would differ between clones, so only loop-invariant values or
      // constants that can be proven equivalent after unrolling are accepted.
      if (forOp.isDefinedOutsideOfLoop(operand))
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
  unsigned packTreeCount = 0;
  llvm::DenseSet<Value> packedResults;

  for (Operation *op : group.nodes) {
    delta += costModel.estimateOperation(*op).scaled(-eliminated);
    if (auto load = dyn_cast<VFLoadOp>(op)) {
      // A wide load produces the region's first packed value directly.
      packedResults.insert(load.getRes());
      continue;
    }
    if (auto store = dyn_cast<VFMaskedStoreOp>(op)) {
      if (!packedResults.contains(store.getVal()))
        ++packTreeCount;
      continue;
    }

    // Each narrow vector operand not produced by an earlier operation in this
    // region needs the same vdintlv tree that the rewrite will emit.
    for (Value operand : op->getOperands()) {
      if (operand.getType() == group.narrowType &&
          !packedResults.contains(operand))
        ++packTreeCount;
    }
    packedResults.insert(op->getResult(0));
  }

  delta.addExecution(costModel.getDeInterleaveCost(group.narrowType),
                     eliminated * static_cast<int64_t>(packTreeCount));
  if (!isa<VFMaskedStoreOp>(group.nodes.back())) {
    // A non-store region must restore narrow values for its external users.
    delta.addExecution(costModel.getInterleaveCost(group.narrowType),
                       eliminated);
  }

  unsigned batchCount = unrollFactor / group.factor;
  return delta.scaled(static_cast<int64_t>(batchCount));
}

using PlanScore = std::tuple<float, float, double>;

static PlanScore getPlanScore(const SmallWidthMergePlan &plan,
                              const AVEPipelineCost &after) {
  float factor = static_cast<float>(plan.unrollFactor);
  return {after.bottleneck() / factor, after.totalThroughput() / factor,
          static_cast<double>(after.totalInstructionCount()) / factor};
}

static std::optional<SmallWidthMergePlan>
buildMergePlan(scf::ForOp forOp, unsigned maxMergeFactor,
               int64_t &nextGroupId) {
  const SmallVector<SmallWidthGroup, 8> candidates =
      buildGroups(forOp, maxMergeFactor, nextGroupId);
  llvm::DenseSet<std::tuple<unsigned, ArrayRef<Operation *>>> seenGroups;
  SmallVector<const SmallWidthGroup *, 8> eligibleGroups;

  for (const SmallWidthGroup &group : candidates) {
    // Multiple narrowing roots can produce the same region. A factor that
    // cannot unroll the loop remains illegal in every superset as well.
    if (!seenGroups.insert({group.factor, group.nodes}).second ||
        !hasSupportedRegionOperands(group, forOp) ||
        !canUnrollLoop(forOp, group.factor))
      continue;
    eligibleGroups.push_back(&group);
  }
  if (eligibleGroups.empty())
    return std::nullopt;

  AVECostModel costModel(*forOp.getOperation());
  AVEPipelineCost originalIteration = costModel.estimateLoop(forOp);
  std::optional<SmallWidthMergePlan> bestPlan;
  std::optional<PlanScore> bestScore;

  // Branch exploration and complete-plan evaluation have independent limits.
  // In particular, empty or overlapping leaves cannot cause unbounded search.
  constexpr unsigned searchBranchBudget = 1024;
  constexpr unsigned planEvaluationBudget = 64;
  unsigned remainingSearchBranches = searchBranchBudget;
  unsigned remainingPlanEvaluations = planEvaluationBudget;

  auto evaluatePlan = [&](const SmallWidthMergePlan &candidate) {
    assert(!candidate.groups.empty() && "cannot evaluate an empty plan");
    --remainingPlanEvaluations;
    if (!canUnrollLoop(forOp, candidate.unrollFactor))
      return;

    // Throughput compares the same factor-iteration window before and after.
    // Issue-queue parallelism keeps the original one-iteration body separate.
    AVEPipelineCost before =
        originalIteration.scaled(static_cast<int64_t>(candidate.unrollFactor));
    AVEPipelineCost delta;
    for (const SmallWidthGroup &group : candidate.groups)
      delta += estimateGroupDelta(group, candidate.unrollFactor, costModel);
    AVEPipelineCost after = before;
    after += delta;
    if (!costModel.isProfitable(originalIteration, before, after))
      return;

    PlanScore score = getPlanScore(candidate, after);
    // Strict comparison keeps the first plan on an exact tie.
    if (bestScore && !(score < *bestScore))
      return;
    bestScore = score;
    bestPlan = candidate;
  };

  SmallWidthMergePlan currentPlan;
  llvm::DenseSet<Operation *> selectedOperations;
  std::function<void(size_t)> search = [&](size_t index) {
    if (!remainingSearchBranches || !remainingPlanEvaluations)
      return;
    --remainingSearchBranches;
    if (index == eligibleGroups.size()) {
      if (!currentPlan.groups.empty())
        evaluatePlan(currentPlan);
      return;
    }

    const SmallWidthGroup &group = *eligibleGroups[index];
    if (llvm::none_of(group.nodes, [&](Operation *op) {
          return selectedOperations.contains(op);
        })) {
      unsigned previousUnrollFactor = currentPlan.unrollFactor;
      selectedOperations.insert(group.nodes.begin(), group.nodes.end());
      currentPlan.addGroup(group);
      search(index + 1);
      currentPlan.groups.pop_back();
      currentPlan.unrollFactor = previousUnrollFactor;
      for (Operation *op : group.nodes)
        selectedOperations.erase(op);
    }
    search(index + 1);
  };
  search(0);
  return bestPlan;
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

  [[maybe_unused]] unsigned successfulMerges = 0;
  for (const SmallWidthGroup &group : plan->groups) {
    auto instances = collectGroupInstances(*unrolledBody, group, unrollFactor);
    if (!instances)
      continue;
    // A factor-4 unroll can contain factor-2 groups. Process those as clone
    // pairs [0, 1] and [2, 3], preserving each group's natural width.
    for (unsigned batchStart = 0; batchStart < unrollFactor;
         batchStart += group.factor) {
      SmallVector<SmallVector<Operation *, 4>, 4> nodesByClone;
      for (unsigned clone = batchStart; clone < batchStart + group.factor;
           ++clone) {
        SmallVector<Operation *, 4> nodes;
        for (ArrayRef<Operation *> nodeInstances : *instances)
          nodes.push_back(nodeInstances[clone]);
        nodesByClone.push_back(std::move(nodes));
      }
      bool rewritten = rewriteRegionBatch(nodesByClone, group.factor,
                                          group.narrowType, rewriter);
      assert(rewritten && "prevalidated region merge must succeed");
      successfulMerges += rewritten;
    }
  }
  assert(successfulMerges != 0 && "merge plan must produce at least one merge");
  return success();
}

struct aveLoopOptimizePass
    : public impl::AveLoopOptimizeBase<aveLoopOptimizePass> {
  using Base::Base;

  void runOnOperation() override {
    // Supported narrow dataflow chains:
    //   narrow load -> supported narrow elementwise ops -> widening conversion
    //   narrowing conversion -> supported narrow elementwise ops ->
    //   masked_store
    // Only the maximal load-starting and store-ending chains are merge
    // candidates. Wide loads/stores and pack/split trees implement their
    // boundaries. The pass only rewrites innermost VF loops with provably
    // adjacent accesses and complete clone groups. Dynamic/nonlinear addresses,
    // cross-lane chains, unsupported masks/types and continuous ONEPT stores
    // remain unchanged.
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
