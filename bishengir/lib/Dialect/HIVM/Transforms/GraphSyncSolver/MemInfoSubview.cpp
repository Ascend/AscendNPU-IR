//===- MemInfoSubview.cpp - Graph Sync Solver -----------------------------===//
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
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/MemInfo.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CheckedArithmetic.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <numeric>

namespace mlir::hivm::syncsolver {

using Dimension = SubviewInfo::Dimension;
using Dimensions = llvm::SmallVector<Dimension, 0>;

//===----------------------------------------------------------------------===//
// Subview construction
//===----------------------------------------------------------------------===//

// A negative step moves back by at least count - 1 positions. If the
// last index would be negative, every valid nonzero step is positive.
static bool mustStepForward(std::optional<int64_t> start, int64_t count) {
  return count > 1 && start && start.value() < count - 1;
}

// Each source axis has the form C + sum(k_s * s) + stride * i. Substituting
// start + step * j for i adds stride * start to C or to the symbolic sum,
// and multiplies the stride by step. Repeat from the source to the leaf.
// An unknown stride invalidates only this axis, including all descendants.
SubviewInfo::Dimension SubviewInfo::Dimension::compose(OpFoldResult start,
                                                       OpFoldResult count,
                                                       OpFoldResult step,
                                                       bool isLeaf) const {
  Dimension result = *this;
  result.size = getConstantIntValue(count).value_or(ShapedType::kDynamic);
  result.stride = ShapedType::kDynamic;

  // A singleton only uses index zero, even if its step is dynamic.
  auto stepValue = getConstantIntValue(step);
  if (result.size == 1 && !stepValue) {
    stepValue = 1;
  }

  // At the leaf, a dynamic positive step selects a subset of all
  // remaining parent indices. Keep its start and omit the upper bound.
  auto index = getConstantIntValue(start);
  if (isLeaf && !stepValue && mustStepForward(index, result.size)) {
    stepValue = 1;
    result.size = ShapedType::kDynamic;
  }

  if (stride <= 0 || !stepValue || stepValue.value() <= 0) {
    return result;
  }

  if (index) {
    auto sum = llvm::checkedMulAdd(index.value(), stride, offset);
    if (!sum)
      return result;

    result.offset = sum.value();
  } else {
    // Combine repeated uses of the same SSA offset into one coefficient.
    auto symbol = cast<Value>(start);
    auto it = llvm::find_if(
        result.terms, [&](const auto &term) { return term.first == symbol; });
    if (it == result.terms.end()) {
      result.terms.emplace_back(symbol, stride);
    } else {
      auto sum = llvm::checkedAdd(it->second, stride);
      if (!sum)
        return result;

      it->second = sum.value();
    }
  }

  result.stride = llvm::checkedMul(stride, stepValue.value())
                      .value_or(ShapedType::kDynamic);
  return result;
}

namespace {
struct ComposedChain {
  Dimensions leaf;
  SmallVector<Dimensions, 1> ancestors;
};
} // namespace

// Compose the leaf in source coordinates. When requested, also retain
// each ancestor so a later dynamic step cannot hide a disjoint parent.
static ComposedChain composeChain(ArrayRef<memref::SubViewOp> chain,
                                  bool keepAncestors) {
  auto parent = chain.back();
  int64_t rank = parent.getSourceType().getRank();
  ComposedChain result;
  result.leaf.resize(rank);

  // Walk the leaf-first chain backwards. Each retained axis keeps its
  // original source index even when a layer drops earlier dimensions.
  SmallVector<unsigned> axes(rank);
  std::iota(axes.begin(), axes.end(), 0);
  for (auto [index, layer] : llvm::enumerate(llvm::reverse(chain))) {
    bool isLeaf = index + 1 == chain.size();
    auto subviewOp = layer;
    auto offsets = subviewOp.getMixedOffsets();
    auto sizes = subviewOp.getMixedSizes();
    auto strides = subviewOp.getMixedStrides();
    auto dropped = subviewOp.getDroppedDims();

    unsigned numRetainedDims = 0;
    for (unsigned i = 0; i < axes.size(); ++i) {
      unsigned axis = axes[i];
      auto &dimension = result.leaf[axis];
      dimension = dimension.compose(offsets[i], sizes[i], strides[i], isLeaf);

      // A dropped dimension stays fixed in the source coordinate system.
      if (!dropped[i]) {
        axes[numRetainedDims++] = axis;
      }
    }

    axes.resize(numRetainedDims);
    if (keepAncestors && !isLeaf) {
      result.ancestors.push_back(result.leaf);
    }
  }

  return result;
}

static std::optional<SubviewInfo>
composeSubviewInfo(Value source, ArrayRef<memref::SubViewOp> chain) {
  if (chain.empty()) {
    return std::nullopt;
  }

  SubviewInfo subviewInfo;
  subviewInfo.source = source;
  subviewInfo.chain.assign(chain.begin(), chain.end());
  subviewInfo.dimensions = composeChain(chain, /*keepAncestors=*/false).leaf;
  return subviewInfo;
}

std::optional<SubviewInfo> SubviewInfo::tryGet(Value source,
                                               ArrayRef<Value> path) {
  Chain chain;
  for (auto value : path) {
    auto subviewOp = value.getDefiningOp<memref::SubViewOp>();
    if (!subviewOp)
      return std::nullopt;
    chain.push_back(subviewOp);
  }

  return composeSubviewInfo(source, chain);
}

std::optional<SubviewInfo> SubviewInfo::tryGet(Value value) {
  Chain chain;
  while (true) {
    if (auto subviewOp = value.getDefiningOp<memref::SubViewOp>()) {
      chain.emplace_back(subviewOp);
      value = subviewOp.getSource();
      continue;
    }

    // Ranked casts preserve the coordinate system of the subview chain.
    auto castOp = value.getDefiningOp<memref::CastOp>();
    if (!castOp || !isa<MemRefType>(castOp.getSource().getType()) ||
        !isa<MemRefType>(value.getType())) {
      break;
    }
    value = castOp.getSource();
  }

  return composeSubviewInfo(value, chain);
}

//===----------------------------------------------------------------------===//
// Bounding boxes
//===----------------------------------------------------------------------===//

// A default dimension covers the whole axis. Tighten it only when the
// child interval can be mapped back with a known direction.
static Dimension encloseAxis(int64_t extent, int64_t count,
                             std::optional<int64_t> start,
                             std::optional<int64_t> step,
                             const Dimension &child) {
  // The child is a contiguous interval or the full axis. Its size alone
  // determines the distance from the first index to the last.
  assert(child.stride == 1 && child.terms.empty() &&
         "expected a contiguous child interval");

  if (extent <= 0 || count <= 0) {
    return Dimension();
  }

  if (!step && count != 1 && !mustStepForward(start, count)) {
    return Dimension();
  }

  int64_t first = start.value_or(0);
  int64_t minStep = step.value_or(1);
  if (first < 0 || first >= extent || minStep <= 0) {
    return Dimension();
  }

  // The last element must fit, so start + (count-1)*step < extent.
  // With an unknown start, reserve space for the rows after high.
  int64_t maxStep = minStep;
  if (!step && count > 1) {
    maxStep = (extent - 1 - first) / (count - 1);
  }

  int64_t high = count - 1;
  if (child.size > 0) {
    high = child.offset + child.size - 1;
  }

  __int128 low = first + static_cast<__int128>(child.offset) * minStep;
  __int128 upper = static_cast<__int128>(extent - 1) -
                   static_cast<__int128>(count - 1 - high) * minStep;
  if (start) {
    upper = first + static_cast<__int128>(high) * maxStep;
  }

  Dimension result;
  if (low <= upper && upper < extent) {
    result.offset = static_cast<int64_t>(low);
    result.size = static_cast<int64_t>(upper - low + 1);
  }
  return result;
}

// Propagate a bounding box from the leaf back to the source. This complements
// forward composition when a dynamic step hides the exact progression.
static Dimensions enclosingBox(ArrayRef<memref::SubViewOp> chain) {
  Dimensions box;
  const Dimension fullAxis;
  for (auto subviewOp : chain) {
    auto offsets = subviewOp.getMixedOffsets();
    auto sizes = subviewOp.getMixedSizes();
    auto strides = subviewOp.getMixedStrides();
    auto dropped = subviewOp.getDroppedDims();

    Dimensions parent(sizes.size());
    unsigned numRetainedDims = 0;
    for (unsigned i = 0; i < sizes.size(); ++i) {
      const auto &child =
          box.empty() || dropped[i] ? fullAxis : box[numRetainedDims++];
      int64_t count =
          getConstantIntValue(sizes[i]).value_or(ShapedType::kDynamic);
      parent[i] = encloseAxis(subviewOp.getSourceType().getDimSize(i), count,
                              getConstantIntValue(offsets[i]),
                              getConstantIntValue(strides[i]), child);
    }

    box = std::move(parent);
  }
  return box;
}

// Each child is contained in every ancestor. A dynamic child offset
// can obscure a separation that is still visible in the parent bounds.
static SmallVector<Dimensions, 1> getBounds(ArrayRef<memref::SubViewOp> chain) {
  auto [leaf, bounds] = composeChain(chain, /*keepAncestors=*/true);
  bounds.push_back(leaf);
  bounds.push_back(enclosingBox(chain));
  return bounds;
}

//===----------------------------------------------------------------------===//
// Dimension intersection
//===----------------------------------------------------------------------===//

// Extended Euclid for coprime positive strides. Intermediate coefficients
// and products of two signed 64-bit coordinates fit in 128 bits.
static int64_t inverseModulo(int64_t value, int64_t modulus) {
  __int128 x = 1, y = 0;
  while (modulus) {
    int64_t q = value / modulus;
    value %= modulus;
    std::swap(value, modulus);
    x -= q * y;
    std::swap(x, y);
  }
  return static_cast<int64_t>(x);
}

// Cancel the common part of each coefficient only for an invariant SSA
// value. For example, 6*x and 2*x leave 4*x on the first side. Across a
// backedge where x changes, the two bindings remain independent.
static int64_t positiveResidualGCD(const Dimension &lhs, const Dimension &rhs,
                                   const MemConflictContext &context) {
  int64_t divisor = 0;
  for (const auto &entry : lhs.terms) {
    auto symbol = entry.first;
    int64_t scale = entry.second;

    if (context.relation && context.relation->canCancel(symbol)) {
      auto it = llvm::find_if(
          rhs.terms, [&](const auto &term) { return term.first == symbol; });
      if (it != rhs.terms.end()) {
        scale -= it->second;
      }
    }

    if (scale > 0) {
      divisor = std::gcd(divisor, scale);
    }
  }
  return divisor;
}

// Keep the two directions separate. A zero GCD on one side means only
// the other side can move after cancellation.
static std::pair<int64_t, int64_t>
getResidualGCDs(const Dimension &lhs, const Dimension &rhs,
                const MemConflictContext &context) {
  return std::make_pair(positiveResidualGCD(lhs, rhs, context),
                        positiveResidualGCD(rhs, lhs, context));
}

static bool disjointProgressions(const Dimension &early, const Dimension &late,
                                 __int128 gap) {
  // With strides a and b, a shared coordinate requires a*i = gap + b*j.
  // Thus gcd(a, b) must divide gap. After dividing by g = gcd(a, b),
  // b/g has an inverse modulo a/g because the reduced strides are coprime.
  int64_t divisor = std::gcd(early.stride, late.stride);
  if (gap % divisor != 0) {
    return true;
  }

  // Take the least nonnegative residue j = -(gap/g) * inverse(b/g) mod
  // (a/g). Adding a/g to j increases i by b/g. Since gap >= 0, the first
  // j also gives the least nonnegative i. Check i < size via a*i < a*size
  // to avoid division. An unknown size omits only its own upper bound.
  int64_t period = early.stride / divisor;
  __int128 j = 0;
  if (period > 1 && gap != 0) {
    int64_t inverse = inverseModulo(late.stride / divisor, period);
    j = (-(gap / divisor) * inverse) % period;
    if (j < 0) {
      j += period;
    }
  }

  return (late.size >= 0 && j >= late.size) ||
         (early.size >= 0 &&
          gap + j * late.stride >=
              static_cast<__int128>(early.size) * early.stride);
}

bool SubviewInfo::Dimension::isDisjoint(
    const Dimension &other, const MemConflictContext &context) const {
  if (size == 0 || other.size == 0) {
    return true;
  }

  if (stride <= 0 || other.stride <= 0) {
    return false;
  }

  const auto &early = offset <= other.offset ? *this : other;
  const auto &late = offset <= other.offset ? other : *this;
  __int128 gap = static_cast<__int128>(late.offset) - early.offset;

  // When all symbolic translations cancel, the fixed progressions suffice.
  auto [earlyResidualGCD, lateResidualGCD] =
      getResidualGCDs(early, late, context);
  int64_t period = std::gcd(earlyResidualGCD, lateResidualGCD);
  if (period == 0) {
    return disjointProgressions(early, late, gap);
  }

  // Uncancelled translations shift the gap by multiples of period.
  // If the nearest shifts on both sides of zero miss the spans,
  // all farther shifts miss too. Ignore strides of singleton axes.
  int64_t divisor = period;
  if (early.size != 1) {
    divisor = std::gcd(divisor, early.stride);
  }
  if (late.size != 1) {
    divisor = std::gcd(divisor, late.stride);
  }
  if (gap % divisor != 0) {
    return true;
  }

  // If only the earlier slice moves, the first positive displacement
  // is at least min(period, stride). The later slice may fit entirely
  // between zero and that first possible displacement.
  if (lateResidualGCD == 0 && gap > 0 && late.size > 0) {
    __int128 last = gap + static_cast<__int128>(late.size - 1) * late.stride;
    if (last < period && last < early.stride) {
      return true;
    }
  }

  if (early.size < 0) {
    return false;
  }

  __int128 earlySpan = static_cast<__int128>(early.size - 1) * early.stride;

  // Subview starts are nonnegative. If only the later slice can
  // move, its nearest possible start is its constant offset.
  if (earlyResidualGCD == 0) {
    return earlySpan < gap;
  }

  __int128 residue = gap % period;
  return earlySpan < residue && late.size >= 0 &&
         static_cast<__int128>(late.size - 1) * late.stride < period - residue;
}

//===----------------------------------------------------------------------===//
// Source coordinate compatibility
//===----------------------------------------------------------------------===//

static bool hasSeparateSlots(MemRefType type, const PointerLikeInfo &pointer) {
  ArrayRef<int64_t> addresses = pointer.addresses;

  // For rotating slots, compare each distinct base pair in bits. The element
  // count bounds the physical span only for a dense layout. Partial overlap
  // can make different relative coordinates refer to the same address.
  if (!type.getLayout().isIdentity() || !pointer.allocateSize ||
      pointer.allocateSize.value() < 0) {
    return false;
  }

  for (auto [i, base] : llvm::enumerate(addresses)) {
    if (base == ShapedType::kDynamic) {
      return false;
    }

    for (int64_t other : addresses.take_front(i)) {
      if (base != other &&
          static_cast<__int128>(std::max(base, other)) - std::min(base, other) <
              pointer.allocateSize.value()) {
        return false;
      }
    }
  }
  return true;
}

// Disjoint source coordinates imply disjoint addresses only if the same
// coordinate map applies to both accesses, or their storage is separate.
bool SubviewInfo::canCompareSourceCoordinates(
    const MemInfo &memInfo, const MemConflictContext &context) const {
  // An entry argument has a fixed descriptor for this invocation.
  if (memInfo.funcArgInfo &&
      memInfo.funcArgInfo->funcArg.getOwner()->isEntryBlock()) {
    return true;
  }

  if (context.relation && context.relation->canCancel(source)) {
    return true;
  }

  // A loop-local pointer may still have invariant bases and strides.
  if (!memInfo.pointerLikeInfo) {
    return false;
  }

  const auto &pointer = memInfo.pointerLikeInfo.value();
  auto type = cast<MemRefType>(source.getType());
  ValueRange sizes, bases;

  // A workspace offset is relative to a possibly dynamic workspace operand.
  if (auto castOp = dyn_cast<hivm::PointerCastOp>(pointer.op)) {
    sizes = castOp.getDynamicSizes();
    bases = castOp.getAddrs();
  } else if (auto workspace = dyn_cast<bishengir::memref_ext::AllocWorkspaceOp>(
                 pointer.op)) {
    if (auto base = workspace.getWorkspaceArg()) {
      if (!context.relation || !context.relation->canCancel(base)) {
        auto funcArgInfo = FuncArgInfo::tryGet(base);
        if (!funcArgInfo || !funcArgInfo->funcArg.getOwner()->isEntryBlock()) {
          return false;
        }
      }
    }

    sizes = workspace.getDynamicSize();
    bases = workspace.getOffset();
  } else {
    return false;
  }

  // The source type and dynamic sizes come from the same operation.
  // Its verifier requires one size operand per dynamic dimension.
  // In a dense row-major layout, stride[i] is the product of sizes after
  // axis i. The leading extent affects bounds but never any stride.
  if (type.getLayout().isIdentity() && type.getRank() > 0 &&
      type.isDynamicDim(0)) {
    sizes = sizes.drop_front();
  }

  for (auto size : sizes) {
    if ((!context.relation || !context.relation->canCancel(size)) &&
        !getConstantIntValue(size)) {
      return false;
    }
  }

  ArrayRef<int64_t> addresses = pointer.addresses;
  if (addresses.empty()) {
    return false;
  }

  if (addresses.size() == 1) {
    return addresses.front() != ShapedType::kDynamic ||
           (context.relation && context.relation->canCancel(bases.front()));
  }

  return hasSeparateSlots(type, pointer);
}

//===----------------------------------------------------------------------===//
// Subview conflict detection
//===----------------------------------------------------------------------===//

// Subviews are Cartesian products in source coordinates. One disjoint
// axis suffices, including a singleton axis dropped by rank reduction.
static bool disjoint(const Dimensions &lhsDimensions,
                     const Dimensions &rhsDimensions,
                     const MemConflictContext &context) {
  for (auto [lhsDimension, rhsDimension] :
       llvm::zip_equal(lhsDimensions, rhsDimensions)) {
    if (lhsDimension.isDisjoint(rhsDimension, context)) {
      return true;
    }
  }
  return false;
}

static bool sameOperands(ArrayRef<OpFoldResult> lhsOperands,
                         ArrayRef<OpFoldResult> rhsOperands,
                         const MemConflictContext &context) {
  // MLIR compares constants by value and other operands by SSA identity.
  if (!isEqualConstantIntOrValueArray(lhsOperands, rhsOperands)) {
    return false;
  }

  // Equal SSA operands can have different bindings across iterations.
  // After the equality check, testing one side covers both views.
  if (context.relation && context.relation->kind == IterationRelation::Same) {
    return true;
  }

  for (auto operand : lhsOperands) {
    if (getConstantIntValue(operand)) {
      continue;
    }
    if (!context.relation ||
        !context.relation->canCancel(cast<Value>(operand))) {
      return false;
    }
  }
  return true;
}

// Equal offsets, strides and dropped axes define the same injective
// map from child to parent coordinates. Sizes only restrict its domain.
// A loop-local operand may have different values across a backedge.
static bool sameMap(memref::SubViewOp lhsSubviewOp,
                    memref::SubViewOp rhsSubviewOp,
                    const MemConflictContext &context) {
  auto lhsDroppedDims = lhsSubviewOp.getDroppedDims();
  auto rhsDroppedDims = rhsSubviewOp.getDroppedDims();
  if (lhsDroppedDims != rhsDroppedDims) {
    return false;
  }

  auto lhsOffsets = lhsSubviewOp.getMixedOffsets();
  auto rhsOffsets = rhsSubviewOp.getMixedOffsets();
  if (!sameOperands(lhsOffsets, rhsOffsets, context)) {
    return false;
  }

  auto lhsStrides = lhsSubviewOp.getMixedStrides();
  auto rhsStrides = rhsSubviewOp.getMixedStrides();
  return sameOperands(lhsStrides, rhsStrides, context);
}

// Remove matching outer maps so both chains use their common parent's
// coordinates. Keep at least the leaf of each chain for composition.
static std::pair<ArrayRef<memref::SubViewOp>, ArrayRef<memref::SubViewOp>>
getRelativeChains(ArrayRef<memref::SubViewOp> lhsChain,
                  ArrayRef<memref::SubViewOp> rhsChain,
                  const MemConflictContext &context) {
  while (lhsChain.size() > 1 && rhsChain.size() > 1 &&
         sameMap(lhsChain.back(), rhsChain.back(), context)) {
    lhsChain = lhsChain.drop_back();
    rhsChain = rhsChain.drop_back();
  }

  return std::make_pair(lhsChain, rhsChain);
}

// Compare the composed leaves first. If that is inconclusive, any pair
// of disjoint enclosing bounds also proves that the leaves are disjoint.
bool SubviewInfo::checkConflict(const SubviewInfo &lhs, const SubviewInfo &rhs,
                                const MemConflictContext &context) {
  if (lhs.source != rhs.source) {
    return true;
  }

  if (disjoint(lhs.dimensions, rhs.dimensions, context)) {
    return false;
  }

  if (lhs.chain == rhs.chain) {
    return true;
  }

  auto [lhsChain, rhsChain] = getRelativeChains(lhs.chain, rhs.chain, context);
  auto lhsBounds = getBounds(lhsChain);
  auto rhsBounds = getBounds(rhsChain);

  for (const auto &lhsBound : lhsBounds) {
    for (const auto &rhsBound : rhsBounds) {
      if (disjoint(lhsBound, rhsBound, context)) {
        return false;
      }
    }
  }
  return true;
}

// Check the backing storage once, then refine a possible conflict for
// every iteration relation that the synchronization must protect.
bool SubviewInfo::checkConflict(const MemInfo &memInfo1,
                                const MemInfo &memInfo2,
                                const MemConflictContext &context) {
  if (!MemInfo::checkSourceConflict(memInfo1, memInfo2, context)) {
    return false;
  }

  // A forward set/wait can also protect a later iteration. A barrier
  // has a separate check at the loop boundary, so only its forward
  // check may cancel loop-local offsets.
  auto effectiveContext = context;
  if (!context.isBarrier.value_or(false) && effectiveContext.relation &&
      effectiveContext.relation->kind == IterationRelation::Same &&
      effectiveContext.relation->loop) {
    effectiveContext.relation->kind = IterationRelation::Carried;
  }

  assert(memInfo1.subviewInfo.has_value());
  assert(memInfo2.subviewInfo.has_value());

  const auto &subviewInfo1 = memInfo1.subviewInfo.value();
  const auto &subviewInfo2 = memInfo2.subviewInfo.value();

  if (subviewInfo1.canCompareSourceCoordinates(memInfo1, effectiveContext)) {
    return SubviewInfo::checkConflict(subviewInfo1, subviewInfo2,
                                      effectiveContext);
  }

  return true;
}

} // namespace mlir::hivm::syncsolver
