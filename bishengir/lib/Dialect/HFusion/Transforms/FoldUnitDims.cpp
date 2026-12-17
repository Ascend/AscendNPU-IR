//===- FoldUnitDims.cpp - Fold unit dims ops on memrefs & tensors ---------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
///
/// \file
/// A copy into a 1xN buffer and a to_tensor of that buffer can both use N.
/// If a return needs N and a call needs 1xN, only the call needs an expansion.
/// Choosing the copy's rank independently would miss the return's request.
///
/// runOnOperation first folds structured ops to expose such requests.
/// foldGroups collects connected operations that use the same coordinates.
/// planGroup checks a proposed reassociation against their operands and users,
/// and applyGroup rebuilds them at the chosen rank. The closing rewrites fold
/// remaining allocations and views once their consumers' shapes are known.
///
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/IR/HFusionImpl.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "hfusion-fold-unit-dims"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << X << "\n")

namespace mlir {
#define GEN_PASS_DEF_HFUSIONFOLDUNITDIMS
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

//===----------------------------------------------------------------------===//
// Helper types
//===----------------------------------------------------------------------===//

/// Each group lists consecutive source axes that form one folded axis.
using AxisGroups = SmallVector<ReassociationIndices>;

namespace {
/// A slice expressed in the coordinates of the source before an expansion.
struct ProjectedWindow {
  Value source;
  SmallVector<OpFoldResult> offsets, sizes, strides;

  /// Rebuild the slice on that source with the requested result type.
  template <typename SliceOp>
  Value build(SliceOp op, Type result, RewriterBase &rewriter) const {
    return rewriter.create<SliceOp>(
        op.getLoc(), cast<decltype(op.getType())>(result), source, offsets,
        sizes, strides, llvm::to_vector(op->getDiscardableAttrs()));
  }
};

/// Plan for supplying one operand at a folded type. For example, to fold a
/// 1x8 row to tensor<8xf32>, record its extract_slice in `slice` and the
/// requested tensor type in `type`. A type alone requests a collapse_shape.
struct OperandView {
  /// Type consumed by the folded operation, including the layout for a memref.
  Type type;
  /// An existing expansion can supply its input when its grouping matches.
  Value existing;
  /// A rank-reducing window retains the original offsets, sizes and steps.
  Operation *slice = nullptr;
  /// Window on the unexpanded source, if the slice can bypass an expansion.
  std::optional<ProjectedWindow> projection = std::nullopt;
  /// Proven strides for rebuilding a reinterpret cast at the requested rank.
  SmallVector<OpFoldResult> groupedStrides = {};
  /// Drop unit axes of a tensor argument through a bufferizable subview.
  bool useFullTensorSlice = false;
  /// Set by planGroup when a private allocation can be rebuilt at this rank.
  bool replaceAlloc = false;
};

/// One feasible reassociation for a connected group, including the views
/// needed where values enter and leave it.
struct FoldPlan {
  AxisGroups groups;
  /// Folded type of each tensor result produced inside the group.
  DenseMap<Value, Type> types;
  /// One view per distinct operand defined outside the group.
  DenseMap<Value, OperandView> inputs;
  /// Consumers that can use the folded result directly.
  SmallVector<tensor::CollapseShapeOp> absorbed;
  /// Result and original input supplying its per-axis extents.
  SmallVector<std::pair<Value, Value>> restore;
  /// Total axes removed from computations and transfers. to_tensor is a view.
  int64_t computeGain = 0;
  /// Estimated net views eliminated, used to break ties in computeGain.
  int64_t removedViews = 0;
};
} // namespace

//===----------------------------------------------------------------------===//
// Helper functions and group planning
//===----------------------------------------------------------------------===//

/// Keep rank one for an all-unit shape. Its first axis supplies the descriptor
/// stride, as in computeRankReductionMask(shape, {1}).
static AxisGroups getUnitGroups(ArrayRef<int64_t> shape) {
  SmallVector<int64_t> units;
  for (auto [axis, extent] : llvm::enumerate(shape))
    if (extent == 1)
      units.push_back(axis);
  if (shape.size() < 2 || units.empty())
    return {};
  return reshape_utils::getReAssociation(units, shape.size());
}

/// A tensor argument may acquire dynamic strides at bufferization. A direct
/// to_tensor exposes its layout already, so check the actual memref type.
static bool collapseMayCopy(Value tensor,
                            ArrayRef<ReassociationIndices> groups) {
  if (isa<BlockArgument>(tensor))
    return true;
  auto toTensor = tensor.getDefiningOp<bufferization::ToTensorOp>();
  if (!toTensor)
    return false;
  auto memrefType = dyn_cast<MemRefType>(toTensor.getMemref().getType());
  return memrefType &&
         !memref::CollapseShapeOp::isGuaranteedCollapsible(memrefType, groups);
}

/// A rank-reducing view can discard unit axes but cannot combine varying axes.
static bool onlyDropsUnitAxes(ArrayRef<int64_t> shape,
                              ArrayRef<ReassociationIndices> groups) {
  return llvm::all_of(groups, [&](const auto &group) {
    return llvm::count_if(group,
                          [&](int64_t axis) { return shape[axis] != 1; }) <= 1;
  });
}

/// Build the requested collapse, or return a null value if the grouping is
/// empty or a bounded window needs its runtime extent preserved separately.
static Value collapseUnitDims(Value value, const AxisGroups &groups,
                              OpBuilder &builder, Location loc) {
  if (groups.empty())
    return {};
  // A dynamic window bounded by one may select zero elements. Leave its
  // folding to the slice and transfer rewrites that account for that extent.
  if (auto window = value.getDefiningOp<OffsetSizeAndStrideOpInterface>())
    for (Value size : window.getSizes())
      if (auto min = size.getDefiningOp<arith::MinSIOp>())
        if (reshape_utils::isConstIntOne(min.getLhs()) ||
            reshape_utils::isConstIntOne(min.getRhs()))
          return {};
  return isa<MemRefType>(value.getType())
             ? builder.create<memref::CollapseShapeOp>(loc, value, groups)
                   ->getResult(0)
             : builder.create<tensor::CollapseShapeOp>(loc, value, groups)
                   ->getResult(0);
}

/// Derive a collapse from the static unit extents of a ranked tensor or memref.
static Value tryCollapseValue(Value value, OpBuilder &builder, Location loc) {
  auto type = dyn_cast<ShapedType>(value.getType());
  if (!type || !isa<MemRefType, RankedTensorType>(type))
    return {};
  return collapseUnitDims(value, getUnitGroups(type.getShape()), builder, loc);
}

/// ExpandShapeOp requires an SSA operand for every dynamically typed axis,
/// including axes whose descriptor supplies a known constant.
static void materializeDynamicExtents(SmallVectorImpl<OpFoldResult> &sizes,
                                      ShapedType type, OpBuilder &builder,
                                      Location loc) {
  for (auto [axis, size] : llvm::enumerate(sizes))
    if (type.isDynamicDim(axis) && isa<Attribute>(size))
      size = getValueOrCreateConstantIndexOp(builder, loc, size);
}

/// Compute collapsed extents from the original per-axis sizes.
static SmallVector<OpFoldResult>
collapseSizes(ArrayRef<OpFoldResult> sizes,
              ArrayRef<ReassociationIndices> groups, OpBuilder &builder,
              Location loc) {
  SmallVector<OpFoldResult> result;
  for (const auto &group : groups) {
    OpFoldResult product = sizes[group.front()];
    for (int64_t axis : llvm::drop_begin(group))
      product = reshape_utils::mulOFRs(product, sizes[axis], builder, loc);
    result.push_back(product);
  }
  return result;
}

/// Compute offsets, sizes and strides when each group has at most one
/// non-unit source axis. A slice keeps that axis's offset and step. A
/// reinterpret cast keeps its single base offset for the entire descriptor.
static auto getSqueezedLayout(OffsetSizeAndStrideOpInterface op,
                              ArrayRef<int64_t> shape, const AxisGroups &groups,
                              OpBuilder &builder, Location loc) {
  auto offsets = op.getMixedOffsets();
  auto strides = op.getMixedStrides();
  bool hasBaseOffset = isa<memref::ReinterpretCastOp>(op);
  SmallVector<OpFoldResult> newOffsets, newStrides;
  if (hasBaseOffset)
    newOffsets.push_back(offsets.front());
  for (const auto &group : groups) {
    auto varying =
        llvm::find_if(group, [&](int64_t axis) { return shape[axis] != 1; });
    int64_t keep = varying == group.end() ? group.front() : *varying;
    if (!hasBaseOffset)
      newOffsets.push_back(offsets[keep]);
    newStrides.push_back(strides[keep]);
  }
  return std::make_tuple(
      std::move(newOffsets),
      collapseSizes(op.getMixedSizes(), groups, builder, loc),
      std::move(newStrides));
}

/// An expansion from rank zero has a valid, empty reassociation.
static std::optional<AxisGroups> getExpansionGroups(Value value) {
  if (auto expand = value.getDefiningOp<tensor::ExpandShapeOp>())
    return expand.getReassociationIndices();
  if (auto expand = value.getDefiningOp<memref::ExpandShapeOp>())
    return expand.getReassociationIndices();
  return std::nullopt;
}

/// Express a slice on the input of an expand_shape. For an expansion from
/// 16 to 1x16, a window [0, j] [1, n] [1, s] becomes [j] [n] [s].
/// Callers supply either the original slice type or a consumer's folded type.
template <typename SliceOp>
static std::optional<ProjectedWindow>
planSliceProjection(SliceOp slice, ShapedType requestedResultType) {
  Value expandedSource = slice.getSource();
  auto expansionGroups = getExpansionGroups(expandedSource);
  if (!expansionGroups || expansionGroups->empty())
    return {};
  Value expansionInput = expandedSource.getDefiningOp()->getOperand(0);
  auto sliceSizes = slice.getMixedSizes();
  auto sliceOffsets = slice.getMixedOffsets();
  auto sliceStrides = slice.getMixedStrides();
  SmallVector<OpFoldResult> projectedSizes, projectedOffsets, projectedStrides;
  SmallVector<int64_t> projectedStaticSizes;
  for (const auto &axisGroup : *expansionGroups) {
    // Each group maps back to one input axis. Keep its varying coordinate
    // (the last coordinate if all are unit). Each omitted axis must select
    // its sole element, since dropping an empty window would change its size.
    int64_t retainedAxis = axisGroup.back();
    for (int64_t expandedAxis : axisGroup)
      if (slice.getSourceType().getDimSize(expandedAxis) != 1)
        retainedAxis = expandedAxis;
    for (int64_t expandedAxis : axisGroup)
      if (expandedAxis != retainedAxis &&
          (slice.getSourceType().getDimSize(expandedAxis) != 1 ||
           getConstantIntValue(sliceOffsets[expandedAxis]) != 0 ||
           getConstantIntValue(sliceSizes[expandedAxis]) != 1))
        return {};
    projectedStaticSizes.push_back(slice.getStaticSizes()[retainedAxis]);
    projectedOffsets.push_back(sliceOffsets[retainedAxis]);
    projectedSizes.push_back(sliceSizes[retainedAxis]);
    projectedStrides.push_back(sliceStrides[retainedAxis]);
  }
  // The projected window may still have unit axes that the result drops.
  auto requestedShape = requestedResultType.getShape();
  if (!computeRankReductionMask(projectedStaticSizes, requestedShape))
    return {};
  if constexpr (std::is_same_v<SliceOp, memref::SubViewOp>) {
    // Projecting onto a different descriptor must reproduce the result layout,
    // including its offset and strides.
    Type projectedType = memref::SubViewOp::inferRankReducedResultType(
        requestedShape, cast<MemRefType>(expansionInput.getType()),
        projectedOffsets, projectedSizes, projectedStrides);
    if (projectedType != requestedResultType)
      return {};
  }
  return ProjectedWindow{expansionInput, std::move(projectedOffsets),
                         std::move(projectedSizes),
                         std::move(projectedStrides)};
}

/// Prove outer pitch == inner size * inner stride from constants or descriptor
/// SSA operands. A dynamic stride in the memref type alone cannot prove this.
static bool isStrideProduct(OpFoldResult pitch, OpFoldResult size,
                            OpFoldResult stride) {
  if (getConstantIntValue(size) == 1)
    return isEqualConstantIntOrValue(pitch, stride);
  if (getConstantIntValue(stride) == 1)
    return isEqualConstantIntOrValue(pitch, size);
  auto extent = getConstantIntValue(size);
  auto step = getConstantIntValue(stride);
  if (extent && step) {
    int64_t product;
    return !llvm::MulOverflow(*extent, *step, product) &&
           getConstantIntValue(pitch) == product;
  }
  // For a runtime pitch, look for the multiplication in either operand order.
  Value value = dyn_cast<Value>(pitch);
  auto mul = value ? value.getDefiningOp<arith::MulIOp>() : nullptr;
  return mul && ((isEqualConstantIntOrValue(mul.getLhs(), size) &&
                  isEqualConstantIntOrValue(mul.getRhs(), stride)) ||
                 (isEqualConstantIntOrValue(mul.getRhs(), size) &&
                  isEqualConstantIntOrValue(mul.getLhs(), stride)));
}

/// Keep the innermost varying stride of each group. Unit axes do not
/// contribute to the address.
/// For a 2x1x4 view with strides [8, 99, 2], merging all axes gives eight
/// elements with stride 2. An outer stride of 10 would leave a gap between
/// rows that this one-dimensional descriptor cannot express.
static std::optional<SmallVector<OpFoldResult>>
getGroupedStrides(memref::ReinterpretCastOp op, const AxisGroups &groups) {
  auto sizes = op.getConstifiedMixedSizes();
  auto strides = op.getConstifiedMixedStrides();
  SmallVector<OpFoldResult> grouped;
  for (const auto &group : groups) {
    std::optional<int64_t> previous;
    for (int64_t axis : group) {
      if (op.getType().getDimSize(axis) == 1)
        continue;
      if (previous &&
          !isStrideProduct(strides[*previous], sizes[axis], strides[axis]))
        return std::nullopt;
      previous = axis;
    }
    // collapse_shape retains the first stride when every axis is unit.
    grouped.push_back(strides[previous.value_or(group.front())]);
  }
  return grouped;
}

/// Plan how to supply `value` for one candidate reassociation before editing
/// IR. Return std::nullopt if the memref layout cannot be proven collapsible.
static std::optional<OperandView>
planOperandView(Value value, const AxisGroups &groups, Block *block) {
  // An expansion by exactly these groups already has the folded input.
  Operation *def = value.getDefiningOp();
  if (def && def->getBlock() == block && getExpansionGroups(value) == groups) {
    Value source = def->getOperand(0);
    return OperandView{source.getType(), source};
  }

  auto type = cast<ShapedType>(value.getType());
  SmallVector<int64_t> shape;
  bool isRankReduction = true;
  // A rank-reducing slice can keep at most one non-unit extent per group.
  // For 1x4x8 -> 4x8, shape records [4, 8]. A request for 32 instead needs
  // a merge of varying axes, handled by the memref or tensor paths below.
  for (const auto &group : groups) {
    int64_t size = 1;
    for (int64_t axis : group) {
      if (type.getDimSize(axis) == 1)
        continue;
      if (size != 1) {
        isRankReduction = false;
        break;
      }
      size = type.getDimSize(axis);
    }
    shape.push_back(size);
  }
  // A [1, 8] window of a 4x16 source can produce an 8-element row directly.
  // The offset selecting one of the four rows still belongs to the window.
  if (isRankReduction && def && def->getBlock() == block &&
      isa<memref::SubViewOp, tensor::ExtractSliceOp>(def)) {
    auto window = cast<OffsetSizeAndStrideOpInterface>(def);
    if (computeRankReductionMask(window.getStaticSizes(), shape)) {
      // The slice can already supply this result rank. An optional projection
      // also lets buildOperandView bypass an expansion of the slice source.
      if (auto sub = dyn_cast<memref::SubViewOp>(def)) {
        auto result =
            cast<MemRefType>(memref::SubViewOp::inferRankReducedResultType(
                shape, sub.getSourceType(), sub.getStaticOffsets(),
                sub.getStaticSizes(), sub.getStaticStrides()));
        return OperandView{result, {}, def, planSliceProjection(sub, result)};
      }
      auto result = RankedTensorType::get(shape, type.getElementType());
      return OperandView{
          result,
          {},
          def,
          planSliceProjection(cast<tensor::ExtractSliceOp>(def), result)};
    }
  }
  if (auto mem = dyn_cast<MemRefType>(type)) {
    if (auto castOp = value.getDefiningOp<memref::ReinterpretCastOp>();
        castOp && castOp->getBlock() == block) {
      if (auto strides = getGroupedStrides(castOp, groups)) {
        // The type marks dynamic strides with '?'. Keep their SSA values in
        // the plan so the new reinterpret_cast can use the actual strides.
        SmallVector<int64_t> staticStrides;
        for (auto stride : *strides)
          staticStrides.push_back(
              getConstantIntValue(stride).value_or(ShapedType::kDynamic));
        int64_t offset = getConstantIntValue(castOp.getConstifiedMixedOffset())
                             .value_or(ShapedType::kDynamic);
        auto layout =
            StridedLayoutAttr::get(mem.getContext(), offset, staticStrides);
        auto flat = tensor::CollapseShapeOp::inferCollapsedType(
            RankedTensorType::get(mem.getShape(), mem.getElementType()),
            groups);
        auto result = MemRefType::get(flat.getShape(), mem.getElementType(),
                                      layout, mem.getMemorySpace());
        return OperandView{result, {}, nullptr, {}, std::move(*strides)};
      }
    }
    // Without a producer-specific view, the memref type itself must
    // guarantee that collapse_shape preserves the addressing.
    if (!memref::CollapseShapeOp::isGuaranteedCollapsible(mem, groups))
      return std::nullopt;
    return OperandView{
        memref::CollapseShapeOp::computeCollapsedType(mem, groups), {}};
  }
  OperandView view{tensor::CollapseShapeOp::inferCollapsedType(
                       cast<RankedTensorType>(type), groups),
                   {}};
  // Block arguments can bufferize with arbitrary strides. Dropping unit axes
  // with a full-window slice avoids copying them to a contiguous temporary.
  view.useFullTensorSlice = isRankReduction && isa<BlockArgument>(value);
  return view;
}

/// Materialize the view chosen for this operand at planning time.
static Value buildOperandView(Value value, const OperandView &view,
                              const AxisGroups &groups,
                              RewriterBase &rewriter) {
  if (view.existing)
    return view.existing;
  if (view.useFullTensorSlice)
    return tensor::createCanonicalRankReducingExtractSliceOp(
        rewriter, value.getLoc(), value, cast<RankedTensorType>(view.type));
  if (!view.groupedStrides.empty()) {
    // Rebuild from the base buffer with the strides proven during planning.
    auto op = value.getDefiningOp<memref::ReinterpretCastOp>();
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(op);
    auto sizes = collapseSizes(op.getConstifiedMixedSizes(), groups, rewriter,
                               op.getLoc());
    return rewriter.create<memref::ReinterpretCastOp>(
        op.getLoc(), cast<MemRefType>(view.type), op.getSource(),
        op.getConstifiedMixedOffset(), sizes, view.groupedStrides,
        llvm::to_vector(op->getDiscardableAttrs()));
  }
  if (view.slice) {
    if (view.projection) {
      auto subview = dyn_cast<memref::SubViewOp>(view.slice);
      return subview ? view.projection->build(subview, view.type, rewriter)
                     : view.projection->build(
                           cast<tensor::ExtractSliceOp>(view.slice), view.type,
                           rewriter);
    }
    // Keep the original window operands, including the row offset for a
    // rank-reduced row. Only the result type changes on this path.
    Operation *op = rewriter.clone(*view.slice);
    op->getResult(0).setType(view.type);
    return op->getResult(0);
  }
  Location loc = value.getLoc();
  if (isa<MemRefType>(view.type))
    return rewriter.create<memref::CollapseShapeOp>(loc, view.type, value,
                                                    groups);
  return rewriter.create<tensor::CollapseShapeOp>(loc, view.type, value,
                                                  groups);
}

/// A prefix of complete inner planes is one contiguous window. For a 1x2x3
/// source and window [rows, 2, 3], its flat length is rows * 6. Keeping the
/// runtime factor preserves the empty transfer when rows is zero.
static LogicalResult foldBoundedPrefix(memref::SubViewOp op,
                                       PatternRewriter &rewriter) {
  auto type = op.getSourceType();
  auto shape = type.getShape();
  // The source holds one plane. Require a window from the origin covering
  // all trailing axes so the runtime leading extent selects zero or one plane.
  if (shape.size() < 2 || shape.front() != 1 || !op.getType().isDynamicDim(0) ||
      !type.hasStaticShape() || !type.getLayout().isIdentity() ||
      op.getStaticSizes() != op.getType().getShape() ||
      llvm::is_contained(shape.drop_front(), 0) ||
      !llvm::equal(op.getStaticSizes().drop_front(), shape.drop_front()) ||
      !llvm::all_of(op.getStaticOffsets(), [](int64_t v) { return v == 0; }) ||
      !llvm::all_of(op.getStaticStrides(), [](int64_t v) { return v == 1; }))
    return failure();

  int64_t planeSize = 1;
  for (int64_t extent : shape.drop_front())
    if (llvm::MulOverflow(planeSize, extent, planeSize))
      return failure();

  // Flatten the source, then take a prefix whose length counts elements.
  AxisGroups groups{llvm::to_vector(llvm::seq<int64_t>(0, type.getRank()))};
  auto loc = op.getLoc();
  auto flat =
      rewriter.create<memref::CollapseShapeOp>(loc, op.getSource(), groups);
  auto sizes = op.getMixedSizes();
  auto length = reshape_utils::mulOFRs(
      sizes.front(), rewriter.getIndexAttr(planeSize), rewriter, loc);
  auto window = rewriter.create<memref::SubViewOp>(
      loc, flat, ArrayRef<OpFoldResult>{rewriter.getIndexAttr(0)},
      ArrayRef<OpFoldResult>{length},
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)},
      llvm::to_vector(op->getDiscardableAttrs()));
  // Restore the window's runtime sizes so an empty prefix stays empty.
  rewriter.replaceOpWithNewOp<memref::ExpandShapeOp>(
      op, op.getType().getShape(), window, groups, sizes);
  return success();
}

/// Operations whose shaped operands and result use the same coordinates.
/// An elementwise trait alone can admit broadcasting. Folding all operands
/// together also requires that coordinate (i, j) selects an element of each.
static bool hasCommonCoordinates(Operation *op) {
  if (op->getNumResults() != 1 || op->getNumOperands() == 0)
    return false;
  auto result = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!result || result.getEncoding() || result.getRank() < 2)
    return false;
  if (auto conversion = dyn_cast<bufferization::ToTensorOp>(op))
    return isa<MemRefType>(conversion.getMemref().getType());
  if (!isa<hfusion::CastOp>(op) &&
      (op->getNumRegions() || !op->hasTrait<OpTrait::Elementwise>() ||
       !(op->hasTrait<OpTrait::SameOperandsAndResultShape>() ||
         op->hasTrait<OpTrait::SameOperandsAndResultType>())))
    return false;
  return llvm::all_of(op->getOperands(), [&](Value operand) {
    auto type = dyn_cast<RankedTensorType>(operand.getType());
    return type && !type.getEncoding() && type.getShape() == result.getShape();
  });
}

/// Recognize writes that map each source index to the same destination index.
/// The two buffers may have different strides. The planner checks each layout
/// when it evaluates a specific reassociation.
static bool isTransfer(Operation *op) {
  if (op->getNumResults() || op->getNumOperands() != 2 ||
      !isa<memref::CopyOp, bufferization::MaterializeInDestinationOp,
           hivm::StoreOp>(op))
    return false;
  if (auto store = dyn_cast<hivm::StoreOp>(op))
    if (store.getMayImplicitTransposeWithLastAxis())
      return false;
  auto source = dyn_cast<ShapedType>(op->getOperand(0).getType());
  auto dest = dyn_cast<MemRefType>(op->getOperand(1).getType());
  if (!source || !source.hasRank() || !dest || source.getRank() < 2 ||
      source.getShape() != dest.getShape())
    return false;
  auto tensor = dyn_cast<RankedTensorType>(source);
  return !tensor || !tensor.getEncoding();
}

/// Get the common iteration shape from a tensor result or a transfer source.
static ShapedType getCoordinateType(Operation *op) {
  Value value = op->getNumResults() ? op->getResult(0) : op->getOperand(0);
  return cast<ShapedType>(value.getType());
}

/// Check every boundary of one proposed grouping before changing any operands.
/// A failed candidate leaves other groupings available for the same operations.
static std::optional<FoldPlan> planGroup(ArrayRef<Operation *> ops,
                                         const AxisGroups &groups) {
  FoldPlan plan;
  plan.groups = groups;
  DenseSet<Operation *> members(ops.begin(), ops.end());
  auto rank = getCoordinateType(ops.front()).getRank();
  if (groups.empty() || groups.size() >= static_cast<size_t>(rank))
    return std::nullopt;
  for (Operation *op : ops) {
    if (!isa<bufferization::ToTensorOp>(op))
      plan.computeGain += rank - groups.size();
    // Plan each external input once. A shared copy destination and to_tensor
    // input must still refer to the same buffer after folding.
    for (Value operand : op->getOperands()) {
      if (members.contains(operand.getDefiningOp()) ||
          plan.inputs.count(operand))
        continue;
      auto view = planOperandView(operand, groups, op->getBlock());
      if (!view)
        return std::nullopt;
      // Replacing a shared allocation would change the descriptor seen by
      // outside users. A view lets the group keep using the same storage.
      if (auto alloc = operand.getDefiningOp<memref::AllocOp>())
        view->replaceAlloc =
            alloc.getType().getLayout().isIdentity() &&
            llvm::all_of(operand.getUsers(), [&](Operation *user) {
              return members.contains(user);
            });
      if (!view->existing && !view->slice && !view->replaceAlloc)
        --plan.removedViews;
      plan.inputs.try_emplace(operand, *view);
    }
    // Transfers have only inputs to plan. For a tensor result, also record
    // the folded type and how each outside consumer can receive it.
    if (!op->getNumResults())
      continue;
    Value result = op->getResult(0);
    auto type = cast<RankedTensorType>(result.getType());
    plan.types[result] =
        tensor::CollapseShapeOp::inferCollapsedType(type, groups);
    bool restore = false;
    // Each matching collapse disappears. All remaining external uses of this
    // result share one expansion, even if several users need the old rank.
    for (Operation *user : result.getUsers()) {
      if (members.contains(user))
        continue;
      auto collapse = dyn_cast<tensor::CollapseShapeOp>(user);
      if (collapse && collapse->getBlock() == op->getBlock() &&
          collapse.getReassociationIndices() == groups &&
          collapse.getType() == plan.types.lookup(result)) {
        plan.absorbed.push_back(collapse);
        ++plan.removedViews;
      } else {
        restore = true;
      }
    }
    if (restore) {
      // All members use the same coordinates. An input outside the group
      // still carries the individual extents needed to expand this result.
      Value input = op->getOperand(0);
      while (members.contains(input.getDefiningOp()))
        input = input.getDefiningOp()->getOperand(0);
      plan.restore.emplace_back(result, input);
      --plan.removedViews;
    }
  }
  // A conversion alone saves no computation. At equal view cost, fold it
  // only when it directly satisfies a collapse and needs no rank restoration.
  if (!plan.computeGain && (plan.removedViews < 0 ||
                            (plan.removedViews == 0 &&
                             (!plan.restore.empty() || plan.absorbed.empty()))))
    return std::nullopt;
  return plan;
}

/// Rebuild in block order to preserve SSA dominance and the order of writes.
/// Internal uses share folded values. Other users can share a restored result.
static void applyGroup(ArrayRef<Operation *> ops, const FoldPlan &plan,
                       IRRewriter &rewriter) {
  IRMapping folded;
  SmallVector<memref::AllocOp> replacedAllocs;
  // Create private buffers at their chosen rank before rebuilding any user.
  for (auto &[input, view] : plan.inputs) {
    if (!view.replaceAlloc)
      continue;
    auto alloc = input.getDefiningOp<memref::AllocOp>();
    rewriter.setInsertionPoint(alloc);
    auto type = cast<MemRefType>(view.type);
    auto sizes = collapseSizes(alloc.getMixedSizes(), plan.groups, rewriter,
                               alloc.getLoc());
    SmallVector<Value> dynamic;
    for (auto [axis, size] : llvm::enumerate(sizes))
      if (type.isDynamicDim(axis))
        dynamic.push_back(
            getValueOrCreateConstantIndexOp(rewriter, alloc.getLoc(), size));
    auto flat = rewriter.create<memref::AllocOp>(alloc.getLoc(), type, dynamic,
                                                 alloc.getAlignmentAttr());
    flat->setDiscardableAttrs(llvm::to_vector(alloc->getDiscardableAttrs()));
    folded.map(input, flat);
    replacedAllocs.push_back(alloc);
  }
  // Rebuild members in block order. Create each external view at its first
  // use so the same value dominates later members that need it.
  for (Operation *op : ops) {
    rewriter.setInsertionPoint(op);
    for (Value operand : op->getOperands()) {
      if (folded.contains(operand))
        continue;
      folded.map(operand, buildOperandView(operand, plan.inputs.lookup(operand),
                                           plan.groups, rewriter));
    }
    // clone records the new results in folded. Later members can consume
    // them directly, just as they reuse the views of shared external inputs.
    Operation *replacement = rewriter.clone(*op, folded);
    if (op->getNumResults())
      replacement->getResult(0).setType(plan.types.lookup(op->getResult(0)));
  }
  // Redirect matching collapses first. The remaining uses of the old result
  // can then all be redirected to one expansion of the folded result.
  for (auto collapse : plan.absorbed)
    rewriter.replaceOp(collapse, folded.lookup(collapse.getSrc()));
  for (auto [result, input] : plan.restore) {
    Value replacement = folded.lookup(result);
    rewriter.setInsertionPointAfter(replacement.getDefiningOp());
    // The original factors remain available even when the flat size is zero.
    SmallVector<OpFoldResult> sizes;
    if (auto alloc = input.getDefiningOp<memref::AllocOp>())
      sizes = alloc.getMixedSizes();
    else
      sizes = isa<MemRefType>(input.getType())
                  ? memref::getMixedSizes(rewriter, result.getLoc(), input)
                  : tensor::getMixedSizes(rewriter, result.getLoc(), input);
    Value restored = rewriter.create<tensor::ExpandShapeOp>(
        result.getLoc(), result.getType(), replacement, plan.groups, sizes);
    rewriter.replaceAllUsesWith(result, restored);
  }
  // External uses have been redirected. Erase old users before their producers.
  for (Operation *op : llvm::reverse(ops))
    rewriter.eraseOp(op);
  for (auto alloc : replacedAllocs)
    rewriter.eraseOp(alloc);
}

/// Choose a legal reassociation for each same-block group from the static
/// unit axes and the groupings requested by surrounding reshape operations.
static void foldGroups(Operation *func,
                       function_ref<bool(Operation *)> shouldSkip) {
  // Record eligible operations in walk order. Membership in pending means
  // an operation is eligible and has yet to be assigned to a group.
  SmallVector<Operation *> seeds;
  DenseSet<Operation *> pending;
  func->walk([&](Operation *op) {
    if ((hasCommonCoordinates(op) || isTransfer(op)) && !shouldSkip(op)) {
      seeds.push_back(op);
      pending.insert(op);
    }
  });
  IRRewriter rewriter(func->getContext());
  for (Operation *seed : seeds) {
    if (!pending.erase(seed))
      continue;
    // Grow this group from the seed. Erasing a neighbor from pending admits
    // it exactly once. Allocations and reshapes stay outside the group.
    SmallVector<Operation *> ops{seed};
    auto addNeighbor = [&](Operation *op) {
      if (op && op->getBlock() == seed->getBlock() && pending.erase(op))
        ops.push_back(op);
    };
    DenseSet<Value> visitedBuffers;
    for (size_t i = 0; i < ops.size(); ++i) {
      Operation *op = ops[i];
      for (Value operand : op->getOperands()) {
        addNeighbor(operand.getDefiningOp());
        // A copy and a to_tensor of its destination share a memref operand.
        // The copy has no SSA result connecting the two operations.
        if (isa<MemRefType>(operand.getType()) &&
            visitedBuffers.insert(operand).second)
          for (Operation *user : operand.getUsers())
            addNeighbor(user);
      }
      for (Operation *user : op->getUsers())
        addNeighbor(user);
    }
    // Discovery can visit a consumer before its producer. Restore block
    // order for cloning and for writes to shared buffers.
    llvm::sort(
        ops, [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });

    auto shape = getCoordinateType(seed).getShape();
    SmallVector<AxisGroups> requests;
    // Dropping unit axes supplies a candidate even without a reshape user.
    // A consumer may request a further merge, e.g. 1x4x8 to 32. Keep both
    // candidates so a gapped layout can still fold to 4x8.
    if (auto units = getUnitGroups(shape); !units.empty())
      requests.push_back(std::move(units));
    // An input expansion offers its source rank. A collapse on a shared
    // buffer or tensor result requests the rank its user already consumes.
    DenseSet<Value> visitedOperands;
    for (Operation *op : ops) {
      for (Value operand : op->getOperands()) {
        if (!visitedOperands.insert(operand).second)
          continue;
        if (isa<MemRefType>(operand.getType()))
          for (Operation *user : operand.getUsers())
            if (auto collapse = dyn_cast<memref::CollapseShapeOp>(user))
              if (collapse->getBlock() == op->getBlock())
                requests.emplace_back(collapse.getReassociationIndices());
        if (auto groups = getExpansionGroups(operand);
            groups && !groups->empty())
          requests.push_back(std::move(*groups));
      }
      for (Operation *user : op->getUsers())
        if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(user))
          if (collapse->getBlock() == op->getBlock())
            requests.push_back(collapse.getReassociationIndices());
    }
    llvm::sort(requests);
    requests.erase(std::unique(requests.begin(), requests.end()),
                   requests.end());
    // Try each distinct grouping against the entire group before rewriting.
    // Prefer more axes removed from work, then more views eliminated.
    std::optional<FoldPlan> best;
    for (const auto &groups : requests) {
      auto plan = planGroup(ops, groups);
      if (plan &&
          (!best || std::tie(plan->computeGain, plan->removedViews) >
                        std::tie(best->computeGain, best->removedViews)))
        best = std::move(plan);
    }
    if (best)
      applyGroup(ops, *best, rewriter);
  }
}

//===----------------------------------------------------------------------===//
// Rewrite patterns
//===----------------------------------------------------------------------===//

namespace {
/// Apply the pass's scope filter to a rewrite that can also run on its own.
template <typename PatternT, typename OpTy>
class FilteredPattern : public OpRewritePattern<OpTy> {
public:
  FilteredPattern(MLIRContext *context,
                  std::function<bool(Operation *)> shouldSkip)
      : OpRewritePattern<OpTy>(context), innerPattern(context),
        shouldSkip(shouldSkip) {}

  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    if (shouldSkip(op)) {
      return failure();
    }

    return innerPattern.matchAndRewrite(op, rewriter);
  }

private:
  PatternT innerPattern;
  std::function<bool(Operation *)> shouldSkip;
};

// Allocations and memref descriptors

/// Let allocation users share a folded descriptor when their views permit it.
struct DropUnitDimsAllocPattern : public OpRewritePattern<memref::AllocOp> {
public:
  using OpRewritePattern<memref::AllocOp>::OpRewritePattern;
  /// Allocate at the highest rank requested by a collapse user, provided all
  /// other users can recover their views by collapsing or taking a window.
  static LogicalResult foldRequestedViews(memref::AllocOp allocOp,
                                          PatternRewriter &rewriter) {
    auto dstTy = allocOp.getType();
    SmallVector<memref::CollapseShapeOp> users;
    SmallVector<memref::SubViewOp> windows;
    if (!dstTy.hasStaticShape())
      return failure();
    // Collect the shapes requested by collapses and the descriptors needed
    // by subviews. Every use must be expressible on the replacement alloc.
    for (Operation *user : allocOp->getUsers()) {
      if (auto collapse = dyn_cast<memref::CollapseShapeOp>(user)) {
        if (collapse.getType().getRank() >= dstTy.getRank())
          return failure();
        users.push_back(collapse);
        continue;
      }
      auto window = dyn_cast<memref::SubViewOp>(user);
      if (!window || !window.getOffsets().empty() ||
          !window.getSizes().empty() || !window.getStrides().empty() ||
          !window.getType().hasStaticShape())
        return failure();
      auto layout = dyn_cast<StridedLayoutAttr>(window.getType().getLayout());
      if (!layout || ShapedType::isDynamic(layout.getOffset()) ||
          llvm::is_contained(layout.getStrides(), ShapedType::kDynamic) ||
          !window->getDiscardableAttrs().empty())
        return failure();
      windows.push_back(window);
    }
    if (users.empty())
      return failure();
    // For users requesting 4x8 and 32, allocate 4x8 once and collapse it
    // for the second user. Verify that every requested type is reachable.
    auto finest = llvm::max_element(users, [](auto a, auto b) {
                    return a.getType().getRank() < b.getType().getRank();
                  })->getType();
    SmallVector<SmallVector<ReassociationIndices>> remaps;
    for (auto user : users) {
      if (finest == user.getType()) {
        remaps.emplace_back();
        continue;
      }
      if (user.getType().getRank() >= finest.getRank())
        return failure();
      auto groups = getReassociationIndicesForReshape(finest, user.getType());
      if (!groups)
        return failure();
      remaps.push_back(*groups);
    }
    auto flat = cast<memref::AllocOp>(rewriter.clone(*allocOp));
    flat.getResult().setType(finest);
    // A static window on an identity-layout allocation has absolute
    // element offsets and strides relative to that same allocation.
    for (auto window : windows) {
      auto layout = cast<StridedLayoutAttr>(window.getType().getLayout());
      rewriter.setInsertionPoint(window);
      rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(
          window, window.getType(), flat, layout.getOffset(),
          window.getType().getShape(), layout.getStrides());
    }
    for (auto [user, groups] : llvm::zip(users, remaps)) {
      rewriter.setInsertionPoint(user);
      if (user.getType() == finest)
        rewriter.replaceOp(user, flat.getResult());
      else
        rewriter.replaceOpWithNewOp<memref::CollapseShapeOp>(
            user, user.getType(), flat, groups);
    }
    rewriter.eraseOp(allocOp);
    return success();
  }

  LogicalResult
  matchAndRewrite(memref::AllocOp allocOp,
                  mlir::PatternRewriter &rewriter) const override {

    auto dst = allocOp.getMemref();
    auto dstTy = cast<MemRefType>(dst.getType());
    if (dstTy.getRank() <= 1) {
      return rewriter.notifyMatchFailure(
          allocOp, "[DropUnitDimsAllocPattern] AllocOp rank <= 1");
    }
    if (!dstTy.getLayout().isIdentity()) {
      return rewriter.notifyMatchFailure(
          allocOp, "[DropUnitDimsAllocPattern] supports only identity layout");
    }

    // Keep the allocation's descriptor at calls and when every use needs an
    // original-rank subview for a structured buffer operation.
    if (llvm::any_of(dst.getUsers(),
                     [](Operation *user) {
                       return isa<CallOpInterface>(user) ||
                              user->hasTrait<OpTrait::ReturnLike>();
                     }) ||
        llvm::all_of(dst.getUsers(), [](Operation *user) {
          return isa<memref::CastOp>(user) ||
                 (isa<memref::SubViewOp>(user) &&
                  llvm::all_of(user->getUsers(), [](Operation *consumer) {
                    return isa<linalg::LinalgOp>(consumer);
                  }));
        }))
      return failure();
    // Prefer the rank users already request. Otherwise drop static unit axes
    // and expose the old rank through an expansion.
    if (succeeded(foldRequestedViews(allocOp, rewriter)))
      return success();
    auto groups = getUnitGroups(dstTy.getShape());
    if (groups.empty()) {
      return rewriter.notifyMatchFailure(
          allocOp,
          "[DropUnitDimsAllocPattern] shape does not contain unit dim");
    }

    // Preserve dynamic size operands, alignment, memory space and attributes.
    // Removing only static unit dimensions keeps the dynamic operands in order.
    auto newAlloc = cast<memref::AllocOp>(rewriter.clone(*allocOp));
    newAlloc.getResult().setType(
        memref::CollapseShapeOp::computeCollapsedType(dstTy, groups));
    rewriter.replaceOpWithNewOp<memref::ExpandShapeOp>(
        allocOp, dstTy, newAlloc.getResult(), groups);
    return success();
  }
};

/// Squeeze a descriptor when its users can accept the reconstructed layout.
struct DropUnitDimsReinterpretCastPattern
    : public OpRewritePattern<memref::ReinterpretCastOp> {
  using OpRewritePattern<memref::ReinterpretCastOp>::OpRewritePattern;

  /// Expansion reconstructs each outer stride as inner size * inner stride.
  /// Check the descriptor operands because equal dynamic layout types can
  /// carry different strides on a singleton axis.
  static bool preservesStrides(memref::ReinterpretCastOp op,
                               const AxisGroups &groups) {
    if (op.getType().getLayout().isIdentity())
      return true;
    auto sizes = op.getConstifiedMixedSizes();
    auto strides = op.getConstifiedMixedStrides();
    for (const auto &group : groups)
      for (int64_t axis : llvm::drop_begin(group))
        if (!isStrideProduct(strides[axis - 1], sizes[axis], strides[axis]))
          return false;
    return true;
  }

  LogicalResult
  matchAndRewrite(memref::ReinterpretCastOp op,
                  mlir::PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto resTy = op.getType();
    if (resTy.getRank() <= 1) {
      return rewriter.notifyMatchFailure(
          op,
          "[DropUnitDimsReinterpretCastPattern] ReinterpretCastOp's rank <= 1");
    }
    auto resShape = utils::getShape(resTy);
    auto reassocIdxVec = getUnitGroups(resShape);
    if (reassocIdxVec.empty()) {
      return rewriter.notifyMatchFailure(
          op, "[DropUnitDimsReinterpretCastPattern] ReinterpretCastOp's shape "
              "has none of unit dim");
    }
    // A destination already matches the transfer's tensor coordinates.
    // Squeezing it alone would have to restore those same axes for the write.
    if (!op->use_empty() && llvm::all_of(op->getUses(), [](OpOperand &use) {
          return use.getOperandNumber() == 1 &&
                 isa<bufferization::MaterializeInDestinationOp, hivm::StoreOp>(
                     use.getOwner());
        }))
      return failure();
    // Predict the descriptor users would see after collapsing and expanding.
    auto squeezedResType =
        memref::CollapseShapeOp::computeCollapsedType(resTy, reassocIdxVec);
    auto expanded = memref::ExpandShapeOp::computeExpandedType(
        squeezedResType, resShape, reassocIdxVec);
    if (failed(expanded))
      return failure();
    // Re-expansion can change a unit axis's stride without moving an element.
    // Only the uses below can tolerate that change in the descriptor.
    if ((*expanded != resTy || !preservesStrides(op, reassocIdxVec)) &&
        !llvm::all_of(op->getUsers(), [&](Operation *user) {
          if (auto collapse = dyn_cast<memref::CollapseShapeOp>(user))
            return collapse.getReassociationIndices() == reassocIdxVec &&
                   collapse.getType() == squeezedResType;
          return isa<memref::SubViewOp>(user)
                     ? llvm::all_of(user->getUsers(), isTransfer)
                     : isTransfer(user);
        }))
      return failure();
    auto [newOffsets, newSizes, newStrides] =
        getSqueezedLayout(op, resShape, reassocIdxVec, rewriter, loc);
    auto newOp = rewriter.create<memref::ReinterpretCastOp>(
        loc, squeezedResType, op.getSource(), newOffsets, newSizes, newStrides);
    // Use the original descriptor sizes. A static size operand can supply
    // a dynamically typed dimension without querying the replaced result.
    auto outputShape = op.getMixedSizes();
    materializeDynamicExtents(outputShape, resTy, rewriter, loc);
    auto expandOp = rewriter.create<memref::ExpandShapeOp>(
        loc, *expanded, newOp.getResult(), reassocIdxVec, outputShape);
    rewriter.replaceOp(op, expandOp);

    return success();
  }
};

/// Materialize a requested descriptor directly while its SSA sizes and
/// strides are available to prove contiguity.
struct CollapseReinterpretCast : OpRewritePattern<memref::CollapseShapeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CollapseShapeOp collapse,
                                PatternRewriter &rewriter) const override {
    auto cast = collapse.getSrc().getDefiningOp<memref::ReinterpretCastOp>();
    if (!cast || !cast->getDiscardableAttrs().empty() ||
        (!cast->hasOneUse() && !cast.getType().hasStaticShape()) ||
        cast->getBlock() != collapse->getBlock())
      return failure();
    AxisGroups groups(collapse.getReassociationIndices());
    auto view = planOperandView(cast, groups, collapse->getBlock());
    if (!view || view->groupedStrides.empty() ||
        !memref::CastOp::areCastCompatible(view->type, collapse.getType()))
      return failure();
    // The rebuilt descriptor can have more static layout information than
    // the collapse result. Keep the type its existing users expect.
    Value result = buildOperandView(cast, *view, groups, rewriter);
    if (result.getType() != collapse.getType())
      result = rewriter.create<memref::CastOp>(collapse.getLoc(),
                                               collapse.getType(), result);
    rewriter.replaceOp(collapse, result);
    return success();
  }
};

/// Recover a compatible cast result after folding its source. Retain the
/// result offset when it is compatible with the new source strides and shape.
struct RepairMemRefCastPattern : public OpRewritePattern<memref::CastOp> {
  using OpRewritePattern<memref::CastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CastOp op,
                                PatternRewriter &rewriter) const override {
    auto srcType = cast<MemRefType>(op.getSource().getType());
    auto resType = cast<MemRefType>(op.getResult().getType());

    if (memref::CastOp::areCastCompatible(srcType, resType))
      return failure();

    SmallVector<int64_t> srcStrides, resStrides;
    int64_t srcOffset, resOffset;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
    if (failed(getStridesAndOffset(srcType, srcStrides, srcOffset)) ||
#else
    if (failed(srcType.getStridesAndOffset(srcStrides, srcOffset)) ||
#endif
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
        failed(getStridesAndOffset(resType, resStrides, resOffset)))
#else
        failed(resType.getStridesAndOffset(resStrides, resOffset)))
#endif
      return failure();

    // Take the folded shape and strides from the source. The result can still
    // carry its original offset if the resulting cast is compatible.
    auto newLayout =
        StridedLayoutAttr::get(op->getContext(), resOffset, srcStrides);
    auto newResType =
        MemRefType::get(srcType.getShape(), srcType.getElementType(), newLayout,
                        srcType.getMemorySpace());

    if (!memref::CastOp::areCastCompatible(srcType, newResType))
      return failure();

    rewriter.modifyOpInPlace(op, [&]() { op.getResult().setType(newResType); });
    return success();
  }
};

/// Carry the folded source shape and layout into the destination memory space.
struct RepairMemorySpaceCastPattern
    : public OpRewritePattern<memref::MemorySpaceCastOp> {
  using OpRewritePattern<memref::MemorySpaceCastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::MemorySpaceCastOp op,
                                PatternRewriter &rewriter) const override {
    auto srcType = cast<MemRefType>(op.getSource().getType());
    auto resType = cast<MemRefType>(op.getResult().getType());

    if (srcType.getShape() == resType.getShape()) {
      SmallVector<int64_t> srcStrides, resStrides;
      int64_t srcOffset, resOffset;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
      if (succeeded(getStridesAndOffset(srcType, srcStrides, srcOffset)) &&
#else
      if (succeeded(srcType.getStridesAndOffset(srcStrides, srcOffset)) &&
#endif
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
          succeeded(getStridesAndOffset(resType, resStrides, resOffset)) &&
#else
          succeeded(resType.getStridesAndOffset(resStrides, resOffset)) &&
#endif
          srcStrides == resStrides && srcOffset == resOffset)
        return failure();
    }

    auto newResType =
        MemRefType::get(srcType.getShape(), srcType.getElementType(),
                        srcType.getLayout(), resType.getMemorySpace());

    rewriter.modifyOpInPlace(op, [&]() { op.getResult().setType(newResType); });
    return success();
  }
};

// Bufferization boundaries and transfers

/// Expose matching shapes on a single-element materialize_in_destination.
/// For example, a tensor<1x1xf32> may be written through a memref.cast from
/// memref<1x1xf32> to memref<?x?xf32>. Writing to the cast's source lets
/// isTransfer see the two unit axes on both operands.
struct CanonicalizeBufMIDPattern
    : public OpRewritePattern<bufferization::MaterializeInDestinationOp> {
public:
  using OpRewritePattern<
      bufferization::MaterializeInDestinationOp>::OpRewritePattern;
  LogicalResult
  matchAndRewrite(bufferization::MaterializeInDestinationOp materializeOp,
                  mlir::PatternRewriter &rewriter) const override {

    auto loc = materializeOp.getLoc();
    auto destination = materializeOp.getDest();
    auto destinationType = cast<ShapedType>(destination.getType());
    if (destinationType.getRank() <= 1) {
      return rewriter.notifyMatchFailure(
          materializeOp,
          "[CanonicalizeBufMIDPattern] MaterializeInDestinationOp's "
          "dst rank <= 1");
    }

    // Look through the cast for the static extents hidden at the write.
    auto *destinationDef = destination.getDefiningOp();
    if (!destinationDef || !isa<memref::CastOp>(destinationDef)) {
      return rewriter.notifyMatchFailure(
          materializeOp,
          "[CanonicalizeBufMIDPattern] MaterializeInDestinationOp's "
          "dst is not defined by memref.cast");
    }
    auto destinationCast = cast<memref::CastOp>(destinationDef);
    auto destinationBeforeCast = destinationCast.getSource();
    auto destinationTypeBeforeCast =
        cast<ShapedType>(destinationBeforeCast.getType());
    if (!destinationTypeBeforeCast.hasStaticShape()) {
      return rewriter.notifyMatchFailure(
          materializeOp,
          "[CanonicalizeBufMIDPattern] MaterializeInDestinationOp's "
          "dst is not defined by memref.cast with static shape");
    }
    auto elementCount = destinationTypeBeforeCast.getNumElements();
    if (elementCount != 1) {
      return rewriter.notifyMatchFailure(
          materializeOp,
          "[CanonicalizeBufMIDPattern] MaterializeInDestinationOp's "
          "dst has more than one elements");
    }

    // Bypass the cast only if the tensor already has those exact extents.
    auto sourceTensor = materializeOp.getSource();
    auto sourceTensorType = cast<TensorType>(sourceTensor.getType());
    auto tensorShape = utils::getShape(sourceTensorType);
    auto destinationShapeBeforeCast =
        utils::getShape(destinationTypeBeforeCast);
    if (destinationShapeBeforeCast != tensorShape) {
      return rewriter.notifyMatchFailure(
          materializeOp,
          "[CanonicalizeBufMIDPattern] MaterializeInDestinationOp's "
          "src is not the same shape as that of memref.cast's src");
    }

    auto replacement =
        rewriter.create<bufferization::MaterializeInDestinationOp>(
            loc, sourceTensor, destinationBeforeCast);
    replacement.setRestrictAttr(materializeOp.getRestrictAttr());
    replacement.setWritableAttr(materializeOp.getWritableAttr());
    rewriter.replaceOp(materializeOp, replacement);

    return success();
  }
};

/// Move a tensor collapse to the descriptor when the conversion can take a
/// folded view directly. Keep one conversion even when other users still
/// need the expansion.
struct FoldCollapseOfToTensor : OpRewritePattern<tensor::CollapseShapeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::CollapseShapeOp collapse,
                                PatternRewriter &rewriter) const override {
    auto op = collapse.getSrc().getDefiningOp<bufferization::ToTensorOp>();
    if (!op || collapse->getBlock() != op->getBlock() ||
        !isa<RankedTensorType>(op.getType()) ||
        cast<RankedTensorType>(op.getType()).getEncoding() ||
        collapse.getResultType().getEncoding())
      return failure();
    auto input = op.getMemref();
    AxisGroups groups(collapse.getReassociationIndices());
    auto view = planOperandView(input, groups, op->getBlock());
    // With other tensor users, reuse an expansion's input: its output sizes
    // are available below to restore the tensor shape for those users.
    if (!view || (!view->existing && view->groupedStrides.empty()) ||
        (!op->hasOneUse() && !view->existing) ||
        cast<ShapedType>(view->type).getShape() !=
            collapse.getType().getShape())
      return failure();

    // Convert the folded memref once. The collapse takes that tensor directly.
    rewriter.setInsertionPoint(op);
    Value flat = buildOperandView(input, *view, groups, rewriter);
    IRMapping mapping;
    mapping.map(input, flat);
    auto *replacement = rewriter.clone(*op, mapping);
    replacement->getResult(0).setType(collapse.getType());
    rewriter.replaceOp(collapse, replacement->getResult(0));
    if (!op->use_empty()) {
      auto expand = input.getDefiningOp<memref::ExpandShapeOp>();
      rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
          op, cast<RankedTensorType>(op.getType()), replacement->getResult(0),
          groups,
          getMixedValues(expand.getStaticOutputShape(), expand.getOutputShape(),
                         rewriter.getContext()));
    } else {
      rewriter.eraseOp(op);
    }
    return success();
  }
};

/// Drop static unit axes with a view when a collapse may require a contiguous
/// temporary, including at tensor argument boundaries.
struct SliceInsteadOfCollapse : OpRewritePattern<tensor::CollapseShapeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::CollapseShapeOp collapse,
                                PatternRewriter &rewriter) const override {
    Value source = collapse.getSrc();
    auto sourceType = collapse.getSrcType();
    auto resultType = collapse.getResultType();
    if (sourceType.getEncoding() || resultType.getEncoding() ||
        resultType.getRank() == 0)
      return failure();

    auto groups = collapse.getReassociationIndices();
    if (!onlyDropsUnitAxes(sourceType.getShape(), groups) ||
        !collapseMayCopy(source, groups))
      return failure();

    auto rank = sourceType.getRank();
    auto loc = collapse.getLoc();
    SmallVector<OpFoldResult> offsets(rank, rewriter.getIndexAttr(0));
    auto sizes = tensor::getMixedSizes(rewriter, loc, source);
    SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
    rewriter.replaceOpWithNewOp<tensor::ExtractSliceOp>(
        collapse, resultType, source, offsets, sizes, strides,
        llvm::to_vector(collapse->getDiscardableAttrs()));
    return success();
  }
};

/// Bypass an expanded transfer source when the destination producer can
/// supply the same folded shape. Requiring a reusable or rebuildable view
/// avoids trading the source expansion for a destination collapse.
template <typename TransferOp>
struct AbsorbTransferExpansion : OpRewritePattern<TransferOp> {
  using OpRewritePattern<TransferOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(TransferOp op,
                                PatternRewriter &rewriter) const override {
    if (!isTransfer(op))
      return failure();
    Value src = op->getOperand(0), dst = op->getOperand(1);
    auto groups = getExpansionGroups(src);
    if (!groups || groups->empty() ||
        groups->size() >= static_cast<size_t>(getCoordinateType(op).getRank()))
      return failure();
    // The source expansion supplies the grouping. Check whether the
    // destination can supply the same shape before changing either operand.
    auto view = planOperandView(dst, *groups, op->getBlock());
    if (!view ||
        (!view->existing && view->groupedStrides.empty() && !view->slice))
      return failure();
    Value flatSrc = src.getDefiningOp()->getOperand(0);
    if (cast<ShapedType>(flatSrc.getType()).getShape() !=
        cast<ShapedType>(view->type).getShape())
      return failure();
    auto dest = buildOperandView(dst, *view, *groups, rewriter);
    rewriter.modifyOpInPlace(op, [&] {
      op->setOperand(0, flatSrc);
      op->setOperand(1, dest);
    });
    return success();
  }
};

// Reshapes and slices

/// Replace expand followed by a partial collapse with one expansion. For
/// example, [m*n] -> [1, m, n] -> [m, n] needs the original SSA values for
/// m and n because their product alone does not determine either extent.
template <typename CollapseOp, typename ExpandOp>
struct ComposeDynamicExpansion : OpRewritePattern<CollapseOp> {
  explicit ComposeDynamicExpansion(MLIRContext *context)
      : OpRewritePattern<CollapseOp>(context, PatternBenefit(2)) {}

  LogicalResult matchAndRewrite(CollapseOp collapse,
                                PatternRewriter &rewriter) const override {
    auto expand = collapse.getSrc().template getDefiningOp<ExpandOp>();
    if (!expand || expand.getOutputShape().empty() ||
        collapse.getType().getRank() <= expand.getSrcType().getRank())
      return failure();
    if constexpr (std::is_same_v<ExpandOp, memref::ExpandShapeOp>) {
      if (!expand.getSrcType().getLayout().isIdentity() ||
          !expand.getType().getLayout().isIdentity() ||
          !collapse.getType().getLayout().isIdentity())
        return failure();
    }

    // Each collapse group produces one final axis. Collect its index in the
    // group for the original source axis that supplied all its dimensions.
    // The endpoints must coincide before advancing to the next source axis.
    auto collapsed = collapse.getReassociationIndices();
    AxisGroups composed;
    size_t next = 0;
    for (const auto &expanded : expand.getReassociationIndices()) {
      auto &group = composed.emplace_back();
      while (next < collapsed.size() &&
             collapsed[next].back() <= expanded.back())
        group.push_back(next++);
      if (group.empty() || collapsed[group.back()].back() != expanded.back())
        return failure();
    }
    if (next != collapsed.size())
      return failure();

    // Recover each final extent by multiplying the expansion sizes covered
    // by its collapse group. This also works when several factors are dynamic.
    auto sizes = getMixedValues(expand.getStaticOutputShape(),
                                expand.getOutputShape(), rewriter.getContext());
    auto shape = collapseSizes(sizes, collapsed, rewriter, collapse.getLoc());
    materializeDynamicExtents(shape, collapse.getType(), rewriter,
                              collapse.getLoc());
    rewriter.template replaceOpWithNewOp<ExpandOp>(
        collapse, collapse.getType(), expand.getSrc(), composed, shape);
    return success();
  }
};

/// Bypass a full, unit-step subview when its source already has the required
/// type. Equal dynamic types alone do not prove the window spans the source.
struct FoldFullSubview : OpRewritePattern<memref::SubViewOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::SubViewOp slice,
                                PatternRewriter &rewriter) const override {
    auto src = slice.getSource().getDefiningOp<memref::ReinterpretCastOp>();
    if (!src || src.getType() != slice.getType() ||
        !isEqualConstantIntOrValueArray(src.getMixedSizes(),
                                        slice.getMixedSizes()) ||
        !llvm::all_of(slice.getStaticOffsets(),
                      [](int64_t v) { return v == 0; }) ||
        !llvm::all_of(slice.getStaticStrides(),
                      [](int64_t v) { return v == 1; }) ||
        !slice->getDiscardableAttrs().empty())
      return failure();
    rewriter.replaceOp(slice, src.getResult());
    return success();
  }
};

/// Take the same tensor window directly from the input of a unit expansion.
struct ProjectExtractThroughExpansion
    : OpRewritePattern<tensor::ExtractSliceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ExtractSliceOp slice,
                                PatternRewriter &rewriter) const override {
    auto projection = planSliceProjection(slice, slice.getType());
    if (!projection)
      return failure();
    rewriter.replaceOp(slice,
                       projection->build(slice, slice.getType(), rewriter));
    return success();
  }
};

/// Project a scalar update through a unit expansion and its inverse collapse.
/// Loop folding can create this pair around a write to the loop argument.
struct ProjectInsertThroughExpansion
    : OpRewritePattern<tensor::CollapseShapeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::CollapseShapeOp collapse,
                                PatternRewriter &rewriter) const override {
    auto insert = collapse.getSrc().getDefiningOp<tensor::InsertOp>();
    if (!insert || !insert->hasOneUse() ||
        !collapse->getDiscardableAttrs().empty())
      return failure();
    auto expand = insert.getDest().getDefiningOp<tensor::ExpandShapeOp>();
    auto groups = collapse.getReassociationIndices();
    auto expandedType = collapse.getSrcType();
    if (!expand || collapse.getResultType() != expand.getSrcType() ||
        expandedType.getEncoding() || expand.getSrcType().getEncoding() ||
        groups != expand.getReassociationIndices() ||
        !onlyDropsUnitAxes(expandedType.getShape(), groups))
      return failure();

    // Keep the index of the varying axis in each group. In an all-unit group
    // every valid index is zero, so any of the original indices is equivalent.
    SmallVector<Value> indices;
    for (const auto &group : groups) {
      auto varying = llvm::find_if(group, [&](int64_t axis) {
        return expandedType.getDimSize(axis) != 1;
      });
      int64_t axis = varying == group.end() ? group.front() : *varying;
      indices.push_back(insert.getIndices()[axis]);
    }
    auto projected = rewriter.create<tensor::InsertOp>(
        insert.getLoc(), insert.getScalar(), expand.getSrc(), indices);
    projected->setDiscardableAttrs(
        llvm::to_vector(insert->getDiscardableAttrs()));
    rewriter.replaceOp(collapse, projected.getResult());
    return success();
  }
};

/// Push a requested collapse through a rank-preserving subview when every
/// merged group spans the full source axes. Singleton groups keep their
/// original window, including dynamic sizes and nonzero offsets.
/// For example, a [rows, 4, 8] window spanning the inner 4x8 plane becomes
/// [rows, 32]. Selecting four columns of each eight-column row would leave
/// gaps, so the same projection would select different elements.
struct FoldCollapseOfSubview : OpRewritePattern<memref::CollapseShapeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(memref::CollapseShapeOp collapse,
                                PatternRewriter &rewriter) const override {
    auto slice = collapse.getSrc().getDefiningOp<memref::SubViewOp>();
    if (!slice || !slice->hasOneUse() ||
        slice.getType().getRank() != slice.getSourceType().getRank())
      return failure();
    auto source = slice.getSource().getDefiningOp<memref::ReinterpretCastOp>();
    if (!source || !source->hasOneUse() ||
        source->getBlock() != collapse->getBlock())
      return failure();

    AxisGroups groups(collapse.getReassociationIndices());
    auto view = planOperandView(source, groups, collapse->getBlock());
    // First prove the source descriptor can represent the requested groups.
    // The window on that descriptor must still select the original elements.
    if (!view || view->groupedStrides.empty())
      return failure();
    auto sourceType = cast<MemRefType>(view->type);
    auto sourceSizes = source.getConstifiedMixedSizes();
    auto windowSizes = slice.getMixedSizes();
    auto windowOffsets = slice.getMixedOffsets();
    auto windowStrides = slice.getMixedStrides();
    SmallVector<OpFoldResult> offsets, strides;
    SmallVector<int64_t> staticOffsets, staticSizes, staticStrides;
    for (auto [idx, group] : llvm::enumerate(groups)) {
      int64_t first = group.front();
      if (group.size() > 1)
        for (int64_t axis : group)
          if (getConstantIntValue(windowOffsets[axis]) != 0 ||
              getConstantIntValue(windowStrides[axis]) != 1 ||
              !isEqualConstantIntOrValue(windowSizes[axis], sourceSizes[axis]))
            return failure();
      staticOffsets.push_back(slice.getStaticOffsets()[first]);
      staticStrides.push_back(slice.getStaticStrides()[first]);
      offsets.push_back(windowOffsets[first]);
      strides.push_back(windowStrides[first]);
      staticSizes.push_back(group.size() == 1 ? slice.getStaticSizes()[first]
                                              : sourceType.getDimSize(idx));
    }
    // Subview steps are relative to the source strides. A step of 2 on an
    // axis with stride 100 must give the collapsed result a stride of 200.
    if (memref::SubViewOp::inferResultType(sourceType, staticOffsets,
                                           staticSizes,
                                           staticStrides) != collapse.getType())
      return failure();

    Value folded = buildOperandView(source, *view, groups, rewriter);
    // Merged axes span the full descriptor extent. A single-axis group can
    // still select a shorter window, such as a runtime number of planes.
    auto sizes =
        folded.getDefiningOp<memref::ReinterpretCastOp>().getMixedSizes();
    for (auto [idx, group] : llvm::enumerate(groups))
      if (group.size() == 1)
        sizes[idx] = windowSizes[group.front()];
    rewriter.replaceOpWithNewOp<memref::SubViewOp>(
        collapse, collapse.getType(), folded, offsets, sizes, strides,
        llvm::to_vector(slice->getDiscardableAttrs()));
    return success();
  }
};

/// Slice a lower-rank source by bypassing an expansion or folding unit axes.
/// In the latter case, expand the sliced window to the shape its users expect.
template <typename SubViewOp>
struct DropUnitDimsSubViewPattern : public OpRewritePattern<SubViewOp> {
  using OpRewritePattern<SubViewOp>::OpRewritePattern;

  LogicalResult
  matchAndRewrite(SubViewOp op,
                  mlir::PatternRewriter &rewriter) const override {
    // Try the unexpanded source first. Even a rank-reducing slice can move
    // across expand_shape if its result type and selected elements agree.
    if (auto projection = planSliceProjection(op, op.getType())) {
      rewriter.replaceOp(op, projection->build(op, op.getType(), rewriter));
      return success();
    }
    // The fallback uses the source's axis groups to restore the result rank.
    // A slice that already dropped axes needs its own result-axis mapping.
    if (op.getSourceType().getRank() != op.getType().getRank())
      return failure();
    if constexpr (std::is_same_v<SubViewOp, memref::SubViewOp>) {
      // Other users may depend on the original subview descriptor.
      if (llvm::any_of(op->getUsers(), [](Operation *user) {
            return !isTransfer(user) && !isa<bufferization::ToTensorOp>(user);
          }))
        return failure();
      // A tensor collapse requests a grouping and a return fixes a boundary
      // type. Let the planner see these uses together with the descriptor.
      if (llvm::any_of(op->getUsers(), [](Operation *user) {
            return isa<bufferization::ToTensorOp>(user) &&
                   llvm::any_of(user->getUsers(), [](Operation *consumer) {
                     return isa<tensor::CollapseShapeOp>(consumer) ||
                            consumer->hasTrait<OpTrait::ReturnLike>();
                   });
          }))
        return failure();
      if (succeeded(foldBoundedPrefix(op, rewriter)))
        return success();
    }
    auto srcShape = op.getSourceType().getShape();
    auto reassocIdxVec = getUnitGroups(srcShape);
    if (reassocIdxVec.empty())
      return failure();
    auto src = op.getSource();
    if constexpr (std::is_same_v<SubViewOp, tensor::ExtractSliceOp>) {
      // A slice can drop static size-one window axes at its result. Collapsing
      // its entire source first may force bufferization to copy the input.
      if (collapseMayCopy(src, reassocIdxVec) &&
          llvm::all_of(
              llvm::zip(op.getSourceType().getShape(), op.getStaticSizes()),
              [](auto axis) {
                return std::get<0>(axis) != 1 || std::get<1>(axis) == 1;
              }))
        return failure();
    }
    auto loc = op.getLoc();

    // A [1, 4] window of a 1x16 source becomes a [4] window of a 16-element
    // source. The surviving coordinate keeps its original offset and step.
    Value collapsedSrc = collapseUnitDims(src, reassocIdxVec, rewriter, loc);
    if (!collapsedSrc)
      return failure();
    auto [newOffsets, newSizes, newStrides] =
        getSqueezedLayout(op, srcShape, reassocIdxVec, rewriter, loc);
    auto newOp = rewriter.create<SubViewOp>(loc, collapsedSrc, newOffsets,
                                            newSizes, newStrides);

    // Restore the window extents (1x4 above), including runtime slice sizes.
    auto outputShape = op.getMixedSizes();
    materializeDynamicExtents(outputShape, op.getType(), rewriter, loc);
    if constexpr (std::is_same_v<SubViewOp, memref::SubViewOp>)
      rewriter.replaceOpWithNewOp<memref::ExpandShapeOp>(
          op, op.getType().getShape(), newOp.getResult(), reassocIdxVec,
          outputShape);
    else
      rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(
          op, op.getType(), newOp.getResult(), reassocIdxVec, outputShape);

    return success();
  }
};

/// Fold an insert in destination coordinates. Inserting a 1x4 row into a
/// 1x16 destination at [0, j] becomes a four-element insert at [j].
struct DropUnitDimsInsertSlicePattern
    : public OpRewritePattern<tensor::InsertSliceOp> {
  using OpRewritePattern<tensor::InsertSliceOp>::OpRewritePattern;

  LogicalResult
  matchAndRewrite(tensor::InsertSliceOp op,
                  mlir::PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto src = op.getSource();
    auto dst = op.getDest();

    auto dstShape = utils::getShape(op.getDestType());
    auto groups = getUnitGroups(dstShape);
    if (groups.empty())
      return failure();
    auto srcExpand = src.getDefiningOp<tensor::ExpandShapeOp>();
    // Compare the expansion extents with the insertion sizes, including SSA
    // values for dynamic extents.
    auto expandedSource =
        srcExpand && isEqualConstantIntOrValueArray(
                         srcExpand.getMixedOutputShape(), op.getMixedSizes());
    if (!expandedSource && !src.getType().hasStaticShape())
      return failure();
    bool foldedResultUsed = llvm::any_of(op->getUsers(), [&](Operation *user) {
      auto collapse = dyn_cast<tensor::CollapseShapeOp>(user);
      return collapse && collapse.getResultType() ==
                             tensor::CollapseShapeOp::inferCollapsedType(
                                 op.getDestType(), groups);
    });
    // A neighboring expansion, collapse, or empty destination can absorb a
    // reshape introduced by folding this insert.
    if (!expandedSource && !foldedResultUsed &&
        !dst.getDefiningOp<tensor::EmptyOp>() &&
        !dst.getDefiningOp<tensor::ExpandShapeOp>())
      return failure();

    // Reuse the unexpanded source only if it groups the axes the same way.
    // With different groups, a static source can still be collapsed below.
    if (expandedSource) {
      expandedSource = srcExpand.getReassociationIndices() == groups;
      if (!expandedSource && !src.getType().hasStaticShape())
        return failure();
    }
    // Express the destination window in folded coordinates. The source may
    // already have lower rank because insert_slice permits rank reduction.
    auto [offsets, sizes, strides] =
        getSqueezedLayout(op, dstShape, groups, rewriter, loc);
    auto buildStridedView = [&](Value operand,
                                const AxisGroups &operandGroups) -> Value {
      if (operandGroups.empty() || !collapseMayCopy(operand, operandGroups))
        return {};
      auto type = cast<RankedTensorType>(operand.getType());
      if (type.getEncoding())
        return {};
      // A unit-only view can retain arbitrary strides. A collapse of the
      // insertion destination can otherwise force a full copy before writing
      // the insertion window.
      auto foldedType =
          tensor::CollapseShapeOp::inferCollapsedType(type, operandGroups);
      return tensor::createCanonicalRankReducingExtractSliceOp(
          rewriter, loc, operand, foldedType);
    };
    Value flatDst;
    {
      // A DPS producer can write directly into the insertion window only
      // when the folded destination is available before the producer.
      OpBuilder::InsertionGuard guard(rewriter);
      Value tile = expandedSource ? Value(srcExpand.getSrc()) : Value(src);
      Operation *producer = tile.getDefiningOp();
      if (producer && producer->getBlock() == op->getBlock() &&
          isa<DestinationStyleOpInterface>(producer) &&
          DominanceInfo().properlyDominates(dst, producer))
        rewriter.setInsertionPoint(producer);
      flatDst = buildStridedView(dst, groups);
    }
    if (!flatDst)
      flatDst = rewriter.create<tensor::CollapseShapeOp>(loc, dst, groups);
    Value flatSrc = src;
    if (expandedSource) {
      flatSrc = srcExpand.getSrc();
    } else {
      auto sourceGroups = getUnitGroups(op.getSourceType().getShape());
      if (auto view = buildStridedView(src, sourceGroups))
        flatSrc = view;
      else if (auto collapsed =
                   collapseUnitDims(src, sourceGroups, rewriter, loc))
        flatSrc = collapsed;
    }
    auto inserted = rewriter.create<tensor::InsertSliceOp>(
        loc, flatSrc, flatDst, offsets, sizes, strides,
        llvm::to_vector(op->getDiscardableAttrs()));
    // The result includes elements outside the window, so restore the full
    // destination shape (1x16 in the example above).
    auto shape = tensor::getMixedSizes(rewriter, loc, dst);
    rewriter.replaceOpWithNewOp<tensor::ExpandShapeOp>(op, op.getType(),
                                                       inserted, groups, shape);
    return success();
  }
};

/// Supply compatible collapse consumers with a shared rank-reduced extract.
/// Preserve the original window for consumers that need its original rank.
struct FoldCollapsesIntoExtractSlice
    : public OpRewritePattern<tensor::ExtractSliceOp> {
  using OpRewritePattern<tensor::ExtractSliceOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ExtractSliceOp slice,
                                PatternRewriter &rewriter) const override {
    if (slice.getType().getEncoding() || slice.getSourceType().getEncoding())
      return failure();
    // Group all compatible requests so each result type needs only one slice.
    // Both reductions retain the varying window axes in their original order.
    llvm::MapVector<RankedTensorType, SmallVector<tensor::CollapseShapeOp>>
        collapsesByType;
    for (Operation *user : slice->getUsers()) {
      auto collapse = dyn_cast<tensor::CollapseShapeOp>(user);
      if (!collapse || collapse.getResultType().getEncoding() ||
          !collapse->getDiscardableAttrs().empty() ||
          !computeRankReductionMask(slice.getStaticSizes(),
                                    collapse.getResultType().getShape()) ||
          !onlyDropsUnitAxes(slice.getType().getShape(),
                             collapse.getReassociationIndices()))
        continue;
      collapsesByType[collapse.getResultType()].push_back(collapse);
    }
    if (collapsesByType.empty())
      return failure();

    for (auto &[type, collapses] : collapsesByType) {
      auto reduced = rewriter.create<tensor::ExtractSliceOp>(
          slice.getLoc(), type, slice.getSource(), slice.getMixedOffsets(),
          slice.getMixedSizes(), slice.getMixedStrides(),
          llvm::to_vector(slice->getDiscardableAttrs()));
      for (auto collapse : collapses)
        rewriter.replaceOp(collapse, reduced.getResult());
    }
    if (slice->use_empty())
      rewriter.eraseOp(slice);
    return success();
  }
};

/// Fold just the source of an ordinary or parallel insert when its producer
/// can supply the lower rank. The destination window keeps its coordinates.
template <typename InsertOpTy>
struct RankReducedInsertSliceOp : public OpRewritePattern<InsertOpTy> {
  using OpRewritePattern<InsertOpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(InsertOpTy insertSliceOp,
                                PatternRewriter &rewriter) const override {
    RankedTensorType sourceType = insertSliceOp.getSourceType();
    SmallVector<OpFoldResult> targetShape;
    for (auto size : sourceType.getShape())
      targetShape.push_back(rewriter.getIndexAttr(size));
    auto reassociation =
        linalg::getReassociationMapForFoldingUnitDims(targetShape);
    if (!reassociation ||
        reassociation->size() == static_cast<size_t>(sourceType.getRank()))
      return failure();

    // Only request a rank the source producer can supply directly.
    Value source = insertSliceOp.getSource();
    if (!source.getDefiningOp<tensor::ExtractSliceOp>() &&
        !source.getDefiningOp<tensor::EmptyOp>() &&
        getExpansionGroups(source) != *reassociation)
      return failure();

    Location loc = insertSliceOp.getLoc();
    tensor::CollapseShapeOp reshapedSource;
    {
      OpBuilder::InsertionGuard g(rewriter);
      // A parallel combining region holds the insert. Compute its source
      // reshape before the parent so the folded value dominates the region.
      if (std::is_same<InsertOpTy, tensor::ParallelInsertSliceOp>::value)
        rewriter.setInsertionPoint(insertSliceOp->getParentOp());
      reshapedSource = rewriter.create<tensor::CollapseShapeOp>(
          loc, insertSliceOp.getSource(), *reassociation);
    }
    rewriter.modifyOpInPlace(insertSliceOp, [&] {
      insertSliceOp.getSourceMutable().assign(reshapedSource);
    });
    return success();
  }
};

// HFusion, SCF and Linalg operations

/// Fold the unit trailing dimension produced by deinterleaving a two-element
/// channel. For example:
///
///   tensor<64x2xf32> -> tensor<64x1xf32>
///
/// is equivalent to deinterleaving the flattened pair dimension:
///
///   tensor<128xf32> -> tensor<64xf32>
///
/// An expand_shape is kept at the replacement boundary for users that still
/// require the original rank.
struct DropUnitDimsDeinterleavePattern
    : public OpRewritePattern<hfusion::DeinterleaveOp> {
  using OpRewritePattern<hfusion::DeinterleaveOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::DeinterleaveOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getOutput().size() != 1)
      return failure();

    auto inputType = dyn_cast<RankedTensorType>(op.getInput().getType());
    auto outputType = dyn_cast<RankedTensorType>(op.getOutput()[0].getType());

    if (!inputType || !outputType || inputType.getRank() <= 1 ||
        inputType.getRank() != outputType.getRank())
      return failure();
    // Each row must contain exactly one element of each channel so flattening
    // the last two axes preserves the channel selected in every row.
    int64_t lastDim = inputType.getRank() - 1;
    if (outputType.getDimSize(lastDim) != 1 ||
        inputType.getDimSize(lastDim) !=
            hfusion::DeinterleaveOp::getDeInterLeaveChannelNum())
      return failure();

    SmallVector<ReassociationIndices> reassociation;
    reassociation.reserve(lastDim);
    for (int64_t dim = 0; dim < lastDim - 1; ++dim)
      reassociation.push_back({dim});
    reassociation.push_back({lastDim - 1, lastDim});
    Location loc = op.getLoc();
    Value collapsedInput = rewriter.create<tensor::CollapseShapeOp>(
        loc, op.getInput(), reassociation);
    auto squeezedOutputType =
        tensor::CollapseShapeOp::inferCollapsedType(outputType, reassociation);
    auto newDeinterleave = rewriter.create<hfusion::DeinterleaveOp>(
        loc, TypeRange{squeezedOutputType}, collapsedInput,
        op.getChannelIndexAttr());
    Value expandedOutput = rewriter.create<tensor::ExpandShapeOp>(
        loc, outputType, newDeinterleave.getOutput()[0], reassociation);
    rewriter.replaceOp(op, expandedOutput);
    return success();
  }
};

/// Print the folded operand with the original formatting and signedness.
struct DropUnitDimsPrintOpPattern : public OpRewritePattern<hfusion::PrintOp> {
  using OpRewritePattern<hfusion::PrintOp>::OpRewritePattern;

  LogicalResult
  matchAndRewrite(hfusion::PrintOp op,
                  mlir::PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto arg = op.getArg();

    auto collapsedArg = tryCollapseValue(arg, rewriter, loc);
    if (!collapsedArg) {
      return failure();
    }

    // Read `is_signed` before replacing the op: replaceOpWithNewOp destroys it.
    // The attribute records the signedness of the printed value and must
    // survive the rebuild.
    auto isSignedAttr = op->getAttrOfType<DenseI32ArrayAttr>("is_signed");
    auto newPrintOp = rewriter.replaceOpWithNewOp<hfusion::PrintOp>(
        op, op.getPrefix(), op.getHex(), collapsedArg);
    if (isSignedAttr)
      newPrintOp->setAttr("is_signed", isSignedAttr);

    return success();
  }
};

/// Carry a tensor at lower rank across loop iterations. The init, iter_arg,
/// yield and result must agree even when body or result users need the old
/// rank.
struct DropUnitDimsSCFForPattern : public OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto mutableInits = op.getInitArgsMutable();
    auto mutableYields = op.getYieldedValuesMutable().value();
    auto results = op.getResults();
    auto yieldOp = dyn_cast<scf::YieldOp>(op.getBody()->getTerminator());
    if (!yieldOp) {
      return rewriter.notifyMatchFailure(op, "scf.for has no yield|inits");
    }
    // Each init has a corresponding iter_arg, yield operand and result.
    // Choose the grouping separately for each loop-carried tensor.
    bool isModified = false;
    for (auto [idx, init] : llvm::enumerate(mutableInits)) {
      auto initVal = init.get();
      rewriter.setInsertionPoint(op);
      auto type = dyn_cast<RankedTensorType>(initVal.getType());
      if (!type)
        continue;
      auto reassocIdxVec = getUnitGroups(type.getShape());
      if (Value collapsedInit =
              collapseUnitDims(initVal, reassocIdxVec, rewriter, loc)) {
        auto collapsedInitTy = collapsedInit.getType();
        mutableInits[idx].assign(collapsedInit);
        auto iterArg = op.getRegionIterArg(idx);
        iterArg.setType(collapsedInitTy);
        rewriter.setInsertionPointToStart(op.getBody());
        // The loop carries the folded type. Existing body operations still
        // consume the original shape through this expansion of the iter_arg.
        auto expandedIterArg = rewriter.create<tensor::ExpandShapeOp>(
            loc, type, iterArg, reassocIdxVec);
        rewriter.replaceAllUsesExcept(iterArg, expandedIterArg,
                                      expandedIterArg);
        // Pass the folded type back to the next iteration.
        auto origYield = mutableYields[idx].get();
        rewriter.setInsertionPoint(yieldOp);
        auto collapsedYieldVal = rewriter.create<tensor::CollapseShapeOp>(
            loc, collapsedInitTy, origYield, reassocIdxVec);
        mutableYields[idx].assign(collapsedYieldVal);
        // Supply the original result type to users outside the loop.
        auto res = results[idx];
        auto resOrigTy = res.getType();
        res.setType(collapsedInitTy);
        rewriter.setInsertionPointAfter(op);
        auto expandResOp = rewriter.create<tensor::ExpandShapeOp>(
            loc, resOrigTy, res, reassocIdxVec);
        auto expandedRes = expandResOp.getResult();
        rewriter.replaceAllUsesExcept(res, expandedRes, expandResOp);
        LDBG("After altering: " << (op->getParentOp() ? *(op->getParentOp())
                                                      : *op));
        isModified = true;
      }
    }
    if (!isModified) {
      return rewriter.notifyMatchFailure(op, "scf.for has nothing to modify");
    }
    return success();
  }
};

/// Fold unit iteration axes of supported structured ops. Reductions also
/// require preserving the contribution of the initializer.
struct DropUnitDimsLinalgOp
    : public OpInterfaceRewritePattern<linalg::LinalgOp> {
  using OpInterfaceRewritePattern<linalg::LinalgOp>::OpInterfaceRewritePattern;
  DropUnitDimsLinalgOp(MLIRContext *context,
                       std::function<bool(Operation *)> shouldSkip,
                       linalg::ControlDropUnitDims options = {},
                       PatternBenefit benefit = 1)
      : OpInterfaceRewritePattern<linalg::LinalgOp>(context, benefit),
        options(std::move(options)), shouldSkip(shouldSkip) {}

  /// Replace a one-iteration reduction when the combiner and its actual seed
  /// allow the result to be expressed directly from the collapsed input.
  static bool rewriteUnitReduction(PatternRewriter &rewriter,
                                   linalg::ReduceOp op) {
    if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 ||
        op.getDimensions().size() != 1)
      return false;
    Value input = op.getInputs().front();
    auto type = cast<RankedTensorType>(input.getType());
    int64_t axis = op.getDimensions().front();
    if (type.getRank() < 2 || type.getDimSize(axis) != 1 || type.getEncoding())
      return false;
    // Check that the body yields combine(input, accumulator) in either
    // operand order. The seed checks rely on this being the whole body.
    Block &body = op.getRegion().front();
    if (!llvm::hasSingleElement(body.without_terminator()))
      return false;
    Operation &combine = body.front();
    if (combine.getNumOperands() != 2 || combine.getNumResults() != 1 ||
        body.getTerminator()->getOperand(0) != combine.getResult(0) ||
        !((combine.getOperand(0) == body.getArgument(0) &&
           combine.getOperand(1) == body.getArgument(1)) ||
          (combine.getOperand(0) == body.getArgument(1) &&
           combine.getOperand(1) == body.getArgument(0))))
      return false;

    auto init = op.getInits().front();
    // Each lane executes combine(input, seed) once. For integer addition,
    // forwarding the input is valid only when the initializer supplies zero.
    Attribute seed;
    if (auto fill = init.getDefiningOp<linalg::FillOp>())
      matchPattern(fill.getInputs().front(), m_Constant(&seed));
    else if (SplatElementsAttr splat; matchPattern(init, m_Constant(&splat)))
      seed = splat.getSplatValue<Attribute>();
    if (!seed)
      return false;
    bool maxNum = isa<arith::MaxNumFOp>(combine);
    bool normalizeNaN = maxNum || isa<arith::MinNumFOp>(combine);
    if (normalizeNaN) {
      auto fp = cast<FloatAttr>(seed).getValue();
      if (!fp.isInfinity() || fp.isNegative() != maxNum ||
          !type.hasStaticShape())
        return false;
    } else if (!isa<IntegerType>(type.getElementType()) ||
               arith::getNeutralElement(&combine).value_or(TypedAttr{}) !=
                   seed) {
      return false;
    }
    auto resultType = cast<RankedTensorType>(init.getType());
    if (resultType.getEncoding())
      return false;
    Location loc = op.getLoc();
    auto groups = reshape_utils::getReAssociation({axis}, type.getRank());
    Value result = rewriter.create<tensor::CollapseShapeOp>(loc, resultType,
                                                            input, groups);
    if (normalizeNaN) {
      // maxnum/minnum choose the numeric seed when the sole input is NaN.
      auto mask = rewriter.create<hfusion::IsNanOp>(
          loc, resultType.clone(rewriter.getI1Type()), result);
      result = rewriter
                   .create<hfusion::SelectOp>(loc, TypeRange{resultType},
                                              ValueRange{mask, init, result},
                                              ValueRange{init})
                   .getResultTensors()
                   .front();
    }
    rewriter.replaceOp(op, result);
    return true;
  }

  LogicalResult matchAndRewrite(linalg::LinalgOp linalgOp,
                                PatternRewriter &rewriter) const override {
    if (isa<linalg::MatmulOp, linalg::QuantizedMatmulOp,
            linalg::MatmulTransposeAOp, linalg::MatmulTransposeBOp,
            linalg::Mmt4DOp, linalg::BatchMmt4DOp, linalg::BatchMatmulOp,
            linalg::BatchMatmulTransposeAOp, linalg::BatchMatmulTransposeBOp,
            linalg::QuantizedBatchMatmulOp, linalg::BatchReduceMatmulOp,
            hfusion::Conv1DOp, hfusion::Conv2DOp, hfusion::Conv3DOp,
            linalg::Conv1DOp, linalg::Conv2DOp, linalg::Conv3DOp,
            linalg::Conv1DNwcWcfOp, linalg::Conv1DNcwFcwOp,
            linalg::Conv2DNhwcHwcfOp, linalg::Conv2DNhwcFhwcOp,
            linalg::Conv2DNhwcHwcfQOp, linalg::Conv2DNhwcFhwcQOp,
            linalg::Conv2DNchwFchwOp, linalg::Conv2DNgchwFgchwOp,
            linalg::Conv2DNgchwGfchwOp, linalg::Conv2DNgchwGfchwQOp,
            linalg::Conv3DNdhwcDhwcfOp, linalg::Conv3DNdhwcDhwcfQOp,
            linalg::Conv3DNcdhwFcdhwOp, linalg::DepthwiseConv1DNwcWcOp,
            linalg::DepthwiseConv1DNcwCwOp, linalg::DepthwiseConv1DNwcWcmOp,
            linalg::DepthwiseConv2DNhwcHwcOp, linalg::DepthwiseConv2DNchwChwOp,
            linalg::DepthwiseConv2DNhwcHwcQOp,
            linalg::DepthwiseConv2DNhwcHwcmOp,
            linalg::DepthwiseConv2DNhwcHwcmQOp,
            linalg::DepthwiseConv3DNdhwcDhwcOp,
            linalg::DepthwiseConv3DNcdhwCdhwOp,
            linalg::DepthwiseConv3DNdhwcDhwcmOp, linalg::PoolingNdhwcSumOp,
            linalg::PoolingNdhwcMaxOp, linalg::PoolingNdhwcMinOp,
            linalg::FillRng2DOp>(linalgOp.getOperation())) {
      return rewriter.notifyMatchFailure(
          linalgOp,
          "Ops like matmul cannot drop unit-dim (e.g. matmul 5x1 X 1x6)");
    }

    if (shouldSkip(linalgOp.getOperation())) {
      return rewriter.notifyMatchFailure(linalgOp,
                                         "Do not process ops inside scope");
    }
    // Preserve rank one when generic folding would produce a scalar tensor.
    auto reduce = dyn_cast<linalg::ReduceOp>(linalgOp.getOperation());
    if (reduce && reduce.hasPureTensorSemantics()) {
      if (rewriteUnitReduction(rewriter, reduce))
        return success();
      for (auto result : reduce->getResults()) {
        auto resultTy = dyn_cast<RankedTensorType>(result.getType());
        if (resultTy && resultTy.getRank() == 1 &&
            resultTy.getShape()[0] == 1) {
          return rewriter.notifyMatchFailure(
              linalgOp, "Skip reduce with 1x dtype output to avoid scalar");
        }
      }
    }

    // For the remaining structured ops, let Linalg update the indexing maps
    // and reshape operands and results together as it drops unit loops.
    FailureOr<linalg::DropUnitDimsResult> result =
        linalg::dropUnitDims(rewriter, linalgOp, options);
    if (failed(result)) {
      return failure();
    }
    rewriter.replaceOp(linalgOp, result->replacements);
    return success();
  }

private:
  linalg::ControlDropUnitDims options;
  std::function<bool(Operation *)> shouldSkip;
};
} // namespace

//===----------------------------------------------------------------------===//
// Pass entry points
//===----------------------------------------------------------------------===//

namespace {
/// Fold unit axes in computation and transfers. Local rewrites expose the
/// ranks consumers need, then connected operations choose a common grouping.
struct HFusionFoldUnitDimsPass
    : public impl::HFusionFoldUnitDimsBase<HFusionFoldUnitDimsPass> {
public:
  void runOnOperation() override;
};
} // namespace

/// Expose consumer reshapes first, plan common ranks while descriptor sizes
/// and strides are available, then simplify the remaining producers and views.
void HFusionFoldUnitDimsPass::runOnOperation() {
  Operation *funcOp = getOperation();
  // The matmul exclusion applies to the whole function, including operations
  // that feed the matmul or consume its result.
  bool foundMatmul = false;
  funcOp->walk([&](Operation *op) {
    if (llvm::isa<linalg::MatmulOp, linalg::BatchMatmulOp, hfusion::MatMulMxOp>(
            op)) {
      foundMatmul = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (foundMatmul) {
    return;
  }

  MLIRContext *context = &getContext();

  auto shouldSkip = [](Operation *op) -> bool {
    auto scopeOp = op->getParentOfType<scope::ScopeOp>();
    return scopeOp && scopeOp->hasAttr("vector_mode") &&
           scopeOp->hasAttr(scope::OutlineAttr::getMnemonic());
  };

  // Stage 1. Expose consumer groupings while the original buffer descriptors
  // are available for layout checks.
  {
    RewritePatternSet patterns(context);
    linalg::ControlDropUnitDims options;
    options.foldRankReducingSlices = true;
    options.enableExperimentalDropping = true;
    options.avoidZeroRanks = true;
    options.controlFn = [](Operation *op) {
      auto axes = llvm::to_vector(
          llvm::seq<unsigned>(0, cast<linalg::LinalgOp>(op).getNumLoops()));
      auto reduce = dyn_cast<linalg::ReduceOp>(op);
      auto mode = op->getAttrOfType<StringAttr>("reduce_mode");
      if (reduce && mode &&
          (mode.getValue() == "max_with_index" ||
           mode.getValue() == "min_with_index") &&
          !reduce.getDimensions().empty()) {
        // The empty-dim indexed-reduction canonicalization substitutes zero
        // indices. Retain one reduction axis if all reduced extents are one.
        auto shape =
            cast<ShapedType>(reduce.getInputs().front().getType()).getShape();
        if (llvm::all_of(reduce.getDimensions(),
                         [&](int64_t axis) { return shape[axis] == 1; }))
          axes.erase(axes.begin() + reduce.getDimensions().back());
      }
      return axes;
    };
    patterns.add<DropUnitDimsLinalgOp>(context, shouldSkip, options);
    // Compose 1x4x8 -> 4x8 -> 32 so the planner sees a direct request for 32.
    patterns.add<ComposeReassociativeReshapeOps<tensor::CollapseShapeOp,
                                                ReshapeOpKind::kCollapse>>(
        context);
    patterns.insert<FilteredPattern<CanonicalizeBufMIDPattern,
                                    bufferization::MaterializeInDestinationOp>>(
        context, shouldSkip);
    patterns.insert<FilteredPattern<
        DropUnitDimsSubViewPattern<memref::SubViewOp>, memref::SubViewOp>>(
        context, shouldSkip);
    patterns.insert<
        FilteredPattern<DropUnitDimsSubViewPattern<tensor::ExtractSliceOp>,
                        tensor::ExtractSliceOp>>(context, shouldSkip);
    patterns.insert<
        FilteredPattern<DropUnitDimsInsertSlicePattern, tensor::InsertSliceOp>>(
        context, shouldSkip);
    patterns.insert<
        FilteredPattern<FoldCollapseOfSubview, memref::CollapseShapeOp>>(
        context, shouldSkip);
    patterns
        .add<FilteredPattern<CollapseReinterpretCast, memref::CollapseShapeOp>,
             FilteredPattern<FoldFullSubview, memref::SubViewOp>>(context,
                                                                  shouldSkip);
    patterns
        .add<FilteredPattern<FoldCollapseOfToTensor, tensor::CollapseShapeOp>>(
            context, shouldSkip);
    patterns.insert<RepairMemRefCastPattern>(context);
    patterns.insert<RepairMemorySpaceCastPattern>(context);
    patterns.add<ComposeDynamicExpansion<memref::CollapseShapeOp,
                                         memref::ExpandShapeOp>>(context);
    memref::CollapseShapeOp::getCanonicalizationPatterns(patterns,
                                                         patterns.getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      return signalPassFailure();
  }

  // Stage 2. Choose a common grouping for each connected set of operations,
  // taking the operand collapses exposed by stage 1 into account.
  foldGroups(funcOp, shouldSkip);

  // Stage 3. Fold remaining buffer producers and simplify the reshapes left
  // where a group's chosen rank meets an outside user.
  {
    RewritePatternSet patterns(context);
    patterns.insert<FilteredPattern<DropUnitDimsAllocPattern, memref::AllocOp>>(
        context, shouldSkip);
    patterns.insert<FilteredPattern<DropUnitDimsReinterpretCastPattern,
                                    memref::ReinterpretCastOp>>(context,
                                                                shouldSkip);
    patterns.insert<FilteredPattern<
        DropUnitDimsSubViewPattern<memref::SubViewOp>, memref::SubViewOp>>(
        context, shouldSkip);
    patterns.add<FilteredPattern<DropUnitDimsDeinterleavePattern,
                                 hfusion::DeinterleaveOp>>(context, shouldSkip);
    patterns.add<FilteredPattern<DropUnitDimsPrintOpPattern, hfusion::PrintOp>>(
        context, shouldSkip);
    patterns.add<FilteredPattern<DropUnitDimsSCFForPattern, scf::ForOp>>(
        context, shouldSkip);
    patterns.add<FilteredPattern<ProjectExtractThroughExpansion,
                                 tensor::ExtractSliceOp>>(context, shouldSkip);
    patterns.add<FilteredPattern<ProjectInsertThroughExpansion,
                                 tensor::CollapseShapeOp>>(context, shouldSkip);
    patterns
        .add<FilteredPattern<FoldCollapseOfToTensor, tensor::CollapseShapeOp>>(
            context, shouldSkip);
    patterns
        .add<FilteredPattern<SliceInsteadOfCollapse, tensor::CollapseShapeOp>>(
            context, shouldSkip);
    patterns
        .add<FilteredPattern<FoldCollapseOfSubview, memref::CollapseShapeOp>>(
            context, shouldSkip);
    // Let an extract produce the folded result or an insert take the folded
    // source. Both rewrites preserve the offsets, sizes and steps of the
    // window.
    patterns.add<FoldCollapsesIntoExtractSlice,
                 RankReducedInsertSliceOp<tensor::InsertSliceOp>,
                 RankReducedInsertSliceOp<tensor::ParallelInsertSliceOp>>(
        context);
    patterns.add<
        FilteredPattern<
            AbsorbTransferExpansion<bufferization::MaterializeInDestinationOp>,
            bufferization::MaterializeInDestinationOp>,
        FilteredPattern<AbsorbTransferExpansion<hivm::StoreOp>, hivm::StoreOp>,
        FilteredPattern<AbsorbTransferExpansion<memref::CopyOp>,
                        memref::CopyOp>>(context, shouldSkip);
    // Simplify the reshapes and dimension queries left by the group and
    // boundary rewrites.
    linalg::FillOp::getCanonicalizationPatterns(patterns, context);
    patterns.add<ComposeDynamicExpansion<tensor::CollapseShapeOp,
                                         tensor::ExpandShapeOp>>(context);
    tensor::CollapseShapeOp::getCanonicalizationPatterns(patterns, context);
    tensor::EmptyOp::getCanonicalizationPatterns(patterns, context);
    tensor::ExpandShapeOp::getCanonicalizationPatterns(patterns, context);
    tensor::populateFoldTensorEmptyPatterns(patterns);
    memref::populateResolveRankedShapedTypeResultDimsPatterns(patterns);
    memref::populateResolveShapedTypeResultDimsPatterns(patterns);
    linalg::populateMoveInitOperandsToInputPattern(patterns);
    SmallVector<std::string> disabledPatterns;
    // Folding expand_shape(fill) into a fill at the expanded rank can
    // reintroduce the unit axes removed from the fill in stage 1.
    disabledPatterns.push_back("FoldFillWithTensorReshape");
    FrozenRewritePatternSet frozenPatterns(std::move(patterns),
                                           disabledPatterns);
    if (failed(applyPatternsGreedily(getOperation(), frozenPatterns)))
      return signalPassFailure();
  }
}

std::unique_ptr<Pass> mlir::hfusion::createHFusionFoldUnitDimsPass() {
  return std::make_unique<HFusionFoldUnitDimsPass>();
}
