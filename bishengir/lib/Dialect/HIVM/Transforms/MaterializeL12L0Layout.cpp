//===- MaterializeL12L0Layout.cpp - A5 logical L1/L0 buffers --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/ConvertLayoutUtils.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVectorExtras.h"

namespace mlir {
#define GEN_PASS_DEF_MATERIALIZEL12L0LAYOUT
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {

// Express the local view in ND2NZ's (row, column) coordinates. The current
// layout normalizes a raw transpose source. The target nZ exchanges those
// normalized axes again. A matching hint suppresses the first exchange.
struct BufferLayout {
  DataLayoutAttr fractal;
  bool swapAxes;

  template <typename T> SmallVector<T> inNDOrder(ArrayRef<T> pair) const {
    assert(pair.size() == 2);
    return swapAxes ? SmallVector<T>{pair[1], pair[0]}
                    : SmallVector<T>{pair[0], pair[1]};
  }
};

using LayoutMap = llvm::MapVector<Value, BufferLayout>;

LogicalResult collectRoots(L12L0Op op, LayoutMap &layouts) {
  auto src = dyn_cast<MemRefType>(op.getSrc().getType());
  auto dst = dyn_cast<MemRefType>(op.getDst().getType());
  if ((!src || src.getRank() != 2) && (!dst || dst.getRank() != 2))
    return success();

  if (!src || !dst || op->getNumResults() || op->hasAttr("actual_batch") ||
      getOptionalHIVMAddressSpace(src) != AddressSpace::L1 ||
      (!op.isToL0A() && !op.isToL0B()))
    return op.emitOpError("expected an unbatched L1 to L0A/L0B buffer copy");
  Type elem = src.getElementType();
  if (elem != dst.getElementType() ||
      !(elem.isF16() || elem.isBF16() || elem.isF32()))
    return op.emitOpError("expected matching f16, bf16 or f32 buffers");

  auto current = op.getOperandsCurrentLayout();
  auto target = op.getOperandsTargetLayout();
  for (Value operand : {op.getSrc(), op.getDst()}) {
    auto type = cast<MemRefType>(operand.getType());
    if (type.getRank() == 4)
      continue;
    if (type.getRank() != 2 || !type.hasStaticShape())
      return op.emitOpError(
          "expected a static rank-2 logical or rank-4 physical view");
    Value root = operand;
    while (auto view = root.getDefiningOp<memref::SubViewOp>())
      root = view.getSource();
    auto alloc = root.getDefiningOp<memref::AllocOp>();
    if (!alloc || !alloc.getType().getLayout().isIdentity())
      return op.emitOpError(
          "logical l12l0 needs an identity-layout local alloc "
          "or subview of one; use a physical view for external storage");

    auto layout = target.lookup(operand);
    bool transpose =
        current.lookup(operand).getTransposeValue().value_or(false);
    BufferLayout buffer{
        DataLayoutAttr::get(op.getContext(), hivm::DataLayout::Fractal, nullptr,
                            layout.getFractalSizes()),
        transpose != (layout.getDataLayout() == hivm::DataLayout::nZ)};
    auto [it, inserted] = layouts.insert({root, buffer});
    if (!inserted && it->second.swapAxes != buffer.swapAxes)
      return op.emitOpError(
          "conflicting logical layouts for the same allocation");
  }
  return success();
}

LogicalResult checkProducer(Operation *op, Value gm, Value local,
                            const BufferLayout &layout) {
  auto src = dyn_cast<MemRefType>(gm.getType());
  auto dst = cast<MemRefType>(local.getType());
  auto expected = layout.inNDOrder(dst.getShape());
  if (!src || getOptionalHIVMAddressSpace(src) != AddressSpace::GM ||
      getOptionalHIVMAddressSpace(dst) != AddressSpace::L1 ||
      src.getElementType() != dst.getElementType() ||
      src.getShape() != ArrayRef<int64_t>(expected))
    return op->emitOpError(
        "expected a GM matrix matching the logical L1 tile in ND2NZ order");

  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(mlir::utils::getStridesAndOffsetCompat(src, strides, offset)) ||
      strides[1] != 1 || strides[0] < src.getDimSize(1))
    return op->emitOpError(
        "expected a row-major GM matrix with unit inner stride");
  // A logical copy preserves the order of the source indices, even for a
  // square tile. Only an explicit ND2NZ can describe a normalized nZ target.
  if (isa<memref::CopyOp>(op) && layout.swapAxes)
    return op->emitOpError(
        "a normalized transposed L1 tile requires an explicit nd2nz producer");
  return success();
}

LogicalResult checkUses(Value value, const BufferLayout &layout,
                        SmallVectorImpl<Value> &subviews,
                        SmallVectorImpl<memref::CopyOp> &copies) {
  auto type = cast<MemRefType>(value.getType());
  if (type.getRank() != 2 || !type.hasStaticShape())
    return value.getDefiningOp()->emitOpError(
        "expected a static rank-2 logical l12l0 buffer");
  auto shape = layout.inNDOrder(type.getShape());
  auto block = layout.fractal.getFractalSizes().asArrayRef();
  if (Attribute hint = value.getDefiningOp()->getAttr("hivm.fractal_layout")) {
    auto name = dyn_cast<StringAttr>(hint);
    if (!name || name.getValue() != (layout.swapAxes ? "nZ" : "zN"))
      return value.getDefiningOp()->emitOpError(
          "incompatible logical l12l0 fractal layout hint");
  }
  for (auto [dim, tile] : llvm::zip(shape, block))
    if (dim <= 0 || dim % tile != 0)
      return value.getDefiningOp()->emitOpError(
          "logical l12l0 requires whole fractals");

  if (auto view = value.getDefiningOp<memref::SubViewOp>()) {
    if (llvm::any_of(view.getStaticStrides(), [](int64_t s) { return s != 1; }))
      return view.emitOpError("logical l12l0 subviews require unit steps");
    auto offsets = view.getMixedOffsets();
    auto ndOffsets = layout.inNDOrder<OpFoldResult>(offsets);
    for (auto [offset, tile] : llvm::zip(ndOffsets, block))
      if (!isKnownMultipleOf(offset, tile))
        return view.emitOpError(
            "logical l12l0 requires provably tile-aligned subview offsets");
  }

  for (Operation *user : value.getUsers()) {
    if (auto view = dyn_cast<memref::SubViewOp>(user)) {
      subviews.push_back(view);
      continue;
    }
    if (isa<L12L0Op, memref::DeallocOp>(user))
      continue;
    if (auto mad = dyn_cast<MmadL0Op>(user))
      if (value == mad.getA() || value == mad.getB())
        continue;
    if (auto mark = dyn_cast<annotation::MarkOp>(user)) {
      // Only storage/lifetime marks have the same meaning at the new rank.
      if (mark.getSrc() == value &&
          llvm::all_of(mark->getAttrs(), [](NamedAttribute attr) {
            StringRef key = attr.getName().getValue();
            return key == "effects" ||
                   key == HIVMMemoryUniqueAttr::getMnemonic() ||
                   key == MultiBufferAttr::name ||
                   key == PreloadLocalBufferAttr::name;
          }))
        continue;
    }
    if (auto copy = dyn_cast<memref::CopyOp>(user)) {
      if (value == copy.getTarget()) {
        if (failed(checkProducer(user, copy.getSource(), value, layout)))
          return failure();
        copies.push_back(copy);
        continue;
      }
    }
    if (auto load = dyn_cast<ND2NZOp>(user)) {
      if (value == load.getDst() && load.getDstContinuous() &&
          !load.getInitOutBuffer() && !load->getNumResults()) {
        if (failed(checkProducer(user, load.getSrc(), value, layout)))
          return failure();
        continue;
      }
    }
    return user->emitOpError("unsupported use of a logical l12l0 allocation");
  }
  return success();
}

LogicalResult materialize(Value value, const BufferLayout &layout,
                          PatternRewriter &rewriter) {
  Operation *op = value.getDefiningOp();
  Location loc = op->getLoc();
  rewriter.setInsertionPoint(op);
  auto type = cast<MemRefType>(value.getType());
  auto nd = DataLayoutAttr::get(op->getContext(), hivm::DataLayout::ND);
  auto shape = llvm::map_to_vector(
      layout.inNDOrder(type.getShape()),
      [&](int64_t dim) -> OpFoldResult { return rewriter.getIndexAttr(dim); });
  auto sizes =
      computeMixedNDToFractalShape(shape, nd, layout.fractal, rewriter, loc);
  if (failed(sizes))
    return op->emitOpError("cannot compute the physical l12l0 shape");

  if (auto alloc = dyn_cast<memref::AllocOp>(op)) {
    auto dimensions = getConstantIntValues(*sizes);
    if (!dimensions)
      return alloc.emitOpError("expected a static physical l12l0 allocation");
    auto physical =
        MemRefType::get(*dimensions, type.getElementType(),
                        MemRefLayoutAttrInterface{}, type.getMemorySpace());
    rewriter.modifyOpInPlace(alloc, [&] { value.setType(physical); });
    return success();
  }

  auto view = cast<memref::SubViewOp>(op);
  auto offsets = layout.inNDOrder<OpFoldResult>(view.getMixedOffsets());
  auto physicalOffsets =
      computeTargetLayoutOffset(offsets, nd, layout.fractal, rewriter, loc);
  if (failed(physicalOffsets))
    return view.emitOpError("cannot compute the physical l12l0 offset");
  auto physical = rewriter.create<memref::SubViewOp>(
      loc, view.getSource(), *physicalOffsets, *sizes,
      SmallVector<OpFoldResult>(4, rewriter.getIndexAttr(1)));
  physical->setDiscardableAttrs(view->getDiscardableAttrDictionary());
  rewriter.replaceOp(view, physical.getResult());
  return success();
}

struct MaterializeL12L0LayoutPass
    : impl::MaterializeL12L0LayoutBase<MaterializeL12L0LayoutPass> {
  void runOnOperation() override {
    auto func = getOperation();
    if (hacc::utils::isHost(func) ||
        !hacc::utils::isAscend950(func->getParentOfType<ModuleOp>()))
      return;

    LayoutMap layouts;
    WalkResult result = func.walk([&](L12L0Op copy) {
      return failed(collectRoots(copy, layouts)) ? WalkResult::interrupt()
                                                 : WalkResult::advance();
    });
    if (result.wasInterrupted())
      return signalPassFailure();

    // Validate all aliases, including sibling subviews and writers, before
    // changing any type. Record each parent before its children.
    SmallVector<memref::CopyOp> copies;
    for (unsigned i = 0; i < layouts.size(); ++i) {
      auto [value, layout] = layouts.begin()[i];
      SmallVector<Value> subviews;
      if (failed(checkUses(value, layout, subviews, copies)))
        return signalPassFailure();
      for (Value view : subviews)
        layouts.insert({view, layout});
    }

    PatternRewriter rewriter(&getContext());
    for (auto [value, layout] : layouts)
      if (failed(materialize(value, layout, rewriter)))
        return signalPassFailure();
    for (auto copy : copies) {
      rewriter.setInsertionPoint(copy);
      auto load =
          rewriter.create<ND2NZOp>(copy.getLoc(), TypeRange{}, copy.getSource(),
                                   copy.getTarget(), rewriter.getUnitAttr());
      load->setDiscardableAttrs(copy->getDiscardableAttrDictionary());
      rewriter.eraseOp(copy);
    }
  }
};
} // namespace

std::unique_ptr<Pass> mlir::hivm::createMaterializeL12L0LayoutPass() {
  return std::make_unique<MaterializeL12L0LayoutPass>();
}
