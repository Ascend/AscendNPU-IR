//===-------------------- PropagateConvertLayout.cpp ----------------------===//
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

#include "bishengir/Conversion/Passes.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/ConvertLayoutUtils.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "hivm-propagate-convert-layout"

namespace mlir {
#define GEN_PASS_DEF_PROPAGATECONVERTLAYOUT
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {

/// Find the single writer of an L1 tensor read only by `reader`.
static CopyOp getPrivateL1Copy(bufferization::ToTensorOp view,
                               Operation *reader) {
  if (!view || !view->hasOneUse())
    return {};
  auto alloc = view.getMemref().getDefiningOp<memref::AllocOp>();
  if (!alloc ||
      getOptionalHIVMAddressSpace(alloc.getType()) != AddressSpace::L1)
    return {};
  CopyOp copy;
  for (Operation *user : alloc->getUsers()) {
    if (user == view)
      continue;
    auto writer = dyn_cast<CopyOp>(user);
    if (!writer || copy || writer.getDst() != alloc.getResult())
      return {};
    copy = writer;
  }
  if (!copy || copy.getSrc().getType() != view.getType() ||
      copy.getResultTensor() || copy.getPadMode() || copy.getPadValue() ||
      copy.getCollapseReassociation() ||
      copy->getBlock() != reader->getBlock() || !copy->isBeforeInBlock(reader))
    return {};
  return copy;
}

/// Move a static expand through its private UB-to-L1 copy. This exposes a
/// direct to_tensor source to the existing layout-conversion rewrite.
struct MoveExpandBeforeUBToCBufCopy
    : public OpRewritePattern<tensor::ExpandShapeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ExpandShapeOp expand,
                                PatternRewriter &rewriter) const override {
    // Static result types can still carry SSA output extents.
    if (!expand->hasOneUse() || !expand.getType().hasStaticShape() ||
        !expand.getOutputShape().empty() ||
        expand.getResultType().getEncoding())
      return failure();
    auto convertLayout = dyn_cast<ConvertLayoutOp>(*expand->user_begin());
    if (!convertLayout || !convertLayout.getOutputShape().empty())
      return failure();
    auto convertedType = dyn_cast<RankedTensorType>(convertLayout.getType());
    if (!convertedType || !convertedType.hasStaticShape() ||
        convertedType.getEncoding())
      return failure();

    auto toTensor = expand.getSrc().getDefiningOp<bufferization::ToTensorOp>();
    auto copy = getPrivateL1Copy(toTensor, expand);
    if (!copy)
      return failure();
    auto alloc = toTensor.getMemref().getDefiningOp<memref::AllocOp>();

    rewriter.setInsertionPoint(alloc);
    auto expandedType = MemRefType::get(
        expand.getType().getShape(), expand.getType().getElementType(),
        MemRefLayoutAttrInterface(), alloc.getType().getMemorySpace());
    auto expandedAlloc = rewriter.create<memref::AllocOp>(
        alloc.getLoc(), expandedType, alloc.getAlignmentAttr());
    auto expandedTensor = rewriter.create<bufferization::ToTensorOp>(
        toTensor.getLoc(), expandedAlloc, toTensor.getRestrict(),
        toTensor.getWritable());

    rewriter.modifyOpInPlace(
        expand, [&] { expand.getSrcMutable().assign(copy.getSrc()); });
    rewriter.moveOpBefore(expand, copy);
    rewriter.modifyOpInPlace(copy, [&] {
      copy.getSrcMutable().assign(expand.getResult());
      copy.getDstMutable().assign(expandedAlloc);
    });
    rewriter.replaceAllUsesExcept(expand.getResult(),
                                  expandedTensor.getResult(), copy);
    return success();
  }
};

/// Pack a sliced matmul operand at its UB-to-L1 copy. The conversion can
/// apply to the completed matrix or to the live slice before insertion.
struct PackSlicedMatmulOperand : OpRewritePattern<ConvertLayoutOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ConvertLayoutOp convert,
                                PatternRewriter &rewriter) const override {
    auto type = dyn_cast<RankedTensorType>(convert.getType());
    if (convert.getSrcLayout().getDataLayout() != hivm::DataLayout::ND ||
        convert.getDstLayout().getDataLayout() != hivm::DataLayout::Fractal ||
        !isPropagatingUp(convert) || !convert.getOutputShape().empty() ||
        !type || type.getRank() != 4 || !type.hasStaticShape() ||
        type.getEncoding())
      return failure();

    auto insert = convert.getSource().getDefiningOp<tensor::InsertSliceOp>();
    bool packMatrix = static_cast<bool>(insert);
    if (!packMatrix) {
      if (!convert->hasOneUse())
        return failure();
      insert = dyn_cast<tensor::InsertSliceOp>(*convert->user_begin());
      if (!insert || insert.getSource() != convert.getResult())
        return failure();
    }
    Value packed = packMatrix ? convert.getResult() : insert.getResult();
    if (llvm::none_of(packed.getUsers(), [](Operation *user) {
          return isa<LocalMatmulLikeOpInterface>(user);
        }))
      return failure();

    auto slice = (packMatrix ? insert.getSource() : convert.getSource())
                     .getDefiningOp<tensor::ExtractSliceOp>();
    auto fill = insert.getDest().getDefiningOp<VBrcOp>();
    // Only static slice coordinates and a scalar fill can be replayed here.
    if (!slice || slice.getType().getRank() != 2 || !slice->hasOneUse() ||
        slice->getNumOperands() != 1 || insert->getNumOperands() != 2 ||
        insert->hasAttr("elide_after_bufferize") ||
        insert.getType().getRank() != (packMatrix ? 2 : 4) ||
        !insert.getType().hasStaticShape() || insert.getType().getEncoding() ||
        !fill || !fill.hasPureTensorSemantics() ||
        !fill.getSrc().getDefiningOp<arith::ConstantOp>() ||
        isa<ShapedType>(fill.getSrc().getType()) ||
        !fill.getDst().getDefiningOp<tensor::EmptyOp>())
      return failure();
    auto view = slice.getSource().getDefiningOp<bufferization::ToTensorOp>();
    auto copy = getPrivateL1Copy(view, slice);
    if (!copy || copy->getBlock() != insert->getBlock())
      return failure();

    IRMapping mapping;
    rewriter.setInsertionPoint(DominanceInfo().properlyDominates(fill, copy)
                                   ? fill.getOperation()
                                   : copy.getOperation());
    rewriter.clone(*fill.getSrc().getDefiningOp(), mapping);
    auto fillType = insert.getType();
    auto empty = rewriter.create<tensor::EmptyOp>(
        fill.getLoc(), fillType.getShape(), fillType.getElementType());
    mapping.map(fill.getDst(), empty);
    auto vectorFill = rewriter.clone(*fill, mapping);
    vectorFill->setAttr(TCoreTypeAttr::name,
                        rewriter.getAttr<TCoreTypeAttr>(TCoreType::VECTOR));

    rewriter.setInsertionPoint(copy);
    auto alloc = view.getMemref().getDefiningOp<memref::AllocOp>();
    auto packedType = cast<RankedTensorType>(packed.getType());
    auto memType = MemRefType::get(
        packedType.getShape(), packedType.getElementType(),
        MemRefLayoutAttrInterface(), alloc.getType().getMemorySpace());
    auto buffer = rewriter.create<memref::AllocOp>(alloc.getLoc(), memType,
                                                   alloc.getAlignmentAttr());
    auto packedView = rewriter.create<bufferization::ToTensorOp>(
        view.getLoc(), buffer, view.getRestrict(), view.getWritable());

    mapping.map(view.getResult(), copy.getSrc());
    rewriter.clone(*slice, mapping);
    if (packMatrix)
      rewriter.clone(*insert, mapping);
    auto ubConvert = cast<ConvertLayoutOp>(rewriter.clone(*convert, mapping));
    markAsNotPropagatingUp(rewriter, ubConvert);
    if (!packMatrix)
      rewriter.clone(*insert, mapping);
    mapping.map(copy.getSrc(), mapping.lookup(packed));
    mapping.map(copy.getDst(), buffer);
    rewriter.clone(*copy, mapping);

    if (packMatrix) {
      // Branches using the same packing can read the same initialized L1 tile.
      for (Operation *user : llvm::make_early_inc_range(insert->getUsers()))
        if (user != convert &&
            OperationEquivalence::isEquivalentTo(
                convert, user, OperationEquivalence::IgnoreLocations))
          rewriter.replaceOp(user, packedView.getResult());
      rewriter.replaceOp(convert, packedView.getResult());
      if (!insert->use_empty())
        return success(); // Other readers still need the original ND copy.
    } else {
      rewriter.replaceOp(insert, packedView.getResult());
      rewriter.eraseOp(convert);
    }
    rewriter.eraseOp(copy);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Move ConvertLayout from UB->CBuf copy destination to its source
//===----------------------------------------------------------------------===//

/// Patter to move ConvertLayout operation from UB->CBuf copy destination to
/// its source to be implemented on Vector device.
///
/// Before:
///   %alloc = memref.alloc {alloc_shape<cbuf>}
///   %spacecast = memref.memory_space_cast %alloc
///   hivm.hir.copy %source %spacecast
///   %toTensor = bufferization.to_tensor %spacecast
///   %convertLayout = hivm.hir.convert_layout %toTensor {converted_shape}
///
/// After:
///   %newAlloc = memref.alloc {converted_shape<cbuf>}
///   %convertLayout = hivm.hir.convert_layout %source {converted_shape}
///   hivm.hir.copy %convertLayout %newAlloc
///   %newToTensor = bufferization.to_tensor %newAlloc
///
/// `to_tensor` is created after the copy so it observes the written buffer.
/// Every equivalent `convert_layout` of the original tensor is replaced by
/// that `to_tensor`. The copy destination is updated only when it currently
/// stores into this alloc and every reader of the tensor is such a convert;
/// otherwise the original destination is left in place.
///
struct MoveConvertLayoutToSourceOfUBToCBufCopy
    : public OpRewritePattern<ConvertLayoutOp> {
  explicit MoveConvertLayoutToSourceOfUBToCBufCopy(MLIRContext *context)
      : OpRewritePattern(context) {}

  LogicalResult matchAndRewrite(ConvertLayoutOp convertLayout,
                                PatternRewriter &rewriter) const override {
    if (!isPropagatingUp(convertLayout))
      return failure();

    bool feedsMmad =
        llvm::any_of(convertLayout->getUsers(), [](Operation *user) {
          return isa<hivm::LocalMatmulLikeOpInterface>(user);
        });
    if (!feedsMmad)
      return failure();

    auto toTensor =
        convertLayout.getSource().getDefiningOp<bufferization::ToTensorOp>();
    if (!toTensor)
      return failure();

    auto alloc = toTensor.getMemref().getDefiningOp<memref::AllocOp>();
    if (!alloc)
      return failure();

    auto maybeAllocSpace = hivm::getOptionalHIVMAddressSpace(alloc.getType());
    if (!maybeAllocSpace || *maybeAllocSpace != hivm::AddressSpace::L1)
      return failure();

    // Only the copy that stores into this alloc may have its destination
    // retargeted. A copy that merely uses the alloc is not that store.
    hivm::CopyOp copy;
    for (Operation *user : alloc->getUsers()) {
      if (user == toTensor)
        continue;
      auto candidate = dyn_cast<hivm::CopyOp>(user);
      if (!candidate || candidate.getDst() != alloc.getResult() || copy)
        return failure();
      copy = candidate;
    }
    if (!copy || copy.getSource() == toTensor.getResult())
      return failure();

    auto resultType = dyn_cast<RankedTensorType>(convertLayout.getType());
    if (!resultType || !resultType.hasStaticShape())
      return failure();

    // Every reader of the tensor must be the same ND->Fractal conversion.
    // Retargeting the only copy otherwise drops the write those readers need.
    SmallVector<ConvertLayoutOp> converts;
    for (Operation *user : toTensor.getResult().getUsers()) {
      auto sibling = dyn_cast<ConvertLayoutOp>(user);
      if (!sibling || !isPropagatingUp(sibling) ||
          sibling.getType() != resultType ||
          sibling.getSrcLayout() != convertLayout.getSrcLayout() ||
          sibling.getDstLayout() != convertLayout.getDstLayout())
        return failure();
      converts.push_back(sibling);
    }
    if (converts.empty())
      return failure();

    Location loc = alloc.getLoc();
    rewriter.setInsertionPointAfter(alloc);
    auto memRefType = MemRefType::get(
        resultType.getShape(), resultType.getElementType(),
        MemRefLayoutAttrInterface(), alloc.getType().getMemorySpace());
    auto newAlloc = rewriter.create<memref::AllocOp>(loc, memRefType);

    rewriter.modifyOpInPlace(convertLayout, [&] {
      convertLayout.getSourceMutable().assign(copy.getSource());
    });
    rewriter.moveOpBefore(convertLayout, copy);
    markAsNotPropagatingUp(rewriter, convertLayout);

    rewriter.modifyOpInPlace(copy, [&] {
      copy.getSrcMutable().assign(convertLayout.getResult());
      copy.getDstMutable().assign(newAlloc.getResult());
    });

    // The tensor must be materialized after the copy writes the new buffer.
    rewriter.setInsertionPointAfter(copy);
    auto newToTensor = rewriter.create<bufferization::ToTensorOp>(
        toTensor.getLoc(), newAlloc.getResult(), toTensor.getRestrict(),
        toTensor.getWritable());

    for (ConvertLayoutOp sibling : converts) {
      if (sibling == convertLayout)
        continue;
      rewriter.replaceOp(sibling, newToTensor.getResult());
    }
    rewriter.replaceAllUsesExcept(convertLayout, newToTensor.getResult(), copy);

    if (toTensor.use_empty())
      rewriter.eraseOp(toTensor);
    if (alloc.use_empty())
      rewriter.eraseOp(alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Move ConvertLayout before tensor copy
//===----------------------------------------------------------------------===//

/// Move a layout conversion from the result of a tensor copy to the copy
/// source. This handles the general UB-to-MMAD operand path after
/// InsertLoadStoreForMixCV has already analyzed memory scope. At this point
/// every `mmadL1` operand must be separated from its producer by one DMA op:
///   - tensor-based load, when data comes from Vector through GM;
///   - pure-memref load, when data comes directly from GM;
///   - tensor-based copy, when data comes from Vector through UB.
///
/// For the tensor-copy case we must swap `convert_layout` with `hivm.copy`.
/// `mmadL1` consumes Fractal/NZ input, while the ND->Fractal conversion should
/// still be decomposed to vector-side transpose immediately before the copy.
/// The moved conversion is therefore marked as not propagating up, keeping the
/// vtranspose close to the copy/consumer boundary instead of drifting farther
/// toward the original producer.
///
/// Before:
///   %dst = tensor.empty() : tensor<16x16xf32>
///   %copy = hivm.hir.copy ins(%arg : tensor<16x16xf32>)
///                         outs(%dst : tensor<16x16xf32>)
///                         -> tensor<16x16xf32>
///   %converted = hivm.hir.convert_layout %copy
///       : tensor<16x16xf32> -> tensor<2x1x16x8xf32>
///
/// After:
///   %converted_src = hivm.hir.convert_layout %arg
///       : tensor<16x16xf32> -> tensor<2x1x16x8xf32>
///   %new_dst = tensor.empty() : tensor<2x1x16x8xf32>
///   %new_copy = hivm.hir.copy ins(%converted_src)
///                            outs(%new_dst)
///                            -> tensor<2x1x16x8xf32>
struct MoveConvertLayoutBeforeTensorCopy
    : public OpRewritePattern<ConvertLayoutOp> {
  explicit MoveConvertLayoutBeforeTensorCopy(MLIRContext *context)
      : OpRewritePattern(context) {}

  LogicalResult matchAndRewrite(ConvertLayoutOp convertLayout,
                                PatternRewriter &rewriter) const override {
    if (!isPropagatingUp(convertLayout))
      return rewriter.notifyMatchFailure(convertLayout, "not propagating-up");

    auto copyOp = convertLayout.getSource().getDefiningOp<hivm::CopyOp>();
    if (!copyOp)
      return rewriter.notifyMatchFailure(convertLayout,
                                         "source is not a CopyOp");
    if (!copyOp.hasPureTensorSemantics() ||
        !convertLayout.hasPureTensorSemantics())
      return rewriter.notifyMatchFailure(convertLayout,
                                         "copy is not tensor-based");

    if (copyOp.getPadMode() || copyOp.getPadValue())
      return rewriter.notifyMatchFailure(convertLayout,
                                         "padded copy is not supported");

    PatternRewriter::InsertionGuard guard(rewriter);
    Location loc = convertLayout.getLoc();
    auto resultTensorType = cast<RankedTensorType>(convertLayout.getType());

    rewriter.setInsertionPoint(copyOp);
    auto newConvert = rewriter.create<ConvertLayoutOp>(
        loc, resultTensorType, copyOp.getSrc(),
        convertLayout.getSrcLayoutAttr(), convertLayout.getDstLayoutAttr(),
        convertLayout.getMixedOutputShape());
    markAsNotPropagatingUp(rewriter, newConvert);

    auto newDst = rewriter.create<tensor::EmptyOp>(
        loc, convertLayout.getMixedOutputShape(),
        resultTensorType.getElementType());
    // Warning: if the original copy result has other users, this clones the
    // converted copy path for the convert_layout user and leaves the old copy.
    auto newCopy = rewriter.create<hivm::CopyOp>(
        loc, resultTensorType, newConvert.getResult(), newDst);
    newCopy->setAttrs(copyOp->getAttrs());

    rewriter.replaceOp(convertLayout, newCopy.getResultTensor());
    if (copyOp->use_empty())
      rewriter.eraseOp(copyOp);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass an ND→Fractal convert through to_tensor of an NZ2NZ fixpipe buffer
//===----------------------------------------------------------------------===//

/// An NZ2NZ fixpipe already stores fractal data. InsertConvertLayout still
/// sees the rank-2 `to_tensor` of that buffer as ND and inserts
/// `convert_layout` after it. Push the conversion through `to_tensor` by
/// retyping the buffer to the fractal result and replacing the convert with
/// that `to_tensor`.
///
/// Before:
///   %alloc = memref.alloc() : memref<MxNxf16, cbuf>
///   %nd = bufferization.to_tensor %alloc
///   %fractal = hivm.hir.convert_layout %nd {ND -> Fractal}
///   hivm.hir.fixpipe {NZ2NZ} ins(%src) outs(%alloc)
///
/// After:
///   %alloc = memref.alloc() : memref<fractalxf16, cbuf>
///   %fractal = bufferization.to_tensor %alloc
///   hivm.hir.fixpipe {NZ2NZ} ins(%src) outs(%alloc)
struct PropagateConvertLayoutThroughToTensor
    : public OpRewritePattern<ConvertLayoutOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ConvertLayoutOp convertLayout,
                                PatternRewriter &rewriter) const override {
    if (!isPropagatingUp(convertLayout))
      return rewriter.notifyMatchFailure(convertLayout, "not propagating-up");
    if (convertLayout.getSrcLayout().getDataLayout() != hivm::DataLayout::ND ||
        convertLayout.getDstLayout().getDataLayout() !=
            hivm::DataLayout::Fractal)
      return rewriter.notifyMatchFailure(convertLayout,
                                         "not an ND->Fractal conversion");

    auto toTensor =
        convertLayout.getSource().getDefiningOp<bufferization::ToTensorOp>();
    if (!toTensor)
      return rewriter.notifyMatchFailure(convertLayout,
                                         "source is not a to_tensor");
    if (!llvm::all_of(toTensor.getResult().getUsers(), [&](Operation *user) {
          return user == convertLayout.getOperation();
        }))
      return rewriter.notifyMatchFailure(
          convertLayout, "to_tensor result has users besides convert_layout");

    Value buffer = toTensor.getMemref();
    auto spaceCast = buffer.getDefiningOp<memref::MemorySpaceCastOp>();
    Value allocVal = spaceCast ? spaceCast.getSource() : buffer;
    auto alloc = allocVal.getDefiningOp<memref::AllocOp>();
    if (!alloc)
      return rewriter.notifyMatchFailure(convertLayout,
                                         "buffer is not a memref.alloc");
    if (spaceCast && !alloc->hasOneUse())
      return rewriter.notifyMatchFailure(convertLayout,
                                         "alloc has multiple uses");

    FixpipeOp fixpipeOp;
    for (Operation *user : buffer.getUsers()) {
      if (user == toTensor)
        continue;
      auto candidate = dyn_cast<FixpipeOp>(user);
      if (!candidate || fixpipeOp)
        return rewriter.notifyMatchFailure(
            user, "unexpected user of convert_layout buffer");
      fixpipeOp = candidate;
    }
    if (!fixpipeOp || fixpipeOp.getDst() != buffer)
      return rewriter.notifyMatchFailure(convertLayout,
                                         "no fixpipe stores the buffer");
    if (fixpipeOp.getDmaMode() != FixpipeDMAMode::NZ2NZ)
      return rewriter.notifyMatchFailure(fixpipeOp, "fixpipe is not NZ2NZ");
    if (fixpipeOp.getResultTensor())
      return rewriter.notifyMatchFailure(
          fixpipeOp, "fixpipe with tensor result is not supported");

    auto resultTy = dyn_cast<RankedTensorType>(convertLayout.getType());
    auto bufferTy = dyn_cast<MemRefType>(buffer.getType());
    auto allocTy = alloc.getType();
    auto srcTy = dyn_cast<RankedTensorType>(fixpipeOp.getSrc().getType());
    if (!resultTy || !bufferTy || !srcTy || resultTy.getRank() != 4 ||
        bufferTy.getRank() != 2 || srcTy.getRank() != 4 ||
        !resultTy.hasStaticShape() || !bufferTy.hasStaticShape() ||
        !srcTy.hasStaticShape())
      return rewriter.notifyMatchFailure(convertLayout,
                                         "expected static 4D->2D->4D");
    if (!bufferTy.getLayout().isIdentity() || !allocTy.getLayout().isIdentity())
      return rewriter.notifyMatchFailure(convertLayout,
                                         "buffer has a non-default layout");
    if (resultTy.getElementType() != bufferTy.getElementType())
      return rewriter.notifyMatchFailure(
          convertLayout, "convert element type differs from the buffer");
    // A different destination fractal tile needs channel_split. Leave that to
    // the nz2nd store fold.
    if (srcTy.getShape()[2] != resultTy.getShape()[2] ||
        srcTy.getShape()[3] != resultTy.getShape()[3])
      return rewriter.notifyMatchFailure(
          convertLayout, "fractal tile size differs from the fixpipe source");

    rewriter.setInsertionPoint(alloc);
    auto newAllocTy =
        MemRefType::get(resultTy.getShape(), resultTy.getElementType(),
                        MemRefLayoutAttrInterface(), allocTy.getMemorySpace());
    auto newAlloc =
        rewriter.create<memref::AllocOp>(alloc.getLoc(), newAllocTy);
    newAlloc->setAttrs(alloc->getAttrs());

    Value newBuffer = newAlloc.getResult();
    if (spaceCast) {
      auto castTy =
          MemRefType::get(resultTy.getShape(), resultTy.getElementType());
      auto newCast = rewriter.create<memref::MemorySpaceCastOp>(
          spaceCast.getLoc(), castTy, newAlloc.getResult());
      newBuffer = newCast.getResult();
    }

    rewriter.setInsertionPoint(toTensor);
    auto newToTensor = rewriter.create<bufferization::ToTensorOp>(
        toTensor.getLoc(), newBuffer, toTensor.getRestrict(),
        toTensor.getWritable());
    newToTensor->setAttrs(toTensor->getAttrs());

    rewriter.modifyOpInPlace(
        fixpipeOp, [&]() { fixpipeOp.getDstMutable().assign(newBuffer); });
    rewriter.replaceOp(convertLayout, newToTensor.getResult());
    rewriter.eraseOp(toTensor);
    if (spaceCast)
      rewriter.eraseOp(spaceCast);
    rewriter.eraseOp(alloc);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pass Implementation
//===----------------------------------------------------------------------===//

struct PropagateConvertLayoutPass
    : public impl::PropagateConvertLayoutBase<PropagateConvertLayoutPass> {
  using Base::Base;
  void runOnOperation() override {
    auto module = getOperation();
    MLIRContext *context = &getContext();

    // Run these prioritized copy-boundary rewrites before the generic
    // propagation patterns, so later patterns see the intended converted value.
    RewritePatternSet firstPatterns(context);
    firstPatterns.add<MoveExpandBeforeUBToCBufCopy, PackSlicedMatmulOperand>(
        context);
    firstPatterns.add<MoveConvertLayoutToSourceOfUBToCBufCopy>(context);
    firstPatterns.add<MoveConvertLayoutBeforeTensorCopy>(context);
    firstPatterns.add<PropagateConvertLayoutThroughToTensor>(context);
    if (failed(applyPatternsGreedily(module, std::move(firstPatterns))))
      signalPassFailure();

    RewritePatternSet patterns(context);
    // PropagateConvertLayoutInternalOptions class is defined in
    // `ConvertLayoutUtils.h` and is different with
    // PropagateConvertLayoutOptions from the `HIVM/Transforms/Passes.td`
    PropagateConvertLayoutInternalOptions options;
    options.allowAgnosticOps = allowAgnosticOps;
    if (enableElementwisePropagate)
      populateConvertLayoutElementwise(patterns, context, options);
    populateConvertLayoutExtractSlice(patterns, context);
    populateConvertLayoutInsertSlice(patterns, context);
    populateConvertLayoutVBrc(patterns, context);
    // Enable this only for vcast
    populateConvertLayoutScfIf(patterns, context);
    populateConvertLayoutScfFor(patterns, context);
    populateConvertLayoutScfWhile(patterns, context);
    populateHoistConvertLayout(patterns, context);
    ConvertLayoutOp::getCanonicalizationPatterns(patterns, context);
    GreedyRewriteConfig config;
    config.strictMode = GreedyRewriteStrictness::ExistingAndNewOps;

    if (failed(applyPatternsGreedily(module, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> mlir::hivm::createPropagateConvertLayoutPass(
    const PropagateConvertLayoutOptions &options) {
  return std::make_unique<PropagateConvertLayoutPass>(options);
}
