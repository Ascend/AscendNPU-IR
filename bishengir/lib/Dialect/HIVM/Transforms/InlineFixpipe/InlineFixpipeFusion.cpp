//===- InlineFixpipeFusion.cpp - Inline fixpipe fusions -------------------===//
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

#include "bishengir/Dialect/HIVM/Transforms/InlineFixpipe/InlineFixpipeFusion.h"

#include "bishengir/Config/bishengir-config.h"
#include "bishengir/Conversion/Passes.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/Capability/DMA/Fixpipe/FixpipeCapabilityBinding.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/FixpipeCapabilityQuery.h"
#include "bishengir/Dialect/HIVM/Transforms/FixpipeUtils.h"
#include "bishengir/Dialect/HIVM/Transforms/InlineFixpipe/InlineFixpipeUtils.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/ErrorHandling.h"

#define DEBUG_TYPE "hivm-inline-fixpipe"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
using bishengir::npu::FixpipeCapabilityRequestBuilder;
using bishengir::npu::NativeSupport;
using bishengir::npu::queryNativeSupport;

static bool isNativeL0CToGM(Operation *anchor,
                            FixpipeCapabilityRequestBuilder builder) {
  std::optional<bishengir::npu::NPUArchitectureKind> architecture =
      hivm::lookupModuleArchitecture(anchor);
  if (!architecture)
    return false;
  builder.srcAddressSpace(hivm::AddressSpace::L0C);
  builder.dstAddressSpace(hivm::AddressSpace::GM);
  auto storage = builder.build();
  return queryNativeSupport(*architecture, storage.getRequest()) ==
         NativeSupport::Native;
}

namespace mlir::hivm {

namespace {

/// The path from a Fixpipe result to its next consumer. Only whole-tensor,
/// order-preserving views can be moved across an elementwise operation.
struct FixpipeConsumer {
  Value input;
  Operation *user;
  SmallVector<Operation *> views;

  static FailureOr<FixpipeConsumer> match(FixpipeOp fixpipe, Operation *user) {
    FixpipeConsumer match{fixpipe.getResultTensor(), user, {}};
    if (!isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(user))
      return match;

    auto type = cast<RankedTensorType>(match.input.getType());
    if (!match.input.hasOneUse() || type.getRank() != 2 || type.getEncoding() ||
        (fixpipe.getDmaMode() != FixpipeDMAMode::NZ2ND &&
         fixpipe.getDmaMode() != FixpipeDMAMode::NZ2DN) ||
        fixpipe.getChannelSplit() ||
        fixpipe.getDualDstMode().getDualDstMode() !=
            FixpipeDualDstMode::NO_DUAL)
      return failure();

    while (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(match.user)) {
      Operation *view = match.user;
      auto result = view->getResult(0);
      auto viewType = cast<RankedTensorType>(result.getType());
      if (result.use_empty() || view->getBlock() != fixpipe->getBlock() ||
          !viewType.getRank() || viewType.getEncoding())
        return failure();
      match.views.push_back(view);
      match.input = result;
      match.user = *result.user_begin();
      // A single pointwise consumer may reuse its input as its init.
      if (llvm::any_of(result.getUsers(),
                       [&](Operation *other) { return other != match.user; }))
        return failure();
    }
    if (match.user->getBlock() != fixpipe->getBlock())
      return failure();
    return match;
  }

  /// Preserve the logical layout for every user of a fused pointwise result.
  /// Moving the views also retains any explicit expand_shape size operands.
  Value restoreShape(PatternRewriter &rewriter, Value result) const {
    Type element = getElementTypeOrSelf(result);
    for (Operation *view : views) {
      rewriter.moveOpAfter(view, result.getDefiningOp());
      rewriter.modifyOpInPlace(view, [&] {
        view->setOperand(0, result);
        auto type = cast<RankedTensorType>(view->getResult(0).getType());
        view->getResult(0).setType(type.clone(element));
      });
      result = view->getResult(0);
    }
    return result;
  }

  template <typename Op> bool isPointwise(Op op) const {
    if (op->getNumResults() != 1 || !llvm::is_contained(op.getSrc(), input) ||
        !op.getTranspose().empty() || !op.getBroadcast().empty())
      return false;
    if (views.empty())
      return true;
    if (!op.hasPureTensorSemantics() || op.getTempBuffer())
      return false;
    auto result = cast<RankedTensorType>(op->getResult(0).getType());
    return !result.getEncoding() &&
           result.getShape() ==
               cast<RankedTensorType>(input.getType()).getShape();
  }

  /// Invert the views on the destination, from the store back to the matrix.
  /// Preflight the entire path before creating IR. For example, [M,8,8]
  /// with strides [128,8,1] is legal, but [128,16,1] has gaps within a row.
  FailureOr<SmallVector<MemRefType>> getStoreViewTypes(StoreOp store) const {
    SmallVector<MemRefType> types;
    if (store.getSrc() != input || store.getResultTensor())
      return failure();
    if (views.empty())
      return types;
    auto type = dyn_cast<MemRefType>(store.getDst().getType());
    if (!type || store.getMayImplicitTransposeWithLastAxis() ||
        store.getL2CacheModeAttr() ||
        type.getShape() != cast<RankedTensorType>(input.getType()).getShape())
      return failure();
    if (auto space = type.getMemorySpace();
        space &&
        space != AddressSpaceAttr::get(store.getContext(), AddressSpace::GM))
      return failure();

    for (Operation *view : llvm::reverse(views)) {
      if (auto expand = dyn_cast<tensor::ExpandShapeOp>(view)) {
        auto groups = expand.getReassociationIndices();
        if (!util::isGuaranteedCollapsibleStrictly(type, groups))
          return failure();
        type = memref::CollapseShapeOp::computeCollapsedType(type, groups);
        if (type.getShape() != expand.getSrcType().getShape())
          return failure();
      } else {
        auto collapse = cast<tensor::CollapseShapeOp>(view);
        auto shape = collapse.getSrcType().getShape();
        auto groups = collapse.getReassociationIndices();
        // A flattened extent determines at most one unknown factor.
        for (const auto &group : groups) {
          auto dims = shape.slice(group.front(), group.size());
          if (llvm::count(dims, ShapedType::kDynamic) > 1 ||
              llvm::is_contained(dims, 0))
            return failure();
        }
        auto expanded =
            memref::ExpandShapeOp::computeExpandedType(type, shape, groups);
        if (failed(expanded))
          return failure();
        type = *expanded;
      }
      types.push_back(type);
    }
    return types;
  }

  Value getStoreDestination(PatternRewriter &rewriter, StoreOp store,
                            ArrayRef<MemRefType> types) const {
    Value dst = store.getDst();
    for (auto [view, type] : llvm::zip_equal(llvm::reverse(views), types)) {
      if (auto expand = dyn_cast<tensor::ExpandShapeOp>(view))
        dst = rewriter.createOrFold<memref::CollapseShapeOp>(
            store.getLoc(), type, dst, expand.getReassociationIndices());
      else
        dst = rewriter.createOrFold<memref::ExpandShapeOp>(
            store.getLoc(), type, dst,
            cast<tensor::CollapseShapeOp>(view).getReassociationIndices());
    }
    return dst;
  }
};

} // namespace

static bool traceDownStoreOpWithSingleChain(Value v);

static bool hasCompatibleShape(Value lhs, Value rhs) {
  auto lhsType = dyn_cast<ShapedType>(lhs.getType());
  auto rhsType = dyn_cast<ShapedType>(rhs.getType());
  if (!lhsType || !rhsType || !lhsType.hasRank() || !rhsType.hasRank())
    return false;
  if (lhsType.getRank() != rhsType.getRank())
    return false;
  return succeeded(
      verifyCompatibleShape(lhsType.getShape(), rhsType.getShape()));
}

static bool isInsertedToStatic(tensor::ExtractSliceOp extractSlice) {
  auto sliceType =
      dyn_cast<RankedTensorType>(extractSlice.getResult().getType());
  if (!sliceType || sliceType.hasStaticShape() ||
      !extractSlice.getResult().hasOneUse())
    return false;

  auto insertSlice =
      dyn_cast<tensor::InsertSliceOp>(*extractSlice->user_begin());
  if (!insertSlice)
    return false;

  auto destType = dyn_cast<RankedTensorType>(insertSlice.getDest().getType());
  return destType && destType.hasStaticShape();
}

bool isUserSliceSwappable(hivm::FixpipeOp fixpipe,
                          tensor::ExtractSliceOp extractSlice) {
  if (!extractSlice)
    return false;
  bool transposed = fixpipe.getDmaMode() == FixpipeDMAMode::NZ2DN;
  if (!isOnRegBasedArch(fixpipe))
    return !transposed;
  if (isInsertedToStatic(extractSlice))
    return false;
  if (!transposed)
    return hasCompatibleShape(fixpipe.getSource(), extractSlice.getSource());

  // NZ2DN swaps the matrix axes. Restrict the rewrite to plain matrix
  // slices with no rank reduction or sampling within the L0C tile.
  auto src = dyn_cast<RankedTensorType>(fixpipe.getSource().getType());
  return src && src.getRank() == 2 && !src.getEncoding() &&
         extractSlice.getResultType().getRank() == 2 &&
         !extractSlice.getResultType().getEncoding() &&
         extractSlice.hasUnitStride() && !hasUnmodeledNz2dnConflict(fixpipe) &&
         succeeded(
             verifyCompatibleShape({src.getDimSize(1), src.getDimSize(0)},
                                   extractSlice.getSourceType().getShape()));
}

Type getInitType(Value v, hivm::FixpipePreQuantMode quant,
                 PatternRewriter &rewriter) {
  if (quant == FixpipePreQuantMode::NO_QUANT)
    return getElementTypeOrSelf(v);
  if (quant == FixpipePreQuantMode::F322F16 ||
      quant == FixpipePreQuantMode::QF322F16_PRE ||
      quant == FixpipePreQuantMode::DEQF16)
    return rewriter.getF16Type();
  if (quant == FixpipePreQuantMode::F322BF16 ||
      quant == FixpipePreQuantMode::QF322BF16_PRE)
    return rewriter.getBF16Type();
  if (quant == FixpipePreQuantMode::S322I8)
    return rewriter.getI8Type();
  if (quant == FixpipePreQuantMode::QF322F32_PRE)
    return rewriter.getF32Type();
  llvm::report_fatal_error("unsupported QuantMode");
}

/// The root pattern has already handled dimension and debug users. A mark
/// before the new Fixpipe follows it. Leave later marks after their operands.
static void retargetMarks(PatternRewriter &rewriter, FixpipeOp original,
                          FixpipeOp fused) {
  Value replacement = fused.getResultTensor();
  if (!replacement)
    replacement = fused.getDst();
  for (OpOperand &use :
       llvm::make_early_inc_range(original.getResultTensor().getUses())) {
    Operation *mark = use.getOwner();
    if (!isa<annotation::MarkOp>(mark))
      continue;
    if (mark->isBeforeInBlock(fused))
      rewriter.moveOpAfter(mark, fused);
    rewriter.modifyOpInPlace(mark, [&] { use.set(replacement); });
  }
}

/// Inverse reshapes can disappear between greedy rewrites. Apply the same
/// rounding requirements to direct and reshaped floating-point narrowings.
static bool isDefaultNarrowing(VCastOp op) {
  auto overflow = op->getAttrOfType<BoolAttr>("enable_overflow");
  auto saturate = op->getAttrOfType<BoolAttr>("enable_saturate");
  Type dst = getElementTypeOrSelf(op.getSingleDst());
  return getElementTypeOrSelf(op.getSingleSrc()).isF32() &&
         (dst.isF16() || dst.isBF16()) &&
         op.getRoundMode() == RoundMode::RINT &&
         (!overflow || overflow.getValue()) &&
         (!saturate || !saturate.getValue()) &&
         !utils::getAnnotateOpWithAttr(op.getResult()[0], "overflow_mode");
}

static LogicalResult inlineFixpipeWithQuant(PatternRewriter &rewriter,
                                            FixpipeOp op, VCastOp castOp,
                                            const FixpipeConsumer &match) {
  if (!match.isPointwise(castOp))
    return failure();
  auto castChain = collectVCastChain(castOp);
  if ((!match.views.empty() || getElementTypeOrSelf(match.input).isF32()) &&
      (castChain.size() != 1 || !isDefaultNarrowing(castOp)))
    return failure();
  auto quantMode = getQuantModeForCastChain(castChain, op.getPreQuant());
  auto builder = FixpipeCapabilityRequestBuilder::from(op);
  if (!quantMode || !builder)
    return failure();

  VCastOp lastCast = castChain.back();
  Type element = getElementTypeOrSelf(lastCast.getSingleDst());
  auto dmaMode =
      isOnRegBasedArch(op)
          ? op.getDmaModeAttr()
          : FixpipeDMAModeAttr::get(op.getContext(), FixpipeDMAMode::NZ2ND);
  builder->dstElementType(element);
  builder->dmaMode(dmaMode.getValue());
  builder->preQuantMode(*quantMode);
  if (!isNativeL0CToGM(op, std::move(*builder)))
    return failure();

  rewriter.setInsertionPointAfter(lastCast);
  // Derive dynamic sizes from an init that survives the rewrite.
  Value shape = match.views.empty() ? lastCast.getSingleDst() : op.getDst();
  Value fixpipeInit = utils::createEmptyOpWithTargetElemType(
      rewriter, op.getLoc(), shape, element);
  auto quantAttr = FixpipePreQuantModeAttr::get(op.getContext(), *quantMode);
  auto newFixpipeOp = FixpipeOp::clone(
      rewriter, op, op.getSource(), fixpipeInit,
      {rewriter.getNamedAttr(op.getDmaModeAttrName(), dmaMode),
       rewriter.getNamedAttr(op.getPreQuantAttrName(), quantAttr)});
  rewriter.replaceAllUsesWith(
      lastCast.getResult()[0],
      match.restoreShape(rewriter, newFixpipeOp.getResultTensor()));
  retargetMarks(rewriter, op, newFixpipeOp);
  for (hivm::VCastOp castOp : llvm::reverse(castChain))
    rewriter.eraseOp(castOp);
  rewriter.eraseOp(op);
  LDBG("InlineFixpipeWithPreQuant");
  return success();
}

static LogicalResult inlineFixpipeWithRelu(PatternRewriter &rewriter,
                                           FixpipeOp op, VReluOp relu,
                                           const FixpipeConsumer &match) {
  // Never move a trailing ReLU ahead of scaling or quantization, or
  // overwrite another activation that is already part of the transfer.
  if (op.getPreQuant() != FixpipePreQuantMode::NO_QUANT || op.getQuantScale() ||
      op.getPreRelu() != FixpipePreReluMode::NO_RELU)
    return failure();
  auto mode = getReluMode(relu);
  auto builder = FixpipeCapabilityRequestBuilder::from(op);
  if (!match.isPointwise(relu) || !mode || !builder)
    return failure();
  builder->preRelu(*mode);
  if (!isNativeL0CToGM(op, std::move(*builder)))
    return failure();
  rewriter.modifyOpInPlace(op, [&] { op.setPreRelu(mode); });
  rewriter.replaceOp(relu, match.input);
  return success();
}

static LogicalResult inlineFixpipeWithStore(PatternRewriter &rewriter,
                                            FixpipeOp op, StoreOp storeOp,
                                            const FixpipeConsumer &match) {
  auto types = match.getStoreViewTypes(storeOp);
  if (failed(types))
    return failure();
  MemRefType matrixDst = types->empty() ? MemRefType{} : types->back();
  if (failed(matchFixpipeStoreInlinable(rewriter, op, storeOp, matrixDst)))
    return failure();
  if (matrixDst) {
    auto builder = FixpipeCapabilityRequestBuilder::from(op);
    if (!builder || !isNativeL0CToGM(op, std::move(*builder)))
      return failure();
  }

  rewriter.setInsertionPointAfter(storeOp);
  Value dst = match.getStoreDestination(rewriter, storeOp, *types);
  auto newFixpipeOp = FixpipeOp::clone(rewriter, op, op.getSource(), dst);
  // Keep the store's atomic kind on the fused fixpipe: the fixpipe-to-library-
  // call conversion materializes the control-register ops right before it.
  if (auto storeAtomicKind = storeOp.getAtomicKindAttr())
    newFixpipeOp.setAtomicKindAttr(storeAtomicKind);
  retargetMarks(rewriter, op, newFixpipeOp);
  rewriter.eraseOp(storeOp);
  for (Operation *view : llvm::reverse(match.views))
    rewriter.eraseOp(view);
  rewriter.eraseOp(op);
  LDBG("InlineFixpipeEnd");
  return success();
}

static bool hasQuantScaleCompileHint(hivm::VMulOp op) {
  return llvm::any_of(op->getUsers(), [](Operation *userOp) {
    auto markOp = dyn_cast<annotation::MarkOp>(userOp);
    return markOp && markOp->hasAttr(utils::kInlinableQuantScaleAttr);
  });
}

static FixpipePreQuantMode candidatePreQuantForQuantScale(hivm::FixpipeOp op,
                                                          Value dst) {
  auto preQuant = op.getPreQuant();
  if (preQuant == FixpipePreQuantMode::NO_QUANT &&
      getElementTypeOrSelf(op.getSrcOperandType()).isF32() &&
      getElementTypeOrSelf(dst.getType()).isF32())
    return FixpipePreQuantMode::QF322F32_PRE;
  return preQuant;
}

static bool isUserQuantScaleInlinable(FixpipeOp op, VMulOp vMulOp,
                                      Value quantScale,
                                      FixpipePreQuantMode preQuant) {
  auto dualDstMode = op.getDualDstModeAttr();
  if ((dualDstMode &&
       dualDstMode.getDualDstMode() != FixpipeDualDstMode::NO_DUAL) ||
      op.getQuantScale())
    return false;
  if (llvm::count_if(vMulOp->getUsers(), [](Operation *userOp) {
        return !isa<annotation::MarkOp>(userOp);
      }) != 1)
    return false;
  Value result = vMulOp.getResult()[0];
  if (auto cast =
          dyn_cast_if_present<hivm::VCastOp>(getSingleSiftedUser(result))) {
    auto casts = collectVCastChain(cast);
    if (getQuantModeForCastChain(casts, FixpipePreQuantMode::QF322F32_PRE) !=
        FixpipePreQuantMode::QF322F16_PRE)
      return false;
  } else if (!traceDownStoreOpWithSingleChain(result)) {
    return false;
  }

  if (!utils::isScalarLike(quantScale))
    return false;

  Value dst = vMulOp.getDpsInitOperand(0)->get();
  Type dstElementType = getElementTypeOrSelf(dst.getType());
  // Folding a multiply must not create a scaled NO_QUANT i32-to-f16 op.
  if (preQuant == FixpipePreQuantMode::NO_QUANT &&
      op.getSrcOperandType().getElementType().isInteger(32) &&
      dstElementType.isF16())
    return false;
  std::optional<FixpipeCapabilityRequestBuilder> builder =
      FixpipeCapabilityRequestBuilder::from(op);
  if (!builder)
    return false;
  builder->dstElementType(dstElementType);
  builder->dmaMode(op.getDmaMode());
  builder->quantScalePresent(true);
  builder->preQuantMode(preQuant);
  return isNativeL0CToGM(op, std::move(*builder));
}

static LogicalResult inlineFixpipeWithQuantScale(PatternRewriter &rewriter,
                                                 FixpipeOp op, VMulOp vMulOp,
                                                 const FixpipeConsumer &match) {
  auto inputs = vMulOp.getSrc();
  if (inputs.size() != 2 || !match.isPointwise(vMulOp))
    return failure();
  Value quantScale = inputs[inputs[0] == match.input ? 1 : 0];
  if (quantScale == match.input)
    return failure();
  if (!match.views.empty() &&
      (!quantScale.getType().isF32() ||
       !getElementTypeOrSelf(match.input).isF32() ||
       op.getPreRelu() != FixpipePreReluMode::NO_RELU ||
       op.getPreQuant() != FixpipePreQuantMode::NO_QUANT))
    return failure();

  Value oldResult = op.getResultTensor();
  Value dst = vMulOp.getDpsInitOperand(0)->get();
  if (!match.views.empty() || dst == oldResult)
    dst = op.getDst();
  FixpipePreQuantMode preQuant = candidatePreQuantForQuantScale(op, dst);
  if (!isUserQuantScaleInlinable(op, vMulOp, quantScale, preQuant))
    return failure();
  rewriter.setInsertionPointAfter(vMulOp);
  std::optional<Value> scalarQuantScale =
      utils::extractScalarValue(rewriter, op.getLoc(), quantScale);
  if (!scalarQuantScale)
    return failure();
  quantScale = *scalarQuantScale;
  auto newFixpipe = FixpipeOp::clone(
      rewriter, op, op.getSource(), dst,
      {rewriter.getNamedAttr(
          op.getPreQuantAttrName(),
          FixpipePreQuantModeAttr::get(rewriter.getContext(), preQuant))});
  newFixpipe.getQuantScaleMutable().assign(quantScale);
  for (Operation *user : llvm::make_early_inc_range(vMulOp->getUsers())) {
    if (isa<annotation::MarkOp>(user) &&
        user->hasAttr(utils::kInlinableQuantScaleAttr)) {
      newFixpipe->setAttr(utils::kInlinedQuantScaleAttr,
                          rewriter.getUnitAttr());
      rewriter.eraseOp(user);
    }
  }
  rewriter.replaceOp(
      vMulOp, match.restoreShape(rewriter, newFixpipe.getResultTensor()));
  retargetMarks(rewriter, op, newFixpipe);
  rewriter.eraseOp(op);
  LDBG("InlineFixpipeWithQuantScale");
  return success();
}

/// A matrix transpose swaps the entire row and column groups. Ignore unit
/// axes, but preserve the order of every other axis within its group.
static FailureOr<SmallVector<ReassociationIndices>>
getTransposedGroups(tensor::ExpandShapeOp expand, VTransposeOp transpose) {
  auto matrix = expand.getSrcType();
  auto input = expand.getResultType();
  auto output = dyn_cast<RankedTensorType>(transpose.getDst().getType());
  if (!output || !transpose.hasPureTensorSemantics() ||
      transpose.getTempBuffer() || output.getEncoding() ||
      !input.hasStaticShape() || !output.hasStaticShape() ||
      !matrix.hasStaticShape() || llvm::is_contained(matrix.getShape(), 0))
    return failure();

  SmallVector<int64_t> expected, actual;
  auto groups = expand.getReassociationIndices();
  for (const auto &group : llvm::reverse(groups))
    for (int64_t axis : group)
      if (input.getDimSize(axis) != 1)
        expected.push_back(axis);
  for (int64_t axis : transpose.getPermutation())
    if (input.getDimSize(axis) != 1)
      actual.push_back(axis);
  if (expected != actual)
    return failure();
  auto result = getReassociationIndicesForCollapse(
      output.getShape(), {matrix.getDimSize(1), matrix.getDimSize(0)});
  if (!result)
    return failure();
  return *result;
}

static LogicalResult inlineFixpipeWithTranspose(PatternRewriter &rewriter,
                                                FixpipeOp op,
                                                VTransposeOp transpose,
                                                const FixpipeConsumer &match) {
  if (transpose.getSrc() != match.input)
    return failure();
  SmallVector<ReassociationIndices> groups;
  if (match.views.empty()) {
    if (!isUserTransposeStructurallyInlinable(op, transpose))
      return failure();
  } else {
    if (match.views.size() != 1 || transpose.getDst() == match.input ||
        op.getDmaMode() != FixpipeDMAMode::NZ2ND ||
        hasUnmodeledNz2dnConflict(op))
      return failure();
    auto expand = dyn_cast<tensor::ExpandShapeOp>(match.views.front());
    if (!expand)
      return failure();
    auto reassociation = getTransposedGroups(expand, transpose);
    if (failed(reassociation))
      return failure();
    groups = std::move(*reassociation);
  }

  auto builder = FixpipeCapabilityRequestBuilder::from(op);
  if (!builder)
    return failure();
  Value dst = transpose.getDst();
  builder->dstElementType(getElementTypeOrSelf(dst));
  builder->dmaMode(FixpipeDMAMode::NZ2DN);
  if (!isNativeL0CToGM(op, std::move(*builder)))
    return failure();

  rewriter.setInsertionPointAfter(transpose);
  auto loc = transpose.getLoc();
  if (!groups.empty())
    dst = rewriter.createOrFold<tensor::CollapseShapeOp>(loc, dst, groups);
  auto dmaMode =
      FixpipeDMAModeAttr::get(op.getContext(), FixpipeDMAMode::NZ2DN);
  auto newFixpipe = FixpipeOp::clone(
      rewriter, op, op.getSource(), dst,
      {rewriter.getNamedAttr(op.getDmaModeAttrName(), dmaMode)});
  retargetMarks(rewriter, op, newFixpipe);
  if (Value result = newFixpipe.getResultTensor()) {
    if (!groups.empty())
      result = rewriter.create<tensor::ExpandShapeOp>(
          loc, transpose.getDst().getType(), result, groups);
    rewriter.replaceOp(transpose, result);
  } else {
    rewriter.eraseOp(transpose);
  }
  for (Operation *view : llvm::reverse(match.views))
    rewriter.eraseOp(view);
  rewriter.eraseOp(op);
  LDBG("InlineFixpipeWithTranspose");
  return success();
}

LogicalResult inlineFixpipeConsumer(PatternRewriter &rewriter, FixpipeOp op,
                                    Operation *user, bool inlineQuantScale) {
  auto match = FixpipeConsumer::match(op, user);
  if (failed(match))
    return failure();
  if (auto transpose = dyn_cast<VTransposeOp>(match->user))
    return inlineFixpipeWithTranspose(rewriter, op, transpose, *match);
  if (auto store = dyn_cast<StoreOp>(match->user))
    return inlineFixpipeWithStore(rewriter, op, store, *match);
  if (auto mul = dyn_cast<VMulOp>(match->user);
      mul && (inlineQuantScale || hasQuantScaleCompileHint(mul)))
    return inlineFixpipeWithQuantScale(rewriter, op, mul, *match);
  if (op.getFixpipeState() > op.needFixpipePreFuse())
    return failure();
  if (auto cast = dyn_cast<VCastOp>(match->user))
    return inlineFixpipeWithQuant(rewriter, op, cast, *match);
  if (auto relu = dyn_cast<VReluOp>(match->user))
    return inlineFixpipeWithRelu(rewriter, op, relu, *match);
  return failure();
}

bool swapFixpipeWithExtractSlice(PatternRewriter &rewriter, Location loc,
                                 hivm::FixpipeOp op,
                                 tensor::ExtractSliceOp extractSliceOp) {
  auto fixpipeSrc = op.getDpsInputOperand(0)->get();
  auto newExtractSliceResType =
      extractSliceOp.getResultType().clone(getElementTypeOrSelf(fixpipeSrc));
  Type dstElem =
      getInitType(extractSliceOp.getResult(), op.getPreQuant(), rewriter);

  MLIRContext *ctx = rewriter.getContext();
  // Check the mode that will actually be emitted. NZ2ND cannot implement
  // a transposed transfer if the NZ2DN candidate is unavailable.
  auto nativeDma = [&](FixpipeDMAMode dmaMode) {
    std::optional<FixpipeCapabilityRequestBuilder> builder =
        FixpipeCapabilityRequestBuilder::from(op);
    if (!builder)
      return false;
    builder->dstElementType(dstElem);
    builder->dmaMode(dmaMode);
    builder->preQuantMode(op.getPreQuant());
    builder->preRelu(op.getPreRelu());
    builder->channelSplit(op.getChannelSplit());
    return isNativeL0CToGM(op, std::move(*builder));
  };
  auto dmaModeAttr = isOnRegBasedArch(op)
                         ? op.getDmaModeAttr()
                         : FixpipeDMAModeAttr::get(ctx, FixpipeDMAMode::NZ2ND);
  if (!nativeDma(dmaModeAttr.getValue()))
    return false;

  auto offsets = extractSliceOp.getMixedOffsets();
  auto sizes = extractSliceOp.getMixedSizes();
  if (dmaModeAttr.getValue() == FixpipeDMAMode::NZ2DN) {
    // Slice the source in [M, N] order. Infer its type from the swapped
    // sizes, and keep the destination in the original [N, M] order.
    std::swap(offsets[0], offsets[1]);
    std::swap(sizes[0], sizes[1]);
    newExtractSliceResType = {};
  }
  rewriter.setInsertionPointAfter(extractSliceOp);
  auto newExtractSliceOp = rewriter.create<tensor::ExtractSliceOp>(
      extractSliceOp.getLoc(), newExtractSliceResType, fixpipeSrc, offsets,
      sizes, extractSliceOp.getMixedStrides());

  auto newExtractSliceResult = newExtractSliceOp->getResult(0);
  Value fixpipeInit = rewriter.create<tensor::EmptyOp>(
      extractSliceOp.getLoc(), extractSliceOp.getResultType(),
      extractSliceOp.getSizes());
  auto newFixpipeOp = FixpipeOp::clone(
      rewriter, op, newExtractSliceResult, fixpipeInit,
      {rewriter.getNamedAttr(op.getDmaModeAttrName(), dmaModeAttr)});
  rewriter.replaceOp(extractSliceOp, newFixpipeOp.getResultTensor());
  retargetMarks(rewriter, op, newFixpipeOp);
  rewriter.eraseOp(op);
  LDBG("InlineFixpipeWithExtractSliceReshape");
  return true;
}

bool traceDownStoreOpWithSingleChain(Value v) {
  auto isMachedOp = [](Operation *op, Value v) {
    return isa<hivm::StoreOp>(op);
  };
  return traceSingleChainUser(v, isMachedOp);
}

bool moveFixpipeOutOfScfFor(PatternRewriter &rewriter, Location loc,
                            hivm::FixpipeOp fixPipeOp, scf::ForOp scfForOp,
                            Value fixpipeResTensor) {
  SmallVector<Value> yieldValues = llvm::to_vector(scfForOp.getYieldedValues());
  auto idx = findIdx(yieldValues, fixpipeResTensor);
  if (!idx.has_value() || !fixpipeResTensor.hasOneUse())
    return false;

  // A value defined inside the loop body is not available after it.
  auto isLoopLocal = [scfForOp](Value operand) {
    if (Operation *defOp = operand.getDefiningOp())
      return scfForOp->isProperAncestor(defOp);
    auto blockArg = dyn_cast<BlockArgument>(operand);
    return blockArg && scfForOp->isAncestor(blockArg.getOwner()->getParentOp());
  };
  for (Value operand : fixPipeOp->getOperands()) {
    if (operand == fixPipeOp.getSrc() || operand == fixPipeOp.getDst())
      continue;
    if (isLoopLocal(operand)) {
      LDBG("Cannot hoist fixpipe with loop-local operand " << operand);
      return false;
    }
  }

  LDBG("InlineFixpipeWithYield");
  rewriter.replaceAllUsesWith(fixpipeResTensor,
                              fixPipeOp.getDpsInputOperand(0)->get());

  rewriter.setInsertionPointAfter(scfForOp);
  // The yielded tensor is local to the loop. Query the loop result for
  // dynamic sizes, keeping those queries independent of the new Fixpipe.
  Value loopResult = scfForOp.getResult(*idx);
  Value init = utils::createEmptyOp(rewriter, scfForOp.getLoc(), loopResult);
  auto newFixpipe = FixpipeOp::clone(rewriter, fixPipeOp, loopResult, init);
  rewriter.replaceUsesWithIf(loopResult, newFixpipe.getResultTensor(),
                             [&](OpOperand &use) {
                               return use.getOwner() != newFixpipe &&
                                      !isa<tensor::DimOp>(use.getOwner());
                             });
  LDBG("moveFixpipeOutOfScfFor");
  return true;
}

} // namespace mlir::hivm
