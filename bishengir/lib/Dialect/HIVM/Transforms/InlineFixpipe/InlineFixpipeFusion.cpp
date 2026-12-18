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
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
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

static bool builtRequestIsNative(Operation *anchor,
                                 FixpipeCapabilityRequestBuilder builder) {
  std::optional<bishengir::npu::NPUArchitectureKind> architecture =
      hivm::lookupModuleArchitecture(anchor);
  if (!architecture)
    return false;
  auto storage = builder.build();
  return queryNativeSupport(*architecture, storage.getRequest()) ==
         NativeSupport::Native;
}

namespace mlir::hivm {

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
  if (!isOnRegBasedArch(fixpipe))
    return true;
  return hasCompatibleShape(fixpipe.getSource(), extractSlice.getSource()) &&
         !isInsertedToStatic(extractSlice);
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

/// Candidate dma_mode for a cast/quant rewrite. Mem-based paths historically
/// force NZ2ND; reg-based keeps the current mode. The capability query decides
/// whether that candidate is Native before this helper runs.
static FixpipeDMAModeAttr candidateDmaModeForQuant(hivm::FixpipeOp op,
                                                   MLIRContext *ctx) {
  if (isOnRegBasedArch(op))
    return op.getDmaModeAttr();
  return FixpipeDMAModeAttr::get(ctx, FixpipeDMAMode::NZ2ND);
}

bool canInlineFixpipeWithQuant(hivm::FixpipeOp op,
                               ArrayRef<hivm::VCastOp> castChain) {
  std::optional<FixpipePreQuantMode> quantMode =
      getQuantModeForCastChain(castChain, op.getPreQuant());
  if (!quantMode)
    return false;
  hivm::VCastOp lastCast = castChain.back();
  Type dstElementType = getElementTypeOrSelf(lastCast.getResult()[0].getType());
  FixpipeDMAMode dmaMode =
      candidateDmaModeForQuant(op, op.getContext()).getValue();
  std::optional<FixpipeCapabilityRequestBuilder> builder =
      FixpipeCapabilityRequestBuilder::from(op);
  if (!builder)
    return false;
  builder->dstElementType(dstElementType);
  builder->dmaMode(dmaMode);
  builder->preQuantMode(*quantMode);
  builder->srcAddressSpace(AddressSpace::L0C);
  builder->dstAddressSpace(AddressSpace::GM);
  return builtRequestIsNative(op, std::move(*builder));
}

bool inlineFixpipeWithQuant(PatternRewriter &rewriter, Location loc,
                            hivm::FixpipeOp op,
                            ArrayRef<hivm::VCastOp> castChain,
                            Value newFixpipeSrcTensor) {
  std::optional<FixpipePreQuantMode> quantMode =
      getQuantModeForCastChain(castChain, op.getPreQuant());
  if (!quantMode) {
    LDBG("cast op quant mode is null");
    return false;
  }
  auto quantModeAttr =
      FixpipePreQuantModeAttr::get(op.getContext(), quantMode.value());

  hivm::VCastOp lastCast = castChain.back();
  // The fused fixpipe is inserted after the cast. A dim used before that
  // point cannot follow it.
  Value oldResult = op.getResultTensor();
  if (failed(matchNonConsumingUsersRetargetable(oldResult, /*newValue=*/{},
                                                lastCast))) {
    LDBG("quant fusion dim cannot be retargeted");
    return false;
  }
  rewriter.setInsertionPointAfter(lastCast);
  Value fixpipeInit =
      utils::createEmptyOp(rewriter, loc, lastCast.getResult()[0]);
  MLIRContext *ctx = rewriter.getContext();
  bool regBased = isOnRegBasedArch(op);
  FixpipeDMAModeAttr dmaModeAttr =
      regBased ? op.getDmaModeAttr()
               : FixpipeDMAModeAttr::get(ctx, FixpipeDMAMode::NZ2ND);
  auto newFixpipeOp = FixpipeOp::clone(
      rewriter, op, newFixpipeSrcTensor, fixpipeInit,
      {rewriter.getNamedAttr(op.getDmaModeAttrName(), dmaModeAttr),
       rewriter.getNamedAttr(op.getPreQuantAttrName(), quantModeAttr)});
  rewriter.replaceAllUsesWith(lastCast.getResult()[0],
                              newFixpipeOp.getResultTensor());
  // Marks and debug ops have no results, so they follow the new fixpipe.
  // A dim moves only when its users do too.
  if (failed(retargetNonConsumingUsers(
          rewriter, oldResult, newFixpipeOp.getResultTensor(), newFixpipeOp))) {
    LDBG("quant fusion retarget diverged from preflight");
    return true;
  }
  for (hivm::VCastOp castOp : llvm::reverse(castChain))
    rewriter.eraseOp(castOp);
  rewriter.eraseOp(op);
  LDBG("InlineFixpipeWithPreQuant");
  return true;
}

bool canInlineFixpipeWithRelu(hivm::FixpipeOp op, hivm::VReluOp reluOp) {
  std::optional<FixpipePreReluMode> reluMode = getReluMode(reluOp);
  if (!reluMode)
    return false;
  // NORMAL_RELU is not a Native row in the current Partial profiles (PR-4).
  // Refuse rather than invent hardware facts.
  std::optional<FixpipeCapabilityRequestBuilder> builder =
      FixpipeCapabilityRequestBuilder::from(op);
  if (!builder)
    return false;
  builder->preRelu(*reluMode);
  builder->srcAddressSpace(AddressSpace::L0C);
  builder->dstAddressSpace(AddressSpace::GM);
  return builtRequestIsNative(op, std::move(*builder));
}

void inlineFixpipeWithRelu(PatternRewriter &rewriter, Location loc,
                           hivm::FixpipeOp op, hivm::VReluOp reluOp) {
  std::optional<FixpipePreReluMode> reluMode = getReluMode(reluOp);
  rewriter.modifyOpInPlace(op, [&]() { op.setPreRelu(reluMode); });
  rewriter.replaceAllUsesWith(reluOp.getResult()[0], op.getResult(0));
  rewriter.eraseOp(reluOp);
  LDBG("InlineFixpipeWithPreRelu");
}

bool inlineFixpipeWithStore(PatternRewriter &rewriter, Location loc,
                            hivm::FixpipeOp op, hivm::StoreOp storeOp,
                            Value fixpipeSrcTensor) {
  assert(storeOp->getNumResults() == 0 && "StoreOp must have 0 results");
  // The fused fixpipe writes `dst`. A dim that `dst` does not dominate can
  // move only when its users are after the store, where the fixpipe lands.
  Value oldResult = op.getResultTensor();
  Value dst = storeOp.getDst();
  if (failed(matchNonConsumingUsersRetargetable(oldResult, dst, storeOp))) {
    LDBG("store fusion dim cannot be retargeted");
    return false;
  }
  rewriter.setInsertionPointAfter(storeOp);
  auto storeAttr = storeOp.getAtomicKindAttr();
  auto noneAtomicAttr =
      AtomicKindAttr::get(op->getContext(), ::mlir::hivm::AtomicKind::NONE);
  // The fused fixpipe writes the store destination and has no tensor result.
  // Mark and debug users follow that buffer. tensor.dim of the old result
  // becomes memref.dim of it when the buffer dominates the dim.
  auto newFixpipeOp = FixpipeOp::clone(rewriter, op, fixpipeSrcTensor, dst);
  Operation *after = newFixpipeOp;
  if (storeAttr) {
    auto typeAttr =
        TypeAttr::get(mlir::cast<ShapedType>(dst.getType()).getElementType());
    rewriter.setInsertionPoint(newFixpipeOp);
    rewriter.create<SetAtomicOp>(loc, storeAttr, typeAttr);
    rewriter.setInsertionPointAfter(newFixpipeOp);
    after = rewriter.create<SetAtomicOp>(loc, noneAtomicAttr, typeAttr);
  }
  if (failed(retargetNonConsumingUsers(rewriter, oldResult, dst, after))) {
    LDBG("store fusion retarget diverged from preflight");
    return true;
  }
  rewriter.eraseOp(storeOp);
  rewriter.eraseOp(op);
  LDBG("InlineFixpipeEnd");
  return true;
}

bool hasQuantScaleCompileHint(hivm::VMulOp op) {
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

bool isUserQuantScaleInlinable(hivm::FixpipeOp op, hivm::VMulOp vMulOp) {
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

  unsigned fixpipeOperand =
      vMulOp.getDpsInputOperand(0)->get().getDefiningOp() == op ? 0 : 1;
  Value quantScale = vMulOp.getDpsInputOperand(1 - fixpipeOperand)->get();
  if (!utils::isScalarLike(quantScale))
    return false;

  Value dst = vMulOp.getDpsInitOperand(0)->get();
  FixpipePreQuantMode preQuant = candidatePreQuantForQuantScale(op, dst);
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
  builder->preQuantMode(preQuant);
  builder->srcAddressSpace(AddressSpace::L0C);
  builder->dstAddressSpace(AddressSpace::GM);
  return builtRequestIsNative(op, std::move(*builder));
}

bool inlineFixpipeWithQuantScale(PatternRewriter &rewriter, hivm::FixpipeOp op,
                                 hivm::VMulOp vMulOp) {
  unsigned fixpipeOperand =
      vMulOp.getDpsInputOperand(0)->get().getDefiningOp() == op ? 0 : 1;
  Value quantScale = vMulOp.getDpsInputOperand(1 - fixpipeOperand)->get();
  Value dst = vMulOp.getDpsInitOperand(0)->get();
  FixpipePreQuantMode preQuant = candidatePreQuantForQuantScale(op, dst);

  Value oldResult = op.getResultTensor();
  if (failed(matchNonConsumingUsersRetargetable(oldResult, /*newValue=*/{},
                                                vMulOp))) {
    LDBG("quant-scale fusion dim cannot be retargeted");
    return false;
  }
  rewriter.setInsertionPointAfter(vMulOp);
  std::optional<Value> scalarQuantScale =
      utils::extractScalarValue(rewriter, op.getLoc(), quantScale);
  if (!scalarQuantScale)
    return false;
  quantScale = *scalarQuantScale;
  auto newFixpipe = FixpipeOp::clone(
      rewriter, op, op.getSource(), dst,
      {rewriter.getNamedAttr(
          op.getPreQuantAttrName(),
          FixpipePreQuantModeAttr::get(rewriter.getContext(), preQuant))});
  newFixpipe.getQuantScaleMutable().assign(quantScale);
  for (Operation *user : llvm::make_early_inc_range(vMulOp->getUsers())) {
    if (isa<annotation::MarkOp>(user)) {
      newFixpipe->setAttr(utils::kInlinedQuantScaleAttr,
                          rewriter.getUnitAttr());
      rewriter.eraseOp(user);
    }
  }
  rewriter.replaceOp(vMulOp, newFixpipe.getResultTensor());
  if (failed(retargetNonConsumingUsers(
          rewriter, oldResult, newFixpipe.getResultTensor(), newFixpipe))) {
    LDBG("quant-scale fusion retarget diverged from preflight");
    return true;
  }
  rewriter.eraseOp(op);
  LDBG("InlineFixpipeWithQuantScale");
  return true;
}

bool inlineFixpipeWithTranspose(PatternRewriter &rewriter, hivm::FixpipeOp op,
                                hivm::VTransposeOp transpose) {
  // A memref destination has no new tensor result: users move onto that
  // buffer, which already exists. A tensor result is inserted after the
  // transpose, so only users after it are dominated before the move.
  Value oldResult = op.getResultTensor();
  bool bufferDst = isa<BaseMemRefType>(transpose.getDst().getType());
  Value preview = bufferDst ? transpose.getDst() : Value();
  if (failed(
          matchNonConsumingUsersRetargetable(oldResult, preview, transpose))) {
    LDBG("transpose fusion dim cannot be retargeted");
    return false;
  }
  rewriter.setInsertionPointAfter(transpose);
  auto dmaMode =
      FixpipeDMAModeAttr::get(rewriter.getContext(), FixpipeDMAMode::NZ2DN);
  auto newFixpipe = FixpipeOp::clone(
      rewriter, op, op.getSource(), transpose.getDst(),
      {rewriter.getNamedAttr(op.getDmaModeAttrName(), dmaMode)});
  Value newResult = newFixpipe.getResultTensor();
  if (newResult) {
    rewriter.replaceOp(transpose, newResult);
  } else {
    // A memref destination yields the buffer form of the fixpipe, which has no
    // result. The buffer-form transpose has no result either, so there is
    // nothing to replace: dropping it lets the fused fixpipe write the
    // destination directly.
    rewriter.eraseOp(transpose);
  }
  // Marks and debug ops follow the fused fixpipe. Dims move onto its tensor
  // result, or become memref.dim of the buffer destination.
  Value replacement = newResult ? newResult : transpose.getDst();
  if (failed(retargetNonConsumingUsers(rewriter, oldResult, replacement,
                                       newFixpipe))) {
    LDBG("transpose fusion retarget diverged from preflight");
    return true;
  }
  rewriter.eraseOp(op);
  LDBG("InlineFixpipeWithTranspose");
  return true;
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
  // Prefer keeping the current mode when Native; otherwise the historical
  // mem-based NZ2ND fallback if that candidate is Native.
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
    builder->srcAddressSpace(AddressSpace::L0C);
    builder->dstAddressSpace(AddressSpace::GM);
    return builtRequestIsNative(op, std::move(*builder));
  };
  FixpipeDMAModeAttr dmaModeAttr = op.getDmaModeAttr();
  if (!nativeDma(dmaModeAttr.getValue())) {
    if (!nativeDma(FixpipeDMAMode::NZ2ND))
      return false;
    dmaModeAttr = FixpipeDMAModeAttr::get(ctx, FixpipeDMAMode::NZ2ND);
  }

  Value oldResult = op.getResultTensor();
  if (failed(matchNonConsumingUsersRetargetable(oldResult, /*newValue=*/{},
                                                extractSliceOp))) {
    LDBG("extract-slice fusion dim cannot be retargeted");
    return false;
  }

  rewriter.setInsertionPointAfter(extractSliceOp);
  auto newExtractSliceOp = rewriter.create<tensor::ExtractSliceOp>(
      extractSliceOp.getLoc(), newExtractSliceResType, fixpipeSrc,
      extractSliceOp.getMixedOffsets(), extractSliceOp.getMixedSizes(),
      extractSliceOp.getMixedStrides());

  auto newExtractSliceResult = newExtractSliceOp->getResult(0);
  Value fixpipeInit = utils::createEmptyOpWithTargetElemType(
      rewriter, extractSliceOp.getLoc(), newExtractSliceResult,
      getElementTypeOrSelf(extractSliceOp.getResult()));

  bool regBased = isOnRegBasedArch(op);
  dmaModeAttr = regBased ? op.getDmaModeAttr()
                         : FixpipeDMAModeAttr::get(ctx, FixpipeDMAMode::NZ2ND);
  auto newFixpipeOp = FixpipeOp::clone(
      rewriter, op, newExtractSliceResult, fixpipeInit,
      {rewriter.getNamedAttr(op.getDmaModeAttrName(), dmaModeAttr)});
  rewriter.replaceOp(extractSliceOp, newFixpipeOp.getResultTensor());
  if (failed(retargetNonConsumingUsers(
          rewriter, oldResult, newFixpipeOp.getResultTensor(), newFixpipeOp))) {
    LDBG("extract-slice fusion retarget diverged from preflight");
    return true;
  }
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
  if (!idx.has_value())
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
  auto fixpipeInit =
      utils::createEmptyOp(rewriter, scfForOp->getLoc(), fixpipeResTensor);
  auto newFixpipeOp = FixpipeOp::clone(
      rewriter, fixPipeOp, scfForOp->getResult(idx.value()), fixpipeInit);
  rewriter.replaceAllUsesExcept(scfForOp->getResult(idx.value()),
                                newFixpipeOp.getResultTensor(), newFixpipeOp);
  LDBG("moveFixpipeOutOfScfFor");
  return true;
}

} // namespace mlir::hivm
