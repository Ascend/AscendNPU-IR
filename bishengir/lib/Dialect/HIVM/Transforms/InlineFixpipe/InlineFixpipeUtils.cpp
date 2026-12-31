//===- InlineFixpipeUtils.cpp - Shared InlineFixpipe queries -------------===//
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

#include "bishengir/Dialect/HIVM/Transforms/InlineFixpipe/InlineFixpipeUtils.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/Contracts/FixpipePreQuantContract.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/FixpipeCapabilityQuery.h"
#include "bishengir/Dialect/HIVM/Transforms/FixpipeUtils.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;

namespace mlir::hivm {

bool isInsideVectorScope(Operation *op) {
  auto scopeOp = op->getParentOfType<scope::ScopeOp>();
  if (!scopeOp)
    return false;
  auto coreTypeAttr =
      scopeOp->getAttrOfType<hivm::TCoreTypeAttr>(hivm::TCoreTypeAttr::name);
  return coreTypeAttr && coreTypeAttr.getTcoretype() == hivm::TCoreType::VECTOR;
}

/// Prove that the destination's innermost (column) stride is one. A dynamic
/// stride can be recovered through memref.cast; an unproven stride keeps the
/// store on the vector-side strided-store path.
static LogicalResult proveUnitInnermostStride(PatternRewriter &rewriter,
                                              hivm::StoreOp storeOp,
                                              FixpipeDMAMode dmaMode,
                                              MemRefType matrixDst) {
  Value dst = storeOp.getDst();
  while (true) {
    auto dstType = matrixDst ? matrixDst : dyn_cast<MemRefType>(dst.getType());
    if (!dstType)
      return rewriter.notifyMatchFailure(
          storeOp, "ND fixpipe destination must be a ranked memref");
    if (dstType.getRank() == 0)
      return rewriter.notifyMatchFailure(
          storeOp, "ND fixpipe destination must have rank >= 1");

    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(getStridesAndOffset(dstType, strides, offset)))
      return rewriter.notifyMatchFailure(
          storeOp, "ND fixpipe destination must have a strided layout");

    // Both NZ2ND and NZ2DN encode the GM row stride in a uint32_t.
    // A projected layout must prove this bound before dropping the store.
    if ((dmaMode == FixpipeDMAMode::NZ2ND ||
         dmaMode == FixpipeDMAMode::NZ2DN) &&
        strides.size() == 2 &&
        (matrixDst || !ShapedType::isDynamic(strides.front())) &&
        !llvm::isUInt<32>(strides.front()))
      return rewriter.notifyMatchFailure(
          storeOp, "cannot prove the matrix row stride fits in 32 bits");

    int64_t columnStride = strides.back();
    if (!ShapedType::isDynamic(columnStride)) {
      if (columnStride == 1)
        return success();
      return rewriter.notifyMatchFailure(
          storeOp, llvm::Twine("ND fixpipe destination innermost stride is ") +
                       llvm::Twine(columnStride) + ", expected 1");
    }

    // A cast may erase a known unit stride or refine a dynamic one. Check
    // each type before looking through it for more precise stride information.
    auto castOp =
        matrixDst ? memref::CastOp{} : dst.getDefiningOp<memref::CastOp>();
    if (!castOp)
      return rewriter.notifyMatchFailure(
          storeOp, "ND fixpipe destination innermost stride is dynamic and "
                   "cannot be proven 1");
    dst = castOp.getSource();
  }
}

LogicalResult matchFixpipeStoreInlinable(PatternRewriter &rewriter,
                                         hivm::FixpipeOp fixpipeOp,
                                         hivm::StoreOp storeOp,
                                         MemRefType matrixDst) {
  auto attr = storeOp.getAtomicKindAttr();
  auto kind = attr ? attr.getValue() : hivm::AtomicKind::NONE;
  if (kind != AtomicKind::NONE && kind != AtomicKind::ADD &&
      kind != AtomicKind::MAX && kind != AtomicKind::MIN)
    return rewriter.notifyMatchFailure(
        storeOp, llvm::Twine("fixpipe store fusion does not support atomic "
                             "kind '") +
                     stringifyAtomicKind(kind) + "'");

  // ND fixpipe DMA only programs the destination row stride. NZ2NZ preserves
  // the fractal layout, whose innermost dimension is also consumed as
  // contiguous. Require a positively proven unit column stride for all three
  // modes; row-strided (packed rows) remaps remain foldable.
  FixpipeDMAMode dmaMode = fixpipeOp.getDmaMode();
  if (dmaMode == FixpipeDMAMode::NZ2NZ || dmaMode == FixpipeDMAMode::NZ2ND ||
      dmaMode == FixpipeDMAMode::NZ2DN)
    return proveUnitInnermostStride(rewriter, storeOp, dmaMode, matrixDst);
  return success();
}

Operation *getSingleSiftedUser(Value v, bool allowRepeatedUses) {
  Operation *singleUser = nullptr;
  for (Operation *user : v.getUsers()) {
    if (isa<annotation::MarkOp, hivm::DebugOp, tensor::DimOp>(user))
      continue;
    if (singleUser && (!allowRepeatedUses || singleUser != user))
      return nullptr;
    singleUser = user;
  }
  return singleUser;
}

/// Fixpipe pre-quant cannot implement integer narrowing casts that disable
/// saturation (e.g. trunc-with-overflow semantics). S322I8 fusion requires an
/// explicit enable_saturate=true on every architecture; absent is not a yes.
static bool isIntegerNarrowingCastInlinable(Type inputType, Type outputType,
                                            Operation *castOp) {
  if (!inputType.isIntOrIndex() || !outputType.isIntOrIndex())
    return true;

  int64_t srcBitWidth = inputType.getIntOrFloatBitWidth();
  int64_t dstBitWidth = outputType.getIntOrFloatBitWidth();
  if (srcBitWidth <= dstBitWidth || outputType.isInteger(1))
    return true;

  auto enableSaturate = castOp->getAttrOfType<BoolAttr>("enable_saturate");
  return enableSaturate && enableSaturate.getValue();
}

static bool isVCastInlinableIntoFixpipe(hivm::VCastOp castOp) {
  // Pre-quant changes element values only. Check every cast in the chain.
  if (!castOp.getTranspose().empty() || !castOp.getBroadcast().empty())
    return false;
  auto inputType = getElementTypeOrSelf(castOp.getSrc()[0].getType());
  auto outputType = getElementTypeOrSelf(castOp.getDst()[0].getType());
  return isIntegerNarrowingCastInlinable(inputType, outputType, castOp);
}

/// Collect a single-use chain of VCastOps starting at \p firstCast.
/// The chain always includes at least \p firstCast.
SmallVector<hivm::VCastOp> collectVCastChain(hivm::VCastOp firstCast) {
  SmallVector<hivm::VCastOp> chain;
  hivm::VCastOp cur = firstCast;
  while (true) {
    chain.push_back(cur);
    Value res = cur.getResult()[0];
    // Every intermediate cast is erased, including its result. Even a mark
    // or debug print on that result must stop the chain.
    if (!res.hasOneUse())
      break;
    auto nextCast = dyn_cast<hivm::VCastOp>(*res.user_begin());
    if (!nextCast || nextCast->getBlock() != cur->getBlock() ||
        nextCast->getNumResults() != 1 || nextCast.getSrc()[0] != res)
      break;
    cur = nextCast;
  }
  return chain;
}

static std::optional<FixpipePreQuantMode>
getQuantModeForTypes(Type inputType, Type outputType) {
  // Candidates come from the generated pre-quant type contract. InlineFixpipe
  // only fuses type-changing quantizing modes: a signature with several
  // candidates (f32 -> f32 matches both NO_QUANT and QF322F32_PRE) or with
  // only identity candidates is deliberately not fused.
  SmallVector<FixpipePreQuantMode> candidates =
      getFixpipePreQuantCandidates(inputType, outputType);
  // NO_QUANT describes identity signatures and is not an explicit quantizing
  // fusion choice.
  llvm::erase(candidates, FixpipePreQuantMode::NO_QUANT);
  // A cast chain alone cannot supply the scale required by DEQF16.
  llvm::erase(candidates, FixpipePreQuantMode::DEQF16);
  llvm::erase(candidates, FixpipePreQuantMode::QF322F16_PRE);
  llvm::erase(candidates, FixpipePreQuantMode::QF322BF16_PRE);
  if (candidates.size() != 1)
    return std::nullopt;
  FixpipePreQuantMode mode = candidates.front();
  if (mode == FixpipePreQuantMode::QF322F32_PRE)
    return std::nullopt;
  return mode;
}

/// True when \p inputType -> \p outputType is an integer bit-width narrowing.
static bool isIntegerNarrowing(Type inputType, Type outputType) {
  if (!inputType.isIntOrIndex() || !outputType.isIntOrIndex())
    return false;
  if (outputType.isInteger(1))
    return false;
  return inputType.getIntOrFloatBitWidth() > outputType.getIntOrFloatBitWidth();
}

/// Decide pre-quant mode from the overall cast chain: element type of the
/// first cast's input to element type of the last cast's output. Every cast
/// in the chain (and the overall conversion) must be inlinable.
std::optional<FixpipePreQuantMode>
getQuantModeForCastChain(ArrayRef<hivm::VCastOp> castChain,
                         FixpipePreQuantMode preQuant) {
  assert(!castChain.empty() && "cast chain must be non-empty");
  for (hivm::VCastOp castOp : castChain) {
    if (!isVCastInlinableIntoFixpipe(castOp))
      return std::nullopt;
  }

  // Copy out of ArrayRef: getSrc/getDst are non-const accessors.
  hivm::VCastOp firstCast = castChain.front();
  hivm::VCastOp lastCast = castChain.back();
  Type inputType = getElementTypeOrSelf(firstCast.getSrc()[0].getType());
  Type outputType = getElementTypeOrSelf(lastCast.getDst()[0].getType());

  // For overall integer narrowing (e.g. i32->i8):
  // - Integer-narrowing steps must explicitly enable saturation.
  // - Float intermediates (i32->f32->f16->i8) often set enable_saturate=false;
  //   ignore those and instead require the last cast to set
  //   enable_saturate=true explicitly. Absent is not enough.
  if (isIntegerNarrowing(inputType, outputType)) {
    bool sawIntegerNarrowingCast = false;
    for (hivm::VCastOp castOp : castChain) {
      Type castIn = getElementTypeOrSelf(castOp.getSrc()[0].getType());
      Type castOut = getElementTypeOrSelf(castOp.getDst()[0].getType());
      if (!isIntegerNarrowing(castIn, castOut))
        continue;
      sawIntegerNarrowingCast = true;
      auto enableSaturate = castOp->getAttrOfType<BoolAttr>("enable_saturate");
      if (!enableSaturate || !enableSaturate.getValue())
        return std::nullopt;
    }
    if (!sawIntegerNarrowingCast) {
      auto enableSaturate =
          lastCast->getAttrOfType<BoolAttr>("enable_saturate");
      if (!enableSaturate || !enableSaturate.getValue())
        return std::nullopt;
    }
  }

  auto mode = getQuantModeForTypes(inputType, outputType);
  if (preQuant != FixpipePreQuantMode::QF322F32_PRE)
    return mode;

  // Compose scalar PRE scaling with its final conversion, preserving scale.
  auto module = firstCast->getParentOfType<ModuleOp>();
  auto saturate = firstCast->getAttrOfType<BoolAttr>("enable_saturate");
  if (mode != FixpipePreQuantMode::F322F16 || castChain.size() != 1 ||
      firstCast.getRoundMode() != RoundMode::RINT ||
      (saturate && saturate.getValue()) || !module ||
      !hacc::utils::isAscend950(module))
    return std::nullopt;
  return FixpipePreQuantMode::QF322F16_PRE;
}

std::optional<FixpipePreQuantMode> getQuantMode(hivm::VCastOp castOp) {
  return getQuantModeForCastChain(collectVCastChain(castOp));
}

bool isUserTransposeStructurallyInlinable(hivm::FixpipeOp op, Operation *user) {
  auto transpose = dyn_cast<hivm::VTransposeOp>(user);
  if (!transpose || op.getDmaMode() != FixpipeDMAMode::NZ2ND ||
      transpose.getDst() == transpose.getSrc())
    return false;
  ArrayRef<int64_t> permutation = transpose.getPermutation();
  if (permutation.size() != 2 || permutation[0] != 1 || permutation[1] != 0)
    return false;
  return !hasUnmodeledNz2dnConflict(op);
}

} // namespace mlir::hivm
