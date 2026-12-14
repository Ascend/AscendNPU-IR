//===- OutlineCopyInVF.cpp ------------------------------------------------===//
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

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/RegbaseUtils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

#define DEBUG_TYPE "hivm-outline-copy-in-VF"

namespace mlir {
#define GEN_PASS_DEF_OUTLINECOPYINVF
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace hivm;

namespace {

struct OutlineCopyInVFPass
    : public mlir::impl::OutlineCopyInVFBase<OutlineCopyInVFPass> {
public:
  void runOnOperation() override;
};

struct OutlinedCopyInfo {
  hivm::CopyOp copyOp;
  unsigned srcArgNumber;
  unsigned dstArgNumber;
};

static std::optional<unsigned> getFuncArgNumber(Value value,
                                                func::FuncOp funcOp) {
  auto blockArg = dyn_cast<BlockArgument>(value);
  if (!blockArg || blockArg.getOwner() != &funcOp.getFunctionBody().front())
    return std::nullopt;
  return blockArg.getArgNumber();
}

static bool aliasesFuncArg(Value value, Value funcArg) {
  if (!value)
    return false;
  if (!isa<BaseMemRefType>(value.getType()))
    return false;
  return utils::tracebackMemRef(value) == funcArg;
}

static bool mayWriteFuncArgOrAlias(Operation *op, Value funcArg) {
  auto effects = getEffectsRecursively(op);
  if (!effects.has_value()) {
    // Unknown-effect ops are not safe to move across. Even if the top-level op
    // has no aliasing operands, a nested region may capture funcArg from above
    // and write through that capture.
    return true;
  }

  for (const MemoryEffects::EffectInstance &effect : *effects) {
    if (!isa<MemoryEffects::Write>(effect.getEffect()))
      continue;
    if (!effect.getValue())
      return true;
    if (aliasesFuncArg(effect.getValue(), funcArg))
      return true;
  }
  return false;
}

static bool hasModificationBefore(hivm::CopyOp copyOp, Value funcArg) {
  if (!copyOp || !copyOp->getParentRegion())
    return false;
  if (copyOp->getBlock() != &copyOp->getParentRegion()->front())
    return true;

  for (Operation &op : *copyOp->getBlock()) {
    if (&op == copyOp.getOperation())
      break;
    if (mayWriteFuncArgOrAlias(&op, funcArg))
      return true;
  }
  return false;
}

static bool isMemSpaceUBOrNone(Value value) {
  auto space = hivm::getOptionalHIVMAddressSpace(value.getType());
  return !space.has_value() || space.value() == hivm::AddressSpace::UB;
}

static bool hasSupportedTransferLayout(Value value) {
  // Identity layout is always supported.
  auto type = cast<MemRefType>(value.getType());
  if (type.getLayout().isIdentity())
    return true;

  // AVE loads and stores require consecutive elements in the last dimension,
  // so its stride must be 1. The stride-store lowering also requires static
  // outer strides. Offsets may be static or dynamic.
  if (auto strided = dyn_cast<StridedLayoutAttr>(type.getLayout())) {
    auto strides = strided.getStrides();
    return !strides.empty() && strides.back() == 1 &&
           llvm::none_of(strides, ShapedType::isDynamic);
  }
  return false;
}

static bool canLowerToTransferPair(hivm::CopyOp copyOp) {
  // Only lower plain memref copies with no result tensor. The transfer pair
  // must be a semantic replacement for the original copy, not an
  // approximation.
  if (copyOp.getNumResults() != 0)
    return false;
  if (copyOp.getPadMode() || copyOp.getPadValue())
    return false;

  auto srcType = dyn_cast<MemRefType>(copyOp.getSource().getType());
  auto dstType = dyn_cast<MemRefType>(copyOp.getDst().getType());
  if (!srcType || !dstType)
    return false;
  if (!hasSupportedTransferLayout(copyOp.getSource()) ||
      !hasSupportedTransferLayout(copyOp.getDst()))
    return false;
  if (srcType.getRank() < 1 || dstType.getRank() < 1)
    return false;
  if (srcType.getShape() != dstType.getShape() ||
      srcType.getElementType() != dstType.getElementType())
    return false;
  return true;
}

static scf::ForOp createLoopsNest(IRRewriter &rewriter, Location loc,
                                  ArrayRef<Value> lbs, ArrayRef<Value> ubs,
                                  ArrayRef<Value> steps,
                                  SmallVector<Value> &inductionVars) {
  Value lb = lbs.front();
  Value ub = ubs.front();
  Value step = steps.front();
  auto loop = rewriter.create<scf::ForOp>(loc, lb, ub, step);
  inductionVars.push_back(loop.getInductionVar());
  if (lbs.size() == 1)
    return loop;
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(loop.getBody());
  return createLoopsNest(rewriter, loc, lbs.drop_front(), ubs.drop_front(),
                         steps.drop_front(), inductionVars);
}

static Value createTransferMask(IRRewriter &rewriter, Location loc,
                                Value memref, ValueRange shape,
                                ValueRange indices,
                                ArrayRef<int64_t> tileSizes) {
  auto maskType = VectorType::get(tileSizes, rewriter.getI1Type());
  SmallVector<Value> trueValues;
  for (size_t i = 0; i < tileSizes.size(); ++i) {
    Value remaining = rewriter.create<arith::SubIOp>(loc, shape[i], indices[i]);
    Value tileSize = rewriter.create<arith::ConstantIndexOp>(loc, tileSizes[i]);
    Value maskCondition = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::slt, remaining, tileSize);
    trueValues.push_back(rewriter.create<arith::SelectOp>(loc, maskCondition,
                                                          remaining, tileSize));
  }
  return rewriter.create<vector::CreateMaskOp>(loc, maskType, trueValues);
}

static void insertTransferPairToLoop(IRRewriter &rewriter, Location loc,
                                     Value src, Value dst,
                                     SmallVector<Value> shape,
                                     SmallVector<Value> indices,
                                     SmallVector<int64_t> tileSizes,
                                     scf::ForOp loop) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(loop.getBody());
  auto elemType = dyn_cast<MemRefType>(src.getType()).getElementType();
  auto vectorType = VectorType::get(tileSizes, elemType);
  AffineMap map = rewriter.getMultiDimIdentityMap(tileSizes.size());
  Value padding = rewriter.create<arith::ConstantOp>(
      loc, elemType, rewriter.getZeroAttr(elemType));
  Value mask =
      createTransferMask(rewriter, loc, src, shape, indices, tileSizes);
  auto inBounds =
      rewriter.getBoolArrayAttr(SmallVector<bool>(tileSizes.size(), false));
  auto readOp = rewriter.create<vector::TransferReadOp>(
      loc, vectorType, src, indices, map, padding, mask, inBounds);
  rewriter.create<vector::TransferWriteOp>(loc, readOp.getResult(), dst,
                                           indices, AffineMapAttr::get(map),
                                           mask, inBounds);
}

static void tileCopyUsingForAndTransferPair(IRRewriter &rewriter,
                                            hivm::CopyOp copyOp) {
  Value src = copyOp.getSource();
  Value dst = copyOp.getDst();
  auto srcType = dyn_cast<MemRefType>(src.getType());
  Type elemType = srcType.getElementType();
  SmallVector<int64_t> tileSizes(srcType.getRank(), 1);
  // Tile by the number of elements one AVE vector operation covers, which is
  // not always the number that fits in one VL: an i64 vector occupies a
  // register pair and so covers twice as many. The template library only
  // implements that register-pair width, so tiling by the VL count would ask
  // for a load whose width has no library primitive and yet mangles onto the
  // same symbol as the supported one.
  //
  // getVectorSizeByElementType divides by the element byte count, so it only
  // describes byte-sized elements; keep the VL count for narrower ones, which
  // have no AVE vector form of their own anyway.
  tileSizes.back() =
      elemType.getIntOrFloatBitWidth() >= utils::INTR_BITS_PER_BYTE
          ? utils::getVectorSizeByElementType(elemType)
          : utils::getNumPerRepeat(elemType);

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(copyOp);
  Location loc = copyOp.getLoc();
  if (auto intType = dyn_cast<IntegerType>(elemType);
      intType && !intType.isSignless()) {
    // We need emit arith.constant for padding value during lowering.
    // But arith.constant does not support unsigned types such as ui32.
    // The padding type must match the transfer's element type.
    // So we bitcast both buffers to the corresponding signless type before
    // creating the transfers.
    auto signlessType = rewriter.getIntegerType(intType.getWidth());
    src =
        rewriter.create<hivm::BitcastOp>(loc, srcType.clone(signlessType), src);
    auto dstType = cast<MemRefType>(dst.getType());
    dst =
        rewriter.create<hivm::BitcastOp>(loc, dstType.clone(signlessType), dst);
  }
  auto srcShape = srcType.getShape();
  SmallVector<Value> lbs, ubs, steps;
  for (size_t i = 0; i < srcShape.size(); ++i) {
    lbs.push_back(rewriter.create<arith::ConstantIndexOp>(loc, 0));
    steps.push_back(rewriter.create<arith::ConstantIndexOp>(loc, tileSizes[i]));
    if (srcType.isDynamicDim(i)) {
      Value idx = rewriter.create<arith::ConstantIndexOp>(loc, i);
      Value dim = rewriter.create<memref::DimOp>(loc, src, idx);
      ubs.push_back(dim);
    } else {
      ubs.push_back(rewriter.create<arith::ConstantIndexOp>(loc, srcShape[i]));
    }
  }
  SmallVector<Value> inductionVars;
  scf::ForOp loopInsertTransfer =
      createLoopsNest(rewriter, loc, lbs, ubs, steps, inductionVars);
  insertTransferPairToLoop(rewriter, loc, src, dst, ubs, inductionVars,
                           tileSizes, loopInsertTransfer);
}

static LogicalResult lowerCopyToTransferPair(hivm::CopyOp copyOp,
                                             IRRewriter &rewriter) {
  if (!canLowerToTransferPair(copyOp))
    return failure();
  tileCopyUsingForAndTransferPair(rewriter, copyOp);
  rewriter.eraseOp(copyOp);
  return success();
}

} // namespace

/// Temporary workaround for DTS2026030645981.
///
/// This pass runs on the module and scans all `hivm.hir.copy` ops in each VF
/// function body.
///
/// It handles three cases:
/// 1. Safe VF-entry argument-to-argument copies are outlined to caller-side
///    `hivm.hir.copy`.
/// 2. Copies through subview/reshape chains rooted in VF arguments that
///    must stay in the callee are normalized to
///    `vector.transfer_read` + `vector.transfer_write` when that pair is
///    semantically identical to the original copy.
/// 3. All other copies are left unchanged.
///
/// The outline rewrite is limited to pure entry DMA with no prior writes to
/// either side.
///
/// Before:
///   func.func @vf(%arg0: memref<16xf32>, %arg1: memref<16xf32>)
///       attributes {hivm.vector_function, no_inline} {
///     hivm.hir.copy ins(%arg0 : memref<16xf32>)
///                   outs(%arg1 : memref<16xf32>)
///     ...
///   }
///   func.func @caller(%src: memref<16xf32>, %dst: memref<16xf32>) {
///     call @vf(%src, %dst) {hivm.vector_function, no_inline}
///     ...
///   }
///
/// After:
///   func.func @vf(%arg0: memref<16xf32>, %arg1: memref<16xf32>)
///       attributes {hivm.vector_function, no_inline} {
///     ...
///   }
///   func.func @caller(%src: memref<16xf32>, %dst: memref<16xf32>) {
///     hivm.hir.copy ins(%src : memref<16xf32>) outs(%dst : memref<16xf32>)
///     call @vf(%src, %dst) {hivm.vector_function, no_inline}
///     ...
///   }
///
/// If the copy cannot be outlined, but still behaves exactly like a plain copy,
/// it may be rewritten in place as:
///   %vec = vector.transfer_read %src[%c0, %c0], %padding
///   vector.transfer_write %vec, %dst[%c0, %c0]
///
/// The pass is intentionally conservative. If either argument has already been
/// written before the copy, the copy cannot be moved to the caller because that
/// would change the ordering relative to the earlier write.
void OutlineCopyInVFPass::runOnOperation() {
  auto moduleOp = getOperation();
  IRRewriter rewriter(moduleOp.getContext());

  moduleOp.walk([&](func::FuncOp funcOp) {
    if (!hivm::isVF(funcOp))
      return;

    SmallVector<OutlinedCopyInfo> outlinedCopies;
    SmallVector<hivm::CopyOp> copiesToLower;

    funcOp.walk([&](hivm::CopyOp copyOp) {
      auto srcArgNumber = getFuncArgNumber(copyOp.getSource(), funcOp);
      auto dstArgNumber = getFuncArgNumber(copyOp.getDst(), funcOp);
      bool operandsAreFuncArgs =
          srcArgNumber.has_value() && dstArgNumber.has_value();

      // Only outline direct function-argument copies that still behave like a
      // pure entry DMA. All other copies stay in the VF and are
      // only normalized to vector transfers when the replacement is exactly
      // equivalent to the original hivm.hir.copy.
      if (operandsAreFuncArgs &&
          copyOp->getBlock() == &funcOp.getFunctionBody().front() &&
          !hasModificationBefore(copyOp, copyOp.getSource()) &&
          !hasModificationBefore(copyOp, copyOp.getDst())) {
        outlinedCopies.push_back({copyOp, *srcArgNumber, *dstArgNumber});
        return;
      }

      Value srcArg = utils::tracebackMemRef(copyOp.getSource());
      Value dstArg = utils::tracebackMemRef(copyOp.getDst());
      bool copyOpndAreFuncArg = getFuncArgNumber(srcArg, funcOp).has_value() &&
                                getFuncArgNumber(dstArg, funcOp).has_value();

      // InferHIVMMemScope assigns UB to VF arguments with unspecified memory
      // space. Accept that case here, but reject explicit non-UB spaces.
      bool isUBtoUBCopy = isMemSpaceUBOrNone(copyOp.getSource()) &&
                          isMemSpaceUBOrNone(copyOp.getDst());

      // Lower UB-to-UB copies whose source and destination trace to arguments
      // of this VF, including copies through reshape/subview chains.
      if (!copyOpndAreFuncArg || !isUBtoUBCopy)
        return;

      copiesToLower.push_back(copyOp);
    });

    for (hivm::CopyOp copyOp : copiesToLower) {
      if (!copyOp || failed(lowerCopyToTransferPair(copyOp, rewriter)))
        continue;
    }

    if (outlinedCopies.empty())
      return;

    auto callSites = funcOp.getSymbolUses(moduleOp);
    if (!callSites.has_value()) {
      funcOp.emitError("expected outlined VF to have valid symbol uses");
      signalPassFailure();
      return;
    }
    for (SymbolTable::SymbolUse callSite : callSites.value()) {
      auto callOp = dyn_cast<func::CallOp>(callSite.getUser());
      if (!callOp)
        continue;
      rewriter.setInsertionPoint(callOp);
      for (const auto &outlinedCopy : outlinedCopies) {
        // Materialize the data movement at each call site so the VF body no
        // longer contains entry DMA between its argument buffers.
        rewriter.create<hivm::CopyOp>(
            callOp.getLoc(), TypeRange(),
            callOp.getOperand(outlinedCopy.srcArgNumber),
            callOp.getOperand(outlinedCopy.dstArgNumber));
      }
    }

    for (const auto &outlinedCopy : outlinedCopies)
      rewriter.eraseOp(outlinedCopy.copyOp);
  });
}

std::unique_ptr<Pass> mlir::hivm::createOutlineCopyInVFPass() {
  return std::make_unique<OutlineCopyInVFPass>();
}
