//===------------- ProcessVsstb.cpp - process vsstb op --------------------===//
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

#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h"
#include "bishengir/Dialect/HIVMAVE/Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "ave-process-vsstb"
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")

namespace mlir {
#define GEN_PASS_DEF_PROCESSVSSTB
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;
using namespace mlir::hivmave;

// Trace backward from a starting op (typically VFTruncFOp) through the data
// path to find source VFLoadOp(s). The data path consists exclusively of
// VFLoadOp and AVEElementwiseOp operations.
//
// Non-data or load-independent operands, such as masks (VFPgeOp, VFPltOp,
// VFPltMOp), broadcasts (VFBroadcastScalarOp, VFBroadcastScalarMaskOp),
// constants, and block arguments, are skipped because deinterleaving the traced
// source load does not affect them. Unsupported vector data producers are not
// skipped; they stop the search so load merging falls back to the safe vdintlv
// path.
//
// Safety invariant: every intermediate value on the data path (results of
// elementwise ops between the load and the starting op) must only be consumed
// by AVEElementwiseOp users. If a non-elementwise op consumes an intermediate
// value, deinterleaving the source load would corrupt that consumer's input,
// so the search fails.
//
// Returns true if all data paths reached valid NORM loads with single use.
// Returns false if any path is unsafe or reached an invalid load.
static bool isSafeToIgnoreForLoadTrace(Value operand, Operation *srcOp) {
  auto vectorType = dyn_cast<VectorType>(operand.getType());
  if (!vectorType)
    return true;
  return isa<arith::ConstantOp, VFBroadcastScalarOp, VFBroadcastScalarMaskOp,
             VFPgeOp, VFPltOp, VFPltMOp>(srcOp);
}

static bool findLoadOp(Operation *op, SmallVector<Operation *> &opList,
                       SmallVector<VFLoadOp> &loadList) {
  if (!op)
    return false;

  // Base case: reached a load op.
  if (auto loadOp = dyn_cast<VFLoadOp>(op)) {
    if (loadOp.getPattern() != hivmave::LoadDist::NORM)
      return true;
    if (!loadOp->hasOneUse() || loadOp->hasAttr(UnalignedAttr::name))
      return false;
    loadList.push_back(loadOp);
    return true;
  }

  opList.push_back(op);

  // Trace each operand's defining op backward through the data path.
  for (Value operand : op->getOperands()) {
    Operation *srcOp = operand.getDefiningOp();
    if (!srcOp)
      continue; // block argument — not on the data path, skip

    // Only known load-independent operands are skipped. Mask-producing ops
    // such as vcmp still carry vector data dependencies and must be traced.
    if (isSafeToIgnoreForLoadTrace(operand, srcOp))
      continue;
    // Only trace data-path operands: loads and elementwise ops.
    if (!isa<VFLoadOp>(srcOp) && !isa<hivmave::AVEElementwiseOp>(srcOp))
      return false;

    // Safety: this intermediate value must not be consumed by any non-
    // elementwise op. If it is, deinterleaving the source load would corrupt
    // that consumer's input.
    for (Operation *user : operand.getUsers()) {
      if (!isa<hivmave::AVEElementwiseOp>(user)) {
        return false;
      }
    }

    if (!findLoadOp(srcOp, opList, loadList))
      return false;
  }

  return true;
}

// Check the two ub address of load ops can be combined with DINTLV_B32.
static bool checkTwoLoadCanCombine(SmallVector<Operation *> &opList1,
                                   SmallVector<VFLoadOp> &loadList1,
                                   SmallVector<Operation *> &opList2,
                                   SmallVector<VFLoadOp> &loadList2,
                                   VFLoadOp &op1, VFLoadOp &op2) {
  // Each chain must find exactly one load.
  if (loadList1.size() != 1 || loadList2.size() != 1)
    return false;
  op1 = loadList1[0];
  op2 = loadList2[0];
  // The two loads must be different operations.
  if (op1.getOperation() == op2.getOperation())
    return false;
  // The operation chains from load to truncf must have the same structure.
  if (opList1.size() != opList2.size())
    return false;
  for (size_t i = 0; i < opList1.size(); i++) {
    if (opList1[i]->getName() != opList2[i]->getName())
      return false;
  }
  // The two loads must have the same indices and vector type.
  if (op1.getIndices() != op2.getIndices())
    return false;
  if (op1.getVectorType() != op2.getVectorType())
    return false;
  // Only form a dual load when its results are full B32 registers.
  VectorType ty = op1.getVectorType();
  if (ty.getRank() != 1 || ty.isScalable() ||
      ty.getElementTypeBitWidth() != 32 ||
      ty.getNumElements() != util::VL_BITS / 32 ||
      op1.getMemRefType().getElementTypeBitWidth() != 32 ||
      op2.getMemRefType().getElementTypeBitWidth() != 32)
    return false;
  // TODO: check the two ub address of load ops are contiguous.
  return true;
}

// find vsstb dst value upon function parameter
static Value findVsstbDst(Value memrefVal) {
  Operation *defOp = nullptr;
  if (auto blockArg = dyn_cast<BlockArgument>(memrefVal)) {
    defOp = blockArg.getOwner()->getParentOp();
  } else {
    defOp = memrefVal.getDefiningOp();
  }
  if (dyn_cast<func::FuncOp>(defOp)) {
    // Check whether the memref object is a function parameter.
    return memrefVal;
  } else if (auto subViewOp = dyn_cast<memref::SubViewOp>(defOp)) {
    return findVsstbDst(subViewOp.getSource());
  } else if (auto viewOp = dyn_cast<memref::ViewOp>(defOp)) {
    return findVsstbDst(viewOp.getSource());
  } else if (auto collapseOp = dyn_cast<memref::CollapseShapeOp>(defOp)) {
    return findVsstbDst(collapseOp.getSrc());
  }
  return nullptr;
}

// Check the two vsstb ops save to the same ub area.
static bool
checkTwoVsstbCanCombine(SmallVector<VFStoreWithStrideOp, 2> &oldStoreOps) {
  if (oldStoreOps.size() == 2) {
    Value vsstbDst1 = findVsstbDst(oldStoreOps[0].getBase());
    Value vsstbDst2 = findVsstbDst(oldStoreOps[1].getBase());
    return vsstbDst1 == vsstbDst2;
  }
  return false;
}

static Value getNewMask(Value oldMask, VectorType newMaskType, Location loc,
                        PatternRewriter &rewriter, bool needDouble = false) {
  Operation *defOp = oldMask.getDefiningOp();
  while (defOp) {
    if (auto plt = dyn_cast<VFPltOp>(defOp)) {
      Value trueShape = plt.getTrueShape();
      if (needDouble) {
        Value trueShapeI = rewriter.create<arith::IndexCastOp>(
            loc, rewriter.getI32Type(), trueShape);
        Value trueShapeDouble =
            rewriter.create<arith::AddIOp>(loc, trueShapeI, trueShapeI);
        trueShape = rewriter.create<arith::IndexCastOp>(
            loc, rewriter.getIndexType(), trueShapeDouble);
      }
      Value newMask =
          rewriter
              .create<hivmave::VFPltOp>(loc, newMaskType,
                                        rewriter.getIndexType(), trueShape)
              .getResults()[0];
      return newMask;
    } else if (auto pge = dyn_cast<VFPgeOp>(defOp)) {
      uint32_t trueShape = getNumfromPgePattern(pge);
      if (needDouble)
        trueShape += trueShape;
      PgePatternAttr pgePatternAttr =
          hivmave::getPgePatternAttr(rewriter, trueShape,
                                     newMaskType.getNumElements())
              .value();
      Value newMask =
          rewriter.create<hivmave::VFPgeOp>(loc, newMaskType, pgePatternAttr);
      return newMask;
    } else if (auto cast = dyn_cast<UnrealizedConversionCastOp>(defOp)) {
      defOp = cast->getOperand(0).getDefiningOp();
    } else if (auto extract = dyn_cast<LLVM::ExtractValueOp>(defOp)) {
      defOp = extract->getOperand(0).getDefiningOp();
    } else {
      llvm::errs() << "not process yet " << *defOp << "\n";
      break;
    }
  };
  return rewriter.create<hivmave::VFPgeOp>(loc, newMaskType, PgePattern::ALL);
}

struct Unroll64F32ForLoopPattern : public OpRewritePattern<scf::ForOp> {
  Unroll64F32ForLoopPattern(MLIRContext *context)
      : OpRewritePattern<scf::ForOp>(context, /*benefit=*/10) {}

  static VectorType createFullB16VectorType(MLIRContext *ctx, Type elemType) {
    int64_t vecSizeB16 = util::VL / 2;
    if (elemType.isF16()) {
      return VectorType::get({vecSizeB16}, Float16Type::get(ctx));
    } else if (elemType.isBF16()) {
      return VectorType::get({vecSizeB16}, BFloat16Type::get(ctx));
    }
    return nullptr;
  }

  static void getStoreWithStrideAfterTruncOps(
      SmallVector<VFTruncFOp, 2> &vtruncfOps,
      SmallVector<VFStoreWithStrideOp, 2> &oldStoreOps, Block *forBody) {
    vtruncfOps.clear();
    oldStoreOps.clear();
    for (Operation &op : forBody->getOperations()) {
      if (auto storeOp = dyn_cast<VFStoreWithStrideOp>(&op)) {
        Operation *srcOp = storeOp->getOperands().back().getDefiningOp();
        if (isa<VFTruncFOp>(srcOp)) {
          vtruncfOps.push_back(cast<VFTruncFOp>(srcOp));
          oldStoreOps.push_back(storeOp);
        }
      }
    }
  }

  LogicalResult
  rewriteTruncAndStore(PatternRewriter &rewriter,
                       SmallVector<VFTruncFOp, 2> &vtruncfOps,
                       SmallVector<VFStoreWithStrideOp, 2> &oldStoreOps) const {
    Location loc = vtruncfOps[0].getLoc();
    VectorType vecType = cast<VectorType>(vtruncfOps[0].getType());
    Type elemType = vecType.getElementType();
    VectorType newVecType =
        createFullB16VectorType(rewriter.getContext(), elemType);
    if (!newVecType)
      return failure();
    int64_t vecSizeB16 = util::VL / 2;
    VectorType newMaskType =
        VectorType::get({vecSizeB16}, rewriter.getI1Type());
    if (oldStoreOps.size() == 2 && checkTwoVsstbCanCombine(oldStoreOps)) {
      // If for body has two vsstb.
      // If the src two load ops can be conbined with DINTLV_B32,
      // then change truncOp with even/odd mode and use OrOp to combine the two
      // vector before vsstb,
      // or use DintlvOp to combine the two vector before vsstb.
      //
      // vtruncfOps/oldStoreOps/oldLoad1/oldLoad2 are all ordered by which
      // store's trunc chain found them (store encounter order in the block),
      // not by their own physical position -- that order can be inverted
      // relative to their dependency chains, so every insertion point below
      // must be picked by actual block position, not by index into these arrays.
      bool useDIntlv = true;
      SmallVector<VFLoadOp> loadList1, loadList2;
      SmallVector<Operation *> opList1, opList2;
      VFLoadOp oldLoad1, oldLoad2;
      bool loadSearch1Ok = findLoadOp(vtruncfOps[0], opList1, loadList1);
      bool loadSearch2Ok = findLoadOp(vtruncfOps[1], opList2, loadList2);
      // If two load-op merged, the two trunc-op will change by even/odd mod.
      // To avoid affecting other users, this code requires that trunc-op has
      // only one user.
      // Both searches must succeed completely; otherwise some loads were missed
      // due to hitting non-elementwise ops, and merging would be incorrect.
      if (loadSearch1Ok && loadSearch2Ok &&
          checkTwoLoadCanCombine(opList1, loadList1, opList2, loadList2,
                                 oldLoad1, oldLoad2) &&
          vtruncfOps[0]->hasOneUse() && vtruncfOps[1]->hasOneUse()) {
        // newLoadOp reuses oldLoad1's base/indices, so it can't go before
        // oldLoad1, and it must come before either old load's first user.
        // opList1/opList2 list the ops between each load and its trunc,
        // closest-to-trunc first, so .back() is that load's direct user (or
        // the trunc itself if the list is empty). If oldLoad1 comes after
        // the other load's direct user, there's no single spot that works
        // for both: it would have to sit after oldLoad1 (so its base is ready)
        // but before that other user (who comes even earlier) -- an impossible
        // ordering. In that case, skip the merge and fall back to the safe
        // deinterleave (useDIntlv) path.
        Operation *firstConsumer1 =
            opList1.empty() ? vtruncfOps[0].getOperation() : opList1.back();
        Operation *firstConsumer2 =
            opList2.empty() ? vtruncfOps[1].getOperation() : opList2.back();
        if (oldLoad1->isBeforeInBlock(firstConsumer1) &&
            oldLoad1->isBeforeInBlock(firstConsumer2)) {
          useDIntlv = false;
          rewriter.setInsertionPointAfter(oldLoad1);
          hivmave::VFLoadOp newLoadOp = rewriter.create<hivmave::VFLoadOp>(
              loc, oldLoad1.getVectorType(), oldLoad1.getVectorType(),
              hivmave::LoadDist::DINTLV_B32, oldLoad1.getBase(),
              oldLoad1.getIndices());
          rewriter.replaceAllOpUsesWith(oldLoad1, newLoadOp.getResult(0));
          rewriter.replaceAllOpUsesWith(oldLoad2, newLoadOp.getResult(1));
        }
      }

      // The code below replaces both original stores, so it must sit at
      // whichever one is physically last -- both stores already dominate
      // everything they and the trunc ops need.
      Operation *anchor = oldStoreOps[0]->isBeforeInBlock(oldStoreOps[1])
                               ? oldStoreOps[1].getOperation()
                               : oldStoreOps[0].getOperation();
      rewriter.setInsertionPoint(anchor);
      Value newMask = getNewMask(oldStoreOps[0].getMask(), newMaskType, loc,
                                 rewriter, true);
      // change TruncF to output with 128*f16 and set with even/odd part
      Value storeVal;
      if (useDIntlv) {
        auto deInterleaveOp = rewriter.create<VFDeInterleaveOp>(
            loc, newVecType, newVecType, vtruncfOps[0].getRes(),
            vtruncfOps[1].getRes(), hivmave::Layout_Change::DENSE);
        storeVal = deInterleaveOp.getRes1();
        rewriter.setInsertionPointAfter(deInterleaveOp);
      } else {
        VFTruncFOp newTruncOp1 = rewriter.create<VFTruncFOp>(
            loc, newVecType, vtruncfOps[0].getSrc(), vtruncfOps[0].getMask(),
            vtruncfOps[0].getRnd(), vtruncfOps[0].getSat(),
            VCVT_PartType::PART_EVEN, nullptr);
        VFTruncFOp newTruncOp2 = rewriter.create<VFTruncFOp>(
            loc, newVecType, vtruncfOps[1].getSrc(), vtruncfOps[1].getMask(),
            vtruncfOps[1].getRnd(), vtruncfOps[1].getSat(),
            VCVT_PartType::PART_ODD, nullptr);
        auto orOp =
            rewriter.create<VFOrOp>(loc, newVecType, newTruncOp1.getRes(),
                                    newTruncOp2.getRes(), newMask);
        newTruncOp1->setAttr(hivmave::Layout_ChangeAttr::getMnemonic(),
          hivmave::Layout_ChangeAttr::get(getContext(), hivmave::Layout_Change::DENSE));
        newTruncOp2->setAttr(hivmave::Layout_ChangeAttr::getMnemonic(),
          hivmave::Layout_ChangeAttr::get(getContext(), hivmave::Layout_Change::DENSE));
          storeVal = orOp.getResult();
        rewriter.setInsertionPointAfter(orOp);
      }
      // use one 128*f16 vsstb instead of two 64*f16 vsstb
      Value base = oldStoreOps[0].getBase();
      ValueRange indices = oldStoreOps[0].getIndices();
      Value stride = oldStoreOps[0].getStride();
      rewriter.create<VFStoreWithStrideOp>(loc, base, indices, stride, newMask,
                                           storeVal);
      // remove old store
      rewriter.eraseOp(oldStoreOps[0]);
      rewriter.eraseOp(oldStoreOps[1]);
      return success();
    }
    return failure();
  }

  LogicalResult matchAndRewrite(scf::ForOp forOp,
                                PatternRewriter &rewriter) const override {
    SmallVector<VFTruncFOp, 2> vtruncfOps;
    SmallVector<VFStoreWithStrideOp, 2> oldStoreOps;
    getStoreWithStrideAfterTruncOps(vtruncfOps, oldStoreOps, forOp.getBody());
    if (oldStoreOps.size() == 1 && forOp->getAttr("unroll_for_vsstb")) {
      forOp->removeAttr("unroll_for_vsstb");
      auto outerFor = forOp->getParentOfType<scf::ForOp>();
      // Unrolll
      auto unrollResult =
          loopUnrollByFactor(forOp, /*unrollFactor=*/2, /*annotateFn=*/nullptr);
      if (failed(unrollResult)) {
        return failure();
      }
      Block *unrolledBody = nullptr;
      if (!unrollResult->epilogueLoopOp.has_value() &&
          !unrollResult->mainLoopOp.has_value()) {
        unrolledBody = outerFor.getBody();
      } else if (unrollResult->mainLoopOp.has_value()) {
        unrolledBody = unrollResult->mainLoopOp->getBody();
      } else if (unrollResult->epilogueLoopOp.has_value()) {
        unrolledBody = unrollResult->epilogueLoopOp->getBody();
      }
      if (!unrolledBody) {
        return failure();
      }
      getStoreWithStrideAfterTruncOps(vtruncfOps, oldStoreOps, unrolledBody);
    } else if (forOp->getAttr("unroll_for_vsstb")) {
      forOp->removeAttr("unroll_for_vsstb");
      return failure();
    } else if (oldStoreOps.size() != 2) {
      return failure();
    }

    return rewriteTruncAndStore(rewriter, vtruncfOps, oldStoreOps);
  }
};

// Change mask with wide bitwise to narrow bitwise adapt to datatype
// If the store vector type wide is B32, use vector<64*i1> as mask type.
// If the store vector type wide B16, use vector<128*i1> as mask type.
// If the store vector type wide B8, use vector<256*i1> as mask type.
// change from
// %4 = ave.hir.pge <ALL> : vector<64xi1>
// ave.hir.store_with_stride %subview_5[%c0, %c0], %c1040, %4, %res_4
// to
// %4 = ave.hir.pge <VL64> : vector<128xi1>
// ave.hir.store_with_stride %subview_5[%c0, %c0], %c1040, %4, %res_4
struct NarrowVsstbMaskPattern
    : public OpRewritePattern<hivmave::VFStoreWithStrideOp> {
  NarrowVsstbMaskPattern(MLIRContext *context)
      : OpRewritePattern<hivmave::VFStoreWithStrideOp>(context,
                                                       /*benefit=*/10) {}

  LogicalResult matchAndRewrite(hivmave::VFStoreWithStrideOp storeOp,
                                PatternRewriter &rewriter) const override {
    rewriter.setInsertionPointAfter(storeOp);
    Location loc = storeOp.getLoc();
    auto dElemType = storeOp.getVectorType().getElementType();
    auto vectorRegLength = util::VL_BITS / dElemType.getIntOrFloatBitWidth();
    auto oldMask = storeOp.getMask();
    auto oldMaskLength = cast<VectorType>(oldMask.getType()).getNumElements();
    if (oldMaskLength == vectorRegLength)
      return failure();
    VectorType newMaskType =
        VectorType::get({vectorRegLength}, rewriter.getI1Type());
    Value newMask = getNewMask(oldMask, newMaskType, loc, rewriter);
    Value base = storeOp.getBase();
    ValueRange indices = storeOp.getIndices();
    Value stride = storeOp.getStride();
    Value storeVal = storeOp.getVal();
    rewriter.create<VFStoreWithStrideOp>(loc, base, indices, stride, newMask,
                                         storeVal);
    rewriter.eraseOp(storeOp);
    return success();
  }
};

namespace {
struct processVsstbPass : public impl::ProcessVsstbBase<processVsstbPass> {
  using Base::Base;

  void runOnOperation() override {
    auto funcOp = getOperation();
    MLIRContext *context = &getContext();

    RewritePatternSet patterns(context);
    patterns.add<Unroll64F32ForLoopPattern>(context);
    patterns.add<NarrowVsstbMaskPattern>(context);

    if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
} // namespace

std::unique_ptr<Pass> hivmave::createProcessVsstbPass() {
  return std::make_unique<processVsstbPass>();
}
