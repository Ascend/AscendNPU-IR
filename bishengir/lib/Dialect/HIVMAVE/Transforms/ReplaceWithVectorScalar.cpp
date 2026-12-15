//===--------- ReplaceWithVectorScalar.cpp --------===//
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

#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h"
#include "bishengir/Dialect/HIVMAVE/Utils/Utils.h"
#include "bishengir/Dialect/HIVMRegbaseIntrins/Utils/RegbaseUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Value.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/APInt.h"
#include <optional>
#include <tuple>
#include <utility>

namespace mlir {
#define GEN_PASS_DEF_REPLACEWITHVECTORSCALAR
#include "bishengir/Dialect/HIVMAVE/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

namespace {

template <typename BroadcastScalarOp>
Value eliminateBroadcastScalar(BroadcastScalarOp broadcastOp,
                               PatternRewriter &rewriter) {
  auto loc = broadcastOp.getLoc();
  auto src = broadcastOp.getSrc();
  auto srcType = src.getType();
  auto resType = broadcastOp.getRes().getType();
  VectorType resVecType = mlir::dyn_cast<VectorType>(resType);
  auto resElemType = resVecType.getElementType();
  // Special-Case: broadcast scalar i8 -> vector<xxi8> is invalid,
  // the corresponding intrin requires an i16 scalar type input.
  // We create an integer type extention operation to retain the type
  // correctness.
  if (resElemType != srcType) {
    return rewriter.create<arith::TruncIOp>(loc, resElemType, src);
  }
  return src;
}

template <typename... BroadcastScalarOps>
Value foldBroadcastInOperandImpl(Value vector, PatternRewriter &rewriter) {
  Value scalar;
  (([&]() {
     if (!scalar) {
       if (auto broadcast = vector.getDefiningOp<BroadcastScalarOps>()) {
         scalar = eliminateBroadcastScalar(broadcast, rewriter);
       }
     }
   }()),
   ...);
  return scalar;
}

Value foldBroadcastInOperand(Value vector, PatternRewriter &rewriter) {
  return foldBroadcastInOperandImpl<hivmave::VFBroadcastScalarOp,
                                    hivmave::VFBroadcastScalarMaskOp>(vector,
                                                                      rewriter);
}

template <typename HivmVFVVOp>
std::optional<SmallVector<Value>>
foldBroadcastInOperands(HivmVFVVOp op, PatternRewriter &rewriter) {
  auto operands = op.getOperands();
  if (operands.size() < 2) {
    return std::nullopt;
  }
  auto res = foldBroadcastInOperand(operands[1], rewriter);
  if (!res) {
    return std::nullopt;
  }
  auto new_operands = SmallVector<Value>(operands);
  new_operands[1] = res;
  return new_operands;
}

} // namespace

template <typename HivmVFVVOp, typename HivmVFVSOp, bool SupportsBF16 = false>
struct FoldBroadcastInBinaryOp : public OpRewritePattern<HivmVFVVOp> {
public:
  using OpRewritePattern<HivmVFVVOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(HivmVFVVOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    // The number of result should be 1
    if (op->getNumResults() == 0) {
      return failure();
    }
    auto resType = op.getResult().getType();
    // The result should be a vector
    VectorType resVecType = mlir::dyn_cast<VectorType>(resType);
    if (!resVecType || resVecType.getRank() != 1) {
      return failure();
    }
    if (!SupportsBF16 && resVecType.getElementType().isBF16()) {
      return failure();
    }
    // A masked broadcast only supplies the scalar on its active lanes.
    // For BF16, conservatively require the consumer to use the same mask.
    if (resVecType.getElementType().isBF16()) {
      if (auto broadcast =
              op.getOperands()[1]
                  .template getDefiningOp<hivmave::VFBroadcastScalarMaskOp>()) {
        if (broadcast.getMask() != op.getMask())
          return failure();
      }
    }
    auto new_operands = foldBroadcastInOperands(op, rewriter);
    if (new_operands) {
      auto replacer =
          rewriter.create<HivmVFVSOp>(loc, resVecType, *new_operands);
      rewriter.replaceOp(op, replacer);
      return success();
    }
    return failure();
  }
};

namespace {

// There is no vector-scalar subtract: `x - s` is `vadds x, -s`. The rewrite is
// exact for integers only, so floats keep the subtract.
struct FoldBroadcastInSubOp : public OpRewritePattern<hivmave::VFSubOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(hivmave::VFSubOp op,
                                PatternRewriter &rewriter) const override {
    auto resVecType = dyn_cast<VectorType>(op.getOut().getType());
    if (!resVecType || resVecType.getRank() != 1)
      return failure();
    // i1 and i64 have no RegBase vector-scalar add intrinsic. Floats have one,
    // but the negation below is exact for integers only.
    auto elemType = resVecType.getElementType();
    if (!elemType.isSignlessInteger() || elemType.getIntOrFloatBitWidth() < 8 ||
        elemType.getIntOrFloatBitWidth() > 32)
      return failure();
    // The scalar is taken as is; a broadcast of another type is not rewritten.
    Value scalar;
    if (auto broadcast =
            op.getRhs().getDefiningOp<hivmave::VFBroadcastScalarOp>()) {
      scalar = broadcast.getSrc();
    } else if (auto broadcast =
                   op.getRhs()
                       .getDefiningOp<hivmave::VFBroadcastScalarMaskOp>()) {
      // A masked broadcast only supplies the scalar on its active lanes, so it
      // stands for the scalar only under the consumer's mask or when it is
      // all-true.
      // The conversion passes build a separate all-true mask for each op,
      // so identity of masks is not enough to recognise the common case.
      if (broadcast.getMask() != op.getMask() &&
          !hivmave::isAllTrueMask(broadcast.getMask()))
        return failure();
      scalar = broadcast.getSrc();
    }
    if (!scalar || scalar.getType() != elemType)
      return failure();
    // The negation wraps, as the subtract does.
    Value negated;
    if (auto cst = scalar.getDefiningOp<arith::ConstantOp>()) {
      if (auto value = dyn_cast<IntegerAttr>(cst.getValue())) {
        APInt negatedValue = value.getValue();
        negatedValue.negate();
        negated = rewriter.create<arith::ConstantOp>(
            op.getLoc(), rewriter.getIntegerAttr(elemType, negatedValue));
      }
    }
    if (!negated) {
      // Build the negation where the broadcast is, not where the subtract is.
      // A loop-invariant broadcast sits outside its loop by now, and the
      // negation should run once there instead of on every iteration.
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointAfter(op.getRhs().getDefiningOp());
      negated = rewriter.create<arith::SubIOp>(
          op.getLoc(),
          rewriter.create<arith::ConstantOp>(op.getLoc(),
                                             rewriter.getZeroAttr(elemType)),
          scalar);
    }
    rewriter.replaceOpWithNewOp<hivmave::VFAddsOp>(op, resVecType, op.getLhs(),
                                                   negated, op.getMask());
    return success();
  }
};

// Compare results are predicate vectors, so they cannot use the arithmetic
// fold, which selects support from the data-vector result element type.
struct FoldBF16BroadcastInCompare : public OpRewritePattern<hivmave::VFCmpOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(hivmave::VFCmpOp op,
                                PatternRewriter &rewriter) const override {
    auto vecType = dyn_cast<VectorType>(op.getLhs().getType());
    if (!vecType || vecType.getRank() != 1 ||
        !vecType.getElementType().isBF16())
      return failure();
    if (op.getCmp() == hivmave::CmpType::ULE ||
        op.getCmp() == hivmave::CmpType::UGE ||
        op.getCmp() == hivmave::CmpType::ULT ||
        op.getCmp() == hivmave::CmpType::UGT)
      return failure();
    if (auto broadcast =
            op.getRhs().getDefiningOp<hivmave::VFBroadcastScalarMaskOp>()) {
      if (broadcast.getMask() != op.getMask())
        return failure();
    }
    Value scalar = foldBroadcastInOperand(op.getRhs(), rewriter);
    if (!scalar)
      return failure();
    rewriter.replaceOpWithNewOp<hivmave::VFCmpS>(op, op.getRes().getType(),
                                                 op.getCmpAttr(), op.getLhs(),
                                                 scalar, op.getMask());
    return success();
  }
};

struct ReplaceWithVectorScalarPass
    : public impl::ReplaceWithVectorScalarBase<ReplaceWithVectorScalarPass> {
  using ReplaceWithVectorScalarBase<
      ReplaceWithVectorScalarPass>::ReplaceWithVectorScalarBase;

public:
  void runOnOperation() override;
};

} // namespace

void ReplaceWithVectorScalarPass::runOnOperation() {
  MLIRContext *ctx = &getContext();
  auto funcOp = getOperation();
  RewritePatternSet patterns(ctx);
  if (foldScalarSub)
    patterns.add<FoldBroadcastInSubOp>(ctx);
  patterns.add<FoldBF16BroadcastInCompare>(ctx);
  patterns
      .add<FoldBroadcastInBinaryOp<hivmave::VFAddOp, hivmave::VFAddsOp, true>,
           FoldBroadcastInBinaryOp<hivmave::VFMinOp, hivmave::VFMinsOp, true>,
           FoldBroadcastInBinaryOp<hivmave::VFMaxOp, hivmave::VFMaxsOp, true>,
           FoldBroadcastInBinaryOp<hivmave::VMinSIOp, hivmave::VMinsSIOp>,
           FoldBroadcastInBinaryOp<hivmave::VMaxSIOp, hivmave::VMaxsSIOp>,
           FoldBroadcastInBinaryOp<hivmave::VMinUIOp, hivmave::VMinsUIOp>,
           FoldBroadcastInBinaryOp<hivmave::VMaxUIOp, hivmave::VMaxsUIOp>,
           FoldBroadcastInBinaryOp<hivmave::VFMulOp, hivmave::VFMulsOp>,
           FoldBroadcastInBinaryOp<hivmave::VFShrOp, hivmave::VFShrsOp>,
           FoldBroadcastInBinaryOp<hivmave::VFShlOp, hivmave::VFShlsOp>>(ctx);

  if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
    signalPassFailure();
  }
}

std::unique_ptr<Pass> hivmave::createReplaceWithVectorScalarPass(
    const ReplaceWithVectorScalarOptions &options) {
  return std::make_unique<ReplaceWithVectorScalarPass>(options);
}
