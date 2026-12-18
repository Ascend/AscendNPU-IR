//===- Reduction.cpp - HFusion to HIVM dialect conversion for reduction ---===//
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

#include "bishengir/Conversion/HFusionToHIVM/HFusionToHIVM.h"
#include "bishengir/Conversion/HFusionToHIVM/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "bishengir/Transforms/regbase/Normalize/Utils/ReductionTemplateHelpers.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"

using namespace mlir;

static BoolAttr getReduceTieBreakLeftAttr(Operation *op) {
  if (auto reduceWithIndexOp = dyn_cast<hfusion::ReduceWithIndexOp>(op)) {
    // hfusion.reduce_with_index has to have 'tie_break_left' attr
    return reduceWithIndexOp.getTieBreakLeftAttr();
  }
  // set default value for backward complatibility
  return {};
}

static BoolAttr getReduceUnsignedSourceAttr(Operation *op) {
  auto *ctx = op->getContext();
  if (auto reduceWithIndexOp = dyn_cast<hfusion::ReduceWithIndexOp>(op)) {
    // hfusion.reduce_with_index has to have 'unsigned_src' attr
    return reduceWithIndexOp.getUnsignedSrcAttr();
  }
  if (auto reduceOp = dyn_cast<linalg::ReduceOp>(op)) {
    Block &body = reduceOp.getCombiner().front();
    auto yieldOp = dyn_cast<linalg::YieldOp>(body.getTerminator());
    if (!yieldOp || yieldOp.getValues().size() != 1)
      return BoolAttr::get(ctx, false);

    Operation *bodyOp = yieldOp.getValues()[0].getDefiningOp();
    if (!bodyOp)
      return BoolAttr::get(ctx, false);

    Type elemType = getElementTypeOrSelf(reduceOp.getInputs()[0].getType());
    if (elemType.isInteger() &&
        (isa<arith::MaxUIOp>(bodyOp) || isa<arith::MinUIOp>(bodyOp)))
      return BoolAttr::get(ctx, true);
  }
  // set default value for backward complatibility
  return BoolAttr::get(ctx, false);
}

[[maybe_unused]] static hivm::ReduceOperation
getReduceWithIndexKind(hfusion::ReduceWithIndexOp reduceOp) {
  auto reduceKind = reduceOp.getReduceKindAttr().getReduceWithIndexKind();
  if (reduceKind == hfusion::ReduceWithIndexKind::MAX) {
    return hivm::ReduceOperation::max_with_index;
  } else if (reduceKind == hfusion::ReduceWithIndexKind::MIN) {
    return hivm::ReduceOperation::min_with_index;
  } else {
    reduceOp.emitOpError("unsupported reduce with index operation: ");
    return hivm::ReduceOperation::none;
  }
}

static hivm::ReduceOperation
getReduceWithIndexOpAttr(hfusion::ReduceWithIndexOp reduceOp) {
  auto reduceKind = reduceOp.getReduceKindAttr().getReduceWithIndexKind();
  auto tieBreakLeft = reduceOp.getTieBreakLeftAttr().getValue();
  if (reduceKind == hfusion::ReduceWithIndexKind::MAX) {
    return tieBreakLeft ? hivm::ReduceOperation::max_with_index_left
                        : hivm::ReduceOperation::max_with_index_right;
  } else if (reduceKind == hfusion::ReduceWithIndexKind::MIN) {
    return tieBreakLeft ? hivm::ReduceOperation::min_with_index_left
                        : hivm::ReduceOperation::min_with_index_right;
  } else {
    reduceOp.emitOpError("unsupported reduce with index operation: ");
    llvm::report_fatal_error("Not implemented");
  }
}

static hivm::ReduceOpAttr getReduceOpAttr(Operation *op,
                                          bool supportsUnsigned) {
  hivm::ReduceOperation kind;
  auto *ctx = op->getContext();

  if (auto reduceOp = dyn_cast<hfusion::ReduceWithIndexOp>(op)) {
    kind = getReduceWithIndexOpAttr(reduceOp);
  } else if (auto reduceOp = dyn_cast<linalg::ReduceOp>(op)) {
    Block &body = reduceOp.getCombiner().front();
    auto yieldOp = dyn_cast<linalg::YieldOp>(body.getTerminator());
    auto bodyOp = yieldOp.getValues()[0].getDefiningOp();
    Type srcType = reduceOp.getInputs()[0].getType();
    Type elemType = getElementTypeOrSelf(srcType);

    if (isa<arith::AddFOp>(bodyOp) || isa<arith::AddIOp>(bodyOp)) {
      kind = hivm::ReduceOperation::sum;
    } else if (isa<arith::XOrIOp>(bodyOp)) {
      kind = hivm::ReduceOperation::xori;
    } else if (isa<arith::OrIOp>(bodyOp) && elemType.isInteger(1)) {
      kind = hivm::ReduceOperation::any;
    } else if (isa<arith::AndIOp>(bodyOp) && elemType.isInteger(1)) {
      kind = hivm::ReduceOperation::all;
    } else if (isa<arith::OrIOp>(bodyOp)) {
      assert(!elemType.isInteger(1) && "reduce_or unsupport bool");
      kind = hivm::ReduceOperation::ori;
    } else if (isa<arith::AndIOp>(bodyOp)) {
      assert(!elemType.isInteger(1) && "reduce_and unsupport bool");
      kind = hivm::ReduceOperation::andi;
    } else if (isa<arith::MulFOp>(bodyOp) || isa<arith::MulIOp>(bodyOp)) {
      kind = hivm::ReduceOperation::prod;
    } else if (isa<arith::MaximumFOp>(bodyOp) || isa<arith::MaxSIOp>(bodyOp) ||
               isa<arith::MaxNumFOp>(bodyOp) ||
               (supportsUnsigned && isa<arith::MaxUIOp>(bodyOp))) {
      kind = hivm::ReduceOperation::max;
    } else if (isa<arith::MinimumFOp>(bodyOp) || isa<arith::MinSIOp>(bodyOp) ||
               isa<arith::MinNumFOp>(bodyOp) ||
               (supportsUnsigned && isa<arith::MinUIOp>(bodyOp))) {
      kind = hivm::ReduceOperation::min;
    } else {
      reduceOp.emitOpError("unsupported reduce operation: ");
      llvm::report_fatal_error("Not implemented");
    }
  } else {
    op->emitOpError("unsupported reduce operation: ");
    llvm::report_fatal_error("Not implemented");
  }

  return hivm::ReduceOpAttr::get(ctx, kind);
}

namespace {

//===----------------------------------------------------------------------===//
// Linalg/HFusion Reduce-like Op To HIVM Reduce Op
//===----------------------------------------------------------------------===//

// HIVM value reductions start from their operation's identity. A scalar
// linalg.reduce can instead start from any value supplied by its caller.
static Operation *getScalarI64Extremum(linalg::ReduceOp op, bool isRegBased) {
  if (!isRegBased || !op.hasPureTensorSemantics() || op.getNumResults() != 1)
    return nullptr;
  auto type = cast<RankedTensorType>(op.getResult(0).getType());
  if (type.getRank() != 0 || !type.getElementType().isInteger(64))
    return nullptr;
  Block &body = op.getCombiner().front();
  if (body.getNumArguments() != 2 || !body.getArgument(0).hasOneUse() ||
      !body.getArgument(1).hasOneUse() ||
      !llvm::hasSingleElement(body.without_terminator()))
    return nullptr;
  Operation *combiner = &body.front();
  if (!isa<arith::MinSIOp, arith::MinUIOp, arith::MaxSIOp, arith::MaxUIOp>(
          combiner) ||
      body.getTerminator()->getOperand(0) != combiner->getResult(0))
    return nullptr;
  return combiner;
}

static Value combineScalarInit(PatternRewriter &rewriter, Location loc,
                               Value reduced, Value init, Operation *combiner) {
  Value seed;
  if (auto fill = init.getDefiningOp<linalg::FillOp>())
    seed = fill.getInputs().front();
  else if (auto brc = init.getDefiningOp<hivm::VBrcOp>();
           brc && brc.getSrc().getType().isInteger(64))
    seed = brc.getSrc();
  else
    seed = rewriter.createOrFold<tensor::ExtractOp>(loc, init, ValueRange{});
  APInt constant;
  if (matchPattern(seed, m_ConstantInt(&constant))) {
    const APInt &identity =
        cast<IntegerAttr>(*arith::getNeutralElement(combiner)).getValue();
    if (constant == identity)
      return reduced;
    // The opposite integer extremum absorbs every input.
    if (constant == ~identity)
      return init;
  }
  Value element =
      rewriter.createOrFold<tensor::ExtractOp>(loc, reduced, ValueRange{});
  IRMapping values;
  values.map(combiner->getBlock()->getArguments(), ValueRange{element, seed});
  Value combined = rewriter.clone(*combiner, values)->getResult(0);
  return rewriter.create<tensor::FromElementsOp>(loc, init.getType(), combined);
}

template <typename ReduceOpTy>
struct LinalgToHIVMReduceLikeOp : public HFusionToHIVMPattern<ReduceOpTy> {
  using HFusionToHIVMPattern<ReduceOpTy>::HFusionToHIVMPattern;

  LogicalResult matchAndRewrite(ReduceOpTy reduceOp,
                                PatternRewriter &rewriter) const override {
    auto reduceOpInputs = reduceOp.getInputs();
    auto reduceOpInits = reduceOp.getInits();

#ifndef NDEBUG
    size_t inputLimit = 1;
    if constexpr (std::is_same<ReduceOpTy, hfusion::ReduceWithIndexOp>::value) {
      inputLimit++;
    }
    if (reduceOpInputs.size() > inputLimit)
      llvm::report_fatal_error("unsupport variadic reduce");
#endif

    Operation *scalarExtremum = nullptr;
    if constexpr (std::is_same_v<ReduceOpTy, linalg::ReduceOp>) {
      scalarExtremum = getScalarI64Extremum(reduceOp, this->config.isRegBased);
      if (scalarExtremum &&
          llvm::is_contained(
              cast<ShapedType>(reduceOpInputs[0].getType()).getShape(), 0)) {
        rewriter.replaceOp(reduceOp, reduceOpInits[0]);
        return success();
      }
    }
    const bool hasPureTensor = reduceOp.hasPureTensorSemantics();

    SmallVector<Value> expandShapeOps;
    SmallVector<Type> resTypeVec;
    /// Here we only use the first input as the anchor type because:
    ///   1) we're guaranteed that all inputs have the same shape
    ///   2) for reduce with index op, we support two modes (with and without
    ///      the index input), so the number of inits and inputs might be
    ///      different
    auto targetExpandShapeType = cast<ShapedType>(reduceOpInputs[0].getType());
    for (size_t i = 0; i < reduceOpInits.size(); i++) {
      Value expandShapeOp = hfusion_conversion_utils::createExpandShapeOp(
          reduceOp, rewriter, reduceOpInits[i], targetExpandShapeType);
      expandShapeOps.push_back(expandShapeOp);
      if (hasPureTensor) {
        auto expandShOp =
            expandShapeOps[i].getDefiningOp<tensor::ExpandShapeOp>();
        resTypeVec.emplace_back(expandShOp.getType());
      }
    }

    // Memory-based reductions consume supplied indices directly. Register-based
    // reductions generate positional indices (and carry signedness and
    // tie-breaking), then map authoritative caller indices via vgather below.
    Value indices = (reduceOpInputs.size() > 1) ? reduceOpInputs[1] : Value{};
    BoolAttr unsignedSrc, tieBreakLeft;
    if (this->config.isRegBased) {
      unsignedSrc = getReduceUnsignedSourceAttr(reduceOp);
      tieBreakLeft = getReduceTieBreakLeftAttr(reduceOp);
    }
    auto hivmOp = rewriter.create<hivm::VReduceOp>(
        reduceOp.getLoc(), TypeRange(resTypeVec), reduceOpInputs[0],
        ValueRange(expandShapeOps), /*temp_buffer=*/Value{},
        getReduceOpAttr(reduceOp, this->config.isRegBased), unsignedSrc,
        tieBreakLeft, reduceOp.getDimensionsAttr(),
        this->config.isRegBased ? Value{} : indices);

    // The hivm reduce only synthesizes the position of the winning element.
    // A positional index operand is redundant with it, so nothing is needed.
    // Any other operand carries the indices the caller expects (they may differ
    // from the position, e.g. a global index accumulated over a split reduction
    // axis), so map the synthesized position back through it with a gather. On
    // membase this mapping is done by the `_with_specified_index` device
    // templates instead (the operand is passed to the vreduce above).
    Value gatheredIndex;
    bool indexIsPosition =
        reduceOp->hasAttr(hfusion::kIndexOperandIsPositionAttr) ||
        (indices && hfusion::isPositionalIndexOperand(
                        indices, reduceOp.getDimensions().front()));
    if (this->config.isRegBased && indices && !hasPureTensor &&
        !indexIsPosition) {
      // The index mapping is only implemented for tensor semantics; silently
      // keeping the synthesized position for buffer semantics would return a
      // wrong index.
      reduceOp.emitOpError("authoritative index operand of a buffer-semantics "
                           "reduce-with-index is not supported on this target");
      return failure();
    }
    if (this->config.isRegBased && indices && hasPureTensor &&
        !indexIsPosition) {
      Value positionIndex = hivmOp.getResult()[1];
      Value gatherInit =
          utils::createEmptyOp(rewriter, reduceOp.getLoc(), positionIndex);
      auto gatherOp = rewriter.create<hivm::VGatherOp>(
          reduceOp.getLoc(), TypeRange{positionIndex.getType()}, indices,
          positionIndex, gatherInit, reduceOp.getDimensions().front());
      gatherOp->setAttr(
          hivm::VFModeAttr::name,
          hivm::VFModeAttr::get(reduceOp.getContext(), hivm::VFMode::SIMT));
      gatheredIndex = gatherOp->getResult(0);
    }

    if (this->config.isRegBased && isReductionInitAlreadyNormalized(*reduceOp))
      markReductionInitNormalized(*hivmOp);

    Value firstCollapseSrc =
        hasPureTensor ? hivmOp.getResult()[0] : hivmOp.getDstValue();
    int64_t outRank = cast<ShapedType>(reduceOpInits[0].getType()).getRank();
    if (outRank != 0) {
      // This is not a rank-0 case. Thus turn to the normal case.
      outRank = cast<ShapedType>(firstCollapseSrc.getType()).getRank();
    }
    auto reassociation =
        reshape_utils::getReAssociation(reduceOp.getDimensions(), outRank);

    SmallVector<Value> collapseShapeOps;
    for (size_t i = 0; i < reduceOpInits.size(); i++) {
      Value collapseSrc =
          hasPureTensor ? hivmOp.getResult()[i] : hivmOp.getDst()[i];
      if (i == 1 && gatheredIndex)
        collapseSrc = gatheredIndex;
      collapseShapeOps.push_back(
          hfusion_conversion_utils::createCollapseShapeOp(
              rewriter, reduceOp.getLoc(), collapseSrc,
              reduceOpInits[i].getType(), reassociation, hasPureTensor));
    }

    if (hasPureTensor) {
      if (scalarExtremum)
        collapseShapeOps[0] =
            combineScalarInit(rewriter, reduceOp.getLoc(), collapseShapeOps[0],
                              reduceOpInits[0], scalarExtremum);
      rewriter.replaceOp(reduceOp, ArrayRef<Value>{collapseShapeOps});
    } else {
      rewriter.eraseOp(reduceOp);
    }
    return success();
  }
};

} // namespace

void mlir::populateReductionPatternsAndLegality(
    RewritePatternSet &patterns, ConversionTarget &target,
    const HFusionToHIVMLoweringConfig &config) {
  MLIRContext *context = patterns.getContext();
  target.addIllegalOp<linalg::ReduceOp, hfusion::ReduceWithIndexOp>();
  patterns.add<LinalgToHIVMReduceLikeOp<linalg::ReduceOp>,
               LinalgToHIVMReduceLikeOp<hfusion::ReduceWithIndexOp>>(context,
                                                                     config);
}
