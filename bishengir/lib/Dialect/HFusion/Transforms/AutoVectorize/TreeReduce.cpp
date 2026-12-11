//===- TreeReduce.cpp - shape-specific tree reduction for AutoVectorizeV2
//-------------------===//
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

#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/TreeReduce.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::hfusion;

//===----------------------------------------------------------------------===//
// Shared analysis and fold schedule for the RA tree-reduce.
//===----------------------------------------------------------------------===//

static bool isSupportedRATreeElementType(Type type) {
  return type.isF32() || type.isF16() || type.isBF16();
}

std::optional<unsigned> hfusion::getRATreeReductionDim(linalg::LinalgOp op) {
  if (!op.hasPureTensorSemantics() || op.getNumDpsInits() != 1 ||
      op.getNumReductionLoops() != 1 || !op.getNumParallelLoops())
    return std::nullopt;
  SmallVector<unsigned> reductionDims;
  op.getReductionDims(reductionDims);
  unsigned reductionDim = reductionDims.front();
  if (reductionDim + 1 >= op.getNumLoops())
    return std::nullopt;

  OpOperand *init = op.getDpsInitOperand(0);
  auto type = dyn_cast<RankedTensorType>(init->get().getType());
  if (!type || !isSupportedRATreeElementType(type.getElementType()))
    return std::nullopt;
  auto parallelMap =
      AffineMap::getMultiDimIdentityMap(op.getNumLoops(), op.getContext())
          .dropResult(reductionDim);
  if (op.getMatchingIndexingMap(init) != parallelMap)
    return std::nullopt;
  return reductionDim;
}

// Recognize a plain input or a single widening cast from an input.
static BlockArgument getRAContributionInput(linalg::LinalgOp op,
                                            Value contribution) {
  if (!contribution)
    return {};
  if (auto ext = contribution.getDefiningOp<arith::ExtFOp>())
    contribution = ext.getIn();
  auto arg = dyn_cast<BlockArgument>(contribution);
  if (!arg || arg.getOwner() != op.getBlock() ||
      arg.getArgNumber() >= op.getNumDpsInputs() ||
      !isSupportedRATreeElementType(arg.getType()))
    return {};
  return arg;
}

// Match the single accumulator's addf combiner and return its other operand.
static Value matchRARowContribution(linalg::LinalgOp op) {
  if (!llvm::all_of(op.getBlock()->without_terminator(),
                    [](Operation &op) { return isMemoryEffectFree(&op); }))
    return {};
  auto accumulators = op.getRegionOutputArgs();
  if (accumulators.size() != 1)
    return {};
  SmallVector<Operation *, 1> combiners;
  Value contribution = matchReduction(accumulators, /*redPos=*/0, combiners);
  if (!contribution || combiners.size() != 1 ||
      !isa<arith::AddFOp>(combiners.front()) ||
      !isSupportedRATreeElementType(contribution.getType()))
    return {};
  return contribution;
}

std::optional<RARowComputation>
hfusion::analyzeRARowComputation(linalg::LinalgOp op) {
  Value contribution = matchRARowContribution(op);
  if (!contribution)
    return std::nullopt;
  if (auto arg = getRAContributionInput(op, contribution))
    return RARowComputation{arg, {arg}};
  return std::nullopt;
}

// Directly read identity-mapped tensor inputs.
static Value getDirectRAInput(linalg::LinalgOp op, BlockArgument arg) {
  if (!arg)
    return {};
  OpOperand *operand = op.getDpsInputOperand(arg.getArgNumber());
  if (!isa<RankedTensorType>(operand->get().getType()) ||
      !op.getMatchingIndexingMap(operand).isIdentity())
    return {};
  return operand->get();
}

Value hfusion::getReusableRAInput(linalg::LinalgOp op, BlockArgument arg) {
  if (!arg || arg.getArgNumber() != 0 || !arg.getType().isF32())
    return {};
  return getDirectRAInput(op, arg);
}

BlockArgument hfusion::getRARowDirectInput(linalg::LinalgOp op) {
  Value contribution = matchRARowContribution(op);
  if (!contribution)
    return {};
  return getRAContributionInput(op, contribution);
}

// Find a static reduction extent in the operands that index the row axis.
// The first input may be scalar, broadcast or indexed in a different order.
static std::optional<int64_t> getRAReductionExtent(linalg::LinalgOp op,
                                                   unsigned reductionDim) {
  AffineExpr row = getAffineDimExpr(reductionDim, op.getContext());
  std::optional<int64_t> extent;
  for (OpOperand *operand : op.getDpsInputOperands()) {
    Type type = operand->get().getType();
    auto map = op.getMatchingIndexingMap(operand);
    if (!map.isProjectedPermutation(/*allowZeroInResults=*/true) ||
        (isa<ShapedType>(type) && !isa<RankedTensorType>(type)))
      return std::nullopt;
    auto axis = map.getResultPosition(row);
    if (!axis)
      continue;
    int64_t size = op.getShape(operand)[*axis];
    if (ShapedType::isDynamic(size))
      continue;
    if (size <= 0 || (extent && *extent != size))
      return std::nullopt;
    extent = size;
  }
  return extent;
}

RAFoldPlan hfusion::computeRAFoldPlan(int64_t reductionSize) {
  assert(reductionSize > 0 && "fold schedule needs a positive extent");
  int64_t mainR = 1;
  while (mainR <= reductionSize / 2)
    mainR *= 2;
  RAFoldPlan plan;
  plan.mainR = mainR;
  plan.tailR = reductionSize - mainR;
  int64_t folds = llvm::Log2_64(static_cast<uint64_t>(mainR));
  plan.mainTimes = folds / 4;
  // ≡ 2^(folds%4): the same fold plan as the legacy computeReductionFoldPlan.
  plan.numLeaves = mainR >> (4 * plan.mainTimes);
  plan.needsWorkingTensor = plan.tailR > 0 || plan.mainTimes > 0;
  return plan;
}

// Pairs leaf i with leaf i + n/2 at every level; adjacent pairing would change
// the f32 result.
Value hfusion::buildStridedPairAddTree(RewriterBase &rewriter, Location loc,
                                       SmallVector<Value> leaves) {
  while (leaves.size() > 1) {
    int64_t half = static_cast<int64_t>(leaves.size()) / 2;
    SmallVector<Value> next;
    for (int64_t i = 0; i < half; ++i)
      next.push_back(
          rewriter.create<arith::AddFOp>(loc, leaves[i], leaves[i + half]));
    if (leaves.size() % 2)
      next.push_back(leaves.back());
    leaves = next;
  }
  return leaves.front();
}

// Reads `lanes` elements at `offsets` as a vector, under `mask`.
Value hfusion::emitMaskedRead(RewriterBase &rewriter, Location loc,
                              Value tensor, ValueRange offsets,
                              VectorType vecTy, Value pad, Value mask) {
  SmallVector<Value> offsetValues(offsets.begin(), offsets.end());
  auto maskOp = rewriter.create<vector::MaskOp>(
      loc, TypeRange{vecTy}, mask, static_cast<Operation *>(nullptr),
      [loc, tensor, offsetValues, vecTy, pad](OpBuilder &b, Operation *) {
        Value read =
            b.create<vector::TransferReadOp>(loc, vecTy, tensor, offsetValues,
                                             pad, ArrayRef<bool>{true})
                .getResult();
        b.create<vector::YieldOp>(loc, read);
      });
  return maskOp.getResult(0);
}

// Writes `vec` back at `offsets` under `mask`, yielding the updated tensor.
Value hfusion::emitMaskedWrite(RewriterBase &rewriter, Location loc, Value vec,
                               Value tensor, ValueRange offsets, Value mask) {
  SmallVector<Value> offsetValues(offsets.begin(), offsets.end());
  auto maskOp = rewriter.create<vector::MaskOp>(
      loc, TypeRange{tensor.getType()}, mask, static_cast<Operation *>(nullptr),
      [loc, vec, tensor, offsetValues](OpBuilder &b, Operation *) {
        Value written =
            b.create<vector::TransferWriteOp>(loc, vec, tensor, offsetValues,
                                              ArrayRef<bool>{true})
                .getResult();
        b.create<vector::YieldOp>(loc, written);
      });
  return maskOp.getResult(0);
}

void hfusion::setYield(RewriterBase &rewriter, scf::ForOp loop,
                       ValueRange operands) {
  cast<scf::YieldOp>(loop.getBody()->getTerminator())->setOperands(operands);
}

scf::ForOp hfusion::emitCarryLoop(RewriterBase &rewriter, Location loc,
                                  Value lb, Value ub, Value step,
                                  ValueRange inits) {
  return rewriter.create<scf::ForOp>(
      loc, lb, ub, step, inits,
      [&](OpBuilder &b, Location l, Value, ValueRange iterArgs) {
        b.create<scf::YieldOp>(l, iterArgs);
      });
}

//===----------------------------------------------------------------------===//
// Tree reduction on the tiled loop nest
//===----------------------------------------------------------------------===//

// Project the current row through this operand's own indexing map. A lane
// projection becomes a rank-one slice; an operand that omits the lane axis
// contributes a scalar to the row.
static std::pair<Value, AffineMap>
buildRowOperand(RewriterBase &rewriter, linalg::LinalgOp reduceOp,
                BlockArgument arg, ValueRange rowOffsets, Value width) {
  Location loc = reduceOp.getLoc();
  OpOperand *operand = reduceOp.getDpsInputOperand(arg.getArgNumber());
  Value input = operand->get();
  AffineMap scalar = AffineMap::get(1, 0, {}, rewriter.getContext());
  auto type = dyn_cast<RankedTensorType>(input.getType());
  if (!type)
    return {input, scalar};

  AffineMap map = reduceOp.getMatchingIndexingMap(operand);
  SmallVector<Value> offsets;
  for (AffineExpr expr : map.getResults()) {
    auto dim = dyn_cast<AffineDimExpr>(expr);
    // The lane offset is zero, which also indexes broadcast dimensions.
    offsets.push_back(dim ? rowOffsets[dim.getPosition()] : rowOffsets.back());
  }
  auto laneAxis =
      map.getResultPosition(rewriter.getAffineDimExpr(rowOffsets.size() - 1));
  if (!laneAxis)
    return {rewriter.create<tensor::ExtractOp>(loc, input, offsets), scalar};

  OpFoldResult one = rewriter.getIndexAttr(1);
  SmallVector<OpFoldResult> sizes(type.getRank(), one);
  SmallVector<OpFoldResult> strides(type.getRank(), one);
  sizes[*laneAxis] = getAsOpFoldResult(width);
  auto sliceOffsets = getAsOpFoldResult(offsets);
  auto sliceType = tensor::ExtractSliceOp::inferCanonicalRankReducedResultType(
      1, type, sliceOffsets, sizes, strides);
  Value slice = rewriter.create<tensor::ExtractSliceOp>(
      loc, sliceType, input, sliceOffsets, sizes, strides);
  return {slice, rewriter.getMultiDimIdentityMap(1)};
}

static Value buildParallelLeaf(RewriterBase &rewriter,
                               linalg::LinalgOp reduceOp,
                               const RARowComputation &computation,
                               ValueRange rowOffsets, Value width,
                               int64_t leafTileSize) {
  Location loc = reduceOp.getLoc();
  Type computeType = rewriter.getF32Type();
  SmallVector<Value> inputs;
  SmallVector<AffineMap> maps;
  for (BlockArgument arg : computation.inputs) {
    auto [row, map] =
        buildRowOperand(rewriter, reduceOp, arg, rowOffsets, width);
    inputs.push_back(row);
    maps.push_back(map);
  }
  maps.push_back(rewriter.getMultiDimIdentityMap(1));
  Value dest = rewriter.create<tensor::EmptyOp>(
      loc, ArrayRef<OpFoldResult>{getAsOpFoldResult(width)}, computeType);
  auto leaf = rewriter.create<linalg::GenericOp>(
      loc, TypeRange{dest.getType()}, inputs, ValueRange{dest}, maps,
      ArrayRef{utils::IteratorType::parallel},
      [&](OpBuilder &builder, Location bodyLoc, ValueRange args) {
        Value value = args.front();
        if (value.getType() != computeType)
          value = builder.create<arith::ExtFOp>(bodyLoc, computeType, value);
        builder.create<linalg::YieldOp>(bodyLoc, value);
      });
  leaf->setAttr(kRATreeLeafAttr,
                rewriter.getDenseI64ArrayAttr(ArrayRef<int64_t>{leafTileSize}));
  return leaf.getResult(0);
}

// Replaces an RA reduction that sits in the loop nest the plan layer tiled
// (outer parallel loops, and the innermost parallel dim split into
// vector-length column chunks) with a batched-RA tree, emitted as vector IR
// directly.  A vector lane holds a parallel (A) element, so folding rows is a
// vector-to-vector add and there is no horizontal reduction anywhere.
//
// The reduce op's operands are the tiled slices: every tiled dimension has
// static size 1 inside the innermost loop, the reduction axis keeps its full
// static extent, and the innermost (column) dimension holds the current
// chunk.  The tree therefore reads whole rows at constant offsets and merges
// into the accumulator slice under one mask per chunk.  The fold schedule
// mirrors computeRAFoldPlan; it defines the f32 association order of the
// tree.
LogicalResult hfusion::emitTreeReduceRA(RewriterBase &rewriter,
                                        linalg::LinalgOp reduceOp,
                                        unsigned vectorLength, bool inPlace) {
  Location loc = reduceOp.getLoc();
  auto dim = getRATreeReductionDim(reduceOp);
  if (!dim || vectorLength == 0)
    return failure();
  unsigned reductionDim = *dim;
  unsigned rank = reduceOp.getNumLoops();
  auto reductionExtent = getRAReductionExtent(reduceOp, reductionDim);
  auto computation = analyzeRARowComputation(reduceOp);
  if (!reductionExtent || !computation)
    return failure();
  BlockArgument sourceArg = computation->directInput;
  int64_t R = *reductionExtent;

  Value acc = reduceOp.getDpsInits().front();
  auto accTy = cast<RankedTensorType>(acc.getType());
  Type accElemTy = accTy.getElementType();
  Value input = getDirectRAInput(reduceOp, sourceArg);
  Type computeTy = rewriter.getF32Type();
  Type inElemTy = input ? sourceArg.getType() : computeTy;
  Value reusableInput =
      inPlace ? getReusableRAInput(reduceOp, sourceArg) : Value{};
  inPlace = static_cast<bool>(reusableInput);

  // Only the lane dimension of the parallel tile may hold multiple elements.
  for (unsigned d = 0; d + 1 < rank; ++d) {
    if (d == reductionDim)
      continue;
    int64_t extent = accTy.getDimSize(d - (d > reductionDim));
    if (extent != 1)
      return reduceOp.emitOpError()
             << "tree_reduce_ra expects a tiled slice of extent 1 in every "
                "non-reduction, non-innermost dimension, but dim "
             << d << " is "
             << (ShapedType::isDynamic(extent) ? "dynamic"
                                               : std::to_string(extent));
  }

  // vectorLength arrives in input elements (the plan's column chunk width);
  // no element-size division here.  Cap it at the static column extent of the
  // tiled slice: a narrow row must be folded with its own width, because a
  // wider vector would read across row boundaries and rely on the mask alone.
  int64_t laneWidth = static_cast<int64_t>(vectorLength);
  if (input) {
    if (auto inputType = dyn_cast<RankedTensorType>(input.getType())) {
      int64_t inner = inputType.getDimSize(inputType.getRank() - 1);
      if (!ShapedType::isDynamic(inner) && inner > 0)
        laneWidth = std::min<int64_t>(laneWidth, inner);
    }
  }
  const int64_t VL = laneWidth;
  RAFoldPlan fold = computeRAFoldPlan(R);

  bool stagesMaterialized = false;
  auto inputSlice = reusableInput
                        ? reusableInput.getDefiningOp<tensor::ExtractSliceOp>()
                        : tensor::ExtractSliceOp{};
  auto columnLoop = dyn_cast<scf::ForOp>(reduceOp->getParentOp());
  if (inPlace && fold.needsWorkingTensor && inputSlice && columnLoop &&
      inputSlice->getParentOp() == columnLoop && inElemTy == computeTy) {
    SmallVector<OpFoldResult> offsets = inputSlice.getMixedOffsets();
    // Staging uses source coordinates with the tiled input's axis numbers.
    bool canSeparate =
        inputSlice.getSourceType().getRank() == rank &&
        llvm::all_of(inputSlice.getStaticStrides(),
                     [](int64_t stride) { return stride == 1; }) &&
        offsets.back().dyn_cast<Value>() == columnLoop.getInductionVar();
    auto isDefinedOutsideColumns = [&](Value value) {
      Operation *parent = value.getParentBlock()->getParentOp();
      return parent != columnLoop && !columnLoop->isAncestor(parent);
    };
    for (unsigned d = 0; d + 1 < rank; ++d) {
      if (auto offset = offsets[d].dyn_cast<Value>())
        canSeparate &= isDefinedOutsideColumns(offset);
    }
    Value source = inputSlice.getSource();
    canSeparate &= isDefinedOutsideColumns(source);
    if (canSeparate) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(columnLoop);
      Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      auto wrapper = emitCarryLoop(rewriter, loc, zero, one, one,
                                   columnLoop.getInitArgs());
      wrapper->setAttr("hfusion.ra_stage_wrapper", rewriter.getUnitAttr());
      for (auto [oldResult, newResult] :
           llvm::zip(columnLoop.getResults(), wrapper.getResults()))
        oldResult.replaceAllUsesWith(newResult);
      columnLoop.getInitArgsMutable().assign(wrapper.getRegionIterArgs());
      SmallVector<StringAttr> labels;
      for (NamedAttribute attr : columnLoop->getAttrs()) {
        if (attr.getName().getValue().starts_with("outlined-loop-target")) {
          wrapper->setAttr(attr.getName(), attr.getValue());
          labels.push_back(attr.getName());
        }
      }
      for (StringAttr label : labels)
        columnLoop->removeAttr(label);
      columnLoop->moveBefore(wrapper.getBody()->getTerminator());
      setYield(rewriter, wrapper, columnLoop.getResults());
      rewriter.setInsertionPoint(columnLoop);
      Value pad = rewriter.create<arith::ConstantOp>(
          loc, rewriter.getZeroAttr(computeTy));
      auto vectorTy = VectorType::get({VL}, computeTy);
      auto predicateTy = VectorType::get({VL}, rewriter.getI1Type());
      SmallVector<Value> baseOffsets;
      for (OpFoldResult offset : ArrayRef<OpFoldResult>(offsets).drop_back())
        baseOffsets.push_back(
            getValueOrCreateConstantIndexOp(rewriter, loc, offset));
      Value working = source;
      auto emitStage = [&](int64_t rows, int64_t stride, bool tail) {
        auto columns = emitCarryLoop(rewriter, loc, columnLoop.getLowerBound(),
                                     columnLoop.getUpperBound(),
                                     columnLoop.getStep(), ValueRange{working});
        // The stage loop carries the tree and the masks bound to its
        // induction variable.  Tag it so a later function-wide
        // eliminate-single-iteration run cannot erase the (often single-trip)
        // column loop and constant-fold the mask: a constant mask over a
        // narrow column is the shape that reads past the row.
        columns->setAttr("hfusion.ra_staged_loop", rewriter.getUnitAttr());
        {
          OpBuilder::InsertionGuard columnGuard(rewriter);
          rewriter.setInsertionPointToStart(columns.getBody());
          Value col = columns.getInductionVar();
          AffineExpr column = rewriter.getAffineDimExpr(0);
          AffineExpr upper = rewriter.getAffineSymbolExpr(0);
          auto extentMap = AffineMap::get(
              1, 1, {rewriter.getAffineConstantExpr(VL), upper - column},
              rewriter.getContext());
          Value valid = rewriter.create<affine::AffineMinOp>(
              loc, extentMap, ValueRange{col, columnLoop.getUpperBound()});
          Value mask =
              rewriter.create<vector::CreateMaskOp>(loc, predicateTy, valid);
          Value limit = rewriter.create<arith::ConstantIndexOp>(loc, rows);
          auto rowLoop =
              emitCarryLoop(rewriter, loc, zero, limit, one,
                            ValueRange{columns.getRegionIterArgs()[0]});
          {
            OpBuilder::InsertionGuard rowGuard(rewriter);
            rewriter.setInsertionPointToStart(rowLoop.getBody());
            Value row = rowLoop.getInductionVar();
            Value buffer = rowLoop.getRegionIterArgs()[0];
            auto rowOffsets = [&](Value index) {
              SmallVector<Value> result = baseOffsets;
              result[reductionDim] = rewriter.create<arith::AddIOp>(
                  loc, result[reductionDim], index);
              result.push_back(col);
              return result;
            };
            SmallVector<Value> leaves;
            for (int64_t k = 0; k < (tail ? 2 : 16); ++k) {
              Value index = row;
              if (k) {
                Value delta =
                    rewriter.create<arith::ConstantIndexOp>(loc, k * stride);
                index = rewriter.create<arith::AddIOp>(loc, row, delta);
              }
              Value leaf =
                  emitMaskedRead(rewriter, loc, buffer, rowOffsets(index),
                                 vectorTy, pad, mask);
              leaves.push_back(leaf);
            }
            Value sum = buildStridedPairAddTree(rewriter, loc, leaves);
            Value next = emitMaskedWrite(rewriter, loc, sum, buffer,
                                         rowOffsets(row), mask);
            setYield(rewriter, rowLoop, next);
          }
          setYield(rewriter, columns, rowLoop.getResult(0));
        }
        working = columns.getResult(0);
      };
      if (fold.tailR)
        emitStage(fold.tailR, fold.mainR, true);
      int64_t current = fold.mainR;
      for (int64_t stage = 0; stage < fold.mainTimes; ++stage) {
        current /= 16;
        emitStage(current, current, false);
      }
      rewriter.modifyOpInPlace(
          inputSlice, [&] { inputSlice.getSourceMutable().assign(working); });
      stagesMaterialized = true;
    }
  }

  rewriter.setInsertionPoint(reduceOp);

  auto constIdx = [&](int64_t v) -> Value {
    return rewriter.create<arith::ConstantIndexOp>(loc, v);
  };
  Value c0 = constIdx(0);
  Value c1 = constIdx(1);
  Value cVL = constIdx(VL);
  // Narrow zero for the masked narrow reads, f32 zero for the f32 working
  // tensor reads.  For an f32 candidate both are the same value.
  Value inZero =
      rewriter.create<arith::ConstantOp>(loc, rewriter.getZeroAttr(inElemTy));
  Value accZero =
      rewriter.create<arith::ConstantOp>(loc, rewriter.getZeroAttr(accElemTy));
  Value computeZero =
      rewriter.create<arith::ConstantOp>(loc, rewriter.getZeroAttr(computeTy));
  auto vecInTy = VectorType::get({VL}, inElemTy);
  auto vecAccTy = VectorType::get({VL}, accElemTy);
  auto vecTy = VectorType::get({VL}, computeTy);
  auto maskTy = VectorType::get({VL}, rewriter.getI1Type());
  auto upcastToCompute = [&](Value vec, Type fromTy) -> Value {
    if (fromTy == computeTy)
      return vec;
    return rewriter.create<arith::ExtFOp>(loc, vecTy, vec);
  };

  // The column chunk extent: the innermost dimension of the tiled slice.  It
  // is dynamic for a partial final chunk; tensor.dim folds for static ones.
  Value chunkExtent = rewriter.create<tensor::DimOp>(
      loc, input ? input : acc, input ? rank - 1 : accTy.getRank() - 1);
  Value valid = rewriter.create<arith::MinSIOp>(loc, cVL, chunkExtent);
  Value mask = rewriter.create<vector::CreateMaskOp>(loc, maskTy, valid);

  // Offsets of a reduction-axis row in the tiled slices: tiled dimensions sit
  // at offset 0 (their slice size is the tile size) and only the reduction
  // axis moves.
  auto inputOffsets = [&](Value row) -> SmallVector<Value> {
    SmallVector<Value> offsets(rank, c0);
    offsets[reductionDim] = row;
    return offsets;
  };
  auto readInputRow = [&](Value row) -> Value {
    auto offsets = inputOffsets(row);
    if (input) {
      Value narrow =
          emitMaskedRead(rewriter, loc, input, offsets, vecInTy, inZero, mask);
      return upcastToCompute(narrow, inElemTy);
    }
    Value leaf =
        buildParallelLeaf(rewriter, reduceOp, *computation, offsets, valid, VL);
    return emitMaskedRead(rewriter, loc, leaf, ValueRange{c0}, vecTy,
                          computeZero, mask);
  };
  auto writeWorkingRow = [&](Value tensor, Value row, Value vec) -> Value {
    return emitMaskedWrite(rewriter, loc, vec, tensor,
                           SmallVector<Value>{row, c0}, mask);
  };
  auto readWorkingRow = [&](Value tensor, Value row) -> Value {
    return emitMaskedRead(rewriter, loc, tensor, SmallVector<Value>{row, c0},
                          vecTy, computeZero, mask);
  };

  Value working = reusableInput;
  if (!inPlace && fold.needsWorkingTensor) {
    int64_t workingRows = fold.tailR > 0 ? fold.mainR : fold.mainR / 16;
    working = rewriter.create<tensor::EmptyOp>(
        loc, ArrayRef<int64_t>{workingRows, VL}, computeTy);
  }

  // Row reads of the reused input buffer (the in-place route only, whose
  // rows are f32 like the tree's vectors by construction).
  auto readReusableRow = [&](Value tensor, Value row) -> Value {
    return emitMaskedRead(rewriter, loc, tensor, inputOffsets(row), vecTy,
                          computeZero, mask);
  };

  if (fold.tailR > 0 && !stagesMaterialized) {
    scf::ForOp tailLoop = emitCarryLoop(rewriter, loc, c0, constIdx(fold.tailR),
                                        c1, ValueRange{working});
    {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(tailLoop.getBody());
      Value buf = tailLoop.getRegionIterArgs()[0];
      Value row = tailLoop.getInductionVar();
      Value head = readInputRow(row);
      Value tail = readInputRow(
          rewriter.create<arith::AddIOp>(loc, row, constIdx(fold.mainR)));
      Value sum = rewriter.create<arith::AddFOp>(loc, head, tail);
      if (inPlace)
        setYield(
            rewriter, tailLoop,
            emitMaskedWrite(rewriter, loc, sum, buf, inputOffsets(row), mask));
      else
        setYield(rewriter, tailLoop, writeWorkingRow(buf, row, sum));
    }
    working = tailLoop.getResult(0);
  }

  int64_t currentR = fold.mainR;
  for (int64_t stage = 0; !stagesMaterialized && stage < fold.mainTimes;
       ++stage) {
    int64_t nextR = currentR / 16;
    auto emitFoldRows = [&](Value initial, Value lower, Value upper,
                            int64_t numFoldedLeaves) -> Value {
      scf::ForOp foldLoop =
          emitCarryLoop(rewriter, loc, lower, upper, c1, ValueRange{initial});
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(foldLoop.getBody());
      Value buf = foldLoop.getRegionIterArgs()[0];
      Value row = foldLoop.getInductionVar();
      SmallVector<Value> leaves;
      for (int64_t k = 0; k < 16; ++k) {
        Value src =
            k == 0
                ? row
                : rewriter.create<arith::AddIOp>(loc, row, constIdx(k * nextR));
        leaves.push_back(inPlace               ? readReusableRow(buf, src)
                         : k < numFoldedLeaves ? readWorkingRow(buf, src)
                                               : readInputRow(src));
      }
      Value tree = buildStridedPairAddTree(rewriter, loc, leaves);
      if (inPlace)
        setYield(
            rewriter, foldLoop,
            emitMaskedWrite(rewriter, loc, tree, buf, inputOffsets(row), mask));
      else
        setYield(rewriter, foldLoop, writeWorkingRow(buf, row, tree));
      return foldLoop.getResult(0);
    };

    // For src = row + k * nextR, the first stage reads scratch iff
    // src < tailR. Split the row range at tailR % nextR so the source of
    // each leaf is fixed throughout a loop.
    int64_t numFoldedLeaves = 16;
    Value lower = c0;
    if (!inPlace && stage == 0) {
      numFoldedLeaves = fold.tailR / nextR;
      if (int64_t splitRow = fold.tailR % nextR; splitRow > 0) {
        lower = constIdx(splitRow);
        working = emitFoldRows(working, c0, lower, numFoldedLeaves + 1);
      }
    }
    working = emitFoldRows(working, lower, constIdx(nextR), numFoldedLeaves);
    currentR = nextR;
  }

  SmallVector<Value> leaves;
  for (int64_t leaf = 0; leaf < fold.numLeaves; ++leaf) {
    Value leafRow = constIdx(leaf);
    if (inPlace)
      leaves.push_back(readReusableRow(working, leafRow));
    else if (fold.needsWorkingTensor &&
             (fold.mainTimes > 0 || leaf < fold.tailR))
      leaves.push_back(readWorkingRow(working, leafRow));
    else
      leaves.push_back(readInputRow(leafRow));
  }
  Value reduced = buildStridedPairAddTree(rewriter, loc, leaves);

  // Merge into the accumulator slice: masked read, add, masked write.  The
  // slice has the reduce's result type, so the merged tensor replaces the
  // reduce op directly and the tiling's insert_slice chain stays intact.
  SmallVector<Value> accOffsets(accTy.getRank(), c0);
  Value oldAccNarrow =
      emitMaskedRead(rewriter, loc, acc, accOffsets, vecAccTy, accZero, mask);
  Value oldAcc = upcastToCompute(oldAccNarrow, accElemTy);
  Value merged = rewriter.create<arith::AddFOp>(loc, reduced, oldAcc);
  Value accNext;
  if (accElemTy == computeTy) {
    accNext = emitMaskedWrite(rewriter, loc, merged, acc, accOffsets, mask);
  } else {
    Value truncated = rewriter.create<arith::TruncFOp>(loc, vecAccTy, merged);
    accNext = emitMaskedWrite(rewriter, loc, truncated, acc, accOffsets, mask);
  }

  rewriter.replaceOp(reduceOp, accNext);
  return success();
}
