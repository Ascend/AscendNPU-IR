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

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;
using namespace mlir::hfusion;

//===----------------------------------------------------------------------===//
// Shared fold-schedule helpers for the RA tree-reduce.
//===----------------------------------------------------------------------===//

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
  Value input = reduceOp.getDpsInputs()[0];
  Value acc = reduceOp.getDpsInits()[0];
  auto inputTy = cast<RankedTensorType>(input.getType());
  auto accTy = cast<RankedTensorType>(acc.getType());
  // The tree always computes in f32; narrow candidates (f16/bf16)
  // read narrow slices and upcast (extf) each masked row into f32 vectors.
  // The pad of every masked narrow
  // read is the narrow element zero, so upcast masked-off lanes are exact
  // 0.0 and cannot inject NaN/Inf into the sum.  Input and accumulator
  // element types are handled independently: the high-precision flow runs a
  // narrow input into an f32 accumulator (extf lives in the reduce body), so
  // the merge reads/writes the accumulator in its own element type.
  Type inElemTy = inputTy.getElementType();
  Type accElemTy = accTy.getElementType();
  Type computeTy = (inElemTy.isF32() && accElemTy.isF32())
                       ? inElemTy
                       : rewriter.getF32Type();

  SmallVector<unsigned> reductionDims;
  reduceOp.getReductionDims(reductionDims);
  if (reductionDims.size() != 1 || accTy.getRank() + 1 != inputTy.getRank())
    return failure();
  unsigned reductionDim = reductionDims.front();
  unsigned rank = inputTy.getRank();
  // The plan never tiles the reduction axis, so its extent stays static.
  if (inputTy.isDynamicDim(reductionDim))
    return failure();
  int64_t R = inputTy.getDimSize(reductionDim);
  // Tree contract: the row offsets pin every non-reduction, non-innermost
  // dimension at 0 and read the whole tile extent there, so the tree folds
  // only the reduction axis.  A tiled slice wider than 1 in those dimensions
  // (the vsstb multi-axis tile path can produce one) would make the tree
  // silently fold just row 0 of a multi-row tile — reject it with a
  // definite failure instead of computing a wrong sum.
  for (unsigned d = 0; d < rank; ++d) {
    if (d == reductionDim || d == rank - 1)
      continue;
    if (inputTy.isDynamicDim(d) || inputTy.getDimSize(d) != 1) {
      return reduceOp.emitOpError()
             << "tree_reduce_ra expects a tiled slice of extent 1 in every "
                "non-reduction, non-innermost dimension, but dim "
             << d << " is "
             << (inputTy.isDynamicDim(d)
                     ? StringRef("dynamic")
                     : StringRef(std::to_string(inputTy.getDimSize(d))));
    }
  }

  // vectorLength arrives in input elements (the plan's column chunk width);
  // no element-size division here.
  const int64_t VL = vectorLength;
  // The in-place route folds f32 partials back into the input rows, so it
  // needs those rows to hold f32 values.  The plan already restricts the
  // flag to f32 inputs; ignore a request made against a narrow (f16/bf16)
  // input instead of emitting f32 transfers on a narrow tensor, and keep the
  // buffered route (same sums, separate working tensor).
  if (inPlace && inElemTy != computeTy)
    inPlace = false;
  RAFoldPlan fold = computeRAFoldPlan(R);

  bool stagesMaterialized = false;
  auto inputSlice = input.getDefiningOp<tensor::ExtractSliceOp>();
  auto columnLoop = dyn_cast<scf::ForOp>(reduceOp->getParentOp());
  if (inPlace && fold.needsWorkingTensor && inputSlice && columnLoop &&
      inputSlice->getParentOp() == columnLoop && inElemTy == computeTy) {
    SmallVector<OpFoldResult> offsets = inputSlice.getMixedOffsets();
    bool canSeparate =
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
  Value chunkExtent = rewriter.create<tensor::DimOp>(loc, input, rank - 1);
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
    Value narrow = emitMaskedRead(rewriter, loc, input, inputOffsets(row),
                                  vecInTy, inZero, mask);
    return upcastToCompute(narrow, inElemTy);
  };
  auto writeWorkingRow = [&](Value tensor, Value row, Value vec) -> Value {
    return emitMaskedWrite(rewriter, loc, vec, tensor,
                           SmallVector<Value>{row, c0}, mask);
  };
  auto readWorkingRow = [&](Value tensor, Value row) -> Value {
    return emitMaskedRead(rewriter, loc, tensor, SmallVector<Value>{row, c0},
                          vecTy, computeZero, mask);
  };

  Value working = inPlace ? input : Value{};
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
