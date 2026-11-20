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

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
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
                                        unsigned vectorLength) {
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
  RAFoldPlan fold = computeRAFoldPlan(R);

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

  // Folding into the sliced operands is never legal (they are views of the
  // loop-carried tensors), so the tree always stages into a private tensor.
  Value working;
  if (fold.needsWorkingTensor)
    working = rewriter.create<tensor::EmptyOp>(
        loc, ArrayRef<int64_t>{fold.mainR, VL}, computeTy);

  // Stage 0a: fold the tail rows [mainR, R) into the head one row at a
  // time.  Every target row is below tailR < mainR and every source row is
  // at least mainR, so nothing live is overwritten.  The private working
  // tensor starts out empty and reads the untouched input instead.
  if (fold.tailR > 0) {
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
      setYield(rewriter, tailLoop, writeWorkingRow(buf, row, sum));
    }
    working = tailLoop.getResult(0);
  }

  // Stage 0b: the tree reads every row in [0, mainR), but only [0, tailR)
  // was folded into the private tensor.  Forward the rest from the input.
  if (fold.mainTimes > 0 && fold.tailR < fold.mainR) {
    scf::ForOp forwardLoop =
        emitCarryLoop(rewriter, loc, constIdx(fold.tailR), constIdx(fold.mainR),
                      c1, ValueRange{working});
    {
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(forwardLoop.getBody());
      Value buf = forwardLoop.getRegionIterArgs()[0];
      Value row = forwardLoop.getInductionVar();
      setYield(rewriter, forwardLoop,
               writeWorkingRow(buf, row, readInputRow(row)));
    }
    working = forwardLoop.getResult(0);
  }

  // The radix-16 stages: each one folds 16 strided rows into one.  Both
  // the row stride (r + k * nextR) and the pairing inside the tree are
  // part of the association order.
  int64_t currentR = fold.mainR;
  for (int64_t stage = 0; stage < fold.mainTimes; ++stage) {
    int64_t nextR = currentR / 16;
    scf::ForOp foldLoop = emitCarryLoop(rewriter, loc, c0, constIdx(nextR), c1,
                                        ValueRange{working});
    {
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
        leaves.push_back(readWorkingRow(buf, src));
      }
      Value tree = buildStridedPairAddTree(rewriter, loc, leaves);
      setYield(rewriter, foldLoop, writeWorkingRow(buf, row, tree));
    }
    working = foldLoop.getResult(0);
    currentR = nextR;
  }

  // The surviving rows all live in registers for the last tree.
  SmallVector<Value> leaves;
  for (int64_t leaf = 0; leaf < fold.numLeaves; ++leaf) {
    Value leafRow = constIdx(leaf);
    if (fold.needsWorkingTensor && (fold.mainTimes > 0 || leaf < fold.tailR))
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
