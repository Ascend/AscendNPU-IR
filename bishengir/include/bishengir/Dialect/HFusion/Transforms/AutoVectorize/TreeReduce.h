//===- TreeReduce.h - shape-specific tree reduction for AutoVectorizeV2
//-------*- C++ -*-===//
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
//
// Shape-specific support of the AV2 tree-reduce.  RA shapes (reduction on the
// first axis; the name is the [R, A] axis-class sequence, R = reduce axis and
// A = Align, the kept non-reduce axes):
// candidates are planned by AutoVectorizeV2 (outer parallel tile over the
// batch dims, inner column split into vector-length chunks) and rewritten into
// a masked vector tree by the structured.tree_reduce_ra transform op.  The
// tree is built inside AV2's own transform sequence instead of the legacy
// TreeReduceV2 routes.  AR shapes (reduction on the last axis) join this file
// on their own lineage.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_TREEREDUCE_H
#define BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_TREEREDUCE_H

#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/PlanContext.h"

#include "mlir/IR/PatternMatch.h"
#include <optional>

namespace mlir {
class Location;
class Operation;
class OpBuilder;
class Value;
class VectorType;
namespace linalg {
class LinalgOp;
} // namespace linalg
namespace scf {
class ForOp;
} // namespace scf
namespace transform {
class SequenceOp;
} // namespace transform

namespace hfusion {

inline constexpr llvm::StringLiteral kRATreeLeafAttr = "hfusion.ra_tree_leaf";

/// Return the reduction axis for a tensor RA with a single accumulator whose
/// indexing map preserves the order of the parallel axes.
std::optional<unsigned> getRATreeReductionDim(linalg::LinalgOp op);

struct RARowComputation {
  BlockArgument directInput;
  SmallVector<BlockArgument> inputs;
};

/// Analyze the scalar computation that supplies a row to the combiner.
std::optional<RARowComputation> analyzeRARowComputation(linalg::LinalgOp op);

/// Return the direct input of a validated RA candidate's row, or null when
/// the row is computed.
BlockArgument getRARowDirectInput(linalg::LinalgOp op);

/// Return the first input when it can store f32 fold results in place.
Value getReusableRAInput(linalg::LinalgOp op, BlockArgument arg);

/// Fold schedule for a batched-RA tree over a reduction extent: fold the tail
/// rows one by one, then radix-16 stages, then a final register tree.
///
/// The deterministic radix-16 fold schedule, with one row as the unit (the AR
/// counterpart uses one vector instead).  `mainR` is the largest power of two
/// not exceeding `R`, so every stage divides evenly and only the tail has to
/// be folded into the head.  This mirrors computeReductionFoldPlan; the
/// numbers have to agree exactly or the f32 result changes.
struct RAFoldPlan {
  int64_t mainR;
  int64_t tailR;
  int64_t mainTimes;
  int64_t numLeaves;
  bool needsWorkingTensor;
};

RAFoldPlan computeRAFoldPlan(int64_t reductionSize);

/// Pairs leaf i with leaf i + n/2 at every level; adjacent pairing would
/// change the f32 result.
Value buildStridedPairAddTree(RewriterBase &rewriter, Location loc,
                              SmallVector<Value> leaves);

/// Reads `lanes` elements at `offsets` as a vector, under `mask`.
Value emitMaskedRead(RewriterBase &rewriter, Location loc, Value tensor,
                     ValueRange offsets, VectorType vecTy, Value pad,
                     Value mask);

/// Writes `vec` back at `offsets` under `mask`, yielding the updated tensor.
Value emitMaskedWrite(RewriterBase &rewriter, Location loc, Value vec,
                      Value tensor, ValueRange offsets, Value mask);

void setYield(RewriterBase &rewriter, scf::ForOp loop, ValueRange operands);

scf::ForOp emitCarryLoop(RewriterBase &rewriter, Location loc, Value lb,
                         Value ub, Value step, ValueRange inits);

/// Rewrites an RA reduction that the plan layer already tiled (outer parallel
/// loops around it and the innermost parallel dim split into vector-length
/// column chunks) into the masked vector tree over its reduction axis.  The
/// tree is emitted in place of the reduce op, inside the enclosing loops.
/// `vectorLength` is an upper bound: the emitted vectors are capped at the
/// static column extent of the tiled slice, so a narrow row folds with its own
/// width instead of a wider mask-only vector that reads across row boundaries.
/// Fails when the payload shape does not match what the plan layer emits.
LogicalResult emitTreeReduceRA(RewriterBase &rewriter,
                               linalg::LinalgOp reduceOp, unsigned vectorLength,
                               bool inPlace);

} // namespace hfusion
} // namespace mlir

#endif // BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_TREEREDUCE_H
