//===--------- AutoVectorizeV2.cpp - Auto vectorization pass
//----------------===//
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

#include "bishengir/Dialect/Analysis/VFFusion/Utils.h"
#include "bishengir/Dialect/Analysis/VFFusion/VFStackInfo.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/TransformOps/HFusionTransformOps.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoSchedule/TilingUtils.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/Attrs.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/LiftScalarProducer.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/PlanContext.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/Verify.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/SCF/TransformOps/SCFTransformOps.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Scope/Utils/Utils.h"
#include "bishengir/Dialect/Transform/IR/TransformOps.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/TransformOps/LinalgTransformOps.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/TransformOps/SCFTransformOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/TransformOps/TensorTransformOps.h"
#include "mlir/Dialect/Transform/IR/TransformOps.h"
#include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.h"
#include "mlir/Dialect/Transform/Transforms/TransformInterpreterUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/MathExtras.h"
#include <cassert>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace mlir {
#define GEN_PASS_DEF_AUTOVECTORIZEV2
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::analysis;
using namespace mlir::hfusion;
using mlir::hfusion::RetriedOptions;

namespace {

static bool isCubeScopeOp(Operation *op) {
  auto scopeOp = dyn_cast<scope::ScopeOp>(op);
  if (!scopeOp)
    return false;

  auto attr =
      scopeOp->getAttrOfType<hivm::TCoreTypeAttr>(hivm::TCoreTypeAttr::name);
  if (!attr)
    return false;

  return attr.getTcoretype() == mlir::hivm::TCoreType::CUBE;
}

// A candidate is an internal node while any same-block user is also planned by
// AV2. Users outside the plan, such as hfusion.flip, and non-vectorizable ops
// consume the result outside the outlined region and must not hide the
// candidate from leaf planning.
static bool isFusableOutputNode(Operation *op, const PlanContext &ctx) {
  if (!ctx.hasOpInfo(op))
    return false;
  return llvm::none_of(op->getUsers(), [&](Operation *user) {
    return isOpInBlock(user, op->getBlock()) && ctx.hasOpInfo(user) &&
           !isNonVectorizableOp(user);
  });
}

static void interchangeForLeafNodes(SmallVector<int64_t> commonAxis,
                                    FusableOpInfo &leafNodeInfo) {
  leafNodeInfo.tileInterchange = commonAxis;
  for (unsigned i = 0; i < leafNodeInfo.numLoops; i++) {
    if (!llvm::is_contained(commonAxis, i)) {
      leafNodeInfo.tileInterchange.push_back(i);
    }
  }
}

static SmallVector<unsigned> getTreeReductionParallelDims(Operation *op,
                                                          bool treeReduce) {
  if (!treeReduce || !hfusion::shouldUseTreeReduction(op))
    return {};

  SmallVector<unsigned> parallelDims;
  cast<linalg::LinalgOp>(op).getParallelDims(parallelDims);
  return parallelDims;
}

// A register tree reduction needs its own loop. Adding a producer must
// also leave at most one split reduction tree in the group.
static bool canShareTreeReductionProducerLoop(Operation *producer,
                                              const FusedNode &node,
                                              bool treeReduce) {
  bool producerUsesRegisterTree =
      treeReduce && hfusion::shouldUseRegisterTreeReduction(producer);
  bool nodeUsesRegisterTree =
      treeReduce && llvm::any_of(node.ops(), [](Operation *op) {
        return hfusion::shouldUseRegisterTreeReduction(op);
      });
  if (producerUsesRegisterTree || nodeUsesRegisterTree ||
      (!getTreeReductionParallelDims(producer, treeReduce).empty() &&
       llvm::any_of(node.ops(), [&](Operation *fusedOp) {
         return !getTreeReductionParallelDims(fusedOp, treeReduce).empty();
       })))
    return false;
  return true;
}

/// Tree reduction first tiles only its parallel dimensions and returns that
/// loop nest for sibling fusion.  A regular elementwise sibling normally tiles
/// in iteration-space order instead.  Keep such siblings in one fused node
/// only when they can expose the same parallel loop nest.
static bool
canShareTreeReductionSiblingLoop(Operation *candidate,
                                 const std::shared_ptr<FusedNode> &node,
                                 PlanContext &ctx, bool treeReduce) {
  bool candidateUsesRegisterTree =
      treeReduce && hfusion::shouldUseRegisterTreeReduction(candidate);
  bool nodeUsesRegisterTree =
      treeReduce && llvm::any_of(node->ops(), [](Operation *op) {
        return hfusion::shouldUseRegisterTreeReduction(op);
      });

  // The direct register lowering replaces its containing tiled loop.  Keep
  // that loop dedicated to the reduction so no sibling computation can be
  // dropped by the replacement.  This is a structural rule, independent of
  // the concrete reduction shape.
  if (candidateUsesRegisterTree || nodeUsesRegisterTree)
    return false;

  Operation *treeReduction = nullptr;
  SmallVector<unsigned> candidateTreeDims =
      getTreeReductionParallelDims(candidate, treeReduce);
  for (Operation *fusedOp : node->ops()) {
    if (!getTreeReductionParallelDims(fusedOp, treeReduce).empty()) {
      treeReduction = fusedOp;
      break;
    }
  }
  // Downstream lowering is not correctness-safe when two distinct
  // split-reduction trees share one containing loop. Keep at most one tree in
  // a fused node; compatible elementwise siblings may still share its loop.
  if (treeReduction && !candidateTreeDims.empty())
    return false;
  if (!treeReduction && !candidateTreeDims.empty())
    treeReduction = candidate;
  if (!treeReduction)
    return true;

  SmallVector<unsigned> parallelDims =
      getTreeReductionParallelDims(treeReduction, treeReduce);
  const FusableOpInfo &treeInfo = ctx.getInfo(treeReduction);
  auto isCompatible = [&](Operation *op) {
    const FusableOpInfo &info = ctx.getInfo(op);
    if (info.numLoops != treeInfo.numLoops)
      return false;
    for (unsigned dim : parallelDims) {
      if (info.shape[dim] != treeInfo.shape[dim])
        return false;
    }

    SmallVector<unsigned> opParallelDims =
        getTreeReductionParallelDims(op, treeReduce);
    if (!opParallelDims.empty())
      return opParallelDims == parallelDims;

    // tile_reduction_using_for also exposes a fixed parallel-only loop nest
    // and does not consume tileInterchange.  It can share the tree sibling's
    // loop only when both reductions expose the same parallel dimensions.
    if (hfusion::shouldUseTileReductionUsingForV2(op)) {
      SmallVector<unsigned> fixedParallelDims;
      cast<linalg::LinalgOp>(op).getParallelDims(fixedParallelDims);
      return fixedParallelDims == parallelDims;
    }
    return true;
  };

  return isCompatible(candidate) && llvm::all_of(node->leafOps(), isCompatible);
}

static void
alignTreeReductionSiblingLoops(const std::shared_ptr<FusedNode> &node,
                               PlanContext &ctx, bool treeReduce) {
  SmallVector<unsigned> parallelDims;
  for (Operation *leaf : node->leafOps()) {
    parallelDims = getTreeReductionParallelDims(leaf, treeReduce);
    if (!parallelDims.empty())
      break;
  }
  if (parallelDims.empty())
    return;

  SmallVector<int64_t> commonAxes(parallelDims.begin(), parallelDims.end());
  for (Operation *leaf : node->leafOps())
    interchangeForLeafNodes(commonAxes, ctx.getInfo(leaf));
}

static bool isProducerConsumedImpl(Operation *target, Operation *source,
                                   DenseSet<Value> &visited) {
  if (!target || !source) {
    return false;
  }
  for (Value targetResult : target->getResults()) {
    if (visited.contains(targetResult)) {
      continue;
    }
    visited.insert(targetResult);
    // dfs check if any of the target result users is consumed by source op
    bool consumed =
        llvm::any_of(targetResult.getUsers(), [&](Operation *resultUser) {
          return source->isAncestor(resultUser) ||
                 isProducerConsumedImpl(resultUser, source, visited);
        });
    if (consumed) {
      return true;
    }
  }
  return false;
}

static bool isProducerConsumed(Operation *target, Operation *source) {
  DenseSet<Value> visited;
  if (target->isBeforeInBlock(source)) {
    return isProducerConsumedImpl(target, source, visited);
  }
  return isProducerConsumedImpl(source, target, visited);
}

// Siblings must be independent. Check for dependencies in both directions.
static Operation *findDependentLeaf(Operation *candidate,
                                    const FusedNode &node) {
  auto leaves = node.leafOps();
  auto it = llvm::find_if(leaves, [&](Operation *leaf) {
    return isProducerConsumed(candidate, leaf);
  });
  return it != leaves.end() ? *it : nullptr;
}

static std::optional<FusionRejection>
shouldRejectSiblingFusion(Operation *candidate,
                          const std::shared_ptr<FusedNode> &node,
                          PlanContext &ctx, bool treeReduce) {
  FusionRejection rejection{};
  if (!node->canAccept(candidate, FusionType::Sibling, rejection))
    return rejection;

  if (!canShareTreeReductionSiblingLoop(candidate, node, ctx, treeReduce))
    return FusionRejection{FusionRejectReason::TreeReductionLoop};

  if (Operation *leaf = findDependentLeaf(candidate, *node))
    return FusionRejection{FusionRejectReason::SiblingDependency, leaf};

  return std::nullopt;
}

static std::shared_ptr<FusedNode> findFusedNodeForSibling(Operation *candidate,
                                                          PlanContext &ctx,
                                                          bool treeReduce) {
  auto _ = ctx.logger().indent();
  for (const auto &node : ctx.nodes()) {
    if (auto rejection =
            shouldRejectSiblingFusion(candidate, node, ctx, treeReduce)) {
      ctx.logger().reportRejection(*rejection, candidate, node.get());
      continue;
    }

    ctx.logger().dump("{0} accepted", *node);
    return node;
  }

  ctx.logger().dump("No eligible group found");
  return nullptr;
}

static void planSiblingFusion(Operation *candidate, PlanContext &ctx,
                              bool treeReduce) {
  auto _ = ctx.logger().indent();
  ctx.logger().dump("Search for an eligible group:");
  auto node = findFusedNodeForSibling(candidate, ctx, treeReduce);

  if (!node) {
    ctx.add(candidate);
    return;
  }

  node->addLeaf(candidate);
}

static Operation *findUnprocessedUser(Operation *producer,
                                      const PlanContext &ctx) {
  auto users = producer->getUsers();
  auto it = llvm::find_if(users, [&](Operation *user) {
    return isFusableOp(user) && !ctx.getInfo(user).processed;
  });
  return it != users.end() ? *it : nullptr;
}

/// Returns true if an op's results are used by "many" distinct users.
/// We count distinct owning operations across all result values.
static bool hasManyUsers(Operation *op, unsigned threshold = 2) {
  if (!op)
    return false;

  DenseSet<Operation *> users;
  for (Value res : op->getResults()) {
    for (OpOperand &use : res.getUses())
      users.insert(use.getOwner());
  }
  return users.size() >= threshold;
}

/// Pre validation for fusion opportunity of Linalg's
/// tileAndFuseFirstExtractUse.
///
/// Returns true if all consumers of the producer will fuse into a single loop.
/// When consumers fuse into different loops (different fusedNode labels), the
/// producer has no valid fusion opportunity and should remain a standalone op.
static bool hasFusionOpportunity(Operation *producer, PlanContext &ctx) {
  if (!producer)
    return false;

  auto tileableProducer = dyn_cast<TilingInterface>(producer);
  if (!tileableProducer)
    return false;

  if (llvm::any_of(tileableProducer->getUsers(), [&](Operation *user) {
        return !ctx.hasOpInfo(user) || !ctx.getInfo(user).fusedNode;
      })) {
    // Sanity check for nullptr
    return false;
  }

  // If all consumers share the same fusedNode (loop), producer can fuse there.
  std::set<std::string> consumerLabels;
  llvm::for_each(tileableProducer->getUsers(), [&](Operation *user) {
    const std::string &fusedNodeLabel = ctx.getInfo(user).fusedNode->getLabel();
    consumerLabels.insert(fusedNodeLabel);
  });
  return consumerLabels.size() == 1;
}

// Both the reduction and the broadcast must use the last axis to avoid
// memref.alloc in the outlined vector function.
// https://codehub-y.huawei.com/CompilerKernel/BiShengCompiler/AscendNPU-IR/issues/638
static Operation *findUnsupportedReductionBroadcastUser(Operation *producer,
                                                        const FusedNode &node) {
  auto producerLinalgOp = dyn_cast<linalg::LinalgOp>(producer);
  if (!producerLinalgOp)
    return nullptr;

  SmallVector<unsigned> reductionDims;
  producerLinalgOp.getReductionDims(reductionDims);
  if (reductionDims.empty())
    return nullptr;

  bool producerIsNonLastAxisReduce =
      reductionDims[0] != producerLinalgOp.getNumLoops() - 1;

  for (OpOperand &use : producer->getUses()) {
    Operation *user = use.getOwner();
    if (!node.contains(user))
      continue;
    auto consumerLinalgOp = dyn_cast<linalg::LinalgOp>(user);
    if (!consumerLinalgOp)
      continue;
    AffineMap map = consumerLinalgOp.getMatchingIndexingMap(&use);
    if (map.getNumResults() >= map.getNumDims())
      continue;

    // In two dimensions, (d0, d1) -> (d0) broadcasts along the last axis.
    // The map (d0, d1) -> (d1) broadcasts along the first axis.
    for (auto indexAndResult : llvm::enumerate(map.getResults()))
      if (auto d = dyn_cast<AffineDimExpr>(indexAndResult.value()))
        if (d.getPosition() != indexAndResult.index())
          return user;
    if (producerIsNonLastAxisReduce)
      return user;
  }
  return nullptr;
}

// The caller checks that the group has at least two users of the producer.
// A single user may read the same result through different indexing maps.
static Operation *findInconsistentIndexingMapUser(Operation *producer,
                                                  const FusedNode &node) {
  AffineMap map;
  for (OpOperand &use : producer->getUses()) {
    Operation *user = use.getOwner();
    if (node.contains(user)) {
      if (auto consumerLinalgOp = dyn_cast<linalg::LinalgOp>(user)) {
        if (!map) {
          map = consumerLinalgOp.getMatchingIndexingMap(&use);
        } else if (map != consumerLinalgOp.getMatchingIndexingMap(&use)) {
          return user;
        }
      }
    }
  }
  return nullptr;
}

static Operation *findNonVsstbTransposeUser(Operation *producer,
                                            const FusedNode &node) {
  auto users = producer->getUsers();
  auto it = llvm::find_if(users, [&](Operation *user) {
    return node.contains(user) && isa<linalg::TransposeOp>(user) &&
           !isVsstbPatternTransposeOp(user);
  });
  return it != users.end() ? *it : nullptr;
}

static std::optional<FusionRejection>
shouldRejectProducerFusion(Operation *producer, PlanContext &ctx) {
  // A transpose changes the axis order, so its producers and consumers
  // cannot share a group. Fuse a VSSTB transpose with its producers and
  // other transposes with their consumers.
  if (isVsstbPatternTransposeOp(producer))
    return FusionRejection{FusionRejectReason::VsstbProducer};

  // If consumers use the result outside the fused loop, the loop must yield
  // the tiled result. replaceForWithNewSignature supports this only for
  // linalg::GenericOp. For other producers, the original operation and its
  // tiled clone keep the same label. Vectorization then fails because the
  // tile sizes do not match the original iteration space.
  // Remove the type check when the helper supports other producers.
  if ((!ctx.getEnableMultipleConsumerFusion() ||
       !isa<linalg::GenericOp>(producer)) &&
      hasManyUsers(producer) && !hasFusionOpportunity(producer, ctx))
    return FusionRejection{FusionRejectReason::MultipleUsers};

  return std::nullopt;
}

static std::shared_ptr<FusedNode>
findBestFusedNodeForProducer(Block *block, Operation *producer,
                             PlanContext &ctx) {
  auto _ = ctx.logger().indent();

  llvm::SmallPtrSet<FusedNode *, 4> seen;
  std::shared_ptr<FusedNode> bestNode;
  // Prefer the earliest eligible group in the block. Consolidation keeps
  // each group's operations together, so we can compare the user with
  // the first operation in the current group.
  auto isBetter = [&bestNode](auto *user) {
    if (!bestNode)
      return true;
    return !bestNode->contains(user) &&
           user->isBeforeInBlock(*bestNode->ops().begin());
  };

  for (auto *user : producer->getUsers()) {
    if (!isOpInBlock(user, block) || !isFusableOp(user))
      continue;

    auto node = ctx.getInfo(user).fusedNode;
    if (!node || !seen.insert(node.get()).second)
      continue;

    if (!isBetter(user)) {
      ctx.logger().dump(
          "Skipped {0}: an eligible group occurs earlier in the block", *node);
      continue;
    }

    FusionRejection rejection{};
    if (!node->canAccept(producer, FusionType::ProducerConsumer, rejection) ||
        !node->canFuseProducer(producer, rejection)) {
      ctx.logger().reportRejection(rejection, producer, node.get());
      continue;
    }

    ctx.logger().dump("{0} is eligible", *node);
    bestNode = node;
  }

  return bestNode;
}

static unsigned countUsersInFusedNode(Operation *producer,
                                      const FusedNode &node) {
  DenseSet<Operation *> users(producer->getUsers().begin(),
                              producer->getUsers().end());
  return llvm::count_if(users,
                        [&](Operation *user) { return node.contains(user); });
}

static std::optional<FusionRejection>
shouldRejectProducerIntoNode(Operation *producer, const FusedNode &node,
                             bool treeReduce) {
  if (Operation *user = findNonVsstbTransposeUser(producer, node))
    return FusionRejection{FusionRejectReason::TransposeConsumer, user};

  if (countUsersInFusedNode(producer, node) > 1) {
    if (Operation *user = findInconsistentIndexingMapUser(producer, node))
      return FusionRejection{FusionRejectReason::IndexingMapMismatch, user};
  }

  if (Operation *user = findUnsupportedReductionBroadcastUser(producer, node))
    return FusionRejection{FusionRejectReason::ReductionBroadcast, user};

  if (!canShareTreeReductionProducerLoop(producer, node, treeReduce))
    return FusionRejection{FusionRejectReason::TreeReductionLoop};

  return std::nullopt;
}

static std::shared_ptr<FusedNode> findProducerFusionTarget(Block *block,
                                                           Operation *producer,
                                                           PlanContext &ctx,
                                                           bool treeReduce) {
  if (auto rejection = shouldRejectProducerFusion(producer, ctx)) {
    ctx.logger().reportRejection(*rejection, producer);
    return nullptr;
  }

  ctx.logger().dump("Search for an eligible consumer group:");
  auto node = findBestFusedNodeForProducer(block, producer, ctx);
  if (!node)
    return nullptr;

  ctx.logger().dump("Selected {0}", *node);
  ctx.logger().dump("Validate the selected group:");
  if (auto rejection =
          shouldRejectProducerIntoNode(producer, *node, treeReduce)) {
    auto _ = ctx.logger().indent();
    ctx.logger().reportRejection(*rejection, producer, node.get());
    return nullptr;
  }

  return node;
}

// Fold the tail into partial results with a power-of-two reduction dimension
// size. Return the handle of the reduction that combines those partial results.
//
// Before:
//   %result = linalg.reduce ins(%input : tensor<6x64xf32>)
//       outs(%init : tensor<64xf32>) dimensions = [0] { ... }
//
// After:
//   %empty = tensor.empty() : tensor<4x64xf32>
//   %zero = linalg.fill ins(%cst : f32)
//       outs(%empty : tensor<4x64xf32>) -> tensor<4x64xf32>
//   // partials = [input[0] + input[4], input[1] + input[5],
//   //             input[2], input[3]]
//   %partials = scf.for %i = %c0 to %c6 step %c4
//       iter_args(%acc = %zero) -> tensor<4x64xf32> {
//     // For each valid row j: acc[j, :] += input[i + j, :].
//     ...
//   }
//   %result = linalg.reduce ins(%partials : tensor<4x64xf32>)
//       outs(%init : tensor<64xf32>) dimensions = [0] { ... }
//
// The returned handle refers to %result, which reduces mainRedSize partial
// rows.
static Value foldTreeReductionTail(
    ImplicitLocOpBuilder &builder, Value handle, ArrayRef<int64_t> tileSize,
    unsigned reductionDim, uint64_t mainRedSize, const std::string &label,
    llvm::function_ref<void(Value, const std::string &, ArrayRef<int64_t>)>
        annotateForVectorization) {
  SmallVector<int64_t> tailTileSizes(tileSize.size(), 0);
  tailTileSizes[reductionDim] = static_cast<int64_t>(mainRedSize);

  auto tailTiling =
      builder.create<transform::TileReductionUsingForOp>(handle, tailTileSizes);

  Value fill = tailTiling.getFillOp().front();
  Value fold = tailTiling.getSplitLinalgOp();

  // Tile the fill and fold down to individual reduction elements.
  if (mainRedSize > static_cast<uint64_t>(tileSize[reductionDim])) {
    SmallVector<int64_t> indicator(tileSize.size(), 0);
    indicator[reductionDim] = 1;

    fill = builder.create<transform::TileUsingForOp>(fill, indicator)
               .getTiledLinalgOp();
    fold = builder.create<transform::TileUsingForOp>(fold, indicator)
               .getTiledLinalgOp();
  }

  annotateForVectorization(fill, label + "_tail_fill", tileSize);
  annotateForVectorization(fold, label + "_tail_reduce", tileSize);

  return tailTiling.getCombiningLinalgOp();
}

static uint64_t getMaxRowsPerTree(linalg::LinalgOp reductionOp) {
  // Take into account only the tensor inputs.
  // Scalar inputs do not generate VLoad operations.
  unsigned numTensorIns = static_cast<unsigned>(
      llvm::count_if(reductionOp.getDpsInputs(),
                     [](Value inp) { return isa<TensorType>(inp.getType()); }));
  assert(numTensorIns > 0 && "reduction needs at least one tensor input");

  // A limit of 16 vector loads per tree was chosen based on performance
  // measurements.
  constexpr unsigned maxVLoadsInsideLoop = 16;
  unsigned numVLoadRows = std::max(1u, numTensorIns);
  unsigned maxTreeSize =
      std::max<unsigned>(1u, maxVLoadsInsideLoop / numVLoadRows);
  return llvm::bit_floor(maxTreeSize);
}

// Emit transform sequence to build reduction tree from the reduction op.
//
// Before:
//   %result = linalg.reduce ins(%input : tensor<8x64xf32>)
//       outs(%init : tensor<64xf32>) dimensions = [0] { ... }
//
// After:
//   // partials4 = [input[0] + input[4], input[1] + input[5],
//   //              input[2] + input[6], input[3] + input[7]]
//   // partials2 = [partials4[0] + partials4[2],
//   //              partials4[1] + partials4[3]]
//   // partial = partials2[0] + partials2[1]
//   // result = init + partial
static Value emitReductionTree(
    ImplicitLocOpBuilder &builder, Value reduceOpHandle, int64_t reductionSize,
    ArrayRef<int64_t> baseVectorSizes, unsigned reductionDim,
    const std::string &prefix,
    llvm::function_ref<void(Value, const std::string &, ArrayRef<int64_t>)>
        annotateForVectorization) {
  assert(reductionSize > 0 &&
         llvm::isPowerOf2_64(static_cast<uint64_t>(reductionSize)) &&
         "unexpected reduction size");

  auto makeTilingIndicator = [](size_t rank, unsigned dim) {
    SmallVector<int64_t> sizes(rank, 0);
    sizes[dim] = 1;
    return sizes;
  };

  auto unroll = [&builder](Value loop, int64_t factor) {
    if (factor <= 1)
      return;
    builder.create<transform::LoopUnrollOp>(loop,
                                            builder.getI64IntegerAttr(factor));
  };

  SmallVector<int64_t> vectorSizes(baseVectorSizes);

  // All generated reduction computations are tiled down to one element
  // along this iterator before vectorization.
  vectorSizes[reductionDim] = 1;

  auto tilingIndicator = makeTilingIndicator(vectorSizes.size(), reductionDim);

  // inner_parallel inserts a parallel iterator after the reduction.
  auto splitTilingIndicator =
      makeTilingIndicator(vectorSizes.size() + 1, reductionDim + 1);

  SmallVector<int64_t> splitVectorSizes = vectorSizes;
  splitVectorSizes.insert(splitVectorSizes.begin() + reductionDim + 1, 1);

  // Emit one transform sequence per tree level (e.g. 8 -> 4 -> 2 partial rows).
  // The final pair is handled below before combining with the original init.
  for (int64_t currentReductionSize = reductionSize; currentReductionSize > 2;
       currentReductionSize /= 2) {
    int64_t numPartials = currentReductionSize / 2;

    auto split = builder.create<transform::SplitReductionOp>(
        reduceOpHandle,
        /*splitFactor=*/numPartials,
        /*insertSplitDimension=*/reductionDim,
        /*innerParallel=*/true);

    // Preserve the fill annotation when tiling and fusing its producer.
    annotateForVectorization(split.getFillOp(), prefix + "_block_fill",
                             vectorSizes);

    auto splitTiling = builder.create<transform::FuseOp>(
        builder.getType<transform::AnyOpType>(),
        TypeRange{builder.getType<transform::AnyOpType>()},
        split.getSplitLinalgOp(),
        builder.getI64ArrayAttr(splitTilingIndicator));

    auto pairTiling = builder.create<transform::TileUsingForOp>(
        splitTiling.getTransformed(), tilingIndicator);

    // Annotate before cloning operations through unrolling.
    annotateForVectorization(pairTiling.getTiledLinalgOp(),
                             prefix + "_block_split_reduce", splitVectorSizes);

    unroll(pairTiling.getLoops().front(), 2);
    unroll(splitTiling.getLoops().front(), numPartials);

    reduceOpHandle = split.getCombiningLinalgOp();
  }

  // Accumulate the final pair separately from the original destination.
  if (reductionSize >= 2) {
    auto pairTiling = builder.create<transform::TileReductionUsingForOp>(
        reduceOpHandle, tilingIndicator);

    annotateForVectorization(pairTiling.getFillOp().front(),
                             prefix + "_pair_fill", vectorSizes);

    annotateForVectorization(pairTiling.getSplitLinalgOp(),
                             prefix + "_pair_reduce", vectorSizes);

    unroll(pairTiling.getForOp(), 2);

    reduceOpHandle = pairTiling.getCombiningLinalgOp();

    // Vectorization does not support linalg.reduce with dynamic sizes.
    // So we convert linalg.reduce to linalg.generic here.
    reduceOpHandle = builder.create<transform::GeneralizeOp>(
        builder.getType<transform::AnyOpType>(), reduceOpHandle);
  }

  annotateForVectorization(reduceOpHandle, prefix + "_combine", vectorSizes);

  return reduceOpHandle;
}

static Value tileReductionOpTreeReduce(
    OpBuilder &baseBuilder, transform::SequenceOp seqOp, Operation *op,
    Value &reduceOpHandle, SmallVector<int64_t> tileSize, std::string label,
    SmallVector<std::pair<std::string, SmallVector<int64_t>>>
        &otherVectorizableOps) {
  assert(isa<linalg::LinalgOp>(op) && "linalg op expected");
  auto reductionOp = cast<linalg::LinalgOp>(op);

  // `shouldUseTreeReduction` should guarantee that these constraints hold.
  assert(reductionOp.getNumParallelLoops() > 0);
  assert(reductionOp.getNumReductionLoops() == 1);
  assert(tileSize.size() == reductionOp.getNumLoops());

  ImplicitLocOpBuilder builder(seqOp->getLoc(), baseBuilder);

  SmallVector<unsigned> reductionDims;
  reductionOp.getReductionDims(reductionDims);
  unsigned reductionDim = reductionDims.front();
  uint64_t reductionSize = reductionOp.getStaticLoopRanges()[reductionDim];

  // Annotate every operation, but register each label for vectorization once.
  llvm::StringSet<> vectorizedLabels;
  auto annotateForVectorization =
      [&builder, &vectorizedLabels,
       &otherVectorizableOps](Value handle, const std::string &opLabel,
                              ArrayRef<int64_t> vectorSizes) {
        builder.create<transform::AnnotateOp>(handle, opLabel, nullptr);

        if (!vectorizedLabels.insert(opLabel).second)
          return;

        otherVectorizableOps.emplace_back(opLabel,
                                          SmallVector<int64_t>(vectorSizes));
      };

  // 1. Tile the original parallel dimensions.
  SmallVector<unsigned> parallelDims;
  reductionOp.getParallelDims(parallelDims);

  SmallVector<int64_t> parallelTileSizes(reductionOp.getNumLoops(), 0);
  for (unsigned dim : parallelDims)
    parallelTileSizes[dim] = tileSize[dim];

  auto tiledReduction = builder.create<transform::TileUsingForOp>(
      reduceOpHandle, parallelTileSizes);

  Value outerLoop = tiledReduction.getLoops().front();
  reduceOpHandle = tiledReduction.getTiledLinalgOp();

  // 2. Fold the tail into the largest power-of-two prefix.
  uint64_t mainRedSize = llvm::bit_floor(reductionSize);
  if (reductionSize != mainRedSize)
    reduceOpHandle =
        foldTreeReductionTail(builder, reduceOpHandle, tileSize, reductionDim,
                              mainRedSize, label, annotateForVectorization);

  // Apply cleanup to avoid redundant extract/insert slices.
  auto cleanup = [&builder](Value loop) {
    builder.create<transform::ApplyPatternsOp>(loop, [](OpBuilder &innerBuilder,
                                                        Location loc) {
      innerBuilder.create<transform::ApplyCanonicalizationPatternsOp>(loc);
      innerBuilder
          .create<transform::ApplyMergeConsecutiveInsertExtractSlicePatternsOp>(
              loc);
      innerBuilder.create<transform::ApplyForwardExtractSlicePatternsOp>(loc);
    });
  };

  // 3. Build the main tree-reduce transform sequence.

  // Choose a row count that emits at most 16 input vector loads per tree.
  // Account for the possibility that the reduction is fused with another op.
  // For example, a reduction fused with mul reads 2 tensor inputs per row,
  // so each tree handles at most 8 rows.
  uint64_t maxRowsPerTree = getMaxRowsPerTree(reductionOp);

  uint64_t currentReductionSize = mainRedSize;
  unsigned stage = 0;

  while (currentReductionSize > maxRowsPerTree) {
    const uint64_t treeDepth = currentReductionSize / maxRowsPerTree;
    const std::string prefix = label + "_stage_" + std::to_string(stage++);

    // Split the current reduction into two reductions (%partials and
    // %combined):
    //
    // For example, with 16 input rows and groups of 4:
    // Before:
    //   %combined = linalg.reduce ins(%input : tensor<16x64xf32>)
    //       outs(%init : tensor<64xf32>) dimensions = [0] { ... }
    // After:
    //   %rows = tensor.expand_shape %input [[0, 1], [2]]
    //       output_shape [4, 4, 64] : tensor<16x64xf32>
    //       into tensor<4x4x64xf32>
    //   %empty = tensor.empty() : tensor<4x64xf32>
    //   %zero = linalg.fill ins(%cst : f32)
    //       outs(%empty : tensor<4x64xf32>) -> tensor<4x64xf32>
    //   %partials = linalg.reduce ins(%rows : tensor<4x4x64xf32>)
    //       outs(%zero : tensor<4x64xf32>) dimensions = [0] { ... }
    //   %combined = linalg.reduce ins(%partials : tensor<4x64xf32>)
    //       outs(%init : tensor<64xf32>) dimensions = [0] { ... }
    auto grouped = builder.create<transform::SplitReductionOp>(
        reduceOpHandle,
        /*splitFactor=*/treeDepth,
        /*insertSplitDimension=*/reductionDim,
        /*innerParallel=*/true);

    SmallVector<int64_t> groupFillVectorSizes = tileSize;
    groupFillVectorSizes[reductionDim] = 1;
    annotateForVectorization(grouped.getFillOp(), prefix + "_group_fill",
                             groupFillVectorSizes);

    SmallVector<int64_t> groupIndicator(tileSize.size() + 1, 0);
    groupIndicator[reductionDim + 1] = 1;

    // Tile the %partials reduction by its parallel dimension.
    // Each %row is a reduction over one parallel slice.
    // The next step converts this reduction into a tree.
    //
    // Before:
    //   %zero = linalg.fill ... -> tensor<4x64xf32>
    //   %partials = linalg.reduce ins(%rows : tensor<4x4x64xf32>)
    //       outs(%zero : tensor<4x64xf32>) dimensions = [0] { ... }
    // After:
    //   scf.for %j = %c0 to %c4 step %c1 {
    //     %zero_row = linalg.fill ... -> tensor<1x64xf32>
    //     %row = linalg.reduce ins(%tile : tensor<4x1x64xf32>)
    //         outs(%zero_row : tensor<1x64xf32>) dimensions = [0] { ... }
    //   }
    auto groupTiling = builder.create<transform::FuseOp>(
        builder.getType<transform::AnyOpType>(),
        TypeRange{builder.getType<transform::AnyOpType>()},
        grouped.getSplitLinalgOp(), builder.getI64ArrayAttr(groupIndicator));

    SmallVector<int64_t> innerVectorSizes = tileSize;
    innerVectorSizes.insert(innerVectorSizes.begin() + reductionDim + 1, 1);

    // Build the reduction tree from the %row reduction.
    emitReductionTree(builder, groupTiling.getTransformed(), maxRowsPerTree,
                      innerVectorSizes, reductionDim, prefix + "_group",
                      annotateForVectorization);
    cleanup(groupTiling.getLoops().front());

    // At the next loop iteration handle the %combined.
    reduceOpHandle = grouped.getCombiningLinalgOp();
    currentReductionSize = treeDepth;

    // The combining reduction has one tensor input, so its tree can handle
    // up to 16 rows within the same vector-load budget.
    constexpr unsigned maxRowsPerTreeForSingleInput = 16;
    maxRowsPerTree = maxRowsPerTreeForSingleInput;
  }

  // The remaining elements fit in a tree of at most maxRowsPerTree elements.
  reduceOpHandle = emitReductionTree(
      builder, reduceOpHandle, currentReductionSize, tileSize, reductionDim,
      label + "_finish", annotateForVectorization);
  cleanup(outerLoop);

  return outerLoop;
}

/// Tile a canonical RA reduction normally, but mark its dedicated loop for
/// the post-vectorization direct register-tree rewrite.  Unlike
/// tileReductionOpTreeReduce this does not create tensor.empty/fill/split
/// intermediates for the pairwise levels.
static Value
tileReductionOpRegisterTree(OpBuilder &builder, transform::SequenceOp seqOp,
                            Value linalgOpHandle, ArrayRef<int64_t> tileSize,
                            ArrayRef<int64_t> tileInterchange = {}) {
  auto tilingResult = builder.create<transform::TileUsingForOp>(
      seqOp.getLoc(), linalgOpHandle, tileSize, tileInterchange);
  Value loop = tilingResult.getLoops().front();
  builder.create<transform::AnnotateOp>(
      seqOp.getLoc(), loop,
      builder.getStringAttr(hfusion::kRegisterTreeReductionLoopAttr), nullptr);
  return loop;
}

/// For reduction op, tile_reduction_using_for has better performance than
/// tile_using_for. Firstly we should tile parallel axis by tile_using_for,
/// then tile reduction axis by tile_reduction_using_for.
static Value
tileReductionOp(OpBuilder &builder, transform::SequenceOp seqOp, Operation *op,
                Value &linalgOpHandle, SmallVector<int64_t> tileSize,
                std::string label,
                SmallVector<std::pair<std::string, SmallVector<int64_t>>>
                    &otherVectorizableOps) {
  assert(isa<linalg::LinalgOp>(op));
  auto reductionOp = cast<linalg::LinalgOp>(op);
  assert(reductionOp.getNumParallelLoops() > 0);
  assert(reductionOp.getNumReductionLoops() == 1);
  auto loc = seqOp->getLoc();
  // get parallel axis and tile.
  SmallVector<unsigned> parallelDims;
  reductionOp.getParallelDims(parallelDims);
  SmallVector<int64_t> parallelAxisTileSize(reductionOp.getNumLoops(), 0);
  for (auto i : parallelDims)
    parallelAxisTileSize[i] = tileSize[i];
  transform::TileUsingForOp parallelAxisTilingResult =
      builder.create<transform::TileUsingForOp>(loc, linalgOpHandle,
                                                parallelAxisTileSize);
  // get reduction axis and tile.
  SmallVector<unsigned> reductionDims;
  reductionOp.getReductionDims(reductionDims);
  SmallVector<int64_t> reductionAxisTileSize(reductionOp.getNumLoops(), 0);
  for (auto i : reductionDims)
    reductionAxisTileSize[i] = tileSize[i];
  transform::TileReductionUsingForOp reductionAxisTilingResult =
      builder.create<transform::TileReductionUsingForOp>(
          loc, parallelAxisTilingResult.getTiledLinalgOp(),
          reductionAxisTileSize);
  builder.create<transform::AnnotateOp>(
      loc, reductionAxisTilingResult.getForOp(), "reductionLoop", nullptr);
  // fillOp and combiningLinalgOp should also be vectorized, here we add them
  // into otherVectorizableOps which will be vectorized after tiling and
  // fusing.
  for (auto it : llvm::enumerate(reductionAxisTilingResult.getFillOp())) {
    Value fillOp = it.value();
    std::string fillOpLabel = label + "_fill_" + std::to_string(it.index());
    builder.create<transform::AnnotateOp>(loc, fillOp, fillOpLabel, nullptr);
    otherVectorizableOps.push_back(std::make_pair(fillOpLabel, tileSize));
  }
  std::string splitLinalgOpLabel = label + "_split";
  builder.create<transform::AnnotateOp>(
      loc, reductionAxisTilingResult.getSplitLinalgOp(), splitLinalgOpLabel,
      nullptr);
  otherVectorizableOps.push_back(std::make_pair(splitLinalgOpLabel, tileSize));
  // If combiningLinalgOp(is a linalg.reduce op) has dyncamic shape, it
  // cannot be vectorized, so we convert it to a linalg.generic op.
  Value generalizedCombiningLinalgOp = builder.create<transform::GeneralizeOp>(
      loc, builder.getType<transform::AnyOpType>(),
      reductionAxisTilingResult.getCombiningLinalgOp());
  std::string combiningLinalgOpLabel = label + "_combining";
  builder.create<transform::AnnotateOp>(loc, generalizedCombiningLinalgOp,
                                        combiningLinalgOpLabel, nullptr);
  otherVectorizableOps.push_back(
      std::make_pair(combiningLinalgOpLabel, tileSize));
  return parallelAxisTilingResult.getLoops().front();
}

static void
collectFusableFuncInModule(ModuleOp moduleOp,
                           SmallVector<func::FuncOp> &fusableFuncList) {
  moduleOp->walk([&](func::FuncOp func) {
    auto fusionKind = mlir::hfusion::tryGetFusionKind(func);
    if (hacc::utils::isDevice(func)) {
      if (fusionKind.has_value() &&
          (fusionKind.value() == mlir::hfusion::FusionKind::ShallowCV ||
           fusionKind.value() == mlir::hfusion::FusionKind::SingleCube)) {
        // Skip this for now
      } else
        fusableFuncList.push_back(func);
    }
  });
}

class AutoVectorizeV2 : public impl::AutoVectorizeV2Base<AutoVectorizeV2> {
public:
  explicit AutoVectorizeV2(const AutoVectorizeV2Options &options)
      : AutoVectorizeV2Base(options) {}
  void runOnOperation() override;

private:
  void buildTileAndFuseTransformSequenceForBlock(
      OpBuilder &builder, transform::SequenceOp seqOp, Block *block,
      SmallVector<std::pair<std::string, SmallVector<int64_t>>>
          &otherVectorizableOps,
      PlanContext &result);
  void buildVectorizeTransformSequence(
      OpBuilder &builder, transform::SequenceOp seqOp,
      SmallVector<std::pair<std::string, SmallVector<int64_t>>>
          &otherVectorizableOps,
      PlanContext &result);
  Value getOpTransformHandle(StringRef label, OpBuilder &builder,
                             transform::SequenceOp seqOp);
  void planFuseSiblingForLeafNodes(Block *block, PlanContext &result);
  void planFuseProducersIntoConsumers(Block *block, PlanContext &result);
  void planFuseProducerIntoFusedNode(Block *block, Operation *producer,
                                     PlanContext &result);
  void tileAndFuseSiblingForLeafNodes(
      OpBuilder &builder, transform::SequenceOp seqOp, PlanContext &result,
      SmallVector<std::pair<std::string, SmallVector<int64_t>>>
          &otherVectorizableOps);
  void fuseProducersIntoConsumers(
      OpBuilder &builder, transform::SequenceOp seqOp, PlanContext &result,
      SmallVector<std::pair<std::string, SmallVector<int64_t>>>
          &otherVectorizableOps);
  void applyCleanUp(OpBuilder &builder, transform::SequenceOp seqOp,
                    StringRef tiledLoopLabel = {});
  void sortFunc(func::FuncOp func);
  transform::SequenceOp buildTransformSequence(func::FuncOp func,
                                               RetriedOptions &retryCtx,
                                               OpBuilder &builder,
                                               StringRef originalName,
                                               unsigned attempt);
  void emitTransformSequenceIR(func::FuncOp func, RetriedOptions &retryCtx,
                               OpBuilder &builder);
  LogicalResult runAttempt(func::FuncOp func, RetriedOptions &retryCtx,
                           OpBuilder &builder, IRRewriter &rewriter,
                           unsigned attempt);
  LogicalResult vectorize(func::FuncOp func, RetriedOptions &retryCtx,
                          transform::SequenceOp seqOp, unsigned attempt);
};

void AutoVectorizeV2::planFuseSiblingForLeafNodes(Block *block,
                                                  PlanContext &ctx) {
  auto _ = ctx.logger().indent();

  SmallVector<Operation *> leafNodes;
  block->walk([&](Operation *op) {
    if (isOpInBlock(op, block) && isFusableOutputNode(op, ctx)) {
      leafNodes.push_back(op);
    }
  });

  for (auto *leafNode : leafNodes) {
    ctx.logger().dump("Try to fuse {0} as a sibling", leafNode);

    if (isMemrefLinalgOp(leafNode)) {
      ctx.logger().dump("Skip sibling search for {0}: memref output", leafNode);
      ctx.add(leafNode);
      continue;
    }

    planSiblingFusion(leafNode, ctx, treeReduce);
  }
}

// Determine how to fuse producers layer by layer.
void AutoVectorizeV2::planFuseProducersIntoConsumers(Block *block,
                                                     PlanContext &ctx) {
  std::queue<Operation *> queue;
  for (auto &node : ctx.nodes()) {
    for (Operation *leafNode : node->leafOps()) {
      queue.push(leafNode);
    }
  }

  auto _ = ctx.logger().indent();
  while (!queue.empty()) {
    auto *consumer = queue.front();
    queue.pop();
    for (Value operand : consumer->getOperands()) {
      Operation *producer = operand.getDefiningOp();
      if (!isFusableOp(producer) || !isOpInBlock(producer, block))
        continue;

      // Several consumers may share a producer. Plan it only once.
      if (ctx.getInfo(producer).processed)
        continue;

      ctx.logger().dump("Try to fuse {0} as a producer through consumer {1}",
                        producer, consumer);
      if (Operation *waitingOn = findUnprocessedUser(producer, ctx)) {
        auto _ = ctx.logger().indent();
        ctx.logger().dump("Deferred: user {0} has not been processed yet",
                          waitingOn);
        continue;
      }

      planFuseProducerIntoFusedNode(block, producer, ctx);
      ctx.getInfo(producer).processed = true;
      queue.push(producer);
    }
  }
}

void AutoVectorizeV2::planFuseProducerIntoFusedNode(Block *block,
                                                    Operation *producer,
                                                    PlanContext &ctx) {
  auto _ = ctx.logger().indent();

  FusableOpInfo &producerInfo = ctx.getInfo(producer);
  auto targetFuseNode =
      findProducerFusionTarget(block, producer, ctx, treeReduce);

  if (!targetFuseNode) {
    ctx.logger().dump("No producer fusion target");

    // AV2 can tile this expand_shape only as part of a VSSTB transpose.
    if (isExpandShapeOpCanFuseIntoVsstbPatternTranspose(producer)) {
      ctx.logger().dump("Planned: leave {0} unfused. Reason: "
                        "expand_shape requires VSSTB fusion",
                        producer);
      return;
    }

    ctx.logger().dump("Fallback to sibling fusion for {0}", producer);
    planSiblingFusion(producer, ctx, treeReduce);
    return;
  }

  targetFuseNode->addProducer(producer);

  // For a reduction, use the consumer's indexing map to put the shared
  // axes first in the tiling order of every leaf.
  if (producerInfo.numReductionLoops) {
    for (OpOperand &use : producer->getUses()) {
      Operation *user = use.getOwner();
      if (targetFuseNode->containsLeaf(user)) {
        // FIXME: Find the shared axes for consumers outside Linalg too,
        // including interleave and deinterleave.
        if (auto consumer = dyn_cast<linalg::LinalgOp>(user)) {
          SmallVector<int64_t> commonAxis;
          AffineMap indexingMap = consumer.getMatchingIndexingMap(&use);
          for (AffineExpr e : indexingMap.getResults()) {
            if (auto d = dyn_cast<AffineDimExpr>(e)) {
              commonAxis.push_back(d.getPosition());
            }
          }
          for (Operation *leafNode : targetFuseNode->leafOps())
            interchangeForLeafNodes(commonAxis, ctx.getInfo(leafNode));
          break;
        }
      }
    }
  }
}

Value AutoVectorizeV2::getOpTransformHandle(StringRef label, OpBuilder &builder,
                                            transform::SequenceOp seqOp) {
  DictionaryAttr opAttr = builder.getDictionaryAttr(
      builder.getNamedAttr(label, builder.getUnitAttr()));
  Value linalgOpHandle =
      builder
          .create<transform::MatchOp>(
              seqOp.getLoc(), builder.getType<transform::AnyOpType>(),
              seqOp.getBodyBlock()->getArguments().front(), ArrayAttr(),
              transform::MatchInterfaceEnumAttr{}, opAttr, DictionaryAttr{},
              TypeAttr{}, ArrayAttr{})
          .getResults();
  return linalgOpHandle;
}

void AutoVectorizeV2::tileAndFuseSiblingForLeafNodes(
    OpBuilder &builder, transform::SequenceOp seqOp, PlanContext &ctx,
    SmallVector<std::pair<std::string, SmallVector<int64_t>>>
        &otherVectorizableOps) {
  auto loc = seqOp->getLoc();
  for (auto &node : ctx.nodes()) {
    alignTreeReductionSiblingLoops(node, ctx, treeReduce);
    SmallVector<Value> tiledLoopHandles;
    bool hasFillOp = false;
    for (Operation *leafNode : node->leafOps()) {
      if (mlir::hfusion::isFillOp(leafNode))
        hasFillOp = true;
      FusableOpInfo &leafNodeInfo = ctx.getInfo(leafNode);
      Value leafNodeHandle =
          getOpTransformHandle(leafNodeInfo.label, builder, seqOp);
      if (hfusion::shouldUseTileReductionUsingForV2(leafNode)) {
        tiledLoopHandles.push_back(tileReductionOp(
            builder, seqOp, leafNode, leafNodeHandle, leafNodeInfo.tileSize,
            leafNodeInfo.label, otherVectorizableOps));
      } else if (treeReduce &&
                 hfusion::shouldUseRegisterTreeReduction(leafNode)) {
        tiledLoopHandles.push_back(tileReductionOpRegisterTree(
            builder, seqOp, leafNodeHandle, leafNodeInfo.tileSize,
            leafNodeInfo.tileInterchange));
      } else if (treeReduce && hfusion::shouldUseTreeReduction(leafNode)) {
        tiledLoopHandles.push_back(tileReductionOpTreeReduce(
            builder, seqOp, leafNode, leafNodeHandle, leafNodeInfo.tileSize,
            leafNodeInfo.label, otherVectorizableOps));
      } else {
        transform::TileUsingForOp tilingResult =
            builder.create<transform::TileUsingForOp>(
                loc, leafNodeHandle, leafNodeInfo.tileSize,
                leafNodeInfo.tileInterchange);
        tiledLoopHandles.push_back(tilingResult.getLoops().front());
        if (isVsstbPatternTransposeOp(leafNode)) {
          assert(tilingResult.getLoops().size() >= 2);
          builder.create<transform::AnnotateOp>(
              loc, tilingResult.getLoops()[1],
              builder.getStringAttr("unroll_for_vsstb"), nullptr);
        }
      }
    }
    // Establish the slice boundary before the first global cleanup. Reuse the
    // node label that is preserved when the sibling loops are fused.
    for (Value loop : tiledLoopHandles)
      builder.create<transform::AnnotateOp>(loc, loop, node->getLabel(),
                                            nullptr);
    assert(!std::empty(tiledLoopHandles) && "Should fuse more than one loops");
    applyCleanUp(builder, seqOp);
    Value fusedLoopHandle = tiledLoopHandles.front();
    for (Value nextLoopHandle : llvm::drop_begin(tiledLoopHandles)) {
      fusedLoopHandle =
          builder
              .create<transform::LoopFuseSiblingOp>(
                  loc, builder.getType<transform::AnyOpType>(),
                  /*target=*/fusedLoopHandle, /*source=*/nextLoopHandle)
              .getFusedLoop();
      fusedLoopHandle = builder
                            .create<transform::LoopFuseNestedSiblingsOp>(
                                loc, builder.getType<transform::AnyOpType>(),
                                fusedLoopHandle, /*recursive=*/true)
                            .getTransformed();
    }
    if (hasFillOp)
      builder.create<transform::AnnotateOp>(loc, fusedLoopHandle,
                                            "outlinedLoopWithFill", nullptr);
    builder.create<transform::AnnotateOp>(loc, fusedLoopHandle,
                                          node->getLabel(), nullptr);
    if (tiledLoopHandles.size() > 1)
      applyCleanUp(builder, seqOp);
  }
}

void AutoVectorizeV2::fuseProducersIntoConsumers(
    OpBuilder &builder, transform::SequenceOp seqOp, PlanContext &ctx,
    SmallVector<std::pair<std::string, SmallVector<int64_t>>>
        &otherVectorizableOps) {
  auto loc = seqOp.getLoc();
  for (auto &node : ctx.nodes())
    for (Operation *producer : node->producerOps()) {
      FusableOpInfo &producerInfo = ctx.getInfo(producer);
      Value producerHandle =
          getOpTransformHandle(producerInfo.label, builder, seqOp);
      std::shared_ptr<FusedNode> fusedNode = producerInfo.fusedNode;
      Value containingLoopHandle =
          getOpTransformHandle(fusedNode->getLabel(), builder, seqOp);
      builder.create<transform::ApplyPatternsOp>(
          loc, containingLoopHandle, [](OpBuilder &innerBuilder, Location loc) {
            innerBuilder.create<transform::ApplyCanonicalizationPatternsOp>(
                loc);
          });
      builder.create<transform::MergeProducerExtractUsesOp>(
          loc, producerHandle, containingLoopHandle);
      transform::FuseIntoContainingOp fuseIntoOp =
          builder.create<transform::FuseIntoContainingOp>(
              loc, builder.getType<transform::AnyOpType>(),
              builder.getType<transform::AnyOpType>(), producerHandle,
              containingLoopHandle);
      Value fusedOp = fuseIntoOp.getFusedOp();
      Value newContainingLoopHandle = fuseIntoOp.getNewContainingOp();
      if (hfusion::shouldUseTileReductionUsingForV2(producer)) {
        tileReductionOp(builder, seqOp, producer, fusedOp,
                        producerInfo.tileSize, producerInfo.label,
                        otherVectorizableOps);
      } else if (treeReduce &&
                 hfusion::shouldUseRegisterTreeReduction(producer)) {
        tileReductionOpRegisterTree(builder, seqOp, fusedOp,
                                    producerInfo.tileSize);
      } else if (treeReduce && hfusion::shouldUseTreeReduction(producer)) {
        tileReductionOpTreeReduce(builder, seqOp, producer, fusedOp,
                                  producerInfo.tileSize, producerInfo.label,
                                  otherVectorizableOps);
      } else if (!isa<tensor::ExpandShapeOp>(producer)) {
        builder.create<transform::TileUsingForOp>(loc, fusedOp,
                                                  producerInfo.tileSize);
      }
      builder.create<transform::ApplyPatternsOp>(
          loc, newContainingLoopHandle,
          [](OpBuilder &innerBuilder, Location loc) {
            innerBuilder.create<transform::ApplyCanonicalizationPatternsOp>(
                loc);
          });
      Value funcHandle = builder.create<transform::MatchOp>(
          loc, seqOp.getBodyBlock()->getArguments().front(),
          ArrayRef<StringRef>({func::FuncOp::getOperationName()}));
      builder.create<transform::EliminateSingleIterationScfForOp>(loc,
                                                                  funcHandle);
      applyCleanUp(builder, seqOp, fusedNode->getLabel());
    }
}

void AutoVectorizeV2::buildTileAndFuseTransformSequenceForBlock(
    OpBuilder &builder, transform::SequenceOp seqOp, Block *block,
    SmallVector<std::pair<std::string, SmallVector<int64_t>>>
        &otherVectorizableOps,
    PlanContext &ctx) {
  ctx.resetForBlock();
  ctx.constraint().compute(block, ctx);
  planFuseSiblingForLeafNodes(block, ctx);
  planFuseProducersIntoConsumers(block, ctx);
  // Only multi-op nodes went through consolidation. Verify their common
  // parent once, after both planning steps have finished reordering the block.
  if (llvm::any_of(ctx.nodes(),
                   [](const auto &node) { return node->size() > 1; }) &&
      failed(verify(block->getParentOp())))
    llvm::report_fatal_error("AV2 fusion planning produced invalid IR");
  ctx.computeTileSize();
  tileAndFuseSiblingForLeafNodes(builder, seqOp, ctx, otherVectorizableOps);
  fuseProducersIntoConsumers(builder, seqOp, ctx, otherVectorizableOps);
}

void AutoVectorizeV2::buildVectorizeTransformSequence(
    OpBuilder &builder, transform::SequenceOp seqOp,
    SmallVector<std::pair<std::string, SmallVector<int64_t>>>
        &otherVectorizableOps,
    PlanContext &result) {
  auto loc = seqOp.getLoc();
  for (auto info : result.opInfos()) {
    // Standalone processed ops carry no tile size; do not vectorize them.
    if (info.second.processed && !info.second.fusedNode)
      continue;
    // Here only vectorize LinalgOp, interleave/deinterleave will be vectorized
    // in convert-hfusion-to-hivmave pass.
    if (isa<linalg::LinalgOp>(info.first)) {
      FusableOpInfo &opInfo = info.second;
      builder.create<transform::VectorizeOp>(
          loc, getOpTransformHandle(opInfo.label, builder, seqOp),
          SmallVector<Value>(), opInfo.tileSize, nullptr,
          SmallVector<bool>(opInfo.tileSize.size(), false));
    }
  }
  for (auto vectorizableOp : otherVectorizableOps) {
    builder.create<transform::VectorizeOp>(
        loc, getOpTransformHandle(vectorizableOp.first, builder, seqOp),
        SmallVector<Value>(), vectorizableOp.second, nullptr,
        SmallVector<bool>(vectorizableOp.second.size(), false));
  }
}

void AutoVectorizeV2::applyCleanUp(OpBuilder &builder,
                                   transform::SequenceOp seqOp,
                                   StringRef tiledLoopLabel) {
  auto loopLikeAttr = transform::MatchInterfaceEnumAttr::get(
      builder.getContext(), transform::MatchInterfaceEnum::LoopLikeInterface);
  Value loopLikeHandle = builder
                             .create<transform::MatchOp>(
                                 builder.getInsertionPoint()->getLoc(),
                                 builder.getType<transform::AnyOpType>(),
                                 seqOp.getBodyBlock()->getArguments().front(),
                                 ArrayAttr(), loopLikeAttr, DictionaryAttr(),
                                 DictionaryAttr{}, TypeAttr{}, ArrayAttr{})
                             .getResults();
  builder.create<transform::ApplyLoopInvariantCodeMotionWithSliceBoundaryOp>(
      loopLikeHandle.getLoc(), loopLikeHandle);

  Location loc = seqOp.getLoc();
  Value target;
  if (tiledLoopLabel.empty()) {
    target = builder.create<transform::MatchOp>(
        loc, seqOp.getBodyBlock()->getArgument(0),
        ArrayRef<StringRef>({func::FuncOp::getOperationName()}));
  } else {
    // Loop promotion consumes the function handle. Match the labeled consumer
    // again to find its current parent.
    Value tiledLoop = getOpTransformHandle(tiledLoopLabel, builder, seqOp);
    target = builder.create<transform::GetParentOp>(
        loc, builder.getType<transform::AnyOpType>(), tiledLoop,
        /*isolated_from_above=*/false, /*allow_empty_results=*/false,
        /*op_name=*/nullptr);
  }
  auto bodyBuilder = [](OpBuilder &innerBuilder, Location loc) {
    innerBuilder.create<transform::ApplyCanonicalizationPatternsOp>(loc);
    innerBuilder
        .create<transform::ApplyMergeConsecutiveInsertExtractSlicePatternsOp>(
            loc);
  };
  transform::ApplyPatternsOp applyPatternsOp =
      builder.create<transform::ApplyPatternsOp>(loc, target, bodyBuilder);
  applyPatternsOp.setApplyCse(true);
  applyPatternsOp.setDisablePatternsAttr(builder.getArrayAttr(
      SmallVector<Attribute>{builder.getStringAttr("SimplifyTrivialLoops")}));
}

transform::SequenceOp AutoVectorizeV2::buildTransformSequence(
    func::FuncOp func, RetriedOptions &retryCtx, OpBuilder &builder,
    StringRef originalName, unsigned attempt) {
  analysis::VFStackInfoBuilder vfStack{retryCtx.enableVFStackLimit};
  PlanContext ctx(retryCtx, vfStack);
  ctx.initFusableOpInfoFrom(func);
  ctx.logger().dump("Labeled IR:\n{0}", *func);
  ctx.logger().dump("AV2 plan for @{0} (attempt {1}, MCF={2})", originalName,
                    attempt,
                    retryCtx.enableMultipleConsumerFusion ? "on" : "off");
  SmallVector<std::pair<std::string, SmallVector<int64_t>>>
      otherVectorizableOps;

  transform::SequenceOp seqOp = buildTransformSequenceOp(builder, func);
  func.walk([&](Block *block) {
    if (scope::utils::isInCubeScope(block->getParentOp()) ||
        isCubeScopeOp(block->getParentOp()))
      return;

    if (isa<func::FuncOp, scf::ForOp, scf::IfOp, scf::WhileOp, scope::ScopeOp>(
            block->getParentOp()))
      buildTileAndFuseTransformSequenceForBlock(builder, seqOp, block,
                                                otherVectorizableOps, ctx);
  });
  buildVectorizeTransformSequence(builder, seqOp, otherVectorizableOps, ctx);
  ctx.logger().finalPlan();
  return seqOp;
}

void AutoVectorizeV2::emitTransformSequenceIR(func::FuncOp func,
                                              RetriedOptions &retryCtx,
                                              OpBuilder &builder) {
  // Emit mode materializes the payload tags and transform sequence for
  // debugging/replay only. It intentionally does not call the transform
  // interpreter, so the payload IR is left unvectorized.
  StringRef funcName = func.getSymName();
  transform::SequenceOp seqOp =
      buildTransformSequence(func, retryCtx, builder, funcName, /*attempt=*/1);
  func->setAttr(transform::TransformDialect::kTargetTagAttrName,
                builder.getStringAttr(
                    hfusion::auto_vectorize::getPayloadRootTag(funcName)));
  seqOp->setAttr(transform::TransformDialect::kTargetTagAttrName,
                 builder.getStringAttr(
                     hfusion::auto_vectorize::getTransformRootTag(funcName)));
  FusionLogger::reportAttemptResult(
      /*attempt=*/1, "skipped transform application (emit-only)");
}

LogicalResult AutoVectorizeV2::vectorize(func::FuncOp func,
                                         RetriedOptions &retryCtx,
                                         transform::SequenceOp seqOp,
                                         unsigned attempt) {
  auto discard = [&](const char *reason) {
    FusionLogger::reportAttemptResult(
        attempt, llvm::Twine("discarded. Reason: ") + reason);
    return failure();
  };

  transform::TransformOptions transformOptions;
  transformOptions.enableExpensiveChecks(false);
  LogicalResult result = transform::applyTransformNamedSequence(
      func, seqOp, func->getParentOfType<ModuleOp>(), transformOptions);
  seqOp->erase();
  if (failed(result))
    return discard("Transform application failed");

  if (failed(hfusion::liftScalarProducers(func)))
    return discard("Scalar producer lifting failed");

  hfusion::AutoVectorizeVerifier verifier;
  // Report the offending operation when no further AV2 retry is available.
  if (failed(verifier.verifyFreeVectorRegion(true)
                 .emitDiagnostics(!retryCtx.enableMultipleConsumerFusion)
                 .check(func)))
    return discard("Vector region verification failed");
  return success();
}

void AutoVectorizeV2::sortFunc(func::FuncOp func) {
  func.walk([&](Block *block) {
    if (isa<func::FuncOp, scf::ForOp, scf::WhileOp, scf::IfOp, scope::ScopeOp>(
            block->getParentOp()))
      sortTopologically(block);
  });
}

LogicalResult AutoVectorizeV2::runAttempt(func::FuncOp func,
                                          RetriedOptions &retryCtx,
                                          OpBuilder &builder,
                                          IRRewriter &rewriter,
                                          unsigned attempt) {
  std::string funcName = func.getSymName().str();

  builder.setInsertionPointAfter(func);
  func::FuncOp cloned = cast<func::FuncOp>(builder.clone(*func));
  SymbolTable::setSymbolName(cloned, "cloned_" + funcName);

  transform::SequenceOp seqOp =
      buildTransformSequence(cloned, retryCtx, builder, funcName, attempt);
  if (succeeded(vectorize(cloned, retryCtx, seqOp, attempt))) {
    rewriter.eraseOp(func);
    SymbolTable::setSymbolName(cloned, funcName);
    sortFunc(cloned);
    FusionLogger::reportAttemptResult(attempt, "committed");
    return success();
  }

  rewriter.eraseOp(cloned);
  return failure();
}

static bool isSIMDFunc(func::FuncOp func) {
  if (auto pmAttr = func->getAttrOfType<StringAttr>("parallel_mode"))
    return pmAttr.getValue() == "simd";
  // Fallback: scan for SIMT ops via standard codebase APIs.
  bool hasSIMT = false;
  func.walk([&](Operation *inner) {
    if (hfusion::isSimtOps(inner) || hivm::util::isSIMTVF(inner)) {
      hasSIMT = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !hasSIMT;
}

// Minimum tensor-element count above which an intermediate result between
// VFs is considered large enough to risk UB overflow when multiplied by
// tt.num_stages.
static constexpr int64_t kLargeTensorMinElements = 4096;

// Inline private _fused_ calls whose return tensors are large enough to
// overflow UB if left as cross-VF intermediate buffers.
static DenseSet<func::FuncOp>
inlineFusedCalls(func::FuncOp func, ModuleOp moduleOp, IRRewriter &rewriter) {
  SmallVector<func::CallOp> callsToInline;
  func.walk([&](func::CallOp callOp) {
    auto callee = moduleOp.lookupSymbol<func::FuncOp>(callOp.getCallee());
    if (!callee || !callee.isPrivate() ||
        !callee.getSymName().contains("_fused_")) {
      return;
    }
    bool hasLargeResult = false;
    for (Type t : callee.getResultTypes()) {
      if (auto tensorTy = dyn_cast<RankedTensorType>(t)) {
        if (tensorTy.hasStaticShape() &&
            ShapedType::getNumElements(tensorTy.getShape()) >
                kLargeTensorMinElements) {
          hasLargeResult = true;
          break;
        }
      }
    }
    if (hasLargeResult) {
      callsToInline.push_back(callOp);
    }
  });

  DenseSet<func::FuncOp> inlinedFuncs;
  for (auto callOp : callsToInline) {
    auto callee = moduleOp.lookupSymbol<func::FuncOp>(callOp.getCallee());
    if (!callee)
      continue;

    IRRewriter::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(callOp);
    IRMapping mapping;
    for (auto [arg, operand] :
         llvm::zip(callee.getArguments(), callOp.getOperands()))
      mapping.map(arg, operand);

    for (auto &op : callee.getBody().front()) {
      if (isa<func::ReturnOp>(op)) {
        for (auto [result, retVal] :
             llvm::zip(callOp->getResults(), op.getOperands()))
          result.replaceAllUsesWith(mapping.lookup(retVal));
      } else {
        rewriter.clone(op, mapping);
      }
    }
    rewriter.eraseOp(callOp);
    inlinedFuncs.insert(callee);
  }
  return inlinedFuncs;
}

void AutoVectorizeV2::runOnOperation() {
  ModuleOp op = getOperation();
  MLIRContext *context = op->getContext();
  IRRewriter rewriter(context);
  OpBuilder builder(context);

  SmallVector<func::FuncOp> fusableFuncList;
  collectFusableFuncInModule(op, fusableFuncList);

  // Inline VFFusionPass _fused_ sub-functions with large return tensors.
  // TODO: remove it after better solution.
  DenseSet<func::FuncOp> allInlined;
  for (func::FuncOp func : fusableFuncList) {
    if (hacc::utils::isDevice(func) && isSIMDFunc(func)) {
      auto inlined = inlineFusedCalls(func, op, rewriter);
      allInlined.insert(inlined.begin(), inlined.end());
    }
  }
  llvm::erase_if(fusableFuncList,
                 [&](func::FuncOp f) { return allInlined.contains(f); });
  for (auto callee : allInlined)
    rewriter.eraseOp(callee);

  for (func::FuncOp func : fusableFuncList) {
    RetriedOptions retryCtx{maxFusedOps, enableMultipleConsumerFusion,
                            enableCrossIfFusion, enableVFStackLimit,
                            vectorLength};
    if (emitTransformSequence) {
      // Emit payload IR with transform sequence.
      emitTransformSequenceIR(func, retryCtx, builder);
      // Return early to avoid applying the transform sequence.
      continue;
    }

    LogicalResult result =
        runAttempt(func, retryCtx, builder, rewriter, /*attempt=*/1);
    // FIXME: Simplification during fuse removes the extract_slice, which
    // prevents the tile_and_fuse path that relies on multiple-consumer fusion
    // dependencies, causing errors. Remove this workaround once the root cause
    // is properly fixed.
    if (failed(result) && retryCtx.enableMultipleConsumerFusion) {
      func.emitWarning() << "AutoVectorizeV2 failed; "
                            "retrying with enableMultipleConsumerFusion=false";
      retryCtx.enableMultipleConsumerFusion = false;
      result = runAttempt(func, retryCtx, builder, rewriter, /*attempt=*/2);
    }
    if (failed(result)) {
      func.emitWarning() << "AutoVectorizeV2 failed;";
      signalPassFailure();
    }
  }
  // Cost-selection attributes are internal communication between VFFusion
  // and AutoVectorizeV2.  Do not leak them into the lowered module.
  op->removeAttr(hfusion::kTreeReductionSelectionFrozenAttr);
  op->removeAttr(hfusion::kRegularTreeReductionScopeAttr);
  op.walk([](Operation *nestedOp) {
    nestedOp->removeAttr(hfusion::kRegisterTreeReductionSelectedAttr);
    nestedOp->removeAttr(hfusion::kRegularTreeReductionSelectedAttr);
  });
}

} // namespace

std::unique_ptr<Pass> mlir::hfusion::createHFusionAutoVectorizeV2Pass(
    const AutoVectorizeV2Options &options) {
  return std::make_unique<AutoVectorizeV2>(options);
}
