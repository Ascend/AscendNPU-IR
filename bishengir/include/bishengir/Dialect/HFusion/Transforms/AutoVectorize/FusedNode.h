//===- FusedNode.h - Fusion group for AutoVectorizeV2 planning ---*- C++
//-*-===//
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

#ifndef BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_FUSEDNODE_H
#define BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_FUSEDNODE_H

#include "bishengir/Dialect/Analysis/VFFusion/Utils.h"
#include <memory>
#include <string>

namespace mlir {

class Block;
class Operation;

namespace hfusion {

class PlanContext;
enum class FusionType;

enum class FusionRejectReason {
  // Checks that compare the candidate with a specific group.
  GroupSizeLimit,
  MemrefGroup,
  StackLimit,
  RankReducingWithVsstb,
  VsstbWithRankReducing,
  ShapeMismatch,
  OrderingBarrier,
  OrderingCycle,
  TreeReductionLoop,
  SiblingDependency,

  // Reasons that apply to the producer regardless of the group.
  VsstbProducer,
  MultipleUsers,

  // Checks for fusing a producer into a consumer group.
  DpsInit,
  NestedUse,
  ReductionDomain,
  TransposeConsumer,
  IndexingMapMismatch,
  ReductionBroadcast,
};

struct FusionRejection {
  FusionRejectReason reason;
  Operation *relatedOp = nullptr;
};

/// A fusion group that simulates the fused result as a single operator.
/// Members are kept contiguous and block-ordered, so later planning sees the
/// post-fusion order; consolidateToTail() restores this after each insertion.
/// Contiguity and order are stable regardless of the planning scheme.
class FusedNode : public std::enable_shared_from_this<FusedNode> {
  PlanContext &ctx;
  std::string loopLabel;
  SetVector<Operation *> leaf;
  SetVector<Operation *> producers;
  // Mirror of leaf + producers, in block order; mutated only by
  // insertOrdered().
  SmallVector<Operation *> opsOrdered;

public:
  FusedNode(PlanContext &ctx, const std::string &loopLabel)
      : ctx(ctx), loopLabel(loopLabel) {}
  const std::string &getLabel() const { return loopLabel; }

  size_t leafCnt() const { return leaf.size(); }
  size_t size() const { return leaf.size() + producers.size(); }

  bool containsLeaf(Operation *op) const { return leaf.contains(op); }
  bool containsProducer(Operation *op) const { return producers.contains(op); }
  bool contains(Operation *op) const {
    return containsLeaf(op) || containsProducer(op);
  }

  auto ops() const {
    return llvm::make_range(opsOrdered.begin(), opsOrdered.end());
  }
  auto rops() const {
    return llvm::make_range(opsOrdered.rbegin(), opsOrdered.rend());
  }
  Operation *front() const { return opsOrdered.front(); }
  Operation *back() const { return opsOrdered.back(); }
  auto leafOps() const { return llvm::make_range(leaf.begin(), leaf.end()); }
  auto producerOps() const {
    return llvm::make_range(producers.begin(), producers.end());
  }

  void addProducer(Operation *op);
  void addLeaf(Operation *op);

  /// On failure, `rejection` identifies the first check that failed.
  bool canAccept(Operation *candidate, FusionType type,
                 FusionRejection &rejection) const;

  bool hasVsstb() const {
    return llvm::any_of(ops(), analysis::isVsstbPatternTransposeOp);
  }
  bool isMemref() const;

  // Estimate the tile size for `fusedOp` within this fused node.
  void estimateTileSizeForOp(Operation *fusedOp,
                             SmallVectorImpl<int64_t> &tileSize,
                             SmallVectorImpl<int64_t> &tileInterchange) const;

  /// Call this after canAccept succeeds to check for conflicts with the
  /// producer's uses and tiling requirements.
  bool canFuseProducer(Operation *producer, FusionRejection &rejection) const;

private:
  // Whether `producer` would become tile-local if fused into this node.
  bool wouldBecomeTileLocal(Operation *producer,
                            SmallVectorImpl<int64_t> &estimatedTileSize) const;

  // Whether any reduction consumer of `producer` within this node needs the
  // full (untiled) producer domain.
  bool
  reductionConsumerNeedsFullDomain(Operation *producer,
                                   ArrayRef<int64_t> estimatedTileSize) const;

  bool hasCommonAxis(Operation *op, FusionRejection &rejection) const;
  bool canFitStack(Operation *candidate) const;
  bool hasRankReducing() const;

  void consolidateToTail(Operation *newOp) const;
  void insertOrdered(Operation *op);

  bool useAsDpsInits(Operation *op) const;

  // Whether a node member captures a producer result in its nested region.
  bool hasNestedProducerUse(Operation *producer) const;
};

} // namespace hfusion
} // namespace mlir

#endif // BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_FUSEDNODE_H
