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
struct FusableOpInfo;

/// Per-call-site guard subsets, preserved exactly to keep behavioral
/// equivalence during refactoring. The three flags differ because the old
/// code was inconsistent; the gaps are intentionally not fixed here.
///
/// TODO: Unify the three flags after verifying no regression:
/// - isMemref:       investigate whether Producer context also needs it.
/// - reverse vsstb:  enable in Producer/FallbackLeaf (pure bugfix).
/// - all-ops cap:    enable in Sibling/FallbackLeaf (pure bugfix).
///
/// planFuseSiblingForLeafNodes:
/// isMemref, reverse vsstb, leaf cap.
/// findBestFusedNodeForProducer:
/// no isMemref, no reverse vsstb, all-ops cap.
/// planFuseProducerIntoFusedNode fallback:
/// isMemref, no reverse vsstb, leaf cap.
enum class AcceptContext {
  Sibling,
  Producer,
  FallbackLeaf,
};

/// A fusion group that simulates the fused result as a single operator.
/// Members are kept contiguous and block-ordered, so later planning sees the
/// post-fusion order; consolidateToTail() restores this after each insertion.
/// Contiguity and order are stable regardless of the planning scheme.
class FusedNode : public std::enable_shared_from_this<FusedNode> {
  PlanContext &ctx;
  // `outlined-scope-target-N`, carried by the wrapping scope that
  // will act as an outline target, more accurate that the target carried
  // arround the loop.
  // TODO: Provide scope-based outlining (see #651, 1.2-1.3). At this time it is
  // used only to check that scope wrapping doesn't alter the semantics.
  std::string scopeLabel;
  // `outlined-loop-target-N`, carried by the fused loop; re-matched at apply
  // time by producer fusion and later outlined by OutlineVectorFunction.
  std::string loopLabel;
  SetVector<Operation *> leaf;
  SetVector<Operation *> producers;
  // Mirror of leaf + producers, in block order; mutated only by
  // insertOrdered().
  SmallVector<Operation *> opsOrdered;

public:
  FusedNode(PlanContext &ctx, const std::string &scopeLabel,
            const std::string &loopLabel)
      : ctx(ctx), scopeLabel(scopeLabel), loopLabel(loopLabel) {}
  const std::string &getScopeLabel() const { return scopeLabel; }
  const std::string &getLoopLabel() const { return loopLabel; }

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

  bool canAccept(Operation *candidate,
                 AcceptContext actx = AcceptContext::Sibling) const;

  bool hasVsstb() const {
    return llvm::any_of(ops(), analysis::isVsstbPatternTransposeOp);
  }
  bool isMemref() const;

  // Estimate the tile size for `fusedOp` within this fused node.
  void estimateTileSizeForOp(Operation *fusedOp,
                             SmallVectorImpl<int64_t> &tileSize,
                             SmallVectorImpl<int64_t> &tileInterchange) const;

  // Whether `producer` can be legally fused into this node (tile-local +
  // reduction-domain checks).
  bool canFuseProducer(Operation *producer) const;

private:
  // Whether `producer` would become tile-local if fused into this node.
  bool wouldBecomeTileLocal(Operation *producer,
                            SmallVectorImpl<int64_t> &estimatedTileSize) const;

  // Whether any reduction consumer of `producer` within this node needs the
  // full (untiled) producer domain.
  bool
  reductionConsumerNeedsFullDomain(Operation *producer,
                                   ArrayRef<int64_t> estimatedTileSize) const;

  bool conflictsWith(Operation *candidate) const;
  bool hasCommonAxis(Operation *op) const;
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
