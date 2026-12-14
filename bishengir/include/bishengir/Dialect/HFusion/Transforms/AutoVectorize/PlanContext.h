//===--------- PlanContext.h - Plan data structures for AV2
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

#ifndef BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_PLANCONTEXT_H
#define BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_PLANCONTEXT_H

#include "bishengir/Dialect/Analysis/VFFusion/VFStackInfo.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/FusedNode.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/FusionUnit.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/FusionUtils.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/Ordering/OrderingConstraint.h"
#include "bishengir/Dialect/HFusion/Transforms/AutoVectorize/RetriedOptions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/MapVector.h"
#include <memory>
#include <string>

namespace mlir {
namespace hfusion {

enum class TilingRoute {
  Plain,
  ParallelReduction,
  RegisterTree,
  SplitTree,
  RA
};

// Every fusable op(including LinalgOp and interleave/deinterleave) corresponds
// to a FusableOpInfo.
struct FusableOpInfo {
  std::string label;
  int64_t numLoops = 0;
  unsigned numReductionLoops = 0;
  SmallVector<int64_t> shape;
  SmallVector<int64_t> tileSize;
  SmallVector<int64_t> tileInterchange;
  TilingRoute tilingRoute = TilingRoute::Plain;
  unsigned maxElemBitWidth = 1;
  // Copy/sync conflicts are still tracked as op sets; op/group conflicts are
  // now derived from OrderingConstraint (see computeConflictLists).
  DenseSet<Operation *> copyConflicts;
  DenseSet<Operation *> syncConflicts;
  std::shared_ptr<FusedNode> fusedNode = nullptr;
  // Whether the planner has processed this op, either by merging it into a
  // FusedNode or by deliberately leaving it standalone.  Today it only drives
  // the producer traversal; later work is expected to extend its uses, so keep
  // it a pure "processed" state and do not turn it into a node-membership
  // query.
  bool processed = false;
};

class PlanContext {
  unsigned scopeCount = 0;
  std::string nextScopeLabel() {
    return "outlined-scope-target-" + std::to_string(++scopeCount);
  }
  unsigned loopCount = 0;
  std::string nextLoopLabel() {
    return "outlined-loop-target-" + std::to_string(++loopCount);
  }

  unsigned maxFusedOps;
  bool enableMultipleConsumerFusion;
  bool enableCrossIfFusion;
  unsigned vectorLength;
  bool enableScopeWrapping;

  analysis::VFStackInfoBuilder &vfStack;

  llvm::MapVector<Operation *, FusableOpInfo> opInfoMap;

  SmallVector<std::shared_ptr<FusedNode>> fusedNodesInBlock;

  OrderingConstraint orderingConstraint;

  bool treeReduce;

public:
  PlanContext(const RetriedOptions &options,
              analysis::VFStackInfoBuilder &vfStack, bool treeReduce,
              bool enableScopeWrapping)
      : maxFusedOps(options.maxFusedOps),
        enableMultipleConsumerFusion(options.enableMultipleConsumerFusion),
        enableCrossIfFusion(options.enableCrossIfFusion),
        vectorLength(options.vectorLength),
        enableScopeWrapping(enableScopeWrapping), vfStack(vfStack),
        treeReduce(treeReduce) {}

  bool canFitStack(ArrayRef<Operation *> ops) const {
    return vfStack.fitsStack(ops);
  }

  unsigned getMaxFusedOps() const { return maxFusedOps; }
  bool getEnableMultipleConsumerFusion() const {
    return enableMultipleConsumerFusion;
  }
  bool getEnableCrossIfFusion() const { return enableCrossIfFusion; }
  unsigned getVectorLength() const { return vectorLength; }
  bool getEnableScopeWrapping() const { return enableScopeWrapping; }

  auto nodes() const {
    return llvm::make_range(fusedNodesInBlock.begin(), fusedNodesInBlock.end());
  }
  size_t size() const { return fusedNodesInBlock.size(); }
  std::shared_ptr<FusedNode> add(Operation *op) {
    auto fusedNode =
        std::make_shared<FusedNode>(*this, nextScopeLabel(), nextLoopLabel());
    fusedNodesInBlock.push_back(fusedNode);
    fusedNode->addLeaf(op);
    return fusedNode;
  }
  void resetForBlock() { fusedNodesInBlock.clear(); }

  bool hasOpInfo(Operation *op) const { return opInfoMap.contains(op); }
  FusableOpInfo &getInfo(Operation *op) {
    auto it = opInfoMap.find(op);
    if (it != opInfoMap.end())
      return it->second;
    llvm::report_fatal_error("get op info on not vectorize op.");
  }
  const FusableOpInfo &getInfo(Operation *op) const {
    auto it = opInfoMap.find(op);
    if (it != opInfoMap.end())
      return it->second;
    llvm::report_fatal_error("get op info on not vectorize op.");
  }
  auto opInfos() const {
    return llvm::make_range(opInfoMap.begin(), opInfoMap.end());
  }

  auto *tryGetNode(Operation *op) const {
    return hasOpInfo(op) ? getInfo(op).fusedNode.get() : nullptr;
  }

  // Resolve an op to the ordering unit currently containing it: its FusedNode
  // once fused, the standalone op otherwise.
  FusionUnit getUnit(Operation *op) const {
    if (const FusedNode *node = tryGetNode(op))
      return FusionUnit(node);
    return FusionUnit(op);
  }

  OrderingConstraint &constraint() { return orderingConstraint; }
  const OrderingConstraint &constraint() const { return orderingConstraint; }

  // Populate op info from `func`: label fusable ops, compute shapes, build
  // conflict lists. This is the main entry point for initializing PlanContext
  // from a device function before fusion planning.
  void initFusableOpInfoFrom(func::FuncOp func);

  // Compute tile sizes for all fused ops after fusion planning.
  void computeTileSize();

  void addSyncConflict(Operation *a, Operation *b);
  void addCopyConflict(Operation *a, Operation *b);

private:
  // Register a fusable op with its label; computes numLoops/shape/bitWidth.
  void registerAndAnalyzeOp(Operation *op, const std::string &label);

  // Build conflict lists for all fusable ops in `func`.
  void computeConflictLists(func::FuncOp func);
};

} // namespace hfusion
} // namespace mlir

#endif // BISHENGIR_DIALECT_HFUSION_TRANSFORMS_AUTOVECTORIZE_PLANCONTEXT_H
