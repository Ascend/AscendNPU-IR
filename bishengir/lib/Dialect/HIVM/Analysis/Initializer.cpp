//===- Initializer.cpp ----------------------------------------------------===//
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

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Analysis/DimensionAnalyzer.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"

using namespace mlir;
using namespace mlir::hivm;
using namespace mlir::utils::debugger;

#define DEBUG_TYPE "dimension-analyzer-initialize"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define DBGSNL() (llvm::dbgs() << "\n")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir {
namespace hivm {
namespace detail {

DimensionAnalyzer::DimensionAnalyzer(Operation *op, int64_t tilingSize)
    : DimensionAnalyzerBase(op), tilingSize(tilingSize) {
  options.registerBased = true;
  assert(tilingSize > 0 && "Tiling Size must be positive integer");
}

LogicalResult DimensionAnalyzer::initialize() {
  loadViews.clear();
  storeViews.clear();
  if (failed(DimensionAnalyzerBase::initialize()))
    return failure();
  isRegbased = hacc::utils::isRegBasedArch(op_->getParentOfType<ModuleOp>());
  propagateConnection();
  spreadConnection();
  markDimensions();
  transferDimMark();
  // find() collapses distinct indices onto one parent, and the same
  // representative can be recorded more than once. Union those lists in
  // first-seen order so each parent appears once.
  llvm::MapVector<int, llvm::SetVector<int64_t>> uniqueUpdates;
  for (auto &[rep, indices] : invalidUpdates) {
    auto &uniqueIndices = uniqueUpdates[structuralDsu_->find(rep)];
    for (auto idx : indices)
      uniqueIndices.insert(structuralDsu_->find(idx));
  }
  invalidUpdates.clear();
  for (auto &[rep, uniqueIndices] : uniqueUpdates)
    invalidUpdates.emplace_back(
        rep, DimensionIndex(uniqueIndices.begin(), uniqueIndices.end()));
  LDBG("InvalidUpdates: ");
  for ([[maybe_unused]] auto &[rep, indices] : invalidUpdates) {
    LLVM_DEBUG({
      llvm::dbgs() << rep << ' ' << utils::debugger::to_string(indices) << '\n';
    });
  }
  return success();
}

void DimensionAnalyzer::initializeStructures() {
  DimensionAnalyzerBase::initializeStructures();
  for (Block &block : op_->getRegion(0)) {
    LLVM_DEBUG(llvm::dbgs() << "Processing Block\n");

    // FLATTEN-IN
    // Process block arguments
    for (BlockArgument arg : block.getArguments()) {
      if (isa<MemRefType>(arg.getType())) {
        processArgument(arg);
      }
    }

    // Process args of some knowing operations as an opener
    // operations
    block.walk([&](Operation *op) {
      if (isa<memref::AllocOp, memref::AllocaOp>(op)) {
        Value result = op->getResult(0);
        if (isa<MemRefType>(result.getType())) {
          LLVM_DEBUG(llvm::dbgs() << "Putting " << result << " in arguments "
                                  << "\n";);
          processArgument(result);
        }
      }
    });
    block.walk([&](Operation *op) {
      if (isa<hivm::StoreOp>(op)) {
        outList_.push_back(op);
      }
    });
  }

  assert(dimensionAllocation_ == ssize_t(argumentList_.size()) &&
         "Inconsistency in argumentList_");
}

int64_t DimensionAnalyzer::allocateArguments(int rank,
                                             ArrayRef<int64_t> dimensionRef) {
  auto startingIdx = argumentTotalLength_;
  DimensionAnalyzerBase::allocateArguments(rank, dimensionRef);
  exclusiveDimIdx.resize(argumentTotalLength_);
  for (int64_t i = 0; i < rank; ++i) {
    int64_t currentIndex = startingIdx + i;
    for (int64_t j = 0; j < rank; ++j) {
      if (i == j)
        continue;
      int64_t exclusiveIndex = startingIdx + j;
      exclusiveDimIdx[currentIndex].insert(exclusiveIndex);
    }
  }
  return startingIdx;
}

} // namespace detail
} // namespace hivm
} // namespace mlir
