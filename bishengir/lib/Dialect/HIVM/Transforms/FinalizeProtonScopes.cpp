//===- FinalizeProtonScopes.cpp - Finalize per-core Proton scopes ---------===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
//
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

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVMProtonOps.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>

namespace mlir {
#define GEN_PASS_DEF_FINALIZEPROTONSCOPES
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {
struct OpenScope {
  Operation *start;
  uint32_t endRegionId;
  bool hasWork = false;
};
} // namespace

static std::optional<int64_t> getRegionId(Operation &op) {
  auto custom = dyn_cast<hivm::CustomOp>(op);
  if (!custom ||
      custom.getName() != hivm::CustomOp::kBuiltinProtonScopeBoundaryName)
    return std::nullopt;
  // The builtin verifier requires a constant 12-bit ID.
  return getConstantIntValue(custom.getInputs().front());
}

static bool isScopeBookkeeping(Operation &op) {
  if (isa<hivm::AnchorOp, annotation::MarkOp>(op))
    return true;
  if (!op.hasTrait<OpTrait::ConstantLike>())
    return false;
  auto users = op.getUsers();
  return std::all_of(users.begin(), users.end(), [](Operation *user) {
    return isa<annotation::MarkOp>(user) || getRegionId(*user).has_value();
  });
}

static bool countsAsScopeWork(Operation &op) {
  // After splitting, an scf.if with no results may contain only anchors and
  // empty yields.
  // Its branches contribute work directly to the enclosing scope.
  if (isa<scf::IfOp>(op))
    return op.getNumResults() != 0;
  if (isa<scf::YieldOp>(op))
    return op.getNumOperands() != 0;
  return !isScopeBookkeeping(op);
}

// Older HIVM carries the drain as an explicit boundary after the outer end.
static Operation *getFollowingDrain(Operation &end) {
  const auto blockEnd = end.getBlock()->end();
  if (auto next = std::find_if_not(std::next(end.getIterator()), blockEnd,
                                   isScopeBookkeeping);
      next != blockEnd && getRegionId(*next) == proton::kOuterScopeDrain)
    return &*next;
  return nullptr;
}

static void materializeOuterDrain(CustomOp end, IRRewriter &rewriter) {
  if (!end->hasAttr(ProtonOuterDrainAttr::name))
    return;
  rewriter.modifyOpInPlace(
      end, [&] { end->removeAttr(ProtonOuterDrainAttr::name); });
  if (getFollowingDrain(*end))
    return;

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointAfter(end);
  Value id = rewriter.create<arith::ConstantIntOp>(
      end.getLoc(), proton::kOuterScopeDrain, 32);
  IRMapping mapping;
  mapping.map(end.getInputs().front(), id);
  rewriter.clone(*end, mapping);
}

// Proton pairs start and end in the same block. Analyze the final per-core
// body before library-call conversion loses the builtin and its constant ID.
static LogicalResult
collectEmptyProtonScopes(Block &block, SmallVectorImpl<OpenScope> &openScopes,
                         SmallVectorImpl<Operation *> &toErase) {
  // Nested work can keep an enclosing scope alive, but its end must be in the
  // same block as its start.
  const size_t entryDepth = openScopes.size();
  for (Operation &op : block) {
    const auto regionId = getRegionId(op);
    // A drain already present between start and end executes inside the
    // measured interval and keeps that scope alive.
    if (!regionId || *regionId == proton::kOuterScopeDrain) {
      if (!openScopes.empty() && countsAsScopeWork(op))
        openScopes.back().hasWork = true;
      const auto collectNestedBlock = [&](Block &nested) {
        return succeeded(collectEmptyProtonScopes(nested, openScopes, toErase));
      };
      for (Region &region : op.getRegions()) {
        if (!std::all_of(region.begin(), region.end(), collectNestedBlock))
          return failure();
      }
      continue;
    }

    const uint32_t scopeId = *regionId & (proton::kMaxScopeCount - 1);
    if (scopeId >= proton::kMaxInstrumentedScopeCount)
      return failure();
    if (*regionId == proton::getStartRegionId(scopeId)) {
      openScopes.push_back({&op, proton::getEndRegionId(scopeId)});
      continue;
    }

    if (openScopes.size() == entryDepth ||
        *regionId != openScopes.back().endRegionId)
      return failure();
    const OpenScope scope = openScopes.pop_back_val();
    if (scope.hasWork) {
      if (!openScopes.empty())
        openScopes.back().hasWork = true;
      continue;
    }

    toErase.append({scope.start, &op});
    if (openScopes.empty()) {
      if (Operation *drain = getFollowingDrain(op))
        toErase.push_back(drain);
    }
  }
  return success(openScopes.size() == entryDepth);
}

static void eraseEmptyScopes(func::FuncOp func, IRRewriter &rewriter) {
  SmallVector<Operation *> toErase;
  // A malformed pair in any block invalidates all removals in this function.
  for (Block &block : func.getBody()) {
    SmallVector<OpenScope> openScopes;
    if (failed(collectEmptyProtonScopes(block, openScopes, toErase)))
      return;
  }
  std::for_each(toErase.begin(), toErase.end(),
                [&](Operation *op) { rewriter.eraseOp(op); });
}

namespace {
struct FinalizeProtonScopes
    : impl::FinalizeProtonScopesBase<FinalizeProtonScopes> {
  void runOnOperation() override {
    ModuleOp module = getOperation();
    bool isRegBase = hacc::utils::isRegBasedArch(module);
    IRRewriter rewriter(&getContext());
    module.walk([&](func::FuncOp func) {
      // Match the functions selected by HIVMToStandard on this target.
      if (!isRegBase && !hacc::utils::isDevice(func))
        return;
      auto hasBoundary = func.walk([](CustomOp op) {
        return op.getName() == CustomOp::kBuiltinProtonScopeBoundaryName
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      });
      if (!hasBoundary.wasInterrupted())
        return;
      eraseEmptyScopes(func, rewriter);
      func.walk([&](CustomOp op) { materializeOuterDrain(op, rewriter); });
    });
  }
};
} // namespace

std::unique_ptr<Pass> mlir::hivm::createFinalizeProtonScopesPass() {
  return std::make_unique<FinalizeProtonScopes>();
}
