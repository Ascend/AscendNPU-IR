//===- UbRegionPlanner.cpp - Plan UB regions for repeating loops ----------===//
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
//
// Select at most one repeating loop per device entry. Try inner loops first,
// without changing the IR. The selected subset layout supplies both the byte
// offsets and the ring stride. All other UB slots retain their static charge.
//
//===----------------------------------------------------------------------===//

#include "UbRegionPlanner.h"
#include "bishengir/Dialect/BMU/IR/BMU.h"
#include "bishengir/Dialect/HACC/IR/HACCInterfaces.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/BmuLayout.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Transforms/PlanMemory/PlanMemory.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>

namespace mlir::hivm::bmu_plan {

namespace {

using BmuBuffer = ::Buffer;
struct UbAllocation {
  memref::AllocOp alloc;
  int64_t bytes;
};

/// Get the target UB slice size used by the BMU capacity verifier.
std::optional<int64_t> getSliceBytes(ModuleOp module) {
  // Physical UB geometry requires an explicit Ascend960 target.
  int64_t sliceBytes =
      static_cast<int64_t>(bmu::getBufferSliceBytes(module, BmuBuffer::UB));
  if (sliceBytes <= 0)
    return std::nullopt;
  return sliceBytes;
}

/// True when the function uses a tightly coupled buffer: an AIC and an AIV
/// allocation of one cross-core buffer that have to end up at the same address.
/// The ring is per buffer and per core, so claiming one half of such a pair
/// would break the pairing; the whole function keeps the static plan.
bool hasTightlyCoupledBuffer(MemLivenessAnalysis &liveness) {
  for (auto &entry : liveness.bufferInfos)
    if (entry.second.cvMixId >= 0)
      return true;
  return false;
}

/// Collect UB allocations and validate all allocations before liveness.
/// Return false when the function has no UB or cannot be analysed.
bool collectAllocations(func::FuncOp funcOp,
                        SmallVectorImpl<UbAllocation> &ubAllocs) {
  bool analysable = true;
  bool hasAddressedUb = false;
  bool hasUbReservation = false;
  funcOp.walk([&](Operation *op) {
    // Manual reservations share the ring cursor and invalidate our stride.
    // A standalone set_segm can still be reused after checking its split.
    if (isa<bmu::BMURegionAllocOp, bmu::BMUAllocRegionImmOp, bmu::BMUAllocImmOp,
            bmu::BMUAllocRegOp>(op)) {
      auto buffer = op->getAttrOfType<bmu::BufferAttr>("buffer");
      hasUbReservation |= !buffer || buffer.getValue() == BmuBuffer::UB;
      return;
    }
    if (auto view = dyn_cast<hivm::PointerCastOp>(op)) {
      hasAddressedUb |= hivm::getOptionalHIVMAddressSpace(
                            view.getResult().getType()) == AddressSpace::UB;
      return;
    }
    auto alloc = dyn_cast<memref::AllocOp>(op);
    if (!alloc)
      return;
    auto space = hivm::getOptionalHIVMAddressSpace(alloc.getType());
    if (space != AddressSpace::UB) {
      analysable &= (space == AddressSpace::L1 || space == AddressSpace::L0C) &&
                    alloc.getDynamicSizes().empty();
      return;
    }
    // Both planners pack dense allocations. Validate once before liveness
    // and retain the original size for static slot accounting.
    auto bytes = hivm::detail::getBmuViewBytes(alloc.getType());
    analysable &= alloc.getDynamicSizes().empty() &&
                  alloc.getType().getLayout().isIdentity() && bytes &&
                  *bytes > 0;
    ubAllocs.push_back({alloc, bytes.value_or(0)});
  });
  if (ubAllocs.empty() || hasUbReservation)
    return false;

  // Planner liveness cannot size dynamic allocs or handle all address spaces.
  // Leave such inputs to PlanMemory's diagnostics instead of failing here.
  if (!analysable) {
    funcOp.emitRemark()
        << "bmu plan: the function contains an allocation outside the planned "
           "spaces or with a dynamic size or unsupported layout, so the whole "
           "function keeps the static plan";
    return false;
  }
  // PlanMemory assigns offsets for the unplaced allocations. Existing UB
  // slots are outside that placement, so their joint static layout cannot be
  // proven safe even when their current addresses are literal constants.
  if (hasAddressedUb) {
    funcOp.emitRemark() << "bmu plan: the function contains a preassigned UB "
                           "address; keeping the static plan";
    return false;
  }
  return true;
}

struct Plan {};

/// Constant integer that `value` is defined as, or std::nullopt.
std::optional<int64_t> getConstantInt(Value value) {
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return std::nullopt;
  auto attr = dyn_cast<IntegerAttr>(constant.getValue());
  if (!attr || attr.getValue().getBitWidth() > 64)
    return std::nullopt;
  return attr.getInt();
}

/// Only skip a loop when its bounds or the adaptive short-path guard
/// establish that there is no next iteration to overlap.
bool isKnownAtMostOneIteration(scf::ForOp loop) {
  auto step = getConstantInt(loop.getStep());
  if (!step || *step <= 0)
    return false;
  auto lower = getConstantInt(loop.getLowerBound());
  auto upper = getConstantInt(loop.getUpperBound());
  if (lower && upper) {
    // Ordered signed endpoints may be nearly 2^64 apart.
    return *upper <= *lower ||
           static_cast<uint64_t>(*upper) - static_cast<uint64_t>(*lower) <=
               static_cast<uint64_t>(*step);
  }

  // The adaptive path tests (upper - lower) <= step in the then branch.
  // Match the exact SSA bounds; a cast may truncate the tested range.
  auto guard = dyn_cast<scf::IfOp>(loop->getParentOp());
  if (!guard || loop->getBlock() != guard.thenBlock())
    return false;
  auto cmp = guard.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::sle)
    return false;
  auto range = cmp.getLhs().getDefiningOp<arith::SubIOp>();
  auto limit = getConstantInt(cmp.getRhs());
  return range && range.getLhs() == loop.getUpperBound() &&
         range.getRhs() == loop.getLowerBound() && limit && *limit >= 0 &&
         *limit <= *step;
}

/// A candidate owns only allocations made directly in its loop body.
struct LoopCandidate {
  Block *body;
  unsigned depth;
};

/// Prefer inner loops. Equal-depth candidates retain allocation traversal
/// order.
SmallVector<LoopCandidate> collectLoops(ArrayRef<UbAllocation> allocs) {
  SmallVector<LoopCandidate> loops;
  DenseSet<Block *> seen;
  for (auto allocation : allocs) {
    auto alloc = allocation.alloc;
    Block *body = alloc->getBlock();
    Operation *loop = body->getParentOp();
    if (!isa_and_nonnull<LoopLikeOpInterface>(loop) ||
        !seen.insert(body).second)
      continue;
    if (auto forOp = dyn_cast<scf::ForOp>(loop))
      if (isKnownAtMostOneIteration(forOp))
        continue;
    unsigned depth = 0;
    for (Operation *parent = loop->getParentOp(); parent;
         parent = parent->getParentOp())
      depth += isa<LoopLikeOpInterface>(parent);
    loops.push_back({body, depth});
  }
  llvm::stable_sort(loops, [](const LoopCandidate &a, const LoopCandidate &b) {
    return a.depth > b.depth;
  });
  return loops;
}

/// Keep candidates static until the complete loop plan is available.
std::optional<Plan> tryLoop(Block *body) { return std::nullopt; }

/// Try deeper loops first and report the last rejection if all fail.
/// Keep the original slot charges across retries, including folded members.
std::optional<Plan> selectLoopPlan(func::FuncOp funcOp,
                                   ArrayRef<UbAllocation> allocs,
                                   MemLivenessAnalysis &liveness) {
  std::optional<int64_t> sliceBytes =
      getSliceBytes(funcOp->getParentOfType<ModuleOp>());
  if (!sliceBytes) {
    funcOp.emitRemark() << "bmu plan: the UB ring slice size is unknown; "
                           "keeping the static plan";
    return std::nullopt;
  }

  auto loops = collectLoops(allocs);
  if (loops.empty())
    return std::nullopt;
  for (const auto &loop : loops)
    if (auto plan = tryLoop(loop.body))
      return plan;
  return std::nullopt;
}
void applyPlan(func::FuncOp funcOp, const Plan &claimed,
               MemLivenessAnalysis &liveness) {}

} // namespace

/// Analyze the original function before rewriting the selected loop.
void planUbRegion(func::FuncOp funcOp) {
  // Screen for UB and for allocations that liveness cannot analyse.
  SmallVector<UbAllocation> ubAllocs;
  if (!collectAllocations(funcOp, ubAllocs))
    return;
  MemLivenessAnalysis liveness(funcOp, MemPlanMode::LOCAL_MEM_PLAN,
                               /*disableTightlyCoupledBufferReuse=*/false,
                               PlanMemoryUBCopyBankMode::OFF, /*randomSeed=*/0,
                               /*enableMmadL0Planning=*/false);
  liveness.build();
  if (hasTightlyCoupledBuffer(liveness)) {
    funcOp.emitRemark()
        << "bmu plan: the function uses a tightly coupled cross-core buffer, "
           "whose halves must share one address; keeping the static plan";
    return;
  }
  if (auto claimed = selectLoopPlan(funcOp, ubAllocs, liveness))
    applyPlan(funcOp, *claimed, liveness);
}

} // namespace mlir::hivm::bmu_plan
