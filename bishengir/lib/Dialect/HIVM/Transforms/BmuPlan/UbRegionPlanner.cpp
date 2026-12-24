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
#include "bishengir/Dialect/Utils/Util.h"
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
#include "llvm/Support/SaveAndRestore.h"

#include "MemberAnalysis.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/Transforms/BmuPlanAttr.h"
#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>

namespace mlir::hivm::bmu_plan {

namespace {

using BmuBuffer = ::Buffer;

/// Total slices in the UB ring, shared by the dynamic segment and static
/// window.
constexpr int64_t kNumSlices = bmu::kAscend960UbNumSlices;

/// Number of segments of a BMU buffer, i.e. the number of tail fields of the
/// segment register. The encoding lives in the dialect so the verifier and the
/// materializer read it the same way.
constexpr size_t kNumSegments = bmu::kNumBufferSegments;

/// Segment zero supplies the dynamic ring.
constexpr int64_t kPlanSegment = 0;

/// Slices the statically planned members of a buffer may occupy when the module
/// carries no target spec: the A6 spec reserves UbSize = 2555904 bit = 312 KiB,
/// i.e. 39 slices of 8 KiB. The budget is read from the spec at
/// `getStaticWindowBudget`; this is only the fallback for a bare module.
constexpr int64_t kFallbackStaticWindowBudget = 39;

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

/// Keep the address and slot-folding decision for IR emission.
struct Member {
  memref::AllocOp alloc;
  int64_t offsetBytes;
  bool foldMultiBuffer;
};

/// All decisions for one allocation and release per loop iteration.
struct RegionPlan {
  Block *body;
  int64_t footprintSlices;
  SmallVector<Member> members;
  BmuPipe allocPipe;
  BmuPipe freePipe;
};

/// Segment zero rotates. Segment three holds any remaining static slots.
struct SegmentPlan {
  bool needsConfig;
  int64_t dynamicSlices;
  int64_t staticSlices;
};

struct Plan {
  RegionPlan region;
  SegmentPlan segment;
};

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

/// Map a planning veto to the text used in fallback diagnostics.
StringRef stringifyRejectReason(RejectReason reason) {
  switch (reason) {
  case RejectReason::Structural:
    return "the allocation is not structurally claimable (escape, nested "
           "region or dynamic size)";
  case RejectReason::MultiBufferVeto:
    return "the multi-buffer marking is not foldable (loop-carried, preload or "
           "while condition region)";
  case RejectReason::Preload:
    return "preload buffers are live across scopes";
  case RejectReason::NoProducer:
    return "the allocation has no writer pipe";
  case RejectReason::NoReader:
    return "the allocation has no reader to anchor the release on";
  case RejectReason::UnpipedWriter:
    return "the writer carries no pipe of its own (an outlined vector function "
           "or an enclosing region), so the allocation cannot be ordered with "
           "it";
  case RejectReason::UnlocatableWriterPipe:
    return "the writer pipe cannot be located, so the allocation cannot be "
           "ordered with its writer";
  case RejectReason::UnlocatableReaderPipe:
    return "a reader pipe cannot be located, so the release cannot be ordered "
           "against it";
  case RejectReason::BranchPipeConflict:
    return "the two arms of one scf.if write on different pipes and no "
           "unconditional write precedes it, so a single allocation pipe "
           "cannot order them";
  case RejectReason::SegmentInfeasible:
    return "the static remainder does not fit into the reserved window, so the "
           "buffer cannot be split between the ring and the window";
  case RejectReason::LayoutUnavailable:
    return "the folded UB subset has no valid layout";
  case RejectReason::IncompatibleConfig:
    return "the existing ubuf segment configuration is incompatible";
  case RejectReason::SingleSlotRing:
    return "the per-iteration footprint leaves fewer than two slots, so the "
           "iterations cannot overlap";
  default:
    return "";
  }
}

/// PlanMemory's UB budget can be smaller than the hardware ring.
/// Round the target size (bits) down to whole slices before comparing bytes.
int64_t getStaticBudgetBytes(ModuleOp module, int64_t sliceBytes) {
  auto spec = hacc::utils::getNPUTargetSpec(module);
  if (spec) {
    auto size = spec->getSpecForIdentifierEnum(hacc::DeviceSpec::UB_SIZE);
    if (size) {
      int64_t slices =
          cast<IntegerAttr>(size.getValue()).getInt() / 8 / sliceBytes;
      if (slices > 0)
        return std::min(slices, kNumSlices) * sliceBytes;
    }
  }
  return kFallbackStaticWindowBudget * sliceBytes;
}

/// Segment 3 reserves the static tail only when static slots remain.
std::array<int64_t, kNumSegments> getSegmentTails(int64_t capacity,
                                                  int64_t window) {
  int64_t end = window ? capacity : kNumSlices;
  return {capacity, end, end, kNumSlices};
}

struct SegmentConfig {
  Operation *setup = nullptr;
  std::optional<std::array<int64_t, kNumSegments>> tails;
};

/// A missing setup can be emitted. A present setup without valid tails
/// (including duplicate or nested writes) prevents reuse for every loop.
SegmentConfig collectSegmentConfig(func::FuncOp funcOp) {
  SegmentConfig config;
  funcOp.walk([&](bmu::BMUSetSegmOp setup) {
    if (setup.getBuffer() != BmuBuffer::UB)
      return WalkResult::advance();
    if (config.setup) {
      config.tails.reset();
      return WalkResult::interrupt();
    }
    config.setup = setup;
    if (setup->getBlock() == &funcOp.getBody().front())
      if (auto value = getConstantInt(setup.getValue()))
        config.tails = bmu::decodeSegmentTails(*value, kNumSlices);
    return WalkResult::advance();
  });
  return config;
}

/// Keep the original cost even when a previous candidate folded this buffer.
struct Allocation {
  memref::AllocOp alloc;
  int64_t staticBytes;
};

struct LoopMembers {
  SmallVector<MemberAccess> accesses;
  int64_t staticBytes = 0;
};

/// Share function-wide analysis and target limits across candidate loops.
/// Each attempt builds its own plan without modifying the IR or slot costs.
class UbRegionPlanner {
public:
  UbRegionPlanner(MemLivenessAnalysis &liveness, ArrayRef<UbAllocation> allocs,
                  int64_t sliceBytes)
      : liveness(liveness), dominance(liveness.getFunction()),
        analyzer(liveness, dominance), sliceBytes(sliceBytes),
        alignment(hivm::detail::getBmuWindowAlignmentBytes(
            liveness.getFunction()->getParentOfType<ModuleOp>(),
            BmuBuffer::UB)),
        staticBudgetBytes(getStaticBudgetBytes(
            liveness.getFunction()->getParentOfType<ModuleOp>(), sliceBytes)),
        config(collectSegmentConfig(liveness.getFunction())) {
    for (auto allocation : allocs)
      allocations.push_back(
          {allocation.alloc, getStaticAllocationBytes(allocation)});
  }

  /// Return the first feasible plan, reporting the last veto if none fit.
  std::optional<Plan> plan(ArrayRef<LoopCandidate> loops) {
    RejectReason reason = RejectReason::None;
    for (const auto &loop : loops) {
      auto result = tryLoop(loop.body);
      if (auto *plan = std::get_if<Plan>(&result))
        return std::move(*plan);
      reason = std::get<RejectReason>(result);
    }
    if (reason != RejectReason::None)
      liveness.getFunction().emitRemark()
          << "bmu plan: " << stringifyRejectReason(reason)
          << " for the ubuf buffer; keeping the static plan for it";
    return std::nullopt;
  }

private:
  /// Use the same layout for the capacity check and the emitted addresses.
  std::variant<Plan, RejectReason> tryLoop(Block *body) {
    auto result = analyzeMembers(body);
    if (auto *reason = std::get_if<RejectReason>(&result))
      return *reason;
    auto &members = std::get<LoopMembers>(result);
    auto region = planRegion(body, members.accesses);
    if (!region)
      return RejectReason::LayoutUnavailable;
    auto segment =
        planSegment(body, region->footprintSlices, members.staticBytes);
    if (auto *reason = std::get_if<RejectReason>(&segment))
      return *reason;
    return Plan{std::move(*region), std::get<SegmentPlan>(segment)};
  }

  /// Analyze only allocations directly in this loop. Charge every other slot
  /// at its original size, including rejected allocations in this body.
  std::variant<LoopMembers, RejectReason> analyzeMembers(Block *body) {
    LoopMembers members;
    RejectReason reason = RejectReason::None;
    for (auto [alloc, bytes] : allocations) {
      if (alloc->getBlock() == body) {
        if (auto access = analyzer.analyze(alloc, reason)) {
          members.accesses.push_back(std::move(*access));
          continue;
        }
      }
      // Each charge is capped at the ring size, so the sum fits.
      members.staticBytes =
          std::min(kNumSlices * sliceBytes, members.staticBytes + bytes);
    }
    if (members.accesses.empty())
      return reason;
    // Vector operations already execute in order. Keep looking for a loop
    // with cross-pipe overlap, but retain vector scratch in mixed regions.
    if (llvm::all_of(members.accesses, [](const MemberAccess &access) {
          return access.vectorOnly;
        }))
      return RejectReason::None;
    return members;
  }

  /// Every selected member passed the folding checks. Present one slot per
  /// member only during subset planning, including on failed attempts.
  std::optional<NamespacePlanResult>
  planFoldedLayout(ArrayRef<Value> members, uint64_t budgetBits) const {
    auto &slots = liveness.buffer2MultiNum;
    llvm::SaveAndRestore restore(slots, decltype(liveness.buffer2MultiNum){});
    return PlanNamespaceOfLocalBuffer(liveness, AddressSpace::UB, members,
                                      budgetBits);
  }

  /// PlanMemory supplies the byte offsets and the footprint of one iteration.
  std::optional<RegionPlan> planRegion(Block *body,
                                       ArrayRef<MemberAccess> members) const {
    auto memberValues =
        llvm::map_to_vector(members, [](const MemberAccess &member) -> Value {
          return member.alloc->getResult(0);
        });
    uint64_t sliceBits = static_cast<uint64_t>(sliceBytes) * 8;
    auto subset = planFoldedLayout(memberValues, kNumSlices * sliceBits);
    if (!subset)
      return std::nullopt;

    // Prefer the earliest unconditional producer and release on MTE3
    // whenever a store reads the region.
    const MemberAccess *first = &members.front();
    const MemberAccess *last = &members.front();
    std::optional<std::pair<int64_t, BmuPipe>> unconditional;
    bool hasStoreReader = false;
    SmallVector<Member> planned;
    for (const MemberAccess &member : members) {
      Value value = member.alloc->getResult(0);
      planned.push_back({member.alloc,
                         static_cast<int64_t>(subset->offsetsBytes.at(value)),
                         liveness.buffer2MultiNum.contains(value)});
      hasStoreReader |= member.hasStoreReader;
      if (member.unconditionalWriter &&
          (!unconditional ||
           member.unconditionalWriter->first < unconditional->first))
        unconditional = member.unconditionalWriter;
      if (member.firstAccess < first->firstAccess)
        first = &member;
      if (member.lastAccess > last->lastAccess)
        last = &member;
    }

    int64_t footprint = llvm::divideCeil(subset->footprintBits, sliceBits);
    return RegionPlan{body, footprint, std::move(planned),
                      unconditional ? unconditional->second : first->pipe,
                      hasStoreReader ? BmuPipe::PIPE_MTE3 : last->freePipe};
  }

  /// Reuse only a matching setup that dominates the chosen loop.
  std::variant<SegmentPlan, RejectReason>
  planSegment(Block *body, int64_t footprint, int64_t staticBytes) const {
    auto capacity = getLoopCapacity(footprint, staticBytes);
    if (!capacity)
      return staticBytes ? RejectReason::SegmentInfeasible
                         : RejectReason::SingleSlotRing;
    int64_t window = staticBytes ? kNumSlices - *capacity : 0;
    if (config.setup) {
      auto &entry = liveness.getFunction().getBody().front();
      Operation *anchor = entry.findAncestorOpInBlock(*body->getParentOp());
      if (config.tails != getSegmentTails(*capacity, window) || !anchor ||
          !config.setup->isBeforeInBlock(anchor))
        return RejectReason::IncompatibleConfig;
    }
    return SegmentPlan{!config.setup, *capacity, window};
  }

  /// Leave room for two iterations and the aligned static window.
  std::optional<int64_t> getLoopCapacity(int64_t footprint,
                                         int64_t staticBytes) const {
    if (footprint <= 0 || footprint > kNumSlices / 2)
      return std::nullopt;
    if (staticBytes > staticBudgetBytes)
      return std::nullopt;

    int64_t capacity = kNumSlices / footprint * footprint;
    while (capacity >= 2 * footprint) {
      if (!staticBytes || staticBytes <= hivm::detail::getBmuUsableWindowBytes(
                                             BmuBuffer::UB, capacity,
                                             kNumSlices, sliceBytes, alignment))
        return capacity;
      capacity -= footprint;
    }
    return std::nullopt;
  }

  /// Charge the original aligned slots even if a previous attempt folded them.
  int64_t getStaticAllocationBytes(UbAllocation allocation) const {
    auto alloc = allocation.alloc;
    int64_t rawBytes = allocation.bytes;
    // Aligning up can overflow just as the multiply can; the cap below is what
    // the window check can act on anyway.
    if (rawBytes > INT64_MAX - alignment)
      return kNumSlices * sliceBytes;
    int64_t slotBytes = llvm::alignTo(rawBytes, alignment);
    int64_t multiNum = 1;
    if (auto multi = liveness.buffer2MultiNum.find(alloc.getResult());
        multi != liveness.buffer2MultiNum.end())
      multiNum = std::max<int64_t>(1, multi->second);
    // The whole ring is the largest charge the check can ever accept, so cap
    // every allocation there: it keeps the per-allocation multiply and the
    // running sum below from overflowing for any input.
    if (slotBytes > (kNumSlices * sliceBytes) / multiNum)
      return kNumSlices * sliceBytes;
    return slotBytes * multiNum;
  }

  MemLivenessAnalysis &liveness;
  DominanceInfo dominance;
  MemberAnalyzer analyzer;
  int64_t sliceBytes;
  int64_t alignment;
  int64_t staticBudgetBytes;
  SegmentConfig config;
  SmallVector<Allocation> allocations;
};

/// Finish analysis before rewriting the IR invalidates liveness and dominance.
std::optional<Plan> selectLoopPlan(func::FuncOp funcOp) {
  // Screen for UB and for allocations that liveness cannot analyse.
  SmallVector<UbAllocation> ubAllocs;
  if (!collectAllocations(funcOp, ubAllocs))
    return std::nullopt;
  MemLivenessAnalysis liveness(funcOp, MemPlanMode::LOCAL_MEM_PLAN,
                               /*disableTightlyCoupledBufferReuse=*/false,
                               PlanMemoryUBCopyBankMode::OFF, /*randomSeed=*/0,
                               /*enableMmadL0Planning=*/false);
  liveness.build();
  if (hasTightlyCoupledBuffer(liveness)) {
    funcOp.emitRemark()
        << "bmu plan: the function uses a tightly coupled cross-core buffer, "
           "whose halves must share one address; keeping the static plan";
    return std::nullopt;
  }
  std::optional<int64_t> sliceBytes =
      getSliceBytes(funcOp->getParentOfType<ModuleOp>());
  if (!sliceBytes) {
    funcOp.emitRemark() << "bmu plan: the UB ring slice size is unknown; "
                           "keeping the static plan";
    return std::nullopt;
  }

  auto loops = collectLoops(ubAllocs);
  if (loops.empty())
    return std::nullopt;

  return UbRegionPlanner(liveness, ubAllocs, *sliceBytes).plan(loops);
}

/// Drop the `hivm.multi_buffer` marking of a folded buffer. The marking is what
/// the planner expands into slots and what `EnableMultiBuffer` dispatches on,
/// so removing it plans one slot and skips the slot-rotation lowering; a mark
/// that carries other annotations keeps them.
void eraseMultiBufferMarking(Value buffer) {
  SmallVector<Operation *> marks;
  for (Operation *user : buffer.getUsers())
    if (auto mark = dyn_cast<annotation::MarkOp>(user);
        mark && mark->hasAttr(hivm::MultiBufferAttr::name))
      marks.push_back(mark);
  for (Operation *mark : marks) {
    mark->removeAttr(hivm::MultiBufferAttr::name);
    // Once the slot count is gone, a mark that carries nothing but the default
    // memory effect is a no-op; keep it when it still annotates the buffer with
    // keys or values.
    bool onlyDefaultEffect =
        mark->getNumOperands() <= 1 && !mark->hasAttr("keys") &&
        llvm::all_of(mark->getAttrs(), [](NamedAttribute attr) {
          return attr.getName().getValue() == "effects";
        });
    if (onlyDefaultEffect)
      mark->erase();
  }
}

/// Write a segment configuration only when no compatible setup exists.
void emitSegmentConfig(func::FuncOp funcOp, const SegmentPlan &claimed) {
  if (!claimed.needsConfig)
    return;
  Block &entryBlock = funcOp.getBody().front();
  OpBuilder builder(funcOp.getContext());
  builder.setInsertionPointToStart(&entryBlock);
  auto tails = getSegmentTails(claimed.dynamicSlices, claimed.staticSlices);
  auto value = builder.create<arith::ConstantOp>(
      funcOp.getLoc(), builder.getI64IntegerAttr(bmu::packSegmentTails(tails)));
  builder.create<bmu::BMUSetSegmOp>(
      funcOp.getLoc(), value,
      bmu::BufferAttr::get(funcOp.getContext(), BmuBuffer::UB));
}

/// Replace claimed allocs with pointer casts of their region-relative
/// addresses.
void emitRegionMembers(OpBuilder &builder, bmu::BMURegionAllocOp region,
                       ArrayRef<Member> members) {
  auto i64Type = builder.getI64Type();
  for (const Member &member : members) {
    memref::AllocOp memberAlloc = member.alloc;
    Location memberLoc = memberAlloc.getLoc();
    auto memrefType = cast<MemRefType>(memberAlloc.getType());
    // Keep the address in the anchor block and shorten its live range.
    Block *block = memberAlloc->getBlock();
    Operation *anchor = block->getTerminator();
    for (Operation *user : memberAlloc.getResult().getUsers()) {
      Operation *owner = block->findAncestorOpInBlock(*user);
      if (owner && owner->isBeforeInBlock(anchor))
        anchor = owner;
    }
    builder.setInsertionPoint(anchor);
    auto address = builder.create<bmu::BMURegionAddrOp>(
        memberLoc, i64Type, region.getRegion(),
        builder.getI64IntegerAttr(member.offsetBytes));
    builder.setInsertionPointAfter(address);
    auto view = builder.create<hivm::PointerCastOp>(memberLoc, memrefType,
                                                    address.getAddr());

    memberAlloc.getResult().replaceAllUsesWith(view.getResult());
    memberAlloc.erase();
  }
}

/// Emit one region with the exact stride and pipes selected during planning.
void emitBlockRegion(const RegionPlan &plan) {
  MLIRContext *context = plan.body->getParentOp()->getContext();
  OpBuilder builder(context);
  builder.setInsertionPointToStart(plan.body);
  memref::AllocOp firstAlloc = plan.members.front().alloc;
  auto region = builder.create<bmu::BMURegionAllocOp>(
      firstAlloc.getLoc(), bmu::RegionType::get(context),
      builder.getI64IntegerAttr(plan.footprintSlices),
      bmu::BufferAttr::get(context, BmuBuffer::UB),
      bmu::PipeAttr::get(context, plan.allocPipe),
      builder.getI64IntegerAttr(kPlanSegment));
  emitRegionMembers(builder, region, plan.members);
  builder.setInsertionPoint(plan.body->getTerminator());
  builder.create<bmu::BMURegionFreeOp>(
      region.getLoc(), region.getRegion(),
      bmu::PipeAttr::get(context, plan.freePipe));
}

/// Drop only the markings for slots folded by the selected plan.
void applyPlan(func::FuncOp funcOp, const Plan &claimed) {
  funcOp->setAttr(hivm::util::kBmuPlannedAttr,
                  UnitAttr::get(funcOp.getContext()));
  for (const Member &member : claimed.region.members)
    if (member.foldMultiBuffer)
      eraseMultiBufferMarking(member.alloc->getResult(0));

  emitSegmentConfig(funcOp, claimed.segment);
  emitBlockRegion(claimed.region);
}

} // namespace

void planUbRegion(func::FuncOp funcOp) {
  if (auto plan = selectLoopPlan(funcOp))
    applyPlan(funcOp, *plan);
}

} // namespace mlir::hivm::bmu_plan

bool mlir::hivm::util::isBmuPlannedBuffer(Value buffer) {
  auto isRegionCast = [](PointerCastOp cast) {
    return cast && cast.getAddrs().size() == 1 &&
           isa_and_nonnull<bmu::BMURegionAddrOp, bmu::BMUAllocRegionImmOp>(
               cast.getSingleAddr().getDefiningOp());
  };
  if (auto cast = buffer.getDefiningOp<PointerCastOp>())
    return isRegionCast(cast);

  // Scratch may be a view. Stop at each region cast so a mixed set of
  // static and dynamic sources cannot be mistaken for a planned buffer.
  auto isRoot = [&](Value v) {
    return isRegionCast(v.getDefiningOp<PointerCastOp>());
  };
  auto roots = mlir::utils::tracebackMemRefVecByTargetFn(buffer, isRoot);
  return llvm::all_of(roots, isRoot);
}
