//===------------- MemInfo.cpp ---- Graph Sync Solver ---------------------===//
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

#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/MemInfo.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/Utility.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/ValueBoundsOpInterface.h"
#include "llvm/Support/ErrorHandling.h"
#include <cstdint>
#include <optional>

using namespace mlir;
using namespace hivm::syncsolver;

namespace mlir::hivm::syncsolver {

std::optional<FuncArgInfo> FuncArgInfo::tryGet(Value value) {
  auto blockArg = dyn_cast_if_present<BlockArgument>(value);
  if (!blockArg) {
    return {};
  }
  auto *block = blockArg.getOwner();
  if (!block) {
    return {};
  }
  auto *region = block->getParent();
  if (!region) {
    return {};
  }
  auto *parentOp = region->getParentOp();
  if (!parentOp) {
    return {};
  }
  auto parentFuncOp = dyn_cast<func::FuncOp>(parentOp);
  if (!parentFuncOp) {
    return {};
  }
  auto funcArgInfo = FuncArgInfo(parentFuncOp, blockArg);
  funcArgInfo.isWorkSpace = isWorkSpaceFuncArgument(parentFuncOp, blockArg);
  return funcArgInfo;
}

std::optional<PointerLikeInfo>
PointerLikeInfo::tryGet(hivm::PointerCastOp pointerCastOp) {
  PointerLikeInfo pointerLikeInfo(pointerCastOp);
  pointerLikeInfo.addresses = getAddresses(pointerCastOp.getAddrs());
  pointerLikeInfo.allocateSize = GetBufferBitSize(pointerCastOp.getResult());
  if (!pointerLikeInfo.allocateSize.has_value()) {
    pointerCastOp.emitError("unknown buffer size");
    llvm::report_fatal_error("unknown buffer size");
  }
  if (auto spaceAttr = GetBufferSpaceAttr(pointerCastOp.getResult())) {
    pointerLikeInfo.addressSpace = spaceAttr->getAddressSpace();
  }
  if (auto parentLoop = mlir::hivm::getParentLoop(pointerCastOp.getResult())) {
    pointerLikeInfo.parentLoop = parentLoop;
  }
  if (utils::getAnnotateOpWithAttr(pointerCastOp.getResult(),
                                   hivm::HIVMTightlyCoupledBufferAttr::name)) {
    pointerLikeInfo.isTightlyCoupledBuffer = true;
  }
  return pointerLikeInfo;
}

std::optional<PointerLikeInfo> PointerLikeInfo::tryGet(
    bishengir::memref_ext::AllocWorkspaceOp allocWorkspaceOp) {
  PointerLikeInfo pointerLikeInfo(allocWorkspaceOp);
  pointerLikeInfo.addresses = getAddresses(allocWorkspaceOp.getOffset());
  pointerLikeInfo.allocateSize = GetBufferBitSize(allocWorkspaceOp.getResult());
  if (!pointerLikeInfo.allocateSize.has_value()) {
    allocWorkspaceOp.emitError("unknown buffer size");
    llvm::report_fatal_error("unknown buffer size");
  }
  pointerLikeInfo.addressSpace = hivm::AddressSpace::GM;
  if (auto parentLoop =
          mlir::hivm::getParentLoop(allocWorkspaceOp.getResult())) {
    pointerLikeInfo.parentLoop = parentLoop;
  }
  pointerLikeInfo.isWorkSpace = true;
  return pointerLikeInfo;
}

std::optional<PointerLikeInfo> PointerLikeInfo::tryGet(Value value) {
  if (auto *defOp = value.getDefiningOp()) {
    if (auto allocWorkSpaceOp =
            llvm::dyn_cast<bishengir::memref_ext::AllocWorkspaceOp>(defOp)) {
      return PointerLikeInfo::tryGet(allocWorkSpaceOp);
    }
    if (auto pointerCastOp = llvm::dyn_cast<hivm::PointerCastOp>(defOp)) {
      return PointerLikeInfo::tryGet(pointerCastOp);
    }
  }
  return {};
}

std::optional<AllocLikeInfo> AllocLikeInfo::tryGet(memref::AllocOp allocOp) {
  AllocLikeInfo allocLikeInfo(allocOp);
  if (utils::getAnnotateOpWithAttr(allocOp.getResult(),
                                   hivm::HIVMTightlyCoupledBufferAttr::name)) {
    allocLikeInfo.isTightlyCoupledBuffer = true;
  }
  return allocLikeInfo;
}

std::optional<AllocLikeInfo> AllocLikeInfo::tryGet(Value value) {
  if (auto *defOp = value.getDefiningOp()) {
    if (auto allocOp = llvm::dyn_cast<memref::AllocOp>(defOp)) {
      return AllocLikeInfo::tryGet(allocOp);
    }
  }
  return {};
}

bool FuncArgInfo::checkConflict(const FuncArgInfo &funcArgInfo1,
                                const FuncArgInfo &funcArgInfo2) {
  if (funcArgInfo1.funcOp == funcArgInfo2.funcOp) {
    return funcArgInfo1.funcArg == funcArgInfo2.funcArg;
  }
  if (funcArgInfo1.argNum == funcArgInfo2.argNum) {
    // handling the case of function arguments in delayed cross-core gss
    assert(funcArgInfo1.funcArg.getType() == funcArgInfo2.funcArg.getType());
    assert(funcArgInfo1.funcOp->getParentOp() ==
           funcArgInfo2.funcOp->getParentOp());
    return true;
  }
  return false;
}

bool PointerLikeInfo::checkConflict(
    const PointerLikeInfo &pointerLikeInfo1,
    const PointerLikeInfo &pointerLikeInfo2, std::optional<int64_t> lcmLen,
    std::optional<int64_t> eventIdNum,
    std::optional<std::pair<int64_t, int64_t>> offsetPair) {
  if (!pointerLikeInfo1.addressSpace.has_value() ||
      !pointerLikeInfo2.addressSpace.has_value()) {
    return false;
  }
  if (pointerLikeInfo1.addressSpace.value() !=
      pointerLikeInfo2.addressSpace.value()) {
    return false;
  }

  auto &offsets1 = pointerLikeInfo1.addresses;
  auto &offsets2 = pointerLikeInfo2.addresses;
  auto sz1 = static_cast<int64_t>(offsets1.size());
  auto sz2 = static_cast<int64_t>(offsets2.size());

  int64_t len1 = sz1;
  int64_t len2 = sz2;
  if (lcmLen.has_value()) {
    len1 = lcmLen.value();
    len2 = lcmLen.value();
  }

  int64_t offsetPairI = 0;
  int64_t offsetPairJ = 0;
  if (offsetPair.has_value()) {
    std::tie(offsetPairI, offsetPairJ) = offsetPair.value();
  }

  for (int64_t i = 0; i < len1; i++) {
    for (int64_t j = 0; j < len2; j++) {
      if (eventIdNum.has_value()) {
        if ((i % eventIdNum.value()) == (j % eventIdNum.value())) {
          continue;
        }
      }

      int64_t idxI = (((i + offsetPairJ - offsetPairI) % sz1) + sz1) % sz1;
      int64_t idxJ = j % sz2;
      auto offset1 = offsets1[idxI];
      auto offset2 = offsets2[idxJ];
      if (offset1 == ShapedType::kDynamic || offset2 == ShapedType::kDynamic) {
        return true;
      }

      assert(pointerLikeInfo1.allocateSize.has_value());
      assert(pointerLikeInfo2.allocateSize.has_value());
      auto allocSz1 = pointerLikeInfo1.allocateSize.value();
      auto allocSz2 = pointerLikeInfo2.allocateSize.value();

      if ((allocSz1 != ShapedType::kDynamic) &&
          (offset1 + allocSz1 < offset2 + 1)) {
        continue;
      }
      if ((allocSz2 != ShapedType::kDynamic) &&
          (offset2 + allocSz2 < offset1 + 1)) {
        continue;
      }
      return true;
    }
  }
  return false;
}

bool AllocLikeInfo::checkConflict(
    const AllocLikeInfo &allocLikeInfo1, const AllocLikeInfo &allocLikeInfo2,
    std::optional<int64_t> lcmLen, std::optional<int64_t> eventIdNum,
    std::optional<std::pair<int64_t, int64_t>> offsetPair) {
  (void)lcmLen;
  (void)eventIdNum;
  (void)offsetPair;
  return allocLikeInfo1.op == allocLikeInfo2.op;
}

SubviewInfo::SubviewInfo(memref::SubViewOp subviewOp)
    : source(subviewOp.getViewSource()),
      rank(subviewOp.getMixedSizes().size()) {
  assert(source.getDefiningOp<hivm::PointerCastOp>() &&
         "expected subview to be directly backed by a pointer_cast");
  auto mixedOffsets = subviewOp.getMixedOffsets();
  auto mixedSizes = subviewOp.getMixedSizes();
  auto mixedStrides = subviewOp.getMixedStrides();
  parameters.reserve(3 * rank);
  parameters.append(mixedOffsets.begin(), mixedOffsets.end());
  parameters.append(mixedSizes.begin(), mixedSizes.end());
  parameters.append(mixedStrides.begin(), mixedStrides.end());
}

std::optional<SubviewInfo> SubviewInfo::tryGet(Value value) {
  if (auto subviewOp = value.getDefiningOp<memref::SubViewOp>()) {
    if (subviewOp.getViewSource().getDefiningOp<hivm::PointerCastOp>()) {
      return SubviewInfo(subviewOp);
    }
  }
  return {};
}

// Compare the backing storage independently of how each view selects it.
static bool checkSourceConflict(
    const MemInfo &memInfo1, const MemInfo &memInfo2,
    std::optional<int64_t> lcmLen = {}, std::optional<int64_t> eventIdNum = {},
    std::optional<std::pair<int64_t, int64_t>> offsetPair = {}) {
  if (memInfo1.funcArgInfo && memInfo2.funcArgInfo) {
    return FuncArgInfo::checkConflict(*memInfo1.funcArgInfo,
                                      *memInfo2.funcArgInfo);
  }

  if (memInfo1.pointerLikeInfo && memInfo2.pointerLikeInfo) {
    return PointerLikeInfo::checkConflict(*memInfo1.pointerLikeInfo,
                                          *memInfo2.pointerLikeInfo, lcmLen,
                                          eventIdNum, offsetPair);
  }

  if (memInfo1.allocLikeInfo && memInfo2.allocLikeInfo) {
    return AllocLikeInfo::checkConflict(*memInfo1.allocLikeInfo,
                                        *memInfo2.allocLikeInfo, lcmLen,
                                        eventIdNum, offsetPair);
  }

  // Unclassified sources can still share the same backing SSA value.
  auto source = memInfo1.getSourceValue();
  return source && source == memInfo2.getSourceValue();
}

bool SubviewInfo::checkConflict(
    const MemInfo &memInfo1, const MemInfo &memInfo2,
    std::optional<int64_t> lcmLen, std::optional<int64_t> eventIdNum,
    std::optional<std::pair<int64_t, int64_t>> offsetPair) {
  if (!checkSourceConflict(memInfo1, memInfo2, lcmLen, eventIdNum,
                           offsetPair)) {
    return false;
  }

  // Slice coordinates are comparable only within the same source.
  const auto &subviewInfo1 = *memInfo1.subviewInfo;
  const auto &subviewInfo2 = *memInfo2.subviewInfo;
  if (subviewInfo1.source != subviewInfo2.source) {
    return true;
  }

  HyperrectangularSlice slice1(subviewInfo1.getOffsets(),
                               subviewInfo1.getSizes(),
                               subviewInfo1.getStrides());
  HyperrectangularSlice slice2(subviewInfo2.getOffsets(),
                               subviewInfo2.getSizes(),
                               subviewInfo2.getStrides());
  FailureOr<bool> overlapping = areOverlappingStaticSlices(slice1, slice2);
  // Unknown or dynamic bounds deliberately remain conflicting.
  return failed(overlapping) || *overlapping;
}

std::optional<PoolSlotInfo> PoolSlotInfo::tryGet(Value value) {
  if (auto slot = value.getDefiningOp<PoolSlotOp>())
    return PoolSlotInfo(value, slot.getSource(), /*isExplicitSlot=*/true);

  // Multiple pointer casts can use the same TCB address. Use the address
  // result as the binding so those casts share an allocation identity.
  auto *op = getTcbPoolAddressSource(value);
  if (auto alloc = dyn_cast_if_present<hivm::TcbPoolAllocOp>(op))
    return PoolSlotInfo(alloc.getAddress(), alloc.getPool(),
                        /*isExplicitSlot=*/false);
  if (auto get = dyn_cast_if_present<hivm::TcbPoolGetOp>(op))
    return PoolSlotInfo(get.getAddress(), get.getPool(),
                        /*isExplicitSlot=*/false);

  return std::nullopt;
}

bool PoolSlotInfo::checkConflict(
    const MemInfo &memInfo1, const MemInfo &memInfo2,
    std::optional<int64_t> lcmLen, std::optional<int64_t> eventIdNum,
    std::optional<std::pair<int64_t, int64_t>> offsetPair) {
  const auto &slot1 = memInfo1.poolSlotInfo;
  const auto &slot2 = memInfo2.poolSlotInfo;

  // An explicit index selects a slot independently of loop rotation.
  // Compare full tables even when only one access uses an explicit slot.
  if ((slot1 && slot1->isExplicitSlot) || (slot2 && slot2->isExplicitSlot)) {
    return checkSourceConflict(memInfo1, memInfo2);
  }

  // TCB bindings can reuse addresses. Preserve the pool's rotation rules.
  return checkSourceConflict(memInfo1, memInfo2, lcmLen, eventIdNum,
                             offsetPair);
}

bool MemInfo::checkConflict(
    const MemInfo &memInfo1, const MemInfo &memInfo2,
    std::optional<int64_t> lcmLen, std::optional<int64_t> eventIdNum,
    std::optional<std::pair<int64_t, int64_t>> offsetPair,
    bool enableSubviewConflictRefinement) {
  if (enableSubviewConflictRefinement) {
    if (memInfo1.subviewInfo && memInfo2.subviewInfo) {
      return SubviewInfo::checkConflict(memInfo1, memInfo2, lcmLen, eventIdNum,
                                        offsetPair);
    }
  }

  if (memInfo1.poolSlotInfo || memInfo2.poolSlotInfo) {
    return PoolSlotInfo::checkConflict(memInfo1, memInfo2, lcmLen, eventIdNum,
                                       offsetPair);
  }

  return checkSourceConflict(memInfo1, memInfo2, lcmLen, eventIdNum,
                             offsetPair);
}

bool MemInfo::verify(Value originalValue) const {
  // An unclassified SSA value can have no specialized source metadata.
  auto sourceCount = funcArgInfo.has_value() + pointerLikeInfo.has_value() +
                     allocLikeInfo.has_value();
  auto viewCount = subviewInfo.has_value() + poolSlotInfo.has_value();
  if (value != originalValue || sourceCount > 1 || viewCount > 1) {
    return false;
  }

  // A view needs both an operand and a backing source.
  return viewCount == 0 || (value && getSourceValue());
}

// Resolve views first because a pointer cast can bind a pool slot.
static MemInfo getMemInfoImpl(Value value, std::optional<PIPE> pipe,
                              std::optional<hivm::TCoreType> coreType) {
  if (auto subviewInfo = SubviewInfo::tryGet(value)) {
    auto memInfo = getMemInfoImpl(subviewInfo->source, pipe, coreType);
    memInfo.value = value;

    // A slice of a pool binding keeps the full pool range.
    if (!memInfo.poolSlotInfo)
      memInfo.subviewInfo = std::move(subviewInfo);
    return memInfo;
  }

  if (auto poolSlotInfo = PoolSlotInfo::tryGet(value)) {
    auto memInfo = getMemInfoImpl(poolSlotInfo->source, pipe, coreType);
    memInfo.value = value;
    memInfo.subviewInfo.reset();
    memInfo.poolSlotInfo = poolSlotInfo;

    // An explicit slot index replaces the loop as the buffer selector.
    if (poolSlotInfo->isExplicitSlot && memInfo.pointerLikeInfo)
      memInfo.pointerLikeInfo->parentLoop = nullptr;
    return memInfo;
  }

  if (auto funcArgInfo = FuncArgInfo::tryGet(value)) {
    return MemInfo(value, funcArgInfo.value(), pipe, coreType);
  }
  if (auto pointerLikeInfo = PointerLikeInfo::tryGet(value)) {
    return MemInfo(value, pointerLikeInfo.value(), pipe, coreType);
  }
  if (auto allocLikeInfo = AllocLikeInfo::tryGet(value)) {
    return MemInfo(value, allocLikeInfo.value(), pipe, coreType);
  }

  // Retain SSA identity even when no specialized source matches.
  return MemInfo(value, pipe, coreType);
}

MemInfo MemInfo::getMemInfo(Value value, std::optional<PIPE> pipe,
                            std::optional<hivm::TCoreType> coreType) {
  auto memInfo = getMemInfoImpl(value, pipe, coreType);
  assert(memInfo.verify(value) && "invalid memory access metadata");
  return memInfo;
}

MemInfo MemInfo::getMemInfo(Scope *counterScope,
                            const llvm::SmallVector<int64_t> &addrs) {
  MemInfo memInfo;
  memInfo.pointerLikeInfo = PointerLikeInfo();
  memInfo.pointerLikeInfo->addresses = addrs;
  memInfo.pointerLikeInfo->allocateSize = 1;
  memInfo.pointerLikeInfo->addressSpace = hivm::AddressSpace::Zero;
  memInfo.pointerLikeInfo->parentCounterScope = counterScope;
  assert(addrs.size() < 2 || counterScope != nullptr);
  assert(memInfo.verify(nullptr) && "invalid counter access metadata");
  return memInfo;
}

} // namespace mlir::hivm::syncsolver
