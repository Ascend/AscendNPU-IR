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

using namespace mlir;
using namespace hivm::syncsolver;

namespace mlir::hivm::syncsolver {

std::optional<PoolSlotInfo> PoolSlotInfo::tryGet(Value value) {
  auto poolSlotOp = value.getDefiningOp<hivm::PoolSlotOp>();
  if (!poolSlotOp)
    return {};
  auto pointerCastOp =
      poolSlotOp.getSource().getDefiningOp<hivm::PointerCastOp>();
  if (!pointerCastOp)
    return {};

  PoolSlotInfo info;
  info.root = pointerCastOp.getResult();
  info.slot = poolSlotOp.getSlot();
  info.bindingOp = poolSlotOp;
  info.slotCount = pointerCastOp.getAddrs().size();
  if (auto mark =
          utils::getAnnotateOpWithAttr(info.root, hivm::MemPoolIdAttr::name)) {
    if (auto id =
            (*mark)->getAttrOfType<IntegerAttr>(hivm::MemPoolIdAttr::name))
      info.poolId = id.getInt();
  }
  return info;
}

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
    : source(subviewOp.getViewSource()), rank(subviewOp.getMixedSizes().size()) {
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

bool SubviewInfo::checkConflict(const SubviewInfo &subviewInfo1,
                                const SubviewInfo &subviewInfo2) {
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

static bool checkUnderlyingMemoryConflict(
    const MemInfo &memInfo1, const MemInfo &memInfo2,
    std::optional<int64_t> lcmLen, std::optional<int64_t> eventIdNum,
    std::optional<std::pair<int64_t, int64_t>> offsetPair) {
  if (memInfo1.funcArgInfo.has_value() && memInfo2.funcArgInfo.has_value()) {
    return FuncArgInfo::checkConflict(memInfo1.funcArgInfo.value(),
                                      memInfo2.funcArgInfo.value());
  }
  if (memInfo1.pointerLikeInfo.has_value() &&
      memInfo2.pointerLikeInfo.has_value()) {
    return PointerLikeInfo::checkConflict(
        memInfo1.pointerLikeInfo.value(), memInfo2.pointerLikeInfo.value(),
        lcmLen, eventIdNum, offsetPair);
  }
  if (memInfo1.allocLikeInfo.has_value() &&
      memInfo2.allocLikeInfo.has_value()) {
    return AllocLikeInfo::checkConflict(memInfo1.allocLikeInfo.value(),
                                        memInfo2.allocLikeInfo.value(), lcmLen,
                                        eventIdNum, offsetPair);
  }
  return memInfo1.value == memInfo2.value;
}

static bool checkSubviewConflict(const MemInfo &memInfo1,
                                 const MemInfo &memInfo2) {
  if (!memInfo1.subviewInfo.has_value() ||
      !memInfo2.subviewInfo.has_value()) {
    return true;
  }
  return SubviewInfo::checkConflict(memInfo1.subviewInfo.value(),
                                    memInfo2.subviewInfo.value());
}

bool MemInfo::checkConflict(
    const MemInfo &memInfo1, const MemInfo &memInfo2,
    std::optional<int64_t> lcmLen, std::optional<int64_t> eventIdNum,
    std::optional<std::pair<int64_t, int64_t>> offsetPair,
    bool enableSubviewConflictRefinement) {
  return checkUnderlyingMemoryConflict(memInfo1, memInfo2, lcmLen, eventIdNum,
                                       offsetPair) &&
         (!enableSubviewConflictRefinement ||
          checkSubviewConflict(memInfo1, memInfo2));
}

MemInfo MemInfo::getMemInfo(Value value, std::optional<PIPE> pipe,
                            std::optional<hivm::TCoreType> coreType) {
  // PoolSlot keeps both the underlying address-table alias and the logical
  // slot identity, for conflict checks and event selection respectively.
  if (auto poolSlotInfo = PoolSlotInfo::tryGet(value)) {
    MemInfo info(value, pipe, coreType);
    info.poolSlotInfo = poolSlotInfo;
    info.pointerLikeInfo = PointerLikeInfo::tryGet(poolSlotInfo->root);
    return info;
  }
  if (Operation *source = getTcbPoolAddressSource(value)) {
    Value pool, address;
    if (auto alloc = dyn_cast<hivm::TcbPoolAllocOp>(source)) {
      pool = alloc.getPool();
      address = alloc.getAddress();
    } else {
      auto get = cast<hivm::TcbPoolGetOp>(source);
      pool = get.getPool();
      address = get.getAddress();
    }
    // Retain the full pool range for ordinary alias checks, including checks
    // against non-pool accesses. Allocation identity is not disjointness.
    MemInfo info = getMemInfo(pool, pipe, coreType);
    info.poolInfo = PoolInfo{address};
    return info;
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

  if (auto subviewInfo = SubviewInfo::tryGet(value)) {
    auto pointerLikeInfo = PointerLikeInfo::tryGet(subviewInfo->source);
    assert(pointerLikeInfo.has_value() &&
           "expected subview source to have pointer-like info");
    MemInfo memInfo(value, pipe, coreType);
    memInfo.pointerLikeInfo = std::move(pointerLikeInfo);
    memInfo.subviewInfo = std::move(subviewInfo);
    return memInfo;
  }
  return MemInfo(value, pipe, coreType);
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
  return memInfo;
}

} // namespace mlir::hivm::syncsolver
