//===------------- MemInfo.h ---- Graph Sync Solver -----------------------===//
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
#ifndef BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_MEMINFO_H
#define BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_MEMINFO_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/LoopLikeInterface.h"

namespace mlir::hivm::syncsolver {

class OperationBase;
class Scope;
struct MemInfo;

struct MemConflictContext {
  // Limit rotation to this period and skip pairs selecting the same event.
  // The offsets shift the relative phase of the two buffers.
  std::optional<int64_t> lcmLen;
  std::optional<int64_t> eventIdNum;
  std::optional<std::pair<int64_t, int64_t>> offsetPair;

  explicit MemConflictContext(
      std::optional<int64_t> lcmLen = std::nullopt,
      std::optional<int64_t> eventIdNum = std::nullopt,
      std::optional<std::pair<int64_t, int64_t>> offsetPair = std::nullopt)
      : lcmLen(lcmLen), eventIdNum(eventIdNum), offsetPair(offsetPair) {}

  // Aligned buffers rotate without a relative phase shift.
  MemConflictContext(int64_t lcmLen, int64_t eventIdNum)
      : MemConflictContext(lcmLen, eventIdNum, std::make_pair(0, 0)) {}
};

struct FuncArgInfo {
  func::FuncOp funcOp{nullptr};
  BlockArgument funcArg{nullptr};
  int64_t argNum{-1};
  bool isWorkSpace{false};

  FuncArgInfo() = default;
  explicit FuncArgInfo(func::FuncOp funcOp, BlockArgument funcArg)
      : funcOp(funcOp), funcArg(funcArg), argNum(funcArg.getArgNumber()) {
    assert(funcOp != nullptr && "funcOp is nullptr");
    assert(funcArg != nullptr && "blockArg is nullptr");
    assert(argNum >= 0 && "argNum is negative");
  }

  bool operator==(const FuncArgInfo &other) const {
    return std::tie(funcOp, funcArg, argNum) ==
           std::tie(other.funcOp, other.funcArg, other.argNum);
  }
  bool operator!=(const FuncArgInfo &other) const { return !(*this == other); }

  std::string str();

  static std::optional<FuncArgInfo> tryGet(Value value);

  static bool
  checkConflict(const FuncArgInfo &funcArgInfo1,
                const FuncArgInfo &funcArgInfo2,
                const MemConflictContext &context = MemConflictContext());
};

struct PointerLikeInfo {
  Operation *op{nullptr};
  llvm::SmallVector<int64_t> addresses;
  std::optional<int64_t> allocateSize;
  std::optional<hivm::AddressSpace> addressSpace;
  LoopLikeOpInterface parentLoop{nullptr};
  Scope *parentCounterScope{nullptr};
  bool isWorkSpace{false};
  bool isTightlyCoupledBuffer{false};

  PointerLikeInfo() = default;
  explicit PointerLikeInfo(Operation *op) : op(op) {}

  bool operator==(const PointerLikeInfo &other) const {
    return (op != nullptr && op == other.op) ||
           (std::tie(addresses, allocateSize, addressSpace, parentLoop,
                     parentCounterScope) ==
            std::tie(other.addresses, other.allocateSize, other.addressSpace,
                     other.parentLoop, other.parentCounterScope));
  }
  bool operator!=(const PointerLikeInfo &other) const {
    return !(*this == other);
  }

  std::string str();

  static std::optional<PointerLikeInfo>
  tryGet(hivm::PointerCastOp pointerCastOp);

  static std::optional<PointerLikeInfo>
  tryGet(bishengir::memref_ext::AllocWorkspaceOp allocWorkspaceOp);

  static std::optional<PointerLikeInfo> tryGet(Value value);

  static bool
  checkConflict(const PointerLikeInfo &pointerLikeInfo1,
                const PointerLikeInfo &pointerLikeInfo2,
                const MemConflictContext &context = MemConflictContext());
};

struct AllocLikeInfo {
  Operation *op{nullptr};
  bool isWorkSpace{false};
  bool isTightlyCoupledBuffer{false};

  AllocLikeInfo() = default;
  explicit AllocLikeInfo(Operation *op) : op(op) {}

  bool operator==(const AllocLikeInfo &other) const { return op == other.op; }
  bool operator!=(const AllocLikeInfo &other) const {
    return !(*this == other);
  }

  std::string str();

  static std::optional<AllocLikeInfo> tryGet(memref::AllocOp pointerCastOp);

  static std::optional<AllocLikeInfo> tryGet(Value value);

  static bool
  checkConflict(const AllocLikeInfo &allocLikeInfo1,
                const AllocLikeInfo &allocLikeInfo2,
                const MemConflictContext &context = MemConflictContext());
};

struct SubviewInfo {
  Value source{nullptr};
  unsigned rank{0};
  // Stored consecutively as offsets, sizes, and strides to keep MemInfo small.
  llvm::SmallVector<OpFoldResult, 0> parameters;

  SubviewInfo() = default;
  explicit SubviewInfo(memref::SubViewOp subviewOp);

  bool operator==(const SubviewInfo &other) const {
    return std::tie(source, rank, parameters) ==
           std::tie(other.source, other.rank, other.parameters);
  }
  bool operator!=(const SubviewInfo &other) const { return !(*this == other); }

  std::string str();

  ArrayRef<OpFoldResult> getOffsets() const {
    return ArrayRef(parameters).take_front(rank);
  }
  ArrayRef<OpFoldResult> getSizes() const {
    return ArrayRef(parameters).slice(rank, rank);
  }
  ArrayRef<OpFoldResult> getStrides() const {
    return ArrayRef(parameters).take_back(rank);
  }

  static std::optional<SubviewInfo> tryGet(Value value);

  /// Compare two subviews after checking their backing storage.
  static bool
  checkConflict(const MemInfo &memInfo1, const MemInfo &memInfo2,
                const MemConflictContext &context = MemConflictContext());
};

/// A slot is identified by its pool_slot result or the address returned
/// by a TCB alloc/get. Distinct bindings can share physical memory.
struct PoolSlotInfo {
  Value binding;

  // Address table or UB pool backing this access.
  Value source;

  // Explicit slots select an address independently of loop rotation.
  bool isExplicitSlot;

  PoolSlotInfo(Value binding, Value source, bool isExplicitSlot)
      : binding(binding), source(source), isExplicitSlot(isExplicitSlot) {}

  bool operator==(const PoolSlotInfo &other) const {
    return binding == other.binding;
  }
  bool operator!=(const PoolSlotInfo &other) const { return !(*this == other); }

  std::string str();

  static std::optional<PoolSlotInfo> tryGet(Value value);

  /// Compare accesses when at least one operand selects a pool slot.
  static bool
  checkConflict(const MemInfo &memInfo1, const MemInfo &memInfo2,
                const MemConflictContext &context = MemConflictContext());
};

struct MemInfo {
  // Original SSA input to getMemInfo, if any.
  Value value{nullptr};
  std::optional<PIPE> pipe;
  std::optional<hivm::TCoreType> coreType;

  // At most one source describes the backing storage.
  std::optional<FuncArgInfo> funcArgInfo;
  std::optional<PointerLikeInfo> pointerLikeInfo;
  std::optional<AllocLikeInfo> allocLikeInfo;

  // At most one view describes how this access selects storage.
  std::optional<SubviewInfo> subviewInfo;
  std::optional<PoolSlotInfo> poolSlotInfo;

  MemInfo() = default;

  explicit MemInfo(Value value, std::optional<PIPE> pipe = {},
                   std::optional<hivm::TCoreType> coreType = {})
      : value(value), pipe(pipe), coreType(coreType) {}

  // Build the source before attaching any view of it.
  explicit MemInfo(Value value, FuncArgInfo funcArgInfo,
                   std::optional<PIPE> pipe = {},
                   std::optional<hivm::TCoreType> coreType = {})
      : MemInfo(value, pipe, coreType) {
    this->funcArgInfo = funcArgInfo;
  }

  explicit MemInfo(Value value, PointerLikeInfo pointerLikeInfo,
                   std::optional<PIPE> pipe = {},
                   std::optional<hivm::TCoreType> coreType = {})
      : MemInfo(value, pipe, coreType) {
    this->pointerLikeInfo = pointerLikeInfo;
  }

  explicit MemInfo(Value value, AllocLikeInfo allocLikeInfo,
                   std::optional<PIPE> pipe = {},
                   std::optional<hivm::TCoreType> coreType = {})
      : MemInfo(value, pipe, coreType) {
    this->allocLikeInfo = allocLikeInfo;
  }

  bool operator==(const MemInfo &other) const {
    // The memory tree groups accesses to the same SSA value. For different
    // values, include the view so separate bindings keep distinct nodes.
    return (value != nullptr && value == other.value) ||
           (std::tie(pipe, coreType, funcArgInfo, pointerLikeInfo,
                     allocLikeInfo, subviewInfo, poolSlotInfo) ==
            std::tie(other.pipe, other.coreType, other.funcArgInfo,
                     other.pointerLikeInfo, other.allocLikeInfo,
                     other.subviewInfo, other.poolSlotInfo));
  }
  bool operator!=(const MemInfo &other) const { return !(*this == other); }

  std::string str();

  /// Return the backing SSA value without tracing the operand again.
  Value getSourceValue() const {
    if (subviewInfo)
      return subviewInfo->source;
    if (poolSlotInfo)
      return poolSlotInfo->source;
    return value;
  }

  int64_t getSz() const {
    if (pointerLikeInfo.has_value()) {
      return pointerLikeInfo->addresses.size();
    }
    if (value != nullptr) {
      return 1;
    }
    return 0;
  }

  /// Check the original operand and the source and view invariants.
  /// Synthetic counter accesses have no SSA operand.
  bool verify(Value originalValue) const;

  static MemInfo getMemInfo(Value val, std::optional<PIPE> pipe = {},
                            std::optional<hivm::TCoreType> coreType = {});

  static MemInfo getMemInfo(Scope *counterScope,
                            const llvm::SmallVector<int64_t> &addrs);

  static bool
  checkConflict(const MemInfo &memInfo1, const MemInfo &memInfo2,
                const MemConflictContext &context = MemConflictContext(),
                bool enableSubviewConflictRefinement = true);
};

} // namespace mlir::hivm::syncsolver

#endif // BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_MEMINFO_H
