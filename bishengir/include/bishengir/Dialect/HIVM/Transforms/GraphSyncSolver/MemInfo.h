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

// The same operation pair can be compared across several nested loops.
// Without occurrence context, symbolic bindings are independent.
struct IterationRelation {
  enum Kind { Same, Carried };
  Kind kind;
  Operation *loop = nullptr;

  explicit IterationRelation(Kind kind, Operation *loop = nullptr)
      : kind(kind), loop(loop) {}

  bool canCancel(Value symbol) const {
    return kind == Same ||
           (kind == Carried && loop &&
            cast<LoopLikeOpInterface>(loop).isDefinedOutsideOfLoop(symbol));
  }
};

// Conflict checks may use known facts to rule out conflicts. Omitting a fact
// must never hide a possible conflict.
struct MemConflictContext {
  // Only a known same-core, same-pipe pair can use barrier semantics.
  std::optional<bool> isBarrier;
  std::optional<IterationRelation> relation;

  // Limit rotation to this period and skip pairs selecting the same event.
  // The offsets shift the relative phase of the two buffers.
  std::optional<int64_t> lcmLen;
  std::optional<int64_t> eventIdNum;
  std::optional<std::pair<int64_t, int64_t>> offsetPair;

  explicit MemConflictContext(
      std::optional<bool> isBarrier = std::nullopt,
      std::optional<IterationRelation> relation = std::nullopt,
      std::optional<int64_t> lcmLen = std::nullopt,
      std::optional<int64_t> eventIdNum = std::nullopt,
      std::optional<std::pair<int64_t, int64_t>> offsetPair = std::nullopt)
      : isBarrier(isBarrier), relation(relation), lcmLen(lcmLen),
        eventIdNum(eventIdNum), offsetPair(offsetPair) {}

  explicit MemConflictContext(IterationRelation relation)
      : MemConflictContext(std::nullopt, relation) {}

  // Aligned buffers rotate without a relative phase shift.
  MemConflictContext(int64_t lcmLen, int64_t eventIdNum)
      : MemConflictContext(std::nullopt, std::nullopt, lcmLen, eventIdNum,
                           std::make_pair(0, 0)) {}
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
  // Coordinates are relative to the source memref, including dropped axes.
  struct Dimension {
    int64_t offset = 0;
    int64_t size = ShapedType::kDynamic;
    int64_t stride = 1;
    llvm::SmallVector<std::pair<Value, int64_t>, 0> terms;

    bool operator==(const Dimension &other) const {
      return std::tie(offset, size, stride, terms) ==
             std::tie(other.offset, other.size, other.stride, other.terms);
    }

    Dimension compose(OpFoldResult start, OpFoldResult count, OpFoldResult step,
                      bool isLeaf) const;
    bool isDisjoint(const Dimension &other,
                    const MemConflictContext &context) const;
  };

  // Keep the leaf-first path because a select can have several alternatives.
  using Chain = llvm::SmallVector<memref::SubViewOp, 0>;
  Chain chain;
  Value source;
  llvm::SmallVector<Dimension, 0> dimensions;

  bool operator==(const SubviewInfo &other) const {
    return std::tie(chain, source, dimensions) ==
           std::tie(other.chain, other.source, other.dimensions);
  }
  bool operator!=(const SubviewInfo &other) const { return !(*this == other); }

  std::string str();

  /// Check whether both accesses can use the same source coordinates
  /// across the given iterations.
  bool canCompareSourceCoordinates(const MemInfo &memInfo,
                                   const MemConflictContext &context) const;

  /// Compose a direct chain or one leaf-first path resolved by alias tracing.
  /// The outermost view must use the supplied source coordinate system.
  static std::optional<SubviewInfo> tryGet(Value value);
  static std::optional<SubviewInfo> tryGet(Value source, ArrayRef<Value> path);

  /// For comparable source coordinates, return false only when the views
  /// are provably disjoint. Different sources imply a possible conflict.
  static bool
  checkConflict(const SubviewInfo &lhs, const SubviewInfo &rhs,
                const MemConflictContext &context = MemConflictContext());

  /// Check the backing storage before comparing the access footprints.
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

  bool isSameAccess(const MemInfo &other) const {
    // One operand can reach multiple slices. Reads and writes are traced
    // separately. V2 groups accesses by effect, core and pipe before
    // comparing slices within each group.
    return value && value == other.value && subviewInfo == other.subviewInfo;
  }

  bool operator==(const MemInfo &other) const {
    return isSameAccess(other) ||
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

  static MemInfo getMemInfo(Value value, Value source, ArrayRef<Value> path);

  static MemInfo getMemInfo(Scope *counterScope,
                            const llvm::SmallVector<int64_t> &addrs);

  /// Compare backing storage independently of how each view selects it.
  static bool
  checkSourceConflict(const MemInfo &memInfo1, const MemInfo &memInfo2,
                      const MemConflictContext &context = MemConflictContext());

  static bool
  checkConflict(const MemInfo &memInfo1, const MemInfo &memInfo2,
                const MemConflictContext &context = MemConflictContext(),
                bool enableSubviewConflictRefinement = true);
};

} // namespace mlir::hivm::syncsolver

#endif // BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_MEMINFO_H
