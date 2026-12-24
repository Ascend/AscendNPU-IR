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

  static bool checkConflict(const FuncArgInfo &funcArgInfo1,
                            const FuncArgInfo &funcArgInfo2);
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
                std::optional<int64_t> lcmLen = {},
                std::optional<int64_t> eventIdNum = {},
                std::optional<std::pair<int64_t, int64_t>> offsetPair = {});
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
                std::optional<int64_t> lcmLen = {},
                std::optional<int64_t> eventIdNum = {},
                std::optional<std::pair<int64_t, int64_t>> offsetPair = {});
};

// The same operation pair can be compared across several nested loops.
// Without occurrence context only static offsets can be compared.
struct IterationRelation {
  enum Kind { Unknown, Same, Carried };
  Kind kind = Unknown;
  Operation *loop = nullptr;

  bool canCancel(Value symbol) const {
    return kind == Same ||
           (kind == Carried &&
            cast<LoopLikeOpInterface>(loop).isDefinedOutsideOfLoop(symbol));
  }
};

struct SubviewInfo {
  // Coordinates are relative to the pointer_cast, including dropped axes.
  struct Dimension {
    int64_t offset = 0;
    int64_t size = ShapedType::kDynamic;
    int64_t stride = 1;
    llvm::SmallVector<std::pair<Value, int64_t>, 0> terms;

    bool operator==(const Dimension &other) const {
      return std::tie(offset, size, stride, terms) ==
             std::tie(other.offset, other.size, other.stride, other.terms);
    }
    Dimension compose(OpFoldResult start, OpFoldResult count,
                      OpFoldResult step) const;
    bool isDisjoint(const Dimension &other, IterationRelation relation) const;
  };

  Value root;
  llvm::SmallVector<Dimension, 0> dimensions;

  bool operator==(const SubviewInfo &other) const {
    return root == other.root && dimensions == other.dimensions;
  }
  bool operator!=(const SubviewInfo &other) const { return !(*this == other); }

  std::string str();
  static Value getPointerRoot(Value value);
  static std::optional<SubviewInfo> tryGet(Value value);
  static bool checkConflict(const SubviewInfo &lhs, const SubviewInfo &rhs,
                            IterationRelation relation);
};

// A dynamic pool address keeps its allocation identity separately from the
// underlying storage range. Distinct allocations can alias after reclamation.
struct PoolInfo {
  Value address;

  bool operator==(const PoolInfo &other) const {
    return address == other.address;
  }
  bool operator!=(const PoolInfo &other) const { return !(*this == other); }
};

/// Explicit slot identity, separate from the physical address table. Derived
/// views are traced back to the binding by IRTranslator before constructing
/// this.
struct PoolSlotInfo {
  PoolSlotOp binding;

  explicit PoolSlotInfo(PoolSlotOp binding) : binding(binding) {}
  bool operator==(const PoolSlotInfo &other) const {
    return binding == other.binding;
  }
  bool operator!=(const PoolSlotInfo &other) const { return !(*this == other); }

  static std::optional<PoolSlotInfo> tryGet(Value value);
};

struct MemInfo {
  Value value{nullptr};
  std::optional<FuncArgInfo> funcArgInfo;
  std::optional<PointerLikeInfo> pointerLikeInfo;
  std::optional<AllocLikeInfo> allocLikeInfo;
  std::optional<SubviewInfo> subviewInfo;
  std::optional<PoolInfo> poolInfo;
  std::optional<PoolSlotInfo> poolSlotInfo;
  std::optional<PIPE> pipe;
  std::optional<hivm::TCoreType> coreType;

  MemInfo() = default;

  explicit MemInfo(Value value, std::optional<PIPE> pipe = {},
                   std::optional<hivm::TCoreType> coreType = {})
      : value(value), pipe(pipe), coreType(coreType) {}

  explicit MemInfo(Value value, FuncArgInfo funcArgInfo,
                   std::optional<PIPE> pipe = {},
                   std::optional<hivm::TCoreType> coreType = {})
      : value(value), funcArgInfo(funcArgInfo), pipe(pipe), coreType(coreType) {
  }

  explicit MemInfo(Value value, PointerLikeInfo pointerLikeInfo,
                   std::optional<PIPE> pipe = {},
                   std::optional<hivm::TCoreType> coreType = {})
      : value(value), pointerLikeInfo(pointerLikeInfo), pipe(pipe),
        coreType(coreType) {}

  explicit MemInfo(Value value, AllocLikeInfo allocLikeInfo,
                   std::optional<PIPE> pipe = {},
                   std::optional<hivm::TCoreType> coreType = {})
      : value(value), allocLikeInfo(allocLikeInfo), pipe(pipe),
        coreType(coreType) {}

  bool operator==(const MemInfo &other) const {
    // V2 groups equal MemInfos into one memory-tree node. Do not merge
    // different dynamic allocations merely because they share a pool base.
    if (poolInfo != other.poolInfo)
      return false;
    if (poolSlotInfo != other.poolSlotInfo)
      return value != nullptr && value == other.value;
    return (value != nullptr && value == other.value) ||
           (std::tie(funcArgInfo, pointerLikeInfo, allocLikeInfo, subviewInfo,
                     pipe, coreType) ==
            std::tie(other.funcArgInfo, other.pointerLikeInfo,
                     other.allocLikeInfo, other.subviewInfo, other.pipe,
                     other.coreType));
  }
  bool operator!=(const MemInfo &other) const { return !(*this == other); }

  std::string str();

  int64_t getSz() const {
    if (pointerLikeInfo.has_value()) {
      return pointerLikeInfo->addresses.size();
    }
    if (value != nullptr) {
      return 1;
    }
    return 0;
  }

  static MemInfo getMemInfo(Value val, std::optional<PIPE> pipe = {},
                            std::optional<hivm::TCoreType> coreType = {});

  static MemInfo getMemInfo(Scope *counterScope,
                            const llvm::SmallVector<int64_t> &addrs);

  static bool
  checkConflict(const MemInfo &memInfo1, const MemInfo &memInfo2,
                IterationRelation relation = {},
                std::optional<int64_t> lcmLen = {},
                std::optional<int64_t> eventIdNum = {},
                std::optional<std::pair<int64_t, int64_t>> offsetPair = {},
                bool enableSubviewConflictRefinement = true);
};

} // namespace mlir::hivm::syncsolver

#endif // BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_MEMINFO_H
