//===------------- SyncSolverIR.h ---- Graph Sync Solver ------------------===//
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
#ifndef BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_SYNCSOLVERIR_H
#define BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_SYNCSOLVERIR_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/MemInfo.h"
#include "bishengir/Dialect/HIVM/Transforms/UnitFlagInfoBase.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include <atomic>
#include <memory>
#include <utility>

namespace mlir::hivm::syncsolver {

class OperationBase;
class Anchor;
class Scope;
class Loop;
class Condition;
class RWOperation;
class MmadL0Operation;
using Body = std::vector<std::unique_ptr<OperationBase>>;

enum struct OpType {
  OPERATION,
  PLACE_HOLDER,
  ANCHOR,
  SCOPE,
  FUNCTION,
  FUNCTION_BLOCK,
  LOOP,
  LOOP_END,
  MMAD_SCOPE,
  MMAD_MX_SCOPE,
  CONDITION,
  SCOPE_END,
  SYNC_OP,
  BARRIER_OP,
  SW_FLAG_OP,
  SET_FLAG_OP,
  WAIT_FLAG_OP,
  SW_FLAG_OP_END,
  BUF_SYNC_OP,
  GET_BUF_OP,
  RLS_BUF_OP,
  BUF_SYNC_OP_END,
  SYNC_OP_END,
  RW_OPERATION,
  MMAD_OPERATION,
  MMAD_LOAD_L0A_OPERATION,
  MMAD_LOAD_L0B_OPERATION,
  MMAD_LOAD_BIAS_OPERATION,
  MMAD_LOAD_L0A_MX_OPERATION,
  MMAD_LOAD_L0B_MX_OPERATION,
  RW_OPERATION_END
};

std::string getOpTypeStr(OpType opType);

struct AnchorInfo {
  OperationBase *anchorBefore{nullptr};
  OperationBase *anchorAfter{nullptr};

  AnchorInfo() = default;
  AnchorInfo(OperationBase *anchor)
      : anchorBefore(anchor), anchorAfter(anchor) {}
  AnchorInfo(OperationBase *anchorBefore, OperationBase *anchorAfter)
      : anchorBefore(anchorBefore), anchorAfter(anchorAfter) {}
};

class OperationBase {

public:
  int id{-1};
  int preOrderIndex{-1};
  const OpType opType;
  mlir::Operation *op{nullptr};
  OperationBase *parentOp{nullptr};
  std::optional<AnchorInfo> mixAnchorInfo;
  std::optional<AnchorInfo> cubeAnchorInfo;
  std::optional<AnchorInfo> vectorAnchorInfo;

private:
  // Monotonic id allocator used to assign stable ids to in-memory ops.
  static std::atomic<int> globalIndex;

public:
  OperationBase() = delete;
  OperationBase(const OpType &opType, Operation *op, OperationBase *parentOp)
      : opType(opType), op(op), parentOp(parentOp) {
    id = globalIndex.fetch_add(1, std::memory_order_relaxed);
  }

public:
  virtual ~OperationBase() = default;

  // Return true when op1 and op2 share the same immediate parent operation.
  static bool sameScope(OperationBase *op1, OperationBase *op2);

  // Compute the depth (levels up to root) of the provided operation.
  int getDepth() const;

  // Walk up parents to find the first ancestor occurrence associated with 'op'.
  OperationBase *getParentWithOp(Operation *op, bool assertExists = true);

  // Return the ancestor `dist` levels above this operation.
  OperationBase *getNthParent(int dist);

  // Given two operations, return the pair of operations directly below their
  // LCA.
  static std::pair<OperationBase *, OperationBase *>
  getLCAPair(OperationBase *op1, OperationBase *op2);

  template <typename TyOp> TyOp *getParentOfType() {
    OperationBase *cur = this->parentOp;
    while (cur != nullptr && !isa<TyOp>(cur)) {
      cur = cur->parentOp;
    }
    return llvm::dyn_cast_if_present<TyOp>(cur);
  }

  // Find nearest parent operation that is a loop-like construct, or nullptr.
  static OperationBase *getParentloop(OperationBase *op);

  // Find the nearest parent condition operation, or nullptr.
  static OperationBase *getParentCondition(OperationBase *op);

  // Return true if this operation is a strict ancestor of `op`.
  bool isProperAncestor(OperationBase *op);

  // Collect and return all parent operations (walking upwards).
  llvm::SmallVector<OperationBase *> getAllParents();

  // Human-readable string representation (override in derived classes).
  virtual std::string str(int indent = 0, bool recursive = false) const = 0;

  static OperationBase *getUnlikelyParentCondition(OperationBase *op);
};

class PlaceHolder : public OperationBase {
public:
  mlir::Block *block{nullptr};
  OperationBase *beforeOp{nullptr};
  OperationBase *afterOp{nullptr};
  Scope *scopeBegin{nullptr};
  Scope *scopeEnd{nullptr};

public:
  PlaceHolder(Operation *op, OperationBase *parentOp)
      : OperationBase(OpType::PLACE_HOLDER, op, parentOp) {}

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::PLACE_HOLDER;
  }

  std::string str(int indent, bool recursive) const override;
};

class Anchor : public OperationBase {
public:
  const int64_t anchorId;

public:
  Anchor(Operation *op, OperationBase *parentOp, int64_t anchorId)
      : OperationBase(OpType::ANCHOR, op, parentOp), anchorId(anchorId) {}

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::ANCHOR;
  }

  std::string str(int indent, bool recursive) const override;
};

class Scope : public OperationBase {

public:
  Body body;
  unsigned numCVPipelinedLoops{0};
  std::optional<int64_t> preloadNum;
  std::optional<int64_t> maxPreloadNum;
  bool haveCounter = false;

public:
  Scope(const OpType &opType = OpType::SCOPE, Operation *op = nullptr,
        OperationBase *parentOp = nullptr)
      : OperationBase(opType, op, parentOp) {}

  static bool classof(const OperationBase *e) {
    return e->opType >= OpType::SCOPE && e->opType < OpType::SCOPE_END;
  }

  std::string str(int indent, bool recursive) const override;
};

class FunctionBlock : public Scope {
public:
  FunctionBlock() : Scope(OpType::FUNCTION_BLOCK) {}

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::FUNCTION_BLOCK;
  }
};

class Function : public Scope {
public:
  Function(Operation *op) : Scope(OpType::FUNCTION, op, nullptr) {}

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::FUNCTION;
  }
};

class Loop : public Scope {

private:
public:
  bool isParallel{false};
  bool isAutoBlockifyLoop{false};
  bool isCVPipelinedLoop{false};
  bool isCVUnrolledLoop{false};
  bool isCVPreloadingLoop{false};
  std::optional<int64_t> loopPreloadNum;

  std::optional<int64_t> multibufferUnrollNum;
  std::optional<int64_t> staticLoopCount;
  Loop(Operation *op, OperationBase *parentOp)
      : Scope(OpType::LOOP, op, parentOp) {}

  static bool classof(const OperationBase *e) {
    return e->opType >= OpType::LOOP && e->opType < OpType::LOOP_END;
  }

  std::string str(int indent, bool recursive) const override;
};

class MmadL1LoopOp : public Scope {
private:
public:
  MmadL0Operation *mmadL0Op{nullptr};

  MmadL1LoopOp(Operation *op, OperationBase *parentOp)
      : Scope(OpType::MMAD_SCOPE, op, parentOp) {};

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::MMAD_SCOPE;
  }
};

class MmadMxL1LoopOp : public Scope {
private:
public:
  MmadL0Operation *mmadL0Op{nullptr};

  MmadMxL1LoopOp(Operation *op, OperationBase *parentOp)
      : Scope(OpType::MMAD_MX_SCOPE, op, parentOp) {};

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::MMAD_MX_SCOPE;
  }
};

class Condition : public Scope {

private:
public:
  Scope *trueScope{nullptr};
  Scope *falseScope{nullptr};
  bool isUnlikely{false};
  Condition(Operation *op, OperationBase *parentOp,
            std::unique_ptr<Scope> trueScope, std::unique_ptr<Scope> falseScope)
      : Scope(OpType::CONDITION, op, parentOp) {
    if (trueScope != nullptr) {
      this->setTrueScope(std::move(trueScope));
    }
    if (falseScope != nullptr) {
      assert(this->trueScope != nullptr);
      this->setFalseScope(std::move(falseScope));
    }
  };

  Scope *getTrueScope() const {
    assert(this->trueScope != nullptr);
    return this->trueScope;
  }

  Scope *getFalseScope() const {
    assert(this->falseScope != nullptr);
    return this->falseScope;
  }

  void setFalseScope(std::unique_ptr<Scope> falseScope) {
    assert(falseScope != nullptr);
    falseScope->parentOp = this;
    this->falseScope = falseScope.get();
    this->body.push_back(std::move(falseScope));
  }

  void setTrueScope(std::unique_ptr<Scope> trueScope) {
    assert(trueScope != nullptr);
    trueScope->parentOp = this;
    this->trueScope = trueScope.get();
    this->body.push_back(std::move(trueScope));
  }

  bool hasFalseScope() const { return this->falseScope != nullptr; }

  bool isFalseScopeSynthetic{false};

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::CONDITION;
  }

  std::string str(int indent, bool recursive) const override;
};

class RWOperation : public OperationBase {
public:
  hivm::TCoreType coreType{hivm::TCoreType::CUBE_OR_VECTOR};
  hivm::PIPE pipeRead{hivm::PIPE::PIPE_UNASSIGNED};
  hivm::PIPE pipeWrite{hivm::PIPE::PIPE_UNASSIGNED};
  llvm::SmallVector<MemInfo, 0> readMemInfo;
  llvm::SmallVector<MemInfo, 0> writeMemInfo;
  bool hasUnitFlagFeat{false};
  // Marked by auto-blockify as writing a block-indexed kernel argument.
  bool isAutoBlockifyDMA{false};
  UnitFlagInfoBase mergedUnitFlagInfo;

public:
  RWOperation(Operation *op, OperationBase *parentOp, hivm::TCoreType coreType,
              hivm::PIPE pipeRead, hivm::PIPE pipeWrite,
              const llvm::SmallVector<MemInfo, 0> &readMemInfo,
              const llvm::SmallVector<MemInfo, 0> &writeMemInfo,
              OpType opType = OpType::RW_OPERATION)
      : OperationBase(opType, op, parentOp), coreType(coreType),
        pipeRead(pipeRead), pipeWrite(pipeWrite), readMemInfo(readMemInfo),
        writeMemInfo(writeMemInfo) {};
  RWOperation(Operation *op, OperationBase *parentOp, hivm::TCoreType coreType,
              hivm::PIPE pipeRead, hivm::PIPE pipeWrite,
              const llvm::SmallVector<Value> &readMemVals,
              const llvm::SmallVector<Value> &writeMemVals,
              OpType opType = OpType::RW_OPERATION)
      : OperationBase(opType, op, parentOp), coreType(coreType),
        pipeRead(pipeRead), pipeWrite(pipeWrite) {
    assert(parentOp != nullptr);
    for (auto &val : readMemVals) {
      readMemInfo.push_back(MemInfo::getMemInfo(val));
    }
    for (auto &val : writeMemVals) {
      writeMemInfo.push_back(MemInfo::getMemInfo(val));
    }
  };

  std::string str(int indent, bool recursive) const override;

  static bool classof(const OperationBase *e) {
    return e->opType >= OpType::RW_OPERATION &&
           e->opType < OpType::RW_OPERATION_END;
  }
};

class LoadL0AOp : public RWOperation {
private:
public:
  LoadL0AOp(Operation *op, OperationBase *parentOp, hivm::TCoreType coreType,
            hivm::PIPE pipeRead, hivm::PIPE pipeWrite,
            const llvm::SmallVector<Value> &readMemVals,
            const llvm::SmallVector<Value> &writeMemVals)
      : RWOperation(op, parentOp, coreType, pipeRead, pipeWrite, readMemVals,
                    writeMemVals, OpType::MMAD_LOAD_L0A_OPERATION) {}

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::MMAD_LOAD_L0A_OPERATION;
  }
};

class LoadL0BOp : public RWOperation {
private:
public:
  LoadL0BOp(Operation *op, OperationBase *parentOp, hivm::TCoreType coreType,
            hivm::PIPE pipeRead, hivm::PIPE pipeWrite,
            const llvm::SmallVector<Value> &readMemVals,
            const llvm::SmallVector<Value> &writeMemVals)
      : RWOperation(op, parentOp, coreType, pipeRead, pipeWrite, readMemVals,
                    writeMemVals, OpType::MMAD_LOAD_L0B_OPERATION) {}

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::MMAD_LOAD_L0B_OPERATION;
  }
};

class LoadBiasOp : public RWOperation {
private:
public:
  LoadBiasOp(Operation *op, OperationBase *parentOp, hivm::TCoreType coreType,
             hivm::PIPE pipeRead, hivm::PIPE pipeWrite,
             const llvm::SmallVector<Value> &readMemVals,
             const llvm::SmallVector<Value> &writeMemVals)
      : RWOperation(op, parentOp, coreType, pipeRead, pipeWrite, readMemVals,
                    writeMemVals, OpType::MMAD_LOAD_BIAS_OPERATION) {}

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::MMAD_LOAD_BIAS_OPERATION;
  }
};

class LoadL0AMxOp : public RWOperation {
private:
public:
  LoadL0AMxOp(Operation *op, OperationBase *parentOp, hivm::TCoreType coreType,
              hivm::PIPE pipeRead, hivm::PIPE pipeWrite,
              const llvm::SmallVector<Value> &readMemVals,
              const llvm::SmallVector<Value> &writeMemVals)
      : RWOperation(op, parentOp, coreType, pipeRead, pipeWrite, readMemVals,
                    writeMemVals, OpType::MMAD_LOAD_L0A_MX_OPERATION) {}

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::MMAD_LOAD_L0A_MX_OPERATION;
  }
};

class LoadL0BMxOp : public RWOperation {
private:
public:
  LoadL0BMxOp(Operation *op, OperationBase *parentOp, hivm::TCoreType coreType,
              hivm::PIPE pipeRead, hivm::PIPE pipeWrite,
              const llvm::SmallVector<Value> &readMemVals,
              const llvm::SmallVector<Value> &writeMemVals)
      : RWOperation(op, parentOp, coreType, pipeRead, pipeWrite, readMemVals,
                    writeMemVals, OpType::MMAD_LOAD_L0B_MX_OPERATION) {}

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::MMAD_LOAD_L0B_MX_OPERATION;
  }
};

class MmadL0Operation : public RWOperation {
private:
public:
  MmadL0Operation(Operation *op, OperationBase *parentOp,
                  hivm::TCoreType coreType, hivm::PIPE pipeRead,
                  hivm::PIPE pipeWrite,
                  const llvm::SmallVector<Value> &readMemVals,
                  const llvm::SmallVector<Value> &writeMemVals)
      : RWOperation(op, parentOp, coreType, pipeRead, pipeWrite, readMemVals,
                    writeMemVals, OpType::MMAD_OPERATION) {}

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::MMAD_OPERATION;
  }
};

struct MultiBufferInfo {
  Scope *multibufferScope{nullptr};

  MultiBufferInfo() {};
  explicit MultiBufferInfo(Scope *multibufferScope)
      : multibufferScope(multibufferScope) {};
};

struct CVPipeliningInfo {
  Loop *cvPipeliningLoop1{nullptr};
  Loop *cvPipeliningLoop2{nullptr};

  CVPipeliningInfo() {};
  explicit CVPipeliningInfo(Loop *cvPipeliningLoop1, Loop *cvPipeliningLoop2)
      : cvPipeliningLoop1(cvPipeliningLoop1),
        cvPipeliningLoop2(cvPipeliningLoop2) {};
};

struct CVPreloadingInfo {
  Loop *cvPreloadingLoop{nullptr};
  Scope *preloadScope1{nullptr};
  Scope *preloadScope2{nullptr};
  int64_t preloadOffset1{0};
  int64_t preloadOffset2{0};
  bool useUnlikely{false};

  CVPreloadingInfo() {};
  explicit CVPreloadingInfo(Loop *cvPreloadingLoop, Scope *preloadScope1,
                            Scope *preloadScope2, int64_t preloadOffset1,
                            int64_t preloadOffset2)
      : cvPreloadingLoop(cvPreloadingLoop), preloadScope1(preloadScope1),
        preloadScope2(preloadScope2), preloadOffset1(preloadOffset1),
        preloadOffset2(preloadOffset2) {};
};

/// Explicit dependency supplied by EnableBufferPool. The loop/resource and
/// directed pipes identify a shared event node; SET and WAIT select it using
/// independent slot values. Scopes bound placement to the corresponding issue.
struct BufferPoolInfo {
  Value resource;
  Value setSlot, waitSlot;
  Scope *setScope, *waitScope;
  Loop *loop;
  bool ready;
};

struct EventIdInfo {
  int64_t eventIdNum{0};
  int64_t eventIdRepeatNum{1};
  std::optional<MultiBufferInfo> multiBufferInfo;
  std::optional<CVPreloadingInfo> cvPreloadingInfo;
  std::optional<CVPipeliningInfo> cvPipeliningInfo;
  std::optional<BufferPoolInfo> bufferPoolInfo;
  // Explicit pool accesses use their own slot instead of loop rotation.
  Value bufferSlot;
  bool cannotRepeatFlagId{false};

  EventIdInfo() {};
  explicit EventIdInfo(int64_t eventIdNum, int64_t eventIdRepeatNum = 1)
      : eventIdNum(eventIdNum), eventIdRepeatNum(eventIdRepeatNum) {};

  int64_t getEventIdNum() const { return eventIdNum * eventIdRepeatNum; }

  void setEventIdNum(int64_t eventIdNum, int64_t eventIdRepeatNum = 1) {
    this->eventIdNum = eventIdNum;
    this->eventIdRepeatNum = eventIdRepeatNum;
  }

  void repeatEventId() {
    assert(eventIdRepeatNum == 1);
    eventIdRepeatNum = eventIdNum;
    eventIdNum = 1;
  }
};

class SyncOp : public OperationBase {
public:
  std::optional<int> debugId;
  SyncOp(const OpType &opType, Operation *op, OperationBase *parentOp)
      : OperationBase(opType, op, parentOp) {}

  virtual std::unique_ptr<SyncOp> clone(Operation *op,
                                        OperationBase *parentOp) = 0;

  static bool classof(const OperationBase *e) {
    return e->opType >= OpType::SYNC_OP && e->opType < OpType::SYNC_OP_END;
  }
};

class SetWaitOp : public SyncOp {
public:
  llvm::SmallVector<int64_t> eventIds;
  hivm::TCoreType coreType{hivm::TCoreType::CUBE_OR_VECTOR};
  hivm::PIPE pipeSrc{hivm::PIPE::PIPE_UNASSIGNED};
  hivm::PIPE pipeDst{hivm::PIPE::PIPE_UNASSIGNED};
  EventIdInfo eventIdInfo;
  bool allAtOnce{false};
  bool checkFirstIter{false};
  bool checkLastIter{false};

  SetWaitOp(const OpType &opType, Operation *op, OperationBase *parentOp,
            const llvm::SmallVector<int64_t> &eventIds, hivm::PIPE pipeSrc,
            hivm::PIPE pipeDst)
      : SyncOp(opType, op, parentOp), eventIds(eventIds), pipeSrc(pipeSrc),
        pipeDst(pipeDst) {}

  static bool classof(const OperationBase *e) {
    return e->opType >= OpType::SW_FLAG_OP &&
           e->opType < OpType::SW_FLAG_OP_END;
  }
};

class SetFlagOp : public SetWaitOp {

private:
public:
  SetFlagOp(Operation *op, OperationBase *parentOp,
            const llvm::SmallVector<int64_t> &eventIds, hivm::PIPE pipeSrc,
            hivm::PIPE pipeDst)
      : SetWaitOp(OpType::SET_FLAG_OP, op, parentOp, eventIds, pipeSrc,
                  pipeDst) {}

  std::unique_ptr<SyncOp> clone(Operation *op,
                                OperationBase *parentOp) override {
    auto ret =
        std::make_unique<SetFlagOp>(op, parentOp, eventIds, pipeSrc, pipeDst);
    ret->coreType = coreType;
    ret->allAtOnce = allAtOnce;
    ret->checkFirstIter = checkFirstIter;
    ret->checkLastIter = checkLastIter;
    ret->eventIdInfo = eventIdInfo;
    return ret;
  }
  std::unique_ptr<SetFlagOp> clone() {
    auto ret =
        std::make_unique<SetFlagOp>(op, parentOp, eventIds, pipeSrc, pipeDst);
    ret->coreType = coreType;
    ret->allAtOnce = allAtOnce;
    ret->checkFirstIter = checkFirstIter;
    ret->checkLastIter = checkLastIter;
    ret->eventIdInfo = eventIdInfo;
    return ret;
  }

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::SET_FLAG_OP;
  }

  std::string str(int indent, bool recursive) const override;
};

class WaitFlagOp : public SetWaitOp {

private:
public:
  WaitFlagOp(Operation *op, OperationBase *parentOp,
             const llvm::SmallVector<int64_t> &eventIds, hivm::PIPE pipeSrc,
             hivm::PIPE pipeDst)
      : SetWaitOp(OpType::WAIT_FLAG_OP, op, parentOp, eventIds, pipeSrc,
                  pipeDst) {}

  std::unique_ptr<SyncOp> clone(Operation *op,
                                OperationBase *parentOp) override {
    auto ret =
        std::make_unique<WaitFlagOp>(op, parentOp, eventIds, pipeSrc, pipeDst);
    ret->coreType = coreType;
    ret->allAtOnce = allAtOnce;
    ret->checkFirstIter = checkFirstIter;
    ret->checkLastIter = checkLastIter;
    ret->eventIdInfo = eventIdInfo;
    return ret;
  }
  std::unique_ptr<WaitFlagOp> clone() {
    auto ret =
        std::make_unique<WaitFlagOp>(op, parentOp, eventIds, pipeSrc, pipeDst);
    ret->coreType = coreType;
    ret->allAtOnce = allAtOnce;
    ret->checkFirstIter = checkFirstIter;
    ret->checkLastIter = checkLastIter;
    ret->eventIdInfo = eventIdInfo;
    return ret;
  }

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::WAIT_FLAG_OP;
  }

  std::string str(int indent, bool recursive) const override;
};

class BarrierOp : public SyncOp {

public:
  hivm::PIPE pipe{hivm::PIPE::PIPE_UNASSIGNED};
  std::optional<hivm::TCoreType> coreType;

private:
public:
  BarrierOp(Operation *op, OperationBase *parentOp, hivm::PIPE pipe,
            std::optional<hivm::TCoreType> coreType = {})
      : SyncOp(OpType::BARRIER_OP, op, parentOp), pipe(pipe),
        coreType(coreType) {}

  std::unique_ptr<SyncOp> clone(Operation *op,
                                OperationBase *parentOp) override {
    return std::make_unique<BarrierOp>(op, parentOp, pipe, coreType);
  }
  std::unique_ptr<BarrierOp> clone() {
    return std::make_unique<BarrierOp>(op, parentOp, pipe, coreType);
  }

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::BARRIER_OP;
  }

  std::string str(int indent, bool recursive) const override;
};

// Buffer synchronization mode, encoded as a boolean attribute by codegen.
// MODE_UNASSIGNED is the unset default and is not a hardware mode.
enum class BufSyncMode : uint32_t { MODE0 = 0, MODE1 = 1, MODE_UNASSIGNED };

// Endpoint of a bracket on one pipe. Without a rotation loop, only the first
// allocated ID is used.
class BufSyncOp : public SyncOp {

public:
  BufSyncMode mode{BufSyncMode::MODE_UNASSIGNED};
  hivm::TCoreType coreType{hivm::TCoreType::CUBE_OR_VECTOR};
  hivm::PIPE pipe{hivm::PIPE::PIPE_UNASSIGNED};
  llvm::SmallVector<int64_t> bufIds;
  EventIdInfo eventIdInfo;

  BufSyncOp(const OpType &opType, Operation *op, OperationBase *parentOp,
            BufSyncMode mode, hivm::TCoreType coreType, hivm::PIPE pipe,
            const llvm::SmallVector<int64_t> &bufIds)
      : SyncOp(opType, op, parentOp), mode(mode), coreType(coreType),
        pipe(pipe), bufIds(bufIds) {}

  bool hasSameBufferStream(const BufSyncOp &other) const {
    return coreType == other.coreType && pipe == other.pipe &&
           mode == other.mode && bufIds == other.bufIds &&
           getMultibufferLoop() == other.getMultibufferLoop();
  }

  Loop *getMultibufferLoop() const {
    if (!eventIdInfo.multiBufferInfo)
      return nullptr;
    return llvm::dyn_cast_if_present<Loop>(
        eventIdInfo.multiBufferInfo->multibufferScope);
  }

  static bool classof(const OperationBase *e) {
    return e->opType >= OpType::BUF_SYNC_OP &&
           e->opType < OpType::BUF_SYNC_OP_END;
  }
};

class GetBufOpNode : public BufSyncOp {
public:
  GetBufOpNode(Operation *op, OperationBase *parentOp, BufSyncMode mode,
               hivm::TCoreType coreType, hivm::PIPE pipe,
               const llvm::SmallVector<int64_t> &bufIds)
      : BufSyncOp(OpType::GET_BUF_OP, op, parentOp, mode, coreType, pipe,
                  bufIds) {}

  std::unique_ptr<SyncOp> clone(Operation *op,
                                OperationBase *parentOp) override {
    auto clonedOp = std::make_unique<GetBufOpNode>(op, parentOp, mode, coreType,
                                                   pipe, bufIds);
    clonedOp->eventIdInfo = eventIdInfo;
    return clonedOp;
  }

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::GET_BUF_OP;
  }

  std::string str(int indent, bool recursive) const override;
};

class RlsBufOpNode : public BufSyncOp {
public:
  RlsBufOpNode(Operation *op, OperationBase *parentOp, BufSyncMode mode,
               hivm::TCoreType coreType, hivm::PIPE pipe,
               const llvm::SmallVector<int64_t> &bufIds)
      : BufSyncOp(OpType::RLS_BUF_OP, op, parentOp, mode, coreType, pipe,
                  bufIds) {}

  std::unique_ptr<SyncOp> clone(Operation *op,
                                OperationBase *parentOp) override {
    auto clonedOp = std::make_unique<RlsBufOpNode>(op, parentOp, mode, coreType,
                                                   pipe, bufIds);
    clonedOp->eventIdInfo = eventIdInfo;
    return clonedOp;
  }

  static bool classof(const OperationBase *e) {
    return e->opType == OpType::RLS_BUF_OP;
  }

  std::string str(int indent, bool recursive) const override;
};

// Bool comparator for sync ops ordering (used for containers).
bool operator<(const SyncOp &op1, const SyncOp &op2);
} // namespace mlir::hivm::syncsolver

#endif // BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_SYNCSOLVERIR_H
