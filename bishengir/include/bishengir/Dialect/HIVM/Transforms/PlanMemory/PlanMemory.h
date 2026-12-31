//===- PlanMemory.h ----Plan Buffer Memory Address ------------------------===//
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
#ifndef BISHENG_DIALECT_HIVM_TRANSFORMS_PLAN_MEMORY_H
#define BISHENG_DIALECT_HIVM_TRANSFORMS_PLAN_MEMORY_H

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/IR/HACCInterfaces.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/PlanMemory/BufferLifeVec.h"
#include "bishengir/Dialect/HIVM/Transforms/PlanMemory/InplaceReuseReachableMap.h"
#include "bishengir/Dialect/HIVM/Transforms/PlanMemory/OptMemPlanForPipeline.h"
#include "bishengir/Dialect/HIVM/Transforms/PlanMemory/VFInplaceReuseAnalyzer.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"

#include <list>
#include <random>

namespace mlir {
namespace hivm {

/// Various states when collecting gen-kill.
enum BufferStatus { UNDEFFINED = 0, DEFFINED, GENED, KILLED };

/// Pair of inplace Value.
using ValuePair = std::pair<Value, Value>;

/// Result status after plan memory.
enum PlanStatus {
  PLAN_SUCCESS = 0,
  RESTART_NEW_PLAN,
  CONTINUE_PLAN,
  PLAN_FAILED
};

/// Memory reuse plan mode can be achieved without conflicting life
/// intervals, offset = 0.
constexpr const int SPEC_LEVEL_0 = 0;

/// By increasing the lifespan by 1 without conflict,
/// memory reuse plan mode can be implemented to avoid dependency on
/// continuous instructions caused by plan, offset = 1.
constexpr const int SPEC_LEVEL_1 = 1;

/// do not reuse the buffer in same loop when pipe conflicts between vector and
/// dma.
constexpr const int SPEC_LEVEL_2 = 2;

/// do not reuse buffer when pipe conflicts and in different pipelined loop.
constexpr const int SPEC_LEVEL_3 = 3;

enum class UBCopyBankAllocStrategy {
  Normal,
  BoundChange,
  CrossBoundSplit,
};

inline llvm::StringRef getUBCopyBankModeName(PlanMemoryUBCopyBankMode mode) {
  if (mode == PlanMemoryUBCopyBankMode::OFF)
    return "off";
  if (mode == PlanMemoryUBCopyBankMode::PREFER)
    return "prefer";
  if (mode == PlanMemoryUBCopyBankMode::REQUIRE)
    return "require";
  return "unknown";
}

/// plan information of alloc buffer.
struct BufferInfo {
  /// Alloc operation of buffer.
  Operation *operation{nullptr};
  /// Space corresponding to buffer.
  hivm::AddressSpace bufferScope;
  /// The size required for the buffer.
  int64_t constBits{0};
  /// The type of element in the buffer.
  Type bufferType;
  /// Alias buffer does not participate in inplace.
  /// e.g :
  ///  alloc A
  ///  for(arg = A) :
  ///    alloc B
  ///    ...
  ///    alloc C
  ///    vadd ins(B, D), outs(C)
  ///    scf.yield C
  /// Put (A, C) in inplacePairList and inplace them together in next plan
  /// memory. Because here do not union the lifetime of A and C, just set the
  /// ignoreInplace of A and C to be true so that A will not be inplaced with
  /// other buffer due to wrong lifetime.
  /// TODO: Modify the lifetime of A and C and allow them to be inplaced further
  bool ignoreInplace{false};
  /// Buffer will use unique memory and will not share memory with other buffers
  bool memoryUnique{false};
  /// CV mix id from HIVMTightlyCoupledBufferAttr (-1 = not a tightly-coupled
  /// CV buffer). Used by the cross-scope tightly-coupled CV-buffer reuse
  /// analysis to identify a sharing pair.
  int32_t cvMixId{-1};
  /// Buffer pool ID of this allocation (-1 for a buffer outside a pool).
  int32_t bufferPoolId{-1};
};

/// linear operation info.
struct OpInfo {
  OpInfo(Operation *operation, int index)
      : operation(operation), index(index) {}
  Operation *operation{nullptr};
  int index{0};
};

struct GenKillEntry {
  /// record the gen operands, namely the operand buffer that is firstly written
  /// by operation.
  SmallVector<Value> gen;

  /// record the kill operands, namely the operand buffer that is last read by
  /// operation.
  SmallVector<Value> kill;
};

/// Record buffer life interval information.
struct BufferLife {
  BufferLife(Value buffer, int64_t start, int64_t end)
      : buffer(buffer), allocTime(start), freeTime(end) {}
  BufferLife(Value buffer) : buffer(buffer) {}
  /// buffer value.
  Value buffer;
  /// the buffer allocate time.
  int64_t allocTime{-1};
  /// the buffer free time.
  int64_t freeTime{-1};
};

/// Conflict-memo id types. Ids are unique per MemPlan instance; the two
/// names distinguish entry ids from bound ids at memo-key sites.
using EntryMemoId = uint32_t;
using BoundMemoId = uint32_t;

struct StorageEntry {
  explicit StorageEntry(EntryMemoId memoId) : memoId(memoId) {}
  /// Non-copyable: a copy would duplicate the memo id and alias memo keys.
  StorageEntry(const StorageEntry &) = delete;
  StorageEntry &operator=(const StorageEntry &) = delete;
  StorageEntry &operator=(StorageEntry &&) = delete;
  // Only move constructor is allowed.
  StorageEntry(StorageEntry &&) = default;

  /// The the buffer plan info.
  BufferInfo *bufInfo{nullptr};

  /// The lifespan of a buffer.
  BufferLifeVec bufferLifeVec;

  /// The children of this entry, not including itself.
  SmallVector<StorageEntry *> mergedChildren;

  /// The current entry needs to be planed an aligned size.
  uint64_t alignedConstBits{0};

  /// The current entry's child index.
  int childIdx = -1;

  /// The starting address after the current entry allocation.
  uint64_t bitsOffset{0};

  /// Allocs that inplace buffer this entry.
  SmallVector<Value> inplaceBuffers;

  /// All otherBuffer relation StorageEntry entries.
  /// This vector stores all additional entries (multiBufferNum - 1 entries).
  SmallVector<StorageEntry *> otherBufferRelationEntries;

  /// For an expanded multi-buffer "other" slot, points back to the first
  /// buffer of the same multi-buffer set. Null for the first buffer / single
  /// buffer entries.
  StorageEntry *firstBufferRelationEntry{nullptr};

  /// Speculative plan level last successfully applied to this entry via
  /// UpdateOutline. Used so multi-buffer siblings planned at the same level
  /// can be rolled back together.
  int appliedSpecLevel{-1};

  /// The number of multibuffer optimization.
  /// note: default 1 which means single buffer and does not do multibuffer
  /// optimization.
  uint32_t multiBufferNum{1};

  /// Conflict-memo id, assigned at construction from the owning MemPlan's
  /// id counter; unique per MemPlan instance, never reused.
  const EntryMemoId memoId;

  /// The buffer's own life, if this entry still stores it as an endpoint.
  std::optional<BufferLifeView> GetBufferLifeByValue(Value v) const;
};

struct MemoryBound {
  MemoryBound(BufferLifeVec life, uint64_t o, uint64_t e, const StorageEntry *s,
              BoundMemoId memoId)
      : bufferLifeVec(std::move(life)), offset(o), extent(e),
        lastStorageEntry(s), memoId(memoId) {}
  /// Non-copyable: a copy would duplicate the memo id and alias memo keys.
  MemoryBound(const MemoryBound &) = delete;
  MemoryBound &operator=(const MemoryBound &) = delete;
  MemoryBound &operator=(MemoryBound &&) = delete;
  // Only move constructor is allowed.
  MemoryBound(MemoryBound &&) = default;
  /// collection of buffer plan and free time which use this Memory
  BufferLifeVec bufferLifeVec;
  /// offset of tagged memory
  uint64_t offset;
  /// extent of this bound
  uint64_t extent;
  /// always record storage entry of last plan
  const StorageEntry *lastStorageEntry;
  /// Conflict-memo id, assigned at construction from the owning MemPlan's
  /// id counter; unique per MemPlan instance, never reused.
  const BoundMemoId memoId;
};
using MemBoundList = std::list<std::shared_ptr<MemoryBound>>;
using MemBoundListConstIter = MemBoundList::const_iterator;

/// record of buffer plan. used for speculative rollback
struct PlanRecord {
  /// speculative level of this plan
  int specLevel;
  /// child index
  int childIdx;
  /// if this plan split last memory bound
  bool tailed;
  /// if this plan has bank offset memory bound
  bool headed;
  /// split number of entry
  size_t splitNums;
  /// record the entry for bank info
  StorageEntry *entry;
  /// the whole extent,add all the split e together
  uint64_t allExtent;
  /// inserted memory bound node
  std::shared_ptr<MemoryBound> firstMemBound;
  /// replaced memory bound node
  MemBoundList replaced;
  /// When the current PlanRecord is rolled back, it must be rolled back
  /// directly.
  bool isDirectlyRollback;
};

using PlanRecHis = SmallVector<PlanRecord>;

struct SpecInfo {
  int maxLevel = SPEC_LEVEL_3;
  int minLevel = SPEC_LEVEL_0;
  int specLevel = SPEC_LEVEL_3;
  int childIdx = -1;
  /// The child index at which recovery mode begins. After a rollback, the
  /// specLevel is lowered to retry the failed entry; once childIdx catches up
  /// to this index, specLevel is restored to maxLevel.
  int rollBackStopIdx = 0;
  int rollbackIdx = -1;
  uint64_t rollbackAddr = UINT64_MAX;
};

struct OutlineSectionInfo {
  OutlineSectionInfo() = default;
  OutlineSectionInfo(MemBoundListConstIter &start, MemBoundListConstIter &end,
                     uint64_t s, bool isDirectlyRollback)
      : mem_start(start), mem_end(end), size(s),
        isDirectlyRollback(isDirectlyRollback) {}
  /// The start of memory plan
  MemBoundListConstIter mem_start;
  /// The end of memory plan
  MemBoundListConstIter mem_end;
  /// The size of memory plan
  uint64_t size{0};
  /// When the current PlanRecord is rolled back, it must be rolled back
  /// directly.
  bool isDirectlyRollback;
};

struct StatusWrapper {
  /// Is it enough to roll back
  bool hasEnoughRollBackSize;
  /// The size required for the buffer
  uint64_t alignedConstBits;
  /// spec info
  SpecInfo *si;
  /// current outline info
  MemBoundList &outline;
  /// current history plan info
  PlanRecHis &history;
  /// for origin e StorageEntry
  StorageEntry *RootE;
};

/// Example IR for preload buffer reuse:
/// 1:  func.func {
/// 2:    scf.for {
/// 3:      %alloc = memref.alloc()
/// 4:      annotation.mark %alloc {hivm.preload_local_buffer}
/// 5:      scope.scope : () -> () {
/// 6:        ops
/// 7:        hivm.hir.load outs(%alloc)
/// 8:        ops
/// 9:      } {preload_num = 1}
/// 10:     scope.scope : () -> () {
/// 11:       %alloc_0 = memref.alloc()
/// 12:       func.call @vf_reuse_direct(%alloc, %alloc_0)
/// 13:       read %alloc_0
/// 14:       scope.return
/// 15:     } {preload_num = 0}
/// 16:   }
/// 17:   return
/// 18: }
///
/// Preload buffer %alloc is generated at line 7 (hivm.hir.load) and killed at
/// line 12 (func.call). A preload buffer is alive across scopes, so the two
/// idle intervals within each scope can be reused by other buffers:
///   - genScope before genOp (line 6): %alloc is allocated but not yet loaded,
///     so its storage is free before line 7.
///   - killScope after killOp (line 13): %alloc has been consumed by the call,
///     so its storage is free after line 12.
///
/// These two reusable intervals are recorded as reuseableBufferLifeBeforeGen
/// and reuseableBufferLifeAfterKill respectively.
/// Besides, genScope and killScope must have different preload_num.
struct PreloadBufferReuseableInfo {
  /// preload Buffer
  Value preloadBuffer;
  /// gen opInfo
  OpInfo *genInfo;
  /// reuseable buffer life in genScope before genOp
  std::shared_ptr<BufferLife> reuseableBufferLifeBeforeGen;
  /// gen scope preload num
  int64_t genScopePreloadNum;
  /// kill opInfo
  OpInfo *killInfo;
  /// reuseable buffer life in killScope after killOp
  std::shared_ptr<BufferLife> reuseableBufferLifeAfterKill;
  /// kill scope preload num
  int64_t killScopePreloadNum;
};

enum class BankBufferKind { Multi, TCB, Preload };
using BankBufferKinds = llvm::SmallSet<BankBufferKind, 3>;

/// A statically analyzable UB-to-UB copy whose source and destination
/// addresses must have the same 256-byte residue. `srcRoot` and `dstRoot` are
/// unique alloc roots; the biases are the accessed-range offsets from those
/// roots, in bits.
struct BankCopy {
  hivm::CopyOp copyOp;
  Value srcRoot;
  Value dstRoot;
  int64_t srcBiasBits{0};
  int64_t dstBiasBits{0};
  uint64_t copyBits{0};
  /// Empty means normal; preserve special kinds across TCB pool fallback.
  BankBufferKinds srcKinds, dstKinds;
};

/// One copy constraint from a storage entry to its peer.
struct BankEdge {
  StorageEntry *peer;
  uint64_t thisBiasBits, peerBiasBits;
  uint64_t copyBits;
  Operation *copyOp;
  bool thisIsNormal;
  bool peerIsNormal;
};

/// Whether planned peers impose no, one, or conflicting residues.
enum class BankResidueStatus { Unconstrained, Known, Conflict };

/// Residue constraints for an entry.
struct BankResidueResult {
  BankResidueStatus status = BankResidueStatus::Unconstrained;
  uint64_t residue = 0;          // Selected target residue.
  uint64_t preferredResidue = 0; // Largest copy's residue on conflict.
};

/// Pair of alias buffer and whether the alias buffer is conditional
using BufferCondPair = std::pair<Value, bool>;

class MemLivenessAnalysis {
public:
  MemLivenessAnalysis(func::FuncOp func, MemPlanMode planMode,
                      bool disableTightlyCoupledBufferReuse,
                      PlanMemoryUBCopyBankMode planMemoryUBCopyBankMode,
                      uint32_t randomSeed = 0,
                      bool enableMmadL0Planning = false)
      : func_(func), planMode(planMode),
        disableTightlyCoupledBufferReuse(disableTightlyCoupledBufferReuse),
        enableMmadL0Planning(enableMmadL0Planning),
        planMemoryUBCopyBankMode(planMemoryUBCopyBankMode),
        randomSeed(randomSeed), randomGenerator(this->randomSeed) {}

  void build();

  func::FuncOp getFunction() const { return func_; }

  /// linear operation info.
  SmallVector<std::unique_ptr<OpInfo>> linearOperation;

  /// map from buffer value to its buffer information.
  llvm::MapVector<Value, BufferInfo> bufferInfos;

  /// map from buffer to its lifetime.
  DenseMap<Value, std::shared_ptr<BufferLife>> buffer2Life;

  /// map from preload buffer to its reuseable info
  DenseMap<Value, PreloadBufferReuseableInfo> preloadBufferReuseableInfo;

  /// map from operation to its gen and kill buffer.
  DenseMap<OpInfo *, GenKillEntry> genKillMap;

  /// record the map from the buffer to its number of buffer if it does
  /// multibuffer optimization.
  /// note: the map only record the buffer which do multi buffer
  /// optimization and ignore single buffer.
  DenseMap<Value, uint32_t> buffer2MultiNum;

  /// record inplace pair list.
  SmallVector<ValuePair> inplacePairList;

  /// record marked buffer used in multi scope operations.
  SetVector<Value> preloadBuffers;

  /// record preload buffers by their enclosing preload loop.
  DenseMap<Operation *, SetVector<Value>> preloadLoop2Buffers;

  /// UB-to-UB copies that participate in bank conflict avoidance.
  SmallVector<BankCopy> bankCopies;
  /// TCB roots before pool fallback clears their metadata.
  DenseSet<Value> bankTcbRoots;

  /// now plan mode is LOCAL_MEM_PLAN.
  bool isLocalMemPlan() const;

  /// now plan mode is GLOBAL_WORKSPACE_PLAN.
  bool isGlobalWorkSpaceMemPlan() const;

  /// Collect static, contiguous 1D UB-to-UB copy information.
  void collectUBCopyBankCopies(bool preserveTcbRoots);

private:
  /// Return the special kinds of an eligible UB copy buffer.
  std::optional<BankBufferKinds> getBankBufferKinds(Value root);

  void RecursionIR(Region *region, const Liveness &live);

  /// Get the buffer used within the loop and defined outside the loop.
  SmallVector<Value> GetLiveBuffersInLoop(LoopLikeOpInterface loopOp,
                                          const Liveness &live);

  /// Update for Op tensor init args and tensor result args alias info.
  void UpdateInitAndResAlias(DestinationStyleOpInterface dstStyleOp);

  /// Recursive operation while.
  void RecursiveWhileOp(scf::WhileOp whileOp, const Liveness &live);

  /// Update while Op init args region iter args alias info.
  void UpdateWhileOpInitArgsAlias(scf::WhileOp whileOp);

  /// Update whileOp result buffer/region iter arg/yielded buffer args alias
  /// info.
  void UpdateWhileOpBufferAlias(scf::WhileOp whileOp);

  /// Update ConditionOp operands buffer/whileOp after args alias info.
  void UpdateConditionOpBufferAlias(scf::ConditionOp conditionOp);

  /// Recursive operation for.
  void RecursiveForOp(scf::ForOp forOp, const Liveness &live);

  /// Update for Op init args region iter args alias info.
  void UpdateForOpInitArgsAlias(scf::ForOp forOp);

  /// Update forOp result buffer/region iter arg/yielded buffer args alias info.
  void UpdateForOpBufferAlias(scf::ForOp forOp);

  /// Recursive operation if.
  void RecursiveIfOp(scf::IfOp ifOp, const Liveness &live);

  /// Update branch dest arg and operand buffer alias info.
  void UpdateBranchOpAlias(Block *brBlock, OperandRange destOperands);

  /// Update buffer alias information for ifop.
  void UpdateIfOpBufferAlias(scf::IfOp ifOp, scf::YieldOp yieldOp);

  /// Recursive operation scope.
  void RecursiveScopeOp(scope::ScopeOp scopeOp, const Liveness &live);

  /// Update buffer alias information for scopeop.
  void UpdateScopeOpBufferAlias(scope::ScopeOp scopeOp,
                                scope::ReturnOp returnOp);

  /// Update and obtain op info information.
  OpInfo *UpdateLinearOperation(Operation *op);

  /// Obtain all information about the buffer.
  void UpdateOpBufferInfo(Operation *op, const ValueRange &results);

  /// Generate buffer info.
  BufferInfo GenerateBufferInfo(Operation *op, Value operand);

  /// Obtain the buffer info of plan operation.
  BufferInfo GetBufferInfo(Operation *op, Value operand,
                           hivm::AddressSpace bufferScope);

  /// Process gen buffer based on the result value of op.
  void UpdateOpGenInfo(OpInfo *opInfo, const ValueRange &results);

  /// Update normal operand gen information on buffer.
  void UpdateOperandGenInfo(OpInfo *opInfo, Value operand);

  /// Update temp buffer for DestinationStyleOpInterface op.
  void UpdateOpTempGenInfo(OpInfo *opInfo);

  /// Update temp buffer for ignoring inplace.
  void UpdateExtraBufferIgnoreInplace(const ValueRange &results);

  /// Update the alias relationship between buffer and aliasBuffer according to
  /// condition.
  /// NOTE :
  /// 1. aliasBuffersOfBuffer: the alias buffers of `buffer`, including `buffer`
  /// itself
  /// 2. aliasBuffersOfAliasBuffer: the alias buffers of `aliasBuffer`,
  /// including `aliasBuffer` itself
  void UpdateBuffer2AliasVec(Value buffer, Value aliasBuffer,
                             const SetVector<Value> &aliasBuffersOfBuffer,
                             const SetVector<Value> &aliasBuffersOfAliasBuffer,
                             bool hasCond);

  /// Update the relationship of buffer aliases.
  void UpdateBufferAlias(Value buffer, Value aliasBuffer, bool hasCond = false,
                         bool isIgnoreInplace = false);

  /// Query the condition recorded for the alias between `buffer` and
  /// `aliasValue`. Returns false when the pair is not recorded.
  bool GetBufferAliasCond(Value buffer, Value aliasValue) const;

  /// Record `cond` for the alias between `buffer` and `aliasValue`. A pair
  /// that is already recorded keeps its condition: the product in
  /// UpdateBuffer2AliasVec crosses whole alias clusters rather than walking
  /// paths, so a later visit can reach a pair that is known to be
  /// unconditional and carry a condition that belongs to another member of
  /// the cluster.
  void RecordBufferAliasCond(Value buffer, Value aliasValue, bool cond);

  /// Get alias buffer information.
  SmallVector<BufferCondPair> GetAliasBufferCondPairs(Value aliasBuffer) const;

  /// Get alias buffers.
  SetVector<Value> GetAliasBuffers(Value aliasBuffer) const;

  /// Check whether there is an unknown operation with buffer
  /// information.
  LogicalResult CheckIfUnknownOpTouchBuffer(Operation *op) const;

  /// Determine whether the current operation can be skipped.
  bool isSkippableOp(Operation *op) const;

  /// Update multi buffer information.
  void UpdateMultiBufferInfo(annotation::MarkOp markOp, Value memrefVal);

  /// Update store op information.
  void UpdateStoreOpInfo(OpInfo *opInfo, const Value storeValue,
                         const Liveness &live);

  /// Check if it is local buffer with memory space
  LogicalResult CheckLocalBufferAllocOp(Operation *op) const;

  /// kill buffer handle.
  void OpKillHandle(OpInfo *opInfo, const Liveness &live, Block *block);

  /// Process kill buffer based on the result live of op.
  void UpdateOpKillInfo(OpInfo *opInfo, Value operand, const Liveness &live);

  /// Whether afterBlock is after beforeBlock.
  bool IsBlockAfter(Block *afterBlock, Block *beforeBlock) const;

  /// Whether the value is dead after a certain operation.
  bool IsDeadAfterOp(Value value, Operation *operation) const;

  /// Have all alias buffer been killed.
  bool AllDeadAfter(Operation *op, SetVector<Value> aliasVec,
                    const Liveness &live) const;

  /// Determine whether two operation are in the same block or op2 is the
  /// ancestor of op1.
  bool isParentOpDominate(Operation *op1, Operation *op2) const;

  /// Check if a buffer is a preload buffer.
  bool IsPreloadBuffer(Value buffer) const;

  /// Check whether operand is marked buffer used in multi scope operations.
  void UpdatePreloadBuffers(annotation::MarkOp markOp, memref::AllocOp allocOp);

  /// Update gen info of preload buffers to their enclosing loop op.
  void UpdatePreloadBuffersGenInfo(OpInfo *opInfo);

  /// Update kill info of preload buffers to their enclosing loop op.
  void UpdatePreloadBuffersKillInfo(OpInfo *opInfo);

  /// Generate preload buffer reuseable lifetime vector.
  void GeneratePreloadBufferReuseableInfo();

  /// Generate preload buffers reuseable info and extend preload buffer lifetime
  /// from scope to parent for.
  void PreprocessPreloadBuffersBufferLife();

  /// Dump preload buffer reuseable info for debugging.
  void DumpPreloadBufferReuseableInfo() const;

  /// Process mark op and update buffer's gen and kill.
  void ProcessMarkOp(annotation::MarkOp markOp, OpInfo *curOpInfo,
                     const Liveness &live);

  /// Process AllocOp that don't need to plan memory and if return allocOp, we
  /// need to run UpdateOpGenInfo manually.
  bool ProcessMarkOpForTightlyCoupledCV(annotation::MarkOp markOp,
                                        memref::AllocOp allocOp);

  /// Record pool membership on the allocation underlying the marked buffer.
  void UpdateBufferPoolInfo(annotation::MarkOp markOp, memref::AllocOp allocOp);

  /// Update bufferInfos for AllocOp which need to plan unique memory.
  void UpdateMemoryUniqueBufferInfo(annotation::MarkOp markOp,
                                    memref::AllocOp allocOp);

  /// If buffer is used by multi vector scope, update buffer's gen and kill to
  /// the start and end of `for` op which is the parent op of `scope` op.
  void UpdatePreloadBuffersGenKillMap();

  /// Generate buffer's life time.
  void GenerateBufferLife();

  /// initialize the buffers that must be inplaced together
  /// namely, the alias buffers of memref.alloc,
  /// e.g. for iter arg and for yield.
  void InitializeInplacePairList();

  mlir::SetVector<Value>
  currentlyLiveValuesOrdered(const LivenessBlockInfo *livenessInfo,
                             Operation *op) const;

  template <typename RangeT> RangeT getShuffledRange(const RangeT &range) {
    RangeT rangeClone = range;
    std::shuffle(rangeClone.begin(), rangeClone.end(), randomGenerator);
    return rangeClone;
  }

  func::FuncOp func_;

  /// different mode for mem plan.
  MemPlanMode planMode;

  /// Disable tightly coupled buffer reuse. Default is false
  bool disableTightlyCoupledBufferReuse;

  /// Enable explicit A5 cube planning only for functions containing MMAD L0.
  bool enableMmadL0Planning;

  /// UB-to-UB copy bank conflict avoidance mode.
  PlanMemoryUBCopyBankMode planMemoryUBCopyBankMode;

  /// Gen-kill status corresponding to buffer.
  DenseMap<Value, BufferStatus> buffer2status;

  /// map on buffer alias, and whether the alias buffer is conditional.
  llvm::MapVector<Value, SmallVector<BufferCondPair>> buffer2AliasVec;

  int seqIndex{0};

  /// random seed for shuffle operation order in plan memory.
  uint32_t randomSeed{0};

  /// random generator for shuffle operation order in plan memory.
  std::mt19937 randomGenerator;

  /// record AllocOp that don't need to plan memory. For example, in
  /// CV-separated architectures, we don't need to plan UB address in AIC func.
  DenseSet<Value> skipMemPlan;
};

/// Pair of StorageEntry.
using StorageEntryIdPair = std::pair<EntryMemoId, EntryMemoId>;

/// Map from buffer value to its planned memory address(es).
using Buffer2Offsets = DenseMap<Value, SmallVector<uint64_t>>;

/// Result of planning one function: the assigned buffer offsets and the roots
/// of preload-local buffers.
using PlanResult = std::pair<Buffer2Offsets, DenseSet<Value>>;

/// Collect bank conflict SE info into bank graph.
using BankGraph = DenseMap<StorageEntry *, SmallVector<BankEdge>>;

class MemPlan {
public:
  MemPlan(MemPlanMode planMode, bool enableGlobalReuse,
          bool enableMemoryDisplay, bool restrictInplaceAsISA,
          int simtVFDynamicSize, bool disableVFReachableCheck,
          PlanMemoryUBCopyBankMode planMemoryUBCopyBankMode,
          PlanMemoryStrategy planMemoryStrategy = PlanMemoryStrategy::DEFAULT,
          bool enableMmadL0Planning = false)
      : enableMemoryDisplay(enableMemoryDisplay), planMode(planMode),
        enableGlobalReuse(enableGlobalReuse),
        restrictInplaceAsISA(restrictInplaceAsISA),
        simtVFDynamicSize(simtVFDynamicSize),
        disableVFReachableCheck(disableVFReachableCheck),
        planMemoryUBCopyBankMode(planMemoryUBCopyBankMode),
        planMemoryStrategy(planMemoryStrategy),
        enableMmadL0Planning(enableMmadL0Planning),
        vfInplaceReuseInfo(nullptr) {}

  virtual ~MemPlan() = default;

  LogicalResult plan(bool emitErrors = true);

  /// Plan a subset of the buffer set instead of the whole function.
  ///
  /// The subset entry `PlanNamespaceOfLocalBuffer` fills the analysis results
  /// for the members of one BMU region and switches this on, so the stages that
  /// need the whole function's buffer set are skipped. It is false for every
  /// call of the pass, so the pass keeps planning exactly as before.
  void setSubsetMode(bool enable) { subsetMode = enable; }

  /// Ignore the "the required size fits, so no reuse is needed" shortcut and
  /// always look for a reuse layout. The subset entry sets it because a region
  /// is sized by reuse: without it the members would be laid out end to end.
  void setForceReuse(bool enable) { forceReuse = enable; }
  /// Report whether allocation failed only in UB.
  bool failedOnlyInUB() const;
  /// Emit final allocation diagnostics and populate memory-display errors.
  void EmitPlanMemoryFailureInfo();

  /// Get buffer2Offsets
  inline Buffer2Offsets GetBuffer2Offsets() { return buffer2Offsets; }

  /// Local buffers folded onto a preload storage entry during plan that do
  /// not already carry `hivm.preload_local_buffer` (the preload TCB itself
  /// is excluded). These need the mark added at pointer_cast materialization
  /// so create-preload applies the same bank rotation to them.
  inline const DenseSet<Value> GetPreloadLocalBuffers() const {
    return preloadLocalBuffers;
  }

  /// Borrow the operation order and preserve the OpInfo keys in genKillMap.
  /// The analysis must outlive this plan.
  void SetLinearOperation(llvm::ArrayRef<std::unique_ptr<OpInfo>> linearOp) {
    linearOperation = linearOp;
  }

  inline void SetBufferInfos(llvm::MapVector<Value, BufferInfo> bufsInfo) {
    bufferInfos = bufsInfo;
  }

  inline void
  SetBuffer2Life(DenseMap<Value, std::shared_ptr<BufferLife>> buf2Life) {
    buffer2Life = buf2Life;
  }

  inline void SetGenKillMap(DenseMap<OpInfo *, GenKillEntry> gkMap) {
    genKillMap = gkMap;
  }

  inline void SetBuffer2MultiNum(DenseMap<Value, uint32_t> buf2MulBufNum) {
    buffer2MultiNum = buf2MulBufNum;
  }

  inline void SetInplacePairList(SmallVector<ValuePair> inplaceList) {
    inplacePairList = inplaceList;
  }

  inline void SetVFInplaceReuseInfo(VFCallInplaceReuseInfo *inplaceReuseInfo) {
    vfInplaceReuseInfo = inplaceReuseInfo;
  }

  inline void SetPreloadBufferReuseableInfo(
      DenseMap<Value, PreloadBufferReuseableInfo> info) {
    preloadBufferReuseableInfo = info;
  }

  inline void SetBankCopiesInfo(SmallVector<BankCopy> vec) {
    bankCopies = std::move(vec);
  }

  inline void SetBankTcbRoots(DenseSet<Value> roots) {
    bankTcbRoots = std::move(roots);
  }

  /// Setup the device's storage specs
  LogicalResult InitMemSpecsFromModule(func::FuncOp funcOp);

  func::FuncOp func_;

  /// enable memory display tools.
  bool enableMemoryDisplay;

  /// when plan memory failed, record error info
  DenseMap<hivm::AddressSpace, std::string> errorInfo;

  void SetMemscope2rootSuccessStorageEntry();

  llvm::MapVector<hivm::AddressSpace, StorageEntry *>
  GetMemscope2rootStorageEntry() {
    return memscope2rootStorageEntry;
  }

  llvm::MapVector<hivm::AddressSpace, StorageEntry *>
  GetMemscope2rootFailStorageEntry() {
    return memscope2rootFailStorageEntry;
  }

  llvm::MapVector<hivm::AddressSpace, StorageEntry *>
  GetMemscope2rootSuccessStorageEntry() {
    return memscope2rootSuccessStorageEntry;
  }

protected:
  void prepareNoReuseLayout();
  virtual void PlanBuffersWithoutReuse(StorageEntry *rootStorageEntry,
                                       size_t alignUnit);
  void commitBankNoReuseLayout(StorageEntry *rootStorageEntry,
                               size_t alignUnit);
  void buildEnabledBankGraph();
  /// Visit copy neighbors and slots belonging to the same multi-buffer.
  void forEachBankNeighbor(
      StorageEntry *entry,
      llvm::function_ref<void(StorageEntry *, uint64_t, uint64_t)> visit) const;
  size_t getBankDegree(StorageEntry *entry) const;
  bool hasBankConflict() const;
  void buildBankComponents();
  LogicalResult MultiSpecPlan(SpecInfo &si, MemBoundList &outline,
                              PlanRecHis &history, StorageEntry *entry);
  LogicalResult trySpecLevels(SpecInfo &si, MemBoundList &outline,
                              PlanRecHis &history, StorageEntry *entry,
                              UBCopyBankAllocStrategy strategy,
                              bool allowPreloadReuse);
  LogicalResult SpecAlloc(MemBoundList &outline, PlanRecHis &history,
                          StorageEntry *entry, const SpecInfo &si, int level,
                          UBCopyBankAllocStrategy strategy);

  /// Subset planning mode and the reuse override of the subset entry; both are
  /// false for a whole-function plan.
  bool subsetMode{false};
  bool forceReuse{false};

private:
  friend class MemPlanPreferUBConflict;
  friend class MemPlanRequireUBConflict;

  /// different mode for mem plan.
  MemPlanMode planMode;

  /// Enable global workspace reuse.
  bool enableGlobalReuse;

  /// enable HIVM op plan memory inplace
  bool restrictInplaceAsISA;

  /// Dynamic ub size(KB) for simt VF. Default is 216
  int simtVFDynamicSize;

  /// Disable VF load/store reachability check for inplace reuse.
  bool disableVFReachableCheck;

  /// UB-to-UB copy bank conflict avoidance mode.
  PlanMemoryUBCopyBankMode planMemoryUBCopyBankMode;

  /// Strategy for reordering storage entries during plan memory.
  PlanMemoryStrategy planMemoryStrategy;

  /// Per-function policy shared with liveness and DMA/scalar buffer analysis.
  bool enableMmadL0Planning;

  /// inplace-reuse info for the vf call.
  VFCallInplaceReuseInfo *vfInplaceReuseInfo;

  /// StorageEntry generate.
  void GenerateStorageEntry();

  /// Mark the first local allocation failure if legacy CV can be retried.
  void MarkPreloadV2Overflow();

  /// Prepare the memref.alloc plan.
  PlanStatus PlanLocalMemAddress();

  /// Prepare the memrefExt.alloc_workspace plan.
  PlanStatus PlanWorkSpaceMemAddress();

  /// merge all storage entry to the first storage entry for WorkSpaceArg.
  void MergeSameWorkSpaceArgSE();

  /// Start plan for same work space arg offset.
  PlanStatus PlanMemOffsetOfWholeWorkSpace();

  /// Enable global workspace no reuse.
  void GlobalWorkspaceNoReuse(StorageEntry *rootStorageEntry);

  /// Verify that constBits is legal.
  void ValidateParameters(std::unique_ptr<StorageEntry> &e) const;

  /// Expanding the Storage Entry due to the addition of MultiBuffer.
  void ExpandMultiBufferStorageEntry();

  /// merge all storage entry to the first storage entry.
  void MergeSameScopeSE();

  /// merge all storage entry which can be inplaced.
  void MergeInplaceSE();

  /// Start plan.
  PlanStatus PlanMemAddressOfWholeLocalBuffer();

  /// Plan memory for single spaceLevel and return maxAllocBits
  uint64_t PlanMemAddressForSingleLevel(StorageEntry *rootStorageEntry,
                                        int specLevel);

  /// Adjust the allocation order of rootStoreEntry to prioritize the allocation
  /// of buffers corresponding to DMA.
  StorageEntry *GetReorderRootStorageEntry(StorageEntry *rootStorageEntry);

  /// Move special copy endpoints ahead of normal buffers in PREFER.
  void
  collectBankSpecialEntries(SmallVectorImpl<StorageEntry *> &entries,
                            SmallVectorImpl<StorageEntry *> &special) const;

  /// Apply the bank mode's entry ordering after the common classification.
  SmallVector<StorageEntry *>
  orderBankEntries(ArrayRef<StorageEntry *> memUnique,
                   SmallVectorImpl<StorageEntry *> &dma,
                   SmallVectorImpl<StorageEntry *> &other,
                   SmallVectorImpl<StorageEntry *> &scalar);

  /// Order REQUIRE anchors and members ahead of other entries.
  SmallVector<StorageEntry *>
  orderRequiredBankEntries(ArrayRef<StorageEntry *> memUnique,
                           SmallVectorImpl<StorageEntry *> &dma,
                           SmallVectorImpl<StorageEntry *> &other,
                           SmallVectorImpl<StorageEntry *> &scalar);

  /// Move REQUIRE graph entries into the anchor and member lists.
  void
  collectBankComponentEntries(SmallVectorImpl<StorageEntry *> &entries,
                              SmallVectorImpl<StorageEntry *> &anchors,
                              SmallVectorImpl<StorageEntry *> &members) const;

  /// Calculate a bank-aware no-reuse layout without modifying entries.
  void LayoutNoReuseOffsets(StorageEntry *rootStorageEntry, size_t alignUnit,
                            DenseMap<const StorageEntry *, uint64_t> &offsets,
                            uint64_t &requiredSize);

  /// Obtain buffer space size and alignment information.
  std::pair<size_t, size_t> GetBufferSpaceInfo(hivm::AddressSpace &space) const;

  /// Allocate using the original bound-start search.
  LogicalResult SpecAllocNormal(MemBoundList &outline, PlanRecHis &his,
                                StorageEntry *e, const SpecInfo &si,
                                int localLevel);

  /// Allocate at an existing bound start with the required bank residue.
  LogicalResult SpecAllocConflictBoundChange(MemBoundList &outline,
                                             PlanRecHis &his, StorageEntry *e,
                                             const SpecInfo &si, int localLevel,
                                             uint64_t residue);

  /// Split across bounds, allowing the allocation to extend into later bounds.
  LogicalResult
  SpecAllocConflictCrossBoundSplit(MemBoundList &outline, PlanRecHis &his,
                                   StorageEntry *e, const SpecInfo &si,
                                   int localLevel, uint64_t residue);

  /// Tell the caller how to continue searching after checking a section.
  enum class SpecAllocStep {
    Continue,          // Extend the current section.
    SkipCoveredBounds, // Advance past the checked bounds.
    NextStart,         // Try the next start bound.
    NextCandidate,     // Try the next address in the current bound.
    Success            // The allocation was committed.
  };

  /// Check and commit one candidate section; callers control traversal.
  SpecAllocStep
  TrySpecAllocSection(MemBoundList &outline, PlanRecHis &his, StorageEntry *e,
                      const SpecInfo &si, int localLevel,
                      MemBoundListConstIter &start, MemBoundListConstIter end,
                      uint64_t size, std::optional<uint64_t> candidate,
                      SmallVector<ValuePair> &stallPipelineInplacePairs);

protected:
  using BankOffsetLookup =
      llvm::function_ref<std::optional<uint64_t>(const StorageEntry *)>;

  /// Compute the current entry's residue from a peer's access offset.
  static uint64_t bankResidueFromPeer(uint64_t peerOffset, uint64_t thisBias,
                                      uint64_t peerBias);

  /// Analyze residues required by peers with committed offsets.
  virtual BankResidueResult
  analyzeBankResidue(const StorageEntry *entry,
                     BankOffsetLookup lookupPeerOffset,
                     uint64_t placementHint) const;

private:
  /// Check whether current buffer conflicts with the history buffers.
  bool VerifyConflictStageCommon(
      PlanRecHis &his, const StorageEntry *e, MemBoundListConstIter &start,
      const MemBoundList &outline,
      std::function<bool(const StorageEntry *, const StorageEntry *)>
          conflictChecker,
      std::optional<uint64_t> candidate = std::nullopt);

  /// spec_level == SPEC_LEVEL_3, do not reuse buffer when pipe conflicts.
  bool VerifyConflictStage3(PlanRecHis &his, const StorageEntry *e,
                            int specLevel, MemBoundListConstIter &start,
                            const MemBoundList &outline,
                            std::optional<uint64_t> candidate = std::nullopt);

  /// spec_level == SPEC_LEVEL_2, do not reuse the buffer in same loop when pipe
  /// conflicts between vector and dma.
  bool VerifyConflictStage2(PlanRecHis &his, const StorageEntry *e,
                            int specLevel, MemBoundListConstIter &start,
                            const MemBoundList &outline,
                            std::optional<uint64_t> candidate = std::nullopt);

  /// spec_level == SPEC_LEVEL_1, pure single can reuse with mb.
  /// otherBufferOffsets will contain multiBufferNum - 1 elements.
  bool VerifyConflictStage1(MemBoundList &outline, PlanRecHis &his,
                            StorageEntry *e,
                            const OutlineSectionInfo &outlineInfo,
                            SmallVectorImpl<uint64_t> &otherBufferOffsets);

  /// check if e1 and e2 has pipe conflict.
  bool PipeConflict(const StorageEntry *e1, const StorageEntry *e2,
                    DenseMap<StorageEntryIdPair, bool> &conflictMap);

  /// check if e1 and e2 has same parent loop.
  bool PipeConflictInSameLoop(const StorageEntry *e1, const StorageEntry *e2);

  /// spec_level == SPEC_LEVEL_3, MTE2/MTE3 is pipe conflict with all existing
  /// allocation. check if current entry has OptDmaPipe-conflict with buffers
  /// already allocate at current position. if conflict exists, continue loop
  /// until first not-conflict iter is found. Then update start as the first
  /// bound right before the not-conflict one.
  bool VerifyDmaPipeConflict(const StorageEntry *e, int specLevel,
                             MemBoundListConstIter &start,
                             MemBoundListConstIter &end);

  /// Check if it matches the previous rollback result.
  bool IsSamePlanAsLastRollBack(uint64_t allocOffset, int curChildIdx,
                                const SpecInfo &si) const;

  /// spec_level == SPEC_LEVEL_0, life time reuse.
  inline bool
  VerifyConflictStage0(StorageEntry *e,
                       const std::shared_ptr<MemoryBound> &last,
                       SmallVector<ValuePair> &stallPipelineInplacePairs);

  /// Check if any pair formed by inplaceBuffers from buffer and conflictBuffer
  /// matches a pair in inplacableBufferPairs.
  bool
  IsInplacableBufferPairMatched(Value buffer, Value conflictBuffer,
                                SmallVector<ValuePair> &matchedPairs) const;

  /// Update the outline information and record history
  void UpdateOutline(MemBoundList &outline, PlanRecHis &his, StorageEntry *e,
                     const OutlineSectionInfo &outlineInfo,
                     int localLevel) const;

  /// plan strategy is achieved through split method.
  void AddMemBoundInSectionalWay(
      StorageEntry *e, MemBoundListConstIter start, MemBoundListConstIter end,
      uint64_t candidate, uint64_t entryEnd,
      SmallVector<std::shared_ptr<MemoryBound>> &splitBound) const;

  /// Append buffer lives of bounds in [start, end) onto newLife, then merge.
  inline void MergeBufferLife(MemBoundList::const_iterator start,
                              MemBoundList::const_iterator end,
                              BufferLifeVec &newLife) const;

  /// Judge if need to restart plan memory with other strategy after
  /// plan failed.
  PlanStatus ApplyFailStrategy(StatusWrapper &statusWrapper,
                               const size_t maxBits);

  /// Dynamically set the UB space size based on VFModeAttr, which is set by the
  /// InferVFModePass.
  LogicalResult
  DynamicSetUbSpaceSize(hacc::HACCTargetDeviceSpecInterface specInterface,
                        func::FuncOp funcOp);

  void RollBackForAllocFail(StatusWrapper &statusWrapper, const size_t maxBits);

  /// Check if memory plan can be rolled back.
  bool ContinueRollBack(const StatusWrapper &statusWrapper) const;

  /// Check if multibuffer-slots should be rolled back together
  bool ShouldRollbackMuiltiBuffer(const PlanRecord &r) const;

  /// Memory plan fallback information processing.
  void RollBackForAllocFailInner(StatusWrapper &statusWrapper,
                                 const size_t maxBits);

  /// Fallback outline plan.
  PlanRecord RollbackOutline(PlanRecHis &history, MemBoundList &outline) const;

  /// Update the plan memory address corresponding to mem buffer.
  void UpdateBuffer2Offsets();

  /// Update extra addresses offset caused by multi buffer reuse.
  void UpdateMultiBufferReuseExtraOffset();

  /// generate inplace list by some rules
  SmallVector<ValuePair> GenerateInplaceList();

  /// Check if src or its paired buffer in inplaceList has multi-buffer
  /// attribute (multi-buffer num > 1).
  bool IsInplaceMultiBuffer(Value src,
                            const SmallVector<ValuePair> &inplaceList) const;

  /// Check if src can be reachable under DstOpType OP.
  template <typename DstOpType>
  bool VisitDstOpTypeReachable(Value src, DenseSet<Value> &visited,
                               const SmallVector<ValuePair> &inplaceList) const;

  /// Check if it has user op.
  template <typename DstOpType>
  bool HasUser(Value src, const SmallVector<ValuePair> &inplaceList) const;

  /// Check if gen is store and kill is (or reuse) load when multi-buffer
  /// scenario, then it can cause mte2/mte3 pipeline stalls, which can not be
  /// reused.
  bool InplaceStallPipeline(Value gen, Value kill,
                            const SmallVector<ValuePair> &inplaceList);

  /// the hivmop that can reuse dst address and src address in limited situation
  bool IsReuseHIVMOp(Operation *op, const Value &genBuffer,
                     const Value &killBuffer) const;

  /// Returns true if reusing root alloc `kill` for root alloc `gen` would stall
  /// the mte2/mte3 pipeline, so the reuse must be rejected.
  bool IsReuseVFStallPipeline(Value gen, Value kill);

  /// Returns true if the vf call `op` allows its dst `genBuffer` to reuse its
  /// src `killBuffer` in place: no aliased-argument risk and the vf inplace
  /// reuse analysis permits it.
  bool IsReuseVFCall(Operation *op, Value genBuffer, Value killBuffer);

  /// Determines whether the value `src` is reachable to an operand of an
  /// operation with pipe type `Pipe`.
  template <PIPE Pipe> bool IsInplaceReuseReachable(Value allocValue);

  /// Reorder and make the storage entries of firstbuffer and otherbuffer
  /// continuous.
  void ReorderContinuousFirstBufferOtherBufferEntry(
      SmallVector<StorageEntry *> &storageEntryVec);

  /// Determine if the current buffer life of the Storage Entry conflicts with
  /// the memory that has already been allocated in history.
  bool IsBufferLifeVecConflict(PlanRecord &r, uint64_t offset,
                               const StorageEntry *e) const;

  /// Assign otherbuffer storage entry address(es). Assigns
  /// otherBufferRelationEntries[i]->bitsOffset = otherBufferOffsets[i] for each
  /// i.
  void PlanRelationOtherBufferEntryAddress(
      llvm::ArrayRef<uint64_t> otherBufferOffsets, StorageEntry *e);

  /// Processing otherbuffer Storage Entry Information.
  void SpecAllocRelationOtherBufferEntry(MemBoundList &outline, PlanRecHis &his,
                                         StorageEntry *e, uint64_t offset);

  /// Get relative otherbuffer storage entry when the current reuse bound
  /// storage entry is of type mb.
  StorageEntry *
  GetMultiRelationOtherBufferEntry(const StorageEntry *reuseBoundStorageEntry);

  /// Get the innermost for loop of buffer definition.
  LoopLikeOpInterface GetBufferParentLoop(const SmallVector<Value> &buffers);

  /// Report all tensors life time info.
  void ReportMemLifeDebugInfo(const StorageEntry *rootStorageEntry);

  /// Report tensor life time for debug.
  void MemLifeDebugInfo(const StorageEntry *storageEntry) const;

  /// Record successfully planed memories.
  void RecordAllocatedEntry(const StorageEntry *e);

  /// Report tensor which is defined by memref allco.
  void ReportCurEntryDebugInfo(const StorageEntry *curEntry) const;

  /// Report tensor allocate info.
  void ReportAllocatedEntryDebugInfo(const StorageEntry *rootStorageEntry,
                                     bool isFail) const;

  /// Print the max allocated size after a successful plan.
  void PrintSuccessfulAllocatedMaxBits();

  /// Check if every life in `lives` can reuse this preload buffer.
  /// Before-gen requires an exact free time and VF inplace only on buffers
  /// that end at the merged interval. After-kill requires an exact alloc time
  /// and VF inplace only on buffers that start at the merged interval. Every
  /// other endpoint only has to sit inside that same window.
  bool IsPreloadBufferReuseable(PreloadBufferReuseableInfo &info,
                                const BufferLifeVec &lives);

  /// collect all the preload buffer reuseable info and generate the map from
  /// local storage entry to its reuseable preload storage entry.
  void GeneratePreloadReuseableSE();

  /// Reuse the local buffer with the preload buffer if it is reuseable.
  void LocalBufferReusePreloadBuffer(StorageEntry *entry, PlanRecHis &history);

  /// Check inplaced buffer contained in preloadBuffer2Life
  bool IsPreloadStorageEntry(const StorageEntry *storageEntry);

  /// Build the bank graph and resolve statically incompatible constraints.
  virtual void buildBankGraph() {}

  /// Break copy cycles before constructing bank components.
  void pruneBankCycles();

  /// Check whether an entry or any merged member requires unique storage.
  bool isBankMemoryUniqueEntry(const StorageEntry *entry) const;

  /// Check special attributes of one member of a storage entry.
  bool isBankSpecialBuffer(Value buffer) const {
    auto infoIt = bufferInfos.find(buffer);
    auto multiIt = buffer2MultiNum.find(buffer);
    return preloadBufferReuseableInfo.contains(buffer) ||
           (multiIt != buffer2MultiNum.end() && multiIt->second > 1) ||
           bankTcbRoots.contains(buffer) || infoIt == bufferInfos.end() ||
           infoIt->second.cvMixId >= 0;
  }

  /// Return whether the entry or one of its aliases is special.
  bool isBankSpecialEntry(const StorageEntry *entry) const {
    return entry->multiBufferNum > 1 ||
           llvm::any_of(entry->inplaceBuffers, [this](Value buffer) {
             return isBankSpecialBuffer(buffer);
           });
  }

  /// Check whether an entry participates in bank constraints.
  bool IsEntryBankConflict(StorageEntry *entry) const {
    if (planMemoryUBCopyBankMode == PlanMemoryUBCopyBankMode::REQUIRE)
      return bankMember2Anchor.contains(entry);
    return hasNormalBankEdges(entry);
  }

  /// Check whether an entry is the normal endpoint of a bank constraint.
  bool hasNormalBankEdges(StorageEntry *entry) const {
    auto it = bankGraph.find(entry);
    return it != bankGraph.end() &&
           llvm::any_of(it->second,
                        [](const BankEdge &edge) { return edge.thisIsNormal; });
  }

private:
  /// Operation order borrowed from the liveness analysis.
  llvm::ArrayRef<std::unique_ptr<OpInfo>> linearOperation;

  /// map from buffer value to its buffer information.
  llvm::MapVector<Value, BufferInfo> bufferInfos;

  /// map from buffer to its lifetime.
  DenseMap<Value, std::shared_ptr<BufferLife>> buffer2Life;

  /// record the map from the buffer to its number of buffer if it does
  /// multibuffer optimization.
  /// note: the map only record the buffer which do multi buffer optimization
  /// and ignore single buffer.
  DenseMap<Value, uint32_t> buffer2MultiNum;

  /// map from operation to its gen and kill buffer.
  DenseMap<OpInfo *, GenKillEntry> genKillMap;

  /// Record pairs of buffers that can be inplaced but not be inplaced due to
  /// pipeline stalls at earlier phase.
  SmallVector<ValuePair> inplacableBufferPairs;

  /// record all storage entry to be plan address.
  SmallVector<std::unique_ptr<StorageEntry>> StorageEntryVec;

  /// The current status of memory plan.
  PlanStatus planStatus{PlanStatus::PLAN_SUCCESS};

  /// Whether to adopt a split strategy.
  bool splitOutline{false};

  /// map from memref buffer to plan memory address.
  Buffer2Offsets buffer2Offsets;

  /// Local buffers folded onto a preload storage entry that need a
  /// `hivm.preload_local_buffer` mark; the preload TCB itself is excluded
  /// (already tracked in preloadBufferReuseableInfo).
  DenseSet<Value> preloadLocalBuffers;

  /// map from each scope to its root StorageEntry.
  llvm::MapVector<hivm::AddressSpace, StorageEntry *> memscope2rootStorageEntry;

  /// map from workspace arg to its root StorageEntry.
  llvm::MapVector<Value, StorageEntry *> workSpaceArg2rootStorageEntry;

  /// map from buffer scope to its required size to plan rest memory without any
  /// reuse.
  DenseMap<hivm::AddressSpace, size_t> bufferScope2RequiredSize;

  /// map from buffer value to its storage entry info
  DenseMap<Value, StorageEntry *> buffer2storageEntry;

  /// Memory dma pipe first plan optimization.
  OptMemPlanForDma dmaFirstPipelineOpt;

  /// Inplace reuse reachable map for checking if a buffer is used by hivmPipeOp
  InplaceReuseReachableMap reachableMap;

  /// Copies collected for this planning attempt.
  SmallVector<BankCopy> bankCopies;

  /// TCB roots preserved when pool fallback clears their liveness metadata.
  DenseSet<Value> bankTcbRoots;

  /// Copy constraints indexed by their storage entry.
  BankGraph bankGraph;

  /// Static component membership for REQUIRE bank constraints.
  DenseMap<const StorageEntry *, const StorageEntry *> bankMember2Anchor;
  DenseMap<const StorageEntry *, SmallVector<StorageEntry *>>
      bankAnchor2Members;

  /// No-reuse offsets prepared before the capacity check.
  DenseMap<const StorageEntry *, uint64_t> bankNoReuseOffsets;

  /// Per-instance id sources stamped at entry/bound construction and used
  /// as conflict-memo keys instead of pointers. Ids are never reused within
  /// this MemPlan instance, so a destroyed entry/bound can never have its
  /// address recycled into a stale memo key (ABA); no keep-alive pinning is
  /// needed. Mutable: bounds are also created in const planning methods.
  mutable EntryMemoId nextEntryMemoId = 1;
  mutable BoundMemoId nextBoundMemoId = 1;

  /// Map from the storage entry memo-id pair to its pipeDma conflict info.
  DenseMap<StorageEntryIdPair, bool> pipeDmaConflictMap;

  /// Map from the storage entry memo-id pair to its same-loop conflict info.
  DenseMap<StorageEntryIdPair, bool> sameLoopConflictMap;

  /// Entry-scoped memo of VerifyConflictStage0 per (entry, bound) pair,
  /// keyed by memo ids. Bounds are immutable after creation and MemPlan is
  /// rebuilt per planning attempt, so verdicts are stable.
  DenseMap<std::pair<EntryMemoId, BoundMemoId>, bool> stage0ConflictMemo;

  /// First buffer storage entry corresponding to reused additional otherbuffer
  /// entries. When a single-buffer entry is expanded to use
  /// otherbuffers, this stores one StorageEntry per otherbuffers.
  DenseMap<StorageEntry *, SmallVector<std::unique_ptr<StorageEntry>, 4>>
      firstBufferEntry2RelationOtherBufferEntry;

  DenseMap<hivm::AddressSpace, SmallVector<const StorageEntry *>>
      memscope2allocatedEntry;

  /// record inplace pair list.
  SmallVector<ValuePair> inplacePairList;

  /// The scope of the buffer applied memory fail and the max bits it applied.
  llvm::MapVector<hivm::AddressSpace, uint64_t> failApplyBufferInfo;

  /// map from preload buffer to its lifetime.
  DenseMap<Value, PreloadBufferReuseableInfo> preloadBufferReuseableInfo;

  /// map from local storage entry to its reuseable preload storage entry.
  DenseMap<StorageEntry *, StorageEntry *> localSE2ReuseablePreloadSE;

  /// when plan memory fail, map from each scope to its root StorageEntry.
  llvm::MapVector<hivm::AddressSpace, StorageEntry *>
      memscope2rootFailStorageEntry;

  /// when plan memory success, map from each scope to its root StorageEntry.
  llvm::MapVector<hivm::AddressSpace, StorageEntry *>
      memscope2rootSuccessStorageEntry;

  /// The device's UB storage size
  int ubSpaceSize{0};

  /// The device's L1 storage size
  int l1SpaceSize{0};

  /// The device's L0A storage size
  int l0aSpaceSize{0};

  /// The device's L0B storage size
  int l0bSpaceSize{0};

  /// The device's L0C storage size
  int l0cSpaceSize{0};

  /// The device's UB align size
  int ubAlignSize{0};

  /// The device's L1 align size
  int l1AlignSize{0};

  /// The device's L0C align size
  int l0cAlignSize{0};

  /// The device's work space align size
  int workSpaceAlignSize{32 * 8};
};

/// Best-effort bank planning with pruned constraints.
class MemPlanPreferUBConflict final : public MemPlan {
public:
  using MemPlan::MemPlan;

protected:
  BankResidueResult analyzeBankResidue(const StorageEntry *entry,
                                       BankOffsetLookup lookupPeerOffset,
                                       uint64_t placementHint) const override;
  void buildBankGraph() override;
  void PlanBuffersWithoutReuse(StorageEntry *root, size_t align) override;
};

/// Bank planning that enforces constraints for normal and special buffers.
class MemPlanRequireUBConflict final : public MemPlan {
public:
  using MemPlan::MemPlan;

protected:
  BankResidueResult analyzeBankResidue(const StorageEntry *entry,
                                       BankOffsetLookup lookupPeerOffset,
                                       uint64_t placementHint) const override;
  void buildBankGraph() override;
  void PlanBuffersWithoutReuse(StorageEntry *root, size_t align) override;
};

/// The result of planning the addresses of a subset of the local allocations.
struct NamespacePlanResult {
  /// Byte offset the planner gave each member.
  llvm::DenseMap<Value, uint64_t> offsetsBytes;
  /// Bits from the plan memory start to the end of the last member.
  uint64_t footprintBits{0};
};

/// Plan a subset of local allocations in UB, L1 or L0C within budgetBits.
/// The result contains hardware-aligned byte offsets and the footprint in
/// bits, including hardware alignment padding. The caller may round the
/// total footprint to its allocation unit while preserving member offsets.
///
/// Pass a completed local liveness analysis of the unchanged function.
/// Each attempt has independent allocation state. Unsupported members, missing
/// device information, SIMT sizing on regbase and layouts exceeding budgetBits
/// return std::nullopt. Whole-function analysis retains its usual diagnostics.
/// Multi-buffer members require more than one offset and are rejected.
/// Subset planning retains DMA classification and ordering, but skips
/// preload grouping, bank graph construction and VF inplace analysis.
std::optional<NamespacePlanResult>
PlanNamespaceOfLocalBuffer(const MemLivenessAnalysis &liveness,
                           hivm::AddressSpace space,
                           llvm::ArrayRef<Value> members, uint64_t budgetBits);

} // namespace hivm
} // namespace mlir

#endif // BISHENG_DIALECT_HIVM_TRANSFORMS_PLAN_MEMORY_H
