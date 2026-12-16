//===---------- SyncSolverCodeGen.h ---- Graph Sync Solver ----------------===//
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
#ifndef BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_SYNCSOLVERCODEGEN_H
#define BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_SYNCSOLVERCODEGEN_H

#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/CustomMacroSync.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/IntraCoreBufGSS/SyncSolverBufBase.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolver.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverIR.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/Utility.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include <memory>
#include <utility>

namespace mlir::hivm::syncsolver {

class CodeGenerator {

public:
  // Configuration options.
  const SyncSolverOptions options;

  // Original MLIR function being processed (may be null for test-only Solver).
  func::FuncOp funcOp;

  // In-memory hierarchical IR (Function -> Scopes -> Ops) used by the solver.
  std::unique_ptr<OperationBase> funcIr;

  // Linearized occurrence sequence (syncIr): each Occurrence is one appearance
  // of an operation in analysis order.
  std::vector<std::unique_ptr<Occurrence>> syncIr;

  // Set of RW operations that expose unit-flag feature and need special
  // handling.
  llvm::SetVector<RWOperation *> unitFlagFeaturedOps;

  // Map sync ops to before/after operations.
  SyncMap syncMapBefore, syncMapAfter;

private:
  bool resultFuncIrWasGenerated{false};

  // Cache modular counters by their owning block, modulus, and offset.
  llvm::DenseMap<std::tuple<Block *, int64_t, int64_t>, Value>
      nestedIndexModularMem;

  // Cache SET/WAIT selectors by loop, preload offset, and ordered event IDs.
  llvm::DenseMap<std::tuple<LoopLikeOpInterface, int64_t>,
                 std::map<llvm::SmallVector<int64_t>, Value>>
      eventIdSelectorCache;

  // Cache GET_BUF/RLS_BUF selectors by counter SSA value and ordered buffer
  // IDs.
  llvm::DenseMap<Value, std::map<llvm::SmallVector<int64_t>, Value>>
      bufferIdSelectorCache;

  llvm::DenseMap<Value, std::map<llvm::SmallVector<int64_t>, Value>>
      explicitBufferSelectedMem;

  // Per-MMAD L1 op arguments collected during sync codegen insertion.
  llvm::MapVector<Operation *, MmadL1SyncArgs> mmadl1SyncArgsMap;

  // Per-MMAD MxL1 op arguments collected during sync codegen insertion.
  llvm::MapVector<hivm::MmadMxL1Op, MmadMxL1SyncArgs> mmadMxL1SyncArgsMap;

  // Mapping to cache loop DB conditions used during codegen insertion.
  llvm::DenseMap<LoopLikeOpInterface, Value> loopDBCondMap;

  CustomMacroSyncCodegenState customMacroCodegen;
  BufferPoolSync bufferPoolSync;

public:
  CodeGenerator(const SyncSolverOptions &options) : options(options) {}

  CodeGenerator(std::unique_ptr<SyncSolverBase> solver)
      : options(solver->options) {
    auto [syncBefore, syncAfter] = solver->getBeforeAfterSyncMaps();
    syncMapBefore = std::move(syncBefore);
    syncMapAfter = std::move(syncAfter);
    bufferPoolSync = std::move(solver->bufferPoolSync);
    bufferPoolSync.clearEventIdNodes();
    funcOp = solver->funcOp;
    funcIr = std::move(solver->funcIr);
    syncIr = std::move(solver->syncIr);
    unitFlagFeaturedOps = std::move(solver->unitFlagFeaturedOps);
    customMacroCodegen.setResolvedSlotEventIds(
        std::move(solver->customMacroSync.resolvedSlotEventIds()));
  }

  CodeGenerator(std::unique_ptr<SyncSolverBufBase> solver)
      : options(solver->options) {
    auto syncMaps = solver->getBeforeAfterSyncMaps();
    if (options.mergeBufferBrackets)
      solver->mergeBufferBrackets(syncMaps);
    auto &[syncBefore, syncAfter] = syncMaps;
    funcOp = solver->funcOp;
    syncMapBefore = std::move(syncBefore);
    syncMapAfter = std::move(syncAfter);
    funcIr = std::move(solver->funcIr);
    syncIr = std::move(solver->syncIr);
    unitFlagFeaturedOps = std::move(solver->unitFlagFeaturedOps);
    customMacroCodegen.setResolvedSlotEventIds(
        std::move(solver->customMacroSync.resolvedSlotEventIds()));
  }

  // Insert sync ops into func-ir.
  void generateFuncIrResultOps();

  // Insert sync ops into actual MLIR IR using rewriter.
  void generateResultOps();

private:
  // Location/IR insertion helpers and event id value creation.
  Location getProperLoc(OperationBase *opBase);

  void setProperInsertionPoint(IRRewriter &rewriter, OperationBase *opBase,
                               bool insertAfterOp);

  void insertBlockAllOp(IRRewriter &rewriter, OperationBase *opBase,
                        BarrierOp *barrierOp, bool insertAfterOp);

  void insertBarrierOp(IRRewriter &rewriter, OperationBase *opBase,
                       BarrierOp *barrierOp, bool insertAfterOp);

  void insertSetFlagOp(IRRewriter &rewriter, OperationBase *opBase,
                       SetFlagOp *setFlagOp, bool insertAfterOp);

  void insertWaitFlagOp(IRRewriter &rewriter, OperationBase *opBase,
                        WaitFlagOp *waitFlagOp, bool insertAfterOp);

  void insertBufSyncOp(IRRewriter &rewriter, OperationBase *opBase,
                       BufSyncOp *bufSyncOp, bool insertAfterOp);

  void insertSetBlockFlagOp(IRRewriter &rewriter, OperationBase *opBase,
                            SetFlagOp *setFlagOp, bool insertAfterOp);

  void insertWaitBlockFlagOp(IRRewriter &rewriter, OperationBase *opBase,
                             WaitFlagOp *waitFlagOp, bool insertAfterOp);

  Value getEventIdValue(IRRewriter &rewriter, SetWaitOp *setWaitOp,
                        Location loc);

  llvm::LogicalResult handleMmadL1SyncOps(IRRewriter &rewriter,
                                          OperationBase *opBase,
                                          SyncOp *syncOp);

  llvm::SmallVector<int64_t>
  getEventIdsWithOffset(const llvm::SmallVector<int64_t> &eventIds,
                        int64_t offset);

  // Block that defines the modular counter. An scf.while value cannot be used
  // from the other region, so this is the region containing the insertion
  // point.
  Block *getModularCounterBody(IRRewriter &rewriter,
                               LoopLikeOpInterface multibufferLoop);

  Value getNestedIndexModular(IRRewriter &rewriter,
                              LoopLikeOpInterface multibufferLoop, int64_t mod,
                              int64_t offset = 0);

  Value getPoolSlotEventId(IRRewriter &rewriter, SetWaitOp *syncOp);

  Value getMultiBufferSelectOp(IRRewriter &rewriter, SetWaitOp *syncOp);

  // i64 selecting among the bracket's buffer IDs.
  Value getBufMultiBufferSelectOp(IRRewriter &rewriter, BufSyncOp *bufSyncOp);

  Value getMultiBufferSelectOpConsecutive(IRRewriter &rewriter,
                                          SetWaitOp *syncOp);

  Value getCVPipeliningSelectOp(IRRewriter &rewriter, SetWaitOp *syncOp);

  Value getCVPipeliningSelectOpConsecutive(IRRewriter &rewriter,
                                           SetWaitOp *syncOp);

  Value getMultiBufferBlockSelectOp(IRRewriter &rewriter, SetWaitOp *syncOp);

  Value getLoopDBCond(IRRewriter &rewriter, Operation *op);

  void insertPipeMPipeMte1OuterBwdPairs(IRRewriter &rewriter);

  void insertMmadL1SyncArgs(IRRewriter &rewriter);

  llvm::LogicalResult handleMmadMxL1SyncOps(IRRewriter &rewriter,
                                            OperationBase *opBase,
                                            SyncOp *syncOp);

  void insertMmadMxL1SyncArgs(IRRewriter &rewriter);

  // Create the function-scoped L0 ping-pong signal and attach it to MMAD ops.
  void insertPingPongSignal(IRRewriter &rewriter);

  void handleUnitFlagEnabledOps(IRRewriter &rewriter);

  // Ensure a barrier-all exists before function return.
  void insertBarrierAllBeforeReturn(IRRewriter &rewriter);

  // Give a stage of a software-pipelined loop body its own counter.
  // Write the records EnableMultiBuffer reads back.
  // Retarget casts and slot chains belonging to the stage's own loop.
  // A direct rotating flag in that loop body keeps all its stages unchanged.
  void retargetStageCounters();

  // Rebuilds the slot reads made inside \p stage on that stage's own counter.
  // Records which multi-buffered casts that counter rotates.
  // Only a cast whose `getParentLoop` is the loop the stage slices is recorded:
  // that is the loop its index came from.
  // The stage counter therefore advances on the iteration the loop counter did.
  // A cast `getParentLoop` resolves to another loop keeps that loop's chain,
  // and a cast it resolves to no loop keeps its own.
  void retargetStage(IRRewriter &rewriter, Block *stage,
                     llvm::ArrayRef<hivm::PointerCastOp> casts,
                     llvm::ArrayRef<Value> slots, int64_t &nextId);

  // Leaves one mark per cast in \p records.
  // Lists their ids on \p counter.
  // The mark sits where the cast is visible: at the stage head for a cast
  // defined ahead of the stage, in its own block for a cast nested under it.
  // The id names \p counter either way, because the block says which uses the
  // record covers, never which counter they read.
  void writeStageRecords(IRRewriter &rewriter, Block *stage, Value counter,
                         llvm::ArrayRef<hivm::PointerCastOp> records,
                         int64_t &nextId);

  // Every slot value the select paths created. Only these can read a counter,
  // so only these need rebuilding per stage.
  llvm::SmallVector<Value> collectedSlotValues() const;

  // Rebuilds \p slot on top of \p stageCounter.
  // The chain is built at the builder's insertion point.
  // A chain that reads a counter other than the stage loop's own is returned
  // unchanged.
  //
  // \returns the value \p stage uses, or null when a step of the chain cannot
  // be rebuilt.
  Value cloneSlotIntoStage(IRRewriter &rewriter, Value slot, Block *stage,
                           Value stageCounter,
                           llvm::DenseMap<Value, bool> &readsLoopCounter,
                           llvm::DenseMap<Value, Value> &cloned);
};

} // namespace mlir::hivm::syncsolver

#endif // BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_SYNCSOLVERCODEGEN_H
