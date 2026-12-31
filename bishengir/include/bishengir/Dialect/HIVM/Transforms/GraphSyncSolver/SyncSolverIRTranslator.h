//===--------- IRTranslator.h ---- Graph Sync Solver ------------===//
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
#ifndef BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_SYNCSOLVERIRTRANSLATOR_H
#define BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_SYNCSOLVERIRTRANSLATOR_H

#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverIR.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/Utility.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AsmState.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <memory>
#include <optional>
#include <utility>

namespace mlir::hivm::syncsolver {

using AnchorMap = llvm::DenseMap<int64_t, hivm::AnchorOp>;

struct CVTripletKernels {
  func::FuncOp mixFuncOp;
  func::FuncOp vectorFuncOp;
  func::FuncOp cubeFuncOp;
  CVTripletKernels(const func::FuncOp &mixFuncOp,
                   const func::FuncOp &vectorFuncOp,
                   const func::FuncOp &cubeFuncOp)
      : mixFuncOp(mixFuncOp), vectorFuncOp(vectorFuncOp),
        cubeFuncOp(cubeFuncOp) {}
};

class IRTranslator {
public:
  // Configuration options.
  const SyncSolverOptions options;

  // Original MLIR function being processed (may be null for test-only Solver).
  func::FuncOp funcOp;

  // In-memory hierarchical IR (Function -> Scopes -> Ops) used by the solver.
  std::unique_ptr<OperationBase> funcIr;

  // Linearized occurrence sequence (sync IR) built from funcIr, each Occurrence
  // represents one appearance of an operation in the sync-analysis order.
  std::vector<std::unique_ptr<Occurrence>> syncIr;

  // Set of RW operations that expose unit-flag feature and need special
  // handling.
  llvm::SetVector<RWOperation *> unitFlagFeaturedOps;

  // Map op -> list of occurrences in syncIr (quick lookup for an op's
  // occurrences).
  llvm::DenseMap<OperationBase *, std::vector<Occurrence *>> opAllOccurrences;

  // Aliases for block arguments collected from cf::CondBranchOp and
  // cf::BranchOp operations.
  llvm::DenseMap<Value, llvm::SmallVector<Value>> blockArgAliases;

  // Ordered map anchor-id -> (anchor op / anchor-attr marked op).
  std::map<int64_t, OperationBase *> anchorOpMap;

public:
  IRTranslator(SyncSolverOptions options) : options(options) {}

  IRTranslator(func::FuncOp func, SyncSolverOptions options)
      : options(options), funcOp(func) {
    auto funcOp = std::make_unique<syncsolver::Function>(func.getOperation());
    auto scopeOp = funcIrBuilder(func.getRegion(), funcOp.get());
    funcOp->body.push_back(std::move(scopeOp));
    funcIr = std::move(funcOp);
    buildSyncIr();
  }

  IRTranslator(std::unique_ptr<OperationBase> funcIr, SyncSolverOptions options)
      : options(options), funcIr(std::move(funcIr)) {
    if (this->funcIr && this->funcIr->op)
      funcOp = dyn_cast<func::FuncOp>(this->funcIr->op);
    buildSyncIr();
  }

protected:
  int64_t globalIndex{0};
  int64_t globalPreOrderTraversalIndex{0};

  // Convert MLIR Region into the in-memory funcIr Scope representation.
  std::unique_ptr<Scope> funcIrBuilder(Region &region, OperationBase *parentOp,
                                       bool skipEmptyScopes = false);

  // Create a decomposed representation for certain MMAD L1 ops if enabled.
  std::unique_ptr<OperationBase> getDecomposedMmadl1(hivm::MmadL1Op mmadl1Op,
                                                     OperationBase *parentOp);

  std::unique_ptr<OperationBase>
  getDecomposedBatchMmadl1(hivm::BatchMmadL1Op batchOp,
                           OperationBase *parentOp);

  std::unique_ptr<OperationBase>
  getDecomposedMmadMxL1(hivm::MmadMxL1Op mmadMxL1Op, OperationBase *parentOp);

  // Build the sync IR the solver analyzes, when it asked for one.
  void buildSyncIr() {
    if (!options.buildUnrolledSyncIR) {
      return;
    }
    syncIrBuilder(funcIr.get());
    recordLinearizedLoopOccs();
  }

  // Build sync IR occurrences from the operation tree.
  void syncIrBuilder(OperationBase *op, Occurrence *parentOcc = nullptr,
                     bool isUseless = false, bool unrollLoops = true);

  // Group the occurrences the sync IR gave each loop op, handing the split one
  // the linearized copies of that loop.
  void recordLinearizedLoopOccs();

  struct ViewPath {
    // Whether enclosing subviews can still refine the memory access.
    bool canRefine = false;

    // Subviews collected during traceback, from leaf to source.
    SmallVector<Value, 0> chain;

    ViewPath() = default;
    explicit ViewPath(bool canRefine) : canRefine(canRefine) {}

    // Drop the current slices without restoring a lost coordinate map.
    ViewPath restart() const { return ViewPath(canRefine); }

    static ViewPath next(Value value, const ViewPath &path);
  };

  void walkMemorySources(
      Value val, const ViewPath &initialPath,
      llvm::function_ref<void(Value, const ViewPath &)> visitSource);
  llvm::SmallVector<Value> tracebackMemValsStep(Value val);

  bool isMemorySource(Value source) const;

  // Return unique accesses in first-use order for one memory effect.
  llvm::SmallVector<MemInfo, 0>
  tracebackMemVals(const llvm::MapVector<Value, ViewPath> &operands);

  // Initialize paths for ordinary operands, preserving first-use order.
  llvm::SmallVector<MemInfo, 0> getMemoryOps(const SmallVector<Value> &vals);

  // Return the read and write memory records for an operation.
  std::pair<llvm::SmallVector<MemInfo, 0>, llvm::SmallVector<MemInfo, 0>>
  getReadWriteMemoryOps(Operation *op);

  // Return a wrapped Load/Store RWOperation when encountering affine/memref
  // load/store ops.
  template <typename OP>
  std::unique_ptr<OperationBase> getLoadStoreOp(OP op, OperationBase *parentOp);

  std::unique_ptr<OperationBase> getScalarAtomicOp(Operation *op,
                                                   OperationBase *parentOp);

  std::unique_ptr<OperationBase> getDebugOp(DebugOp debugOp,
                                            OperationBase *parentOp);

  std::unique_ptr<OperationBase>
  getDestinationStyleInterfaceOp(Operation *op, OperationBase *parentOp);

  std::unique_ptr<OperationBase> translateRWLikeOp(Operation *op,
                                                   OperationBase *parentOp);

  std::unique_ptr<OperationBase> getTensorExtractOp(tensor::ExtractOp extractOp,
                                                    OperationBase *parentOp);

  std::unique_ptr<OperationBase> getCallOp(func::CallOp callOp,
                                           OperationBase *parentOp);

  bool isVectorOpResult(Value val);

  std::optional<hivm::PIPE>
  getInferredPipe(Operation *op, TCoreType coreType,
                  const llvm::SmallVector<MemInfo, 0> &writeMemInfo);

  void updateBlockArgAliases(Block *block, OperandRange destOperands);

  bool isUnlikelyCondition(Condition *condOp);

  bool isParallelLoop(Loop *loopOp);

  bool isAutoBlockifyLoop(Loop *loopOp);
  bool isCVUnrolledLoop(Loop *loopOp);

  std::optional<int64_t> getLoopMultibufferUnrollNum(Loop *loopOp);

  std::optional<int64_t> getScopePreloadNum(Scope *scopeOp);

  std::optional<int64_t> getScopeMaxPreloadNum(Scope *scopeOp);
};

class DelayedCrossCoreIRTranslator : public IRTranslator {
public:
  CVTripletKernels tripletKernels;
  std::unique_ptr<IRTranslator> cubeIRTranslator;
  std::unique_ptr<IRTranslator> vectorIRTranslator;

public:
  DelayedCrossCoreIRTranslator(const CVTripletKernels &t,
                               SyncSolverOptions options)
      : IRTranslator(options), tripletKernels(t) {
    funcOp = tripletKernels.mixFuncOp;
    initIRTranslators();
    funcIr = buildDelayedFuncIr();
    buildSyncIr();
  }

  void initIRTranslators();

  std::unique_ptr<OperationBase> buildDelayedFuncIr();
};

} // namespace mlir::hivm::syncsolver

#endif // BISHENG_DIALECT_HIVM_TRANSFORMS_GRAPHSYNCSOLVER_SYNCSOLVERIRTRANSLATOR_H
