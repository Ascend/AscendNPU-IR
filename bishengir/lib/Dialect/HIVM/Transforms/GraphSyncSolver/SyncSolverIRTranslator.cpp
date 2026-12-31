//===--------- IRTranslator.cpp ------- Graph Sync Solver -------===//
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

#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverIRTranslator.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverIR.h"
#include "bishengir/Dialect/HIVM/Transforms/GraphSyncSolver/Utility.h"

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/HIVMAVE/IR/HIVMAVE.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"
#include "bishengir/Dialect/SCF/Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/LogicalResult.h"
#include <climits>
#include <memory>
#include <optional>
#include <queue>
#include <utility>

#define DEBUG_TYPE "hivm-gss-ir-translator"

using namespace mlir;
using namespace hivm::syncsolver;

// Resolve a Value into the underlying pointer-like Values used for memory
// conflict analysis (handles block args, selects, scf::If, scf::For/While
// results etc.).
llvm::SmallVector<Value> IRTranslator::tracebackMemValsStep(Value val) {
  llvm::SmallVector<Value> collectedVals;
  if (auto blockArg = dyn_cast<BlockArgument>(val)) {
    if (auto forOp = dyn_cast_if_present<scf::ForOp>(
            blockArg.getOwner()->getParentOp())) {
      if (auto *initOperand = forOp.getTiedLoopInit(blockArg)) {
        collectedVals.push_back(initOperand->get());
      }
      if (auto *yieldedValue = forOp.getTiedLoopYieldedValue(blockArg)) {
        collectedVals.push_back(yieldedValue->get());
      }
    } else if (auto whileOp =
                   dyn_cast<scf::WhileOp>(blockArg.getOwner()->getParentOp())) {
      if (blockArg.getOwner()->getParent() == &whileOp.getBefore()) {
        if (auto *initOperand = whileOp.getTiedLoopInit(blockArg)) {
          collectedVals.push_back(initOperand->get());
        }
        if (auto *yieldedValueAfter =
                whileOp.getTiedLoopYieldedValue(blockArg)) {
          collectedVals.push_back(yieldedValueAfter->get());
        }
      } else {
        assert(blockArg.getOwner()->getParent() == &whileOp.getAfter());
        auto argNum = blockArg.getArgNumber();
        assert(whileOp.getConditionOp().getArgs().size() > argNum);
        auto yieldedValueBefore = whileOp.getConditionOp().getArgs()[argNum];
        collectedVals.push_back(yieldedValueBefore);
      }
    }
    if (blockArgAliases.contains(val)) {
      llvm::append_range(collectedVals, blockArgAliases[val]);
    }

    // funcIrBuilder already collected the caller's branch operands.
    auto *block = blockArg.getOwner();
    if (block->getParent()->getParentOfType<func::FuncOp>() == funcOp) {
      return collectedVals;
    }

    // Two edges from one callee block can pass different values.
    for (auto pred = block->pred_begin(); pred != block->pred_end(); ++pred) {
      auto branch = dyn_cast<BranchOpInterface>((*pred)->getTerminator());
      if (!branch) {
        continue;
      }
      auto operands = branch.getSuccessorOperands(pred.getSuccessorIndex());
      if (Value incoming = operands[blockArg.getArgNumber()]) {
        collectedVals.push_back(incoming);
      }
    }
    return collectedVals;
  }

  auto resultVal = dyn_cast<OpResult>(val);
  assert(resultVal != nullptr);
  if (!resultVal) {
    return collectedVals;
  }

  auto *defOp = resultVal.getDefiningOp();
  auto resultNum = resultVal.getResultNumber();
  assert(defOp != nullptr);

  if (auto ifOp = dyn_cast<scf::IfOp>(defOp)) {
    // then
    auto thenYield = ifOp.thenYield();
    auto yieldedValueThen = thenYield->getOperand(resultNum);
    collectedVals.push_back(yieldedValueThen);
    // else
    if (ifOp.elseBlock()) {
      auto elseYield = ifOp.elseYield();
      auto yieldedValueElse = elseYield->getOperand(resultNum);
      collectedVals.push_back(yieldedValueElse);
    }
  } else if (auto forOp = dyn_cast<scf::ForOp>(defOp)) {
    auto staticLoopCount = getStaticLoopCount(forOp);
    if (!staticLoopCount || *staticLoopCount == 0) {
      assert(forOp.getInitArgs().size() > resultNum);
      collectedVals.push_back(forOp.getInitArgs()[resultNum]);
    }
    assert(forOp.getYieldedValues().size() > resultNum);
    auto yieldedValue = forOp.getYieldedValues()[resultNum];
    collectedVals.push_back(yieldedValue);
  } else if (auto whileOp = dyn_cast<scf::WhileOp>(defOp)) {
    assert(whileOp.getConditionOp().getArgs().size() > resultNum);
    auto yieldedValueBefore = whileOp.getConditionOp().getArgs()[resultNum];
    assert(whileOp.getYieldedValues().size() > resultNum);
    auto yieldedValueAfter = whileOp.getYieldedValues()[resultNum];
    collectedVals.push_back(yieldedValueBefore);
    collectedVals.push_back(yieldedValueAfter);
  } else if (auto scopeOp = dyn_cast<scope::ScopeOp>(defOp)) {
    Region &scopeRegion = scopeOp.getRegion();
    Block &scopeBlock = scopeRegion.front();
    auto returnOp = dyn_cast<scope::ReturnOp>(scopeBlock.getTerminator());
    assert(returnOp != nullptr);
    assert(returnOp->getOperands().size() > resultNum);
    auto returnedValue = returnOp->getOperand(resultNum);
    collectedVals.push_back(returnedValue);
  }

  if (auto aliasInfoVec = getOperationAliasInfo(defOp); !aliasInfoVec.empty()) {
    for (auto aliasInfo : aliasInfoVec) {
      if (aliasInfo.first == resultVal) {
        collectedVals.push_back(aliasInfo.second);
      }
    }
  } else if (auto dsiOp = dyn_cast<DestinationStyleOpInterface>(
                 resultVal.getDefiningOp())) {
    for (auto initOperand : dsiOp.getDpsInits()) {
      collectedVals.push_back(initOperand);
    }
  }

  return collectedVals;
}

// Retain only the part of the path expressed in the current coordinates.
IRTranslator::ViewPath IRTranslator::ViewPath::next(Value value,
                                                    const ViewPath &path) {
  if (!path.canRefine) {
    return ViewPath();
  }

  auto *op = value.getDefiningOp();
  if (isa_and_nonnull<memref::SubViewOp>(op)) {
    auto nextPath = path;
    nextPath.chain.push_back(value);
    return nextPath;
  }

  if (!isa<MemRefType>(value.getType())) {
    return ViewPath();
  }

  if (auto castOp = dyn_cast_if_present<memref::CastOp>(op)) {
    if (isa<MemRefType>(castOp.getSource().getType())) {
      return path;
    }
  }

  if (isa_and_nonnull<arith::SelectOp, scf::IfOp, scope::ScopeOp>(op)) {
    return path;
  }

  // These views change coordinates but stay within their source. Discard
  // the inner slices and start collecting enclosing subviews again.
  if (isa_and_nonnull<memref::ExpandShapeOp, memref::CollapseShapeOp,
                      memref::ReshapeOp, memref::TransposeOp>(op)) {
    return path.restart();
  }

  // An opaque transform or loop backedge may change the map.
  return ViewPath();
}

// Visit each source with the path that reached it. A call can continue
// tracing from its actual operand before constructing any memory records.
void IRTranslator::walkMemorySources(
    Value val, const ViewPath &initialPath,
    llvm::function_ref<void(Value, const ViewPath &)> visitSource) {
  // Carry the view path with each pending value during breadth-first traversal.
  std::queue<std::pair<Value, ViewPath>> que;

  // Refinable paths can reach the same value through different slices.
  // Once refinement stops, only the value matters, including on backedges.
  llvm::DenseSet<Value> visited;
  if (!initialPath.canRefine) {
    visited.insert(val);
  }
  que.push(std::make_pair(val, initialPath));

  // Follow aliases until each path reaches a memory source.
  while (!que.empty()) {
    auto curVal = que.front().first;
    auto path = que.front().second;
    que.pop();

    auto nextVals = tracebackMemValsStep(curVal);
    if (!nextVals.empty()) {
      auto nextPath = ViewPath::next(curVal, path);

      for (auto nextVal : nextVals) {
        if (!nextPath.canRefine && !visited.insert(nextVal).second) {
          continue;
        }
        que.push(std::make_pair(nextVal, nextPath));
      }
      continue;
    }

    visitSource(curVal, path);
  }
}

bool IRTranslator::isMemorySource(Value source) const {
  if (isa<BlockArgument>(source)) {
    return true;
  }

  auto *defOp = source.getDefiningOp();
  assert(defOp != nullptr);
  if (defOp) {
    if (options.isIntraCoreMode()) {
      return isa<hivm::PointerCastOp, bishengir::memref_ext::AllocWorkspaceOp,
                 tensor::EmptyOp, memref::AllocOp, PoolSlotOp>(defOp);
    }

    if (options.isCrossCoreMode()) {
      if (isa<hivm::PointerCastOp, bishengir::memref_ext::AllocWorkspaceOp>(
              defOp)) {
        return true;
      }
      if (options.isRegBasedArch) {
        if (isa<memref::AllocOp>(defOp) &&
            GetBufferSpaceAttr(source).has_value()) {
          return true;
        }
      }
    }
  }

  return false;
}

llvm::SmallVector<MemInfo, 0> IRTranslator::tracebackMemVals(
    const llvm::MapVector<Value, ViewPath> &operands) {
  // Keep unique accesses in first-use order across all operands.
  llvm::SmallVector<MemInfo, 0> memInfos;

  // Trace each operand separately so aliases that share a path retain
  // their original SSA identity when the path describes a subview.
  for (auto [operand, path] : operands) {
    auto visitSource = [&, value = operand](Value source,
                                            const ViewPath &sourcePath) {
      // Only model sources supported by the current synchronization mode.
      if (!isMemorySource(source)) {
        return;
      }

      // One operand can reach several slices of the same source.
      auto memInfo = MemInfo::getMemInfo(value, source, sourcePath.chain);

      // Compare completed accesses because different paths can fall back
      // to the same whole source.
      if (llvm::any_of(memInfos, [&](const MemInfo &existing) {
            return existing.isSameAccess(memInfo);
          })) {
        return;
      }

      memInfos.push_back(memInfo);
    };

    walkMemorySources(operand, path, visitSource);
  }
  return memInfos;
}

llvm::SmallVector<MemInfo, 0>
IRTranslator::getMemoryOps(const SmallVector<Value> &vals) {
  // Start with an empty path that can collect subviews if refinement is
  // enabled.
  const ViewPath initialPath(options.enableSubviewConflictRefinement);

  // Trace each distinct operand once, in first-use order.
  llvm::MapVector<Value, ViewPath> operands;
  for (auto val : vals) {
    operands.insert(std::make_pair(val, initialPath));
  }

  return tracebackMemVals(operands);
}

// Return read/write memory operands for a generic operation by consulting
// DestinationStyleOpInterface, ExtraBufferOpInterface and indirect atomic
// CustomOps.
std::pair<llvm::SmallVector<MemInfo, 0>, llvm::SmallVector<MemInfo, 0>>
IRTranslator::getReadWriteMemoryOps(Operation *op) {
  assert(op != nullptr);
  llvm::SmallVector<Value> readMemVals;
  llvm::SmallVector<Value> writeMemVals;

  if (auto dsiOp = dyn_cast<DestinationStyleOpInterface>(op)) {
    llvm::append_range(readMemVals, dsiOp.getDpsInputs());
    llvm::append_range(writeMemVals, dsiOp.getDpsInits());
  }

  if (auto extraBufferOp = dyn_cast<ExtraBufferOpInterface>(op)) {
    llvm::append_range(writeMemVals, extraBufferOp.getExtraBuffers());
  }

  // Indirect atomics update the GM buffers listed by `gm_addr_args_indices` in
  // addition to reading them. Keep these values in `readMemVals` as well so the
  // operation is modeled as read-modify-write.
  if (auto customOp = dyn_cast<hivm::CustomOp>(op);
      customOp &&
      customOp.getName() == hivm::CustomOp::kBuiltinIndirectAtomicName) {
    if (auto gmAddrArgsIndices = customOp.getGMAddrArgsIndices()) {
      auto inputs = customOp.getInputs();
      for (size_t index : *gmAddrArgsIndices) {
        assert(index < inputs.size() &&
               "GM address argument index is out of range");
        if (index < inputs.size()) {
          writeMemVals.push_back(inputs[index]);
        }
      }
    }
  }

  // DPS inits are normally modeled as writes. Standalone MMAD also reads C
  // when accumulating (including a dynamic clear condition). Keep this in
  // sync with MmadL0Op's memory effects; zero/BT initialization does not read
  // C.
  if (auto matmul = dyn_cast<hivm::MmadL0Op>(op);
      matmul && matmul.readsAccumulator()) {
    readMemVals.push_back(matmul.getC());
  }

  return std::make_pair(getMemoryOps(readMemVals), getMemoryOps(writeMemVals));
}

// Wrap memref/affine load/store into RWOperation nodes when appropriate.
template <typename OP>
std::unique_ptr<OperationBase>
IRTranslator::getLoadStoreOp(OP loadStoreOp, OperationBase *parentOp) {
  auto op = loadStoreOp.getOperation();
  auto pipe = hivm::PIPE::PIPE_S;
  auto coreTypeVal = hivm::TCoreType::CUBE_OR_VECTOR;
  if (options.isIntraCoreMode()) {
    auto memorySpaceAttr = GetBufferSpaceAttr(loadStoreOp.getMemRef());
    if (!memorySpaceAttr.has_value()) {
      return nullptr;
    }
  }
  if (options.isCrossCoreMode()) {
    auto coreType = hivm::getCoreType(op);
    assert(llvm::succeeded(coreType));
    assert(coreType.value() != hivm::TCoreType::CUBE_OR_VECTOR);
    coreTypeVal = coreType.value();
  }
  llvm::SmallVector<MemInfo, 0> readMemInfo;
  llvm::SmallVector<MemInfo, 0> writeMemInfo;
  if constexpr (std::is_same_v<OP, memref::LoadOp> ||
                std::is_same_v<OP, affine::AffineLoadOp>) {
    readMemInfo = getMemoryOps({loadStoreOp.getMemRef()});
  } else {
    static_assert(std::is_same_v<OP, memref::StoreOp> ||
                  std::is_same_v<OP, affine::AffineStoreOp>);
    writeMemInfo = getMemoryOps({loadStoreOp.getMemRef()});
  }
  auto rwOp = std::make_unique<RWOperation>(op, parentOp, coreTypeVal, pipe,
                                            pipe, readMemInfo, writeMemInfo);
  return rwOp;
}

std::unique_ptr<OperationBase>
IRTranslator::getScalarAtomicOp(Operation *op, OperationBase *parentOp) {
  auto dst = hivm::getScalarAtomicDst(op);
  if (!dst)
    return nullptr;

  auto coreTypeVal = hivm::TCoreType::CUBE_OR_VECTOR;
  if (options.isCrossCoreMode()) {
    auto coreType = hivm::getCoreType(op);
    assert(llvm::succeeded(coreType));
    assert(coreType.value() != hivm::TCoreType::CUBE_OR_VECTOR);
    coreTypeVal = coreType.value();
  }

  // Scalar atomics implicitly read and write GM.
  auto memInfos = getMemoryOps({dst});
  auto pipe = cast<hivm::OpPipeInterface>(op).getPipe();
  return std::make_unique<RWOperation>(op, parentOp, coreTypeVal, pipe, pipe,
                                       memInfos, memInfos);
}

std::unique_ptr<OperationBase>
IRTranslator::getDebugOp(DebugOp debugOp, OperationBase *parentOp) {
  auto op = debugOp.getOperation();
  auto pipe = hivm::PIPE::PIPE_S;
  auto coreTypeVal = hivm::TCoreType::CUBE_OR_VECTOR;
  if (options.isCrossCoreMode()) {
    auto coreType = hivm::getCoreType(op);
    assert(llvm::succeeded(coreType));
    assert(coreType.value() != hivm::TCoreType::CUBE_OR_VECTOR);
    coreTypeVal = coreType.value();
  }
  llvm::SmallVector<MemInfo, 0> readMemInfo;
  llvm::SmallVector<MemInfo, 0> writeMemInfo;

  Value val = debugOp.getArg();
  if (isa<ShapedType>(val.getType())) {
    readMemInfo = getMemoryOps({val});
  }
  auto rwOp = std::make_unique<RWOperation>(op, parentOp, coreTypeVal, pipe,
                                            pipe, readMemInfo, writeMemInfo);
  return rwOp;
}

// Decompose specific MmadL1 ops into a small inline sequence in the IR for
// easier sync handling.
std::unique_ptr<OperationBase>
IRTranslator::getDecomposedMmadl1(hivm::MmadL1Op mmadl1Op,
                                  OperationBase *parentOp) {

  auto outerScopeOp = std::make_unique<Scope>();
  outerScopeOp->parentOp = parentOp;
  outerScopeOp->op = mmadl1Op;

  auto mmadl1LoopOp =
      std::make_unique<MmadL1LoopOp>(mmadl1Op, outerScopeOp.get());
  auto scopeOp = std::make_unique<Scope>();
  scopeOp->parentOp = mmadl1LoopOp.get();
  auto coreType = TCoreType::CUBE_OR_VECTOR;
  if (options.isCrossCoreMode()) {
    coreType = TCoreType::CUBE;
  }
  auto loadL0aOp = std::make_unique<LoadL0AOp>(
      nullptr, scopeOp.get(), coreType, hivm::PIPE::PIPE_MTE1,
      hivm::PIPE::PIPE_MTE1, getMemoryOps({mmadl1Op.getA()}),
      SmallVector<MemInfo, 0>());
  scopeOp->body.push_back(std::move(loadL0aOp));

  auto loadL0bOp = std::make_unique<LoadL0BOp>(
      nullptr, scopeOp.get(), coreType, hivm::PIPE::PIPE_MTE1,
      hivm::PIPE::PIPE_MTE1, getMemoryOps({mmadl1Op.getB()}),
      SmallVector<MemInfo, 0>());
  scopeOp->body.push_back(std::move(loadL0bOp));

  if (auto bias = mmadl1Op.getPerChannelBias()) {
    auto loadBiasOp = std::make_unique<LoadBiasOp>(
        nullptr, scopeOp.get(), coreType, hivm::PIPE::PIPE_MTE1,
        hivm::PIPE::PIPE_MTE1, getMemoryOps({mmadl1Op.getPerChannelBias()}),
        SmallVector<MemInfo, 0>());
    scopeOp->body.push_back(std::move(loadBiasOp));
  }

  auto mmadl0Op = std::make_unique<MmadL0Operation>(
      mmadl1Op, scopeOp.get(), coreType, hivm::PIPE::PIPE_M, hivm::PIPE::PIPE_M,
      SmallVector<MemInfo, 0>(), getMemoryOps({mmadl1Op.getC()}));
  mmadl0Op->hasUnitFlagFeat = true;
  unitFlagFeaturedOps.insert(mmadl0Op.get());
  mmadl1LoopOp->mmadL0Op = mmadl0Op.get();
  scopeOp->body.push_back(std::move(mmadl0Op));
  mmadl1LoopOp->body.push_back(std::move(scopeOp));

  auto beforePlaceHolderOp =
      std::make_unique<PlaceHolder>(nullptr, mmadl1LoopOp->parentOp);
  beforePlaceHolderOp->beforeOp = mmadl1LoopOp.get();
  auto afterPlaceHolderOp =
      std::make_unique<PlaceHolder>(nullptr, mmadl1LoopOp->parentOp);
  afterPlaceHolderOp->afterOp = mmadl1LoopOp.get();
  outerScopeOp->body.push_back(std::move(beforePlaceHolderOp));
  outerScopeOp->body.push_back(std::move(mmadl1LoopOp));
  outerScopeOp->body.push_back(std::move(afterPlaceHolderOp));
  return outerScopeOp;
}

// BatchMmadL1 has the same seven synchronization arguments and the same
// MTE1/M pipeline as MmadL1. Keep a separate overload because their generated
// ODS operation types do not expose the common accessors through an interface.
std::unique_ptr<OperationBase>
IRTranslator::getDecomposedBatchMmadl1(hivm::BatchMmadL1Op batchOp,
                                       OperationBase *parentOp) {
  auto outerScopeOp = std::make_unique<Scope>();
  outerScopeOp->parentOp = parentOp;
  outerScopeOp->op = batchOp;

  auto batchLoopOp =
      std::make_unique<MmadL1LoopOp>(batchOp, outerScopeOp.get());
  auto scopeOp = std::make_unique<Scope>();
  scopeOp->parentOp = batchLoopOp.get();
  auto coreType = TCoreType::CUBE_OR_VECTOR;
  if (options.isCrossCoreMode()) {
    coreType = TCoreType::CUBE;
  }
  auto loadL0aOp = std::make_unique<LoadL0AOp>(
      nullptr, scopeOp.get(), coreType, hivm::PIPE::PIPE_MTE1,
      hivm::PIPE::PIPE_MTE1, getMemoryOps({batchOp.getA()}),
      SmallVector<MemInfo, 0>());
  scopeOp->body.push_back(std::move(loadL0aOp));

  auto loadL0bOp = std::make_unique<LoadL0BOp>(
      nullptr, scopeOp.get(), coreType, hivm::PIPE::PIPE_MTE1,
      hivm::PIPE::PIPE_MTE1, getMemoryOps({batchOp.getB()}),
      SmallVector<MemInfo, 0>());
  scopeOp->body.push_back(std::move(loadL0bOp));

  if (auto bias = batchOp.getPerChannelBias()) {
    auto loadBiasOp = std::make_unique<LoadBiasOp>(
        nullptr, scopeOp.get(), coreType, hivm::PIPE::PIPE_MTE1,
        hivm::PIPE::PIPE_MTE1, getMemoryOps({bias}), SmallVector<MemInfo, 0>());
    scopeOp->body.push_back(std::move(loadBiasOp));
  }

  auto batchL0Op = std::make_unique<MmadL0Operation>(
      batchOp, scopeOp.get(), coreType, hivm::PIPE::PIPE_M, hivm::PIPE::PIPE_M,
      SmallVector<MemInfo, 0>(), getMemoryOps({batchOp.getC()}));
  batchL0Op->hasUnitFlagFeat = true;
  unitFlagFeaturedOps.insert(batchL0Op.get());
  batchLoopOp->mmadL0Op = batchL0Op.get();
  scopeOp->body.push_back(std::move(batchL0Op));
  batchLoopOp->body.push_back(std::move(scopeOp));

  auto beforePlaceHolderOp =
      std::make_unique<PlaceHolder>(nullptr, batchLoopOp->parentOp);
  beforePlaceHolderOp->beforeOp = batchLoopOp.get();
  auto afterPlaceHolderOp =
      std::make_unique<PlaceHolder>(nullptr, batchLoopOp->parentOp);
  afterPlaceHolderOp->afterOp = batchLoopOp.get();
  outerScopeOp->body.push_back(std::move(beforePlaceHolderOp));
  outerScopeOp->body.push_back(std::move(batchLoopOp));
  outerScopeOp->body.push_back(std::move(afterPlaceHolderOp));
  return outerScopeOp;
}

// Decompose MmadMxL1Ops into a small inline sequence in the IR for
// easier sync handling with independent ScaleA/ScaleB eventIds.
std::unique_ptr<OperationBase>
IRTranslator::getDecomposedMmadMxL1(hivm::MmadMxL1Op mmadMxL1Op,
                                    OperationBase *parentOp) {

  auto outerScopeOp = std::make_unique<Scope>();
  outerScopeOp->parentOp = parentOp;
  outerScopeOp->op = mmadMxL1Op;

  auto mmadMxL1LoopOp =
      std::make_unique<MmadMxL1LoopOp>(mmadMxL1Op, outerScopeOp.get());
  auto scopeOp = std::make_unique<Scope>();
  scopeOp->parentOp = mmadMxL1LoopOp.get();
  auto coreType = TCoreType::CUBE_OR_VECTOR;
  if (options.isCrossCoreMode()) {
    coreType = TCoreType::CUBE;
  }

  // Sub-op 1: LoadL0A — MTE1, read A
  auto loadL0aOp = std::make_unique<LoadL0AOp>(
      nullptr, scopeOp.get(), coreType, hivm::PIPE::PIPE_MTE1,
      hivm::PIPE::PIPE_MTE1, getMemoryOps({mmadMxL1Op.getA()}),
      SmallVector<MemInfo, 0>());
  scopeOp->body.push_back(std::move(loadL0aOp));

  // Sub-op 2: LoadL0AMx — MTE1, read ScaleA (NEW)
  auto loadL0aMxOp = std::make_unique<LoadL0AMxOp>(
      nullptr, scopeOp.get(), coreType, hivm::PIPE::PIPE_MTE1,
      hivm::PIPE::PIPE_MTE1, getMemoryOps({mmadMxL1Op.getScaleA()}),
      SmallVector<MemInfo, 0>());
  scopeOp->body.push_back(std::move(loadL0aMxOp));

  // Sub-op 3: LoadL0B — MTE1, read B
  auto loadL0bOp = std::make_unique<LoadL0BOp>(
      nullptr, scopeOp.get(), coreType, hivm::PIPE::PIPE_MTE1,
      hivm::PIPE::PIPE_MTE1, getMemoryOps({mmadMxL1Op.getB()}),
      SmallVector<MemInfo, 0>());
  scopeOp->body.push_back(std::move(loadL0bOp));

  // Sub-op 4: LoadL0BMx — MTE1, read ScaleB (NEW)
  auto loadL0bMxOp = std::make_unique<LoadL0BMxOp>(
      nullptr, scopeOp.get(), coreType, hivm::PIPE::PIPE_MTE1,
      hivm::PIPE::PIPE_MTE1, getMemoryOps({mmadMxL1Op.getScaleB()}),
      SmallVector<MemInfo, 0>());
  scopeOp->body.push_back(std::move(loadL0bMxOp));

  // Sub-op 5: MmadL0 — M, write C (no UnitFlag for MxL1)
  auto mmadl0Op = std::make_unique<MmadL0Operation>(
      mmadMxL1Op, scopeOp.get(), coreType, hivm::PIPE::PIPE_M,
      hivm::PIPE::PIPE_M, SmallVector<MemInfo, 0>(),
      getMemoryOps({mmadMxL1Op.getC()}));
  // MmadMxL1Op does not support UnitFlag
  mmadMxL1LoopOp->mmadL0Op = mmadl0Op.get();
  scopeOp->body.push_back(std::move(mmadl0Op));
  mmadMxL1LoopOp->body.push_back(std::move(scopeOp));

  auto beforePlaceHolderOp =
      std::make_unique<PlaceHolder>(nullptr, mmadMxL1LoopOp->parentOp);
  beforePlaceHolderOp->beforeOp = mmadMxL1LoopOp.get();
  auto afterPlaceHolderOp =
      std::make_unique<PlaceHolder>(nullptr, mmadMxL1LoopOp->parentOp);
  afterPlaceHolderOp->afterOp = mmadMxL1LoopOp.get();
  outerScopeOp->body.push_back(std::move(beforePlaceHolderOp));
  outerScopeOp->body.push_back(std::move(mmadMxL1LoopOp));
  outerScopeOp->body.push_back(std::move(afterPlaceHolderOp));
  return outerScopeOp;
}

bool IRTranslator::isVectorOpResult(Value value) {
  if (auto resultVal = dyn_cast<OpResult>(value)) {
    if (auto op = dyn_cast<CoreTypeInterface>(resultVal.getDefiningOp())) {
      if (auto coreType = op.getCoreType()) {
        if (coreType.value() == TCoreType::VECTOR) {
          return true;
        }
      }
    }
  }
  return false;
}

std::optional<hivm::PIPE> IRTranslator::getInferredPipe(
    Operation *op, TCoreType coreType,
    const llvm::SmallVector<MemInfo, 0> &writeMemInfo) {
  if (!isa<hivm::CopyOp, hivm::VBrcOp, tensor::InsertSliceOp>(op) ||
      coreType == TCoreType::CUBE_OR_VECTOR) {
    return {};
  }
  if (coreType == TCoreType::VECTOR) {
    if (auto insertSliceOp = dyn_cast<tensor::InsertSliceOp>(op)) {
      if (isVectorOpResult(insertSliceOp.getDest())) {
        return PIPE::PIPE_V;
      }
    }
  }
  if (writeMemInfo.empty()) {
    return {};
  }
  std::optional<hivm::PIPE> pipe;
  for (const auto &memInfo : writeMemInfo) {
    auto addressSpaceOpt = GetBufferSpaceAttr(memInfo.value);
    if (!addressSpaceOpt.has_value()) {
      return {};
    }
    auto addressSpace = addressSpaceOpt.value().getAddressSpace();
    std::optional<hivm::PIPE> curPipe;
    if (isa<hivm::VBrcOp>(op) && (addressSpace == AddressSpace::L1)) {
      curPipe = PIPE::PIPE_MTE2;
    }
    if (isa<hivm::CopyOp, tensor::InsertSliceOp>(op) &&
        (coreType == TCoreType::VECTOR) && (addressSpace == AddressSpace::L1)) {
      curPipe = PIPE::PIPE_MTE3;
    }
    if (isa<hivm::VBrcOp, hivm::CopyOp, tensor::InsertSliceOp>(op) &&
        (coreType == TCoreType::VECTOR) && (addressSpace == AddressSpace::UB)) {
      curPipe = PIPE::PIPE_V;
    }
    if (curPipe.has_value()) {
      if (pipe.has_value() && curPipe != pipe.value()) {
        return {};
      }
      pipe = curPipe;
    }
  }
  return pipe;
}

// Whether a dual-dst fixpipe would fall back to a software split (two
// copy_matrix_cc_to_ubuf intrinsics) instead of a single hardware dual-dst
// intrinsic. Mirrors the template library's copy_matrix_cc_to_ubuf_*_core
// dispatch (canEnableHWDualDst): hardware dual-dst is unavailable for NZ2DN,
// when quantization is applied, when pre-stage ReLU is fused, or when the
// channel is split. The split dim divisibility constraint is already enforced
// upstream by TileAndBindSubBlock.
//
// IMPORTANT: Keep this function in sync with canEnableHWDualDst() in
// template library file FixpipeUtils.h.
// When canEnableHWDualDst adds a new software-split trigger, update this
// function correspondingly.
// TODO : Should have better way to synchronize the constraits of software
// splitting in template library and syncsolver
static bool isSoftwareSplitFixpipe(hivm::FixpipeOp fixpipeOp) {
  auto dualDstModeAttr = fixpipeOp.getDualDstModeAttr();
  if (!dualDstModeAttr ||
      dualDstModeAttr.getDualDstMode() == hivm::FixpipeDualDstMode::NO_DUAL)
    return false;

  // NZ2DN never enables hardware dual-dst (copy_matrix_cc_to_ubuf_nz2dn_*).
  if (fixpipeOp.getDmaMode() == hivm::FixpipeDMAMode::NZ2DN)
    return true;

  if (fixpipeOp.getChannelSplit())
    return true;

  // Pre-stage ReLU fusion disables hardware dual-dst.
  if (fixpipeOp.getPreRelu() != hivm::FixpipePreReluMode::NO_RELU)
    return true;

  // Quantization disables hardware dual-dst. Besides an explicit pre_quant
  // attribute, genPreQuant (in HIVMToStandard) auto-fills the quant mode from
  // the element types when the attribute is NO_QUANT.
  if (fixpipeOp.getPreQuant() != hivm::FixpipePreQuantMode::NO_QUANT)
    return true;
  Type srcElemType = getElementTypeOrSelf(fixpipeOp.getSrcOperandType());
  Type dstElemType = getElementTypeOrSelf(fixpipeOp.getDstOperandType());
  return (srcElemType.isF32() && dstElemType.isF16()) ||
         (srcElemType.isF32() && dstElemType.isBF16()) ||
         (srcElemType.isInteger(32) && dstElemType.isInteger(8));
}

std::unique_ptr<OperationBase>
IRTranslator::getDestinationStyleInterfaceOp(Operation *op,
                                             OperationBase *parentOp) {
  if (options.decomposeMmadl1Op) {
    if (auto mmadl1Op = dyn_cast<hivm::MmadL1Op>(op)) {
      return getDecomposedMmadl1(mmadl1Op, parentOp);
    }
    if (auto batchOp = dyn_cast<hivm::BatchMmadL1Op>(op)) {
      return getDecomposedBatchMmadl1(batchOp, parentOp);
    }
    if (auto mmadMxL1Op = dyn_cast<hivm::MmadMxL1Op>(op)) {
      return getDecomposedMmadMxL1(mmadMxL1Op, parentOp);
    }
  }
  auto coreTypeVal = hivm::TCoreType::CUBE_OR_VECTOR;
  if (options.isCrossCoreMode()) {
    auto coreType = hivm::getCoreType(op);
    assert(llvm::succeeded(coreType));
    assert(coreType.value() != hivm::TCoreType::CUBE_OR_VECTOR);
    coreTypeVal = coreType.value();
  }
  auto [readMemOps, writeMemOps] = getReadWriteMemoryOps(op);
  std::optional<hivm::PIPE> pipe;
  if (options.isCrossCoreMode()) {
    if (isa<hivm::CopyOp, hivm::VBrcOp>(op) ||
        (options.isRegBasedArch &&
         isa<tensor::InsertSliceOp, tensor::InsertOp>(op))) {
      if (auto pipeOpt = getInferredPipe(op, coreTypeVal, writeMemOps)) {
        pipe = pipeOpt.value();
      } else {
        pipe = PIPE::PIPE_S;
      }
    }
  }
  hivm::PIPE pipeRead = hivm::PIPE::PIPE_UNASSIGNED;
  hivm::PIPE pipeWrite = hivm::PIPE::PIPE_UNASSIGNED;
  if (pipe.has_value()) {
    pipeRead = pipe.value();
    pipeWrite = pipe.value();
  } else if (auto pipeOp = dyn_cast<hivm::OpPipeInterface>(op)) {
    pipeRead = pipeOp.isSinglePipeOp() ? pipeOp.getPipe() : pipeOp.getInPipe();
    pipeWrite =
        pipeOp.isSinglePipeOp() ? pipeOp.getPipe() : pipeOp.getOutPipe();
  }
  assert(pipeRead != hivm::PIPE::PIPE_UNASSIGNED &&
         pipeWrite != hivm::PIPE::PIPE_UNASSIGNED);
  auto rwOp = std::make_unique<RWOperation>(op, parentOp, coreTypeVal, pipeRead,
                                            pipeWrite, readMemOps, writeMemOps);
  rwOp->isAutoBlockifyDMA =
      op->hasAttrOfType<UnitAttr>(hivm::AutoBlockifyDMAAttr::name);
  if (isa<UnitFlagEnabledInterface>(op)) {
    bool skipUnitFlag = false;
    // Use pipe events for dependencies on standalone MMAD. Its unit flag
    // mode can already be set explicitly by the caller.
    if (isa<hivm::MmadL0Op>(op))
      skipUnitFlag = true;
    // A dual-dst fixpipe may fall back to a software split (two
    // copy_matrix_cc_to_ubuf intrinsics) in the template library; the
    // unit-flag feature does not apply on that path.
    if (auto fixpipeOp = dyn_cast<hivm::FixpipeOp>(op))
      skipUnitFlag = isSoftwareSplitFixpipe(fixpipeOp);
    if (!skipUnitFlag) {
      rwOp->hasUnitFlagFeat = true;
      unitFlagFeaturedOps.insert(rwOp.get());
    }
  }
  return rwOp;
}

std::unique_ptr<OperationBase>
IRTranslator::translateRWLikeOp(Operation *op, OperationBase *parentOp) {
  if (auto customOp = dyn_cast<hivm::CustomOp>(op);
      customOp &&
      customOp.getName() == hivm::CustomOp::kBuiltinProtonScopeBoundaryName)
    return nullptr;

  Operation *dstStyleOp = nullptr;
  if (options.isRegBasedArch) {
    if (auto dsiOp = dyn_cast<DestinationStyleOpInterface>(op)) {
      dstStyleOp = dsiOp;
    }
  } else if (auto pipeOp = dyn_cast<hivm::OpPipeInterface>(op)) {
    dstStyleOp = pipeOp;
  }
  if (dstStyleOp) {
    if (auto rwOp = getDestinationStyleInterfaceOp(dstStyleOp, parentOp)) {
      return rwOp;
    }
  }
  if (auto debugOp = dyn_cast<DebugOp>(op)) {
    return getDebugOp(debugOp, parentOp);
  }
  if (auto storeOp = dyn_cast<memref::StoreOp>(op)) {
    return getLoadStoreOp(storeOp, parentOp);
  }
  if (auto loadOp = dyn_cast<memref::LoadOp>(op)) {
    return getLoadStoreOp(loadOp, parentOp);
  }
  if (auto storeOp = dyn_cast<affine::AffineStoreOp>(op)) {
    return getLoadStoreOp(storeOp, parentOp);
  }
  if (auto loadOp = dyn_cast<affine::AffineLoadOp>(op)) {
    return getLoadStoreOp(loadOp, parentOp);
  }
  if (auto extractOp = dyn_cast<tensor::ExtractOp>(op)) {
    return getTensorExtractOp(extractOp, parentOp);
  }
  if (auto callOp = dyn_cast<func::CallOp>(op)) {
    return getCallOp(callOp, parentOp);
  }
  if (auto rwOp = getScalarAtomicOp(op, parentOp)) {
    return rwOp;
  }
  return nullptr;
}

std::unique_ptr<OperationBase>
IRTranslator::getTensorExtractOp(tensor::ExtractOp extractOp,
                                 OperationBase *parentOp) {
  auto pipeRead = hivm::PIPE::PIPE_S;
  auto pipeWrite = hivm::PIPE::PIPE_S;
  auto coreTypeVal = hivm::TCoreType::CUBE_OR_VECTOR;
  if (options.isCrossCoreMode()) {
    auto coreType = hivm::getCoreType(extractOp.getOperation());
    assert(llvm::succeeded(coreType));
    if (coreType.value() == hivm::TCoreType::CUBE_OR_VECTOR) {
      return nullptr;
    }
    coreTypeVal = coreType.value();
  }
  auto readMemOps = getMemoryOps({extractOp.getTensor()});
  auto rwOp = std::make_unique<RWOperation>(
      extractOp.getOperation(), parentOp, coreTypeVal, pipeRead, pipeWrite,
      readMemOps, llvm::SmallVector<MemInfo, 0>());
  return rwOp;
}

std::unique_ptr<OperationBase>
IRTranslator::getCallOp(func::CallOp callOp, OperationBase *parentOp) {
  ModuleOp module = funcOp->getParentOfType<ModuleOp>();
  SymbolTable symtab(module);
  auto calledFuncOp = symtab.lookup<func::FuncOp>(callOp.getCallee());
  // Track calls to vector functions and outlined SIMT vector functions:
  // both run on the vector core and must participate in sync analysis as
  // PIPE_V ops so the Solver can compute correct <src_pipe, dst_pipe>
  // pairs against neighboring producers/consumers.
  if (!calledFuncOp ||
      (!calledFuncOp->hasAttr(hivm::VectorFunctionAttr::name) &&
       !hivm::util::isSIMTVF(calledFuncOp))) {
    return nullptr;
  }

  // Track reads and writes separately because a callee may rebase one
  // access while the other stays within the caller's slice.
  const ViewPath initialPath(options.enableSubviewConflictRefinement);
  llvm::MapVector<Value, ViewPath> readMemVals, writeMemVals;

  // Trace each callee access back to all arguments it may read or write.
  auto handleRWValue = [&](Value val, hivm::MemoryEffect memoryEffect) {
    // Only entry block arguments map directly to caller operands by position.
    auto visitSource = [&](Value source, const ViewPath &path) {
      if (auto blockArg = dyn_cast<BlockArgument>(source)) {
        if (blockArg.getOwner() != &calledFuncOp.front()) {
          return;
        }

        // Discard callee slices but keep whether the caller's view can
        // still bound the access.
        auto callArg = callOp->getOperand(blockArg.getArgNumber());
        auto callerPath = path.restart();

        // For each effect, keep refinement disabled if any path may
        // access memory outside the caller's view.
        if (memoryEffect == MemoryEffect::READ ||
            memoryEffect == MemoryEffect::READ_WRITE) {
          if (!callerPath.canRefine || !readMemVals.contains(callArg)) {
            readMemVals[callArg] = callerPath;
          }
        }
        if (memoryEffect == MemoryEffect::WRITE ||
            memoryEffect == MemoryEffect::READ_WRITE) {
          if (!callerPath.canRefine || !writeMemVals.contains(callArg)) {
            writeMemVals[callArg] = callerPath;
          }
        }
      }
    };

    walkMemorySources(val, initialPath, visitSource);
  };

  // handle function arguments annotated with memory effect attributes.
  // Use `getNumArguments()` (function-type based) so this also works for
  // private declarations (e.g., outlined SIMT VFs whose body has been
  // moved to a Triton submodule). The caller-side `callArg` is inserted
  // directly here and traced in the caller with the usual initial path.
  for (unsigned i = 0, n = calledFuncOp.getNumArguments(); i < n; ++i) {
    auto memEffectAttr =
        calledFuncOp.getArgAttr(i, hivm::MemoryEffectAttr::name);
    if (!memEffectAttr) {
      continue;
    }
    auto effect = cast<hivm::MemoryEffectAttr>(memEffectAttr).getEffect();
    auto callArg = callOp->getOperand(i);
    if (effect == hivm::MemoryEffect::READ ||
        effect == hivm::MemoryEffect::READ_WRITE) {
      readMemVals.insert(std::make_pair(callArg, initialPath));
    }
    if (effect == hivm::MemoryEffect::WRITE ||
        effect == hivm::MemoryEffect::READ_WRITE) {
      writeMemVals.insert(std::make_pair(callArg, initialPath));
    }
  }

  calledFuncOp.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto loadOp = dyn_cast<affine::AffineLoadOp>(op)) {
      handleRWValue(loadOp.getMemRef(), MemoryEffect::READ);
    } else if (auto storeOp = dyn_cast<affine::AffineStoreOp>(op)) {
      handleRWValue(storeOp.getMemRef(), MemoryEffect::WRITE);
    } else if (auto loadOp = dyn_cast<memref::LoadOp>(op)) {
      handleRWValue(loadOp.getMemRef(), MemoryEffect::READ);
    } else if (auto storeOp = dyn_cast<memref::StoreOp>(op)) {
      handleRWValue(storeOp.getMemRef(), MemoryEffect::WRITE);
    } else if (auto tensorExtractOp = dyn_cast<tensor::ExtractOp>(op)) {
      handleRWValue(tensorExtractOp.getTensor(), MemoryEffect::READ);
    } else if (auto transferReadOp = dyn_cast<vector::TransferReadOp>(op)) {
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
      handleRWValue(transferReadOp.getSource(), MemoryEffect::READ);
#else
      handleRWValue(transferReadOp.getBase(), MemoryEffect::READ);
#endif
    } else if (auto transferWriteOp = dyn_cast<vector::TransferWriteOp>(op)) {
      handleRWValue(transferWriteOp.getVector(), MemoryEffect::READ);
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
      handleRWValue(transferWriteOp.getSource(), MemoryEffect::WRITE);
#else
      handleRWValue(transferWriteOp.getBase(), MemoryEffect::WRITE);
#endif
    } else if (auto gatherOp = dyn_cast<vector::GatherOp>(op)) {
      handleRWValue(gatherOp.getBase(), MemoryEffect::READ);
    } else if (auto loadOp = dyn_cast<hivmave::VFLoadOp>(op)) {
      handleRWValue(loadOp.getBase(), MemoryEffect::READ);
    } else if (auto gatherOp = dyn_cast<hivmave::VFGatherOp>(op)) {
      handleRWValue(gatherOp.getBase(), MemoryEffect::READ);
    } else if (auto gatherOp = dyn_cast<hivmave::VFBlockGatherOp>(op)) {
      handleRWValue(gatherOp.getBase(), MemoryEffect::READ);
    } else if (auto storeOp = dyn_cast<hivmave::VFMaskedStoreOp>(op)) {
      handleRWValue(storeOp.getBase(), MemoryEffect::WRITE);
    } else if (auto storeOp = dyn_cast<hivmave::VFUnalignedMaskedStoreOp>(op)) {
      handleRWValue(storeOp.getBase(), MemoryEffect::WRITE);
    } else if (auto storeOp = dyn_cast<hivmave::VFStoreWithStrideOp>(op)) {
      handleRWValue(storeOp.getBase(), MemoryEffect::WRITE);
    } else if (auto scatterOp = dyn_cast<hivmave::VFScatterOp>(op)) {
      handleRWValue(scatterOp.getBase(), MemoryEffect::WRITE);
    }
  });

  auto readMemInfo = tracebackMemVals(readMemVals);
  auto writeMemInfo = tracebackMemVals(writeMemVals);

  auto coreTypeVal = options.isIntraCoreMode() ? hivm::TCoreType::CUBE_OR_VECTOR
                                               : hivm::TCoreType::VECTOR;
  auto rwOp = std::make_unique<RWOperation>(
      callOp.getOperation(), parentOp, coreTypeVal, hivm::PIPE::PIPE_V,
      hivm::PIPE::PIPE_V, readMemInfo, writeMemInfo);
  return rwOp;
}

bool IRTranslator::isUnlikelyCondition(Condition *condOp) {
  assert(condOp != nullptr);
  if (condOp->op != nullptr) {
    return condOp->op->hasAttrOfType<UnitAttr>(
        hivm::UnlikelyConditionAttr::name);
  }
  return false;
}

bool IRTranslator::isParallelLoop(Loop *loopOp) {
  assert(loopOp != nullptr);
  if (loopOp->op != nullptr) {
    return loopOp->op->hasAttrOfType<UnitAttr>(hivm::ParallelLoopAttr::name);
  }
  return false;
}

bool IRTranslator::isAutoBlockifyLoop(Loop *loopOp) {
  assert(loopOp != nullptr);
  if (loopOp->op != nullptr) {
    return loopOp->op->hasAttrOfType<UnitAttr>(
        hivm::AutoBlockifySubloopAttr::name);
  }
  return false;
}

bool IRTranslator::isCVUnrolledLoop(Loop *loopOp) {
  assert(loopOp != nullptr);
  if (loopOp->op != nullptr) {
    return loopOp->op->hasAttrOfType<UnitAttr>(hivm::kCVUnrolledLoopName);
  }
  return false;
}

std::optional<int64_t> IRTranslator::getLoopMultibufferUnrollNum(Loop *loopOp) {
  assert(loopOp != nullptr);
  auto forOp = dyn_cast<scf::ForOp>(loopOp->op);
  if (!forOp) {
    return {};
  }
  if (auto intAttr =
          forOp->getAttrOfType<IntegerAttr>(kMultibufferUnrollAttrName)) {
    if (!scf::utils::isNormalized(forOp)) {
      // TODO: call normalize loop pass before plan memory, currently
      // CVPipelining ensure the loop is normalized
      forOp->emitOpError("multibuffer-enabled loop expected to be normalized");
      return {};
    }
    return intAttr.getInt();
  }
  return {};
}

std::optional<int64_t> IRTranslator::getScopePreloadNum(Scope *scopeOp) {
  assert(scopeOp != nullptr);
  if (scopeOp->op == nullptr) {
    return {};
  }
  if (auto intAttr =
          scopeOp->op->getAttrOfType<IntegerAttr>(hivm::PreloadNumAttr::name)) {
    return intAttr.getInt();
  }
  return {};
}

std::optional<int64_t> IRTranslator::getScopeMaxPreloadNum(Scope *scopeOp) {
  assert(scopeOp != nullptr);
  if (scopeOp->op == nullptr) {
    return {};
  }
  if (auto intAttr = scopeOp->op->getAttrOfType<IntegerAttr>(
          hivm::MaxPreloadNumAttr::name)) {
    return intAttr.getInt();
  }
  return {};
}

void IRTranslator::updateBlockArgAliases(Block *block,
                                         OperandRange destOperands) {
  assert(block->getArguments().size() == destOperands.size());
  for (auto [destArg, destOperand] :
       llvm::zip(block->getArguments(), destOperands)) {
    blockArgAliases[destArg].push_back(destOperand);
  }
}

// Build a Scope tree (funcIr) from MLIR Region recursively.
std::unique_ptr<Scope> IRTranslator::funcIrBuilder(Region &region,
                                                   OperationBase *parentOp,
                                                   bool skipEmptyScopes) {
  auto scopeOp = std::make_unique<Scope>();
  scopeOp->parentOp = parentOp;

  if (region.empty()) {
    auto beginPlaceHolder =
        std::make_unique<PlaceHolder>(nullptr, scopeOp.get());
    beginPlaceHolder->scopeBegin = scopeOp.get();
    scopeOp->body.push_back(std::move(beginPlaceHolder));

    auto endPlaceHolder = std::make_unique<PlaceHolder>(nullptr, scopeOp.get());
    endPlaceHolder->scopeEnd = scopeOp.get();
    scopeOp->body.push_back(std::move(endPlaceHolder));
    return scopeOp;
  }

  if (!isa_and_present<Function>(parentOp) && region.getBlocks().size() > 1) {
    llvm::report_fatal_error(
        "unsupported non-function region to have multiple blocks.");
  }

  for (auto &block : region.getBlocks()) {

    auto *parScope = scopeOp.get();
    if (isa_and_present<Function>(parentOp)) {
      auto blockOp = std::make_unique<FunctionBlock>();
      blockOp->parentOp = scopeOp.get();
      parScope = blockOp.get();
      scopeOp->body.push_back(std::move(blockOp));
    }

    auto blockBeginPlaceHolderOp =
        std::make_unique<PlaceHolder>(nullptr, parScope);
    blockBeginPlaceHolderOp->scopeBegin = parScope;
    blockBeginPlaceHolderOp->block = &block;
    parScope->body.push_back(std::move(blockBeginPlaceHolderOp));
    for (auto &op : block.getOperations()) {
      // Count all sibling CV loops, including those omitted from the mix IR.
      bool isCVPipelinedLoop =
          isa<scf::ForOp>(op) && op.hasAttr(hivm::CVPipelinedLoopAttr::name);
      if (isCVPipelinedLoop)
        ++parScope->numCVPipelinedLoops;
      if (options.ignoreNonAnchorOps) {
        bool hasAnchorOp = false;
        op.walk<WalkOrder::PreOrder>([&](AnchorOp anchorOp) {
          hasAnchorOp = true;
          return WalkResult::interrupt();
        });
        if (!hasAnchorOp) {
          continue;
        }
      }
      if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
        auto trueScope =
            funcIrBuilder(ifOp.getThenRegion(), nullptr, skipEmptyScopes);
        auto falseScope =
            funcIrBuilder(ifOp.getElseRegion(), nullptr, skipEmptyScopes);
        auto conditionOp = std::make_unique<Condition>(
            &op, parScope, std::move(trueScope), std::move(falseScope));
        conditionOp->isUnlikely = isUnlikelyCondition(conditionOp.get());
        conditionOp->isFalseScopeSynthetic = ifOp.getElseRegion().empty();
        if (!skipEmptyScopes || !isEmptyScope(conditionOp.get())) {
          parScope->body.push_back(std::move(conditionOp));
        }
        continue;
      }
      if (auto loopLikeOp = dyn_cast<LoopLikeOpInterface>(op)) {
        auto loopOp = std::make_unique<Loop>(&op, parScope);
        loopOp->isParallel = isParallelLoop(loopOp.get());
        loopOp->isAutoBlockifyLoop = isAutoBlockifyLoop(loopOp.get());
        loopOp->isCVPipelinedLoop = isCVPipelinedLoop;
        loopOp->isCVUnrolledLoop = isCVUnrolledLoop(loopOp.get());
        loopOp->multibufferUnrollNum =
            getLoopMultibufferUnrollNum(loopOp.get());
        loopOp->staticLoopCount = getStaticLoopCount(loopLikeOp);
        for (auto &region : op.getRegions()) {
          auto regionOp = funcIrBuilder(region, loopOp.get(), skipEmptyScopes);
          loopOp->body.push_back(std::move(regionOp));
        }
        auto beforePlaceHolderOp =
            std::make_unique<PlaceHolder>(nullptr, loopOp->parentOp);
        beforePlaceHolderOp->beforeOp = loopOp.get();
        auto afterPlaceHolderOp =
            std::make_unique<PlaceHolder>(nullptr, loopOp->parentOp);
        afterPlaceHolderOp->afterOp = loopOp.get();
        if (!skipEmptyScopes || !isEmptyScope(loopOp.get())) {
          parScope->body.push_back(std::move(beforePlaceHolderOp));
          parScope->body.push_back(std::move(loopOp));
          parScope->body.push_back(std::move(afterPlaceHolderOp));
        }
        continue;
      }
      if (auto scopeScopeOp = dyn_cast<scope::ScopeOp>(op)) {
        auto curScopeOp =
            std::make_unique<Scope>(OpType::SCOPE, scopeScopeOp, parScope);
        curScopeOp->preloadNum = getScopePreloadNum(curScopeOp.get());
        curScopeOp->maxPreloadNum = getScopeMaxPreloadNum(curScopeOp.get());
        if (curScopeOp->preloadNum.has_value()) {
          auto *parentLoopOp = curScopeOp->getNthParent(2);
          assert(isa_and_present<Loop>(parentLoopOp));
          cast<Loop>(parentLoopOp)->isCVPreloadingLoop = true;
        }
        for (auto &region : scopeScopeOp->getRegions()) {
          auto regionOp = funcIrBuilder(region, curScopeOp.get());
          curScopeOp->body.push_back(std::move(regionOp));
        }
        auto beforePlaceHolderOp =
            std::make_unique<PlaceHolder>(nullptr, curScopeOp->parentOp);
        beforePlaceHolderOp->beforeOp = curScopeOp.get();
        auto afterPlaceHolderOp =
            std::make_unique<PlaceHolder>(nullptr, curScopeOp->parentOp);
        afterPlaceHolderOp->afterOp = curScopeOp.get();
        parScope->body.push_back(std::move(beforePlaceHolderOp));
        parScope->body.push_back(std::move(curScopeOp));
        parScope->body.push_back(std::move(afterPlaceHolderOp));
        continue;
      }
      if (auto branchOp = dyn_cast<cf::BranchOp>(op)) {
        updateBlockArgAliases(branchOp.getDest(), branchOp.getDestOperands());
        continue;
      }
      if (auto condBranchOp = dyn_cast<cf::CondBranchOp>(op)) {
        updateBlockArgAliases(condBranchOp.getTrueDest(),
                              condBranchOp.getTrueDestOperands());
        updateBlockArgAliases(condBranchOp.getFalseDest(),
                              condBranchOp.getFalseDestOperands());
        continue;
      }
      if (auto anchorOp = dyn_cast<hivm::AnchorOp>(op)) {
        auto anchor = std::make_unique<Anchor>(&op, parScope, anchorOp.getId());
        anchorOpMap[anchor->anchorId] = anchor.get();
        parScope->body.push_back(std::move(anchor));
        continue;
      }
      if (auto rwOp = translateRWLikeOp(&op, parScope)) {
        parScope->body.push_back(std::move(rwOp));
      }
    }

    auto blockEndPlaceHolderOp =
        std::make_unique<PlaceHolder>(nullptr, parScope);
    blockEndPlaceHolderOp->scopeEnd = parScope;
    blockEndPlaceHolderOp->block = &block;
    parScope->body.push_back(std::move(blockEndPlaceHolderOp));
  }

  return scopeOp;
}

// Build the linearized sync IR (syncIr) and record occurrence ranges for
// analysis.
void IRTranslator::syncIrBuilder(OperationBase *op, Occurrence *parentOcc,
                                 bool isUseless, bool unrollLoops) {
  assert(op != nullptr);
  if (op->preOrderIndex == -1) {
    op->preOrderIndex = globalPreOrderTraversalIndex++;
  }

  if (options.skipUnrollingAnchorOps) {
    if (isa<Anchor>(op)) {
      return;
    }
  }

  int startIndex = globalIndex++;
  int syncIrIndex = static_cast<int>(syncIr.size());
  auto occ = std::make_unique<Occurrence>(op, parentOcc, syncIrIndex,
                                          startIndex, /*endIdx=*/-1);
  if (auto *rwOp = dyn_cast<RWOperation>(op)) {
    occ->hasUnitFlagFeat = rwOp->hasUnitFlagFeat;
  }
  syncIr.push_back(std::move(occ));
  Occurrence *occPtr = syncIr.back().get();
  opAllOccurrences[op].push_back(occPtr);
  if (parentOcc != nullptr) {
    parentOcc->childOccs.push_back(occPtr);
  }

  if (auto *loopOp = dyn_cast<Loop>(op)) {
    for (auto &op : loopOp->body) {
      syncIrBuilder(op.get(), occPtr, isUseless, unrollLoops);
    }
    if (unrollLoops) {
      occPtr->loopSplitIndex = static_cast<int>(syncIr.size());
      for (auto &op : loopOp->body) {
        syncIrBuilder(op.get(), occPtr, true,
                      !options.enableNonRecursiveLoopUnrolling);
      }
    }
  } else if (auto *scopeOp = dyn_cast<Scope>(op)) {
    for (auto &op : scopeOp->body) {
      syncIrBuilder(op.get(), occPtr, isUseless, unrollLoops);
    }
  }

  int endIndex = globalIndex++;
  occPtr->endIndex = endIndex;
  occPtr->syncIrEndIndex = static_cast<int>(syncIr.size());
  occPtr->initMemInfoTree();
}

// Non-recursive unrolling leaves a loop nested in the second body copy of an
// unrolled one linearized, so a loop has one split occurrence and one
// linearized copy per enclosing unroll site. Hand the split one all of them.
// Unrolling recursively instead splits every copy and leaves none to record.
void IRTranslator::recordLinearizedLoopOccs() {
  if (!options.enableNonRecursiveLoopUnrolling) {
    return;
  }
  for (auto &[op, occs] : opAllOccurrences) {
    if (!isa<Loop>(op)) {
      continue;
    }
    Occurrence *splitLoopOcc = nullptr;
    llvm::SmallVector<Occurrence *> linearLoopOccs;
    for (auto *occ : occs) {
      if (occ->loopSplitIndex == -1) {
        linearLoopOccs.push_back(occ);
      } else {
        assert(splitLoopOcc == nullptr && "expected one split occurrence");
        splitLoopOcc = occ;
      }
    }
    if (splitLoopOcc != nullptr) {
      splitLoopOcc->linearizedLoopOccs = std::move(linearLoopOccs);
    }
  }
}
