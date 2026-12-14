//===- BufferizableOpInterfaceImpl.cpp - Impl. of BufferizableOpInterface -===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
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
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
// This file contains code from the LLVM Project.
// Original License: Apache License v2.0 with LLVM Exceptions
// Original Copyright: NA
// Original Source:
// https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.cpp
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/SCF/Transforms/BufferizableOpInterfaceImpl.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Utils/OpInterfaceUtils.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/LoopLikeInterface.h"

using namespace mlir;
using namespace mlir::bufferization;
using namespace mlir::scf;

namespace {
bool isNotConflictingForLoop(Operation *op, OpOperand *uRead, OpOperand *uWrite,
                             const AnalysisState &state) {
  return uRead->getOwner() != uWrite->getOwner() &&
         op->isAncestor(uRead->getOwner()) &&
         op->isAncestor(uWrite->getOwner());
}

/// Snapshot the init when an alias defined outside the loop is used inside
/// it. An in-place write to a loop-carried argument updates that buffer,
/// while the loop's isNotConflicting implementation hides conflicts within
/// the loop.
///
/// Exclude the corresponding yield operand: forwarding an external tensor is
/// not a read that requires a snapshot. Otherwise, repeated copy insertion
/// would copy the fresh init again.
LogicalResult copyLoopInitIfNeeded(LoopLikeOpInterface loopOp,
                                   OpOperand &initOperand,
                                   OpOperand &yieldOperand,
                                   RewriterBase &rewriter,
                                   const OneShotAnalysisState &oneShotState) {
  Value initValue = initOperand.get();
  bool definedOutsideAndUsedInside = false;
  oneShotState.applyOnAliases(initValue, [&](Value alias) {
    if (!loopOp.isDefinedOutsideOfLoop(alias))
      return;
    if (llvm::any_of(alias.getUses(), [&](OpOperand &use) {
          return use != yieldOperand &&
                 loopOp->isProperAncestor(use.getOwner());
        }))
      definedOutsideAndUsedInside = true;
  });
  if (!definedOutsideAndUsedInside)
    return success();

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(loopOp);
  FailureOr<Value> alloc = allocateTensorForShapedValue(
      rewriter, loopOp->getLoc(), initValue, oneShotState.getOptions(),
      !oneShotState.canOmitTensorCopy(initOperand));
  if (failed(alloc))
    return failure();
  rewriter.modifyOpInPlace(loopOp, [&]() { initOperand.set(alloc.value()); });
  return success();
}

/// Helper function for loop bufferization. Return the indices of all values
/// that have a tensor type.
DenseSet<int64_t> getTensorIndices(ValueRange values) {
  DenseSet<int64_t> result;
  for (const auto &it : llvm::enumerate(values))
    if (isa<TensorType>(it.value().getType()))
      result.insert(it.index());
  return result;
}

/// change copy insertion point for preload, like the following:
/// scf.for ... {
///     %0 = scope.scope ... {
///         ...
///         scope.return %2
///     }
///     ...
///     memref.copy %0, %1
///     scf.yield %1
/// }

/// After change insertion point, the IR will be like the following:

/// scf.for ... {
///     %0 = scope.scope ... {
///         ...
///         memref.copy %2, %3
///         scope.return %3
///     }
///     ...
///     scf.yield %0
/// }
void moveCopiesIntoScopesIfNeeded(scf::YieldOp yieldOp, OpOperand &yieldOperand,
                                  RewriterBase &rewriter) {
  OpBuilder::InsertionGuard g(rewriter);
  auto allocTensor = llvm::dyn_cast_if_present<bufferization::AllocTensorOp>(
      yieldOperand.get().getDefiningOp());
  if (!allocTensor) {
    return;
  }
  auto allocTensorVal = allocTensor.getResult();
  auto copySrc = allocTensor.getCopy();
  if (!copySrc)
    utils::reportFatalError(allocTensorVal, "must have a copy if it's yielded");

  auto scopeOp = dyn_cast_if_present<scope::ScopeOp>(copySrc.getDefiningOp());
  if (!scopeOp || !scopeOp->hasAttr(hivm::PreloadNumAttr::name)) {
    return;
  }
  if (!allocTensor->hasOneUse())
    utils::reportFatalError(allocTensorVal, "must only have one use");
  // Move the existing copy into the scope. Erasing it would invalidate
  // values retained by OneShotAnalysisState: the enclosing loop still
  // queries those aliases when resolving its conflicts.
  rewriter.modifyOpInPlace(yieldOp, [&]() { yieldOperand.set(copySrc); });
  auto *returnOp = scopeOp.getBody()->getTerminator();
  rewriter.moveOpBefore(allocTensor, returnOp);

  auto returnOpIdx = cast<OpResult>(copySrc).getResultNumber();
  auto returnValue = returnOp->getOperand(returnOpIdx);
  rewriter.modifyOpInPlace(
      allocTensor, [&]() { allocTensor.getCopyMutable().assign(returnValue); });
  rewriter.modifyOpInPlace(
      returnOp, [&]() { returnOp->setOperand(returnOpIdx, allocTensorVal); });
}

} // namespace

namespace ConditionOpInterfaceForOpReuseInPlanMemory {
AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                    const AnalysisState &state) {
  auto whileOp = dyn_cast<scf::WhileOp>(op->getParentOp());
  if (whileOp && opOperand.getOperandNumber() > 0) {
    auto argIndex = opOperand.getOperandNumber() - 1;
    AliasingValueList aliases;
    aliases.addAlias(AliasingValue(whileOp.getAfterArguments()[argIndex],
                                   BufferRelation::Equivalent,
                                   /*isDefinite=*/false));
    aliases.addAlias(AliasingValue(whileOp->getResult(argIndex),
                                   BufferRelation::Equivalent,
                                   /*isDefinite=*/false));
    return aliases;
  }
  return {};
}
} // namespace ConditionOpInterfaceForOpReuseInPlanMemory

namespace WhileOpInterfaceForOpReuseInPlanMemory {
static bool areWhileArgumentsAliasing(scf::WhileOp whileOp,
                                      unsigned beforeIndex, unsigned afterIndex,
                                      const AnalysisState &state) {
  Value beforeArg = whileOp.getBeforeArguments()[beforeIndex];
  Value afterArg = whileOp.getAfterArguments()[afterIndex];
  if (!isa<TensorType>(beforeArg.getType()) ||
      !isa<TensorType>(afterArg.getType()))
    return false;

  OpOperand &conditionOperand =
      whileOp.getConditionOp().getArgsMutable()[afterIndex];
  OpOperand &yieldOperand = whileOp.getYieldOp()->getOpOperand(beforeIndex);
  bool aliasesCondition =
      state.isInPlace(conditionOperand) &&
      state.areAliasingBufferizedValues(conditionOperand.get(), beforeArg);
  bool aliasesYield =
      state.isInPlace(yieldOperand) &&
      state.areAliasingBufferizedValues(yieldOperand.get(), afterArg);
  return aliasesCondition || aliasesYield;
}

/// Reads and writes of two distinct ops that are both nested inside the loop
/// region do not conflict at the loop boundary. Same rule as scf.for.
bool isNotConflicting(Operation *op, OpOperand *uRead, OpOperand *uWrite,
                      const AnalysisState &state) {
  return isNotConflictingForLoop(op, uRead, uWrite, state);
}

LogicalResult resolveConflicts(Operation *op, RewriterBase &rewriter,
                               const AnalysisState &state) {
  auto bufferizableOp = cast<BufferizableOpInterface>(op);
  if (failed(bufferizableOp.resolveTensorOpOperandConflicts(rewriter, state)))
    return failure();
  if (!state.getOptions().enforceAliasingInvariants)
    return success();

  auto whileOp = cast<scf::WhileOp>(op);
  DenseSet<int64_t> indices = getTensorIndices(whileOp.getInits());
  auto yieldOp = whileOp.getYieldOp();
  auto &oneShotState = static_cast<const OneShotAnalysisState &>(state);

  for (auto &yieldOperand : yieldOp->getOpOperands()) {
    auto idx = yieldOperand.getOperandNumber();
    if (!indices.contains(idx)) {
      continue;
    }
    if (failed(copyLoopInitIfNeeded(whileOp, whileOp->getOpOperand(idx),
                                    yieldOperand, rewriter, oneShotState)))
      return failure();
  }
  return success();
}

AliasingOpOperandList getAliasingOpOperands(Operation *op, Value value,
                                            const AnalysisState &state) {
  if (isa<OpResult>(value))
    return bufferization::detail::defaultGetAliasingOpOperands(value, state);

  auto whileOp = cast<scf::WhileOp>(op);
  auto bbArg = cast<BlockArgument>(value);
  unsigned argIndex = bbArg.getArgNumber();

  AliasingOpOperandList aliases;
  if (bbArg.getOwner() == whileOp.getBeforeBody()) {
    // conditionOperand is always alias with after bbArg
    for (auto [afterIndex, conditionOpOperand] :
         llvm::enumerate(whileOp.getConditionOp().getArgsMutable())) {
      if (areWhileArgumentsAliasing(whileOp, argIndex, afterIndex, state))
        aliases.addAlias({&conditionOpOperand, BufferRelation::Equivalent,
                          /*isDefinite=*/false});
    }
  } else {
    // yieldOperand is always alias with before bbArg
    for (auto [beforeIndex, yieldOpOperand] :
         llvm::enumerate(whileOp.getYieldOp()->getOpOperands())) {
      if (areWhileArgumentsAliasing(whileOp, beforeIndex, argIndex, state))
        aliases.addAlias({&yieldOpOperand, BufferRelation::Equivalent,
                          /*isDefinite=*/false});
    }
  }
  return aliases;
}

AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                    const AnalysisState &state) {
  auto whileOp = cast<scf::WhileOp>(op);
  unsigned beforeIndex = opOperand.getOperandNumber();

  AliasingValueList aliases;
  for (OpResult result : whileOp->getResults()) {
    if (areWhileArgumentsAliasing(whileOp, beforeIndex,
                                  result.getResultNumber(), state))
      aliases.addAlias(
          {result, BufferRelation::Equivalent, /*isDefinite=*/false});
  }
  return aliases;
}
} // namespace WhileOpInterfaceForOpReuseInPlanMemory

namespace ForOpInterfaceForOpReuseInPlanMemory {
/// getOwnerOfValue ensure that value should be opResult or bbArg
AliasingOpOperandList getAliasingOpOperands(Operation *op, Value value,
                                            const AnalysisState &state) {

  if (auto opResult = llvm::dyn_cast<OpResult>(value))
    return bufferization::detail::defaultGetAliasingOpOperands(value, state);
  // value need to be blockArgument.
  auto bbArg = cast<BlockArgument>(value);
  auto forOp = cast<scf::ForOp>(op);
  auto *yieldOpOperand = forOp.getTiedLoopYieldedValue(bbArg);
  return {{yieldOpOperand, BufferRelation::Equivalent}};
}

/// Reads and writes of two distinct ops that are both nested inside the loop
/// region do not conflict at the loop boundary.
bool isNotConflicting(Operation *op, OpOperand *uRead, OpOperand *uWrite,
                      const AnalysisState &state) {
  return isNotConflictingForLoop(op, uRead, uWrite, state);
}

LogicalResult resolveConflicts(Operation *op, RewriterBase &rewriter,
                               const AnalysisState &state) {
  auto bufferizableOp = cast<BufferizableOpInterface>(op);
  if (failed(bufferizableOp.resolveTensorOpOperandConflicts(rewriter, state)))
    return failure();

  auto forOp = cast<scf::ForOp>(op);
  auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  // Indices of all iter_args that have tensor type. These are the ones that
  // are bufferized.
  DenseSet<int64_t> indices = getTensorIndices(forOp.getInitArgs());
  for (auto &yieldOperand : yieldOp->getOpOperands()) {
    if (!indices.contains(yieldOperand.getOperandNumber())) {
      continue;
    }
    moveCopiesIntoScopesIfNeeded(yieldOp, yieldOperand, rewriter);
  }
  if (!state.getOptions().enforceAliasingInvariants)
    return success();

  OpBuilder::InsertionGuard g(rewriter);
  auto iterArgs = forOp.getRegionIterArgs();
  // Note: `state` is guaranteed to be a `OneShotAnalysisState`, but this
  // type cannot be used in the signature of `resolveConflicts` because the
  // op interface is in the "IR" build unit and the `OneShotAnalysisState`
  // is defined in the "Transforms" build unit.
  auto &oneShotState = static_cast<const OneShotAnalysisState &>(state);
  for (auto &yieldOperand : yieldOp->getOpOperands()) {
    auto idx = yieldOperand.getOperandNumber();
    auto yieldValue = yieldOperand.get();
    if (!indices.contains(idx)) {
      continue;
    }

    bool conflict = false;
    oneShotState.applyOnAliases(yieldValue, [&](Value alias) {
      if (alias != iterArgs[idx] && llvm::is_contained(iterArgs, alias))
        conflict = true;
    });
    if (conflict) {
      rewriter.setInsertionPoint(yieldOp);
      FailureOr<Value> alloc = allocateTensorForShapedValue(
          rewriter, yieldOp.getLoc(), yieldValue, state.getOptions());
      if (failed(alloc))
        return failure();
      rewriter.modifyOpInPlace(
          yieldOp, [&]() { yieldOp.setOperand(idx, alloc.value()); });
      continue;
    }

    if (failed(copyLoopInitIfNeeded(forOp, forOp.getInitArgsMutable()[idx],
                                    yieldOperand, rewriter, oneShotState)))
      return failure();
  }

  return success();
}
} // namespace ForOpInterfaceForOpReuseInPlanMemory

namespace YieldOpInterfaceForOpReuseInPlanMemory {
bool bufferizesToMemoryWrite(Operation *op, OpOperand &opOperand,
                             const AnalysisState &state) {
  return isa<scf::IfOp>(op->getParentOp());
}

AliasingValueList getAliasingValues(Operation *op, OpOperand &opOperand,
                                    const AnalysisState &state) {
  AliasingValueList aliases;
  auto idx = opOperand.getOperandNumber();
  if (isa<scf::IfOp>(op->getParentOp())) {
    auto opResult = op->getParentOp()->getResult(idx);
    aliases.addAlias(AliasingValue(opResult, BufferRelation::Equivalent,
                                   /*isDefinite=*/false));
  } else if (auto forOp = dyn_cast<scf::ForOp>(op->getParentOp())) {
    // The scf.for yield operand aliases the corresponding iter_arg, init_arg,
    // and scf.for result.
    auto iterArg = forOp.getRegionIterArgs()[idx];
    aliases.addAlias(AliasingValue(iterArg, BufferRelation::Equivalent,
                                   /*isDefinite=*/false));
    Value initArg = forOp.getTiedLoopInit(iterArg)->get();
    aliases.addAlias(AliasingValue(initArg, BufferRelation::Equivalent,
                                   /*isDefinite=*/false));
    auto opResult = forOp->getResult(idx);
    aliases.addAlias(AliasingValue(opResult, BufferRelation::Equivalent,
                                   /*isDefinite=*/false));
  } else if (auto whileOp = dyn_cast<scf::WhileOp>(op->getParentOp())) {
    // The scf.while result is forwarded by scf.condition and aliases the
    // condition operand and after-region argument. The scf.yield operand only
    // aliases the init operand and before-region argument.
    auto beforeArg = whileOp.getBeforeArguments()[idx];
    aliases.addAlias(AliasingValue(beforeArg, BufferRelation::Equivalent,
                                   /*isDefinite=*/false));
    Value initArg = whileOp.getInits()[idx];
    aliases.addAlias(AliasingValue(initArg, BufferRelation::Equivalent,
                                   /*isDefinite=*/false));
  } else if (isa<scf::ExecuteRegionOp>(op->getParentOp())) {
    aliases.addAlias(AliasingValue(op->getParentOp()->getResult(idx),
                                   BufferRelation::Equivalent));
  }
  return aliases;
}

bool mustBufferizeInPlace(Operation *op, OpOperand &opOperand,
                          const AnalysisState &state) {
  return false;
}

/// This is designed to handle cases with sameYieldOperands, like the following:
///
/// scf.if ... {
///     ...
///     scf.yield %1, %2, %3
/// } else {
///     ...
///     scf.yield %4, %4, %4
/// }

/// When analysing the second opOperand of "scf.yield %4, %4, %4", please note
/// that in `wouldCreateReadAfterWriteInterference`, there is no opOperand added
/// to usesWrite through `getAliasingInplaceWrites` becasue yieldOp is not must
/// bufferized in-place. So usesWrite only has one opOperand, which must be the
/// opOperand analysising currently.
/// If uRead is the first opOperand, it must have been analysised before and if
/// it doesn't bufferize in-place, it must bufferize out-of-place. We consider
/// that uRead bufferized out-of-place should not be conflicting with uWrite.

/// Without this interface, all opOperands of "scf.yield %4, %4, %4" will
/// bufferize out-of-place. And now, the last opOperand will bufferize in-place.
bool isNotConflicting(Operation *op, OpOperand *uRead, OpOperand *uWrite,
                      const AnalysisState &state) {
  return uRead->get() == uWrite->get() &&
         uRead->getOwner() == uWrite->getOwner() &&
         uRead->getOperandNumber() < uWrite->getOperandNumber() &&
         !state.isInPlace(*uRead);
}

} // namespace YieldOpInterfaceForOpReuseInPlanMemory

RegisterOpInterfaceOverride(
    /*Op=*/scf::YieldOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/bufferizesToMemoryWrite,
    /*Impl=*/
    &YieldOpInterfaceForOpReuseInPlanMemory::bufferizesToMemoryWrite);

RegisterOpInterfaceOverride(
    /*Op=*/scf::YieldOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/getAliasingValues,
    /*Impl=*/
    &YieldOpInterfaceForOpReuseInPlanMemory::getAliasingValues);

RegisterOpInterfaceOverride(
    /*Op=*/scf::YieldOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/mustBufferizeInPlace,
    /*Impl=*/
    &YieldOpInterfaceForOpReuseInPlanMemory::mustBufferizeInPlace);

RegisterOpInterfaceOverride(
    /*Op=*/scf::YieldOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/isNotConflicting,
    /*Impl=*/
    &YieldOpInterfaceForOpReuseInPlanMemory::isNotConflicting);

RegisterOpInterfaceOverride(
    /*Op=*/scf::ForOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/getAliasingOpOperands,
    /*Impl=*/
    &ForOpInterfaceForOpReuseInPlanMemory::getAliasingOpOperands);

RegisterOpInterfaceOverride(
    /*Op=*/scf::ForOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/isNotConflicting,
    /*Impl=*/
    &ForOpInterfaceForOpReuseInPlanMemory::isNotConflicting);

RegisterOpInterfaceOverride(
    /*Op=*/scf::ForOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/resolveConflicts,
    /*Impl=*/
    &ForOpInterfaceForOpReuseInPlanMemory::resolveConflicts);

RegisterOpInterfaceOverride(
    /*Op=*/scf::ConditionOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/getAliasingValues,
    /*Impl=*/
    &ConditionOpInterfaceForOpReuseInPlanMemory::getAliasingValues);

RegisterOpInterfaceOverride(
    /*Op=*/scf::WhileOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/getAliasingValues,
    /*Impl=*/
    &WhileOpInterfaceForOpReuseInPlanMemory::getAliasingValues);

RegisterOpInterfaceOverride(
    /*Op=*/scf::WhileOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/getAliasingOpOperands,
    /*Impl=*/
    &WhileOpInterfaceForOpReuseInPlanMemory::getAliasingOpOperands);

RegisterOpInterfaceOverride(
    /*Op=*/scf::WhileOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/isNotConflicting,
    /*Impl=*/
    &WhileOpInterfaceForOpReuseInPlanMemory::isNotConflicting);

RegisterOpInterfaceOverride(
    /*Op=*/scf::WhileOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/resolveConflicts,
    /*Impl=*/
    &WhileOpInterfaceForOpReuseInPlanMemory::resolveConflicts);

void mlir::scf_ext::registerBufferizableOpInterfaceExternalModels(
    DialectRegistry &registry) {}
