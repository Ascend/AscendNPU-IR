//===- Util.h - Common utilities for CV Pipelining V2 -----------*- C++ -*-===//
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

#ifndef BISHENGIR_DIALECT_HIVM_TRANSFORMS_PIPELINEV2_UTIL_H
#define BISHENGIR_DIALECT_HIVM_TRANSFORMS_PIPELINEV2_UTIL_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/ArrayRef.h"

namespace mlir {
namespace hivm {

using scope::ScopeOp;

constexpr llvm::StringLiteral kPipelineIfCondAttrName = "pipeline.if.cond";

/// Private clone of a function taken before OutlineCVScopes. The value is a
/// symbol reference to the function this snapshot restores.
constexpr llvm::StringLiteral kCVPipelineSnapshotAttrName =
    "hivm.cv_pipeline_snapshot";

inline bool isCVPipelineSnapshot(Operation *op) {
  return op && op->hasAttr(kCVPipelineSnapshotAttrName);
}

/// Restore the pre-outline function if any loop was rejected. Without a
/// snapshot, inline only the rejected loops' scopes and strip preload marks.
/// A successful restore invalidates all operations in the old function body.
void rollbackCVPipeline(func::FuncOp func, ArrayRef<scf::ForOp> rejected);

/// Return true if any loop in `funcOp` carries LegacyCVPipelineAttr.
bool hasLegacyCVPipelinedLoop(func::FuncOp funcOp);

/// Return true if some op on its ancestor chain carries LegacyCVPipelineAttr.
bool isPipelineReject(Operation *op);

/// Return true if `op` is a core HIVM DPS operation.
bool isCoreOp(Operation *op);

/// Return `TCoreType::CUBE` or `TCoreType::VECTOR` if `op` has a concrete core
/// type, or `std::nullopt` otherwise.
std::optional<TCoreType> queryConcreteCoreType(Operation *op);

/// Return the `hivm.loop_core_type` attribute value of `scope` if present.
std::optional<TCoreType> getScopeCoreType(ScopeOp scope);

/// Trace `v` backward through view-like, reshape, cast, bufferization, scope,
/// and loop iter_arg operations to its underlying defining value.
Value traceValueDef(Value v);

/// Collect staged consumers, continuing through scope results that alias the
/// consumed storage. Both buffer marking and UB estimation need this lifetime.
void collectPreloadConsumerScopes(Value root,
                                  SmallVectorImpl<ScopeOp> &consumers);

/// Trace `v` backward to its underlying `memref.alloc` operation if present.
memref::AllocOp traceAlloc(Value v);

/// Return true if `copy` is an `hivm.hir.copy` writing to an L1 (`cbuf`) alloc.
bool isCrossCoreCopy(Operation *copy);

/// Append the `BaseMemRefType` source operands read by `op` when `op` is an
/// HIVM load-like operation (e.g., `hivm.hir.load`, `hivm.hir.nd2nz`, etc.).
void getLoadLikeSrcMemRefs(Operation *op, SmallVectorImpl<Value> &srcs);

/// Return true if `op` is an HIVM load-like operation reading a memref source.
bool isLoadLikeOp(Operation *op);

/// Return the `BaseMemRefType` destination operand written by `op` when `op` is
/// an HIVM store-like operation (e.g., `hivm.hir.fixpipe`, `hivm.hir.store`,
/// etc.), or null otherwise.
Value getStoreLikeDstMemRef(Operation *op);

/// Return true if `op` is an HIVM store-like operation writing a memref
/// destination.
bool isStoreLikeOp(Operation *op);

/// Trace memref `v` backward through view-like, cast, scope, and loop
/// `iter_arg` operations to an enclosing `func::FuncOp` `BlockArgument` (or to
/// `funcOp`'s entry block argument if `funcOp` is non-null).
BlockArgument traceFuncArgMemRef(Value v, func::FuncOp funcOp = nullptr);

/// Collect distinct enclosing function `BlockArgument` memrefs read by
/// load-like ops (`loadArgs`) and written by store-like ops (`storeArgs`)
/// anywhere within `root`.
void collectFuncArgLoadStoreAccesses(Operation *root,
                                     SmallVectorImpl<BlockArgument> &loadArgs,
                                     SmallVectorImpl<BlockArgument> &storeArgs,
                                     func::FuncOp funcOp = nullptr);

/// Collect distinct enclosing function `BlockArgument` memrefs read
/// (`readArgs`) and written (`writeArgs`) anywhere within `root` (accounting
/// for both HIVM load-like/store-like ops and `MemoryEffectOpInterface` /
/// `DestinationStyleOpInterface` memref effects, ignoring `annotation.mark`).
void collectFuncArgMemEffects(Operation *root,
                              SmallVectorImpl<BlockArgument> &readArgs,
                              SmallVectorImpl<BlockArgument> &writeArgs,
                              func::FuncOp funcOp = nullptr);

/// Return true if `opA` and `opB` have a potential aliasing store / RAW / WAR /
/// WAW hazard on any enclosing function `BlockArgument` memref via HIVM
/// load-like / store-like operations.
bool hasFuncArgLoadStoreHazard(Operation *opA, Operation *opB,
                               func::FuncOp funcOp = nullptr);

/// Return true if `opA` and `opB` have a potential aliasing store / RAW / WAR /
/// WAW hazard on any enclosing function `BlockArgument` memref.
bool hasFuncArgMemHazard(Operation *opA, Operation *opB,
                         func::FuncOp funcOp = nullptr);

/// Return function `BlockArgument` memrefs that have both at least one
/// store-like writer and at least one load-like reader inside `forOp`.
SmallVector<BlockArgument> collectLoopCarriedFuncArgs(scf::ForOp forOp);

/// Return true if `op` inside `forOp` participates in a loop-carried
/// dependency of `forOp` (either via an SSA `iter_arg`/`scf.yield` recurrence
/// or via load-like/store-like accesses to the same function `BlockArgument`).
bool hasLoopCarriedDep(Operation *op, scf::ForOp forOp);

/// Return true if `ct1` and `ct2` can be merged into a single core scope
/// (`CUBE` and `VECTOR` cannot be merged together; `CUBE_AND_VECTOR` and
/// `CUBE_OR_VECTOR` are compatible with any core type).
bool areCompatibleCoreTypes(TCoreType ct1, TCoreType ct2);

/// Resolve the resulting core type when merging compatible `ct1` and `ct2`,
/// or return `failure()` if they are incompatible.
FailureOr<TCoreType> resolveMergedCoreType(TCoreType ct1, TCoreType ct2);

/// Return the `{thenVal, elseVal}` yielded for `resIdx` of `ifOp`.
std::pair<Value, Value> getIfYieldedValues(scf::IfOp ifOp, unsigned resIdx);

/// Return `elseVal` if non-null, or materialize a default zero/empty value
/// matching `thenVal.getType()`.
Value getOrCreateElseYieldValue(OpBuilder &builder, Location loc, Value thenVal,
                                Value elseVal);

/// Recreate `srcScope` with `returnOperands` as its `scope.return` operands and
/// result types, moving `srcScope`'s body into the new `ScopeOp`.
ScopeOp recreateScope(ScopeOp srcScope, ValueRange returnOperands,
                      Operation *insertBefore = nullptr);

/// Move `op` (and its non-CoreOp operand dependencies within the same scope if
/// `op` is a CoreOp) into `target`, updating the original scope's return values
/// and results accordingly.
///
/// NOTE: This operation is expensive as it traces dependencies and recreates
/// the source `scope.scope` whenever its return signature changes. Prefer
/// merging scopes whenever possible.
void moveOpToScope(Operation *op, ScopeOp target, bool insertAtEnd = false);

/// Merge `scope1` and `scope2` (which must reside in the same parent block)
/// into a new `ScopeOp` inserted before `at`, ordering operations by
/// dominance, merging `scf.if` operations that share the same
/// `pipeline.if.cond` ID, and pruning scope results that become unused.
ScopeOp mergeScopes(ScopeOp scope1, ScopeOp scope2, Operation *at);

/// Write a Graphviz DOT file depicting the dependence graph between scopes
/// (including nested scopes and loop-carried dependencies) in `forOp`, modeled
/// after LLVM's `writeCFGToDotFile` (`-dot-cfg`). If `filename` is empty,
/// defaults to `[<prefix>.]<func>[.<idx>].dot`.
void writeScopeDependenceGraphToDotFile(scf::ForOp forOp, StringRef prefix = "",
                                        StringRef filename = "",
                                        bool shortNames = false);

} // namespace hivm
} // namespace mlir

#endif // BISHENGIR_DIALECT_HIVM_TRANSFORMS_PIPELINEV2_UTIL_H
