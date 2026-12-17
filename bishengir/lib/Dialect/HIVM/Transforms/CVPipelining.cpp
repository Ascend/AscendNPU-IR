//===- CVPipelining.cpp --- Pipelining pass for mix-cv ops ----------------===//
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

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/CustomOp/DistributedTransformUtils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Transforms/TightlyCoupledBufferUtils.h"
#include "bishengir/Dialect/HIVM/Transforms/TileAndBindSubBlock/TileUtils.h"
#include "bishengir/Dialect/HIVM/Utils/HIVMAliasAnalysis.h"
#include "bishengir/Dialect/HIVM/Utils/PipeSchedule/Alg/Sms/SmsScheduler.h"
#include "bishengir/Dialect/HIVM/Utils/PipeSchedule/CostModel/MSCostModel.h"
#include "bishengir/Dialect/HIVM/Utils/PipeSchedule/MsDagBuilder.h"
#include "bishengir/Dialect/HIVM/Utils/PipeSchedule/MsPartitioner.h"
#include "bishengir/Dialect/HIVM/Utils/ShapeRegistry.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Utils/WorkItem.h"
#include "bishengir/Dialect/HIVM/Utils/WorklistBuilder.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

#include <functional>

#define DEBUG_TYPE "cv-pipelining"

using llvm::dbgs;
namespace mlir {
using namespace hivm;

#define GEN_PASS_DEF_CVPIPELINING
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"

using bishengir::memref_ext::AllocWorkspaceOp;
using hivm::detail::queryCoreTypeHelper;

namespace {

// Tristate result of reading a `cv_pipeline_lazy_load` hint off of a value.
enum class LazyLoadHint {
  // No `annotation.mark` op carrying `cv_pipeline_lazy_load` on this value.
  None,
  // `cv_pipeline_lazy_load = true` -> opt-in.
  Enable,
  // `cv_pipeline_lazy_load = false` -> opt-out.
  Disable,
};

struct AtomicEffect {
  AtomicKind kind;
  TypeAttr type;
};

static bool computeAllowShapeHeuristics(bool bypass, bool enablePreload,
                                        int64_t workspaceMultiBuffer,
                                        Operation *op) {
  if (auto func = op->getParentOfType<func::FuncOp>())
    return allowLoopShapeHeuristics(bypass, func.getName(), enablePreload,
                                    workspaceMultiBuffer);
  return bypass;
}

//===----------------------------------------------------------------------===//
// FixedProductionLatencyProvider — deterministic P0 cost model
//===----------------------------------------------------------------------===//

/// Production latency provider for SMS mode.  Returns a fixed positive
/// latency for every op, ensuring deterministic scheduling independent of
/// hardware.  The P0 strategy assigns unit latency/issue-time; a future
/// hardware-aware provider can replace this without touching the integration.
struct FixedProductionLatencyProvider : public LatencyProvider {
  int getLatency(Operation *) const override { return 2; }
  int getIssueTime(Operation *) const override { return 2; }
};

struct CVPipelineImpl {
  CVPipelineImpl(LoopLikeOpInterface loop, int multibuffer,
                 CVPipelineMode pipelineMode, bool enableLazyLoading,
                 CVSchedulerMode schedulerMode,
                 bool bypassShapeRegistry = false, bool enablePreload = false,
                 bool msFailOnFallback = false)
      : pipelineLoop(loop), newLoop(nullptr), builder(loop->getContext()),
        numMultibuffer(multibuffer), pipelineMode(pipelineMode),
        schedulerMode(schedulerMode), msFailOnFallback(msFailOnFallback),
        allowShapeHeuristics(
            computeAllowShapeHeuristics(bypassShapeRegistry, enablePreload,
                                        multibuffer, loop.getOperation())),
        wlBuilder(cast<scf::ForOp>(loop.getOperation()), multibuffer,
                  enableLazyLoading, allowShapeHeuristics),
        yieldedVals(loop.getYieldedValues().begin(),
                    loop.getYieldedValues().end()) {
    builder.setInsertionPoint(loop);
    checkpoint = builder.clone(*loop);
  }

  LogicalResult run();

  /// True when this loop entered the SMS scheduler and hit the fallback
  /// convergence point in run(). Lets the pass distinguish an actual SMS
  /// fallback from pre-SMS (worklist build) or post-SMS failures under
  /// sms-fail-on-fallback.
  bool sawMsFallback() const { return msFallbackSeen; }

private:
  void collectAtomicEffects();

  LogicalResult markOutputs();
  /// For each marked counter alloca whose value is incremented inside a
  /// regioned op and read outside that op (e.g. by the post-scf.if fallback),
  /// clone the op and erase all CUBE ops inside the clone, so a vector-only
  /// stage can keep the counter advancing. Returns alloca -> vector-safe clone.
  LogicalResult preprocessCounterAllocas();

  /// Absorb non-core "merger" ops (e.g. `arith.select`, `arith.cmpi`) that
  /// sit between a work-item op's output and a `scf.yield` operand into the
  /// producing work item. Without this, those ops are never cloned into any
  /// work-item forOp nor into newLoop, so the trailing terminator clone in
  /// migrateOps copies the operand reference verbatim and ends up pointing
  /// at an op inside the soon-to-be-erased pipelineLoop.
  ///
  /// Returns failure when a merger chain cannot be cleanly attributed to a
  /// single work item (chain spans multiple work items, or has no work-item
  /// producer at all). In that case `run()` reverts and the pass becomes a
  /// no-op for this loop.
  LogicalResult absorbMergerOpsIntoWorkItems();

  // For each `annotation.mark` with
  // `DuplicateTensorExtractForCube::replacementLabel` inside `pipelineLoop`,
  // clone the scalar/control op chain that derives from the marked original
  // value and feeds into CUBE consumers, rewiring those consumers to read
  // from the cloned chain rooted at the replacement value (which lives on a
  // VECTOR side path produced by an `inserted-store`).
  LogicalResult duplicateExtractScalarForCube();

  LogicalResult collectWorkspaceAllocsForPreload();

  /// Reject loops whose work-item partition has a cross-core data dependency
  /// that migrateOps cannot honor. migrateOps clones each work-item's ops into
  /// its own per-core loop, remapping operands through that work item's
  /// IRMapping. A value defined elsewhere in the loop body is only resolvable
  /// in a work item if either (a) its top-level producer is assigned to the
  /// same work item (so it is cloned alongside) or (b) it is tracked as a
  /// cross-work-item output (local/yielded) and therefore forwarded through the
  /// new loops' iter_args/results. A value that is neither -- e.g. a small
  /// reduction result feeding a scalar scale chain that is replicated onto both
  /// cores while the reduction itself stays on one core -- would be cloned with
  /// a dangling reference to the original op; erasing the pipeline loop then
  /// aborts with "operation destroyed but still has uses". Detect that here,
  /// before any IR mutation, so `run()` can bail and leave the loop
  /// un-pipelined instead of crashing.
  LogicalResult checkWorkItemDependencies();

  /// msCoordinateMap lookup from a const WorkItem *. The map is keyed by the
  /// mutable pointer because every other user holds one; this wrapper keeps
  /// the cast in a single place for the analysis code that holds a const
  /// pointer. Returns 0 for an unmapped item, like DenseMap::lookup.
  int32_t lookupMsCoordinate(const WorkItem *item) const {
    return msCoordinateMap.lookup(const_cast<WorkItem *>(item));
  }

  /// Install the SMS schedule coordinates and pipeline depth onto the
  /// authoritative Default WorkItems.  Never replaces ownership,
  /// output/workspace state, or the worklist itself.
  LogicalResult installMsPartition(const MsPartitionResult &partition);

  LogicalResult expandOutputInits(WorkItem *item);
  LogicalResult expandOutputInitsForPreload(WorkItem *item);

  LogicalResult createNewLoops();

  LogicalResult migrateOps();

  /// Skew mode only. Lazy loading clones a load-like op into several work
  /// items; the clone drags along the loop counter that computes its GM
  /// address, so several scopes read and advance the same iter_arg while only
  /// the first one wins the scf.yield slot in
  /// createNewLoopsForPreloadWithScopes. Give every extra reader its own
  /// iter_arg (same init) so each counter is advanced solely by the scope that
  /// reads it; create-preload's per-stage scf.if then passes it through
  /// unchanged on iterations where that scope does not run, keeping the counter
  /// in step with the stage. Must run before any scope is created.
  ///
  /// Assumes every read of the shared iter_arg inside a non-owning work item
  /// belongs to the cloned load's address chain -- that item only exists in
  /// the counter's reader set because the load was cloned into it -- so
  /// redirecting all of its reads to the private iter_arg is safe.
  LogicalResult privatizeSharedCounterIterArgs();

  LogicalResult createNewLoopsForPreloadWithScopes();
  LogicalResult markScopesForPreload();
  LogicalResult eraseMigratedOps();

  void expandWorkspace(OpBuilder &builder);
  LogicalResult migrateOpsForPreload(OpBuilder &builder);

  // Undo partial IR changes by erasing newLoop if it was created.
  void revert();

  Value createSubview(OpBuilder &builder, Location loc, Value from, Type to,
                      Value iv);
  Value createToTensor(OpBuilder &builder, Location loc, Value src);
  FailureOr<Value> rematerializeTCBOutputView(Value output, Value storage,
                                              IRMapping &scopeMap);
  // Returns failure() on malformed input. On success, the returned Value may
  // still be nullptr when there is no masking subview to update.
  FailureOr<Value> updateMaskingSubview(OpBuilder &builder, Location loc,
                                        Value expanded, OpOperand *initOperand,
                                        Value iv) const;

  // ===========================================================================
  // Data members
  // ===========================================================================

  // Loop being pipelined
  scf::ForOp pipelineLoop;

  // Unrolled pipelineLoop that will replace it once we're done
  scf::ForOp newLoop;

  OpBuilder builder;

  // Number of multibuffer/pipeline stages/unroll iterations
  int numMultibuffer;

  // Pipeline mode for CV-pipelining.
  CVPipelineMode pipelineMode;

  // Scheduler mode: Default (WorklistBuilder) or Sms (SMS stage-level).
  CVSchedulerMode schedulerMode;

  // When true, SMS failure returns pass failure instead of falling back.
  bool msFailOnFallback;

  // Set at the SMS fallback convergence point in run().
  bool msFallbackSeen = false;

  // SMS state: per-WorkItem preload coordinate and loop-level depth.
  // Populated by installMsPartition() and consumed by
  // createNewLoopsForPreloadWithScopes(). Both are reset when SMS falls
  // back to the Default scheduler.
  DenseMap<WorkItem *, int32_t> msCoordinateMap;
  int32_t msPipelineDepth = 0;

  // True when the parent function is registered, preload is on, and
  // workspace multibuffer is non-zero, or LIT bypass is on.
  bool allowShapeHeuristics = false;

  // Preserve same-iteration scope scheduling when a tensor carry cannot skew.
  bool pinAllPreloadNumToZero = false;

  // Worklist builder — owns dep-tracking machinery, separator/dependence
  // discovery, lazy-load hint surface, and outputMemrefMap. Held as a member
  // so post-build queries (e.g. wlBuilder.shouldLazyLoadFor in markOutputs)
  // remain valid for the duration of run().
  hivm::WorklistBuilder wlBuilder;

  // Mapping from the converted memref to the op that writes to it (i.e.
  // FixPipeOp). Copy populated from wlBuilder.build() so post-build
  // CV-specific code (markOutputs / expandOutputInits / migrateOps) can read
  // it via a stable local handle.
  DenseMap<bufferization::ToTensorOp, DestinationStyleOpInterface>
      outputMemrefMap;

  // Non-DPS ops could potentially be cloned to various different work items.
  // Copy populated from wlBuilder.build().
  DenseMap<Operation *, SmallVector<WorkItem *>> opToWorkItemMap;

  // Lookup for yielded values
  SetVector<Value> yieldedVals;

  // WorkItems are populated by wlBuilder.build() and copied here; we still
  // keep our own vector since markOutputs/expandOutputInits/migrateOps
  // mutate item->localOutputs / item->yieldedOutputs / item->forOp etc. on
  // the per-WorkItem state owned via shared_ptr.
  SmallVector<std::shared_ptr<WorkItem>> worklist;

  // Corresponding expanded tensors for each output of work items
  DenseMap<Value, Value> expandedTensorMap;

  // TCB outputs whose logical tensor type is recovered through a view of the
  // physical backing allocation. Rebuild the view in each consumer scope so
  // its dynamic sizes remain local to that scope.
  DenseMap<Value, Value> viewedTCBOutputStorage;

  // Mapping from each op under atomic effect to its atomic kind and data type
  DenseMap<Operation *, AtomicEffect> atomicEffectMap;

  // If the atomic effect is still active at the end of the loop body, this
  // holds that trailing state so it can be restored after the pipelined loops.
  std::optional<AtomicEffect> trailingAtomicEffect;

  // Mapping from the original pipelineLoop to the newLoop to guide the cloning
  // process
  IRMapping globalIRMap;

  DenseSet<Operation *> toErase;

  DenseMap<AllocWorkspaceOp, WorkspaceAllocParams> workspaceAllocs;
  DenseMap<Value, Value> expandedWorkspaceMap;
  // expandWorkspace materializes these immediately before pipelineLoop, so
  // erasing a failed replacement loop (or restoring pipelineLoop from the
  // checkpoint) does not remove them. Keep the speculative top-level ops so
  // revert can discard them as well.
  SmallVector<Operation *> expandedWorkspaceOps;
  // annotation.mark ops we've already emitted a "hint overrides kernel
  // switch" warning on, to avoid duplicate diagnostics for the same tensor.
  DenseSet<Operation *> warnedOverrideMarks;
  // Checkpoint for revert in case things go wrong
  Operation *checkpoint;

  // Marked counter alloca -> vector-safe clone of the op that increments it.
  DenseMap<Value, Operation *> counterCloneMap;
};

struct CVPipeliningPass
    : public ::mlir::impl::CVPipeliningBase<CVPipeliningPass> {
  using Base::Base;
  void runOnOperation() final;
};
} // namespace

static LogicalResult
filterMarkOpsValuesInsideLoop(ArrayRef<annotation::MarkOp> markOps,
                              scf::ForOp loop) {
  bool hasIlligalMarkOp = false;
  for (auto markOp : markOps) {
    SmallVector<mlir::Value> newValues;
    SmallVector<unsigned> indicesToKeep;
    OperandRange oldValues = markOp.getValues();

    for (auto [i, val] : llvm::enumerate(oldValues)) {
      Operation *defineOp = val.getDefiningOp();
      if (defineOp && loop->isAncestor(defineOp)) {
        newValues.push_back(val);
        indicesToKeep.push_back(i);
      }
    }

    if (newValues.size() == oldValues.size())
      continue;

    hasIlligalMarkOp = true;
    mlir::ArrayAttr keysAttr = markOp.getKeysAttr();
    llvm::SmallVector<mlir::Attribute> newKeys;
    if (keysAttr && keysAttr.size() == oldValues.size()) {
      for (unsigned idx : indicesToKeep) {
        newKeys.push_back(keysAttr[idx]);
      }
    } else if (keysAttr) {
      newKeys.assign(keysAttr.begin(), keysAttr.end());
    }

    mlir::OpBuilder builder(markOp);
    builder.setInsertionPoint(markOp);
    auto newMarkOp = builder.create<annotation::MarkOp>(
        markOp.getLoc(), markOp.getSrc(), newValues,
        newKeys.empty() ? mlir::ArrayAttr() : builder.getArrayAttr(newKeys));

    for (auto namedAttr : markOp->getAttrs()) {
      if (namedAttr.getName() != "keys") {
        newMarkOp->setAttr(namedAttr.getName(), namedAttr.getValue());
      }
    }

    markOp.erase();
  }

  if (hasIlligalMarkOp)
    return failure();
  return success();
}

static void removeWorkspaceMultiBufferMarks(Operation *root) {
  SmallVector<annotation::MarkOp> marksToErase;
  root->walk([&](annotation::MarkOp markOp) {
    if (!markOp->hasAttr(MultiBufferAttr::name))
      return WalkResult::advance();
    if (!isa_and_nonnull<AllocWorkspaceOp>(markOp.getSrc().getDefiningOp()))
      return WalkResult::advance();
    markOp->removeAttr(MultiBufferAttr::name);
    if (!markOp->hasAttr(PreloadLocalBufferAttr::name))
      marksToErase.push_back(markOp);
    return WalkResult::advance();
  });
  for (annotation::MarkOp markOp : marksToErase) {
    if (markOp->getAttrs().empty())
      markOp.erase();
  }
}

static Value traceValueDef(Value v) {
  if (!v)
    return nullptr;
  if (auto result = dyn_cast<OpResult>(v)) {
    Operation *defining = result.getOwner();
    Value srcVal =
        TypeSwitch<Operation *, Value>(defining)
            .Case<tensor::ReshapeOp, tensor::ExtractSliceOp,
                  tensor::CollapseShapeOp, tensor::ExpandShapeOp,
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
                  bufferization::ToTensorOp, bufferization::ToMemrefOp,
#else
                  bufferization::ToTensorOp, bufferization::ToBufferOp,
#endif
                  memref::CastOp, memref::CollapseShapeOp,
                  memref::ExpandShapeOp, memref::MemorySpaceCastOp,
                  memref::ReinterpretCastOp, memref::ReshapeOp, memref::ViewOp,
                  memref::SubViewOp>([](auto op) { return op->getOperand(0); })
            .Case([](tensor::InsertSliceOp insert) { return insert.getDest(); })
            .Case([result](LoopLikeOpInterface loop) {
              return loop.getTiedLoopInit(result)->get();
            })
            .Default([](Operation *op) { return nullptr; });
    if (srcVal)
      return traceValueDef(srcVal);
    return result;
  }

  // In case of Block Argument
  auto blkArg = dyn_cast<BlockArgument>(v);
  if (!blkArg) {
    LLVM_DEBUG(dbgs() << "[traceValueDef] expected block argument, got: " << v
                      << '\n');
    return nullptr;
  }
  Operation *parent = blkArg.getOwner()->getParentOp();
  auto loop = dyn_cast<LoopLikeOpInterface>(parent);
  if (!loop)
    return blkArg;
  return traceValueDef(loop.getTiedLoopInit(blkArg)->get());
}

static memref::AllocOp traceAlloc(Value v) {
  Value maybeAlloc = traceValueDef(v);
  return dyn_cast_if_present<memref::AllocOp>(maybeAlloc.getDefiningOp());
}

static AllocWorkspaceOp traceAllocWorkspace(Value v) {
  Value maybeAlloc = traceValueDef(v);
  return dyn_cast_if_present<AllocWorkspaceOp>(maybeAlloc.getDefiningOp());
}

static AllocWorkspaceOp getAllocWorkspace(Value v) {
  Operation *defining = v.getDefiningOp();
  if (!defining)
    return nullptr;

  if (auto alloc = dyn_cast<AllocWorkspaceOp>(defining))
    return alloc;

  if (isa<CastOpInterface, ViewLikeOpInterface, tensor::CollapseShapeOp,
          tensor::ExpandShapeOp, tensor::ExtractSliceOp, tensor::ReshapeOp,
          bufferization::ToTensorOp, bufferization::ToMemrefOp>(defining))
    return getAllocWorkspace(defining->getOperand(0));

  if (auto dpsOp = dyn_cast<DestinationStyleOpInterface>(defining)) {
    auto result = dyn_cast<OpResult>(v);
    if (!result)
      return nullptr;
    OpOperand *tiedOperand = dpsOp.getTiedOpOperand(result);
    if (!tiedOperand)
      return nullptr;
    return getAllocWorkspace(tiedOperand->get());
  }
  return nullptr;
}

// Trace `v` back through casts/views/iter_arg inits to either a
// `memref::AllocOp` or a `memref_ext::AllocWorkspaceOp`. Returns nullptr if
// the value does not resolve to one of those.
static Operation *traceAllocLike(Value v) {
  Value maybeAlloc = traceValueDef(v);
  if (!maybeAlloc)
    return nullptr;
  Operation *defOp = maybeAlloc.getDefiningOp();
  if (isa_and_present<memref::AllocOp, bishengir::memref_ext::AllocWorkspaceOp>(
          defOp))
    return defOp;
  return nullptr;
}

// Trace a memref/tensor value through memref & tensor casts / views and
// loop iter_arg inits to find the func-op block argument it ultimately
// aliases, or nullptr if it does not originate from a function argument.
static BlockArgument traceToFuncArg(Value v) {
  while (v) {
    if (auto blkArg = dyn_cast<BlockArgument>(v)) {
      Operation *parent = blkArg.getOwner()->getParentOp();
      if (isa<func::FuncOp>(parent))
        return blkArg;
      if (auto loop = dyn_cast<LoopLikeOpInterface>(parent)) {
        OpOperand *init = loop.getTiedLoopInit(blkArg);
        if (!init)
          return nullptr;
        v = init->get();
        continue;
      }
      return nullptr;
    }
    Operation *defining = v.getDefiningOp();
    if (!defining)
      return nullptr;
    if (isa<CastOpInterface, ViewLikeOpInterface, tensor::CollapseShapeOp,
            tensor::ExpandShapeOp, tensor::ExtractSliceOp, tensor::ReshapeOp,
            bufferization::ToTensorOp, bufferization::ToMemrefOp>(defining)) {
      v = defining->getOperand(0);
      continue;
    }
    return nullptr;
  }
  return nullptr;
}

/// Get the highest level parent op that is not the containing op
static Operation *getContainedParent(Operation *containing, Operation *inner) {
  Operation *parent = inner->getParentOp();
  while (parent && parent != containing && containing->isAncestor(inner)) {
    inner = parent;
    parent = inner->getParentOp();
  }
  return inner;
}

// Implementation of slice operations
static tensor::InsertSliceOp createInsertSlice(OpBuilder &builder, Location loc,
                                               Value src, Value into,
                                               Value iv) {
  auto const1 = builder.getIndexAttr(1);
  auto const0 = builder.getIndexAttr(0);
  auto originalType = cast<TensorType>(src.getType());
  SmallVector<OpFoldResult> offsets, sizes, strides;
  if (!iv.getType().isIndex())
    iv = builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), iv);
  offsets.push_back(iv);
  offsets.append(originalType.getRank(), const0);

  sizes.push_back(const1);
  for (int i = 0; i < originalType.getRank(); ++i) {
    if (originalType.isDynamicDim(i))
      sizes.push_back(builder.createOrFold<tensor::DimOp>(loc, src, i));
    else
      sizes.push_back(builder.getIndexAttr(originalType.getDimSize(i)));
  }

  strides.append(originalType.getRank() + 1, const1);

  return builder.create<tensor::InsertSliceOp>(loc, src, into, offsets, sizes,
                                               strides);
}

static tensor::ExtractSliceOp createExtractSlice(OpBuilder &builder,
                                                 Location loc, Value from,
                                                 Type to, Value iv) {
  auto const1 = builder.getIndexAttr(1);
  auto const0 = builder.getIndexAttr(0);
  SmallVector<OpFoldResult> offsets, sizes, strides;
  auto newType = cast<TensorType>(from.getType());

  if (!iv.getType().isIndex())
    iv = builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), iv);
  offsets.push_back(iv);
  offsets.append(newType.getRank() - 1, const0);
  sizes.push_back(const1);
  for (int i = 1; i < newType.getRank(); ++i) {
    if (newType.isDynamicDim(i))
      sizes.push_back(builder.createOrFold<tensor::DimOp>(loc, from, i));
    else
      sizes.push_back(builder.getIndexAttr(newType.getDimSize(i)));
  }

  strides.append(newType.getRank(), const1);
  return builder.create<tensor::ExtractSliceOp>(loc, cast<RankedTensorType>(to),
                                                from, offsets, sizes, strides);
}

static bool isTCBLocalOutput(const std::pair<Value, Value> &localOutput) {
  Value localBuffer = traceValueDef(localOutput.second);
  if (!localBuffer)
    return false;

  for (Operation *user : localBuffer.getUsers())
    if (utils::isAnnotationWithAttr(user,
                                    hivm::HIVMTightlyCoupledBufferAttr::name))
      return true;

  return false;
}

static bool isFreshOutputInit(Value init) {
  Operation *defining = init.getDefiningOp();
  if (isa_and_nonnull<tensor::EmptyOp, memref::AllocOp>(defining))
    return true;

  auto toTensor = dyn_cast_if_present<bufferization::ToTensorOp>(defining);
  if (!toTensor)
    return false;
  Value root = traceValueDef(toTensor.getMemref());
  return root && isa_and_nonnull<memref::AllocOp>(root.getDefiningOp());
}

static void createAttrForPreloadWS(OpBuilder &builder, Value markedVal) {
  Operation *markedOp = markedVal.getDefiningOp();
  if (markedOp)
    markedOp->setAttr(hivm::PreloadWorkspaceAttr::name, builder.getUnitAttr());
}

static Value createWorkspaceSubview(OpBuilder &builder, Location loc,
                                    Value from, Value iv,
                                    bool isPreload = false) {
  auto const1 = builder.getIndexAttr(1);
  auto const0 = builder.getIndexAttr(0);
  SmallVector<OpFoldResult> offsets, sizes, strides;
  auto newType = cast<MemRefType>(from.getType());

  offsets.push_back(iv);
  offsets.append(newType.getRank() - 1, const0);
  sizes.push_back(const1);
  for (int i = 1; i < newType.getRank(); ++i) {
    if (newType.isDynamicDim(i))
      sizes.push_back(builder.createOrFold<memref::DimOp>(loc, from, i));
    else
      sizes.push_back(builder.getIndexAttr(newType.getDimSize(i)));
  }
  strides.append(newType.getRank(), const1);

  if (newType.getRank() == 2 && newType.getDimSize(1) == 1) {
    SmallVector<int64_t> layoutStrides;
    int64_t offset;
    auto targetTy = MemRefType::get({1}, newType.getElementType());
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
    if (succeeded(getStridesAndOffset(targetTy, layoutStrides, offset))) {
#else
    if (succeeded(targetTy.getStridesAndOffset(layoutStrides, offset))) {
#endif
      auto layout = StridedLayoutAttr::get(builder.getContext(),
                                           ShapedType::kDynamic, layoutStrides);
      auto resultTy =
          MemRefType::Builder(targetTy).setLayout(layout).setMemorySpace(
              newType.getMemorySpace());
      auto subview = builder.create<memref::SubViewOp>(loc, resultTy, from,
                                                       offsets, sizes, strides);
      if (isPreload)
        createAttrForPreloadWS(builder, subview);
      return subview;
    }
  }

  auto subview =
      builder.create<memref::SubViewOp>(loc, from, offsets, sizes, strides);
  if (isPreload)
    createAttrForPreloadWS(builder, subview);

  SmallVector<ReassociationIndices> reass{{0, 1}};
  for (unsigned i = 2; i < subview.getType().getRank(); ++i)
    reass.push_back({i});
  return builder.create<memref::CollapseShapeOp>(loc, subview, reass);
}

static void
processWorkspaceOutputs(OpBuilder &builder, WorkItem *item,
                        DenseMap<Value, Value> &expandedWorkspaceMap,
                        const IRMapping &loopMap, IRMapping &globalIRMap,
                        const SetVector<Value> &yieldedVals) {
  scf::ForOp forOp = item->forOp;
  for (Operation *output : item->workspaceOutputs) {
    auto dpsOp = cast<DestinationStyleOpInterface>(output);
    Value original = getAllocWorkspace(dpsOp.getDpsInitOperand(0)->get());
    Value newAlloc = expandedWorkspaceMap.lookup(original);
    Operation *store = loopMap.lookupOrDefault(output);
    builder.setInsertionPointToStart(forOp.getBody());
    Location loc = store->getLoc();
    Value newDst =
        createWorkspaceSubview(builder, loc, newAlloc, forOp.getInductionVar());
    builder.setInsertionPoint(store);
    if (auto storeOp = dyn_cast<StoreOp>(store))
      builder.create<StoreOp>(loc, TypeRange{}, storeOp.getSrc(), newDst);
    else if (auto fixpipe = dyn_cast<FixpipeOp>(store))
      FixpipeOp::clone(builder, fixpipe, fixpipe.getSrc(), newDst);

    // Before forOp so to_tensor dominates in-loop and later consumers.
    builder.setInsertionPoint(forOp);
    auto workspaceOp = builder.create<bufferization::ToTensorOp>(
        loc, newAlloc, /*restrict*/ true, /*writable*/ true);
    expandedWorkspaceMap[original] = workspaceOp;

    Value sliceIdx = forOp.getInductionVar();
    SmallVector<OpOperand *> operandsToUpdate;
    for (OpOperand &operand : store->getUses())
      operandsToUpdate.push_back(&operand);
    for (OpOperand *operand : operandsToUpdate) {
      Operation *userOp = operand->getOwner();
      if (isa<annotation::MarkOp>(userOp)) {
        userOp->erase();
        continue;
      }
      if (!isa<TensorType>(operand->get().getType()))
        continue;
      builder.setInsertionPoint(userOp);
      Value sliceOp = createExtractSlice(builder, loc, workspaceOp,
                                         operand->get().getType(), sliceIdx);
      operand->set(sliceOp);
    }
    store->erase();

    for (Value result : output->getResults()) {
      if (yieldedVals.contains(result)) {
        builder.setInsertionPointAfter(forOp);
        int64_t lastSlot =
            cast<ShapedType>(newAlloc.getType()).getDimSize(0) - 1;
        Value lastSlotIdx =
            builder.create<arith::ConstantIndexOp>(loc, lastSlot);
        Value sliceOp = createExtractSlice(builder, loc, workspaceOp,
                                           result.getType(), lastSlotIdx);
        globalIRMap.map(result, sliceOp);
      }
    }
  }
}

static void processWorkspaceOutputUsers(
    OpBuilder &builder, WorkItem *item,
    const DenseMap<Operation *, SmallVector<WorkItem *>> &opToWorkItemMap,
    const DenseMap<Value, Value> &expandedWorkspaceMap,
    SmallVector<std::pair<OpOperand *, Value>> &replacements,
    scf::ForOp newLoop, int numMultibuffer) {
  for (Operation *output : item->workspaceOutputs) {
    for (OpOperand &operand : output->getUses()) {
      Operation *owner = operand.getOwner();
      if (opToWorkItemMap.contains(owner) || !newLoop->isAncestor(owner))
        continue;
      if (!newLoop->isAncestor(owner))
        // Only need to handle users of operations in the new, pipelined loop
        continue;
      builder.setInsertionPoint(owner);
      auto alloc = getAllocWorkspace(operand.get());
      Value mappedTensor = expandedWorkspaceMap.lookup(alloc);
      Value sliceIdx;
      if (isa<scf::YieldOp>(owner)) {
        int64_t lastSlot =
            cast<ShapedType>(mappedTensor.getType()).getDimSize(0) - 1;
        sliceIdx =
            builder.create<arith::ConstantIndexOp>(owner->getLoc(), lastSlot);
      } else {
        // The nearest enclosing scf.for may be a loop cloned from the
        // original pipeline body.  Its IV indexes data *within* one stage
        // (for example, a 32-row tile) and must not be used to select the
        // leading multibuffer dimension.  createNewLoops creates one
        // top-level work-item loop directly under newLoop; its IV is the
        // pipeline-stage index used by the corresponding producer as well.
        Operation *workItemOp = getContainedParent(newLoop, owner);
        auto workItemLoop = cast<scf::ForOp>(workItemOp);
        sliceIdx = workItemLoop.getInductionVar();
      }
      Value slice = createExtractSlice(builder, owner->getLoc(), mappedTensor,
                                       operand.get().getType(), sliceIdx);
      replacements.emplace_back(&operand, slice);
    }
  }
}

static void processWorkspaceOutputUsers(
    OpBuilder &builder, ArrayRef<std::shared_ptr<WorkItem>> worklist,
    const DenseMap<Operation *, SmallVector<WorkItem *>> &opToWorkItemMap,
    const DenseMap<Value, Value> &expandedWorkspaceMap, scf::ForOp newLoop,
    int numMultibuffer) {
  SmallVector<std::pair<OpOperand *, Value>> replacements;
  for (auto &item : worklist) {
    processWorkspaceOutputUsers(builder, item.get(), opToWorkItemMap,
                                expandedWorkspaceMap, replacements, newLoop,
                                numMultibuffer);
  }
  for (auto [operand, replacement] : replacements) {
    if (newLoop->isAncestor(operand->getOwner()))
      operand->set(replacement);
  }
}

static Operation *cloneStoreLikeToWorkspace(OpBuilder &builder, Operation *op,
                                            Value newDst) {
  if (auto fixpipe = dyn_cast<FixpipeOp>(op))
    return FixpipeOp::clone(builder, fixpipe, fixpipe.getSrc(), newDst);
  OperationState state(op->getLoc(), op->getName().getStringRef());
  state.addOperands(op->getOperands());
  state.operands[1] = newDst;
  state.addAttributes(op->getAttrs());
  return builder.create(state);
}

Value CVPipelineImpl::createSubview(OpBuilder &builder, Location loc,
                                    Value from, Type to, Value iv) {
  auto const1 = builder.getIndexAttr(1);
  auto const0 = builder.getIndexAttr(0);
  SmallVector<OpFoldResult> offsets, sizes, strides;
  auto targetTy = cast<MemRefType>(to);
  if (!iv.getType().isIndex())
    iv = builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), iv);
  offsets.push_back(iv);
  offsets.append(targetTy.getRank(), const0);
  sizes.push_back(const1);
  for (int64_t dim : targetTy.getShape()) {
    if (ShapedType::isDynamic(dim)) {
      pipelineLoop->emitWarning(
          "[cv-pipelining] unexpected dynamic dim in target memref");
      return nullptr;
    }
    sizes.push_back(builder.getIndexAttr(dim));
  }
  strides.append(targetTy.getRank() + 1, const1);
  int64_t offset;
  SmallVector<int64_t> layoutStrides;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  if (getStridesAndOffset(targetTy, layoutStrides, offset).failed()) {
#else
  if (targetTy.getStridesAndOffset(layoutStrides, offset).failed()) {
#endif
    pipelineLoop->emitWarning("[cv-pipelining] unexpected memref layout");
    return nullptr;
  }
  auto layout = StridedLayoutAttr::get(builder.getContext(),
                                       ShapedType::kDynamic, layoutStrides);
  Attribute srcMemSpace = cast<MemRefType>(from.getType()).getMemorySpace();
  auto finalTy = MemRefType::Builder(targetTy).setLayout(layout).setMemorySpace(
      srcMemSpace);
  Value subview = builder.create<memref::SubViewOp>(loc, finalTy, from, offsets,
                                                    sizes, strides);
  return subview;
}

/// Walk backward from every loop-yield operand through non-core ops that
/// are not yet claimed by any WorkItem. Every such "merger" op must end up
/// owned by a WorkItem so that:
///   - it is cloned into that work-item's forOp during `migrateOps`
///     (using the per-WorkItem `irMap`, which correctly remaps both the
///     reconstructed induction variable and work-item-produced values), and
///   - its result, when it equals a `yieldedVals` entry, can be picked up
///     by the existing `yieldedOutputs` mechanism in `markOutputs` /
///     `createNewLoops`.
///
/// A chain rooted at a yield operand is absorbed into work item `W` iff
/// every chain operand that is defined inside `pipelineLoop`'s body either
///   - belongs to `W` already (work-item op result), or
///   - belongs to another op in the same merger chain, or
///   - is a block argument of `pipelineLoop` (iter_arg or the IV).
///
/// If a chain references results from two or more distinct work items, or
/// has no work-item producer at all (purely iter_arg/IV-driven), we cannot
/// safely absorb it and return failure so `run()` reverts cleanly.
LogicalResult CVPipelineImpl::absorbMergerOpsIntoWorkItems() {
  Block *body = pipelineLoop.getBody();
  Operation *terminator = body->getTerminator();

  for (Value yieldOperand : terminator->getOperands()) {
    Operation *root = yieldOperand.getDefiningOp();
    if (!root || root->getBlock() != body)
      continue; // block arg or defined outside body — nothing to absorb
    if (opToWorkItemMap.contains(root))
      continue; // already a direct work-item output

    // Collect the chain of unclaimed non-core ops feeding `yieldOperand`
    // and the set of work items that ultimately produce its data.
    SetVector<Operation *> chain;
    SmallPtrSet<WorkItem *, 4> producers;
    SmallVector<Operation *> stack{root};
    while (!stack.empty()) {
      Operation *cur = stack.pop_back_val();
      if (!chain.insert(cur))
        continue;
      for (Value operand : cur->getOperands()) {
        Operation *def = operand.getDefiningOp();
        if (!def)
          continue; // block arg (iter_arg / IV) — fine
        if (def->getBlock() != body)
          continue; // outside pipelineLoop body — fine
        auto it = opToWorkItemMap.find(def);
        if (it != opToWorkItemMap.end()) {
          for (WorkItem *wi : it->getSecond())
            producers.insert(wi);
          continue; // don't walk through work-item ops
        }
        stack.push_back(def);
      }
    }

    if (producers.size() != 1)
      return pipelineLoop->emitWarning("[cv-pipelining] cannot absorb merger "
                                       "chain into a single work "
                                       "item: the yielded value depends on ")
             << producers.size()
             << " work-item producer(s); refusing to pipeline this loop";

    WorkItem *target = *producers.begin();
    for (Operation *m : chain) {
      target->ops.insert(m);
      opToWorkItemMap[m].push_back(target);
      LLVM_DEBUG(dbgs() << "[absorbMergerOps] absorbed into work item: ";
                 m->print(dbgs()); dbgs() << '\n');
    }
  }

  // Counter-advance absorption (normalize-matmul counter advanced directly in
  // the loop body). The `memref.store %inc` back to a counter alloca and the
  // `arith.addi` producing %inc have no SSA result and never reach scf.yield,
  // so the yield-chain walk above misses them and migrateOps would drop them,
  // leaving the post-loop load reading the initial 0. (The regioned-op case is
  // handled separately by preprocessCounterAllocas's vector-safe clone.)
  for (const auto &item : worklist) {
    SmallPtrSet<Value, 4> loadedCounters;
    for (Operation *op : item->ops)
      if (auto load = dyn_cast<memref::LoadOp>(op))
        if (auto a = load.getMemRef().getDefiningOp<memref::AllocaOp>())
          if (a->hasAttr(kNormalizeMatmulCounterAttr))
            loadedCounters.insert(load.getMemRef());

    for (Operation &op : *body) {
      auto store = dyn_cast<memref::StoreOp>(&op);
      if (!store || !loadedCounters.contains(store.getMemRef()) ||
          opToWorkItemMap.contains(&op))
        continue;
      if (Operation *inc = store.getValue().getDefiningOp())
        if (isa<arith::AddIOp>(inc) && !opToWorkItemMap.contains(inc)) {
          item->ops.insert(inc);
          opToWorkItemMap[inc].push_back(item.get());
          LLVM_DEBUG(dbgs() << "[absorbMergerOps] absorbed counter addi: ";
                     inc->print(dbgs()); dbgs() << '\n');
        }
      item->ops.insert(&op);
      opToWorkItemMap[&op].push_back(item.get());
      LLVM_DEBUG(dbgs() << "[absorbMergerOps] absorbed counter store: ";
                 op.print(dbgs()); dbgs() << '\n');
    }
  }

  // Absorb `llvm.intr.assume` assertions together with their condition producer
  // chain.
  for (Operation &op : *body) {
    if (!isa<LLVM::AssumeOp>(op) || opToWorkItemMap.contains(&op))
      continue;
    // Collect every op on the condition producer chain starting from the
    // assume op, plus the set of WorkItems that ultimately feed it.
    SetVector<Operation *> chain;
    SmallPtrSet<WorkItem *, 4> producers;
    SmallVector<Operation *> stack{&op};
    while (!stack.empty()) {
      Operation *cur = stack.pop_back_val();
      if (!chain.insert(cur))
        continue;
      for (Value operand : cur->getOperands()) {
        Operation *def = operand.getDefiningOp();
        if (!def || def->getBlock() != body)
          continue;
        auto it = opToWorkItemMap.find(def);
        if (it != opToWorkItemMap.end()) {
          for (WorkItem *wi : it->getSecond())
            producers.insert(wi);
          continue;
        }
        stack.push_back(def);
      }
    }

    if (producers.empty())
      continue;
    // Attach every op in the chain to all WorkItems that feed the assume.
    // A single index op may be shared by multiple WorkItems
    for (Operation *m : chain) {
      for (WorkItem *target : producers) {
        if (llvm::is_contained(opToWorkItemMap[m], target))
          continue;
        target->ops.insert(m);
        opToWorkItemMap[m].push_back(target);
      }
      if (!opToWorkItemMap.contains(m))
        continue;
      LLVM_DEBUG(dbgs() << "[absorbMergerOps] absorbed assume-chain op: ";
                 m->print(dbgs()); dbgs() << '\n');
    }
  }

  return success();
}

/// Walk the pipeline loop body and record which store-like ops (FixpipeOp,
/// StoreOp) are under an active atomic effect.
void CVPipelineImpl::collectAtomicEffects() {
  std::optional<AtomicEffect> current;
  for (Operation &op : *pipelineLoop.getBody()) {
    if (auto setAtomic = dyn_cast<SetAtomicOp>(&op)) {
      if (setAtomic.getKind() != AtomicKind::NONE)
        current = AtomicEffect{setAtomic.getKind(), setAtomic.getTypeAttr()};
      else
        current = std::nullopt;
      continue;
    }
    if (current && isa<FixpipeOp, StoreOp>(&op))
      atomicEffectMap[&op] = *current;
  }
  trailingAtomicEffect = current;
  LLVM_DEBUG({
    dbgs() << "[collectAtomicEffects] Ops under atomic effect:\n";
    for (auto &[op, effect] : atomicEffectMap) {
      dbgs() << "\t" << stringifyAtomicKind(effect.kind) << " ";
      if (effect.type)
        dbgs() << effect.type;
      dbgs() << ": ";
      op->dump();
    }
  });
}
LogicalResult CVPipelineImpl::collectWorkspaceAllocsForPreload() {
  workspaceAllocs.clear();
  if (worklist.empty())
    return success();

  unsigned preloadSlots = static_cast<unsigned>(worklist.size());

  for (Operation &op : pipelineLoop.getBody()->getOperations()) {
    if (auto mark = dyn_cast<annotation::MarkOp>(&op)) {
      if (auto alloc = traceAllocWorkspace(mark.getSrc())) {
        auto &info = workspaceAllocs[alloc];
        info.multibuffer = preloadSlots;
        info.marker = mark;
      }
      continue;
    }

    if (auto toTensor = dyn_cast<bufferization::ToTensorOp>(&op)) {
      auto alloc = traceAllocWorkspace(toTensor.getMemref());
      if (!alloc)
        continue;
      auto &info = workspaceAllocs[alloc];
      info.multibuffer = preloadSlots;
      info.toTensor = toTensor;
    }
  }

  SmallVector<AllocWorkspaceOp> incompleteAllocs;
  for (auto &[alloc, info] : workspaceAllocs) {
    if (!info.marker || !info.toTensor) {
      incompleteAllocs.push_back(alloc);
      continue;
    }
    if (!info.toTensor.getResult().hasOneUse())
      return info.toTensor->emitWarning(
          "[cv-pipelining] expected preload workspace tensor to have one use");
  }
  for (AllocWorkspaceOp alloc : incompleteAllocs)
    workspaceAllocs.erase(alloc);
  return success();
}

void CVPipelineImpl::expandWorkspace(OpBuilder &builder) {
  OpBuilder::InsertionGuard g(builder);
  builder.setInsertionPoint(pipelineLoop);
  for (auto &[alloc, info] : workspaceAllocs) {
    Location loc = alloc.getLoc();
    MemRefType origType = alloc.getType();
    ArrayRef<int64_t> origShape = origType.getShape();

    SmallVector<int64_t> newShape = {static_cast<int64_t>(info.multibuffer)};
    newShape.append(origShape.begin(), origShape.end());
    auto newType = MemRefType::get(newShape, origType.getElementType());
    auto newAlloc = builder.create<AllocWorkspaceOp>(
        loc, newType, alloc.getWorkspaceArg(), alloc.getDynamicSize(),
        alloc.getOffset());
    expandedWorkspaceOps.push_back(newAlloc.getOperation());

    expandedWorkspaceMap[alloc] = newAlloc;

    if (info.marker) {
      info.marker.getSrcMutable().set(newAlloc);
      info.marker->removeAttr(MultiBufferAttr::name);
      info.marker->setAttr(hivm::PreloadWorkspaceAttr::name,
                           builder.getUnitAttr());
    } else {
      auto markOp = builder.create<annotation::MarkOp>(loc, newAlloc);
      markOp->setAttr(hivm::CVPipelinedMultiBufferAttr::name,
                      UnitAttr::get(builder.getContext()));
      expandedWorkspaceOps.push_back(markOp.getOperation());
    }

    toErase.insert(alloc);
    toErase.insert(info.toTensor);
  }
}

/// Clone an address slice, keeping values outside the loop unchanged. Only
/// view operations and side-effect-free scalar calculations can be cloned.
static Value cloneGMAccess(Value value, scf::ForOp loop, OpBuilder &builder,
                           IRMapping &mapping, unsigned &remaining,
                           unsigned depth = 0) {
  if (Value mapped = mapping.lookupOrNull(value))
    return mapped;
  if (loop.isDefinedOutsideOfLoop(value))
    return value;
  Operation *op = value.getDefiningOp();
  if (!op || depth > 32 || !remaining || op->getNumRegions() ||
      !isMemoryEffectFree(op))
    return {};
  if (!value.getType().isIntOrIndex() &&
      !isa<memref::ReinterpretCastOp, memref::SubViewOp, memref::CastOp,
           memref::MemorySpaceCastOp>(op))
    return {};
  --remaining;
  for (Value operand : op->getOperands()) {
    Value cloned =
        cloneGMAccess(operand, loop, builder, mapping, remaining, depth + 1);
    if (!cloned)
      return {};
    mapping.map(operand, cloned);
  }
  builder.clone(*op, mapping);
  return mapping.lookup(value);
}

/// Check the GM pairs that may cross during skewing. Build future views in a
/// private block and let the alias utility compare the actual memref values.
static bool areGMAccessesIndependent(Value lhs, Value rhs, scf::ForOp loop,
                                     int64_t maxDistance,
                                     utils::HIVMAliasAnalysis &aliasAnalysis) {
  auto step = getConstantIntValue(loop.getStep());
  if (!step || *step <= 0 || loop->hasAttr("unsignedCmp"))
    return false;
  Value iv = loop.getInductionVar();
  // CV pipelining assumes signed GM address arithmetic never overflows,
  // including intermediate i32 offset calculations before casts to index.
  for (int64_t distance = 1; distance <= maxDistance; ++distance) {
    int64_t displacement;
    if (llvm::MulOverflow(*step, distance, displacement))
      return false;
    if (auto type = dyn_cast<IntegerType>(iv.getType());
        type && !llvm::isIntN(type.getWidth(), displacement))
      return false;
    Region scratch;
    OpBuilder builder(loop.getContext());
    builder.setInsertionPointToEnd(&scratch.emplaceBlock());
    auto shift = builder.create<arith::ConstantOp>(
        loop.getLoc(), builder.getIntegerAttr(iv.getType(), displacement));
    Value nextIV = builder.create<arith::AddIOp>(loop.getLoc(), iv, shift);
    IRMapping mapping;
    mapping.map(iv, nextIV);
    unsigned remaining = 256;
    Value futureA = cloneGMAccess(lhs, loop, builder, mapping, remaining);
    Value futureB = cloneGMAccess(rhs, loop, builder, mapping, remaining);
    // Only assumptions established before the loop can justify preloading.
    if (!futureA || !futureB ||
        !aliasAnalysis.alias(lhs, futureB, loop).isNo() ||
        !aliasAnalysis.alias(rhs, futureA, loop).isNo())
      return false;
  }
  return true;
}

LogicalResult CVPipelineImpl::markOutputs() {
  for (const auto &item : worklist) {
    for (Operation *op : item->ops) {
      auto dps = dyn_cast<DestinationStyleOpInterface>(op);
      if (dps && isa<StoreOp, FixpipeOp>(op) && dps.getNumDpsInits() == 1) {
        auto alloc = getAllocWorkspace(dps.getDpsInitOperand(0)->get());
        if (alloc && workspaceAllocs.contains(alloc)) {
          item->workspaceOutputs.push_back(op);
          continue;
        }
      }

      if (isa<tensor::EmptyOp>(op))
        continue;
      // With lazy loading (kernel-level switch, per-tensor compile hint,
      // or auto cross-core legality), skip to_tensor results backed by a
      // load-like writer (LoadOp or ND2NZOp) for local cross-stage
      // communication since the writer is cloned into each consuming work item
      // directly and therefore does not need a multi-buffered cross-stage
      // tensor.
      FailureOr<bool> shouldLazy = wlBuilder.shouldLazyLoadFor(op);
      if (failed(shouldLazy))
        return failure();
      bool isLazy = *shouldLazy;
      for (Value result : op->getResults()) {
        if (yieldedVals.contains(result)) {
          // Off-registry kernels keep the pre-0af4b240b behavior: lazy
          // results, including yields, are not recorded.
          if (!allowShapeHeuristics && isLazy)
            continue;
          unsigned opNumber = static_cast<unsigned>(std::distance(
              yieldedVals.begin(), llvm::find(yieldedVals, result)));
          item->yieldedOutputs.push_back(std::make_pair(result, opNumber));
          continue;
        }
        if (isLazy)
          continue;
        if (!isa<TensorType>(result.getType()))
          continue;

        for (Operation *usr : result.getUsers()) {
          // Only top-level ops in pipelineLoop's body are inserted into
          // opToWorkItemMap; a use nested inside an scf.for / scf.if (e.g.
          // a `tensor.extract` inside a parallel-loop scf.for) is invisible
          // if we check `usr` directly. Map it up to its top-level ancestor
          // within pipelineLoop, matching populateDependencies' convention.
          if (!pipelineLoop->isAncestor(usr))
            continue;
          Operation *usrTop = getContainedParent(pipelineLoop, usr);
          if (opToWorkItemMap.contains(usrTop) &&
              llvm::any_of(opToWorkItemMap[usrTop],
                           [op](const WorkItem *usrWI) {
                             return !usrWI->ops.contains(op);
                           })) {
            item->localOutputs.push_back(std::make_pair(result, nullptr));
            break;
          }
        }
      }
    }
  }

  // Preserve the existing function-argument alias groups, but retain every
  // access: remembering only the last writer can hide a conflicting store.
  // Iterate in work-item order so the same-iteration ordering check below
  // compares the original program order with the proposed stage order.
  struct GMAccess {
    Operation *op;
    Value view;
    WorkItem *item;
    bool writes;
  };
  llvm::MapVector<BlockArgument, SmallVector<GMAccess>> accesses;
  for (const auto &item : worklist) {
    for (Operation *op : item->ops) {
      op->walk([&](Operation *nested) {
        Value view;
        bool writes = false;
        if (auto load = dyn_cast<LoadOp>(nested))
          view = load.getSrc();
        else if (auto nd2nz = dyn_cast<ND2NZOp>(nested))
          view = nd2nz.getSrc();
        else if (auto store = dyn_cast<StoreOp>(nested)) {
          view = store.getDst();
          writes = true;
        } else if (auto fixpipe = dyn_cast<FixpipeOp>(nested)) {
          view = fixpipe.getDst();
          writes = true;
        } else {
          return;
        }
        if (BlockArgument arg = traceToFuncArg(view))
          accesses[arg].push_back({nested, view, item.get(), writes});
      });
    }
  }
  utils::HIVMAliasAnalysis aliasAnalysis(
      pipelineLoop->getParentOfType<func::FuncOp>());
  for (auto &entry : accesses) {
    const auto &group = entry.second;
    // Only analyze buffers read and written by different work items.
    bool hasCrossItemReadWrite = false;
    for (const GMAccess &writer : group) {
      if (!writer.writes)
        continue;
      for (const GMAccess &reader : group) {
        if (reader.writes || reader.item == writer.item)
          continue;
        hasCrossItemReadWrite = true;
        break;
      }
      if (hasCrossItemReadWrite)
        break;
    }
    if (!hasCrossItemReadWrite)
      continue;
    for (unsigned i = 0; i < group.size(); ++i) {
      for (unsigned j = i + 1; j < group.size(); ++j) {
        const GMAccess &a = group[i], &b = group[j];
        if (a.item == b.item || (!a.writes && !b.writes))
          continue;
        if (pipelineMode != CVPipelineMode::Skew && a.writes && b.writes)
          continue;
        Operation *aTop = getContainedParent(pipelineLoop, a.op);
        Operation *bTop = getContainedParent(pipelineLoop, b.op);
        // Cross-iteration independence alone cannot justify reversing a RAW,
        // WAR or WAW dependence within an iteration. Region-internal ordering
        // and repeated copies of the same access remain conservative.
        // The hasLoopCarriedDep clause guards the one case where block order
        // stops implying preload order: a stage pinned to preload 0 followed
        // by a stage with a higher preload, which would execute the same
        // iteration first. Under the SMS scheduler the DAG builder rejects
        // loop-carried recurrences outright, and SMS assigns preload numbers
        // non-increasing in block order, so the clause degenerates to the
        // block-order test there.
        bool preservesOrder =
            aTop != bTop && aTop->isBeforeInBlock(bTop) &&
            (!a.item->hasLoopCarriedDep || b.item->hasLoopCarriedDep);
        // The largest preload depth assigned by
        // createNewLoopsForPreloadWithScopes is at most worklist.size().
        // Checking both directions through that distance conservatively
        // covers every access pair whose relative order can change.
        if (pipelineMode == CVPipelineMode::Skew && preservesOrder &&
            areGMAccessesIndependent(a.view, b.view, pipelineLoop,
                                     worklist.size(), aliasAnalysis))
          continue;
        // Keep the existing diagnostic anchored at the read when possible.
        LLVM_DEBUG(dbgs() << "[cv-pipelining] cannot prove GM independence: "
                          << *a.op << "\n  versus " << *b.op << '\n');
        Operation *diagnosticOp = a.writes ? b.op : a.op;
        diagnosticOp->emitWarning(
            "[cv-pipelining] using GM as intermediate buffer is unsupported");
        return failure();
      }
    }
  }
  return success();
}

LogicalResult CVPipelineImpl::checkWorkItemDependencies() {
  // Values migrateOps forwards across work items via the new loops'
  // iter_args / results: every work item's local and yielded outputs.
  DenseSet<Value> trackedOutputs;
  for (const auto &item : worklist) {
    for (auto &out : item->localOutputs)
      trackedOutputs.insert(out.first);
    for (auto &out : item->yieldedOutputs)
      trackedOutputs.insert(out.first);
    for (Operation *workspaceOutput : item->workspaceOutputs)
      for (Value result : workspaceOutput->getResults())
        trackedOutputs.insert(result);
  }

  // migrateOps clones each work item's ops into its own per-core loop. An
  // operand is resolvable in that clone only if it is produced inside the same
  // work item (cloned alongside) or forwarded as a tracked output. Anything
  // else leaves the clone referencing the original op, which crashes once the
  // pipeline loop is erased.
  for (const auto &item : worklist) {
    auto isResolvable = [this, &trackedOutputs, &item](Value v,
                                                       Operation *clonedRoot) {
      Operation *def = v.getDefiningOp();
      if (!def || !pipelineLoop->isAncestor(def))
        return true; // block arg, or defined outside the loop
      if (clonedRoot->isAncestor(def))
        return true; // nested in the op subtree cloned with it
      if (trackedOutputs.contains(v))
        return true; // forwarded through new loop iter_args/results
      return item->ops.contains(getContainedParent(pipelineLoop, def));
    };

    for (Operation *top : item->ops) {
      WalkResult res = top->walk([&isResolvable, top](Operation *op) {
        for (Value operand : op->getOperands())
          if (!isResolvable(operand, top))
            return WalkResult::interrupt();
        return WalkResult::advance();
      });
      if (res.wasInterrupted())
        return pipelineLoop->emitWarning(
            "[cv-pipelining] cannot pipeline loop: a value crosses work items "
            "without being a tracked output (e.g. a reduction feeding a scalar "
            "scale replicated onto both cores); skipping pipelining");
    }
  }

  DenseMap<unsigned, const WorkItem *> producerByIterArg;
  for (const auto &item : worklist) {
    for (auto &yielded : item->yieldedOutputs)
      producerByIterArg[yielded.second] = item.get();
    for (Operation *output : item->workspaceOutputs) {
      for (Value result : output->getResults()) {
        if (yieldedVals.contains(result)) {
          unsigned opNumber = static_cast<unsigned>(std::distance(
              yieldedVals.begin(), llvm::find(yieldedVals, result)));
          producerByIterArg[opNumber] = item.get();
        }
      }
    }
  }

  // Collect the cross-core consuming ops of an iter_arg, paired with the
  // WorkItem they run on. An op mapped in opToWorkItemMap is the consuming work
  // item; an unmapped glue op (view / cast / index math) is followed to its own
  // users.
  auto consumerUses = [this](BlockArgument iterArg) {
    SmallVector<std::pair<const WorkItem *, Operation *>> uses;
    DenseSet<Operation *> visited;
    SmallVector<Operation *> stack(iterArg.getUsers().begin(),
                                   iterArg.getUsers().end());
    while (!stack.empty()) {
      Operation *top = getContainedParent(pipelineLoop, stack.pop_back_val());
      if (!top || isa<scf::YieldOp>(top) || !visited.insert(top).second)
        continue;
      auto it = opToWorkItemMap.find(top);
      if (it != opToWorkItemMap.end()) {
        for (const WorkItem *wi : it->second)
          uses.push_back({wi, top});
        continue;
      }
      for (Operation *next : top->getUsers())
        stack.push_back(next);
    }
    return uses;
  };

  ArrayRef<BlockArgument> iterArgs = pipelineLoop.getRegionIterArgs();
  ValueRange yieldedValues = pipelineLoop.getYieldedValues();
  for (unsigned pos = 0, e = iterArgs.size(); pos < e; ++pos) {
    BlockArgument iterArg = iterArgs[pos];
    if (!isa<TensorType>(iterArg.getType()))
      continue;
    auto prodIt = producerByIterArg.find(pos);
    if (prodIt == producerByIterArg.end())
      continue;
    const WorkItem *producerItem = prodIt->second;

    for (auto [consumerItem, consumerOp] : consumerUses(iterArg)) {
      if (consumerItem != producerItem) {
        // A cross-work-item carry can overlap iterations only when its
        // producer and consumer share stage zero and an independent stage
        // remains. Otherwise registered skew loops retain their scopes with
        // every item at stage zero. Unroll and off-registry behavior stay
        // unchanged.
        bool sameStage =
            consumerItem->hasLoopCarriedDep && producerItem->hasLoopCarriedDep;
        bool hasAnyIndependentItem =
            llvm::any_of(worklist, [](const auto &item) {
              return !item->hasLoopCarriedDep;
            });
        if (!allowShapeHeuristics || !sameStage || !hasAnyIndependentItem ||
            pipelineMode == CVPipelineMode::Unroll) {
          if (allowShapeHeuristics && pipelineMode == CVPipelineMode::Skew) {
            pinAllPreloadNumToZero = true;
            continue;
          }
          InFlightDiagnostic diag =
              pipelineLoop->emitWarning()
              << "[cv-pipelining] cannot pipeline loop: loop-carried tensor "
                 "iter_arg #"
              << pos
              << " is produced by one work item but consumed by another "
                 "work item across the iteration boundary; skipping pipelining";
          if (Operation *producerOp = yieldedValues[pos].getDefiningOp())
            diag.attachNote(producerOp->getLoc())
                << "loop-carried value produced here";
          diag.attachNote(consumerOp->getLoc())
              << "and consumed here by another work item in the next iteration";
          return diag;
        }
      }
    }
  }
  return success();
}

Value CVPipelineImpl::createToTensor(OpBuilder &builder, Location loc,
                                     Value src) {
  auto memref = dyn_cast<MemRefType>(src.getType());
  if (!memref) {
    pipelineLoop->emitWarning("[cv-pipelining] expected MemRefType source");
    return nullptr;
  }
  return builder.create<bufferization::ToTensorOp>(loc, src, /*restrict*/ true,
                                                   /*writable*/ true);
}

FailureOr<Value>
CVPipelineImpl::rematerializeTCBOutputView(Value output, Value storage,
                                           IRMapping &scopeMap) {
  auto toTensor = output.getDefiningOp<bufferization::ToTensorOp>();
  if (!toTensor) {
    auto dps = dyn_cast_if_present<DestinationStyleOpInterface>(
        output.getDefiningOp());
    if (dps && dps.getNumDpsInits() == 1) {
      Value init = dps.getDpsInitOperand(0)->get();
      toTensor = init.getDefiningOp<bufferization::ToTensorOp>();
    }
  }
  if (!toTensor) {
    pipelineLoop->emitWarning(
        "[cv-pipelining] expected viewed TCB output to have a to_tensor "
        "destination");
    return failure();
  }

  SmallVector<Operation *> aliasOps;
  Value current = toTensor.getMemref();
  while (current != storage) {
    Operation *defining = current.getDefiningOp();
    if (!defining || defining->getNumResults() != 1 ||
        defining->getResult(0) != current ||
        !isa<CastOpInterface, ViewLikeOpInterface>(defining)) {
      pipelineLoop->emitWarning(
          "[cv-pipelining] unsupported alias chain for viewed TCB output");
      return failure();
    }
    aliasOps.push_back(defining);
    current = defining->getOperand(0);
  }

  IRMapping aliasMap(scopeMap);
  // A producer-local offset or size may still map into the producer scope.
  // Rebuild its scalar expression in this scope, just like the view itself.
  std::function<LogicalResult(Value)> remapScalar = [&](Value value) {
    if (!value.getType().isIntOrIndex())
      return failure();
    if (!pipelineLoop->isAncestor(value.getParentBlock()->getParentOp()))
      return success();
    if (isa<BlockArgument>(value))
      return success(value.getParentBlock() == pipelineLoop.getBody());
    Value mapped = aliasMap.lookupOrDefault(value);
    if (mapped.getParentBlock() == builder.getInsertionBlock())
      return success();
    Operation *def = value.getDefiningOp();
    if (def->getBlock() != pipelineLoop.getBody() ||
        def->getNumRegions() != 0 || !isMemoryEffectFree(def) ||
        !llvm::all_of(def->getResultTypes(),
                      [](Type type) { return type.isIntOrIndex(); }))
      return failure();
    for (Value operand : def->getOperands())
      if (failed(remapScalar(operand)))
        return failure();
    builder.clone(*def, aliasMap);
    return success();
  };
  for (Operation *alias : llvm::reverse(aliasOps)) {
    for (Value operand : alias->getOperands().drop_front()) {
      if (failed(remapScalar(operand))) {
        pipelineLoop->emitWarning("[cv-pipelining] unsupported scalar "
                                  "dependency of viewed TCB output");
        return failure();
      }
    }
    builder.clone(*alias, aliasMap);
  }

  Value logicalMemref = aliasMap.lookupOrDefault(toTensor.getMemref());
  Value rematerialized =
      createToTensor(builder, output.getLoc(), logicalMemref);
  if (!rematerialized || rematerialized.getType() != output.getType()) {
    pipelineLoop->emitWarning(
        "[cv-pipelining] failed to recover viewed TCB output type");
    return failure();
  }
  return rematerialized;
}

LogicalResult CVPipelineImpl::expandOutputInits(WorkItem *item) {
  OpBuilder::InsertionGuard g(builder);
  builder.setInsertionPointToStart(newLoop.getBody());
  for (auto &[output, expanded] : item->localOutputs) {
    Operation *defining = output.getDefiningOp();
    if (!defining)
      return pipelineLoop->emitWarning(
          "[cv-pipelining] expected work item output to be result of op");
    Location loc = defining->getLoc();
    SmallVector<int64_t> newShape({numMultibuffer});
    bufferization::ToTensorOp toTensor = nullptr;
    if (auto dps = dyn_cast<DestinationStyleOpInterface>(defining)) {
      if (dps.getNumDpsInits() != 1)
        return dps->emitWarning(
            "[cv-pipelining] expected dps op with exactly one init");
      Value init = dps.getDpsInitOperand(0)->get();
      defining = init.getDefiningOp();
      if (!defining)
        return dps->emitWarning(
            "[cv-pipelining] expected dps init to be result of op");
      // All DMA ops should have the CopyOpInterface, and they can't be simply
      // inserted into an empty tensor due to addrspace handling
      if (isa<tensor::EmptyOp>(defining) ||
          !isa<CopyOpInterface>(dps.getOperation())) {
        auto origTy = dyn_cast<TensorType>(init.getType());
        if (!origTy)
          return defining->emitWarning(
              "[cv-pipelining] expected output to be tensor type");
        auto shapeArr = origTy.getShape();
        newShape.append(shapeArr.begin(), shapeArr.end());
        auto newType = RankedTensorType::get(newShape, origTy.getElementType());
        expanded = builder.create<tensor::EmptyOp>(loc, newType, ValueRange());
        continue;
      }
    }
    // scf.for yielding a tensor accumulated from a `tensor.empty` iter_init.
    // This is the cross-stage output shape for the scalar-gather loop
    // recognized by `isExtractedScalarGather` in WorklistBuilder.cpp.
    // Without this case, expandOutputInits would fall through to the
    // toTensor+alloc branch (since the defining op is neither a DPS op nor
    // a `bufferization.to_tensor`) and bail with "expected to_tensor for
    // non-tensor-empty output", taking the whole pipelining round down with
    // it. Treat the iter_init like a DPS init and expand the underlying
    // tensor.empty to multibuffer shape.
    if (auto forOp = dyn_cast<scf::ForOp>(defining)) {
      auto outRes = dyn_cast<OpResult>(output);
      if (!outRes)
        return forOp->emitWarning(
            "[cv-pipelining] expected scf.for output to be an OpResult");
      unsigned resultIdx = outRes.getResultNumber();
      if (resultIdx >= forOp.getNumRegionIterArgs())
        return forOp->emitWarning(
            "[cv-pipelining] scf.for output index out of range");
      Value init = forOp.getInits()[resultIdx];
      Operation *initOp = init.getDefiningOp();
      if (isa_and_nonnull<tensor::EmptyOp>(initOp)) {
        auto origTy = dyn_cast<TensorType>(init.getType());
        if (!origTy)
          return initOp->emitWarning(
              "[cv-pipelining] expected scf.for init to be tensor type");
        auto shapeArr = origTy.getShape();
        newShape.append(shapeArr.begin(), shapeArr.end());
        auto newType = RankedTensorType::get(newShape, origTy.getElementType());
        expanded = builder.create<tensor::EmptyOp>(loc, newType, ValueRange());
        continue;
      }
    }
    // Scalar workspace stores (`hivm.hir.store` writing back to an
    // `alloc_workspace`-backed scalar tensor) surface the alloc_workspace's
    // memref result as the cross-stage value rather than the writer's tensor
    // result. Route through the to_tensor that wraps the alloc so the rest
    // of the flow sees a tensor-typed output it can expand uniformly.
    if (auto wsAlloc =
            dyn_cast<bishengir::memref_ext::AllocWorkspaceOp>(defining)) {
      for (Operation *u : wsAlloc->getUsers()) {
        if (auto tt = dyn_cast<bufferization::ToTensorOp>(u)) {
          toTensor = tt;
          defining = tt;
          break;
        }
      }
    }
    if (!toTensor)
      toTensor = dyn_cast<bufferization::ToTensorOp>(defining);
    if (!toTensor)
      return defining->emitWarning(
          "[cv-pipelining] expected to_tensor for non-tensor-empty output");
    // Find the alloc — either a plain `memref.alloc` or a workspace alloc
    // (`memref_ext.alloc_workspace`). Workspace allocs carve a slice out of
    // a function-arg workspace and are expanded the same way: we add a
    // leading multibuffer dim and preserve the workspace arg / dynamic-size /
    // offset operands so PlanMemory can re-place the enlarged region.
    Operation *allocOp = traceAllocLike(toTensor.getMemref());
    if (!allocOp)
      return toTensor->emitWarning(
          "[cv-pipelining] expected alloc from toTensor");
    auto origTy = cast<MemRefType>(allocOp->getResult(0).getType());
    if (!origTy.hasStaticShape())
      return allocOp->emitWarning(
          "[cv-pipelining] expected temporary buffer to be static");
    newShape.append(origTy.getShape().begin(), origTy.getShape().end());
    auto memspace = origTy.getMemorySpace();
    auto newType = MemRefType::get(newShape, origTy.getElementType(),
                                   MemRefLayoutAttrInterface(), memspace);
    Value expandedResult;
    if (auto plainAlloc = dyn_cast<memref::AllocOp>(allocOp)) {
      expandedResult =
          builder
              .create<memref::AllocOp>(loc, newType, ValueRange(),
                                       plainAlloc.getAlignmentAttr())
              .getResult();
    } else {
      auto wsAlloc = cast<bishengir::memref_ext::AllocWorkspaceOp>(allocOp);
      expandedResult = builder
                           .create<bishengir::memref_ext::AllocWorkspaceOp>(
                               loc, newType, wsAlloc.getWorkspaceArg(),
                               wsAlloc.getDynamicSize(), wsAlloc.getOffset())
                           .getResult();
    }
    // Mark the expanded alloc with an `annotation.mark` carrying
    // `hivm.cv_pipelined_multi_buffer` so downstream passes (notably
    // the ND2NZOp aggregated-decompose pad/vbrc path) know this
    // storage is sliced into per-stage slots — any pre-init must
    // target only the current slot, never the whole alloc.
    auto markOp = builder.create<annotation::MarkOp>(loc, expandedResult);
    markOp->setAttr(hivm::CVPipelinedMultiBufferAttr::name,
                    UnitAttr::get(builder.getContext()));
    expanded = expandedResult;
  }
  return success();
}

LogicalResult CVPipelineImpl::expandOutputInitsForPreload(WorkItem *item) {
  OpBuilder::InsertionGuard g(builder);
  for (auto &[output, expanded] : item->localOutputs) {
    Operation *defining = output.getDefiningOp();
    if (!defining)
      return pipelineLoop->emitWarning(
          "[cv-pipelining] expected work item output to be "
          "result of op");
    Location loc = defining->getLoc();
    bufferization::ToTensorOp toTensor = nullptr;
    if (auto dps = dyn_cast<DestinationStyleOpInterface>(defining)) {
      if (dps.getNumDpsInits() != 1)
        return dps->emitWarning(
            "[cv-pipelining] expected dps op with exactly one "
            "init");
      Value init = dps.getDpsInitOperand(0)->get();
      defining = init.getDefiningOp();
      if (!defining)
        return dps->emitWarning(
            "[cv-pipelining] expected dps init to be result of "
            "op");
      if (isa<tensor::EmptyOp>(defining)) {
        continue;
      }
    }
    toTensor = dyn_cast<bufferization::ToTensorOp>(defining);
    if (!toTensor)
      return defining->emitWarning("[cv-pipelining] expected to_tensor for "
                                   "non-tensor-empty output");
    auto alloc = traceAlloc(toTensor.getMemref());
    if (!alloc)
      return toTensor->emitWarning(
          "[cv-pipelining] expected alloc from toTensor");
    auto origTy = alloc.getMemref().getType();
    if (!origTy.hasStaticShape())
      return alloc->emitWarning(
          "[cv-pipelining] expected temporary buffer to be "
          "static");
    auto memspace = origTy.getMemorySpace();
    auto newType = MemRefType::get(origTy.getShape(), origTy.getElementType(),
                                   MemRefLayoutAttrInterface(), memspace);
    // Refresh the insertion point for every replacement. The previous
    // iteration may have erased the operation that was at the start of the
    // block, invalidating the builder's stored iterator.
    builder.setInsertionPointToStart(pipelineLoop.getBody());
    expanded = builder.create<memref::AllocOp>(loc, newType, ValueRange(),
                                               alloc.getAlignmentAttr());
    alloc.replaceAllUsesWith(expanded);
    LLVM_DEBUG(dbgs() << "[Preload expand localOutputs] alloc: "; alloc.dump());
    LLVM_DEBUG(dbgs() << "[Preload expand localOutputs] expanded: ";
               expanded.dump());
    item->ops.remove(alloc.getOperation());
    alloc->erase();
  }
  return success();
}

/// Create the unrolled newLoop to replace the original pipelineLoop, as well as
/// a jam loop for each work item
LogicalResult CVPipelineImpl::createNewLoops() {
  builder.setInsertionPoint(pipelineLoop);
  Value lb = pipelineLoop.getLowerBound();
  Value ub = pipelineLoop.getUpperBound();
  Value originStep = pipelineLoop.getStep();
  Location loc = pipelineLoop->getLoc();
  Type origTy = originStep.getType();
  Value unrollVal = builder.create<arith::ConstantOp>(
      loc, origTy, builder.getIntegerAttr(origTy, numMultibuffer));
  Value newStep = builder.create<arith::MulIOp>(loc, originStep, unrollVal);
  Value c1 = builder.create<arith::ConstantIndexOp>(loc, 1);
  Value c0 = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value pipelineIters =
      builder.create<arith::ConstantIndexOp>(loc, numMultibuffer);
  newLoop =
      builder.create<scf::ForOp>(loc, lb, ub, newStep, pipelineLoop.getInits());
  newLoop->setAttr(hivm::CVPipelinedLoopAttr::name, builder.getUnitAttr());
  // TODO: Temporary transition measure so PipelineV2 ignores loops already
  // pipelined by legacy CVPipelining.
  newLoop->setAttr(hivm::LegacyCVPipelineAttr::name, builder.getUnitAttr());
  newLoop->setAttr(hivm::kCVUnrolledLoopName, builder.getUnitAttr());
  if (newLoop->getNumResults() == 0)
    newLoop.getBody()->getTerminator()->erase();

  globalIRMap.map(pipelineLoop.getRegionIterArgs(),
                  newLoop.getRegionIterArgs());

  // Common values needed to create inner loops
  builder.setInsertionPointToStart(newLoop.getBody());
  IndexType indexTy = builder.getIndexType();
  Value iv = newLoop.getInductionVar();
  Value origIV = pipelineLoop.getInductionVar();
  if (!ub.getType().isIndex()) {
    ub = builder.create<arith::IndexCastOp>(loc, indexTy, ub);
    iv = builder.create<arith::IndexCastOp>(loc, indexTy, iv);
    originStep = builder.create<arith::IndexCastOp>(loc, indexTy, originStep);
  }
  AffineExpr d0, d1, s0, s1;
  MLIRContext *ctx = builder.getContext();
  bindDims(ctx, d0, d1);
  bindSymbols(ctx, s0, s1);
  // Affine map for reconstructing IV, innerIV * originalStep + outerIV
  auto ivMap = AffineMap::get(1, 2, d0 * s0 + s1, ctx);
  // d0: ub, d1: iv, d2: oldStep
  AffineExpr cappedUBExpr = (d0 - d1).ceilDiv(s0);
  Value cappedUB = builder.create<affine::AffineApplyOp>(
      loc, cappedUBExpr, ValueRange({ub, iv, originStep}));
  Value actualUB = builder.create<arith::MinUIOp>(loc, cappedUB, pipelineIters);

  for (auto &item : worklist) {
    // Reset insertion point after we're done with this item
    OpBuilder::InsertionGuard g(builder);
    if (failed(expandOutputInits(item.get())))
      return failure();

    // Create iter arg inits in order: yieldOutputs followed by localOutputs
    SmallVector<Value> inits;
    for (auto [output, opNumber] : item->yieldedOutputs) {
      BlockArgument iterArg = newLoop.getRegionIterArg(opNumber);
      inits.push_back(iterArg);
    }
    for (auto expandedOutputPair : item->localOutputs) {
      Value expandedInit = expandedOutputPair.second;
      if (expandedInit != nullptr && isa<TensorType>(expandedInit.getType()))
        inits.push_back(expandedInit);
    }

    // Actually create the work item loop
    item->forOp = builder.create<scf::ForOp>(loc, c0, actualUB, c1, inits);
    item->forOp->setAttrs(
        {NamedAttribute(builder.getStringAttr(kPipelinedLoopCoreTypeAttrName),
                        TCoreTypeAttr::get(ctx, item->core)),
         NamedAttribute(builder.getStringAttr(kMultibufferUnrollAttrName),
                        builder.getI32IntegerAttr(numMultibuffer))});
    builder.setInsertionPointToStart(item->forOp.getBody());
    Value workItemIV = item->forOp.getInductionVar();
    item->reconstructedIV = builder.create<affine::AffineApplyOp>(
        loc, ivMap, ValueRange{workItemIV, originStep, iv});

    // Remap yield results
    unsigned numResult = 0;
    for (auto [output, opNumber] : item->yieldedOutputs) {
      globalIRMap.map(pipelineLoop.getYieldedValues()[opNumber],
                      item->forOp->getResult(numResult++));
    }

    item->irMap = globalIRMap;
    // Remap the induction variables
    if (origIV.getType() != indexTy) {
      Value ivCast = builder.create<arith::IndexCastOp>(loc, origIV.getType(),
                                                        item->reconstructedIV);
      item->irMap.map(origIV, ivCast);
    } else
      item->irMap.map(origIV, item->reconstructedIV);

    // Remap the yield results within the work item
    unsigned yieldArg = 0;
    for (auto [output, opNumber] : item->yieldedOutputs) {
      item->irMap.map(pipelineLoop.getRegionIterArg(opNumber),
                      item->forOp.getRegionIterArg(yieldArg++));
    }

    // If inits are empty, the default builder creates a yield by default, we
    // don't want that right now so we remove it
    if (inits.empty())
      item->forOp.getBody()->getTerminator()->erase();
  }
  return success();
}

FailureOr<Value> CVPipelineImpl::updateMaskingSubview(OpBuilder &builder,
                                                      Location loc,
                                                      Value expanded,
                                                      OpOperand *initOperand,
                                                      Value iv) const {
  auto subview =
      dyn_cast<memref::SubViewOp>(initOperand->get().getDefiningOp());
  if (!subview)
    return Value(nullptr);
  if (!isa<memref::AllocOp>(subview.getSource().getDefiningOp())) {
    subview->emitWarning("[cv-pipelining] expected subview to be from alloc");
    return failure();
  }
  SmallVector<OpFoldResult> offsets, sizes, strides;
  Attribute cst1Attr = builder.getI64IntegerAttr(1);
  if (!iv.getType().isIndex())
    iv = builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), iv);
  offsets.push_back(iv);
  offsets.append(subview.getMixedOffsets());
  sizes.push_back(cst1Attr);
  sizes.append(subview.getMixedSizes());
  strides.push_back(cst1Attr);
  strides.append(subview.getMixedStrides());
  int64_t offset;
  auto targetTy = cast<MemRefType>(initOperand->get().getType());
  SmallVector<int64_t> layoutStrides;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  if (getStridesAndOffset(targetTy, layoutStrides, offset).failed()) {
#else
  if (targetTy.getStridesAndOffset(layoutStrides, offset).failed()) {
#endif
    subview->emitWarning("[cv-pipelining] unexpected memref layout");
    return failure();
  }
  auto layout = StridedLayoutAttr::get(builder.getContext(),
                                       ShapedType::kDynamic, layoutStrides);
  auto finalTy = MemRefType::Builder(targetTy).setLayout(layout);
  auto newSubView = builder.create<memref::SubViewOp>(loc, finalTy, expanded,
                                                      offsets, sizes, strides);
  subview->replaceAllUsesWith(newSubView);
  return Value(newSubView);
}

LogicalResult CVPipelineImpl::migrateOps() {
  DenseSet<Operation *> toEraseMarkOp;
  for (Operation &op : pipelineLoop.getBody()->getOperations()) {
    auto it = opToWorkItemMap.find(&op);
    if (it == opToWorkItemMap.end()) {
      LLVM_DEBUG(dbgs() << "[cv-pipelining] Skipping: "; op.dump());
      continue;
    }
    for (WorkItem *target : it->getSecond()) {
      builder.setInsertionPointToEnd(target->forOp.getBody());
      auto atomicIt = atomicEffectMap.find(&op);
      if (atomicIt != atomicEffectMap.end()) {
        auto &effect = atomicIt->getSecond();
        builder.create<SetAtomicOp>(op.getLoc(), effect.kind, effect.type);
      }
      builder.clone(op, target->irMap);
      if (atomicIt != atomicEffectMap.end()) {
        builder.create<SetAtomicOp>(op.getLoc(), AtomicKind::NONE,
                                    atomicIt->getSecond().type);
      }
    }
  }
  LLVM_DEBUG(dbgs() << "\n\n[migrateOps] After cloning:\n";
             newLoop->getParentOfType<func::FuncOp>()->dump());

  SmallVector<Value> yieldVals;
  for (auto &item : worklist) {
    for (auto [orig, argNo] : item->yieldedOutputs) {
      Value newVal = item->irMap.lookup(orig);
      yieldVals.push_back(newVal);
    }

    // Replace workspace stores in c220
    processWorkspaceOutputs(builder, item.get(), expandedWorkspaceMap,
                            item->irMap, globalIRMap, yieldedVals);

    auto *argIt =
        item->forOp.getRegionIterArgs().begin() + item->yieldedOutputs.size();
    auto resIt = item->forOp.getResults().begin() + item->yieldedOutputs.size();
    Value iv = item->forOp.getInductionVar();
    for (auto [orig, expanded] : item->localOutputs) {
      Operation *defining = orig.getDefiningOp();
      LLVM_DEBUG(dbgs() << "orig: " << orig << "\n\texpanded: " << expanded
                        << '\n');
      if (auto toTensor =
              dyn_cast_if_present<bufferization::ToTensorOp>(defining)) {
        // Set `defining` to the op that writes to the tensor i.e. the actual
        // defining op for the tensor
        auto it = this->outputMemrefMap.find(toTensor);
        if (it == this->outputMemrefMap.end()) {
          LLVM_DEBUG(dbgs() << "[cv-pipelining] localOutput to_tensor has no "
                               "tracked writer (outputMemrefMap miss): ";
                     toTensor->dump());
          return failure();
        }
        defining = it->second;
      }
      defining = item->irMap.lookup(defining);

      // Migration counterpart of the scf.for case in expandOutputInits:
      // when the workitem's cross-stage output is a tensor yielded by an
      // scf.for over a `tensor.empty` iter_init, the loop has no DPS
      // interface to bind to and the existing `dyn_cast<DPS>` would fail.
      // Treat the iter_init operand like a DPS init: rewire it to an
      // extract_slice of the pipelined loop's iter_arg, then insert_slice
      // the cloned loop's result back at yield. Outside-loop users get
      // per-stage extract_slices, mirroring the post-dispatch logic below.
      if (auto clonedFor = dyn_cast<scf::ForOp>(defining)) {
        auto origRes = dyn_cast<OpResult>(orig);
        if (!origRes)
          return clonedFor->emitWarning(
              "[cv-pipelining] expected scf.for output to be an OpResult");
        unsigned resultIdx = origRes.getResultNumber();
        if (resultIdx >= clonedFor.getNumRegionIterArgs())
          return clonedFor->emitWarning(
              "[cv-pipelining] scf.for output index out of range");
        builder.setInsertionPoint(clonedFor);
        Location loc = clonedFor->getLoc();
        Value newResult = *resIt;
        Value extracted =
            createExtractSlice(builder, loc, *argIt, orig.getType(), iv);
        OpOperand &initOperand = clonedFor.getInitsMutable()[resultIdx];
        initOperand.set(extracted);
        // Also retype the matching iter_arg so the body uses the slice type.
        clonedFor.getRegionIterArg(resultIdx).setType(extracted.getType());
        Value newOutput = clonedFor->getResult(resultIdx);
        newOutput.setType(extracted.getType());
        builder.setInsertionPointAfterValue(newOutput);
        Value yieldVal = createInsertSlice(builder, loc, newOutput, *argIt, iv);
        orig.replaceUsesWithIf(newOutput, [&](OpOperand &use) {
          return item->forOp->isAncestor(use.getOwner());
        });
        resIt++;
        argIt++;
        yieldVals.push_back(yieldVal);
        // Update outside users (mirrors the post-dispatch logic below).
        SmallVector<OpOperand *> toReplaceFor;
        for (OpOperand &use : orig.getUses()) {
          Operation *owner = use.getOwner();
          if (pipelineLoop->isAncestor(owner) || item->forOp->isAncestor(owner))
            continue;
          toReplaceFor.push_back(&use);
        }
        for (OpOperand *use : toReplaceFor) {
          Operation *owner = use->getOwner();
          Operation *ownerLoop = getContainedParent(newLoop, owner);
          Value userIV = cast<scf::ForOp>(ownerLoop).getInductionVar();
          builder.setInsertionPoint(owner);
          Value perStage = createExtractSlice(builder, loc, newResult,
                                              orig.getType(), userIV);
          use->set(perStage);
        }
        continue;
      }

      auto dps = dyn_cast_if_present<DestinationStyleOpInterface>(defining);
      if (!dps)
        return pipelineLoop->emitWarning(
            "[cv-pipelining] expected destination passing style op for output");
      builder.setInsertionPoint(dps);
      Location loc = dps->getLoc();

      if (dps.getNumDpsInits() != 1)
        return dps->emitWarning(
            "[cv-pipelining] expected dps op with exactly one init");
      OpOperand *initOperand = dps.getDpsInitOperand(0);
      Value newResult = *resIt;
      // Dispatch on `expanded`'s type, not on the DPS init's static type.
      // `expandOutputInits` chose `tensor.empty` vs `memref.alloc` based on
      // whether the init was a real `tensor.empty` or a `to_tensor` of an
      // alloc — so a tensor-typed init backed by a `to_tensor` (e.g. the
      // cross-core `hivm.hir.copy` writing into a pre-allocated L1 buffer)
      // gets a `memref.alloc` for `expanded` and must take the memref path
      // here. Driving off `initOperand->get().getType()` would mis-route those
      // to the tensor path and crash in `createExtractSlice` on a memref
      // iter_arg.
      if (isa<TensorType>(expanded.getType())) {
        Value init = initOperand->get();
        if (isFreshOutputInit(init)) {
          Value extracted =
              createExtractSlice(builder, loc, *argIt, orig.getType(), iv);
          initOperand->set(extracted);
        }
        Value newOutput = dps->getResult(0);
        builder.setInsertionPointAfterValue(newOutput);
        Value yieldVal = createInsertSlice(builder, loc, newOutput, *argIt, iv);
        orig.replaceUsesWithIf(newOutput, [&](OpOperand &use) {
          return item->forOp->isAncestor(use.getOwner());
        });
        resIt++;
        argIt++;
        yieldVals.push_back(yieldVal);
      } else if (auto targetTy = dyn_cast<MemRefType>(expanded.getType())) {
        // Find the inner `bufferization.to_tensor` that wraps the alloc-backed
        // buffer. Two shapes:
        //   - fixpipe-output flow: `orig` itself is the to_tensor (the DPS
        //     init is a plain memref alloc), so look up `orig` in irMap.
        //   - cross-core copy flow: `orig` is the DPS op's tensor result and
        //     the to_tensor is the DPS init operand itself.
        // The cloned init's defining op IS the cloned to_tensor in the
        // copy case, so try that first, then fall back.
        auto innerToTensor = dyn_cast_if_present<bufferization::ToTensorOp>(
            initOperand->get().getDefiningOp());
        if (!innerToTensor) {
          Value internalDef = item->irMap.lookup(orig);
          innerToTensor = dyn_cast_if_present<bufferization::ToTensorOp>(
              internalDef.getDefiningOp());
        }
        // Workspace scalar store: `hivm.hir.store` writing through a
        // Workspace scalar store: `hivm.hir.store` writing through a
        // `to_tensor` of an `alloc_workspace`. Rewire the cloned store to
        // write directly into the per-slot memref subview of `expanded` and
        // drop the intermediate `to_tensor` — the post-jam-loop `to_tensor`
        // below is the only one any consumer should read from.
        auto clonedStore = dyn_cast<hivm::StoreOp>(dps.getOperation());
        Operation *backingAlloc =
            innerToTensor ? traceAllocLike(innerToTensor.getMemref()) : nullptr;
        if (clonedStore && innerToTensor &&
            isa_and_present<bishengir::memref_ext::AllocWorkspaceOp>(
                backingAlloc)) {
          builder.setInsertionPointToStart(item->forOp.getBody());
          Value memrefSlot = createSubview(
              builder, loc, expanded, innerToTensor.getMemref().getType(), iv);
          if (!memrefSlot)
            return failure();
          builder.setInsertionPoint(clonedStore);
          builder.create<hivm::StoreOp>(clonedStore.getLoc(), TypeRange{},
                                        clonedStore.getSrc(), memrefSlot);
          // The cloned store carries a result tensor used by a cloned
          // `annotation.mark` (the VECTOR tcore_type marker inserted next to
          // the store). Drop those marker users so the store can be erased.
          SmallVector<Operation *> markUsers;
          for (Operation *u : clonedStore->getUsers())
            if (isa<annotation::MarkOp>(u))
              markUsers.push_back(u);
          for (Operation *u : markUsers)
            u->erase();
          clonedStore.erase();
          if (innerToTensor.use_empty())
            innerToTensor.erase();
          builder.setInsertionPointAfter(item->forOp);
          newResult = createToTensor(builder, loc, expanded);
          if (!newResult)
            return failure();
        } else {
          // If there are masking subviews, update those first
          FailureOr<Value> updatedSubviewOr =
              updateMaskingSubview(builder, loc, expanded, initOperand, iv);
          if (failed(updatedSubviewOr))
            return failure();
          Value updatedSubview = *updatedSubviewOr;
          // Then replace the toTensor operand if it is not updated
          if (!innerToTensor)
            return dps->emitWarning(
                "[cv-pipelining] expected memref outputs to "
                "be passed as tensors");
          OpOperand *memrefOperand = &innerToTensor.getMemrefMutable();
          if (memrefOperand->get() != updatedSubview) {
            // Always build the subview against a memref type — `initOperand`
            // may itself be a tensor when the writer's DPS init is a
            // `to_tensor` of an alloc (e.g. cross-core `hivm.hir.copy`, whose
            // L1 destination is presented as a tensor). Driving createSubview
            // off `initOperand`'s type would crash there.
            builder.setInsertionPointToStart(item->forOp.getBody());
            Value toTensorSubview = createSubview(
                builder, loc, expanded, memrefOperand->get().getType(), iv);
            if (!toTensorSubview)
              return failure();
            // If the DPS init is itself a memref (e.g. fixpipe writing
            // directly to an alloc), redirect it onto the multibuffered slot.
            // If it is a tensor backed by a `to_tensor` (e.g. the cross-core
            // copy case), leave it alone — rewriting the inner toTensor's
            // memref operand below is enough to redirect the writer.
            //
            // `toTensorSubview` retains the source memref's HIVM address space
            // (e.g. UB) so the fixpipe verifier and downstream codegen see the
            // correct address space. NormalizeToTensorOp later inserts the
            // `memref.memory_space_cast` before the `to_tensor` to isolate the
            // HIVM address space from bufferization.
            if (!updatedSubview &&
                isa<MemRefType>(initOperand->get().getType())) {
              initOperand->set(toTensorSubview);
            }
            memrefOperand->set(toTensorSubview);
          }
          builder.setInsertionPointAfter(item->forOp);
          newResult = createToTensor(builder, loc, expanded);
          if (!newResult)
            return failure();
        }
      } else
        return dps->emitWarning("[cv-pipelining] unexpected output type that "
                                "is not tensor or memref");

      // Update outside users
      LLVM_DEBUG(dbgs() << "[cv-pipelining] Updating user of "; orig.dump());
      SmallVector<OpOperand *> toReplace;
      for (OpOperand &use : orig.getUses()) {
        Operation *owner = use.getOwner();
        LLVM_DEBUG(dbgs().indent(4) << *owner << '\n');
        if (pipelineLoop->isAncestor(owner) || item->forOp->isAncestor(owner)) {
          LLVM_DEBUG(dbgs().indent(8) << "Not in user loop, skipped\n");
          continue;
        }
        toReplace.push_back(&use);
      }
      for (OpOperand *use : toReplace) {
        Operation *owner = use->getOwner();
        // At this point the loop should only contain the pipeline loops we
        // created
        Operation *ownerLoop = getContainedParent(newLoop, owner);
        Value userIV = cast<scf::ForOp>(ownerLoop).getInductionVar();
        builder.setInsertionPoint(owner);
        Value newUse = createExtractSlice(builder, owner->getLoc(), newResult,
                                          use->get().getType(), userIV);
        use->set(newUse);
      }
    }

    builder.setInsertionPointToEnd(item->forOp.getBody());
    builder.create<scf::YieldOp>(item->forOp->getLoc(), yieldVals);
    yieldVals.clear();
  }

  // Workspace consumers cloned into a different work item still refer to the
  // original loop result. Redirect them to the corresponding expanded slot
  // after all work-item loops and workspace tensors have been materialized.
  processWorkspaceOutputUsers(builder, worklist, opToWorkItemMap,
                              expandedWorkspaceMap, newLoop, numMultibuffer);

  builder.setInsertionPointToEnd(newLoop.getBody());
  if (trailingAtomicEffect) {
    builder.create<SetAtomicOp>(pipelineLoop->getLoc(),
                                trailingAtomicEffect->kind,
                                trailingAtomicEffect->type);
  }
  builder.clone(*pipelineLoop.getBody()->getTerminator(), globalIRMap);
  return success();
}

LogicalResult CVPipelineImpl::migrateOpsForPreload(OpBuilder &builder) {
  for (auto &item : worklist) {
    for (Operation *output : item->workspaceOutputs) {
      auto dpsOp = cast<DestinationStyleOpInterface>(output);
      Value wsAlloc = getAllocWorkspace(dpsOp.getDpsInitOperand(0)->get());
      if (!wsAlloc)
        continue;

      auto expandedIt = expandedWorkspaceMap.find(wsAlloc);
      if (expandedIt == expandedWorkspaceMap.end())
        return output->emitWarning(
            "[cv-pipelining] missing expanded preload workspace");

      Operation *storeLikeOp = item->irMap.lookupOrDefault(output);
      if (!storeLikeOp || storeLikeOp == output)
        return output->emitWarning(
            "[cv-pipelining] missing cloned preload workspace writer");

      Location loc = output->getLoc();
      builder.setInsertionPoint(storeLikeOp);
      Value sliceIdx = builder.create<arith::ConstantIndexOp>(loc, 0);
      Value newDst =
          createWorkspaceSubview(builder, loc, expandedIt->second, sliceIdx,
                                 /*isPreload=*/true);
      cloneStoreLikeToWorkspace(builder, storeLikeOp, newDst);

      builder.setInsertionPointAfter(item->scopeOp);
      auto workspaceTensor = builder.create<bufferization::ToTensorOp>(
          loc, expandedIt->second, /*restrict=*/true);

      for (OpOperand &operand :
           llvm::make_early_inc_range(storeLikeOp->getUses())) {
        Operation *userOp = operand.getOwner();
        if (!isa<LoadOp, ND2NZOp>(userOp))
          continue;
        builder.setInsertionPoint(userOp);
        Value loadSliceIdx = builder.create<arith::ConstantIndexOp>(loc, 0);
        Value sliceOp =
            createExtractSlice(builder, loc, workspaceTensor,
                               operand.get().getType(), loadSliceIdx);
        createAttrForPreloadWS(builder, sliceOp);
        operand.set(sliceOp);
      }

      storeLikeOp->erase();
    }
  }
  return success();
}

LogicalResult CVPipelineImpl::privatizeSharedCounterIterArgs() {
  if (worklist.size() < 2)
    return success();

  ValueRange yielded = pipelineLoop.getYieldedValues();
  // Shared counter slot -> work items that read and advance it, in worklist
  // order. `slots` keeps the iteration deterministic.
  SmallVector<unsigned> slots;
  DenseMap<unsigned, SmallVector<WorkItem *>> readers;
  DenseMap<unsigned, Value> advanceVals;
  for (const auto &item : worklist) {
    for (auto [val, opNumber] : item->yieldedOutputs) {
      // Only scalar counters are affected. Shaped (tensor) outputs shared by
      // several work items are forwarded through the multi-buffer path.
      if (isa<ShapedType>(val.getType()))
        continue;
      Operation *def = val.getDefiningOp();
      if (!def || opToWorkItemMap.lookup(def).size() < 2)
        continue;
      if (opNumber >= pipelineLoop.getNumRegionIterArgs() ||
          yielded[opNumber] != val)
        return pipelineLoop->emitWarning(
            "[cv-pipelining] cannot map a shared loop counter back to its "
            "iter_arg; refusing to pipeline this loop");
      if (!readers.contains(opNumber))
        slots.push_back(opNumber);
      readers[opNumber].push_back(item.get());
      advanceVals[opNumber] = val;
    }
  }

  struct Pending {
    WorkItem *item;
    unsigned sharedArgIdx;
    Value advanceVal;
  };
  SmallVector<Pending> pending;
  SmallVector<Value> newInits;
  for (unsigned argIdx : slots) {
    ArrayRef<WorkItem *> items = readers[argIdx];
    if (items.size() < 2)
      continue;
    Value advanceVal = advanceVals[argIdx];
    // The first reader keeps the original iter_arg, matching the pre-existing
    // (and, for a single reader, correct) behavior.
    for (WorkItem *item : items.drop_front()) {
      if (!item->ops.contains(advanceVal.getDefiningOp()))
        return pipelineLoop->emitWarning(
            "[cv-pipelining] work item reads a shared loop counter without "
            "advancing it; refusing to pipeline this loop");
      pending.push_back({item, argIdx, advanceVal});
      newInits.push_back(pipelineLoop.getInitArgs()[argIdx]);
    }
  }
  if (pending.empty())
    return success();

  // Each private counter's yield slot is a placeholder pass-through until
  // createNewLoopsForPreloadWithScopes rewrites it to its scope result. The
  // old loop is replaced, but its body block is moved rather than cloned, so
  // every Operation * collected so far (worklist, toErase, atomic effects,
  // workspace allocs) stays valid. globalIRMap is still empty at this point.
  FailureOr<unsigned> privateBase =
      hivm::appendPassThroughIterArgs(pipelineLoop, newInits);
  if (failed(privateBase))
    return pipelineLoop->emitWarning(
        "[cv-pipelining] failed to append private counter iter_args");
  builder.setInsertionPoint(pipelineLoop);

  for (auto [idx, p] : llvm::enumerate(pending)) {
    unsigned privateIdx = *privateBase + static_cast<unsigned>(idx);
    p.item->privateCounters.push_back(
        {p.advanceVal, p.sharedArgIdx,
         pipelineLoop.getRegionIterArg(p.sharedArgIdx),
         pipelineLoop.getRegionIterArg(privateIdx), privateIdx});
    LLVM_DEBUG(dbgs() << "[privatizeSharedCounterIterArgs] iter_arg #"
                      << p.sharedArgIdx << " privatized as #" << privateIdx
                      << " for work item\n");
  }
  return success();
}

LogicalResult CVPipelineImpl::createNewLoopsForPreloadWithScopes() {
  for (Operation &op : *pipelineLoop.getBody())
    if (isa<SetAtomicOp>(op))
      toErase.insert(&op);

  // SMS mode: preload coordinates come from the verified partition and
  // override the Default loop-carried heuristic below.  Default mode keeps
  // the loop-carried-aware scheme untouched.
  const bool useSms = (schedulerMode == CVSchedulerMode::Sms);

  // SMS: validate coordinate map completeness before creating any scope, so
  // that a missing coordinate fails this loop instead of silently emitting a
  // zero preload number.
  if (useSms) {
    for (const auto &item : worklist) {
      if (!msCoordinateMap.count(item.get())) {
        DEBUG_WITH_TYPE("ms-preload-scheduler",
                        dbgs() << "[ms] WorkItem #" << item->id
                               << " has no coordinate in msCoordinateMap\n");
        return failure();
      }
    }
  }

  bool hasAnyLoopCarriedItem = llvm::any_of(
      worklist, [](const auto &item) { return item->hasLoopCarriedDep; });
  unsigned numIndependent = llvm::count_if(
      worklist, [](const auto &item) { return !item->hasLoopCarriedDep; });
  int32_t maxPreloadNum = hasAnyLoopCarriedItem
                              ? static_cast<int32_t>(numIndependent) + 1
                              : static_cast<int32_t>(worklist.size());
  if (pinAllPreloadNumToZero)
    maxPreloadNum = 1;
  if (useSms)
    maxPreloadNum = msPipelineDepth;
  int32_t preloadNum = maxPreloadNum - 1;
  for (auto &item : worklist) {
    // Reset insertion point after we're done with this item
    OpBuilder::InsertionGuard g(builder);
    if (failed(expandOutputInitsForPreload(item.get())))
      return failure();

    LLVM_DEBUG(dbgs() << "Creating scope for work item #" << item->id << '\n');
    scf::ForOp parentFor = pipelineLoop;

    // TCB local outputs are backed by local buffers and are rebuilt as
    // tensor views after the scope.
    SmallVector<Value> returnTensors{};
    for (auto &localOutput : item->localOutputs)
      if (!isTCBLocalOutput(localOutput))
        returnTensors.push_back(localOutput.first);
    for (auto &yieldedOutput : item->yieldedOutputs) {
      returnTensors.push_back(yieldedOutput.first);
    }

    builder.setInsertionPoint(parentFor.getBody()->getTerminator());
    Location loc = pipelineLoop->getLoc();

    auto newScopeOp =
        builder.create<scope::ScopeOp>(loc, TypeRange(returnTensors));
    newScopeOp.setNoInline(true);
    newScopeOp->setAttr(kPipelinedLoopCoreTypeAttrName,
                        TCoreTypeAttr::get(builder.getContext(), item->core));
    int32_t itemPreloadNum = useSms
                                 ? msCoordinateMap.lookup(item.get())
                                 : (item->hasLoopCarriedDep ? 0 : preloadNum);
    newScopeOp->setAttr(
        hivm::PreloadNumAttr::name,
        IntegerAttr::get(IntegerType::get(newScopeOp->getContext(), 32),
                         itemPreloadNum));
    // TODO: add a new pass to analyze max preload num
    newScopeOp->setAttr(
        hivm::MaxPreloadNumAttr::name,
        IntegerAttr::get(IntegerType::get(newScopeOp->getContext(), 32),
                         maxPreloadNum));
    // hivm.has_loop_carried_dep is Default-scheduler semantics: the bit marks
    // the forward closure Default pins to preload 0, which extends to the end
    // of the worklist. SMS never pins that closure (the DAG builder rejects
    // loop-carried recurrences outright), so the attr is stamped on the
    // Default path only.
    bool markLoopCarriedDep = !useSms && item->hasLoopCarriedDep;
    if (markLoopCarriedDep)
      newScopeOp->setAttr("hivm.has_loop_carried_dep", builder.getUnitAttr());

    Region &region = newScopeOp.getRegion();
    Block *bodyBlock = builder.createBlock(&region);
    builder.setInsertionPointToEnd(bodyBlock);
    IRMapping scopeMap(globalIRMap);

    // Critical fix: Remove all block argument mappings from scopeMap before
    // cloning. If scopeMap contains mappings for block arguments of ForOps
    // we're about to clone, Region::cloneInto will skip adding those arguments
    // to the cloned block (see mlir/lib/IR/Region.cpp: "if
    // (!mapper.contains(arg))"), resulting in ForOps with missing block
    // arguments. We need to clear these mappings so cloned ForOps get fresh
    // block arguments.
    SmallVector<BlockArgument> argsToErase;
    for (auto it : scopeMap.getValueMap()) {
      if (auto blockArg = dyn_cast<BlockArgument>(it.first))
        argsToErase.push_back(blockArg);
    }
    for (auto arg : argsToErase)
      scopeMap.erase(arg);

    // This work item reads a private copy of a shared loop counter; redirect
    // every read of the shared iter_arg inside the cloned body.
    for (const auto &pc : item->privateCounters)
      scopeMap.map(pc.sharedIterArg, pc.privateIterArg);

    Value origIV = pipelineLoop.getInductionVar();
    scopeMap.map(origIV, origIV);

    LLVM_DEBUG(dbgs() << "Created scope for work item #" << item->id << " with "
                      << returnTensors.size() << " results\n");

    // Skip original TCB to_tensor ops here. They are rebuilt after the
    // scope from the same local buffers.
    DenseSet<Operation *> tcbToTensorOps;
    for (auto &localOutput : item->localOutputs) {
      if (!isTCBLocalOutput(localOutput))
        continue;
      auto toTensorOp =
          localOutput.first.getDefiningOp<bufferization::ToTensorOp>();
      if (toTensorOp)
        tcbToTensorOps.insert(toTensorOp);
    }
    SmallVector<Value> scopeViewedTCBOutputs;
    for (Operation &op : parentFor.getBody()->getOperations()) {
      if (!item->ops.contains(&op))
        continue;
      toErase.insert(&op);
      if (tcbToTensorOps.contains(&op))
        continue;
      WalkResult remapResult = op.walk([&](Operation *nested) {
        for (Value operand : nested->getOperands()) {
          auto storage = viewedTCBOutputStorage.find(operand);
          if (storage == viewedTCBOutputStorage.end() ||
              scopeMap.contains(operand))
            continue;
          FailureOr<Value> rematerialized =
              rematerializeTCBOutputView(operand, storage->second, scopeMap);
          if (failed(rematerialized))
            return WalkResult::interrupt();
          scopeMap.map(operand, *rematerialized);
          scopeViewedTCBOutputs.push_back(operand);
        }
        return WalkResult::advance();
      });
      if (remapResult.wasInterrupted())
        return failure();
      auto atomicIt = atomicEffectMap.find(&op);
      if (atomicIt != atomicEffectMap.end()) {
        const AtomicEffect &effect = atomicIt->getSecond();
        builder.create<SetAtomicOp>(op.getLoc(), effect.kind, effect.type);
      }
      builder.clone(op, scopeMap);
      if (atomicIt != atomicEffectMap.end())
        builder.create<SetAtomicOp>(op.getLoc(), AtomicKind::NONE,
                                    atomicIt->getSecond().type);
    }
    for (Value output : scopeViewedTCBOutputs)
      scopeMap.erase(output);
    item->irMap = scopeMap;

    for (Operation *workspaceOutput : item->workspaceOutputs) {
      for (Value result : workspaceOutput->getResults()) {
        if (scopeMap.contains(result))
          globalIRMap.map(result, scopeMap.lookup(result));
      }
    }

    globalIRMap = scopeMap;
    builder.setInsertionPointToEnd(bodyBlock);
    SmallVector<Value> newReturnTensors;

    for (auto returnTensor : returnTensors) {
      if (scopeMap.contains(returnTensor)) {
        Value newReturnTensor = scopeMap.lookup(returnTensor);
        newReturnTensors.push_back(newReturnTensor);
      } else {
        newReturnTensors.push_back(returnTensor);
      }
    }
    builder.create<scope::ReturnOp>(loc, ValueRange(newReturnTensors));

    builder.setInsertionPointAfter(newScopeOp);
    for (auto &localOutput : item->localOutputs) {
      if (!isTCBLocalOutput(localOutput))
        continue;
      // TODO: Avoid the need to generate bufferization.to_tensor.
      Value toTensor = createToTensor(builder, loc, localOutput.second);
      if (!toTensor)
        return failure();
      if (toTensor.getType() != localOutput.first.getType()) {
        // Keep the common path conservative: only the registered v1 path can
        // reconstruct a logical view of differently typed physical storage.
        if (!allowShapeHeuristics)
          return failure();
        // Registered / bypass kernels keep the physical TCB storage and
        // rebuild the logical view in each consumer scope.
        toTensor.getDefiningOp()->erase();
        globalIRMap.erase(localOutput.first);
        viewedTCBOutputStorage[localOutput.first] = localOutput.second;
      } else {
        globalIRMap.map(localOutput.first, toTensor);
      }
    }

    size_t resultIdx = 0;
    for (auto &localOutput : item->localOutputs) {
      if (isTCBLocalOutput(localOutput))
        continue;
      Value returnTensor = localOutput.first;
      Value scopeResult = newScopeOp->getResult(resultIdx++);
      globalIRMap.map(returnTensor, scopeResult);
    }

    for (auto &yieldedOutput : item->yieldedOutputs) {
      Value returnTensor = yieldedOutput.first;
      Value scopeResult = newScopeOp->getResult(resultIdx++);

      // A privatized counter owns its own yield slot: write it directly
      // instead of racing the owning scope for the shared one, and keep
      // globalIRMap pointing at the owner's value.
      auto pcIt = llvm::find_if(item->privateCounters,
                                [&](const WorkItem::PrivateCounter &pc) {
                                  return pc.advanceVal == returnTensor;
                                });
      if (pcIt != item->privateCounters.end()) {
        pipelineLoop.getBody()->getTerminator()->setOperand(
            pcIt->privateYieldIdx, scopeResult);
        continue;
      }

      pipelineLoop.getBody()->getTerminator()->replaceUsesOfWith(returnTensor,
                                                                 scopeResult);
      globalIRMap.map(returnTensor, scopeResult);
    }

    item->scopeOp = newScopeOp;
    if (!pinAllPreloadNumToZero && !item->hasLoopCarriedDep)
      preloadNum--;
  }

  if (trailingAtomicEffect) {
    builder.setInsertionPoint(pipelineLoop.getBody()->getTerminator());
    builder.create<SetAtomicOp>(pipelineLoop->getLoc(),
                                trailingAtomicEffect->kind,
                                trailingAtomicEffect->type);
  }

  return success();
}

static Value stripStorePriorityTensorViews(Value value) {
  while (Operation *op = value.getDefiningOp()) {
    if (!isa<tensor::ExtractSliceOp, tensor::ExpandShapeOp,
             tensor::CollapseShapeOp>(op))
      break;
    value = op->getOperand(0);
  }
  return value;
}

static bool isStorePriorityCBuf(Value value) {
  auto alloc = value.getDefiningOp<memref::AllocOp>();
  if (!alloc)
    return false;
  auto space =
      dyn_cast_or_null<AddressSpaceAttr>(alloc.getType().getMemorySpace());
  return space && space.getAddressSpace() == AddressSpace::L1;
}

/// Prioritize the transposed CBUF copy over the GM output of the same tensor.
/// Keep this local to tensor-form preload scopes, before memory planning and
/// sync insertion account for the delayed store's buffer lifetime.
/// Callers must first pass `allowShapeHeuristics` (registry + preload +
/// non-zero workspace multibuffer, or LIT bypass).
static void prioritizePreloadCrossCoreCopy(Block &body, bool sameIteration) {
  if (llvm::any_of(body, [](Operation &op) { return isa<SetAtomicOp>(op); }))
    return;

  SmallVector<StoreOp> stores(body.getOps<StoreOp>());
  // Reverse traversal preserves the order of consecutive GM stores.
  for (StoreOp store : llvm::reverse(stores)) {
    if (store->getNumResults() || store.getAtomicKindAttr() ||
        !isa<TensorType>(store.getSrc().getType()) ||
        !isa<MemRefType>(store.getDst().getType()))
      continue;

    Value dst = store.getDst();
    while (Operation *op = dst.getDefiningOp()) {
      if (!isa<memref::SubViewOp, memref::ReinterpretCastOp, memref::CastOp>(
              op))
        break;
      dst = op->getOperand(0);
    }
    auto arg = dyn_cast<BlockArgument>(dst);
    if (!arg || !isa<func::FuncOp>(arg.getOwner()->getParentOp()))
      continue;
    Attribute space = cast<BaseMemRefType>(dst.getType()).getMemorySpace();
    if (space && space != AddressSpaceAttr::get(body.getParent()->getContext(),
                                                AddressSpace::GM))
      continue;

    Value source = stripStorePriorityTensorViews(store.getSrc());
    Operation *producer = source.getDefiningOp();
    if (!producer ||
        !(isa<VCastOp>(producer) || (sameIteration && isa<VAddOp>(producer))) ||
        !isMemoryEffectFree(producer))
      continue;
    auto dps = cast<DestinationStyleOpInterface>(producer);
    if (dps.getNumDpsInits() != 1 ||
        !dps.getDpsInitOperand(0)->get().getDefiningOp<tensor::EmptyOp>())
      continue;

    Operation *insertAfter = nullptr;
    for (Operation *op = store->getNextNode(); op; op = op->getNextNode()) {
      if (op->hasTrait<OpTrait::IsTerminator>() || op->getNumRegions())
        break;
      if (auto copy = dyn_cast<CopyOp>(op)) {
        if (!isa<TensorType>(copy.getSrc().getType()) ||
            !isStorePriorityCBuf(copy.getDst()))
          break;
        auto transpose = stripStorePriorityTensorViews(copy.getSrc())
                             .getDefiningOp<VTransposeOp>();
        if (!transpose || !isMemoryEffectFree(transpose) ||
            !transpose.getDst().getDefiningOp<tensor::EmptyOp>() ||
            stripStorePriorityTensorViews(transpose.getSrc()) != source)
          break;
        insertAfter = op;
        continue;
      }
      if (auto mark = dyn_cast<annotation::MarkOp>(op)) {
        if (mark->hasAttr(HIVMTightlyCoupledBufferAttr::name) &&
            isStorePriorityCBuf(mark.getSrc()))
          continue;
      }
      // Unknown memory effects, other GM accesses and synchronization are
      // boundaries. Pure tensor/index operations do not overwrite the tensor.
      if (!isMemoryEffectFree(op))
        break;
      // Keep the store after trailing pure vector work as well. Otherwise VF
      // merging can hoist it ahead of the transpose and undo this priority.
      if (insertAfter)
        insertAfter = op;
    }
    if (insertAfter)
      store->moveAfter(insertAfter);
  }
}

// Keep an early Cube publication separate from a later consumer that needs
// another Cube result. Only accept a contiguous pure tensor producer chain;
// tensor.empty and the copy's TCB annotation stay outside the fusion boundary.
static void preserveEarlyPreloadCopy(Block &body, OpBuilder &builder) {
  // Keep cross-stage returns directly traceable by multi-buffer analysis.
  if (body.getTerminator()->getNumOperands())
    return;
  auto collect = [&](Operation *root, SetVector<Operation *> &slice) {
    DenseSet<Operation *> inputs;
    BackwardSliceOptions options;
    options.inclusive = true;
    options.omitBlockArguments = true;
    options.filter = [&](Operation *op) {
      if (auto tensor = dyn_cast<bufferization::ToTensorOp>(op)) {
        Value buffer = tensor.getMemref();
        if (getOptionalHIVMAddressSpace(buffer.getType()) == AddressSpace::UB &&
            isTightlyCoupledValue(buffer))
          if (Operation *alloc = traceAllocLike(buffer))
            inputs.insert(alloc);
        return false;
      }
      return op->getBlock() == &body && op->getNumResults() &&
             !op->getNumRegions() && !isa<tensor::EmptyOp>(op) &&
             isMemoryEffectFree(op) &&
             llvm::all_of(op->getResultTypes(),
                          [](Type type) { return isa<TensorType>(type); });
    };
    if (root)
      getBackwardSlice(root, &slice, options);
    return inputs;
  };
  for (CopyOp copy : llvm::make_early_inc_range(body.getOps<CopyOp>())) {
    if (!isa<TensorType>(copy.getSrc().getType()) ||
        !isStorePriorityCBuf(copy.getDst()))
      continue;
    SetVector<Operation *> producers;
    auto inputs = collect(copy.getSrc().getDefiningOp(), producers);
    if (inputs.empty())
      continue;
    SmallVector<Operation *> ordered;
    for (Operation *op = copy->getPrevNode(); op; op = op->getPrevNode()) {
      if (producers.contains(op)) {
        ordered.push_back(op);
        continue;
      }
      if (isa<tensor::EmptyOp>(op))
        continue;
      if (auto mark = dyn_cast<annotation::MarkOp>(op);
          mark && mark.getSrc() == copy.getDst() &&
          mark->hasAttr(HIVMTightlyCoupledBufferAttr::name))
        continue;
      break;
    }
    if (ordered.size() != producers.size())
      continue;
    SetVector<Value> outputs;
    bool needsAnotherCubeInput = false;
    for (Operation *op : ordered)
      for (Value result : op->getResults())
        for (Operation *user : result.getUsers()) {
          if (user == copy || producers.contains(user))
            continue;
          outputs.insert(result);
          SetVector<Operation *> consumerSlice;
          auto consumerInputs = collect(user, consumerSlice);
          needsAnotherCubeInput |=
              llvm::any_of(consumerInputs,
                           [&](auto input) { return !inputs.contains(input); });
        }
    // Extra live-outs can materialize unrelated vector work across the scope.
    if (outputs.size() != 1 || !needsAnotherCubeInput)
      continue;
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPoint(copy);
    auto boundary = builder.create<scope::ScopeOp>(
        copy.getLoc(), TypeRange(ValueRange(outputs.getArrayRef())));
    boundary.setNoInline(true);
    boundary->setAttr("vf-scope", builder.getUnitAttr());
    Block *inner = builder.createBlock(&boundary.getRegion());
    for (Operation *op : llvm::reverse(ordered))
      op->moveBefore(inner, inner->end());
    copy->moveBefore(inner, inner->end());
    builder.setInsertionPointToEnd(inner);
    Value output = outputs.front();
    builder.create<scope::ReturnOp>(copy.getLoc(), output);
    output.replaceUsesWithIf(boundary.getResult(0), [&](OpOperand &use) {
      return !boundary->isProperAncestor(use.getOwner());
    });
  }
}

LogicalResult CVPipelineImpl::markScopesForPreload() {
  toErase.clear();

  if (failed(createNewLoopsForPreloadWithScopes())) {
    revert();
    return failure();
  }

  if (failed(migrateOpsForPreload(builder))) {
    revert();
    return failure();
  }

  // Off-registry kernels keep the original GM-store / CBUF-copy order and
  // do not nest an inner vf-scope around an early CBUF publication.
  if (allowShapeHeuristics) {
    for (auto &item : worklist)
      if (item->core == TCoreType::VECTOR && item->scopeOp) {
        prioritizePreloadCrossCoreCopy(item->scopeOp.getRegion().front(),
                                       pinAllPreloadNumToZero);
        preserveEarlyPreloadCopy(item->scopeOp.getRegion().front(), builder);
      }
  }

  LLVM_DEBUG({
    for (auto item : worklist) {
      dbgs() << "after createNewLoopsForPreloadWithScopes WorkItem #"
             << item->id << ":---------------\n";
      if (item->scopeOp)
        item->scopeOp->dump();
      if (!item->localOutputs.empty())
        dbgs() << "\tLocal outputs:\n";
      for (auto p : item->localOutputs) {
        Value output = p.first;
        dbgs().indent(4) << output << '\n';
      }
      if (!item->yieldedOutputs.empty())
        dbgs() << "\tYield outputs:\n";
      for (auto [output, number] : item->yieldedOutputs)
        dbgs().indent(4) << output << " at " << number << '\n';
    }
  });

  LLVM_DEBUG(dbgs() << "\n\nAfter clone before erase:\n";
             pipelineLoop->getParentOfType<func::FuncOp>()->dump());

  LLVM_DEBUG(dbgs() << "toErase.size() scope for work item all"
                    << toErase.size() << " results\n");
  // Counter preprocessing can also create a skeleton for a read that later
  // belongs only to CUBE. No VECTOR work item needed that speculative copy.
  for (auto [counter, clone] : counterCloneMap) {
    if (!opToWorkItemMap.contains(clone) && clone->use_empty())
      toErase.insert(clone);
  }
  if (failed(eraseMigratedOps())) {
    revert();
    return failure();
  }

  pipelineLoop->setAttr(hivm::CVPipelinedLoopAttr::name, builder.getUnitAttr());
  // TODO: Temporary transition measure so PipelineV2 ignores loops already
  // pipelined by legacy CVPipelining.
  pipelineLoop->setAttr(hivm::LegacyCVPipelineAttr::name,
                        builder.getUnitAttr());
  checkpoint->erase();
  return success();
}

LogicalResult CVPipelineImpl::eraseMigratedOps() {
  Operation *eraseOp = nullptr;
  while (!toErase.empty()) {
    if (eraseOp == nullptr)
      eraseOp = *toErase.begin();
    auto usrBegin = eraseOp->user_begin();
    if (usrBegin == eraseOp->user_end()) {
      LLVM_DEBUG({
        dbgs() << "eraseOp:";
        eraseOp->dump();
        dbgs() << ":---------------\n";
      });
      eraseOp->erase();
      toErase.erase(eraseOp);
      eraseOp = nullptr;
      continue;
    }
    Operation *usrOp = *usrBegin;
    Operation *usrParent = usrOp->getParentOp();
    while (usrParent && !isa<func::FuncOp>(usrParent)) {
      if (toErase.contains(usrParent)) {
        usrOp = usrParent;
        break;
      }
      usrParent = usrParent->getParentOp();
    }

    if (!toErase.contains(usrOp)) {
      LLVM_DEBUG(dbgs() << "func"
                        << "\n\nDef: " << *eraseOp << "\nUser: " << *usrOp
                        << '\n');
      return usrOp->emitWarning(
          "[cv-pipelining] cannot erase user of pipelined op, aborting "
          "pipelining pass");
    }
    eraseOp = usrOp;
  }
  LLVM_DEBUG({
    dbgs() << "\n\nAfter everything:\n";
    if (pipelineMode == CVPipelineMode::Skew)
      pipelineLoop->getParentOfType<func::FuncOp>()->dump();
    else if (pipelineMode == CVPipelineMode::Unroll)
      newLoop->getParentOfType<func::FuncOp>()->dump();
  });
  return success();
}

void CVPipelineImpl::revert() {
  if (newLoop) {
    // migrateOps redirects users of the original loop to newLoop before late
    // verification. Restore those users before destroying the speculative IR.
    for (auto [newResult, oldResult] :
         llvm::zip(newLoop.getResults(), pipelineLoop.getResults()))
      newResult.replaceAllUsesWith(oldResult);
    newLoop->erase();
  }
  // The preload path may have appended private counter iter_args, so
  // pipelineLoop can have more results than the checkpoint clone. The extra
  // results are only fed back into the loop, never used outside it.
  for (auto [res, orig] : llvm::zip(
           pipelineLoop->getResults().take_front(checkpoint->getNumResults()),
           checkpoint->getResults()))
    res.replaceAllUsesWith(orig);
  pipelineLoop->erase();
  // expandWorkspace inserts the enlarged allocs (and, in unroll mode, their
  // marks) next to pipelineLoop rather than under newLoop. They therefore
  // survive both loop erasures unless explicitly rolled back.
  for (Operation *op : llvm::reverse(expandedWorkspaceOps))
    op->erase();
  expandedWorkspaceOps.clear();
}

//===----------------------------------------------------------------------===//
// installMsPartition — install SMS partition into CVPipelineImpl state
//===----------------------------------------------------------------------===//

LogicalResult
CVPipelineImpl::installMsPartition(const MsPartitionResult &partition) {
  // The partition result carries the SAME Default worklist / owner map
  // (shared_ptr identity) already installed by run(); ownership and
  // output/workspace state are NOT replaced here.  Only schedule
  // coordinates, pipeline depth, and transfer metadata are installed.
  msPipelineDepth = partition.pipelineDepth;
  numMultibuffer = partition.pipelineDepth;

  // Build the WorkItem → verified preload coordinate map from stages.
  msCoordinateMap.clear();
  for (const auto &stage : partition.stages) {
    for (WorkItem *wi : stage.workItems) {
      if (!wi) {
        DEBUG_WITH_TYPE("ms-preload-scheduler",
                        dbgs() << "[ms] null WorkItem in stage "
                               << stage.stageOrdinal << "\n");
        return failure();
      }
      auto [it, inserted] =
          msCoordinateMap.try_emplace(wi, stage.preloadCoordinate);
      if (!inserted) {
        DEBUG_WITH_TYPE("ms-preload-scheduler",
                        dbgs() << "[ms] duplicate WorkItem in stage mapping\n");
        return failure();
      }
    }
  }

  // Validate that every worklist item has a coordinate.
  for (const auto &wi : worklist) {
    if (!msCoordinateMap.count(wi.get())) {
      DEBUG_WITH_TYPE("ms-preload-scheduler", dbgs()
                                                  << "[ms] WorkItem #" << wi->id
                                                  << " missing coordinate\n");
      return failure();
    }
  }

  return success();
}

LogicalResult CVPipelineImpl::preprocessCounterAllocas() {
  Block *body = pipelineLoop.getBody();
  // (1) Collect marked counter allocas. They live directly in the loop body,
  // so a plain iteration suffices. Any alloca here must be a known counter.
  SmallVector<memref::AllocaOp> counters;
  for (Operation &op : *body) {
    auto alloca = dyn_cast<memref::AllocaOp>(&op);
    if (!alloca)
      continue;
    if (!alloca->hasAttr(kNormalizeMatmulCounterAttr))
      return alloca->emitWarning(
          "[cv-pipelining] unexpected alloca without counter attribute");
    counters.push_back(alloca);
  }

  for (memref::AllocaOp alloca : counters) {
    // (2) Find the increment site: a store of (alloca + k) back to alloca,
    // nested inside a regioned op rather than the loop body itself.
    Operation *regioned = nullptr;
    for (Operation *user : alloca->getUsers()) {
      auto store = dyn_cast<memref::StoreOp>(user);
      if (!store || store.getMemRef() != alloca.getResult())
        continue;
      if (!isa_and_nonnull<arith::AddIOp>(store.getValue().getDefiningOp()))
        continue;
      Operation *top = getContainedParent(pipelineLoop, store);
      if (top && top != store && top->getNumRegions() > 0) {
        regioned = top;
        break;
      }
    }
    if (!regioned)
      continue;

    // The vector-safe clone only exists to preserve the counter side effect
    // for a counter read outside the mixed region (for example, the
    // normalize-matmul fallback load/cmpi/select following an scf.if).  When
    // every load is contained in `regioned`, the counter is only used by the
    // CUBE computation's init condition.  Advancing it again in the VECTOR
    // stage is unobservable and leaves a dead counter-only clone.
    bool hasExternalCounterRead =
        llvm::any_of(alloca->getUsers(), [this, regioned](Operation *user) {
          auto load = dyn_cast<memref::LoadOp>(user);
          return load && pipelineLoop->isAncestor(load) &&
                 !regioned->isAncestor(load);
        });
    if (!hasExternalCounterRead)
      continue;

    // Clone the regioned op and strip every CUBE op from the clone, leaving a
    // vector-safe skeleton that still advances the counter.
    builder.setInsertionPointAfter(regioned);
    Operation *clone = builder.clone(*regioned);
    SmallVector<Operation *> cubeOps;
    clone->walk([&](Operation *inner) {
      if (queryCoreTypeHelper(inner).value_or(TCoreType::CUBE_OR_VECTOR) ==
          TCoreType::CUBE)
        cubeOps.push_back(inner);
    });
    for (Operation *cube : llvm::reverse(cubeOps)) {
      // A surviving (vector) op may still read a cube result; feed it a fresh
      // tensor.empty of the same type so the skeleton stays well-formed.
      builder.setInsertionPoint(cube);
      for (Value res : cube->getResults()) {
        if (res.use_empty())
          continue;
        if (auto tensorTy = dyn_cast<RankedTensorType>(res.getType()))
          res.replaceAllUsesWith(builder.create<tensor::EmptyOp>(
              cube->getLoc(), tensorTy, ValueRange{}));
      }
      cube->erase();
    }

    // The clone exists only for its counter side effects; none of its
    // results are used. Drop if results before building work-item dependencies.
    // Otherwise a pass-through yield can keep an external tensor (for example,
    // a nested cube loop's accumulator) live in the vector stage, bypassing
    // the real fixpipe/workspace communication and requiring an L0C copy.
    if (auto clonedIf = dyn_cast<scf::IfOp>(clone)) {
      builder.setInsertionPoint(clonedIf);
      auto counterIf = builder.create<scf::IfOp>(
          clonedIf.getLoc(), TypeRange{}, clonedIf.getCondition(),
          !clonedIf.getElseRegion().empty());
      counterIf->setAttrs(clonedIf->getAttrs());
      for (auto [source, destination] :
           llvm::zip(clonedIf->getRegions(), counterIf->getRegions())) {
        destination.takeBody(source);
        if (!destination.empty())
          cast<scf::YieldOp>(destination.front().getTerminator())
              .getResultsMutable()
              .clear();
      }
      clonedIf.erase();
      clone = counterIf;
    }

    // Since we only really care about the counter in the loop, the iter args
    // can be also replaced with empties if they are tensors
    auto clonedLoop = dyn_cast<scf::ForOp>(clone);
    if (clonedLoop) {
      for (OpOperand &iterarg : clonedLoop.getInitArgsMutable()) {
        auto tensorTy = dyn_cast<TensorType>(iterarg.get().getType());
        if (!tensorTy)
          continue;
        if (tensorTy.getNumDynamicDims() > 0)
          return clone->emitWarning("Cannot pipeline loop with nested counter "
                                    "loop with dynamic iter args");
        builder.setInsertionPoint(clone);
        iterarg.set(builder.create<tensor::EmptyOp>(clone->getLoc(), tensorTy,
                                                    ValueRange{}));
      }
    }

    counterCloneMap[alloca.getResult()] = clone;
  }
  return success();
}

namespace {
// Return the ancestor of `op` that lives directly inside `block`, or nullptr
// if `op` is not nested within `block`.
Operation *ancestorInBlock(Operation *op, const Block *block) {
  Operation *cur = op;
  while (cur) {
    if (cur->getBlock() == block)
      return cur;
    cur = cur->getParentOp();
  }
  return nullptr;
}
} // namespace

LogicalResult CVPipelineImpl::duplicateExtractScalarForCube() {
  static constexpr llvm::StringLiteral kReplacementLabel =
      "DuplicateTensorExtractForCube::replacementLabel";

  SmallVector<annotation::MarkOp> replacementMarks;
  pipelineLoop.walk([&](annotation::MarkOp markOp) {
    if (markOp->hasAttr(kReplacementLabel))
      replacementMarks.push_back(markOp);
  });

  for (annotation::MarkOp markOp : replacementMarks) {
    Value original = markOp.getSrc();
    if (markOp.getValues().empty())
      continue;
    Value replacement = markOp.getValues()[0];

    // Block defining `original` — the block we will clone into. Tainted ops
    // outside this block are not handled here.
    Block *defBlock = nullptr;
    if (Operation *defOp = original.getDefiningOp())
      defBlock = defOp->getBlock();
    else if (auto blkArg = dyn_cast<BlockArgument>(original))
      defBlock = blkArg.getOwner();
    if (!defBlock)
      continue;

    // Forward closure: scalar/control ops in `defBlock` that transitively
    // consume `original`. Cube/vector ops are recorded separately and are
    // not descended into.
    DenseSet<Operation *> tainted;
    DenseSet<Operation *> cubeConsumers;
    DenseSet<Value> visitedValues;
    SmallVector<Value> wl;
    wl.push_back(original);
    while (!wl.empty()) {
      Value v = wl.pop_back_val();
      if (!visitedValues.insert(v).second)
        continue;
      for (OpOperand &use : v.getUses()) {
        Operation *user = use.getOwner();
        Operation *ancestor = ancestorInBlock(user, defBlock);
        if (!ancestor)
          continue;
        if (ancestor == markOp.getOperation())
          continue;
        TCoreType ancCore =
            getCoreType(ancestor).value_or(TCoreType::CUBE_OR_VECTOR);
        if (ancCore == TCoreType::CUBE) {
          cubeConsumers.insert(ancestor);
          continue;
        }
        if (ancCore == TCoreType::VECTOR)
          continue;
        if (tainted.insert(ancestor).second) {
          for (Value res : ancestor->getResults())
            wl.push_back(res);
        }
      }
    }

    // Reverse reachability: keep only tainted ops on some path to a cube
    // consumer. Seed with tainted ops whose results are directly consumed by
    // an op in `cubeConsumers`, then walk operand chains backward (including
    // inside nested regions, so e.g. an scf.if body's references to other
    // tainted results are picked up).
    DenseSet<Operation *> needed;
    SmallVector<Operation *> seed;
    for (Operation *op : tainted) {
      bool reachesCube = false;
      for (Value res : op->getResults()) {
        for (Operation *u : res.getUsers()) {
          Operation *ua = ancestorInBlock(u, defBlock);
          if (ua && cubeConsumers.contains(ua)) {
            reachesCube = true;
            break;
          }
        }
        if (reachesCube)
          break;
      }
      if (reachesCube)
        seed.push_back(op);
    }
    while (!seed.empty()) {
      Operation *op = seed.pop_back_val();
      if (!needed.insert(op).second)
        continue;
      op->walk([&](Operation *nested) {
        for (Value operand : nested->getOperands()) {
          Operation *def = operand.getDefiningOp();
          if (!def)
            continue;
          Operation *defAnc = ancestorInBlock(def, defBlock);
          if (defAnc && tainted.contains(defAnc) && !needed.contains(defAnc))
            seed.push_back(defAnc);
        }
      });
    }

    bool originalUsedDirectly = false;
    for (Operation *consumer : cubeConsumers) {
      consumer->walk([&](Operation *opIn) {
        for (Value operand : opIn->getOperands()) {
          if (operand == original) {
            originalUsedDirectly = true;
            return WalkResult::interrupt();
          }
        }
        return WalkResult::advance();
      });
      if (originalUsedDirectly)
        break;
    }
    if (needed.empty() && !originalUsedDirectly)
      continue;

    // Clone needed ops in IR order, mapping `original → replacement`.
    // `builder.clone` updates the mapping with each cloned result, so
    // subsequent clones and the consumer rewires below resolve their
    // operands via `irMap`.
    IRMapping irMap;
    irMap.map(original, replacement);

    builder.setInsertionPointAfter(markOp);
    for (Operation &op : *defBlock) {
      if (!needed.contains(&op))
        continue;
      Operation *cloned = builder.clone(op, irMap);
      builder.setInsertionPointAfter(cloned);
    }

    // Rewire cube consumers to consume the cloned chain. Walk the entire
    // consumer subtree so nested uses are rerouted as well.
    for (Operation *consumer : cubeConsumers) {
      consumer->walk([&](Operation *opIn) {
        for (OpOperand &operand : opIn->getOpOperands()) {
          Value v = operand.get();
          if (v == original) {
            operand.set(replacement);
            continue;
          }
          if (Value mapped = irMap.lookupOrNull(v))
            operand.set(mapped);
        }
      });
    }

    // Drop the replacement-label `annotation.mark`. It paired the original
    // value with its cube replacement so the later split-mix-kernel pass
    // could rewrite cube uses; we have already done that rewrite by cloning
    // the chain above, so leaving the mark around just produces dangling
    // cross-workitem operands once cv-pipelining clones the mark into
    // every WI that mentions either side of the pair.
    markOp->erase();
  }

  return success();
}

/// Main method of the pass
LogicalResult CVPipelineImpl::run() {
  if (failed(duplicateExtractScalarForCube()))
    return failure();
  collectAtomicEffects();
  if (failed(preprocessCounterAllocas())) {
    revert();
    return failure();
  }

  // ---- Authoritative WorkItem partition (Default WorklistBuilder) ----
  // Always run the Default WorklistBuilder first.  Its result is the
  // authoritative partition — SMS scheduling overlays timing coordinates onto
  // these WorkItems but never creates, splits, or merges them.
  //
  // Running the builder unconditionally also avoids a redundant re-build when
  // SMS falls back to Default: the result is already in place.
  wlBuilder.setCounterClones(counterCloneMap);
  auto defaultBuild = wlBuilder.build();
  if (failed(defaultBuild)) {
    revert();
    return failure();
  }
  worklist = defaultBuild->worklist;
  opToWorkItemMap = defaultBuild->opToWorkItemMap;
  outputMemrefMap = defaultBuild->outputMemrefMap;
  numMultibuffer = defaultBuild->resolvedMultibuffer;
  workspaceAllocs = defaultBuild->workspaceAllocs;

  // ---- SMS scheduling overlay (optional) ----
  // All SMS phases (DAG build, SMS, checked materialization, and coordinate
  // installation) are read-only with respect to the IR and the
  // Default ownership state.  Any failure falls back to the Default
  // scheduler using the result already installed above.
  //
  // [ms] debug prints use the unified "ms-preload-scheduler" type (the
  // same channel as the SMS component files); the rest of this file stays
  // in the "cv-pipelining" channel.
  if (schedulerMode == CVSchedulerMode::Sms) {
    auto parentModule = pipelineLoop->getParentOfType<ModuleOp>();
    if (!hacc::utils::isRegBasedArch(parentModule)) {
      DEBUG_WITH_TYPE("ms-preload-scheduler",
                      dbgs() << "[ms] SMS scheduler is only supported on "
                                "reg-based (A5) architectures; "
                                "falling back to default\n");
      schedulerMode = CVSchedulerMode::Default;
    }
  }

  if (schedulerMode == CVSchedulerMode::Sms) {
    StringRef msFailReason;
    auto msParentFunc = pipelineLoop->getParentOfType<func::FuncOp>();
    StringRef msFuncName =
        msParentFunc ? msParentFunc.getName() : StringRef("unknown");
    auto tryMsScheduler = [&]() -> LogicalResult {
      DEBUG_WITH_TYPE("ms-preload-scheduler",
                      dbgs() << "[ms] trying SMS scheduler on loop at "
                             << pipelineLoop.getLoc() << "\n");

      // Emit attempt status to stderr for batch SMS enablement testing.
      llvm::errs() << "[MS_STATUS] status=attempt"
                   << " function=" << msFuncName
                   << " loop=" << pipelineLoop.getLoc() << "\n";
      llvm::errs().flush();

      if (pipelineMode != CVPipelineMode::Skew) {
        DEBUG_WITH_TYPE("ms-preload-scheduler",
                        dbgs() << "[ms] scheduler=sms requires "
                                  "pipeline-mode=skew"
                               << "\n");
        msFailReason = "unsupported-pipeline-mode";
        return failure();
      }

      // 1. Build DAG1/DAG2/DAG3 from Default WorkItems.
      FixedProductionLatencyProvider latencyProvider;
      costmodel::MSCostModel costModel;
      MsDagBuilder dagBuilder(pipelineLoop, latencyProvider, counterCloneMap,
                              *defaultBuild, &costModel);
      auto dagResult = dagBuilder.build();
      if (failed(dagResult)) {
        DEBUG_WITH_TYPE("ms-preload-scheduler",
                        dbgs() << "[ms] DAG build failed\n");
        msFailReason = dagBuilder.failedDueToLoopCarriedDependency()
                           ? "LoopCarriedDep"
                           : "dag-build-failure";
        return failure();
      }

      // 2. Run SMS scheduler.
      auto schedule = sms::smsSchedule(dagResult->ddg);
      if (!schedule) {
        DEBUG_WITH_TYPE("ms-preload-scheduler",
                        dbgs()
                            << "[ms] SMS schedule failed (no feasible II)\n");
        msFailReason = "no-feasible-ii";
        return failure();
      }

      // 3. Materialize the schedule onto the Default WorkItems.
      MsPartitioner partitioner(pipelineLoop, *dagResult, *schedule);
      auto partResult = partitioner.partition();
      if (failed(partResult)) {
        DEBUG_WITH_TYPE("ms-preload-scheduler",
                        dbgs() << "[ms] schedule materialization failed\n");
        msFailReason = "partition-failure";
        return failure();
      }

      // 4. Install checked coordinates/depth (no ownership mutation).
      if (failed(installMsPartition(*partResult))) {
        DEBUG_WITH_TYPE("ms-preload-scheduler",
                        dbgs() << "[ms] coordinate installation failed\n");
        msFailReason = "installation-failure";
        return failure();
      }

      // Emit success status to stderr for batch SMS enablement testing.
      llvm::errs() << "[MS_STATUS] status=success"
                   << " function=" << msFuncName
                   << " loop=" << pipelineLoop.getLoc() << "\n";
      llvm::errs().flush();

      return success();
    };

    if (!succeeded(tryMsScheduler())) {
      DEBUG_WITH_TYPE("ms-preload-scheduler",
                      dbgs() << "[ms] falling back to default scheduler on "
                             << "loop " << pipelineLoop.getLoc() << "\n");

      // Emit fallback status to stderr for batch SMS enablement testing.
      llvm::errs() << "[MS_STATUS] status=fallback"
                   << " function=" << msFuncName
                   << " loop=" << pipelineLoop.getLoc()
                   << " reason=" << msFailReason << "\n";
      llvm::errs().flush();

      msFallbackSeen = true;

      // Discard any partially installed SMS coordinate state and restore
      // the Default multibuffer resolution.
      msCoordinateMap.clear();
      msPipelineDepth = 0;
      numMultibuffer = defaultBuild->resolvedMultibuffer;

      if (msFailOnFallback) {
        revert();
        return failure();
      }

      schedulerMode = CVSchedulerMode::Default;
      // Default result is already in worklist / opToWorkItemMap / etc.
    }
  }

  // ---- Common post-partition pipeline ----
  if (failed(absorbMergerOpsIntoWorkItems())) {
    revert();
    return failure();
  }
  if (pipelineMode == CVPipelineMode::Skew &&
      failed(collectWorkspaceAllocsForPreload())) {
    revert();
    return failure();
  }
  if (failed(markOutputs())) {
    revert();
    return failure();
  }
  LLVM_DEBUG({
    for (auto item : worklist) {
      dbgs() << "WorkItem #" << item->id << ":\n";
      for (Operation *op : item->ops)
        op->dump();
      if (!item->localOutputs.empty())
        dbgs() << "\tLocal outputs:\n";
      for (auto p : item->localOutputs) {
        Value output = p.first;
        dbgs().indent(4) << output << '\n';
      }
      if (!item->yieldedOutputs.empty())
        dbgs() << "\tYield outputs:\n";
      for (auto [output, number] : item->yieldedOutputs)
        dbgs().indent(4) << output << " at " << number << '\n';
      if (!item->workspaceOutputs.empty())
        dbgs() << "\tWorkspace outputs:\n";
      for (auto output : item->workspaceOutputs) {
        dbgs().indent(4) << *output << '\n';
      }
    }
  });

  // Reject partitions migrateOps cannot realize before constructing the
  // replacement loops. Restore the checkpoint on failure so the constructor's
  // clone and any counter preprocessing do not survive the fallback.
  if (failed(checkWorkItemDependencies())) {
    revert();
    return failure();
  }

  // Preload pipeline reuse workitems with cvpipeline.
  if (pipelineMode == CVPipelineMode::Skew) {
    if (failed(privatizeSharedCounterIterArgs())) {
      revert();
      return failure();
    }
    expandWorkspace(builder);
    return markScopesForPreload();
  }

  // The unroll pipeline also uses the expanded workspace slots.
  expandWorkspace(builder);

  if (failed(createNewLoops())) {
    revert();
    return failure();
  }

  LLVM_DEBUG(dbgs() << "\n\n[migrateOps] After createNewLoops:\n";
             newLoop->getParentOfType<func::FuncOp>()->dump());

  if (failed(migrateOps())) {
    revert();
    return failure();
  }

  pipelineLoop.replaceAllUsesWith(newLoop.getResults());

  LLVM_DEBUG(dbgs() << "\n\nAfter everything:\n";
             newLoop->getParentOfType<func::FuncOp>()->dump());
  if (failed(newLoop.verify())) {
    revert();
    return failure();
  }

  SmallVector<annotation::MarkOp> markOps;
  newLoop.walk([&](annotation::MarkOp markOp) {
    markOps.push_back(markOp);
    return WalkResult::advance();
  });
  if (failed(filterMarkOpsValuesInsideLoop(markOps, newLoop))) {
    revert();
    return failure();
  }

  pipelineLoop->erase();
  checkpoint->erase();
  return success();
}

void CVPipeliningPass::runOnOperation() {
  func::FuncOp func = getOperation();
  SmallVector<scf::ForOp> pipelineCandidates;

  if (this->setDepthInUnrollMode == 1 || this->setDepthInUnrollMode == 0)
    return;

  // Disable CVP once batchmatmul is found
  SmallVector<func::FuncOp> funcOps{func};
  if (hasBatchMatmulLoopInAicFuncs(funcOps))
    return;

  // We want to work on the innermost loop first, so post order walk
  func->walk<WalkOrder::PostOrder>([&pipelineCandidates](scf::ForOp loop) {
    pipelineCandidates.push_back(loop);
  });

  DenseSet<scf::ForOp> pipelinedNest;
  for (auto loop : pipelineCandidates) {
    // Don't attempt pipeline if nested loop succeeded already
    if (pipelinedNest.contains(loop) || hivm::containsBlockingShmemOp(loop))
      continue;

    auto parentLoop = loop->getParentOfType<scf::ForOp>();
    CVPipelineImpl impl(loop, this->setDepthInUnrollMode, this->pipelineMode,
                        this->enableLazyLoading, this->schedulerMode,
                        this->bypassShapeRegistry, this->enablePreload,
                        this->smsFailOnFallback);

    // Mark all parent loops to not attempt pipelining to save compile time
    if (impl.run().succeeded())
      while (parentLoop) {
        pipelinedNest.insert(parentLoop);
        parentLoop = parentLoop->getParentOfType<scf::ForOp>();
      }
    else if (this->smsFailOnFallback && impl.sawMsFallback()) {
      signalPassFailure();
      return;
    }
  }

  removeWorkspaceMultiBufferMarks(func);
}

std::unique_ptr<Pass>
hivm::createCVPipeliningPass(const CVPipeliningOptions &options) {
  return std::make_unique<CVPipeliningPass>(options);
}
} // namespace mlir
