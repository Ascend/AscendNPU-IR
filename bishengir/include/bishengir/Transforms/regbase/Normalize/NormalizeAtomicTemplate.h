//===- NormalizeAtomicTemplate.h -------------------------------*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

#ifndef BISHENGIR_TRANSFORMS_REGBASE_NORMALIZE_NORMALIZEATOMICTEMPLATE_H
#define BISHENGIR_TRANSFORMS_REGBASE_NORMALIZE_NORMALIZEATOMICTEMPLATE_H

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include <optional>

namespace mlir {

/// Inserts `sync_block_lock` where the guard is constructed. The destructor
/// inserts the matching `sync_block_unlock` at the insertion point active at
/// that moment, then restores the insertion point captured at construction.
/// An outer guard can therefore be constructed before a GM snapshot and
/// destroyed after `closeVectorAtomicScope`: that call leaves the insertion
/// point just after the scope, and the unlock lands there.
struct SyncBlockLockGuard {
  hivm::CreateSyncBlockLockOp createdLock;
  OpBuilder &builder;
  OpBuilder::InsertionGuard guard;

  SyncBlockLockGuard(OpBuilder &builder, Location loc)
      : builder(builder), guard(builder) {
    createdLock = hivm::createSyncBlockLockVar(builder, loc);
    hivm::createSyncBlockLock(builder, loc, createdLock.getResult(),
                              hivm::SyncBlockLockOrdering::Unordered);
  }

  ~SyncBlockLockGuard() {
    hivm::createSyncBlockUnlock(builder, createdLock.getLoc(),
                                createdLock.getResult(),
                                hivm::SyncBlockLockOrdering::Unordered);
  }
};

inline constexpr llvm::StringLiteral kAtomicAlreadySync = "already_sync";

/// Unmatched `sync_block_lock` in this block, or in a block that contains an
/// ancestor of `anchor`.
inline bool isInsideSyncBlockCriticalRegion(Operation *anchor) {
  for (Operation *current = anchor; current;) {
    Block *block = current->getBlock();
    if (!block)
      return false;

    int openLocks = 0;
    bool found = false;
    for (Operation &iter : *block) {
      if (&iter == current) {
        found = true;
        break;
      }
      if (isa<hivm::SyncBlockLockOp>(iter))
        ++openLocks;
      else if (isa<hivm::SyncBlockUnlockOp>(iter) && openLocks > 0)
        --openLocks;
    }
    if (!found)
      return false;
    if (openLocks > 0)
      return true;
    current = block->getParentOp();
  }
  return false;
}

inline Value getAtomicSnapshotBuffer(Operation *snapshotOp) {
  if (auto copyOp = dyn_cast<memref::CopyOp>(snapshotOp))
    return copyOp.getTarget();
  if (auto loadOp = dyn_cast<hivm::LoadOp>(snapshotOp))
    return loadOp.getDst();
  return nullptr;
}

inline bool atomicSnapshotHasReturnedUsers(Operation *snapshotOp) {
  Value buffer = getAtomicSnapshotBuffer(snapshotOp);
  if (!buffer)
    return false;
  return llvm::range_size(buffer.getUsers()) > 1;
}

/// Preceding `memref.copy` or `hivm.load` of `gmTarget` whose destination is
/// still used as the returned old GM value.
inline Operation *findReturnedValueSnapshotOp(Operation *atomicOp,
                                              Value gmTarget) {
  for (Operation *op = atomicOp->getPrevNode(); op; op = op->getPrevNode()) {
    if (auto copyOp = dyn_cast<memref::CopyOp>(op)) {
      if (copyOp.getSource() == gmTarget)
        return copyOp;
    }
    if (auto loadOp = dyn_cast<hivm::LoadOp>(op)) {
      if (loadOp.getSrc() == gmTarget)
        return loadOp;
    }
  }
  return nullptr;
}

/// Where the critical section starts. A CAS result is the value loaded during
/// decomposition, so the section starts at the op. A separate GM snapshot
/// that is the returned value must be inside the same section.
inline Operation *atomicSyncStart(Operation *atomicOp, Value gmTarget,
                                  bool hasResult) {
  if (!hasResult) {
    if (Operation *snapshot = findReturnedValueSnapshotOp(atomicOp, gmTarget))
      if (atomicSnapshotHasReturnedUsers(snapshot))
        return snapshot;
  }
  return atomicOp;
}

inline bool atomicNeedsNewLock(Operation *atomicOp) {
  return !atomicOp->hasAttr(kAtomicAlreadySync) &&
         !isInsideSyncBlockCriticalRegion(atomicOp);
}

/// Software atomic lowering runs on the vector core. The scope keeps the
/// staging copies out of a mix kernel's cube clone: an unscoped local
/// `memref.copy` is `CUBE_OR_VECTOR`, and after the split it becomes a
/// `cbuf` to `cbuf` copy that `CopyOp::getPipe` cannot classify.
///
/// A scope op plus the insertion point immediately after it. The builder is
/// left inside the body. Nothing here is destroyed with the object: call
/// `closeVectorAtomicScope` after `scope.return`, or `abandonVectorAtomicScope`
/// when the match fails. A failed match must not leave the scope behind. The
/// greedy driver would rebuild it on every iteration, give up before
/// `checkIsLegalAtomicOp`, and drop the diagnostic for a store that survived.
struct VectorAtomicScope {
  scope::ScopeOp scopeOp;
  OpBuilder::InsertPoint afterScope;
};

inline VectorAtomicScope openVectorAtomicScope(PatternRewriter &rewriter,
                                               Location loc,
                                               TypeRange resultTypes) {
  VectorAtomicScope opened;
  opened.scopeOp = rewriter.create<scope::ScopeOp>(loc, resultTypes);
  opened.scopeOp->setAttr(
      hivm::TCoreTypeAttr::name,
      hivm::TCoreTypeAttr::get(rewriter.getContext(), hivm::TCoreType::VECTOR));
  // Allow FlattenOps/PropagateReshape to run despite skip-scope: collapsing
  // multi-rank shapes in this critical section reduces padded UB usage.
  opened.scopeOp->setAttr(hivm::AllowFlattenAttr::name, rewriter.getUnitAttr());
  opened.afterScope = rewriter.saveInsertionPoint();
  rewriter.createBlock(&opened.scopeOp.getRegion());
  rewriter.setInsertionPointToStart(opened.scopeOp.getBody());
  return opened;
}

/// `scope.return` is in place. Put the builder back just after the scope.
inline void closeVectorAtomicScope(PatternRewriter &rewriter,
                                   VectorAtomicScope scope) {
  rewriter.restoreInsertionPoint(scope.afterScope);
}

/// Erase an unfinished scope and return `result`. The builder is moved back
/// to just after the scope first, so the insertion point stays valid.
inline LogicalResult abandonVectorAtomicScope(PatternRewriter &rewriter,
                                              VectorAtomicScope scope,
                                              LogicalResult result) {
  rewriter.restoreInsertionPoint(scope.afterScope);
  rewriter.eraseOp(scope.scopeOp);
  return result;
}

/// Static backing allocation for a GM destination that may be a dynamic
/// subview or expand_shape.
///
/// `sBuffer` is used for tensor conversion, while `dBuffer` has the same
/// logical shape as the original GM memref:
///   static GM:        dBuffer == sBuffer
///   dynamic subview:  dBuffer = subview(sBuffer, sizes/strides from GM)
struct StaticSizedBuffer {
  TypedValue<MemRefType> dBuffer;
  TypedValue<MemRefType> sBuffer;

  StaticSizedBuffer(OpBuilder &builder, Location loc,
                    TypedValue<MemRefType> gmMemrefSource)
      : builder(builder), loc(loc), gmMemrefSource(gmMemrefSource) {
    const Type elemType = gmMemrefSource.getType().getElementType();

    if (gmMemrefSource.getType().hasStaticShape()) {
      const MemRefType rawMemref =
          MemRefType::get(gmMemrefSource.getType().getShape(), elemType);
      dBuffer = sBuffer = builder.create<memref::AllocOp>(loc, rawMemref);
      return;
    }

    MemRefType baseType;
    if (!resolveStaticBase(baseType)) {
      valid = false;
      return;
    }
    sBuffer = builder.create<memref::AllocOp>(
        loc, MemRefType::get(baseType.getShape(), elemType));
    FailureOr<TypedValue<MemRefType>> maybeDBuffer = buildMemrefView(sBuffer);
    if (failed(maybeDBuffer)) {
      valid = false;
      return;
    }
    dBuffer = *maybeDBuffer;
  }

  bool isValid() const { return valid; }

  void copyMemrefIntoBuffer(TypedValue<MemRefType> memref) {
    builder.create<memref::CopyOp>(loc, memref, dBuffer);
  }

  /// Stages a memref or tensor atomic input into the static-sized buffer.
  ///
  /// Atomic ops are expected to have identical `ins` and `outs` shapes. The
  /// staged tile is materialized into `dBuffer`, while compute uses the full
  /// static `sBuffer` view via `toStaticTensor()`.
  FailureOr<TypedValue<TensorType>> stageInput(Value input) {
    if (auto memref = dyn_cast<TypedValue<MemRefType>>(input)) {
      copyMemrefIntoBuffer(memref);
      return toStaticTensor();
    }
    auto tensor = dyn_cast<TypedValue<TensorType>>(input);
    if (!tensor)
      return failure();

    builder.create<bufferization::MaterializeInDestinationOp>(
        loc, Type(), tensor, dBuffer, /*restrict=*/false, /*writable=*/true);
    return toStaticTensor();
  }

  /// Tensor view of the full static staging allocation.
  TypedValue<TensorType> toStaticTensor() {
    return builder
        .create<bufferization::ToTensorOp>(loc, sBuffer, /*restrict=*/true,
                                           /*writable=*/true)
        .getResult();
  }

  /// Tensor view matching the GM destination shape (`ins` == `outs`).
  TypedValue<TensorType> toLogicalTensor() {
    return builder
        .create<bufferization::ToTensorOp>(loc, dBuffer, /*restrict=*/true,
                                           /*writable=*/true)
        .getResult();
  }

  void storeBack(TypedValue<TensorType> tensorSrc) {
    if (memrefViewChain.empty()) {
      builder.create<bufferization::MaterializeInDestinationOp>(
          loc, Type(), tensorSrc, gmMemrefSource, /*restrict=*/false,
          /*writable=*/true);
      return;
    }
    FailureOr<TypedValue<TensorType>> maybeView = buildTensorView(tensorSrc);
    if (failed(maybeView))
      return;
    builder.create<bufferization::MaterializeInDestinationOp>(
        loc, Type(), *maybeView, gmMemrefSource, /*restrict=*/false,
        /*writable=*/true);
  }

private:
  /// Walks up static base -> GM destination chain of memref.subview,
  /// memref.expand_shape, memref.collapse_shape (whether static or dynamic),
  /// until it reaches a static memref, recording in memrefViewChain for later
  /// replay.
  bool resolveStaticBase(MemRefType &baseType) {
    Value current = gmMemrefSource;
    SmallVector<Operation *, 4> topDown;
    while (true) {
      Operation *defOp = current.getDefiningOp();
      if (auto mt = dyn_cast<MemRefType>(current.getType()))
        if (mt.hasStaticShape()) {
          baseType = mt;
          break;
        }
      if (defOp && isa<memref::SubViewOp, memref::ExpandShapeOp,
                       memref::CollapseShapeOp>(defOp)) {
        topDown.push_back(defOp);
        current = defOp->getOperand(0);
        continue;
      }
      return false;
    }
    memrefViewChain.assign(topDown.rbegin(), topDown.rend());
    return true;
  }

  /// Replays the recorded memrefViewChain on a given memref source -
  /// re-creating each step as a memref op, using recorded size/stride with rezo
  /// offset for subview, and reassociation indices for expand shape.
  ///
  /// It returns dBuffer, a view of sBuffer with the same logical shape of GM
  /// destination.
  FailureOr<TypedValue<MemRefType>> buildMemrefView(Value source) {
    Value current = source;
    for (Operation *step : memrefViewChain) {
      if (auto subview = dyn_cast<memref::SubViewOp>(step)) {
        SmallVector<OpFoldResult> zeroOffsets(
            current.getType().cast<MemRefType>().getRank(),
            builder.getI64IntegerAttr(0));
        current = builder.create<memref::SubViewOp>(
            loc, cast<TypedValue<MemRefType>>(current), zeroOffsets,
            subview.getMixedSizes(), subview.getMixedStrides());
        continue;
      }
      if (auto expand = dyn_cast<memref::ExpandShapeOp>(step)) {
        auto outputShape = getMixedValues(expand.getStaticOutputShape(),
                                          expand.getOutputShape(), builder);
        auto maybeType = memref::ExpandShapeOp::computeExpandedType(
            current.getType().cast<MemRefType>(),
            expand.getResultType().getShape(),
            expand.getReassociationIndices());
        if (failed(maybeType))
          return failure();
        current = builder.create<memref::ExpandShapeOp>(
            loc, *maybeType, cast<TypedValue<MemRefType>>(current),
            expand.getReassociationIndices(), outputShape);
        continue;
      }
      if (auto collapse = dyn_cast<memref::CollapseShapeOp>(step)) {
        current = builder.create<memref::CollapseShapeOp>(
            loc, cast<TypedValue<MemRefType>>(current),
            collapse.getReassociationIndices());
        continue;
      }
      return failure();
    }
    return cast<TypedValue<MemRefType>>(current);
  }

  /// Replays the recorded memrefViewChain on a given tensor source - mapping
  /// each memref step to its tensor uquivalent, using the memref's result
  /// shapes at each step.
  ///
  /// It returns tensor view with the same logical shape of GM destination.
  FailureOr<TypedValue<TensorType>> buildTensorView(Value source) {
    Value current = source;
    for (Operation *step : memrefViewChain) {
      if (auto subview = dyn_cast<memref::SubViewOp>(step)) {
        SmallVector<OpFoldResult> zeroOffsets(
            current.getType().cast<RankedTensorType>().getRank(),
            builder.getI64IntegerAttr(0));
        current = builder.create<tensor::ExtractSliceOp>(
            loc, cast<TypedValue<TensorType>>(current), zeroOffsets,
            subview.getMixedSizes(), subview.getMixedStrides());
        continue;
      }
      if (auto expand = dyn_cast<memref::ExpandShapeOp>(step)) {
        auto outputShape = getMixedValues(expand.getStaticOutputShape(),
                                          expand.getOutputShape(), builder);
        auto resultType =
            RankedTensorType::get(expand.getResultType().getShape(),
                                  expand.getResultType().getElementType());
        current = builder.create<tensor::ExpandShapeOp>(
            loc, resultType, cast<TypedValue<TensorType>>(current),
            expand.getReassociationIndices(), outputShape);
        continue;
      }
      if (auto collapse = dyn_cast<memref::CollapseShapeOp>(step)) {
        auto resultType =
            RankedTensorType::get(collapse.getResultType().getShape(),
                                  collapse.getResultType().getElementType());
        current = builder.create<tensor::CollapseShapeOp>(
            loc, resultType, cast<TypedValue<TensorType>>(current),
            collapse.getReassociationIndices());
        continue;
      }
      return failure();
    }
    return cast<TypedValue<TensorType>>(current);
  }

  OpBuilder &builder;
  const Location loc;

  const TypedValue<MemRefType> gmMemrefSource;
  SmallVector<Operation *, 4> memrefViewChain;
  bool valid = true;
};

/// If `input` is a `bufferization.to_memref`, return its source tensor so
/// decomposition can stage UB via `materialize_in_destination` instead of
/// `memref.copy`. The `to_memref` is erased after the atomic op is removed.
inline Value resolveAtomicInput(Value input) {
  if (auto toMemref = input.getDefiningOp<bufferization::ToMemrefOp>())
    return toMemref.getTensor();
  return input;
}

/// `input` is a Value copied before the consuming atomic op is erased.
/// An `OperandRange` into that op dangles after `eraseOp` or `replaceOp`.
inline void eraseToMemrefIfUnused(Value input, PatternRewriter &rewriter) {
  if (auto toMemref = input.getDefiningOp<bufferization::ToMemrefOp>())
    if (toMemref->use_empty())
      rewriter.eraseOp(toMemref);
}

/// FP8 atomic arithmetic is evaluated in FP32, then cast back before storing.
inline bool isAtomicElementFp8(ShapedType st) {
  auto t = dyn_cast<FloatType>(st.getElementType());
  return t && t.getWidth() == 8;
}

template <typename Traits>
inline Value castAtomicOpToF32IfFp8(PatternRewriter &rewriter, Location loc,
                                    Value sourceTensor, ShapedType originalType,
                                    bool isForward) {
  if (!isAtomicElementFp8(originalType))
    return sourceTensor;

  Type srcType = originalType.getElementType();
  Type targetType = rewriter.getF32Type();
  return Traits::createCastOp(rewriter, loc, sourceTensor,
                              isForward ? targetType : srcType,
                              CastRoundKind::RInt);
}

template <typename AtomicKindTy>
inline std::optional<BinaryKind>
lookupAtomicKindToBinary(const llvm::DenseMap<AtomicKindTy, BinaryKind> &map,
                         AtomicKindTy kind) {
  auto it = map.find(kind);
  if (it == map.end())
    return std::nullopt;
  return it->second;
}

template <typename AtomicKindTy>
inline std::optional<BinaryKind>
mapAlwaysSoftwareAtomicKindToBinary(AtomicKindTy kind) {
  static const llvm::DenseMap<AtomicKindTy, BinaryKind> kindToBinary = {
      {AtomicKindTy::AND, BinaryKind::And},
      {AtomicKindTy::OR, BinaryKind::Or},
      {AtomicKindTy::XOR, BinaryKind::Xor},
      {AtomicKindTy::UMAX, BinaryKind::MaxUnsigned},
      {AtomicKindTy::UMIN, BinaryKind::MinUnsigned},
  };

  return lookupAtomicKindToBinary(kindToBinary, kind);
}

template <typename AtomicKindTy>
inline std::optional<BinaryKind>
mapNativeUnsupportedAtomicKindToBinary(AtomicKindTy kind) {
  static const llvm::DenseMap<AtomicKindTy, BinaryKind> kindToBinary = {
      {AtomicKindTy::ADD, BinaryKind::Add},
      {AtomicKindTy::MAX, BinaryKind::MaxSigned},
      {AtomicKindTy::MIN, BinaryKind::MinSigned},
  };

  return lookupAtomicKindToBinary(kindToBinary, kind);
}

/// Software lowering of an elementwise atomic store:
///
///   GM = kind(GM, input)
///
/// FP8 evaluates the binary in FP32 and casts the tile back before storing.
/// ADD/MAX/MIN that the target implements in hardware never reach this
/// pattern. The op has no result; a caller that needs the old GM value has
/// already copied it out, and that copy has to share the critical section.
template <typename StoreOpTy, typename Traits>
struct NormalizeAtomicStoreElemwise : public OpRewritePattern<StoreOpTy> {
  using OpRewritePattern<StoreOpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(StoreOpTy op,
                                PatternRewriter &rewriter) const override {
    if (!Traits::shouldDecomposeStore(op))
      return failure();

    Location loc = op->getLoc();

    // One DPS input and one GM output. Peel a `to_memref` so a tensor input
    // is staged with `materialize_in_destination`; a memref input is copied.
    if (op.getDpsInputs().empty() || op.getDpsInits().empty())
      return rewriter.notifyMatchFailure(op, "expected store input and output");

    Value ubInput = op.getDpsInputs().front();
    Value resolvedUbInput = resolveAtomicInput(ubInput);
    TypedValue<MemRefType> gmMemref =
        dyn_cast<TypedValue<MemRefType>>(op.getDpsInits().front());
    if (!gmMemref)
      return rewriter.notifyMatchFailure(op, "expected memref store output");

    // Open the lock in front of a preceding GM snapshot when that snapshot is
    // the old value the caller still uses. The unlock follows the scope.
    // Preparing the incoming tile does not read GM, so it stays outside the
    // lock unless this snapshot forced the lock to open first.
    Operation *syncStart = atomicSyncStart(op, gmMemref, /*hasResult=*/false);
    const bool needLock = atomicNeedsNewLock(op);
    std::optional<SyncBlockLockGuard> lock;
    if (needLock && syncStart != op.getOperation()) {
      rewriter.setInsertionPoint(syncStart);
      lock.emplace(rewriter, loc);
    }
    rewriter.setInsertionPointAfter(op);

    // No scope results: the update is visible only through GM.
    VectorAtomicScope atomicScope =
        openVectorAtomicScope(rewriter, loc, TypeRange{});

    // Stage the incoming tile in a static buffer. A dynamic GM destination
    // is replayed as a subview or reshape of that buffer, which gives the
    // binary a static shape. Widen an FP8 tile to FP32 for the binary.
    StaticSizedBuffer rhsBuffer(rewriter, loc, gmMemref);
    if (!rhsBuffer.isValid())
      return abandonVectorAtomicScope(
          rewriter, atomicScope,
          rewriter.notifyMatchFailure(
              op, "expected dynamic GM memref to be a static subview"));
    FailureOr<TypedValue<TensorType>> maybeRhsTensor =
        rhsBuffer.stageInput(resolvedUbInput);
    if (failed(maybeRhsTensor))
      return abandonVectorAtomicScope(
          rewriter, atomicScope,
          rewriter.notifyMatchFailure(op, "expected memref or tensor input"));

    Value rhsTensor = castAtomicOpToF32IfFp8<Traits>(
        rewriter, loc, *maybeRhsTensor, gmMemref.getType(),
        /*isForward=*/true);
    // The GM tile needs its own buffer. The binary reads it together with
    // the incoming value.
    StaticSizedBuffer lhsBuffer(rewriter, loc, gmMemref);
    if (!lhsBuffer.isValid())
      return abandonVectorAtomicScope(
          rewriter, atomicScope,
          rewriter.notifyMatchFailure(
              op, "expected dynamic GM memref to be a static subview"));

    auto readModifyWrite = [&]() {
      // Read the current GM tile and widen FP8 before the binary.
      rewriter.create<memref::CopyOp>(loc, gmMemref, lhsBuffer.dBuffer);
      Value lhsTensor = castAtomicOpToF32IfFp8<Traits>(
          rewriter, loc, lhsBuffer.toStaticTensor(), gmMemref.getType(),
          /*isForward=*/true);
      // `kind(lhs, rhs)` writes a fresh tensor. Reusing the loaded tile as
      // outs would replace the value the binary is reading.
      Value binOpResultBuffer = rewriter.create<tensor::EmptyOp>(
          loc, lhsTensor.getType(), ValueRange({}));
      FailureOr<Value> maybeResult = Traits::createStoreBinary(
          rewriter, loc, op, lhsTensor, rhsTensor, binOpResultBuffer);
      if (failed(maybeResult))
        return failure();
      // Cast an FP32 result back to the GM element type, then store the
      // tile. `storeBack` rebuilds a dynamic subview or reshape so the
      // write covers the original GM view, not the padded static tile.
      Value result = castAtomicOpToF32IfFp8<Traits>(rewriter, loc, *maybeResult,
                                                    gmMemref.getType(),
                                                    /*isForward=*/false);
      auto resultTensor = dyn_cast<TypedValue<TensorType>>(result);
      if (!resultTensor)
        return rewriter.notifyMatchFailure(op, "expected tensor result");
      lhsBuffer.storeBack(resultTensor);
      return success();
    };

    LogicalResult rmwStatus = success();
    {
      // This lock ends before `scope.return`, so its unlock stays in the
      // body. Skip it when the snapshot lock above already covers the
      // update, or when the op is already inside a critical section.
      // Abandon the scope only after this guard is destroyed: its unlock is
      // emitted into the body and is erased with the scope.
      std::optional<SyncBlockLockGuard> innerLock;
      if (needLock && !lock)
        innerLock.emplace(rewriter, loc);
      rmwStatus = readModifyWrite();
    }
    if (failed(rmwStatus))
      return abandonVectorAtomicScope(rewriter, atomicScope, failure());
    rewriter.create<scope::ReturnOp>(loc);
    closeVectorAtomicScope(rewriter, atomicScope);

    rewriter.eraseOp(op);
    eraseToMemrefIfUnused(ubInput, rewriter);
    return success();
  }
};

/// Software compare-and-swap:
///
///   old = GM
///   GM = (old == compare) ? newValue : old
///
/// The select writes a fresh `tensor.empty`. When the op has a result, that
/// result is `old` and still holds the pre-swap value. FP8 compares the two
/// sides after widening them to FP32; the value stored back is not cast.
template <typename AtomicCasOpTy, typename Traits>
struct NormalizeAtomicCASTemplate : public OpRewritePattern<AtomicCasOpTy> {
  using OpRewritePattern<AtomicCasOpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(AtomicCasOpTy op,
                                PatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    // Inputs are (compare, newValue). The single output is the GM location.
    auto srcOperands = op.getODSOperands(0);
    auto dstOperands = op.getODSOperands(1);
    if (srcOperands.size() < 2 || dstOperands.empty())
      return rewriter.notifyMatchFailure(op, "expected CAS source and output");

    // Copies of the operands. `srcOperands` is a view into this op and dangles
    // after it is erased. A shared `to_memref` is erased once.
    Value compareInput = srcOperands[0];
    Value storeInput = srcOperands[1];

    TypedValue<MemRefType> gmMemref =
        dyn_cast<TypedValue<MemRefType>>(dstOperands.front());
    if (!gmMemref)
      return rewriter.notifyMatchFailure(op, "expected memref CAS output");

    // A result is the GM value loaded below, so the critical section starts
    // at this op. Without a result, a preceding snapshot that the caller
    // still reads has to be inside the same section; its lock then unlocks
    // after the scope.
    const bool hasReturn = !op->getResults().empty();
    Operation *syncStart = atomicSyncStart(op, gmMemref, hasReturn);
    const bool needLock = atomicNeedsNewLock(op);
    std::optional<SyncBlockLockGuard> lock;
    if (needLock && syncStart != op.getOperation()) {
      rewriter.setInsertionPoint(syncStart);
      lock.emplace(rewriter, loc);
    }
    rewriter.setInsertionPointAfter(op);

    // With a result, the scope yields the loaded old value and that yield
    // replaces this op. The tensor itself does not escape the body.
    VectorAtomicScope atomicScope = openVectorAtomicScope(
        rewriter, loc,
        hasReturn ? TypeRange(op->getResultTypes()) : TypeRange{});
    scope::ScopeOp scopeOp = atomicScope.scopeOp;

    // One static tile for the compare value, one for the value to store,
    // and one for the GM snapshot. Compare and new value do not read GM,
    // so they are staged before the lock. Each `to_memref` is peeled first.
    StaticSizedBuffer comparingBuffer(rewriter, loc, gmMemref);
    StaticSizedBuffer storingBuffer(rewriter, loc, gmMemref);
    StaticSizedBuffer gmValBuffer(rewriter, loc, gmMemref);
    if (!comparingBuffer.isValid() || !storingBuffer.isValid() ||
        !gmValBuffer.isValid())
      return abandonVectorAtomicScope(
          rewriter, atomicScope,
          rewriter.notifyMatchFailure(
              op, "expected dynamic GM memref to be a static subview"));

    FailureOr<TypedValue<TensorType>> maybeComparingTensor =
        comparingBuffer.stageInput(resolveAtomicInput(compareInput));
    FailureOr<TypedValue<TensorType>> maybeStoringTensor =
        storingBuffer.stageInput(resolveAtomicInput(storeInput));
    if (failed(maybeComparingTensor) || failed(maybeStoringTensor))
      return abandonVectorAtomicScope(
          rewriter, atomicScope,
          rewriter.notifyMatchFailure(op,
                                      "expected memref or tensor CAS inputs"));

    Value loadedValue;
    auto compareAndSwap = [&]() -> LogicalResult {
      // Snapshot GM. This tensor is the returned old value and the false
      // arm of the select, so it is still read after the select runs.
      rewriter.create<memref::CopyOp>(loc, gmMemref, gmValBuffer.dBuffer);
      const TypedValue<TensorType> gmValTensor = gmValBuffer.toStaticTensor();
      if (hasReturn) {
        Type resultType = op->getResult(0).getType();
        Value candidate = gmValTensor;
        // A dynamic GM view is staged in a larger static tile. Return the
        // logical destination shape when that differs from the static tile.
        if (candidate.getType() != resultType)
          candidate = gmValBuffer.toLogicalTensor();
        if (candidate.getType() != resultType)
          return rewriter.notifyMatchFailure(
              op, "loaded GM value type does not match CAS result");
        loadedValue = candidate;
      }

      // Equality is evaluated in FP32 for FP8. The predicate is not cast
      // back: select consumes it directly.
      Value cmpResult = Traits::createCmpOp(
          rewriter, loc,
          castAtomicOpToF32IfFp8<Traits>(rewriter, loc, gmValTensor,
                                         gmValTensor.getType(),
                                         /*isForward=*/true),
          castAtomicOpToF32IfFp8<Traits>(rewriter, loc, *maybeComparingTensor,
                                         gmValTensor.getType(),
                                         /*isForward=*/true),
          CompareKind::EQ);
      // Select must not write the loaded tensor. The caller inserts that
      // old value into an accumulator, and a later hoist of
      // `to_tensor -> insert_slice -> yield` would make the accumulator and
      // this outs the same memref. One-shot would then no longer see a
      // read of the pre-swap value.
      Value selectOut = rewriter.create<tensor::EmptyOp>(
          loc, gmValTensor.getType(), ValueRange{});
      Value selectedResult =
          Traits::createSelectOp(rewriter, loc, cmpResult, *maybeStoringTensor,
                                 gmValTensor, selectOut);
      auto selectedResultTensor =
          dyn_cast<TypedValue<TensorType>>(selectedResult);
      if (!selectedResultTensor)
        return rewriter.notifyMatchFailure(op, "expected tensor select result");
      // Write the chosen tile to the original GM view.
      gmValBuffer.storeBack(selectedResultTensor);
      return success();
    };

    LogicalResult casStatus = success();
    {
      // Ends before `scope.return`, so the unlock stays in the body. The
      // snapshot lock above already covers this read-modify-write when it
      // was opened. Abandon the scope only after this guard is destroyed.
      std::optional<SyncBlockLockGuard> innerLock;
      if (needLock && !lock)
        innerLock.emplace(rewriter, loc);
      casStatus = compareAndSwap();
    }
    if (failed(casStatus))
      return abandonVectorAtomicScope(rewriter, atomicScope, failure());
    if (hasReturn)
      rewriter.create<scope::ReturnOp>(loc, loadedValue);
    else
      rewriter.create<scope::ReturnOp>(loc);
    closeVectorAtomicScope(rewriter, atomicScope);

    // Replace the op with the scope result. Erase it when the only effect is
    // the GM update.
    if (hasReturn)
      rewriter.replaceOp(op, scopeOp.getResults());
    else
      rewriter.eraseOp(op);
    eraseToMemrefIfUnused(compareInput, rewriter);
    if (compareInput != storeInput)
      eraseToMemrefIfUnused(storeInput, rewriter);
    return success();
  }
};

/// Software exchange of one tile:
///
///   old = GM
///   GM = input
///   input = old    // memref input only
///
/// The three copies share one critical section, so neither side is observable
/// half-updated. A tensor input has nowhere to receive the old tile; the op
/// result carries it instead. There is no FP8 cast: both sides already have
/// the GM element type.
template <typename AtomicXchgOpTy, typename Traits>
struct NormalizeAtomicXCHGTemplate : public OpRewritePattern<AtomicXchgOpTy> {
  using OpRewritePattern<AtomicXchgOpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(AtomicXchgOpTy op,
                                PatternRewriter &rewriter) const override {
    rewriter.setInsertionPointAfter(op);
    Location loc = op->getLoc();
    auto srcOperands = op.getODSOperands(0);
    auto dstOperands = op.getODSOperands(1);
    if (srcOperands.empty() || dstOperands.empty())
      return rewriter.notifyMatchFailure(op, "expected XCHG input and output");

    // Peel `to_memref`. The tensor path materializes straight into GM; the
    // memref path copies both ways. `rawInput` is a copy of the operand so it
    // stays valid after this op is erased.
    Value rawInput = srcOperands.front();
    Value ubInput = resolveAtomicInput(rawInput);
    TypedValue<MemRefType> ubMemref = dyn_cast<TypedValue<MemRefType>>(ubInput);
    TypedValue<TensorType> ubTensor = dyn_cast<TypedValue<TensorType>>(ubInput);
    TypedValue<MemRefType> gmMemref =
        dyn_cast<TypedValue<MemRefType>>(dstOperands.front());
    if ((!ubMemref && !ubTensor) || !gmMemref)
      return rewriter.notifyMatchFailure(op,
                                         "expected memref or tensor XCHG input "
                                         "and memref output");

    // With a result, the old value is the GM tile loaded below. Without one,
    // it is a snapshot copied before this op, and the lock has to open in
    // front of that copy. The matching unlock is emitted after the scope.
    const bool hasReturn = op->getNumResults() > 0;
    Operation *syncStart = atomicSyncStart(op, gmMemref, hasReturn);
    const bool needLock = atomicNeedsNewLock(op);
    const bool lockCoversSnapshot = needLock && syncStart != op.getOperation();
    Value outerLockVar;
    if (lockCoversSnapshot) {
      rewriter.setInsertionPoint(syncStart);
      outerLockVar = hivm::createSyncBlockLockVar(rewriter, loc).getResult();
      hivm::createSyncBlockLock(rewriter, loc, outerLockVar,
                                hivm::SyncBlockLockOrdering::Unordered);
      rewriter.setInsertionPointAfter(op);
    }

    // The scope yields the unpadded old tile when the op has a result.
    VectorAtomicScope atomicScope = openVectorAtomicScope(
        rewriter, loc,
        hasReturn ? TypeRange(op->getResultTypes()) : TypeRange{});
    scope::ScopeOp scopeOp = atomicScope.scopeOp;

    // Both buffers resolve the GM view to a static tile and fail the match
    // when that view is not a static subview or reshape chain. The copies
    // below keep the previous GM value in `tmpBuffer`.
    StaticSizedBuffer gmBuffer(rewriter, loc, gmMemref);
    StaticSizedBuffer tmpBuffer(rewriter, loc, gmMemref);
    if (!gmBuffer.isValid() || !tmpBuffer.isValid())
      return abandonVectorAtomicScope(
          rewriter, atomicScope,
          rewriter.notifyMatchFailure(
              op, "expected dynamic GM memref to be a static subview"));

    {
      // Ends before `scope.return`. The snapshot lock above already covers
      // these copies when it was opened.
      std::optional<SyncBlockLockGuard> lock;
      if (needLock && !lockCoversSnapshot)
        lock.emplace(rewriter, loc);
      // Save GM, then publish the input. A memref input also receives the
      // saved tile. A tensor input is only written to GM.
      rewriter.create<memref::CopyOp>(loc, gmMemref, tmpBuffer.dBuffer);
      if (ubMemref) {
        rewriter.create<memref::CopyOp>(loc, ubMemref, gmMemref);
        rewriter.create<memref::CopyOp>(loc, tmpBuffer.dBuffer, ubMemref);
      } else {
        rewriter.create<bufferization::MaterializeInDestinationOp>(
            loc, Type(), ubTensor, gmMemref, /*restrict=*/false,
            /*writable=*/true);
      }
    }
    // The logical view drops the padding of a dynamic GM destination.
    if (hasReturn)
      rewriter.create<scope::ReturnOp>(loc, tmpBuffer.toLogicalTensor());
    else
      rewriter.create<scope::ReturnOp>(loc);
    closeVectorAtomicScope(rewriter, atomicScope);

    if (hasReturn)
      rewriter.replaceOp(op, scopeOp.getResults());
    else
      rewriter.eraseOp(op);
    eraseToMemrefIfUnused(rawInput, rewriter);
    if (lockCoversSnapshot) {
      rewriter.setInsertionPointAfter(scopeOp);
      hivm::createSyncBlockUnlock(rewriter, loc, outerLockVar,
                                  hivm::SyncBlockLockOrdering::Unordered);
    }
    return success();
  }
};

} // namespace mlir

#endif // BISHENGIR_TRANSFORMS_REGBASE_NORMALIZE_NORMALIZEATOMICTEMPLATE_H
