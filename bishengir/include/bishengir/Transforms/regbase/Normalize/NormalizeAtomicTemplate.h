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
struct VectorAtomicScope {
  scope::ScopeOp scopeOp;
  OpBuilder::InsertionGuard guard;

  VectorAtomicScope(OpBuilder &builder, Location loc, TypeRange resultTypes)
      : scopeOp(builder.create<scope::ScopeOp>(loc, resultTypes)),
        guard(builder) {
    scopeOp->setAttr(hivm::TCoreTypeAttr::name,
                     hivm::TCoreTypeAttr::get(builder.getContext(),
                                              hivm::TCoreType::VECTOR));
    // Allow FlattenOps/PropagateReshape to run despite skip-scope: collapsing
    // multi-rank shapes in this critical section reduces padded UB usage.
    scopeOp->setAttr(hivm::AllowFlattenAttr::name, builder.getUnitAttr());
    builder.createBlock(&scopeOp.getRegion());
    builder.setInsertionPointToStart(scopeOp.getBody());
  }
};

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

/// Rewrites an atomic store with an elementwise update:
///   GM = atomic_kind(GM, UB)
///
/// For FP8, the binary is evaluated as:
///   result_fp8 = cast_fp8(binary(cast_f32(GM), cast_f32(UB))).
template <typename StoreOpTy, typename Traits>
struct NormalizeAtomicStoreElemwise : public OpRewritePattern<StoreOpTy> {
  using OpRewritePattern<StoreOpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(StoreOpTy op,
                                PatternRewriter &rewriter) const override {
    if (!Traits::shouldDecomposeStore(op))
      return failure();

    Location loc = op->getLoc();

    if (op.getDpsInputs().empty() || op.getDpsInits().empty())
      return rewriter.notifyMatchFailure(op, "expected store input and output");

    Value ubInput = op.getDpsInputs().front();
    Value resolvedUbInput = resolveAtomicInput(ubInput);
    TypedValue<MemRefType> gmMemref =
        dyn_cast<TypedValue<MemRefType>>(op.getDpsInits().front());
    if (!gmMemref)
      return rewriter.notifyMatchFailure(op, "expected memref store output");

    Operation *syncStart = atomicSyncStart(op, gmMemref, /*hasResult=*/false);
    const bool needLock = atomicNeedsNewLock(op);
    // A returned GM snapshot must sit inside the critical section. That lock
    // stays outside the vector scope so it also covers the snapshot.
    const bool lockCoversSnapshot = needLock && syncStart != op.getOperation();
    Value outerLockVar;
    if (lockCoversSnapshot) {
      rewriter.setInsertionPoint(syncStart);
      outerLockVar = hivm::createSyncBlockLockVar(rewriter, loc).getResult();
      hivm::createSyncBlockLock(rewriter, loc, outerLockVar,
                                hivm::SyncBlockLockOrdering::Unordered);
      rewriter.setInsertionPointAfter(op);
    } else {
      rewriter.setInsertionPointAfter(op);
    }

    scope::ScopeOp scopeOp;
    {
      VectorAtomicScope atomicScope(rewriter, loc, TypeRange{});
      scopeOp = atomicScope.scopeOp;

      StaticSizedBuffer rhsBuffer(rewriter, loc, gmMemref);
      if (!rhsBuffer.isValid())
        return rewriter.notifyMatchFailure(
            op, "expected dynamic GM memref to be a static subview");
      FailureOr<TypedValue<TensorType>> maybeRhsTensor =
          rhsBuffer.stageInput(resolvedUbInput);
      if (failed(maybeRhsTensor))
        return rewriter.notifyMatchFailure(op,
                                           "expected memref or tensor input");

      Value rhsTensor = castAtomicOpToF32IfFp8<Traits>(
          rewriter, loc, *maybeRhsTensor, gmMemref.getType(),
          /*isForward=*/true);
      StaticSizedBuffer lhsBuffer(rewriter, loc, gmMemref);
      if (!lhsBuffer.isValid())
        return rewriter.notifyMatchFailure(
            op, "expected dynamic GM memref to be a static subview");

      auto readModifyWrite = [&]() {
        rewriter.create<memref::CopyOp>(loc, gmMemref, lhsBuffer.dBuffer);
        Value lhsTensor = castAtomicOpToF32IfFp8<Traits>(
            rewriter, loc, lhsBuffer.toStaticTensor(), gmMemref.getType(),
            /*isForward=*/true);
        Value binOpResultBuffer = rewriter.create<tensor::EmptyOp>(
            loc, lhsTensor.getType(), ValueRange({}));
        FailureOr<Value> maybeResult = Traits::createStoreBinary(
            rewriter, loc, op, lhsTensor, rhsTensor, binOpResultBuffer);
        if (failed(maybeResult))
          return failure();
        Value result = castAtomicOpToF32IfFp8<Traits>(
            rewriter, loc, *maybeResult, gmMemref.getType(),
            /*isForward=*/false);
        auto resultTensor = dyn_cast<TypedValue<TensorType>>(result);
        if (!resultTensor)
          return rewriter.notifyMatchFailure(op, "expected tensor result");
        lhsBuffer.storeBack(resultTensor);
        return success();
      };

      {
        // An existing critical section, or a lock opened around a preceding
        // snapshot, already covers this update.
        std::optional<SyncBlockLockGuard> lock;
        if (needLock && !lockCoversSnapshot)
          lock.emplace(rewriter, loc);
        if (failed(readModifyWrite()))
          return failure();
      }
      rewriter.create<scope::ReturnOp>(loc);
    }

    rewriter.eraseOp(op);
    eraseToMemrefIfUnused(ubInput, rewriter);
    if (lockCoversSnapshot) {
      rewriter.setInsertionPointAfter(scopeOp);
      hivm::createSyncBlockUnlock(rewriter, loc, outerLockVar,
                                  hivm::SyncBlockLockOrdering::Unordered);
    }
    return success();
  }
};

/// Rewrites compare-and-swap:
///   old = GM
///   GM = (old == compare) ? store : old
///
/// Select writes a fresh `tensor.empty`. `old` is the loaded GM tensor, and
/// it stays intact when the op's result is that value. FP8 equality is
/// evaluated after widening both sides to FP32.
template <typename AtomicCasOpTy, typename Traits>
struct NormalizeAtomicCASTemplate : public OpRewritePattern<AtomicCasOpTy> {
  using OpRewritePattern<AtomicCasOpTy>::OpRewritePattern;

  LogicalResult matchAndRewrite(AtomicCasOpTy op,
                                PatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    auto srcOperands = op.getODSOperands(0);
    auto dstOperands = op.getODSOperands(1);
    if (srcOperands.size() < 2 || dstOperands.empty())
      return rewriter.notifyMatchFailure(op, "expected CAS source and output");

    TypedValue<MemRefType> gmMemref =
        dyn_cast<TypedValue<MemRefType>>(dstOperands.front());
    if (!gmMemref)
      return rewriter.notifyMatchFailure(op, "expected memref CAS output");

    const bool hasReturn = !op->getResults().empty();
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
    } else {
      rewriter.setInsertionPointAfter(op);
    }

    scope::ScopeOp scopeOp;
    {
      VectorAtomicScope atomicScope(rewriter, loc,
                                    hasReturn ? TypeRange(op->getResultTypes())
                                              : TypeRange{});
      scopeOp = atomicScope.scopeOp;

      StaticSizedBuffer comparingBuffer(rewriter, loc, gmMemref);
      StaticSizedBuffer storingBuffer(rewriter, loc, gmMemref);
      StaticSizedBuffer gmValBuffer(rewriter, loc, gmMemref);
      if (!comparingBuffer.isValid() || !storingBuffer.isValid() ||
          !gmValBuffer.isValid())
        return rewriter.notifyMatchFailure(
            op, "expected dynamic GM memref to be a static subview");

      FailureOr<TypedValue<TensorType>> maybeComparingTensor =
          comparingBuffer.stageInput(resolveAtomicInput(srcOperands[0]));
      FailureOr<TypedValue<TensorType>> maybeStoringTensor =
          storingBuffer.stageInput(resolveAtomicInput(srcOperands[1]));
      if (failed(maybeComparingTensor) || failed(maybeStoringTensor))
        return rewriter.notifyMatchFailure(
            op, "expected memref or tensor CAS inputs");

      Value loadedValue;
      auto compareAndSwap = [&]() -> LogicalResult {
        rewriter.create<memref::CopyOp>(loc, gmMemref, gmValBuffer.dBuffer);
        const TypedValue<TensorType> gmValTensor = gmValBuffer.toStaticTensor();
        if (hasReturn) {
          Type resultType = op->getResult(0).getType();
          Value candidate = gmValTensor;
          // Dynamic GM is staged in a static buffer. The returned old value
          // follows the logical destination shape, not the padded staging tile.
          if (candidate.getType() != resultType)
            candidate = gmValBuffer.toLogicalTensor();
          if (candidate.getType() != resultType)
            return rewriter.notifyMatchFailure(
                op, "loaded GM value type does not match CAS result");
          loadedValue = candidate;
        }

        Value cmpResult = Traits::createCmpOp(
            rewriter, loc,
            castAtomicOpToF32IfFp8<Traits>(rewriter, loc, gmValTensor,
                                           gmValTensor.getType(),
                                           /*isForward=*/true),
            castAtomicOpToF32IfFp8<Traits>(rewriter, loc, *maybeComparingTensor,
                                           gmValTensor.getType(),
                                           /*isForward=*/true),
            CompareKind::EQ);
        // The loaded tensor is the returned old value and is inserted into the
        // caller's accumulator. Select must not write that buffer: a later
        // hoist of `to_tensor -> insert_slice -> yield` would make the
        // accumulator and this outs the same memref, and one-shot would not
        // see a read of the pre-swap value.
        Value selectOut = rewriter.create<tensor::EmptyOp>(
            loc, gmValTensor.getType(), ValueRange{});
        Value selectedResult =
            Traits::createSelectOp(rewriter, loc, cmpResult,
                                   *maybeStoringTensor, gmValTensor, selectOut);
        auto selectedResultTensor =
            dyn_cast<TypedValue<TensorType>>(selectedResult);
        if (!selectedResultTensor)
          return rewriter.notifyMatchFailure(op,
                                             "expected tensor select result");
        gmValBuffer.storeBack(selectedResultTensor);
        return success();
      };

      {
        std::optional<SyncBlockLockGuard> lock;
        if (needLock && !lockCoversSnapshot)
          lock.emplace(rewriter, loc);
        if (failed(compareAndSwap()))
          return failure();
      }
      if (hasReturn)
        rewriter.create<scope::ReturnOp>(loc, loadedValue);
      else
        rewriter.create<scope::ReturnOp>(loc);
    }

    if (hasReturn)
      rewriter.replaceOp(op, scopeOp.getResults());
    else
      rewriter.eraseOp(op);
    eraseToMemrefIfUnused(srcOperands[0], rewriter);
    eraseToMemrefIfUnused(srcOperands[1], rewriter);
    if (lockCoversSnapshot) {
      rewriter.setInsertionPointAfter(scopeOp);
      hivm::createSyncBlockUnlock(rewriter, loc, outerLockVar,
                                  hivm::SyncBlockLockOrdering::Unordered);
    }
    return success();
  }
};

/// Rewrites atomic exchange:
///   old = GM; GM = UB; UB = old
///
/// The lock covers all three copies so no intermediate exchange state is
/// observable.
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

    Value ubInput = resolveAtomicInput(srcOperands.front());
    TypedValue<MemRefType> ubMemref = dyn_cast<TypedValue<MemRefType>>(ubInput);
    TypedValue<TensorType> ubTensor = dyn_cast<TypedValue<TensorType>>(ubInput);
    TypedValue<MemRefType> gmMemref =
        dyn_cast<TypedValue<MemRefType>>(dstOperands.front());
    if ((!ubMemref && !ubTensor) || !gmMemref)
      return rewriter.notifyMatchFailure(op,
                                         "expected memref or tensor XCHG input "
                                         "and memref output");

    const bool hasReturn = op->getNumResults() > 0;
    // The op result is the GM value loaded inside this lowering. A separate
    // preceding snapshot is the returned old value only when the op itself
    // has no result, and that copy must share this critical section.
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

    scope::ScopeOp scopeOp;
    {
      VectorAtomicScope atomicScope(rewriter, loc,
                                    hasReturn ? TypeRange(op->getResultTypes())
                                              : TypeRange{});
      scopeOp = atomicScope.scopeOp;

      StaticSizedBuffer gmBuffer(rewriter, loc, gmMemref);
      StaticSizedBuffer tmpBuffer(rewriter, loc, gmMemref);
      if (!gmBuffer.isValid() || !tmpBuffer.isValid())
        return rewriter.notifyMatchFailure(
            op, "expected dynamic GM memref to be a static subview");

      {
        // An existing critical section, or a lock opened around a preceding
        // snapshot, already covers these copies.
        std::optional<SyncBlockLockGuard> lock;
        if (needLock && !lockCoversSnapshot)
          lock.emplace(rewriter, loc);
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
      if (hasReturn)
        rewriter.create<scope::ReturnOp>(loc, tmpBuffer.toLogicalTensor());
      else
        rewriter.create<scope::ReturnOp>(loc);
    }

    if (hasReturn)
      rewriter.replaceOp(op, scopeOp.getResults());
    else
      rewriter.eraseOp(op);
    eraseToMemrefIfUnused(srcOperands.front(), rewriter);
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
