//===- NormalizeAtomic.cpp ----------------------------------*- C++ -*-===//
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

#include "bishengir/Dialect/HFusion/Transforms/regbase/NormalizePatterns.h"
#include "bishengir/Dialect/HFusion/Transforms/regbase/NormalizeTraitsBase.h"
#include "bishengir/Dialect/HFusion/Transforms/regbase/NormalizeUtils.h"
#include "bishengir/Transforms/regbase/Normalize/NormalizeAtomicTemplate.h"

namespace mlir::hfusion {
namespace NormalizeAtomicOps {
struct HFusionAtomicTraits : public NormalizeTraitsBase {
  static bool isHardwareSupported(Type dtype) {
    Type elemType = getElementTypeOrSelf(dtype);
    if (isa<Float16Type, Float32Type, BFloat16Type>(elemType))
      return true;

    auto intType = dyn_cast<IntegerType>(elemType);
    if (!intType)
      return false;

    unsigned width = intType.getWidth();
    return width == 8 || width == 16 || width == 32;
  }

  static std::optional<BinaryKind>
  getStoreDecompositionBinaryKind(hfusion::StoreOp op) {
    Type elemType = getElementTypeOrSelf(op.getOutputs()[0].getType());
    AtomicKind atomicKind = op.getAtomicKind();
    if (auto kind = mapAlwaysSoftwareAtomicKindToBinary(atomicKind))
      return kind;
    if (!isHardwareSupported(elemType))
      return mapNativeUnsupportedAtomicKindToBinary(atomicKind);
    return std::nullopt;
  }

  static bool shouldDecomposeStore(hfusion::StoreOp op) {
    return getStoreDecompositionBinaryKind(op).has_value();
  }

  static FailureOr<Value> createStoreBinary(PatternRewriter &rewriter,
                                            Location loc, hfusion::StoreOp op,
                                            Value lhsTensor, Value rhsTensor,
                                            Value resultTensor) {
    auto maybeKind = getStoreDecompositionBinaryKind(op);
    if (!maybeKind.has_value())
      return failure();
    return NormalizeTraitsBase::createBinaryOp(
        rewriter, loc, lhsTensor, rhsTensor, resultTensor, *maybeKind);
  }
};

using Elemwise =
    NormalizeAtomicStoreElemwise<hfusion::StoreOp, HFusionAtomicTraits>;
using CAS =
    NormalizeAtomicCASTemplate<hfusion::AtomicCasOp, HFusionAtomicTraits>;
using XCHG =
    NormalizeAtomicXCHGTemplate<hfusion::AtomicXchgOp, HFusionAtomicTraits>;

/// Hardware ADD/MAX/MIN stores stay as `hfusion.store`. A preceding GM
/// snapshot used as the returned old value still has to share their critical
/// section. Software kinds are decomposed by `Elemwise` instead.
struct HardwareAtomicStoreSnapshotSync
    : public OpRewritePattern<hfusion::StoreOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::StoreOp op,
                                PatternRewriter &rewriter) const override {
    if (HFusionAtomicTraits::shouldDecomposeStore(op))
      return failure();

    AtomicKind kind = op.getAtomicKind();
    if (kind != AtomicKind::ADD && kind != AtomicKind::MAX &&
        kind != AtomicKind::MIN)
      return failure();
    if (op->hasAttr(kAtomicAlreadySync) || op.getDpsInits().empty())
      return failure();

    auto gmMemref = dyn_cast<TypedValue<MemRefType>>(op.getDpsInits().front());
    if (!gmMemref)
      return failure();
    Operation *snapshot = findReturnedValueSnapshotOp(op, gmMemref);
    if (!snapshot || !atomicSnapshotHasReturnedUsers(snapshot))
      return failure();

    if (isInsideSyncBlockCriticalRegion(op)) {
      rewriter.modifyOpInPlace(op, [&]() {
        op->setAttr(kAtomicAlreadySync, rewriter.getUnitAttr());
      });
      return success();
    }

    Location loc = op.getLoc();
    rewriter.setInsertionPoint(snapshot);
    Value lockVar = hivm::createSyncBlockLockVar(rewriter, loc).getResult();
    hivm::createSyncBlockLock(rewriter, loc, lockVar,
                              hivm::SyncBlockLockOrdering::Unordered);
    rewriter.setInsertionPointAfter(op);
    hivm::createSyncBlockUnlock(rewriter, loc, lockVar,
                                hivm::SyncBlockLockOrdering::Unordered);
    rewriter.modifyOpInPlace(
        op, [&]() { op->setAttr(kAtomicAlreadySync, rewriter.getUnitAttr()); });
    return success();
  }
};

/// A3 linalg atomics arrive as `hfusion.atomic_rmw`. Nothing after this pass
/// treats that op differently from an atomic store: HIVM rewrites a result-free
/// RMW into `hivm.store` with the same kind. Do that rewrite here so the store
/// patterns above decompose software kinds and lock a returned GM snapshot.
/// An SSA result is the old GM value and still lowers through HIVM.
struct AtomicRMWToStore : public OpRewritePattern<hfusion::AtomicRMWOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::AtomicRMWOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getResults().empty())
      return rewriter.notifyMatchFailure(
          op, "result is the old GM value and is not a store");

    auto store = rewriter.create<hfusion::StoreOp>(
        op.getLoc(), ValueRange{op.getInput()}, ValueRange{op.getDst()});
    store.setAtomicKindAttr(op.getAtomicKindAttr());
    if (Attribute alreadySync = op->getAttr(kAtomicAlreadySync))
      store->setAttr(kAtomicAlreadySync, alreadySync);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace NormalizeAtomicOps

void populateNormalizeAtomicPatterns(RewritePatternSet &patterns,
                                     bool supportsRegBaseAtomic) {
  MLIRContext *ctx = patterns.getContext();
  if (supportsRegBaseAtomic) {
    patterns.add<NormalizeAtomicOps::Elemwise>(ctx);
    patterns.add<NormalizeAtomicOps::CAS>(ctx);
    patterns.add<NormalizeAtomicOps::XCHG>(ctx);
    patterns.add<NormalizeAtomicOps::HardwareAtomicStoreSnapshotSync>(ctx);
    patterns.add<NormalizeAtomicOps::AtomicRMWToStore>(ctx);
  }
}

/// Check if a hfusion software-atomic op is legal - aborts if it is rejected by
/// hfusion-normalize-ops pass.
LogicalResult checkIsLegalAtomicOp(Operation *op) {
  WalkResult result = op->walk([&](Operation *walkedOp) {
    if (auto storeOp = dyn_cast<hfusion::StoreOp>(walkedOp)) {
      if (NormalizeAtomicOps::HFusionAtomicTraits::shouldDecomposeStore(
              storeOp)) {
        storeOp->emitError("software-atomic store (kind=")
            << stringifyAtomicKind(storeOp.getAtomicKind())
            << ") survived hfusion-normalize-ops; it must be decomposed here "
               "before conversion to HIVM (unsupported GM destination chain "
               "or missing pattern)";
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    }
    if (isa<hfusion::AtomicCasOp, hfusion::AtomicXchgOp>(walkedOp)) {
      walkedOp->emitError("atomic op survived hfusion-normalize-ops; it must "
                          "be decomposed here before conversion to HIVM");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}
} // namespace mlir::hfusion
