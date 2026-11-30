//===- OptimizeTensorDMA.cpp - CSE tensor fixpipe and copy -------*- C++
//-*-===//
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
//
// Collapse tensor fixpipe and copy ops that read the same source into
// equivalent tensor.empty destinations, and fold a tensor copy whose
// arg_attrs place both operands in UB into a UB empty.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/OperationSupport.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"

#include <optional>

namespace mlir {
#define GEN_PASS_DEF_OPTIMIZETENSORDMA
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

#define DEBUG_TYPE "hivm-optimize-tensor-dma"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

using namespace mlir;
using namespace mlir::hivm;

namespace {

/// Address space of copy operand `index` in `arg_attrs`. Index 0 is `ins` and
/// index 1 is `outs`, laid out like a custom op.
std::optional<AddressSpace> getCopyArgAddressSpace(CopyOp copyOp,
                                                   unsigned index) {
  auto argAttrs =
      copyOp->getAttrOfType<ArrayAttr>(CustomLikeOpInterface::kArgAttrsName);
  if (!argAttrs || index >= argAttrs.size())
    return std::nullopt;
  auto dict = dyn_cast<DictionaryAttr>(argAttrs[index]);
  if (!dict)
    return std::nullopt;
  auto space =
      dyn_cast_or_null<AddressSpaceAttr>(dict.get(AddressSpaceAttr::name));
  if (!space)
    return std::nullopt;
  return space.getAddressSpace();
}

/// Same tensor type, dynamic sizes, and attributes, including address space.
bool isSameEmpty(tensor::EmptyOp lhs, tensor::EmptyOp rhs) {
  return lhs.getType() == rhs.getType() &&
         lhs->getAttrDictionary() == rhs->getAttrDictionary() &&
         llvm::equal(lhs.getOperands(), rhs.getOperands());
}

void eraseDeadEmpty(Value value) {
  auto emptyOp = value.getDefiningOp<tensor::EmptyOp>();
  if (!emptyOp || !emptyOp.use_empty())
    return;
  emptyOp.erase();
}

/// Tensor fixpipe or copy that writes a tensor.empty. The two ops do not share
/// a result accessor, so this view is the only place that matches both.
struct EmptyDstTransfer {
public:
  static std::optional<EmptyDstTransfer> match(Operation *op);

  Operation *getOperation() const { return op; }
  Value getSrc() const { return src; }
  Value getDst() const { return dst; }
  Value getResult() const { return result; }

  /// True when every attribute and every operand other than the tensor.empty
  /// destination matches. dma_mode, quant, and markers such as
  /// do_not_move_out_of_scffor are part of that check. Locations are ignored.
  bool isEquivalentTo(const EmptyDstTransfer &other) const;

private:
  EmptyDstTransfer(Operation *op, Value src, Value dst, Value result)
      : op(op), src(src), dst(dst), result(result) {}

  template <typename OpTy>
  static std::optional<EmptyDstTransfer> matchTyped(OpTy dma);

  Operation *op = nullptr;
  Value src;
  Value dst;
  Value result;
};

template <typename OpTy>
std::optional<EmptyDstTransfer> EmptyDstTransfer::matchTyped(OpTy dma) {
  Value tensorResult = dma.getResultTensor();
  if (!tensorResult)
    return std::nullopt;
  Value dst = dma.getDst();
  if (!dst.getDefiningOp<tensor::EmptyOp>())
    return std::nullopt;
  return EmptyDstTransfer(dma.getOperation(), dma.getSrc(), dst, tensorResult);
}

std::optional<EmptyDstTransfer> EmptyDstTransfer::match(Operation *op) {
  return TypeSwitch<Operation *, std::optional<EmptyDstTransfer>>(op)
      .Case<FixpipeOp, CopyOp>([](auto dma) { return matchTyped(dma); })
      .Default([](Operation *) { return std::nullopt; });
}

bool EmptyDstTransfer::isEquivalentTo(const EmptyDstTransfer &other) const {
  Value thisDst = dst;
  Value otherDst = other.dst;
  return OperationEquivalence::isEquivalentTo(
      op, other.op,
      [thisDst, otherDst](Value lhs, Value rhs) -> LogicalResult {
        if (lhs != thisDst || rhs != otherDst)
          return failure();
        auto lhsEmpty = lhs.getDefiningOp<tensor::EmptyOp>();
        auto rhsEmpty = rhs.getDefiningOp<tensor::EmptyOp>();
        if (!lhsEmpty || !rhsEmpty)
          return failure();
        return success(isSameEmpty(lhsEmpty, rhsEmpty));
      },
      /*markEquivalent=*/nullptr, OperationEquivalence::IgnoreLocations);
}

/// A tensor copy whose `arg_attrs` place both operands in UB does not cross
/// memory spaces. Drop it and retarget users at the source so a later memref
/// materialization is not a UB-to-UB copy.
bool isFoldableUBCopy(CopyOp copyOp) {
  if (!copyOp.getResultTensor())
    return false;
  auto srcSpace = getCopyArgAddressSpace(copyOp, /*src=*/0);
  auto dstSpace = getCopyArgAddressSpace(copyOp, /*dst=*/1);
  return srcSpace && dstSpace && *srcSpace == AddressSpace::UB &&
         *dstSpace == AddressSpace::UB;
}

void foldCopyIntoUBEmpty(func::FuncOp funcOp) {
  SmallVector<CopyOp> copies;
  funcOp.walk([&](CopyOp copyOp) {
    if (isFoldableUBCopy(copyOp))
      copies.push_back(copyOp);
  });

  for (CopyOp copyOp : copies) {
    Value src = copyOp.getSrc();
    Value dst = copyOp.getDst();
    copyOp.getResultTensor().replaceAllUsesWith(src);
    copyOp.erase();
    eraseDeadEmpty(dst);
  }
  LDBG("After folding copy op ub to ub on tensor level: " << funcOp);
}

struct Collapse {
  EmptyDstTransfer duplicate;
  EmptyDstTransfer representative;
};

/// Keep the dominating fixpipe or copy and retarget later identical transfers
/// at its result. The destination empty of each dropped op is erased when it
/// has no remaining users.
void collapseDuplicateEmptyDstTransfers(func::FuncOp funcOp) {
  DominanceInfo domInfo(funcOp);
  DenseMap<Value, SmallVector<EmptyDstTransfer>> keptBySrc;
  SmallVector<Collapse> collapses;

  funcOp.walk([&](Operation *op) {
    std::optional<EmptyDstTransfer> transfer = EmptyDstTransfer::match(op);
    if (!transfer)
      return;
    SmallVector<EmptyDstTransfer> &kept = keptBySrc[transfer->getSrc()];
    for (const EmptyDstTransfer &representative : kept) {
      if (!domInfo.dominates(representative.getOperation(), op))
        continue;
      if (!representative.isEquivalentTo(*transfer))
        continue;
      collapses.push_back({*transfer, representative});
      return;
    }
    kept.push_back(*transfer);
  });

  for (Collapse &collapse : collapses) {
    collapse.duplicate.getResult().replaceAllUsesWith(
        collapse.representative.getResult());
    Value dst = collapse.duplicate.getDst();
    collapse.duplicate.getOperation()->erase();
    eraseDeadEmpty(dst);
  }
  LDBG("Collapsed " << collapses.size() << " duplicate fixpipe/copy ops\n"
                    << funcOp);
}

struct OptimizeTensorDMAPass
    : public impl::OptimizeTensorDMABase<OptimizeTensorDMAPass> {
  using Base::Base;
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    foldCopyIntoUBEmpty(funcOp);
    collapseDuplicateEmptyDstTransfers(funcOp);
  }
};

} // namespace

std::unique_ptr<Pass> mlir::hivm::createOptimizeTensorDMAPass() {
  return std::make_unique<OptimizeTensorDMAPass>();
}
