//===- HIVMGuardStoreAlignment.cpp - Guard UB store copies ---------------===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
//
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
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
#define GEN_PASS_DEF_HIVMGUARDSTOREALIGNMENT
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {
struct HIVMGuardStoreAlignmentPass
    : public impl::HIVMGuardStoreAlignmentBase<HIVMGuardStoreAlignmentPass> {
  void runOnOperation() override;
};
} // namespace

/// Match the scalar paths in store_ubuf_to_gm_{1,2,3}d_core, including
/// the scalar prefix used for a misaligned start with unit last stride.
static Value needsStoreAlignmentCopy(OpBuilder &b, Location loc, Value src,
                                     Value dst) {
  auto type = cast<MemRefType>(src.getType());
  int64_t rank = type.getRank();
  constexpr int64_t blockBytes = utils::kUBAlignSizeInBits / utils::kBitsToByte;
  int64_t elemBytes = type.getElementTypeBitWidth() / utils::kBitsToByte;
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value bytes = b.create<arith::ConstantIndexOp>(loc, elemBytes);
  Value mask = b.create<arith::ConstantIndexOp>(loc, blockBytes - 1);
  auto cmp = [&](arith::CmpIPredicate pred, Value lhs, Value rhs) -> Value {
    return b.create<arith::CmpIOp>(loc, pred, lhs, rhs);
  };
  auto eq = [&](Value lhs, Value rhs) {
    return cmp(arith::CmpIPredicate::eq, lhs, rhs);
  };
  auto both = [&](Value lhs, Value rhs) -> Value {
    return b.create<arith::AndIOp>(loc, lhs, rhs);
  };
  auto either = [&](Value lhs, Value rhs) -> Value {
    return b.create<arith::OrIOp>(loc, lhs, rhs);
  };
  auto invert = [&](Value condition) -> Value {
    Value truth = b.create<arith::ConstantIntOp>(loc, 1, 1);
    return b.create<arith::XOrIOp>(loc, condition, truth);
  };
  auto blockAligned = [&](Value elements) {
    Value byteCount = b.create<arith::MulIOp>(loc, elements, bytes);
    return eq(b.create<arith::AndIOp>(loc, byteCount, mask), zero);
  };

  auto ub = b.create<memref::ExtractStridedMetadataOp>(loc, src);
  Value base = b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, src);
  Value byteOffset = b.create<arith::MulIOp>(loc, ub.getOffset(), bytes);
  Value address = b.create<arith::AddIOp>(loc, base, byteOffset);
  Value misaligned = cmp(arith::CmpIPredicate::ne,
                         b.create<arith::AndIOp>(loc, address, mask), zero);
  auto sizes = ub.getSizes();
  auto strides = ub.getStrides();
  Value nonempty;
  Value stridesValid;
  SmallVector<Value, 3> alignedStrides;
  for (auto [size, stride] : llvm::zip_equal(sizes, strides)) {
    Value nonzero = cmp(arith::CmpIPredicate::ne, size, zero);
    nonempty = nonempty ? both(nonempty, nonzero) : nonzero;
    Value aligned = blockAligned(stride);
    alignedStrides.push_back(aligned);
    Value valid = either(aligned, eq(stride, one));
    if (rank > 1)
      valid = either(valid, eq(size, one));
    stridesValid = stridesValid ? both(stridesValid, valid) : valid;
  }

  Value scalar = invert(stridesValid);
  if (rank == 2) {
    auto gm = b.create<memref::ExtractStridedMetadataOp>(loc, dst);
    auto gmSizes = gm.getSizes();
    auto gmStrides = gm.getStrides();
    Value contiguous = both(eq(strides[1], one), eq(gmStrides[1], one));
    Value packed = both(eq(sizes[1], strides[0]), eq(gmSizes[1], gmStrides[0]));
    // The template handles packed and single-row transfers before falling
    // back to scalar. Only use the single-row path for unit inner strides.
    Value singleRow = both(eq(sizes[0], one), eq(gmSizes[0], one));
    Value strideFallback =
        both(scalar, invert(both(contiguous, either(packed, singleRow))));
    Value transpose =
        either(cmp(arith::CmpIPredicate::slt, strides[0], strides[1]),
               cmp(arith::CmpIPredicate::slt, gmStrides[0], gmStrides[1]));
    Value singleElement = both(eq(gmSizes[0], one), eq(gmSizes[1], one));
    Value transposeFallback =
        both(stridesValid,
             both(transpose,
                  invert(either(either(contiguous, singleElement),
                                both(alignedStrides[0], alignedStrides[1])))));
    scalar = either(strideFallback, transposeFallback);
  }
  return both(nonempty, either(misaligned, scalar));
}

/// Multi-buffer markers describe address selection without reading the data.
static bool hasOnlyStoreTemporaryUses(Value value, unsigned expected) {
  return llvm::count_if(value.getUsers(), [](Operation *user) {
           return !isa<annotation::MarkOp>(user) ||
                  !user->hasAttr(hivm::MultiBufferAttr::name);
         }) == expected;
}

/// FlattenOps can create separate, equivalent views of the temporary for
/// the copy and the store. Only bypass a private copy with the same view.
static bool isSameStoreTemporary(Value written, Value read) {
  if (written == read)
    return hasOnlyStoreTemporaryUses(written, 2);
  auto lhs = written.getDefiningOp<memref::CollapseShapeOp>();
  auto rhs = read.getDefiningOp<memref::CollapseShapeOp>();
  if (!lhs || !rhs || !hasOnlyStoreTemporaryUses(written, 1) ||
      !hasOnlyStoreTemporaryUses(read, 1) || lhs.getSrc() != rhs.getSrc() ||
      written.getType() != read.getType() ||
      lhs.getReassociation() != rhs.getReassociation())
    return false;
  Value tmp = lhs.getSrc();
  return hasOnlyStoreTemporaryUses(tmp, 2);
}

/// StrideAlign planned the DMA using the temporary. A direct store must
/// preserve its UB pitches, including when the GM stride is dynamic.
static bool hasCompatibleStoreLayout(MemRefType src, MemRefType tmp) {
  if (src.getShape() != tmp.getShape() ||
      src.getElementType() != tmp.getElementType())
    return false;

  SmallVector<int64_t> srcStrides, tmpStrides;
  int64_t offset;
  if (failed(utils::getStridesAndOffsetCompat(src, srcStrides, offset)) ||
      failed(utils::getStridesAndOffsetCompat(tmp, tmpStrides, offset)))
    return false;
  for (auto [size, srcStride, tmpStride] :
       llvm::zip_equal(src.getShape(), srcStrides, tmpStrides)) {
    if (size != 1 &&
        (ShapedType::isDynamic(srcStride) || srcStride != tmpStride))
      return false;
  }
  return true;
}

static hivm::CopyOp findStoreAlignmentCopy(StoreOp store) {
  // Only cross descriptor operations introduced by FlattenOps. A write
  // between the copy and store could invalidate the original source.
  Operation *prev = store->getPrevNode();
  while (isa_and_nonnull<memref::CollapseShapeOp>(prev))
    prev = prev->getPrevNode();
  auto copy = dyn_cast_if_present<hivm::CopyOp>(prev);
  if (!copy || !copy->hasAttrOfType<UnitAttr>(kUnalignedScalarCopyAttr) ||
      copy.getPadMode() || copy.getPadValue() || copy.getPreAlloc() ||
      copy.getCollapseReassociation() ||
      !isSameStoreTemporary(copy.getDst(), store.getSrc()))
    return {};

  Value src = copy.getSrc();
  auto srcType = dyn_cast<MemRefType>(src.getType());
  auto dstType = dyn_cast<MemRefType>(store.getDst().getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  auto space = GetBufferSpaceAttr(src);
  if (!srcType || !dstType || !space ||
      space->getAddressSpace() != AddressSpace::UB || srcType.getRank() < 1 ||
      srcType.getRank() > 3 || srcType.getShape() != dstType.getShape() ||
      srcType.getElementType() != dstType.getElementType() ||
      srcType.getElementTypeBitWidth() % utils::kBitsToByte != 0 ||
      !hasCompatibleStoreLayout(srcType,
                                cast<MemRefType>(store.getSrc().getType())) ||
      failed(utils::getStridesAndOffsetCompat(dstType, strides, offset)))
    return {};

  return copy;
}

void HIVMGuardStoreAlignmentPass::runOnOperation() {
  auto func = getOperation();
  if (hacc::utils::isHost(func))
    return;
  auto module = func->getParentOfType<ModuleOp>();
  if (!hacc::utils::isAscend910B(module) &&
      !hacc::utils::isAscend910_93(module))
    return;

  IRRewriter rewriter(&getContext());
  func.walk([&](StoreOp store) {
    if (!store->hasAttrOfType<UnitAttr>(kStoreAlignmentAttr))
      return;
    // Consume the marker even if flattening made the pair incompatible.
    store->removeAttr(kStoreAlignmentAttr);
    if (store.isAtomic() || store.getResultTensor())
      return;
    auto dstSpace = GetBufferSpaceAttr(store.getDst());
    if (!dstSpace || dstSpace->getAddressSpace() != AddressSpace::GM)
      return;
    auto copy = findStoreAlignmentCopy(store);
    if (!copy)
      return;

    rewriter.setInsertionPoint(store);
    Location loc = store.getLoc();
    Value src = copy.getSrc();
    Value needsCopy =
        needsStoreAlignmentCopy(rewriter, loc, src, store.getDst());
    auto branch =
        rewriter.create<scf::IfOp>(loc, needsCopy, /*withElseRegion=*/true);
    branch->setAttr(kStoreAlignmentAttr, rewriter.getUnitAttr());
    rewriter.moveOpBefore(copy, branch.thenYield());
    rewriter.moveOpBefore(store, branch.thenYield());
    rewriter.setInsertionPoint(branch.elseYield());
    auto direct = cast<StoreOp>(rewriter.clone(*store));
    direct.getSrcMutable().assign(src);
  });
}

std::unique_ptr<Pass> mlir::hivm::createHIVMGuardStoreAlignmentPass() {
  return std::make_unique<HIVMGuardStoreAlignmentPass>();
}
