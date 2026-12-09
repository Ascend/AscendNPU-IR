//===- DecomposeOperation.cpp - DecomposeOperation implementations --------===//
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

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/AlignBuffer/Util.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"

using namespace mlir;
using namespace mlir::hivm;

#define DEBUG_TYPE "decompose-operation"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir::hivm {

inline RoundModeAttr getRoundAttr(mlir::OpBuilder &b, Type srcType,
                                  Type dstType) {
  return hivm::RoundModeAttr::get(
      b.getContext(),
      mlir::utils::selectRoundMode<hivm::RoundMode>(srcType, dstType));
}

} // namespace mlir::hivm

//===----------------------------------------------------------------------===//
// VBrcOp
//===----------------------------------------------------------------------===//

/// Decomposes a VBrcOp (vector broadcast operation) for I1 and I8 element
/// types.
///
/// This decomposition is necessary because the hardware doesn't support direct
/// broadcasting of I1/I8 types. Instead, we convert to F16, perform the
/// broadcast, then convert back to the original type.
///
/// Decomposition strategy:
/// - For I1: I1 -> F16 -> broadcast -> F16 -> I1 (via comparison with 0.0)
/// - For I8: I8 -> F16 -> broadcast -> F16 -> I8 (via cast)
mlir::FailureOr<llvm::SmallVector<mlir::Value>>
VBrcOp::decomposeOperation(mlir::PatternRewriter &b) {
  const Type srcType = getSrc().getType();
  const Type srcElemType = getElementTypeOrSelf(srcType);
  const Type dstElemType = b.getF16Type();
  bool isI8 = srcElemType.isInteger(8);
  bool isI1 = srcElemType.isInteger(1);
  if (!isa<MemRefType>(srcType) || (!isI8 && !isI1))
    return llvm::failure();
  auto srcRoundAttr = getRoundAttr(b, srcElemType, dstElemType);
  auto dstRoundAttr = getRoundAttr(b, dstElemType, srcElemType);

  // Convert I1/I8 -> F16 by VCast
  hivm::VCastOp srcCast =
      castTo(b, getLoc(), getSrc(), srcRoundAttr, dstElemType);

  Value castedDst = mlir::utils::createTmpBufferOrTensorWithTargetType(
      b, getLoc(), getDst(), dstElemType);
  b.create<hivm::VBrcOp>(getLoc(), TypeRange(), srcCast.getSingleDst(),
                         castedDst, getBroadcastDimsAttr());
  if (isI1) {
    // Convert F16 -> I1 by VCompare F16 != 0
    Value floatZero =
        b.create<arith::ConstantOp>(getLoc(), b.getFloatAttr(dstElemType, 0.0));
    b.create<hivm::VCmpOp>(
        getLoc(), TypeRange(), ValueRange({castedDst, floatZero}), getDst(),
        b.getAttr<hivm::CompareModeAttr>(hivm::CompareMode::NE));
  } else if (isI8) {
    // Convert F16 -> I8 by VCast
    b.create<hivm::VCastOp>(getLoc(), TypeRange(), castedDst, getDst(),
                            dstRoundAttr, hivm::TypeFnAttr{});
  } else {
    return failure();
  }
  return SmallVector<Value>();
}

//===----------------------------------------------------------------------===//
// VConcatOp
//===----------------------------------------------------------------------===//

std::optional<Value> traceSource(Value value) {
  if (isa<BlockArgument>(value) || utils::isAllocLikeOp(value)) {
    return value;
  }
  auto *defOp = value.getDefiningOp();
  if (auto subviewOp = llvm::dyn_cast<memref::SubViewOp>(defOp)) {
    return traceSource(subviewOp.getViewSource());
  }
  return std::nullopt;
}

std::optional<Value> traceSameSource(ArrayRef<Value> values) {
  DenseSet<Value> sources;
  for (Value v : values) {
    auto srcMaybe = traceSource(v);
    if (!srcMaybe.has_value()) {
      return std::nullopt;
    }
    sources.insert(srcMaybe.value());
  }
  if (sources.size() != 1) {
    return std::nullopt;
  }
  return *sources.begin();
}

SmallVector<Value> filterValues(ArrayRef<Value> values, int64_t excludeIndex) {
  SmallVector<Value> result;
  int64_t size = static_cast<int64_t>(values.size());
  for (int64_t i = 0; i < size; ++i) {
    if (i == excludeIndex) {
      continue;
    }
    result.push_back(values[i]);
  }
  return result;
}

LogicalResult decomposeInsertSliceConcat(VConcatOp concatOp, OpBuilder &b) {
  IntegerAttr attr = concatOp->getAttrOfType<IntegerAttr>(
      hivm::InsertSliceSourceIndexAttr::name);
  if (!attr) {
    return failure();
  }
  int64_t srcIndex = attr.getInt();
  SmallVector<Value> inputs = concatOp.getSrc();
  if (inputs.size() != 3 || srcIndex != 1) {
    // only handle concat op with three inputs, where the insert_slice src is
    // the second input
    return failure();
  }

  SmallVector<Value> insertDst =
      filterValues(inputs, /*excludeIndex=*/srcIndex);
  auto dstSourceMaybe = traceSameSource(insertDst);
  if (!dstSourceMaybe.has_value()) {
    return failure();
  }
  Value dstSource = dstSourceMaybe.value();
  LDBG("traced dstSource for concat with insert_slice pattern: " << dstSource);

  Value copySrc = inputs[srcIndex];
  MemRefType srcType = llvm::cast<MemRefType>(copySrc.getType());
  int64_t rank = srcType.getRank();
  Location loc = concatOp.getLoc();
  SmallVector<OpFoldResult> offsets(rank, b.getIndexAttr(0));
  SmallVector<OpFoldResult> sizes = memref::getMixedSizes(b, loc, copySrc);
  SmallVector<OpFoldResult> strides(rank, b.getIndexAttr(1));

  if (inputs.size() == 3) {
    assert(srcIndex == 1 && "insert_slice src must be the middle operand");
    SmallVector<OpFoldResult> firstSizes =
        memref::getMixedSizes(b, loc, inputs[0]);
    auto dim = static_cast<int64_t>(concatOp.getDim());
    offsets[dim] = firstSizes[dim];
  }

  Value copyDst =
      b.create<memref::SubViewOp>(loc, dstSource, offsets, sizes, strides);
  (void)b.create<hivm::CopyOp>(loc, concatOp->getResultTypes(), copySrc,
                               copyDst);
  mlir::IRRewriter rewriter(b);
  rewriter.replaceAllUsesWith(concatOp.getDst(), dstSource);
  return success();
}

/// Here we specify VConcat's decompose behavior
/// VConcat will get erased and become Copy ops
/// from inputs of concat to subviews of it's output
FailureOr<SmallVector<Value>> VConcatOp::decomposeOperation(PatternRewriter &b) {
  if (hasPureTensorSemantics()) {
    return failure();
  }
  auto srcNums = getODSOperands(0).size();
  auto dim = getDim();
  auto dst = getDst();
  ValueRange inputs = getODSOperands(0);
  SmallVector<OpFoldResult> concatSizes;
  for (auto input : inputs) {
    auto concatSize = memref::getMixedSize(b, this->getLoc(), input, dim);
    concatSizes.push_back(concatSize);
  }
  OpFoldResult totalSize = concatSizes[0];
  SmallVector<OpFoldResult> offsets;
  offsets.push_back(b.getIndexAttr(0));
  offsets.push_back(concatSizes[0]);

  for (size_t i = 1; i < concatSizes.size() - 1; ++i) {
    AffineExpr sumExpr = b.getAffineSymbolExpr(0) + b.getAffineSymbolExpr(1);
    totalSize = affine::makeComposedFoldedAffineApply(
        b, this->getLoc(), sumExpr, {totalSize, concatSizes[i]});
    offsets.push_back(totalSize);
  }

  if (succeeded(decomposeInsertSliceConcat(*this, b))) {
    return SmallVector<Value>{};
  }

  for (size_t i = 0; i < srcNums; ++i) {
    auto src = getODSOperands(0)[i];
    SmallVector<OpFoldResult> sliceSizes =
        memref::getMixedSizes(b, this->getLoc(), src);

    // Prepare offset, sizes and strides for SubViewOp
    SmallVector<OpFoldResult> vecOffsets;
    auto srcShapedType = cast<ShapedType>(src.getType());
    auto srcShapes = srcShapedType.getShape();
    const SmallVector<OpFoldResult> vecStrides(srcShapes.size(),
                                               b.getIndexAttr(1));

    for (uint32_t dim0 = 0; dim0 < srcShapes.size(); dim0++) {
      if (dim0 == dim) {
        vecOffsets.push_back(offsets[i]);
      } else {
        vecOffsets.push_back(b.getIndexAttr(0));
      }
    }

    auto subviewOp = b.create<memref::SubViewOp>(
        this->getLoc(), dst, vecOffsets, sliceSizes, vecStrides);

    (void)b.create<hivm::CopyOp>(this->getLoc(), getResultTypes(),
                                 getODSOperands(0)[i], subviewOp);
  }
  return SmallVector<Value>{};
}

//===----------------------------------------------------------------------===//
// VDeinterleaveOp
//===----------------------------------------------------------------------===//

namespace mlir::hivm {

inline FailureOr<llvm::SmallVector<mlir::Value>>
decomposeTensorDeinterleave(VDeinterleaveOp &op, mlir::OpBuilder &b) {
  assert(op.getResult().size() == op.getDst().size());
  assert(getElementTypeOrSelf(op.getSrc().getType()).isInteger(8));

  const Location loc = op->getLoc();
  auto fstRound = getRoundAttr(b, b.getI8Type(), b.getF16Type());
  auto bwdRound = getRoundAttr(b, b.getF16Type(), b.getI8Type());
  // create first cast op to convert i8 src to f16 src
  hivm::VCastOp fstCast =
      castTo(b, loc, /*src = i8 src*/ op.getSrc(), fstRound, b.getF16Type());
  assert(fstCast.getDst().size() == 1);
  assert(fstCast.getResult().size() == 1);

  // create f16 buffer for dst of new deinterleave
  unsigned int resultNum = op.getResult().size();
  SmallVector<Type> newResultTypes(resultNum);
  SmallVector<Value> newDestRange(op.getDst().size());
  for (const auto &[idx, dst] : llvm::enumerate(op.getDst())) {
    assert(getElementTypeOrSelf(dst.getType()).isInteger(8));

    newDestRange[idx] = mlir::utils::createTmpBufferOrTensorWithTargetType(
        b, loc, dst, b.getF16Type());
    newResultTypes[idx] = newDestRange[idx].getType();
  }

  // create the new deinterleave op
  auto newOp = b.create<hivm::VDeinterleaveOp>(
      loc, /*resultType = f16 resultType*/ newResultTypes,
      /*src = f16 casted*/ fstCast.getResult()[0],
      /*dst = f16 temp*/ newDestRange, op.getChannelNumAttr(),
      op.getIndexModeAttr());

  // create second casts to convert hivm.deinterleave results back to i8.
  // * For tensor operands, the result is the result of new op.
  // * the old op's dst is in shaped type of i8, which fits in the dst of second
  //   cast op.
  // * cast result types are the result types of old op.

  SmallVector<Value> sndCastResults(resultNum);
  for (const auto &[idx, newOpResult] : llvm::enumerate(newOp.getResult())) {
    hivm::VCastOp sndCast = b.create<hivm::VCastOp>(
        loc, /*resultType = i8 resultType*/ op.getResult()[idx].getType(),
        /*src = f16 temp*/ newOpResult,
        /*dst = i8 dst*/ op.getDst()[idx], bwdRound, hivm::TypeFnAttr{});
    sndCastResults[idx] = sndCast.getResult()[0];
  }

  return sndCastResults;
}

FailureOr<llvm::SmallVector<mlir::Value>>
decomposeMemRefDeinterleave(VDeinterleaveOp &op, mlir::OpBuilder &b) {
  assert(op.getResult().empty());
  assert(getElementTypeOrSelf(op.getSrc().getType()).isInteger(8));

  const Location loc = op->getLoc();

  // create first cast op to convert i8 src to f16 src
  auto fstRound = getRoundAttr(b, b.getI8Type(), b.getF16Type());
  auto bwdRound = getRoundAttr(b, b.getF16Type(), b.getI8Type());
  hivm::VCastOp fstCast =
      castTo(b, loc, /*src = i8 src*/ op.getSrc(), fstRound, b.getF16Type());
  assert(fstCast.getDst().size() == 1);
  assert(fstCast.getResult().empty());

  // create f16 buffer for dst of new deinterleave
  SmallVector<Value> newDestRange(op.getDst().size());
  for (const auto &[idx, dst] : llvm::enumerate(op.getDst())) {
    assert(getElementTypeOrSelf(dst.getType()).isInteger(8));

    newDestRange[idx] = mlir::utils::createTmpBufferOrTensorWithTargetType(
        b, loc, dst, b.getF16Type());
  }

  // create the new deinterleave op
  b.create<hivm::VDeinterleaveOp>(loc, TypeRange({}),
                                  /*src = f16 casted*/ fstCast.getDst()[0],
                                  /*dst = f16 temp*/ newDestRange,
                                  op.getChannelNumAttr(),
                                  op.getIndexModeAttr());

  // create second casts to convert hivm.deinterleave results back to i8.
  // * for memref operands, the result is stored in new dst of op
  // * the old op's dst is in shaped type of i8, which fits in the dst of second
  //   cast op.
  // * cast result types are the result types of old op.
  for (const auto &[idx, newOpResult] : llvm::enumerate(newDestRange)) {
    b.create<hivm::VCastOp>(loc, TypeRange({}),
                            /*src = f16 temp*/ newOpResult,
                            /*dst = i8 dst*/ op.getDst()[idx], bwdRound,
                            hivm::TypeFnAttr{});
  }

  return SmallVector<Value>();
}

} // namespace mlir::hivm

mlir::FailureOr<llvm::SmallVector<mlir::Value>>
VDeinterleaveOp::decomposeOperation(mlir::PatternRewriter &b) {
  // only apply pattern for hivm.deinterleave on shaped type of i8
  const Type srcType = getSrc().getType();
  if (!getElementTypeOrSelf(srcType).isInteger(8))
    return llvm::failure();
  assert(isa<ShapedType>(srcType));

  if (isa<TensorType>(srcType))
    return decomposeTensorDeinterleave(*this, b);
  return decomposeMemRefDeinterleave(*this, b);
}

/// Inserts a 1-D memref.view over a byte alloc; size comes only from the alloc
/// byte length (not from dst's shape).
static FailureOr<Value> insertViewFromByteAlloc(Value alloc, Type elemType,
                                                Attribute memorySpace,
                                                OpBuilder &b) {
  auto allocMemRefType = dyn_cast<MemRefType>(alloc.getType());
  if (!allocMemRefType)
    return failure();
  if (allocMemRefType.getRank() != 1 ||
      !allocMemRefType.getElementType().isInteger(8))
    return failure();

  int64_t elemBitWidth = getElementTypeOrSelf(elemType).getIntOrFloatBitWidth();
  Location loc = alloc.getLoc();
  auto offset = b.create<arith::ConstantIndexOp>(loc, 0);

  if (allocMemRefType.hasStaticShape()) {
    int64_t allocDimSize = allocMemRefType.getDimSize(0);
    if (ShapedType::isDynamic(allocDimSize))
      return failure();
    int64_t allocBitSize =
        allocDimSize * static_cast<int64_t>(utils::kBitsToByte);
    if (allocBitSize % elemBitWidth != 0)
      return failure();
    int64_t numElems = allocBitSize / elemBitWidth;
    auto viewMemRefType =
        MemRefType::get({numElems}, elemType, AffineMap{}, memorySpace);
    auto viewOp = b.create<memref::ViewOp>(loc, viewMemRefType, alloc, offset,
                                           ValueRange{});
    return viewOp.getResult();
  }

  FailureOr<SmallVector<Value>> allocByteSize = getValueFromShape(alloc, b);
  if (failed(allocByteSize) || allocByteSize->size() != 1)
    return failure();
  Value i8TypeConst = b.create<arith::ConstantIndexOp>(loc, 8);
  Value elemBitWidthConst = b.create<arith::ConstantIndexOp>(loc, elemBitWidth);
  Value numElems = b.create<arith::DivSIOp>(
      loc, b.create<arith::MulIOp>(loc, (*allocByteSize)[0], i8TypeConst),
      elemBitWidthConst);
  auto viewMemRefType = MemRefType::get({ShapedType::kDynamic}, elemType,
                                        AffineMap{}, memorySpace);
  auto viewOp = b.create<memref::ViewOp>(loc, viewMemRefType, alloc, offset,
                                         ValueRange{numElems});
  return viewOp.getResult();
}

/// Returns the memref buffer to initialize via VBrc before load/nd2nz.
/// Uses the underlying alloc when its element type matches dst; otherwise
/// inserts a 1-D view on the byte alloc sized from the alloc only.
static FailureOr<Value> getVBrcPadBuffer(Value dst, RewriterBase &b) {
  auto maybeAlloc = traceDefOp<memref::AllocOp>(dst);
  if (!maybeAlloc.has_value())
    return failure();
  auto allocOp = cast<memref::AllocOp>(maybeAlloc.value());
  Value alloc = allocOp.getResult();
  auto dstMemRefType = dyn_cast<MemRefType>(dst.getType());
  if (!dstMemRefType)
    return failure();
  auto allocMemRefType = dyn_cast<MemRefType>(allocOp.getType());
  if (!allocMemRefType)
    return failure();

  // Page-load mark (OptimizeDpsOpWithYieldedInsertSlice): the alloc has
  // an annotation.mark {hivm.slice_load} carrying the page subview as a
  // value. Use that subview directly as the vbrc target.
  auto maybePageMark =
      utils::getAnnotateOpWithAttr(alloc, "hivm.slice_load");
  if (maybePageMark.has_value()) {
    auto markOp = cast<annotation::MarkOp>(*maybePageMark);
    if (!markOp.getValues().empty()) {
      Value subview = markOp.getValues().front();
      b.eraseOp(markOp);
      return subview;
    }
  }

  // The cv-pipelining pass marks multi-buffered allocs with an
  // `annotation.mark` carrying `hivm.cv_pipelined_multi_buffer`. In
  // that case `dst` is the current tile inside one slot of a multi-slot
  // alloc. Padding the whole alloc would clobber sibling slots being
  // consumed concurrently by other pipeline stages, while padding only
  // `dst` would leave the rest of the current slot uninitialized.
  //
  // The cv-pipelining pass always materializes the multi-buffer slot
  // as a fresh *leading* axis: it prepends `numMultibuffer` to the
  // original alloc shape (see CVPipelineImpl::expandOutputInits in
  // CVPipelining.cpp). Trust the marker as a contract — dim 0 is the
  // slot dim; every other dim is within-slot. Build a fresh subview
  // of the alloc where:
  //   * dim 0 borrows the dst subview's offset and size (pins the
  //     current slot);
  //   * every other dim explicitly starts at offset 0 with the
  //     alloc's full extent for size — so even if the dst subview
  //     happens to be a partial within-slot tile with non-zero
  //     within-slot offsets, vbrc still covers the entire current
  //     slot;
  //   * strides reuse the dst subview's (cv-pipelining produces
  //     unit-step subviews; passing them through preserves that).
  // Otherwise fall back to the legacy "pad the whole alloc" behavior.
  auto maybeMarked = utils::getAnnotateOpWithAttr(
      alloc, hivm::CVPipelinedMultiBufferAttr::name);
  if (maybeMarked.has_value()) {
    if (auto subview = dst.getDefiningOp<memref::SubViewOp>();
        subview && subview.getSource() == alloc) {
      auto allocSizes = allocOp.getMixedSizes();
      auto subOffsets = subview.getMixedOffsets();
      auto subSizes = subview.getMixedSizes();
      if (!subSizes.empty()) {
        Location loc = alloc.getLoc();
        SmallVector<OpFoldResult> newOffsets;
        SmallVector<OpFoldResult> newSizes;
        newOffsets.reserve(subOffsets.size());
        newSizes.reserve(subSizes.size());
        // dim 0 (slot): borrow from the dst subview.
        newOffsets.push_back(subOffsets.front());
        newSizes.push_back(subSizes.front());
        // remaining dims (within-slot): start at 0, cover the
        // alloc's full extent.
        OpFoldResult zero = b.getIndexAttr(0);
        for (auto a : llvm::drop_begin(allocSizes)) {
          newOffsets.push_back(zero);
          newSizes.push_back(a);
        }
        // Don't copy the dst's rank-reduction pattern — let
        // SubViewOp::build infer the canonical full-rank result type
        // from source + offsets/sizes/strides. vbrc accepts any rank;
        // what matters is the physical region (offset/sizes/strides),
        // which now exactly covers the current slot.
        return b.create<memref::SubViewOp>(loc, alloc, newOffsets, newSizes,
                                           subview.getMixedStrides()).getResult();
      }
    }
  }

  if (allocMemRefType.getElementType() == dstMemRefType.getElementType())
    return alloc;

  return insertViewFromByteAlloc(alloc, dstMemRefType.getElementType(),
                                 dstMemRefType.getMemorySpace(), b);
}

LogicalResult mlir::hivm::initializeLoadPadBuffer(RewriterBase &b, Location loc,
                                                  Value dst, Value padValue,
                                                  Value initCondition) {
  FailureOr<Value> padBuffer = getVBrcPadBuffer(dst, b);
  if (failed(padBuffer))
    return failure();
  OpBuilder::InsertionGuard guard(b);
  if (initCondition) {
    auto ifOp = b.create<scf::IfOp>(loc, TypeRange(), initCondition, false);
    ifOp->setAttr(hivm::UnlikelyConditionAttr::name, b.getUnitAttr());
    b.setInsertionPointToStart(&ifOp.getThenRegion().front());
  }
  b.create<hivm::VBrcOp>(loc, TypeRange(), padValue, *padBuffer,
                         b.getDenseI64ArrayAttr(ArrayRef<int64_t>{}));
  return success();
}

//===----------------------------------------------------------------------===//
// LoadOp
//===----------------------------------------------------------------------===//

FailureOr<SmallVector<Value>> LoadOp::decomposeOperation(PatternRewriter &b) {
  if (!hasPureBufferSemantics())
    return failure();
  if (!getInitOutBuffer())
    return failure();

  // RegBase vector loads must expose their padding broadcast before delayed
  // vectorization, when the destination memory space may not be inferred yet.
  auto funcOp = getOperation()->getParentOfType<func::FuncOp>();
  std::optional<TFuncCoreType> funcCoreType = queryFuncCoreType(funcOp);
  FailureOr<TCoreType> coreType = getCoreType(*this);
  bool isAiv = funcCoreType && funcCoreType.value() == TFuncCoreType::AIV;
  bool isVector = succeeded(coreType) && coreType.value() == TCoreType::VECTOR;

  if (!isAiv && !isVector) {
    MemRefType dstMemRefTy = cast<MemRefType>(getDst().getType());
    auto toAddrSpace =
        dyn_cast_or_null<hivm::AddressSpaceAttr>(dstMemRefTy.getMemorySpace());
    if (!toAddrSpace || toAddrSpace.getAddressSpace() != hivm::AddressSpace::UB)
      return failure();
  }

  auto loc = getLoc();
  if (failed(initializeLoadPadBuffer(b, loc, getDst(), getPadValue(),
                                     getInitCondition())))
    return failure();
  b.create<hivm::LoadOp>(loc, TypeRange{}, getSrc(), getDst(), getPadModeAttr(),
                         getPadValue(), getLeftPaddingNum(), false,
                         getMayImplicitTransposeWithLastAxis());
  return SmallVector<Value>{};
}

//===----------------------------------------------------------------------===//
// ND2NZOp
//===----------------------------------------------------------------------===//

FailureOr<SmallVector<Value>> ND2NZOp::decomposeOperation(PatternRewriter &b) {
  if (!hasPureBufferSemantics())
    return failure();
  if (!getInitOutBuffer())
    return failure();
  auto loc = getLoc();
  if (failed(initializeLoadPadBuffer(b, loc, getDst(), getPadValue(),
                                     getInitCondition())))
    return failure();
  auto nd2nzOp = b.create<hivm::ND2NZOp>(loc, TypeRange{}, getSrc(), getDst(),
                                         b.getUnitAttr());
  // This replaces the op being decomposed, so it inherits its L2 hint.
  if (auto modeAttr = getL2CacheModeAttr())
    nd2nzOp.setL2CacheModeAttr(modeAttr);
  return SmallVector<Value>{};
}

//===----------------------------------------------------------------------===//
// VPadOp
//===----------------------------------------------------------------------===//

/// hivm.hir.vpad ins(%src) outs(%dst) low[%low] high[%high] pad_value %cst
/// The result tensor dimensions are low[i] + dim[i] + high[i] for each
/// dimension
///
/// for positive low & high:
///
///                  ------------------------------
/// src:             |0102030405060708091011121314|
///                  ------------------------------
///                   <-------- srcSize --------->
///                              ||
///                              \/
///      -------------------------------------------------------
/// dst: |PPPPPPPPPPPP0102030405060708091011121314PPPPPPPPPPPPP|
///      -------------------------------------------------------
///       <---low---><--------- srcSize ---------><-- high --->
///
/// For negative low, positive high, and |low| < srcSize:
///
///                  ------------------------------
/// src:             |0102030405060708091011121314|
///                  ------------------------------
///                   <--------- srcSize -------->
///                              ||
///                              \/
///                             --------------------------------
/// dst:              <-|low|-->|60708091011121314PPPPPPPPPPPPP|
///                             --------------------------------
///                   <--------- srcSize --------><-- high --->
///
/// For negative low, positive high, and |low| > srcSize:
///
///                  ------------------------------
/// src:             |0102030405060708091011121314|
///                  ------------------------------
///                   <-------- srcSize --------->
///                              ||
///                              \/
///                                                   ----------
/// dst:              <----------|low|--------------->|PPPPPPPP|
///                                                   ----------
///                   <--------- srcSize --------><-- high --->
///
/// Note that we assume the result tensor dimensions are all non-negative, i.e.
/// dst = low + dim + high >= 0. In this case the pad op is equivalent to a
/// broadcast op that fills result with padValue
///
/// The case of positive low, negative high is similar to the case above
///
/// For negative low, negative high
///
///                  ------------------------------
/// src:             |0102030405060708091011121314|
///                  ------------------------------
///                   <--------- srcSize -------->
///                              ||
///                              \/
///                            ---------
/// dst:              <-|low|->|0607080|<-|high|->
///                            ---------
///                   <--------- srcSize -------->
/// Note we assume that the result tensor dimensions are all non-negative, i.e.
/// dst = low + dim + high >= 0. In this case the pad op is equivalent to
/// slicing the src
namespace {
/// This class wraps the logic for decomposing vpad op that has non-zero low or
/// high on one single dimension. It will generate a broadcast op to fill the
/// low (beginning of dst tensor) with padValue, a broadcast op to fill the high
/// (end of dst tensor) with padValue, and a copy op to copy mid (middle of dst
/// tensor that corresponds to original src tensor) from src to dst.
class VPadOpDecomposer {
public:
  VPadOpDecomposer(const VPadOpDecomposer &) = delete;
  VPadOpDecomposer &operator=(const VPadOpDecomposer &) = delete;
  VPadOpDecomposer(VPadOpDecomposer &&) = delete;
  VPadOpDecomposer &operator=(VPadOpDecomposer &&) = delete;

  static inline FailureOr<SmallVector<Value>> run(VPadOp op,
                                                  OpBuilder &builder) {
    if (op.hasPureTensorSemantics()) {
      return failure();
    }
    ArrayRef<int64_t> staticLowPad = op.getStaticLow();
    ArrayRef<int64_t> staticHighPad = op.getStaticHigh();
    std::optional<unsigned> optPadDim = std::nullopt;
    for (const auto &[idx, low, high] :
         llvm::enumerate(staticLowPad, staticHighPad)) {
      // If low or high is non zero or dynamic (equals to ShapedType::kDynamic =
      // -2^63, which is also non zero)
      if (low != 0 || high != 0) {
        if (optPadDim.has_value())
          // not support decomposing multi-dim padding for now
          return failure();
        optPadDim = idx;
      }
    }
    if (!optPadDim.has_value()) {
      // not padding on any dim: equivalent to copy op
      builder.create<hivm::CopyOp>(op->getLoc(), TypeRange(), op.getSrc(),
                                   op.getDst());
    } else {
      unsigned padDim = optPadDim.value();
      VPadOpDecomposer decomposer(op, builder);
      if (staticLowPad[padDim] != 0) // non zero or dynamic
        decomposer.broadcastLow(padDim);
      if (staticHighPad[padDim] != 0) // non zero or dynamic
        decomposer.broadcastHigh(padDim);
      decomposer.copySrcToDst(padDim);
    }
    return SmallVector<Value>{};
  }

private:
  OpBuilder &builder;
  VPadOp op;
  // All the fields below are shorthands of the fields in VPadOp
  const SmallVector<OpFoldResult> mixedLowPad, mixedHighPad, srcSizes, dstSizes;

  const SmallVector<OpFoldResult> allOneVecStrides;

  VPadOpDecomposer(VPadOp op, OpBuilder &builder)
      : builder(builder), op(op), mixedLowPad(op.getMixedLowPad()),
        mixedHighPad(op.getMixedHighPad()),
        srcSizes(memref::getMixedSizes(builder, op->getLoc(), op.getSrc())),
        dstSizes(memref::getMixedSizes(builder, op->getLoc(), op.getDst())),
        allOneVecStrides(srcSizes.size(), builder.getIndexAttr(1)) {}

  /// Saturates an affine expression to the range [0, maxValue].
  /// This implements: result = min(max(0, expr), maxValue)
  /// Where expr is a formula that we are going to compute
  ///
  /// Cases handled:
  /// - If expr < 0: returns 0 (clamps negative values to zero)
  /// - If 0 <= expr <= maxValue: returns expr (value is already in valid range)
  /// - If expr > maxValue: returns maxValue (clamps oversized values to
  /// maximum)
  ///
  /// This prevents negative indices and out-of-bounds access, ensures iteration
  /// stays within valid tensor dimensions, guarantees addresses stay within
  /// allocated regions
  ///
  /// \param expr The affine expression to saturate (e.g., computed index)
  /// \param operands The operand values for evaluating the expression
  /// \param maxValue The upper bound (e.g., array size - 1, tensor dimension)
  /// \return Saturated value guaranteed to be in range [0, maxValue]
  inline OpFoldResult getSaturatedIndex(AffineExpr expr,
                                        ArrayRef<OpFoldResult> operands,
                                        OpFoldResult maxValue) {
    const AffineExpr zero = builder.getAffineConstantExpr(0);
    AffineMap saturatingMap =
        AffineMap::get(0, operands.size(), {expr, zero}, builder.getContext());
    OpFoldResult positiveIdx = affine::makeComposedFoldedAffineMax(
        builder, op->getLoc(), saturatingMap, operands);
    return affine::makeComposedFoldedAffineMin(
        builder, op->getLoc(),
        AffineMap::getMultiDimIdentityMap(2, builder.getContext()),
        {positiveIdx, maxValue});
  }

  /// Creates a subview on the destination tensor corresponding to the "low"
  /// padding region
  /// and broadcasts it with the pad value.
  ///
  /// This handles the beginning portion of the padded tensor where we need to
  /// fill with pad values before the actual source data starts.
  ///
  /// Cases handled:
  /// - If low < 0: broadcasts an empty subview--subview with dimSize 0 at its
  /// padDim (no low padding needed)
  /// - If low > dstSize: the entire destination is low padding (source data
  /// doesn't fit)
  /// - If 0 <= low <= dstSize: broadcasts exactly 'low' elements at the
  /// beginning
  ///
  /// The subview always starts at offset 0 and extends for min(max(0, low),
  /// dstSize) elements in the padding dimension, while maintaining source sizes
  /// and zero offsets in other dimensions.
  ///
  /// \param padDim The dimension along which padding is being applied
  inline void broadcastLow(const unsigned padDim) {
    // offsets of subview: all zero (start from beginning of destination)
    const SmallVector<OpFoldResult> lowOffsets(srcSizes.size(),
                                               builder.getIndexAttr(0));
    SmallVector<OpFoldResult> lowPadSizes = srcSizes;
    lowPadSizes[padDim] =
        getSaturatedIndex(getIdExpr(), {mixedLowPad[padDim]},
                          /*maxValue = dstSize*/ dstSizes[padDim]);
    auto subviewLow = builder.create<memref::SubViewOp>(
        op->getLoc(), /*source=*/op.getDst(), /*offsets=*/lowOffsets,
        /*sizes=*/lowPadSizes, /*strides=*/allOneVecStrides);
    builder.create<hivm::VBrcOp>(op->getLoc(), TypeRange(), op.getPadValue(),
                                 subviewLow);
  }

  /// Creates a subview on the destination tensor corresponding to the "high"
  /// padding region and broadcasts it with the pad value.
  ///
  /// This handles the end portion of the padded tensor where we need to fill
  /// with pad values after the actual source data ends.
  ///
  /// Cases handled:
  /// - If high < 0: broadcasts an empty subview (no high padding needed)
  ///   subview size at padDim dimension is 0
  /// Let's define remainingSize as in (lowPad + srcSize)
  /// - If remainingSize >= destSize: no room for high padding (offset
  ///   at/beyond end)
  /// - If high > remaining space: clamps high padding to available space
  /// - Normal case: broadcasts 'high' elements starting after source data
  ///
  /// The subview starts at offset (low + srcSize) and extends for the remaining
  /// space in the padding dimension, while maintaining source sizes and zero
  /// offsets in other dimensions.
  ///
  /// @param padDim The dimension along which padding is being applied
  inline void broadcastHigh(const unsigned padDim) {
    // offsets of subview: On padDim if satisfies 0 <= srcSize+low <=
    // low+srcSize+high; On other dims trivially, zero
    SmallVector<OpFoldResult> rightOffsets(srcSizes.size(),
                                           builder.getIndexAttr(0));
    rightOffsets[padDim] = getSaturatedIndex(
        getBinAddExpr(), {mixedLowPad[padDim], srcSizes[padDim]},
        /*maxValue = dstSize*/ dstSizes[padDim]);
    SmallVector<OpFoldResult> rightPadSizes = srcSizes;
    rightPadSizes[padDim] =
        getSaturatedIndex(getIdExpr(), {mixedHighPad[padDim]},
                          /*maxValue = dstSize*/ dstSizes[padDim]);
    auto subviewRight = builder.create<memref::SubViewOp>(
        op->getLoc(), /*source=*/op.getDst(), /*offsets=*/rightOffsets,
        /*sizes=*/rightPadSizes, /*strides=*/allOneVecStrides);
    builder.create<hivm::VBrcOp>(op->getLoc(), TypeRange(), op.getPadValue(),
                                 subviewRight);
  }

  /// Creates a subview on the destination tensor corresponding to the "mid"
  /// region and copied it with the values from source tensor.
  ///
  /// Cases handled:
  /// - Normal case: copy 'srcSize' elements from source to destination
  /// - If high + srcSize < 0 or low + srcSize < 0: copies an empty subview (no
  /// copy needed). Subview size at padDim dimension is 0
  /// - Otherwise,
  ///   If high < 0, low >= 0: copies source tensor from 0 to srcSize - |high|
  ///   If low < 0, high >= 0: copies source tensor from |low| to srcSize
  ///   If low < 0, high < 0: copies source tensor from |low| to srcSize -
  ///   |high|
  ///
  /// In the fomula below, we use " a[[ b ]]c " to represent the result of b
  /// after saturated into range [a,c], i.e. "a [[ b ]] c" = min(max(a,b), c)
  inline void copySrcToDst(const unsigned padDim) {
    // Gettting the subview on SRC:

    // offsets of the subview on SRC: On padDim, offset = 0[[ -low ]]srcSize;
    // On other dims, all zero. Note that:
    // *       If low < 0, then src is truncated from |low|.
    // *       If srcSize < |low|, meaning that src won't contribute to dst. The
    // subview from SRC is empty.
    SmallVector<OpFoldResult> midOffsetsOnSrc(srcSizes.size(),
                                              builder.getIndexAttr(0));
    midOffsetsOnSrc[padDim] = getSaturatedIndex(
        getNegExpr(), {mixedLowPad[padDim]}, /*srcSize*/ srcSizes[padDim]);

    // Sizes of the subview on SRC: On padDim, size = rIdx - offset, where
    // rIdx = 0[[srcSize + high]]srcSize; on other dims, equal to SRC sizes.

    // Here we prove that the subview is a valid subview on SRC. Note that
    // offset + size = rIdx - offset + offset = rIdx < srcSize, so it is
    // sufficient to prove by showing (*) size >= 0.
    // *      If low > 0, high > 0, meaning that src is fully copied. Here
    // offset = 0, size = rIdx = 0[[srcSize + high]]srcSize = srcSize  (*)
    // *      If low > 0, high < 0, meaning that src is truncated from high.
    // Here offset = 0, so size = rIdx  (*)
    // *      If low < 0, high > 0, meaning that src is truncated from low. Here
    // rIdx = srcSize, size = srcSize - offset. Since 0 <= offset <= srcSize,
    // srcSize >= size >= 0 (*).
    // *      If low < 0, high < 0, meaning that src is truncated from both low
    // and high. However, the resulting dst is still non-neg (assume no
    // dimension in tensor can be negative), therefore the dst is purely
    // produced by copying the remaining parts of src. Then 0 <= srcSize + low +
    // high <= srcSize + high <= srcSize, and -low < srcSize. Therefore offset =
    // -low, rIdx = srcSize+high, hence size = rIdx - offset = srcSize+high+low
    // >= 0 (*), which is consistant with dst
    SmallVector<OpFoldResult> midSizesOnSrc = srcSizes;
    OpFoldResult rIdx = getSaturatedIndex(
        getBinAddExpr(), {srcSizes[padDim], mixedHighPad[padDim]},
        /*srcSize*/ srcSizes[padDim]);
    midSizesOnSrc[padDim] = affine::makeComposedFoldedAffineApply(
        builder, op->getLoc(), getBinSubExpr(),
        {rIdx, /*offset*/ midOffsetsOnSrc[padDim]});

    // using all 1 stride to create subview of SRC
    auto subviewMidOnSrc = builder.create<memref::SubViewOp>(
        op->getLoc(), /*source=*/op.getSrc(), /*offsets=*/midOffsetsOnSrc,
        /*sizes=*/midSizesOnSrc, /*strides=*/allOneVecStrides);

    // Gettting the subview on DST:

    // offsets on Dst: On padDim, offset' = " 0[[ low ]]low+srcSize+high "; on
    // other dims, all zero
    SmallVector<OpFoldResult> midOffsetsOnDst(srcSizes.size(),
                                              builder.getIndexAttr(0));
    midOffsetsOnDst[padDim] =
        getSaturatedIndex(getIdExpr(), {mixedLowPad[padDim]},
                          /*low+srcSize+high = dst*/ dstSizes[padDim]);

    // Sizes on Dst: equals to size on Src

    // Here we prove that the subview is a valid subview on DST. Since 0 <=
    // offset' <= low+srcSize+high, it is sufficient to prove by showing the
    // rightmost index rIdx' is valid in DST, i.e. rIdx' = offset' + size = 0[[
    // low ]]low+srcSize+high + 0[[srcSize + high]]srcSize - 0[[ -low ]]srcSize
    // <= dst = srcSize + low + high (*)
    // *      if low > 0, high > 0, rIdx' = low + srcSize < low + srcSize + high
    // (*)
    // *      if low < 0, high > 0, rIdx' = 0 + srcSize - min(srcSize, -low) =
    // max(0, srcSize + low) < srcSize + low + high (*)
    // *      if low > 0, high < 0, rIdx' = min(low, low+srcSize+high) +
    // max(srcSize+high, 0) = low + min(0, srcSize+high) + max(srcSize+high, 0)
    // = low + srcSize + high (*)
    // *      if low < 0, high < 0, rIdx' = 0 + max(srcSize+high, 0) - min(-low,
    // srcSize) = max(srcSize + high, 0) + max(low, -srcSize) = max(srcSize +
    // low + high, high, low, -srcSize) = srcSize + low + high (*) Therefore,
    // the DST subview is a valid subview

    // using all 1 stride to create subview of DST
    auto subviewMidOnDst = builder.create<memref::SubViewOp>(
        op->getLoc(), /*source=*/op.getDst(), /*offsets=*/midOffsetsOnDst,
        /*sizes=*/midSizesOnSrc, /*strides=*/allOneVecStrides);

    // Copy mid Src to Dst
    builder.create<hivm::CopyOp>(op->getLoc(), TypeRange(), subviewMidOnSrc,
                                 subviewMidOnDst);
  }

  // util functions
  inline AffineExpr getBinAddExpr() {
    return builder.getAffineSymbolExpr(0) + builder.getAffineSymbolExpr(1);
  }
  inline AffineExpr getBinSubExpr() {
    return builder.getAffineSymbolExpr(0) - builder.getAffineSymbolExpr(1);
  }
  inline AffineExpr getIdExpr() { return builder.getAffineSymbolExpr(0); }
  inline AffineExpr getNegExpr() { return -builder.getAffineSymbolExpr(0); }
};
} // namespace

FailureOr<SmallVector<Value>> VPadOp::decomposeOperation(PatternRewriter &b) {
  return VPadOpDecomposer::run(*this, b);
}

//===----------------------------------------------------------------------===//
// VReduceOp
//===----------------------------------------------------------------------===//

namespace mlir::hivm {
FailureOr<SmallVector<Value>> decomposeMultiAxesVReduceOp(hivm::VReduceOp op,
                                                          OpBuilder &builder) {
  // Create tmp, which is same as src
  Value tmpOdd = mlir::utils::createTmpBufferOrTensorWithTargetType(
      builder, op.getLoc(), op.getSrc());
  Value tmpEven = mlir::utils::createTmpBufferOrTensorWithTargetType(
      builder, op.getLoc(), op.getSrc());

  auto src = op.getSrc();
  auto srcShapedType = cast<ShapedType>(src.getType());
  auto srcShapes = srcShapedType.getShape();
  // Prepare offset, sizes and strides for SubViewOp
  const SmallVector<OpFoldResult> vecOffsets(srcShapes.size(),
                                             builder.getIndexAttr(0));
  const SmallVector<OpFoldResult> vecStrides(srcShapes.size(),
                                             builder.getIndexAttr(1));
  const bool hasPureTensor = op.hasPureTensorSemantics();
  // Init sliceSizes using src
  SmallVector<OpFoldResult> sliceSizes =
      hasPureTensor ? tensor::getMixedSizes(builder, op.getLoc(), src)
                    : memref::getMixedSizes(builder, op.getLoc(), src);

  Value curSrc = src;
  auto dst = op.getDstValue();
  hivm::VReduceOp tmpReduceOp;
  const auto reduceDims = op.getReduceDims();
  const int reduceDimSize = static_cast<int>(reduceDims.size());
  // Loop from outer to inner axis.
  // The count of created VReduceOp would be reduceDimSize.
  // e.g.
  // reduceDims is [0, 2, 4], reduceDimSize = 3,
  // then loop i from 0 to 1 to 2,
  // loop i=0: src         to tmp_even_subview, reduce axis is 0,
  // loop i=1: tmp_even_subview to tmp_odd_subview, reduce axis is 2,
  // loop i=2: tmp_odd_subview to dst, reduce axis is 4.
  // Note that the final step loop2 must be tmp to dst.
  for (int i = 0; i < reduceDimSize; ++i) {
    // From the example above, dst = [tmp_even_subview, tmp_odd_subview, dst],
    // curFullDst is determined by the odd or even value of i.
    Value curFullDst = (reduceDimSize - 1 - i) % 2 == 0 ? tmpEven : tmpOdd;
    Value curDst;
    if (i == reduceDimSize - 1) {
      // No need to get subview
      curDst = dst;
    } else {
      // sliceSizes need to set the value of reduce idx to 1
      sliceSizes[reduceDims[i]] = builder.getIndexAttr(1);
      curDst = utils::getSlice(builder, op.getLoc(), curFullDst, vecOffsets,
                               sliceSizes, vecStrides);
    }

    auto singleReduceDim =
        builder.getDenseI64ArrayAttr({static_cast<int64_t>(reduceDims[i])});
    auto curDstType = curDst.getType();
    TypeRange resTypeRange =
        hasPureTensor ? TypeRange(curDstType) : TypeRange();
    tmpReduceOp =
        builder.create<hivm::VReduceOp>(op.getLoc(), resTypeRange, curSrc,
                                        curDst, op.getArith(), singleReduceDim);

    // Update curSrc for next use in loop
    curSrc =
        hasPureTensor ? tmpReduceOp->getResult(0) : tmpReduceOp.getDstValue();
  }
  SmallVector<Value> res = {};
  if (hasPureTensor)
    res.push_back(tmpReduceOp->getResult(0));
  return res;
}
} // namespace mlir::hivm

FailureOr<SmallVector<Value>> VReduceOp::decomposeOperation(PatternRewriter &b) {
  const int reduceDimSize = static_cast<int>(getReduceDims().size());
  if (reduceDimSize < 2) {
    return failure();
  }

  if (!hasPureBufferSemantics() && !hasPureTensorSemantics()) {
    return emitOpError(
        "hivm::VReduceOp should have pure buffer or tensor Semantics!");
  }

  return decomposeMultiAxesVReduceOp(*this, b);
}

//===----------------------------------------------------------------------===//
// VTransposeOp
//===----------------------------------------------------------------------===//

namespace mlir::hivm {
static Value getReshapedValue(OpBuilder &builder, Location loc, Value v,
                              llvm::ArrayRef<int64_t> newShape) {
  auto type = v.getType();
  auto elemType = cast<ShapedType>(type).getElementType();

  MemRefType newType = mlir::MemRefType::get(newShape, elemType);

  auto prevMemSpace = cast<MemRefType>(v.getType()).getMemorySpace();
  if (prevMemSpace) {
    newType = cast<MemRefType>(getBaseMemRefTypeWithNewScope(
        newType, cast<AddressSpaceAttr>(prevMemSpace)));
  }

  MemRefType idxsType = mlir::MemRefType::get(
      ArrayRef<int64_t>(newShape.size()), builder.getI64Type());

  auto gmSpaceAttr =
      AddressSpaceAttr::get(builder.getContext(), hivm::AddressSpace::UB);
  idxsType = cast<MemRefType>(
      getBaseMemRefTypeWithNewScope(idxsType, gmSpaceAttr));

  auto memrefIdxs = builder.create<memref::AllocOp>(loc, idxsType);
  for (auto [idx, dim] : llvm::enumerate(newShape)) {
    auto idxValue = builder.create<arith::ConstantIndexOp>(loc, idx);
    auto dimValue =
        builder.create<arith::ConstantOp>(loc, builder.getI64IntegerAttr(dim));

    builder.create<memref::StoreOp>(loc, dimValue, memrefIdxs,
                                    ValueRange{idxValue});
  }

  Value reshapedValue =
      builder.create<memref::ReshapeOp>(loc, newType, v, memrefIdxs);

  return reshapedValue;
}

static Value reshapeAndTranspose2DStep(OpBuilder &builder, Location loc,
                                       Value v, int64_t reshapeCoef) {
  auto shapedType = cast<ShapedType>(v.getType());
  auto elemType = shapedType.getElementType();

  auto inputShape = shapedType.getShape();
  auto rank = inputShape.size();

  // 1. (Y*C, X) reshape to (Y, C*X)
  llvm::SmallVector<int64_t> newShape(inputShape.begin(), inputShape.end());
  newShape[rank - 2] /= reshapeCoef;
  newShape[rank - 1] *= reshapeCoef;

  auto reshapedValue = getReshapedValue(builder, loc, v, newShape);

  // 2. (Y, C*X) transpsoe to (C*X, Y)
  std::swap(newShape[rank - 2], newShape[rank - 1]);
  auto transposedBuffer = utils::createTmpBufferOrTensorWithTargetType(
      builder, loc, reshapedValue, elemType, newShape);

  auto permArray = llvm::to_vector(llvm::iota_range<int64_t>(0, rank, false));
  std::swap(permArray[rank - 2], permArray[rank - 1]);

  auto defaultPerm = builder.getDenseI64ArrayAttr(permArray);
  auto transposeOp = builder.create<hivm::VTransposeOp>(
      loc, TypeRange(), reshapedValue, transposedBuffer, defaultPerm);

  return transposeOp.getDst();
}

static FailureOr<SmallVector<Value>>
decomposeUnalignTransposeOp(VTransposeOp op, OpBuilder &builder) {
  if (!op.getDisableAlign()) {
    return failure();
  }

  if (!op.hasPureBufferSemantics()) {
    return failure();
  }

  auto src = op.getSrc();
  auto srcMemrefType = cast<MemRefType>(src.getType());
  auto srcSpace = srcMemrefType.getMemorySpace();
  if (!srcSpace) {
    return failure();
  }

  std::vector<std::unique_ptr<util::OperAlignInfo>> alignList;
  if (getUnAlignSizeInfo(op, &alignList).failed()) {
    return failure();
  }

  auto inputType = cast<ShapedType>(op.getSrc().getType());

  auto inputShape = inputType.getShape();

  auto elemTypeBytes =
      inputType.getElementTypeBitWidth() / mlir::utils::INTR_BITS_PER_BYTE;

  SmallVector<int64_t> transposeLoopDims;
  op.getTransposeLoopDims(transposeLoopDims);

  auto lastAlign =
      alignList[0]->alignBytes[0] / static_cast<int>(elemTypeBytes);
  auto lastDim = inputShape[transposeLoopDims[1]];

  // (K * lastAlign, lastDim) -> (K, lastAlign * lastDim) -> (lastAlign *
  // lastDim, K)
  auto firstStepResult =
      reshapeAndTranspose2DStep(builder, op.getLoc(), op.getSrc(), lastAlign);

  // (lastAlign * lastDim, K) -> (lastAlign, lastDim * K) -> (lastDim * K,
  // lastAlign)
  auto secondStepResult =
      reshapeAndTranspose2DStep(builder, op.getLoc(), firstStepResult, lastDim);

  // (lastDim * K, lastAlign) -> (lastDim, K * lastAlign)
  auto rank = inputShape.size();
  auto transposedInputShape = llvm::to_vector(inputShape);
  std::swap(transposedInputShape[rank - 2], transposedInputShape[rank - 1]);

  auto thirdStepResult = getReshapedValue(
      builder, op.getLoc(), secondStepResult, transposedInputShape);

  mlir::IRRewriter rewriter(builder);
  rewriter.replaceAllUsesWith(op.getDst(), thirdStepResult);

  return SmallVector<Value>();
}

} // namespace mlir::hivm

FailureOr<SmallVector<Value>> VTransposeOp::decomposeOperation(PatternRewriter &b) {
  return decomposeUnalignTransposeOp(*this, b);
}

// if src0 (m, stride[1]) op src1 (m, stride[n])
// after liftLowestStride Pass will be 2d :
// src0 (mx1, stride[1, 1])  src1 (mx1, stride[n, 1]) which vector instruction
// not support src0 transforms by:
// 1. src0 broadcast to a new buffer with mxn stride[n, 1]
// 2. subview mxn -> mx1 stride[n, 1]
// 3. new_src0 (mx1, stride[n, 1])  src1 (mx1, stride[n, 1])
static Value alignElementwiseStrides(OpBuilder &b, Location loc, Value src0,
                                     Value src1) {
  auto type0 = dyn_cast<MemRefType>(src0.getType());
  auto type1 = dyn_cast<MemRefType>(src1.getType());

  // only for binary vector op
  // after LIFT_LOWEST_STRIDE Pass, rank will be >= 2
  // TODO: only support 2d scenario now, other scenario need to be support.
  if (!type0 || !type1 || type0.getRank() != 2 || type1.getRank() != 2) {
    return src0;
  }

  // as for broadcast scenario, not to handle now.
  if (type0.getDimSize(0) != type1.getDimSize(0) ||
      type0.getDimSize(1) != type1.getDimSize(1)) {
    return src0;
  }

  int64_t offset0, offset1;
  SmallVector<int64_t, 2> strides0, strides1;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  if (failed(getStridesAndOffset(type0, strides0, offset0)) ||
      failed(getStridesAndOffset(type1, strides1, offset1))) {
#else
  if (failed(type0.getStridesAndOffset(strides0, offset0)) ||
      failed(type1.getStridesAndOffset(strides1, offset1))) {
#endif
    return src0;
  }

  int64_t strideL = strides0[0];
  int64_t strideR = strides1[0];
  if (strideL == 1 && strideR > 1) {
    int64_t dim0 = type0.getDimSize(0);
    int64_t dim1 = type0.getDimSize(1);

    // only dim1 == 1 can be broadcast
    if (dim1 != 1) {
      return src0;
    }

    int n = strideR;
    auto ctx = b.getContext();
    auto elemType = type0.getElementType();
    auto addrSpace = type0.getMemorySpace();

    // alloc buffer, size = dim0 x n
    SmallVector<int64_t, 2> expandedShape = {dim0, n};
    StridedLayoutAttr layout = {};
    auto expandedType =
        MemRefType::get(expandedShape, elemType, layout, addrSpace);
    Value expandedBuffer = b.create<memref::AllocOp>(loc, expandedType);

    // dim0x1 broadcat to dim0xn broadDim=1
    b.create<hivm::VBrcOp>(loc, TypeRange(), src0, expandedBuffer,
                           b.getDenseI64ArrayAttr({1}));

    // subview to get dim0x1 with stride[n, 1]
    auto subviewLayout = StridedLayoutAttr::get(ctx, 0, {n, 1});
    auto subviewType =
        MemRefType::get({dim0, dim1}, elemType, subviewLayout, addrSpace);

    SmallVector<OpFoldResult> offsets = {b.getIndexAttr(0), b.getIndexAttr(0)};
    SmallVector<OpFoldResult> sizes = {b.getIndexAttr(dim0),
                                       b.getIndexAttr(dim1)};
    SmallVector<OpFoldResult> strides = {b.getIndexAttr(1), b.getIndexAttr(1)};
    Value alignSrc =
        b.create<memref::SubViewOp>(loc, subviewType, expandedBuffer, offsets,
                                    sizes, strides)
            .getResult();
    return alignSrc;
  }
  return src0;
}

template <typename OpType>
static FailureOr<SmallVector<Value>> decomposeBinaryVecOpLayout(OpType op,
                                                                OpBuilder &b) {
  if (op.hasPureTensorSemantics()) {
    return failure();
  }

  Value lhs = op.getDpsInputs()[0];
  Value rhs = op.getDpsInputs()[1];
  Location loc = op.getLoc();

  Value alignedLhs = alignElementwiseStrides(b, loc, lhs, rhs);
  if (alignedLhs != lhs) {
    b.create<OpType>(loc, TypeRange{}, ValueRange{alignedLhs, rhs},
                     op.getDst());
    return SmallVector<Value>{};
  }

  Value alignedRhs = alignElementwiseStrides(b, loc, rhs, lhs);
  if (alignedRhs != rhs) {
    b.create<OpType>(loc, TypeRange{}, ValueRange{lhs, alignedRhs},
                     op.getDst());
    return SmallVector<Value>{};
  }

  return failure();
}

//===----------------------------------------------------------------------===//
// StoreOp
//===----------------------------------------------------------------------===//

constexpr int kMaxRecursionDepth = 16;

/// Whether the UB start address of `src` is provably 32-byte aligned for
/// every runtime value of its dynamic offsets.
///
/// Relative to the allocation the start is `c + sum(d_i * s_i)` elements: `c`
/// collects the constant offsets of the view chain, `d_i` are the dynamic
/// subview offsets and `s_i` the strides they are multiplied with. It is
/// aligned when `c` is aligned and every `s_i` covers whole alignment blocks,
/// whatever `d_i` is. A source the view chain cannot describe this way is
/// treated as unaligned.
static bool isStartProvablyUBAligned(Value src) {
  auto srcType = dyn_cast<MemRefType>(src.getType());
  if (!srcType)
    return false;

  // i1 has no settled in-memory element width here; leave those stores alone
  // rather than guess.
  if (srcType.getElementType().isInteger(1))
    return true;

  constexpr int64_t alignBits = utils::kUBAlignSizeInBits;
  const int64_t elemBits = srcType.getElementTypeBitWidth();
  int64_t constBits = 0;
  // Adds `bits` to the constant offset; false on overflow.
  auto addConstBits = [&](int64_t bits) {
    return !llvm::AddOverflow(constBits, bits, constBits);
  };
  auto addConstElems = [&](int64_t factor) {
    int64_t bits;
    return !llvm::MulOverflow(factor, elemBits, bits) && addConstBits(bits);
  };

  Value current = src;
  while (Operation *defOp = current.getDefiningOp()) {
    if (isa<memref::AllocOp>(defOp))
      break;
    if (auto viewOp = dyn_cast<memref::ViewOp>(defOp)) {
      auto shift = getConstantIntValue(viewOp.getByteShift());
      if (!shift || !addConstBits(*shift * utils::kBitsToByte))
        return false;
      current = viewOp.getSource();
      continue;
    }
    if (auto subview = dyn_cast<memref::SubViewOp>(defOp)) {
      // The offsets index into the source, so they scale with its strides.
      auto sourceType = dyn_cast<MemRefType>(subview.getSource().getType());
      SmallVector<int64_t> strides;
      int64_t offset;
      if (!sourceType ||
          failed(utils::getStridesAndOffsetCompat(sourceType, strides, offset)))
        return false;
      for (auto [offsetOfDim, stride] :
           llvm::zip(subview.getMixedOffsets(), strides)) {
        // A dynamic stride is a placeholder, not a number to multiply with.
        if (stride == ShapedType::kDynamic)
          return false;
        int64_t elems, bits;
        if (auto constant = getConstantIntValue(offsetOfDim)) {
          if (llvm::MulOverflow(*constant, stride, elems) ||
              !addConstElems(elems))
            return false;
        } else if (llvm::MulOverflow(stride, elemBits, bits) ||
                   bits % alignBits != 0) {
          return false;
        }
      }
      current = subview.getSource();
      continue;
    }
    // These operations reset or extract descriptor metadata, so the offsets
    // collected so far cannot describe the access relative to the alloc.
    if (isa<memref::ReinterpretCastOp, memref::ExtractStridedMetadataOp,
            memref::MemorySpaceCastOp>(defOp))
      return false;
    // Only memref views have been checked for this offset calculation.
    if (!isa<memref::MemRefDialect>(defOp->getDialect()))
      return false;
    auto view = dyn_cast<ViewLikeOpInterface>(defOp);
    if (!view)
      return false;
    current = view.getViewSource();
  }

  if (!current.getDefiningOp<memref::AllocOp>())
    return false;
  return constBits % alignBits == 0;
}

static bool isInSpace(Value v, hivm::AddressSpace space) {
  auto attr = GetBufferSpaceAttr(v);
  return attr.has_value() && attr->getAddressSpace() == space;
}

/// Walks up the view chain for a static shape of the same element type and
/// rank as `src`, to back a temporary allocation.
static std::optional<MemRefType> findStaticTemplateType(Value src) {
  auto srcType = cast<MemRefType>(src.getType());

  // A rank-reducing subview keeps the source's static extents on the
  // dimensions it did not drop.
  if (auto subview = src.getDefiningOp<memref::SubViewOp>()) {
    auto sourceType = cast<MemRefType>(subview.getSource().getType());
    if (sourceType.getRank() > srcType.getRank() &&
        sourceType.hasStaticShape() &&
        sourceType.getElementType() == srcType.getElementType()) {
      llvm::SmallBitVector dropped = subview.getDroppedDims();
      SmallVector<int64_t> shape;
      for (int64_t i = 0, e = sourceType.getRank(); i < e; ++i)
        if (!dropped.test(i))
          shape.push_back(sourceType.getDimSize(i));
      if (static_cast<int64_t>(shape.size()) == srcType.getRank())
        return MemRefType::get(shape, srcType.getElementType(),
                               MemRefLayoutAttrInterface{},
                               sourceType.getMemorySpace());
    }
  }

  Value current = src;
  for (int depth = 0; depth <= kMaxRecursionDepth; ++depth) {
    auto type = dyn_cast<MemRefType>(current.getType());
    if (!type)
      return std::nullopt;
    if (type.hasStaticShape() &&
        type.getElementType() == srcType.getElementType() &&
        type.getRank() == srcType.getRank())
      // Drop the layout: a non-identity layout would make the allocation
      // carry symbol operands, and the temporary is compact anyway.
      return MemRefType::get(type.getShape(), type.getElementType(),
                             MemRefLayoutAttrInterface{},
                             type.getMemorySpace());
    // Only a subview is crossed: it never reaches outside its source and
    // keeps the dimensions in place, so the source holds the view. Any other
    // operation may remap the elements, and the shape of an ancestor behind
    // it then says nothing about the capacity the view needs.
    auto subview = current.getDefiningOp<memref::SubViewOp>();
    if (!subview)
      return std::nullopt;
    current = subview.getSource();
  }
  return std::nullopt;
}

/// Builds the aligned replacement for `src`: a fresh allocation that starts at
/// offset 0.
///
/// Memory planning needs a static shape, so a dynamically shaped source is
/// copied into a clone of its nearest static ancestor, read through a
/// zero-offset subview that carries the dynamic extents.
static Value buildAlignedBuffer(PatternRewriter &b, Location loc, Value src) {
  auto srcType = cast<MemRefType>(src.getType());
  if (srcType.hasStaticShape())
    return utils::createTmpBufferOrTensorWithTargetType(b, loc, src);

  // The buffer-size passes turn a dynamic allocation into a byte array plus a
  // view, so stop at the nearest ancestor that can back the temporary.
  auto rootType = findStaticTemplateType(src);
  if (!rootType)
    return nullptr;
  auto tmpRoot = b.create<memref::AllocOp>(loc, *rootType);

  SmallVector<OpFoldResult> offsets(srcType.getRank(), b.getIndexAttr(0));
  // The strides of a subview are multiples of the source's strides, so unit
  // strides keep the allocation's row-major layout.
  SmallVector<OpFoldResult> strides(srcType.getRank(), b.getIndexAttr(1));
  SmallVector<OpFoldResult> sizes = memref::getMixedSizes(b, loc, src);
  return b.create<memref::SubViewOp>(loc, tmpRoot.getResult(), offsets, sizes,
                                     strides);
}

/// A store whose UB source does not start on a 32-byte boundary makes the
/// template fall back to a scalar loop, store_ubuf_to_gm_{1,2,3}d_by_scalar.
/// Whether that loop stores correctly depends on the architecture:
/// - A2 (Ascend910B) and A3 (Ascend910_93), the mem-based targets, write the
///   loop through the data cache and end it with dcci. The flush writes back
///   the whole cache line, so cores writing different bytes of one line
///   overwrite each other. Their stores are rewritten: the source is copied
///   into a freshly allocated, aligned UB buffer so that the store takes the
///   DMA path instead. A source whose offset cannot be shown to be aligned,
///   constant or not, is treated as unaligned.
/// - A5 (Ascend910_95) and the other reg-based targets write every element
///   with st_dev, directly to GM, and never flush a cache line. Their stores
///   are left alone.
FailureOr<SmallVector<Value>> StoreOp::decomposeOperation(PatternRewriter &b) {
  // Rewrite A2 and A3 only; see above for why A5 is left alone.
  ModuleOp moduleOp = getOperation()->getParentOfType<ModuleOp>();
  bool isA2 = mlir::hacc::utils::isAscend910B(moduleOp);
  bool isA3 = mlir::hacc::utils::isAscend910_93(moduleOp);
  if (!isA2 && !isA3)
    return failure();

  // Only buffer-semantics stores; this runs after bufferization.
  if (getResultTensor())
    return failure();
  Value src = getSrc();
  if (!isa<MemRefType>(src.getType()))
    return failure();
  if (!isInSpace(src, hivm::AddressSpace::UB) ||
      !isInSpace(getDst(), hivm::AddressSpace::GM))
    return failure();
  if (isAtomic())
    return failure();
  if (isStartProvablyUBAligned(src))
    return failure();

  Location loc = getLoc();
  Value tmp = buildAlignedBuffer(b, loc, src);
  if (!tmp)
    return failure();
  b.create<hivm::CopyOp>(loc, TypeRange{}, src, tmp);

  // The store reads the temporary asynchronously, so the buffer must not be
  // written again before that read completes. Memory planning gives a
  // loop-local allocation the same address on every iteration, so hoist the
  // allocation, which has no operands, out of every enclosing loop instead.
  Operation *allocOp = tmp.getDefiningOp();
  if (auto subview = dyn_cast_or_null<memref::SubViewOp>(allocOp))
    allocOp = subview.getSource().getDefiningOp();
  scf::ForOp outermostLoop;
  for (Operation *parent = getOperation()->getParentOp(); parent;
       parent = parent->getParentOp())
    if (auto forOp = dyn_cast<scf::ForOp>(parent))
      outermostLoop = forOp;
  if (outermostLoop && allocOp)
    b.moveOpBefore(allocOp, outermostLoop);

  // An empty result list makes the decompose pattern erase this store, so the
  // rewritten store is created next to it.
  auto newStore = b.create<hivm::StoreOp>(loc, TypeRange(), tmp, getDst());
  for (NamedAttribute attr : getOperation()->getAttrs())
    newStore->setAttr(attr.getName(), attr.getValue());
  return SmallVector<Value>();
}

// Binary VectorOp
#define DECOMPOSE_BINARY_VEC_OP(opName)                                        \
  FailureOr<SmallVector<Value>> opName::decomposeOperation(PatternRewriter &b) {     \
    return decomposeBinaryVecOpLayout(*this, b);                               \
  }

DECOMPOSE_BINARY_VEC_OP(VMulOp)
DECOMPOSE_BINARY_VEC_OP(VAndOp)
DECOMPOSE_BINARY_VEC_OP(VOrOp)
DECOMPOSE_BINARY_VEC_OP(VAddOp)
DECOMPOSE_BINARY_VEC_OP(VSubOp)
DECOMPOSE_BINARY_VEC_OP(VDivOp)
DECOMPOSE_BINARY_VEC_OP(VMaxOp)
DECOMPOSE_BINARY_VEC_OP(VMinOp)
DECOMPOSE_BINARY_VEC_OP(VXorOp)
