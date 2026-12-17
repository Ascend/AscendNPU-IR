//===- InferHIVMDataLayout.cpp - Infer Data Layout for HIVM Ops -----------===//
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
#include "bishengir/Dialect/HIVM/Transforms/InferHIVMDataLayout.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/Capability/DMA/CubeLoad/CubeLoadCapabilityQuery.h"
#include "bishengir/Dialect/HIVM/IR/CustomOp/DistributedTransformUtils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/IR/HIVMInterfaces.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"

#include <cassert>

#define DEBUG_TYPE "hivm-infer-layout"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define DBGSNL() (llvm::dbgs() << "\n")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir {
#define GEN_PASS_DEF_INFERHIVMDATALAYOUT
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace hivm;

namespace {

/// Mapping from <SrcLayout, DstLayout> to LayoutConversionKind.
const std::map<std::pair<hivm::DataLayout, hivm::DataLayout>,
               LayoutConversionKind>
    kSupportedConversion = {
        {{hivm::DataLayout::DOTA_ND, hivm::DataLayout::zN},
         LayoutConversionKind::DOT_ND_TO_zN},
        {{hivm::DataLayout::DOTB_ND, hivm::DataLayout::zN},
         LayoutConversionKind::DOT_ND_TO_zN},
        {{hivm::DataLayout::DOTA_ND, hivm::DataLayout::nZ},
         LayoutConversionKind::DOT_ND_TO_nZ},
        {{hivm::DataLayout::DOTB_ND, hivm::DataLayout::nZ},
         LayoutConversionKind::DOT_ND_TO_nZ},
        {{hivm::DataLayout::DOTC_ND, hivm::DataLayout::zN},
         LayoutConversionKind::DOT_ND_TO_zN},
        {{hivm::DataLayout::ND, hivm::DataLayout::zN},
         LayoutConversionKind::ND_TO_zN},
        {{hivm::DataLayout::ND, hivm::DataLayout::nZ},
         LayoutConversionKind::ND_TO_nZ},
        {{hivm::DataLayout::nZ, hivm::DataLayout::ND},
         LayoutConversionKind::nZ_TO_ND},
        {{hivm::DataLayout::zN, hivm::DataLayout::ND},
         LayoutConversionKind::zN_TO_ND},
        {{hivm::DataLayout::ND, hivm::DataLayout::SCALEA_zZ},
         LayoutConversionKind::DOT_SCALE_ND_TO_zZ},
        {{hivm::DataLayout::ND, hivm::DataLayout::SCALEB_nN},
         LayoutConversionKind::DOT_SCALE_DN_TO_nN},
        {{hivm::DataLayout::SCALEA_ND, hivm::DataLayout::SCALEA_zZ},
         LayoutConversionKind::DOT_SCALE_ND_TO_zZ},
        {{hivm::DataLayout::SCALEB_DN, hivm::DataLayout::SCALEB_nN},
         LayoutConversionKind::DOT_SCALE_DN_TO_nN},
};

inline bool isGlobalMemory(Value val) {
  std::optional<AddressSpaceAttr> maybeSpaceAttr = GetBufferSpaceAttr(val);
  return maybeSpaceAttr.has_value() &&
         maybeSpaceAttr->getAddressSpace() == AddressSpace::GM;
}

inline bool isFractalLayout(DataLayoutAttr layout) {
  if (!layout)
    return false;
  switch (layout.getDataLayout()) {
  case hivm::DataLayout::Fractal:
  case hivm::DataLayout::nZ:
  case hivm::DataLayout::zN:
    return true;
  default:
    return false;
  }
}

inline DataLayoutAttr makeFractalLayout(MemRefType type) {
  auto shape = type.getShape();
  int64_t rank = type.getRank();
  return DataLayoutAttr::get(
      type.getContext(), hivm::DataLayout::Fractal, /*transpose=*/nullptr,
      DenseI64ArrayAttr::get(type.getContext(),
                             {shape[rank - 2], shape[rank - 1]}));
}

inline DataLayoutAttr blockedFractalLayout(Value v) {
  if (auto mt = dyn_cast<MemRefType>(v.getType());
      mt && mt.hasRank() && mt.getRank() >= 4)
    return makeFractalLayout(mt);
  return nullptr;
}

inline DataLayoutAttr globalSeedLayout(Value v) {
  if (auto fractal = blockedFractalLayout(v))
    return fractal;
  return DataLayoutAttr::get(v.getContext(), hivm::DataLayout::ND);
}

constexpr llvm::StringLiteral kL2CacheModeAttr = "l2_cache_mode";

/// Find the `annotation.mark {l2_cache_mode = N}` that applies to the buffer
/// this copy fills.
///
/// The mark rides on the destination buffer rather than on the copy itself
/// because the Triton frontend lowers tl.load to a bare memref.copy and keeps
/// none of the load's own attributes.  It has to be read off the copy's
/// original target: rewriteAllocOp replaces that buffer with a freshly
/// allocated fractal one, so once the nd2nz exists its destination no longer
/// traces to the alloc the mark was attached to.
IntegerAttr l2CacheModeFromAnnotation(Operation &originalOp) {
  auto copyOp = dyn_cast<CopyOpInterface>(originalOp);
  if (!copyOp)
    return nullptr;
  auto dstAlloc = traceDefOp<memref::AllocOp>(copyOp.getTarget());
  if (!dstAlloc)
    return nullptr;
  auto funcOp = originalOp.getParentOfType<func::FuncOp>();
  if (!funcOp)
    return nullptr;

  IntegerAttr mode;
  funcOp.walk([&](annotation::MarkOp markOp) {
    auto modeAttr = markOp->getAttrOfType<IntegerAttr>(kL2CacheModeAttr);
    if (!modeAttr)
      return WalkResult::advance();
    auto markAlloc = traceDefOp<memref::AllocOp>(markOp.getSrc());
    if (!markAlloc || *markAlloc != *dstAlloc)
      return WalkResult::advance();
    mode = modeAttr;
    return WalkResult::interrupt();
  });
  return mode;
}

/// The L2 hint belongs to the data, not to the op that happened to be reading
/// it, so it has to survive the rewrite into ND2NZ.
///
/// Only an explicit annotation is honoured.  A load lowered from Triton also
/// reaches this pass carrying an eviction_policy, but that is the one the
/// frontend defaulted to rather than anything the kernel asked for, so
/// translating it would put a mode on every matmul operand instead of on the
/// one a kernel marked.  No annotation leaves the field at the 0 the library
/// hardcoded before.
inline IntegerAttr l2CacheModeOf(Operation &originalOp) {
  return l2CacheModeFromAnnotation(originalOp);
}

LogicalResult convertToBatchND2NZOp(Value src, Value dst, Operation &originalOp,
                                    OpBuilder &builder, bool batchMatmul) {
  // Initialize the whole destination tile once, including masked batch slices.
  if (auto load = dyn_cast<hivm::LoadOp>(originalOp);
      load && load.getInitOutBuffer()) {
    IRRewriter rewriter(builder);
    if (failed(initializeLoadPadBuffer(rewriter, load.getLoc(), dst,
                                       load.getPadValue(),
                                       load.getInitCondition())))
      return failure();
  }

  // Regbase keeps the batch dimension on the op so that the library call can
  // fold it into a single MTE2 descriptor; other architectures still need one
  // ND2NZ per batch.
  auto modeAttr = batchMatmul ? l2CacheModeOf(originalOp) : IntegerAttr{};
  auto elementType = cast<ShapedType>(src.getType()).getElementType();
  // One descriptor only when this architecture's batched ND2NZ row is Native.
  // C220 has the plain form and not the batch form, so it keeps the loop.
  if (batchMatmul &&
      isNativeNd2NzBatch(&originalOp, elementType,
                         cubeLoadSpaceOr(src.getType(), AddressSpace::GM),
                         cubeLoadSpaceOr(dst.getType(), AddressSpace::L1))) {
    auto op = builder.create<hivm::ND2NZOp>(src.getLoc(), TypeRange{},
                                            /*src=*/src,
                                            /*dst=*/dst, builder.getUnitAttr());
    if (modeAttr)
      op.setL2CacheModeAttr(modeAttr);
    return success();
  }

  auto buildLoopBody = [&src, &dst, &builder,
                        modeAttr](llvm::SmallVector<Value> indexes) -> void {
    auto getSub = [&builder, &indexes](Value val) -> Value {
      auto valType = llvm::dyn_cast<ShapedType>(val.getType());

      SmallVector<OpFoldResult> subOffsets(valType.getRank(),
                                           builder.getIndexAttr(0));
      subOffsets[0] = indexes[0];
      auto shape = getValueFromShape(val, builder);
      assert(succeeded(shape));
      SmallVector<OpFoldResult> subSizes = llvm::map_to_vector(
          *shape, [](Value val) { return OpFoldResult(val); });
      subSizes[0] = builder.getIndexAttr(1);
      SmallVector<OpFoldResult> subStrides(valType.getRank(),
                                           builder.getIndexAttr(1));
      auto subviewOp = builder.create<memref::SubViewOp>(
          val.getLoc(), val, subOffsets, subSizes, subStrides);
      SmallVector<ReassociationIndices> reassociation;
      reassociation.push_back({0, 1});
      for (int i = 2; i < valType.getRank(); ++i)
        reassociation.push_back({i});
      auto collapseOp = builder.create<memref::CollapseShapeOp>(
          val.getLoc(), subviewOp.getResult(), reassociation);
      return collapseOp.getResult();
    };

    auto subSrc = getSub(src);
    auto subDst = getSub(dst);

    auto op = builder.create<hivm::ND2NZOp>(src.getLoc(), TypeRange{},
                                            /*src=*/subSrc, /*dst=*/subDst,
                                            builder.getUnitAttr());
    if (modeAttr)
      op.setL2CacheModeAttr(modeAttr);
  };
  std::set<int> loopDims;
  loopDims.insert(0);
  createNestedLoops(builder, src.getLoc(), src, loopDims, buildLoopBody);
  return success();
}

void convertToND2NZOp(Value src, Value dst, Operation &originalOp,
                      bool batchMatmul,
                      OpBuilder &builder) {
  mlir::Value padValue = nullptr;
  mlir::Value initCondition = nullptr;
  bool hasInitOutBuffer = false;
  if (auto loadOp = dyn_cast_if_present<hivm::LoadOp>(originalOp)) {
    hasInitOutBuffer = loadOp.getInitOutBuffer();
    padValue = hasInitOutBuffer ? loadOp.getPadValue() : nullptr;
    initCondition = loadOp.getInitCondition();
  }
  builder.create<hivm::ND2NZOp>(
      src.getLoc(), TypeRange{}, src, dst, builder.getUnitAttr(),
      hasInitOutBuffer, padValue, initCondition,
      batchMatmul ? l2CacheModeOf(originalOp) : IntegerAttr{},
      /*pre_alloc=*/nullptr);
}

void convertToLoadMXScaleOp(Value src, Value dst, Operation &originalOp,
                            OpBuilder &builder, bool isTransposed) {
  builder.create<hivm::LoadMXScaleOp>(originalOp.getLoc(), Type(), src, dst,
                                      isTransposed, /*pre_alloc=*/nullptr);
}

} // namespace

//===----------------------------------------------------------------------===//
// Utilities
//===----------------------------------------------------------------------===//
DataLayoutAttr DataLayoutInferAndPropagateHelper::getTargetLayout(Value value) {
  return layout_info_.lookup(value).targetLayout;
}

DataLayoutAttr
DataLayoutInferAndPropagateHelper::getCurrentLayout(Value value) {
  return layout_info_.lookup(value).currentLayout;
}

void DataLayoutInferAndPropagateHelper::map(Value oldValue, Value newValue,
                                            DataLayoutAttr newLayout) {
  rewriteMappingWithLayout_[{oldValue, newLayout}] = newValue;
  (void)updateLayoutIfChanged(newValue, LayoutInfo{newLayout, newLayout});
}

/// Retrieves a value converted to the requested layout.
/// If the value's current layout differs from the requested layout, this
/// function looks up the rewritten value or creates a ConvertLayoutOp.
/// @param value The original value.
/// @param layout The desired data layout.
/// @return The value with the requested layout, or the original value if
///         conversion is not possible or not needed.
Value DataLayoutInferAndPropagateHelper::getValueAs(Value value,
                                                    DataLayoutAttr layout) {
  if (!layout) {
    return value;
  }
  if (!isa<BaseMemRefType>(value.getType())) {
    return value;
  }
  auto layoutIt = layout_info_.find(value);
  // We cannot determine current value's layout, skip.
  if (layoutIt == layout_info_.end()) {
    return value;
  }
  LayoutInfo info = layoutIt->second;
  // If current value's layout is already the requested layout, return.
  // TODO: might wanna check the fractal sizes(?)
  if (info.currentLayout.getDataLayout() == layout.getDataLayout()) {
    return value;
  }
  // Get current value's mapped to its target layout.
  auto rewriteIter = rewriteMappingWithLayout_.find({value, info.targetLayout});
  assert(rewriteIter != rewriteMappingWithLayout_.end());
  Value rewrittenValue = rewriteIter->second;
  // If the rewritten value has the requested layout, return.
  if (info.targetLayout == layout) {
    return rewrittenValue;
  }
  // Otherwise, try to create a ConvertLayoutOp between the rewritten value
  // and the requested layout.
  OpBuilder rewriter(value.getContext());
  rewriter.setInsertionPointAfterValue(value);
  FailureOr<ConvertLayoutOp> status = createLayoutConversion(
      rewrittenValue, {info.targetLayout, layout}, rewriter);
  if (failed(status)) {
    return value;
  }
  return (*status).getResult();
}

bool DataLayoutInferAndPropagateHelper::isConversionValid(
    const LayoutInfo &info) {
  auto currentLayout = info.currentLayout.getDataLayout();
  auto targetLayout = info.targetLayout.getDataLayout();
  auto it =
      kSupportedConversion.find(std::make_pair(currentLayout, targetLayout));
  return it != kSupportedConversion.cend();
}

FailureOr<SmallVector<Value>>
DataLayoutInferAndPropagateHelper::computeTargetLayoutShape(
    SmallVector<Value> currentShape, const LayoutInfo &info, OpBuilder &builder,
    Location loc) {
  if (info.noLayoutConflict())
    return currentShape;
  if (!isConversionValid(info))
    return failure();

  auto conversionKind = kSupportedConversion.at(std::make_pair(
      info.currentLayout.getDataLayout(), info.targetLayout.getDataLayout()));
  SmallVector<int64_t> kBlockSizes;
  auto fractalSizes = info.targetLayout.getFractalSizesArray();
  if (fractalSizes.has_value()) {
    for (int64_t kBlockSize : *fractalSizes) {
      kBlockSizes.push_back(kBlockSize);
    }
  }
  std::optional<bool> srcTransposeInfo = info.currentLayout.getTransposeValue();
  SmallVector<Value> transCurrentShape(currentShape);
  if (srcTransposeInfo.has_value() && srcTransposeInfo.value()) {
    auto srcRank = transCurrentShape.size();
    assert(srcRank >= 2);
    transCurrentShape[srcRank - 1] = currentShape[srcRank - 2];
    transCurrentShape[srcRank - 2] = currentShape[srcRank - 1];
  }

  switch (conversionKind) {
  case LayoutConversionKind::DOT_ND_TO_zN:
  case LayoutConversionKind::ND_TO_zN:
    return computeDOTNDToFractalzNShape(transCurrentShape, builder, loc,
                                        kBlockSizes);
  case LayoutConversionKind::DOT_ND_TO_nZ:
  case LayoutConversionKind::ND_TO_nZ:
    return computeDOTNDToFractalnZShape(transCurrentShape, builder, loc,
                                        kBlockSizes);
  case LayoutConversionKind::DOT_SCALE_ND_TO_zZ:
  case LayoutConversionKind::DOT_SCALE_DN_TO_nN:
    return computeScaleNDToFractalzZShape(transCurrentShape, builder, loc,
                                          kBlockSizes);
  case LayoutConversionKind::DOT_SCALE_DN_TO_zZ:
  case LayoutConversionKind::DOT_SCALE_ND_TO_nN:
    llvm::report_fatal_error("not implemented yet");
  default:
    return failure();
  }
}

FailureOr<SmallVector<Value>>
DataLayoutInferAndPropagateHelper::computeTargetLayoutOffset(
    SmallVector<Value> currentOffset, const LayoutInfo &info,
    OpBuilder &builder, Location loc) {
  if (!isConversionValid(info))
    return failure();
  auto conversionKind = kSupportedConversion.at(std::make_pair(
      info.currentLayout.getDataLayout(), info.targetLayout.getDataLayout()));
  SmallVector<int64_t> kBlockSizes;
  auto fractalSizes = info.targetLayout.getFractalSizesArray();
  if (fractalSizes.has_value()) {
    for (int64_t kBlockSize : fractalSizes.value()) {
      kBlockSizes.push_back(kBlockSize);
    }
  }

  std::optional<bool> srcTransposeInfo = info.currentLayout.getTransposeValue();
  SmallVector<Value> transCurrentOffset(currentOffset);
  if (srcTransposeInfo.has_value() && srcTransposeInfo.value()) {
    auto srcRank = transCurrentOffset.size();
    assert(srcRank >= 2);
    transCurrentOffset[srcRank - 1] = currentOffset[srcRank - 2];
    transCurrentOffset[srcRank - 2] = currentOffset[srcRank - 1];
  }

  switch (conversionKind) {
  case LayoutConversionKind::DOT_ND_TO_nZ:
  case LayoutConversionKind::ND_TO_nZ:
    return computeDOTNDToFractalnZOffset(transCurrentOffset, builder, loc,
                                         kBlockSizes);
  case LayoutConversionKind::DOT_ND_TO_zN:
  case LayoutConversionKind::ND_TO_zN:
    return computeDOTNDToFractalzNOffset(transCurrentOffset, builder, loc,
                                         kBlockSizes);
  case LayoutConversionKind::DOT_SCALE_ND_TO_zZ:
  case LayoutConversionKind::DOT_SCALE_DN_TO_nN:
    return computeScaleNDToFractalzZOffset(transCurrentOffset, builder, loc,
                                           kBlockSizes);
  case LayoutConversionKind::DOT_SCALE_DN_TO_zZ:
  case LayoutConversionKind::DOT_SCALE_ND_TO_nN:
    llvm::report_fatal_error("not implemented yet");
  default:
    return failure();
  }
}

FailureOr<SmallVector<Value>>
DataLayoutInferAndPropagateHelper::computeDOTNDToFractalzNOffset(
    SmallVector<Value> currentOffset, OpBuilder &builder, Location loc,
    SmallVector<int64_t> kBlockSizes) const {
  OpBuilder::InsertionGuard g(builder);
  uint batchIndexBias = currentOffset.size() - 2;
  // DOT{A/B/C}_ND:   (a, b) -> zN: (b/b0, a/a0, a%a0, b%b0)
  auto symA = builder.getAffineSymbolExpr(0);
  auto symB = builder.getAffineSymbolExpr(1);
  // #mapAOuter = affine_map<(symA, symB) -> (symA / a0)>
  // #mapAInner = affine_map<(symA, symB) ->(symA % a0)>
  auto constA0 = builder.getAffineConstantExpr(kBlockSizes[0]);
  auto mapAOuter = AffineMap::get(0, 2, (symA.floorDiv(constA0)));
  auto mapAInner = AffineMap::get(0, 2, (symA % constA0));

  // #mapBOuter = affine_map<(symA, symB) -> (symB /b0)>
  // #mapBInner = affine_map<(symA, symB) -> (symB % b0)>
  auto constB0 = builder.getAffineConstantExpr(kBlockSizes[1]);
  auto mapBOuter = AffineMap::get(0, 2, (symB.floorDiv(constB0)));
  auto mapBInner = AffineMap::get(0, 2, (symB % constB0));

  Value a = currentOffset[0 + batchIndexBias];
  Value b = currentOffset[1 + batchIndexBias];
  auto aouter =
      builder.create<affine::AffineApplyOp>(loc, mapAOuter, ValueRange{a, b});
  auto ainner =
      builder.create<affine::AffineApplyOp>(loc, mapAInner, ValueRange{a, b});
  auto bouter =
      builder.create<affine::AffineApplyOp>(loc, mapBOuter, ValueRange{a, b});
  auto binner =
      builder.create<affine::AffineApplyOp>(loc, mapBInner, ValueRange{a, b});
  SmallVector<Value> fractalOffset{bouter, aouter, ainner, binner};
  if (batchIndexBias != 0) {
    fractalOffset.insert(fractalOffset.begin(), currentOffset[0]);
  }
  return fractalOffset;
}

FailureOr<SmallVector<Value>>
DataLayoutInferAndPropagateHelper::computeDOTNDToFractalnZOffset(
    SmallVector<Value> currentOffset, OpBuilder &builder, Location loc,
    SmallVector<int64_t> kBlockSizes) const {
  OpBuilder::InsertionGuard g(builder);
  int batchIndexBias = static_cast<int>(currentOffset.size() - 2);
  // DOT{A/B/C}_ND:   (a, b) -> zN: (a/a0, b/b0, b%b0, a%a0)
  auto symA = builder.getAffineSymbolExpr(0);
  auto symB = builder.getAffineSymbolExpr(1);
  // #mapAOuter = affine_map<(symA, symB) -> (symA / a0)>
  // #mapAInner = affine_map<(symA, symB) ->(symA % a0)>
  auto constA0 = builder.getAffineConstantExpr(kBlockSizes[1]);
  auto mapAOuter = AffineMap::get(0, 2, (symA.floorDiv(constA0)));
  auto mapAInner = AffineMap::get(0, 2, (symA % constA0));

  // #mapBOuter = affine_map<(symA, symB) -> (symB /b0)>
  // #mapBInner = affine_map<(symA, symB) -> (symB % b0)>
  auto constB0 = builder.getAffineConstantExpr(kBlockSizes[0]);
  auto mapBOuter = AffineMap::get(0, 2, (symB.floorDiv(constB0)));
  auto mapBInner = AffineMap::get(0, 2, (symB % constB0));

  Value a = currentOffset[0 + batchIndexBias];
  Value b = currentOffset[1 + batchIndexBias];
  auto aouter =
      builder.create<affine::AffineApplyOp>(loc, mapAOuter, ValueRange{a, b});
  auto ainner =
      builder.create<affine::AffineApplyOp>(loc, mapAInner, ValueRange{a, b});
  auto bouter =
      builder.create<affine::AffineApplyOp>(loc, mapBOuter, ValueRange{a, b});
  auto binner =
      builder.create<affine::AffineApplyOp>(loc, mapBInner, ValueRange{a, b});
  SmallVector<Value> fractalOffset{aouter, bouter, binner, ainner};
  if (batchIndexBias != 0) {
    fractalOffset.insert(fractalOffset.begin(), currentOffset[0]);
  }
  return fractalOffset;
}

FailureOr<SmallVector<Value>>
DataLayoutInferAndPropagateHelper::computeScaleNDToFractalzZOffset(
    SmallVector<Value> currentOffset, OpBuilder &builder, Location loc,
    SmallVector<int64_t> kBlockSizes) const {
  OpBuilder::InsertionGuard g(builder);
  int batchIndexBias = static_cast<int>(currentOffset.size() - 2);
  // fractalSizes = [a0, b0] (e.g. [16, 2] for i8).
  // Scale ND (a, b) -> zZ/nN: (a/a0, b/b0, a%a0, b%b0)
  auto symA = builder.getAffineSymbolExpr(0);
  auto symB = builder.getAffineSymbolExpr(1);
  auto constA0 = builder.getAffineConstantExpr(kBlockSizes[0]);
  auto mapAOuter = AffineMap::get(0, 2, (symA.floorDiv(constA0)));
  auto mapAInner = AffineMap::get(0, 2, (symA % constA0));

  auto constB0 = builder.getAffineConstantExpr(kBlockSizes[1]);
  auto mapBOuter = AffineMap::get(0, 2, (symB.floorDiv(constB0)));
  auto mapBInner = AffineMap::get(0, 2, (symB % constB0));

  Value a = currentOffset[0 + batchIndexBias];
  Value b = currentOffset[1 + batchIndexBias];
  auto aouter =
      builder.create<affine::AffineApplyOp>(loc, mapAOuter, ValueRange{a, b});
  auto ainner =
      builder.create<affine::AffineApplyOp>(loc, mapAInner, ValueRange{a, b});
  auto bouter =
      builder.create<affine::AffineApplyOp>(loc, mapBOuter, ValueRange{a, b});
  auto binner =
      builder.create<affine::AffineApplyOp>(loc, mapBInner, ValueRange{a, b});
  SmallVector<Value> fractalOffset{aouter, bouter, ainner, binner};
  if (batchIndexBias != 0) {
    fractalOffset.insert(fractalOffset.begin(), currentOffset[0]);
  }
  return fractalOffset;
}

FailureOr<SmallVector<Value>>
DataLayoutInferAndPropagateHelper::computeDOTNDToFractalzNShape(
    SmallVector<Value> currentShape, OpBuilder &builder, Location loc,
    SmallVector<int64_t> kBlockSizes) const {
  OpBuilder::InsertionGuard g(builder);
  int batchIndexBias = static_cast<int>(currentShape.size() - 2);
  // DOT{A/B/C}_ND:   (a1a0, b1b0) -> zN: (b1, a1, a0, b0)
  auto symA = builder.getAffineSymbolExpr(0);
  auto symB = builder.getAffineSymbolExpr(1);
  auto constA0MinusOne = builder.getAffineConstantExpr(kBlockSizes[0] - 1);
  auto constA0 = builder.getAffineConstantExpr(kBlockSizes[0]);
  // #mapA = affine_map<(symA, symB) -> ((symA+constA0-1)/constA0)>
  auto mapA = AffineMap::get(0, 2, (symA + constA0MinusOne).floorDiv(constA0));
  // #mapB = affine_map<(symA, symB) -> ((symB+constB0-1)/constB0)>
  auto constB0MinusOne = builder.getAffineConstantExpr(kBlockSizes[1] - 1);
  auto constB0 = builder.getAffineConstantExpr(kBlockSizes[1]);
  auto mapB = AffineMap::get(0, 2, (symB + constB0MinusOne).floorDiv(constB0));
  Value a = currentShape[0 + batchIndexBias];
  Value b = currentShape[1 + batchIndexBias];
  auto a1 = builder.create<affine::AffineApplyOp>(loc, mapA, ValueRange{a, b});
  auto b1 = builder.create<affine::AffineApplyOp>(loc, mapB, ValueRange{a, b});
  Value a0 = builder.create<arith::ConstantIndexOp>(loc, kBlockSizes[0]);
  Value b0 = builder.create<arith::ConstantIndexOp>(loc, kBlockSizes[1]);
  SmallVector<Value> fractalShape{b1.getResult(), a1.getResult(), a0, b0};
  if (batchIndexBias != 0) {
    fractalShape.insert(fractalShape.begin(), currentShape[0]);
  }
  return fractalShape;
}

FailureOr<SmallVector<Value>>
DataLayoutInferAndPropagateHelper::computeDOTNDToFractalnZShape(
    SmallVector<Value> currentShape, OpBuilder &builder, Location loc,
    SmallVector<int64_t> kBlockSizes) const {
  OpBuilder::InsertionGuard g(builder);
  uint batchIndexBias = currentShape.size() - 2;
  // DOT{A/B/C}_ND:   (a1a0, b1b0) -> zN: (a1, b1, b0, a0)
  auto symA = builder.getAffineSymbolExpr(0);
  auto symB = builder.getAffineSymbolExpr(1);
  auto constA0MinusOne = builder.getAffineConstantExpr(kBlockSizes[1] - 1);
  auto constA0 = builder.getAffineConstantExpr(kBlockSizes[1]);
  // #mapA = affine_map<(symA, symB) -> ((symA+constA0-1)/constA0)>
  auto mapA = AffineMap::get(0, 2, (symA + constA0MinusOne).floorDiv(constA0));
  // #mapB = affine_map<(symA, symB) -> ((symB+constB0-1)/constB0)>
  auto constB0MinusOne = builder.getAffineConstantExpr(kBlockSizes[0] - 1);
  auto constB0 = builder.getAffineConstantExpr(kBlockSizes[0]);
  auto mapB = AffineMap::get(0, 2, (symB + constB0MinusOne).floorDiv(constB0));
  Value a = currentShape[0 + batchIndexBias];
  Value b = currentShape[1 + batchIndexBias];
  auto a1 = builder.create<affine::AffineApplyOp>(loc, mapA, ValueRange{a, b});
  auto b1 = builder.create<affine::AffineApplyOp>(loc, mapB, ValueRange{a, b});
  Value a0 = builder.create<arith::ConstantIndexOp>(loc, kBlockSizes[1]);
  Value b0 = builder.create<arith::ConstantIndexOp>(loc, kBlockSizes[0]);
  SmallVector<Value> fractalShape{a1.getResult(), b1.getResult(), b0, a0};
  if (batchIndexBias != 0) {
    fractalShape.insert(fractalShape.begin(), currentShape[0]);
  }
  return fractalShape;
}

FailureOr<SmallVector<Value>>
DataLayoutInferAndPropagateHelper::computeScaleNDToFractalzZShape(
    SmallVector<Value> currentShape, OpBuilder &builder, Location loc,
    SmallVector<int64_t> kBlockSizes) const {
  OpBuilder::InsertionGuard g(builder);
  uint batchIndexBias = currentShape.size() - 2;
  // fractalSizes = [a0, b0] matching trailing dims (e.g. [16, 2] for i8).
  // Scale ND -> zZ/nN: [ceil(M/a0), ceil(K/b0), a0, b0]
  auto symA = builder.getAffineSymbolExpr(0);
  auto symB = builder.getAffineSymbolExpr(1);
  auto constA0MinusOne = builder.getAffineConstantExpr(kBlockSizes[0] - 1);
  auto constA0 = builder.getAffineConstantExpr(kBlockSizes[0]);
  auto mapA = AffineMap::get(0, 2, (symA + constA0MinusOne).floorDiv(constA0));
  auto constB0MinusOne = builder.getAffineConstantExpr(kBlockSizes[1] - 1);
  auto constB0 = builder.getAffineConstantExpr(kBlockSizes[1]);
  auto mapB = AffineMap::get(0, 2, (symB + constB0MinusOne).floorDiv(constB0));
  Value a = currentShape[0 + batchIndexBias];
  Value b = currentShape[1 + batchIndexBias];
  auto a1 = builder.create<affine::AffineApplyOp>(loc, mapA, ValueRange{a, b});
  auto b1 = builder.create<affine::AffineApplyOp>(loc, mapB, ValueRange{a, b});
  Value a0 = builder.create<arith::ConstantIndexOp>(loc, kBlockSizes[0]);
  Value b0 = builder.create<arith::ConstantIndexOp>(loc, kBlockSizes[1]);
  SmallVector<Value> fractalShape{a1.getResult(), b1.getResult(), a0, b0};
  if (batchIndexBias != 0) {
    fractalShape.insert(fractalShape.begin(), currentShape[0]);
  }
  return fractalShape;
}

FailureOr<ConvertLayoutOp>
DataLayoutInferAndPropagateHelper::createLayoutConversion(
    Value currentValue, const LayoutInfo &info, OpBuilder &builder) {
  auto currentLayout = info.currentLayout;
  auto targetLayout = info.targetLayout;
  OpBuilder::InsertionGuard guard(builder);
  Location loc = currentValue.getLoc();
  BaseMemRefType currentType = dyn_cast<BaseMemRefType>(currentValue.getType());
  assert(currentType);
  auto newType = UnrankedMemRefType::get(currentType.getElementType(),
                                         currentType.getMemorySpace());
  // The input value is mapped to a new layout.
  auto conversion =
      builder.create<hivm::ConvertLayoutOp>(loc, newType, currentValue,
                                            /*srcLayout=*/currentLayout,
                                            /*dstLayout=*/targetLayout);
  map(currentValue, conversion.getResult(), targetLayout);
  return conversion;
}

//===----------------------------------------------------------------------===//
// Init Anchor Layout
//===----------------------------------------------------------------------===//

/// Initializes layout information for anchor operations.
/// Walks through the function to find operations implementing
/// OpWithLayoutInterface and extracts their operand layout requirements.
/// Also handles PointerCastOp results and function arguments with GM space.
void DataLayoutInferAndPropagateHelper::initAnchorLayout() {
  LLVM_DEBUG(
      llvm::dbgs()
          << "//===--------------------------------------------===//\n"
             "//===--- Initializing anchor ops' layout info ---===//\n";);
  func_.walk([this](Operation *op) {
    if (auto opWithLayout = dyn_cast<OpWithLayoutInterface>(op)) {
      anchor_ops_.insert(op);
      llvm::SmallDenseMap<Value, DataLayoutAttr> currentLayoutMap =
          opWithLayout.getOperandsCurrentLayout();
      llvm::SmallDenseMap<Value, DataLayoutAttr> targetLayoutMap =
          opWithLayout.getOperandsTargetLayout();
      LLVM_DEBUG({
        llvm::outs() << "\n\nCurrent layout map size:\n"
                     << currentLayoutMap.size();
        llvm::outs() << "\n\nTarget layout map size:\n"
                     << targetLayoutMap.size();
      });
      assert(currentLayoutMap.size() == targetLayoutMap.size());
      for (auto operand : op->getOperands()) {
        if (!isa<MemRefType>(operand.getType()))
          continue;
        // Ops that implement OpWithLayoutInterface should ensure that every
        // operand with memref type has a corresponding data layout.
        auto currentLayout = currentLayoutMap[operand];
        auto targetLayout = targetLayoutMap[operand];
        LLVM_DEBUG(llvm::dbgs() << targetLayout << "\n";);
        // Layout Information is appended on to the root alloc.
        SmallVector<Value> allocs = getMemRefAllocs(operand);
        if (allocs.empty()) {
          LLVM_DEBUG(llvm::dbgs() << "  Cannot find root alloc for operand: "
                                  << operand << "\n";);
          continue;
        }
        for (Value alloc : allocs) {
          (void)updateLayoutIfChanged(alloc, {currentLayout, targetLayout});
        }
      }
      return WalkResult::advance();
    }

    // If a value is marked with a layout through annotation::MarkOp, we
    // consider it as an anchor and initialize its layout info accordingly.
    if (auto markOp = dyn_cast<annotation::MarkOp>(op)) {
      auto layoutAttr =
          markOp->getAttrOfType<DataLayoutAttr>(hivm::kHIVMDataLayoutAttrName);
      if (!layoutAttr) {
        return WalkResult::advance();
      }

      Value markedValue = markOp.getSrc();
      if (!isa<MemRefType>(markedValue.getType())) {
        return WalkResult::advance();
      }

      LLVM_DEBUG(llvm::dbgs() << layoutAttr << "\n";);
      (void)updateLayoutIfChanged(markedValue, {layoutAttr, layoutAttr});

      return WalkResult::advance();
    }
    // Pointer casts with GM space address is considered to have ND layout.
    // This could happen due to supporting indirect memory access.
    if (auto pointerCast = dyn_cast<hivm::PointerCastOp>(op)) {
      for (auto result : pointerCast->getResults()) {
        if (!isGlobalMemory(result))
          continue;

        auto layout = globalSeedLayout(result);
        (void)updateLayoutIfChanged(result, {layout, layout});
      }
      return WalkResult::advance();
    }

    return WalkResult::advance();
  });
  // Func arguments with GM space address is considered to have ND layout.
  // TODO: Get layout information from func arg attrs.
  for (auto arg : func_.getArguments()) {
    if (!llvm::isa<BaseMemRefType>(arg.getType()))
      continue;

    auto memorySpace = dyn_cast<BaseMemRefType>(arg.getType()).getMemorySpace();
    if (!memorySpace || !isa<hivm::AddressSpaceAttr>(memorySpace))
      continue;
    if (dyn_cast<hivm::AddressSpaceAttr>(memorySpace).getAddressSpace() ==
        AddressSpace::GM) {
      auto layout = globalSeedLayout(arg);
      (void)updateLayoutIfChanged(arg, {layout, layout});
    }
  }
}

//===----------------------------------------------------------------------===//
// Propagate Layout
//===----------------------------------------------------------------------===//

/// Propagates layout information from anchor operations to their users.
/// Uses a worklist algorithm to iteratively propagate layout info through
/// the def-use chain until a fixed point is reached.
void DataLayoutInferAndPropagateHelper::propagateLayout() {
  LLVM_DEBUG(
      llvm::dbgs()
          << "//===----------------------------------------------===//\n"
          << "//=== Propagating anchor ops' layout info to users ===//\n";);
  SmallVector<Value> queue;
  for (auto it : layout_info_)
    queue.push_back(it.first);
  while (!queue.empty()) {
    Value currentValue = queue.back();
    LayoutInfo info = layout_info_.lookup(currentValue);
    queue.pop_back();
    SmallVector<Value> changed = propagateDataLayoutToUsers(currentValue, info);
    queue.insert(queue.end(), changed.begin(), changed.end());
  }
}

/// Propagates data layout information to users of a value.
/// Handles various operation types including SelectOp, ForOp, ViewLikeOps,
/// and YieldOp with special handling for scf::IfOp.
/// @param val The value whose layout should be propagated.
/// @param info The layout information to propagate.
/// @return Vector of values whose layouts were changed (for further
/// propagation).
SmallVector<Value>
DataLayoutInferAndPropagateHelper::propagateDataLayoutToUsers(
    Value val, const LayoutInfo &info) {
  SmallVector<Value> changed;
  auto propagateFn = [&](OpOperand &user) -> void {
    Operation *userDefiningOp = user.getOwner();
    return TypeSwitch<Operation *, void>(userDefiningOp)
        .Case<arith::SelectOp>([&](arith::SelectOp op) {
          auto result = op->getResults();
          updateLayout(result, info, changed);
        })
        .Case<scf::ForOp>([&](scf::ForOp op) {
          Value arg = op.getTiedLoopRegionIterArg(&user);
          Value result = op.getTiedLoopResult(&user);
          updateLayout({arg, result}, info, changed);
        })
        .Case<scf::WhileOp>([&](scf::WhileOp op) {
          updateLayout(op.getBeforeArguments()[user.getOperandNumber()], info,
                       changed);
        })
        .Case<scf::ConditionOp>([&](scf::ConditionOp op) {
          // Operand zero is the condition. The remaining operands are passed
          // to the after region or returned as the loop results.
          unsigned operand = user.getOperandNumber();
          if (operand == 0)
            return;
          auto whileOp = cast<scf::WhileOp>(op->getParentOp());
          unsigned index = operand - 1;
          updateLayout(
              {whileOp.getAfterArguments()[index], whileOp.getResult(index)},
              info, changed);
        })
        .Case<ViewLikeOpInterface>([&](ViewLikeOpInterface op) {
          for (Value result : op->getResults()) {
            if (!isa<BaseMemRefType>(result.getType()))
              continue;
            // Seed blocked GM values as Fractal so downstream copies skip nd2nz.
            LayoutInfo resultInfo = info;
            if (isGlobalMemory(result))
              if (auto fractal = blockedFractalLayout(result))
                resultInfo = LayoutInfo{fractal, fractal};
            if (updateLayoutIfChanged(result, resultInfo))
              changed.push_back(result);
          }
        })
        .Case<bishengir::memref_ext::AllocWorkspaceOp>(
            [&](bishengir::memref_ext::AllocWorkspaceOp op) {
              // Do not overwrite layouts already set by MarkOp / anchors.
              for (Value result : op->getResults()) {
                if (!isa<BaseMemRefType>(result.getType()))
                  continue;
                // Seed blocked GM values as Fractal so downstream copies skip
                // nd2nz, same as the ViewLikeOpInterface case above.
                LayoutInfo resultInfo = info;
                if (isGlobalMemory(result))
                  if (auto fractal = blockedFractalLayout(result))
                    resultInfo = LayoutInfo{fractal, fractal};
                if (populateLayoutIfAbsent(result, resultInfo))
                  changed.push_back(result);
              }
            })
        // TODO: adapt custom op's infer data layout in V2
        .Case<hivm::CustomOp>(
            [&](hivm::CustomOp op) { populateLayoutToHIVMCustom(op, changed); })
        .Case<scope::ReturnOp>([&](scope::ReturnOp op) {
          auto scopeOp = cast<scope::ScopeOp>(op->getParentOp());
          updateLayout(scopeOp->getResult(user.getOperandNumber()), info,
                       changed);
        })
        .Case<scf::YieldOp>([&](scf::YieldOp op) {
          Operation *parentOp = op->getParentOp();
          unsigned index = user.getOperandNumber();
          if (auto whileOp = dyn_cast<scf::WhileOp>(parentOp)) {
            // The backedge feeds the before region. scf.condition determines
            // which values become loop results and in what order.
            updateLayout(whileOp.getBeforeArguments()[index], info, changed);
          } else if (auto loopOp = dyn_cast<LoopLikeOpInterface>(parentOp)) {
            if (auto results = loopOp.getLoopResults();
                results && index < results->size())
              updateLayout((*results)[index], info, changed);
          } else if (auto ifOp = dyn_cast_if_present<scf::IfOp>(parentOp)) {
            if (ifOp->getRegions().size() > 1) {
              if (op != ifOp.thenYield()) {
                auto yieldOp = ifOp.thenYield();
                auto yieldResult =
                    yieldOp->getOperand(user.getOperandNumber());
                auto ifResult = ifOp->getResult(user.getOperandNumber());
                updateLayout({yieldResult, ifResult}, info, changed);
              } else if (op != ifOp.elseYield()) {
                auto yieldOp = ifOp.elseYield();
                auto ifResult = ifOp->getResult(user.getOperandNumber());
                auto yieldResult =
                    yieldOp->getOperand(user.getOperandNumber());
                updateLayout({yieldResult, ifResult}, info, changed);
              }
            } else {
              op->emitWarning("Unsupported yield op in single region if op.");
            }
          } else {
            op->emitWarning("Unsupported yield op parent.");
          }
        })
        .Default([&](Operation *op) {
          // Don't need to update Ops that don't have results.
          if (op->getNumResults() == 0)
            return;

          op->emitWarning("Unsupported user for propagating data layout.");
        });
  };
  // Iterate over the users of the val.
  for (OpOperand &user : val.getUses()) {
    // Update the type of the result that corresponds to the operand.
    propagateFn(user);
  }
  return changed;
}

/// Updates the layout information for a value if it has changed.
/// @param value The value to update.
/// @param info The new layout information.
/// @return True if the layout was updated, false if unchanged.
bool DataLayoutInferAndPropagateHelper::updateLayoutIfChanged(
    Value value, const LayoutInfo &info) {

  if (layout_info_.contains(value) && layout_info_.lookup(value) == info) {
    LDBG("Not updating, layout_info_ for " << value << " exists");
    return false;
  }
  layout_info_[value] = info;
  LLVM_DEBUG(llvm::dbgs() << "  Value [" << value
                          << "] Current layout is: " << info.currentLayout
                          << ", Target layout is: " << info.targetLayout
                          << "\n";);
  return true;
}

void DataLayoutInferAndPropagateHelper::updateLayout(
    ValueRange values, const LayoutInfo &info, SmallVector<Value> &changed) {
  for (Value value : values) {
    if (!isa<BaseMemRefType>(value.getType()))
      continue;
    if (updateLayoutIfChanged(value, info))
      changed.push_back(value);
  }
}

bool DataLayoutInferAndPropagateHelper::populateLayoutIfAbsent(
    Value value, const LayoutInfo &info) {
  if (layout_info_.contains(value)) {
    LDBG("Not populating, layout_info_ for " << value << " already exists");
    return false;
  }
  layout_info_[value] = info;
  LLVM_DEBUG(llvm::dbgs() << "  [Init] Value [" << value
                          << "] Current layout is: " << info.currentLayout
                          << ", Target layout is: " << info.targetLayout
                          << "\n";);
  return true;
}

void DataLayoutInferAndPropagateHelper::populateLayout(
    ValueRange values, const LayoutInfo &info, SmallVector<Value> &changed) {
  for (Value value : values) {
    if (!isa<BaseMemRefType>(value.getType()))
      continue;
    if (populateLayoutIfAbsent(value, info))
      changed.push_back(value);
  }
}

void DataLayoutInferAndPropagateHelper::populateLayoutToHIVMCustom(
    hivm::CustomOp op, SmallVector<Value> &changed) {
  if (!llvm::any_of(op->getResultTypes(),
                    [](Type v) { return llvm::isa<BaseMemRefType>(v); }))
    return;

  auto results = op->getResults();
  // A3 CustomOp::getSymbol() returns std::string (empty string on missing).
  std::string symbol = op.getSymbol();
  llvm::StringRef symbolRef = symbol;
  if (symbolRef.empty()) {
    op->emitWarning("unsupport hivm.custom symbol for infer results layout");
    return;
  }
  if (symbolRef.starts_with(kShmemConsumeToken) ||
      symbolRef.starts_with(kShmemPtr)) {
    updateLayout(results, layout_info_[op->getOperand(0)], changed);
  } else {
    op->emitWarning("unsupport hivm.custom symbol for infer results layout");
  }
}

//===----------------------------------------------------------------------===//
// Resolve Conflicts
//===----------------------------------------------------------------------===//
void DataLayoutInferAndPropagateHelper::resolveConflicts() {
  LLVM_DEBUG(
      llvm::dbgs()
          << "//===----------------------------------------------===//\n"
          << "//===------ Resolving data layout conflicts -------===//\n";);
  for (Operation *op : anchor_ops_) {
    LLVM_DEBUG(llvm::dbgs()
                   << "  Resolving data layout conflict for anchor op: " << *op
                   << "\n";);
    for (Value currentValue : op->getOperands()) {
      if (!layout_info_.contains(currentValue)) {
        continue;
      }
      LLVM_DEBUG(llvm::dbgs() << "  --> Resolving data layout conflict for: "
                              << currentValue << "\n";);
      LayoutInfo info = layout_info_[currentValue];
      if (info.noLayoutConflict()) {
        LLVM_DEBUG(llvm::dbgs() << "        No conflicts found, layout is: "
                                << info.currentLayout << "\n";);
        continue;
      }
      LLVM_DEBUG(llvm::dbgs()
                     << "        Current layout is: " << info.currentLayout
                     << ", Target layout is: " << info.targetLayout << "\n";);
      if (!isConversionValid(info)) {
        emitError(currentValue.getLoc(),
                  "        Failed to resolve data layout conflicts!\n");
        continue;
      }
    }
  }
}

//===----------------------------------------------------------------------===//
// Rewrite
//===----------------------------------------------------------------------===//
void DataLayoutInferAndPropagateHelper::rewrite() {
  LLVM_DEBUG(
      llvm::dbgs()
          << "//===--------------------------------------------===//\n"
          << "//===-- Rewriting module with data layout info --===//\n";);
  rewriteRegion(func_->getRegion(0));
  // Nested scopes are rewritten recursively. Keep their old values alive until
  // all users, including users outside the scope, have been remapped.
  for (Operation *op : llvm::reverse(opsToDelete_))
    op->erase();
}

void DataLayoutInferAndPropagateHelper::rewriteRegion(Region &region) {
  SmallVector<Region *> queue = {&region};
  while (!queue.empty()) {
    Region *currentRegion = queue.back();
    queue.pop_back();
    for (Operation &op : currentRegion->getOps()) {
      if (auto scopeOp = dyn_cast<scope::ScopeOp>(op)) {
        rewriteScopeOp(scopeOp);
        continue;
      }
      if (auto whileOp = dyn_cast<scf::WhileOp>(op)) {
        rewriteWhileOp(whileOp);
        continue;
      }
      bool needRewrite = false;
      SmallVector<Value> results = op.getResults();
      for (Value result : results) {
        // If there is no layout info, skip.
        if (!layout_info_.contains(result))
          continue;
        LayoutInfo info = layout_info_[result];
        // If the layout is already what we want, skip.
        if (info.noLayoutConflict())
          continue;
        needRewrite = true;
      }
      if (needRewrite) {
        LLVM_DEBUG(llvm::dbgs() << "  Rewriting op: " << op << "\n";);
        Operation *newOp = rewriteOp(&op);
        assert(newOp != nullptr && "Failed to rewrite!");
        for (Region &R : newOp->getRegions())
          queue.push_back(&R);
      } else if (isa<memref::CopyOp, hivm::CopyOp, hivm::LoadOp, hivm::StoreOp>(
                     &op)) {
        // Use whitelist instead of copy like interface because there maybe
        // unwanted ops. A5 Indirect*/Stride* ops are not present (or lack
        // CopyOpInterface) on A3, so keep the A3 whitelist only.
        LLVM_DEBUG(llvm::dbgs() << "  Remapping op: " << op << "\n";);
        rewriteCopyOp(&op);
      } else {
        // If we don't need to rewrite the op we still need to remap the
        // operands.
        auto first_remap = true;
        for (OpOperand &operand : op.getOpOperands()) {
          Value val = operand.get();
          auto targetLayout = getTargetLayout(val);
          if (!targetLayout)
            continue;
          if (first_remap) {
            LLVM_DEBUG(llvm::dbgs() << "  Remapping op: " << op << "\n";);
            first_remap = false;
          }
          LDBG("Get value of val: " << val);
          op.setOperand(operand.getOperandNumber(),
                        getValueAs(val, targetLayout));
        }
        for (Region &R : op.getRegions())
          queue.push_back(&R);
      }
    }
  }
  LLVM_DEBUG(
      llvm::dbgs()
          << "//===--------------------------------------------===//\n";);
}

void DataLayoutInferAndPropagateHelper::rewriteScopeOp(scope::ScopeOp op) {
  // Rewrite the body first so the scope exposes the exact types of its returned
  // values, including the layout and strides of returned views. Scope results
  // cannot be used inside their own region, so this also handles nested scopes.
  rewriteRegion(op.getRegion());
  auto returnOp = cast<scope::ReturnOp>(op.getRegion().front().getTerminator());
  if (llvm::equal(op->getResultTypes(), returnOp->getOperandTypes()))
    return;

  OpBuilder builder(op);
  auto newOp =
      builder.create<scope::ScopeOp>(op.getLoc(), returnOp->getOperandTypes());
  newOp->setAttrs(op->getAttrs());
  newOp.getRegion().takeBody(op.getRegion());
  for (auto [oldResult, newResult] :
       llvm::zip_equal(op.getResults(), newOp.getResults())) {
    if (oldResult.getType() == newResult.getType())
      oldResult.replaceAllUsesWith(newResult);
    if (auto layout = getTargetLayout(oldResult))
      map(oldResult, newResult, layout);
  }
  opsToDelete_.insert(op);
}

Operation *
DataLayoutInferAndPropagateHelper::rewriteMemrefCastOp(memref::CastOp op) {
  auto srcType = op.getType();
  if (srcType.getRank() != 2 && srcType.getRank() != 3)
    llvm::report_fatal_error("Unsupported source shape in mad operand memref cast");
  OpBuilder builder(op);
  Location loc = op.getLoc();
  Value src = op.getSource();
  auto layoutInfo = layout_info_.lookup(src);

  // Compute the new shape after layout conversion.
  auto shape = getValueFromShape(src, builder);
  assert(succeeded(shape));
  auto newShape = computeTargetLayoutShape(*shape, layoutInfo, builder, loc);
  if (failed(newShape)) {
    LLVM_DEBUG(llvm::dbgs() << "  Cannot compute new shape.\n";);
    return nullptr;
  }

  auto newRank = (*newShape).size();
  auto newStaticSizes = SmallVector<int64_t>(newRank, ShapedType::kDynamic);
  auto newStridesForMemRefType =
      SmallVector<int64_t>(newRank - 1, ShapedType::kDynamic);
  newStridesForMemRefType.push_back(1);
  Type newResType = MemRefType::get(
      newStaticSizes, srcType.getElementType(),
      StridedLayoutAttr::get(builder.getContext(), ShapedType::kDynamic,
                             newStridesForMemRefType),
      srcType.getMemorySpace());
  auto rewrittenValue = getValueAs(src, layoutInfo.targetLayout);
  auto newMemrefCastOp =
      builder.create<memref::CastOp>(loc, newResType, rewrittenValue);
  map(op.getResult(), newMemrefCastOp.getResult(), layoutInfo.targetLayout);
  return newMemrefCastOp.getOperation();
}

Operation *DataLayoutInferAndPropagateHelper::rewriteOp(Operation *op) {
  opsToDelete_.insert(op);
  return TypeSwitch<Operation *, Operation *>(op)
      .Case<arith::SelectOp>([&](auto op) { return rewriteSelectOp(op); })
      .Case<memref::AllocOp>([&](auto op) { return rewriteAllocOp(op); })
      .Case<memref::SubViewOp>([&](auto op) { return rewriteSubViewOp(op); })
      .Case<memref::CollapseShapeOp>(
          [&](auto op) { return rewriteCollapseShapeOp(op); })
      .Case<scf::ForOp>([&](auto op) { return rewriteForOp(op); })
      .Case<scf::IfOp>([&](auto op) { return rewriteIfOp(op); })
      .Case<memref::CastOp>([&](auto op) { return rewriteMemrefCastOp(op); })
      .Default([](auto) {
        llvm::report_fatal_error("unexpected op in rewrite");
        return nullptr;
      });
}

Operation *
DataLayoutInferAndPropagateHelper::rewriteSelectOp(arith::SelectOp op) {
  OpBuilder builder(op);
  Location loc = op.getLoc();
  auto srcType = cast<MemRefType>(op.getType());

  if (srcType.getRank() != 2 && srcType.getRank() != 3)
    llvm::report_fatal_error("Unsupported source shape in mad operand subview");
  // Extract mix-typed shape from SelectOp.
  auto shape = getValueFromShape(op, builder);
  assert(succeeded(shape));
  // Compute the new shape after layout conversion.
  auto layoutInfo = layout_info_.lookup(op->getResults().front());

  auto newShape = computeTargetLayoutShape(*shape, layoutInfo, builder, loc);

  if (failed(newShape)) {
    LLVM_DEBUG(llvm::dbgs() << "  Cannot compute new shape.\n";);
    return nullptr;
  }
  auto newRank = (*newShape).size();
  // Create a fully dynamic SelectOp.
  Type fullyDynamicShapedType = MemRefType::get(
      SmallVector<int64_t>(newRank, ShapedType::kDynamic),
      srcType.getElementType(), builder.getMultiDimIdentityMap(newRank),
      srcType.getMemorySpace());
  SmallVector<Value, 3> srcs;
  for (auto src : op->getOperands()) {
    srcs.push_back(getValueAs(src, getTargetLayout(src)));
  }
  auto newSelect = builder.create<arith::SelectOp>(
      loc, TypeRange{fullyDynamicShapedType}, srcs);
  map(op->getResults().front(), newSelect->getResults().front(),
      layoutInfo.targetLayout);
  return newSelect.getOperation();
}

Operation *
DataLayoutInferAndPropagateHelper::rewriteAllocOp(memref::AllocOp op) {
  OpBuilder builder(op);
  Location loc = op.getLoc();
  auto srcType = op.getType();
  auto layoutInfo = layout_info_.lookup(op.getMemref());
  if (srcType.getRank() != 2 && srcType.getRank() != 3) {
    map(op.getMemref(), op.getMemref(), layoutInfo.targetLayout);
    return op;
  }
  // Extract mix-typed shape from AllocOp.
  auto shape = getValueFromShape(op, builder);
  assert(succeeded(shape));
  // Compute the new shape after layout conversion.

  auto newShape = computeTargetLayoutShape(*shape, layoutInfo, builder, loc);
  if (failed(newShape)) {
    LLVM_DEBUG(llvm::dbgs() << "  Cannot compute new shape.\n";);
    return nullptr;
  }
  auto newRank = (*newShape).size();
  // Create a fully dynamic alloc.
  Type fullyDynamicShapedType = MemRefType::get(
      SmallVector<int64_t>(newRank, ShapedType::kDynamic),
      srcType.getElementType(), builder.getMultiDimIdentityMap(newRank),
      srcType.getMemorySpace());
  auto newAlloc =
      builder.create<memref::AllocOp>(loc, fullyDynamicShapedType, (*newShape),
                                      ValueRange{}, op.getAlignmentAttr());
  map(op.getMemref(), newAlloc.getMemref(), layoutInfo.targetLayout);
  return newAlloc.getOperation();
}

/// Copy user-defined attributes with the "hivm." prefix (e.g. markers like
/// hivm.slice_load) from the old op to the new op. Skips auto-generated attrs.
static void copyHIVMUserAttrs(Operation *oldOp, Operation *newOp) {
  for (auto namedAttr : oldOp->getAttrs()) {
    if (namedAttr.getName().strref().starts_with("hivm."))
      newOp->setAttr(namedAttr.getName(), namedAttr.getValue());
  }
}

Operation *
DataLayoutInferAndPropagateHelper::rewriteSubViewOp(memref::SubViewOp op) {
  auto src = op.getViewSource();
  auto srcType = op.getSourceType();

  auto layoutInfo = layout_info_.lookup(src);
  if (srcType.getRank() != 2 && srcType.getRank() != 3) {
    map(op.getResult(), op.getResult(), layoutInfo.targetLayout);
    return op;
  }
  int batchIndexBias = (srcType.getRank() == 3 ? 1 : 0);
  auto strideIsOne = [](int64_t stride) { return stride == 1; };
  if (!std::all_of(op.getStaticStrides().begin() + batchIndexBias,
                   op.getStaticStrides().end(), strideIsOne)) {
    LLVM_DEBUG(llvm::dbgs() << "  Currently only support rewriting SubViewOp "
                               "with continuous strides!\n";);
    return nullptr;
  }
  auto rewrittenValue = getValueAs(src, layoutInfo.targetLayout);
  OpBuilder builder(op);
  Location loc = op.getLoc();
  // Extract mix-typed shape from SubViewOp.
  auto shape = getValueFromShape(op, builder);
  assert(succeeded(shape));
  // Create new shape after layout conversion.
  auto newShape = computeTargetLayoutShape(*shape, layoutInfo, builder, loc);
  if (failed(newShape)) {
    LLVM_DEBUG(llvm::dbgs() << "  Cannot compute new shape.\n";);
    return nullptr;
  }
  // Consider drop dimension state
  auto newRank = (*newShape).size();
  auto newStaticSizes = SmallVector<int64_t>(newRank, ShapedType::kDynamic);
  // Result type is memref<?x...x{ElementType}, strided<[?, ?, ?, 1], offset: ?>
  auto newStridesForMemRefType =
      SmallVector<int64_t>(newRank - 1, ShapedType::kDynamic);
  newStridesForMemRefType.push_back(1);
  Type fullyDynamicShapedType = MemRefType::get(
      newStaticSizes, srcType.getElementType(),
      StridedLayoutAttr::get(builder.getContext(), ShapedType::kDynamic,
                             newStridesForMemRefType),
      srcType.getMemorySpace());
  auto offsets = getValueOrCreateConstantIndexOp(builder, op.getLoc(),
                                                 op.getMixedOffsets());
  auto newOffset = computeTargetLayoutOffset(offsets, layoutInfo, builder, loc);
  if (failed(newOffset)) {
    LLVM_DEBUG(llvm::dbgs() << "  Cannot compute new offset.\n";);
    return nullptr;
  }
  auto newStaticStrides = SmallVector<int64_t>(newRank, 1);
  auto newStaticOffsets = SmallVector<int64_t>(newRank, ShapedType::kDynamic);
  ArrayRef newShapeRef(*newShape);
  ArrayRef newOffsetRef(*newOffset);
  // If batch dimension is `1`, batch offset of subview will always be static 1,
  // so new offsets value collection just skips this state
  if (batchIndexBias && op.getStaticOffsets()[0] == ShapedType::kDynamic)
    newStaticOffsets.front() = ShapedType::kDynamic;

  // consider drop batch dimension state
  if (batchIndexBias && op.getDroppedDims().any()) {
    if (op.getDroppedDims().count() != 1 ||
        op.getDroppedDims().find_first() != 0) {
      op->emitError("only support to drop batch dimension");
      return nullptr;
    }

    newStaticSizes[0] = 1;
    fullyDynamicShapedType = memref::SubViewOp::inferRankReducedResultType(
        ArrayRef(newStaticSizes).drop_front(),
        dyn_cast<MemRefType>(rewrittenValue.getType()), newStaticOffsets,
        newStaticSizes, newStaticStrides);
    newShapeRef = newShapeRef.drop_front();
  }

  auto newSubViewOp = builder.create<memref::SubViewOp>(
      op.getLoc(), TypeRange{fullyDynamicShapedType}, rewrittenValue,
      newOffsetRef, newShapeRef, ValueRange{},
      builder.getDenseI64ArrayAttr(newStaticOffsets),
      builder.getDenseI64ArrayAttr(newStaticSizes),
      builder.getDenseI64ArrayAttr(newStaticStrides));
  copyHIVMUserAttrs(op, newSubViewOp);
  map(op.getResult(), newSubViewOp.getResult(), layoutInfo.targetLayout);
  return newSubViewOp;
}

struct ExpandLoad1D : public OpRewritePattern<hivm::LoadOp> {
  using OpRewritePattern<hivm::LoadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hivm::LoadOp loadOp,
                                PatternRewriter &rewriter) const override {

    Value src = loadOp.getSrc();
    Value dst = loadOp.getDst();
    auto srcType = mlir::dyn_cast<MemRefType>(src.getType());
    auto dstType = mlir::dyn_cast<MemRefType>(dst.getType());
    if (!srcType || !dstType || srcType.getRank() != 1) {
      LLVM_DEBUG(llvm::dbgs() << "  Match Failed: Not 1D\n");
      return failure();
    }

    // Vector loads retain their rank-one views, including outlined VF operands.
    if (getCoreType(loadOp) == TCoreType::VECTOR)
      return failure();
    auto srcSize = srcType.getDimSize(0);

    Location loc = loadOp.getLoc();
    SmallVector<ReassociationIndices> reassoc = {{0, 1}};

    Value newDst = dst;
    if (auto allocOp = dst.getDefiningOp<memref::AllocOp>()) {
      LLVM_DEBUG(llvm::dbgs() << "  Found AllocOp: " << *allocOp << "\n");

      auto newAllocType = MemRefType::get(
          {1, srcSize}, dstType.getElementType(), MemRefLayoutAttrInterface(),
          dstType.getMemorySpace());

      rewriter.setInsertionPoint(allocOp);
      auto newAlloc = rewriter.create<memref::AllocOp>(
          allocOp.getLoc(), newAllocType, allocOp.getAlignmentAttr());

      LLVM_DEBUG(llvm::dbgs()
                 << "  Created New 2D Alloc: " << newAlloc << "\n");

      for (auto &use :
           llvm::make_early_inc_range(allocOp.getResult().getUses())) {
        if (auto expandOp = dyn_cast<memref::ExpandShapeOp>(use.getOwner())) {
          auto expandResultType =
              mlir::cast<MemRefType>(expandOp.getResult().getType());
          if (expandResultType.getRank() == 2 &&
              expandResultType.getDimSize(0) == 1) {
            LLVM_DEBUG(llvm::dbgs()
                       << "  Found Redundant ExpandShape, Replacing: "
                       << *expandOp << "\n");
            rewriter.replaceOp(expandOp, newAlloc.getResult());
          }
        }
      }

      rewriter.replaceOp(allocOp, newAlloc.getResult());
      newDst = newAlloc.getResult();
    } else {
      return failure();
    }

    int64_t offset;
    SmallVector<int64_t, 1> strides;
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
    if (failed(getStridesAndOffset(srcType, strides, offset))) {
#else
    if (failed(srcType.getStridesAndOffset(strides, offset))) {
#endif
      LLVM_DEBUG(llvm::dbgs() << "  Failed to get strides/offset for src.\n");
      return failure();
    }

    SmallVector<int64_t, 2> newStrides = {srcSize, strides[0]};
    auto newSrcLayout =
        offset ? StridedLayoutAttr::get(getContext(), offset, newStrides)
               : nullptr;
    auto newSrcType = MemRefType::get({1, srcSize}, srcType.getElementType(),
                                      newSrcLayout, srcType.getMemorySpace());

    rewriter.setInsertionPoint(loadOp);
    Value expSrc =
        rewriter.create<memref::ExpandShapeOp>(loc, newSrcType, src, reassoc);

    rewriter.setInsertionPoint(loadOp);
    auto newLoad =
        rewriter.create<hivm::LoadOp>(loc, TypeRange{}, expSrc, newDst);
    newLoad->setAttrs(loadOp->getAttrs());
    rewriter.eraseOp(loadOp);
    return success();
  }
};

Operation *DataLayoutInferAndPropagateHelper::rewriteForOp(scf::ForOp op) {
  SmallVector<Value> newOperands;
  SmallVector<DataLayoutAttr> newLayouts;
  // Get the remapped operands and their target layouts.
  for (auto [operand, result] : llvm::zip(op.getInitArgs(), op.getResults())) {
    Value convertedOperand = operand;
    DataLayoutAttr layout;
    if (layout_info_.contains(result)) {
      layout = getTargetLayout(result);
      convertedOperand = getValueAs(operand, layout);
    }
    newOperands.push_back(convertedOperand);
    newLayouts.push_back(layout);
  }
  // Construct new ForOp and transfer all operations to the new ForOp.
  OpBuilder rewriter(op);
  auto newForOp = rewriter.create<scf::ForOp>(op.getLoc(), op.getLowerBound(),
                                              op.getUpperBound(), op.getStep(),
                                              newOperands);
  if (!newForOp.getBody() || !op.getBody()) {
    llvm::report_fatal_error("scf.for body is null");
    return nullptr;
  }
  newForOp.getBody()->getOperations().splice(
      newForOp.getBody()->getOperations().begin(),
      op.getBody()->getOperations());
  // Replace old result/iterArg to new ones.
  for (auto [oldResult, newResult, newLayout] :
       llvm::zip(op.getResults(), newForOp.getResults(), newLayouts)) {
    if (oldResult.getType() == newResult.getType()) {
      oldResult.replaceAllUsesWith(newResult);
    }
    if (!newLayout) {
      continue;
    }
    map(oldResult, newResult, newLayout);
  }
  for (auto [oldArg, newArg, newLayout] : llvm::zip(
           op.getRegionIterArgs(), newForOp.getRegionIterArgs(), newLayouts)) {
    if (oldArg.getType() == newArg.getType()) {
      oldArg.replaceAllUsesWith(newArg);
    }
    if (!newLayout) {
      continue;
    }
    map(oldArg, newArg, newLayout);
  }
  // Induction var is also a block argument that needs to be replaced.
  op.getInductionVar().replaceAllUsesWith(newForOp.getInductionVar());
  return newForOp.getOperation();
}

void DataLayoutInferAndPropagateHelper::rewriteWhileOp(scf::WhileOp op) {
  SmallVector<Value> inits;
  for (Value init : op.getInits())
    inits.push_back(getValueAs(init, getTargetLayout(init)));

  OpBuilder builder(op);
  auto newOp = builder.create<scf::WhileOp>(
      op.getLoc(), op->getResultTypes(), inits, scf::WhileOp::BodyBuilderFn{},
      scf::WhileOp::BodyBuilderFn{});
  newOp->setAttrs(op->getAttrs());
  opsToDelete_.insert(op);

  auto remap = [this](Value oldValue, Value newValue) {
    if (auto layout = getTargetLayout(oldValue))
      map(oldValue, newValue, layout);
    // The old values stay alive until their users have been rewritten.
    if (oldValue.getType() == newValue.getType() ||
        getCurrentLayout(oldValue) == getTargetLayout(oldValue))
      oldValue.replaceAllUsesWith(newValue);
  };
  auto moveBody = [&remap](Block *oldBody, Block *newBody) {
    for (auto [oldArg, newArg] :
         llvm::zip(oldBody->getArguments(), newBody->getArguments()))
      remap(oldArg, newArg);
    newBody->getOperations().splice(newBody->end(), oldBody->getOperations());
  };

  // Rewrite the before region first: the rewritten condition operands define
  // the after-region argument types and the loop's result types.
  moveBody(op.getBeforeBody(), newOp.getBeforeBody());
  rewriteRegion(newOp.getBefore());
  for (auto [arg, result, forwarded] :
       llvm::zip(newOp.getAfterArguments(), newOp.getResults(),
                 newOp.getConditionOp().getArgs())) {
    arg.setType(forwarded.getType());
    result.setType(forwarded.getType());
  }

  for (auto [oldResult, newResult] :
       llvm::zip(op.getResults(), newOp.getResults()))
    remap(oldResult, newResult);

  moveBody(op.getAfterBody(), newOp.getAfterBody());
  rewriteRegion(newOp.getAfter());

  // A rewritten producer can expose a more or less precise memref type than
  // the init (for example, a rewritten scf.if may have dynamic dimensions).
  // Reconcile the types at the backedge without changing the data layout.
  auto yield = newOp.getYieldOp();
  builder.setInsertionPoint(yield);
  for (auto [operand, init] : llvm::zip(yield->getOpOperands(), inits)) {
    Value value = operand.get();
    if (value.getType() == init.getType())
      continue;
    if (!memref::CastOp::areCastCompatible(TypeRange{value.getType()},
                                           TypeRange{init.getType()}))
      llvm::report_fatal_error("incompatible scf.while backedge type after "
                               "data layout rewrite");
    operand.set(
        builder.create<memref::CastOp>(yield.getLoc(), init.getType(), value)
            .getResult());
  }
}

Operation *DataLayoutInferAndPropagateHelper::rewriteIfOp(scf::IfOp op) {
  SmallVector<DataLayoutAttr> newLayouts;
  // Get the remapped operands and their target layouts.
  OpBuilder builder(op);
  Operation *yieldOp;
  SmallVector<Type> newResultsTypes;
  if (!op->getResults().empty()) {
    yieldOp = dyn_cast<scf::YieldOp>(op.thenBlock()->back());
    for (auto result : yieldOp->getOperands()) {
      DataLayoutAttr layout;
      Type newResType = result.getType();
      if (layout_info_.contains(result)) {
        layout = getTargetLayout(result);
        auto shape = getValueFromShape(result, builder);
        auto layoutInfo = layout_info_.lookup(result);
        auto newShape =
            computeTargetLayoutShape(*shape, layoutInfo, builder, op->getLoc());
        if (failed(newShape)) {
          LLVM_DEBUG(llvm::dbgs() << "  Cannot compute new shape.\n";);
          return nullptr;
        }
        auto srcType = cast<MemRefType>(result.getType());
        auto newRank = (*newShape).size();
        auto newStridesForMemRefType =
            SmallVector<int64_t>(newRank - 1, ShapedType::kDynamic);
        newStridesForMemRefType.push_back(1);
        newResType = MemRefType::get(
            SmallVector<int64_t>(newRank, ShapedType::kDynamic),
            srcType.getElementType(), builder.getMultiDimIdentityMap(newRank),
            srcType.getMemorySpace());
      }
      newResultsTypes.push_back(newResType);
      newLayouts.push_back(layout);
    }
  }

  // Construct new IfOp and transfer all operations to the new IfOp.
  OpBuilder rewriter(op);
  bool hasElseRegion = !op.getElseRegion().empty();
  auto newIfOp = rewriter.create<scf::IfOp>(op.getLoc(), newResultsTypes,
                                            op.getCondition(), hasElseRegion);

  newIfOp.thenBlock()->getOperations().splice(
      newIfOp.thenBlock()->getOperations().begin(),
      op.thenBlock()->getOperations());

  if (hasElseRegion && op.elseBlock() && newIfOp.elseBlock()) {
    newIfOp.elseBlock()->getOperations().splice(
        newIfOp.elseBlock()->getOperations().begin(),
        op.elseBlock()->getOperations());
  }

  // Replace old result to new ones.
  for (auto [oldResult, newResult, newLayout] :
       llvm::zip(op.getResults(), newIfOp.getResults(), newLayouts)) {
    if (oldResult.getType() == newResult.getType()) {
      oldResult.replaceAllUsesWith(newResult);
    }
    if (!newLayout) {
      continue;
    }
    map(oldResult, newResult, newLayout);
  }
  return newIfOp.getOperation();
}

Operation *DataLayoutInferAndPropagateHelper::rewriteCollapseShapeOp(
    memref::CollapseShapeOp op) {
  auto src = op.getViewSource();
  auto srcType = op.getSrcType();
  if (srcType.getRank() != 3 || srcType.getShape()[0] != 1)
    op->emitOpError("in infer data layout, memref::CollapseShapeOp should only "
                    "collapse origin batch dimension which size must be one");

  SmallVector<ReassociationIndices> reassociation =
      op.getReassociationIndices();
  if (reassociation.size() + 1 != static_cast<size_t>(srcType.getRank()) ||
      reassociation[0].size() != 2 || reassociation[0][0] != 0 ||
      reassociation[0][1] != 1)
    op->emitOpError("memref::CollapseShapeOp's reassociation could only "
                    "collapse dimension 0(batch axis) and dimension 1");

  auto rewrittenValue = getValueAs(src, getTargetLayout(src));
  OpBuilder builder(op);

  SmallVector<ReassociationIndices> newReassociation;
  newReassociation.push_back({0, 1});
  for (int i = 2;
       i < llvm::dyn_cast<ShapedType>(rewrittenValue.getType()).getRank(); ++i)
    newReassociation.push_back({i});

  auto newCollapseShapeOp = builder.create<memref::CollapseShapeOp>(
      op.getLoc(), rewrittenValue, newReassociation);
  map(op.getResult(), newCollapseShapeOp.getResult(), getTargetLayout(src));

  return newCollapseShapeOp;
}

LogicalResult
DataLayoutInferAndPropagateHelper::tryFoldLayoutConversionIntoCopy(
    Value src, Value dst, Operation &originalOp, OpBuilder &builder) {
  assert(llvm::isa<MemRefType>(src.getType()) &&
         llvm::isa<MemRefType>(dst.getType()));
  auto srcLayout = getCurrentLayout(src);
  auto dstLayout = getCurrentLayout(dst);
  if (!srcLayout || !dstLayout) {
    return failure();
  }
  auto conversionKind = kSupportedConversion.find(
      std::make_pair(srcLayout.getDataLayout(), dstLayout.getDataLayout()));
  if (conversionKind == kSupportedConversion.cend()) {
    LLVM_DEBUG(llvm::dbgs() << "kSupportedConversion doesn't contain"
                            << srcLayout << "->" << dstLayout << ".\n";);
    return failure();
  }
  switch (conversionKind->second) {
  case LayoutConversionKind::ND_TO_nZ:
  case LayoutConversionKind::ND_TO_zN: {
    if (llvm::dyn_cast<ShapedType>(dst.getType()).getRank() -
            llvm::dyn_cast<ShapedType>(src.getType()).getRank() !=
        2)
      llvm::report_fatal_error("Unsupported operand shape when convert copy to ND2NZ");
    bool batchFlag = (llvm::dyn_cast<ShapedType>(src.getType()).getRank() == 3);
    if (batchFlag)
      return convertToBatchND2NZOp(src, dst, originalOp, builder, batchMatmul_);
    convertToND2NZOp(src, dst, originalOp, batchMatmul_, builder);
    return success();
  }
  case LayoutConversionKind::DOT_SCALE_ND_TO_zZ:
  case LayoutConversionKind::DOT_SCALE_DN_TO_nN:
    // Non-transposed scale loading (ND→zZ / DN→nN).
    convertToLoadMXScaleOp(src, dst, originalOp, builder, /*isTransposed=*/false);
    return success();
  case LayoutConversionKind::DOT_SCALE_ND_TO_nN:
  case LayoutConversionKind::DOT_SCALE_DN_TO_zZ:
    llvm_unreachable("transposed load_scale is not supported");
  default:
    LLVM_DEBUG(llvm::dbgs() << "  No matching HIVM data copy op with "
                               "on-the-fly layout conversion available.\n";);
    return failure();
  }
}

void DataLayoutInferAndPropagateHelper::rewriteCopyOp(mlir::Operation *op) {
  auto copyOp = cast<CopyOpInterface>(op);
  mlir::Value src = copyOp.getSource();
  mlir::Value dst = copyOp.getTarget();
  auto srcTargetLayout = getTargetLayout(src);
  auto dstTargetLayout = getTargetLayout(dst);
  auto rewrittenSrc = getValueAs(src, srcTargetLayout);
  auto rewrittenDst = getValueAs(dst, dstTargetLayout);
  // If we cannot determine the data layout, or src and dst's target layout is
  // the same, simplify replace.
  if (!srcTargetLayout || !dstTargetLayout) {
    op->replaceUsesOfWith(src, rewrittenSrc);
    op->replaceUsesOfWith(dst, rewrittenDst);
    LDBG("cannot determine src or dst layout");
    return;
  }
  if (srcTargetLayout == dstTargetLayout) {
    op->replaceUsesOfWith(src, rewrittenSrc);
    op->replaceUsesOfWith(dst, rewrittenDst);
    LDBG("src and dst has the same layout, no need to rewrite");
    return;
  }
  // If both src and dst are fractal, treat as direct copy (skip nd2nz).
  if (isFractalLayout(srcTargetLayout) && isFractalLayout(dstTargetLayout)) {
    op->replaceUsesOfWith(src, rewrittenSrc);
    op->replaceUsesOfWith(dst, rewrittenDst);
    LDBG("both src and dst are fractal, no nd2nz needed");
    return;
  }
  // Otherwise, we can try to fold the ConvertLayoutOp with HIVM Ops.
  OpBuilder builder(op);
  builder.setInsertionPoint(op);
  auto foldResult =
      tryFoldLayoutConversionIntoCopy(rewrittenSrc, rewrittenDst, *op, builder);
  LDBG("layout conversion is" << srcTargetLayout << "->" << dstTargetLayout
                              << "try to fold into copy...");
  if (succeeded(foldResult)) {
    LDBG("successfully folded");
    opsToDelete_.insert(op);
    return;
  }
  // If no such Op exists, we can only map the source op to the target layout
  // by inserting ConvertLayoutOp.
  rewrittenSrc = getValueAs(src, dstTargetLayout);
  op->replaceUsesOfWith(src, rewrittenSrc);
}

template <typename MmadOp>
class ReplaceMMADOperand : public OpRewritePattern<MmadOp> {
public:
  using OpRewritePattern<MmadOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(MmadOp op,
                                PatternRewriter &rewriter) const final {
    bool modifed = false;
    for (auto &operand : op->getOpOperands()) {
      if (auto convertLayout = dyn_cast_if_present<hivm::ConvertLayoutOp>(
              operand.get().getDefiningOp())) {
        modifed = true;
        rewriter.modifyOpInPlace(op, [&convertLayout, &operand]() {
          operand.assign(convertLayout.getSource());
        });
      }
    }
    return success(modifed);
  }
};

namespace {
struct InferHIVMDataLayoutPass
    : public impl::InferHIVMDataLayoutBase<InferHIVMDataLayoutPass> {
  using impl::InferHIVMDataLayoutBase<
      InferHIVMDataLayoutPass>::InferHIVMDataLayoutBase;

  void runOnOperation() override;
};
} // namespace

/// TODO: refactor the func to optimize the following case:
/// %alloc = memref.alloc({{.*}}, {{.*}}, {{.*}}, {{.*}}) :
/// %layout = hivm.hir.convert_layout %alloc -> memref<{{.*}}x{{.*}}...
/// hivm.hir.mmadL1 ins(%out,
/// to
/// %alloc = memref.alloc({{.*}}, {{.*}}, {{.*}}, {{.*}}) :
/// hivm.hir.mmadL1 ins(%alloc,
void hasConvertlayoutForCube(func::FuncOp func) {
  MLIRContext *ctx = func->getContext();
  RewritePatternSet pattern(ctx);
  pattern.add<ReplaceMMADOperand<hivm::MmadL1Op>,
              ReplaceMMADOperand<hivm::BatchMmadL1Op>>(ctx);
  (void)(applyPatternsGreedily(func, std::move(pattern)));
}

void InferHIVMDataLayoutPass::runOnOperation() {
  auto funcOp = getOperation();
  if (hacc::utils::isHost(funcOp))
    return;

  auto tFuncCoreTypeAttr = funcOp->getAttrOfType<hivm::TFuncCoreTypeAttr>(
      hivm::TFuncCoreTypeAttr::name);
  if (!tFuncCoreTypeAttr ||
      tFuncCoreTypeAttr.getFuncCoreType() == hivm::TFuncCoreType::AIV)
    return;

  MLIRContext *ctx = &getContext();
  RewritePatternSet prePatterns(ctx);
  prePatterns.add<ExpandLoad1D>(ctx);
  if (failed(applyPatternsGreedily(funcOp, std::move(prePatterns)))) {
    return signalPassFailure();
  }

  // Mask mmad inputs, the rank of which is 4-dim.
  hasConvertlayoutForCube(funcOp);
  LLVM_DEBUG(llvm::dbgs() << "func : " << *funcOp);

  DataLayoutInferAndPropagateHelper helper(funcOp, batchMatmul);
  // Init "anchor" ops' data layout information.
  helper.initAnchorLayout();
  // Propagate data layout information to users.
  helper.propagateLayout();
  // Check if data layout conflicts can be resolved.
  helper.resolveConflicts();
  // Rewrite the IR so that all operands are converted to their target layout.
  helper.rewrite();
}

std::unique_ptr<Pass> mlir::hivm::createInferHIVMDataLayoutPass(
    const InferHIVMDataLayoutOptions &options) {
  return std::make_unique<InferHIVMDataLayoutPass>(options);
}
