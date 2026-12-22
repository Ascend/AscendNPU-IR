//===------------- HIVMDecomposeOp.cpp - hivm op decompose-----------------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025~2026. All rights reserved.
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
#include "bishengir/Dialect/AscendDPX/IR/AscendDPX.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseIntrins.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/RWMutex.h"

#include <limits>

namespace mlir {
#define GEN_PASS_DEF_HIVMDECOMPOSEOP
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

#define DEBUG_TYPE "hivm-decompose-op"

using namespace mlir;
using namespace mlir::hivm;
using namespace utils;

namespace {
static constexpr llvm::StringLiteral conv3dDepthPadded = "conv3dDepthPadded";

//===----------------------------------------------------------------------===//
// VCastOp Decompose
//===----------------------------------------------------------------------===//

/// Cast src to dst convert to cast src to f16 to dst, where tmp buffer or
/// tensor of f16 type is used.
static LogicalResult castSrcToF16ToDst(hivm::VCastOp &op,
                                       PatternRewriter &rewriter) {
  // One cast op converts to two cast ops.
  // 1. cast src to f16
  auto tmpVCastOp =
      castTo(rewriter, op.getLoc(), op.getSingleSrc(), op.getRoundModeAttr(),
             Float16Type::get(op.getContext()));

  // 2. cast f16 to dst
  // Note that args transpose and broadcast are used in the second cast op.
  TypeRange dstTypeRange;
  if (op.hasPureTensorSemantics()) {
    dstTypeRange = TypeRange(op.getResult());
  }

  auto transpose = op.getTransposeAttr();
  auto broadcast = op.getBroadcastAttr();
  Value srcF16 = op.hasPureTensorSemantics() ? tmpVCastOp->getResult(0)
                                             : tmpVCastOp.getSingleDst();

  hivm::VCastOp castF16ToDst = rewriter.create<hivm::VCastOp>(
      op.getLoc(), dstTypeRange, srcF16, op.getSingleDst(),
      op.getRoundModeAttr(), op.getCastAttr(), transpose, broadcast);

  rewriter.replaceOp(op, castF16ToDst);
  return success();
}

static LogicalResult castSrcToTargetTypeAndCmpiToDst(hivm::VCastOp &op,
                                                     PatternRewriter &rewriter,
                                                     Type targetElemType) {
  // 1. cast src to targetelemtype
  auto tmpVCastOp = castTo(rewriter, op.getLoc(), op.getSingleSrc(),
                           op.getRoundModeAttr(), targetElemType);

  // 2. brc targetElemType scalar zeros into tensor
  Value tmpZeros = createTmpBufferOrTensorWithTargetType(
      rewriter, op.getLoc(), op.getSingleSrc(), targetElemType);

  auto floatZero = rewriter.getFloatAttr(targetElemType, 0.0);
  auto tmpVBrcOp = brcScalar(rewriter, op.getLoc(), floatZero, tmpZeros);
  // 3. cmp f16 to dst
  TypeRange dstTypeRange =
      op.hasPureTensorSemantics() ? TypeRange(op.getResult()) : TypeRange();
  Value srctargetElemType = op.hasPureTensorSemantics()
                                ? tmpVCastOp->getResult(0)
                                : tmpVCastOp.getSingleDst();
  Value srcFZero = op.hasPureTensorSemantics() ? tmpVBrcOp->getResult(0)
                                               : tmpVBrcOp.getDst();
  llvm::SmallVector<Value> inputs{srctargetElemType, srcFZero};
  auto compareAttr =
      rewriter.getAttr<hivm::CompareModeAttr>(hivm::CompareMode::NE);
  hivm::VCmpOp cmpToDstOp = rewriter.create<hivm::VCmpOp>(
      op.getLoc(), dstTypeRange, ValueRange(inputs), op.getDst(), compareAttr,
      op.getTransposeAttr(), op.getBroadcastAttr());
  rewriter.replaceOp(op, cmpToDstOp);
  return success();
}

/// Match cast f32 to i8, rewrite to f32 to f16 to i8.
/// Match cast i4 to i8, rewrite to i4 to f16 to i8.
/// Match cast bool to i8, rewrite to bool to f16 to i8.
struct VCastLowering : public OpRewritePattern<hivm::VCastOp> {
  using OpRewritePattern<hivm::VCastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::VCastOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "VCastOp should have pure buffer or tensor Semantics!");
    }

    auto srcShapedType = cast<ShapedType>(op.getSingleSrc().getType());
    auto dstShapedType = cast<ShapedType>(op.getSingleDst().getType());
    auto srcElemType = srcShapedType.getElementType();
    auto dstElemType = dstShapedType.getElementType();
    const bool isF32ToI8 = srcElemType.isF32() && dstElemType.isInteger(8);
    const bool isI4ToI8 = srcElemType.isInteger(4) && dstElemType.isInteger(8);
    const bool isI8orI16ToI1 =
        (srcElemType.isInteger(8) || srcElemType.isInteger(16)) &&
        dstElemType.isInteger(1);
    const bool isI32ToI1 =
        srcElemType.isInteger(32) && dstElemType.isInteger(1);
    const bool isBoolToI8 =
        srcElemType.isInteger(1) && dstElemType.isInteger(8);
    if (isF32ToI8 || isI4ToI8 || isBoolToI8) {
      LLVM_DEBUG(llvm::dbgs()
                 << "match compound cast pattern from " << srcElemType << " to "
                 << dstElemType << ", and rewrite to cast (from " << srcElemType
                 << " to f16) and cast(from f16 to " << dstElemType << ")\n ");
      return castSrcToF16ToDst(op, rewriter);
    } else if (isI8orI16ToI1) {
      return castSrcToTargetTypeAndCmpiToDst(op, rewriter,
                                             Float16Type::get(op.getContext()));
    } else if (isI32ToI1) {
      return castSrcToTargetTypeAndCmpiToDst(op, rewriter,
                                             Float32Type::get(op.getContext()));
    }

    return failure();
  }
};

//===----------------------------------------------------------------------===//
// VBrcOp Decompose
//===----------------------------------------------------------------------===//
static LogicalResult decomposeMultiAxesVBrcOp(hivm::VBrcOp op,
                                              PatternRewriter &rewriter) {
  llvm::ArrayRef<int64_t> brcDims = op.getBroadcastDims();
  const int brcDimSize = static_cast<int>(brcDims.size());
  auto dst = op.getDst();
  auto dstShapes = cast<ShapedType>(dst.getType()).getShape();
  Value curSrc = op.getSrc();
  hivm::VBrcOp tmpBrcOp;
  for (int i = brcDimSize - 1; i >= 0; --i) {
    // init curDstShape.
    auto srcShapes = cast<ShapedType>(curSrc.getType()).getShape();
    SmallVector<int64_t> curDstShapes(dstShapes.size(), 0);
    for (size_t shape = 0; shape < dstShapes.size(); shape++) {
      curDstShapes[shape] = srcShapes[shape];
    }
    curDstShapes[brcDims[i]] = dstShapes[brcDims[i]];
    // create curDst. Last brc use origin dst.
    Value curDst;
    if (i > 0) {
      curDst = createTmpBufferOrTensorWithTargetType(
          rewriter, op.getLoc(), dst, getElementTypeOrSelf(dst), curDstShapes);
    } else {
      curDst = op.getDst();
    }
    // create brcop.
    auto singleBrcDim =
        rewriter.getDenseI64ArrayAttr({static_cast<int64_t>(brcDims[i])});
    auto curDstType = curDst.getType();
    TypeRange resTypeRange =
        op.hasPureTensorSemantics() ? TypeRange(curDstType) : TypeRange();
    tmpBrcOp = rewriter.create<hivm::VBrcOp>(op.getLoc(), resTypeRange, curSrc,
                                             curDst, singleBrcDim);
    // Update curSrc for next use in loop
    curSrc = op.hasPureTensorSemantics() ? tmpBrcOp->getResult(0)
                                         : tmpBrcOp.getDst();
  }
  rewriter.replaceOp(op, tmpBrcOp);
  return success();
}

/// Decompose pattern for VBrcOp.
///
/// Decompose VBrcOp with multiple broadcast axes to multiple VBrcOp with a
/// single broadcast axis. broadcast from the inner to the outer axis.
/// e.g.
///   %src = memref.alloc() : memref<1x1x10x1xi16>
///   %dst = memref.alloc() : memref<16x8x10x32xi16>
///   hivm.hir.vbrc ins(%src : memref<1x1x10x1xi16>) outs(%dst :
///   memref<16x8x10x32xi16>) broadcast_dims = [0, 1, 3]
/// converts to
///   %src = memref.alloc() : memref<1x1x10x1xi16>
///   %dst = memref.alloc() : memref<16x8x10x32xi16>
///   %tmp0 = memref.alloc() : memref<1x1x10x32xi16>
///   hivm.hir.vbrc ins(%src : memref<1x1x10x1xi16>)
///     outs(%tmp0 : memref<1x1x10x32xi16>) broadcast_dims = [3]
///   %tmp1 = memref.alloc() : memref<1x8x10x32xi16>
///   hivm.hir.vbrc ins(%tmp0 : memref<1x1x10x32xi16>)
///     outs(%tmp1 : memref<1x8x10x32xi16>) broadcast_dims = [1]
///   hivm.hir.vbrc ins(%tmp1 : memref<1x8x10x32xi16>)
///     outs(%dst : memref<16x8x10x32xi16>) broadcast_dims = [0]
struct MultiAxesVBrcLowering : public OpRewritePattern<hivm::VBrcOp> {
  using OpRewritePattern<hivm::VBrcOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::VBrcOp op,
                                PatternRewriter &rewriter) const override {
    const int brcDimSize = static_cast<int>(op.getBroadcastDims().size());
    const int minToDecompose = 2;
    if (brcDimSize < minToDecompose) {
      return failure();
    }

    if (!op.hasPureBufferSemantics() && !op.hasPureTensorSemantics()) {
      return op.emitOpError(
          "hivm::VBrcOp should have pure buffer or tensor Semantics!");
    }

    return decomposeMultiAxesVBrcOp(op, rewriter);
  }
};

//===----------------------------------------------------------------------===//
// VRecOp High Precision Lowering
//===----------------------------------------------------------------------===//

/// VRecOp has a relatively low precision. Decompose it to VBrcOp + VDivOp.
struct VRecOpHighPrecisionLowering : public OpRewritePattern<hivm::VRecOp> {
  using OpRewritePattern<hivm::VRecOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hivm::VRecOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics()) {
      return op.emitOpError("VRecOp should have pure buffer semantics!");
    }

    auto *init = op.getDpsInitOperand(0);
    auto *input = op.getDpsInputOperand(0);
    auto shapedType = cast<ShapedType>(input->get().getType());
    assert(shapedType);

    auto elementType = shapedType.getElementType();
    auto constOneValue = getConstOneValue(rewriter, elementType, op->getLoc());

    auto brcDst = init->get();
    if (input->get() == init->get()) {
      // if input and init are same variable, brcOp need define an empty alloc
      // as dst buffer to store temp result
      auto allocMaybe = createTempAllocOpForBrc(rewriter, brcDst, op->getLoc());
      if (!allocMaybe.has_value()) {
        return failure();
      }
      brcDst = allocMaybe.value();
    }
    // Use vrec op's dest buffer to store vbrc op's result
    auto brcOp = rewriter.create<hivm::VBrcOp>(
        op.getLoc(), /*result=*/op.getResultTypes(),
        /*src=*/constOneValue,
        /*dst=*/brcDst,
        /*broadcast_dims=*/
        rewriter.getDenseI64ArrayAttr(
            {})); // broadcast dims should be empty for scalar src

    rewriter.replaceOpWithNewOp<hivm::VDivOp>(
        op,
        /*result=*/op.getResultTypes(),
        /*src=*/ValueRange{brcOp.getDst(), input->get()},
        /*dst=*/ValueRange{init->get()});
    return success();
  }

private:
  Value getConstOneValue(PatternRewriter &rewriter, Type elementType,
                         Location loc) const {
    return llvm::TypeSwitch<Type, Value>(elementType)
        .Case([&](IntegerType intType) {
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
          return rewriter.create<arith::ConstantIntOp>(loc, 1, intType);
#else
          return rewriter.create<arith::ConstantIntOp>(loc, intType, 1);
#endif
        })
        .Case([&](FloatType floatType) {
          return rewriter.create<arith::ConstantOp>(
              loc, rewriter.getFloatAttr(floatType, 1.0));
        })
        .Default([](Type) {
          llvm::report_fatal_error("Unsupported type!");
          return Value{};
        });
  }

  std::optional<Value> createTempAllocOpForBrc(PatternRewriter &rewriter,
                                               Value brcDst,
                                               Location loc) const {
    auto maybeAlloc = utils::tracebackMemRefToAlloc(brcDst);
    if (!maybeAlloc.has_value()) {
      return std::nullopt;
    }

    memref::AllocOp allocOp = *maybeAlloc;
    auto memRefType = cast<MemRefType>(brcDst.getType());
    if (memRefType.hasStaticShape()) {
      return rewriter
          .create<memref::AllocOp>(loc, memRefType, allocOp.getAlignmentAttr())
          .getMemref();
    }
    auto allocType = cast<MemRefType>(allocOp.getResult().getType());
    std::optional<int64_t> totalStaticSize =
        utils::getStaticTotalSize(allocType.getShape());
    if (!totalStaticSize.has_value()) {
      return std::nullopt;
    }

    // Required tmpRefType.
    SmallVector<OpFoldResult> sizes =
        memref::getMixedSizes(rewriter, loc, brcDst);
    SmallVector<int64_t> staticShape;
    SmallVector<Value> dynamicSizes;
    dispatchIndexOpFoldResults(sizes, dynamicSizes, staticShape);
    MemRefType tmpRefType =
        MemRefType::get(staticShape, memRefType.getElementType(),
                        memRefType.getLayout(), memRefType.getMemorySpace());

    // Required intermediate allocOp
    Value tmpAlloc =
        rewriter.create<memref::AllocOp>(loc, tmpRefType, dynamicSizes);
    memref::ViewOp viewOp = mlir::utils::createAllocWithSettingBufferSize(
        tmpAlloc.getDefiningOp(), totalStaticSize.value(), rewriter);
    return viewOp.getResult();
  }
};

//===----------------------------------------------------------------------===//
// SynBlockOpLowering
//===----------------------------------------------------------------------===//

struct SyncBlockOpLowering : public OpRewritePattern<SyncBlockOp> {
  struct SyncBlockOpLoweringOptions {
    bool isMixCore{false};
    TFuncCoreType funcCoreType{TFuncCoreType::AIC_OR_AIV};
  } options;

  const int64_t interCubeSyncFlagId = 15;
  const int64_t interVectorSyncFlagId = 14;
  const int64_t blockAllInterCubeSyncFlagId = 13;
  const int64_t blockAllInterVectorSyncFlagId = 12;
  const int64_t blockAllIntraSyncFlagId1 = 11;
  const int64_t blockAllIntraSyncFlagId2 = 10;

  explicit SyncBlockOpLowering(MLIRContext *context, bool isMixCore,
                               TFuncCoreType funcCoreType)
      : OpRewritePattern<SyncBlockOp>(context, /*benefit=*/1),
        options({isMixCore, funcCoreType}) {}

  void insertBlockSyncOperations(
      PatternRewriter &rewriter, Location loc, TCoreTypeAttr tCoreTypeAttr,
      TCoreTypeAttr coreTypeAttr, hivm::SyncBlockInstrModeAttr modeAttr,
      PipeAttr tpipe, PipeAttr pipe, IntegerAttr flagID, Value fftsBaseAddr,
      bool insertSetOp = true, bool insertWaitOp = true) const {
    if (insertSetOp) {
      rewriter.create<SyncBlockSetOp>(loc, tCoreTypeAttr, tpipe, pipe, flagID,
                                      fftsBaseAddr, modeAttr);
    }
    if (insertWaitOp) {
      rewriter.create<SyncBlockWaitOp>(loc, coreTypeAttr, tpipe, pipe, flagID,
                                       modeAttr);
    }
  }

  void insertBlockAll(SyncBlockOp op, PatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto *ctx = op->getContext();
    Value fftsBaseAddr = op.getFftsBaseAddr();

    auto tcubePipeAttr = op.getTcubePipeAttr();
    auto cubePipeAttr =
        op.getCubePipeAttr() ? op.getCubePipeAttr() : op.getTcubePipeAttr();
    auto tvectorPipeAttr = op.getTvectorPipeAttr();
    auto vectorPipeAttr = op.getVectorPipeAttr() ? op.getVectorPipeAttr()
                                                 : op.getTvectorPipeAttr();

    auto cubeCoreAttr = TCoreTypeAttr::get(ctx, TCoreType::CUBE);
    auto vectorCoreAttr = TCoreTypeAttr::get(ctx, TCoreType::VECTOR);
    auto interBlockSyncAttr = SyncBlockInstrModeAttr::get(
        ctx, SyncBlockInstrMode::INTER_BLOCK_SYNCHRONIZATION);
    auto intraBlockSyncAttr = SyncBlockInstrModeAttr::get(
        ctx, SyncBlockInstrMode::INTRA_BLOCK_SYNCHRONIZATION);

    const auto interCubeSyncFlagIdAttr = IntegerAttr::get(
        IntegerType::get(ctx, 64), blockAllInterCubeSyncFlagId);
    const auto interVectorSyncFlagIdAttr = IntegerAttr::get(
        IntegerType::get(ctx, 64), blockAllInterVectorSyncFlagId);
    const auto intraBlockSyncFlagIdAttr1 =
        IntegerAttr::get(IntegerType::get(ctx, 64), blockAllIntraSyncFlagId1);
    const auto intraBlockSyncFlagIdAttr2 =
        IntegerAttr::get(IntegerType::get(ctx, 64), blockAllIntraSyncFlagId2);

    if (options.funcCoreType == TFuncCoreType::AIC) {
      rewriter.create<PipeBarrierOp>(loc, tcubePipeAttr);
    }
    if (options.funcCoreType == TFuncCoreType::AIV) {
      rewriter.create<PipeBarrierOp>(loc, tvectorPipeAttr);
    }

    if (tcubePipeAttr.getPipe() == PIPE::PIPE_ALL) {
      tcubePipeAttr = PipeAttr::get(ctx, PIPE::PIPE_FIX);
    }
    if (cubePipeAttr.getPipe() == PIPE::PIPE_ALL) {
      cubePipeAttr = PipeAttr::get(ctx, PIPE::PIPE_S);
    }
    if (tvectorPipeAttr.getPipe() == PIPE::PIPE_ALL) {
      tvectorPipeAttr = PipeAttr::get(ctx, PIPE::PIPE_MTE3);
    }
    if (vectorPipeAttr.getPipe() == PIPE::PIPE_ALL) {
      vectorPipeAttr = PipeAttr::get(ctx, PIPE::PIPE_S);
    }

    if (!options.isMixCore) {
      if (options.funcCoreType == TFuncCoreType::AIC) {
        insertBlockSyncOperations(
            rewriter, loc, cubeCoreAttr, cubeCoreAttr, interBlockSyncAttr,
            tcubePipeAttr, cubePipeAttr, interCubeSyncFlagIdAttr, fftsBaseAddr);
      }
      if (options.funcCoreType == TFuncCoreType::AIV) {
        insertBlockSyncOperations(rewriter, loc, vectorCoreAttr, vectorCoreAttr,
                                  interBlockSyncAttr, tvectorPipeAttr,
                                  vectorPipeAttr, interVectorSyncFlagIdAttr,
                                  fftsBaseAddr);
      }
    } else {
      if (options.funcCoreType == TFuncCoreType::AIC) {
        insertBlockSyncOperations(rewriter, loc, vectorCoreAttr, cubeCoreAttr,
                                  intraBlockSyncAttr, tvectorPipeAttr,
                                  cubePipeAttr, intraBlockSyncFlagIdAttr2,
                                  fftsBaseAddr,
                                  /*insertSetOp=*/false, /*insertWaitOp=*/true);

        insertBlockSyncOperations(
            rewriter, loc, cubeCoreAttr, cubeCoreAttr, interBlockSyncAttr,
            tcubePipeAttr, cubePipeAttr, interCubeSyncFlagIdAttr, fftsBaseAddr);

        insertBlockSyncOperations(rewriter, loc, cubeCoreAttr, vectorCoreAttr,
                                  intraBlockSyncAttr, tcubePipeAttr,
                                  vectorPipeAttr, intraBlockSyncFlagIdAttr1,
                                  fftsBaseAddr,
                                  /*insertSetOp=*/true, /*insertWaitOp=*/false);
      }
      if (options.funcCoreType == TFuncCoreType::AIV) {
        insertBlockSyncOperations(rewriter, loc, vectorCoreAttr, cubeCoreAttr,
                                  intraBlockSyncAttr, tvectorPipeAttr,
                                  cubePipeAttr, intraBlockSyncFlagIdAttr2,
                                  fftsBaseAddr,
                                  /*insertSetOp=*/true, /*insertWaitOp=*/false);

        insertBlockSyncOperations(rewriter, loc, cubeCoreAttr, vectorCoreAttr,
                                  intraBlockSyncAttr, tcubePipeAttr,
                                  vectorPipeAttr, intraBlockSyncFlagIdAttr1,
                                  fftsBaseAddr,
                                  /*insertSetOp=*/false, /*insertWaitOp=*/true);
      }
    }
  }

  void insertBlockAllCube(SyncBlockOp op, PatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto *ctx = op->getContext();
    auto fftsBaseAddr = op.getFftsBaseAddr();
    auto flagIdAttrOpt = op.getFlagId();
    auto cubeCoreAttr = TCoreTypeAttr::get(ctx, TCoreType::CUBE);
    auto interBlockSyncAttr = SyncBlockInstrModeAttr::get(
        ctx, SyncBlockInstrMode::INTER_BLOCK_SYNCHRONIZATION);
    auto interCubeSyncFlagIdAttr =
        flagIdAttrOpt.has_value()
            ? flagIdAttrOpt.value()
            : IntegerAttr::get(IntegerType::get(ctx, 64), interCubeSyncFlagId);
    auto tpipeAttr = op.getTcubePipeAttr();
    auto pipeAttr =
        op.getCubePipeAttr() ? op.getCubePipeAttr() : op.getTcubePipeAttr();
    rewriter.create<PipeBarrierOp>(loc, tpipeAttr);
    if (tpipeAttr.getPipe() == PIPE::PIPE_ALL) {
      tpipeAttr = PipeAttr::get(ctx, PIPE::PIPE_FIX);
    }
    if (pipeAttr.getPipe() == PIPE::PIPE_ALL) {
      pipeAttr = PipeAttr::get(ctx, PIPE::PIPE_S);
    }
    insertBlockSyncOperations(rewriter, loc, cubeCoreAttr, cubeCoreAttr,
                              interBlockSyncAttr, tpipeAttr, pipeAttr,
                              interCubeSyncFlagIdAttr, fftsBaseAddr);
  }

  void insertBlockAllVector(SyncBlockOp op, PatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto *ctx = op->getContext();
    auto fftsBaseAddr = op.getFftsBaseAddr();
    auto flagIdAttrOpt = op.getFlagId();
    auto vectorCoreAttr = TCoreTypeAttr::get(ctx, TCoreType::VECTOR);
    auto interBlockSyncAttr = SyncBlockInstrModeAttr::get(
        ctx, SyncBlockInstrMode::INTER_BLOCK_SYNCHRONIZATION);
    auto interVectorSyncFlagIdAttr =
        flagIdAttrOpt.has_value() ? flagIdAttrOpt.value()
                                  : IntegerAttr::get(IntegerType::get(ctx, 64),
                                                     interVectorSyncFlagId);
    auto tpipeAttr = op.getTvectorPipeAttr();
    auto pipeAttr = op.getVectorPipeAttr() ? op.getVectorPipeAttr()
                                           : op.getTvectorPipeAttr();
    rewriter.create<PipeBarrierOp>(loc, tpipeAttr);
    if (tpipeAttr.getPipe() == PIPE::PIPE_ALL) {
      tpipeAttr = PipeAttr::get(ctx, PIPE::PIPE_MTE3);
    }
    if (pipeAttr.getPipe() == PIPE::PIPE_ALL) {
      pipeAttr = PipeAttr::get(ctx, PIPE::PIPE_S);
    }
    insertBlockSyncOperations(rewriter, loc, vectorCoreAttr, vectorCoreAttr,
                              interBlockSyncAttr, tpipeAttr, pipeAttr,
                              interVectorSyncFlagIdAttr, fftsBaseAddr);
  }

  void insertBlockAllSubVector(SyncBlockOp op,
                               PatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto *ctx = op->getContext();
    auto fftsBaseAddr = op.getFftsBaseAddr();
    auto flagIdAttrOpt = op.getFlagId();
    auto vectorCoreAttr = TCoreTypeAttr::get(ctx, TCoreType::VECTOR);
    auto interSubBlockSyncAttr = SyncBlockInstrModeAttr::get(
        ctx, SyncBlockInstrMode::INTER_SUBBLOCK_SYNCHRONIZATION);
    auto interVectorSyncFlagIdAttr =
        flagIdAttrOpt.has_value() ? flagIdAttrOpt.value()
                                  : IntegerAttr::get(IntegerType::get(ctx, 64),
                                                     interVectorSyncFlagId);
    auto tpipeAttr = op.getTvectorPipeAttr();
    auto pipeAttr = op.getVectorPipeAttr() ? op.getVectorPipeAttr()
                                           : op.getTvectorPipeAttr();
    rewriter.create<PipeBarrierOp>(loc, tpipeAttr);
    if (tpipeAttr.getPipe() == PIPE::PIPE_ALL) {
      tpipeAttr = PipeAttr::get(ctx, PIPE::PIPE_MTE3);
    }
    if (pipeAttr.getPipe() == PIPE::PIPE_ALL) {
      pipeAttr = PipeAttr::get(ctx, PIPE::PIPE_S);
    }
    insertBlockSyncOperations(rewriter, loc, vectorCoreAttr, vectorCoreAttr,
                              interSubBlockSyncAttr, tpipeAttr, pipeAttr,
                              interVectorSyncFlagIdAttr, fftsBaseAddr);
  }

  void insertBarrierAllVector(SyncBlockOp op, PatternRewriter &rewriter) const {
    auto loc = op.getLoc();
    auto *ctx = op->getContext();
    rewriter.create<PipeBarrierOp>(loc, PipeAttr::get(ctx, PIPE::PIPE_ALL));
  }

  LogicalResult matchAndRewrite(SyncBlockOp op,
                                PatternRewriter &rewriter) const override {
    auto syncBlockMode = op.getSyncBlockModeAttr().getSyncMode();
    if (syncBlockMode == SyncBlockMode::BARRIER_CUBE ||
        syncBlockMode == SyncBlockMode::BARRIER_VECTOR) {
      insertBarrierAllVector(op, rewriter);
    } else if (syncBlockMode == SyncBlockMode::ALL_CUBE) {
      insertBlockAllCube(op, rewriter);
    } else if (syncBlockMode == SyncBlockMode::ALL_VECTOR) {
      insertBlockAllVector(op, rewriter);
    } else if (syncBlockMode == SyncBlockMode::ALL_SUB_VECTOR) {
      insertBlockAllSubVector(op, rewriter);
    } else if (syncBlockMode == SyncBlockMode::ALL) {
      insertBlockAll(op, rewriter);
    } else {
      llvm::report_fatal_error("unsupported sync mode");
    }
    rewriter.eraseOp(op);
    return success();
  }
};

struct HIVMSetAtomicOpLowering : public OpRewritePattern<SetAtomicOp> {
  using OpRewritePattern<SetAtomicOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SetAtomicOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto kind = op.getKind();
    auto typeAttr = op.getTypeAttr();

    std::map<int64_t, bool> ctrlIdxEnableMap;
    Type type = typeAttr.getValue();

    const int64_t kAtomicTypeBit0 = 6;
    const int64_t kAtomicTypeBit1 = 7;
    const int64_t kAtomicTypeBit2 = 8;
    const int64_t kAtomicKindBit0 = 9;
    const int64_t kAtomicKindBit1 = 10;

    switch (kind) {
    case AtomicKind::NONE:
      ctrlIdxEnableMap[kAtomicTypeBit0] = false;
      ctrlIdxEnableMap[kAtomicTypeBit1] = false;
      ctrlIdxEnableMap[kAtomicTypeBit2] = false;
      generateSetCtrlOps(ctrlIdxEnableMap, loc, rewriter, op);
      return success();
    case AtomicKind::ADD:
      ctrlIdxEnableMap[kAtomicKindBit0] = false;
      ctrlIdxEnableMap[kAtomicKindBit1] = false;
      break;
    case AtomicKind::MAX:
      ctrlIdxEnableMap[kAtomicKindBit0] = true;
      ctrlIdxEnableMap[kAtomicKindBit1] = false;
      break;
    case AtomicKind::MIN:
      ctrlIdxEnableMap[kAtomicKindBit0] = false;
      ctrlIdxEnableMap[kAtomicKindBit1] = true;
      break;
    default:
      llvm::report_fatal_error("unsupported atomic kind");
    }

    if (type.isF32()) {
      ctrlIdxEnableMap[kAtomicTypeBit0] = true;
      ctrlIdxEnableMap[kAtomicTypeBit1] = false;
      ctrlIdxEnableMap[kAtomicTypeBit2] = false;
    } else if (type.isF16()) {
      ctrlIdxEnableMap[kAtomicTypeBit0] = false;
      ctrlIdxEnableMap[kAtomicTypeBit1] = true;
      ctrlIdxEnableMap[kAtomicTypeBit2] = false;
    } else if (type.isInteger(8)) {
      ctrlIdxEnableMap[kAtomicTypeBit0] = true;
      ctrlIdxEnableMap[kAtomicTypeBit1] = false;
      ctrlIdxEnableMap[kAtomicTypeBit2] = true;
    } else if (type.isInteger(16)) {
      ctrlIdxEnableMap[kAtomicTypeBit0] = true;
      ctrlIdxEnableMap[kAtomicTypeBit1] = true;
      ctrlIdxEnableMap[kAtomicTypeBit2] = false;
    } else if (type.isInteger(32)) {
      ctrlIdxEnableMap[kAtomicTypeBit0] = false;
      ctrlIdxEnableMap[kAtomicTypeBit1] = false;
      ctrlIdxEnableMap[kAtomicTypeBit2] = true;
    } else if (type.isBF16()) {
      ctrlIdxEnableMap[kAtomicTypeBit0] = false;
      ctrlIdxEnableMap[kAtomicTypeBit1] = true;
      ctrlIdxEnableMap[kAtomicTypeBit2] = true;
    } else {
      llvm::report_fatal_error("unsupported atomic type");
    }

    generateSetCtrlOps(ctrlIdxEnableMap, loc, rewriter, op);
    return success();
  }

private:
  void generateSetCtrlOps(const std::map<int64_t, bool> &ctrlIdxEnableMap,
                          Location loc, PatternRewriter &rewriter,
                          SetAtomicOp op) const {
    for (auto &pair : ctrlIdxEnableMap) {
      int64_t idx = pair.first;
      bool enable = pair.second;
      rewriter.create<hivm::SetCtrlOp>(loc, enable, idx);
    }
    rewriter.eraseOp(op);
  }
};

/// =============== Optimizing rewrite for vsel(vcmp(...), ...)
/// =============================== Match:
///   vsel(vcmp(...): (...) --> container(i1), ...) --> ...
/// Replace with:
///   vsel(vcmp(...): (...) --> container(i8), ...) --> ...
/// Why?
///   vsel works faster on NPU when it uses i8 as the filtering condition output
///   instead of i1.
struct VSelOpLowering : public OpRewritePattern<hivm::VSelOp> {
  using OpRewritePattern<hivm::VSelOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::VSelOp op,
                                PatternRewriter &rewriter) const final {
    // [[Guard 0]] Quit if op does not already have pure buffer semantics.
    if (!op.hasPureBufferSemantics()) {
      return failure();
    }

    // [[Guard 1]] Quit if vsel has wrongly typed arguments.
    Value condUB = nullptr;
    {
      // [[Guard 1.0]] Quit if vsel uses something other than il for the
      // condition argument.
      condUB = op->getOperand(0);
      Type condUBType = condUB.getType();
      auto condUBTypeValue = getElementTypeOrSelf(condUBType);
      if (!condUBTypeValue.isInteger(1)) {
        return failure();
      }
      // [[Guard 1.1]] Quit if vsel's first argument is a scalar.
      Value lhs = op->getOperand(1);
      Type lhsType = lhs.getType();
      if (lhsType.isIntOrFloat()) {
        return failure();
      }
      // [[Guard 1.2]] Quit if vsel's second argument is a scalar.
      Value rhs = op->getOperand(2);
      Type rhsType = rhs.getType();
      if (rhsType.isIntOrFloat()) {
        return failure();
      }
    }

    // [[Guard 2]] Quit if the output type of the vsel is something other than
    // int64.
    Value vselDst = op.getDst()[0];
    auto vselDstElemType = getElementTypeOrSelf(vselDst);
    if (!vselDstElemType.isInteger(64)) {
      return failure();
    }

    // Find a vcmp producing the condition filter for vsel.
    hivm::VCmpOp cmpOp = nullptr;
    for (Operation *user : condUB.getUsers()) {
      // Do not count annotation marks as true users:
      if (auto markOp = dyn_cast<annotation::MarkOp>(user)) {
        continue;
      }
      // The user may be the vsel itself:
      if (op == dyn_cast<hivm::VSelOp>(user)) {
        continue;
      }
      // The user may be the required vcmp producing the condition for the vsel:
      if ((cmpOp = dyn_cast<hivm::VCmpOp>(user)) &&
          (cmpOp.getDst()[0] == condUB)) {
        continue;
      }
      // [[Guard 3]] There must be no other users:
      return failure();
    }

    // [[Guard 4]] Quit if no vcmp produces the condition for the vsel:
    if (nullptr == cmpOp) {
      return failure();
    }

    // [[Step 1]] Allocate enough memory to store the result of vcmp as i8's
    // instead of il's.
    rewriter.setInsertionPoint(cmpOp);
    auto cmpAlloc = createTmpBufferOrTensorWithTargetType(
        rewriter, cmpOp.getLoc(), cmpOp.getOperand(0),
        rewriter.getIntegerType(8));

    // [[Step 2]] Update the original vcmp to output its result as i8's to the
    // allocated memory.
    rewriter.setInsertionPointAfter(cmpOp);
    hivm::VCmpOp newCmpOp = rewriter.create<hivm::VCmpOp>(
        cmpOp.getLoc(), TypeRange(),
        ValueRange({cmpOp->getOperand(0), cmpOp->getOperand(1)}),
        Value(cmpAlloc), cmpOp.getCompareModeAttr(), cmpOp.getTransposeAttr(),
        cmpOp.getBroadcastAttr());
    rewriter.replaceOp(cmpOp, newCmpOp);

    // [[Step 3]] Update the original vsel to use the i8-typed result of vcmp.
    rewriter.setInsertionPointAfter(op);
    hivm::VSelOp newSelOp = rewriter.create<hivm::VSelOp>(
        op.getLoc(), TypeRange(),
        ValueRange({cmpAlloc, op->getOperand(1), op->getOperand(2)}),
        op.getDst(), Value());
    rewriter.replaceOp(op, newSelOp);

    return success();
  }
};

struct VCmpOpLowering : public OpRewritePattern<VCmpOp> {
  using OpRewritePattern<VCmpOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(VCmpOp op,
                                PatternRewriter &rewriter) const final {
    if (!op.hasPureBufferSemantics()) {
      return rewriter.notifyMatchFailure(
          op, "VCmpOp should have pure buffer Semantics!");
    }

    Value src = op->getOperand(0);
    Type srcType = src.getType();
    if (!isa<MemRefType>(srcType) && !isa<TensorType>(srcType)) {
      return rewriter.notifyMatchFailure(
          op, "VCmpOp first operand should be memref or tensor type!");
    }

    if (!getElementTypeOrSelf(srcType).isInteger()) {
      return failure();
    }

    // TODO: replace with a unified interface to decide whether to decompose
    CompareMode cmpMode = op.getCompareMode();
    if (getElementTypeOrSelf(srcType).isInteger(32) &&
        (cmpMode == CompareMode::NE || cmpMode == CompareMode::EQ)) {
      return failure();
    }

    // output type need to be i1
    Value dst = op.getDst()[0];
    auto dstElemType = getElementTypeOrSelf(dst);
    if (!dstElemType.isInteger(1)) {
      return failure();
    }

    // Since the store does not support i1 handling during the
    // decomposeVecToScalar process, it can only be moved through i8 and then
    // cast back to i1.
    // step 1: Add required intermediate allocOp
    // and create annotation mark if it is dynamic size.
    auto tmpAlloc = createTmpBufferOrTensorWithTargetType(
        rewriter, op.getLoc(), src, rewriter.getIntegerType(8));

    // step 2: cast i8 to i1
    rewriter.setInsertionPointAfter(op);
    hivm::RoundMode rounding = mlir::utils::selectRoundMode<hivm::RoundMode>(
        IntegerType::get(op.getContext(), 8),
        IntegerType::get(op.getContext(), 1));
    auto roundingAttr = rewriter.getAttr<hivm::RoundModeAttr>(rounding);
    rewriter.create<hivm::VCastOp>(op.getLoc(), TypeRange(op.getODSResults(0)),
                                   tmpAlloc, op.getDst(), roundingAttr,
                                   hivm::TypeFnAttr{});

    // step 3: VCmpOp output memref i1 to i8
    rewriter.modifyOpInPlace(
        op, [&]() { op.getDpsInitsMutable()[0].assign(tmpAlloc); });
    return success();
  }
};

template <typename ExtOp>
struct DecomposeI32ScalarExtOp : public OpRewritePattern<ExtOp> {
  using OpRewritePattern<ExtOp>::OpRewritePattern;

  Value createExtOp(PatternRewriter &rewriter, Location loc, Value value,
                    bool isUnsigned) const {
    return isUnsigned
               ? rewriter
                     .create<arith::ExtUIOp>(loc, rewriter.getI64Type(), value)
                     .getResult()
               : rewriter
                     .create<arith::ExtSIOp>(loc, rewriter.getI64Type(), value)
                     .getResult();
  }

  Value createShROp(PatternRewriter &rewriter, Location loc, Value value,
                    Value shift, bool isUnsigned) const {
    return isUnsigned
               ? rewriter.create<arith::ShRUIOp>(loc, value, shift).getResult()
               : rewriter.create<arith::ShRSIOp>(loc, value, shift).getResult();
  }

  LogicalResult matchAndRewrite(ExtOp op,
                                PatternRewriter &rewriter) const final {
    // The type of operand is i32(scalar)
    Value oper = op->getOperand(0);
    if (!oper.getType().isInteger(32)) {
      return failure();
    }

    if constexpr (std::is_same<arith::MulSIExtendedOp, ExtOp>::value ||
                  std::is_same<arith::MulUIExtendedOp, ExtOp>::value) {
      constexpr bool isUnsigned =
          std::is_same<arith::MulUIExtendedOp, ExtOp>::value;
      auto lhsExtOp =
          createExtOp(rewriter, op.getLoc(), op.getLhs(), isUnsigned);
      auto rhsExtOp =
          createExtOp(rewriter, op.getLoc(), op.getRhs(), isUnsigned);
      auto mulI64Res =
          rewriter.create<arith::MulIOp>(op.getLoc(), lhsExtOp, rhsExtOp);
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
      auto constThirtyTwo = rewriter.create<arith::ConstantIntOp>(
          op.getLoc(), 32, rewriter.getI64Type());
#else
      auto constThirtyTwo = rewriter.create<arith::ConstantIntOp>(
          op.getLoc(), rewriter.getI64Type(), 32);
#endif
      auto shLIOp = rewriter.create<arith::ShLIOp>(op.getLoc(), mulI64Res,
                                                   constThirtyTwo);
      auto shROpForLow = createShROp(rewriter, op.getLoc(), shLIOp.getResult(),
                                     constThirtyTwo, isUnsigned);
      auto resLow32Bits =
          rewriter
              .create<arith::TruncIOp>(op.getLoc(), rewriter.getI32Type(),
                                       shROpForLow)
              .getResult();
      auto shROpForHigh = createShROp(rewriter, op.getLoc(), mulI64Res,
                                      constThirtyTwo, isUnsigned);
      auto resHigh32Bits =
          rewriter
              .create<arith::TruncIOp>(op.getLoc(), rewriter.getI32Type(),
                                       shROpForHigh)
              .getResult();
      rewriter.replaceOp(op, {resLow32Bits, resHigh32Bits});
    }
    return success();
  }
};

// ===----------------------------------------------------------------------===//
// VReduceOp Any Lowering
// ===----------------------------------------------------------------------===//

struct VReduceAnyLowering : public OpRewritePattern<hivm::VReduceOp> {
  using OpRewritePattern<hivm::VReduceOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::VReduceOp op,
                                PatternRewriter &rewriter) const override {
    auto reduceOpArith = op.getArithAttr();
    auto reduceOpAttr = reduceOpArith.getReduceOp();
    if (reduceOpAttr != hivm::ReduceOperation::any) {
      return failure();
    }

    // step 1: cast i1 to f16
    hivm::RoundMode rounding = hivm::RoundMode::RINT;
    auto roundingAttr = rewriter.getAttr<hivm::RoundModeAttr>(rounding);

    auto tmpVCastI1ToF16Op =
        castTo(rewriter, op.getLoc(), op.getSrc(), roundingAttr,
               Float16Type::get(op.getContext()));

    // step 2: reduce_max -> 0/1 (fp16)
    auto reduceMaxOpAttr =
        hivm::ReduceOpAttr::get(op.getContext(), hivm::ReduceOperation::max);
    Value reduceMaxInit = createTmpBufferOrTensorWithTargetType(
        rewriter, op.getLoc(), op.getDstValue(),
        Float16Type::get(op.getContext()));

    auto reduceMaxInitType = reduceMaxInit.getType();
    TypeRange resTypeRange = op.hasPureTensorSemantics()
                                 ? TypeRange(reduceMaxInitType)
                                 : TypeRange();
    auto tmpVCastI1ToF16OpSrc = op.hasPureTensorSemantics()
                                    ? tmpVCastI1ToF16Op->getResult(0)
                                    : tmpVCastI1ToF16Op.getSingleDst();

    auto tmpReduceMaxOp = rewriter.create<hivm::VReduceOp>(
        op.getLoc(), resTypeRange, tmpVCastI1ToF16OpSrc,
        ValueRange{reduceMaxInit}, reduceMaxOpAttr, op.getReduceDimsAttr());

    // step 3: cast f16 to i1
    // TODO: after add f16 to i1 hivm decompose, rewrite here to cast to i1
    // directly

    auto tmpVCastF16ToI8OpSrc = op.hasPureTensorSemantics()
                                    ? tmpReduceMaxOp->getResult(0)
                                    : tmpReduceMaxOp.getDstValue();

    auto tmpVCastF16ToI8Op =
        castTo(rewriter, op.getLoc(), tmpVCastF16ToI8OpSrc, roundingAttr,
               IntegerType::get(op.getContext(), 8));

    auto tmpVCastI8ToI1Opsrc = op.hasPureTensorSemantics()
                                   ? tmpVCastF16ToI8Op->getResult(0)
                                   : tmpVCastF16ToI8Op.getSingleDst();

    TypeRange dstTypeRange = op.hasPureTensorSemantics()
                                 ? TypeRange(op.getODSResults(0))
                                 : TypeRange();

    auto tmpVCastI8ToI1Op = rewriter.create<hivm::VCastOp>(
        op.getLoc(), dstTypeRange, tmpVCastI8ToI1Opsrc, op.getDst(),
        roundingAttr, hivm::TypeFnAttr{});

    rewriter.replaceOp(op, tmpVCastI8ToI1Op);
    return success();
  }
};

// ===----------------------------------------------------------------------===//
// VReduceOp ALL Lowering
// ===----------------------------------------------------------------------===//

struct VReduceAllLowering : public OpRewritePattern<hivm::VReduceOp> {
  using OpRewritePattern<hivm::VReduceOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::VReduceOp op,
                                PatternRewriter &rewriter) const override {
    auto reduceOpArith = op.getArithAttr();
    auto reduceOpAttr = reduceOpArith.getReduceOp();
    if (reduceOpAttr != hivm::ReduceOperation::all) {
      return failure();
    }

    // step 1: cast i1 to f16
    hivm::RoundMode rounding = hivm::RoundMode::RINT;
    auto roundingAttr = rewriter.getAttr<hivm::RoundModeAttr>(rounding);

    auto tmpVCastI1ToF16Op =
        castTo(rewriter, op.getLoc(), op.getSrc(), roundingAttr,
               Float16Type::get(op.getContext()));

    // step 2: reduce_min -> 0/1 (fp16)
    auto reduceMinOpAttr =
        hivm::ReduceOpAttr::get(op.getContext(), hivm::ReduceOperation::min);
    Value reduceMinInit = createTmpBufferOrTensorWithTargetType(
        rewriter, op.getLoc(), op.getDstValue(),
        Float16Type::get(op.getContext()));

    auto reduceMinInitType = reduceMinInit.getType();
    TypeRange resTypeRange = op.hasPureTensorSemantics()
                                 ? TypeRange(reduceMinInitType)
                                 : TypeRange();
    auto tmpVCastI1ToF16OpSrc = op.hasPureTensorSemantics()
                                    ? tmpVCastI1ToF16Op->getResult(0)
                                    : tmpVCastI1ToF16Op.getSingleDst();

    auto tmpReduceMinOp = rewriter.create<hivm::VReduceOp>(
        op.getLoc(), resTypeRange, tmpVCastI1ToF16OpSrc,
        ValueRange{reduceMinInit}, reduceMinOpAttr, op.getReduceDimsAttr());

    // step 3: cast f16 to i1
    // TODO: after add f16 to i1 hivm decompose, rewrite here to cast to i1
    // directly

    auto tmpVCastF16ToI8OpSrc = op.hasPureTensorSemantics()
                                    ? tmpReduceMinOp->getResult(0)
                                    : tmpReduceMinOp.getDstValue();

    auto tmpVCastF16ToI8Op =
        castTo(rewriter, op.getLoc(), tmpVCastF16ToI8OpSrc, roundingAttr,
               IntegerType::get(op.getContext(), 8));

    auto tmpVCastI8ToI1Opsrc = op.hasPureTensorSemantics()
                                   ? tmpVCastF16ToI8Op->getResult(0)
                                   : tmpVCastF16ToI8Op.getSingleDst();

    TypeRange dstTypeRange = op.hasPureTensorSemantics()
                                 ? TypeRange(op.getODSResults(0))
                                 : TypeRange();

    auto tmpVCastI8ToI1Op = rewriter.create<hivm::VCastOp>(
        op.getLoc(), dstTypeRange, tmpVCastI8ToI1Opsrc, op.getDst(),
        roundingAttr, hivm::TypeFnAttr{});

    rewriter.replaceOp(op, tmpVCastI8ToI1Op);
    return success();
  }
};

// ===----------------------------------------------------------------------===//
// VReduceInitInitializing
// ===----------------------------------------------------------------------===//

struct VReduceInitInitializing : public OpRewritePattern<hivm::VReduceOp> {
  using OpRewritePattern<hivm::VReduceOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::VReduceOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics()) {
      return failure();
    }

    if (!op.shouldLowerToScalarLoops()) {
      return failure();
    }

    static constexpr llvm::StringLiteral kAlreadyInitalizeInit =
        "already_initialize_init";
    if (op->hasAttr(kAlreadyInitalizeInit)) {
      return failure();
    }

    auto mod = op->getParentOfType<ModuleOp>();
    if (hacc::utils::isRegBasedArch(mod)) {
      // On reg-based the template-library lowering passes the reduce init value
      // as a scalar argument to the library function, so a vbrc-based buffer
      // fill is unnecessary. Set the already_initialize_init flag to signal
      // downstream passes that initialization has been handled.
      op->setAttr(kAlreadyInitalizeInit, rewriter.getUnitAttr());
      return success();
    }

    // initialize reduce init operand
    auto dstType = getElementTypeOrSelf(op.getDstValue().getType());
    TypedAttr initScalr;
    if (dstType.isInteger()) {
      initScalr = dyn_cast<IntegerAttr>(op.getInit());
    } else {
      initScalr = dyn_cast<FloatAttr>(op.getInit());
    }

    if (initScalr) {
      brcScalar(rewriter, op.getLoc(), initScalr, op.getDpsInits()[0]);
    }

    rewriter.modifyOpInPlace(op, [&]() {
      op->setAttr(kAlreadyInitalizeInit, UnitAttr::get(op->getContext()));
    });

    return success();
  }
};

// TODO : add platform information
static bool isHWSupportedAbs(hivm::VAbsOp op) {
  Value src = op.getSrc()[0];
  Type elemType = getElementTypeOrSelf(src.getType());
  return elemType.isInteger(16) || elemType.isInteger(32);
}

struct VAbsIntegerLowering : public OpRewritePattern<hivm::VAbsOp> {
  using OpRewritePattern<hivm::VAbsOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::VAbsOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics()) {
      return failure();
    }

    if (!isHWSupportedAbs(op)) {
      return failure();
    }

    Value src = op.getSrc()[0];
    Value dst = op.getDst()[0];
    if (!isa<MemRefType>(dst.getType())) {
      return failure();
    }

    // decompose abs to: vmax(vadd(vnot(src), one), src)
    Type elemType = getElementTypeOrSelf(src.getType());
#ifndef BSPUB_DAVINCI_BISHENGIR_A5
    auto one = rewriter.create<arith::ConstantIntOp>(op.getLoc(), 1, elemType);
#else
    auto one = rewriter.create<arith::ConstantIntOp>(op.getLoc(), elemType, 1);
#endif
    auto vnotInit = createTmpBufferOrTensorWithTargetType(
        rewriter, op->getLoc(), src, elemType);

    auto vnot = rewriter.create<hivm::VNotOp>(op->getLoc(),
                                              /*result=*/TypeRange{},
                                              /*src=*/ValueRange({src}),
                                              /*dst=*/ValueRange({vnotInit}));
    auto vaddInit = createTmpBufferOrTensorWithTargetType(
        rewriter, op->getLoc(), src, elemType);
    auto vadd = rewriter.create<hivm::VAddOp>(
        op->getLoc(), /*result=*/TypeRange{},
        /*src=*/ValueRange{vnot.getDst()[0], one->getResult(0)},
        /*dst=*/ValueRange{vaddInit});
    auto vmax =
        rewriter.create<hivm::VMaxOp>(op->getLoc(), /*result=*/TypeRange{},
                                      /*src=*/ValueRange{src, vadd.getDst()[0]},
                                      /*dst=*/ValueRange{dst});
    rewriter.replaceOp(op, vmax);
    return success();
  }
};

static bool operationOnScalar(Operation *op) {
  return llvm::all_of(op->getOperandTypes(), [](Type type) {
    return type.isSignlessIntOrIndexOrFloat();
  });
}

template <typename CastOp>
struct DecomposeCastScalarToVecOp : public OpRewritePattern<CastOp> {
  using OpRewritePattern<CastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(CastOp op,
                                PatternRewriter &rewriter) const override {
    if (!operationOnScalar(op)) {
      return failure();
    }

    // create tensor (shape is 1), and store scalar into the tensor
    Value scalarSrc = op.getOperand();
    const Type srcType = scalarSrc.getType();
    const Type dstType = op.getType();
    if (isHWSupportedCast(srcType, dstType)) {
      return failure();
    }

    auto loc = op.getLoc();
    Value src = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(ArrayRef<int64_t>{1}, srcType));
    createSinglePointStore(rewriter, loc, scalarSrc, src);

    // cast src tensor to target tensor
    auto resType = op.getType();
    Value castInit = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(ArrayRef<int64_t>{1}, resType));
    hivm::VCastOp castOp;

    // TODO: only do scalar to vec and put hivm cast vec op decomposition into
    // createHIVMAggregatedDecomposeOpPass pass.
    if ((srcType.isInteger(32) || srcType.isInteger(64)) && dstType.isBF16()) {
      auto roundingAttr =
          rewriter.getAttr<hivm::RoundModeAttr>(hivm::RoundMode::RINT);
      castOp = castTo(rewriter, loc, src, roundingAttr, rewriter.getF32Type());
      castOp = castTo(rewriter, loc, castOp.getSingleDst(), roundingAttr,
                      getElementTypeOrSelf(resType));
    } else {
      auto roundingAttr =
          rewriter.getAttr<hivm::RoundModeAttr>(hivm::RoundMode::RINT);
      castOp = castTo(rewriter, loc, src, roundingAttr,
                      getElementTypeOrSelf(resType));
    }

    // load target tensor to scalar
    auto loadOp = createSinglePointLoad(rewriter, loc, castOp.getSingleDst());
    rewriter.replaceOp(op, loadOp);
    return success();
  }

private:
  bool isHWSupportedCast(Type srcType, Type dstType) const {
    if ((srcType.isInteger(32) && dstType.isF32()) ||
        (srcType.isF32() && dstType.isInteger(32)) ||
        (srcType.isF16() && dstType.isF32()) ||
        (srcType.isF32() && dstType.isF16())) {
      return true;
    }

    // decompose to vector when dstType or srcType is BF16
    return !dstType.isBF16() && !srcType.isBF16();
  }
};

template <>
struct DecomposeCastScalarToVecOp<arith::TruncFOp>
    : public OpRewritePattern<arith::TruncFOp> {
  using OpRewritePattern<arith::TruncFOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::TruncFOp op,
                                PatternRewriter &rewriter) const override {
    if (!operationOnScalar(op)) {
      return failure();
    }

    // create tensor (shape is 1), and store scalar into the tensor
    Value scalarSrc = op.getOperand();
    const Type srcElemType = getElementTypeOrSelf(scalarSrc.getType());
    const Type dstElemType = getElementTypeOrSelf(op.getType());
    // bf16 has no scalar truncation instruction, and f64 has no scalar
    // conversion at all.
    const bool isBf16Cast =
        isa<BFloat16Type>(srcElemType) || isa<BFloat16Type>(dstElemType);
    const bool isF64Cast = srcElemType.isF64() && dstElemType.isF32();
    if (!isBf16Cast && !isF64Cast) {
      return failure();
    }
    auto loc = op.getLoc();
    Value src = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(ArrayRef<int64_t>{1}, scalarSrc.getType()));
    createSinglePointStore(rewriter, loc, scalarSrc, src);

    // cast src tensor to target tensor
    auto resType = op.getType();
    auto roundingAttr =
        rewriter.getAttr<hivm::RoundModeAttr>(hivm::RoundMode::RINT);
    hivm::VCastOp castOp =
        castTo(rewriter, loc, src, roundingAttr, getElementTypeOrSelf(resType));

    // load target tensor to scalar
    auto loadOp = createSinglePointLoad(rewriter, loc, castOp.getSingleDst());
    rewriter.replaceOp(op, loadOp);
    return success();
  }
};

template <typename SCALAROP, typename VECOP>
struct DecomposeScalarOpToVecOp : public OpRewritePattern<SCALAROP> {
  using OpRewritePattern<SCALAROP>::OpRewritePattern;
  LogicalResult matchAndRewrite(SCALAROP op,
                                PatternRewriter &rewriter) const override {
    if (!operationOnScalar(op)) {
      return failure();
    }

    // create tensor (shape is 1), and store scalar into the tensor
    Value scalarSrc = op.getOperand();
    auto loc = op.getLoc();
    Value src = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(ArrayRef<int64_t>{1}, scalarSrc.getType()));
    createSinglePointStore(rewriter, loc, scalarSrc, src);

    // create vector op
    Value dst = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(ArrayRef<int64_t>{1}, op.getType()));
    auto vecOp = rewriter.create<VECOP>(op->getLoc(),
                                        /*result=*/TypeRange{},
                                        /*src=*/ValueRange({src}),
                                        /*dst=*/ValueRange({dst}));

    // load target tensor to scalar
    auto loadOp = createSinglePointLoad(rewriter, loc, vecOp.getDst()[0]);
    rewriter.replaceOp(op, loadOp);
    return success();
  }
};

struct DecomposeVSubScalarOp : public OpRewritePattern<hivm::VSubOp> {
  using OpRewritePattern<hivm::VSubOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::VSubOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics())
      return failure();

    Value scalarSrc = op.getSrc()[1];
    Type scalarType = scalarSrc.getType();
    if (!scalarType.isIntOrFloat())
      return failure();

    Location loc = op.getLoc();
    auto moduleOp = op->getParentOfType<ModuleOp>();
    bool strictFloatZero = moduleOp && hacc::utils::isAscend950(moduleOp);
    auto zeroAttr = rewriter.getZeroAttr(scalarType);
    auto newSrc =
        llvm::TypeSwitch<Type, Value>(scalarType)
            .Case([&](IntegerType) {
              Value zero = rewriter.create<arith::ConstantOp>(loc, zeroAttr);
              return rewriter.create<arith::SubIOp>(loc, zero, scalarSrc);
            })
            .Case([&](FloatType) -> Value {
              if (strictFloatZero) {
                // Negation is exact for every input and keeps the sign of
                // zero, while `0.0 - s` maps -0.0 to +0.0 and changes the
                // result for a -0.0 operand.
                return rewriter.create<arith::NegFOp>(loc, scalarSrc);
              }
              Value zero = rewriter.create<arith::ConstantOp>(loc, zeroAttr);
              return rewriter.create<arith::SubFOp>(loc, zero, scalarSrc);
            })
            .Default([](Type) {
              llvm::report_fatal_error("Unsupported type!");
              return Value{};
            });

    auto vadd = rewriter.create<hivm::VAddOp>(
        loc, /*result=*/TypeRange{},
        /*src=*/ValueRange{op.getSrc()[0], newSrc},
        /*dst=*/ValueRange{op.getDst()[0]});
    rewriter.replaceOp(op, vadd);
    return success();
  }
};

class DecomposeVDeinterleaveOp
    : public OpRewritePattern<hivm::VDeinterleaveOp> {
  using OpRewritePattern<hivm::VDeinterleaveOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::VDeinterleaveOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics()) {
      return failure();
    }

    if (op.getIndexMode() != DeinterleaveMode::ALL_CHANNELS)
      return failure();

    auto dst = op.getDst();
    int64_t channelNum = op.getDeInterLeaveChannelNum();
    assert(dst.size() == static_cast<size_t>(channelNum));

    for (int i = 0; i < channelNum; ++i) {
      Value curDst = dst[i];
      rewriter.create<hivm::VDeinterleaveOp>(
          op.getLoc(), TypeRange{}, op.getSrc(), curDst, channelNum,
          symbolizeDeinterleaveMode(i).value());
    }

    rewriter.eraseOp(op);
    return success();
  }
};

/// Software atomics only need mutual exclusion. Ordered token-ring locks stall
/// independent updates, so A3 and A5 both use the unordered lock.
static SyncBlockLockOp createAtomicSyncBlockLock(PatternRewriter &rewriter,
                                                 Location loc, Value lockVar) {
  return createSyncBlockLock(rewriter, loc, lockVar,
                             SyncBlockLockOrdering::Unordered);
}

static SyncBlockUnlockOp createAtomicSyncBlockUnlock(PatternRewriter &rewriter,
                                                     Location loc,
                                                     Value lockVar) {
  return createSyncBlockUnlock(rewriter, loc, lockVar,
                               SyncBlockLockOrdering::Unordered);
}

class AtomicStoreOpLowering : public OpRewritePattern<hivm::StoreOp> {
  using OpRewritePattern<hivm::StoreOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::StoreOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto elemType = getElementTypeOrSelf(op.getDstOperandType());
    auto atomicKind = op.getAtomicKind();
    if (op.isAtomic()) {
      if (elemType.isInteger(64))
        return decomposeEltwiseAtomic(op, rewriter, loc);
      if (*atomicKind == hivm::AtomicKind::UMAX ||
          *atomicKind == hivm::AtomicKind::UMIN) {
        assert(elemType.getIntOrFloatBitWidth() == 8);
        return decomposeEltwiseAtomic(op, rewriter, loc, /*isUnsigned=*/true);
      }
      if ((*atomicKind == hivm::AtomicKind::ADD ||
           *atomicKind == hivm::AtomicKind::MAX ||
           *atomicKind == hivm::AtomicKind::MIN) &&
          isAtomicOpHaveReturnedValue(op)) {
        return addSyncForReturnedValue(op, rewriter, loc);
      }
    }
    if (!op.isSWAtomic()) {
      return failure();
    }
    switch (atomicKind.value()) {
    case hivm::AtomicKind::AND:
    case hivm::AtomicKind::OR:
    case hivm::AtomicKind::XOR:
      return decomposeEltwiseAtomic(op, rewriter, loc);
    default:
      return failure();
    }
  }

private:
  /// Find the load operation used to save the returned value before atomic
  /// operation being calculated e.g. hivm.hir.load ins(%reinterpret_cast)
  /// outs(%alloc) hivm.hir.store ins(%cast) outs(%reinterpret_cast)
  ///
  /// The load operation whose outs operand is same as store's ins operand is
  /// required
  Operation *findReturnedValueLoadOp(hivm::StoreOp storeOp,
                                     Value targetValue) const {
    if (!targetValue)
      return nullptr;

    Operation *op = storeOp->getPrevNode();
    while (op) {
      if (auto loadOp = dyn_cast<hivm::LoadOp>(op)) {
        if (loadOp->getOperand(0) == targetValue) {
          return loadOp;
        }
      }
      op = op->getPrevNode();
    }

    return nullptr;
  }

  bool isAtomicOpHaveReturnedValue(hivm::StoreOp storeOp) const {
    Operation *returnedValueLoadOp =
        findReturnedValueLoadOp(storeOp, storeOp.getDst());
    if (auto LoadOp = dyn_cast_or_null<hivm::LoadOp>(returnedValueLoadOp)) {
      auto dst = LoadOp.getDst();
      // If the dst of loadOp just be used for this loadop, the returned value
      // dead code.
      return llvm::range_size(dst.getUsers()) > 1;
    }
    return false;
  }

  LogicalResult addSyncForReturnedValue(hivm::StoreOp op,
                                        PatternRewriter &rewriter,
                                        Location loc) const {
    static constexpr llvm::StringLiteral kAlreadySync = "already_sync";
    if (op->hasAttr(kAlreadySync)) {
      return failure();
    }
    Operation *returnedValueLoadOp = findReturnedValueLoadOp(op, op.getDst());
    PatternRewriter::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(returnedValueLoadOp);
    auto lockVar = createSyncBlockLockVar(rewriter, op->getLoc());
    createAtomicSyncBlockLock(rewriter, loc, lockVar);
    rewriter.setInsertionPointAfter(op);
    createAtomicSyncBlockUnlock(rewriter, loc, lockVar);
    op->setAttr(kAlreadySync, UnitAttr::get(op->getContext()));
    return success();
  }

  /// implement atomic by software way
  /// e.g.store ins(% res_ub) outs(% res_gm) with atomic XOR is converted to
  /// % lock_var = create_sync_lock()
  /// sync_block_lock(% lock_var)
  ///
  /// % tmp0_ub = load % res_gm % tmp0_ub =
  /// % tmp0_ub xor % res_ub
  /// store ins(% tmp0_ub) outs(% res_gm)
  ///
  /// sync_block_unlock(% lock_var)
  LogicalResult decomposeEltwiseAtomic(hivm::StoreOp op,
                                       PatternRewriter &rewriter, Location loc,
                                       bool isUnsigned = false) const {
    // An earlier pass already locked the returned GM snapshot together with
    // this update. Do not open a second lock on the same variable.
    bool alreadySync = op->hasAttr("already_sync");
    Value lockVar;
    if (!alreadySync) {
      lockVar = createSyncBlockLockVar(rewriter, op->getLoc());
      createAtomicSyncBlockLock(rewriter, loc, lockVar);
    }

    // 2. create tmp memref alloc and load dst to tmp
    auto src = op.getSrc();
    auto tmpUB = createTmpBufferOrTensorWithTargetType(rewriter, loc, src);

    auto dst = op.getDst();
    rewriter.create<hivm::LoadOp>(loc, TypeRange{}, dst, tmpUB);

    if (isUnsigned) {
      hivm::RoundMode rounding = mlir::utils::selectRoundMode<hivm::RoundMode>(
          getElementTypeOrSelf(dst), rewriter.getF16Type());
      auto roundingAttr = rewriter.getAttr<hivm::RoundModeAttr>(rounding);
      hivm::TypeFn typeFn = hivm::TypeFn::cast_unsigned;
      auto typeFnAttr = rewriter.getAttr<hivm::TypeFnAttr>(typeFn);
      src = castTo(rewriter, src.getLoc(), src, roundingAttr,
                   rewriter.getF16Type(), typeFnAttr)
                .getSingleDst();
      tmpUB = castTo(rewriter, src.getLoc(), tmpUB, roundingAttr,
                     rewriter.getF16Type(), typeFnAttr)
                  .getSingleDst();
    }

    // 3. do eltwise vv between src and tmp(and/or/xor)
    auto resUB = createTmpBufferOrTensorWithTargetType(rewriter, loc, src);
    auto eltwiseOp = createEltwiseOpByAtomicKind(
        rewriter, loc, TypeRange{}, ValueRange{src, tmpUB}, ValueRange{resUB},
        op.getAtomicKind().value());
    if (!eltwiseOp.has_value()) {
      return op.emitError("not support block-sync atomic kind!!");
    }

    if (isUnsigned) {
      hivm::RoundMode rounding = mlir::utils::selectRoundMode<hivm::RoundMode>(
          rewriter.getF16Type(), getElementTypeOrSelf(dst));
      auto roundingAttr = rewriter.getAttr<hivm::RoundModeAttr>(rounding);
      hivm::TypeFn typeFn = hivm::TypeFn::cast_unsigned;
      auto typeFnAttr = rewriter.getAttr<hivm::TypeFnAttr>(typeFn);
      resUB = castTo(rewriter, src.getLoc(), resUB, roundingAttr,
                     getElementTypeOrSelf(dst), typeFnAttr)
                  .getSingleDst();
    }

    // 4. store tmp to dst
    rewriter.create<hivm::StoreOp>(loc, TypeRange{}, resUB, dst);

    if (!alreadySync)
      createAtomicSyncBlockUnlock(rewriter, loc, lockVar);

    rewriter.eraseOp(op);
    return success();
  }
};

class AtomicRMWOpLowering : public OpRewritePattern<hivm::AtomicRMWOp> {
  using OpRewritePattern<hivm::AtomicRMWOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::AtomicRMWOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    // If RMW don't have return args -> replace it to store
    if (op.getNumResults() == 0) {
      // convert hivm::AtomicRMWOp to hivm::StoreOp
      Value src = op.getSrc();
      Value dst = op.getDst();

      auto newStoreOp =
          rewriter.create<hivm::StoreOp>(loc, TypeRange(), src, dst);

      // Add atomic attr to hivm.store
      auto hsAtomicKind = op.getAtomicKind();
      newStoreOp.setAtomicKind(hsAtomicKind);
      if (op->hasAttr("already_sync"))
        newStoreOp->setAttr("already_sync", rewriter.getUnitAttr());

      rewriter.replaceOp(op, newStoreOp);
      return success();
    }
    // If RMW has return value we should always use software lock

    return decomposeEltwiseAtomic(op, rewriter, loc);
  }

private:
  bool shouldCastOperation(hivm::AtomicRMWOp op) const {
    switch (op.getAtomicKind()) {
    case hivm::AtomicKind::ADD:
    case hivm::AtomicKind::MIN:
    case hivm::AtomicKind::MAX:
      return true;
    default:
      return false;
    }
  }

  Value processCastTo(PatternRewriter &rewriter, Location loc, Value val,
                      Type initType) const {
    if (initType.isInteger(8)) {
      auto roundingAttr =
          rewriter.getAttr<hivm::RoundModeAttr>(hivm::RoundMode::RINT);

      val = castTo(rewriter, loc, val, roundingAttr, rewriter.getF16Type())
                .getSingleDst();
      val = castTo(rewriter, loc, val, roundingAttr, rewriter.getF32Type())
                .getSingleDst();
    } else if (initType.isBF16()) {
      auto roundingAttr =
          rewriter.getAttr<hivm::RoundModeAttr>(hivm::RoundMode::RINT);

      val = castTo(rewriter, loc, val, roundingAttr, rewriter.getF32Type())
                .getSingleDst();
    }

    return val;
  }

  Value processCastFrom(PatternRewriter &rewriter, Location loc, Value val,
                        Type initType) const {
    if (initType.isInteger(8)) {
      auto truncAttr =
          rewriter.getAttr<hivm::RoundModeAttr>(hivm::RoundMode::TRUNC);
      val = castTo(rewriter, loc, val, truncAttr, rewriter.getI32Type())
                .getSingleDst();

      auto truncOverflowAttr = rewriter.getAttr<hivm::RoundModeAttr>(
          hivm::RoundMode::TRUNCWITHOVERFLOW);
      val = castTo(rewriter, loc, val, truncOverflowAttr, rewriter.getI8Type())
                .getSingleDst();
    } else if (initType.isBF16()) {
      auto roundingAttr =
          rewriter.getAttr<hivm::RoundModeAttr>(hivm::RoundMode::RINT);

      val = castTo(rewriter, loc, val, roundingAttr, rewriter.getBF16Type())
                .getSingleDst();
    }

    return val;
  }

  LogicalResult decomposeEltwiseAtomic(hivm::AtomicRMWOp op,
                                       PatternRewriter &rewriter,
                                       Location loc) const {
    bool alreadySync = op->hasAttr("already_sync");
    Value lockVar;
    if (!alreadySync) {
      lockVar = createSyncBlockLockVar(rewriter, op->getLoc());
      createAtomicSyncBlockLock(rewriter, loc, lockVar);
    }

    // 2. create tmp memref alloc and load dst to tmp
    auto src = op.getSrc();
    auto tmpUB = createTmpBufferOrTensorWithTargetType(rewriter, loc,
                                                       op.getResults()[0]);
    rewriter.replaceAllUsesWith(op.getResults()[0], tmpUB);

    auto dst = op.getDst();
    rewriter.create<hivm::LoadOp>(loc, TypeRange{}, dst, tmpUB);

    auto elementType = getElementTypeOrSelf(src);
    bool shouldCast = shouldCastOperation(op);
    if (shouldCast) {
      src = processCastTo(rewriter, op.getLoc(), src, elementType);
      tmpUB = processCastTo(rewriter, op.getLoc(), tmpUB, elementType);
    }

    // 3. do eltwise vv between src and tmp(and/or/xor)
    auto resUB = createTmpBufferOrTensorWithTargetType(rewriter, loc, src);
    auto eltwiseOp = createEltwiseOpByAtomicKind(
        rewriter, loc, TypeRange{}, ValueRange{src, tmpUB}, ValueRange{resUB},
        op.getAtomicKind());
    if (!eltwiseOp.has_value()) {
      return op.emitError("not support block-sync atomic kind!!");
    }

    if (shouldCast) {
      resUB = processCastFrom(rewriter, loc, resUB, elementType);
    }

    // 4. store tmp to dst
    rewriter.create<hivm::StoreOp>(loc, TypeRange{}, resUB, dst);

    if (!alreadySync)
      createAtomicSyncBlockUnlock(rewriter, loc, lockVar);

    rewriter.eraseOp(op);

    return success();
  }
};

/// implement atomic cas in software way
/// e.g. hivm.hir.atomic_cas ins(%src0_ub, src1_ub) outs(%dst_gm) is converted
/// to
/// 1. %lock_var = create_sync_lock()
/// 2. sync_block_lock(%lock_var)
/// 3. %tmp0_ub = load(%dst_gm)
/// 4. %cond = vcmp(tmp0_ub, src0_ub)
/// 5. %tmp0_ub = vsel(%cond, src1_ub, tmp0_ub)
/// 6. %dst_gm = store(%tmp0_ub)
/// 7. sync_block_unlock(%lock_var)
class AtomicCasOpLowering : public OpRewritePattern<hivm::AtomicCasOp> {
  using OpRewritePattern<hivm::AtomicCasOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::AtomicCasOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto lockVar = createSyncBlockLockVar(rewriter, op->getLoc());

    // insert sync_block_lock
    createAtomicSyncBlockLock(rewriter, loc, lockVar);

    // step1: load old val in gm to ub
    // create memref.alloc op
    auto src0 = op.getSrc()[0];

    bool hasReturn = !op.getResults().empty();
    auto tmpUB = createTmpBufferOrTensorWithTargetType(
        rewriter, loc, hasReturn ? op.getResults()[0] : src0);

    auto dst = op.getDst();
    rewriter.create<hivm::LoadOp>(loc, TypeRange{}, dst, tmpUB);

    // step2: condition = vcmp(dst, expected_val)
    //        dst = vsel(condition, new_val, dst)
    // create condition alloc
    auto condUB = createTmpBufferOrTensorWithTargetType(rewriter, loc, src0,
                                                        rewriter.getI1Type());
    auto compareAttr =
        rewriter.getAttr<hivm::CompareModeAttr>(hivm::CompareMode::EQ);
    auto elemType = getElementTypeOrSelf(src0);
    auto src1 = op.getSrc()[1];
    hivm::RoundMode rounding = hivm::RoundMode::RINT;
    auto roundingAttr = rewriter.getAttr<hivm::RoundModeAttr>(rounding);
    if (elemType.isInteger(8)) {
      src0 = castTo(rewriter, src0.getLoc(), src0, roundingAttr,
                    rewriter.getF16Type())
                 .getSingleDst();
      src1 = castTo(rewriter, src1.getLoc(), src1, roundingAttr,
                    rewriter.getF16Type())
                 .getSingleDst();
      tmpUB = castTo(rewriter, tmpUB.getLoc(), tmpUB, roundingAttr,
                     rewriter.getF16Type())
                  .getSingleDst();
    } else if (elemType.isBF16()) {
      src0 = castTo(rewriter, src0.getLoc(), src0, roundingAttr,
                    rewriter.getF32Type())
                 .getSingleDst();
      src1 = castTo(rewriter, src1.getLoc(), src1, roundingAttr,
                    rewriter.getF32Type())
                 .getSingleDst();
      tmpUB = castTo(rewriter, tmpUB.getLoc(), tmpUB, roundingAttr,
                     rewriter.getF32Type())
                  .getSingleDst();
    }
    rewriter.create<hivm::VCmpOp>(op.getLoc(), TypeRange(),
                                  ValueRange({tmpUB, src0}), Value(condUB),
                                  compareAttr);

    auto resUB = createTmpBufferOrTensorWithTargetType(rewriter, loc, src0);
    rewriter.create<hivm::VSelOp>(op.getLoc(), TypeRange(),
                                  ValueRange({condUB, src1, tmpUB}),
                                  ValueRange({resUB}), Value());
    if (elemType.isInteger(8)) {
      resUB = castTo(rewriter, resUB.getLoc(), resUB, roundingAttr,
                     rewriter.getI8Type())
                  .getSingleDst();
    } else if (elemType.isBF16()) {
      resUB = castTo(rewriter, resUB.getLoc(), resUB, roundingAttr,
                     rewriter.getBF16Type())
                  .getSingleDst();
    }

    // step3: store res_ub to dst
    rewriter.create<hivm::StoreOp>(loc, TypeRange{}, resUB, dst);

    createAtomicSyncBlockUnlock(rewriter, loc, lockVar);
    if (hasReturn) {
      rewriter.replaceAllUsesWith(op.getResults()[0], tmpUB);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

/// implement atomic xchg in software way
/// e.g. hivm.hir.atomic_xchg ins(%src_ub) outs(%dst_gm) is converted to
/// 1. %lock_var = create_sync_lock()
/// 2. sync_block_lock(%lock_var)
/// 3. %tmp0_ub = load(%dst_gm)
/// 4. %dst_gm = store(%src_ub)
/// 5. %src_ub = copy(%tmp0_ub)
/// 7. sync_block_unlock(%lock_var)
class AtomicXchgOpLowering : public OpRewritePattern<hivm::AtomicXchgOp> {
  using OpRewritePattern<hivm::AtomicXchgOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(hivm::AtomicXchgOp op,
                                PatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto lockVar = createSyncBlockLockVar(rewriter, op->getLoc());
    createAtomicSyncBlockLock(rewriter, loc, lockVar);
    auto src = op.getSrc();
    auto dst = op.getDst();
    auto mask = op.getMask();

    // step1: load old val in dst gm to ub
    bool hasReturn = !op.getResults().empty();
    auto tmpUB_dst = createTmpBufferOrTensorWithTargetType(
        rewriter, loc, hasReturn ? op.getResults()[0] : src);
    rewriter.create<hivm::LoadOp>(loc, TypeRange{}, dst, tmpUB_dst);
    if (mask) {
      // step2: select according to the mask
      auto tmpUB_masked_dst =
          createTmpBufferOrTensorWithTargetType(rewriter, loc, src);
      rewriter.create<hivm::VSelOp>(loc, TypeRange{},
                                    ValueRange({mask, src, tmpUB_dst}),
                                    ValueRange({tmpUB_masked_dst}), Value());
      rewriter.create<hivm::VSelOp>(loc, TypeRange{},
                                    ValueRange({mask, tmpUB_dst, src}),
                                    ValueRange({src}), Value());
      // step3: copy/store the selected value
      rewriter.create<hivm::StoreOp>(loc, TypeRange{}, tmpUB_masked_dst, dst);
    } else {
      // step2: store new val to dst gm
      rewriter.create<hivm::StoreOp>(loc, TypeRange{}, src, dst);
      // step3: copy old val to src ub
      rewriter.create<hivm::CopyOp>(loc, TypeRange{}, tmpUB_dst, src);
    }

    createAtomicSyncBlockUnlock(rewriter, loc, lockVar);
    if (hasReturn) {
      rewriter.replaceAllUsesWith(op.getResults()[0], tmpUB_dst);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Conv3dL1 decompose to Conv2dL1 loop
//===----------------------------------------------------------------------===//

/// Decompose a normalized packed Conv3dL1 into Conv2dL1 + depth loop.
///
/// Why this pattern exists:
///   The hardware execution path directly supports Conv2d-style cube compute.
///   Conv3d is lowered by slicing kernel depth (wD) and accumulating multiple
///   Conv2d results along the depth window.
///
/// Required input contract (after NormalizeConvOps):
///   - input : [N, D, C1, H, W, C0]
///             D already includes materialized front/back depth padding when
///             padD > 0.
///   - weight: [wD, C1/groups, wH, wW, oC, C0]
///   - bias  : none. NormalizeConvOps decomposes Conv3d bias into a standalone
///             vector add before this memref-only decompose stage.
///   - init  : rank2 [oHWCeil, (N*oD*oC)Ceil], same aligned orientation as
///             Conv1d/Conv2d normalized output.
///
/// Mathematical equivalence sketch:
///   Let X be the depth-padded input produced by NormalizeConvOps and let
///   padding = [padD, padH, padW]. Since padD is already materialized in X,
///   decompose only forwards [padH, padW] as logical Conv2d padding.
///
///   Conv3d:
///     Y[n, oc, od, oh, ow] =
///       sum_{kd, ic, kh, kw}
///         X[n, od + kd, ic,
///           oh * strideH + kh - padH,
///           ow * strideW + kw - padW] *
///         W[kd, ic, kh, kw, oc]
///
///   Decomposed form:
///     for each n:
///       acc = init slice for batch n
///       for each kd in [0, wD):
///         input2d  = X[n, od + kd, :, :, :]
///         weight2d = W[kd, :, :, :, :]
///         init = original init_condition when kd == 0, otherwise false
///         Conv2dL1(input2d, weight2d, acc,
///                  padding = [padH, padW],
///                  stride = [strideH, strideW],
///                  dilation = [dilationH, dilationW],
///                  init_condition = init)
///
///   Each Conv2dL1 accumulates one kernel-depth slice into the same rank-2
///   accumulator. After all kd slices are processed, the accumulator is
///   mathematically equivalent to Conv3d without bias.
///
/// Core decomposition algorithm:
///   1. Validate packed structure, groups, shape consistency, and padding
///      preconditions. If padD > 0, NormalizeConvOps must have marked the op
///      with conv3dDepthPadded.
///   2. Use rank2 init directly as Conv2d accumulation buffer.
///   3. Slice one original batch at a time so accumulator offsets stay static.
///   4. Emit the first Conv2d for kd = 0 with the original init_condition.
///   5. Emit scf.for for kd in [1, wD), using init_condition=false.
///   6. Erase Conv3d op because Conv2d writes are already committed to init.
///
/// Notes:
///   - This decomposition is intentionally memref-only at this stage.
///   - The pattern intentionally does not match Conv3d with bias.
///   - D padding is consumed by NormalizeConvOps; H/W logical padding is
///     forwarded to Conv2dL1 as [padH, padW].
///   - D stride must be 1. H/W strides are forwarded to Conv2dL1 as
///     [strideH, strideW].
///   - D dilation must be 1. H/W dilations are forwarded to Conv2dL1 as
///     [dilationH, dilationW].
struct DecomposeConv3dOp : public OpRewritePattern<hivm::Conv3DL1Op> {
public:
  using OpRewritePattern<hivm::Conv3DL1Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(hivm::Conv3DL1Op op,
                                PatternRewriter &rewriter) const override {
    // This pass stage decompose Conv3d only after bufferization.
    if (!op.hasPureBufferSemantics()) {
      return failure();
    }
    if (op.getBias()) {
      return failure();
    }

    auto inputType = dyn_cast<MemRefType>(op.getInput().getType());
    auto weightType = dyn_cast<MemRefType>(op.getWeight().getType());
    auto initType = dyn_cast<MemRefType>(op.getInit().getType());
    if (!inputType || !weightType || !initType) {
      return failure();
    }
    if (!inputType.hasStaticShape() || !weightType.hasStaticShape() ||
        !initType.hasStaticShape()) {
      return failure();
    }
    // Structure-based gate:
    // only decompose packed Conv3d forms generated by normalize.
    // No dedicated "decompose marker" is required; rank/layout shape contract
    // is used as the source of truth.
    if (inputType.getRank() != 6 || weightType.getRank() != 6 ||
        initType.getRank() != 2) {
      return failure();
    }

    int64_t groups = op.getGroups();
    if (groups <= 0) {
      return failure();
    }

    const int64_t n = inputType.getDimSize(0);
    const int64_t iD = inputType.getDimSize(1);
    const int64_t c1 = inputType.getDimSize(2);
    const int64_t h = inputType.getDimSize(3);
    const int64_t w = inputType.getDimSize(4);
    const int64_t c0 = inputType.getDimSize(5);

    const int64_t wD = weightType.getDimSize(0);
    const int64_t c1PerGroup = weightType.getDimSize(1);
    const int64_t wH = weightType.getDimSize(2);
    const int64_t wW = weightType.getDimSize(3);
    const int64_t oC = weightType.getDimSize(4);
    const int64_t wC0 = weightType.getDimSize(5);

    if (wD <= 0 || c0 != wC0 || c1PerGroup * groups != c1) {
      return failure();
    }

    auto paddingFront = op.getPaddingFront();
    auto paddingBack = op.getPaddingBack();
    auto paddingT = op.getPaddingT();
    auto paddingB = op.getPaddingB();
    auto paddingL = op.getPaddingL();
    auto paddingR = op.getPaddingR();
    if (failed(paddingFront) || failed(paddingBack) || failed(paddingT) ||
        failed(paddingB) || failed(paddingL) || failed(paddingR)) {
      return failure();
    }
    if (*paddingFront < 0 || *paddingBack < 0 || *paddingT < 0 ||
        *paddingB < 0 || *paddingL < 0 || *paddingR < 0) {
      return failure();
    }
    const bool depthAlreadyPadded = op->hasAttr(conv3dDepthPadded);
    // Depth padding policy:
    // Normalize materializes D padding when front/back padding is nonzero, so
    // decompose expects that precondition via conv3dDepthPadded. H/W padding
    // remains logical and is forwarded to Conv2dL1.
    if ((*paddingFront > 0 || *paddingBack > 0) && !depthAlreadyPadded) {
      return failure();
    }

    auto strideD = op.getStrideD();
    auto strideH = op.getStrideH();
    auto strideW = op.getStrideW();
    if (failed(strideD) || failed(strideH) || failed(strideW) ||
        *strideD != 1 || *strideH <= 0 || *strideW <= 0) {
      return failure();
    }
    auto dilationD = op.getDilationD();
    auto dilationH = op.getDilationH();
    auto dilationW = op.getDilationW();
    if (failed(dilationD) || failed(dilationH) || failed(dilationW) ||
        *dilationD != 1 || *dilationH <= 0 || *dilationH > 255 ||
        *dilationW <= 0 || *dilationW > 255) {
      return failure();
    }
    const int64_t effectiveWH = *dilationH * (wH - 1) + 1;
    const int64_t effectiveWW = *dilationW * (wW - 1) + 1;
    if (iD < wD || h + *paddingT + *paddingB < effectiveWH ||
        w + *paddingL + *paddingR < effectiveWW) {
      return failure();
    }
    const int64_t expectedOD = iD - wD + 1;
    const int64_t expectedOH =
        (h + *paddingT + *paddingB - effectiveWH) / *strideH + 1;
    const int64_t expectedOW =
        (w + *paddingL + *paddingR - effectiveWW) / *strideW + 1;

    const int64_t oD = expectedOD;
    const int64_t fusedND = n * expectedOD;
    const int64_t oHW = expectedOH * expectedOW;
    const int64_t oHWCeil = llvm::divideCeil(oHW, utils::FRACTAL_BLOCK_NUM) *
                            utils::FRACTAL_BLOCK_NUM;
    const int64_t oCPerGroup = oC / groups;
    const int64_t oCPerGroupCeil =
        llvm::divideCeil(oCPerGroup, utils::FRACTAL_BLOCK_NUM) *
        utils::FRACTAL_BLOCK_NUM;
    const int64_t oCCeil = oCPerGroupCeil * groups;
    const int64_t fusedOCCeil = fusedND * oCCeil;
    if (initType.getDimSize(0) != oHWCeil ||
        initType.getDimSize(1) != fusedOCCeil) {
      return failure();
    }
    Location loc = op.getLoc();
    bool hasExplicitPadding = false;
    if (auto arrayAttr = dyn_cast<ArrayAttr>(op.getPaddingAttr()))
      hasExplicitPadding = arrayAttr.size() == 6;
    else if (auto denseAttr = dyn_cast<DenseI64ArrayAttr>(op.getPaddingAttr()))
      hasExplicitPadding = denseAttr.size() == 6;

    Attribute conv2DPadding;
    if (isa<IntegerAttr>(op.getPaddingAttr())) {
      conv2DPadding = op.getPaddingAttr();
    } else if (!hasExplicitPadding) {
      conv2DPadding =
          rewriter.getArrayAttr({rewriter.getI64IntegerAttr(*paddingT),
                                 rewriter.getI64IntegerAttr(*paddingL)});
    } else {
      conv2DPadding =
          rewriter.getArrayAttr({rewriter.getI64IntegerAttr(*paddingT),
                                 rewriter.getI64IntegerAttr(*paddingB),
                                 rewriter.getI64IntegerAttr(*paddingL),
                                 rewriter.getI64IntegerAttr(*paddingR)});
    }
    Attribute conv2DStride;
    if (isa<IntegerAttr>(op.getStrideAttr())) {
      conv2DStride = op.getStrideAttr();
    } else {
      conv2DStride =
          rewriter.getArrayAttr({rewriter.getI64IntegerAttr(*strideH),
                                 rewriter.getI64IntegerAttr(*strideW)});
    }
    Attribute conv2DDilation;
    if (isa<IntegerAttr>(op.getDilationAttr())) {
      conv2DDilation = op.getDilationAttr();
    } else {
      conv2DDilation =
          rewriter.getArrayAttr({rewriter.getI64IntegerAttr(*dilationH),
                                 rewriter.getI64IntegerAttr(*dilationW)});
    }

    auto collapseShape =
        [&](Value src,
            ArrayRef<ReassociationIndices> reassociation) -> FailureOr<Value> {
      auto srcMemRefType = dyn_cast<MemRefType>(src.getType());
      if (!srcMemRefType) {
        return failure();
      }

      auto collapsedType = memref::CollapseShapeOp::computeCollapsedType(
          srcMemRefType, reassociation);
      if (!collapsedType) {
        return failure();
      }
      return rewriter
          .create<memref::CollapseShapeOp>(loc, collapsedType, src,
                                           reassociation)
          .getResult();
    };

    // rank2 init is normalized aligned output shape [oHWCeil, fusedOCCeil].
    Value accumulator = op.getInit();

    Value cst1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value cstKernelDepth = rewriter.create<arith::ConstantIndexOp>(loc, wD);
    Value falseCondition =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getBoolAttr(false));

    Value paddedInput = op.getInput();

    SmallVector<ReassociationIndices> collapseInputTo2DReassoc = {
        {0, 1}, {2}, {3}, {4}, {5}};
    SmallVector<ReassociationIndices> collapseWeightTo2DReassoc = {
        {0, 1}, {2}, {3}, {4}, {5}};

    auto getBatchAccumulatorSlice = [&](Value src,
                                        int64_t batchIdx) -> FailureOr<Value> {
      SmallVector<OpFoldResult> outputOffsets = {
          rewriter.getIndexAttr(0),
          rewriter.getIndexAttr(batchIdx * oD * oCCeil)};
      SmallVector<OpFoldResult> outputSizes = {
          rewriter.getIndexAttr(oHWCeil), rewriter.getIndexAttr(oD * oCCeil)};
      SmallVector<OpFoldResult> outputStrides(2, rewriter.getIndexAttr(1));
      Value outputSlice = getSlice(rewriter, loc, src, outputOffsets,
                                   outputSizes, outputStrides);
      if (!outputSlice) {
        return failure();
      }
      return outputSlice;
    };

    // Emit one depth-sliced Conv2d at given batch and kernel depth offsets.
    // Bias is expected to be handled by normalize path (e.g. decomposed to
    // standalone vadd), so decompose only controls init_condition here.
    auto createConv2DForDepthOffset =
        [&](OpFoldResult batchOffset, OpFoldResult depthOffset, Value iterAcc,
            Value initCondition) -> Value {
      SmallVector<OpFoldResult> inputOffsets(6, rewriter.getIndexAttr(0));
      SmallVector<OpFoldResult> inputSizes = {
          rewriter.getIndexAttr(1),  rewriter.getIndexAttr(oD),
          rewriter.getIndexAttr(c1), rewriter.getIndexAttr(h),
          rewriter.getIndexAttr(w),  rewriter.getIndexAttr(c0)};
      SmallVector<OpFoldResult> inputStrides(6, rewriter.getIndexAttr(1));
      inputOffsets[0] = batchOffset;
      inputOffsets[1] = depthOffset;
      Value inputDepthSlice = getSlice(rewriter, loc, paddedInput, inputOffsets,
                                       inputSizes, inputStrides);
      assert(inputDepthSlice &&
             "failed to extract tensor/memref slice for Conv3d input");
      // Slice one original batch at a time. The leading dimension is size 1, so
      // collapsing [1, oD] into Conv2D's batch axis is layout-valid without a
      // CBUF-to-CBUF materialization copy.
      auto input2D = collapseShape(inputDepthSlice, collapseInputTo2DReassoc);
      assert(succeeded(input2D) &&
             "failed to collapse Conv3d input slice to Conv2d layout");

      SmallVector<OpFoldResult> weightOffsets(6, rewriter.getIndexAttr(0));
      SmallVector<OpFoldResult> weightSizes = {
          rewriter.getIndexAttr(1),  rewriter.getIndexAttr(c1PerGroup),
          rewriter.getIndexAttr(wH), rewriter.getIndexAttr(wW),
          rewriter.getIndexAttr(oC), rewriter.getIndexAttr(c0)};
      SmallVector<OpFoldResult> weightStrides(6, rewriter.getIndexAttr(1));
      weightOffsets[0] = depthOffset;
      Value weightDepthSlice =
          getSlice(rewriter, loc, op.getWeight(), weightOffsets, weightSizes,
                   weightStrides);
      assert(weightDepthSlice &&
             "failed to extract tensor/memref slice for Conv3d weight");
      auto weight2D =
          collapseShape(weightDepthSlice, collapseWeightTo2DReassoc);
      assert(succeeded(weight2D) &&
             "failed to collapse Conv3d weight slice to Conv2d layout");

      auto conv2D = rewriter.create<hivm::Conv2DL1Op>(
          loc, TypeRange{}, *input2D, *weight2D, Value(), iterAcc,
          initCondition, ValueRange{}, conv2DStride, conv2DPadding,
          conv2DDilation, op.getGroupsAttr());
      (void)conv2D;
      return iterAcc;
    };

    // Keep the original batch axis outside Conv2D. A dynamic batch loop would
    // create a rank-2 CC subview with dynamic column offset, which the current
    // data-layout rewrite cannot remap reliably. Since Conv3D shapes are static
    // here, emit one batch slice at a time and keep the CC offset static.
    for (int64_t batchIdx = 0; batchIdx < n; ++batchIdx) {
      auto batchOffset = rewriter.getIndexAttr(batchIdx);
      auto batchAccSlice = getBatchAccumulatorSlice(accumulator, batchIdx);
      assert(succeeded(batchAccSlice) &&
             "failed to slice Conv3d rank2 accumulator by batch");

      // First depth slice (kd=0) initializes this batch's accumulation slice.
      createConv2DForDepthOffset(batchOffset, rewriter.getIndexAttr(0),
                                 *batchAccSlice, op.getInitCondition());

      // Remaining depth slices accumulate into the same batch slice.
      auto depthLoop =
          rewriter.create<scf::ForOp>(loc, cst1, cstKernelDepth, cst1);
      {
        OpBuilder::InsertionGuard depthGuard(rewriter);
        rewriter.setInsertionPointToStart(depthLoop.getBody());
        Value kd = depthLoop.getInductionVar();
        [[maybe_unused]] Value nextAcc = createConv2DForDepthOffset(
            batchOffset, kd, *batchAccSlice, falseCondition);
        assert(nextAcc && "failed to create Conv2d in depth loop");
      }
    }
    rewriter.eraseOp(op);
    return success();
  }
};

/// Expand scalar `arith.fptoui` f32→i64. The scalar unit has no native fptoui
/// for this conversion; rewrite via compare/select/fptosi/or.
///
///   %thr = 2^63 : f32
///   %ge  = arith.cmpf oge, %x, %thr
///   %adj = arith.select %ge, %x - %thr, %x
///   %s   = arith.fptosi %adj : f32 to i64          // in [0, 2^63)
///   %res = arith.select %ge, %s | 0x8000...0, %s   // add 2^63 when x >= 2^63
struct ExpandScalarFPToUIToI64 : public OpRewritePattern<arith::FPToUIOp> {
  using OpRewritePattern<arith::FPToUIOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::FPToUIOp op,
                                PatternRewriter &rewriter) const override {
    Value src = op.getOperand();
    if (!src.getType().isF32() || !op.getType().isInteger(64)) {
      return failure();
    }

    Location loc = op.getLoc();
    Type i64Ty = op.getType();
    // 2^63, exactly representable in f32 (0x5F000000).
    Value threshold = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getF32FloatAttr(0x1p63f));
    Value ge = rewriter.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGE,
                                              src, threshold);
    Value shifted = rewriter.create<arith::SubFOp>(loc, src, threshold);
    Value adjusted = rewriter.create<arith::SelectOp>(loc, ge, shifted, src);
    Value signedConv = rewriter.create<arith::FPToSIOp>(loc, i64Ty, adjusted);
    // Re-apply the high bit (add 2^63) when the input was >= 2^63.
    Value highBit = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getI64IntegerAttr(std::numeric_limits<int64_t>::min()));
    Value withHighBit = rewriter.create<arith::OrIOp>(loc, signedConv, highBit);
    Value res =
        rewriter.create<arith::SelectOp>(loc, ge, withHighBit, signedConv);
    rewriter.replaceOp(op, res);
    return success();
  }
};

struct HIVMDecomposeOpPass
    : public impl::HIVMDecomposeOpBase<HIVMDecomposeOpPass> {
  void runOnOperation() override;
};
} // namespace

namespace {

bool isF64Type(Type type) { return getElementTypeOrSelf(type).isF64(); }

bool isRank1F64Type(Type type) {
  auto shapedType = dyn_cast<ShapedType>(type);
  return shapedType && shapedType.hasRank() && shapedType.getRank() == 1 &&
         isF64Type(type);
}

/// Whether the op belongs to a dialect whose ops compute on their operands.
bool isComputeDialectOp(Operation *op) {
  Dialect *dialect = op->getDialect();
  if (!dialect)
    return false;
  return isa<arith::ArithDialect, math::MathDialect, hivm::HIVMDialect,
             hivm_regbaseintrins::HIVMRegbaseIntrinsDialect,
             vector::VectorDialect, hfusion::HFusionDialect,
             linalg::LinalgDialect, ascend_dpx::AscendDPXDialect>(dialect);
}

/// Ops that may mention f64. Creating, moving and addressing an f64 value
/// needs no fp64 support at all, so only the compute dialects are restricted;
/// within them the handful of non-computing ops and the supported f64 -> f32
/// conversion are allowed explicitly.
bool isAllowedF64Op(Operation *op) {
  // Moving the raw bits around.
  if (isa<arith::ConstantOp, arith::BitcastOp>(op))
    return true;
  // Materializing the UB address of the length-1 buffer that a decomposed
  // scalar cast uses; no value is computed.
  if (isa<hivm::PointerCastOp>(op))
    return true;
  // Only the rank-1 DMA load template supports f64. SIMT indirect loads have
  // separate templates and support f64 through rank 5.
  if (auto loadOp = dyn_cast<hivm::LoadOp>(op))
    return isRank1F64Type(loadOp.getSrc().getType()) &&
           isRank1F64Type(loadOp.getDst().getType());
  // Indirect load gathers f64 raw bits from GM to UB; dst must match src.
  if (auto indirectLoadOp = dyn_cast<hivm::IndirectLoadOp>(op)) {
    Type dstElem = getElementTypeOrSelf(indirectLoadOp.getDst().getType());
    return isF64Type(indirectLoadOp.getSrc().getType()) && dstElem.isF64();
  }
  // The f64 -> f32 vcast is a software cast implemented by the template
  // library, see DoubleToFloatRNE.h.
  if (auto castOp = dyn_cast<hivm::VCastOp>(op))
    return isF64Type(castOp.getSingleSrc().getType()) &&
           getElementTypeOrSelf(castOp.getSingleDst().getType()).isF32();
  return !isComputeDialectOp(op);
}

/// The device has no fp64 ALU and its runtime does not ship the fp64
/// soft-float helpers, so an f64 computation or an f64 -> f32 conversion used
/// to reach the linker as an undefined __adddf3/__extendsfdf2/__truncdfsf2.
/// Reject what is left here so that unsupported kernels fail with a
/// diagnostic instead of an undefined symbol. Reading, writing and
/// addressing f64 is fine, and f64 -> f32 is supported; f64 arithmetic,
/// widening to f64 and every other f64 conversion are not.
LogicalResult verifyNoUnsupportedF64Ops(func::FuncOp func) {
  bool hasUnsupportedOp = false;
  func.walk([&](Operation *op) {
    if (hasUnsupportedOp)
      return WalkResult::interrupt();
    const bool touchesF64 = llvm::any_of(op->getOperandTypes(), isF64Type) ||
                            llvm::any_of(op->getResultTypes(), isF64Type);
    if (!touchesF64 || isAllowedF64Op(op))
      return WalkResult::advance();

    op->emitError() << "f64 is not supported on this target: can not lower '"
                    << op->getName() << "' with f64 operands or results. Only "
                    << "the f64 to f32 conversion is supported.";
    hasUnsupportedOp = true;
    return WalkResult::interrupt();
  });
  return failure(hasUnsupportedOp);
}

} // namespace

void HIVMDecomposeOpPass::runOnOperation() {
  auto funcOp = getOperation();
  if (hacc::utils::isHost(funcOp) ||
      funcOp->hasAttr(hivm::VectorFunctionAttr::name))
    return;

  RewritePatternSet patterns(&getContext());
  patterns.add<MultiAxesVBrcLowering, VCastLowering, VAbsIntegerLowering,
               VRecOpHighPrecisionLowering, VReduceAnyLowering,
               VReduceAllLowering, VReduceInitInitializing, VCmpOpLowering,
               DecomposeCastScalarToVecOp<arith::ExtFOp>,
               DecomposeCastScalarToVecOp<arith::ExtSIOp>,
               DecomposeCastScalarToVecOp<arith::ExtUIOp>,
               DecomposeCastScalarToVecOp<arith::FPToSIOp>,
               DecomposeCastScalarToVecOp<arith::FPToUIOp>,
               DecomposeCastScalarToVecOp<arith::SIToFPOp>,
               DecomposeCastScalarToVecOp<arith::TruncFOp>,
               DecomposeScalarOpToVecOp<math::LogOp, hivm::VLnOp>,
               DecomposeI32ScalarExtOp<arith::MulSIExtendedOp>,
               DecomposeI32ScalarExtOp<arith::MulUIExtendedOp>,
               DecomposeVSubScalarOp, DecomposeVDeinterleaveOp,
               DecomposeConv3dOp, ExpandScalarFPToUIToI64,
               AtomicStoreOpLowering, AtomicCasOpLowering, AtomicXchgOpLowering,
               AtomicRMWOpLowering, HIVMSetAtomicOpLowering, VSelOpLowering>(
      &getContext());

  bool isMixModule =
      mlir::hivm::isMixModule(funcOp->getParentOfType<ModuleOp>());
  auto funcCoreTypeOpt = queryFuncCoreType(funcOp);
  auto funcCoreType = funcCoreTypeOpt.has_value() ? funcCoreTypeOpt.value()
                                                  : TFuncCoreType::AIC_OR_AIV;
  patterns.add<SyncBlockOpLowering>(&getContext(), isMixModule, funcCoreType);
  (void)applyPatternsGreedily(funcOp, std::move(patterns));

  if (failed(verifyNoUnsupportedF64Ops(funcOp)))
    signalPassFailure();
}

std::unique_ptr<Pass> mlir::hivm::createHIVMDecomposeOpPass() {
  return std::make_unique<HIVMDecomposeOpPass>();
}
