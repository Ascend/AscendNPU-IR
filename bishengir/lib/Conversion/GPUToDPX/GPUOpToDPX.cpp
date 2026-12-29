//===--GPUOpToDPX.cpp - GPU Op to DPX Conversion ----------------*- C++ -*-===//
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

#include "bishengir/Conversion/GPUToDPX/GPUOpToDPX.h"
#include "bishengir/Conversion/GPUToDPX/IndexIntrinsicsOpLowering.h"
#include "bishengir/Dialect/AscendDPX/IR/AscendDPX.h"
#include "bishengir/Dialect/HACC/Targets/NPUTargetSpecUtils.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"

using namespace mlir;

static Value castValueToType(OpBuilder &builder, Location loc, Value val,
                             Type targetType) {
  OpBuilder::InsertionGuard g(builder);
  if (!val)
    return nullptr;
  Type srcType = val.getType();
  if (srcType == targetType)
    return val;
  // int
  if (auto srcInt = dyn_cast<IntegerType>(srcType)) {
    if (auto dstInt = dyn_cast<IntegerType>(targetType)) {
      unsigned s = srcInt.getWidth();
      unsigned d = dstInt.getWidth();
      if (s == d)
        return builder.create<LLVM::BitcastOp>(loc, targetType, val);
      if (s > d)
        return builder.create<LLVM::TruncOp>(loc, targetType, val);
      return builder.create<LLVM::ZExtOp>(loc, targetType, val);
    }
  }
  // vector types: cast elementwise
  if (auto srcVec = dyn_cast<VectorType>(srcType)) {
    if (auto dstVec = dyn_cast<VectorType>(targetType)) {
      int ne = srcVec.getNumElements();
      Value out = builder.create<LLVM::UndefOp>(loc, targetType);
      for (int i = 0; i < ne; ++i) {
        Value idx = builder.create<LLVM::ConstantOp>(
            loc, builder.getI32Type(), builder.getI32IntegerAttr(i));
        Value elt = builder.create<LLVM::ExtractElementOp>(
            loc, srcVec.getElementType(), val, idx);
        Value castedElt =
            castValueToType(builder, loc, elt, dstVec.getElementType());
        out = builder.create<LLVM::InsertElementOp>(loc, targetType, out,
                                                    castedElt, idx);
      }
      return out;
    }
  }
  return builder.create<LLVM::BitcastOp>(loc, targetType, val);
}

Value getGridDims(LLVM::LLVMFuncOp funcOp, OpBuilder builder, Location loc, gpu::Dimension Dim) {
  OpBuilder::InsertionGuard g(builder);
  Type int64Ty = builder.getI64Type();
  for (auto [idx, value] : llvm::enumerate(funcOp.getArguments())) {
    auto dictAttr = funcOp.getArgAttrDict(idx);
    if (!dictAttr)
      continue;

    Attribute attr = dictAttr.get(gpu::GPUBlockMappingAttr::name);
    auto blockMappingAttr = dyn_cast_or_null<gpu::GPUBlockMappingAttr>(attr);
    if (!blockMappingAttr)
      continue;

    gpu::MappingId mapping = blockMappingAttr.getBlock();
    Value gridDim = value;
    // Target type is i64, cast if needed
    if (value.getType() != int64Ty) {
      gridDim = castValueToType(builder, loc, value, int64Ty);
    }

    if ([&]() {
        switch (Dim) {
          case gpu::Dimension::x: return mapping == gpu::MappingId::DimX;
          case gpu::Dimension::y: return mapping == gpu::MappingId::DimY;
          case gpu::Dimension::z: return mapping == gpu::MappingId::DimZ;
        }
        return false;
      }()) {
        return gridDim;
    }
  }
  return Value();
}

struct GPUGridDimOpOpLowering : public ConvertOpToLLVMPattern<gpu::GridDimOp> {
  using ConvertOpToLLVMPattern<gpu::GridDimOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(gpu::GridDimOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto funcOp = op->getParentOfType<LLVM::LLVMFuncOp>();
    if (!funcOp) {
      llvm::dbgs() << op << "\n" << "not in LLVMFunc\n";
      return success();
    }

    Value newVal = getGridDims(funcOp, rewriter, op.getLoc(), op.getDimension());

    rewriter.replaceOp(op, newVal);
    return success();
  }
};

struct LinearBlockIdOPConversion : public ConvertOpToLLVMPattern<gpu::LinearBlockIdOp> {
  using ConvertOpToLLVMPattern<gpu::LinearBlockIdOp>::ConvertOpToLLVMPattern;
private:
  unsigned indexBitwidth;

public:
  explicit LinearBlockIdOPConversion(LLVMTypeConverter &typeConverter)
      : ConvertOpToLLVMPattern<gpu::LinearBlockIdOp>(typeConverter),
        indexBitwidth(typeConverter.getIndexTypeBitwidth()) {}

  LogicalResult
  matchAndRewrite(gpu::LinearBlockIdOp op, OpAdaptor v,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    MLIRContext *context = rewriter.getContext();
    Operation *newOp = rewriter.create<ascend_dpx::BlockIdxOp>(loc, IntegerType::get(context, 32));

    if (indexBitwidth > 32) {
      newOp = rewriter.create<LLVM::SExtOp>(
          loc, IntegerType::get(context, indexBitwidth), newOp->getResult(0));
    } else if (indexBitwidth < 32) {
      newOp = rewriter.create<LLVM::TruncOp>(
          loc, IntegerType::get(context, indexBitwidth), newOp->getResult(0));
    }

    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};

struct BarrierOPConversion : public OpConversionPattern<gpu::BarrierOp> {
  using OpConversionPattern<gpu::BarrierOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(gpu::BarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<ascend_dpx::SyncThreadsOp>(op);
    return success();
  }
};

struct SuperBlockThreadIdXConversion final
    : public OpConversionPattern<gpu::ThreadIdOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(gpu::ThreadIdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const final {
    assert(op.getDimension() == gpu::Dimension::x &&
           "Unexpected thread id on y or z dims!");

    auto mod = op->getParentOfType<ModuleOp>();
    auto superBlockFactor = mod->getAttrOfType<IntegerAttr>(
        mlir::triton::gpu::AttrSuperBlockFactor);
    unsigned factor = superBlockFactor ? superBlockFactor.getUInt() : 1;

    auto context = rewriter.getContext();
    const LLVMTypeConverter *converter =
        static_cast<const LLVMTypeConverter *>(getTypeConverter());

    auto loc = op.getLoc();
    auto i32 = rewriter.getI32Type();
    Value tid =
        rewriter.create<ascend_dpx::ThreadIdXOp>(loc, rewriter.getI32Type());

    // Adjust following super blocking.
    if (factor > 1) {
      auto target = hacc::utils::getTargetDevice(mod);
      auto spec = target ? hacc::lookupTargetSpec(*target) : std::nullopt;
      if (!spec || (*spec)->ThreadsPerWarp <= 0)
        return rewriter.notifyMatchFailure(
            op, "target does not define physical SIMT threads per warp");
      auto factorValue = rewriter.create<LLVM::ConstantOp>(loc, i32, factor);
      auto warpSize =
          rewriter.create<LLVM::ConstantOp>(loc, i32, (*spec)->ThreadsPerWarp);
      auto laneId = rewriter.create<LLVM::URemOp>(loc, i32, tid, warpSize);
      auto warpId = rewriter.create<LLVM::UDivOp>(
          loc, i32, rewriter.create<LLVM::UDivOp>(loc, i32, tid, warpSize),
          factorValue);
      tid = rewriter.create<LLVM::AddOp>(
          loc, rewriter.create<LLVM::MulOp>(loc, i32, warpId, warpSize),
          laneId);
    }

    // Finally, cast to `index`.
    auto indexBitwidth = converter->getIndexTypeBitwidth();
    if (indexBitwidth > 32) {
      tid = rewriter.create<LLVM::SExtOp>(
          loc, IntegerType::get(context, indexBitwidth), tid);
    } else if (indexBitwidth < 32) {
      tid = rewriter.create<LLVM::TruncOp>(
          loc, IntegerType::get(context, indexBitwidth), tid);
    }

    rewriter.replaceOp(op, tid);
    return success();
  }
};

struct SubgroupIdConversion : OpConversionPattern<gpu::SubgroupIdOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(gpu::SubgroupIdOp op, OpAdaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type i32 = rewriter.getI32Type();
    auto mod = op->getParentOfType<ModuleOp>();
    auto target = hacc::utils::getTargetDevice(mod);
    auto spec = target ? hacc::lookupTargetSpec(*target) : std::nullopt;
    if (!spec || (*spec)->ThreadsPerWarp <= 0)
      return rewriter.notifyMatchFailure(
          op, "target does not define physical SIMT threads per warp");
    // gpu.thread_id is task-local. The subgroup query reads the physical
    // warp so the VF can select its logical task.
    Value tid = rewriter.create<ascend_dpx::ThreadIdXOp>(loc, i32);
    Value warpSize =
        rewriter.create<LLVM::ConstantOp>(loc, i32, (*spec)->ThreadsPerWarp);
    Value warp = rewriter.create<LLVM::UDivOp>(loc, tid, warpSize);
    rewriter.replaceOp(op, warp);
    return success();
  }
};

namespace mlir::triton::ascend {
void populateGPUOpToDPXPatterns(LLVMTypeConverter &converter,
                                RewritePatternSet &patterns,
                                PatternBenefit benefit) {
  patterns.add<SuperBlockThreadIdXConversion, SubgroupIdConversion>(
      converter, patterns.getContext());
  patterns.add<mlir::gpu::index_lowering::OpLowering<
                   mlir::gpu::BlockDimOp, ascend_dpx::BlockDimXOp,
                   ascend_dpx::BlockDimYOp, ascend_dpx::BlockDimZOp>,
               mlir::gpu::index_lowering::OpLowering<
                   mlir::gpu::BlockIdOp, ascend_dpx::BlockIdxXOp,
                   ascend_dpx::BlockIdxYOp, ascend_dpx::BlockIdxZOp>,
               GPUGridDimOpOpLowering, LinearBlockIdOPConversion>(converter);

  patterns.add<BarrierOPConversion>(converter, patterns.getContext(), benefit);
}
} // namespace mlir::triton::ascend
